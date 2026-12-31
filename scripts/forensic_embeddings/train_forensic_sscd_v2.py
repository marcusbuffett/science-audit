#!/usr/bin/env python3
"""Train Blood-native v2 Forensic-SSCD-RN50 with GradCache large symmetric batches.

Key design choices addressing v1's R@1 / calibration trade-off:
  1. Blood-native ResNet50 (`forensic_sscd_rn50_v2`): fixed GeM(p=3.0, eps=1e-6) with
     zero extra parameters/buffers and `BloodBottleneck` (projection before conv1/2/3),
     exporting exact 54 Conv/Gemm nodes + 108 FP32 initializers for `blood_scanner`.
  2. Exact GradCache large symmetric batches (B=1024 panels = 2048 views, micro-batch 128):
     computes exact symmetric InfoNCE (tau=0.05) + exact symmetric KoLeo over all 2048
     views with exact gradients and zero detached-queue drift. BatchNorm running stats
     are frozen during Pass 1 (momentum=0.0) and updated gently during Pass 2 so Pass 1
     and Pass 2 compute bit-identical micro-batch activations.
  3. Same-paper hard-negative packing (`panels_per_paper=8`): packs ~8 distinct panels
     per PMC paper into each B=1024 batch (~128 papers/batch), while shuffling micro-batch
     assignment so micro-batch BN stats remain i.i.d. across papers.
  4. Conservative layerwise-decayed adaptation from Meta `sscd_disc_mixup` + Stage 2
     gentle real-pair polish (low `real_frac=0.10` surrounded by 90% paper-grouped PMC
     panels so same-paper separation and `rand_p99` never degrade).
  5. Honest train-split validation slice (paper-disjoint carve-out from `train_panels`
     and `train_positives`, strictly untouched by `eval_*`) + WiSE-FT weight-space
     interpolation (`alpha in {0.5, 0.7, 0.85, 1.0}`) with exact BN stat recalibration.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scripts" / "forensic_embeddings")):
    if p not in sys.path:
        sys.path.insert(0, p)

from augmentations import ForensicPairAugmenterV2, preprocess_bgr_for_eval
from models import build_model


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv.imread(str(path), cv.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Missing image: {path}")
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def split_train_and_val(
    train_panels: list[dict[str, Any]],
    train_real: list[dict[str, Any]],
    *,
    val_real_paper_frac: float = 0.15,
    val_pmc_papers: int = 200,
    val_same_paper_pairs: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Carve a strict paper-disjoint validation slice from the training pool ONLY."""
    rng = random.Random(seed)

    # 1. Split train_positives by paper_hash
    real_papers = sorted({r["paper_hash"] for r in train_real})
    rng.shuffle(real_papers)
    n_val_real_papers = max(1, int(round(len(real_papers) * val_real_paper_frac)))
    val_real_paper_set = set(real_papers[:n_val_real_papers])
    val_pos = [r for r in train_real if r["paper_hash"] in val_real_paper_set]
    fit_real = [r for r in train_real if r["paper_hash"] not in val_real_paper_set]

    # 2. Split train_panels by paper_hash
    by_paper: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_panels:
        by_paper[rec["paper_hash"]].append(rec)

    multi_papers = sorted(ph for ph, recs in by_paper.items() if len(recs) >= 2)
    rng.shuffle(multi_papers)
    val_pmc_paper_set = set(multi_papers[: min(val_pmc_papers, len(multi_papers))])

    val_gallery = [r for r in train_panels if r["paper_hash"] in val_pmc_paper_set]
    fit_panels = [r for r in train_panels if r["paper_hash"] not in val_pmc_paper_set]

    # 3. Build val same-figure / same-modality negative pairs strictly from val_pmc_paper_set
    val_sp: list[dict[str, str]] = []
    val_paper_list = sorted(val_pmc_paper_set)
    rng.shuffle(val_paper_list)
    seen_pairs: set[tuple[str, str]] = set()
    for ph in val_paper_list:
        recs = by_paper[ph]
        if len(recs) < 2:
            continue
        by_fig: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in recs:
            by_fig[rec.get("fig_hash", ph)].append(rec)
        picked: tuple[dict[str, Any], dict[str, Any]] | None = None
        for frecs in by_fig.values():
            if len(frecs) >= 2:
                for i in range(len(frecs)):
                    for j in range(i + 1, len(frecs)):
                        if frecs[i].get("modality") == frecs[j].get("modality"):
                            picked = (frecs[i], frecs[j])
                            break
                    if picked:
                        break
                if not picked:
                    picked = (frecs[0], frecs[1])
                break
        if picked is None:
            picked = (recs[0], recs[1])
        a, b = picked[0]["path"], picked[1]["path"]
        key = (a, b) if a < b else (b, a)
        if key not in seen_pairs:
            seen_pairs.add(key)
            val_sp.append({"img_a": a, "img_b": b, "paper_hash": ph})
            if len(val_sp) >= val_same_paper_pairs:
                break

    assert not ({r["paper_hash"] for r in fit_real} & {r["paper_hash"] for r in val_pos})
    assert not ({r["paper_hash"] for r in fit_panels} & {r["paper_hash"] for r in val_gallery})

    return {
        "fit_panels": fit_panels,
        "fit_real": fit_real,
        "val_pos": val_pos,
        "val_gallery": val_gallery,
        "val_sp": val_sp,
    }


class PmcPanelDatasetV2(Dataset):
    def __init__(
        self,
        data_dir: Path,
        records: list[dict[str, Any]],
        input_size: int = 224,
        strong_prob: float = 0.72,
    ):
        self.data_dir = data_dir
        self.records = records
        self.aug = ForensicPairAugmenterV2(input_size=input_size, strong_prob=strong_prob, return_uint8=True)
        self.fig_ids: dict[str, int] = {}
        self.rec_fig_idx: list[int] = []
        for r in records:
            fh = r.get("fig_hash") or r["paper_hash"]
            if fh not in self.fig_ids:
                self.fig_ids[fh] = len(self.fig_ids) + 1
            self.rec_fig_idx.append(self.fig_ids[fh])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        rec = self.records[idx]
        rgb = read_rgb(self.data_dir / rec["path"])
        v1, v2 = self.aug(rgb)
        return v1, v2, self.rec_fig_idx[idx]


class PaperGroupedBatchSampler(Sampler[list[int]]):
    """Packs panels from the same figure & paper into each batch as hard negatives."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        batch_size: int,
        panels_per_paper: int = 8,
        seed: int = 42,
    ):
        self.batch_size = int(batch_size)
        self.panels_per_paper = max(2, int(panels_per_paper))
        self.seed = int(seed)
        self.epoch = 0

        # Group within each paper by (fig_hash, modality) so same-figure lookalikes always co-occur!
        by_paper_fig: dict[str, dict[tuple[str, str], list[int]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        for idx, rec in enumerate(records):
            key = (rec.get("fig_hash", ""), rec.get("modality", ""))
            by_paper_fig[rec["paper_hash"]][key].append(idx)
        self.paper_fig_groups: list[list[list[int]]] = [
            list(fdict.values()) for fdict in by_paper_fig.values()
        ]
        self.total_samples = len(records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.total_samples // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch * 9973)
        chunks: list[list[int]] = []
        for fig_lists in self.paper_fig_groups:
            local_figs = list(fig_lists)
            rng.shuffle(local_figs)
            ordered: list[int] = []
            for fl in local_figs:
                fl_copy = list(fl)
                rng.shuffle(fl_copy)
                ordered.extend(fl_copy)
            for i in range(0, len(ordered), self.panels_per_paper):
                chunks.append(ordered[i : i + self.panels_per_paper])
        rng.shuffle(chunks)

        flat: list[int] = []
        for ch in chunks:
            flat.extend(ch)

        n_batches = len(flat) // self.batch_size
        for b in range(n_batches):
            yield flat[b * self.batch_size : (b + 1) * self.batch_size]


class MixedRealAndPmcDatasetV2(Dataset):
    """Stage 2 gentle polish: real verified pairs surrounded by 90% same-figure-grouped PMC panels."""

    def __init__(
        self,
        data_dir: Path,
        real_pairs: list[dict[str, Any]],
        pmc_records: list[dict[str, Any]],
        *,
        input_size: int = 224,
        n_steps: int = 60,
        batch_size: int = 1024,
        panels_per_paper: int = 8,
        real_frac: float = 0.10,
        strong_prob: float = 0.72,
        seed: int = 123,
    ):
        self.data_dir = data_dir
        self.real_pairs = real_pairs
        self.pmc_records = pmc_records
        self.aug = ForensicPairAugmenterV2(input_size=input_size, strong_prob=strong_prob, return_uint8=True)
        self.batch_size = int(batch_size)
        self.n_real_per_batch = max(16, int(round(batch_size * real_frac)))
        self.n_pmc_per_batch = batch_size - self.n_real_per_batch

        fig_map: dict[str, int] = {}
        self.pmc_fig_idx: list[int] = []
        for r in pmc_records:
            fh = r.get("fig_hash") or r["paper_hash"]
            if fh not in fig_map:
                fig_map[fh] = len(fig_map) + 1
            self.pmc_fig_idx.append(fig_map[fh])

        rng = random.Random(seed)
        by_paper_fig: dict[str, dict[tuple[str, str], list[int]]] = collections.defaultdict(
            lambda: collections.defaultdict(list)
        )
        for idx, rec in enumerate(pmc_records):
            key = (rec.get("fig_hash", ""), rec.get("modality", ""))
            by_paper_fig[rec["paper_hash"]][key].append(idx)
        chunks: list[list[int]] = []
        for fdict in by_paper_fig.values():
            ordered: list[int] = []
            for fl in fdict.values():
                fl_copy = list(fl)
                rng.shuffle(fl_copy)
                ordered.extend(fl_copy)
            for i in range(0, len(ordered), panels_per_paper):
                chunks.append(ordered[i : i + panels_per_paper])

        self.plan: list[tuple[str, int]] = []
        pmc_pool: list[int] = []
        real_pool: list[int] = []
        for _ in range(n_steps):
            while len(real_pool) < self.n_real_per_batch:
                r_idxs = list(range(len(real_pairs)))
                rng.shuffle(r_idxs)
                real_pool.extend(r_idxs)
            while len(pmc_pool) < self.n_pmc_per_batch:
                rng.shuffle(chunks)
                for ch in chunks:
                    pmc_pool.extend(ch)
            for _ in range(self.n_real_per_batch):
                self.plan.append(("real", real_pool.pop()))
            for _ in range(self.n_pmc_per_batch):
                self.plan.append(("pmc", pmc_pool.pop()))

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        kind, item_idx = self.plan[idx]
        if kind == "real":
            rec = self.real_pairs[item_idx]
            ra = read_rgb(self.data_dir / rec["img_a"])
            rb = read_rgb(self.data_dir / rec["img_b"])
            v1, v2 = self.aug.transform_real_pair(ra, rb)
            return v1, v2, -(item_idx + 1)
        rec = self.pmc_records[item_idx]
        rgb = read_rgb(self.data_dir / rec["path"])
        v1, v2 = self.aug(rgb)
        return v1, v2, self.pmc_fig_idx[item_idx]


def symmetric_sscd_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    paper_ids: torch.Tensor,
    *,
    tau: float = 0.05,
    koleo_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact symmetric InfoNCE + exact symmetric KoLeo over all 2B views."""
    z1 = F.normalize(z1.float(), p=2, dim=-1)
    z2 = F.normalize(z2.float(), p=2, dim=-1)
    B = z1.shape[0]
    Z = torch.cat([z1, z2], dim=0)  # [2B, D]

    sim = Z @ Z.T  # [2B, 2B]
    mask_self = torch.eye(2 * B, device=Z.device, dtype=torch.bool)
    logits = (sim / tau).masked_fill(mask_self, -1e9)

    targets = torch.cat([
        torch.arange(B, 2 * B, device=Z.device),
        torch.arange(0, B, device=Z.device),
    ])
    loss_nce = F.cross_entropy(logits, targets)

    # Exact symmetric KoLeo excluding self and positive partner
    mask_self_pos = mask_self.clone()
    idx_b = torch.arange(B, device=Z.device)
    mask_self_pos[idx_b, idx_b + B] = True
    mask_self_pos[idx_b + B, idx_b] = True

    sim_neg = sim.masked_fill(mask_self_pos, -2.0)
    max_neg_cos, _ = sim_neg.max(dim=1)
    min_dist = torch.sqrt(torch.clamp(2.0 - 2.0 * max_neg_cos, min=1e-6))
    loss_koleo = -torch.log(min_dist + 1e-4).mean()

    total = loss_nce + koleo_weight * loss_koleo

    with torch.no_grad():
        pos_cos = (z1 * z2).sum(dim=-1).mean().item()
        hard_neg_cos = max_neg_cos.mean().item()
        top1_acc = (logits.argmax(dim=1) == targets).float().mean().item()
        # Live calibration stats on view-1 matrix [B, B]
        sim_v1 = z1 @ z1.T
        eye_b = torch.eye(B, device=Z.device, dtype=torch.bool)
        same_paper = (paper_ids[:, None] == paper_ids[None, :]) & (paper_ids[:, None] > 0) & (~eye_b)
        diff_paper = (~same_paper) & (~eye_b)
        sp_vals = sim_v1[same_paper]
        rp_vals = sim_v1[diff_paper]
        sp_med = float(sp_vals.median().item()) if sp_vals.numel() > 0 else 0.0
        rand_p99 = float(torch.quantile(rp_vals, 0.99).item()) if rp_vals.numel() > 100 else 0.0

    return total, {
        "loss": float(total.item()),
        "nce": float(loss_nce.item()),
        "koleo": float(loss_koleo.item()),
        "pos_cos": pos_cos,
        "sp_med": sp_med,
        "rand_p99": rand_p99,
        "hard_neg_cos": hard_neg_cos,
        "batch_r1": top1_acc,
    }


def set_bn_momentum(model: nn.Module, momentum: float | None) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.momentum = momentum


_GPU_MEAN_CACHE: dict[str, torch.Tensor] = {}
_GPU_STD_CACHE: dict[str, torch.Tensor] = {}


def normalize_uint8_on_device(x: torch.Tensor, device: str) -> torch.Tensor:
    """Convert uint8 [N, 3, H, W] -> ImageNet-normalized float32 directly on GPU (4x less RAM)."""
    if x.dtype == torch.uint8:
        if device not in _GPU_MEAN_CACHE:
            _GPU_MEAN_CACHE[device] = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            _GPU_STD_CACHE[device] = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        return x.to(device, non_blocking=True).float().div_(255.0).sub_(_GPU_MEAN_CACHE[device]).div_(_GPU_STD_CACHE[device])
    return x.to(device, non_blocking=True)


def gradcache_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    v1_cpu: torch.Tensor,
    v2_cpu: torch.Tensor,
    paper_ids_cpu: torch.Tensor,
    *,
    micro_batch: int,
    tau: float,
    koleo_weight: float,
    bn_momentum: float,
    device: str,
    grad_clip: float = 2.0,
) -> dict[str, float]:
    """Exact GradCache step over full batch B using micro-batches of size `micro_batch`.

    Shuffles micro-batch assignment so BN statistics see an i.i.d. mix of papers,
    freezes BN running_stats updates in Pass 1 (momentum=0.0) so Pass 1 and Pass 2
    compute identical activations, and accumulates exact full-batch gradients in Pass 2.
    """
    B = v1_cpu.shape[0]
    assert B % micro_batch == 0, f"batch_size={B} must be divisible by micro_batch={micro_batch}"
    n_chunks = B // micro_batch

    # Shuffle chunk assignment so every micro-batch has an i.i.d. mix of papers for BN
    perm = torch.randperm(B)
    v1_shuf = v1_cpu[perm]
    v2_shuf = v2_cpu[perm]
    pids_shuf = paper_ids_cpu[perm].to(device, non_blocking=True)

    # Pass 1: no-grad forward with BN running stats frozen (still using batch stats!)
    set_bn_momentum(model, 0.0)
    z1_chunks: list[torch.Tensor] = []
    z2_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for k in range(n_chunks):
            s = k * micro_batch
            e = s + micro_batch
            both = normalize_uint8_on_device(torch.cat([v1_shuf[s:e], v2_shuf[s:e]], dim=0), device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_both = model(both)
            z1_k, z2_k = z_both.float().chunk(2, dim=0)
            z1_chunks.append(z1_k)
            z2_chunks.append(z2_k)

    # Full-batch loss & exact embedding gradients on [B, D] leaf tensors
    Z1 = torch.cat(z1_chunks, dim=0).detach().requires_grad_(True)
    Z2 = torch.cat(z2_chunks, dim=0).detach().requires_grad_(True)
    loss, stats = symmetric_sscd_loss(Z1, Z2, pids_shuf, tau=tau, koleo_weight=koleo_weight)
    loss.backward()
    gZ1 = Z1.grad.detach()
    gZ2 = Z2.grad.detach()

    # Pass 2: exact micro-batch backward accumulation (update BN running stats once)
    set_bn_momentum(model, bn_momentum)
    optimizer.zero_grad(set_to_none=True)
    for k in range(n_chunks):
        s = k * micro_batch
        e = s + micro_batch
        both = normalize_uint8_on_device(torch.cat([v1_shuf[s:e], v2_shuf[s:e]], dim=0), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_both = model(both)
        g_both = torch.cat([gZ1[s:e], gZ2[s:e]], dim=0)
        z_both.float().backward(g_both)

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return stats


def make_layerwise_param_groups(
    model: nn.Module,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
    *,
    layerwise_decay: bool = True,
) -> list[dict[str, Any]]:
    """Group parameters with gentle layerwise LR decay for ResNet50 fine-tuning."""
    buckets: dict[tuple[float, float], list[nn.Parameter]] = collections.defaultdict(list)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_wd = param.ndim <= 1 or name.endswith(".bias") or ".bn" in name or "backbone.1." in name or "downsample.1." in name
        wd = 0.0 if no_wd else weight_decay
        if name.startswith("head."):
            lr = lr_head
        elif not layerwise_decay:
            lr = lr_backbone
        elif name.startswith(("backbone.0.", "backbone.1.", "backbone.4.")):
            # stem + layer1
            lr = lr_backbone * 0.25
        elif name.startswith("backbone.5."):
            # layer2
            lr = lr_backbone * 0.50
        elif name.startswith("backbone.6."):
            # layer3
            lr = lr_backbone * 0.75
        else:
            # layer4
            lr = lr_backbone * 1.00
        buckets[(lr, wd)].append(param)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in sorted(buckets.items())]


def cosine_lr(step: int, total_steps: int, warmup_steps: int, min_mult: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog))


def save_ckpt(path: Path, model: nn.Module, arch: str, input_size: int, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "input_size": input_size,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        str(path),
    )


def wise_ft_interpolate(
    meta_sd: dict[str, torch.Tensor],
    ft_sd: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """WiSE-FT linear weight-space interpolation: alpha * W_ft + (1 - alpha) * W_meta."""
    out: dict[str, torch.Tensor] = {}
    for k, v_ft in ft_sd.items():
        v_meta = meta_sd[k]
        if v_ft.is_floating_point():
            out[k] = (alpha * v_ft.float() + (1.0 - alpha) * v_meta.float()).to(v_ft.dtype)
        else:
            out[k] = v_ft.clone()
    return out


@torch.no_grad()
def recalibrate_bn_stats(
    model: nn.Module,
    data_dir: Path,
    pmc_records: list[dict[str, Any]],
    *,
    device: str,
    input_size: int = 224,
    n_samples: int = 2048,
    batch_size: int = 128,
    seed: int = 999,
) -> None:
    """Recompute exact BatchNorm running_mean/running_var over clean training panels."""
    from concurrent.futures import ThreadPoolExecutor

    rng = random.Random(seed)
    idxs = list(range(len(pmc_records)))
    rng.shuffle(idxs)
    chosen = [pmc_records[i]["path"] for i in idxs[: min(n_samples, len(idxs))]]

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average

    model.train()

    def load_prep(rel: str) -> np.ndarray:
        bgr = cv.imread(str(data_dir / rel), cv.IMREAD_COLOR)
        return preprocess_bgr_for_eval(bgr, input_size)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(chosen), batch_size):
            chunk = chosen[start : start + batch_size]
            if len(chunk) < 16:
                break
            arr = np.stack(list(pool.map(load_prep, chunk)), axis=0)
            x = torch.from_numpy(arr).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model(x)
    model.eval()


@torch.no_grad()
def evaluate_on_val_slice(
    model: nn.Module,
    data_dir: Path,
    val_pos: list[dict[str, Any]],
    val_gallery: list[dict[str, Any]],
    val_sp: list[dict[str, Any]],
    *,
    device: str,
    input_size: int = 224,
    batch_size: int = 128,
) -> dict[str, float]:
    """Fast GPU evaluation on the train-split validation slice (zero touch of locked eval!)."""
    from concurrent.futures import ThreadPoolExecutor

    model.eval()
    all_paths_set: set[str] = set()
    for r in val_pos:
        all_paths_set.add(r["img_a"])
        all_paths_set.add(r["img_b"])
    for r in val_sp:
        all_paths_set.add(r["img_a"])
        all_paths_set.add(r["img_b"])
    for r in val_gallery:
        all_paths_set.add(r["path"])

    all_paths = sorted(all_paths_set)
    path_to_idx = {p: i for i, p in enumerate(all_paths)}

    def load_prep(rel: str) -> np.ndarray:
        bgr = cv.imread(str(data_dir / rel), cv.IMREAD_COLOR)
        return preprocess_bgr_for_eval(bgr, input_size)

    embs = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(all_paths), batch_size):
            chunk = all_paths[start : start + batch_size]
            arr = np.stack(list(pool.map(load_prep, chunk)), axis=0)
            x = torch.from_numpy(arr).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = model(x)
            y = F.normalize(y.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
            embs.append(y)
    all_embs = np.concatenate(embs, axis=0)

    gal_paths = [r["path"] for r in val_gallery]
    pos_unique = sorted({r["img_a"] for r in val_pos} | {r["img_b"] for r in val_pos})
    gal_full = gal_paths + pos_unique
    gmap = {p: i for i, p in enumerate(gal_full)}
    G = all_embs[[path_to_idx[p] for p in gal_full]]

    q_gidxs, t_gidxs = [], []
    for r in val_pos:
        ga, gb = gmap[r["img_a"]], gmap[r["img_b"]]
        q_gidxs.extend([ga, gb])
        t_gidxs.extend([gb, ga])

    Q = G[q_gidxs]
    sims = Q @ G.T
    for qi, sgi in enumerate(q_gidxs):
        sims[qi, sgi] = -1e9
    tsims = sims[np.arange(len(q_gidxs)), t_gidxs]
    ranks = (sims > tsims[:, None]).sum(axis=1) + 1

    r1 = float((ranks <= 1).mean())
    r5 = float((ranks <= 5).mean())
    r10 = float((ranks <= 10).mean())
    mAP = float((1.0 / ranks.astype(np.float64)).mean())

    pos_cos = np.sum(
        all_embs[[path_to_idx[r["img_a"]] for r in val_pos]]
        * all_embs[[path_to_idx[r["img_b"]] for r in val_pos]],
        axis=1,
    )
    sp_cos = np.sum(
        all_embs[[path_to_idx[r["img_a"]] for r in val_sp]]
        * all_embs[[path_to_idx[r["img_b"]] for r in val_sp]],
        axis=1,
    )
    y_bin = np.concatenate([np.ones(len(pos_cos)), np.zeros(len(sp_cos))])
    auc_sp = float(roc_auc_score(y_bin, np.concatenate([pos_cos, sp_cos])))

    rng = np.random.default_rng(42)
    i1 = rng.integers(0, len(gal_paths), size=4000)
    i2 = rng.integers(0, len(gal_paths), size=4000)
    m = i1 != i2
    rand_cos = np.sum(G[i1[m]] * G[i2[m]], axis=1)
    rand_p99 = float(np.quantile(rand_cos, 0.99))

    return {
        "val_r1": round(r1, 4),
        "val_r5": round(r5, 4),
        "val_r10": round(r10, 4),
        "val_mAP": round(mAP, 4),
        "val_auc_sp": round(auc_sp, 4),
        "val_pos_med": round(float(np.median(pos_cos)), 4),
        "val_sp_med": round(float(np.median(sp_cos)), 4),
        "val_rand_p99": round(rand_p99, 4),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Train Blood-native v2 Forensic-SSCD-RN50 with GradCache.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1024, help="Full GradCache batch size (panels/step; 2x views)")
    p.add_argument("--micro-batch", type=int, default=128, help="Per-forward micro-batch (panels; 2x views on GPU)")
    p.add_argument("--panels-per-paper", type=int, default=8)
    p.add_argument("--steps-stage1", type=int, default=400)
    p.add_argument("--steps-stage2", type=int, default=60)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=6e-5)
    p.add_argument("--lr-stage2-mult", type=float, default=0.30)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--bn-momentum", type=float, default=0.01)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--koleo-weight", type=float, default=0.25)
    p.add_argument("--strong-prob", type=float, default=0.72)
    p.add_argument("--real-frac", type=float, default=0.10)
    p.add_argument("--no-layerwise-decay", action="store_true")
    p.add_argument("--wise-alphas", default="0.5,0.7,0.85,1.0")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--sscd-weights-path", type=Path, default=Path("/tmp/sscd_disc_mixup.torchscript.pt"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    arch = "forensic_sscd_rn50_v2"
    input_size = 224

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Training requires a CUDA GPU!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_panels = load_jsonl(args.data_dir / "train_panels.jsonl")
    train_real = load_jsonl(args.data_dir / "train_positives.jsonl")
    splits = split_train_and_val(train_panels, train_real, seed=args.seed)
    fit_panels = splits["fit_panels"]
    fit_real = splits["fit_real"]
    val_pos = splits["val_pos"]
    val_gallery = splits["val_gallery"]
    val_sp = splits["val_sp"]
    print(
        f"[v2] Split train pool (locked eval untouched!): fit_panels={len(fit_panels)}, "
        f"fit_real={len(fit_real)} | val_pos={len(val_pos)}, val_gallery={len(val_gallery)}, "
        f"val_sp={len(val_sp)}",
        flush=True,
    )

    model = build_model(
        arch,
        input_size=input_size,
        pretrained=True,
        sscd_weights_path=args.sscd_weights_path,
    ).to(device)
    meta_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Baseline on train-split validation slice
    val_meta = evaluate_on_val_slice(model, args.data_dir, val_pos, val_gallery, val_sp, device=device)
    print(f"[v2:val] Meta SSCD baseline (alpha=0.0): {json.dumps(val_meta)}", flush=True)

    # =========================================================================
    # STAGE 1: GradCache Large-Batch Symmetric InfoNCE + KoLeo on PMC Panels
    # =========================================================================
    ds1 = PmcPanelDatasetV2(args.data_dir, fit_panels, input_size=input_size, strong_prob=args.strong_prob)
    sampler1 = PaperGroupedBatchSampler(
        fit_panels,
        batch_size=args.batch_size,
        panels_per_paper=args.panels_per_paper,
        seed=args.seed,
    )
    loader1 = DataLoader(
        ds1,
        batch_sampler=sampler1,
        num_workers=args.num_workers,
        pin_memory=False,
        prefetch_factor=1 if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
    )

    total_steps_s1 = args.steps_stage1
    warmup_s1 = max(20, int(0.08 * total_steps_s1))
    param_groups = make_layerwise_param_groups(
        model,
        args.lr_backbone,
        args.lr_head,
        args.weight_decay,
        layerwise_decay=not args.no_layerwise_decay,
    )
    base_lrs = [g["lr"] for g in param_groups]
    optimizer = torch.optim.AdamW(param_groups)

    print(
        f"[v2:S1] B={args.batch_size} ({args.batch_size*2} views, micro={args.micro_batch}), "
        f"panels/paper={args.panels_per_paper}, steps={total_steps_s1}, "
        f"lr_bb={args.lr_backbone:.1e}, lr_head={args.lr_head:.1e}, koleo={args.koleo_weight}, "
        f"wd={args.weight_decay:.1e}, bn_mom={args.bn_momentum}",
        flush=True,
    )

    t0 = time.monotonic()
    global_step = 0
    epoch = 0
    running = collections.defaultdict(float)
    running_n = 0
    model.train()

    while global_step < total_steps_s1:
        sampler1.set_epoch(epoch)
        epoch += 1
        for v1, v2, pids in loader1:
            if global_step >= total_steps_s1:
                break
            mult = cosine_lr(global_step, total_steps_s1, warmup_s1, min_mult=0.05)
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * mult

            stats = gradcache_step(
                model,
                optimizer,
                v1,
                v2,
                pids,
                micro_batch=args.micro_batch,
                tau=args.tau,
                koleo_weight=args.koleo_weight,
                bn_momentum=args.bn_momentum,
                device=device,
            )
            for k, v in stats.items():
                running[k] += v
            running_n += 1
            global_step += 1

            if global_step % 25 == 0 or global_step == total_steps_s1:
                elapsed = time.monotonic() - t0
                avg = {k: running[k] / running_n for k in running}
                sps = global_step / max(elapsed, 1e-3)
                print(
                    f"[v2:S1] step {global_step}/{total_steps_s1} (ep {epoch}) | "
                    f"loss={avg['loss']:.4f} nce={avg['nce']:.4f} kl={avg['koleo']:.4f} | "
                    f"pos={avg['pos_cos']:.3f} sp={avg['sp_med']:.3f} rp99={avg['rand_p99']:.3f} "
                    f"hneg={avg['hard_neg_cos']:.3f} bR1={avg['batch_r1']:.3f} | "
                    f"{sps:.2f} step/s ({elapsed/60:.1f}m)",
                    flush=True,
                )
                running.clear()
                running_n = 0

    s1_elapsed = time.monotonic() - t0
    recalibrate_bn_stats(model, args.data_dir, fit_panels, device=device)
    s1_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_s1 = evaluate_on_val_slice(model, args.data_dir, val_pos, val_gallery, val_sp, device=device)
    print(f"[v2:val] Stage 1 ({s1_elapsed/60:.1f}m): {json.dumps(val_s1)}", flush=True)
    save_ckpt(
        out_dir / f"{arch}_stage1.pt",
        model,
        arch,
        input_size,
        {"stage": "stage1", "steps": global_step, "elapsed_sec": round(s1_elapsed, 1), "val": val_s1},
    )
    del loader1, ds1, sampler1
    import gc
    gc.collect()

    # =========================================================================
    # STAGE 2: Gentle Real-Pair Polish Mixed with 90% Paper-Grouped PMC Panels
    # =========================================================================
    s2_elapsed = 0.0
    s2_sd = s1_sd
    val_s2 = val_s1
    if args.steps_stage2 > 0 and len(fit_real) > 0:
        t1 = time.monotonic()
        ds2 = MixedRealAndPmcDatasetV2(
            args.data_dir,
            fit_real,
            fit_panels,
            input_size=input_size,
            n_steps=args.steps_stage2,
            batch_size=args.batch_size,
            panels_per_paper=args.panels_per_paper,
            real_frac=args.real_frac,
            strong_prob=args.strong_prob,
            seed=args.seed + 777,
        )
        loader2 = DataLoader(
            ds2,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=False,
            prefetch_factor=1 if args.num_workers > 0 else None,
        )
        pg2 = make_layerwise_param_groups(
            model,
            args.lr_backbone * args.lr_stage2_mult,
            args.lr_head * args.lr_stage2_mult,
            args.weight_decay,
            layerwise_decay=not args.no_layerwise_decay,
        )
        base_lrs2 = [g["lr"] for g in pg2]
        opt2 = torch.optim.AdamW(pg2)
        warmup_s2 = max(8, int(0.15 * args.steps_stage2))

        model.train()
        running.clear()
        running_n = 0
        s2_step = 0
        for v1, v2, pids in loader2:
            mult = cosine_lr(s2_step, args.steps_stage2, warmup_s2, min_mult=0.05)
            for pg, blr in zip(opt2.param_groups, base_lrs2):
                pg["lr"] = blr * mult
            stats = gradcache_step(
                model,
                opt2,
                v1,
                v2,
                pids,
                micro_batch=args.micro_batch,
                tau=args.tau,
                koleo_weight=args.koleo_weight,
                bn_momentum=args.bn_momentum,
                device=device,
            )
            for k, v in stats.items():
                running[k] += v
            running_n += 1
            s2_step += 1
            if s2_step % 15 == 0 or s2_step == args.steps_stage2:
                elapsed = time.monotonic() - t1
                avg = {k: running[k] / running_n for k in running}
                print(
                    f"[v2:S2] step {s2_step}/{args.steps_stage2} | "
                    f"loss={avg['loss']:.4f} nce={avg['nce']:.4f} kl={avg['koleo']:.4f} | "
                    f"pos={avg['pos_cos']:.3f} sp={avg['sp_med']:.3f} rp99={avg['rand_p99']:.3f} "
                    f"bR1={avg['batch_r1']:.3f} ({elapsed/60:.1f}m)",
                    flush=True,
                )
                running.clear()
                running_n = 0

        s2_elapsed = time.monotonic() - t1
        recalibrate_bn_stats(model, args.data_dir, fit_panels, device=device)
        s2_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val_s2 = evaluate_on_val_slice(model, args.data_dir, val_pos, val_gallery, val_sp, device=device)
        print(f"[v2:val] Stage 2 ({s2_elapsed/60:.1f}m): {json.dumps(val_s2)}", flush=True)
        save_ckpt(
            out_dir / f"{arch}_stage2.pt",
            model,
            arch,
            input_size,
            {
                "stage": "stage2",
                "s1_steps": global_step,
                "s2_steps": s2_step,
                "total_elapsed_sec": round(s1_elapsed + s2_elapsed, 1),
                "val": val_s2,
            },
        )

    # =========================================================================
    # WiSE-FT WEIGHT-SPACE INTERPOLATION SWEEP (with exact BN recalibration)
    # =========================================================================
    alphas = [float(x.strip()) for x in args.wise_alphas.split(",") if x.strip()]
    wise_results: list[dict[str, Any]] = []
    # Sweep S2 weights across alphas (and also save alpha ckpts so locked eval can report full honest sweep!)
    for alpha in alphas:
        if abs(alpha - 1.0) < 1e-6:
            model.load_state_dict(s2_sd, strict=True)
            v_res = val_s2
        else:
            interp_sd = wise_ft_interpolate(meta_sd, s2_sd, alpha)
            model.load_state_dict(interp_sd, strict=True)
            recalibrate_bn_stats(model, args.data_dir, fit_panels, device=device)
            v_res = evaluate_on_val_slice(model, args.data_dir, val_pos, val_gallery, val_sp, device=device)

        tag = f"a{int(round(alpha * 100)):03d}"
        ckpt_path = out_dir / f"{arch}_s2_wise_{tag}.pt"
        save_ckpt(
            ckpt_path,
            model,
            arch,
            input_size,
            {
                "stage": "stage2_wise_ft",
                "alpha": alpha,
                "val": v_res,
                "total_elapsed_sec": round(s1_elapsed + s2_elapsed, 1),
            },
        )
        entry = {"stage": "s2", "alpha": alpha, "ckpt": ckpt_path.name, **v_res}
        wise_results.append(entry)
        print(f"[v2:wise-val] S2 alpha={alpha:.2f}: {json.dumps(v_res)}", flush=True)

    # Pick best alpha strictly on train-split validation slice:
    # must satisfy val_rand_p99 <= 0.30 (if any does), maximizing val_r1 + 0.5*val_mAP + 1.0*val_auc_sp
    def val_score(e: dict[str, Any]) -> tuple[int, float]:
        ok_cal = 1 if e["val_rand_p99"] <= 0.30 else 0
        beats_meta = 1 if (e["val_r1"] >= val_meta["val_r1"] and e["val_auc_sp"] > val_meta["val_auc_sp"]) else 0
        score = e["val_r1"] + 0.5 * e["val_mAP"] + 1.0 * e["val_auc_sp"]
        return (ok_cal * 2 + beats_meta, score)

    best_entry = max(wise_results, key=val_score)
    best_src = out_dir / best_entry["ckpt"]
    best_dst = out_dir / f"{arch}_best_val.pt"
    best_dst.write_bytes(best_src.read_bytes())

    summary = {
        "arch": arch,
        "config": vars(args) | {"data_dir": str(args.data_dir), "out_dir": str(args.out_dir), "sscd_weights_path": str(args.sscd_weights_path)},
        "train_elapsed_sec": round(s1_elapsed + s2_elapsed, 1),
        "val_meta_baseline": val_meta,
        "val_stage1": val_s1,
        "val_stage2": val_s2,
        "wise_sweep_val": wise_results,
        "selected_by_val": best_entry,
    }
    (out_dir / "val_sweep.json").write_text(json.dumps(summary, indent=2))
    print(f"[v2] Selected by train-split val -> {best_entry['ckpt']} (alpha={best_entry['alpha']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
