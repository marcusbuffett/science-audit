#!/usr/bin/env python3
"""Train custom 512-D Forensic Copy-Detection Embedding Models (SSCD-Sci).

Training recipe:
  - Objective: Symmetric InfoNCE (tau=0.05) + KoLeo differential entropy regularizer
    (lambda=0.05) to maximize retrieval sharpness and embedding-space uniformity.
  - Hard-negative batching: PaperGroupedBatchSampler packs K=4 distinct panels from
    each of M papers into the same minibatch (e.g., B=128..192 panels -> 256..384 views),
    forcing InfoNCE to push apart different panels from the same microscope/stain/experiment!
  - Two-stage curriculum:
      Stage 1: Self-supervised forensic training on 80k+ PMC panels with full scientific
               attack augmentations (0-360° inscribed rotation, flips, partial crops,
               aspect stretch, channel swap/recolor/inversion, blur/JPEG/noise, synthetic labels).
      Stage 2: Real-pair supervised polish mixing train_positives (disjoint from eval!)
               with in-paper hard-negative PMC panels at low cosine-decayed LR.
"""

from __future__ import annotations

import argparse
import collections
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
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "forensic_embeddings") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "forensic_embeddings"))

from augmentations import ForensicPairAugmenter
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


class PmcPanelDataset(Dataset):
    def __init__(self, data_dir: Path, records: list[dict[str, Any]], input_size: int = 224, strong_prob: float = 0.85):
        self.data_dir = data_dir
        self.records = records
        self.aug = ForensicPairAugmenter(input_size=input_size, strong_prob=strong_prob)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        rgb = read_rgb(self.data_dir / rec["path"])
        return self.aug(rgb)


class PaperGroupedBatchSampler(Sampler[list[int]]):
    """Packs multiple panels from the same paper into each batch as in-paper hard negatives.

    Each batch selects `papers_per_batch` papers and draws up to `panels_per_paper` distinct
    panels from each, filling remainder slots from multi-panel or single-panel papers so every
    batch has exact size `batch_size`.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        batch_size: int,
        panels_per_paper: int = 4,
        seed: int = 42,
    ):
        self.batch_size = int(batch_size)
        self.panels_per_paper = max(2, int(panels_per_paper))
        self.seed = int(seed)
        self.epoch = 0

        by_paper: dict[str, list[int]] = collections.defaultdict(list)
        for idx, rec in enumerate(records):
            by_paper[rec["paper_hash"]].append(idx)
        self.paper_groups: list[list[int]] = list(by_paper.values())
        self.total_samples = len(records)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.total_samples // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch * 9973)
        # Split each paper's indices into chunks of size `panels_per_paper` so panels from
        # the same paper stay adjacent in the shuffled stream of chunks!
        chunks: list[list[int]] = []
        for idxs in self.paper_groups:
            local = list(idxs)
            rng.shuffle(local)
            for i in range(0, len(local), self.panels_per_paper):
                chunks.append(local[i : i + self.panels_per_paper])
        rng.shuffle(chunks)

        flat: list[int] = []
        for ch in chunks:
            flat.extend(ch)

        n_batches = len(flat) // self.batch_size
        for b in range(n_batches):
            yield flat[b * self.batch_size : (b + 1) * self.batch_size]


class MixedRealAndPmcDataset(Dataset):
    """Stage 2 polish dataset: pairs from verified train_positives + hard-negative PMC panels."""

    def __init__(
        self,
        data_dir: Path,
        real_pairs: list[dict[str, Any]],
        pmc_records: list[dict[str, Any]],
        input_size: int = 224,
        n_steps: int = 400,
        batch_size: int = 128,
        real_frac: float = 0.25,
        seed: int = 123,
    ):
        self.data_dir = data_dir
        self.real_pairs = real_pairs
        self.pmc_records = pmc_records
        self.aug = ForensicPairAugmenter(input_size=input_size, strong_prob=0.85)
        self.batch_size = int(batch_size)
        self.n_real_per_batch = max(8, int(round(batch_size * real_frac)))
        self.n_pmc_per_batch = batch_size - self.n_real_per_batch

        # Pre-plan deterministic paper-grouped PMC batches + shuffled real-pair batches
        rng = random.Random(seed)
        by_paper: dict[str, list[int]] = collections.defaultdict(list)
        for idx, rec in enumerate(pmc_records):
            by_paper[rec["paper_hash"]].append(idx)
        chunks: list[list[int]] = []
        for idxs in by_paper.values():
            local = list(idxs)
            rng.shuffle(local)
            for i in range(0, len(local), 4):
                chunks.append(local[i : i + 4])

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
            # Emit batch items: real pairs first, then paper-grouped PMC panels
            for _ in range(self.n_real_per_batch):
                self.plan.append(("real", real_pool.pop()))
            for _ in range(self.n_pmc_per_batch):
                self.plan.append(("pmc", pmc_pool.pop()))

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        kind, item_idx = self.plan[idx]
        if kind == "real":
            rec = self.real_pairs[item_idx]
            ra = read_rgb(self.data_dir / rec["img_a"])
            rb = read_rgb(self.data_dir / rec["img_b"])
            return self.aug.transform_real_pair(ra, rb)
        rec = self.pmc_records[item_idx]
        rgb = read_rgb(self.data_dir / rec["path"])
        return self.aug(rgb)


class EmbeddingQueue:
    """Cross-Batch Memory Bank (XBM) ring buffer of detached L2-normalized embeddings."""

    def __init__(self, capacity: int, dim: int, device: str):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.buf = torch.zeros(self.capacity, self.dim, device=device, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    def get(self) -> torch.Tensor | None:
        if self.size == 0 or self.capacity <= 0:
            return None
        return self.buf[: self.size]

    @torch.no_grad()
    def enqueue(self, z: torch.Tensor) -> None:
        if self.capacity <= 0:
            return
        z = F.normalize(z.detach().float(), p=2, dim=-1)
        n = z.shape[0]
        if n >= self.capacity:
            self.buf.copy_(z[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.buf[self.ptr : end].copy_(z)
        else:
            first = self.capacity - self.ptr
            self.buf[self.ptr :].copy_(z[:first])
            self.buf[: n - first].copy_(z[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)


def sscd_infonce_koleo_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    tau: float = 0.05,
    koleo_weight: float = 0.05,
    queue_embs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric InfoNCE over 2B views (+ optional XBM negative queue) + KoLeo entropy loss.

    z1, z2: [B, D] L2-normalized float32 embeddings.
    queue_embs: optional [Q, D] detached L2-normalized negative embeddings from recent steps.
    """
    z1 = F.normalize(z1.float(), p=2, dim=-1)
    z2 = F.normalize(z2.float(), p=2, dim=-1)
    B = z1.shape[0]
    Z = torch.cat([z1, z2], dim=0)  # [2B, D]

    # Full 2B x 2B in-batch cosine similarity matrix
    sim_bb = Z @ Z.T  # [2B, 2B]
    mask_self = torch.eye(2 * B, device=Z.device, dtype=torch.bool)
    logits_bb = (sim_bb / tau).masked_fill(mask_self, -1e9)

    if queue_embs is not None and queue_embs.shape[0] > 0:
        sim_q = Z @ queue_embs.T  # [2B, Q]
        logits = torch.cat([logits_bb, sim_q / tau], dim=1)
    else:
        sim_q = None
        logits = logits_bb

    # Positive targets: i <-> i + B (always in first 2B columns)
    targets = torch.cat([
        torch.arange(B, 2 * B, device=Z.device),
        torch.arange(0, B, device=Z.device),
    ])
    loss_nce = F.cross_entropy(logits, targets)

    # KoLeo differential entropy regularizer on non-matching pairs (exclude self AND positive partner!)
    mask_self_and_pos = mask_self.clone()
    idx_b = torch.arange(B, device=Z.device)
    mask_self_and_pos[idx_b, idx_b + B] = True
    mask_self_and_pos[idx_b + B, idx_b] = True

    sim_neg = sim_bb.masked_fill(mask_self_and_pos, -2.0)
    if sim_q is not None:
        sim_neg_all = torch.cat([sim_neg, sim_q], dim=1)
    else:
        sim_neg_all = sim_neg
    max_neg_cos, _ = sim_neg_all.max(dim=1)  # closest non-partner neighbor across batch + queue!
    min_dist = torch.sqrt(torch.clamp(2.0 - 2.0 * max_neg_cos, min=1e-6))
    loss_koleo = -torch.log(min_dist + 1e-4).mean()

    total = loss_nce + koleo_weight * loss_koleo

    with torch.no_grad():
        pos_cos = (z1 * z2).sum(dim=-1).mean().item()
        hard_neg_cos = max_neg_cos.mean().item()
        top1_acc = (logits.argmax(dim=1) == targets).float().mean().item()

    return total, {
        "loss": float(total.item()),
        "nce": float(loss_nce.item()),
        "koleo": float(loss_koleo.item()),
        "pos_cos": pos_cos,
        "hard_neg_cos": hard_neg_cos,
        "batch_r1": top1_acc,
    }


def make_param_groups(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float) -> list[dict[str, Any]]:
    head_decay, head_nodecay = [], []
    bb_decay, bb_nodecay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith(("head.", "patch_gem.", "gem."))
        no_wd = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "pos_embed" in name
        if is_head:
            (head_nodecay if no_wd else head_decay).append(param)
        else:
            (bb_nodecay if no_wd else bb_decay).append(param)
    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay})
    if bb_nodecay:
        groups.append({"params": bb_nodecay, "lr": lr_backbone, "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "lr": lr_head, "weight_decay": weight_decay})
    if head_nodecay:
        groups.append({"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0})
    return groups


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
            "model_state_dict": model.state_dict(),
            "meta": meta,
        },
        str(path),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Train custom 512-D Forensic Embedding Model (SSCD-Sci).")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arch", choices=["forensic_dinov2_small", "forensic_dinov2_base", "forensic_sscd_rn50"], required=True)
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128, help="Number of panels per step (2x views per step)")
    p.add_argument("--panels-per-paper", type=int, default=4)
    p.add_argument("--epochs-stage1", type=int, default=8)
    p.add_argument("--max-steps-stage1", type=int, default=4000)
    p.add_argument("--steps-stage2", type=int, default=450)
    p.add_argument("--lr-backbone", type=float, default=5e-5)
    p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--lr-stage2-mult", type=float, default=0.35)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--koleo-weight", type=float, default=0.05)
    p.add_argument("--queue-size", type=int, default=0, help="Cross-batch memory bank (XBM) negative queue size (e.g. 4096)")
    p.add_argument("--queue-warmup-steps", type=int, default=150)
    p.add_argument("--strong-prob", type=float, default=0.85)
    p.add_argument("--real-frac", type=float, default=0.25)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--sscd-weights-path", type=Path, default=Path("/tmp/sscd_disc_mixup.torchscript.pt"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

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
    print(
        f"[train:{args.arch}] Loaded {len(train_panels)} PMC train panels + "
        f"{len(train_real)} verified real train pairs (eval strictly untouched!)",
        flush=True,
    )

    model = build_model(
        args.arch,
        input_size=args.input_size,
        pretrained=True,
        sscd_weights_path=args.sscd_weights_path,
        grad_checkpointing=args.grad_checkpointing,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[train:{args.arch}] Model built: {n_params:.2f}M params", flush=True)

    # =========================================================================
    # STAGE 1: Self-Supervised Forensic Pretraining on PMC Panels (Paper-Grouped)
    # =========================================================================
    ds1 = PmcPanelDataset(args.data_dir, train_panels, input_size=args.input_size, strong_prob=args.strong_prob)
    sampler1 = PaperGroupedBatchSampler(
        train_panels,
        batch_size=args.batch_size,
        panels_per_paper=args.panels_per_paper,
        seed=args.seed,
    )
    loader1 = DataLoader(
        ds1,
        batch_sampler=sampler1,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    steps_per_epoch = len(sampler1)
    total_steps_s1 = min(args.max_steps_stage1, steps_per_epoch * args.epochs_stage1)
    warmup_s1 = max(100, int(0.06 * total_steps_s1))
    queue = EmbeddingQueue(args.queue_size, dim=512, device=device)
    print(
        f"[train:{args.arch}] Stage 1: batch_size={args.batch_size} ({args.batch_size*2} views/step), "
        f"queue={args.queue_size} (warmup={args.queue_warmup_steps}), koleo={args.koleo_weight}, "
        f"strong_prob={args.strong_prob}, steps_per_epoch={steps_per_epoch}, total_steps={total_steps_s1}",
        flush=True,
    )

    param_groups = make_param_groups(model, args.lr_backbone, args.lr_head, args.weight_decay)
    base_lrs = [g["lr"] for g in param_groups]
    optimizer = torch.optim.AdamW(param_groups)

    t0 = time.monotonic()
    global_step = 0
    model.train()
    running = collections.defaultdict(float)
    running_n = 0

    for epoch in range(args.epochs_stage1):
        if global_step >= total_steps_s1:
            break
        sampler1.set_epoch(epoch)
        for v1, v2 in loader1:
            if global_step >= total_steps_s1:
                break
            mult = cosine_lr(global_step, total_steps_s1, warmup_s1, min_mult=0.05)
            for pg, blr in zip(optimizer.param_groups, base_lrs):
                pg["lr"] = blr * mult

            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            both = torch.cat([v1, v2], dim=0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_both = model(both)
            z1, z2 = z_both.chunk(2, dim=0)
            q_embs = queue.get() if global_step >= args.queue_warmup_steps else None
            loss, stats = sscd_infonce_koleo_loss(
                z1, z2, tau=args.tau, koleo_weight=args.koleo_weight, queue_embs=q_embs
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            if args.queue_size > 0 and global_step >= max(0, args.queue_warmup_steps - 32):
                # Enqueue clean-ish v1 embeddings (1 per panel) so queue holds distinct gallery distractors
                queue.enqueue(z1)

            for k, v in stats.items():
                running[k] += v
            running_n += 1
            global_step += 1

            if global_step % 100 == 0 or global_step == total_steps_s1:
                elapsed = time.monotonic() - t0
                avg = {k: round(running[k] / running_n, 4) for k in running}
                sps = global_step / max(elapsed, 1e-3)
                print(
                    f"[S1:{args.arch}] step {global_step}/{total_steps_s1} (ep {epoch+1}) | "
                    f"loss={avg['loss']:.4f} nce={avg['nce']:.4f} koleo={avg['koleo']:.4f} | "
                    f"pos={avg['pos_cos']:.3f} hneg={avg['hard_neg_cos']:.3f} bR1={avg['batch_r1']:.3f} | "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} | {sps:.2f} step/s ({elapsed/60:.1f}m)",
                    flush=True,
                )
                running.clear()
                running_n = 0

    s1_elapsed = time.monotonic() - t0
    s1_ckpt = out_dir / f"{args.arch}_stage1.pt"
    save_ckpt(
        s1_ckpt,
        model,
        args.arch,
        args.input_size,
        {"stage": "stage1", "steps": global_step, "elapsed_sec": round(s1_elapsed, 1)},
    )
    print(f"[train:{args.arch}] Saved Stage 1 checkpoint -> {s1_ckpt} ({s1_elapsed/60:.1f} min)", flush=True)

    # =========================================================================
    # STAGE 2: Real-Pair Supervised Polish (Train Positives + Paper-Grouped PMC Negatives)
    # =========================================================================
    if args.steps_stage2 > 0 and len(train_real) > 0:
        t1 = time.monotonic()
        ds2 = MixedRealAndPmcDataset(
            args.data_dir,
            train_real,
            train_panels,
            input_size=args.input_size,
            n_steps=args.steps_stage2,
            batch_size=args.batch_size,
            real_frac=args.real_frac,
            seed=args.seed + 777,
        )
        ds2.aug = ForensicPairAugmenter(input_size=args.input_size, strong_prob=args.strong_prob)
        loader2 = DataLoader(
            ds2,
            batch_size=args.batch_size,
            shuffle=False,  # plan is already batch-structured (real pairs + paper-grouped PMC)
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        pg2 = make_param_groups(
            model,
            args.lr_backbone * args.lr_stage2_mult,
            args.lr_head * args.lr_stage2_mult,
            args.weight_decay,
        )
        base_lrs2 = [g["lr"] for g in pg2]
        opt2 = torch.optim.AdamW(pg2)
        warmup_s2 = max(25, int(0.10 * args.steps_stage2))

        model.train()
        running.clear()
        running_n = 0
        s2_step = 0
        n_real_in_batch = ds2.n_real_per_batch
        for v1, v2 in loader2:
            mult = cosine_lr(s2_step, args.steps_stage2, warmup_s2, min_mult=0.05)
            for pg, blr in zip(opt2.param_groups, base_lrs2):
                pg["lr"] = blr * mult

            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            both = torch.cat([v1, v2], dim=0)

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_both = model(both)
            z1, z2 = z_both.chunk(2, dim=0)
            q_embs = queue.get() if args.queue_size > 0 else None
            loss, stats = sscd_infonce_koleo_loss(
                z1, z2, tau=args.tau, koleo_weight=args.koleo_weight, queue_embs=q_embs
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            # Enqueue ONLY PMC negatives (exclude real_pairs slice so we never push a real pair into the negative queue!)
            if args.queue_size > 0 and n_real_in_batch < z1.shape[0]:
                queue.enqueue(z1[n_real_in_batch:])

            for k, v in stats.items():
                running[k] += v
            running_n += 1
            s2_step += 1

            if s2_step % 50 == 0 or s2_step == args.steps_stage2:
                elapsed = time.monotonic() - t1
                avg = {k: round(running[k] / running_n, 4) for k in running}
                print(
                    f"[S2:{args.arch}] step {s2_step}/{args.steps_stage2} | "
                    f"loss={avg['loss']:.4f} nce={avg['nce']:.4f} koleo={avg['koleo']:.4f} | "
                    f"pos={avg['pos_cos']:.3f} hneg={avg['hard_neg_cos']:.3f} bR1={avg['batch_r1']:.3f} | "
                    f"({elapsed/60:.1f}m)",
                    flush=True,
                )
                running.clear()
                running_n = 0

        s2_elapsed = time.monotonic() - t1
        s2_ckpt = out_dir / f"{args.arch}_stage2.pt"
        save_ckpt(
            s2_ckpt,
            model,
            args.arch,
            args.input_size,
            {
                "stage": "stage2",
                "s1_steps": global_step,
                "s2_steps": s2_step,
                "total_elapsed_sec": round(s1_elapsed + s2_elapsed, 1),
            },
        )
        print(f"[train:{args.arch}] Saved Stage 2 checkpoint -> {s2_ckpt} ({s2_elapsed/60:.1f} min)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
