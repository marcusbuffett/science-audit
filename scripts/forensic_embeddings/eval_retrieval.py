#!/usr/bin/env python3
"""Locked Scientific Image Forensics Retrieval Benchmark Harness.

Evaluates baselines and trained 512-D forensic embedders identically on the
locked paper-disjoint eval set (`forensic-img-eval-v1`):
  - Overall bidirectional retrieval over 10,000+ real distractor panels:
      Recall@1, Recall@5, Recall@10, Recall@50, mAP (MRR)
  - Per-transform / modality slice Recall@10 (and Recall@1)
  - Hard-Negative ROC-AUC:
      * confirmed positives vs dismissed hard negatives
      * confirmed positives vs same-paper / same-figure negatives
      * confirmed positives vs combined hard negatives (+ TPR@1%FPR)
  - CPU ONNX latency benchmark (ms/panel, threads=1, batch=1 & batch=16)
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts" / "forensic_embeddings")):
    if p not in sys.path:
        sys.path.insert(0, p)

from augmentations import IMAGENET_MEAN, IMAGENET_STD, preprocess_bgr_for_eval
from models import build_model


def _d4_views_self_contained(bgr: np.ndarray) -> list[np.ndarray]:
    """8 dihedral D4 symmetry views (4 rotations x original/horizontal-flip)."""
    views: list[np.ndarray] = []
    for base in (bgr, np.ascontiguousarray(bgr[:, ::-1])):
        for k in range(4):
            views.append(base if k == 0 else np.ascontiguousarray(np.rot90(base, k)))
    return views


def _normalize_luminance_clahe_self_contained(bgr: np.ndarray) -> np.ndarray:
    """HSV-V CLAHE grayscale matching the legacy production DINOv2 preprocessor."""
    if bgr.ndim == 2:
        gray = bgr
    else:
        hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
        gray = hsv[:, :, 2]
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_bgr(data_dir: Path, rel_path: str) -> np.ndarray:
    img = cv.imread(str(data_dir / rel_path), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {data_dir / rel_path}")
    return img


def make_d4_views_bgr(bgr: np.ndarray) -> list[np.ndarray]:
    return _d4_views_self_contained(bgr)


def make_d4_clahe_views_bgr(bgr: np.ndarray) -> list[np.ndarray]:
    """Exact HSV-V CLAHE grayscale + 8 D4 views."""
    gray = _normalize_luminance_clahe_self_contained(bgr)
    views = []
    for base in (gray, np.ascontiguousarray(gray[:, ::-1])):
        for k in range(4):
            v = base if k == 0 else np.ascontiguousarray(np.rot90(base, k))
            views.append(cv.cvtColor(v, cv.COLOR_GRAY2BGR))
    return views


class TorchEncoder:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str = "cuda",
        input_size: int = 224,
        batch_size: int = 128,
        mode: str = "1view",  # '1view' | 'd4_rgb' | 'd4_clahe'
        amp: bool = True,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.input_size = int(input_size)
        self.batch_size = int(batch_size)
        self.mode = mode
        self.amp = amp and device.startswith("cuda")

    @torch.no_grad()
    def _forward_batch(self, arr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(arr).to(self.device, non_blocking=True)
        if self.amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.model(t)
        else:
            out = self.model(t)
        out = F.normalize(out.float(), p=2, dim=-1)
        return out.cpu().numpy().astype(np.float32)

    def encode_paths(self, data_dir: Path, rel_paths: list[str]) -> np.ndarray:
        from concurrent.futures import ThreadPoolExecutor

        n = len(rel_paths)
        if self.mode == "1view":
            embs = []
            with ThreadPoolExecutor(max_workers=6) as pool:
                for start in range(0, n, self.batch_size):
                    chunk = rel_paths[start : start + self.batch_size]
                    tensors = list(pool.map(lambda p: preprocess_bgr_for_eval(load_bgr(data_dir, p), self.input_size), chunk))
                    batch = np.stack(tensors, axis=0)
                    embs.append(self._forward_batch(batch))
            return np.concatenate(embs, axis=0)

        # D4 8-symmetry mean-pooled + L2-renorm
        per_img_bs = max(1, self.batch_size // 8)
        embs = []
        view_fn = make_d4_clahe_views_bgr if self.mode == "d4_clahe" else make_d4_views_bgr

        def prep_d4(p: str) -> list[np.ndarray]:
            bgr = load_bgr(data_dir, p)
            return [preprocess_bgr_for_eval(v, self.input_size) for v in view_fn(bgr)]

        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0, n, per_img_bs):
                chunk = rel_paths[start : start + per_img_bs]
                nested = list(pool.map(prep_d4, chunk))
                flat = [t for sub in nested for t in sub]
                batch = np.stack(flat, axis=0)
                v_embs = self._forward_batch(batch).reshape(len(chunk), 8, -1)
                pooled = v_embs.mean(axis=1)
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                embs.append(pooled.astype(np.float32))
        return np.concatenate(embs, axis=0)


class OnnxEncoder:
    def __init__(
        self,
        onnx_path: str | Path,
        *,
        input_size: int = 224,
        batch_size: int = 64,
        mode: str = "1view",
        providers: list[str] | None = None,
        num_threads: int = 4,
    ):
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(self.onnx_path), opts, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        if inp.shape and isinstance(inp.shape[-1], int) and inp.shape[-1] > 0:
            input_size = int(inp.shape[-1])
        self.input_size = int(input_size)
        self.batch_size = int(batch_size)
        self.mode = mode

    def _forward_batch(self, arr: np.ndarray) -> np.ndarray:
        out = np.asarray(self.sess.run(None, {self.input_name: arr})[0], dtype=np.float32)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out

    def encode_paths(self, data_dir: Path, rel_paths: list[str]) -> np.ndarray:
        n = len(rel_paths)
        if self.mode == "1view":
            embs = []
            for start in range(0, n, self.batch_size):
                chunk = rel_paths[start : start + self.batch_size]
                batch = np.stack(
                    [preprocess_bgr_for_eval(load_bgr(data_dir, p), self.input_size) for p in chunk],
                    axis=0,
                )
                embs.append(self._forward_batch(batch))
            return np.concatenate(embs, axis=0)

        per_img_bs = max(1, self.batch_size // 8)
        embs = []
        view_fn = make_d4_clahe_views_bgr if self.mode == "d4_clahe" else make_d4_views_bgr
        for start in range(0, n, per_img_bs):
            chunk = rel_paths[start : start + per_img_bs]
            flat = []
            for p in chunk:
                bgr = load_bgr(data_dir, p)
                for v in view_fn(bgr):
                    flat.append(preprocess_bgr_for_eval(v, self.input_size))
            batch = np.stack(flat, axis=0)
            v_embs = self._forward_batch(batch).reshape(len(chunk), 8, -1)
            pooled = v_embs.mean(axis=1)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            embs.append(pooled.astype(np.float32))
        return np.concatenate(embs, axis=0)


class TimmRawDinov2(torch.nn.Module):
    def __init__(self, name: str, input_size: int = 224):
        super().__init__()
        import timm

        self.model = timm.create_model(name, pretrained=True, num_classes=0, img_size=input_size, dynamic_img_size=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model(x), p=2, dim=-1)


def benchmark_onnx_cpu_latency(
    onnx_path: str | Path,
    *,
    input_size: int = 224,
    num_threads: int = 1,
    n_warmup: int = 5,
    n_iters_b1: int = 40,
    n_iters_b16: int = 8,
) -> dict[str, float]:
    """Measure CPU ONNX inference latency in ms/panel matching panel_index.py (threads=1)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    in_name = inp.name
    if inp.shape and isinstance(inp.shape[-1], int) and inp.shape[-1] > 0:
        input_size = int(inp.shape[-1])

    rng = np.random.default_rng(123)
    x1 = rng.normal(0.0, 1.0, size=(1, 3, input_size, input_size)).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {in_name: x1})
    t0 = time.perf_counter()
    for _ in range(n_iters_b1):
        sess.run(None, {in_name: x1})
    ms_b1 = (time.perf_counter() - t0) * 1000.0 / n_iters_b1

    # Check if dynamic batch is supported
    batch_dim = inp.shape[0] if inp.shape else None
    dynamic = not isinstance(batch_dim, int) or batch_dim != 1
    ms_b16 = ms_b1
    if dynamic:
        x16 = rng.normal(0.0, 1.0, size=(16, 3, input_size, input_size)).astype(np.float32)
        for _ in range(2):
            sess.run(None, {in_name: x16})
        t0 = time.perf_counter()
        for _ in range(n_iters_b16):
            sess.run(None, {in_name: x16})
        ms_b16 = (time.perf_counter() - t0) * 1000.0 / (n_iters_b16 * 16)

    return {
        "cpu_ms_per_panel_b1_t1": round(ms_b1, 2),
        "cpu_ms_per_panel_b16_t1": round(ms_b16, 2),
    }


def evaluate_embeddings(
    data_dir: Path,
    eval_pos: list[dict[str, Any]],
    eval_dismissed: list[dict[str, Any]],
    eval_same_paper: list[dict[str, Any]],
    eval_gallery: list[dict[str, Any]],
    encode_fn: Callable[[list[str]], np.ndarray],
    model_label: str,
) -> dict[str, Any]:
    """Run exact locked retrieval & hard-negative AUC metrics."""
    t0 = time.monotonic()

    # Collect unique image paths once so every image is encoded at most once!
    all_paths_set: set[str] = set()
    for r in eval_pos:
        all_paths_set.add(r["img_a"])
        all_paths_set.add(r["img_b"])
    for r in eval_dismissed:
        all_paths_set.add(r["img_a"])
        all_paths_set.add(r["img_b"])
    for r in eval_same_paper:
        all_paths_set.add(r["img_a"])
        all_paths_set.add(r["img_b"])
    for r in eval_gallery:
        all_paths_set.add(r["path"])

    all_paths = sorted(all_paths_set)
    path_to_idx = {p: i for i, p in enumerate(all_paths)}

    print(f"[eval:{model_label}] Encoding {len(all_paths)} unique eval images...", flush=True)
    all_embs = encode_fn(all_paths)
    embed_dim = int(all_embs.shape[1])
    # Ensure exact unit L2 norm in float32
    all_embs = all_embs.astype(np.float32)
    all_embs /= np.maximum(np.linalg.norm(all_embs, axis=1, keepdims=True), 1e-12)
    encode_sec = time.monotonic() - t0

    # Build locked gallery: 10,000 PMC distractors + all unique eval positive images
    gallery_paths = [r["path"] for r in eval_gallery]
    pos_unique_paths = sorted({r["img_a"] for r in eval_pos} | {r["img_b"] for r in eval_pos})
    gallery_full_paths = gallery_paths + pos_unique_paths
    gallery_path_to_gidx = {p: i for i, p in enumerate(gallery_full_paths)}
    G = all_embs[[path_to_idx[p] for p in gallery_full_paths]]  # [M, D]

    # Build bidirectional queries: for each eval positive pair (a, b), query a -> target b AND query b -> target a
    q_gidxs: list[int] = []
    t_gidxs: list[int] = []
    q_slices: list[list[str]] = []
    for r in eval_pos:
        ga = gallery_path_to_gidx[r["img_a"]]
        gb = gallery_path_to_gidx[r["img_b"]]
        sl = r["slices"]
        q_gidxs.append(ga)
        t_gidxs.append(gb)
        q_slices.append(sl)
        q_gidxs.append(gb)
        t_gidxs.append(ga)
        q_slices.append(sl)

    Q = G[q_gidxs]  # [2*N_pos, D]
    # Exact cosine similarity matrix [2*N_pos, M]
    sims = Q @ G.T
    # Mask self out of retrieval candidates
    for qi, self_gi in enumerate(q_gidxs):
        sims[qi, self_gi] = -1e9

    target_sims = sims[np.arange(len(q_gidxs)), t_gidxs]
    # Exact 1-based rank: 1 + count of gallery items strictly greater than target_sim
    # (tie-break conservatively by counting >= minus self-target)
    ranks = (sims > target_sims[:, None]).sum(axis=1) + 1

    r1 = float((ranks <= 1).mean())
    r5 = float((ranks <= 5).mean())
    r10 = float((ranks <= 10).mean())
    r50 = float((ranks <= 50).mean())
    map_score = float((1.0 / ranks.astype(np.float64)).mean())

    # Per-transform-slice Recall@10 and Recall@1
    slice_ranks: dict[str, list[int]] = collections.defaultdict(list)
    for rk, sls in zip(ranks.tolist(), q_slices):
        for s in sls:
            slice_ranks[s].append(rk)

    per_slice: dict[str, dict[str, Any]] = {}
    for s in ["rotation", "mirror_flip", "scale_zoom", "color_channel", "western_blot", "facs_flow", "standard"]:
        rks = np.array(slice_ranks.get(s, []), dtype=np.int64)
        if len(rks) > 0:
            per_slice[s] = {
                "n_queries": int(len(rks)),
                "n_pairs": int(len(rks) // 2),
                "r1": round(float((rks <= 1).mean()), 4),
                "r5": round(float((rks <= 5).mean()), 4),
                "r10": round(float((rks <= 10).mean()), 4),
                "mAP": round(float((1.0 / rks.astype(np.float64)).mean()), 4),
            }

    # Hard-negative ROC-AUC
    def pair_cosines(pairs: list[dict[str, Any]]) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)
        ea = all_embs[[path_to_idx[r["img_a"]] for r in pairs]]
        eb = all_embs[[path_to_idx[r["img_b"]] for r in pairs]]
        return np.sum(ea * eb, axis=1)

    pos_cos = pair_cosines(eval_pos)
    dism_cos = pair_cosines(eval_dismissed)
    sp_cos = pair_cosines(eval_same_paper)
    comb_neg_cos = np.concatenate([dism_cos, sp_cos])

    def compute_auc(pos_s: np.ndarray, neg_s: np.ndarray) -> float | None:
        if len(pos_s) == 0 or len(neg_s) == 0:
            return None
        y = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
        s = np.concatenate([pos_s, neg_s])
        return round(float(roc_auc_score(y, s)), 4)

    # TPR at 1% FPR on combined hard negatives AND same-paper negatives specifically
    thr_1pct = float(np.quantile(comb_neg_cos, 0.99)) if len(comb_neg_cos) else 1.0
    tpr_at_1pct = float((pos_cos >= thr_1pct).mean()) if len(pos_cos) else 0.0
    thr_1pct_sp = float(np.quantile(sp_cos, 0.99)) if len(sp_cos) else 1.0
    tpr_at_1pct_sp = float((pos_cos >= thr_1pct_sp).mean()) if len(pos_cos) else 0.0

    # Also compute embedding uniformity / collapse diagnostic (mean random pairwise cosine on eval gallery)
    rng = np.random.default_rng(42)
    idx1 = rng.integers(0, len(gallery_paths), size=5000)
    idx2 = rng.integers(0, len(gallery_paths), size=5000)
    mask_neq = idx1 != idx2
    rand_cos = np.sum(G[idx1[mask_neq]] * G[idx2[mask_neq]], axis=1)

    result = {
        "model": model_label,
        "embed_dim": embed_dim,
        "n_eval_pairs": len(eval_pos),
        "n_queries": len(q_gidxs),
        "gallery_size": len(gallery_full_paths),
        "n_distractors": len(gallery_paths),
        "n_dismissed_neg": len(eval_dismissed),
        "n_same_paper_neg": len(eval_same_paper),
        "recall_at_1": round(r1, 4),
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "recall_at_50": round(r50, 4),
        "mAP": round(map_score, 4),
        "per_slice": per_slice,
        "auroc_dismissed": compute_auc(pos_cos, dism_cos),
        "auroc_same_paper": compute_auc(pos_cos, sp_cos),
        "auroc_combined": compute_auc(pos_cos, comb_neg_cos),
        "tpr_at_1pct_fpr": round(tpr_at_1pct, 4),
        "thr_at_1pct_fpr": round(thr_1pct, 4),
        "tpr_at_1pct_fpr_same_paper": round(tpr_at_1pct_sp, 4),
        "thr_at_1pct_fpr_same_paper": round(thr_1pct_sp, 4),
        "cos_stats": {
            "pos_median": round(float(np.median(pos_cos)), 4),
            "pos_p10": round(float(np.quantile(pos_cos, 0.10)), 4),
            "dismissed_median": round(float(np.median(dism_cos)), 4) if len(dism_cos) else None,
            "same_paper_median": round(float(np.median(sp_cos)), 4) if len(sp_cos) else None,
            "random_gallery_mean": round(float(rand_cos.mean()), 4),
            "random_gallery_p99": round(float(np.quantile(rand_cos, 0.99)), 4),
        },
        "encode_sec": round(encode_sec, 1),
    }
    print(
        f"[eval:{model_label}] R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f} R@50={r50:.4f} "
        f"mAP={map_score:.4f} | AUC(dism)={result['auroc_dismissed']} AUC(comb)={result['auroc_combined']} "
        f"TPR@1%FPR={tpr_at_1pct:.4f}",
        flush=True,
    )
    return result


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate baseline or trained model on locked forensic eval set.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument(
        "--kind",
        choices=[
            "sscd_onnx_1view",
            "sscd_onnx_d4",
            "sscd_gpu_1view",
            "sscd_gpu_d4",
            "dinov2_small_1view",
            "dinov2_small_d4_clahe",
            "dinov2_base_1view",
            "trained_ckpt_1view",
            "trained_ckpt_d4",
            "onnx_1view",
        ],
        required=True,
    )
    p.add_argument("--onnx-path", type=Path, default=None)
    p.add_argument("--sscd-weights-path", type=Path, default=Path("/tmp/sscd_disc_mixup.torchscript.pt"))
    p.add_argument("--ckpt-path", type=Path, default=None)
    p.add_argument("--arch", default="forensic_dinov2_small")
    p.add_argument("--input-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bench-cpu-onnx", action="store_true")
    p.add_argument("--export-temp-onnx", type=Path, default=None)
    args = p.parse_args()

    eval_pos = load_jsonl(args.data_dir / "eval_positives.jsonl")
    eval_dism = load_jsonl(args.data_dir / "eval_hard_negatives.jsonl")
    eval_sp = load_jsonl(args.data_dir / "eval_same_paper_negatives.jsonl")
    eval_gal = load_jsonl(args.data_dir / "eval_gallery.jsonl")

    temp_onnx_model: torch.nn.Module | None = None
    if args.kind in ("sscd_onnx_1view", "sscd_onnx_d4", "onnx_1view"):
        assert args.onnx_path is not None and args.onnx_path.is_file(), f"Missing ONNX: {args.onnx_path}"
        mode = "d4_rgb" if args.kind == "sscd_onnx_d4" else "1view"
        enc = OnnxEncoder(args.onnx_path, input_size=args.input_size, batch_size=args.batch_size, mode=mode)
        encode_fn = lambda paths: enc.encode_paths(args.data_dir, paths)
    elif args.kind in ("sscd_gpu_1view", "sscd_gpu_d4"):
        from models import ForensicSSCDResNet50

        model = ForensicSSCDResNet50.from_meta_sscd(args.sscd_weights_path, verify_agreement=True)
        # If production ONNX path is provided, verify GPU PyTorch matches production ONNX < 1e-4
        if args.onnx_path is not None and args.onnx_path.is_file():
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            sess = ort.InferenceSession(str(args.onnx_path), opts, providers=["CPUExecutionProvider"])
            x_chk = np.random.default_rng(7).normal(0, 1, (4, 3, 224, 224)).astype(np.float32)
            y_ort = sess.run(None, {sess.get_inputs()[0].name: x_chk})[0]
            with torch.no_grad():
                y_pt = model.eval()(torch.from_numpy(x_chk)).numpy()
            mdiff = float(np.max(np.abs(y_ort - y_pt)))
            assert mdiff < 1e-4, f"SSCD GPU vs ONNX mismatch: {mdiff}"
            print(f"[eval:{args.label}] Verified SSCD PyTorch == prod ONNX (max_abs_diff={mdiff:.2e})", flush=True)
        mode = "d4_rgb" if args.kind == "sscd_gpu_d4" else "1view"
        enc = TorchEncoder(model, device=args.device, input_size=224, batch_size=args.batch_size, mode=mode)
        encode_fn = lambda paths: enc.encode_paths(args.data_dir, paths)
    elif args.kind in ("dinov2_small_1view", "dinov2_small_d4_clahe"):
        model = TimmRawDinov2("vit_small_patch14_dinov2.lvd142m", input_size=args.input_size)
        temp_onnx_model = model
        mode = "d4_clahe" if args.kind == "dinov2_small_d4_clahe" else "1view"
        enc = TorchEncoder(model, device=args.device, input_size=args.input_size, batch_size=args.batch_size, mode=mode)
        encode_fn = lambda paths: enc.encode_paths(args.data_dir, paths)
    elif args.kind == "dinov2_base_1view":
        model = TimmRawDinov2("vit_base_patch14_dinov2.lvd142m", input_size=args.input_size)
        temp_onnx_model = model
        enc = TorchEncoder(model, device=args.device, input_size=args.input_size, batch_size=args.batch_size, mode="1view")
        encode_fn = lambda paths: enc.encode_paths(args.data_dir, paths)
    elif args.kind in ("trained_ckpt_1view", "trained_ckpt_d4"):
        assert args.ckpt_path is not None and args.ckpt_path.is_file(), f"Missing ckpt: {args.ckpt_path}"
        ckpt = torch.load(str(args.ckpt_path), map_location="cpu", weights_only=False)
        arch = ckpt.get("arch", args.arch)
        input_size = int(ckpt.get("input_size", args.input_size))
        model = build_model(arch, input_size=input_size, pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        mode = "d4_rgb" if args.kind == "trained_ckpt_d4" else "1view"
        enc = TorchEncoder(model, device=args.device, input_size=input_size, batch_size=args.batch_size, mode=mode)
        encode_fn = lambda paths: enc.encode_paths(args.data_dir, paths)
    else:
        raise ValueError(args.kind)

    res = evaluate_embeddings(
        args.data_dir,
        eval_pos,
        eval_dism,
        eval_sp,
        eval_gal,
        encode_fn,
        args.label,
    )

    onnx_for_bench = args.onnx_path
    if args.bench_cpu_onnx and (onnx_for_bench is None or not onnx_for_bench.is_file()) and args.export_temp_onnx is not None and temp_onnx_model is not None:
        onnx_for_bench = args.export_temp_onnx
        if not onnx_for_bench.is_file():
            onnx_for_bench.parent.mkdir(parents=True, exist_ok=True)
            m_cpu = temp_onnx_model.cpu().eval()
            dummy = torch.randn(1, 3, args.input_size, args.input_size, dtype=torch.float32)
            kw = dict(
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["embedding"],
                dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
            )
            with torch.no_grad():
                try:
                    torch.onnx.export(m_cpu, dummy, str(onnx_for_bench), dynamo=False, **kw)
                except TypeError:
                    torch.onnx.export(m_cpu, dummy, str(onnx_for_bench), **kw)

    if args.bench_cpu_onnx and onnx_for_bench is not None and onnx_for_bench.is_file():
        lat = benchmark_onnx_cpu_latency(onnx_for_bench, input_size=args.input_size, num_threads=1)
        if args.kind in ("sscd_onnx_d4", "sscd_gpu_d4", "dinov2_small_d4_clahe", "trained_ckpt_d4"):
            lat["cpu_ms_per_panel_effective_b1_t1"] = round(lat["cpu_ms_per_panel_b1_t1"] * 8.0, 2)
            lat["cpu_ms_per_panel_effective_b16_t1"] = round(lat["cpu_ms_per_panel_b16_t1"] * 8.0, 2)
        else:
            lat["cpu_ms_per_panel_effective_b1_t1"] = lat["cpu_ms_per_panel_b1_t1"]
            lat["cpu_ms_per_panel_effective_b16_t1"] = lat["cpu_ms_per_panel_b16_t1"]
        res["latency"] = lat
        print(f"[eval:{args.label}] CPU ONNX latency: {lat}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
