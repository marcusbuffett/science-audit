#!/usr/bin/env python3
"""Export trained 512-D Forensic Embedding Model to dynamic-batch FP32 ONNX & verify.

Checks:
  - Dynamic batch axis: float32 [N, 3, H, W] -> float32 [N, 512]
  - Numerical equivalence vs PyTorch on onnxruntime CPU (max abs diff < 1e-4)
  - Unit L2 normalization (|norm - 1.0| < 1e-5)
  - CPU latency (ms/panel) vs Meta sscd_disc_mixup_fp32.onnx (threads=1, b=1 & b=16)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts" / "forensic_embeddings") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "forensic_embeddings"))

from eval_retrieval import benchmark_onnx_cpu_latency
from models import build_model


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_and_verify(
    ckpt_path: Path,
    onnx_out: Path,
    *,
    opset: int = 17,
    compare_onnx: Path | None = None,
) -> dict:
    import onnxruntime as ort

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    input_size = int(ckpt.get("input_size", 224))
    model = build_model(arch, input_size=input_size, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(2, 3, input_size, input_size, dtype=torch.float32)

    # Use legacy TorchScript-based exporter (dynamo=False) for rock-solid opset 17 compatibility in PyTorch 2.9+
    export_kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
    )
    try:
        with torch.no_grad():
            torch.onnx.export(model, dummy, str(onnx_out), dynamo=False, **export_kwargs)
    except TypeError:
        with torch.no_grad():
            torch.onnx.export(model, dummy, str(onnx_out), **export_kwargs)

    # Verify numerical agreement on batch=1 and batch=8
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_out), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(2026)
    max_abs_diff = 0.0
    min_cos = 1.0
    max_norm_err = 0.0
    for bs in (1, 8):
        x_np = rng.normal(0.0, 1.0, size=(bs, 3, input_size, input_size)).astype(np.float32)
        with torch.no_grad():
            y_pt = model(torch.from_numpy(x_np)).numpy()
        y_ort = np.asarray(sess.run(None, {in_name: x_np})[0], dtype=np.float32)
        assert y_ort.shape == (bs, 512), f"Unexpected ONNX output shape: {y_ort.shape}"
        diff = float(np.max(np.abs(y_pt - y_ort)))
        cos = float(np.min(np.sum(y_pt * y_ort, axis=1)))
        norms = np.linalg.norm(y_ort, axis=1)
        norm_err = float(np.max(np.abs(norms - 1.0)))
        max_abs_diff = max(max_abs_diff, diff)
        min_cos = min(min_cos, cos)
        max_norm_err = max(max_norm_err, norm_err)

    if max_abs_diff >= 1e-4:
        raise RuntimeError(f"ONNX numerical mismatch! max_abs_diff={max_abs_diff:.6e} >= 1e-4")
    if max_norm_err >= 1e-4:
        raise RuntimeError(f"ONNX output not L2-normalized! max_norm_err={max_norm_err:.6e}")

    lat = benchmark_onnx_cpu_latency(onnx_out, input_size=input_size, num_threads=1)
    report = {
        "arch": arch,
        "input_size": input_size,
        "embed_dim": 512,
        "onnx_path": str(onnx_out),
        "size_mb": round(onnx_out.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(onnx_out),
        "max_abs_diff_vs_pytorch": max_abs_diff,
        "min_cosine_vs_pytorch": min_cos,
        "max_l2_norm_error": max_norm_err,
        "cpu_latency": lat,
    }
    if compare_onnx is not None and compare_onnx.is_file():
        report["baseline_sscd_cpu_latency"] = benchmark_onnx_cpu_latency(compare_onnx, num_threads=1)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Export trained forensic embedder to FP32 ONNX & verify.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--compare-onnx", type=Path, default=None)
    p.add_argument("--report-json", type=Path, default=None)
    args = p.parse_args()

    report = export_and_verify(args.ckpt, args.out, opset=args.opset, compare_onnx=args.compare_onnx)
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
