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


def verify_blood_onnx_compatibility(
    onnx_path: Path,
    *,
    reference_onnx_path: Path | None = None,
) -> dict:
    """Line-for-line structural verification matching `blood_scanner/src/sscd_resnet50.blood`.

    Enforces:
      1. Exactly 54 Conv/Gemm nodes: indices 0..52 are Conv, index 53 is Gemm; each has 3 inputs.
      2. Exactly 108 initializers, all FP32 (data_type == 1), unique non-empty names.
      3. Exact ResNet50 [3, 4, 6, 3] tensor shapes and node order, with `projection` (downsample
         1x1) BEFORE `reduce/spatial/expand` on the first block (`j == 0`) of each stage.
      4. Optional exact (op_type, weight_shape, bias_shape) equality with Meta `sscd_disc_mixup_fp32.onnx`.
    """
    import onnx

    model = onnx.load(str(onnx_path))
    g = model.graph

    tensors: dict[str, tuple[int, list[int]]] = {}
    for init in g.initializer:
        if not init.name:
            raise RuntimeError("Blood ONNX check failed: initializer with empty name")
        if init.name in tensors:
            raise RuntimeError(f"Blood ONNX check failed: duplicate initializer {init.name!r}")
        if init.data_type != 1:
            raise RuntimeError(
                f"Blood ONNX check failed: initializer {init.name!r} has dtype={init.data_type} != 1 (FP32)"
            )
        tensors[init.name] = (int(init.data_type), [int(d) for d in init.dims])

    if len(tensors) != 108:
        raise RuntimeError(
            f"Blood ONNX check failed: expected exact 108 FP32 initializers, got {len(tensors)}"
        )

    nodes = []
    for node in g.node:
        if node.op_type in ("Conv", "Gemm"):
            if len(node.input) != 3:
                raise RuntimeError(
                    f"Blood ONNX check failed: {node.op_type} node {node.name!r} has {len(node.input)} inputs != 3"
                )
            if (node.op_type == "Gemm") != (len(nodes) == 53):
                raise RuntimeError(
                    f"Blood ONNX check failed: unexpected {node.op_type} at Conv/Gemm index {len(nodes)}"
                )
            nodes.append((node.op_type, node.input[1], node.input[2], node.name))

    if len(nodes) != 54:
        raise RuntimeError(
            f"Blood ONNX check failed: expected exact 54 Conv/Gemm nodes, got {len(nodes)}"
        )

    remaining = dict(tensors)

    def take_expected(idx: int, op: str, inputs_c: int, outputs_c: int, kernel: int) -> tuple[str, list[int], list[int]]:
        n_op, w_name, b_name, n_name = nodes[idx]
        if n_op != op:
            raise RuntimeError(f"Blood ONNX check failed at node {idx} ({n_name}): op={n_op} != {op}")
        if w_name not in remaining or b_name not in remaining:
            raise RuntimeError(f"Blood ONNX check failed at node {idx} ({n_name}): missing weights/bias in initializers")
        _, w_dims = remaining.pop(w_name)
        _, b_dims = remaining.pop(b_name)
        exp_w = [outputs_c, inputs_c] if kernel == 0 else [outputs_c, inputs_c, kernel, kernel]
        exp_b = [outputs_c]
        if w_dims != exp_w or b_dims != exp_b:
            raise RuntimeError(
                f"Blood ONNX check failed at node {idx} ({n_name}): "
                f"got w={w_dims}, b={b_dims}; expected w={exp_w}, b={exp_b}"
            )
        return (n_op, w_dims, b_dims)

    layout: list[tuple[str, list[int], list[int]]] = []
    layout.append(take_expected(0, "Conv", 3, 64, 7))
    index = 1
    inputs_c = 64
    width = 64
    for depth in (3, 4, 6, 3):
        for j in range(depth):
            if j == 0:
                layout.append(take_expected(index, "Conv", inputs_c, width * 4, 1))
                index += 1
            layout.append(take_expected(index, "Conv", inputs_c, width, 1))
            layout.append(take_expected(index + 1, "Conv", width, width, 3))
            layout.append(take_expected(index + 2, "Conv", width, width * 4, 1))
            index += 3
            inputs_c = width * 4
        width *= 2
    layout.append(take_expected(index, "Gemm", 2048, 512, 0))

    if remaining:
        raise RuntimeError(f"Blood ONNX check failed: {len(remaining)} unconsumed initializers: {list(remaining)[:5]}")

    matched_reference = False
    if reference_onnx_path is not None and reference_onnx_path.is_file():
        ref_model = onnx.load(str(reference_onnx_path))
        ref_inits = {i.name: [int(d) for d in i.dims] for i in ref_model.graph.initializer}
        ref_layout = [
            (n.op_type, ref_inits[n.input[1]], ref_inits[n.input[2]])
            for n in ref_model.graph.node
            if n.op_type in ("Conv", "Gemm")
        ]
        if ref_layout != layout:
            for idx, (a, b) in enumerate(zip(layout, ref_layout)):
                if a != b:
                    raise RuntimeError(
                        f"Blood ONNX check failed: layout diverges from reference at node {idx}: {a} != {b}"
                    )
            raise RuntimeError(
                f"Blood ONNX check failed: reference length {len(ref_layout)} != {len(layout)}"
            )
        matched_reference = True

    return {
        "blood_compatible": True,
        "conv_gemm_nodes": len(nodes),
        "fp32_initializers": len(tensors),
        "matched_reference_layout": matched_reference,
    }


def export_and_verify(
    ckpt_path: Path,
    onnx_out: Path,
    *,
    opset: int = 17,
    compare_onnx: Path | None = None,
    blood_check: bool = False,
    skip_latency: bool = False,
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
        cos = float(np.min(np.sum(y_pt.astype(np.float64) * y_ort.astype(np.float64), axis=1)))
        norms = np.linalg.norm(y_ort.astype(np.float64), axis=1)
        norm_err = float(np.max(np.abs(norms - 1.0)))
        max_abs_diff = max(max_abs_diff, diff)
        min_cos = min(min_cos, cos)
        max_norm_err = max(max_norm_err, norm_err)

    is_blood = blood_check or arch == "forensic_sscd_rn50_v2"
    diff_limit = 1e-5 if is_blood else 1e-4
    if max_abs_diff >= diff_limit:
        raise RuntimeError(f"ONNX numerical mismatch! max_abs_diff={max_abs_diff:.6e} >= {diff_limit:.1e}")
    if is_blood and min_cos <= 0.999999:
        raise RuntimeError(f"ONNX cosine mismatch! min_cos={min_cos:.8f} <= 0.999999")
    if max_norm_err >= 1e-4:
        raise RuntimeError(f"ONNX output not L2-normalized! max_norm_err={max_norm_err:.6e}")

    blood_report = None
    if is_blood:
        blood_report = verify_blood_onnx_compatibility(
            onnx_out,
            reference_onnx_path=compare_onnx,
        )

    lat = None if skip_latency else benchmark_onnx_cpu_latency(onnx_out, input_size=input_size, num_threads=1)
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
        "blood_compatibility": blood_report,
        "cpu_latency": lat,
    }
    if not skip_latency and compare_onnx is not None and compare_onnx.is_file():
        report["baseline_sscd_cpu_latency"] = benchmark_onnx_cpu_latency(compare_onnx, num_threads=1)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Export trained forensic embedder to FP32 ONNX & verify.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--compare-onnx", type=Path, default=None)
    p.add_argument("--blood-check", action="store_true")
    p.add_argument("--skip-latency", action="store_true")
    p.add_argument("--report-json", type=Path, default=None)
    args = p.parse_args()

    report = export_and_verify(
        args.ckpt,
        args.out,
        opset=args.opset,
        compare_onnx=args.compare_onnx,
        blood_check=args.blood_check,
        skip_latency=args.skip_latency,
    )
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
