"""Download Meta SSCD-ResNet50 (``sscd_disc_mixup``), export to ONNX, INT8-quantize & verify.

Produces a compact (~25 MB) CPU-friendly ``sscd_disc_mixup_int8.onnx`` model
that outputs 512-D L2-normalized instance copy-detection embeddings, verifies
cosine agreement ``>= 0.99`` against the FP32 ONNX export on synthetic test
tensors, prints the SHA-256 digest, and optionally uploads the quantized model
to GCS (default: ``gs://mbuffett-science-audit-corpus/models/sscd_disc_mixup_int8.onnx``).

Usage::

    python scripts/export_sscd_onnx.py \
        --out-dir /tmp/sscd_export \
        --upload-gcs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_SSCD_URL = (
    "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
)
DEFAULT_GCS_URI = (
    "gs://mbuffett-science-audit-corpus/models/sscd_disc_mixup_int8.onnx"
)
DEFAULT_MIN_COSINE = 0.99


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_weights(url: str, dest: Path) -> Path:
    """Download official Meta SSCD TorchScript weights if not already present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(dest)
    return dest


def export_torchscript_to_onnx(
    weights_path: Path,
    fp32_onnx_path: Path,
    *,
    opset: int = 17,
    input_size: int = 224,
) -> Path:
    """Export TorchScript ``sscd_disc_mixup`` to dynamic-batch FP32 ONNX."""
    import torch

    model = torch.jit.load(str(weights_path), map_location="cpu")
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)
    fp32_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(fp32_onnx_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["embedding"],
            dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        )
    return fp32_onnx_path


def quantize_onnx_int8(fp32_onnx_path: Path, int8_onnx_path: Path) -> Path:
    """Dynamically INT8-quantize the FP32 ONNX model for CPU AVX2/AVX-512 inference."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QInt8,
    )
    return int8_onnx_path


def verify_onnx_agreement(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    *,
    n_samples: int = 8,
    input_size: int = 224,
    min_cosine: float = DEFAULT_MIN_COSINE,
    seed: int = 2026,
) -> dict[str, float]:
    """Verify cosine similarity ``>= min_cosine`` between FP32 and INT8 ONNX models."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(
        str(fp32_onnx_path), opts, providers=["CPUExecutionProvider"]
    )
    sess_int8 = ort.InferenceSession(
        str(int8_onnx_path), opts, providers=["CPUExecutionProvider"]
    )
    in_name_fp32 = sess_fp32.get_inputs()[0].name
    in_name_int8 = sess_int8.get_inputs()[0].name

    rng = np.random.default_rng(seed)
    # ImageNet-like normalized inputs in realistic dynamic range.
    samples = rng.normal(0.0, 1.0, size=(n_samples, 3, input_size, input_size)).astype(
        np.float32
    )

    out_fp32 = np.asarray(
        sess_fp32.run(None, {in_name_fp32: samples})[0], dtype=np.float32
    )
    out_int8 = np.asarray(
        sess_int8.run(None, {in_name_int8: samples})[0], dtype=np.float32
    )

    out_fp32 /= np.maximum(np.linalg.norm(out_fp32, axis=1, keepdims=True), 1e-12)
    out_int8 /= np.maximum(np.linalg.norm(out_int8, axis=1, keepdims=True), 1e-12)
    cosines = np.sum(out_fp32 * out_int8, axis=1)

    metrics = {
        "min_cosine": float(np.min(cosines)),
        "mean_cosine": float(np.mean(cosines)),
        "max_cosine": float(np.max(cosines)),
        "embedding_dim": int(out_int8.shape[1]),
        "n_samples": int(n_samples),
    }
    if metrics["min_cosine"] < min_cosine:
        raise RuntimeError(
            f"INT8 quantization accuracy check failed: min_cosine={metrics['min_cosine']:.5f} "
            f"< {min_cosine:.5f}"
        )
    return metrics


def upload_to_gcs(local_path: Path, gcs_uri: str) -> str:
    """Upload the quantized ONNX model to ``gs://bucket/object``."""
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {gcs_uri!r}")
    from google.cloud import storage

    bucket_name, _, blob_name = gcs_uri[5:].partition("/")
    client = storage.Client()
    blob = client.bucket(bucket_name).blob(blob_name)
    blob.upload_from_filename(str(local_path), content_type="application/octet-stream")
    return gcs_uri


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Meta SSCD-ResNet50 (sscd_disc_mixup) to INT8 ONNX & verify accuracy."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/sscd_export"),
        help="Working/output directory for weights and ONNX artifacts",
    )
    parser.add_argument(
        "--weights-url",
        default=DEFAULT_SSCD_URL,
        help="Download URL for official Meta SSCD TorchScript weights",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Optional local TorchScript weights file (skips download)",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--min-cosine", type=float, default=DEFAULT_MIN_COSINE)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument(
        "--upload-gcs",
        action="store_true",
        help="Upload quantized ONNX file to --gcs-uri after verification",
    )
    parser.add_argument(
        "--gcs-uri",
        default=DEFAULT_GCS_URI,
        help=f"Target GCS URI (default: {DEFAULT_GCS_URI})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = args.weights_path or (out_dir / "sscd_disc_mixup.torchscript.pt")
    fp32_path = out_dir / "sscd_disc_mixup_fp32.onnx"
    int8_path = out_dir / "sscd_disc_mixup_int8.onnx"

    if args.weights_path is None:
        print(f"Downloading SSCD weights -> {weights_path}", file=sys.stderr)
        download_weights(args.weights_url, weights_path)

    print(f"Exporting FP32 ONNX (opset={args.opset}) -> {fp32_path}", file=sys.stderr)
    export_torchscript_to_onnx(
        weights_path, fp32_path, opset=args.opset, input_size=args.input_size
    )

    print(f"Quantizing dynamic INT8 ONNX -> {int8_path}", file=sys.stderr)
    quantize_onnx_int8(fp32_path, int8_path)

    print("Verifying FP32 vs INT8 cosine agreement...", file=sys.stderr)
    metrics = verify_onnx_agreement(
        fp32_path,
        int8_path,
        n_samples=args.n_samples,
        input_size=args.input_size,
        min_cosine=args.min_cosine,
    )
    digest = sha256_file(int8_path)
    size_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)

    uploaded_uri = None
    if args.upload_gcs:
        print(f"Uploading {int8_path} -> {args.gcs_uri}", file=sys.stderr)
        uploaded_uri = upload_to_gcs(int8_path, args.gcs_uri)

    report = {
        "int8_onnx_path": str(int8_path),
        "size_mb": size_mb,
        "sha256": digest,
        "verification": metrics,
        "gcs_uri": uploaded_uri,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
