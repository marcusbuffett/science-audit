#!/usr/bin/env python3
"""Build a Blood-native WiSE-FT Model Soup from trained v2 Forensic-SSCD-RN50 checkpoints.

Averages floating-point weights and BatchNorm running statistics uniformly across
multiple fine-tuned runs, linearly interpolates with stock Meta `sscd_disc_mixup`
weights (`alpha * W_soup + (1 - alpha) * W_meta`, preserving BN running stats without
destructive reset), exports a Blood-compatible FP32 ONNX (exact 54 Conv/Gemm nodes,
108 FP32 initializers), and verifies numerical + structural parity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "scripts" / "forensic_embeddings")):
    if p not in sys.path:
        sys.path.insert(0, p)

from export_onnx import export_and_verify
from models import build_model


def load_fp32_state_dict(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    return {k: v.detach().cpu().float() for k, v in ckpt["model_state_dict"].items()}


def build_wise_soup_state_dict(
    ckpt_paths: list[Path],
    meta_sd: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    sds = [load_fp32_state_dict(p) for p in ckpt_paths]
    out: dict[str, torch.Tensor] = {}
    for k in meta_sd:
        if meta_sd[k].is_floating_point():
            soup_val = sum(sd[k] for sd in sds) / float(len(sds))
            out[k] = alpha * soup_val + (1.0 - alpha) * meta_sd[k]
        else:
            out[k] = sds[0][k].clone()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Build Blood-native WiSE-FT Model Soup ONNX.")
    p.add_argument("--ckpts", type=Path, nargs="+", required=True)
    p.add_argument("--alpha", type=float, default=0.65)
    p.add_argument("--out-ckpt", type=Path, required=True)
    p.add_argument("--out-onnx", type=Path, required=True)
    p.add_argument("--compare-onnx", type=Path, default=None)
    p.add_argument("--sscd-weights-path", type=Path, default=Path("/tmp/sscd_disc_mixup.torchscript.pt"))
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--skip-latency", action="store_true")
    args = p.parse_args()

    meta_model = build_model(
        "forensic_sscd_rn50_v2",
        input_size=224,
        pretrained=True,
        sscd_weights_path=args.sscd_weights_path,
    )
    meta_sd = {k: v.detach().cpu().float() for k, v in meta_model.state_dict().items()}
    sd = build_wise_soup_state_dict(args.ckpts, meta_sd, args.alpha)

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "forensic_sscd_rn50_v2",
            "input_size": 224,
            "model_state_dict": sd,
            "meta": {
                "recipe": "uniform_model_soup_wise_ft_interpolated_bn",
                "alpha": args.alpha,
                "source_ckpts": [str(p.name) for p in args.ckpts],
            },
        },
        str(args.out_ckpt),
    )

    report = export_and_verify(
        args.out_ckpt,
        args.out_onnx,
        compare_onnx=args.compare_onnx,
        blood_check=True,
        skip_latency=args.skip_latency,
    )
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
