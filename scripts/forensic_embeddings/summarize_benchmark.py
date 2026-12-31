#!/usr/bin/env python3
"""Aggregate per-model JSON evaluation reports into a unified benchmark JSON & Markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SLICES = ["rotation", "mirror_flip", "scale_zoom", "color_channel", "western_blot", "facs_flow", "standard"]


def fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v * 100.0:.2f}%"


def fmt_num(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}"


def fmt_ms(lat: dict[str, Any] | None) -> str:
    if not lat:
        return "—"
    b1 = lat.get("cpu_ms_per_panel_effective_b1_t1", lat.get("cpu_ms_per_panel_b1_t1"))
    b16 = lat.get("cpu_ms_per_panel_effective_b16_t1", lat.get("cpu_ms_per_panel_b16_t1"))
    if b1 is None:
        return "—"
    if b16 is not None and abs(b16 - b1) > 0.5:
        return f"{b1:.1f} / {b16:.1f}"
    return f"{b1:.1f}"


def build_markdown(results: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("### Overall Retrieval & Hard-Negative Discrimination (Locked Paper-Disjoint Eval Set)")
    lines.append("")
    lines.append(
        "| Model | Dim | R@1 | R@5 | R@10 | R@50 | mAP | AUC (Dism) | AUC (Comb) | TPR@1%FPR | CPU ms/panel (b1 / b16) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        lines.append(
            f"| `{r['model']}` | {r['embed_dim']} | "
            f"{fmt_pct(r['recall_at_1'])} | {fmt_pct(r['recall_at_5'])} | "
            f"{fmt_pct(r['recall_at_10'])} | {fmt_pct(r['recall_at_50'])} | "
            f"{fmt_pct(r['mAP'])} | {fmt_num(r.get('auroc_dismissed'))} | "
            f"{fmt_num(r.get('auroc_combined'))} | {fmt_pct(r.get('tpr_at_1pct_fpr'))} | "
            f"{fmt_ms(r.get('latency'))} |"
        )

    lines.append("")
    lines.append("### Per-Transform / Modality Slice Recall@10")
    lines.append("")
    hdr = "| Model | " + " | ".join(SLICES) + " |"
    sep = "|---|" + "|".join(["---:"] * len(SLICES)) + "|"
    lines.append(hdr)
    lines.append(sep)
    for r in results:
        ps = r.get("per_slice", {})
        vals = [fmt_pct(ps[s]["r10"]) if s in ps else "—" for s in SLICES]
        lines.append(f"| `{r['model']}` | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--order", nargs="*", default=[])
    args = p.parse_args()

    by_name: dict[str, dict[str, Any]] = {}
    for jf in sorted(args.eval_dir.glob("*.json")):
        if jf.name in ("benchmark_summary.json", "onnx_export_report.json"):
            continue
        data = json.loads(jf.read_text())
        if "model" in data and "recall_at_1" in data:
            by_name[jf.stem] = data

    ordered: list[dict[str, Any]] = []
    seen = set()
    for name in args.order:
        if name in by_name:
            ordered.append(by_name[name])
            seen.add(name)
    for name, data in by_name.items():
        if name not in seen:
            ordered.append(data)

    md = build_markdown(ordered)
    args.out_json.write_text(json.dumps({"results": ordered}, indent=2))
    args.out_md.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
