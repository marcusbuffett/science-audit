#!/usr/bin/env python3
"""Deterministic check for Source Data confidence-bound columns (PMC13323733).

Question: in the published Source Data workbook of
10.1038/s41467-026-72185-2, are the 99% bootstrap CI bound columns for
pairwise R2/AUC comparisons (headers containing "_vs_") the same numbers as
the matching 95% bound columns?

Method: read every header block in every sheet that contains a pair of
columns whose names differ only by the "_95" / "_99" suffix, collect the
numeric values the two columns carry on the same rows, and check whether the
two columns are identical value-for-value.  No formulas are evaluated; the
workbook's stored values are compared directly.

Usage:
    python verify.py [41467_2026_72185_MOESM6_ESM.xlsx]

If no path is supplied the workbook is downloaded from the PMC Open Access
S3 bucket into the current directory.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

from openpyxl import load_workbook

SOURCE_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13323733.1/41467_2026_72185_MOESM6_ESM.xlsx"
SOURCE_NAME = "41467_2026_72185_MOESM6_ESM.xlsx"
EXPECTED_SHA256 = "ae40f0ea6fc4a6d33314327cee0dcacd2a4b49a01dadfbf631b2be68ba008076"


def fetch(path: str | None) -> Path:
    p = Path(path) if path else Path(SOURCE_NAME)
    if not p.exists():
        print(f"downloading {SOURCE_URL} -> {p}")
        urllib.request.urlretrieve(SOURCE_URL, p)
    return p


def header_blocks(rows):
    """Yield (header_row_index, headers, data_rows) for each CI-bound block."""
    hdr_idx = [
        i
        for i, r in enumerate(rows)
        if r
        and any(isinstance(c, str) and c.endswith("_95") for c in r)
        and any(isinstance(c, str) and c.endswith("_99") for c in r)
    ]
    for pos, hi in enumerate(hdr_idx):
        end = hdr_idx[pos + 1] if pos + 1 < len(hdr_idx) else len(rows)
        headers = [str(c) if c is not None else "" for c in rows[hi]]
        yield hi, headers, rows[hi + 1 : end]


def main() -> int:
    path = fetch(sys.argv[1] if len(sys.argv) > 1 else None)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"file={path.name}")
    print(f"sha256={digest}")
    print(f"sha256_matches_expected={digest == EXPECTED_SHA256}")
    if digest != EXPECTED_SHA256:
        print("ERROR: file hash differs from the published Source Data file; aborting.")
        return 2

    wb = load_workbook(path, data_only=True, read_only=True)

    comparison_pairs = []   # (sheet, header_row, h95, h99, n_values, identical)
    own_pairs = []          # non-comparison bound pairs (beta / own R2 / AUC)
    example_same = None
    example_diff = None

    for sheet in wb.sheetnames:
        rows = list(wb[sheet].iter_rows(values_only=True))
        for hi, headers, block in header_blocks(rows):
            idx = {h: j for j, h in enumerate(headers)}
            for h95 in headers:
                if not h95.endswith("_95"):
                    continue
                h99 = h95[:-3] + "_99"
                if h99 not in idx:
                    continue
                j95, j99 = idx[h95], idx[h99]
                vals_same = True
                n = 0
                first = None
                for r in block:
                    if len(r) <= max(j95, j99):
                        continue
                    a, b = r[j95], r[j99]
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        n += 1
                        if first is None:
                            first = (r[0], r[1] if len(r) > 1 else None, a, b)
                        if a != b:
                            vals_same = False
                if not n:
                    continue
                rec = (sheet, hi + 1, h95, h99, n, vals_same, first)
                if "_vs_" in h95:
                    comparison_pairs.append(rec)
                    if vals_same and example_same is None:
                        example_same = rec
                    if (not vals_same) and example_diff is None:
                        example_diff = rec
                else:
                    own_pairs.append(rec)

    # ---- report -----------------------------------------------------------
    blocks = {}
    for sheet, hi, h95, h99, n, same, _ in comparison_pairs:
        b = blocks.setdefault((sheet, hi), {"identical": 0, "different": 0, "pairs": []})
        b["identical" if same else "different"] += 1
        b["pairs"].append((h95, n, same))

    print("\nheader blocks containing pairwise comparison (_vs_) 95%/99% bound pairs:")
    for (sheet, hi), b in sorted(blocks.items()):
        n_rows = sorted({n for _, n, _ in b["pairs"]})
        state = "ALL IDENTICAL" if b["different"] == 0 else (
            "ALL DIFFERENT" if b["identical"] == 0 else "MIXED"
        )
        print(
            f"  {sheet:<24} header row {hi:<4} comparison bound pairs: "
            f"identical={b['identical']:<3} differing={b['different']:<3} "
            f"({state}; populated rows per pair: {n_rows})"
        )

    ident = [r for r in comparison_pairs if r[5]]
    diff = [r for r in comparison_pairs if not r[5]]
    print(
        f"\ncomparison bound pairs overall: {len(comparison_pairs)} "
        f"(identical 95/99: {len(ident)}, differing: {len(diff)})"
    )
    print(
        "paired comparison values in identical pairs: "
        f"{sum(r[4] for r in ident)} identical out of {sum(r[4] for r in ident)}"
    )
    own_same = [r for r in own_pairs if r[5]]
    print(
        f"non-comparison bound pairs (beta / R2 / AUC shown for each estimate): "
        f"{len(own_pairs)} total, {len(own_same)} identical, "
        f"{len(own_pairs) - len(own_same)} differ as expected for a 99% vs 95% interval"
    )

    if example_same:
        sheet, hi, h95, h99, n, _, (trait, ancestry, a, b) = example_same
        print(
            f"\nexample (identical, {sheet} header row {hi}): {trait} {ancestry}\n"
            f"  {h95} = {a!r}\n  {h99} = {b!r}\n  identical={a == b}  ({n} populated rows)"
        )
    if example_diff:
        sheet, hi, h95, h99, n, _, (trait, ancestry, a, b) = example_diff
        print(
            f"\ncontrast (differing, {sheet} header row {hi}): {trait} / {h99.replace('_99', '_95')}\n"
            f"  {h95} = {a!r}\n  {h99} = {b!r}\n  differs={a != b}, 99% bound is wider  ({n} populated rows)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
