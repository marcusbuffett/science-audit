"""Candidate-only screen for arm-level meta-analysis datasets (CSV, XLSX or RDS).

Run from python/, for example on the Noetel et al. (BMJ 2024) OSF file:
    .venv/bin/python -m tools.scanners.meta_arm_dispersion_scanner cleaned_deprex.RDS \
        --study studyID --arm trt --scale outcome --n pre_n --mean pre_mean --sd pre_sd \
        --post-mean mean --post-sd sd --effect smd --effect-n n --change mean_diff

Every flag is a lead for triage, never a finding. Check the source trial before promoting.

dispersion  An SD that looks like a standard error or a 95% CI half-width. The scale's typical SD
            (median over studies) divided by the row's SD is at least min_ratio and lies near
            sqrt(n) for an SE or near sqrt(n)/1.96 for a CI half-width. Scales used by fewer than
            min_studies studies fall back to the coefficient of variation (SD / mean).
            Known benign cause: an inclusion window on the same scale (for example BDI-II 14-19)
            shrinks the real SD. Irandoust 2019 in the tests is such a case.
duplicate   The same baseline and follow-up numbers under two study labels, as when a conference
            abstract and the journal article, or a follow-up report, are entered as separate trials.
formula     A stored within-arm effect that the stated formula, (post - pre) / SD with Hedges'
            correction 1 - 3 / (4n - 9), does not reproduce. The implied divisor exposes standard
            errors used in place of SDs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Columns:
    study: str
    arm: str
    scale: str
    n: str
    mean: str
    sd: str
    post_mean: str | None = None
    post_sd: str | None = None
    effect: str | None = None
    effect_n: str | None = None
    change: str | None = None


def load(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".rds":
        import pyreadr

        return pyreadr.read_r(str(path))[None]
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def hedges_j(n):
    return 1 - 3 / (4 * np.asarray(n, dtype=float) - 9)


def dispersion_flags(df, c: Columns, *, min_ratio=3.0, band=(0.35, 2.0), min_studies=5, cv_max=0.12, min_n=10):
    rows = df[(df[c.sd] > 0) & (df[c.n] > 1) & df[c.mean].notna()]
    per_study = rows.groupby([c.scale, c.study])[c.sd].median()
    reference = per_study.groupby(level=0).median()
    studies = per_study.groupby(level=0).size()
    flags = []
    for i, r in rows.iterrows():
        n, sd = float(r[c.n]), float(r[c.sd])
        flag = {
            "kind": "dispersion",
            "row": int(i),
            "study": r[c.study],
            "arm": r[c.arm],
            "scale": r[c.scale],
            "n": n,
            "sd": sd,
            "implied_sd_if_se": round(sd * math.sqrt(n), 3),
            "implied_sd_if_ci95": round(sd * math.sqrt(n) / 1.96, 3),
        }
        if studies.get(r[c.scale], 0) >= min_studies:
            ratio = reference[r[c.scale]] / sd
            per_root_n = ratio / math.sqrt(n)
            if ratio >= min_ratio and band[0] <= per_root_n <= band[1]:
                flags.append(
                    flag
                    | {
                        "basis": "scale_reference",
                        "scale_reference_sd": round(float(reference[r[c.scale]]), 3),
                        "ratio": round(ratio, 3),
                        "ratio_over_sqrt_n": round(per_root_n, 3),
                    }
                )
        elif r[c.mean] > 0 and n >= min_n and sd / r[c.mean] <= cv_max:
            flags.append(flag | {"basis": "coefficient_of_variation", "cv": round(sd / r[c.mean], 3)})
    return flags


def duplicate_flags(df, c: Columns, digits=3):
    if not (c.post_mean and c.post_sd):
        return []
    key = [c.n, c.mean, c.sd, c.post_mean, c.post_sd]
    rows = df.dropna(subset=key)
    sig = rows[key].round(digits).astype(str).agg("|".join, axis=1)
    flags = []
    for value, group in rows.groupby(sig):
        labels = sorted(group[c.study].unique())
        if len(labels) > 1:
            flags.append(
                {"kind": "duplicate", "studies": labels, "rows": [int(i) for i in group.index], "values": value}
            )
    return flags


def formula_flags(df, c: Columns, *, tol=0.01):
    if not c.effect:
        return []
    n = df[c.effect_n or c.n]
    change = df[c.change] if c.change else pd.Series(np.nan, index=df.index)
    if c.post_mean:
        change = change.fillna(df[c.post_mean] - df[c.mean])
    expected = change / df[c.sd] * hedges_j(n)
    stored = df[c.effect]
    bad = (expected - stored).abs() > tol
    flags = []
    for i in df.index[bad & stored.ne(0)]:
        divisor = change[i] * hedges_j(n[i]) / stored[i]
        flags.append(
            {
                "kind": "formula",
                "row": int(i),
                "study": df.at[i, c.study],
                "arm": df.at[i, c.arm],
                "stored": round(float(stored[i]), 4),
                "expected": round(float(expected[i]), 4),
                "implied_divisor": round(float(divisor), 4),
                "divisor_over_sd": round(float(divisor / df.at[i, c.sd]), 4),
            }
        )
    return flags


def scan(df, c: Columns, **kwargs):
    return dispersion_flags(df, c, **kwargs) + duplicate_flags(df, c) + formula_flags(df, c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    for name in ["study", "arm", "scale", "n", "mean", "sd"]:
        ap.add_argument(f"--{name}", required=True)
    for name in ["post-mean", "post-sd", "effect", "effect-n", "change"]:
        ap.add_argument(f"--{name}")
    args = ap.parse_args()
    cols = Columns(**{k: v for k, v in vars(args).items() if k != "path"})
    flags = scan(load(args.path), cols)
    for flag in flags:
        print(json.dumps(flag, default=str))
    kinds = pd.Series([f["kind"] for f in flags], dtype=str).value_counts().to_dict()
    print(json.dumps({"summary": kinds}))


if __name__ == "__main__":
    main()
