"""Tests for low_rank_replicate_matrix (#9792) and digit_alphabet_precision_anomaly (#9786)."""

from __future__ import annotations

import numpy as np
import pytest

from batch_scanner.tests.test_v10_new_detectors import by_rule, scan_only

LR = "low_rank_replicate_matrix"
DA = "digit_alphabet_precision_anomaly"


def lowrank_rows(n=17, w=15, seed=9792, noise=0.0, header="Shot"):
    rng = np.random.default_rng(seed)
    mean = rng.uniform(1.0, 5.0, n)
    a = rng.normal(0, 1.0, n)
    b = rng.normal(0, 1.0, w)
    X = mean[:, None] + np.outer(a, b)
    if noise:
        X = X + rng.normal(0, noise, X.shape)
    rows = [["Time (min)"] + [f"{header} {j + 1}" for j in range(w)]]
    rows += [[float(i)] + [float(v) for v in X[i]] for i in range(n)]
    return rows, X


# ---------------------------------------------------------------------------
# low_rank_replicate_matrix
# ---------------------------------------------------------------------------


def test_low_rank_exact_9792(tmp_path):
    rows, _ = lowrank_rows()
    hits = by_rule(scan_only(tmp_path, {"Fig": rows}), LR)
    assert len(hits) == 1
    h = hits[0]
    assert h["n_rows"] == 17 and h["n_cols"] == 15
    assert h["s2_over_s1"] < 1e-10
    assert h["distinct_loadings"] >= 3
    assert h["score"] > 0.9
    assert h["columns"] == list(range(2, 17))


def test_low_rank_near_exact(tmp_path):
    rows, _ = lowrank_rows(noise=1e-8)
    hits = by_rule(scan_only(tmp_path, {"Fig": rows}), LR)
    assert hits and 1e-9 < hits[0]["s2_over_s1"] < 1e-5


def test_low_rank_replicate_headers_without_time_column(tmp_path):
    rows, _ = lowrank_rows(w=8, header="Rep")
    rows = [r[1:] for r in rows]
    assert by_rule(scan_only(tmp_path, {"Fig": rows}), LR)


@pytest.mark.parametrize(
    "case",
    ["formula", "scaling", "offset", "pca_header", "model_sheet", "noisy", "few_cols", "few_rows", "integers", "summary_cols"],
)
def test_low_rank_negative_controls(tmp_path, case):
    rng = np.random.default_rng(5)
    name = "Fig"
    if case == "noisy":
        mean = rng.uniform(1, 5, 17)
        X = mean[:, None] + rng.normal(0, 0.1, (17, 15))
        rows = [[f"Rep {j + 1}" for j in range(15)]] + [[float(v) for v in r] for r in X]
    elif case == "scaling":
        base = rng.uniform(1, 5, 17)
        k = rng.uniform(0.5, 3.0, 8)
        rows = [[f"Rep {j + 1}" for j in range(8)]] + [[float(base[i] * kj) for kj in k] for i in range(17)]
    elif case == "offset":
        base = rng.uniform(1, 5, 17)
        c = rng.uniform(0.5, 9.0, 8)
        rows = [[f"Rep {j + 1}" for j in range(8)]] + [[float(base[i] + cj) for cj in c] for i in range(17)]
    elif case == "pca_header":
        rows, _ = lowrank_rows(header="PC loading")
    elif case == "model_sheet":
        rows, _ = lowrank_rows()
        name = "Simulation model"
    elif case == "few_cols":
        rows, _ = lowrank_rows(w=3)
    elif case == "few_rows":
        rows, _ = lowrank_rows(n=5)
    elif case == "integers":
        rows = [[f"Rep {j + 1}" for j in range(6)]] + [[int(i * (j + 1)) % 7 + i for j in range(6)] for i in range(20)]
    elif case == "summary_cols":
        rows, _ = lowrank_rows(w=3, header="Mean")
    else:  # formula
        rows, _ = lowrank_rows()
        rows = [rows[0]] + [[r[0]] + [f"=B{i + 2}*1+{j * 0}+({v}-B{i + 2})" for j, v in enumerate(r[1:])] for i, r in enumerate(rows[1:])]
    assert not by_rule(scan_only(tmp_path, {name: rows}, f"{case}.xlsx"), LR)


# ---------------------------------------------------------------------------
# digit_alphabet_precision_anomaly
# ---------------------------------------------------------------------------


def uniform_cols(rng, n, w, places=3):
    return [[round(float(rng.uniform(0.1, 0.99)), places) for _ in range(n)] for _ in range(w)]


def restricted_cols(rng, n, w, lo=0, hi=5, short_share=0.0):
    cols = []
    for _ in range(w):
        col = []
        for _ in range(n):
            d1 = int(rng.integers(1, 10))
            tail = "".join(str(int(rng.integers(lo, hi + 1))) for _ in range(2 if rng.random() > short_share else 1))
            col.append(float(f"0.{d1}{tail}"))
        cols.append(col)
    return cols


def table(cols, labels=None):
    labels = labels or [f"Rep {j + 1}" for j in range(len(cols))]
    return [labels] + [list(r) for r in zip(*cols)]


def test_digit_alphabet_9786(tmp_path):
    rng = np.random.default_rng(9786)
    cols = uniform_cols(rng, 30, 3) + restricted_cols(rng, 22, 3, short_share=0.3)
    hits = by_rule(scan_only(tmp_path, {"Fig": table(cols)}), DA)
    assert len(hits) == 1
    h = hits[0]
    assert [c[0] for c in h["suspect_columns"]] == [4, 5, 6]
    assert [c[0] for c in h["control_columns"]] == [1, 2, 3]
    assert h["restricted_alphabet"] == "0-5"
    assert h["restricted_fraction"] >= 0.85 and h["binomial_p"] < 1e-8 and h["fisher_p"] < 1e-7
    assert h["n_cells"] >= 20


def test_digit_alphabet_ieee_noise_is_not_digits(tmp_path):
    rng = np.random.default_rng(1)
    cols = uniform_cols(rng, 30, 3)
    cols = [[v + 0.1 + 0.2 - 0.3 for v in c] for c in cols] + restricted_cols(rng, 22, 3)
    assert by_rule(scan_only(tmp_path, {"Fig": table(cols)}), DA)


@pytest.mark.parametrize(
    "case",
    ["formula", "uniform", "quarters", "twentieths", "twelfths", "small", "all_restricted", "p_values", "integers"],
)
def test_digit_alphabet_negative_controls(tmp_path, case):
    rng = np.random.default_rng(11)
    labels = None
    if case == "uniform":
        cols = uniform_cols(rng, 30, 6)
    elif case == "quarters":
        cols = uniform_cols(rng, 30, 3) + [[float(rng.integers(1, 80)) * 0.25 for _ in range(30)] for _ in range(3)]
    elif case == "twentieths":
        cols = uniform_cols(rng, 30, 3) + [[float(rng.integers(1, 200)) * 0.05 for _ in range(30)] for _ in range(3)]
    elif case == "twelfths":
        cols = uniform_cols(rng, 30, 3) + [[float(rng.integers(1, 200)) / 12 for _ in range(30)] for _ in range(3)]
    elif case == "small":
        cols = uniform_cols(rng, 30, 3) + restricted_cols(rng, 5, 3)
    elif case == "all_restricted":
        cols = restricted_cols(rng, 30, 6)
    elif case == "p_values":
        cols = uniform_cols(rng, 30, 3) + restricted_cols(rng, 22, 3)
        labels = ["Rep 1", "Rep 2", "Rep 3", "p-value", "FDR", "padj"]
    elif case == "integers":
        cols = uniform_cols(rng, 30, 3) + [[float(rng.integers(0, 6)) for _ in range(30)] for _ in range(3)]
    else:  # formula: suspect columns are formula-driven
        cols = uniform_cols(rng, 30, 3) + restricted_cols(rng, 22, 3)
        cols = [c[:] for c in cols[:3]] + [[f"=A{i + 2}*0+{v}" for i, v in enumerate(c)] for c in cols[3:]]
    assert not by_rule(scan_only(tmp_path, {"Fig": table(cols, labels)}, f"{case}.xlsx"), DA)


def test_low_rank_rejects_mixed_scale_proteomics_columns(tmp_path):
    """Columns spanning >20x magnitude (e.g. Area ~1e6 vs MW/pI ~10) must not fake rank-1."""
    rng = np.random.default_rng(2022)
    n = 30
    area = rng.uniform(1e5, 5e6, n).tolist()
    aas = (rng.uniform(100, 900, n) + 0.123).tolist()
    mw = (rng.uniform(10, 100, n) + 0.456).tolist()
    pi = (rng.uniform(4.5, 11.0, n) + 0.078).tolist()
    rows = [["Area", "# AAs", "MW [kDa]", "calc. pI"]] + [
        [area[i], aas[i], mw[i], pi[i]] for i in range(n)
    ]
    assert not by_rule(scan_only(tmp_path, {"Protein Groups": rows}, "mixed_scale.xlsx"), LR)


def test_digit_alphabet_vertically_stacked_narrow_over_wide_subtables(tmp_path):
    """A 12-col Fig 2b subtable with two 3-col restricted blocks stacked above a wider 20-col panel."""
    rng = np.random.default_rng(97861)
    def restricted_4dp(n, w):
        return [
            [
                float(f"{int(rng.integers(1, 5))}.{''.join(str(int(rng.integers(1, 6))) for _ in range(4))}")
                for _ in range(n)
            ]
            for _ in range(w)
        ]
    def uniform_5dp(n, w):
        return [[round(float(rng.uniform(1.0, 5.0)), 5) for _ in range(n)] for _ in range(w)]
    top_cols = uniform_5dp(11, 3) + restricted_4dp(11, 3) + uniform_5dp(11, 3) + restricted_4dp(11, 3)
    bot_cols = uniform_5dp(10, 20)
    rows = [["Fig 2b"] + [""] * 19]
    for r in range(11):
        rows.append([top_cols[c][r] for c in range(12)] + [None] * 8)
    rows.append([None] * 20)
    rows.append(["Fig 2c"] + [""] * 19)
    for r in range(10):
        rows.append([bot_cols[c][r] for c in range(20)])
    hits = by_rule(scan_only(tmp_path, {"Sheet1": rows}, "stacked.xlsx"), DA)
    assert len(hits) == 1
    assert hits[0]["restricted_alphabet"] == "0-5"
    assert hits[0]["binomial_p"] < 1e-8 and hits[0]["fisher_p"] < 1e-7
