"""Tests for low_rank_replicate_matrix (#9792) and digit_alphabet_precision_anomaly (#9786)."""

from __future__ import annotations

import numpy as np
import pytest

from batch_scanner.tests.test_v10_new_detectors import by_rule, make_book, scan_only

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


# ---------------------------------------------------------------------------
# Track 4H precision guards (WM-575 / WM-579 live FPs)
# ---------------------------------------------------------------------------


def _third_cols(rng, kind, n=24, w=3):
    cols = []
    for _ in range(w):
        if kind == "sum3":
            cols.append([round(int(rng.integers(3, 120)) / 3, 4) for _ in range(n)])
        else:  # counts / 0.3 s, rounded to 2 dp
            cols.append([round(int(rng.integers(5, 400)) / 0.3, 2) for _ in range(n)])
    return cols


@pytest.mark.parametrize("kind", ["sum3", "counts_per_0p3"])
def test_digit_alphabet_rejects_repeating_thirds(tmp_path, kind):
    rng = np.random.default_rng(188227)
    cols = uniform_cols(rng, 30, 3) + _third_cols(rng, kind)
    assert not by_rule(scan_only(tmp_path, {"Fig": table(cols)}, f"{kind}.xlsx"), DA)


def test_digit_alphabet_rejects_coarse_two_decimal_clustering(tmp_path):
    rng = np.random.default_rng(190729)
    cols = [[round(float(rng.uniform(1.0, 1.99)), 2) for _ in range(30)] for _ in range(3)]
    for _ in range(3):
        cols.append([float(f"1.{rng.integers(0, 6)}{rng.integers(0, 6)}") for _ in range(24)])
    assert not by_rule(scan_only(tmp_path, {"Fig": table(cols)}, "coarse.xlsx"), DA)


def test_digit_alphabet_9813_replica_still_detected(tmp_path):
    """Cholesterol Reps 2-3: 7-9 decimals, no zeros, ~91% of digits in {1,4,5,6,8,9}."""
    rng = np.random.default_rng(9813)

    def sus_val():
        dp = int(rng.integers(7, 10))
        pool = [4, 5, 6, 8, 9] if rng.random() < 0.91 else [0, 2, 3, 7]
        d = [int(rng.choice(pool)) for _ in range(dp)]
        return float(f"{int(rng.integers(80, 99))}." + "".join(map(str, d)))

    ctl = [[round(float(rng.uniform(80, 99)), 8) for _ in range(30)] for _ in range(3)]
    sus = [[sus_val() for _ in range(30)] for _ in range(2)]
    labels = ["Chol Rep 1", "Chol Rep 2", "Chol Rep 3", "Chol Rep 4", "Chol Rep 5"]
    hits = by_rule(scan_only(tmp_path, {"Fig": table(ctl + sus, labels)}, "r9813.xlsx"), DA)
    assert len(hits) == 1 and [c[0] for c in hits[0]["suspect_columns"]] == [4, 5]


def test_low_rank_rejects_mixed_row_scale(tmp_path):
    """One 1e4-scale count row above 0.25-0.92 metric rows must not hide full-rank noise."""
    rng = np.random.default_rng(188552)
    rows = [[f"Rep {j + 1}" for j in range(4)]]
    rows.append([float(v) for v in (825.0, 29944.0, 12011.0, 5230.0)])
    for _ in range(10):
        rows.append([round(float(v), 4) for v in rng.uniform(0.25, 0.92, 4)])
    # make the huge row dominate the raw residual and the raw ratio collapse
    rows += [[float(v) * 1.0 for v in rng.uniform(0.25, 0.92, 4)] for _ in range(2)]
    rows[1] = [float(v) * 1e6 for v in (0.0825, 0.1944, 0.1511, 0.123)]
    assert not by_rule(scan_only(tmp_path, {"Fig": rows}, "mixed_rows.xlsx"), LR)


def test_low_rank_wide_row_amplitude_still_detected(tmp_path):
    rng = np.random.default_rng(9792)
    n, w = 17, 8
    mean = rng.uniform(1.0, 5.0, n)
    a = np.geomspace(0.05, 5.0, n) * rng.choice([-1, 1], n)
    b = rng.normal(0, 1.0, w)
    X = mean[:, None] + np.outer(a, b)
    rows = [[f"Rep {j + 1}" for j in range(w)]] + [[float(v) for v in r] for r in X]
    assert by_rule(scan_only(tmp_path, {"Fig": rows}, "wide_amp.xlsx"), LR)


# ---------------------------------------------------------------------------
# within_column_shifted_tails (#9814 Fig 5f)
# ---------------------------------------------------------------------------

WC = "within_column_shifted_tails"


def _col_rows(vals, header="Group 1"):
    return [[header]] + [[v] for v in vals]


MEANS = [94.63466, 45.63466, 62.33992, 52.33992, 71.08127, 18.4469]
SDS = [1.63453, 1.83453, 2.23568, 2.63568, 0.51277, 3.90142]


@pytest.mark.parametrize("vals", [MEANS, SDS])
def test_within_column_shifted_tails_9814(tmp_path, vals):
    hits = by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}), WC)
    assert len(hits) == 1
    h = hits[0]
    assert h["n_pairs"] == 2 and h["n_distinct_tails"] == 2 and h["n_rows"] == 6
    assert h["p_bound"] < 5e-6 and (h["row_start"], h["row_end"]) == (2, 7)


def test_within_column_shifted_tails_negatives(tmp_path):
    rng = np.random.default_rng(5)
    cases = {
        "universal_baseline": [round(0.1 * k + 0.03453, 5) for k in (7, 3, 12, 9, 25, 4, 18, 31)],
        "two_decimals": [94.63, 45.63, 62.34, 52.34, 71.08, 18.45],
        "single_pair": [94.63466, 45.63466, 62.33992, 53.11827, 71.08127, 18.4469],
        "random_5dp": [round(float(v), 5) for v in rng.uniform(1, 100, 30)],
        "linear_ramp": [round(0.1 * k + 1.00001, 5) for k in range(12)],
        "float32_dyadic": [
            715471.765625,
            1717115.765625,
            3841678.98828125,
            1397052.48828125,
            4415578.5390625,
            402554.5390625,
        ],
    }
    for name, vals in cases.items():
        assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}, f"{name}.xlsx"), WC), name


def test_within_column_shifted_tails_formula_rejected(tmp_path):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Fig"
    ws.append(["Group 1"])
    for v in MEANS:
        ws.append([v])
    ws["A8"] = "=SUM(A2:A7)"
    wb.save(tmp_path / "f.xlsx")
    assert not by_rule(v10_scan(tmp_path / "f.xlsx"), WC)


def v10_scan(path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    return v10.scan_paper([path], only=True)


# ---------------------------------------------------------------------------
# WM-587 guard: constant blank subtraction leaves one shared trailing suffix
# ---------------------------------------------------------------------------


def test_within_column_shifted_tails_constant_blank_suffix_rejected(tmp_path):
    # Same pair structure as #9814 but every value carries the .xxx667 tail of a "- 0.333667" blank.
    vals = [round(v - 0.333667, 6) for v in (95.03, 46.03, 62.37, 52.37, 71.18, 18.46)]
    assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}), WC)


# ---------------------------------------------------------------------------
# Track 4L (WM-588 / WM-589) precision guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [12, 24, 37, 60, 360])
def test_within_column_shifted_tails_rational_grid_rejected(tmp_path, q):
    # k/q and (k + m*q)/q share one repeating tail, so shifted pairs are arithmetic, not reuse.
    ks = [5, 5 + 2 * q, 7, 7 + 3 * q, 11, 13, 13 + q, 19]
    vals = [round(k / q, 6) for k in ks]
    assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}, f"grid{q}.xlsx"), WC)


def test_within_column_shifted_tails_real_decimals_survive_denominator_guard():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    for vals in (MEANS, SDS):
        dp = np.array([v10._tail_digits(v)[1] for v in vals])
        assert v10._common_denominator_share(np.array(vals), dp) < 0.8
    x = np.array([k / 37 for k in (3, 40, 5, 42, 9, 11)])
    assert v10._common_denominator_share(np.round(x, 6), np.full(6, 6)) == 1.0


@pytest.mark.parametrize("den", [300, 3000, 60, 600])
def test_digit_alphabet_rejects_scaled_repeating_thirds(tmp_path, den):
    rng = np.random.default_rng(den)
    cols = uniform_cols(rng, 30, 3)
    for _ in range(3):
        cols.append([float(rng.integers(100, 9000)) / den * (1 + (den == 300) * 99) for _ in range(24)])
    assert not by_rule(scan_only(tmp_path, {"Fig": table(cols)}, f"third{den}.xlsx"), DA)


def test_repeating_third_share_scaled_helper():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    x = np.array([100 / 3, 200 / 3, 1 / 6, 5 / 6, 1 / 300, 7 / 3000])
    assert v10._repeating_third_share(x, np.full(6, 12)) == 1.0
    rng = np.random.default_rng(1)
    r = np.round(rng.uniform(1, 90, 200), 8)
    assert v10._repeating_third_share(r, np.full(200, 8)) < 0.1


@pytest.mark.parametrize("name", ["senseInfo", "ro_HiddenInfo", "metadata", "README", "Parameters"])
def test_low_rank_skips_metadata_sheets(tmp_path, name):
    rows, _ = lowrank_rows()
    assert not by_rule(scan_only(tmp_path, {name: rows}, f"{name}.xlsx"), LR)


@pytest.mark.parametrize("name", ["Figure 1", "Fig3a", "Source Data Fig. 2"])
def test_low_rank_keeps_real_data_sheets(tmp_path, name):
    rows, _ = lowrank_rows()
    assert by_rule(scan_only(tmp_path, {name: rows}, "keep.xlsx"), LR)


@pytest.mark.parametrize("header", ["Lower limit", "Upper limit", "95% CI", "Ratio", "9:1", "Confidence", "LCL", "ci_high"])
def test_low_rank_skips_ci_ratio_columns(tmp_path, header):
    rows, _ = lowrank_rows(header=header)
    assert not by_rule(scan_only(tmp_path, {"Fig": rows}, "ci.xlsx"), LR)


def test_low_rank_recording_id_row_cannot_create_rank1(tmp_path):
    rng = np.random.default_rng(23529007)
    w = 6
    rows = [[f"Rep {j + 1}" for j in range(w)]]
    rows.append([23529007.0 + 3.0 * j for j in range(w)])  # unstripped recording IDs
    rows += [[round(float(v), 4) for v in rng.uniform(0.1, 10, w)] for _ in range(12)]
    assert not by_rule(scan_only(tmp_path, {"Fig": rows}, "idrow.xlsx"), LR)


def test_low_rank_recording_id_row_does_not_mask_real_rank1(tmp_path):
    rows, X = lowrank_rows(w=8, header="Rep")
    rows = [r[1:] for r in rows]
    rows.insert(1, [23529007.0 + j for j in range(8)])
    hits = by_rule(scan_only(tmp_path, {"Fig": rows}, "idmask.xlsx"), LR)
    assert hits and hits[0]["n_rows"] == 17


# ---------------------------------------------------------------------------
# Track 4M: keyboard_decimal_tail_run (#9824 / #9845) + WM-590 / WM-591 guards
# ---------------------------------------------------------------------------

KB = "keyboard_decimal_tail_run"
FT = "fractional_tail_null_scored"


def _noise(n, seed, lo=1.0, hi=90.0, dp=5):
    rng = np.random.default_rng(seed)
    return [round(float(v), dp) for v in rng.uniform(lo, hi, n)]


def _kb_sheet(planted, n=12, seed=1):
    vals = _noise(n, seed)
    for i, v in enumerate(planted):
        vals[i * 2] = v
    return _col_rows(vals, "Group 1")


def test_keyboard_tail_9824_style(tmp_path):
    rows = _kb_sheet([10.12345678, 3.5432109, 0.12345678, 7.6543210987, 5.12345678])
    hits = by_rule(scan_only(tmp_path, {"Fig": rows}), KB)
    assert len(hits) == 1
    h = hits[0]
    assert h["score"] == 0.99 and h["n_cells"] == 5 and h["n_distinct"] == 5
    assert "12345678" in h["runs"] and "5432109" in h["runs"]


def test_keyboard_tail_9845_style_across_columns(tmp_path):
    rows = [["S2C", "S2F", "S4"]] + [[None, None, None] for _ in range(8)]
    plant = {(1, 0): 2.78901234, (3, 1): 4.98765432, (5, 2): 1.12345678, (6, 0): 3.45678901}
    noise = _noise(24, 3)
    for r in range(8):
        for c in range(3):
            rows[r + 1][c] = plant.get((r, c), noise[r * 3 + c])
    assert by_rule(scan_only(tmp_path, {"Fig.S2": rows}), KB)


def test_keyboard_tail_two_cells_with_seven_digit_runs(tmp_path):
    # Track 4U: fewer than 3 distinct typed values is no longer enough.
    rows = _kb_sheet([3.1234567, 8.4321098])
    assert by_rule(scan_only(tmp_path, {"Fig": rows}), KB) == []


@pytest.mark.parametrize(
    "case",
    ["k_over_81", "k_over_810", "constant_placeholder", "two_short_cells", "step_column", "few_digits", "metadata_sheet"],
)
def test_keyboard_tail_negative_controls(tmp_path, case):
    sheet = "Fig"
    if case == "k_over_81":
        # 1/81 = .012345679..., 10/81 = .12345679..., 80/81 = .98765432...: arithmetic, not typing.
        vals = [round(k / 81, 9) for k in (1, 10, 80, 9, 0.1)] + [round(k / 810, 10) for k in (1, 100)] + _noise(6, 4)
    elif case == "k_over_810":
        vals = [round(k / 810, 10) for k in (1, 10, 80, 100, 800)] + _noise(6, 5)
    elif case == "constant_placeholder":
        vals = [0.123456] * 5 + _noise(8, 6)
    elif case == "two_short_cells":
        vals = [10.123456, 3.987654] + _noise(8, 7)
    elif case == "step_column":
        vals = [round(0.123456 * i, 6) for i in range(1, 12)]
    elif case == "few_digits":
        vals = [0.12345, 0.98765, 0.54321, 0.23456] + _noise(6, 8)
    else:
        vals = [10.12345678, 3.9876543, 0.12345678, 5.12345678] + _noise(6, 9)
        sheet = "senseInfo"
    assert not by_rule(scan_only(tmp_path, {sheet: _col_rows(vals)}, f"{case}.xlsx"), KB), case


def test_keyboard_helpers():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert v10._fraction_digits(0.12345678) == "12345678"
    assert v10._keyboard_runs("0123450") == ["012345"]
    assert v10._keyboard_runs("987654") == ["987654"]
    assert v10._keyboard_runs("321098") == ["321098"]
    assert v10._keyboard_runs("12345") == []
    assert v10._is_small_rational(10 / 81 + 0, "12345679") and not v10._is_small_rational(0.12345678, "12345678")
    assert v10._is_small_rational(round(80 / 81, 8), "98765432")


def _dt_book(tmp_path, name, cols, headers):
    rows = [headers] + [list(r) for r in zip(*cols)]
    return scan_only(tmp_path, {"Fig": rows}, name)


def _shifted_pair_cols(seed=11, n=24):
    rng = np.random.default_rng(seed)
    a = [round(float(v), 5) for v in rng.uniform(1, 40, n)]
    b = [round(v + 0.1 * int(rng.integers(1, 40)), 5) for v in a]
    return a, b


def test_fractional_tail_positive_control(tmp_path):
    a, b = _shifted_pair_cols()
    assert by_rule(_dt_book(tmp_path, "pos.xlsx", [a, b], ["Control", "Treated"]), FT)


def test_fractional_tail_derived_difference_column_rejected(tmp_path):
    a, b = _shifted_pair_cols(seed=12)
    d = [round(x - y, 5) for x, y in zip(a, b)]
    assert not by_rule(_dt_book(tmp_path, "diff.xlsx", [a, b, d], ["Control", "Treated", "Group"]), FT)


@pytest.mark.parametrize("hdrs", [["Delta_CT", "GAPDH_Cq"], ["A", "dCT"], ["difference", "B"]])
def test_fractional_tail_delta_headers_rejected(tmp_path, hdrs):
    a, b = _shifted_pair_cols(seed=13)
    assert not by_rule(_dt_book(tmp_path, "hdr.xlsx", [a, b], hdrs), FT)


@pytest.mark.parametrize(
    "h",
    ["Binding energy (eV)", "Current density (mA/cm2)", "Wavenumber (cm-1)", "Wavelength (nm)", "Raman shift", "2Theta", "m/z", "Retention time", "Voltage (V)", "Potential (V)"],
)
def test_fractional_tail_xaxis_headers_rejected(tmp_path, h):
    a, b = _shifted_pair_cols(seed=14)
    assert not by_rule(_dt_book(tmp_path, "x.xlsx", [a, b], [h, "Signal"]), FT)


def test_within_column_log10_cfu_dilution_rejected(tmp_path):
    vals = [6.53466, 5.53466, 7.33992, 4.33992, 3.08127, 8.4469]
    assert by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals, "Group 1")}, "ctl.xlsx"), WC)
    for hdr in ("log10(CFU/mL)", "CFU"):
        assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals, hdr)}, f"cfu{len(hdr)}.xlsx"), WC)


def test_within_column_arithmetic_progression_rejected(tmp_path):
    # GITT OCV grid: 10.0 mAh/g steps with jittered tails, stored out of order.
    base = [10.0 * k + 0.12345 for k in range(1, 9)]
    vals = [base[i] for i in (3, 0, 5, 1, 7, 2, 6, 4)]
    vals = [round(v, 5) for v in vals] + [round(base[0] + 100.0, 5), round(base[1] + 100.0, 5)]
    assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}, "gitt.xlsx"), WC)


# ---------------------------------------------------------------------------
# Track 4N: keyboard binomial enrichment gate; fractional_tail WM-592/593 guards
# ---------------------------------------------------------------------------


def _random_floats(n, seed):
    rng = np.random.default_rng(seed)
    return [float(f"{v:.15g}") for v in rng.uniform(1.0, 9.0, n)]


def test_keyboard_enrichment_rejects_mid_float_substrings_in_large_sheet(tmp_path):
    vals = _random_floats(10000, 21)
    for i, d in enumerate(("123456", "234567", "345678", "987654", "876543")):
        # 6-digit run buried mid-float, 6+ random digits after it.
        vals[i * 1000] = float(f"1.{'31'}{d}{'7041825'}")
    rows = _col_rows(vals, "Group 1")
    assert not by_rule(scan_only(tmp_path, {"Fig": rows}, "bigrand.xlsx"), KB)


def test_keyboard_tail_anchor_drops_mid_float_runs(tmp_path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert [r for e, r in v10._keyboard_run_spans("45678912")] == ["456789"]
    assert v10._keyboard_run_spans("45678912")[0][0] == 6  # 2 digits after the run: kept
    assert v10._keyboard_run_spans("121098736366138")[0][0] == 7  # 9 after: dropped


def test_keyboard_emits_p_value_and_n_long_cells(tmp_path):
    rows = _kb_sheet([10.12345678, 3.5432109, 0.12345678, 7.6543210987, 5.12345678])
    (h,) = by_rule(scan_only(tmp_path, {"Fig": rows}, "pv.xlsx"), KB)
    assert h["p_value"] < 1e-6 and h["n_long_cells"] >= 5


def test_keyboard_9824_tail_anchored_in_100_cell_sheet(tmp_path):
    vals = _noise(100, 22)
    typed = ["120.45678912", "15.1234567", "58.7890123", "1.93456789", "1.978901234"]
    for i in range(32):
        vals[i * 3] = float(typed[i % 5]) + (i // 5) * 1e-0 * 0 + (i // 5) * 100.0
    (h,) = by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals, "Group 1")}, "t9824.xlsx"), KB)
    assert h["p_value"] < 1e-30


def _ft_two(tmp_path, a, b, hdrs, extra=()):
    return by_rule(_dt_book(tmp_path, "g.xlsx", [a, b, *extra], hdrs), FT)


def test_ft_underflow_rejected(tmp_path):
    a = [0.0] + [round(1e-51 * (i + 2), 55) for i in range(11)]
    b = [1e-51 * (i + 1) for i in range(12)]
    assert not _ft_two(tmp_path, a, b, ["P-value A", "P-value B"])


@pytest.mark.parametrize("kind", ["x100", "x0.01", "x1000p1"])
def test_ft_exact_scaling_rejected(tmp_path, kind):
    a, _ = _shifted_pair_cols(seed=31)
    f = {"x100": lambda v: round(v * 100, 7), "x0.01": lambda v: round(v * 0.01, 7), "x1000p1": lambda v: round(1000 * v + 1, 5)}[kind]
    assert not _ft_two(tmp_path, a, [f(v) for v in a], ["Control", "Treated"])


def test_ft_sii_nlr_rejected(tmp_path):
    a, b = _shifted_pair_cols(seed=32)
    assert _ft_two(tmp_path, a, b, ["Control", "Treated"])
    assert not _ft_two(tmp_path, a, b, ["SII", "NLR"])
    assert not _ft_two(tmp_path, a, b, ["TG/HDL", "LDL/HDL"])


@pytest.mark.parametrize("h", ["TotalGrayVol", "CortexVol", "Range", "Error", "Latitude", "Longitude", "Magnetic field", "Barycenter", "Lin centrality", "dPSI"])
def test_ft_new_benign_headers_rejected(tmp_path, h):
    a, b = _shifted_pair_cols(seed=33)
    assert not _ft_two(tmp_path, a, b, [h, "Signal"])


def test_ft_shared_blank_subtraction_rejected(tmp_path):
    rng = np.random.default_rng(34)
    n = 24
    blank = [round(float(v), 5) for v in rng.uniform(0, 1, n)]
    cols = [[round(float(rng.integers(1, 40)) + bl, 5) for bl in blank] for _ in range(4)]
    assert not by_rule(_dt_book(tmp_path, "blank.xlsx", cols, ["A", "B", "C", "D"]), FT)


# ---------------------------------------------------------------------------
# Track 4P: symmetric_triplicate_progression (#9908-style), DA / FT hardening
# ---------------------------------------------------------------------------

ST = "symmetric_triplicate_progression"


def _progression_column(seed=9908, blocks=12, dp=5, noisy_every=3):
    """Replicate triplicates; every `noisy_every`th block is ordinary noise, the rest are [m-d, m, m+d]."""
    rng = np.random.default_rng(seed)
    col = []
    for k in range(blocks):
        m = round(float(rng.uniform(0.5, 9.0)), dp)
        if k % noisy_every == noisy_every - 1:
            col += [round(float(m + rng.normal(0, 0.2)), dp) for _ in range(3)]
        else:
            d = round(float(rng.uniform(0.01, 0.4)), dp)
            col += [round(m - d, dp), m, round(m + d, dp)]
    return col


def _st_rows(cols, headers):
    return [headers] + [list(r) for r in zip(*cols)]


def test_symmetric_triplicates_9908_style(tmp_path):
    cols = [_progression_column(seed=s) for s in (9908, 9909, 9910)]
    rows = _st_rows(cols, ["DGAT1A rep 1", "DGAT1A rep 2", "DGAT1A rep 3"])
    hits = by_rule(scan_only(tmp_path, {"Sheet1": rows}, "st.xlsx"), ST)
    assert len(hits) == 1
    h = hits[0]
    assert h["orientation"] == "rows" and h["n_symmetric"] >= 18
    assert h["n_tested"] >= h["n_symmetric"] and h["distinct_steps"] >= 3
    assert h["p_value"] < 1e-6 and h["examples"] and h["blocks"] and h["sheet"] == "Sheet1"


def test_symmetric_triplicates_horizontal_groups(tmp_path):
    rng = np.random.default_rng(91)
    rows = [[f"S{i}" for i in range(9)]]
    for _ in range(14):
        row = []
        for _ in range(3):
            m, d = round(float(rng.uniform(1, 9)), 5), round(float(rng.uniform(0.01, 0.4)), 5)
            row += [round(m - d, 5), m, round(m + d, 5)]
        rows.append(row)
    hits = by_rule(scan_only(tmp_path, {"Sheet1": rows}, "sth.xlsx"), ST)
    assert hits and hits[0]["orientation"] == "columns"


def test_symmetric_triplicates_is_a_worker_rule():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert ST in v10.V10_NEW_RULES and ST in v10.V10_RULES


@pytest.mark.parametrize(
    "case", ["time_axis", "step_grid", "summary_cols", "low_precision", "integers", "few_blocks", "same_step", "random"]
)
def test_symmetric_triplicates_negative_controls(tmp_path, case):
    rng = np.random.default_rng(5)
    headers = ["Rep 1"]
    if case == "time_axis":
        cols = [[round(0.12345 * i, 5) for i in range(36)]]
        headers = ["Signal"]
    elif case == "step_grid":
        cols = [[round(1.00001 + 0.25001 * (i % 3), 5) + (i // 3) * 3.7 * (1 + 0.0 * i) for i in range(36)]]
        cols = [[round(v, 5) for v in cols[0]]]
        headers = ["Signal"]
    elif case == "summary_cols":
        m = [round(float(rng.uniform(1, 9)), 5) for _ in range(14)]
        sd = [round(float(rng.uniform(0.01, 0.4)), 5) for _ in range(14)]
        cols = [[round(a - b, 5) for a, b in zip(m, sd)], m, [round(a + b, 5) for a, b in zip(m, sd)]]
        headers = ["Mean-SD", "Mean", "Mean+SD"]
    elif case == "low_precision":
        cols = [[round(v, 2) for v in _progression_column(dp=2)]]
        cols = [[round(v, 2) for v in cols[0]]]
    elif case == "integers":
        cols = [[float(v) for v in (_progression_column(dp=0))]]
    elif case == "few_blocks":
        cols = [_progression_column(blocks=12, noisy_every=1)]
        cols[0][0:3] = [1.12345, 1.22345, 1.32345]
        cols[0][3:6] = [2.12345, 2.32345, 2.52345]
    elif case == "same_step":
        base = [round(float(rng.uniform(1, 9)), 5) for _ in range(12)]
        cols = [[v for m in base for v in (round(m - 0.1, 5), m, round(m + 0.1, 5))]]
    else:
        cols = [[round(float(rng.uniform(1, 9)), 5) for _ in range(60)]]
    assert not by_rule(scan_only(tmp_path, {"Sheet1": _st_rows(cols, headers)}, f"{case}.xlsx"), ST), case


def test_symmetric_triplicates_formula_columns_rejected(tmp_path):
    col = _progression_column()
    rows = [["Rep 1"]] + [[f"=0+{v}"] for v in col]
    assert not by_rule(scan_only(tmp_path, {"Sheet1": rows}, "stf.xlsx"), ST)


def test_symmetric_triplicates_null_workbook_silent(tmp_path):
    rng = np.random.default_rng(3)
    cols = [[round(float(rng.normal(5, 2)), 6) for _ in range(300)] for _ in range(8)]
    assert not by_rule(scan_only(tmp_path, {"Sheet1": _st_rows(cols, [f"S{i}" for i in range(8)])}, "stn.xlsx"), ST)


@pytest.mark.parametrize("kind", ["sevenths", "ninths", "elevenths", "twelfths"])
def test_digit_alphabet_rejects_rationals_and_ordinary_decimals(tmp_path, kind):
    rng = np.random.default_rng(598)
    den = {"sevenths": 7, "ninths": 9, "elevenths": 11, "twelfths": 12}.get(kind)
    if den:
        sus = [[round(int(rng.integers(1, 400)) / den, 4) for _ in range(30)] for _ in range(3)]
    else:
        raise AssertionError(kind)
    cols = uniform_cols(rng, 30, 3) + sus
    assert not by_rule(scan_only(tmp_path, {"Fig": table(cols)}, f"{kind}.xlsx"), DA), kind


def test_digit_alphabet_precision_gate():
    """>= 5 dp tails keep the base bound; 2-4 dp suspects need a far stricter binomial p-value."""
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    hi, lo = np.full(40, 7), np.full(40, 3)
    assert v10._genuine_precision_anomaly(hi, 1e-9)
    assert not v10._genuine_precision_anomaly(lo, 1e-9)
    assert v10._genuine_precision_anomaly(lo, 1e-22)  # the #9786 3-dp positive still passes


def _isotope_cols(seed=600, n=24):
    rng = np.random.default_rng(seed)
    d18 = [round(float(rng.uniform(-14, -4)), 2) for _ in range(n)]
    dD = [round(float(rng.uniform(-100, -30)), 2) for _ in range(n)]
    dex = [round(a - 8 * b, 2) for a, b in zip(dD, d18)]
    return d18, dD, dex


def test_ft_isotope_d_excess_rejected(tmp_path):
    d18, dD, dex = _isotope_cols()
    cols = [dD, d18, dex]
    assert not by_rule(_dt_book(tmp_path, "iso.xlsx", cols, ["δ2H", "δ18O", "d-excess"]), FT)


@pytest.mark.parametrize("ratio", [10.0, 100.0, 1000.0, 0.1, 0.001])
def test_ft_power_of_ten_unit_conversion_rejected(tmp_path, ratio):
    a, _ = _shifted_pair_cols(seed=41)
    assert not _ft_two(tmp_path, a, [round(v * ratio, 7) for v in a], ["mg/g", "µg/g"])


def test_ft_unit_conversion_with_minority_ratio_rows_still_detected(tmp_path):
    a, b = _shifted_pair_cols(seed=42)
    b2 = [round(v * 10, 7) if i < 6 else v for i, v in enumerate(b)]  # only 25% exact x10 rows
    assert _ft_two(tmp_path, a, b2, ["Control", "Treated"])


@pytest.mark.parametrize("hdrs", [["Shannon entropy", "Signal"], ["Haralick contrast", "Signal"], ["Entropy_A", "Entropy_B"]])
def test_ft_entropy_haralick_headers_rejected(tmp_path, hdrs):
    a, b = _shifted_pair_cols(seed=43)
    assert not _ft_two(tmp_path, a, b, hdrs)


@pytest.mark.parametrize("offset", [0.1, 1.0])
def test_ft_raw_ct_additive_offset_still_detected(tmp_path, offset):
    """#9921/#9870: fabricating a Ct curve by adding +0.1/+1.0 must not be suppressed."""
    rng = np.random.default_rng(9921)
    a = [round(float(v), 5) for v in rng.uniform(15, 35, 24)]
    b = [round(v + offset * int(rng.integers(1, 6)), 5) for v in a]
    assert _ft_two(tmp_path, a, b, ["Ct control", "Ct treated"])


# ---------------------------------------------------------------------------
# Track 4R: 1/81-family rational guard (WM-606)
# ---------------------------------------------------------------------------


def test_keyboard_rational_81_family_rejected(tmp_path):
    # 42976/810000 pixel->mm2 style and 532/81000 BH-FDR q-values, printed to float precision.
    vals = [42976 / 810000, 532 / 81000, 1 / 81, 80 / 81, 7 / 810, 3 / 8100] + _noise(8, 11)
    assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}, "r81.xlsx"), KB)
    vals = [round(v, 12) for v in vals[:6]] + _noise(8, 12)
    assert not by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals)}, "r81b.xlsx"), KB)


def test_keyboard_81_cycle_skip_and_genuine_runs():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert v10._is_81_family_rational(532 / 81000, v10._fraction_digits(532 / 81000))
    assert v10._has_81_cycle_skip("0123456790123")
    assert v10._has_81_cycle_skip("9876543209876")
    for typed in (0.123456, 0.2345678, 0.6789012345, 0.54321, 0.12345678, 0.98765432):
        d = v10._fraction_digits(typed)
        assert not v10._has_81_cycle_skip(d), typed
    for typed in (0.123456, 0.2345678, 0.3456789, 0.12345678, 0.4567891):
        assert not v10._is_81_family_rational(typed, v10._fraction_digits(typed)), typed


def test_keyboard_genuine_runs_still_caught_after_81_guard(tmp_path):
    rows = _kb_sheet([10.2345678, 3.5432109, 0.6543210, 7.12345678, 5.2345678])
    assert by_rule(scan_only(tmp_path, {"Fig": rows}, "g.xlsx"), KB)


# ---------------------------------------------------------------------------
# Track 4S: WM-609 live false-positive hardening
# ---------------------------------------------------------------------------


def _scan_st(tmp_path, cols, headers, name="s.xlsx"):
    return by_rule(scan_only(tmp_path, {"Sheet1": _st_rows(cols, headers)}, name), ST)


def _piecewise_linear(n, seed, seg=30):
    """Smooth curve of linear segments with varying slopes: many exact [m-d, m, m+d] triplets at 5 dp."""
    rng = np.random.default_rng(seed)
    y = [0.5]
    while len(y) < n:
        k = round(float(rng.uniform(-0.05, 0.05)), 4)
        for _ in range(seg):
            y.append(round(y[-1] + k, 5))
    return y[:n]


def test_st_piecewise_curve_is_flagged_without_guards():
    """Control: the smooth curve has exact triplets, so the negatives below genuinely exercise the guards."""
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    y = np.array(_piecewise_linear(600, 1))
    tested, sym = v10._symmetric_blocks(y, v10.decimals_array(y))
    assert len(sym) >= 4 and len({round(abs(d), 6) for _, d in sym}) >= 3


def test_st_smooth_stm_curve_with_bias_axis_rejected(tmp_path):
    bias = [round(-0.5 + 0.00221 * i, 5) for i in range(452)]
    assert not _scan_st(tmp_path, [bias, _piecewise_linear(452, 3)], ["Bias (V)", "dI/dV"], "stm.xlsx")


def test_st_smooth_curve_without_axis_column_rejected(tmp_path):
    assert not _scan_st(tmp_path, [_piecewise_linear(600, 1)], ["Absorbance"], "ftir.xlsx")


def test_st_radial_grid_rejected(tmp_path):
    r = [round(0.05 * i, 5) for i in range(1, 300)]
    assert not _scan_st(tmp_path, [r, _piecewise_linear(299, 2)], ["r [fm]", "rho"], "rad.xlsx")


@pytest.mark.parametrize("start", [0, 1])
def test_st_small_integer_lattice_16s_counts_rejected(tmp_path, start):
    rng = np.random.default_rng(16)
    col = []
    for _ in range(40):
        n = int(rng.integers(20000, 90000))
        col += [round((start + k) / n, 6) for k in range(3)]
    assert not _scan_st(tmp_path, [col], ["Rel. abundance"], f"16s{start}.xlsx")


def test_st_lattice_helper_is_what_blocks_16s(tmp_path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert v10._small_lattice_triplet(0.0, 1 / 31000) and v10._small_lattice_triplet(1 / 31000, 1 / 31000)
    assert not v10._small_lattice_triplet(0.37, 0.05)


def test_st_low_density_coincidences_rejected(tmp_path):
    rng = np.random.default_rng(7)
    col = [round(float(rng.uniform(1, 9)), 5) for _ in range(1200)]
    for base in (60, 360, 720, 900, 1020, 1140):
        m, d = col[base + 1], round(float(rng.uniform(0.01, 0.4)), 5)
        col[base : base + 3] = [round(m - d, 5), m, round(m + d, 5)]
    # 6 / 400 blocks = 1.5 % < 25 %: random-column coincidences, even though p-value alone would pass
    assert not _scan_st(tmp_path, [col], ["Rep 1"], "low.xlsx")


def test_st_9908_style_with_label_column_still_caught(tmp_path):
    cols = [_progression_column(seed=s, blocks=40) for s in (9908, 9909, 9910)]
    rows = [["Gene", "DGAT1A 1", "DGAT1A 2", "DGAT1A 3"]] + [[f"gene{i // 3}", *(c[i] for c in cols)] for i in range(120)]
    assert by_rule(scan_only(tmp_path, {"Sheet1": rows}, "st40.xlsx"), ST)


def test_st_helpers():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert v10._is_smooth_curve(np.array(_piecewise_linear(300, 5)))
    assert not v10._is_smooth_curve(np.array(_progression_column(blocks=20)))
    assert v10._has_long_x_axis(np.arange(60.0).reshape(-1, 1))
    assert not v10._has_long_x_axis(np.arange(20.0).reshape(-1, 1))


def test_monotone_share_helper():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    assert v10._monotone_share(np.arange(10.0)) == 1.0
    assert v10._monotone_share(np.array([1.0, 3, 2, 5, 4, 6, 1])) < 0.9


def _sheet_cols(tmp_path, cols, headers, name):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    path = make_book(tmp_path / name, {"Fig": _st_rows(cols, headers)})
    (sheet,) = v10.load(path, name, [v10.PAPER_CELLS])
    return v10, v10.columns_of(sheet)


def test_ft_shared_tail_clique_guard_distinguishes_buffer_from_integer_shifts(tmp_path):
    rng = np.random.default_rng(218405)
    n = 60
    blank = rng.random(n)
    # 218405-style: raw replicates minus one shared buffer; tails agree on ~36 % of rows, diffs arbitrary
    buf = []
    for _ in range(6):
        raw = rng.uniform(1, 40, n)
        buf.append([round(float(v), 5) for v in np.where(rng.random(n) < 0.6, np.floor(raw) + blank, raw)])
    v10, cols = _sheet_cols(tmp_path, buf, list("ABCDEF"), "buf.xlsx")
    a, b = cols[0], cols[1]
    for kind, ia, ib in v10.alignments(a, b):
        assert v10._is_nonintegral_shared_tail_clique(a, b, ia)
        break
    # #9908-style: six genes shifted by exact integers / 0.1 multiples off one base: never suppressed here
    base = rng.uniform(1, 40, n)
    clique = [[round(float(v + 0.1 * rng.integers(0, 50)), 5) for v in base] for _ in range(6)]
    v10, cols = _sheet_cols(tmp_path, clique, list("ABCDEF"), "int.xlsx")
    a, b = cols[0], cols[1]
    for kind, ia, ib in v10.alignments(a, b):
        assert not v10._is_nonintegral_shared_tail_clique(a, b, ia)
        break


def test_ft_integer_shifted_pair_still_caught_with_many_columns(tmp_path):
    a, b = _shifted_pair_cols(seed=77)
    rng = np.random.default_rng(78)
    noise = [[round(float(v), 5) for v in rng.uniform(1, 40, len(a))] for _ in range(3)]
    assert by_rule(_dt_book(tmp_path, "keep.xlsx", [a, b, *noise], ["Control", "Treated", "N1", "N2", "N3"]), FT)


def test_ft_uniform_step_residual_rejected(tmp_path):
    rng = np.random.default_rng(219957)
    n = 40
    x = [round(0.1 * i, 1) for i in range(n)]
    a = [round(float(v), 5) for v in rng.uniform(1, 9, n)]
    b = [round(av + xv, 5) for av, xv in zip(a, x)]
    # 1-dp residual that is monotonic but not perfectly linear (so is_linear_in_index alone does not catch it)
    x2 = [round(0.1 * int(i + i * i / 40), 1) for i in range(n)]
    b2 = [round(av + xv, 5) for av, xv in zip(a, x2)]
    assert not by_rule(_dt_book(tmp_path, "res.xlsx", [a, b], ["Control", "Treated"]), FT)
    assert not by_rule(_dt_book(tmp_path, "res2.xlsx", [a, b2], ["Control", "Treated"]), FT)


def test_ft_residual_matching_axis_column_rejected(tmp_path):
    rng = np.random.default_rng(219958)
    n = 40
    axis = sorted(round(float(v), 4) for v in rng.uniform(0, 30, n))
    a = [round(float(v), 5) for v in rng.uniform(1, 9, n)]
    b = [round(av + xv, 5) for av, xv in zip(a, axis)]
    assert not by_rule(_dt_book(tmp_path, "res3.xlsx", [a, b, axis], ["Control", "Treated", "Position"]), FT)


def test_ft_residual_axis_helper(tmp_path):
    rng = np.random.default_rng(1)
    n = 30
    a = [round(float(v), 5) for v in rng.uniform(1, 9, n)]
    x2 = [round(0.1 * int(i + i * i / 40), 1) for i in range(n)]
    v10, cols = _sheet_cols(tmp_path, [a, [round(p + q, 5) for p, q in zip(a, x2)]], ["Control", "Treated"], "h.xlsx")
    ia = ib = np.arange(n)
    assert v10._is_residual_axis(cols[0], cols[1], ia, ib)
    shifted = [round(p + float(v), 5) for p, v in zip(a, rng.uniform(0, 3, n))]
    v10, cols = _sheet_cols(tmp_path, [a, shifted], ["Control", "Treated"], "h2.xlsx")
    assert not v10._is_residual_axis(cols[0], cols[1], ia, ib)


# ---------------------------------------------------------------------------
# Track 4T: float32 ULP quantization (220704) and arithmetic-progression shift (220761)
# ---------------------------------------------------------------------------


def _f32_pair(seed, quantized, n=24):
    rng = np.random.default_rng(seed)
    if quantized:  # float32 casts inside one binade [16384, 32768): ULP 2**-9, integer shifts stay exact
        a = [float(np.float32(v)) for v in rng.uniform(17000, 30000, n)]
    else:
        a = [round(float(v), 5) for v in rng.uniform(17000, 30000, n)]
    b = [v + int(rng.integers(1, 40)) for v in a]
    return a, b


def test_ft_float32_quantized_large_values_rejected(tmp_path, monkeypatch):
    a, b = _f32_pair(220704, True)
    assert not by_rule(_dt_book(tmp_path, "f32.xlsx", [a, b], ["Control", "Treated"]), FT)
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    monkeypatch.setattr(v10, "_is_float32_quantized", lambda v: False)  # falsifiable: fires without the guard
    assert by_rule(_dt_book(tmp_path, "f32b.xlsx", [a, b], ["Control", "Treated"]), FT)


def test_ft_float64_large_values_still_caught(tmp_path):
    a, b = _f32_pair(220705, False)
    assert by_rule(_dt_book(tmp_path, "f64.xlsx", [a, b], ["Control", "Treated"]), FT)


def test_ft_arithmetic_progression_helper():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    x = np.array([-1.234, -2.345, -3.456, -4.567, -5.678, -6.789])
    assert v10._is_arithmetic_progression_shift(x, x + np.array([-0.2, -0.4, -0.6, -0.8, -1.0, -1.2]))
    # #9928 / #9931-style irregular shifts are not ramps
    assert not v10._is_arithmetic_progression_shift(x, x + np.array([60, 71, 63, 84, 66, 79.0]))
    assert not v10._is_arithmetic_progression_shift(x, x + np.array([0.5, 0.3, 0.2, 0.1, 0.2, 0.4]))
    # constant offset has zero second difference: not a ramp (handled elsewhere)
    assert not v10._is_arithmetic_progression_shift(x, x + 0.5)


def test_ft_che_linear_ramp_rejected_and_irregular_kept(tmp_path, monkeypatch):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    rng = np.random.default_rng(220761)
    a = [round(float(v), 5) for v in rng.uniform(1, 40, 14)]
    # -0.2 n eV ramp on 8 rows, remaining rows unshifted (so the whole column is not index-linear)
    ramp = [round(v + o, 5) for v, o in zip(a, [-0.2 * (i + 1) for i in range(8)] + [0.0] * 6)]
    assert not by_rule(_dt_book(tmp_path, "che.xlsx", [a, ramp], ["dG0", "dG_eta"]), FT)
    monkeypatch.setattr(v10, "_is_arithmetic_progression_shift", lambda x, y, **k: False)
    assert by_rule(_dt_book(tmp_path, "che2.xlsx", [a, ramp], ["dG0", "dG_eta"]), FT)
    monkeypatch.undo()
    irregular = [round(v + s, 5) for v, s in zip(a, [0.5, 0.3, 0.2, 0.1, 0.2, 0.4, 0.7, 0.9, 0.2, 0.6, 0.1, 0.3, 0.8, 0.4])]
    assert by_rule(_dt_book(tmp_path, "irr.xlsx", [a, irregular], ["Control", "Treated"]), FT)


# ---------------------------------------------------------------------------
# Track 4U: distinct-value keyboard scoring, ADC / model guards on symmetric triplicates
# ---------------------------------------------------------------------------


def _wide_noise(n, seed):
    rng = np.random.default_rng(seed)
    return [float(v) for v in rng.uniform(1.0, 90.0, n)]  # full float64 precision


def test_keyboard_tail_repeated_constant_rejected(tmp_path):
    vals = _wide_noise(17500, 222409)
    consts = [0.7235797947345678, 0.8123456789012345]
    for i in range(45):
        vals[i * 300] = consts[i % 2]
    hits = by_rule(scan_only(tmp_path, {"Sim": _col_rows(vals, "Group 1")}, "kbrep.xlsx"), KB)
    assert hits == []


def test_keyboard_tail_five_distinct_values_caught_in_large_sheet(tmp_path):
    vals = _wide_noise(2000, 5)
    for i, v in enumerate([10.12345678, 3.5432109, 0.12345678, 7.6543210987, 5.12345678]):
        vals[i * 300] = v
    hits = by_rule(scan_only(tmp_path, {"Fig": _col_rows(vals, "Group 1")}, "kb5.xlsx"), KB)
    assert len(hits) == 1 and hits[0]["n_distinct"] >= 5


def test_symmetric_triplicates_adc_lattice_rejected(tmp_path):
    u = 0.00061
    rng = np.random.default_rng(222815)
    col = []
    for k in range(15):
        m = round(float(rng.uniform(0.5, 9.0)), 5)
        d = round(u * (k % 4 + 1), 5)
        col += [round(m - d, 5), m, round(m + d, 5)]
    cols = [col, list(col), list(col)]
    rows = _st_rows(cols, ["Trace A", "Trace B", "Trace C"])
    assert by_rule(scan_only(tmp_path, {"Sheet1": rows}, "adc.xlsx"), ST) == []


def test_symmetric_triplicates_model_sheet_rejected(tmp_path):
    cols = [_progression_column(seed=s) for s in (9908, 9909, 9910)]
    rows = _st_rows(cols, ["rep 1", "rep 2", "rep 3"])
    assert by_rule(scan_only(tmp_path, {"Model Data": rows}, "model.xlsx"), ST) == []


# ---------------------------------------------------------------------------
# Track 4V: small-scale 1/81 keyboard guard (224289/225363) + 45/90-deg angular guard (225058/225716)
# ---------------------------------------------------------------------------


def test_keyboard_small_scale_81_rational_rejected(tmp_path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    for fp in (
        0.000745716820987654,
        0.000725067901234568,
        0.000785679012345679,
        0.00040991512345679,
        0.000159012345679012,
        1.58179012345679e-05,
    ):
        assert v10._is_81_family_rational(fp, v10._fraction_digits(fp))
    for tp in (0.2345678, 1.12345678, 0.0123456):
        assert not v10._is_81_family_rational(tp, v10._fraction_digits(tp))

    vals = [
        0.000745716820987654,
        0.000725067901234568,
        0.000785679012345679,
        0.00040991512345679,
        0.000159012345679012,
        1.58179012345679e-05,
        0.000512319283746512,
        0.000618273645192837,
    ]
    assert by_rule(scan_only(tmp_path, {"S1": _col_rows(vals, "val")}, "fp81.xlsx"), KB) == []


def test_ft_orthogonal_45_90_angular_shifts_rejected_and_small_int_kept(tmp_path):
    rng = np.random.default_rng(225058)
    a = [round(float(v), 5) for v in rng.uniform(5.0, 170.0, 16)]
    ang_offsets = [-45.0, -90.0, -135.0, -180.0, 90.0, 270.0, 45.0, 90.0, -90.0, 180.0, -45.0, 90.0, -135.0, 270.0, 90.0, -90.0]
    b_ang = [round(v + o, 5) for v, o in zip(a, ang_offsets)]
    assert by_rule(_dt_book(tmp_path, "ang.xlsx", [a, b_ang], ["theta1", "theta2"]), FT) == []
    int_offsets = [-2.0, -3.0, -2.0, -4.0, -2.0, -3.0, -2.0, -4.0, 1.0, 2.0, -2.0, -3.0, 1.0, -4.0, -2.0, -3.0]
    b_int = [round(v + o, 5) for v, o in zip(a, int_offsets)]
    assert len(by_rule(_dt_book(tmp_path, "int.xlsx", [a, b_int], ["G184A", "G215A"]), FT)) >= 1


# ---------------------------------------------------------------------------
# Track 4W: 81 * 2^p * 10^k keyboard guard (231456/230223) + piecewise-uniform X-axis guard (234124)
# ---------------------------------------------------------------------------


def test_keyboard_81_times_power_of_two_rejected(tmp_path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    fps = [
        round(1234.567891 / 648.0, 15),
        round(987.654321 / 1296.0, 15),
        round(4567.891234 / 2592.0, 15),
        round(11111.222222 / 5184.0, 15),
        round(17.0 / 12960.0, 15),
        round(53.0 / 64800.0, 15),
    ]
    for fp in fps:
        assert v10._is_81_family_rational(fp, v10._fraction_digits(fp))
    for tp in (0.8123456, 0.4234567, 0.7234567, 1.0023456):
        assert not v10._is_81_family_rational(tp, v10._fraction_digits(tp))


def test_ft_piecewise_uniform_monotonic_xaxis_rejected(tmp_path):
    # 234124: piecewise-uniform delay (ps) X-axis shifted by 1 index
    steps = [0.1] * 10 + [0.4] * 10 + [0.8] * 10 + [1.0] * 10
    x = [0.12345]
    for s in steps:
        x.append(round(x[-1] + s, 5))
    y = x[1:] + [round(x[-1] + 1.0, 5)]
    assert by_rule(_dt_book(tmp_path, "delay.xlsx", [x, y], ["Series A", "Series B"]), FT) == []


# ---------------------------------------------------------------------------
# Track 4X: digit_alphabet prefix & rational guards, midpoint CI/tiny-range guards, keyboard summary-row guard
# ---------------------------------------------------------------------------


def test_da_constant_leading_prefix_and_rational_24_320_rejected(tmp_path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    rng = np.random.default_rng(212583)
    # 212583: 30Si/28Si isotope ratios all starting with 0.03412... followed by uniform digits
    iso_sus = [float(f"0.03412{rng.integers(1000, 9999)}") for _ in range(30)]
    ctl = [round(float(v), 7) for v in rng.uniform(0.1, 0.9, 30)]
    assert by_rule(_dt_book(tmp_path, "iso.xlsx", [iso_sus, ctl], ["30Si/28Si", "Ref"]), DA) == []

    # 234338/212737: k/24 and k/320 rationals rejected by _repeating_third_share
    r24 = np.array([k / 24.0 for k in range(1, 31) if k % 3 != 0])
    dp24 = np.full(len(r24), 8)
    assert v10._repeating_third_share(r24, dp24) >= 0.9
    r320 = np.array([k / 320.0 for k in range(1, 31) if k % 16 != 0])
    dp320 = np.full(len(r320), 6)
    assert v10._repeating_third_share(r320, dp320) >= 0.9


def test_midpoint_ci_headers_and_tiny_range_rejected(tmp_path):
    rng = np.random.default_rng(221867)
    # Tiny-dynamic-range (<0.1%) heatmap around 2.8380
    a = [round(2.8380 + float(v), 6) for v in rng.uniform(-1e-4, 1e-4, 12)]
    c = [round(2.8380 + float(v), 6) for v in rng.uniform(-1e-4, 1e-4, 12)]
    b = [round((x + y) / 2.0, 6) for x, y in zip(a, c)]
    assert by_rule(_dt_book(tmp_path, "tiny.xlsx", [a, b, c], ["Rep1", "Rep2", "Rep3"]), "any_position_midpoint_and_sd_mean") == []

    # Symmetric CI header LCI/Estimate/UCI rejected
    a2 = [round(float(v), 5) for v in rng.uniform(1.0, 10.0, 12)]
    c2 = [round(float(v), 5) for v in rng.uniform(11.0, 20.0, 12)]
    b2 = [round((x + y) / 2.0, 5) for x, y in zip(a2, c2)]
    assert by_rule(_dt_book(tmp_path, "ci.xlsx", [a2, b2, c2], ["LCI", "Mid", "UCI"]), "any_position_midpoint_and_sd_mean") == []


def test_keyboard_summary_mean_row_rejected(tmp_path):
    rows = [["Target", "Model A", "Model B", "Model C"]]
    for i in range(1, 10):
        rows.append([f"T{i}", 0.1 + 0.01 * i, 0.2 + 0.01 * i, 0.3 + 0.01 * i])
    rows.append(["mean", 0.2345678, 1.12345678, 2.3456789])
    assert by_rule(scan_only(tmp_path, {"Res": rows}, "kbmean.xlsx"), KB) == []


# ---------------------------------------------------------------------------
# Track 4Y: Savitzky-Golay 2261 keyboard guard, rational-diff / header / dyadic FT guards,
# opposing-offset top-header & t=0 zeroing guards, Prism amino-acid 'K' & nested-cutoff guards
# ---------------------------------------------------------------------------


def test_track4y_keyboard_savitzky_golay_2261_rejected_and_tp_preserved():
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    # 246092: BLI sensorgram smoothed with Savitzky-Golay denominator 2261 = 7*17*19
    fps = [
        0.388844834321097,
        0.388373965678904,
        0.264352343210968,
        0.0792787565678904,
        0.304336256789032,
    ]
    for fp in fps:
        assert v10._is_81_family_rational(fp, v10._fraction_digits(fp)), fp

    # #10214 Nature Energy 2026: 9-12-digit typed keyboard runs must remain undetected by rational filter
    tps = [
        23.12345678901,
        24.876543210987,
        25.98765432109,
    ]
    for tp in tps:
        assert not v10._is_81_family_rational(tp, v10._fraction_digits(tp)), tp


def test_track4y_ft_rational_diff_lattice_and_dyadic_and_headers(tmp_path):
    from batch_scanner.detectors import source_data_forensics_v10 as v10

    rng = np.random.default_rng(244462)
    base = rng.uniform(10.0, 50.0, 60)

    # 245741: 100% half-integer (k/2) differences
    steps_half = rng.integers(-20, 21, 60) / 2.0
    assert v10._is_rational_difference_lattice(steps_half)

    # 244462 (k/23) and 244911 (k/21): CCD multi-scan difference lattice
    assert v10._is_rational_difference_lattice(rng.integers(-50, 51, 60) / 23.0)
    assert v10._is_rational_difference_lattice(rng.integers(-50, 51, 60) / 21.0)

    # #10215 / #10216 positive controls: all-integer (or 89% integer + random floats) MUST NOT be suppressed!
    int_shifts = np.array([0, 0, 0, -1, -2, -3, -4, -5, -1, -2, -3, -4], dtype=float)
    assert not v10._is_rational_difference_lattice(int_shifts)
    mixed = np.concatenate([rng.integers(-5, 6, 24).astype(float), rng.uniform(0.11111, 0.98765, 3)])
    assert not v10._is_rational_difference_lattice(mixed)

    # 245754: 6-dp rounded dyadic k/1024 values >= 1e4
    dyadic = np.array([123456.0 + k / 1024.0 for k in (844, 57 * 16, 123, 455, 777, 901)])
    dyadic_6dp = np.round(dyadic, 6)
    assert v10._is_float32_quantized(dyadic_6dp)

    # 246419 (lat/lng), 244788 (Pos/PosStart), 246747 (Ec (eV)/Ev (Ev)), 246203 (Independent Variable)
    x = [round(float(v), 5) for v in base[:15]]
    y = [round(v + float(k), 5) for v, k in zip(x, [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5])]
    for h1, h2 in [
        ("lat", "lng"),
        ("Pos", "PosStart"),
        ("Ec (eV)", "Ev (Ev)"),
        ("Independent Variable", "Independent Variable"),
    ]:
        assert by_rule(_dt_book(tmp_path, "hdr.xlsx", [x, y], [h1, h2]), FT) == [], (h1, h2)


def test_track4y_opposing_offset_top_header_and_t0_zeroing_rejected(tmp_path):
    # 200263: two growth curves in same column each subtracting their own t=0 value
    rows = [["Raw", "S2E"]]
    for i in range(6):
        r = i + 2
        rows.append([round(0.04 + 0.03 * i, 4), f"=A{r}-0.04"])
    for i in range(6):
        r = i + 8
        rows.append([round(0.01 + 0.02 * i, 4), f"=A{r}-0.01"])
    assert by_rule(scan_only(tmp_path, {"Sheet1": rows}, "t0.xlsx"), "opposing_group_offset_formula") == []

    # 246156 / 233943: top-of-sheet banner header ("Composite Strat. Pos. (m)" / "Ct-ave.GAPDH")
    rows2 = [["Composite Strat. Pos. (m)", None], ["Raw", "Adjusted"]]
    for i in range(6):
        r = i + 3
        rows2.append([10.0 + 1.3 * i, f"=A{r}-44.5"])
    for i in range(6):
        r = i + 9
        rows2.append([10.0 + 1.7 * i, f"=A{r}-15.0"])
    assert by_rule(scan_only(tmp_path, {"Sheet1": rows2}, "strat.xlsx"), "opposing_group_offset_formula") == []


def test_track4y_prism_proteomics_k_rows_rejected(tmp_path):
    # 245785: MaxQuant table where every row has amino acid 'K' in col 1 (matches PRISM_LABEL 'k')
    rows = [["Amino acid", "Score", "Delta score"]]
    for i in range(1, 15):
        val = round(40.1234 + i * 3.1415, 4)
        rows.append(["K", val, val])
    assert by_rule(scan_only(tmp_path, {"K-MUb_site": rows}, "mq.xlsx"), "prism_duplicate_fit_stats") == []
