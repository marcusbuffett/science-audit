"""Unit tests for the 3 new v10 high-precision detectors, worker wiring, and triage_prefilter."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from batch_scanner import worker
from batch_scanner.detectors import source_data_forensics_v10 as v10

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import triage_prefilter as tp  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_book(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append([None if v is None else v for v in row])
    wb.save(path)
    return path


def scan_only(tmp_path: Path, sheets: dict[str, list[list]], name: str = "case.xlsx") -> list[dict]:
    return v10.scan_paper([make_book(tmp_path / name, sheets)], only=True)


def by_rule(hits: list[dict], rule: str) -> list[dict]:
    return [h for h in hits if h["rule"] == rule]


# ---------------------------------------------------------------------------
# Detector 1: batch_v10/opposing_group_offset_formula (#9421 & #9417)
# ---------------------------------------------------------------------------

def test_opposing_group_offset_9421_same_column(tmp_path):
    """#9421 pattern: Group 1 adds +4 mmHg and Group 2 subtracts -4 mmHg in SBP."""
    rng = np.random.default_rng(9421)
    rows = [["Group", "Raw_SBP", "Published_SBP"]]
    for i in range(1, 21):
        r = i + 1
        rows.append(["Control", round(float(rng.normal(113.5, 5.5)), 2), f"=B{r}+4"])
    for i in range(21, 41):
        r = i + 1
        rows.append(["HTN", round(float(rng.normal(126.5, 6.5)), 2), f"=B{r}-4"])

    hits = by_rule(scan_only(tmp_path, {"H0M0": rows}), "opposing_group_offset_formula")
    assert hits
    hit = next(h for h in hits if h["mode"] == "opposing_signs")
    assert hit["positive_offset"] == pytest.approx(4.0)
    assert hit["negative_offset"] == pytest.approx(-4.0)
    assert hit["n_positive"] == 20 and hit["n_negative"] == 20


def test_opposing_group_offset_9421_partitioned_columns(tmp_path):
    """#9421 exact layout: Col H = F+4 on rows 2-21, Col J = H-4 on rows 22-41."""
    rng = np.random.default_rng(9422)
    rows = [["Group", "F_raw", "G_pad", "H_col", "I_pad", "J_col"]]
    for r in range(2, 22):
        rows.append(["Control", round(float(rng.normal(113, 5)), 2), None, f"=B{r}+4", None, None])
    for r in range(22, 42):
        rows.append(["HTN", None, None, round(float(rng.normal(126, 6)), 2), None, f"=D{r}-4"])

    hits = by_rule(scan_only(tmp_path, {"H0M0": rows}), "opposing_group_offset_formula")
    assert any(h["mode"] == "opposing_signs" for h in hits)


def test_opposing_group_offset_9417_competing_algorithms(tmp_path):
    """#9417 pattern: proposed method subtracts varying deductions while competitors add +1 and +1.5."""
    rng = np.random.default_rng(9417)
    rows = [["Step", "Raw_Proposed", "Pub_Proposed", "Raw_IACO", "Pub_IACO", "Raw_APF", "Pub_APF"]]
    for i in range(25):
        r = i + 2
        deduction = round(0.5 + 0.6 * i, 3)
        rows.append([
            f"p{i + 1}",
            round(float(rng.uniform(10, 40)), 3),
            f"=B{r}-{deduction}",
            round(float(rng.uniform(10, 40)), 3),
            f"=D{r}+1",
            round(float(rng.uniform(10, 40)), 3),
            f"=F{r}+1.5",
        ])

    hits = by_rule(scan_only(tmp_path, {"Bench": rows}), "opposing_group_offset_formula")
    modes = {h["mode"] for h in hits}
    assert "opposing_signs" in modes
    assert "unequal_group_offsets" in modes


@pytest.mark.parametrize(
    "case",
    ["blank_cell_ref", "blank_header", "qpcr_ddct", "kelvin_datum", "stacked_ladder"],
)
def test_opposing_group_offset_negative_controls(tmp_path, case):
    rng = np.random.default_rng(100)
    vals1 = rng.uniform(20, 80, 20).round(4)
    vals2 = rng.uniform(20, 80, 20).round(4)
    if case == "blank_cell_ref":
        rows = [["Blank", "RawA", "NetA", "RawB", "NetB"]]
        for i in range(20):
            r = i + 2
            rows.append([0.045 if i == 0 else None, float(vals1[i]), f"=B{r}-$A$2", float(vals2[i]), f"=D{r}-$A$2"])
    elif case == "blank_header":
        rows = [["Raw", "Blank_corrected", "Raw2", "Background_corr"]]
        for i in range(20):
            r = i + 2
            rows.append([float(vals1[i]), f"=A{r}-0.045", float(vals2[i]), f"=C{r}+0.012"])
    elif case == "qpcr_ddct":
        rows = [["dCt", "ddCt"]]
        for i in range(10):
            rows.append([float(vals1[i]), f"=A{i + 2}-12.9667"])
        for i in range(10, 20):
            rows.append([float(vals1[i]), f"=A{i + 2}-4.6892"])
    elif case == "kelvin_datum":
        rows = [["Temp_C", "Temp_K", "Angle", "Wrapped"]]
        for i in range(20):
            r = i + 2
            rows.append([float(vals1[i]), f"=A{r}+273.15", float(vals2[i]), f"=C{r}-180"])
    else:  # stacked_ladder
        rows = [["S1", "P1", "S2", "P2", "S3", "P3"]]
        for i in range(20):
            r = i + 2
            rows.append([
                float(vals1[i]), f"=A{r}+100",
                float(vals2[i]), f"=C{r}+200",
                float(vals1[i] * 1.1), f"=E{r}+300",
            ])

    hits = by_rule(scan_only(tmp_path, {"S": rows}, f"{case}.xlsx"), "opposing_group_offset_formula")
    assert not hits


# ---------------------------------------------------------------------------
# Detector 2: batch_v10/rank1_synthetic_replicates (#9391)
# ---------------------------------------------------------------------------

def test_rank1_synthetic_replicates_9391_scaled_with_negatives(tmp_path):
    """#9391 exact pattern: row-3 per-sample scaling factors + [0.9m, 1.3m-10, 0.8m+10] + 3 outliers + negatives."""
    rng = np.random.default_rng(9391)
    n = 60
    means = np.concatenate([np.array([3.5744, 5.1234, 7.4747]), rng.uniform(12.0, 250.0, n - 3)])
    scales = np.array([3430.0, 3660.0, 3920.0])

    rows = [["Metabolite", "Ctrl_1", "Ctrl_2", "Ctrl_3"]]
    rows.append(["Scale", *scales.tolist()])
    for i, m in enumerate(means):
        if i >= n - 3:
            # 3 symmetric-offset outlier rows (like 5/161 in #9391)
            u = np.array([m, m - 2.5, m + 2.5])
        else:
            u = np.array([0.9 * m, 1.3 * m - 10.0, 0.8 * m + 10.0])
        x = u * scales
        rows.append([f"met_{i}", *[float(v) for v in x]])

    hits = by_rule(scan_only(tmp_path, {"LCMS_Peak_Area": rows}), "rank1_synthetic_replicates")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["mode"] == "rank1_negative_physical"
    assert hit["width"] == 3
    assert hit["impossible_negative_count"] == 3
    assert hit["max_rel_err"] < 1e-12
    assert hit["scaling_row"] == pytest.approx([3430.0, 3660.0, 3920.0])
    assert hit["unscaled_slopes"] == pytest.approx([0.9, 1.3, 0.8], abs=1e-5)
    assert hit["unscaled_intercepts"] == pytest.approx([0.0, -10.0, 10.0], abs=1e-5)


def test_rank1_synthetic_replicates_unscaled_positive(tmp_path):
    """Direct unscaled rank-1 affine replicates without negatives."""
    rng = np.random.default_rng(9392)
    m = rng.uniform(50.0, 300.0, 25)
    rows = [["Gene", "Rep1", "Rep2", "Rep3", "Rep4"]]
    for i, mv in enumerate(m):
        rows.append([
            f"g{i}",
            float(0.85 * mv + 2.0),
            float(1.15 * mv - 1.5),
            float(0.95 * mv + 0.5),
            float(1.05 * mv - 1.0),
        ])

    hits = by_rule(scan_only(tmp_path, {"Assay": rows}), "rank1_synthetic_replicates")
    assert len(hits) == 1
    assert hits[0]["mode"] == "rank1_affine_replicates"
    assert hits[0]["width"] == 4
    assert hits[0]["max_rel_err"] < 1e-12


@pytest.mark.parametrize(
    "case",
    ["independent", "zscore_headers", "unit_power10", "integer_multiples", "constant_offset_only", "formula_cols"],
)
def test_rank1_synthetic_replicates_negative_controls(tmp_path, case):
    rng = np.random.default_rng(200)
    m = rng.uniform(20.0, 150.0, 25)
    if case == "independent":
        rows = [["Gene", "R1", "R2", "R3"]]
        for i, mv in enumerate(m):
            rows.append([f"g{i}", float(mv + rng.normal(0, 3)), float(mv + rng.normal(0, 3)), float(mv + rng.normal(0, 3))])
    elif case == "zscore_headers":
        rows = [["Gene", "Raw", "Z-score", "Normalized"]]
        for i, mv in enumerate(m):
            rows.append([f"g{i}", float(mv), float((mv - 80) / 30), float(mv / 100)])
    elif case == "unit_power10":
        rows = [["Sample", "A", "B", "C"]]
        for i, mv in enumerate(m):
            rows.append([f"s{i}", float(mv), float(mv * 10.0), float(mv * 1000.0)])
    elif case == "integer_multiples":
        rows = [["Sample", "A", "B", "C"]]
        for i, mv in enumerate(m):
            rows.append([f"s{i}", float(mv), float(mv * 2.0), float(mv * 3.0)])
    elif case == "constant_offset_only":
        rows = [["Sample", "R1", "R2", "R3"]]
        for i, mv in enumerate(m):
            rows.append([f"s{i}", float(mv), float(mv + 1.5), float(mv - 1.5)])
    else:  # formula_cols
        rows = [["Sample", "Base", "R1", "R2", "R3"]]
        for i, mv in enumerate(m):
            r = i + 2
            rows.append([f"s{i}", float(mv), f"=B{r}*0.9", f"=B{r}*1.3-10", f"=B{r}*0.8+10"])

    hits = by_rule(scan_only(tmp_path, {"Data": rows}, f"{case}.xlsx"), "rank1_synthetic_replicates")
    assert not hits


@pytest.mark.parametrize("case", ["constant_column", "mixed_scale_5e7_vs_0p6"])
def test_rank1_synthetic_replicates_wm587_guards(tmp_path, case):
    rng = np.random.default_rng(587)
    m = rng.uniform(20.0, 150.0, 25)
    rows = [["Sample", "A", "B", "C"]]
    for i, mv in enumerate(m):
        if case == "constant_column":
            rows.append([f"s{i}", float(0.9 * mv + 2.0), float(1.3 * mv - 1.0), 3.0])
        else:
            rows.append([f"s{i}", float(5e7 * mv), float(0.6 * mv / 100), float(1.1 * mv)])
    assert not by_rule(scan_only(tmp_path, {"Data": rows}, f"{case}.xlsx"), "rank1_synthetic_replicates")


# ---------------------------------------------------------------------------
# Detector 3: batch_v10/paired_curve_xshift_or_isotherm_grid (#9407 & #9408)
# ---------------------------------------------------------------------------

def test_paired_curve_xshift_9407_lsv(tmp_path):
    """#9407 pattern: 100-point non-linear LSV curve shifted by -0.10 V and divided by 5.0."""
    x1 = np.linspace(-0.90, -0.05, 100)
    # Non-linear Butler-Volmer-like polarization curve
    y1 = -8000.0 * np.exp(5.2 * (x1 + 0.90)) + 15.0 * np.sin(10 * x1)
    x2 = x1 - 0.10
    y2 = y1 / 5.0

    rows = [["E_hero (V)", "j_hero (mA cm-2)", "E_ctrl (V)", "j_ctrl (mA cm-2)"]]
    for a, b, c, d in zip(x1, y1, x2, y2):
        rows.append([round(float(a), 6), round(float(b), 6), round(float(c), 6), round(float(d), 6)])

    hits = by_rule(scan_only(tmp_path, {"Figure 5a": rows}), "paired_curve_xshift_or_isotherm_grid")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["mode"] == "paired_curve_xshift_yaffine"
    assert hit["x_shift"] == pytest.approx(-0.10, abs=1e-6)
    assert hit["y_scale"] == pytest.approx(0.20, abs=1e-5)
    assert hit["y_offset"] == pytest.approx(0.0, abs=1e-3)
    assert hit["max_y_rel_err"] < 1e-4


def test_isotherm_grid_9408_constant_and_piecewise(tmp_path):
    """#9408 pattern: identical non-uniform 6-sig-fig P/P0 grid with +26 constant & piecewise integer Y shifts."""
    rng = np.random.default_rng(9408)
    # Non-uniform measured equilibrium P/P0 points: 40 adsorption + 33 desorption
    ads_steps = rng.lognormal(-4.0, 0.9, 40)
    p_ads = np.cumsum(ads_steps)
    p_ads = np.round(0.00101 + 0.98844 * (p_ads - p_ads[0]) / (p_ads[-1] - p_ads[0]), 6)
    des_steps = rng.lognormal(-3.8, 0.8, 33)
    p_des = np.cumsum(des_steps)
    p_des = np.round(0.98512 - 0.85123 * (p_des - p_des[0]) / (p_des[-1] - p_des[0]), 6)
    p_all = np.concatenate([p_ads, p_des])

    y_base = np.round(120.0 * (p_all ** 0.35) + 45.0 * (p_all ** 4) + rng.uniform(0.1, 0.9, len(p_all)), 4)
    # Panel 18a: exact +26 integer shift across 62/73 points
    y_const = y_base.copy()
    y_const[11:] = np.round(y_base[11:] + 26.0, 4)
    # Panel 18d: piecewise-constant integer offsets {+69, +79, +84, +89, +109}
    y_piece = y_base.copy()
    y_piece[:25] = np.round(y_base[:25] + 69.0, 4)
    y_piece[25:40] = np.round(y_base[25:40] + 79.0, 4)
    y_piece[40:52] = np.round(y_base[40:52] + 84.0, 4)
    y_piece[52:63] = np.round(y_base[52:63] + 89.0, 4)
    y_piece[63:] = np.round(y_base[63:] + 109.0, 4)

    sheets = {
        "Supp Fig 6": [["P/P0", "N2 uptake (cm3 g-1)"]] + [[float(x), float(y)] for x, y in zip(p_all, y_base)],
        "Supp Fig 18a": [["P/P0", "N2 uptake (cm3 g-1)"]] + [[float(x), float(y)] for x, y in zip(p_all, y_const)],
        "Supp Fig 18d": [["P/P0", "N2 uptake (cm3 g-1)"]] + [[float(x), float(y)] for x, y in zip(p_all, y_piece)],
    }
    hits = by_rule(scan_only(tmp_path, sheets), "paired_curve_xshift_or_isotherm_grid")
    iso_hits = [h for h in hits if h["mode"] == "isotherm_shared_nonuniform_x_integer_y_offset"]
    assert len(iso_hits) >= 2
    assert any(h["offsets"][0][0] == 26 for h in iso_hits)
    assert any(len(h["offsets"]) >= 4 for h in iso_hits)


@pytest.mark.parametrize(
    "case",
    ["uniform_x_independent_y", "uniform_x_integer_y", "ref_electrode_same_y", "straight_line", "unit_p10_y", "nonuniform_independent_y"],
)
def test_paired_curve_negative_controls(tmp_path, case):
    rng = np.random.default_rng(300)
    x1 = np.linspace(0.0, 10.0, 50)
    y1 = np.round(10.0 * np.sin(x1) + 0.5 * x1**2 + 20.0, 4)
    if case == "uniform_x_independent_y":
        x2 = x1 + 0.5
        y2 = np.round(15.0 * np.cos(x1) + rng.uniform(1, 5, 50), 4)
    elif case == "uniform_x_integer_y":
        x2 = x1.copy()
        y2 = np.round(y1 + 26.0, 4)
    elif case == "ref_electrode_same_y":
        x2 = x1 + 0.197
        y2 = y1.copy()
    elif case == "straight_line":
        y1 = np.round(2.5 * x1 + 1.0, 4)
        x2 = x1 - 0.1
        y2 = np.round(7.5 * x2 + 4.0, 4)
    elif case == "unit_p10_y":
        x2 = x1 + 273.15
        y2 = y1 * 1000.0
    else:  # nonuniform_independent_y
        steps = rng.lognormal(-3.5, 0.8, 50)
        x1 = np.round(np.cumsum(steps) / np.sum(steps), 6)
        x2 = x1.copy()
        y1 = np.round(50.0 * (x1**0.4) + rng.uniform(0, 1, 50), 4)
        y2 = np.round(80.0 * (x1**0.6) + rng.uniform(0, 1, 50), 4)

    rows = [["X1", "Y1", "X2", "Y2"]] + [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, x2, y2)]
    hits = by_rule(scan_only(tmp_path, {"Curves": rows}, f"{case}.xlsx"), "paired_curve_xshift_or_isotherm_grid")
    assert not hits


# ---------------------------------------------------------------------------
# Worker registration and v10b_rescan routing
# ---------------------------------------------------------------------------

def test_worker_registers_new_v10_rules(tmp_path, monkeypatch):
    expected = {
        "opposing_group_offset_formula",
        "rank1_synthetic_replicates",
        "paired_curve_xshift_or_isotherm_grid",
        "low_rank_replicate_matrix",
        "digit_alphabet_precision_anomaly",
        "within_column_shifted_tails",
        "keyboard_decimal_tail_run",
        "symmetric_triplicate_progression",
        "partial_column_duplicate",
        "replicate_block_embedded_mean",
    }
    assert expected <= worker.V10_RULES
    assert worker.V10_NEW_RULES == expected
    for r in expected:
        assert worker.scanner_name({"rule": r, "module": "source_data_v10"}) == f"batch_v10/{r}"

    # Verify v10b_rescan mode runs only the 3 new v10 rules
    rng = np.random.default_rng(77)
    x1 = np.linspace(-0.9, -0.1, 40)
    y1 = -5000.0 * np.exp(4.0 * (x1 + 0.9)) + 25.0 * np.sin(8.0 * x1)
    rows = [["E1", "I1", "E2", "I2"]] + [
        [float(a), float(b), float(a - 0.1), float(b / 5.0)] for a, b in zip(x1, y1)
    ]
    make_book(tmp_path / "lsv.xlsx", {"Fig": rows})
    monkeypatch.setenv("BATCH_SCAN_MODE", "v10b_rescan")
    assert worker.rescan_mode() and worker.v10b_rescan_mode()
    hits = worker.scan(tmp_path)
    assert hits
    assert all(h["rule"] in worker.V10_NEW_RULES for h in hits)
    assert any(h["rule"] == "paired_curve_xshift_or_isotherm_grid" for h in hits)


# ---------------------------------------------------------------------------
# triage_prefilter.py deterministic FP rules & zero-loss guarantees
# ---------------------------------------------------------------------------

def test_prefilter_offset_and_affine_rules():
    # X-axis, qPCR ddCt, blank, z-score, Mascot proton m/z, temp K, n=4 p=1-|r|, exp(beta)
    fp_cases = [
        ("batch_v3/additive_offset", {"a": ["S", "A", "Potential (V)"], "b": ["S", "C", "Potential (V)"], "delta": 0.1}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "dCt"], "b": ["S", "B", "ddCt"], "delta": -2.9}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "OD450"], "b": ["S", "B", "OD450-BACKGROUND"], "delta": -0.05}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "Score"], "b": ["S", "B", "z_score"], "delta": -3.1}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "mob_fr"], "b": ["S", "B", "immob_fr"], "delta": 1.0}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "m/z"], "b": ["S", "B", "MH+"], "delta": 1.0073}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "Temp (C)"], "b": ["S", "B", "Temp (K)"], "delta": 273.15}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "Pearson r"], "b": ["S", "B", "p-value"], "n": 4, "delta": 1.0}),
        ("batch_v3/additive_offset", {"a": ["S", "A", "beta"], "b": ["S", "B", "OR"], "delta": 1.001}),
        ("batch_v5/affine_replicate_formula", {"column": ["S", "B", "Position-corrected"], "pattern": "=COL(-1)-1"}),
        ("batch_v6/partial_column_affine", {"a": ["S", "A", "PropA"], "b": ["S", "B", "PropB"], "factor": -1.0, "delta": 100.0}),
        ("batch_v6/partial_column_affine", {"a": ["S", "A", "k"], "b": ["S", "B", "rem"], "factor": -0.1, "delta": 1.0}),
        ("batch_v6/partial_column_affine", {"a": ["S", "A", "OD570"], "b": ["S", "B", "Conc (mmol)"], "factor": 0.42, "delta": -0.03}),
        ("batch_v6/partial_column_affine", {"a": ["S", "A", "q (kPa)"], "b": ["S", "B", "p' (kPa)"], "factor": 0.3333, "delta": 50.0}),
        ("batch_v10/any_position_midpoint_and_sd_mean", {"mode": "any_position_midpoint", "a": ["S", "block", 1, 2, 20, "OR | lci95 | uci95"]}),
        ("batch_v10/any_position_midpoint_and_sd_mean", {"mode": "any_position_midpoint", "a": ["S", "block", 1, 2, 20, "BaseMean | BaseMean A | BaseMean B"]}),
        ("batch_v10/fractional_tail_null_scored", {"a": ["S", "column", 1, 2, 50, "Yield"], "b": ["S", "column", 2, 2, 50, "Yieldgap"]}),
    ]
    for sc, ev in fp_cases:
        is_fp, reason, _ = tp.classify_hit_metadata(sc, ev)
        assert is_fp and reason, f"Expected FP for {sc}: {ev}"

    # Zero-loss true-positive preservation checks
    tp_cases = [
        # #9376 reversed qPCR: ΔCT = ΔΔCT + 2.05
        ("batch_v5/affine_replicate_formula", {"column": ["Sheet1", "E", "ΔCT"], "pattern": "=COL(1)+2.05"}),
        # #9390 Voltage vs HFR
        ("batch_v6/partial_column_affine", {"a": ["S", "K", "Voltage/V"], "b": ["S", "L", "HFR/Ω cm2"], "factor": 0.25, "delta": -0.25}),
        # stdev_includes_own_mean must never be dropped by midpoint header rules
        ("batch_v10/any_position_midpoint_and_sd_mean", {"mode": "stdev_includes_own_mean", "a": ["S", "column", 5, 2, 10, "Mean SD"]}),
        # Gene deletion symbol tat2Δ must NOT trigger derived Δ header rule
        ("batch_v10/fractional_tail_null_scored", {"a": ["S", "column", 5, 2, 20, "SA-tat2Δ"], "b": ["S", "column", 2, 2, 20, "WE-dip5Δ"]}),
        # Mixed grouped hit: 1 FP example + 1 real survivor -> whole hit MUST survive
        (
            "batch_v3/additive_offset",
            {
                "a": ["S", "A", "dCt"],
                "b": ["S", "B", "ddCt"],
                "delta": -3.1,
                "other_examples": [{"a": ["Fig2", "C", "WT"], "b": ["Fig2", "D", "KO"], "delta": 2.5}],
            },
        ),
    ]
    for sc, ev in tp_cases:
        is_fp, reason, _ = tp.classify_hit_metadata(sc, ev)
        assert not is_fp, f"Unexpected FP ({reason}) for true positive {sc}: {ev}"


def test_prefilter_value_inspect_helpers():
    # Cyclic voltammetry triangle wave (|diff| = const)
    cv_x = np.concatenate([np.linspace(-0.5, 0.5, 21), np.linspace(0.45, -0.5, 20)])
    assert tp.is_monotonic_or_triangle_wave(cv_x)
    assert not tp.is_monotonic_or_triangle_wave(np.random.default_rng(1).uniform(0, 10, 40))

    # IEEE-754 float32 quantization tails
    f32 = np.round(np.random.default_rng(2).uniform(1.0, 50.0, 30), 2).astype(np.float32).astype(np.float64)
    assert tp.is_float32_quantization_tail(f32)
    assert not tp.is_float32_quantization_tail(np.random.default_rng(3).uniform(1.0, 50.0, 30).round(6))

    # Small-integer denominator rational grids (k/60, k/70)
    rng = np.random.default_rng(4)
    assert tp.is_small_denominator_rational_grid(rng.integers(1, 500, 30) / 70.0)
    assert not tp.is_small_denominator_rational_grid(rng.uniform(1.0, 50.0, 30).round(6))

    # Flat tiny-spread PSF tail tuple
    psf = np.column_stack([1.89382183 + np.full(12, 1e-10), 1.89382183 + np.full(12, 2e-10), 1.89382183 + np.full(12, 3e-10)])
    assert tp.is_flat_tiny_spread_block(psf)

    # Pairwise distance matrix & bilinear upsampling grid
    dist = np.abs(np.subtract.outer(np.arange(10, dtype=float), np.arange(10, dtype=float))) / 10.0
    assert tp.is_pairwise_distance_or_bilinear_grid(dist, dist[:, :3]) == "midpoint:pairwise_distance_matrix_values"
    coarse = np.linspace(1.0, 10.0, 20)
    grid = np.column_stack([coarse, coarse + 1.5, coarse + 3.0])
    assert tp.is_pairwise_distance_or_bilinear_grid(grid, grid) == "midpoint:bilinear_upsampling_grid"

    # FDR .9999 ceiling
    assert tp.is_fdr_ceiling_series(np.array([0.9999] * 8 + [0.12, 0.34]))


# ---------------------------------------------------------------------------
# Track 4B: v10 precision filters and non_adjacent_column_mean
# ---------------------------------------------------------------------------

FTN = "fractional_tail_null_scored"
MID = "any_position_midpoint_and_sd_mean"
NAM = "non_adjacent_column_mean"


def _tbl(headers, *cols):
    return [list(headers)] + [[float(v) for v in row] for row in zip(*cols)]


def _fabricated_pair(rng, n=14):
    x = rng.uniform(1, 9, n).round(5)
    y = rng.uniform(1, 9, n).round(5)
    y[:8] = (x[:8] + np.array([1, -1, 2, -2, 3, -3, 1, -1])).round(5)
    return x, y


def test_ftn_true_positive_preserved(tmp_path):
    x, y = _fabricated_pair(np.random.default_rng(1))
    assert by_rule(scan_only(tmp_path, {"S": _tbl(["WT", "KO"], x, y)}), FTN)


def test_ftn_small_integer_ratio_columns_skipped(tmp_path):
    rng = np.random.default_rng(2)
    n = 40
    x = (rng.integers(1, 300, n) / 3).round(4)  # means of 3 integers share spurious tails
    x[:10] = rng.uniform(1, 9, 10).round(5)  # ~77% ratios: below the 0.8 shared grid filter
    y = (x + rng.choice([-2, -1, 1, 2, 3], n)).round(5)
    assert 0.75 <= v10.small_ratio_share(x) < 0.8 and not v10.is_low_denom_grid(x)
    assert not by_rule(scan_only(tmp_path, {"S": _tbl(["A", "B"], x, y)}), FTN)


def test_filter_helpers():
    rng = np.random.default_rng(6)
    assert v10.small_ratio_share([0.25, 0.5, 0.75, 1 / 3, 2 / 3, 0.0713]) == pytest.approx(5 / 6)
    assert v10.small_ratio_share(rng.uniform(1, 9, 50).round(5)) < 0.1
    assert v10.is_linear_in_index(3.0 * np.arange(20) + 1)
    assert not v10.is_linear_in_index(np.ones(20)) and not v10.is_linear_in_index(rng.uniform(0, 1, 20))
    ramp = (0.37123 * np.arange(30)) % 1.0
    assert v10.has_stepping_tail(ramp, np.ones(30, bool))
    assert not v10.has_stepping_tail(rng.uniform(0, 1, 30), np.ones(30, bool))
    B = np.c_[np.ones(10), np.linspace(0.2, 1.8, 10), 2 - np.linspace(0.2, 1.8, 10)]
    assert v10._constant_pair_sum(B) and not v10._constant_pair_sum(rng.uniform(1, 9, (10, 3)))
    assert v10.SYMMETRIC_BOUNDS.search("CI.L") and v10.SYMMETRIC_BOUNDS.search("logFC")
    assert not v10.SYMMETRIC_BOUNDS.search("Rep 2")


def test_ftn_linear_ramp_baseline_skipped(tmp_path):
    rng = np.random.default_rng(3)
    n = 60
    ramp = 0.37123 * np.arange(n) + 5.12345
    a = (rng.integers(100, 5000, n) + ramp).round(5)
    b = (rng.integers(100, 5000, n) + ramp).round(5)
    assert not by_rule(scan_only(tmp_path, {"XRD": _tbl(["Sample A", "Sample B"], a, b)}), FTN)


def test_ftn_linear_row_offset_skipped(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 9, 30).round(5)
    y = (x + 2.0 * np.arange(30)).round(5)  # difference is exactly linear in row
    assert not by_rule(scan_only(tmp_path, {"S": _tbl(["A", "B"], x, y)}), FTN)


def test_ftn_tenth_quantized_and_noise_scale_skipped(tmp_path):
    rng = np.random.default_rng(5)
    x = rng.integers(100, 900, 20) / 10  # x mod 0.1 == 0 trivially
    y = x + rng.choice([-2.0, -1.0, 1.0, 3.0], 20)
    assert not by_rule(scan_only(tmp_path, {"S": _tbl(["A", "B"], x, y)}), FTN)
    x = rng.uniform(1, 9, 20).round(5) * 1e-9  # near-zero float noise
    y = x + rng.choice([-2, -1, 1, 3], 20) * 1e-9
    assert not by_rule(scan_only(tmp_path, {"S": _tbl(["A", "B"], x, y)}), FTN)


def _midpoint_rows(rng, n=10, headers=("Rep 1", "Rep 2", "Rep 3")):
    rows = [list(headers)]
    for _ in range(n):
        a, c = rng.uniform(1, 9, 2).round(6)
        rows.append([float(a), round(float((a + c) / 2), 6), float(c)])
    return rows


def test_midpoint_true_positive_preserved(tmp_path):
    assert by_rule(scan_only(tmp_path, {"S": _midpoint_rows(np.random.default_rng(10))}), MID)


def test_midpoint_limma_ci_triad_skipped(tmp_path):
    rows = _midpoint_rows(np.random.default_rng(11), headers=("CI.L", "logFC", "CI.R"))
    assert not by_rule(scan_only(tmp_path, {"S": rows}), MID)
    rows = _midpoint_rows(np.random.default_rng(12), headers=("Q1", "Value", "Q3"))
    assert not by_rule(scan_only(tmp_path, {"S": rows}), MID)


def test_midpoint_exact_one_normalization_skipped(tmp_path):
    rng = np.random.default_rng(13)
    rows = [["R1", "R2", "R3"]]
    for _ in range(12):
        r2 = round(float(rng.uniform(0.2, 1.8)), 6)
        rows.append([1.0, r2, round(2.0 - r2, 6)])
    assert not by_rule(scan_only(tmp_path, {"S": rows}), MID)


def test_midpoint_smooth_curve_requires_float_exactness(tmp_path):
    t = np.linspace(0, 1, 40)
    lo = 1 + 5 * t**2
    hi = lo + 3 + 0.2 * t
    rounded = _tbl(["S1", "S2", "S3"], lo.round(8), ((lo + hi) / 2).round(6), hi.round(8))
    assert not by_rule(scan_only(tmp_path, {"S": rounded}), MID)


def _nam_cols(rng, n=12, count=7):
    return [rng.uniform(1, 9, n).round(5) for _ in range(count)]


def test_non_adjacent_column_mean_true_positive(tmp_path):
    rng = np.random.default_rng(20)
    cols = _nam_cols(rng)
    cols.insert(5, np.mean([cols[0], cols[2], cols[4]], axis=0))
    headers = [f"Rep {i}" for i in range(len(cols))]
    headers[5] = "Condition B"
    (hit,) = by_rule(scan_only(tmp_path, {"S": _tbl(headers, *cols)}), NAM)
    assert hit["k"] == 3 and hit["n"] == 12 and hit["max_abs_dev"] <= 1e-12
    assert hit["members"] == [1, 3, 5]


def test_non_adjacent_column_mean_four_members(tmp_path):
    rng = np.random.default_rng(21)
    cols = _nam_cols(rng, 15)
    rows = _tbl([f"R{i}" for i in range(8)], *cols, np.mean([cols[i] for i in (0, 2, 3, 6)], axis=0))
    (hit,) = by_rule(scan_only(tmp_path, {"S": rows}), NAM)
    assert hit["k"] == 4


@pytest.mark.parametrize("case", ["summary_header", "rounded", "two_members", "small_ints", "monotonic", "too_few_rows"])
def test_non_adjacent_column_mean_controls(tmp_path, case):
    rng = np.random.default_rng(22)
    n = 7 if case == "too_few_rows" else 12
    cols = _nam_cols(rng, n, 6)
    if case == "small_ints":
        cols = [rng.integers(1, 5, n).astype(float) for _ in range(6)]
    if case == "monotonic":
        cols = [np.sort(c) for c in cols]
    members = (0, 2) if case == "two_members" else (0, 2, 4)
    target = np.mean([cols[i] for i in members], axis=0)
    if case == "rounded":
        target = target.round(3)
    header = "Mean of reps" if case == "summary_header" else "Cond B"
    rows = _tbl([f"R{i}" for i in range(6)] + [header], *cols, target)
    assert not by_rule(scan_only(tmp_path, {"S": rows}), NAM)


def test_non_adjacent_column_mean_random_sheet_is_quiet_and_fast(tmp_path):
    import time

    rng = np.random.default_rng(23)
    cols = _nam_cols(rng, 2000, 60)
    t0 = time.process_time()  # CPU time: wall time fails on a busy machine
    hits = scan_only(tmp_path, {"S": _tbl([f"C{i}" for i in range(60)], *cols)})
    assert not by_rule(hits, NAM)
    assert time.process_time() - t0 < 20


@pytest.mark.parametrize("headers", [("AV", "Avrg", "ctrs_overall"), ("16th percentile", "84th percentile", "Overall")])
def test_summary_headers_av_avrg_overall_skipped(tmp_path, headers):
    rows = _midpoint_rows(np.random.default_rng(30), headers=headers)
    assert not by_rule(scan_only(tmp_path, {"S": rows}), MID)
    rng = np.random.default_rng(31)
    cols = _nam_cols(rng, 12, 6)
    target = np.mean([cols[i] for i in (0, 2, 4)], axis=0)
    for h in ("AV", "Avrg", "ctrs_overall"):
        rows = _tbl([f"R{i}" for i in range(6)] + [h], *cols, target)
        assert not by_rule(scan_only(tmp_path, {"S": rows}), NAM)


def test_midpoint_pvalue_underflow_columns_skipped(tmp_path):
    rng = np.random.default_rng(32)
    rows = [["Cond A", "Cond B", "Cond C"]]
    for _ in range(10):
        a, c = 10.0 ** rng.uniform(-112, -62, 2)
        rows.append([float(a), float(math.sqrt(a * c)), float(c)])
    assert not by_rule(scan_only(tmp_path, {"S": rows}), MID)


def test_midpoint_log_ci_estimate_triplets_skipped(tmp_path):
    for i, headers in enumerate([("OR", "lower 95% CI", "upper 95% CI"), ("mle", "cilow", "cihigh")]):
        rng = np.random.default_rng(20 + i)
        rows = [list(headers)]
        for _ in range(10):
            lo, hi = rng.uniform(1, 9, 2).round(6)
            rows.append([float((lo + hi) / 2), float(lo), float(hi)])
        assert not by_rule(scan_only(tmp_path, {"S": rows}, f"ci{i}.xlsx"), MID)


def test_digit_alphabet_uniform_step_dac_ramp_skipped(tmp_path):
    rng = np.random.default_rng(31)
    n = 30
    # A repeated setpoint makes the sweep non-strictly-monotonic, so only the uniform-step guard rejects it.
    sweep = list(range(12)) + [11] + list(range(12, n - 1))
    ramps = [[round(0.5 * k + 3e-4 + off, 5) for k in sweep] for off in (0.0, 15.0)]
    ctl = [[round(float(rng.uniform(0.1, 9.99)), 6) for _ in range(n)] for _ in range(4)]
    cols = ctl + ramps
    rows = [[f"R{j}" for j in range(len(cols))]] + [list(r) for r in zip(*cols)]
    assert not by_rule(scan_only(tmp_path, {"S": rows}), "digit_alphabet_precision_anomaly")


# Track 4R: WM-606 opposing_group_offset_formula guards

def _offset_rows(hdr_a, hdr_b, f1, f2, n=20):
    rng = np.random.default_rng(606)
    rows = [[hdr_a, hdr_b]]
    for i in range(n):
        rows.append([round(float(rng.uniform(20, 80)), 4), f1.format(r=i + 2) if i < n // 2 else f2.format(r=i + 2)])
    return rows


def test_opposing_offset_frap_9927_style_still_caught(tmp_path):
    rows = _offset_rows("FRAP_rec", "Group", "=A{r}+0.08", "=A{r}-0.09")
    hits = by_rule(scan_only(tmp_path, {"FRAP": rows}), "opposing_group_offset_formula")
    assert any(h["mode"] == "opposing_signs" for h in hits)


@pytest.mark.parametrize(
    "hdr",
    ["Difference", "Measured", "True value", "Tare", "Container", "Day 30", "Date", "dCt", "ΔCt", "Adjusted", "Max", "Min"],
)
def test_opposing_offset_benign_headers_rejected(tmp_path, hdr):
    rows = _offset_rows("Raw", hdr, "=A{r}+0.08", "=A{r}-0.09")
    assert not by_rule(scan_only(tmp_path, {"S": rows}, "h.xlsx"), "opposing_group_offset_formula")


def test_opposing_offset_day_schedule_integer_offsets_rejected(tmp_path):
    rng = np.random.default_rng(1)
    rows = [["Sample", "Value", "Scheduled"]]
    for i in range(20):
        r = i + 2
        rows.append(["x", round(float(rng.uniform(30000, 31000)), 0) + i * 700, f"=B{r}+30" if i < 10 else f"=B{r}+90"])
    assert not by_rule(scan_only(tmp_path, {"S": rows}, "d.xlsx"), "opposing_group_offset_formula")


def test_within_column_shifted_tails_ignores_imagej_sqrt2_half_lattice(tmp_path):
    """ImageJ Gel Analyzer polygon areas lie on k + m*sqrt(2)/2 (mod 1) (#247205)."""
    s2h = np.sqrt(2.0) / 2.0
    vals = [
        round(100.0 + 1 * s2h, 6),
        round(112.0 + 1 * s2h, 6),
        round(125.0 + 3 * s2h, 6),
        round(140.0 + 3 * s2h, 6),
        round(155.0 + 2 * s2h, 6),
        round(168.0 + 5 * s2h, 6),
        round(181.0 + 4 * s2h, 6),
        round(192.0 + 6 * s2h, 6),
    ]
    rows = [["Band_Area"]] + [[v] for v in vals]
    assert not by_rule(scan_only(tmp_path, {"Gel": rows}, "gel.xlsx"), "within_column_shifted_tails")


def test_within_column_shifted_tails_ignores_45deg_atan2_and_rational_728(tmp_path):
    """WM-767: integer-pixel atan2(dy, dx) angles shifted by 45/90/270 deg and k/728 rationals."""
    angles = [12.345678, 102.345678, 41.876543, 311.876543, 19.222345, 244.222345, 55.119876, 145.119876]
    assert not by_rule(
        scan_only(tmp_path, {"Angles": [["Orientation"]] + [[v] for v in angles]}, "ang.xlsx"),
        "within_column_shifted_tails",
    )
    rat = [round(k / 728.0, 6) for k in (17, 745, 31, 759, 89, 141, 203, 255, 317, 401)]
    assert not by_rule(
        scan_only(tmp_path, {"Rat": [["Ratio"]] + [[v] for v in rat]}, "rat.xlsx"),
        "within_column_shifted_tails",
    )


def test_partial_column_duplicate_detects_cross_panel_slice_and_ignores_same_header(tmp_path):
    """Rule 15 catches 35/51 exact shared points across distinct spectra (#10433 lead)."""
    rng = np.random.default_rng(10433)
    s1 = np.round(rng.uniform(-25.0, 15.0, 51), 5)
    s2 = s1.copy()
    s2[35:] = np.round(rng.uniform(-25.0, 15.0, 16), 5)
    hits = by_rule(
        scan_only(
            tmp_path,
            {
                "Fig7A": [["WT_1mM_0h"]] + [[float(v)] for v in s1],
                "Fig7C": [["S129D_1mM_0h"]] + [[float(v)] for v in s2],
            },
            "cd.xlsx",
        ),
        "partial_column_duplicate",
    )
    assert len(hits) == 1
    assert hits[0]["matched"] == 35
    # Same header across sheets (shared control replot) is ignored.
    same_hdr = by_rule(
        scan_only(
            tmp_path,
            {
                "Fig7A": [["WT_Control"]] + [[float(v)] for v in s1],
                "Fig7C": [["WT_Control"]] + [[float(v)] for v in s2],
            },
            "cd_ctrl.xlsx",
        ),
        "partial_column_duplicate",
    )
    assert not same_hdr


def test_replicate_block_embedded_mean_hardcoded_and_hidden_live_formula(tmp_path):
    """Rule 16 catches hardcoded sibling mean (#10427/#10430) & hidden =AVERAGE inside R3 (#10439)."""
    rng = np.random.default_rng(10427)
    base = np.round(rng.uniform(10.0, 80.0, (14, 4)), 4)
    mean_col = np.round(base.mean(axis=1), 6)
    rows = [["Rep 1", "Rep 2", "Rep 3", "Rep 4", "Rep 5"]] + [
        [*[float(v) for v in base[i]], float(mean_col[i])] for i in range(14)
    ]
    hits = by_rule(scan_only(tmp_path, {"Fig4B": rows}, "cybrid.xlsx"), "replicate_block_embedded_mean")
    assert len(hits) == 1
    assert hits[0]["target_column"] == 5
    assert hits[0]["live_average_formulas"] == 0

    # Explicit "Average" header must NOT trigger.
    rows_avg = [["Rep 1", "Rep 2", "Rep 3", "Rep 4", "Average"]] + rows[1:]
    assert not by_rule(scan_only(tmp_path, {"Fig4B": rows_avg}, "cybrid_ok.xlsx"), "replicate_block_embedded_mean")

    # Hidden live =AVERAGE inside explicitly replicate-labeled R3 (#10439) MUST trigger.
    b2 = np.round(rng.uniform(0.1, 3.5, (14, 2)), 4)
    rows_live = [["R1", "R2", "R3"]] + [
        [float(b2[i, 0]), float(b2[i, 1]), f"=AVERAGE(A{i+2}:B{i+2})"] for i in range(14)
    ]
    live_hits = by_rule(scan_only(tmp_path, {"Fig1a": rows_live}, "micro.xlsx"), "replicate_block_embedded_mean")
    assert len(live_hits) == 1
    assert live_hits[0]["live_average_formulas"] == 14


def test_worker_filters_zero_tp_rules_by_default(tmp_path, monkeypatch):
    """ZERO_TP_RULES (11 empirically 0% TP rules) are filtered out unless BATCH_INCLUDE_ZERO_TP=1."""
    assert "symmetric_triplicate_progression" in worker.ZERO_TP_RULES
    assert "pdf_whitebox_occluded_text" in worker.ZERO_TP_RULES
    assert "offset_modes" in worker.ZERO_TP_RULES
    assert "keyed_offset_pool" in worker.ZERO_TP_RULES
    monkeypatch.delenv("BATCH_INCLUDE_ZERO_TP", raising=False)
    assert not worker.include_zero_tp()
    monkeypatch.setenv("BATCH_INCLUDE_ZERO_TP", "1")
    assert worker.include_zero_tp()
