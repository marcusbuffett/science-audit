"""v10 high-precision workbook rules, their false-positive filters, and overlay masking."""

import json
import math
import re
import time
import zipfile

import cv2 as cv
import numpy as np
import pytest
from openpyxl import Workbook
from tests.test_multiscale_rotation_sift_microscopy_zoom import tissue

from batch_scanner.detectors import source_data_forensics_v10 as v10
from batch_scanner.detectors import visual_sift_forensics as visual

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def book(path, sheets, cached=None):
    """Write sheets {name: rows}; inject cached formula results {(sheet, "C5"): value}."""
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append([None if v is None else v for v in row])
    wb.save(path)
    if cached:
        names = list(sheets)
        with zipfile.ZipFile(path) as archive:
            parts = {i.filename: archive.read(i.filename) for i in archive.infolist()}
        for (sheet, ref), value in cached.items():
            part = f"xl/worksheets/sheet{names.index(sheet) + 1}.xml"
            xml = parts[part].decode()
            pattern = re.compile(rf'(<c r="{ref}"[^>]*><f>[^<]*</f>)<v\s*/?>(?:</v>)?')
            xml, count = pattern.subn(lambda m: f"{m[1]}<v>{value!r}</v>", xml)
            assert count == 1, ref
            parts[part] = xml.encode()
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, data in parts.items():
                archive.writestr(name, data)
    return path


def table(headers, *columns):
    rows = [list(headers)]
    for values in zip(*columns):
        rows.append([v.item() if hasattr(v, "item") else v for v in values])
    return rows


def scan(tmp_path, sheets, cached=None, name="source.xlsx"):
    return v10.scan_paper([book(tmp_path / name, sheets, cached)], only=True)


def rules(hits):
    return {h["rule"] for h in hits}


def only(hits, rule):
    return [h for h in hits if h["rule"] == rule]


def precise(rng, n, lo=1.0, hi=9.0, places=5):
    return rng.uniform(lo, hi, n).round(places)


# ---------------------------------------------------------------------------
# Shared false-positive filters
# ---------------------------------------------------------------------------


def test_low_denominator_grid():
    rng = np.random.default_rng(0)
    assert v10.is_low_denom_grid(rng.integers(1, 90, 30) / 6)
    assert v10.is_low_denom_grid(rng.integers(1, 90, 30) / 12)
    assert v10.is_low_denom_grid(100 * rng.integers(1, 12, 30) / 12)  # percent grid
    assert v10.is_low_denom_grid(rng.integers(0, 500, 30).astype(float))
    assert not v10.is_low_denom_grid(precise(rng, 30))


def test_summary_axis_headers():
    assert v10.is_summary_or_axis_header("Mean")
    assert v10.is_summary_or_axis_header("Panel B | S.D.")
    assert v10.is_summary_or_axis_header("Dose (uM)")
    assert v10.is_summary_or_axis_header("Wavelength (nm)")
    assert v10.is_summary_or_axis_header("noBG")
    assert v10.is_summary_or_axis_header("", np.logspace(-3, 1, 12))
    assert v10.is_summary_or_axis_header("", np.linspace(400, 700, 31))
    assert not v10.is_summary_or_axis_header("Rep 1", precise(np.random.default_rng(1), 12))
    assert not v10.is_summary_or_axis_header("KO", np.sort(precise(np.random.default_rng(1), 12)))


def test_percent_baseline_and_units():
    x = precise(np.random.default_rng(2), 12, 50, 150)
    assert v10.is_baseline_or_unit_shift(x, x + 100)
    assert v10.is_baseline_or_unit_shift(x, x - 100)
    assert v10.is_baseline_or_unit_shift(x, 100 - x)
    assert v10.is_baseline_or_unit_shift(x, x * 1000)
    assert v10.is_baseline_or_unit_shift(x, x / 10)
    assert not v10.is_baseline_or_unit_shift(x, x * 4.6)
    assert not v10.is_baseline_or_unit_shift(x, x + 3)


def test_formula_evaluator_fills_uncached_values(tmp_path):
    path = book(tmp_path / "f.xlsx", {"S": [[1.5, 2.5, 3.5, "=AVERAGE(A1:C1)", "=STDEV(A1:C1)", "=(A1+B1)*2^2-C1/7"]]})
    (sheet,) = v10.load(path, "f.xlsx", [10_000])
    assert sheet.values[0, 3] == pytest.approx(2.5)
    assert sheet.values[0, 4] == pytest.approx(1.0)
    assert sheet.values[0, 5] == pytest.approx(16 - 0.5)


# ---------------------------------------------------------------------------
# Rule 1: cross_panel_sd_scaling
# ---------------------------------------------------------------------------


def panels(m1, s1, m2, s2):
    groups = [f"g{i}" for i in range(len(m1))]
    return {
        "Fig1": table(["Group", "Mean", "SD"], groups, m1, s1),
        "Fig2": table(["Group", "Mean", "SD"], groups, m2, s2),
    }


def test_constant_sd_ratio(tmp_path):
    rng = np.random.default_rng(10)
    m1, s1, m2 = precise(rng, 12, 5, 50, 6), precise(rng, 12, 0.2, 3, 6), precise(rng, 12, 5, 50, 6)
    hits = only(scan(tmp_path, panels(m1, s1, m2, s1 * 4.6)), "cross_panel_sd_scaling")
    (hit,) = [h for h in hits if h["mode"] == "constant_sd_ratio"]
    assert hit["k"] == pytest.approx(4.6) or hit["k"] == pytest.approx(1 / 4.6)
    assert hit["n"] == 12 and hit["max_rel_residual"] < 1e-9


@pytest.mark.parametrize(
    "case",
    ["normalized", "sem_of_same_means", "percent_baseline", "unit_conversion", "independent"],
)
def test_sd_ratio_controls(tmp_path, case):
    rng = np.random.default_rng(11)
    m1, s1 = precise(rng, 12, 105, 150, 6), precise(rng, 12, 0.2, 3, 6)
    m2, s2 = {
        "normalized": (m1 * 4.6, s1 * 4.6),
        "sem_of_same_means": (m1, s1 / math.sqrt(3)),
        "percent_baseline": (m1 - 100, s1),
        "unit_conversion": (m1 * 1000, s1 * 1000),
        "independent": (precise(rng, 12, 5, 50, 6), precise(rng, 12, 0.2, 3, 6)),
    }[case]
    assert not only(scan(tmp_path, panels(m1, s1, m2, s2)), "cross_panel_sd_scaling")


def test_nonzero_sd_at_zero_mean(tmp_path):
    rng = np.random.default_rng(12)
    m1, s1 = precise(rng, 12, 5, 50, 6), precise(rng, 12, 0.2, 3, 6)
    m2, s2 = precise(rng, 12, -5, 5, 6), precise(rng, 12, 0.2, 3, 6)
    m2[:4] = 0.0
    s2[:4] = s1[:4] * 2.3
    hits = only(scan(tmp_path, panels(m1, s1, m2, s2)), "cross_panel_sd_scaling")
    modes = {h["mode"]: h for h in hits}
    assert set(modes) == {"nonzero_sd_at_zero_mean"}
    assert modes["nonzero_sd_at_zero_mean"]["k"] == pytest.approx(2.3)
    assert modes["nonzero_sd_at_zero_mean"]["zero_mean_rows"] == [2, 3, 4, 5]


@pytest.mark.parametrize("cached", [True, False])
def test_fixed_fraction_sd_formulas(tmp_path, cached):
    rng = np.random.default_rng(13)
    means = precise(rng, 12, 5, 50, 4)
    rows = [["Condition", "Mean", "SD"]]
    values = {}
    for r, m in enumerate(means, 2):
        rows.append([f"c{r}", float(m), f"=B{r}*0.05"])
        values["Fig", f"C{r}"] = float(m) * 0.05
    hits = only(scan(tmp_path, {"Fig": rows}, values if cached else None), "cross_panel_sd_scaling")
    (hit,) = hits
    assert hit["mode"] == "fixed_fraction_sd"
    assert hit["fraction"] == pytest.approx(0.05)
    assert hit["live_formulas"] == 12 and hit["formula_example"] == "=B2*0.05"


def test_fixed_fraction_literal_and_random_control(tmp_path):
    rng = np.random.default_rng(14)
    means = precise(rng, 12, 5, 50, 4)
    groups = [f"c{i}" for i in range(12)]
    hit = only(scan(tmp_path, {"F": table(["", "Average", "SEM"], groups, means, means * 0.12)}), "cross_panel_sd_scaling")
    assert hit and hit[0]["fraction"] == pytest.approx(0.12)
    noisy = means * rng.uniform(0.05, 0.2, 12)
    assert not scan(tmp_path, {"F": table(["", "Average", "SEM"], groups, means, noisy.round(6))}, name="n.xlsx")


# ---------------------------------------------------------------------------
# Rule 2: formula_breakpoint_splice
# ---------------------------------------------------------------------------


def calc_sheets(raw, formula, other):
    rows = [["ID", "Raw", "Scaled"]]
    cached = {}
    for i, value in enumerate(raw):
        r = i + 2
        expr, src = formula(r) if r <= 21 else (None, None)
        rows.append([f"s{r}", float(value), expr])
        if src is not None:
            cached["Calc", f"C{r}"] = float(raw[src - 2]) * 2
    return {"Calc": rows, "Other": [["Value"]] + [[float(v)] for v in other]}, cached


def test_row_jump_splice(tmp_path):
    raw = precise(np.random.default_rng(20), 40, places=4)
    other = raw[15:29] + 3.0  # B17:B30 shifted by a constant on another sheet
    jump = lambda r: (f"=B{r}*2", r) if r <= 11 else (f"=B{r + 5}*2", r + 5)
    sheets, cached = calc_sheets(raw, jump, other)
    (hit,) = only(scan(tmp_path, sheets, cached), "formula_breakpoint_splice")
    assert hit["mode"] == "row_jump" and hit["breakpoint_row"] == 12
    assert hit["formula_before"] == "=B11*2" and hit["formula_after"] == "=B17*2"
    assert hit["b"][0] == "Other" and hit["n"] >= 10 and hit["offset"] == pytest.approx(3.0)

    steady = lambda r: (f"=B{r}*2", r)
    sheets, cached = calc_sheets(raw, steady, other)
    assert not only(scan(tmp_path, sheets, cached, "steady.xlsx"), "formula_breakpoint_splice")


@pytest.mark.parametrize("full_copy", [False, True])
def test_ref_error_splice(tmp_path, full_copy):
    rng = np.random.default_rng(21)
    raw = precise(rng, 30, places=4)
    rows = [["ID", "Raw", "Scaled"]]
    cached = {}
    for i, value in enumerate(raw):
        r = i + 2
        if r <= 11:
            rows.append([f"s{r}", float(value), f"=B{r}*2"])
            cached["Calc", f"C{r}"] = float(value) * 2
        else:
            rows.append([f"s{r}", float(value), "=#REF!*2"])
    copied = raw if full_copy else raw[10:24]  # a whole-column copy is not a splice
    sheets = {"Calc": rows, "Copy": [["Value"]] + [[float(v)] for v in copied]}
    hits = only(scan(tmp_path, sheets, cached), "formula_breakpoint_splice")
    if full_copy:
        assert not hits
        return
    (hit,) = hits
    assert hit["mode"] == "ref_error" and hit["breakpoint_row"] == 12
    assert hit["b"][0] == "Copy" and hit["offset"] == 0


# ---------------------------------------------------------------------------
# Rule 3: fractional_tail_null_scored
# ---------------------------------------------------------------------------


def test_null_scored_tails(tmp_path):
    rng = np.random.default_rng(30)
    x = precise(rng, 14)
    y = precise(rng, 14)
    offsets = np.array([1, -1, 2, -2, 3, -3, 1, -1])
    y[:8] = (x[:8] + offsets).round(5)
    y[9] = 10 * x[9]
    hits = scan(tmp_path, {"Panel": table(["WT", "KO", "Other"], x, y, precise(rng, 14))})
    (hit,) = only(hits, "fractional_tail_null_scored")
    assert hit["matched"] == 8 and hit["distinct_offsets"] >= 3
    assert hit["p_value"] < 1e-8 and hit["p_null"] >= 0
    assert hit["zero_sum_offsets"] is True and hit["tenfold_decimal_shift"] is True


def test_null_scored_cross_sheet(tmp_path):
    rng = np.random.default_rng(31)
    x = precise(rng, 12)
    y = (x + rng.choice([-4, -2, 1, 3, 5], 12)).round(5)
    hits = scan(tmp_path, {"Fig2": table(["Ctrl"], x), "FigS4": table(["Treated"], y)})
    (hit,) = only(hits, "fractional_tail_null_scored")
    assert hit["alignment"] == "index" and hit["matched"] == 12
    assert hit["zero_sum_offsets"] is False


@pytest.mark.parametrize("case", ["constant", "percent_baseline", "sixths", "twelfths", "shared_control", "few"])
def test_null_scored_controls(tmp_path, case):
    rng = np.random.default_rng(32)
    x = precise(rng, 14, 10, 90)
    offsets = rng.choice([-2, -1, 1, 2, 3], 14)
    if case in ("sixths", "twelfths"):
        x = rng.integers(1, 400, 14) / (6 if case == "sixths" else 12)
    y = {
        "constant": (x + 1).round(5),
        "percent_baseline": (x - 100).round(5),
        "sixths": x + offsets,
        "twelfths": x + offsets,
        "shared_control": x.copy(),
        "few": np.r_[(x[:5] + offsets[:5]).round(5), precise(rng, 9, 10, 90)],
    }[case]
    assert not scan(tmp_path, {"Panel": table(["WT", "KO"], x, y)})


# ---------------------------------------------------------------------------
# Rule 4: block_reorder_or_lag_shift
# ---------------------------------------------------------------------------


def test_block_reorder(tmp_path):
    rng = np.random.default_rng(40)
    x = precise(rng, 16, places=4)
    y = np.r_[x[4:8], x[12:16], x[0:4], x[8:12]] + rng.choice([-2, -1, 1, 2, 3], 16)
    hits = scan(tmp_path, {"Panel": table(["WT", "KO"], x, y.round(4))})
    (hit,) = only(hits, "block_reorder_or_lag_shift")
    assert hit["mode"] == "block_reorder" and hit["multiset_match_rate"] == 1.0
    assert hit["aligned_match_rate"] < 0.35 and len(hit["blocks"]) == 4


@pytest.mark.parametrize("case", ["sorted", "exact_cross_sheet"])
def test_block_reorder_controls(tmp_path, case):
    x = precise(np.random.default_rng(41), 16, places=4)
    if case == "sorted":
        sheets = {"Panel": table(["WT", "WT sorted"], x, np.sort(x))}
    else:
        sheets = {"Fig1": table(["WT"], x), "Fig5": table(["WT"], np.r_[x[8:], x[:8]])}
    assert not only(scan(tmp_path, sheets), "block_reorder_or_lag_shift")


def test_lag_shift(tmp_path):
    rng = np.random.default_rng(42)
    x = precise(rng, 20, places=4)
    y = precise(rng, 20, places=4)
    y[:6] = (x[:6] + rng.choice([-3, -1, 1, 2, 4], 6)).round(4)
    y[6:14] = (x[7:15] + rng.choice([-3, -1, 1, 2, 4], 8)).round(4)
    hits = only(scan(tmp_path, {"Panel": table(["WT", "KO"], x, y)}), "block_reorder_or_lag_shift")
    (hit,) = hits
    assert hit["mode"] == "lag_shift" and hit["lag"] == 1
    assert hit["lag0_rows_b"] == [2, 7] and hit["lagged_rows_b"] == [8, 15]


def test_lag_shift_control_outlier_removed(tmp_path):
    rng = np.random.default_rng(43)
    x = precise(rng, 20, places=4)
    y = np.r_[x[:6], x[7:], precise(rng, 1, places=4)]  # one row excluded, exact copy
    assert not only(scan(tmp_path, {"A": table(["All"], x), "B": table(["Filtered"], y)}), "block_reorder_or_lag_shift")


# ---------------------------------------------------------------------------
# Rule 5: any_position_midpoint_and_sd_mean
# ---------------------------------------------------------------------------


def test_any_position_midpoint(tmp_path):
    rng = np.random.default_rng(50)
    rows = [["Rep 1", "Rep 2", "Rep 3", "Rep 4"]]
    for t in range(10):
        others = precise(rng, 3, 1, 9, 6)
        mid = others.mean() if t % 2 == 0 else math.exp(np.log(others).mean())
        row = list(others)
        row.insert(t % 4, round(float(mid), 6))
        rows.append([float(v) for v in row])
    (hit,) = only(scan(tmp_path, {"Replicates": rows}), "any_position_midpoint_and_sd_mean")
    assert hit["mode"] == "any_position_midpoint" and hit["width"] == 4
    assert hit["matched"] == 10 and set(hit["kinds"]) == {"arithmetic", "geometric"}
    assert {p for p, _ in hit["positions"]} == {1, 2, 3, 4}


@pytest.mark.parametrize("case", ["local_mean_header", "twelfths", "random"])
def test_midpoint_controls(tmp_path, case):
    rng = np.random.default_rng(51)
    if case == "local_mean_header":
        rows = [["Panel C", None, None, None], ["R1", "R2", "R3", "Mean"]]
        for _ in range(10):
            reps = precise(rng, 3, 1, 9, 4)
            rows.append([*map(float, reps), round(float(reps.mean()), 4)])
    elif case == "twelfths":
        rows = [["Low", "Mid", "High"]]
        for _ in range(10):
            a, c = rng.integers(1, 60, 2) / 6
            rows.append([a, (a + c) / 2, c])
        rows[0] = ["A", "B", "C"]
    else:
        rows = [["Rep 1", "Rep 2", "Rep 3"]] + [list(map(float, precise(rng, 3, 1, 9, 4))) for _ in range(10)]
    assert not only(scan(tmp_path, {"S": rows}), "any_position_midpoint_and_sd_mean")


@pytest.mark.parametrize("own_mean", [True, False])
def test_stdev_includes_own_mean(tmp_path, own_mean):
    rng = np.random.default_rng(52)
    rows = [["Rep 1", "Rep 2", "Rep 3", "Mean", "SD"]]
    cached = {}
    for r in range(2, 8):
        reps = precise(rng, 3, 1, 9, 4)
        span = f"B{r}:E{r}" if own_mean else f"B{r}:D{r}"
        rows.append([*map(float, reps), f"=AVERAGE(B{r}:D{r})", f"=STDEV({span})"])
        cached["S", f"D{r}".replace("D", "E")] = float(reps.mean())
        vals = [*reps, reps.mean()] if own_mean else list(reps)
        cached["S", f"F{r}"] = float(np.std(vals, ddof=1))
    rows = [[None, *row] for row in rows]
    hits = only(scan(tmp_path, {"S": rows}, cached), "any_position_midpoint_and_sd_mean")
    if own_mean:
        (hit,) = hits
        assert hit["mode"] == "stdev_includes_own_mean" and hit["n"] == 6
        assert hit["stdev_formula"] == "=STDEV(B2:E2)" and hit["average_formula"] == "=AVERAGE(B2:D2)"
    else:
        assert not hits


# ---------------------------------------------------------------------------
# Rule 6: piecewise_scaled_curve
# ---------------------------------------------------------------------------


def curve(rng, n=30):
    t = np.linspace(0, 3 * np.pi, n)
    return (2.5 + np.sin(t) + rng.normal(0, 0.05, n)).round(6)


def test_piecewise_scaled_curve(tmp_path):
    x = curve(np.random.default_rng(60))
    y = np.r_[x[:14] * 1.37, x[14:] * 1.61]
    (hit,) = only(scan(tmp_path, {"Traces": table(["Trace A", "Trace B"], x, y)}), "piecewise_scaled_curve")
    assert hit["scales"] == [pytest.approx(1.37), pytest.approx(1.61)]
    assert hit["breakpoints_b"] == [16] and hit["segment_lengths"] == [14, 16]


def test_piecewise_three_segments_cross_sheet(tmp_path):
    x = curve(np.random.default_rng(61), 36)
    y = np.r_[x[:10] * 0.94, x[10:24] * 1.12, x[24:] * 0.81]
    (hit,) = only(scan(tmp_path, {"Fig3": table(["Ctrl"], x), "FigS2": table(["siRNA"], y)}), "piecewise_scaled_curve")
    assert len(hit["scales"]) == 3 and hit["segment_lengths"] == [10, 14, 12]


@pytest.mark.parametrize("case", ["global_scale", "log_dose_axis", "wavelength_axis", "normalized_label"])
def test_piecewise_controls(tmp_path, case):
    rng = np.random.default_rng(62)
    x = curve(rng)
    names = ["Trace A", "Trace B"]
    if case == "log_dose_axis":
        x = np.logspace(-3, 1, 30)
        names = ["", "Signal"]
    if case == "wavelength_axis":
        x = np.linspace(400.25, 700.25, 30)
        names = ["Wavelength (nm)", "Absorbance"]
    if case == "normalized_label":
        names = ["Trace A", "Trace A normalized"]
    y = x * 1.37 if case == "global_scale" else np.r_[x[:14] * 1.37, x[14:] * 1.61]
    assert not only(scan(tmp_path, {"S": table(names, x, y)}), "piecewise_scaled_curve")


# ---------------------------------------------------------------------------
# Rule 7: prism_duplicate_fit_stats
# ---------------------------------------------------------------------------

PARAMS = ["Bottom", "Top", "LogIC50", "HillSlope", "IC50", "Span", "R square", "Sum of Squares", "Sy.x"]


def prism(raw_b_same=False, fits_same=True):
    rng = np.random.default_rng(70)
    a = precise(rng, 8, 10, 100, 3)
    b = a.copy() if raw_b_same else precise(rng, 8, 10, 100, 3)
    fit = precise(rng, len(PARAMS), 0.1, 90, 5)
    other = fit if fits_same else precise(rng, len(PARAMS), 0.1, 90, 5)
    results = [[None, "Drug A", "Drug B"], ["Best-fit values", None, None]]
    results += [[p, float(u), float(v)] for p, u, v in zip(PARAMS, fit, other)]
    return {"Data": table(["Log conc", "Drug A", "Drug B"], np.linspace(-9, -5, 8), a, b), "Nonlin fit": results}


def test_prism_duplicate_fit_stats(tmp_path):
    (hit,) = only(scan(tmp_path, prism()), "prism_duplicate_fit_stats")
    assert hit["n"] == len(PARAMS) and hit["raw_differs"] is True
    assert hit["a"][5] == "Drug A" and hit["b"][5] == "Drug B" and "IC50" in hit["parameters"]


@pytest.mark.parametrize("kwargs", [{"raw_b_same": True}, {"fits_same": False}])
def test_prism_controls(tmp_path, kwargs):
    assert not only(scan(tmp_path, prism(**kwargs)), "prism_duplicate_fit_stats")


# ---------------------------------------------------------------------------
# Interface, null workbooks and speed
# ---------------------------------------------------------------------------


def test_null_workbook_is_quiet_and_fast(tmp_path):
    rng = np.random.default_rng(80)
    sheets = {}
    for s in range(3):
        cols = [precise(rng, 200, 0.5, 120, 5) for _ in range(30)]
        sheets[f"Panel {s}"] = table([f"Sample {j}" for j in range(30)], *cols)
    sheets["Means"] = table(
        ["Group", "Mean", "SD", "Mean", "SD"],
        [f"g{i}" for i in range(40)],
        precise(rng, 40, 5, 50, 6),
        precise(rng, 40, 0.2, 3, 6),
        precise(rng, 40, 5, 50, 6),
        precise(rng, 40, 0.2, 3, 6),
    )
    path = book(tmp_path / "null.xlsx", sheets)
    started = time.process_time()  # CPU time: wall time fails on a busy machine
    hits = v10.scan_paper([path], only=True)
    elapsed = time.process_time() - started
    assert hits == []
    assert elapsed < 3.0, elapsed


def test_interface_schema_and_routing(tmp_path):
    rng = np.random.default_rng(81)
    x = precise(rng, 14)
    y = (x + rng.choice([-2, -1, 1, 2, 3], 14)).round(5)
    path = book(tmp_path / "tails.xlsx", {"Panel": table(["WT", "KO"], x, y)})
    hits = v10.scan_paper([path, path], only=True)  # duplicate files are scanned once
    assert hits and rules(hits) <= v10.V10_RULES
    for hit in hits:
        assert hit["module"] == "source_data_v10" and hit["asset"] == "tails.xlsx"
        assert {"rule", "score", "a"} <= set(hit)
    json.dumps(hits)
    assert not v10.scan_paper([path], disclosed={"tails.xlsx"}, only=True)
    combined = v10.scan_paper([path])
    assert rules(hits) <= rules(combined) and any(h["module"] != "source_data_v10" for h in combined)


def test_broken_workbook_is_skipped(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip")
    assert v10.scan_paper([bad], only=True) == []


# ---------------------------------------------------------------------------
# Part B: overlay masking in visual_sift_forensics
# ---------------------------------------------------------------------------


def field(seed):
    rng = np.random.default_rng(seed)
    plane = rng.normal(28, 6, (320, 320)).clip(0, 255).astype("B")
    for _ in range(260):
        xy = tuple(map(int, rng.integers(0, 320, 2)))
        axes = tuple(map(int, rng.integers(3, 9, 2)))
        cv.ellipse(plane, xy, axes, float(rng.uniform(0, 180)), 0, 360, int(rng.integers(60, 140)), -1, cv.LINE_AA)
    plane = cv.GaussianBlur(plane, (5, 5), 1.2)
    zero = np.zeros_like(plane)
    return cv.merge([zero, plane, zero])  # GFP-like green channel only


def annotate(image, label):
    image = image.copy()
    cv.putText(image, label, (12, 52), cv.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 3, cv.LINE_AA)
    cv.putText(image, "WT Control", (12, 300), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv.LINE_AA)
    cv.rectangle(image, (215, 270), (300, 278), (255, 255, 255), -1)  # scale bar
    cv.putText(image, "50 um", (222, 262), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
    return image


def test_overlay_mask_covers_annotations_only():
    plain = field(3)
    mask = visual.overlay_mask(annotate(plain, "DAPI"))
    assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 255}
    assert (mask[20:56, 14:120] == 0).mean() > 0.9  # "DAPI"
    assert (mask[270:279, 215:301] == 0).all()  # scale bar
    assert (mask[100:240, 60:260] == 255).mean() > 0.97  # specimen interior
    assert (visual.overlay_mask(plain) == 255).mean() > 0.97
    assert (visual.overlay_mask(tissue()) == 255).mean() > 0.95
    framed = cv.copyMakeBorder(tissue(), 12, 12, 12, 12, cv.BORDER_CONSTANT, value=(255, 255, 255))
    framed_mask = visual.overlay_mask(framed)
    assert (framed_mask[:12] == 0).all() and (framed_mask[:, -12:] == 0).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("background", ["fluorescence", "tissue"])
def test_identical_overlays_on_different_specimens(seed, background):
    make = field if background == "fluorescence" else tissue
    a = annotate(make(seed), "DAPI")
    b = annotate(make(seed + 100), "DAPI")
    assert not visual.scan({"a": a, "b": b})


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("background", ["fluorescence", "tissue"])
def test_rotated_duplicate_with_overlays_is_kept(seed, background):
    base = field(seed) if background == "fluorescence" else tissue(seed)
    turned = cv.warpAffine(
        base,
        cv.getRotationMatrix2D((159.5, 159.5), 23, 1.12),
        (320, 320),
        borderMode=cv.BORDER_REFLECT_101,
    )
    hits = visual.scan({"a": annotate(base, "DAPI"), "b": annotate(turned, "GFP")})
    assert "sift_overlap" in rules(hits)


@pytest.mark.parametrize(
    "hdr_a,hdr_b",
    [("log2(iBAQ) A", "log2(iBAQ) B"), ("LFQ intensity 1", "LFQ intensity 2"),
     ("Perimeter", "Perimeter2"), ("corr_age", "x"), ("Age at visit (weeks)", "x")],
)
def test_null_scored_wm594_benign_headers_skipped(tmp_path, hdr_a, hdr_b):
    rng = np.random.default_rng(30)
    x = precise(rng, 14)
    y = precise(rng, 14)
    y[:8] = (x[:8] + np.array([1, -1, 2, -2, 3, -3, 1, -1])).round(5)
    hits = scan(tmp_path, {"Panel": table([hdr_a, hdr_b, "Other"], x, y, precise(rng, 14))})
    assert not only(hits, "fractional_tail_null_scored")
    # positive control with neutral headers still fires
    hits = scan(tmp_path, {"Panel": table(["WT", "KO", "Other"], x, y, precise(rng, 14))}, name="pos.xlsx")
    assert only(hits, "fractional_tail_null_scored")
