"""Unit tests for batch_v14 spectroscopy, analytical chemistry & materials forensics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from openpyxl import Workbook

from batch_scanner.detectors import spectroscopy_forensics as sf


def _write_xlsx(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def _make_pdf_with_polylines(
    path: Path,
    polylines: list[tuple[np.ndarray, np.ndarray]],
    labels: list[tuple[float, float, str]],
) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=500)
    for x, y, txt in labels:
        page.insert_text((x, y), txt, fontsize=10)
    for xs, ys in polylines:
        shape = page.new_shape()
        pts = [pymupdf.Point(float(xi), float(yi)) for xi, yi in zip(xs, ys)]
        shape.draw_polyline(pts)
        shape.finish(color=(0.1, 0.2, 0.7), width=0.8, closePath=False)
        shape.commit()
    doc.save(path)
    doc.close()
    return path


def _gaussian(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


# ---------------------------------------------------------------------------
# Exports & contract
# ---------------------------------------------------------------------------


def test_exports_and_hit_schema(tmp_path: Path):
    assert sf.MODULE == "spectroscopy_v14"
    assert sf.V14_RULES == sf.V14_SPEC_RULES == {
        "spec_vector_peak_excision",
        "spec_noise_floor_clone",
        "spec_xps_envelope_or_doublet_violation",
        "spec_electrochem_faraday_or_ce_violation",
    }
    assert sf.scan_paper([]) == []


# ---------------------------------------------------------------------------
# Rule 1: spec_vector_peak_excision
# ---------------------------------------------------------------------------


def test_tabular_flat_bridge_peak_excision_flagged(tmp_path: Path):
    rng = np.random.default_rng(42)
    x = np.linspace(10.0, 80.0, 300)
    y = 50.0 + _gaussian(x, 28.0, 1.0, 400.0) + _gaussian(x, 45.0, 1.2, 300.0) + rng.normal(0.0, 6.0, len(x))
    # Excise an impurity peak around indices 140..160 with a flat baseline bridge
    y[140:160] = 52.0
    rows = [["Fig 1a XRD"], ["2theta (deg)", "Sample A Intensity (a.u.)"]] + [
        [float(xi), float(yi)] for xi, yi in zip(x, y)
    ]
    book = _write_xlsx(tmp_path / "xrd.xlsx", {"Fig1a_XRD": rows})
    hits = sf.scan_paper([book])
    exc = [h for h in hits if h["rule"] == "spec_vector_peak_excision"]
    assert len(exc) == 1
    assert exc[0]["module"] == "spectroscopy_v14"
    assert exc[0]["evidence"]["subtype"] == "flat_bridge"
    assert exc[0]["evidence"]["bridge_points"] >= 18
    # Must be strict JSON serializable without NaN
    json.dumps(hits, allow_nan=False)


def test_tabular_linear_bridge_peak_excision_flagged(tmp_path: Path):
    rng = np.random.default_rng(7)
    x = np.linspace(400.0, 2000.0, 320)
    y = 100.0 + 0.05 * x + _gaussian(x, 1350.0, 25.0, 500.0) + rng.normal(0.0, 8.0, len(x))
    # Linearly interpolate across indices 110..128 to erase a peak
    y[110:129] = np.linspace(y[110], y[128], 19)
    rows = [["Raman Shift (cm-1)", "Graphene Sample (a.u.)"]] + [[float(xi), float(yi)] for xi, yi in zip(x, y)]
    book = _write_xlsx(tmp_path / "raman.xlsx", {"Raman": rows})
    hits = sf.scan_paper([book])
    exc = [h for h in hits if h["rule"] == "spec_vector_peak_excision"]
    assert len(exc) == 1
    assert exc[0]["evidence"]["subtype"] == "linear_bridge"


def test_zero_clipped_and_simulated_curves_not_flagged(tmp_path: Path):
    rng = np.random.default_rng(11)
    x = np.linspace(10.0, 80.0, 300)
    # Zero-clipped detector floor (legitimate baseline thresholding)
    y_clip = np.maximum(0.0, _gaussian(x, 28.0, 1.0, 400.0) + rng.normal(0.0, 6.0, len(x)))
    y_clip[140:165] = 0.0
    # Smooth noiseless DFT simulated XRD curve
    y_sim = _gaussian(x, 28.0, 0.8, 500.0) + _gaussian(x, 55.0, 0.8, 300.0)
    rows = [["2theta (deg)", "Clipped Exp", "Simulated DFT"]] + [
        [float(xi), float(a), float(b)] for xi, a, b in zip(x, y_clip, y_sim)
    ]
    book = _write_xlsx(tmp_path / "benign_xrd.xlsx", {"XRD": rows})
    hits = sf.scan_paper([book])
    assert not [h for h in hits if h["rule"] == "spec_vector_peak_excision"]


def test_pdf_vector_deleted_vertices_and_backtrack_flagged(tmp_path: Path):
    rng = np.random.default_rng(101)
    xs = np.linspace(80.0, 480.0, 220)
    ys = 350.0 - (_gaussian(xs, 180.0, 8.0, 120.0) + rng.normal(0.0, 3.0, len(xs)))
    # Delete 20 vertices in the middle to mimic Adobe Illustrator peak excision
    xs_del = np.concatenate([xs[:100], xs[120:]])
    ys_del = np.concatenate([ys[:100], ys[120:]])
    pdf1 = _make_pdf_with_polylines(
        tmp_path / "xrd_deleted.pdf",
        [(xs_del, ys_del)],
        [(230, 390, "2theta (deg)"), (45, 250, "XRD Intensity (a.u.)")],
    )
    hits1 = sf.scan_paper([pdf1])
    assert any(
        h["rule"] == "spec_vector_peak_excision"
        and h["evidence"]["subtype"] == "vector_deleted_vertices_bridge"
        for h in hits1
    )

    # Abrupt non-monotonic X backtracking (Z-fold hand splice)
    xs_bt = xs.copy()
    xs_bt[100:115] = np.linspace(xs[100], xs[100] - 25.0, 15)
    pdf2 = _make_pdf_with_polylines(
        tmp_path / "xrd_backtrack.pdf",
        [(xs_bt, ys)],
        [(230, 390, "2theta (deg)"), (45, 250, "XRD Intensity (a.u.)")],
    )
    hits2 = sf.scan_paper([pdf2])
    assert any(
        h["rule"] == "spec_vector_peak_excision"
        and h["evidence"]["subtype"] == "non_monotonic_x_backtrack"
        for h in hits2
    )


def test_pdf_cv_hysteresis_loop_and_shared_break_excluded(tmp_path: Path):
    # Closed CV loop (non-monotonic X) MUST NOT trigger
    theta = np.linspace(0, 2 * math.pi, 180)
    xs_cv = 280.0 + 160.0 * np.cos(theta)
    ys_cv = 250.0 + 80.0 * np.sin(theta) + 15.0 * np.sin(2 * theta)
    pdf_cv = _make_pdf_with_polylines(
        tmp_path / "cv_loop.pdf",
        [(xs_cv, ys_cv)],
        [(220, 380, "Potential (V vs. RHE)"), (50, 240, "Cyclic Voltammetry mA cm-2")],
    )
    assert not [h for h in sf.scan_paper([pdf_cv]) if h["rule"] == "spec_vector_peak_excision"]

    # Two stacked FTIR curves sharing an intentional CO2-band axis break MUST NOT trigger
    rng = np.random.default_rng(102)
    xs = np.linspace(80.0, 480.0, 220)
    xs_brk = np.concatenate([xs[:100], xs[120:]])
    y1 = 360.0 - (_gaussian(xs_brk, 150.0, 10.0, 60.0) + rng.normal(0.0, 2.5, len(xs_brk)))
    y2 = 240.0 - (_gaussian(xs_brk, 350.0, 12.0, 70.0) + rng.normal(0.0, 2.5, len(xs_brk)))
    pdf_brk = _make_pdf_with_polylines(
        tmp_path / "ftir_break.pdf",
        [(xs_brk, y1), (xs_brk, y2)],
        [(230, 410, "Wavenumber (cm-1)"), (45, 250, "FTIR Transmittance (a.u.)")],
    )
    assert not [h for h in sf.scan_paper([pdf_brk]) if h["rule"] == "spec_vector_peak_excision"]


# ---------------------------------------------------------------------------
# Rule 2: spec_noise_floor_clone
# ---------------------------------------------------------------------------


def test_noise_floor_clone_flagged_and_benign_excluded(tmp_path: Path):
    rng = np.random.default_rng(2025)
    x = np.linspace(200.0, 1800.0, 400)
    noise = rng.normal(0.0, 5.0, len(x))
    # Two distinct materials with DIFFERENT peaks but CLONED thermal noise floor!
    y_a = 100.0 + _gaussian(x, 600.0, 25.0, 350.0) + noise
    y_b = 120.0 + _gaussian(x, 1250.0, 30.0, 420.0) + noise * 1.15
    # Independent noisy curve sharing the exact same sharp Bragg peak as y_a (must NOT flag!)
    y_indep = 100.0 + _gaussian(x, 600.0, 8.0, 450.0) + rng.normal(0.0, 5.0, len(x))
    # Affine-rescaled copy of y_a at lag 0 (must NOT flag as noise-floor clone!)
    y_norm = (y_a - y_a.min()) / (y_a.max() - y_a.min())
    # Periodic etalon fringe curves (low spectral entropy -> must NOT flag!)
    fringe = 6.0 * np.sin(2 * math.pi * np.arange(len(x)) / 5.0)
    y_f1 = 100.0 + _gaussian(x, 500.0, 30.0, 200.0) + fringe
    y_f2 = 100.0 + _gaussian(x, 1100.0, 30.0, 200.0) + fringe

    rows = [["Raman shift (cm-1)", "Catalyst A", "Catalyst B", "Independent", "Catalyst A norm", "Film 1", "Film 2"]] + [
        [float(xi), float(a), float(b), float(c), float(d), float(f1), float(f2)]
        for xi, a, b, c, d, f1, f2 in zip(x, y_a, y_b, y_indep, y_norm, y_f1, y_f2)
    ]
    book = _write_xlsx(tmp_path / "raman_clone.xlsx", {"Raman": rows})
    hits = [h for h in sf.scan_paper([book]) if h["rule"] == "spec_noise_floor_clone"]
    assert len(hits) == 1
    ev = hits[0]["evidence"]
    assert "Catalyst A" in ev["trace_a"]["label"] and "Catalyst B" in ev["trace_b"]["label"]
    assert ev["noise_pearson_ncc"] >= 0.95
    assert ev["overlap_nonflat_points"] >= 120


def test_noise_floor_clone_shifted_lag(tmp_path: Path):
    rng = np.random.default_rng(303)
    x = np.linspace(10.0, 90.0, 360)
    base_noise = rng.normal(0.0, 4.0, len(x) + 40)
    y_a = 80.0 + _gaussian(x, 30.0, 1.5, 300.0) + base_noise[: len(x)]
    # Shifted noise floor by 25 steps + moved peak
    y_b = 80.0 + _gaussian(x, 60.0, 1.5, 320.0) + base_noise[25 : 25 + len(x)]
    rows = [["2theta (deg)", "Sample X", "Sample Y"]] + [[float(xi), float(a), float(b)] for xi, a, b in zip(x, y_a, y_b)]
    book = _write_xlsx(tmp_path / "xrd_lag.xlsx", {"XRD": rows})
    hits = [h for h in sf.scan_paper([book]) if h["rule"] == "spec_noise_floor_clone"]
    assert len(hits) == 1
    assert abs(hits[0]["evidence"]["lag_points"]) == 25


# ---------------------------------------------------------------------------
# Rule 3: spec_xps_envelope_or_doublet_violation
# ---------------------------------------------------------------------------


def test_xps_envelope_contradiction_and_doublet_violation(tmp_path: Path):
    be = np.linspace(172.0, 158.0, 141)  # descending BE as in CasaXPS
    bg = 500.0 + 30.0 * (be - 158.0)
    # S 2p doublet: expected 2p3/2 : 2p1/2 = 2:1. Make it wildly inverted (0.75:1 -> 62.5% dev)!
    p_32 = _gaussian(be, 163.5, 0.55, 600.0)
    p_12 = _gaussian(be, 164.7, 0.55, 800.0)
    # Contradictory fitted envelope (claims a big peak at 168 eV that doesn't exist in components!)
    env_bad = bg + p_32 + p_12 + _gaussian(be, 168.5, 0.7, 1400.0)
    raw = env_bad + np.random.default_rng(1).normal(0, 15.0, len(be))

    rows = [["Binding Energy (eV)", "Raw", "Background", "Envelope", "S 2p3/2", "S 2p1/2"]] + [
        [float(x), float(r), float(b), float(e), float(c1), float(c2)]
        for x, r, b, e, c1, c2 in zip(be, raw, bg, env_bad, p_32, p_12)
    ]
    book = _write_xlsx(tmp_path / "xps_bad.xlsx", {"XPS_S2p": rows})
    hits = [h for h in sf.scan_paper([book]) if h["rule"] == "spec_xps_envelope_or_doublet_violation"]
    subtypes = {h["evidence"]["subtype"] for h in hits}
    assert "xps_envelope_sum_contradiction" in subtypes
    assert "xps_spin_orbit_doublet_ratio_violation" in subtypes


def test_xps_valid_conventions_and_ru3d_overlap_not_flagged(tmp_path: Path):
    be = np.linspace(172.0, 158.0, 141)
    bg = 500.0 + 25.0 * (be - 158.0)
    p_32 = _gaussian(be, 163.5, 0.55, 1000.0)
    p_12 = _gaussian(be, 164.7, 0.55, 510.0)  # ratio 1.96 vs 2.0 (valid)
    env = bg + p_32 + p_12
    raw = env + np.random.default_rng(2).normal(0, 10.0, len(be))

    # Convention B (XPSPEAK41): each component ALREADY includes Shirley background
    rows_bg_inc = [["Binding Energy (eV)", "Exp", "Shirley BG", "Sum", "S 2p3/2", "S 2p1/2"]] + [
        [float(x), float(r), float(b), float(e), float(b + c1), float(b + c2)]
        for x, r, b, e, c1, c2 in zip(be, raw, bg, env, p_32, p_12)
    ]
    # Ru 3d overlaps C 1s -> MUST be excluded even with extreme ratio
    be_ru = np.linspace(292.0, 276.0, 161)
    bg_ru = 400.0 + 10.0 * (be_ru - 276.0)
    ru_52 = _gaussian(be_ru, 280.1, 0.5, 500.0)
    ru_32 = _gaussian(be_ru, 284.3, 0.7, 1500.0)  # boosted by C 1s overlap
    rows_ru = [["Binding Energy (eV)", "Raw", "Background", "Fit", "Ru 3d5/2", "Ru 3d3/2"]] + [
        [float(x), float(b + c1 + c2), float(b), float(b + c1 + c2), float(c1), float(c2)]
        for x, b, c1, c2 in zip(be_ru, bg_ru, ru_52, ru_32)
    ]
    book = _write_xlsx(tmp_path / "xps_valid.xlsx", {"XPS_S2p": rows_bg_inc, "XPS_Ru3d": rows_ru})
    hits = [h for h in sf.scan_paper([book]) if h["rule"] == "spec_xps_envelope_or_doublet_violation"]
    assert hits == []


# ---------------------------------------------------------------------------
# Rule 4: spec_electrochem_faraday_or_ce_violation
# ---------------------------------------------------------------------------


def test_battery_ce_closure_and_impossible_ce_flagged(tmp_path: Path):
    cycles = np.arange(1, 31, dtype=float)
    q_chg = 200.0 - 0.5 * cycles
    q_dis = 0.84 * q_chg  # true CE is 84%, NOT 99.6%!
    ce_fake = np.full_like(cycles, 99.6)
    rows_closure = [["Cycle Number", "Charge Capacity (mAh/g)", "Discharge Capacity (mAh/g)", "Coulombic Efficiency (%)"]] + [
        [float(c), float(qc), float(qd), float(ce)] for c, qc, qd, ce in zip(cycles, q_chg, q_dis, ce_fake)
    ]

    # Sustained impossible CE > 103% across cycles 6..30 (no disclosure)
    ce_imposs = np.array([98.0, 99.0, 100.0, 100.5, 101.0] + [104.2] * 25)
    rows_imposs = [["Cycle", "Discharge Capacity (mAh/g)", "CE (%)"]] + [
        [float(c), float(qd), float(ce)] for c, qd, ce in zip(cycles, q_dis, ce_imposs)
    ]

    book = _write_xlsx(tmp_path / "battery_bad.xlsx", {"Closure": rows_closure, "HighCE": rows_imposs})
    hits = [h for h in sf.scan_paper([book]) if h["rule"] == "spec_electrochem_faraday_or_ce_violation"]
    subtypes = {h["evidence"]["subtype"] for h in hits}
    assert "ce_arithmetic_closure_contradiction" in subtypes
    assert "sustained_impossible_ce_gt_101_5" in subtypes


def test_battery_legitimate_conventions_and_disclosed_prelithiation_excluded(tmp_path: Path):
    cycles = np.arange(1, 31, dtype=float)
    q_dis = 180.0 - 0.2 * cycles
    # Anode half-cell convention: CE = 100 * Q_chg / Q_dis = 99.2%
    q_chg = 0.992 * q_dis
    ce_anode = 100.0 * q_chg / q_dis

    # Lag-1 convention: CE[i] = 100 * Q_dis[i] / Q_chg[i-1]
    q_chg2 = np.linspace(200.0, 140.0, 30)
    q_dis2 = np.concatenate([[195.0], 0.99 * q_chg2[:-1]])
    ce_lag1 = np.concatenate([[97.5], 100.0 * q_dis2[1:] / q_chg2[:-1]])

    # Formation cycles 1-3 have CE = 108%, then normal 99.6%
    ce_form = np.array([108.0, 106.0, 103.0, 100.2, 99.8] + [99.6] * 25)

    rows_anode = [["Cycle", "Charge Capacity (mAh/g)", "Discharge Capacity (mAh/g)", "CE (%)"]] + [
        [float(c), float(qc), float(qd), float(ce)] for c, qc, qd, ce in zip(cycles, q_chg, q_dis, ce_anode)
    ]
    rows_lag1 = [["Cycle", "Charge Capacity (mAh/g)", "Discharge Capacity (mAh/g)", "CE (%)"]] + [
        [float(c), float(qc), float(qd), float(ce)] for c, qc, qd, ce in zip(cycles, q_chg2, q_dis2, ce_lag1)
    ]
    rows_form = [["Cycle", "Discharge Capacity (mAh/g)", "CE (%)"]] + [
        [float(c), float(qd), float(ce)] for c, qd, ce in zip(cycles, q_dis, ce_form)
    ]
    book = _write_xlsx(
        tmp_path / "battery_ok.xlsx",
        {"Anode": rows_anode, "Lag1": rows_lag1, "Formation": rows_form},
    )
    assert sf.scan_paper([book]) == []

    # Disclosed pre-lithiation in XML suppresses impossible-CE alert
    ce_preli = np.array([105.0] * 30)
    book_preli = _write_xlsx(
        tmp_path / "preli.xlsx",
        {"Cycling": [["Cycle", "Discharge Capacity (mAh/g)", "CE (%)"]] + [[float(c), 180.0, float(v)] for c, v in zip(cycles, ce_preli)]},
    )
    xml_path = tmp_path / "article.xml"
    xml_path.write_text(
        "<article><body><p>Because of pre-lithiation of the silicon anode, CE exceeds 100%.</p></body></article>"
    )
    assert sf.scan_paper([book_preli], xml=[xml_path]) == []


def test_jats_xml_battery_and_xps_table_violations(tmp_path: Path):
    xml = tmp_path / "tables.xml"
    xml.write_text(
        """<article><body>
        <table-wrap>
          <label>Table 1</label>
          <caption><p>Battery cycling performance and Coulombic efficiency.</p></caption>
          <table>
            <tr><th>Sample</th><th>Charge Capacity (mAh/g)</th><th>Discharge Capacity (mAh/g)</th><th>Coulombic Efficiency (%)</th></tr>
            <tr><td>Cell A</td><td>200</td><td>160</td><td>99.2</td></tr>
            <tr><td>Cell B</td><td>190</td><td>150</td><td>98.9</td></tr>
            <tr><td>Cell C</td><td>185</td><td>145</td><td>99.1</td></tr>
          </table>
        </table-wrap>
        <table-wrap>
          <label>Table 2</label>
          <caption><p>XPS fitting parameters for Mo 3d core level.</p></caption>
          <table>
            <tr><th>Component</th><th>Peak Area</th></tr>
            <tr><td>Mo4+ 3d5/2</td><td>1200</td></tr>
            <tr><td>Mo4+ 3d3/2</td><td>1500</td></tr>
          </table>
        </table-wrap>
        </body></article>"""
    )
    hits = sf.scan_paper([xml])
    rules = {h["rule"] for h in hits}
    assert "spec_electrochem_faraday_or_ce_violation" in rules
    assert "spec_xps_envelope_or_doublet_violation" in rules


# ---------------------------------------------------------------------------
# Empirical FP-guard regression tests (from 2,335-paper sweep)
# ---------------------------------------------------------------------------


def test_regression_non_spectral_tables_and_grating_stitch_excluded(tmp_path: Path):
    rng = np.random.default_rng(501)
    # 1) Proteomics limma table with flat imputed run -> MUST NOT trigger peak excision
    idx = np.arange(1, 201, dtype=float)
    lfc = rng.normal(0.0, 1.5, len(idx))
    lfc[80:110] = 0.0722
    rows_limma = [["Index", "SILAC_limma | log2FoldChange"]] + [[float(i), float(v)] for i, v in zip(idx, lfc)]

    # 2) Multi-window stitched Raman scan (single jump back from 1700 to 1380 cm-1) -> MUST NOT trigger backtrack
    x_stitch = np.concatenate([np.linspace(400.0, 1700.0, 130), np.linspace(1380.0, 2200.0, 90)])
    y_stitch = 100.0 + _gaussian(x_stitch, 1350.0, 30.0, 400.0) + rng.normal(0.0, 5.0, len(x_stitch))
    rows_stitch = [["Raman shift (cm-1)", "Intensity (a.u.)"]] + [
        [float(xi), float(yi)] for xi, yi in zip(x_stitch, y_stitch)
    ]

    # 3) Heavily quantized / low-unique-ratio voltage time series -> MUST NOT trigger flat bridge
    t = np.linspace(0.0, 50.0, 250)
    v = np.round(1.915 + rng.normal(0.0, 0.002, len(t)), 3)
    v[100:112] = 1.919
    rows_volt = [["Time / h", "Voltage / V"]] + [[float(ti), float(vi)] for ti, vi in zip(t, v)]

    book = _write_xlsx(
        tmp_path / "fp_regress_excision.xlsx",
        {"Limma": rows_limma, "RamanStitch": rows_stitch, "Voltage": rows_volt},
    )
    assert sf.scan_paper([book]) == []


def test_regression_noise_floor_fps_excluded(tmp_path: Path):
    rng = np.random.default_rng(502)
    x = np.linspace(400.0, 1800.0, 320)
    noise = rng.normal(0.0, 6.0, len(x))

    # 1) Femtosecond transient absorption (fs-TA) time-delay series -> MUST NOT trigger
    y_ta1 = _gaussian(x, 700.0, 40.0, 300.0) + noise
    y_ta2 = _gaussian(x, 700.0, 40.0, 220.0) + _gaussian(x, 1200.0, 50.0, 120.0) + noise
    rows_ta = [["Wavelength (nm)", "fs-TA | 1.5 ps", "fs-TA | 40 ps"]] + [
        [float(xi), float(a), float(b)] for xi, a, b in zip(x, y_ta1, y_ta2)
    ]

    # 2) Baseline-subtracted copy of same spectrum (diff is smooth linear tilt) -> MUST NOT trigger
    y_raw = 200.0 + 0.15 * x + _gaussian(x, 900.0, 35.0, 400.0) + noise
    y_bsub = y_raw - (150.0 + 0.15 * x)
    rows_bsub = [["Raman shift (cm-1)", "Sample Raw", "Sample Processed"]] + [
        [float(xi), float(a), float(b)] for xi, a, b in zip(x, y_raw, y_bsub)
    ]

    # 3) Rietveld XRD raw vs unlabeled Difference curve (Y_obs - Y_calc oscillating <= 0) -> MUST NOT trigger
    y_xrd = 500.0 + _gaussian(x, 1000.0, 15.0, 1500.0) + noise
    y_diff = -2000.0 + noise
    rows_riet = [["2theta (deg)", "Observed", "Sample_Y2"]] + [
        [float(xi), float(a), float(b)] for xi, a, b in zip(x, y_xrd, y_diff)
    ]

    # 4) XPS deconvolved peaks sharing a noisy Shirley background in same BE block -> MUST NOT trigger
    be = np.linspace(345.0, 333.0, 220)
    shirley = 20000.0 + 50.0 * (be - 333.0) + rng.normal(0.0, 12.0, len(be))
    pk1 = shirley + _gaussian(be, 336.0, 0.7, 800.0)
    pk2 = shirley + _gaussian(be, 341.2, 0.7, 500.0)
    rows_xps = [["Pd 3d | B.E.(eV)", "Pd 3d", "Pd 3d"]] + [
        [float(b), float(a), float(c)] for b, a, c in zip(be, pk1, pk2)
    ]

    book = _write_xlsx(
        tmp_path / "fp_regress_noise.xlsx",
        {"fsTA": rows_ta, "BaselineSub": rows_bsub, "Rietveld": rows_riet, "XPS_Shirley": rows_xps},
    )
    assert [h for h in sf.scan_paper([book]) if h["rule"] == "spec_noise_floor_clone"] == []


def test_regression_xps_avantage_zeros_and_header_permutation_excluded(tmp_path: Path):
    be = np.linspace(296.0, 280.0, 161)
    bg = 2000.0 + 40.0 * (be - 280.0)
    p1 = bg + _gaussian(be, 284.8, 0.6, 5000.0)
    p2 = bg + _gaussian(be, 286.5, 0.7, 2500.0)
    env = p1 + p2 - bg
    raw = env + np.random.default_rng(9).normal(0.0, 20.0, len(be))

    # 1) Thermo Avantage outside-window zeros (first/last 20 rows are 0.0 in BG & peaks)
    bg_av, p1_av, p2_av = bg.copy(), p1.copy(), p2.copy()
    bg_av[:20] = bg_av[-20:] = 0.0
    p1_av[:20] = p1_av[-20:] = 0.0
    p2_av[:20] = p2_av[-20:] = 0.0
    rows_av = [["Binding Energy (eV)", "Raw", "Envelope", "Background", "C 1s A", "C 1s B"]] + [
        [float(x), float(r), float(e), float(b), float(c1), float(c2)]
        for x, r, e, b, c1, c2 in zip(be, raw, env, bg_av, p1_av, p2_av)
    ]

    # 2) Permuted Excel headers where Peak Sum column is actually stored in Peak 2 column
    rows_perm = [["B.E.(eV)", "Raw Intensity", "Peak Sum", "Background", "Peak 1", "Peak 2"]] + [
        [float(x), float(r), float(c1), float(c2), float(b), float(e)]
        for x, r, c1, c2, b, e in zip(be, raw, p1, p2, bg, env)
    ]

    # 3) Generic battery XML mentioning "side reaction" MUST NOT suppress impossible CE > 102%
    cycles = np.arange(1, 31, dtype=float)
    ce_bad = np.array([99.0] * 5 + [103.5] * 25)
    rows_batt = [["Cycle", "Discharge Capacity (mAh/g)", "Coulombic efficiency (%)"]] + [
        [float(c), 150.0, float(v)] for c, v in zip(cycles, ce_bad)
    ]
    xml = tmp_path / "generic_battery.xml"
    xml.write_text("<article><body><p>Our electrolyte suppresses parasitic side reactions.</p></body></article>")

    book = _write_xlsx(
        tmp_path / "fp_regress_xps_batt.xlsx",
        {"Avantage": rows_av, "Permuted": rows_perm, "Battery": rows_batt},
    )
    hits = sf.scan_paper([book], xml=[xml])
    assert not [h for h in hits if h["rule"] == "spec_xps_envelope_or_doublet_violation"]
    assert any(h["rule"] == "spec_electrochem_faraday_or_ce_violation" for h in hits)

