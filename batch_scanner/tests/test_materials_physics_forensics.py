"""Unit tests for Materials, Spectroscopy & Electrochemistry Physics Forensics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from openpyxl import Workbook

from batch_scanner.detectors import materials_physics_forensics as mpf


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


def _write_xml(path: Path, body: str) -> Path:
    path.write_text(f"<article><body>{body}</body></article>", encoding="utf-8")
    return path


def _gaussian(x: np.ndarray, mu: float, fwhm: float, amp: float) -> np.ndarray:
    sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _draw_bezier_chain(page, anchors: list[tuple[float, float]], color=(0.8, 0.1, 0.1), width=1.0):
    """Draw a smooth cubic Bezier chain through anchor points (PDF coords)."""
    shape = page.new_shape()
    for i in range(len(anchors) - 1):
        p0 = pymupdf.Point(*anchors[i])
        p3 = pymupdf.Point(*anchors[i + 1])
        dx = p3.x - p0.x
        p1 = pymupdf.Point(p0.x + 0.33 * dx, p0.y)
        p2 = pymupdf.Point(p0.x + 0.67 * dx, p3.y)
        shape.draw_bezier(p0, p1, p2, p3)
    shape.finish(color=color, width=width, closePath=False)
    shape.commit()


# ---------------------------------------------------------------------------
# Exports & schema contract
# ---------------------------------------------------------------------------


def test_exports_and_nist_table_contract():
    assert mpf.MODULE == "materials_physics_v16"
    assert mpf.RULES == mpf.V16_RULES == mpf.MATERIALS_PHYSICS_RULES == {
        "spec_bezier_handdrawn_spectrum",
        "xps_spin_orbit_splitting_and_xrd_bragg_physics",
        "electrochem_faradaic_thermodynamic_and_bet_physics",
    }
    assert len(mpf.NIST_XPS_SPIN_ORBIT) == 28
    assert mpf.scan_paper([]) == []


# ---------------------------------------------------------------------------
# Rule 1: spec_bezier_handdrawn_spectrum
# ---------------------------------------------------------------------------


def test_bezier_sibling_operator_fracture_flagged(tmp_path: Path):
    rng = np.random.default_rng(123)
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=500)
    page.insert_text((220, 420), "2theta (deg)", fontsize=10)
    page.insert_text((35, 260), "XRD Intensity (a.u.)", fontsize=10)
    page.insert_text((440, 355), "Pristine", fontsize=9)
    page.insert_text((440, 215), "Annealed 500 C", fontsize=9)

    # Trace A: real discrete instrument polyline (N_l = 220, uniform dx, shot noise)
    xs = np.linspace(80.0, 460.0, 221)
    ys_a = 370.0 - (_gaussian(xs, 190.0, 14.0, 85.0) + _gaussian(xs, 330.0, 18.0, 60.0) + rng.normal(0.0, 1.8, len(xs)))
    sh_a = page.new_shape()
    sh_a.draw_polyline([pymupdf.Point(float(x), float(y)) for x, y in zip(xs, ys_a)])
    sh_a.finish(color=(0.1, 0.2, 0.7), width=0.8, closePath=False)
    sh_a.commit()

    # Trace B: sparse hand-drawn Bezier spline in SAME panel (N_c = 10, irregular spacing CV > 0.35)
    anchors_b = [
        (80.0, 230.0),
        (165.0, 229.0),
        (182.0, 224.0),
        (190.0, 145.0),
        (198.0, 224.0),
        (215.0, 229.0),
        (320.0, 228.0),
        (332.0, 170.0),
        (345.0, 228.0),
        (415.0, 229.0),
        (460.0, 230.0),
    ]
    _draw_bezier_chain(page, anchors_b, color=(0.8, 0.1, 0.1), width=0.9)

    pdf = tmp_path / "xrd_bezier_sibling.pdf"
    doc.save(pdf)
    doc.close()

    hits = mpf.scan_paper([pdf])
    bz = [h for h in hits if h["rule"] == "spec_bezier_handdrawn_spectrum"]
    assert len(bz) == 1
    ev = bz[0]["evidence"]
    assert ev["subtype"] == "sibling_bezier_operator_fracture"
    assert ev["fisher_exact_p"] < 1e-10
    assert ev["polyline_trace"]["n_l"] >= 150
    assert ev["bezier_trace"]["n_c"] == 10
    assert ev["bezier_trace"]["cv_dx"] > 0.35
    json.dumps(hits, allow_nan=False)


def test_bezier_mid_curve_patch_flagged(tmp_path: Path):
    rng = np.random.default_rng(77)
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=500)
    page.insert_text((220, 420), "Raman shift (cm-1)", fontsize=10)
    page.insert_text((35, 260), "Raman Intensity (a.u.)", fontsize=10)

    # Dense noisy polyline for x in [80..220] and [310..460], with a 4-op sparse Bezier patch across [220..310] (~24% width)
    xs_left = np.linspace(80.0, 220.0, 75)
    ys_left = 340.0 - (_gaussian(xs_left, 150.0, 14.0, 90.0) + rng.normal(0.0, 2.0, len(xs_left)))
    xs_right = np.linspace(310.0, 460.0, 80)
    ys_right = 340.0 - (_gaussian(xs_right, 390.0, 16.0, 75.0) + rng.normal(0.0, 2.0, len(xs_right)))

    patch_anchors = [
        (float(xs_left[-1]), float(ys_left[-1])),
        (245.0, 336.0),
        (265.0, 225.0),
        (285.0, 336.0),
        (float(xs_right[0]), float(ys_right[0])),
    ]

    shape = page.new_shape()
    shape.draw_polyline([pymupdf.Point(float(x), float(y)) for x, y in zip(xs_left, ys_left)])
    for i in range(len(patch_anchors) - 1):
        p0 = pymupdf.Point(*patch_anchors[i])
        p3 = pymupdf.Point(*patch_anchors[i + 1])
        dx = p3.x - p0.x
        shape.draw_bezier(p0, pymupdf.Point(p0.x + 0.33 * dx, p0.y), pymupdf.Point(p0.x + 0.67 * dx, p3.y), p3)
    shape.draw_polyline([pymupdf.Point(float(x), float(y)) for x, y in zip(xs_right, ys_right)])
    shape.finish(color=(0.1, 0.1, 0.1), width=0.9, closePath=False)
    shape.commit()

    pdf = tmp_path / "raman_mid_patch.pdf"
    doc.save(pdf)
    doc.close()

    hits = [h for h in mpf.scan_paper([pdf]) if h["rule"] == "spec_bezier_handdrawn_spectrum"]
    assert len(hits) == 1
    assert hits[0]["evidence"]["subtype"] == "mid_curve_bezier_patch"
    assert hits[0]["evidence"]["patch_c_ops"] == 4
    assert hits[0]["evidence"]["patch_x_span_fraction"] >= 0.08


def test_bezier_fp_guards_global_export_and_excluded_labels_and_fit_overlay(tmp_path: Path):
    # 1) Global export guard: ALL traces on page are uniformly spaced Bezier simplification (CV < 0.20)
    doc1 = pymupdf.open()
    p1 = doc1.new_page(width=600, height=500)
    p1.insert_text((220, 420), "2theta (deg)", fontsize=10)
    p1.insert_text((35, 260), "XRD Intensity (a.u.)", fontsize=10)
    for y_off in (360.0, 230.0):
        xs_u = np.linspace(80.0, 460.0, 25)
        ys_u = y_off - _gaussian(xs_u, 240.0, 20.0, 70.0)
        _draw_bezier_chain(p1, list(zip(xs_u.tolist(), ys_u.tolist())), color=(0.1, 0.2, 0.7))
    pdf1 = tmp_path / "uniform_bezier_export.pdf"
    doc1.save(pdf1)
    doc1.close()
    assert mpf.scan_paper([pdf1]) == []

    # 2) Excluded panel labels (Shirley fit / DFT simulated / schematic / DOS)
    rng = np.random.default_rng(5)
    for tag, label in [("fit", "XPS Fitted Envelope Shirley baseline"), ("dft", "DFT simulated Raman"), ("dos", "Electronic DOS band structure")]:
        doc2 = pymupdf.open()
        p2 = doc2.new_page(width=600, height=500)
        p2.insert_text((220, 420), "Binding Energy (eV)", fontsize=10)
        p2.insert_text((100, 120), label, fontsize=10)
        xs = np.linspace(80.0, 460.0, 200)
        ys = 360.0 - (_gaussian(xs, 220.0, 18.0, 80.0) + rng.normal(0.0, 2.0, len(xs)))
        sh = p2.new_shape()
        sh.draw_polyline([pymupdf.Point(float(x), float(y)) for x, y in zip(xs, ys)])
        sh.finish(color=(0.1, 0.1, 0.1), width=0.8, closePath=False)
        sh.commit()
        _draw_bezier_chain(
            p2,
            [(80.0, 230.0), (190.0, 228.0), (210.0, 220.0), (220.0, 150.0), (230.0, 220.0), (255.0, 228.0), (460.0, 230.0)],
            color=(0.8, 0.1, 0.1),
        )
        pdf2 = tmp_path / f"excluded_{tag}.pdf"
        doc2.save(pdf2)
        doc2.close()
        assert mpf.scan_paper([pdf2]) == []

    # 3) Unlabeled smooth Bezier curve drawn directly ON TOP of Trace A (matching exact x and y)
    doc3 = pymupdf.open()
    p3 = doc3.new_page(width=600, height=500)
    p3.insert_text((220, 420), "Wavenumber (cm-1)", fontsize=10)
    p3.insert_text((35, 260), "FTIR Absorbance", fontsize=10)
    xs = np.linspace(80.0, 460.0, 210)
    smooth_y = 350.0 - _gaussian(xs, 260.0, 45.0, 110.0)
    noisy_y = smooth_y + rng.normal(0.0, 1.5, len(xs))
    sh3 = p3.new_shape()
    sh3.draw_polyline([pymupdf.Point(float(x), float(y)) for x, y in zip(xs, noisy_y)])
    sh3.finish(color=(0.2, 0.2, 0.2), width=0.8, closePath=False)
    sh3.commit()
    # Irregularly spaced Bezier anchors lying directly along smooth_y
    idx_sub = [0, 35, 65, 82, 95, 105, 115, 128, 145, 175, 209]
    _draw_bezier_chain(p3, [(float(xs[i]), float(smooth_y[i])) for i in idx_sub], color=(0.9, 0.1, 0.1))
    pdf3 = tmp_path / "unlabeled_overlay.pdf"
    doc3.save(pdf3)
    doc3.close()
    assert mpf.scan_paper([pdf3]) == []


# ---------------------------------------------------------------------------
# Rule 2A: XPS spin-orbit splitting, ordering inversion & Coster-Kronig FWHM
# ---------------------------------------------------------------------------


def test_xps_ordering_inversion_splitting_and_coster_kronig_flagged(tmp_path: Path):
    # 1) Fitted spectrum workbook:
    #    Sheet 1: Mo 3d with ordering inversion (3d5/2 at 233.0 > 3d3/2 at 229.8)
    be_mo = np.linspace(240.0, 224.0, 161)
    bg_mo = np.full_like(be_mo, 300.0)
    mo_52_inv = _gaussian(be_mo, 233.0, 1.1, 900.0)
    mo_32_inv = _gaussian(be_mo, 229.8, 1.1, 600.0)
    rows_mo_inv = [["Binding Energy (eV)", "Background", "Mo4+ 3d5/2", "Mo4+ 3d3/2"]] + [
        [float(x), float(b), float(a), float(c)] for x, b, a, c in zip(be_mo, bg_mo, mo_52_inv, mo_32_inv)
    ]

    #    Sheet 2: Au 4f with Delta-E_SO contradiction (Delta=6.1 eV vs NIST 3.67 +/- 0.35)
    be_au = np.linspace(98.0, 78.0, 201)
    au_72 = _gaussian(be_au, 84.0, 1.0, 1200.0)
    au_52_bad = _gaussian(be_au, 90.1, 1.0, 900.0)
    rows_au_split = [["Binding Energy (eV)", "Au 4f7/2", "Au 4f5/2"]] + [
        [float(x), float(a), float(b)] for x, a, b in zip(be_au, au_72, au_52_bad)
    ]

    #    Sheet 3: Pt 4f with Coster-Kronig FWHM inversion (FWHM_5/2 = 0.70 < 0.72 * FWHM_7/2 = 1.60)
    be_pt = np.linspace(82.0, 66.0, 161)
    pt_72 = _gaussian(be_pt, 71.2, 1.60, 1000.0)
    pt_52_narrow = _gaussian(be_pt, 74.53, 0.70, 750.0)
    rows_pt_ck = [["Binding Energy (eV)", "Pt0 4f7/2", "Pt0 4f5/2"]] + [
        [float(x), float(a), float(b)] for x, a, b in zip(be_pt, pt_72, pt_52_narrow)
    ]

    book = _write_xlsx(
        tmp_path / "xps_violations.xlsx",
        {"Mo3d_Inv": rows_mo_inv, "Au4f_Split": rows_au_split, "Pt4f_CK": rows_pt_ck},
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "xps_spin_orbit_splitting_and_xrd_bragg_physics"]
    subtypes = {h["evidence"]["subtype"] for h in hits}
    assert subtypes == {
        "xps_spin_orbit_ordering_inversion",
        "xps_spin_orbit_splitting_contradiction",
        "xps_coster_kronig_fwhm_inversion",
    }
    json.dumps(hits, allow_nan=False)


def test_xps_jats_table_and_fp_guardrails(tmp_path: Path):
    # JATS XML summary table with:
    # - Genuine S 2p splitting contradiction (162.0 vs 164.8 -> 2.8 eV vs NIST 1.18 +/- 0.25)
    # - Valid Fe 2p with narrow 2p1/2 FWHM (3d TM 2p MUST be excluded from Coster-Kronig FWHM!)
    # - Ru 3d overlapping C 1s (MUST be excluded!)
    # - Mo 3d with S 2s overlap mentioned in separate table (MUST be excluded!)
    # - Valid Sn 3d doublet (486.5 and 494.9, Delta = 8.40 vs 8.41, FWHM 1.2 and 1.25 -> clean!)
    xml = _write_xml(
        tmp_path / "xps_tables.xml",
        """
        <table-wrap>
          <label>Table 1</label>
          <caption><p>XPS peak fitting parameters</p></caption>
          <table>
            <thead><tr><th>Species</th><th>Binding Energy (eV)</th><th>FWHM (eV)</th></tr></thead>
            <tbody>
              <tr><td>S 2p3/2</td><td>162.0</td><td>1.1</td></tr>
              <tr><td>S 2p1/2</td><td>164.8</td><td>1.1</td></tr>
              <tr><td>Fe3+ 2p3/2</td><td>711.2</td><td>3.2</td></tr>
              <tr><td>Fe3+ 2p1/2</td><td>724.4</td><td>1.8</td></tr>
              <tr><td>Sn4+ 3d5/2</td><td>486.5</td><td>1.20</td></tr>
              <tr><td>Sn4+ 3d3/2</td><td>494.9</td><td>1.25</td></tr>
              <tr><td>Mo4+ 3d5/2</td><td>229.2</td><td>1.10</td></tr>
              <tr><td>Mo6+ 3d3/2</td><td>235.8</td><td>1.15</td></tr>
            </tbody>
          </table>
        </table-wrap>
        <table-wrap>
          <label>Table 2</label>
          <caption><p>XPS Mo 3d and S 2s overlapping region</p></caption>
          <table>
            <thead><tr><th>Peak</th><th>Binding Energy (eV)</th><th>FWHM (eV)</th></tr></thead>
            <tbody>
              <tr><td>Mo 3d5/2</td><td>229.0</td><td>2.0</td></tr>
              <tr><td>Mo 3d3/2</td><td>234.5</td><td>0.9</td></tr>
              <tr><td>S 2s</td><td>226.4</td><td>1.8</td></tr>
            </tbody>
          </table>
        </table-wrap>
        """,
    )
    hits = [h for h in mpf.scan_paper([], xml=xml) if h["rule"] == "xps_spin_orbit_splitting_and_xrd_bragg_physics"]
    assert len(hits) == 1
    assert hits[0]["evidence"]["element"] == "S"
    assert hits[0]["evidence"]["subtype"] == "xps_spin_orbit_splitting_contradiction"


# ---------------------------------------------------------------------------
# Rule 2B: XRD Bragg closure, cubic scaling & systematic extinctions
# ---------------------------------------------------------------------------


def test_xrd_bragg_cubic_and_extinction_violations_flagged(tmp_path: Path):
    # 1) Bragg closure violation across ALL 6 anodes (fabricated d-spacing vs 2theta)
    rows_bragg = [
        ["Table S1 XRD peak list (Cu Ka)"],
        ["2theta (deg)", "d-spacing (Å)", "Intensity"],
        [20.0, 4.436, 100],   # exact Cu Ka
        [30.0, 2.510, 80],    # true Cu Ka is 2.976 A (-15.7% error!)
        [45.0, 2.450, 60],    # true Cu Ka is 2.013 A (+21.7% error!)
        [60.0, 1.210, 40],    # true Cu Ka is 1.541 A (-21.5% error!)
    ]

    # 2) Cubic sin^2(theta) ratio violation for explicitly FCC single-phase Au
    # True FCC Au (a=4.078 A, Cu Ka): (111) 38.18, (200) 44.39, (220) 64.58, (311) 77.55
    # Corrupt (200) and (220) strongly!
    rows_cubic = [
        ["Table S2 Cubic FCC Au (Fm-3m) XRD reflections"],
        ["(hkl)", "2theta (deg)"],
        ["(111)", 38.18],
        ["(200)", 48.90],  # way off cubic ratio!
        ["(220)", 57.20],  # way off cubic ratio!
        ["(311)", 77.55],
    ]

    # 3) Systematic extinction violations: FCC with (100) and (110), BCC with (111), Diamond with (200)
    rows_fcc_ext = [
        ["FCC (Fm-3m) Ni nanoparticles XRD"],
        ["Plane (hkl)", "2theta (deg)"],
        ["(100)", 25.2],   # forbidden!
        ["(110)", 35.9],   # forbidden!
        ["(111)", 44.5],
        ["(200)", 51.8],
    ]
    rows_bcc_ext = [
        ["BCC (Im-3m) Fe XRD"],
        ["(hkl)", "2theta (deg)"],
        ["(110)", 44.7],
        ["(111)", 55.0],   # forbidden (h+k+l = 3 odd)!
        ["(200)", 65.0],
    ]
    rows_dia_ext = [
        ["Diamond cubic (Fd-3m) Si XRD"],
        ["(hkl)", "2theta (deg)"],
        ["(111)", 28.44],
        ["(200)", 32.96],  # forbidden!
        ["(220)", 47.30],
    ]

    book = _write_xlsx(
        tmp_path / "xrd_violations.xlsx",
        {
            "Bragg_Bad": rows_bragg,
            "Cubic_Bad": rows_cubic,
            "FCC_Ext": rows_fcc_ext,
            "BCC_Ext": rows_bcc_ext,
            "Dia_Ext": rows_dia_ext,
        },
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "xps_spin_orbit_splitting_and_xrd_bragg_physics"]
    subtypes = [h["evidence"]["subtype"] for h in hits]
    assert "xrd_bragg_closure_violation" in subtypes
    assert "xrd_cubic_sin2theta_ratio_violation" in subtypes
    assert subtypes.count("xrd_systematic_extinction_violation") == 3
    json.dumps(hits, allow_nan=False)


def test_xrd_fp_guards_co_mo_anodes_theta_synchrotron_superlattice_spinel(tmp_path: Path):
    # 1) Valid Co Ka table (lambda = 1.78897 A) and valid theta (not 2theta) Cu Ka table
    lam_co = 1.78897
    twotheta_co = [25.0, 38.0, 52.0, 68.0]
    rows_co = [["XRD Co K-alpha"], ["2theta (deg)", "d-spacing (Å)"]] + [
        [t, lam_co / (2.0 * math.sin(math.radians(t / 2.0)))] for t in twotheta_co
    ]
    lam_cu = 1.5406
    theta_vals = [12.5, 19.0, 26.0, 34.0]
    rows_theta = [["XRD Bragg angle"], ["theta (deg)", "d (nm)"]] + [
        [t, (lam_cu / (2.0 * math.sin(math.radians(t)))) / 10.0] for t in theta_vals
    ]

    # 2) Synchrotron wavelength (0.4128 A) with d-spacing -> MUST skip multi-anode Bragg check!
    lam_syn = 0.4128
    tt_syn = [8.0, 12.0, 16.0, 20.0]
    rows_syn = [["Synchrotron XRD (APS beamline 11-BM)"], ["2theta (deg)", "d (Å)"]] + [
        [t, lam_syn / (2.0 * math.sin(math.radians(t / 2.0)))] for t in tt_syn
    ]

    # 3) Valid cubic FCC Au table -> MUST NOT flag
    a = 4.078
    fcc_hkls = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1)]
    rows_fcc_ok = [["Cubic FCC (Fm-3m) Au"], ["(hkl)", "2theta (deg)"]] + [
        [f"({h}{k}{l})", 2.0 * math.degrees(math.asin(lam_cu * math.sqrt(h * h + k * k + l * l) / (2.0 * a)))]
        for h, k, l in fcc_hkls
    ]

    # 4) Ordered L12 superlattice FCC alloy showing (100) and (110) -> MUST NOT flag!
    rows_superlattice = [
        ["Ordered L12 superlattice FCC (Fm-3m) Cu3Au XRD"],
        ["(hkl)", "2theta (deg)"],
        ["(100)", 23.8],
        ["(110)", 33.9],
        ["(111)", 41.8],
    ]

    # 5) Spinel Fe3O4 (Fd-3m) showing ALLOWED (222) reflection -> MUST NOT flag!
    rows_spinel = [
        ["Spinel Fe3O4 (Fd-3m) XRD"],
        ["(hkl)", "2theta (deg)"],
        ["(111)", 18.3],
        ["(220)", 30.1],
        ["(311)", 35.4],
        ["(222)", 37.1],
        ["(400)", 43.1],
    ]

    book = _write_xlsx(
        tmp_path / "xrd_benign.xlsx",
        {
            "Co_Ka": rows_co,
            "Theta_nm": rows_theta,
            "Synchrotron": rows_syn,
            "FCC_Valid": rows_fcc_ok,
            "Superlattice": rows_superlattice,
            "Spinel_Fd3m": rows_spinel,
        },
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "xps_spin_orbit_splitting_and_xrd_bragg_physics"]
    assert hits == []


# ---------------------------------------------------------------------------
# Rule 3A: Electrocatalysis Charge Conservation (Faradaic Efficiency)
# ---------------------------------------------------------------------------


def test_electrocatalysis_fe_sum_and_single_product_flagged(tmp_path: Path):
    rows_sum = [
        ["CO2RR product Faradaic efficiency (%) on Cu catalyst"],
        ["Potential (V vs. RHE)", "FE_CO (%)", "FE_CH4 (%)", "FE_C2H4 (%)", "FE_H2 (%)"],
        [-0.8, 35.0, 22.0, 41.0, 18.0],  # sum = 116%
        [-0.9, 28.0, 25.0, 48.0, 15.0],  # sum = 116%
        [-1.0, 20.0, 30.0, 52.0, 14.0],  # sum = 116%
    ]
    rows_single = [
        ["NO3RR Ammonia Faradaic efficiency"],
        ["Potential (V vs. RHE)", "FE_NH3 (%)"],
        [-0.3, 94.5],
        [-0.4, 106.8],  # > 103%!
        [-0.5, 97.2],
    ]
    book = _write_xlsx(tmp_path / "ecat_bad.xlsx", {"CO2RR_Sum": rows_sum, "NO3RR_Single": rows_single})
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "electrochem_faradaic_thermodynamic_and_bet_physics"]
    subtypes = {h["evidence"]["subtype"] for h in hits}
    assert subtypes == {"electrocatalysis_fe_sum_gt_108", "electrocatalysis_single_product_fe_gt_103"}
    json.dumps(hits, allow_nan=False)


def test_electrocatalysis_fp_guards_paired_and_aggregates_and_sd(tmp_path: Path):
    # 1) Paired electrolysis (anode + cathode up to 200%) -> MUST NOT flag
    rows_paired = [
        ["Paired electrolysis (both anode and cathode) Faradaic efficiency up to 200%"],
        ["Potential (V vs. RHE)", "FE_CO (%)", "FE_HCOOH (%)", "FE_H2 (%)"],
        [-0.8, 85.0, 88.0, 10.0],
        [-0.9, 82.0, 91.0, 12.0],
    ]
    # 2) Valid CO2RR with FE_C2+ aggregate + SD columns -> MUST NOT double-count!
    rows_agg = [
        ["CO2RR Faradaic efficiency (%)"],
        ["Potential (V vs. RHE)", "FE_CO (%)", "FE_CO SD", "FE_C2H4 (%)", "FE_C2H5OH (%)", "FE_C2+ (%)", "FE_Total (%)"],
        [-0.8, 15.0, 2.0, 45.0, 20.0, 65.0, 95.0],
        [-0.9, 10.0, 1.5, 50.0, 22.0, 72.0, 96.0],
        [-1.0, 8.0, 1.2, 52.0, 20.0, 72.0, 94.0],
    ]
    # 3) Stacked cumulative export (c1 < c2 < c3 == 100%) -> MUST NOT sum cumulatively!
    rows_cum = [
        ["CO2RR Faradaic efficiency (%)"],
        ["Potential (V vs. RHE)", "FE_H2 (%)", "FE_CO (%)", "FE_C2H4 (%)"],
        [-0.8, 20.0, 60.0, 100.0],
        [-0.9, 15.0, 55.0, 99.8],
        [-1.0, 12.0, 48.0, 100.0],
    ]
    # 4) Minor-product percentage columns (0.3%..1.2% under merged FE (%) banner) MUST NOT be multiplied by 100x!
    rows_minor_pct = [
        ["Current Density (mA/cm2)", "FE (%)", None, None, None],
        ["jTotal", "CO", "CH4", "CH3COOH", "H2"],
        [100.0, 28.2, 0.61, 0.33, 36.7],
        [200.0, 18.1, 0.46, 0.39, 31.7],
        [300.0, 12.0, 0.76, 1.15, 30.8],
        [400.0, 12.4, 0.36, 1.06, 45.8],
    ]
    book = _write_xlsx(
        tmp_path / "ecat_benign.xlsx",
        {"Paired": rows_paired, "Agg_SD": rows_agg, "Cumulative": rows_cum, "MinorPct": rows_minor_pct},
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "electrochem_faradaic_thermodynamic_and_bet_physics"]
    assert hits == []


# ---------------------------------------------------------------------------
# Rule 3B: Battery Second-Law (EE vs CE) & Faraday Capacity Ceiling
# ---------------------------------------------------------------------------


def test_battery_second_law_and_faraday_ceiling_flagged(tmp_path: Path):
    cycles = np.arange(1, 21, dtype=float)
    # 1) Energy Efficiency > CE + 2.5 pp across >= 3 cycles
    ce = np.full_like(cycles, 90.0)
    ee_impossible = np.full_like(cycles, 95.5)  # EE > CE by +5.5 pp!
    rows_ee_ce = [["Cycle Number", "Coulombic Efficiency (%)", "Energy Efficiency (%)"]] + [
        [float(c), float(cv), float(ev)] for c, cv, ev in zip(cycles, ce, ee_impossible)
    ]

    # 2) Sustained Energy Efficiency > 101.5%
    ee_gt100 = np.full_like(cycles, 103.4)
    rows_ee_abs = [["Cycle Number", "Round-trip Energy Efficiency (%)"]] + [
        [float(c), float(ev)] for c, ev in zip(cycles, ee_gt100)
    ]

    # 3) Pure LiFePO4 post-formation capacity > 1.15 * 170 = 195.5 mAh/g
    q_lfp_bad = np.full_like(cycles, 228.0)
    rows_lfp = [["Pure LiFePO4 Cathode Cycling"], ["Cycle Number", "LiFePO4 Discharge Capacity (mAh/g)"]] + [
        [float(c), float(q)] for c, q in zip(cycles, q_lfp_bad)
    ]

    # 4) Pure Li4Ti5O12 in JATS XML summary table > 1.15 * 175 = 201.25 mAh/g
    xml = _write_xml(
        tmp_path / "battery_table.xml",
        """
        <table-wrap>
          <label>Table 3</label>
          <caption><p>Battery cycling performance at 1 C</p></caption>
          <table>
            <thead><tr><th>Cathode/Anode</th><th>Reversible Specific Capacity (mAh/g)</th></tr></thead>
            <tbody>
              <tr><td>Li4Ti5O12</td><td>245.0</td></tr>
              <tr><td>LiCoO2</td><td>210.0</td></tr>
            </tbody>
          </table>
        </table-wrap>
        """,
    )

    book = _write_xlsx(
        tmp_path / "battery_bad.xlsx",
        {"EE_gt_CE": rows_ee_ce, "EE_gt_101": rows_ee_abs, "LFP_Bad": rows_lfp},
    )
    hits = [h for h in mpf.scan_paper([book], xml=xml) if h["rule"] == "electrochem_faradaic_thermodynamic_and_bet_physics"]
    subtypes = {h["evidence"]["subtype"] for h in hits}
    assert subtypes == {
        "battery_ee_exceeds_ce_second_law",
        "battery_sustained_ee_gt_101_5",
        "battery_faraday_capacity_ceiling_violation",
        "battery_table_faraday_capacity_ceiling_violation",
    }
    json.dumps(hits, allow_nan=False)


def test_battery_fp_guards_composites_sei_photo_and_units(tmp_path: Path):
    cycles = np.arange(1, 21, dtype=float)
    # 1) Valid EE < CE
    rows_ok = [["Cycle Number", "Coulombic Efficiency (%)", "Energy Efficiency (%)"]] + [
        [float(c), 99.5, 91.2] for c in cycles
    ]
    # 2) Photo-assisted battery with EE > 100% -> MUST NOT flag
    rows_photo = [["Photo-assisted solar battery"], ["Cycle Number", "Energy Efficiency (%)"]] + [
        [float(c), 112.0] for c in cycles
    ]
    # 3) LiFePO4 1st-cycle SEI spike only (cycle 1 = 230, cycles 3..20 = 158) -> MUST NOT flag
    q_sei = np.full_like(cycles, 158.0)
    q_sei[0] = 230.0
    q_sei[1] = 205.0
    rows_sei = [["LiFePO4"], ["Cycle Number", "LiFePO4 Discharge Capacity (mAh/g)"]] + [
        [float(c), float(q)] for c, q in zip(cycles, q_sei)
    ]
    # 4) LTO/Si composite & LiFePO4 energy density (Wh/kg) -> MUST NOT flag
    rows_comp = [["LTO/Si composite anode"], ["Cycle Number", "LTO/Si Discharge Capacity (mAh/g)"]] + [
        [float(c), 650.0] for c in cycles
    ]
    rows_wh = [["LiFePO4"], ["Cycle Number", "LiFePO4 Energy Density (Wh/kg)"]] + [
        [float(c), 520.0] for c in cycles
    ]

    book = _write_xlsx(
        tmp_path / "battery_benign.xlsx",
        {"Valid_EE": rows_ok, "Photo": rows_photo, "SEI_1st": rows_sei, "LTO_Si": rows_comp, "Wh_kg": rows_wh},
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "electrochem_faradaic_thermodynamic_and_bet_physics"]
    assert hits == []


# ---------------------------------------------------------------------------
# Rule 3C: BET Kelvin Hysteresis Inversion & Porosity Table Conservation
# ---------------------------------------------------------------------------


def test_bet_kelvin_inversion_and_porosity_table_flagged(tmp_path: Path):
    # 1) Single-loop N2 isotherm with INVERTED hysteresis (V_des < V_ads by ~45 cm3/g across P/P0 0.45..0.90)
    p_ads = np.linspace(0.02, 0.99, 40)
    v_ads = 60.0 + 180.0 * (p_ads ** 1.4) + 70.0 / (1.0 + np.exp(-(p_ads - 0.65) / 0.06))
    p_des = p_ads[::-1]
    # Unphysical inversion: desorption lies 55 cm3/g BELOW adsorption in [0.42, 0.95]
    bump = 55.0 * np.exp(-0.5 * ((p_des - 0.68) / 0.16) ** 2)
    v_des = (60.0 + 180.0 * (p_des ** 1.4) + 70.0 / (1.0 + np.exp(-(p_des - 0.65) / 0.06))) - bump

    rows_loop = [["N2 Physisorption Isotherm (77 K)"], ["Relative Pressure (P/P0)", "Quantity Adsorbed (cm3/g STP)"]] + [
        [float(p), float(v)] for p, v in zip(np.concatenate([p_ads, p_des]), np.concatenate([v_ads, v_des]))
    ]

    # 2) Separate ads / des columns with Kelvin inversion
    rows_sep = [
        ["BET N2 Isotherm"],
        ["P/P0 Ads", "Adsorption (cm3/g)", "P/P0 Des", "Desorption (cm3/g)"],
    ] + [
        [float(pa), float(va), float(pd), float(vd)] for pa, va, pd, vd in zip(p_ads, v_ads, p_des, v_des)
    ]

    # 3) Porosity summary table violating V_micro > V_total, S_micro > S_BET, and Gurvich 4V/S off > 3x
    rows_por = [
        ["Table 2 BET Porosity Parameters"],
        ["Sample", "S_BET (m2/g)", "S_micro (m2/g)", "V_total (cm3/g)", "V_micro (cm3/g)", "Average pore diameter (nm)"],
        ["Carbon-A", 800.0, 950.0, 0.40, 0.52, 12.5],  # S_micro > S_BET, V_micro > V_total, 4V/S = 2.0 nm vs 12.5 nm (6.25x!)
        ["Carbon-B", 600.0, 420.0, 0.30, 0.20, 2.0],   # valid row
    ]

    book = _write_xlsx(
        tmp_path / "bet_bad.xlsx",
        {"Loop_Inv": rows_loop, "Sep_Inv": rows_sep, "Porosity_Bad": rows_por},
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "electrochem_faradaic_thermodynamic_and_bet_physics"]
    subtypes = [h["evidence"]["subtype"] for h in hits]
    assert subtypes.count("bet_kelvin_hysteresis_inversion") == 2
    assert "bet_v_micro_exceeds_v_total" in subtypes
    assert "bet_s_micro_exceeds_s_bet" in subtypes
    assert "bet_gurvich_pore_diameter_contradiction" in subtypes
    json.dumps(hits, allow_nan=False)


def test_bet_fp_guards_normal_hysteresis_low_vmax_swelling_bjh(tmp_path: Path):
    p_ads = np.linspace(0.02, 0.99, 40)
    base = 60.0 + 180.0 * (p_ads ** 1.4) + 70.0 / (1.0 + np.exp(-(p_ads - 0.65) / 0.06))
    p_des = p_ads[::-1]
    # 1) Normal Type-IV hysteresis: V_des ABOVE V_ads!
    hyst = 45.0 * np.exp(-0.5 * ((p_des - 0.65) / 0.14) ** 2)
    v_des_ok = (60.0 + 180.0 * (p_des ** 1.4) + 70.0 / (1.0 + np.exp(-(p_des - 0.65) / 0.06))) + hyst
    rows_ok = [["N2 Isotherm"], ["P/P0", "Volume Adsorbed (cm3/g)"]] + [
        [float(p), float(v)] for p, v in zip(np.concatenate([p_ads, p_des]), np.concatenate([base, v_des_ok]))
    ]

    # 2) Low-uptake sample (V_max = 8 cm3/g < 15 cm3/g guard) -> MUST NOT flag even with negative drift
    v_ads_lo = 1.0 + 7.0 * p_ads
    v_des_lo = (1.0 + 7.0 * p_des) - 1.2 * np.exp(-0.5 * ((p_des - 0.65) / 0.15) ** 2)
    rows_lo = [["N2 Isotherm"], ["P/P0", "Volume Adsorbed (cm3/g)"]] + [
        [float(p), float(v)] for p, v in zip(np.concatenate([p_ads, p_des]), np.concatenate([v_ads_lo, v_des_lo]))
    ]

    # 3) Flexible MOF gate-opening / swelling -> MUST NOT flag
    v_des_inv = (60.0 + 180.0 * (p_des ** 1.4) + 70.0 / (1.0 + np.exp(-(p_des - 0.65) / 0.06))) - hyst
    rows_mof = [["Flexible MOF gate-opening N2 isotherm"], ["P/P0", "Quantity Adsorbed (cm3/g)"]] + [
        [float(p), float(v)] for p, v in zip(np.concatenate([p_ads, p_des]), np.concatenate([base, v_des_inv]))
    ]

    # 4) Porosity table with valid Gurvich in Angstroms & BJH modal mesopore size (MUST NOT compare BJH to 4V/S!)
    rows_por_ok = [
        ["BET Porosity"],
        ["Sample", "S_BET (m2/g)", "S_micro (m2/g)", "V_total (cm3/g)", "V_micro (cm3/g)", "Average pore diameter (Å)", "BJH pore diameter (nm)"],
        ["Sample-1", 1000.0, 600.0, 0.50, 0.25, 20.0, 14.5],  # 4V/S = 2.0 nm = 20.0 Å exact! BJH = 14.5 nm ignored!
        ["Sample-2", 500.0, 200.0, 0.40, 0.12, 32.0, 18.0],   # 4V/S = 3.2 nm = 32.0 Å exact!
    ]

    book = _write_xlsx(
        tmp_path / "bet_benign.xlsx",
        {"Normal_Hyst": rows_ok, "Low_Vmax": rows_lo, "Flexible_MOF": rows_mof, "Por_Valid": rows_por_ok},
    )
    hits = [h for h in mpf.scan_paper([book]) if h["rule"] == "electrochem_faradaic_thermodynamic_and_bet_physics"]
    assert hits == []
