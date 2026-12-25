"""Comprehensive unit tests for batch_scanner.detectors.qpcr_pharma_forensics."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from batch_scanner.detectors import qpcr_pharma_forensics as mod


def _write_csv(path: Path, rows: list[list], delimiter: str = ",") -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=delimiter)
        w.writerows(rows)
    return path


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


def _write_jats_xml(path: Path, table_html: str, caption: str = "", title: str = "Test Article") -> Path:
    xml_text = f"""<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front>
    <article-meta>
      <title-group><article-title>{title}</article-title></title-group>
    </article-meta>
  </front>
  <body>
    <table-wrap id="T1">
      <label>Table 1</label>
      <caption><p>{caption}</p></caption>
      {table_html}
    </table-wrap>
  </body>
</article>
"""
    path.write_text(xml_text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Exports & Hit Schema Contract
# ---------------------------------------------------------------------------


def test_exports_and_empty_scan() -> None:
    assert mod.MODULE == "qpcr_pharma_v16"
    expected_rules = {
        "qpcr_ddct_algebra_and_jensen_violation",
        "pharma_hill_ic50_and_synergy_violation",
    }
    assert mod.QPCR_PHARMA_RULES == expected_rules
    assert mod.V16_RULES == expected_rules
    assert mod.RULES == expected_rules
    assert mod.scan_paper([]) == []


# ---------------------------------------------------------------------------
# Detector 1: qPCR True Positives
# ---------------------------------------------------------------------------


def test_qpcr_sign_inversion_flags(tmp_path: Path) -> None:
    """2^(+ddCt) sign inversion on Target Ct + GAPDH Ct + linear Fold Change."""
    # Control mean dCt = 5.0; treated has lower dCt (higher expression), but author wrote 2^(+ddCt)
    samples = [
        ("Ctrl_1", 25.0, 20.0),
        ("Ctrl_2", 25.2, 20.1),
        ("Ctrl_3", 24.8, 19.9),
        ("Drug_1", 23.0, 20.0),
        ("Drug_2", 22.8, 20.1),
        ("Drug_3", 22.5, 19.9),
        ("High_1", 21.0, 20.0),
        ("High_2", 20.8, 20.0),
    ]
    dcts = [t - r for _, t, r in samples]
    ctrl_dct = float(np.mean(dcts[:3]))
    rows = [["Sample", "Target Ct", "GAPDH Ct", "dCt", "ddCt", "Fold Change (2^-ddCt)"]]
    for (name, ct_t, ct_r), dct in zip(samples, dcts):
        ddct = dct - ctrl_dct
        fc_inverted = 2.0 ** (+ddct)  # SIGN INVERSION BUG!
        rows.append([name, ct_t, ct_r, round(dct, 4), round(ddct, 4), round(fc_inverted, 5)])

    fp = _write_xlsx(tmp_path / "qpcr_inverted.xlsx", {"qPCR_IL6": rows})
    hits = mod.scan_paper([fp])
    inv = [
        h for h in hits
        if h["rule"] == mod.QPCR_RULE and h["evidence"]["subtype"] == "ddct_sign_inversion"
    ]
    assert len(inv) == 1
    assert inv[0]["evidence"]["slope_beta_hat"] > 0.9
    assert inv[0]["evidence"]["r_squared"] > 0.99
    assert inv[0]["file"] == "qpcr_inverted.xlsx"
    assert inv[0]["asset"] == "qpcr_inverted.xlsx"
    assert isinstance(inv[0]["summary"], str) and inv[0]["summary"]
    json.dumps(hits, allow_nan=False)


def test_qpcr_livak_algebraic_breach_flags(tmp_path: Path) -> None:
    """50% of replicates break Livak & Pfaffl by >20% with F-test p < 1e-6."""
    rng = np.random.default_rng(123)
    rows = [["Sample", "Target Ct", "ACTB Ct", "dCt", "Fold Change"]]
    ctrl_dct = 4.0
    for i in range(12):
        ct_r = 19.5 + float(rng.normal(0, 0.2))
        dct = ctrl_dct - (0.0 if i < 4 else (1.5 if i < 8 else 3.0)) + float(rng.normal(0, 0.1))
        ct_t = ct_r + dct
        true_fc = 2.0 ** (-(dct - ctrl_dct))
        # Corrupt 6 of 12 rows (50% >= 25%, 6 >= 4) by factors 2.5x - 4x
        fc = true_fc * (3.2 if i % 2 == 0 else 1.0)
        rows.append([f"S{i+1}", round(ct_t, 3), round(ct_r, 3), round(dct, 3), round(fc, 4)])

    fp = _write_csv(tmp_path / "qpcr_breach.csv", rows)
    hits = mod.scan_paper([fp])
    breach = [
        h for h in hits
        if h["rule"] == mod.QPCR_RULE and h["evidence"]["subtype"] == "livak_pfaffl_algebraic_breach"
    ]
    assert len(breach) == 1
    assert breach[0]["evidence"]["n_violations"] >= 4
    assert breach[0]["evidence"]["violation_fraction"] >= 0.25
    assert breach[0]["evidence"]["p_value"] < 1e-6


def test_qpcr_dct_subtraction_breach_flags(tmp_path: Path) -> None:
    """Direct dCt != Ct_tar - Ct_ref (nor reversed) on >= 4 rows."""
    rows = [["Sample", "Target Ct", "18S Ct", "dCt"]]
    for i in range(10):
        ct_t = 24.0 + 0.3 * i
        ct_r = 16.0 + 0.1 * i
        dct = (ct_t - ct_r) + (3.5 if i >= 5 else 0.0)  # 5/10 rows corrupted by +3.5 cycles
        rows.append([f"S{i+1}", round(ct_t, 2), round(ct_r, 2), round(dct, 2)])
    fp = _write_csv(tmp_path / "dct_breach.tsv", rows, delimiter="\t")
    hits = mod.scan_paper([fp])
    sub = [
        h for h in hits
        if h["rule"] == mod.QPCR_RULE and h["evidence"]["subtype"] == "dct_subtraction_breach"
    ]
    assert len(sub) == 1
    assert sub[0]["evidence"]["n_violations"] >= 4
    assert sub[0]["evidence"]["p_value"] < 1e-6


def test_qpcr_jensen_control_violation_scale1_and_scale100_flags(tmp_path: Path) -> None:
    """Control fold-change replicates where mean, GM, and median all deviate >8% from 1 or 100."""
    # Scale 1 (long-format)
    rows_s1 = [
        ["qPCR Relative mRNA Expression (GAPDH)"],
        ["Group", "Relative Expression (2^-ddCt)"],
        ["Control", 1.18],
        ["Control", 1.29],
        ["Control", 1.42],
        ["Control", 1.24],
        ["Treated", 3.40],
        ["Treated", 3.85],
        ["Treated", 3.60],
        ["Treated", 3.72],
    ]
    # Scale 100 (wide-format)
    rows_s100 = [
        ["RT-qPCR Relative mRNA Fold Change (% of control, GAPDH)"],
        ["Control", "Drug A", "Drug B"],
        [118.0, 240.0, 310.0],
        [126.0, 255.0, 295.0],
        [135.0, 228.0, 325.0],
        [122.0, 260.0, 305.0],
    ]
    fp = _write_xlsx(tmp_path / "jensen_bad.xlsx", {"Scale1": rows_s1, "Scale100": rows_s100})
    hits = mod.scan_paper([fp])
    j_hits = [
        h for h in hits
        if h["rule"] == mod.QPCR_RULE and h["evidence"]["subtype"] == "jensen_control_normalization_violation"
    ]
    assert len(j_hits) == 2
    scales = {h["evidence"]["scale"] for h in j_hits}
    assert scales == {1.0, 100.0}
    for h in j_hits:
        assert h["evidence"]["min_deviation"] > 0.08


def test_qpcr_impossible_raw_ct_and_negative_linear_fc_flags(tmp_path: Path) -> None:
    """Raw Ct outside [4, 45] AND negative value in explicitly linear 2^-ddCt column."""
    rows = [
        ["Sample", "Target Ct", "GAPDH Ct", "2^-ddCt"],
        ["Ctrl_1", 24.5, 19.2, 1.0],
        ["Ctrl_2", 24.8, 19.3, 0.95],
        ["Drug_1", 2.1, 19.1, 2.4],      # Ct = 2.1 < 4!
        ["Drug_2", 52.8, 19.4, -1.35],   # Ct = 52.8 > 45 AND negative 2^-ddCt!
    ]
    fp = _write_xlsx(tmp_path / "qpcr_bounds.xlsx", {"qPCR_Data": rows})
    hits = mod.scan_paper([fp])
    subtypes = {h["evidence"]["subtype"] for h in hits if h["rule"] == mod.QPCR_RULE}
    assert "impossible_raw_ct_range" in subtypes
    assert "negative_linear_fold_change" in subtypes


def test_qpcr_jats_xml_table_flags(tmp_path: Path) -> None:
    """JATS XML <table-wrap> with qPCR sign inversion is detected via xml=."""
    table_html = """
    <table>
      <thead><tr><th>Sample</th><th>Target Ct</th><th>GAPDH Ct</th><th>Fold Change</th></tr></thead>
      <tbody>
        <tr><td>Ctrl 1</td><td>25.0</td><td>20.0</td><td>1.00</td></tr>
        <tr><td>Ctrl 2</td><td>25.1</td><td>20.0</td><td>1.07</td></tr>
        <tr><td>Treat 1</td><td>23.0</td><td>20.0</td><td>0.25</td></tr>
        <tr><td>Treat 2</td><td>22.0</td><td>20.0</td><td>0.125</td></tr>
        <tr><td>Treat 3</td><td>21.0</td><td>20.0</td><td>0.0625</td></tr>
      </tbody>
    </table>
    """
    xml_path = _write_jats_xml(tmp_path / "article.xml", table_html, caption="RT-qPCR validation of IL6")
    hits = mod.scan_paper([], xml=xml_path)
    assert any(
        h["rule"] == mod.QPCR_RULE and h["evidence"]["subtype"] == "ddct_sign_inversion"
        for h in hits
    )


# ---------------------------------------------------------------------------
# Detector 1: qPCR False-Positive Guardrails
# ---------------------------------------------------------------------------


def test_qpcr_guardrail_pfaffl_e185_and_valid_livak_no_fp(tmp_path: Path) -> None:
    """Valid Pfaffl E=1.85 (and two-efficiency E_tar=1.85, E_ref=2.05) MUST NOT flag."""
    # Single-efficiency Pfaffl E = 1.85
    rows_pf1 = [["Sample", "Target Ct", "GAPDH Ct", "dCt", "Fold Change"]]
    ctrl_dct = 5.0
    for i, (t, r) in enumerate([
        (25.0, 20.0), (25.2, 20.1), (24.8, 19.9),
        (23.0, 20.0), (22.0, 20.0), (21.0, 20.0),
        (20.0, 20.0), (19.0, 20.0),
    ]):
        dct = t - r
        fc = 1.85 ** (-(dct - ctrl_dct))
        rows_pf1.append([f"S{i+1}", t, r, round(dct, 4), round(fc, 5)])

    # Two-efficiency Pfaffl E_tar = 1.85, E_ref = 2.05
    rows_pf2 = [["Sample", "Target Ct", "RPLP0 Ct", "Fold Change"]]
    for i, (t, r) in enumerate([
        (25.0, 18.0), (25.1, 18.2), (24.9, 17.8),
        (22.5, 19.5), (21.0, 20.5), (19.5, 21.5),
        (23.5, 17.5), (20.5, 20.0),
    ]):
        fc = (1.85 ** (25.0 - t)) / (2.05 ** (18.0 - r))
        rows_pf2.append([f"S{i+1}", t, r, round(fc, 5)])

    fp = _write_xlsx(tmp_path / "valid_pfaffl.xlsx", {"Pfaffl_1E": rows_pf1, "Pfaffl_2E": rows_pf2})
    assert mod.scan_paper([fp]) == []


def test_qpcr_guardrail_log2fc_and_100pct_and_jensen_valid_no_fp(tmp_path: Path) -> None:
    """log2FC (negative values), 100%-normalized control, Livak GM=1, linear mean=1, ratio-paired."""
    # 1) log2FC column with negative values -> must NOT trigger Jensen or negative FC
    rows_log2 = [
        ["qPCR log2 Fold Change (GAPDH)"],
        ["Group", "log2FC"],
        ["Control", -0.35],
        ["Control", 0.22],
        ["Control", 0.13],
        ["Control", -0.05],
        ["Treated", 2.40],
        ["Treated", 2.85],
    ]
    # 2) Valid 100%-normalized control (both linear mean=100 and Livak GM=100)
    # High-variance Livak control where GM = 100.0 exactly, mean = 112.1 (> 108!)
    x_log = np.array([-0.70, -0.20, 0.30, 0.60])
    x_log = x_log - np.mean(x_log)
    livak_100 = 100.0 * np.exp(x_log)  # GM == 100.0 exactly, mean > 108
    assert abs(float(np.mean(livak_100)) - 100.0) / 100.0 > 0.08
    rows_livak_100 = [
        ["qPCR Relative mRNA Expression (% of control, GAPDH)"],
        ["Control", "Treated"],
    ] + [[float(v), 250.0 + 10 * i] for i, v in enumerate(livak_100)]

    # 3) High-variance linear-mean-normalized control where mean = 1.0 exactly, GM < 0.90
    lin_1 = np.array([0.45, 0.85, 1.25, 1.45])  # mean == 1.0, GM == 0.912 (and let's push GM < 0.90)
    lin_1 = np.array([0.35, 0.75, 1.30, 1.60])  # mean == 1.0, GM == 0.860 (< 0.92!)
    assert abs(float(np.mean(lin_1)) - 1.0) < 1e-9
    assert abs(float(np.exp(np.mean(np.log(lin_1)))) - 1.0) > 0.10
    rows_lin_1 = [
        ["qPCR Fold Change (2^-ddCt, ACTB)"],
        ["Control", "Treated"],
    ] + [[float(v), 3.0 + 0.2 * i] for i, v in enumerate(lin_1)]

    # 4) Ratio-paired multi-batch table where each batch normalizes its own control to 1
    rows_paired = [
        ["qPCR Relative Expression (GAPDH)"],
        ["Batch", "Group", "Fold Change"],
        ["Exp1", "Control", 1.0],
        ["Exp1", "Treated", 2.5],
        ["Exp2", "Control", 1.0],
        ["Exp2", "Treated", 3.1],
        ["Exp3", "Control", 1.0],
        ["Exp3", "Treated", 2.8],
    ]

    # 5) Multi-control sibling calibrator (WT Control = 1.0, KO Control = 1.8) + negative dCt
    rows_sibling = [
        ["qPCR Fold Change (GAPDH)"],
        ["Group", "dCt", "Fold Change"],
        ["WT Control", -2.5, 0.96],
        ["WT Control", -2.4, 1.01],
        ["WT Control", -2.6, 1.03],
        ["KO Control", -3.4, 1.72],
        ["KO Control", -3.3, 1.85],
        ["KO Control", -3.5, 1.88],
    ]

    # 6) Bare "CT" used as Control group label alongside KO / Treat
    rows_ct_ctrl = [
        ["Relative mRNA expression (GAPDH)"],
        ["CT", "KO", "Treat"],
        [0.95, 2.10, 3.40],
        [1.02, 2.30, 3.10],
        [1.03, 2.25, 3.25],
    ]

    # 7) Super-header declaring dCt (Ct GENE - Ct GAPDH) + trailing mean/sem rows (real Nature Cell Bio layout)
    rows_dct_super = [
        [None, "∆Ct (Ct GENE - Ct GAPDH)_markers", None],
        ["Donor", "MUC1 low", "PAEP low"],
        ["Donor 1", 0.21, 3.24],
        ["Donor 2", 1.50, 4.47],
        ["Donor 3", 1.22, 4.71],
        ["mean", 0.97, 4.13],
        ["sem", 0.39, 0.45],
    ]

    # 8) StepOnePlus / QuantStudio "Cq Conf" confidence column (0..1)
    rows_cq_conf = [
        ["Sample", "Target", "Cq", "Cq Conf"],
        ["S1", "16S", 18.4, 0.98],
        ["S2", "16S", 19.1, 0.96],
        ["S3", "16S", 18.8, 0.99],
    ]

    # 9) Vehicle ("Ethanol") calibrated to 1.0 alongside high-expression "Ctrl" (without % cue)
    rows_ethanol_cal = [
        ["qPCR of Colon Tissue Relative expression"],
        ["Ethanol", "Ctrl", "Treated"],
        [1.13, 180.0, 410.0],
        [0.85, 220.0, 390.0],
        [0.98, 250.0, 440.0],
        [1.04, 195.0, 405.0],
    ]

    fp = _write_xlsx(
        tmp_path / "qpcr_guardrails.xlsx",
        {
            "Log2FC": rows_log2,
            "Livak100": rows_livak_100,
            "LinearMean1": rows_lin_1,
            "RatioPaired": rows_paired,
            "SiblingCtrl": rows_sibling,
            "CT_as_Control": rows_ct_ctrl,
            "dCt_SuperHeader": rows_dct_super,
            "CqConf": rows_cq_conf,
            "EthanolCal": rows_ethanol_cal,
        },
    )
    assert mod.scan_paper([fp]) == []


# ---------------------------------------------------------------------------
# Detector 2: Pharmacology True Positives
# ---------------------------------------------------------------------------


def test_pharma_hard_bracket_impossibility_flags(tmp_path: Path) -> None:
    """Max inhibition + 2*SE < 35% across all doses yet reported absolute IC50 <= c_max."""
    rows = [
        ["Cell Viability Dose-Response (MTT Assay)"],
        ["Concentration (uM)", "Rep 1", "Rep 2", "Rep 3"],
        [0.01, 99.0, 101.0, 100.0],
        [0.1, 97.0, 98.5, 96.5],
        [1.0, 93.0, 94.5, 92.0],
        [10.0, 88.0, 89.5, 87.0],
        [50.0, 84.0, 85.0, 83.0],
        [100.0, 81.0, 82.5, 80.5],  # Max inhibition ~18.7% +- 0.6% -> +2*SE = 19.9% < 35%!
        ["IC50 (uM)", 12.5, None, None],  # Impossible: 12.5 uM <= c_max (100 uM)!
    ]
    fp = _write_xlsx(tmp_path / "ic50_bracket.xlsx", {"Viability": rows})
    hits = mod.scan_paper([fp])
    br = [
        h for h in hits
        if h["rule"] == mod.PHARMA_RULE and h["evidence"]["subtype"] == "ic50_hard_bracket_impossible"
    ]
    assert len(br) == 1
    assert br[0]["evidence"]["max_inhibition_plus_2se_pct"] < 35.0
    assert br[0]["evidence"]["reported_in_dose_unit"] <= 100.0
    json.dumps(hits, allow_nan=False)


def test_pharma_4pl_bootstrap_union_contradiction_flags(tmp_path: Path) -> None:
    """Reported IC50 falls >3x outside union of all 4 99.9% bootstrap CIs (not a 10^{+-3,+-6} scaling)."""
    rng = np.random.default_rng(77)
    doses = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    true_ic50 = 1.0  # uM
    rows = [
        ["Drug X Cell Viability (%)"],
        ["Concentration (uM)", "Rep 1", "Rep 2", "Rep 3"],
    ]
    for c in doses:
        inh = 100.0 / (1.0 + (true_ic50 / c) ** 1.2)
        viab = 100.0 - inh
        reps = [round(float(viab + rng.normal(0, 1.8)), 2) for _ in range(3)]
        rows.append([c, *reps])
    # Report bogus IC50 = 25 uM (25x off, NOT a 10^{+-3} or 10^{+-6} unit shift!)
    rows.append(["IC50 (uM)", 25.0, None, None])

    fp = _write_xlsx(tmp_path / "ic50_mismatch.xlsx", {"DoseResponse": rows})
    hits = mod.scan_paper([fp])
    ci_hits = [
        h for h in hits
        if h["rule"] == mod.PHARMA_RULE and h["evidence"]["subtype"] == "ic50_outside_4pl_bootstrap_union"
    ]
    assert len(ci_hits) == 1
    assert ci_hits[0]["evidence"]["delta_log10_outside_union"] > 0.48
    assert ci_hits[0]["evidence"]["fold_outside_union"] > 3.0
    # Verify all 4 conventions were fit!
    assert len(ci_hits[0]["evidence"]["point_fits"]) == 4


def test_pharma_horizontal_jats_xml_ic50_flags(tmp_path: Path) -> None:
    """Horizontal dose-response table inside JATS XML flags impossible IC50."""
    table_html = """
    <table>
      <thead>
        <tr>
          <th>Compound</th><th>0.01 uM</th><th>0.1 uM</th><th>1 uM</th>
          <th>10 uM</th><th>100 uM</th><th>IC50 (uM)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Cmpd-A</td><td>2</td><td>10</td><td>48</td><td>88</td><td>97</td><td>35.0</td></tr>
      </tbody>
    </table>
    """
    xml_path = _write_jats_xml(
        tmp_path / "pharma.xml",
        table_html,
        caption="Percent growth inhibition (%) and IC50 of Cmpd-A",
    )
    hits = mod.scan_paper([], xml=xml_path)
    assert any(
        h["rule"] == mod.PHARMA_RULE
        and h["evidence"]["subtype"] == "ic50_outside_4pl_bootstrap_union"
        for h in hits
    )


def test_pharma_chou_talalay_impossible_synergy_flags(tmp_path: Path) -> None:
    """Chou-Talalay CI < 0.85 when combo inhibition is strictly below single-agent inhibition."""
    # Row-aligned layout
    rows_aligned = [
        ["Drug A + Drug B Combination Index (Inhibition %)"],
        ["Dose Pair", "Inhibition A", "SE A", "Inhibition B", "SE B", "Combination Inhibition", "SE AB", "CI"],
        ["Low", 35.0, 2.0, 28.0, 2.0, 48.0, 2.5, 0.72],    # Valid synergy
        ["Mid", 68.0, 2.0, 42.0, 2.0, 45.0, 2.0, 0.42],    # IMPOSSIBLE: 45+5=50 < 68-5=63, yet CI=0.42!
        ["High", 82.0, 1.5, 55.0, 2.0, 58.0, 2.0, 0.35],   # IMPOSSIBLE: 58+5=63 < 82-3.75=78.25, yet CI=0.35!
    ]
    # Long-format dose layout
    rows_long = [
        ["Dose A (uM)", "Dose B (uM)", "Inhibition (%)", "SE", "Combination Index"],
        [1.0, 0.0, 65.0, 2.0, None],
        [0.0, 1.0, 40.0, 2.0, None],
        [1.0, 1.0, 44.0, 2.0, 0.55],  # IMPOSSIBLE: combo at (1,1) = 44% < single A at (1,0) = 65%, CI=0.55!
    ]
    fp = _write_xlsx(tmp_path / "synergy_bad.xlsx", {"RowAligned": rows_aligned, "LongDose": rows_long})
    hits = mod.scan_paper([fp])
    ct_hits = [
        h for h in hits
        if h["rule"] == mod.PHARMA_RULE and h["evidence"]["subtype"] == "chou_talalay_impossible_synergy"
    ]
    assert len(ct_hits) == 2
    layouts = {h["evidence"]["layout"] for h in ct_hits}
    assert layouts == {"row_aligned", "long_dose_table"}


def test_pharma_bliss_independence_and_eob_violations_flag(tmp_path: Path) -> None:
    """Exact +-0.5 ULP Bliss Independence and Excess-over-Bliss closure breaches."""
    # Tabulated E_Bliss uses bogus additive E_A + E_B instead of E_A + E_B - E_A*E_B
    rows_bliss = [
        ["Dose", "Inhibition A", "Inhibition B", "Combination Inhibition", "Bliss Expected", "Excess over Bliss"],
        ["D1", "0.30", "0.40", "0.75", "0.70", "0.05"],   # True Bliss = 0.58, True EOB = 0.17!
        ["D2", "0.50", "0.50", "0.85", "1.00", "-0.15"],  # True Bliss = 0.75, True EOB = 0.10!
        ["D3", "0.40", "0.60", "0.90", "1.00", "-0.10"],  # True Bliss = 0.76, True EOB = 0.14!
    ]
    fp = _write_csv(tmp_path / "bliss_bad.csv", rows_bliss)
    hits = mod.scan_paper([fp])
    subtypes = {h["evidence"]["subtype"] for h in hits if h["rule"] == mod.PHARMA_RULE}
    assert "bliss_independence_algebra_violation" in subtypes
    assert "bliss_excess_algebra_violation" in subtypes


# ---------------------------------------------------------------------------
# Detector 2: Pharmacology False-Positive Guardrails
# ---------------------------------------------------------------------------


def test_pharma_guardrail_um_nm_unit_scaling_no_fp(tmp_path: Path) -> None:
    """Exact 10^{+-3}, 10^{+-6} unit scalings (uM <-> nM, mM) MUST NOT flag."""
    doses = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    true_ic50 = 1.5  # uM
    rows_nm_unlabeled = [["Concentration (uM)", "Inhibition Rep 1", "Inhibition Rep 2", "Inhibition Rep 3"]]
    rows_mm_unlabeled = [["Concentration (uM)", "Inhibition Rep 1", "Inhibition Rep 2", "Inhibition Rep 3"]]
    rows_nm_explicit = [["Concentration (uM)", "Inhibition Rep 1", "Inhibition Rep 2", "Inhibition Rep 3"]]
    for c in doses:
        inh = 100.0 / (1.0 + (true_ic50 / c) ** 1.1)
        row = [c, round(inh - 1.0, 2), round(inh, 2), round(inh + 1.0, 2)]
        rows_nm_unlabeled.append(row)
        rows_mm_unlabeled.append(row)
        rows_nm_explicit.append(row)
    rows_nm_unlabeled.append(["IC50", 1500.0, None, None])        # 10^+3 (nM without unit label)
    rows_mm_unlabeled.append(["IC50", 0.0015, None, None])        # 10^-3 (mM without unit label)
    rows_nm_explicit.append(["IC50 (nM)", 1500.0, None, None])    # Explicit nM unit

    fp = _write_xlsx(
        tmp_path / "unit_scaling.xlsx",
        {
            "Unlabeled_nM": rows_nm_unlabeled,
            "Unlabeled_mM": rows_mm_unlabeled,
            "Explicit_nM": rows_nm_explicit,
        },
    )
    assert mod.scan_paper([fp]) == []


def test_pharma_guardrail_relative_ec50_partial_agonist_no_fp(tmp_path: Path) -> None:
    """Partial agonist reaching max 28% efficacy with valid relative EC50 = 1.0 uM MUST NOT flag."""
    doses = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    e_min, e_max, ec50 = 1.0, 28.0, 1.0
    rows = [
        ["Partial Agonist Receptor Activation (%)"],
        ["Concentration (uM)", "Inhibition Rep 1", "Inhibition Rep 2", "Inhibition Rep 3"],
    ]
    for c in doses:
        y = e_min + (e_max - e_min) / (1.0 + (ec50 / c) ** 1.0)
        rows.append([c, round(y - 0.5, 2), round(y, 2), round(y + 0.5, 2)])
    rows.append(["EC50 (uM)", 1.0, None, None])  # Valid relative EC50 on partial agonist!

    fp = _write_xlsx(tmp_path / "partial_agonist.xlsx", {"PartialAgonist": rows})
    assert mod.scan_paper([fp]) == []


def test_pharma_guardrail_biphasic_curve_and_gt_cmax_no_fp(tmp_path: Path) -> None:
    """Biphasic / bell-shaped curve AND '>100 uM' inequality IC50 MUST NOT flag."""
    # Biphasic bell-shaped curve (rises then drops at high doses due to precipitation/hormesis)
    rows_biphasic = [
        ["Cell Inhibition (%)"],
        ["Concentration (uM)", "Rep 1", "Rep 2", "Rep 3"],
        [0.01, 5.0, 6.0, 4.0],
        [0.1, 25.0, 27.0, 23.0],
        [1.0, 72.0, 75.0, 70.0],
        [10.0, 82.0, 80.0, 84.0],
        [30.0, 45.0, 42.0, 48.0],
        [100.0, 18.0, 15.0, 20.0],
        ["IC50 (uM)", 0.4, None, None],
    ]
    # Low-inhibition curve properly reporting "> 100 uM"
    rows_gt = [
        ["Cell Viability (%)"],
        ["Concentration (uM)", "Rep 1", "Rep 2", "Rep 3"],
        [0.1, 99.0, 100.0, 101.0],
        [1.0, 96.0, 97.0, 95.0],
        [10.0, 91.0, 92.0, 90.0],
        [100.0, 86.0, 87.0, 85.0],
        ["IC50 (uM)", ">100", None, None],
    ]
    fp = _write_xlsx(tmp_path / "biphasic_and_gt.xlsx", {"Biphasic": rows_biphasic, "GtCmax": rows_gt})
    assert mod.scan_paper([fp]) == []


def test_pharma_guardrail_valid_bliss_and_ci_no_fp(tmp_path: Path) -> None:
    """Valid Bliss (rounded to 2 decimals within +-0.5 ULP), valid synergy, and 95% Confidence Interval."""
    # Valid Bliss fractional + percentage
    rows_bliss_ok = [
        ["Dose", "Inhibition A", "Inhibition B", "Combination Inhibition", "Bliss Expected", "Excess over Bliss"],
        ["D1", "0.33", "0.44", "0.75", "0.62", "0.13"],   # 0.33+0.44-0.1452 = 0.6248 -> 0.62 within +-0.5 ULP!
        ["D2", "0.25", "0.50", "0.80", "0.63", "0.17"],   # 0.25+0.50-0.125 = 0.625 -> 0.63, EOB = 0.175 -> 0.17/0.18!
        ["D3", "0.40", "0.60", "0.88", "0.76", "0.12"],   # 0.76 exact, EOB = 0.12 exact!
    ]
    # Valid Chou-Talalay synergy (combo > both single agents)
    rows_ct_ok = [
        ["Inhibition A", "SE A", "Inhibition B", "SE B", "Combination Inhibition", "SE AB", "CI"],
        [30.0, 2.0, 25.0, 2.0, 72.0, 2.5, 0.45],
        [45.0, 2.0, 35.0, 2.0, 85.0, 2.0, 0.38],
    ]
    # Non-pharma table with "95% CI" (Confidence Interval, NOT Combination Index!)
    rows_conf_int = [
        ["Inhibition A", "Inhibition B", "Combination Inhibition", "95% CI"],
        [75.0, 40.0, 50.0, 0.42],
        [80.0, 35.0, 48.0, 0.35],
    ]
    fp = _write_xlsx(
        tmp_path / "valid_bliss_ci.xlsx",
        {"BlissOK": rows_bliss_ok, "SynergyOK": rows_ct_ok, "ConfInt": rows_conf_int},
    )
    assert mod.scan_paper([fp]) == []
