"""Comprehensive unit tests for batch_v14 microdata, psychometrics & ML forensics."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from batch_scanner.detectors import microdata_psychometrics_forensics as v14


def _write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    return path


def _write_xlsx(path: Path, sheets: dict[str, tuple[list[str], list[list[object]]]]) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for name, (headers, rows) in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        ws.append(headers)
        for r in rows:
            ws.append(r)
    wb.save(path)
    return path


def _write_jats(path: Path, table_html: str, *, caption: str = "", foot: str = "", methods: str = "") -> Path:
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<article>
  <body>
    <sec sec-type="methods"><title>Methods</title><p>{methods}</p></sec>
    <sec sec-type="results">
      <table-wrap id="T1">
        <label>Table 1</label>
        <caption><p>{caption}</p></caption>
        {table_html}
        <table-wrap-foot><p>{foot}</p></table-wrap-foot>
      </table-wrap>
    </sec>
  </body>
</article>
"""
    path.write_text(xml, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Rule 1: ipd_physiological_formula_violation
# ---------------------------------------------------------------------------


def test_ipd_bmi_formula_violation_catches_systematic_mismatch(tmp_path: Path):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(60):
        w = round(float(rng.uniform(55, 95)), 1)
        h_cm = round(float(rng.uniform(155, 190)), 1)
        bmi = round(w / ((h_cm / 100.0) ** 2), 1)
        # Corrupt 20 rows (33%) with fabricated BMI off by +8
        if i < 20:
            bmi = round(bmi + 8.5, 1)
        rows.append([f"P{i+1}", w, h_cm, bmi])
    p = _write_csv(tmp_path / "cohort.csv", ["Patient_ID", "Weight (kg)", "Height (cm)", "BMI"], rows)
    hits = v14.scan_paper([p])
    assert len(hits) == 1
    assert hits[0]["rule"] == "ipd_physiological_formula_violation"
    assert hits[0]["module"] == "microdata_v14"
    assert hits[0]["evidence"]["subcheck"] == "bmi_formula_mismatch"
    assert hits[0]["evidence"]["n_fail"] == 20


def test_ipd_bmi_formula_benign_imperial_units_and_small_typos(tmp_path: Path):
    rng = np.random.default_rng(2)
    rows = []
    for i in range(60):
        w_lb = round(float(rng.uniform(120, 210)), 1)
        h_in = round(float(rng.uniform(60, 75)), 1)
        bmi = round((w_lb * 0.45359237) / ((h_in * 0.0254) ** 2), 1)
        # 2 EHR typos (3.3% < 15%, < 10 rows) -> must NOT flag
        if i < 2:
            bmi += 15.0
        rows.append([f"P{i+1}", w_lb, h_in, bmi])
    # Deliberately unlabeled units! Auto-unit search must recognize lb/in^2
    p = _write_csv(tmp_path / "imperial.csv", ["ID", "Weight", "Height", "BMI"], rows)
    assert v14.scan_paper([p]) == []


def test_ipd_dbp_ge_sbp_violation_and_benign(tmp_path: Path):
    rng = np.random.default_rng(3)
    bad_rows = []
    good_rows = []
    for i in range(50):
        sbp = round(float(rng.uniform(110, 160)), 1)
        dbp = round(float(rng.uniform(65, 95)), 1)
        good_rows.append([f"P{i}", sbp, dbp])
        if i < 15:
            bad_rows.append([f"P{i}", dbp, sbp])  # DBP > SBP in 30%
        else:
            bad_rows.append([f"P{i}", sbp, dbp])
    p_bad = _write_xlsx(tmp_path / "bp_bad.xlsx", {"Clinical": (["ID", "SBP (mmHg)", "DBP (mmHg)"], bad_rows)})
    p_good = _write_xlsx(tmp_path / "bp_good.xlsx", {"Clinical": (["ID", "SBP (mmHg)", "DBP (mmHg)"], good_rows)})

    hits = v14.scan_paper([p_bad])
    assert any(h["rule"] == "ipd_physiological_formula_violation" and h["evidence"]["subcheck"] == "dbp_ge_sbp" for h in hits)
    assert v14.scan_paper([p_good]) == []


def test_ipd_lipid_and_wbc_diff_violations(tmp_path: Path):
    rng = np.random.default_rng(4)
    rows = []
    for i in range(40):
        hdl = round(float(rng.uniform(45, 75)), 1)
        ldl = round(float(rng.uniform(110, 170)), 1)
        # Fabricate TC too small so HDL + LDL > 1.10 * TC in 25 rows
        tc = round(0.75 * (hdl + ldl), 1) if i < 25 else round(hdl + ldl + 30.0, 1)
        neut = round(float(rng.uniform(55, 75)), 1)
        lymph = round(float(rng.uniform(40, 55)), 1) if i < 20 else round(float(rng.uniform(20, 35)), 1)
        mono = 6.0
        rows.append([f"S{i}", hdl, ldl, tc, neut, lymph, mono])
    p = _write_csv(
        tmp_path / "labs.csv",
        ["Subject_ID", "HDL (mg/dL)", "LDL (mg/dL)", "Total Cholesterol (mg/dL)", "Neutrophils (%)", "Lymphocytes (%)", "Monocytes (%)"],
        rows,
    )
    hits = v14.scan_paper([p])
    subchecks = {h["evidence"]["subcheck"] for h in hits if h["rule"] == "ipd_physiological_formula_violation"}
    assert "hdl_plus_ldl_exceeds_tc" in subchecks
    assert "wbc_diff_pct_exceeds_108" in subchecks


# ---------------------------------------------------------------------------
# Rule 2: ipd_covariance_collapse
# ---------------------------------------------------------------------------


def test_ipd_covariance_collapse_independent_columns_vs_realistic(tmp_path: Path):
    rng = np.random.default_rng(10)
    n = 120
    # Fabricated column-by-column independent draws
    sbp_f = rng.normal(130, 15, n)
    dbp_f = rng.normal(82, 10, n)
    ast_f = np.exp(rng.normal(3.2, 0.5, n))
    alt_f = np.exp(rng.normal(3.3, 0.5, n))
    tc_f = rng.normal(200, 35, n)
    ldl_f = rng.normal(120, 25, n)
    rows_bad = [
        [f"P{i}", round(sbp_f[i], 1), round(dbp_f[i], 1), round(ast_f[i], 1), round(alt_f[i], 1), round(tc_f[i], 1), round(ldl_f[i], 1)]
        for i in range(n)
    ]
    p_bad = _write_csv(
        tmp_path / "indep.csv",
        ["Patient_ID", "SBP", "DBP", "AST", "ALT", "Total Cholesterol", "LDL"],
        rows_bad,
    )
    hits = v14.scan_paper([p_bad])
    cov_hits = [h for h in hits if h["rule"] == "ipd_covariance_collapse"]
    assert len(cov_hits) == 1
    assert len(cov_hits[0]["evidence"]["collapsed_pairs"]) >= 2

    # Realistic correlated cohort must NOT flag
    z = rng.normal(0, 1, n)
    sbp_g = 130 + 14 * z + rng.normal(0, 5, n)
    dbp_g = 82 + 8 * z + rng.normal(0, 4, n)
    z2 = rng.normal(0, 1, n)
    ast_g = np.exp(3.2 + 0.4 * z2 + rng.normal(0, 0.15, n))
    alt_g = np.exp(3.3 + 0.4 * z2 + rng.normal(0, 0.15, n))
    z3 = rng.normal(0, 1, n)
    tc_g = 200 + 30 * z3 + rng.normal(0, 8, n)
    ldl_g = 120 + 25 * z3 + rng.normal(0, 6, n)
    rows_good = [
        [f"P{i}", round(sbp_g[i], 1), round(dbp_g[i], 1), round(ast_g[i], 1), round(alt_g[i], 1), round(tc_g[i], 1), round(ldl_g[i], 1)]
        for i in range(n)
    ]
    p_good = _write_csv(
        tmp_path / "corr.csv",
        ["Patient_ID", "SBP", "DBP", "AST", "ALT", "Total Cholesterol", "LDL"],
        rows_good,
    )
    assert [h for h in v14.scan_paper([p_good]) if h["rule"] == "ipd_covariance_collapse"] == []


def test_ipd_disclosed_synthetic_data_is_suppressed(tmp_path: Path):
    rng = np.random.default_rng(11)
    n = 100
    rows = [
        [f"P{i}", round(float(rng.normal(130, 15)), 1), round(float(rng.normal(82, 10)), 1),
         round(float(rng.normal(35, 10)), 1), round(float(rng.normal(38, 10)), 1)]
        for i in range(n)
    ]
    p_csv = _write_csv(tmp_path / "cohort.csv", ["ID", "SBP", "DBP", "AST", "ALT"], rows)
    p_xml = _write_jats(
        tmp_path / "paper.xml",
        "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>",
        methods="We evaluated the algorithm on a synthetic dataset of 100 simulated patients.",
    )
    assert v14.scan_paper([p_csv], xml=[p_xml]) == []


# ---------------------------------------------------------------------------
# Rule 3: ipd_verbatim_patient_clones
# ---------------------------------------------------------------------------


def test_ipd_verbatim_patient_clones_distinct_ids_vs_longitudinal(tmp_path: Path):
    rng = np.random.default_rng(20)
    headers = ["Patient_ID", "Age", "CRP", "Albumin", "Hemoglobin", "Ferritin", "Creatinine", "Lactate"]
    base_rows = [
        [
            f"PAT_{i:03d}",
            round(float(rng.uniform(25, 80)), 2),
            round(float(rng.uniform(1, 50)), 2),
            round(float(rng.uniform(2.5, 5.2)), 2),
            round(float(rng.uniform(9.0, 16.5)), 2),
            round(float(rng.uniform(20, 400)), 2),
            round(float(rng.uniform(0.5, 3.0)), 2),
            round(float(rng.uniform(0.6, 5.0)), 2),
        ]
        for i in range(60)
    ]
    # Clone 8 rows verbatim under NEW distinct Patient IDs (16 cloned rows / 68 = 23.5%)
    cloned_rows = list(base_rows)
    for k in range(8):
        cloned_rows.append([f"PAT_CLONE_{k:03d}", *base_rows[k][1:]])
    p_bad = _write_csv(tmp_path / "clones.csv", headers, cloned_rows)
    hits = v14.scan_paper([p_bad])
    clone_hits = [h for h in hits if h["rule"] == "ipd_verbatim_patient_clones"]
    assert len(clone_hits) == 1
    assert clone_hits[0]["evidence"]["n_distinct_clone_pairs"] == 8

    # Longitudinal repeated rows with SAME Patient_ID must NOT flag!
    long_rows = list(base_rows)
    for k in range(15):
        long_rows.append(list(base_rows[k]))  # same Patient_ID
    p_long = _write_csv(tmp_path / "longitudinal.csv", headers, long_rows)
    assert [h for h in v14.scan_paper([p_long]) if h["rule"] == "ipd_verbatim_patient_clones"] == []


# ---------------------------------------------------------------------------
# Rule 4: table_quartile_or_sprite_impossibility
# ---------------------------------------------------------------------------


def test_table_quartile_impossibilities_and_benign_guards(tmp_path: Path):
    # 1. Mean outside [Min, Max], Median outside [Q1, Q3], IQR > Max-Min, SD > Bhatia-Davis, SD < quartile LB
    table_bad = """
    <table>
      <thead>
        <tr><th>Variable</th><th>N</th><th>Mean</th><th>SD</th><th>Median (IQR)</th><th>Range</th></tr>
      </thead>
      <tbody>
        <tr><td>Biomarker A</td><td>50</td><td>12.5</td><td>2.1</td><td>5.0 (4.0-6.0)</td><td>2.0-10.0</td></tr>
        <tr><td>Biomarker B</td><td>50</td><td>5.5</td><td>1.2</td><td>8.5 (4.0-6.0)</td><td>1.0-10.0</td></tr>
        <tr><td>Biomarker C</td><td>50</td><td>5.0</td><td>6.5</td><td>5.0 (4.0-6.0)</td><td>1.0-10.0</td></tr>
        <tr><td>Biomarker D</td><td>80</td><td>50.0</td><td>2.0</td><td>50.0 (30.0-70.0)</td><td>10.0-90.0</td></tr>
        <tr><td>Biomarker E</td><td>50</td><td>5.0</td><td>1.0</td><td>5.0 (1.0-9.0)</td><td>2.0-7.0</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "bad_stats.xml", table_bad, caption="Descriptive summary of biomarkers.")
    hits = v14.scan_paper([p])
    q_hits = [h for h in hits if h["rule"] == "table_quartile_or_sprite_impossibility"]
    assert len(q_hits) == 1
    subs = set(q_hits[0]["evidence"]["subchecks"])
    assert "mean_outside_minmax" in subs
    assert "median_outside_iqr" in subs
    assert "sd_exceeds_bhatia_davis" in subs
    assert "sd_below_quartile_bound" in subs
    assert "iqr_exceeds_range" in subs


def test_table_reference_range_and_se_guards_no_fp(tmp_path: Path):
    # Clinical Reference Range (NOT sample Min-Max) + Mean +/- SE must NOT flag!
    table_ok = """
    <table>
      <thead>
        <tr><th>Lab Test</th><th>Mean</th><th>SD</th><th>Reference Range</th></tr>
      </thead>
      <tbody>
        <tr><td>CRP (mg/L)</td><td>45.2</td><td>12.1</td><td>0.0-5.0</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "ref_range.xml", table_ok, caption="Values are mean +/- SE vs normal reference range.")
    assert v14.scan_paper([p]) == []


def test_table_exact_sprite_impossibility(tmp_path: Path):
    # Integer Likert 1-5 scale, N=20, Mean=3.50, SD=0.15:
    # For N=20 integers summing to 70, minimum possible SD is sqrt(20 * 0.25 / 19) = 0.513!
    # SD=0.15 is mathematically impossible for ANY integer vector in [1..5]^20.
    table_sprite = """
    <table>
      <thead>
        <tr><th>Item (1-5 Likert scale)</th><th>N</th><th>Mean</th><th>SD</th></tr>
      </thead>
      <tbody>
        <tr><td>Satisfaction rating (1-5 Likert)</td><td>20</td><td>3.50</td><td>0.15</td></tr>
        <tr><td>Valid rating (1-5 Likert)</td><td>20</td><td>3.50</td><td>0.89</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "sprite.xml", table_sprite, caption="Single-item 1-5 Likert scale responses.")
    hits = v14.scan_paper([p])
    q_hits = [h for h in hits if h["rule"] == "table_quartile_or_sprite_impossibility"]
    assert len(q_hits) == 1
    assert q_hits[0]["evidence"]["n_failures"] == 1
    assert q_hits[0]["evidence"]["failures"][0]["subcheck"].startswith("sprite_")


# ---------------------------------------------------------------------------
# Rule 5: multiclass_ml_metric_closure
# ---------------------------------------------------------------------------


def test_multiclass_confusion_matrix_closure_both_orientations(tmp_path: Path):
    # 3x3 confusion matrix where reported Recall & Precision contradict BOTH normal and transposed!
    # Matrix:
    #          Normal  Benign  Malignant | Recall
    # Normal     40      5         5     | 0.95  (true recall=40/50=0.80, transposed=40/47=0.851)
    # Benign      4     30         6     | 0.75
    # Malignant   3      5        32     | 0.80
    table_cm = """
    <table>
      <thead>
        <tr><th>Actual / Predicted</th><th>Normal</th><th>Benign</th><th>Malignant</th><th>Recall</th></tr>
      </thead>
      <tbody>
        <tr><td>Normal</td><td>40</td><td>5</td><td>5</td><td>95.0%</td></tr>
        <tr><td>Benign</td><td>4</td><td>30</td><td>6</td><td>75.0%</td></tr>
        <tr><td>Malignant</td><td>3</td><td>5</td><td>32</td><td>80.0%</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "cm_bad.xml", table_cm, caption="3-class confusion matrix.")
    hits = v14.scan_paper([p])
    ml_hits = [h for h in hits if h["rule"] == "multiclass_ml_metric_closure"]
    assert len(ml_hits) == 1
    assert "confusion_matrix_metric_mismatch" in ml_hits[0]["evidence"]["subchecks"]

    # Transposed orientation (rows=Predicted, cols=True) with consistent Recall MUST NOT flag!
    table_cm_ok = """
    <table>
      <thead>
        <tr><th>Predicted / Actual</th><th>Normal</th><th>Benign</th><th>Malignant</th><th>Recall</th></tr>
      </thead>
      <tbody>
        <tr><td>Normal</td><td>40</td><td>5</td><td>5</td><td>85.1%</td></tr>
        <tr><td>Benign</td><td>4</td><td>30</td><td>6</td><td>75.0%</td></tr>
        <tr><td>Malignant</td><td>3</td><td>5</td><td>32</td><td>74.4%</td></tr>
      </tbody>
    </table>
    """
    p_ok = _write_jats(tmp_path / "cm_ok.xml", table_cm_ok, caption="3-class confusion matrix.")
    assert v14.scan_paper([p_ok]) == []


def test_multiclass_macro_summary_and_jensen_bound(tmp_path: Path):
    # Per-class classification report with contradictory Macro avg row
    table_cr = """
    <table>
      <thead>
        <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr>
      </thead>
      <tbody>
        <tr><td>Normal</td><td>0.90</td><td>0.90</td><td>0.90</td><td>100</td></tr>
        <tr><td>Stage I</td><td>0.70</td><td>0.70</td><td>0.70</td><td>50</td></tr>
        <tr><td>Stage II</td><td>0.60</td><td>0.60</td><td>0.60</td><td>50</td></tr>
        <tr><td>Macro avg</td><td>0.85</td><td>0.85</td><td>0.85</td><td>200</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "cr_bad.xml", table_cr, caption="Per-class classification report.")
    hits = v14.scan_paper([p])
    ml_hits = [h for h in hits if h["rule"] == "multiclass_ml_metric_closure"]
    assert len(ml_hits) == 1
    assert "multiclass_macro_avg_mismatch" in ml_hits[0]["evidence"]["subchecks"]

    # Explicit Macro-Precision, Macro-Recall, Macro-F1 violating Jensen harmonic bound
    table_macro = """
    <table>
      <thead>
        <tr><th>Model</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro F1</th></tr>
      </thead>
      <tbody>
        <tr><td>ProposedNet</td><td>0.82</td><td>0.78</td><td>0.88</td></tr>
        <tr><td>BaselineNet</td><td>0.82</td><td>0.78</td><td>0.79</td></tr>
      </tbody>
    </table>
    """
    p2 = _write_jats(tmp_path / "macro_bad.xml", table_macro, caption="Multi-class benchmark.")
    hits2 = v14.scan_paper([p2])
    ml_hits2 = [h for h in hits2 if h["rule"] == "multiclass_ml_metric_closure"]
    assert len(ml_hits2) == 1
    assert "macro_f1_exceeds_harmonic_bound" in ml_hits2[0]["evidence"]["subchecks"]


def test_roc_auc_operating_point_bounds_and_pooled_guard(tmp_path: Path):
    # Sn=0.92, Sp=0.92 => min possible AUC = 0.8464. Reported AUC = 0.72 is impossible!
    # Sn=0.55, Sp=0.55 => max possible AUC = 0.55+0.55-0.3025 = 0.7975. Reported AUC = 0.94 is impossible!
    table_roc = """
    <table>
      <thead>
        <tr><th>Biomarker</th><th>AUROC</th><th>Sensitivity</th><th>Specificity</th></tr>
      </thead>
      <tbody>
        <tr><td>Model A</td><td>0.72</td><td>0.92</td><td>0.92</td></tr>
        <tr><td>Model B</td><td>0.94</td><td>0.55</td><td>0.55</td></tr>
        <tr><td>Model C</td><td>0.88</td><td>0.85</td><td>0.82</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "roc_bad.xml", table_roc, caption="Single-cohort binary diagnostic performance.")
    hits = v14.scan_paper([p])
    ml_hits = [h for h in hits if h["rule"] == "multiclass_ml_metric_closure"]
    assert len(ml_hits) == 1
    subs = set(ml_hits[0]["evidence"]["subchecks"])
    assert "roc_auc_below_sens_spec_lower_bound" in subs
    assert "roc_auc_above_sens_spec_upper_bound" in subs
    assert ml_hits[0]["evidence"]["n_failures"] == 2

    # Meta-analysis / macro-averaged caption MUST suppress single-curve ROC bound
    p_meta = _write_jats(tmp_path / "roc_meta.xml", table_roc, caption="Pooled meta-analysis bivariate summary.")
    assert v14.scan_paper([p_meta]) == []


# ---------------------------------------------------------------------------
# Regression tests for real-world FP classes discovered in 3,591-XML + 1,491-book sweep
# ---------------------------------------------------------------------------


def test_regression_q1_q4_questionnaire_and_factor_matrix_no_fp(tmp_path: Path):
    # Questionnaire columns Q1..Q4 must NOT be treated as quartiles (Q1, Q2=median, Q3)
    tbl_q = """
    <table>
      <thead>
        <tr><th>Reader</th><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>
      </thead>
      <tbody>
        <tr><td>R1</td><td>10.8%</td><td>87.5%</td><td>80.8%</td><td>91.0%</td></tr>
      </tbody>
    </table>
    """
    p1 = _write_jats(tmp_path / "q1_q4_cols.xml", tbl_q, caption="Questionnaire of AI assistance.")
    assert v14.scan_paper([p1]) == []

    # Rotated component matrix rows Q1..Q5 must NOT be treated as transposed quartiles
    tbl_f = """
    <table>
      <thead>
        <tr><th>Item</th><th>Factor 1</th><th>Factor 2</th></tr>
      </thead>
      <tbody>
        <tr><td>Q1</td><td>0.184</td><td>0.822</td></tr>
        <tr><td>Q2</td><td>0.706</td><td>0.341</td></tr>
        <tr><td>Q3</td><td>0.331</td><td>0.704</td></tr>
        <tr><td>Q4</td><td>0.768</td><td>0.234</td></tr>
      </tbody>
    </table>
    """
    p2 = _write_jats(tmp_path / "q1_q4_rows.xml", tbl_f, caption="Rotated component matrix.")
    assert v14.scan_paper([p2]) == []


def test_regression_distinct_variable_columns_and_midtable_subheader_no_fp(tmp_path: Path):
    # Separate clinical variables in adjacent columns must NEVER cross-check SD vs IQR
    tbl_vars = """
    <table>
      <thead>
        <tr><th>Trial</th><th>eGFR, Mean (SD)</th><th>UACR, Median (IQR)</th></tr>
      </thead>
      <tbody>
        <tr><td>DECLARE-TIMI 58</td><td>85 (16)</td><td>13.1 (6.0-43.6)</td></tr>
        <tr><td>CREDENCE</td><td>56 (18)</td><td>927 (463-1833)</td></tr>
      </tbody>
    </table>
    """
    p1 = _write_jats(tmp_path / "two_vars.xml", tbl_vars, caption="Trial baseline characteristics.")
    assert v14.scan_paper([p1]) == []

    # Mid-table subheader switching "Median (IQR)" -> "Mean (range)" must reset column format
    tbl_sub = """
    <table>
      <thead>
        <tr><th>Characteristic</th><th>Median (IQR)</th><th>SD</th></tr>
      </thead>
      <tbody>
        <tr><td>Age</td><td>50.0 (45.0-55.0)</td><td>7.2</td></tr>
        <tr><td></td><td>Mean (range)</td><td>SD</td></tr>
        <tr><td>Stress score</td><td>0.6 (0-4)</td><td>0.5</td></tr>
      </tbody>
    </table>
    """
    p2 = _write_jats(tmp_path / "midtable_sub.xml", tbl_sub, caption="Baseline characteristics (n = 13,714).")
    assert v14.scan_paper([p2]) == []


def test_regression_confusion_matrix_rowspan_overall_f1_no_fp(tmp_path: Path):
    # 3x3 confusion matrix where F1=0.53 spans all 3 rows (rowspan="3") as overall harmonic mean of macro P & R
    tbl_cm = """
    <table>
      <thead>
        <tr><th>Actual</th><th>Normal</th><th>Indeterminate</th><th>OA</th><th>Precision</th><th>Recall</th><th>Accuracy</th><th>F1 score</th></tr>
      </thead>
      <tbody>
        <tr><td>Normal</td><td>57</td><td>46</td><td>47</td><td>0.72</td><td>0.38</td><td rowspan="3">0.51</td><td rowspan="3">0.53</td></tr>
        <tr><td>Indeterminate</td><td>14</td><td>53</td><td>83</td><td>0.44</td><td>0.35</td></tr>
        <tr><td>OA</td><td>8</td><td>22</td><td>120</td><td>0.48</td><td>0.80</td></tr>
      </tbody>
    </table>
    """
    p = _write_jats(tmp_path / "cm_rowspan.xml", tbl_cm, caption="Confusion matrix and model performance.")
    assert v14.scan_paper([p]) == []


def test_regression_non_ipd_sheets_excluded_and_trailing_blank_cols_preserved(tmp_path: Path):
    rng = np.random.default_rng(99)
    # 1. GSEA / GO enrichment table -> must NOT trigger verbatim clones
    go_rows = []
    for i in range(40):
        es = round(float(rng.uniform(0.5, 0.95)), 6)
        nes = round(float(rng.uniform(1.2, 2.2)), 6)
        pv = round(float(rng.uniform(1e-5, 0.05)), 6)
        padj = round(pv * 10, 6)
        qv = round(pv * 9, 6)
        rk = int(rng.integers(50, 2000))
        row = ["BP", f"GO:{1000000 + i}", f"term {i}", 100 + (i % 5), es, nes, pv, padj, qv, rk]
        go_rows.append(row)
    # Duplicate 10 GO rows with distinct GO IDs (common for parent/child GO terms)
    for k in range(10):
        go_rows.append(["BP", f"GO:{2000000 + k}", f"child {k}", *go_rows[k][3:]])
    p_go = _write_xlsx(
        tmp_path / "gsea.xlsx",
        {"14_AMY_GO": (["ONTOLOGY", "ID", "Description", "setSize", "enrichmentScore", "NES", "pvalue", "p.adjust", "qvalue", "rank"], go_rows)},
    )
    assert v14.scan_paper([p_go]) == []

    # 2. Geospatial site-level environmental table -> must NOT trigger verbatim clones
    geo_rows = [
        [f"S{i}", 3950, 33.79, 99.68, 4.72, 2.01, 51.97, 19.0221, 6.998, 13.9]
        if i < 10
        else [f"S{i}", 3200 + i * 10, round(30 + i * 0.1, 3), round(95 + i * 0.1, 3), round(float(rng.uniform(1, 12)), 2),
              round(float(rng.uniform(1, 5)), 2), round(float(rng.uniform(20, 150)), 2), round(float(rng.uniform(5, 30)), 4),
              round(float(rng.uniform(5.5, 8.5)), 3), round(float(rng.uniform(5, 25)), 1)]
        for i in range(45)
    ]
    p_geo = _write_xlsx(
        tmp_path / "soil.xlsx",
        {"Sheet1": (["Sample_number", "altitude", "latitude", "longitude", "TN", "TP", "SOC", "SMC", "pH", "Max T"], geo_rows)},
    )
    assert v14.scan_paper([p_geo]) == []

    # 3. Real IPD clone sheet with phantom trailing empty Excel columns -> MUST still detect!
    headers = ["Patient_ID", "Age", "CRP", "Albumin", "Hemoglobin", "Ferritin", "Creatinine", "Lactate"] + [""] * 25
    base = [
        [
            f"P{i:03d}",
            round(float(rng.uniform(25, 80)), 2),
            round(float(rng.uniform(1, 50)), 2),
            round(float(rng.uniform(2.5, 5.2)), 2),
            round(float(rng.uniform(9.0, 16.5)), 2),
            round(float(rng.uniform(20, 400)), 2),
            round(float(rng.uniform(0.5, 3.0)), 2),
            round(float(rng.uniform(0.6, 5.0)), 2),
        ] + [None] * 25
        for i in range(50)
    ]
    for k in range(8):
        base.append([f"P_DUP_{k:03d}", *base[k][1:]])
    p_trailing = _write_xlsx(tmp_path / "ipd_trailing.xlsx", {"Cohort": (headers, base)})
    hits = v14.scan_paper([p_trailing])
    assert any(h["rule"] == "ipd_verbatim_patient_clones" for h in hits)

