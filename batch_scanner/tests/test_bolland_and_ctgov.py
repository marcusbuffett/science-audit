"""Unit tests for Bolland categorical+variance balance and v16 CT.gov reconciler."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kstest

from batch_scanner.detectors import clinical_omics_registry as reg
from scripts import run_v16_ctgov_reconciler as v16


def _build_rct_xml(
    *,
    title: str = "A Randomized Controlled Trial of Drug X vs Placebo",
    abstract: str = (
        "In this randomized controlled trial, 200 adult patients were randomly assigned "
        "in a 1:1 ratio to receive Drug X (n=100) or placebo (n=100)."
    ),
    methods: str = (
        "Eligible adult patients were randomly allocated 1:1 using a computer-generated "
        "randomization sequence into Drug X and placebo groups. Continuous data are "
        "presented as mean ± SD."
    ),
    results: str = "All 200 randomized participants were evaluated for the primary outcome.",
    headers: list[str] | None = None,
    rows: list[list[str]] | None = None,
    table_caption: str = "Table 1. Baseline demographic and clinical characteristics",
    table_foot: str = "Values are mean (SD) or n (%).",
) -> bytes:
    hdrs = headers or ["Characteristic", "Drug X (n=100)", "Placebo (n=100)"]
    body_rows = rows or []
    thead = "<tr>" + "".join(f"<th>{h}</th>" for h in hdrs) + "</tr>"
    tbody = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body_rows
    )
    xml = f"""<article article-type="research-article">
      <front>
        <article-meta>
          <article-id pub-id-type="pmcid">PMC9000001</article-id>
          <article-id pub-id-type="pmid">99000001</article-id>
          <title-group><article-title>{title}</article-title></title-group>
          <abstract><p>{abstract}</p></abstract>
        </article-meta>
      </front>
      <body>
        <sec sec-type="methods"><title>Methods</title><p>{methods}</p></sec>
        <sec sec-type="results">
          <title>Results</title>
          <p>{results}</p>
          <table-wrap>
            <label>Table 1</label>
            <caption><p>{table_caption}</p></caption>
            <table>
              <thead>{thead}</thead>
              <tbody>{tbody}</tbody>
            </table>
            <table-wrap-foot><p>{table_foot}</p></table-wrap-foot>
          </table-wrap>
        </sec>
      </body>
    </article>"""
    return xml.encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Exact Randomized Mid-p Null Calibration & Bolland Categorical Balance
# ---------------------------------------------------------------------------


def test_categorical_randomized_midp_is_uniform_under_null():
    """Exact randomized mid-p must follow Uniform(0,1) under hypergeometric null."""
    rng = np.random.default_rng(12345)
    ps_2x2 = []
    for _ in range(400):
        k1 = int(rng.hypergeometric(ngood=50, nbad=50, nsample=50))
        k2 = 50 - k1
        tbl = np.array([[k1, k2], [50 - k1, 50 - k2]], dtype=np.int64)
        res = reg._categorical_exact_p(tbl, rng)
        assert res is not None
        ps_2x2.append(res["p_rand"])
    ks = kstest(ps_2x2, "uniform")
    assert ks.pvalue > 0.05
    assert 0.44 < float(np.mean(ps_2x2)) < 0.56

    # 2 x 3 table via exact multivariate hypergeometric MC
    ps_2x3 = []
    for _ in range(150):
        r0 = rng.multivariate_hypergeometric([40, 40, 40], 45)
        r1 = np.array([40, 40, 40]) - r0
        tbl = np.vstack([r0, r1])
        res = reg._categorical_exact_p(tbl, rng, mc_draws=512)
        assert res is not None
        ps_2x3.append(res["p_rand"])
    assert kstest(ps_2x3, "uniform").pvalue > 0.02


def test_bolland_categorical_impossibly_similar_and_collapsing():
    """Fabricated identical categorical baseline table fires impossibly_similar;
    mutually exclusive complement pairs and multi-level blocks collapse to 1 df/var.
    """
    rows = [
        # Complement pair (should collapse to 1 test, NOT 2)
        ["Male, n (%)", "52 (52.0%)", "52 (52.0%)"],
        ["Female, n (%)", "48 (48.0%)", "48 (48.0%)"],
        # Multi-level block under section header (should collapse to 1 test, NOT 3)
        ["Race/ethnicity", "", ""],
        ["White", "60 (60.0%)", "60 (60.0%)"],
        ["Black", "25 (25.0%)", "25 (25.0%)"],
        ["Asian", "15 (15.0%)", "15 (15.0%)"],
        # Comorbidities (non-mutually-exclusive binary covariates)
        ["Comorbidities", "", ""],
        ["Hypertension", "44 (44.0%)", "44 (44.0%)"],
        ["Diabetes mellitus", "31 (31.0%)", "31 (31.0%)"],
        ["Current smoking", "28 (28.0%)", "28 (28.0%)"],
        ["Coronary artery disease", "22 (22.0%)", "22 (22.0%)"],
        ["Atrial fibrillation", "18 (18.0%)", "18 (18.0%)"],
        ["Chronic kidney disease", "16 (16.0%)", "16 (16.0%)"],
        ["Prior stroke", "14 (14.0%)", "14 (14.0%)"],
        ["Heart failure", "20 (20.0%)", "20 (20.0%)"],
        ["Statin use", "55 (55.0%)", "55 (55.0%)"],
        ["Aspirin use", "48 (48.0%)", "48 (48.0%)"],
    ]
    xml = _build_rct_xml(rows=rows)
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    bolland = [h for h in hits if h["rule"] == "rct_bolland_categorical_and_variance_balance"]
    assert len(bolland) == 1
    ev = bolland[0]["evidence"]
    assert "joint_baseline_balance" in ev["channels"]
    assert ev["joint_balance"]["direction"] == "impossibly_similar"
    # 1 (sex pair) + 1 (race 3-level block) + 10 binary = 12 total (NOT 15!)
    assert ev["joint_balance"]["k_categorical"] == 12
    assert ev["joint_balance"]["k_continuous"] == 0
    kinds = [v["kind"] for v in ev["categorical_variables"]]
    assert "categorical_binary_pair" in kinds
    assert "categorical_multilevel" in kinds


def test_bolland_categorical_impossibly_imbalanced():
    """Severely imbalanced categorical baseline table fires impossibly_imbalanced."""
    rows = [
        ["Male", "80 (80.0%)", "30 (30.0%)"],
        ["Hypertension", "75 (75.0%)", "25 (25.0%)"],
        ["Diabetes", "65 (65.0%)", "20 (20.0%)"],
        ["Current smoking", "60 (60.0%)", "15 (15.0%)"],
        ["Coronary disease", "55 (55.0%)", "15 (15.0%)"],
        ["Heart failure", "50 (50.0%)", "12 (12.0%)"],
        ["Prior stroke", "45 (45.0%)", "10 (10.0%)"],
        ["Atrial fibrillation", "48 (48.0%)", "14 (14.0%)"],
        ["Statin use", "78 (78.0%)", "28 (28.0%)"],
    ]
    xml = _build_rct_xml(rows=rows)
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    bolland = [h for h in hits if h["rule"] == "rct_bolland_categorical_and_variance_balance"]
    assert len(bolland) == 1
    ev = bolland[0]["evidence"]
    assert ev["joint_balance"]["direction"] == "impossibly_imbalanced"
    assert ev["joint_balance"]["stouffer"]["p_stouffer"] < 1e-4


def test_bolland_normal_randomized_table_not_flagged():
    """Realistic random variation across continuous + categorical rows must NOT trigger."""
    rows = [
        ["Age, years", "58.4 ± 10.2", "59.8 ± 11.4"],
        ["BMI, kg/m2", "27.1 ± 4.1", "26.4 ± 3.7"],
        ["Systolic BP, mmHg", "134.2 ± 15.8", "131.5 ± 14.2"],
        ["HbA1c, %", "7.4 ± 1.2", "7.2 ± 1.0"],
        ["LDL cholesterol, mg/dL", "112.5 ± 28.4", "118.1 ± 31.6"],
        ["Hemoglobin, g/dL", "13.8 ± 1.5", "13.5 ± 1.3"],
        ["Male", "53 (53.0%)", "46 (46.0%)"],
        ["Hypertension", "48 (48.0%)", "55 (55.0%)"],
        ["Diabetes", "29 (29.0%)", "34 (34.0%)"],
        ["Current smoking", "24 (24.0%)", "18 (18.0%)"],
    ]
    xml = _build_rct_xml(rows=rows)
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert hits == []


# ---------------------------------------------------------------------------
# 2. Variance-Ratio Anomaly (F-test G=2, Bartlett G=3, Skewed Guard)
# ---------------------------------------------------------------------------


def test_variance_ratio_cloned_identical_sds_detected_while_means_normal():
    """Realistic differing means with cloned identical SDs across 8 rows fires variance channel."""
    rows = [
        ["Age, years", "56.2 ± 10.45", "57.9 ± 10.45"],
        ["BMI, kg/m2", "27.8 ± 4.32", "26.9 ± 4.32"],
        ["Systolic BP, mmHg", "135.4 ± 14.68", "132.1 ± 14.68"],
        ["HbA1c, %", "7.45 ± 1.18", "7.21 ± 1.18"],
        ["LDL cholesterol, mg/dL", "114.2 ± 26.74", "119.6 ± 26.74"],
        ["Hemoglobin, g/dL", "13.82 ± 1.42", "13.54 ± 1.42"],
        ["Creatinine, mg/dL", "0.96 ± 0.24", "1.01 ± 0.24"],
        ["Heart rate, bpm", "74.3 ± 9.85", "76.1 ± 9.85"],
    ]
    xml = _build_rct_xml(rows=rows)
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    # Classic Carlisle (means only) should NOT fire because means vary realistically!
    assert not any(h["rule"] == "rct_carlisle_stouffer_randomization" for h in hits)
    bolland = [h for h in hits if h["rule"] == "rct_bolland_categorical_and_variance_balance"]
    assert len(bolland) == 1
    ev = bolland[0]["evidence"]
    assert "variance_ratio_balance" in ev["channels"]
    assert ev["variance_balance"]["test"] == "f_test"
    assert ev["variance_balance"]["direction"] == "impossibly_similar"
    assert ev["variance_balance"]["k_variance"] == 8


def test_variance_ratio_bartlett_three_arms_cloned_sds():
    """Three-arm RCT with cloned identical SDs triggers Bartlett variance-ratio anomaly."""
    headers = ["Characteristic", "Low dose (n=80)", "High dose (n=80)", "Placebo (n=80)"]
    rows = [
        ["Age, years", "55.1 ± 9.42", "56.8 ± 9.42", "54.3 ± 9.42"],
        ["BMI, kg/m2", "26.4 ± 3.85", "27.3 ± 3.85", "26.9 ± 3.85"],
        ["Systolic BP, mmHg", "131.2 ± 13.54", "134.8 ± 13.54", "132.5 ± 13.54"],
        ["HbA1c, %", "7.12 ± 1.05", "7.38 ± 1.05", "7.25 ± 1.05"],
        ["LDL cholesterol, mg/dL", "110.4 ± 24.16", "116.2 ± 24.16", "113.8 ± 24.16"],
        ["Hemoglobin, g/dL", "13.91 ± 1.36", "13.62 ± 1.36", "13.78 ± 1.36"],
        ["Heart rate, bpm", "72.4 ± 8.74", "74.9 ± 8.74", "73.1 ± 8.74"],
    ]
    xml = _build_rct_xml(
        abstract="In this three-arm randomized controlled trial, 240 adult patients were randomly assigned to Low dose, High dose, or Placebo.",
        headers=headers,
        rows=rows,
    )
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    bolland = [h for h in hits if h["rule"] == "rct_bolland_categorical_and_variance_balance"]
    assert len(bolland) == 1
    assert bolland[0]["evidence"]["variance_balance"]["test"] == "bartlett"
    assert bolland[0]["evidence"]["variance_balance"]["direction"] == "impossibly_similar"


def test_variance_ratio_divergence_excludes_skewed_biomarkers():
    """Obviously skewed biomarkers (CRP, LOS, viral load, ferritin, etc.) are excluded
    from the p_var -> 0 divergence tail, while Gaussian covariates with extreme SD
    divergence ARE caught.
    """
    skewed_rows = [
        ["C-reactive protein (CRP), mg/L", "18.4 ± 32.1", "19.1 ± 9.2"],
        ["Length of stay (LOS), days", "8.2 ± 12.5", "7.9 ± 3.1"],
        ["Viral load, RNA copies/mL", "450.0 ± 890.0", "420.0 ± 180.0"],
        ["Serum ferritin, ng/mL", "210.0 ± 380.0", "195.0 ± 75.0"],
        ["Triglycerides, mg/dL", "165.0 ± 210.0", "158.0 ± 55.0"],
        ["D-dimer, ng/mL", "620.0 ± 980.0", "590.0 ± 210.0"],
        ["Interleukin-6 (IL-6), pg/mL", "22.5 ± 41.2", "21.8 ± 10.4"],
    ]
    xml_skewed = _build_rct_xml(rows=skewed_rows)
    hits_skewed = reg.scan_xml_bytes(xml_skewed, enable_ctgov=False, enable_geo=False)
    assert not any(
        h["rule"] == "rct_bolland_categorical_and_variance_balance" for h in hits_skewed
    )

    gaussian_divergent_rows = [
        ["Age, years", "58.2 ± 10.2", "58.6 ± 3.1"],
        ["BMI, kg/m2", "27.4 ± 4.8", "27.1 ± 1.5"],
        ["Systolic BP, mmHg", "134.5 ± 16.4", "133.9 ± 5.2"],
        ["HbA1c, %", "7.4 ± 1.3", "7.3 ± 0.4"],
        ["LDL cholesterol, mg/dL", "115.2 ± 28.6", "114.8 ± 9.1"],
        ["Hemoglobin, g/dL", "13.8 ± 1.8", "13.7 ± 0.5"],
        ["Heart rate, bpm", "74.2 ± 11.4", "74.6 ± 3.6"],
    ]
    xml_gauss = _build_rct_xml(rows=gaussian_divergent_rows)
    hits_gauss = reg.scan_xml_bytes(xml_gauss, enable_ctgov=False, enable_geo=False)
    bolland = [h for h in hits_gauss if h["rule"] == "rct_bolland_categorical_and_variance_balance"]
    assert len(bolland) == 1
    assert bolland[0]["evidence"]["variance_balance"]["direction"] == "impossibly_imbalanced"


# ---------------------------------------------------------------------------
# 3. Targeted Stratification Stripping & Survival + scan_paper()
# ---------------------------------------------------------------------------


def test_stratified_rct_strips_only_named_factors_and_survives():
    """Stratified RCT drops named covariates (age, sex) and audits the remaining covariates."""
    methods = (
        "Adult patients were randomly assigned 1:1 using a computer-generated sequence "
        "stratified by age, sex, and study center into Drug X or placebo groups. "
        "Continuous variables are summarized as mean ± SD."
    )
    rows = [
        # Stratified covariates — MUST be stripped!
        ["Age, years", "60.0 ± 10.0", "60.0 ± 10.0"],
        ["Male sex", "50 (50.0%)", "50 (50.0%)"],
        # Non-stratified covariates — fabricated identical values!
        ["BMI, kg/m2", "27.42 ± 3.85", "27.42 ± 3.85"],
        ["Systolic BP, mmHg", "134.20 ± 14.12", "134.20 ± 14.12"],
        ["HbA1c, %", "7.35 ± 1.14", "7.35 ± 1.14"],
        ["LDL cholesterol, mg/dL", "115.40 ± 25.60", "115.40 ± 25.60"],
        ["Hemoglobin, g/dL", "13.80 ± 1.45", "13.80 ± 1.45"],
        ["Creatinine, mg/dL", "0.98 ± 0.22", "0.98 ± 0.22"],
        ["Heart rate, bpm", "74.50 ± 9.60", "74.50 ± 9.60"],
        ["Hypertension", "46 (46.0%)", "46 (46.0%)"],
        ["Diabetes mellitus", "32 (32.0%)", "32 (32.0%)"],
        ["Current smoking", "25 (25.0%)", "25 (25.0%)"],
    ]
    xml = _build_rct_xml(methods=methods, rows=rows)
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    # Legacy Carlisle still vetoes stratified RCTs (backward compatibility)
    assert not any(h["rule"] == "rct_carlisle_stouffer_randomization" for h in hits)
    bolland = [h for h in hits if h["rule"] == "rct_bolland_categorical_and_variance_balance"]
    assert len(bolland) == 1
    ev = bolland[0]["evidence"]
    assert ev["stratified_rct"] is True
    dropped_lower = " ".join(ev["dropped_stratified_rows"]).lower()
    assert "age" in dropped_lower
    assert "male" in dropped_lower
    assert "joint_baseline_balance" in ev["channels"]
    assert "variance_ratio_balance" in ev["channels"]


def test_minimization_and_crossover_still_vetoed():
    """Minimization and crossover designs must remain strictly vetoed."""
    rows = [
        ["Age, years", "60.00 ± 10.00", "60.00 ± 10.00"],
        ["BMI, kg/m2", "27.40 ± 3.85", "27.40 ± 3.85"],
        ["Systolic BP, mmHg", "134.20 ± 14.12", "134.20 ± 14.12"],
        ["HbA1c, %", "7.35 ± 1.14", "7.35 ± 1.14"],
        ["LDL cholesterol, mg/dL", "115.40 ± 25.60", "115.40 ± 25.60"],
        ["Hemoglobin, g/dL", "13.80 ± 1.45", "13.80 ± 1.45"],
        ["Creatinine, mg/dL", "0.98 ± 0.22", "0.98 ± 0.22"],
        ["Heart rate, bpm", "74.50 ± 9.60", "74.50 ± 9.60"],
    ]
    xml_min = _build_rct_xml(
        methods="Patients were randomly assigned using Pocock and Simon minimization into two arms.",
        rows=rows,
    )
    assert reg.scan_xml_bytes(xml_min, enable_ctgov=False, enable_geo=False) == []

    xml_xo = _build_rct_xml(
        abstract="In this randomized crossover trial, 200 adult patients received Drug X and placebo.",
        rows=rows,
    )
    assert reg.scan_xml_bytes(xml_xo, enable_ctgov=False, enable_geo=False) == []


def test_xml_column_split_bug_repaired_pmc3174102_regression():
    """PMC3174102 regression: leading digit '1' spilled into previous <td>
    ('95.5 (29.4) 1' | '02.6 (25.8)' and '126.2 (13.1) 1' | '27.1 (13.9)')
    must be repaired cleanly with ZERO false positives.
    """
    headers = [
        "Characteristic",
        "Total (n=262)",
        "Arm A (n=41)",
        "Arm B (n=73)",
        "Arm C (n=72)",
        "Arm D (n=76)",
    ]
    rows = [
        ["Low-density lipoprotein", "95.5 (29.4) 1", "02.6 (25.8)", "94.1 (30.4)", "92.5 (28.3)", "95.9 (31.1)"],
        ["Systolic blood pressure", "126.2 (13.1) 1", "27.1 (13.9)", "124.1 (12.5)", "124.4 (12.5)", "129.4 (13.5)"],
        ["Age, years", "55.2 (9.8)", "54.1 (9.5)", "56.0 (10.1)", "55.4 (9.2)", "54.9 (10.3)"],
        ["BMI, kg/m2", "29.1 (4.6)", "28.8 (4.2)", "29.5 (4.8)", "28.9 (4.5)", "29.2 (4.9)"],
        ["HbA1c, %", "7.3 (1.1)", "7.2 (1.0)", "7.4 (1.2)", "7.3 (1.1)", "7.2 (1.0)"],
        ["Hemoglobin, g/dL", "13.7 (1.4)", "13.5 (1.3)", "13.8 (1.5)", "13.7 (1.4)", "13.9 (1.3)"],
        ["Creatinine, mg/dL", "0.95 (0.21)", "0.93 (0.20)", "0.97 (0.22)", "0.94 (0.21)", "0.96 (0.19)"],
        ["Heart rate, bpm", "73.2 (9.4)", "72.5 (8.9)", "74.1 (9.7)", "72.8 (9.2)", "73.4 (9.6)"],
    ]
    xml = _build_rct_xml(
        abstract="In this randomized controlled trial, 262 adult patients were randomly assigned to 4 groups.",
        headers=headers,
        rows=rows,
        table_foot="Data are mean (SD).",
    )
    hits = reg.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert hits == []


def test_scan_paper_emits_both_carlisle_and_bolland(tmp_path: Path):
    """scan_paper() emits both rct_carlisle_stouffer_randomization and
    rct_bolland_categorical_and_variance_balance cleanly.
    """
    rows = [
        ["Age, years", "60.00 ± 10.00", "60.00 ± 10.00"],
        ["BMI, kg/m2", "27.40 ± 3.85", "27.40 ± 3.85"],
        ["Systolic BP, mmHg", "134.20 ± 14.12", "134.20 ± 14.12"],
        ["HbA1c, %", "7.35 ± 1.14", "7.35 ± 1.14"],
        ["LDL cholesterol, mg/dL", "115.40 ± 25.60", "115.40 ± 25.60"],
        ["Hemoglobin, g/dL", "13.80 ± 1.45", "13.80 ± 1.45"],
        ["Creatinine, mg/dL", "0.98 ± 0.22", "0.98 ± 0.22"],
        ["Heart rate, bpm", "74.50 ± 9.60", "74.50 ± 9.60"],
    ]
    xml_path = tmp_path / "trial.xml"
    xml_path.write_bytes(_build_rct_xml(rows=rows))
    hits = reg.scan_paper(xml_path)
    rules = {h["rule"] for h in hits}
    assert "rct_carlisle_stouffer_randomization" in rules
    assert "rct_bolland_categorical_and_variance_balance" in rules


# ---------------------------------------------------------------------------
# 4. v16 CT.gov Reconciler: Space Thousands Separator, Prospective Reg & Flips
# ---------------------------------------------------------------------------


def _sample_ctgov_study(
    *,
    nct_id: str = "NCT01234567",
    submit_date: str = "2018-01-10",
    start_date: str = "2018-02-01",
    primary_comp_date: str = "2020-06-01",
    enrollment: int = 400,
    flow_started: tuple[int, int] = (200, 200),
    p_value: str = "0.42",
    param_type: str = "Hazard Ratio (HR)",
    param_value: str = "1.04",
    ci_lo: str = "0.88",
    ci_hi: str = "1.23",
    outcome_title: str = "All-cause mortality at 12 months",
    time_frame: str = "12 months",
    refs: list[dict] | None = None,
) -> dict:
    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": nct_id,
                "briefTitle": "Drug X vs Placebo for Cardiovascular Survival",
            },
            "statusModule": {
                "overallStatus": "COMPLETED",
                "studyFirstSubmitDate": submit_date,
                "startDateStruct": {"date": start_date, "type": "ACTUAL"},
                "primaryCompletionDateStruct": {"date": primary_comp_date, "type": "ACTUAL"},
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": ["PHASE3"],
                "enrollmentInfo": {"count": enrollment, "type": "ACTUAL"},
            },
            "referencesModule": {
                "references": refs
                if refs is not None
                else [{"pmid": "99000001", "type": "RESULT"}]
            },
        },
        "resultsSection": {
            "participantFlowModule": {
                "groups": [
                    {"id": "FG000", "title": "Drug X"},
                    {"id": "FG001", "title": "Placebo"},
                ],
                "periods": [
                    {
                        "title": "Overall Study",
                        "milestones": [
                            {
                                "type": "STARTED",
                                "achievements": [
                                    {"groupId": "FG000", "numSubjects": str(flow_started[0])},
                                    {"groupId": "FG001", "numSubjects": str(flow_started[1])},
                                ],
                            }
                        ],
                    }
                ],
            },
            "outcomeMeasuresModule": {
                "outcomeMeasures": [
                    {
                        "type": "PRIMARY",
                        "title": outcome_title,
                        "timeFrame": time_frame,
                        "groups": [
                            {"id": "OG000", "title": "Drug X"},
                            {"id": "OG001", "title": "Placebo"},
                        ],
                        "analyses": [
                            {
                                "pValue": p_value,
                                "statisticalMethod": "Log Rank",
                                "paramType": param_type,
                                "paramValue": param_value,
                                "ciPctValue": "95",
                                "ciNumSides": "TWO_SIDED",
                                "ciLowerLimit": ci_lo,
                                "ciUpperLimit": ci_hi,
                            }
                        ],
                    }
                ]
            },
        },
    }


def _sample_article(
    *,
    title: str = "Effect of Drug X on Mortality in Adults: A Randomized Clinical Trial",
    abstract: str = "",
    methods: str = "",
    results: str = "",
    registration_section: str = "",
) -> dict:
    return {
        "pmcid": "PMC9000001",
        "pmid": "99000001",
        "doi": "10.1000/test.001",
        "title": title,
        "journal": "Test Med J",
        "kind": "research-article",
        "abstract": abstract,
        "metadata": "",
        "tables": "",
        "data_availability": "",
        "registration_section": registration_section,
        "methods": methods,
        "results": results,
        "other": "",
        "excluded": "",
    }


def test_space_thousands_separator_parsing_and_pmc7255888_regression():
    """Space thousands-separator '12 546' parses as 12546 (NOT 546) and never false-positives."""
    assert reg.parse_int_count("12 546") == 12546
    assert reg.parse_int_count("12\u2009546") == 12546
    assert reg.parse_int_count("1 234 567") == 1234567

    study = _sample_ctgov_study(
        nct_id="NCT00501059",
        enrollment=12546,
        flow_started=(6273, 6273),
    )
    article = _sample_article(
        abstract="A total of 12 546 patients were randomized to Drug X or placebo.",
        results="Overall, 12\u2009546 participants underwent randomization.",
    )
    assert v16.check_posted_result_flip(article, study) is None

    # Also verify non-thousands phrases like "phase 2 546 patients" are NOT merged to 2546
    primary, _ = v16._extract_cohort_counts_from_text(
        "In phase 2 546 patients were enrolled in the study."
    )
    assert all(val != 2546 for val, _ in primary)


def test_false_prospective_registration_after_completion_and_over_180d():
    """Explicit prospective registration claim contradicted by CT.gov dates is flagged,
    while conservative YYYY-MM precision boundaries and alternative registries are respected.
    """
    # 1. Submitted strictly after primary completion
    study_after_comp = _sample_ctgov_study(
        start_date="2018-01",
        primary_comp_date="2019-06",
        submit_date="2019-08-15",
    )
    art = _sample_article(
        methods="This trial was prospectively registered at ClinicalTrials.gov (NCT01234567).",
    )
    res = v16.check_false_prospective_registration(art, study_after_comp)
    assert res is not None
    assert res["after_primary_completion"] is True
    assert res["subcheck"] == "submitted_after_primary_completion"

    # 2. Submitted >180 days after start (even conservatively from end of YYYY-MM start month)
    study_over_180 = _sample_ctgov_study(
        start_date="2018-01",  # conservative latest = 2018-01-31
        primary_comp_date="2020-12",
        submit_date="2018-09-10",  # +222 days after 2018-01-31
    )
    art_prior = _sample_article(
        registration_section="The protocol was registered prior to patient enrollment (NCT01234567).",
    )
    res2 = v16.check_false_prospective_registration(art_prior, study_over_180)
    assert res2 is not None
    assert res2["over_180d_after_start"] is True
    assert res2["days_after_start_conservative"] == (date(2018, 9, 10) - date(2018, 1, 31)).days

    # 3. Conservative YYYY-MM boundary: 2018-01 -> 2018-07-20 is 200d from Jan 1 but 170d from Jan 31 -> NOT flagged!
    study_boundary = _sample_ctgov_study(
        start_date="2018-01",
        primary_comp_date="2020-12",
        submit_date="2018-07-20",
    )
    assert v16.check_false_prospective_registration(art, study_boundary) is None

    # 4. Disclosed retrospective registration or another primary registry (ISRCTN) -> NOT flagged!
    art_retro = _sample_article(
        methods="Although intended to be prospectively registered, this trial was retrospectively registered.",
    )
    assert v16.check_false_prospective_registration(art_retro, study_after_comp) is None

    art_isrctn = _sample_article(
        methods="The trial was prospectively registered (ISRCTN12345678) and cross-listed on NCT01234567.",
    )
    assert v16.check_false_prospective_registration(art_isrctn, study_after_comp) is None


def test_posted_result_flip_pvalue_ci_and_enrollment():
    """Stark p-value flip, disjoint 95% CI, and >2x unexplained enrollment mismatch fire cleanly."""
    # 1. Stark p-value flip: CT.gov p=0.42 vs paper p=0.008
    study = _sample_ctgov_study(p_value="0.42")
    art_pflip = _sample_article(
        abstract="A total of 400 patients were randomized. The primary outcome of all-cause mortality at 12 months was significantly lower with Drug X (p = 0.008).",
    )
    hits = v16.reconcile_article_with_study(art_pflip, study)
    assert len(hits) == 1
    assert hits[0]["rule"] == "ctgov_posted_result_flip"
    assert "outcome_p_value_flip" in hits[0]["evidence"]["subchecks"]

    # Model-assumption diagnostic p-value (PMC7953459 COVACTA regression) must NOT trigger!
    art_assumption = _sample_article(
        results=(
            "The prespecified point estimate of the treatment effect for the primary outcome "
            "was an odds ratio; the assumption of proportional odds was not met for this "
            "analysis (P=0.0005 for trial group)."
        ),
    )
    assert v16.check_posted_result_flip(art_assumption, study) is None

    # 2. Disjoint 95% CI: CT.gov HR 1.04 (0.88-1.23) vs paper HR 0.62 (0.48-0.80)
    art_ci = _sample_article(
        abstract="A total of 400 patients were randomized. For the primary outcome of all-cause mortality at 12 months, hazard ratio was 0.62 (95% CI 0.48 to 0.80).",
    )
    res_ci = v16.check_posted_result_flip(art_ci, study)
    assert res_ci is not None
    assert "outcome_effect_ci_contradiction" in res_ci["subchecks"]

    # Inverted arm ratio (1 / 1.04 = 0.96, 95% CI 0.81 to 1.14) must NOT trigger!
    art_inv = _sample_article(
        abstract="A total of 400 patients were randomized. For the primary outcome of all-cause mortality at 12 months, hazard ratio was 0.96 (95% CI 0.81 to 1.14).",
    )
    assert v16.check_posted_result_flip(art_inv, study) is None

    # 3. >2x enrollment discrepancy NOT explained by registered-vs-analyzed subset
    study_big = _sample_ctgov_study(enrollment=800, flow_started=(400, 400))
    art_small = _sample_article(
        abstract="A total of 250 patients were randomized to Drug X or placebo.",
    )
    res_enr = v16.check_posted_result_flip(art_small, study_big)
    assert res_enr is not None
    assert "enrollment_2x_mismatch" in res_enr["subchecks"]

    # Registered-vs-randomized subset (PMC5124485 pattern): 707 registered, 250 randomized vs CT.gov 709 -> NOT flagged!
    study_reg = _sample_ctgov_study(enrollment=709, flow_started=(355, 354))
    art_subset = _sample_article(
        abstract="A total of 707 patients were registered, and 250 patients were randomized after run-in.",
    )
    assert v16.check_posted_result_flip(art_subset, study_reg) is None


def test_build_ctgov_indexes_filters_to_result_and_derived_only():
    """Deterministic PMID index must only include RESULT and DERIVED references, never BACKGROUND."""
    s = _sample_ctgov_study(
        nct_id="NCT09999999",
        refs=[
            {"pmid": "11111111", "type": "BACKGROUND"},
            {"pmid": "22222222", "type": "RESULT"},
            {"pmid": "33333333", "type": "DERIVED"},
        ],
    )
    nct_map, pmid_map = v16.build_ctgov_indexes([s])
    assert "NCT09999999" in nct_map
    assert "11111111" not in pmid_map
    assert pmid_map["22222222"] == [("NCT09999999", "RESULT")]
    assert pmid_map["33333333"] == [("NCT09999999", "DERIVED")]
