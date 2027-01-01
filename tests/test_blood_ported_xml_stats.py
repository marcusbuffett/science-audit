from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOOD_DIR = REPO_ROOT / "blood_scanner"


def _ensure_blood_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_bin = os.environ.get("BLOOD_SCANNER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    existing = BLOOD_DIR / "blood_scanner"
    if existing.is_file():
        return existing
    blood_cli = (
        shutil.which("blood")
        or "/home/marcus/.blood/toolchains/v0.0.26/blood"
        or str(Path.home() / ".blood" / "bin" / "blood")
    )
    if not Path(blood_cli).is_file():
        pytest.skip("blood compiler not installed")
    out_dir = tmp_path_factory.mktemp("blood_bin")
    out_bin = out_dir / "blood_scanner"
    env = dict(os.environ)
    env.setdefault("BLOOD_CPU", "native")
    subprocess.run(
        [blood_cli, "build", "--release", "-o", str(out_bin)],
        cwd=str(BLOOD_DIR),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return out_bin


@pytest.fixture(scope="module")
def blood_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ensure_blood_binary(tmp_path_factory)


def _table(rows: list[list[str]], caption: str = "", head_rows: int = 1) -> str:
    parts = ["<table-wrap>"]
    if caption:
        parts.append(f"<caption><p>{caption}</p></caption>")
    parts.append("<table>")
    if head_rows > 0:
        parts.append("<thead>")
        for r in rows[:head_rows]:
            cells = "".join(f"<th>{c}</th>" for c in r)
            parts.append(f"<tr>{cells}</tr>")
        parts.append("</thead>")
    parts.append("<tbody>")
    for r in rows[head_rows:]:
        cells = "".join(f"<td>{c}</td>" for c in r)
        parts.append(f"<tr>{cells}</tr>")
    parts.append("</tbody></table></table-wrap>")
    return "".join(parts)


def _scan_xml(blood_bin: Path, tmp_path: Path, body: str, name: str = "paper.xml") -> list[dict]:
    paper_dir = tmp_path / name.removesuffix(".xml")
    paper_dir.mkdir(parents=True, exist_ok=True)
    xml_path = paper_dir / name
    xml_path.write_text(f"<article><body>{body}</body></article>", encoding="utf-8")
    proc = subprocess.run(
        [str(blood_bin), "scan-paper", str(paper_dir), "--mode", "xml"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    return payload.get("hits", [])


def _by_rule(hits: list[dict], rule: str) -> list[dict]:
    return [h for h in hits if h["rule"] == rule]


# ---------------------------------------------------------------------------
# 1. arm_sum_mismatch (batch_v7/arm_sum_mismatch)
# ---------------------------------------------------------------------------


def test_arm_sum_mismatch_tps(blood_bin: Path, tmp_path: Path) -> None:
    sex_over = _table(
        [
            ["Characteristic", "Placebo (n = 100)", "Drug (n = 100)"],
            ["Sex, n (%)", "", ""],
            ["Male<sup>a</sup>", "60<sup>1</sup> (60.0%)", "48 (48.0%)"],
            ["Female", "55 (55.0%)", "52 (52.0%)"],
        ],
        caption="Table 1. Baseline demographics",
    )
    hits = _scan_xml(blood_bin, tmp_path, sex_over, "arm_sex_over.xml")
    arm_hits = _by_rule(hits, "arm_sum_mismatch")
    assert len(arm_hits) == 1
    assert arm_hits[0]["scanner_name"] == "batch_v7/arm_sum_mismatch"

    sex_shortfall = _table(
        [
            ["Characteristic", "Arm A (n = 100)"],
            ["Male", "40 (40.0%)"],
            ["Female", "40 (40.0%)"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, sex_shortfall, "arm_sex_short.xml"), "arm_sum_mismatch")

    stage_over = (
        "<table-wrap><table><thead><tr><th>Factor</th><th>Cohort (n = 100)</th></tr></thead>"
        "<tbody><tr><td colspan=\"2\">Tumor stage</td></tr>"
        "<tr><td>Stage I</td><td>30 (30.0%)</td></tr>"
        "<tr><td>Stage II</td><td>35 (35.0%)</td></tr>"
        "<tr><td>Stage III</td><td>25 (25.0%)</td></tr>"
        "<tr><td>Stage IV</td><td>20 (20.0%)</td></tr>"
        "</tbody></table></table-wrap>"
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, stage_over, "arm_stage.xml"), "arm_sum_mismatch")

    age_bins = _table(
        [
            ["Variable", "Control (n = 100)"],
            ["Age group, years", ""],
            ["&lt;40", "20"],
            ["40-59", "30"],
            ["≥60", "25"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, age_bins, "arm_age.xml"), "arm_sum_mismatch")

    horizontal = _table(
        [
            ["Measure", "Total cohort n = 232 (%)", "HIV n = 88 (%)", "ESLD n = 25 (%)", "HIVNE n = 119 (%)"],
            ["90-d mortality (%)", "72 (31.0%)", "12 (13.6%)", "20 (80.0%)", "27 (22.7%)"],
        ],
        caption="Table 1. Clinical outcomes",
    )
    horiz_hits = _by_rule(_scan_xml(blood_bin, tmp_path, horizontal, "arm_horiz.xml"), "arm_sum_mismatch")
    assert len(horiz_hits) == 1
    assert horiz_hits[0]["scanner_name"] == "batch_v7/arm_sum_mismatch"


def test_arm_sum_mismatch_fps(blood_bin: Path, tmp_path: Path) -> None:
    comorbidities = _table(
        [
            ["Comorbidity", "Cohort (n = 100)"],
            ["Diabetes", "55 (55.0%)"],
            ["Hypertension", "72 (72.0%)"],
            ["Asthma", "30 (30.0%)"],
            ["COPD", "25 (25.0%)"],
        ],
        caption="Table 1. Baseline comorbidities",
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, comorbidities, "fp_comorb.xml"), "arm_sum_mismatch")

    with_missing = _table(
        [
            ["Factor", "Cohort (n = 100)"],
            ["Stage I", "30 (30.0%)"],
            ["Stage II", "30 (30.0%)"],
            ["Stage III", "20 (20.0%)"],
            ["Unknown", "10 (10.0%)"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, with_missing, "fp_missing.xml"), "arm_sum_mismatch")

    small_gap = _table(
        [
            ["Sex", "Arm A (n = 100)", "Arm B (n = 100)"],
            ["Male", "49 (49.0%)", "51 (51.0%)"],
            ["Female", "49 (49.0%)", "51 (51.0%)"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, small_gap, "fp_small_gap.xml"), "arm_sum_mismatch")

    tiny_pct_large_n = _table(
        [
            ["Measure", "Total (n = 347,784)", "Hip (n = 208,102)", "Other site (n = 139,682)"],
            ["Blood tests, n (%)", "262,310 (75.4%)", "155,971 (74.9%)", "106,321 (76.1%)"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, tiny_pct_large_n, "fp_large_n.xml"), "arm_sum_mismatch")

    available_case = _table(
        [
            ["Characteristic", "Arm A (n = 100)"],
            ["Male", "45 (50.0%)"],
            ["Female", "45 (50.0%)"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, available_case, "fp_avail.xml"), "arm_sum_mismatch")

    subtotal_col = _table(
        [
            ["Measure", "Total", "Placebo", "Dose 50", "Dose 100", "Dose combined"],
            ["Patients randomized, no.", "400", "100", "150", "150", "300"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, subtotal_col, "fp_subtotal.xml"), "arm_sum_mismatch")

    crossover = _table(
        [
            ["Event", "All patients when on drug (n = 55)", "Placebo (n = 27)", "Drug (n = 28)"],
            ["Drug-related TEAEs, n (%)", "47 (85.5%)", "14 (51.9%)", "21 (75.0%)"],
        ],
        caption="Table 2. Adverse events during 2-week inpatient and open-label extension",
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, crossover, "fp_cross.xml"), "arm_sum_mismatch")

    clean_exact = _table(
        [
            ["Characteristic", "Total (n = 200)", "Arm A (n = 100)", "Arm B (n = 100)"],
            ["Male, n (%)", "96 (48.0%)", "48 (48.0%)", "48 (48.0%)"],
            ["Female, n (%)", "104 (52.0%)", "52 (52.0%)", "52 (52.0%)"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, clean_exact, "fp_clean.xml"), "arm_sum_mismatch")


# ---------------------------------------------------------------------------
# 2. prevalence (batch_v3/prevalence)
# ---------------------------------------------------------------------------


def test_prevalence_tps(blood_bin: Path, tmp_path: Path) -> None:
    four_metric = _table(
        [
            ["Model", "N", "Sensitivity (%)", "Specificity (%)", "PPV (%)", "NPV (%)"],
            ["Index test<sup>a</sup>", "200", "80.0<sup>1</sup>", "90.0", "30.0", "82.0"],
        ],
        caption="Table 2. Diagnostic accuracy",
    )
    hits = _scan_xml(blood_bin, tmp_path, four_metric, "prev_4m.xml")
    phits = _by_rule(hits, "prevalence")
    assert len(phits) == 1
    assert phits[0]["scanner_name"] == "batch_v3/prevalence"

    fold_label_tp = _table(
        [
            ["Marker", "AUC", "Sensitivity (%)", "Specificity (%)", "PPV (%)", "NPV (%)"],
            ["HOTTIP (9.2165-fold)", "0.879", "82.253", "77.465", "79.856", "48.921"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, fold_label_tp, "prev_fold.xml"), "prevalence")

    explicit_prev = _table(
        [
            ["Test", "N", "Prevalence (%)", "Sensitivity (%)", "Specificity (%)", "PPV (%)"],
            ["ELISA", "250", "20.0", "80.0", "90.0", "30.0"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, explicit_prev, "prev_col.xml"), "prevalence")

    cases_n_prev = _table(
        [
            ["Test", "N", "Positive", "Sensitivity (%)", "Specificity (%)", "NPV (%)"],
            ["PCR", "200", "40", "80.0", "90.0", "70.0"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, cases_n_prev, "prev_cases.xml"), "prevalence")


def test_prevalence_fps(blood_bin: Path, tmp_path: Path) -> None:
    consistent = _table(
        [
            ["Model", "N", "Sensitivity (%)", "Specificity (%)", "PPV (%)", "NPV (%)"],
            ["Good", "200", "80.0", "90.0", "88.9", "81.8"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, consistent, "prev_ok.xml"), "prevalence")

    small_n = _table(
        [
            ["Model", "N", "Sensitivity (%)", "Specificity (%)", "PPV (%)", "NPV (%)"],
            ["Tiny cohort", "15", "80.0", "90.0", "30.0", "82.0"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, small_n, "prev_small_n.xml"), "prevalence")

    trailing_zero_rounding = _table(
        [
            ["Cutoff", "Sensitivity (%)", "Specificity (%)", "PPV (%)", "NPV (%)"],
            ["4", "80.00", "59.32", "29.40", "93.30"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, trailing_zero_rounding, "prev_round.xml"), "prevalence")

    tiny_margin = _table(
        [
            ["Model", "Sensitivity", "Specificity", "PPV", "NPV"],
            ["ASRD+RH", "0.499", "0.719", "0.223", "0.900"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, tiny_margin, "prev_margin.xml"), "prevalence")

    averaged_cv = _table(
        [
            ["Fold", "Sensitivity", "Specificity", "PPV", "NPV"],
            ["Average", "0.9706", "0.9117", "0.8328", "0.9839"],
        ],
        caption="Table 3. 5-fold cross-validation results",
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, averaged_cv, "prev_cv.xml"), "prevalence")

    hypothetical = _table(
        [
            ["Test", "N", "Prevalence (%)", "Sensitivity (%)", "Specificity (%)", "PPV (%)"],
            ["Screening", "250", "20.0", "80.0", "90.0", "30.0"],
        ],
        caption="Table 4. Diagnostic performance at hypothetical prevalence",
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, hypothetical, "prev_hyp.xml"), "prevalence")

    ambiguous_pct = _table(
        [
            ["Test", "N", "Sensitivity (%)", "Specificity (%)", "PPV (%)", "NPV (%)"],
            ["Ambig", "200", "0.80", "0.90", "0.89", "0.82"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, ambiguous_pct, "prev_ambig.xml"), "prevalence")


# ---------------------------------------------------------------------------
# 3. regression_exp_beta (batch_v4/regression_exp_beta)
# ---------------------------------------------------------------------------


def test_regression_exp_beta_tps(blood_bin: Path, tmp_path: Path) -> None:
    basic = _table(
        [
            ["Factor", "β", "aOR (95% CI)"],
            ["State capital<sup>a</sup>", "-0.58<sup>*</sup>", "0.94 (0.90-0.98)"],
            ["Age", "0.10", "1.11 (1.05-1.17)"],
        ],
        caption="Table 2. Multivariable logistic regression",
    )
    hits = _scan_xml(blood_bin, tmp_path, basic, "reg_beta_basic.xml")
    bhits = _by_rule(hits, "regression_exp_beta")
    assert len(bhits) == 1
    assert bhits[0]["scanner_name"] == "batch_v4/regression_exp_beta"

    cox_hr = _table(
        [
            ["Variable", "B (SE)", "HR", "95% CI"],
            ["Biomarker", "-1.523 (0.410)", "0.245", "0.110-0.546"],
            ["Stage", "0.693 (0.120)", "2.000", "1.580-2.532"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, cox_hr, "reg_beta_hr.xml"), "regression_exp_beta")

    prefixed = _table(
        [
            ["Predictor", "Univariable OR", "Multivariable β", "Multivariable OR"],
            ["Smoking", "1.50", "0.693", "3.20"],
            ["Sex", "1.10", "0.405", "1.50"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, prefixed, "reg_beta_pref.xml"), "regression_exp_beta")


def test_regression_exp_beta_fps(blood_bin: Path, tmp_path: Path) -> None:
    consistent = _table(
        [
            ["Factor", "β", "OR", "95% CI"],
            ["Age", "0.7", "2.0", "1.4-2.9"],
            ["BMI", "-0.35", "0.70", "0.55-0.90"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, consistent, "beta_fp_ok.xml"), "regression_exp_beta")

    per_sd = _table(
        [
            ["Factor", "Standardized β", "OR (per SD)"],
            ["Age", "0.50", "2.50"],
            ["BMI", "0.30", "1.90"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, per_sd, "beta_fp_sd.xml"), "regression_exp_beta")

    per_10 = _table(
        [
            ["Factor", "β", "HR (per 10 years)"],
            ["Age (per 10 years)", "0.07", "2.01"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, per_10, "beta_fp_10.xml"), "regression_exp_beta")

    log10_table = _table(
        [
            ["Factor", "β", "OR"],
            ["A", "0.301", "2.00"],
            ["B", "0.477", "3.00"],
            ["C", "0.699", "5.00"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, log10_table, "beta_fp_log10.xml"), "regression_exp_beta")

    jmp_effect_coding = _table(
        [
            ["Factor", "β", "OR"],
            ["Age", "-1.0869", "8.79"],
            ["Type", "-0.2479", "1.64"],
            ["Severity", "-0.1175", "1.26"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, jmp_effect_coding, "beta_fp_jmp.xml"), "regression_exp_beta")

    lasso = _table(
        [
            ["Gene", "β", "HR"],
            ["COLCA1", "-0.01392", "0.9347"],
            ["TP53", "0.1500", "1.4500"],
        ],
        caption="Table 1. LASSO Cox regression risk weights and univariate HR",
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, lasso, "beta_fp_lasso.xml"), "regression_exp_beta")

    different_models = _table(
        [
            ["Factor", "Univariable β", "Multivariable OR"],
            ["Age", "0.80", "1.20"],
            ["Sex", "0.50", "1.05"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, different_models, "beta_fp_models.xml"), "regression_exp_beta")

    internal_header_reset = _table(
        [
            ["Factor", "β", "Odds Ratio", "95% CI"],
            ["Winter", "0.693", "2.00", "1.40-2.86"],
            ["Random effect", "Estimate", "SEM", "95% CI"],
            ["Feedlot", "2.00", "0.313", "1.47-2.72"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, internal_header_reset, "beta_fp_reset.xml"), "regression_exp_beta")


# ---------------------------------------------------------------------------
# 4. regression_ratio_ci (batch_v4/regression_ratio_ci)
# ---------------------------------------------------------------------------


def test_regression_ratio_ci_tps(blood_bin: Path, tmp_path: Path) -> None:
    outside_sep = _table(
        [
            ["Factor", "Odds ratio", "95% CI"],
            ["Low income<sup>a</sup>", "1.71<sup>*</sup>", "1.80-3.13"],
            ["Urban", "1.50", "1.10-2.05"],
        ],
    )
    hits = _scan_xml(blood_bin, tmp_path, outside_sep, "rci_outside.xml")
    rhits = _by_rule(hits, "regression_ratio_ci")
    assert len(rhits) == 1
    assert rhits[0]["scanner_name"] == "batch_v4/regression_ratio_ci"

    non_adjacent = _table(
        [
            ["Factor", "aOR", "P value", "95% CI"],
            ["Gestational age", "0.079", "0.170", "1.056-1.671"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, non_adjacent, "rci_nonadj.xml"), "regression_ratio_ci")

    prefixed = _table(
        [
            ["Factor", "Multivariable OR", "Multivariable 95% CI"],
            ["Exposure", "4.1", "16.46-19.67"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, prefixed, "rci_pref.xml"), "regression_ratio_ci")

    log_asym_linear_mid = _table(
        [
            ["Factor", "OR (95% CI)"],
            ["Exposure", "5.00 (1.00-9.00)"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, log_asym_linear_mid, "rci_asym1.xml"), "regression_ratio_ci")

    log_asym_skewed = _table(
        [
            ["Factor", "aHR", "95% CI"],
            ["Treatment<sup>1</sup>", "1.20", "1.10-4.50"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, log_asym_skewed, "rci_asym2.xml"), "regression_ratio_ci")

    split_bounds = _table(
        [
            ["Factor", "OR", "95% CI Lower", "95% CI Upper"],
            ["Smoking", "2.50", "1.10", "1.90"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, split_bounds, "rci_split.xml"), "regression_ratio_ci")


def test_regression_ratio_ci_fps(blood_bin: Path, tmp_path: Path) -> None:
    symmetric_and_rounding = _table(
        [
            ["Factor", "OR", "95% CI"],
            ["Symmetric", "2.00", "1.20-3.33"],
            ["Near one", "1.05", "1.01-1.12"],
            ["Rounding edge", "1.30", "1.31-1.40"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, symmetric_and_rounding, "rci_fp_ok.xml"), "regression_ratio_ci")

    profile_likelihood = _table(
        [
            ["Factor", "OR (95% CI)"],
            ["Rare event", "5.00 (1.00-9.00)"],
        ],
        caption="Table 3. Firth penalized profile likelihood odds ratios",
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, profile_likelihood, "rci_fp_firth.xml"), "regression_ratio_ci")

    median_survival_ci = _table(
        [
            ["Group", "Median survival (months)", "95% CI", "HR"],
            ["Group I", "62.7", "52.9-72.5", "1.00"],
            ["Group II", "45.0", "38.0-52.0", "1.42"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, median_survival_ci, "rci_fp_med.xml"), "regression_ratio_ci")

    labeled_survival_ci_after_hr = _table(
        [
            ["Group", "Median survival time (± SD)", "HR", "95% CI (median survival time)"],
            ["I", "62.7 (±4.9)", "1.00", "52.9-72.5"],
            ["II", "20.5 (±3.6)", "0.18", "13.5-27.7"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, labeled_survival_ci_after_hr, "rci_fp_med2.xml"), "regression_ratio_ci")

    decimal_comma = _table(
        [
            ["Factor", "OR", "95% CI"],
            ["Age", "1,25", "0,90-1,75"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, decimal_comma, "rci_fp_comma.xml"), "regression_ratio_ci")

    descending_order = _table(
        [
            ["Factor", "OR", "95% CI"],
            ["A", "2.00", "3.33-1.20"],
            ["B", "1.50", "2.10-1.07"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, descending_order, "rci_fp_desc.xml"), "regression_ratio_ci")

    negative_gamma = _table(
        [
            ["Factor", "OR", "95% CI"],
            ["A", "-0.45", "-0.80 to -0.10"],
            ["B", "0.80", "0.000012-0.000015"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, negative_gamma, "rci_fp_neg.xml"), "regression_ratio_ci")

    internal_header_reset = _table(
        [
            ["Factor", "β", "Odds Ratio", "95% CI"],
            ["Winter", "0.693", "2.00", "1.40-2.86"],
            ["Random effect", "Estimate", "SEM", "95% CI"],
            ["Feedlot", "2.00", "0.313", "1.47-2.72"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, internal_header_reset, "rci_fp_reset.xml"), "regression_ratio_ci")


# ---------------------------------------------------------------------------
# 5. JATS <sup> & <xref ref-type="table-fn"> footnote stripping
# ---------------------------------------------------------------------------


def test_sup_and_table_fn_stripping(blood_bin: Path, tmp_path: Path) -> None:
    clean_sup = _table(
        [
            ["Group", "Survival (%)", "BMI (kg/m<sup>2</sup>)"],
            ["Ctrl<xref ref-type=\"table-fn\" rid=\"tfn1\">a</xref>", "20/21<sup>2</sup> (95.2%)", "24.5"],
        ],
    )
    assert not _by_rule(_scan_xml(blood_bin, tmp_path, clean_sup, "sup_clean.xml"), "fraction_pct_mismatch")

    bad_sup = _table(
        [
            ["Group", "Survival (%)"],
            ["Ctrl", "20/21<sup>2</sup> (60.0%)"],
        ],
    )
    assert _by_rule(_scan_xml(blood_bin, tmp_path, bad_sup, "sup_tp.xml"), "fraction_pct_mismatch")
