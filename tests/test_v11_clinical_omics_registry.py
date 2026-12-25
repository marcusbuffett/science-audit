"""Comprehensive unit tests for Pillar 4 (batch_v11 clinical/omics registry & RCT auditor)."""

from __future__ import annotations

import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import requests

from batch_scanner.detectors import clinical_omics_registry as mod
from scripts import run_v11_clinical_omics_registry as runner


# ---------------------------------------------------------------------------
# XML / CT.gov / GEO Synthetic Fixtures
# ---------------------------------------------------------------------------


def _make_jats(
    *,
    title: str = "A Randomized Trial of Drug X versus Placebo in Heart Failure",
    abstract: str = "",
    methods: str = "",
    results: str = "",
    discussion: str = "",
    data_avail: str = "",
    registration: str = "",
    table_xml: str = "",
    article_type: str = "research-article",
    pmcid: str = "PMC9990001",
    pmid: str = "39990001",
    nct_meta: str = "",
) -> bytes:
    meta_extra = (
        f"<clinical-trial-number>{nct_meta}</clinical-trial-number>"
        if nct_meta
        else ""
    )
    sections = []
    if methods:
        sections.append(f"<sec><title>Methods</title><p>{methods}</p></sec>")
    if results:
        sections.append(f"<sec><title>Results</title><p>{results}</p>{table_xml}</sec>")
    elif table_xml:
        sections.append(f"<sec><title>Results</title>{table_xml}</sec>")
    if discussion:
        sections.append(f"<sec><title>Discussion</title><p>{discussion}</p></sec>")
    if registration:
        sections.append(
            f"<sec><title>Clinical Trial Registration</title><p>{registration}</p></sec>"
        )
    back_parts = []
    if data_avail:
        back_parts.append(
            f"<notes notes-type='data-availability'><p>{data_avail}</p></notes>"
        )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<article article-type="{article_type}">
  <front>
    <journal-meta><journal-title-group><journal-title>N Engl J Med</journal-title></journal-title-group></journal-meta>
    <article-meta>
      <article-id pub-id-type="pmcid">{pmcid}</article-id>
      <article-id pub-id-type="pmid">{pmid}</article-id>
      <title-group><article-title>{title}</article-title></title-group>
      <abstract><p>{abstract}</p></abstract>
      {meta_extra}
    </article-meta>
  </front>
  <body>{''.join(sections)}</body>
  <back>{''.join(back_parts)}</back>
</article>"""
    return xml.encode("utf-8")


def _make_ctgov_study(
    *,
    nct: str = "NCT01234567",
    status: str = "COMPLETED",
    enrollment: int = 250,
    enroll_type: str = "ACTUAL",
    flow_started: tuple[int, int] | None = (125, 125),
    flow_completed: tuple[int, int] | None = (115, 115),
    primary_completion: str = "2022-06-01",
    last_update: str = "2024-01-15",
    primary_outcomes: list[dict] | None = None,
    secondary_outcomes: list[dict] | None = None,
    results_measures: list[dict] | None = None,
    pmid: str | None = "39990001",
    phases: list[str] | None = None,
) -> dict:
    study: dict = {
        "protocolSection": {
            "identificationModule": {
                "nctId": nct,
                "briefTitle": "Randomized Trial of Drug X vs Placebo in Heart Failure",
            },
            "statusModule": {
                "overallStatus": status,
                "primaryCompletionDateStruct": {
                    "date": primary_completion,
                    "type": "ACTUAL",
                },
                "lastUpdatePostDateStruct": {"date": last_update, "type": "ACTUAL"},
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": phases if phases is not None else ["PHASE3"],
                "designInfo": {"allocation": "RANDOMIZED", "interventionModel": "PARALLEL"},
                "enrollmentInfo": {"count": enrollment, "type": enroll_type},
            },
            "outcomesModule": {
                "primaryOutcomes": primary_outcomes
                if primary_outcomes is not None
                else [
                    {
                        "measure": "All-Cause Mortality at 12 Months",
                        "timeFrame": "12 months",
                    }
                ],
                "secondaryOutcomes": secondary_outcomes or [],
            },
            "referencesModule": {
                "references": (
                    [{"pmid": pmid, "type": "RESULT"}] if pmid else []
                )
            },
        }
    }
    if flow_started is not None or results_measures is not None:
        results_sec: dict = {}
        if flow_started is not None:
            milestones = [
                {
                    "type": "STARTED",
                    "achievements": [
                        {"groupId": "FG000", "numSubjects": str(flow_started[0])},
                        {"groupId": "FG001", "numSubjects": str(flow_started[1])},
                    ],
                }
            ]
            if flow_completed is not None:
                milestones.append(
                    {
                        "type": "COMPLETED",
                        "achievements": [
                            {"groupId": "FG000", "numSubjects": str(flow_completed[0])},
                            {"groupId": "FG001", "numSubjects": str(flow_completed[1])},
                        ],
                    }
                )
            results_sec["participantFlowModule"] = {
                "groups": [
                    {"id": "FG000", "title": "Drug X"},
                    {"id": "FG001", "title": "Placebo"},
                ],
                "periods": [{"title": "Overall Study", "milestones": milestones}],
            }
        if results_measures is not None:
            results_sec["outcomeMeasuresModule"] = {"outcomeMeasures": results_measures}
        study["resultsSection"] = results_sec
    return study


def _make_baseline_table(
    rows: list[tuple[str, str, str]],
    *,
    n1: int = 100,
    n2: int = 100,
    arm1: str = "Drug X",
    arm2: str = "Placebo",
    caption: str = "Baseline characteristics of randomized patients (mean ± SD).",
    foot: str = "Values are mean ± SD.",
) -> str:
    body = "".join(
        f"<tr><td>{lbl}</td><td>{v1}</td><td>{v2}</td></tr>" for lbl, v1, v2 in rows
    )
    return f"""
    <table-wrap id="T1">
      <label>Table 1</label>
      <caption><p>{caption}</p></caption>
      <table>
        <thead>
          <tr><th>Characteristic</th><th>{arm1} (n = {n1})</th><th>{arm2} (n = {n2})</th></tr>
        </thead>
        <tbody>{body}</tbody>
      </table>
      <table-wrap-foot><p>{foot}</p></table-wrap-foot>
    </table-wrap>"""


def _make_geo_soft(
    *,
    gse: str = "GSE999001",
    sample_count: int = 8,
    organism: str = "Mus musculus",
    series_types: list[str] | None = None,
    relations: list[str] | None = None,
    pubmed_id: str | None = "39990001",
    summary: str = "Bulk RNA-seq of mouse liver tissue.",
    overall_design: str = "Control vs treated mouse liver samples.",
    status: str = "Public on Jan 10 2025",
) -> str:
    lines = [
        f"^SERIES = {gse}",
        "!Series_title = Hepatic transcriptomic profiling in treated mice",
        f"!Series_geo_accession = {gse}",
        f"!Series_status = {status}",
    ]
    if pubmed_id:
        lines.append(f"!Series_pubmed_id = {pubmed_id}")
    lines.append(f"!Series_summary = {summary}")
    lines.append(f"!Series_overall_design = {overall_design}")
    for st in (
        series_types
        if series_types is not None
        else ["Expression profiling by high throughput sequencing"]
    ):
        lines.append(f"!Series_type = {st}")
    for i in range(1, sample_count + 1):
        lines.append(f"!Series_sample_id = GSM999{i:04d}")
    lines.append(f"!Series_sample_organism = {organism}")
    for rel in relations or []:
        lines.append(f"!Series_relation = {rel}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. ClinicalTrials.gov v2 Tests
# ---------------------------------------------------------------------------


def test_ctgov_enrollment_mismatch_flagged():
    xml = _make_jats(
        abstract=(
            "In this double-blind randomized controlled trial (ClinicalTrials.gov, NCT01234567), "
            "a total of 420 patients were randomized to Drug X or placebo."
        ),
        results="Overall, 420 patients were randomly assigned.",
    )
    study = _make_ctgov_study(enrollment=250, flow_started=(125, 125))
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert hits[0]["rule"] == "registry_ctgov_outcome_or_enrollment_mismatch"
    assert "enrollment_mismatch" in hits[0]["evidence"]["subchecks"]
    detail = hits[0]["evidence"]["details"][0]
    assert detail["paper_n"] == 420
    assert detail["ctgov_reference_n"] == 250
    assert detail["relative_diff"] > 0.20


def test_ctgov_enrollment_concordant_clean():
    xml = _make_jats(
        abstract=(
            "In this randomized trial (NCT01234567), a total of 255 patients were randomized "
            "to Drug X or placebo."
        ),
    )
    study = _make_ctgov_study(enrollment=250, flow_started=(125, 125))
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []


def test_ctgov_enrollment_screened_vs_started_no_fp():
    """If CT.gov enrollmentInfo includes screened patients (500) while STARTED is 300, paper N=300 is clean."""
    xml = _make_jats(
        abstract="In NCT01234567, a total of 300 patients were randomly assigned to Drug X or placebo.",
    )
    study = _make_ctgov_study(enrollment=500, flow_started=(150, 150))
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []


@pytest.mark.parametrize(
    "title,abstract",
    [
        (
            "Subgroup analysis of Drug X in elderly heart failure patients",
            "In this trial (NCT01234567), 120 patients were randomized in the elderly subgroup.",
        ),
        (
            "Secondary analysis of the Drug X trial",
            "From NCT01234567, 120 patients were randomized.",
        ),
        (
            "Drug X in Heart Failure: Interim Analysis",
            "In this interim analysis of NCT01234567, 120 patients were randomized.",
        ),
    ],
)
def test_ctgov_excludes_secondary_subgroup_interim(title, abstract):
    xml = _make_jats(title=title, abstract=abstract)
    study = _make_ctgov_study(enrollment=400, flow_started=(200, 200))
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []


def test_ctgov_ignores_background_cited_nct_in_discussion():
    xml = _make_jats(
        abstract="A total of 420 patients were randomized to Drug X or placebo.",
        discussion="Our results contrast with the previous trial NCT01234567 which enrolled 250 patients.",
    )
    called = []
    client = mod.RegistryClient(ctgov_fetcher=lambda n: called.append(n) or _make_ctgov_study())
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []
    assert called == []


def test_ctgov_posted_primary_pvalue_flip_flagged():
    xml = _make_jats(
        abstract=(
            "Trial registered at ClinicalTrials.gov (NCT01234567). A total of 250 patients were randomized. "
            "The primary outcome of all-cause mortality at 12 months was significantly reduced with Drug X "
            "compared with placebo (p = 0.014)."
        ),
    )
    measures = [
        {
            "type": "PRIMARY",
            "title": "All-Cause Mortality at 12 Months",
            "timeFrame": "12 months",
            "groups": [{"id": "OG0", "title": "Drug X"}, {"id": "OG1", "title": "Placebo"}],
            "analyses": [
                {
                    "nonInferiorityType": "SUPERIORITY",
                    "pValue": "0.34",
                    "ciNumSides": "TWO_SIDED",
                    "paramType": "Hazard Ratio (HR)",
                    "paramValue": "0.89",
                    "ciPctValue": "95",
                    "ciLowerLimit": "0.69",
                    "ciUpperLimit": "1.14",
                }
            ],
        }
    ]
    study = _make_ctgov_study(results_measures=measures)
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert "outcome_p_value_flip" in hits[0]["evidence"]["subchecks"]
    detail = hits[0]["evidence"]["details"][0]
    assert detail["ctgov_p"] == "0.34"
    assert "0.014" in detail["paper_p"]


def test_ctgov_posted_effect_ci_contradiction_flagged():
    xml = _make_jats(
        abstract=(
            "Registered at ClinicalTrials.gov (NCT01234567). Overall, 250 patients were randomized. "
            "For the primary outcome of all-cause mortality at 12 months, hazard ratio was 0.55 "
            "(95% CI 0.40 to 0.75)."
        ),
    )
    measures = [
        {
            "type": "PRIMARY",
            "title": "All-Cause Mortality at 12 Months",
            "timeFrame": "12 months",
            "groups": [{"id": "OG0", "title": "Drug X"}, {"id": "OG1", "title": "Placebo"}],
            "analyses": [
                {
                    "nonInferiorityType": "SUPERIORITY",
                    "pValue": "0.08",
                    "ciNumSides": "TWO_SIDED",
                    "paramType": "Hazard Ratio (HR)",
                    "paramValue": "1.12",
                    "ciPctValue": "95",
                    "ciLowerLimit": "0.95",
                    "ciUpperLimit": "1.32",
                }
            ],
        }
    ]
    study = _make_ctgov_study(results_measures=measures)
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert "outcome_effect_ci_contradiction" in hits[0]["evidence"]["subchecks"]


def test_ctgov_posted_event_count_contradiction_flagged():
    xml = _make_jats(
        abstract=(
            "Registered at ClinicalTrials.gov (NCT01234567). Overall, 251 patients were randomized. "
            "The primary outcome of all-cause mortality occurred in 42 of 125 patients in the Drug X arm "
            "versus 55 of 126 patients in the placebo arm."
        ),
    )
    measures = [
        {
            "type": "PRIMARY",
            "title": "All-Cause Mortality at 12 Months",
            "timeFrame": "12 months",
            "unitOfMeasure": "Participants",
            "groups": [{"id": "OG0", "title": "Drug X"}, {"id": "OG1", "title": "Placebo"}],
            "denoms": [
                {
                    "units": "Participants",
                    "counts": [
                        {"groupId": "OG0", "value": "125"},
                        {"groupId": "OG1", "value": "126"},
                    ],
                }
            ],
            "classes": [
                {
                    "categories": [
                        {
                            "measurements": [
                                {"groupId": "OG0", "value": "18"},
                                {"groupId": "OG1", "value": "55"},
                            ]
                        }
                    ]
                }
            ],
            "analyses": [],
        }
    ]
    study = _make_ctgov_study(enrollment=251, flow_started=(125, 126), results_measures=measures)
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert "outcome_event_count_contradiction" in hits[0]["evidence"]["subchecks"]


def test_ctgov_retrospective_primary_outcome_switch_flagged():
    xml = _make_jats(
        abstract=(
            "In this randomized trial (NCT01234567), 250 patients were randomized. "
            "The primary endpoint was neuropathic pain intensity score at 12 weeks."
        ),
    )
    study = _make_ctgov_study(
        primary_completion="2021-05-01",
        last_update="2023-11-20",
        primary_outcomes=[{"measure": "All-Cause Mortality at 1 Year", "timeFrame": "1 year"}],
        secondary_outcomes=[
            {"measure": "Neuropathic Pain Intensity Score at 12 Weeks", "timeFrame": "12 weeks"}
        ],
    )
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert "retrospective_primary_outcome_switch" in hits[0]["evidence"]["subchecks"]
    assert hits[0]["evidence"]["details"][0]["matched_ctgov_secondary"]


def test_ctgov_outcome_switch_synonym_no_fp():
    xml = _make_jats(
        abstract=(
            "In this randomized trial (NCT01234567), 250 patients were randomized. "
            "The primary endpoint was all-cause deaths at 1 year."
        ),
    )
    study = _make_ctgov_study(
        primary_completion="2021-05-01",
        last_update="2023-11-20",
        primary_outcomes=[{"measure": "All-Cause Mortality at 1 Year", "timeFrame": "1 year"}],
    )
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []


def test_ctgov_outcome_switch_passive_clause_no_fp():
    """Regression test from live NEJM validation (PMC5744258): passive predicate with subordinate 'because' clause."""
    xml = _make_jats(
        abstract=(
            "In this randomized trial (NCT01927419), 142 patients were randomized. "
            "The primary endpoint was the rate of objective response among BRAF wild-type patients."
        ),
        methods=(
            "The primary endpoint was restricted to this group of patients, because at the time "
            "of study enrolment only ipilimumab had demonstrated overall survival benefit in a randomized trial."
        ),
    )
    study = _make_ctgov_study(
        nct="NCT01927419",
        enrollment=142,
        flow_started=(95, 47),
        primary_completion="2014-07-24",
        last_update="2022-03-18",
        primary_outcomes=[
            {"measure": "Objective Response Rate (ORR) - BRAF Wild-type (WT) Participants", "timeFrame": "2 years"}
        ],
    )
    client = mod.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = mod.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []


# ---------------------------------------------------------------------------
# 2. RCT Carlisle-Stouffer Randomization Auditor Tests
# ---------------------------------------------------------------------------


def _rct_xml_with_table(
    rows: list[tuple[str, str, str]],
    *,
    title: str = "Randomized Controlled Trial of Drug X versus Placebo in Hypertension",
    abstract: str = "Patients were randomly assigned 1:1 to Drug X or placebo in a parallel randomized controlled trial.",
    methods: str = "Random allocation was generated using a computer random number generator.",
    n1: int = 100,
    n2: int = 100,
    caption: str = "Baseline characteristics of randomized patients (mean ± SD).",
    foot: str = "Data are presented as mean ± SD.",
) -> bytes:
    tbl = _make_baseline_table(rows, n1=n1, n2=n2, caption=caption, foot=foot)
    return _make_jats(title=title, abstract=abstract, methods=methods, table_xml=tbl)


def _carlisle(hits):
    return [h for h in hits if h["rule"] == "rct_carlisle_stouffer_randomization"]


def test_carlisle_impossibly_similar_table_flagged():
    """8 independent baseline variables with virtually identical means across n=100 arms."""
    rows = [
        ("Age (years)", "58.42 ± 9.10", "58.43 ± 9.12"),
        ("BMI (kg/m2)", "27.51 ± 4.20", "27.50 ± 4.18"),
        ("Systolic BP (mmHg)", "142.30 ± 14.50", "142.32 ± 14.48"),
        ("LDL cholesterol (mg/dL)", "118.60 ± 28.40", "118.58 ± 28.45"),
        ("Hemoglobin (g/dL)", "13.84 ± 1.42", "13.85 ± 1.41"),
        ("Creatinine (mg/dL)", "0.94 ± 0.22", "0.94 ± 0.22"),
        ("ALT (U/L)", "29.40 ± 11.20", "29.41 ± 11.18"),
        ("Fasting glucose (mg/dL)", "106.20 ± 18.50", "106.19 ± 18.48"),
    ]
    xml = _rct_xml_with_table(rows)
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    hits = _carlisle(hits)
    assert len(hits) == 1
    assert hits[0]["rule"] == "rct_carlisle_stouffer_randomization"
    ev = hits[0]["evidence"]
    assert ev["direction"] == "impossibly_similar"
    assert ev["n_variables"] == 8
    assert ev["stouffer"]["p_stouffer"] > 1.0 - 1e-4


def test_carlisle_impossibly_imbalanced_table_flagged():
    """8 independent baseline variables with massive systematic differences across n=100 arms."""
    rows = [
        ("Age (years)", "55.0 ± 8.0", "61.5 ± 8.2"),
        ("BMI (kg/m2)", "25.4 ± 3.5", "28.8 ± 3.6"),
        ("Systolic BP (mmHg)", "134.0 ± 12.0", "145.5 ± 12.5"),
        ("LDL cholesterol (mg/dL)", "110.0 ± 22.0", "128.0 ± 23.0"),
        ("Hemoglobin (g/dL)", "13.2 ± 1.2", "14.2 ± 1.3"),
        ("Creatinine (mg/dL)", "0.85 ± 0.18", "1.02 ± 0.20"),
        ("ALT (U/L)", "24.0 ± 9.0", "32.5 ± 9.5"),
        ("Fasting glucose (mg/dL)", "98.0 ± 15.0", "112.0 ± 16.0"),
    ]
    xml = _rct_xml_with_table(rows)
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    hits = _carlisle(hits)
    assert len(hits) == 1
    assert hits[0]["rule"] == "rct_carlisle_stouffer_randomization"
    ev = hits[0]["evidence"]
    assert ev["direction"] == "impossibly_imbalanced"
    assert ev["stouffer"]["p_stouffer"] < 1e-4


def test_carlisle_valid_randomized_table_clean():
    """Realistic randomized Table 1 generated from identical Normal distributions."""
    rng = np.random.default_rng(42)
    specs = [
        ("Age (years)", 58.0, 9.0),
        ("BMI (kg/m2)", 27.5, 4.2),
        ("Systolic BP (mmHg)", 140.0, 14.0),
        ("LDL cholesterol (mg/dL)", 120.0, 28.0),
        ("Hemoglobin (g/dL)", 13.8, 1.4),
        ("Creatinine (mg/dL)", 0.95, 0.22),
        ("ALT (U/L)", 29.0, 11.0),
        ("Fasting glucose (mg/dL)", 105.0, 18.0),
    ]
    rows = []
    for name, mu, sd in specs:
        g1 = rng.normal(mu, sd, size=100)
        g2 = rng.normal(mu, sd, size=100)
        rows.append((name, f"{g1.mean():.2f} ± {g1.std(ddof=1):.2f}", f"{g2.mean():.2f} ± {g2.std(ddof=1):.2f}"))
    xml = _rct_xml_with_table(rows)
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert hits == []


@pytest.mark.parametrize(
    "title,abstract,methods",
    [
        (
            "Observational cohort study of Drug X in hypertension",
            "In this retrospective cohort study of patients treated with Drug X vs control.",
            "Patients were not randomized.",
        ),
        (
            "Propensity-score matched randomized registry analysis",
            "Patients were randomly sampled and propensity-score matched 1:1.",
            "Propensity-score matching balanced all covariates.",
        ),
        (
            "Randomized Controlled Trial of Drug X versus Placebo",
            "Patients were randomly assigned 1:1 to Drug X or placebo.",
            "Randomization was stratified by age, sex, and baseline BMI.",
        ),
        (
            "Randomized Controlled Trial of Drug X versus Placebo",
            "Patients were randomly assigned 1:1 to Drug X or placebo.",
            "Treatment allocation used dynamic minimization to balance baseline factors.",
        ),
        (
            "Randomised Trial of Simvastatin plus Ezetimibe versus Placebo",
            "Patients were randomly assigned 1:1 to simvastatin plus ezetimibe or placebo.",
            "Allocation was generated by laptop with minimised randomisation balancing age and sex.",
        ),
        (
            "Randomized Cross-over Trial of Drug X versus Placebo",
            "Patients were randomly assigned in a two-period crossover design.",
            "Random allocation sequence was computer-generated.",
        ),
        (
            "Cluster-randomized trial of Drug X across clinics",
            "Clinics were randomly assigned 1:1 to Drug X or control.",
            "Cluster-randomized parallel design.",
        ),
    ],
)
def test_carlisle_negative_controls_excluded(title, abstract, methods):
    """Observational, matched, stratified, minimization, crossover, and cluster RCTs must NEVER flag."""
    rows = [
        ("Age (years)", "58.42 ± 9.10", "58.43 ± 9.12"),
        ("BMI (kg/m2)", "27.51 ± 4.20", "27.50 ± 4.18"),
        ("Systolic BP (mmHg)", "142.30 ± 14.50", "142.32 ± 14.48"),
        ("LDL cholesterol (mg/dL)", "118.60 ± 28.40", "118.58 ± 28.45"),
        ("Hemoglobin (g/dL)", "13.84 ± 1.42", "13.85 ± 1.41"),
        ("Creatinine (mg/dL)", "0.94 ± 0.22", "0.94 ± 0.22"),
        ("ALT (U/L)", "29.40 ± 11.20", "29.41 ± 11.18"),
        ("Fasting glucose (mg/dL)", "106.20 ± 18.50", "106.19 ± 18.48"),
    ]
    xml = _rct_xml_with_table(rows, title=title, abstract=abstract, methods=methods)
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert _carlisle(hits) == []
    if "stratified by age" in methods:
        # The Bolland rule may still audit the covariates that were not stratified on.
        (hit,) = hits
        dropped = " ".join(hit["evidence"]["dropped_stratified_rows"]).lower()
        assert "age" in dropped and "bmi" in dropped
    else:
        assert hits == []


def test_carlisle_excludes_sem_tables():
    rows = [
        ("Age (years)", "55.0 ± 0.8", "61.5 ± 0.8"),
        ("BMI (kg/m2)", "25.4 ± 0.3", "28.8 ± 0.4"),
        ("Systolic BP (mmHg)", "134.0 ± 1.2", "145.5 ± 1.2"),
        ("LDL cholesterol (mg/dL)", "110.0 ± 2.2", "128.0 ± 2.3"),
        ("Hemoglobin (g/dL)", "13.2 ± 0.1", "14.2 ± 0.1"),
        ("Creatinine (mg/dL)", "0.85 ± 0.02", "1.02 ± 0.02"),
    ]
    xml = _rct_xml_with_table(
        rows,
        caption="Baseline characteristics (mean ± SEM).",
        foot="Values are mean ± SEM.",
    )
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert hits == []


def test_carlisle_single_typo_outlier_does_not_fp():
    """One extreme typo row among 7 normal variables must NOT trigger impossibly_imbalanced."""
    rows = [
        ("Age (years)", "58.4 ± 9.1", "59.1 ± 9.3"),
        ("BMI (kg/m2)", "27.5 ± 4.2", "27.9 ± 4.0"),
        ("Systolic BP (mmHg)", "142.3 ± 14.5", "140.8 ± 14.2"),
        ("LDL cholesterol (mg/dL)", "118.6 ± 28.4", "121.2 ± 27.9"),
        ("Hemoglobin (g/dL)", "13.8 ± 1.4", "13.9 ± 1.5"),
        ("Creatinine (mg/dL)", "0.94 ± 0.22", "0.96 ± 0.23"),
        ("ALT (U/L)", "29.4 ± 11.2", "30.1 ± 10.9"),
        ("Fasting glucose (mg/dL)", "106.2 ± 18.5", "206.2 ± 18.5"),  # single digit typo
    ]
    xml = _rct_xml_with_table(rows)
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert hits == []


def test_carlisle_correlated_cluster_dedup_requires_6_independent():
    """Height/Weight/BMI collapse to 1 cluster, SBP/DBP to 1, TC/LDL/HDL to 1 -> only 3 independent vars."""
    rows = [
        ("Height (cm)", "170.00 ± 8.00", "170.00 ± 8.00"),
        ("Weight (kg)", "78.00 ± 12.00", "78.00 ± 12.00"),
        ("BMI (kg/m2)", "27.00 ± 4.00", "27.00 ± 4.00"),
        ("Systolic BP (mmHg)", "140.00 ± 12.00", "140.00 ± 12.00"),
        ("Diastolic BP (mmHg)", "88.00 ± 8.00", "88.00 ± 8.00"),
        ("Total cholesterol (mg/dL)", "200.00 ± 30.00", "200.00 ± 30.00"),
        ("LDL cholesterol (mg/dL)", "120.00 ± 25.00", "120.00 ± 25.00"),
        ("HDL cholesterol (mg/dL)", "48.00 ± 10.00", "48.00 ± 10.00"),
    ]
    xml = _rct_xml_with_table(rows)
    hits = mod.scan_xml_bytes(xml, enable_ctgov=False, enable_geo=False)
    assert hits == []


def test_carlisle_nejm_subrow_mean_and_lancet_paren_sd():
    """NEJM sub-row 'Mean' inherits section header; Lancet 'mean (SD), or median (IQR)' parses SD cells."""
    nejm_rows = [
        ("Age - yr", "", ""),
        ("Mean", "58.42 ± 9.10", "58.43 ± 9.12"),
        ("BMI - kg/m2", "", ""),
        ("Mean", "27.51 ± 4.20", "27.50 ± 4.18"),
        ("Systolic BP - mmHg", "", ""),
        ("Mean", "142.30 ± 14.50", "142.32 ± 14.48"),
        ("LDL cholesterol - mg/dL", "", ""),
        ("Mean", "118.60 ± 28.40", "118.58 ± 28.45"),
        ("Hemoglobin - g/dL", "", ""),
        ("Mean", "13.84 ± 1.42", "13.85 ± 1.41"),
        ("Creatinine - mg/dL", "", ""),
        ("Mean", "0.94 ± 0.22", "0.94 ± 0.22"),
        ("ALT - U/L", "", ""),
        ("Mean", "29.40 ± 11.20", "29.41 ± 11.18"),
        ("Fasting glucose - mg/dL", "", ""),
        ("Mean", "106.20 ± 18.50", "106.19 ± 18.48"),
    ]
    xml_nejm = _rct_xml_with_table(nejm_rows)
    hits_nejm = mod.scan_xml_bytes(xml_nejm, enable_ctgov=False, enable_geo=False)
    hits_nejm = _carlisle(hits_nejm)
    assert len(hits_nejm) == 1
    assert hits_nejm[0]["evidence"]["n_variables"] == 8

    lancet_rows = [
        ("Age (years)", "58.42 (9.10)", "58.43 (9.12)"),
        ("BMI (kg/m2)", "27.51 (4.20)", "27.50 (4.18)"),
        ("Systolic BP (mmHg)", "142.30 (14.50)", "142.32 (14.48)"),
        ("LDL cholesterol (mg/dL)", "118.60 (28.40)", "118.58 (28.45)"),
        ("Hemoglobin (g/dL)", "13.84 (1.42)", "13.85 (1.41)"),
        ("Creatinine (mg/dL)", "0.94 (0.22)", "0.94 (0.22)"),
        ("ALT (U/L)", "29.40 (11.20)", "29.41 (11.18)"),
        ("Fasting glucose (mg/dL)", "106.20 (18.50)", "106.19 (18.48)"),
        ("CRP (mg/L)", "3.4 (1.2-8.5)", "3.6 (1.4-8.9)"),
    ]
    xml_lancet = _rct_xml_with_table(
        lancet_rows,
        caption="Baseline demographic features and laboratory measurements",
        foot="Data are n (%), mean (SD), or median (IQR).",
    )
    hits_lancet = mod.scan_xml_bytes(xml_lancet, enable_ctgov=False, enable_geo=False)
    hits_lancet = _carlisle(hits_lancet)
    assert len(hits_lancet) == 1
    assert hits_lancet[0]["evidence"]["n_variables"] == 8


# ---------------------------------------------------------------------------
# 3. NCBI GEO (GSE) Metadata Cross-Check Tests
# ---------------------------------------------------------------------------


def test_geo_sample_count_deficit_flagged():
    xml = _make_jats(
        title="Hepatic Transcriptomic Profiling in Mouse Models of Fibrosis",
        abstract="We profiled gene expression in mouse liver.",
        methods="Bulk RNA-seq was performed on 24 mouse liver samples across four treatment groups.",
        data_avail="All raw and processed RNA-seq data have been deposited in NCBI GEO under accession number GSE999001.",
    )
    soft = _make_geo_soft(gse="GSE999001", sample_count=8, organism="Mus musculus")
    client = mod.RegistryClient(geo_fetcher=lambda _: soft)
    hits = mod.scan_xml_bytes(xml, client=client, enable_ctgov=False, enable_carlisle=False)
    assert len(hits) == 1
    assert hits[0]["rule"] == "registry_geo_sample_mismatch"
    ev = hits[0]["evidence"]
    assert ev["subcheck"] == "geo_sample_count_deficit"
    assert ev["geo_sample_count"] == 8
    assert ev["paper_claimed_samples"] == 24


def test_geo_organism_contradiction_flagged():
    xml = _make_jats(
        title="Hepatic Transcriptomic Profiling in C57BL/6 Mice",
        abstract="We performed RNA-seq on murine liver tissue from C57BL/6 mice.",
        methods="RNA-seq was performed on 12 mouse liver samples.",
        data_avail="RNA-seq data are deposited in NCBI GEO under accession GSE999002.",
    )
    soft = _make_geo_soft(gse="GSE999002", sample_count=12, organism="Homo sapiens")
    client = mod.RegistryClient(geo_fetcher=lambda _: soft)
    hits = mod.scan_xml_bytes(xml, client=client, enable_ctgov=False, enable_carlisle=False)
    assert len(hits) == 1
    assert hits[0]["rule"] == "registry_geo_sample_mismatch"
    assert hits[0]["evidence"]["subcheck"] == "geo_organism_mismatch"
    assert hits[0]["evidence"]["geo_canonical_species"] == ["human"]
    assert "mouse" in hits[0]["evidence"]["paper_detected_species"]


def test_geo_concordant_clean():
    xml = _make_jats(
        title="Hepatic Transcriptomic Profiling in C57BL/6 Mice",
        methods="RNA-seq was performed on 12 mouse liver samples.",
        data_avail="Data are deposited in NCBI GEO under accession GSE999003.",
    )
    soft = _make_geo_soft(gse="GSE999003", sample_count=12, organism="Mus musculus")
    client = mod.RegistryClient(geo_fetcher=lambda _: soft)
    hits = mod.scan_xml_bytes(xml, client=client, enable_ctgov=False, enable_carlisle=False)
    assert hits == []


def test_geo_excludes_cited_public_dataset():
    xml = _make_jats(
        title="Prognostic Gene Signature in Breast Cancer",
        methods=(
            "Microarray profiling was performed on 60 mouse tumor samples. "
            "For external validation, we downloaded publicly available dataset GSE123456 from GEO."
        ),
    )
    called = []
    client = mod.RegistryClient(
        geo_fetcher=lambda g: called.append(g) or _make_geo_soft(gse=g, sample_count=10, organism="Homo sapiens")
    )
    hits = mod.scan_xml_bytes(xml, client=client, enable_ctgov=False, enable_carlisle=False)
    assert hits == []
    assert called == []


def test_geo_excludes_superseries_and_multi_assay():
    xml = _make_jats(
        title="Mouse Liver Multi-Omics",
        methods="RNA-seq was performed on 24 mouse liver samples.",
        data_avail="All sequencing data are deposited under GEO accession GSE999004.",
    )
    soft_super = _make_geo_soft(
        gse="GSE999004",
        sample_count=6,
        relations=["SuperSeries of: GSE999005"],
    )
    client = mod.RegistryClient(geo_fetcher=lambda _: soft_super)
    assert mod.scan_xml_bytes(xml, client=client, enable_ctgov=False, enable_carlisle=False) == []

    soft_multi = _make_geo_soft(
        gse="GSE999004",
        sample_count=6,
        series_types=[
            "Expression profiling by high throughput sequencing",
            "Genome binding/occupancy profiling by high throughput sequencing",
        ],
    )
    client2 = mod.RegistryClient(geo_fetcher=lambda _: soft_multi)
    assert mod.scan_xml_bytes(xml, client=client2, enable_ctgov=False, enable_carlisle=False) == []


def test_geo_excludes_xenograft_dual_species_and_scrna_cells():
    xml = _make_jats(
        title="Human Xenograft Tumors in Immunodeficient Mice",
        methods="Single-cell RNA-seq was performed on 12,000 cells from human xenograft tumors grown in mice.",
        data_avail="Sequencing data are deposited in NCBI GEO under accession GSE999006.",
    )
    soft = _make_geo_soft(gse="GSE999006", sample_count=4, organism="Homo sapiens")
    client = mod.RegistryClient(geo_fetcher=lambda _: soft)
    assert mod.scan_xml_bytes(xml, client=client, enable_ctgov=False, enable_carlisle=False) == []


# ---------------------------------------------------------------------------
# 4. RegistryClient Caching, Pacing & DB Insert Lock Tests
# ---------------------------------------------------------------------------


def test_registry_client_caches_and_paces(tmp_path, monkeypatch):
    clock = [100.0]

    def fake_sleep(dt):
        clock[0] += dt

    monkeypatch.setattr(mod, "time", SimpleNamespace(sleep=fake_sleep, monotonic=lambda: clock[0]))

    calls = []

    class FakeSession:
        headers: dict = {}

        def get(self, url, params=None, timeout=30):
            calls.append((url, clock[0]))
            resp = requests.Response()
            resp.url = url
            resp.status_code = 200
            if "clinicaltrials.gov" in url:
                body = json.dumps(_make_ctgov_study(nct=url.rsplit("/", 1)[-1])).encode()
            else:
                body = _make_geo_soft(gse=params["acc"]).encode()
            resp.raw = io.BytesIO(body)
            return resp

    client = mod.RegistryClient(
        cache_dir=tmp_path,
        ctgov_interval=0.35,
        geo_interval=0.45,
        session=FakeSession(),  # type: ignore[arg-type]
    )

    # First CT.gov fetch hits network; second identical fetch hits disk cache
    d1 = client.fetch_ctgov("NCT01234567")
    d2 = client.fetch_ctgov("NCT01234567")
    assert d1 == d2
    assert len(calls) == 1

    # Different NCT hits network with >= 0.35s spacing
    client.fetch_ctgov("NCT07654321")
    assert len(calls) == 2
    assert calls[1][1] - calls[0][1] >= 0.35 - 1e-9

    # GEO fetch caches & paces >= 0.45s
    g1 = client.fetch_geo_soft("GSE100001")
    g2 = client.fetch_geo_soft("GSE100001")
    assert g1 == g2 and "^SERIES = GSE100001" in g1
    t_geo1 = calls[-1][1]
    client.fetch_geo_soft("GSE100002")
    t_geo2 = calls[-1][1]
    assert t_geo2 - t_geo1 >= 0.45 - 1e-9


def test_insert_hits_uses_advisory_lock_and_deduplicates():
    executed = []

    class FakeCursor:
        def __init__(self, row):
            self._row = row

        def fetchone(self):
            return self._row

    class FakeDB:
        def __init__(self):
            self.seen_fps = set()

        def transaction(self):
            return nullcontext()

        def execute(self, sql, params=None):
            executed.append((sql.strip(), params))
            if "COALESCE(MAX(id)" in sql:
                return FakeCursor({"id": 500})
            if "SELECT id FROM scanner_hits" in sql:
                fp = params[2]
                return FakeCursor({"id": 1} if fp in self.seen_fps else None)
            if "INSERT INTO scanner_hits" in sql:
                self.seen_fps.add(params[5].obj["fingerprint"])
                return FakeCursor(None)
            return FakeCursor(None)

    db = FakeDB()
    rec = {
        "paper_id": "PMC9990001",
        "rule": "registry_ctgov_outcome_or_enrollment_mismatch",
        "module": mod.MODULE_NAME,
        "asset": "PMC9990001.xml",
        "score": 0.96,
        "summary": "CT.gov mismatch",
        "fingerprint": "abc123",
        "grade": "S",
        "citations": 200,
        "journal": "N Engl J Med",
        "title": "Trial X",
        "evidence": {"nct_id": "NCT01234567"},
    }
    inserted = runner.insert_hits(db, [rec, rec])
    assert inserted == 1
    assert any("pg_advisory_xact_lock(99001)" in sql for sql, _ in executed)
    insert_calls = [p for sql, p in executed if "INSERT INTO scanner_hits" in sql]
    assert len(insert_calls) == 1
    assert insert_calls[0][2] == "batch_v11/registry_ctgov_outcome_or_enrollment_mismatch"
