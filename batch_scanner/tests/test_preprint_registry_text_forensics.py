"""Unit and regression tests for batch_v14 preprint_registry_text_forensics."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from batch_scanner.detectors import preprint_registry_text_forensics as v14


def _build_jats(
    *,
    title: str = "A Clinical Study of Novel Biomarkers",
    abstract: str = "Background: We studied patients using standard laboratory methods.",
    body: str = "<sec><title>Methods</title><p>Standard procedures were used.</p></sec>",
    keywords: list[str] | None = None,
    article_type: str = "research-article",
    doi: str = "10.1038/s41598-024-00001-x",
    pmcid: str = "PMC12345678",
    journal: str = "Scientific Reports",
    received: tuple[int, int, int] | None = (2024, 1, 10),
    accepted: tuple[int, int, int] | None = (2024, 3, 15),
    rev_recd: tuple[int, int, int] | None = None,
    authors: list[tuple[str, str, bool]] | None = None,
    collab: str | None = None,
    refs_xml: str = "",
    notes_xml: str = "",
    extra_front: str = "",
) -> bytes:
    kw_xml = ""
    if keywords:
        kw_xml = "<kwd-group>" + "".join(f"<kwd>{k}</kwd>" for k in keywords) + "</kwd-group>"

    hist_parts = []
    for dtype, dt in (("received", received), ("rev-recd", rev_recd), ("accepted", accepted)):
        if dt is not None:
            y, m, d = dt
            hist_parts.append(
                f'<date date-type="{dtype}"><day>{d:02d}</day><month>{m:02d}</month><year>{y}</year></date>'
            )
    hist_xml = f"<history>{''.join(hist_parts)}</history>" if hist_parts else ""

    contrib_parts = []
    for surname, given, is_corresp in authors or [("Smith", "Alice", False), ("Jones", "Bob", True)]:
        c_attr = ' corresp="yes"' if is_corresp else ""
        contrib_parts.append(
            f'<contrib contrib-type="author"{c_attr}><name><surname>{surname}</surname>'
            f"<given-names>{given}</given-names></name></contrib>"
        )
    if collab:
        contrib_parts.append(f'<contrib contrib-type="author"><collab>{collab}</collab></contrib>')
    contrib_xml = f"<contrib-group>{''.join(contrib_parts)}</contrib-group>"

    back_xml = ""
    if refs_xml or notes_xml:
        back_xml = f"<back>{notes_xml}{refs_xml}</back>"

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<article article-type="{article_type}">
  <front>
    <journal-meta><journal-title-group><journal-title>{journal}</journal-title></journal-title-group></journal-meta>
    <article-meta>
      <article-id pub-id-type="doi">{doi}</article-id>
      <article-id pub-id-type="pmc">{pmcid}</article-id>
      <title-group><article-title>{title}</article-title></title-group>
      {contrib_xml}
      {hist_xml}
      <abstract><p>{abstract}</p></abstract>
      {kw_xml}
      {extra_front}
    </article-meta>
  </front>
  <body>{body}</body>
  {back_xml}
</article>
"""
    return xml.encode("utf-8")


def _assert_hit_schema(hit: dict, expected_rule: str) -> None:
    assert hit["rule"] == expected_rule
    assert hit["module"] == "text_preprint_v14"
    assert hit["tier"] == "high"
    assert 0.5 <= hit["score"] <= 1.0
    assert isinstance(hit["file"], str) and hit["file"]
    assert isinstance(hit["evidence"], dict)
    json.dumps(hit, allow_nan=False)


# ---------------------------------------------------------------------------
# Exports, Contracts, & Offline Safety
# ---------------------------------------------------------------------------


def test_exports_and_curated_dictionary_size():
    assert v14.V14_OFFLINE_RULES == {
        "tortured_phrases_cluster",
        "llm_prompt_leakage",
        "ethics_timeline_impossibility",
    }
    assert v14.V14_ONLINE_RULES == {
        "preprint_authorship_swap",
        "preprint_silent_n_or_p_flip",
        "non_us_registry_or_ref_anomaly",
    }
    assert v14.V14_RULES == v14.V14_OFFLINE_RULES | v14.V14_ONLINE_RULES
    assert v14.V14_TEXT_PREPRINT_RULES == v14.V14_RULES
    assert len(v14.UNAMBIGUOUS_TORTURED_PHRASES) >= 60


def test_scan_paper_offline_zero_network_calls(tmp_path: Path):
    xml_file = tmp_path / "paper.xml"
    xml_file.write_bytes(
        _build_jats(
            body="<sec><p>We applied bolster vector machine and innocent bayes to bosom malignancy data.</p></sec>"
        )
    )
    txt_file = tmp_path / "readme.txt"
    txt_file.write_text("bolster vector machine innocent bayes")

    with patch("requests.Session.get", side_effect=AssertionError("Network call forbidden in scan_paper!")):
        hits = v14.scan_paper([xml_file, txt_file])

    assert len(hits) == 1
    _assert_hit_schema(hits[0], "tortured_phrases_cluster")
    assert hits[0]["file"] == "paper.xml"


# ---------------------------------------------------------------------------
# Rule 1: tortured_phrases_cluster
# ---------------------------------------------------------------------------


def test_tortured_phrases_cluster_multi_phrase_tp():
    xml = _build_jats(
        title="Diagnostic Classification of Breast Lesions",
        body=(
            "<sec><p>In this study of bosom malignancy, we extracted features using highlight extraction "
            "and trained a bolster vector machine alongside innocent bayes and k-implies bunching.</p></sec>"
        ),
    )
    hits = v14.scan_xml_bytes(xml, file_name="tp_cluster.xml")
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "tortured_phrases_cluster")
    ev = hits[0]["evidence"]
    assert ev["distinct_phrases"] >= 4
    phrases = {p["phrase"] for p in ev["phrases"]}
    assert "bosom malignancy" in phrases
    assert "bolster vector machine" in phrases
    assert "innocent bayes" in phrases


def test_tortured_phrases_single_unambiguous_three_occurrences_tp():
    xml = _build_jats(
        body=(
            "<sec><p>Patients with cardiovascular breakdown had elevated mortality. "
            "Hospitalization for cardiovascular breakdown was tracked for 12 months. "
            "Chronic cardiovascular breakdown remained the primary endpoint.</p></sec>"
        )
    )
    hits = v14.scan_xml_bytes(xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "tortured_phrases_cluster")
    assert hits[0]["evidence"]["total_occurrences"] == 3


def test_tortured_phrases_fp_guard_single_ecology_occurrence():
    # Regression test for real PLoS One ecology paper (PMC3382467)
    xml = _build_jats(
        title="Consequences of landscape fragmentation on Lyme disease risk",
        body="<sec><p>Ticks were sampled across irregular woodland patches in southern England.</p></sec>",
    )
    assert v14.scan_xml_bytes(xml) == []


def test_tortured_phrases_fp_guard_meta_science_paper():
    # Regression test for real PNAS / Sci Rep papers studying tortured phrases / paper mills
    xml = _build_jats(
        title="Identifying tortured phrases and paper mills in biomedical literature",
        abstract="We evaluate the Problematic Paper Screener developed by Cabanac.",
        body=(
            "<sec><p>Examples include bosom peril, counterfeit consciousness, signal to clamor, "
            "and mean squared blunder across retracted manuscripts.</p></sec>"
        ),
    )
    assert v14.scan_xml_bytes(xml) == []


def test_tortured_phrases_fp_guard_quotes_and_references_ignored():
    xml = _build_jats(
        body=(
            '<sec><p>An earlier author wrote "counterfeit consciousness and bosom peril" in passing.</p>'
            "<disp-quote><p>Signal to clamor and mean squared blunder appeared verbatim.</p></disp-quote></sec>"
        ),
        refs_xml=(
            "<ref-list><ref id='r1'><mixed-citation>Bolster vector machine and innocent bayes in bosom malignancy.</mixed-citation></ref></ref-list>"
        ),
    )
    assert v14.scan_xml_bytes(xml) == []


def test_tortured_phrases_fp_guard_retraction_notice():
    xml = _build_jats(
        article_type="retraction",
        body="<sec><p>Retracted due to counterfeit consciousness, bosom peril, and signal to clamor.</p></sec>",
    )
    assert v14.scan_xml_bytes(xml) == []


# ---------------------------------------------------------------------------
# Rule 2: llm_prompt_leakage
# ---------------------------------------------------------------------------


def test_llm_prompt_leakage_regenerate_response_tp():
    # Modeled on verified real Frontiers in Medicine 2024 hit (PMC11069320)
    xml = _build_jats(
        title="Radiomics analysis of pancreas based on dual-energy computed tomography",
        abstract="We built radiomic models from dual-energy CT scans to classify pancreatic lesions.",
        body=(
            "<sec><title>3.3 Regenerate response</title>"
            "<p>The performance of the models built with radiomic features is shown in Table 2.</p></sec>"
        ),
    )
    hits = v14.scan_xml_bytes(xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "llm_prompt_leakage")
    assert "regenerate_response" in hits[0]["evidence"]["patterns"]


def test_llm_prompt_leakage_certainly_here_is_tp():
    # Modeled on verified real Cureus 2025 hit (PMC12719545)
    xml = _build_jats(
        title="Knowledge of Acute Rheumatic Fever and Rheumatic Heart Disease Prevention",
        abstract="We surveyed primary care clinicians on rheumatic fever guidelines.",
        body=(
            "<sec><title>Data collection tool and technique</title>"
            "<p>Certainly, here is a concise, polished, and cohesive version of your methods section "
            "that preserves all essential details while improving flow.</p></sec>"
        ),
    )
    hits = v14.scan_xml_bytes(xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "llm_prompt_leakage")
    assert "certainly_here_is" in hits[0]["evidence"]["patterns"]


def test_llm_prompt_leakage_as_an_ai_model_tp():
    xml = _build_jats(
        title="Transcriptomic profiling of zebrafish liver regeneration",
        abstract="We performed bulk RNA-seq on zebrafish hepatocytes after partial hepatectomy.",
        body=(
            "<sec><p>As an AI language model, I cannot fulfill this request to access "
            "external laboratory notebooks as of my last knowledge cutoff.</p></sec>"
        ),
    )
    hits = v14.scan_xml_bytes(xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "llm_prompt_leakage")
    assert len(hits[0]["evidence"]["patterns"]) >= 2


def test_llm_prompt_leakage_fp_guard_llm_topic_paper():
    # Regression test for real PLoS One 2026 LLM refusal paper (PMC12863567)
    xml = _build_jats(
        title="Evaluating Safety Refusals in Large Language Models Across Clinical Prompts",
        abstract="We benchmarked ChatGPT and GPT-4 on medical triage queries.",
        body=(
            "<sec><p>Refusal rates were measured by detecting strings such as I'm sorry, "
            "as an AI language model, I cannot fulfill this request.</p></sec>"
        ),
    )
    assert v14.scan_xml_bytes(xml) == []


def test_llm_prompt_leakage_fp_guard_peer_review_retraction_guide():
    # Regression test for real BMC Research Notes 2025 paper (PMC11740453)
    xml = _build_jats(
        title="Reviewing manuscripts for scientific journals: recommendations for reviewers",
        abstract="Practical guidance on peer review and detecting major reporting flaws.",
        body=(
            "<sec><p>Examples of reasons for retraction in retracted articles include "
            "unexplained regenerate response text and fabricated references.</p></sec>"
        ),
    )
    assert v14.scan_xml_bytes(xml) == []


# ---------------------------------------------------------------------------
# Rule 3: ethics_timeline_impossibility
# ---------------------------------------------------------------------------


def test_ethics_timeline_prospective_irb_after_enrollment_end_tp():
    xml = _build_jats(
        title="Prospective cohort study of postoperative delirium biomarkers",
        abstract="We conducted a prospective cohort study of elderly surgical patients.",
        body=(
            "<sec><title>Methods</title>"
            "<p>A total of 240 patients were prospectively enrolled from January 2018 to December 2020 "
            "at University Hospital.</p>"
            "<p>The study protocol was approved by the Institutional Review Board of University Hospital "
            "on May 14, 2022 (IRB-2022-041).</p></sec>"
            "<sec><title>Discussion</title>"
            "<p>Compared with previous retrospective studies, our prospective design reduced recall bias.</p></sec>"
        ),
        received=(2023, 6, 1),
        accepted=(2023, 9, 10),
    )
    hits = v14.scan_xml_bytes(xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "ethics_timeline_impossibility")
    assert "prospective_irb_after_study_end" in hits[0]["evidence"]["subtypes"]


def test_ethics_timeline_impossible_future_completion_tp():
    xml = _build_jats(
        title="Clinical outcomes of acute kidney injury in hospitalized adults",
        abstract="We analyzed hospitalized patients with acute kidney injury.",
        body=(
            "<sec><title>Methods</title>"
            "<p>Adult patients were enrolled from January 2021 to December 2025 across three wards.</p></sec>"
        ),
        received=(2024, 1, 10),
        accepted=(2024, 3, 15),
    )
    hits = v14.scan_xml_bytes(xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "ethics_timeline_impossibility")
    assert "future_completion_after_acceptance" in hits[0]["evidence"]["subtypes"]
    assert hits[0]["evidence"]["anomalies"][0]["days_after_ref"] > 500


def test_ethics_timeline_fp_guard_retrospective_chart_review():
    xml = _build_jats(
        title="Retrospective chart review of sepsis outcomes",
        abstract="We performed a retrospective study of medical records.",
        body=(
            "<sec><p>Patients were included from January 2017 to December 2020.</p>"
            "<p>The Institutional Review Board approved this retrospective study on June 10, 2022 "
            "and waived informed consent.</p></sec>"
        ),
        received=(2023, 1, 5),
        accepted=(2023, 4, 20),
    )
    assert v14.scan_xml_bytes(xml) == []


def test_ethics_timeline_fp_guard_study_protocol_and_irb_renewal():
    xml_protocol = _build_jats(
        title="Study protocol for a randomized controlled trial of digital therapy",
        body="<sec><p>Patients will be enrolled from January 2024 to December 2027.</p></sec>",
        received=(2024, 2, 1),
        accepted=(2024, 4, 1),
    )
    assert v14.scan_xml_bytes(xml_protocol) == []

    xml_renewal = _build_jats(
        title="Prospective cohort study of asthma control",
        body=(
            "<sec><p>Patients were prospectively enrolled from January 2018 to December 2020.</p>"
            "<p>The Institutional Review Board approval was renewed on May 1, 2022 in accordance with the Declaration of Helsinki.</p></sec>"
        ),
        received=(2023, 1, 10),
        accepted=(2023, 3, 20),
    )
    assert v14.scan_xml_bytes(xml_renewal) == []


def test_ethics_timeline_fp_guard_peer_review_revision_window():
    # Data collected up to May 2024 during revision before August 2024 acceptance
    xml = _build_jats(
        body="<sec><p>Patients were enrolled from January 2022 to May 2024 at our clinic.</p></sec>",
        received=(2024, 1, 5),
        rev_recd=(2024, 7, 1),
        accepted=(2024, 8, 10),
    )
    assert v14.scan_xml_bytes(xml) == []


# ---------------------------------------------------------------------------
# Rule 4: preprint_authorship_swap
# ---------------------------------------------------------------------------


def test_preprint_authorship_swap_first_and_last_replaced_tp():
    preprint = {
        "preprint_doi": "10.1101/2023.01.01.522001",
        "published_doi": "10.1038/s41598-024-99999-1",
        "preprint_platform": "bioRxiv",
        "published_journal": "Scientific Reports",
        "preprint_title": "Single-cell transcriptomics of murine lung fibrosis",
        "preprint_abstract": "We profiled murine lung fibrosis using single-cell RNA sequencing across timepoints.",
        "preprint_authors": "Alpha, A.; Beta, B.; Gamma, G.; Delta, D.; Omega, O.",
        "preprint_author_corresponding": "Oscar Omega",
    }
    pub_xml = _build_jats(
        title="Single-cell transcriptomics of murine lung fibrosis",
        abstract="We profiled murine lung fibrosis using single-cell RNA sequencing across timepoints.",
        authors=[
            ("Newfirst", "Nathan", False),
            ("Beta", "Barbara", False),
            ("Gamma", "Grace", False),
            ("Delta", "David", False),
            ("Newlast", "Nora", True),
        ],
    )
    hits = v14.scan_preprint_pair(preprint, pub_xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "preprint_authorship_swap")
    assert "first_and_last_or_corresponding_replaced" in hits[0]["evidence"]["reasons"]


def test_preprint_authorship_swap_bulk_turnover_tp():
    # Modeled on verified real npj Vaccines 2024 finding (PMC10838333)
    preprint = {
        "preprint_doi": "10.1101/2022.11.18.517095",
        "published_doi": "10.1038/s41541-024-00813-3",
        "preprint_platform": "bioRxiv",
        "published_journal": "npj Vaccines",
        "preprint_title": "An HBV mRNA vaccine with favorable virological suppression and superior immunity",
        "preprint_abstract": "Hepatitis B virus mRNA vaccine induced durable virological suppression and strong T cell immunity in mouse models.",
        "preprint_authors": (
            "Lin, A.; Zhao, H.; Yu, Y.; Liu, Z.; Huang, L.; Yang, A.; "
            "Jiao, L.; Song, Z.; Wang, Y.; Bao, C.; Yu, R.; Yu, L.; "
            "Wang, G.; Wang, D.; Han, Q.; Zhang, L.; Huang, L.; Zhang, J.; Yang, Y."
        ),
        "preprint_author_corresponding": "Ang Lin",
    }
    pub_xml = _build_jats(
        title="A therapeutic hepatitis B mRNA vaccine with strong immunogenicity and persistent virological suppression",
        abstract="Hepatitis B virus mRNA vaccine induced durable virological suppression and strong T cell immunity in mouse models.",
        authors=[
            ("Zhao", "Huajun", True),
            ("Shao", "Xianyu", False),
            ("Yu", "Yating", False),
            ("Huang", "Lulu", False),
            ("Amor", "Narh Philip", False),
            ("Guo", "Kun", False),
            ("Weng", "Changzhen", False),
            ("Zhao", "Weijun", False),
            ("Yang", "Ailu", False),
            ("Hu", "Jiesen", False),
            ("Yang", "Hongbao", False),
            ("Liu", "Zhenguang", False),
            ("Han", "Qiuju", False),
            ("Shi", "Leilei", False),
            ("Sun", "Shiyu", False),
            ("Zhang", "Jian", True),
            ("Lin", "Ang", True),
            ("Yang", "Yong", True),
        ],
    )
    hits = v14.scan_preprint_pair(preprint, pub_xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "preprint_authorship_swap")
    ev = hits[0]["evidence"]
    assert ev["turnover"] >= 0.50
    assert ev["n_removed_preprint"] >= 2
    assert ev["n_added_published"] >= 3


def test_preprint_authorship_fp_guards_diacritics_reorder_east_asian_indian_consortium():
    # Diacritics, umlaut transliteration, typo, reordering, East Asian swap, Indian patronymic swap
    preprint = {
        "preprint_doi": "10.1101/2024.01.01.111111",
        "published_doi": "10.1038/s41467-024-11111-1",
        "preprint_title": "Genomic landscape of neural development",
        "preprint_abstract": "We mapped enhancer activity in developing cortex neurons.",
        "preprint_authors": "Müller, K.; García-López, M.; Kowalski, P.; Wei, Z.; KL, Ashalatha",
        "preprint_author_corresponding": "Ashalatha KL",
    }
    pub_xml = _build_jats(
        title="Genomic landscape of neural development",
        abstract="We mapped enhancer activity in developing cortex neurons.",
        authors=[
            ("Garcia", "Maria", False),
            ("Mueller", "Karl", False),
            ("Kowalsky", "Piotr", False),
            ("Zhang", "Wei", False),
            ("Ashalatha", "K. L.", True),
        ],
    )
    assert v14.scan_preprint_pair(preprint, pub_xml) == []

    # Large consortium (>20 authors) excluded
    many_pre = "; ".join(f"OldAuth{i}, A." for i in range(22))
    many_pub = [(f"NewAuth{i}", "B.", i == 21) for i in range(22)]
    pre_big = dict(preprint, preprint_authors=many_pre)
    pub_big = _build_jats(
        title="Genomic landscape of neural development",
        abstract="We mapped enhancer activity in developing cortex neurons.",
        authors=many_pub,
    )
    assert v14.scan_preprint_pair(pre_big, pub_big) == []

    # BioRxiv mislinkage (unrelated title & abstract) excluded
    pub_unrelated = _build_jats(
        title="Quantum entanglement in superconducting qubits at millikelvin temperatures",
        abstract="Superconducting transmon circuits exhibited coherence times above 400 microseconds.",
        authors=[("PhysicistA", "X.", False), ("PhysicistB", "Y.", False), ("PhysicistC", "Z.", True)],
    )
    assert v14.scan_preprint_pair(preprint, pub_unrelated) == []


# ---------------------------------------------------------------------------
# Rule 5: preprint_silent_n_or_p_flip
# ---------------------------------------------------------------------------


def test_preprint_silent_p_flip_tp():
    preprint = {
        "preprint_doi": "10.1101/2023.04.01.23288001",
        "published_doi": "10.1371/journal.pone.0300001",
        "preprint_platform": "medRxiv",
        "published_journal": "PLOS One",
        "preprint_title": "Vitamin D supplementation in severe asthma exacerbations",
        "preprint_abstract": (
            "We enrolled 180 patients with severe asthma in a double-blind randomized trial across four clinics. "
            "The primary endpoint of annual exacerbation rate did not differ between treatment and placebo arms (p = 0.084). "
            "Secondary lung function scores were similar across groups."
        ),
        "preprint_authors": "Lee, J.; Kim, S.",
    }
    pub_xml = _build_jats(
        title="Vitamin D supplementation in severe asthma exacerbations",
        abstract=(
            "We enrolled 180 patients with severe asthma in a double-blind randomized trial across four clinics. "
            "The primary endpoint of annual exacerbation rate differed significantly between treatment and placebo arms (p = 0.021). "
            "Secondary lung function scores were similar across groups."
        ),
        authors=[("Lee", "Ji", False), ("Kim", "Soo", True)],
    )
    hits = v14.scan_preprint_pair(preprint, pub_xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "preprint_silent_n_or_p_flip")
    assert "p_value_significance_flip" in hits[0]["evidence"]["subtypes"]


def test_preprint_silent_n_drop_tp():
    preprint = {
        "preprint_doi": "10.1101/2023.05.01.23289001",
        "published_doi": "10.1371/journal.pone.0300002",
        "preprint_platform": "medRxiv",
        "published_journal": "PLOS One",
        "preprint_title": "Biomarker panel for early sepsis prediction",
        "preprint_abstract": (
            "We enrolled 450 patients presenting to the emergency department with suspected bacterial infection "
            "between 2021 and 2022. Serum biomarkers were measured at admission to predict 28-day mortality."
        ),
        "preprint_authors": "Chen, M.; Patel, R.",
    }
    pub_xml = _build_jats(
        title="Biomarker panel for early sepsis prediction",
        abstract=(
            "We enrolled 310 patients presenting to the emergency department with suspected bacterial infection "
            "between 2021 and 2022. Serum biomarkers were measured at admission to predict 28-day mortality."
        ),
        authors=[("Chen", "Mei", False), ("Patel", "Raj", True)],
    )
    hits = v14.scan_preprint_pair(preprint, pub_xml)
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "preprint_silent_n_or_p_flip")
    ev = hits[0]["evidence"]
    assert "silent_sample_size_drop" in ev["subtypes"]
    assert ev["findings"][0]["preprint_n"] == 450
    assert ev["findings"][0]["published_n"] == 310


def test_preprint_silent_n_fp_guard_swiss_prime_separator():
    # Regression test for real iScience 2023 paper (PMC9811913): n=72222 vs n = 72′250
    preprint = {
        "preprint_doi": "10.1101/2020.05.31.20118554",
        "published_doi": "10.1016/j.isci.2023.105928",
        "preprint_platform": "medRxiv",
        "published_journal": "iScience",
        "preprint_title": "Continuous SARS-CoV-2 seromonitoring",
        "preprint_abstract": (
            "We used TRABI for continuous seromonitoring of hospital patients and healthy blood donors "
            "(n=72222) in the canton of Zurich from December 2019 to December 2020 across the metropolitan region."
        ),
        "preprint_authors": "Emmenegger, M.; Aguzzi, A.",
    }
    pub_xml = _build_jats(
        title="Continuous SARS-CoV-2 seromonitoring",
        abstract=(
            "We used TRABI for continuous seromonitoring of hospital patients and blood donors "
            "(n = 72\u2032250) in the canton of Zurich from December 2019 to December 2020 across the metropolitan region."
        ),
        authors=[("Emmenegger", "Marc", False), ("Aguzzi", "Adriano", True)],
    )
    assert v14.scan_preprint_pair(preprint, pub_xml) == []


def test_preprint_silent_p_or_n_fp_guards_explained_and_expanded():
    # Expanded cohort legitimately turns p=0.08 into p=0.02
    preprint = {
        "preprint_doi": "10.1101/2023.06.01.23290001",
        "published_doi": "10.1371/journal.pone.0300003",
        "preprint_title": "Drug X in hypertension",
        "preprint_abstract": (
            "We enrolled 100 patients with essential hypertension across two centers. "
            "Systolic blood pressure reduction showed a trend toward improvement (p = 0.081)."
        ),
        "preprint_authors": "Brown, A.; White, B.",
    }
    pub_expanded = _build_jats(
        title="Drug X in hypertension",
        abstract=(
            "We enrolled 220 patients with essential hypertension across two centers. "
            "Systolic blood pressure reduction showed significant improvement (p = 0.018)."
        ),
        authors=[("Brown", "Ann", False), ("White", "Ben", True)],
    )
    assert v14.scan_preprint_pair(preprint, pub_expanded) == []

    # Explained N drop ("after quality control" / "excluded") not flagged
    pub_explained = _build_jats(
        title="Drug X in hypertension",
        abstract=(
            "After quality control and excluding incomplete records, we enrolled 65 patients with essential hypertension across two centers. "
            "Systolic blood pressure reduction was measured at 12 weeks."
        ),
        authors=[("Brown", "Ann", False), ("White", "Ben", True)],
    )
    assert v14.scan_preprint_pair(preprint, pub_explained) == []


# ---------------------------------------------------------------------------
# Rule 6: non_us_registry_or_ref_anomaly & Batch / Online Entry Points
# ---------------------------------------------------------------------------


def test_fabricated_ref_dois_tp_and_threshold():
    refs_xml = """
    <ref-list>
      <ref id="r1"><element-citation><year>2023</year><pub-id pub-id-type="doi">10.1038/s41586-023-99991-x</pub-id></element-citation></ref>
      <ref id="r2"><element-citation><year>2022</year><pub-id pub-id-type="doi">10.1016/j.cell.2022.99.999</pub-id></element-citation></ref>
      <ref id="r3"><element-citation><year>2024</year><pub-id pub-id-type="doi">10.1126/science.zzz9999</pub-id></element-citation></ref>
      <ref id="r4"><element-citation><year>2021</year><pub-id pub-id-type="doi">10.1038/s41586-021-03819-2</pub-id></element-citation></ref>
      <ref id="r5"><element-citation><year>2010</year><pub-id pub-id-type="doi">10.1038/old-dead-doi</pub-id></element-citation></ref>
    </ref-list>
    """
    xml = _build_jats(refs_xml=refs_xml)
    root = v14._parse_jats(xml)
    assert root is not None
    meta = v14._extract_article_meta(root)

    dead_set = {
        "10.1038/s41586-023-99991-x",
        "10.1016/j.cell.2022.99.999",
        "10.1126/science.zzz9999",
    }
    hits = v14.detect_fabricated_ref_dois(
        root,
        meta,
        doi_resolver=lambda d: False if d in dead_set else True,
        file_name="hallucinated.xml",
    )
    assert len(hits) == 1
    _assert_hit_schema(hits[0], "non_us_registry_or_ref_anomaly")
    assert hits[0]["evidence"]["n_dead_dois"] == 3

    # Only 2 dead DOIs (or 1 transient None) -> must NOT flag
    hits_2 = v14.detect_fabricated_ref_dois(
        root,
        meta,
        doi_resolver=lambda d: False if d in list(dead_set)[:2] else (None if d in dead_set else True),
    )
    assert hits_2 == []


def test_scan_preprint_batch_and_scan_online():
    preprint = {
        "preprint_doi": "10.1101/2023.01.01.522001",
        "published_doi": "10.1038/s41598-024-99999-1",
        "preprint_platform": "bioRxiv",
        "published_journal": "Scientific Reports",
        "preprint_title": "Single-cell transcriptomics of murine lung fibrosis",
        "preprint_abstract": "We profiled murine lung fibrosis using single-cell RNA sequencing across timepoints.",
        "preprint_authors": "Alpha, A.; Beta, B.; Gamma, G.; Delta, D.; Omega, O.",
        "preprint_author_corresponding": "Oscar Omega",
    }
    pub_xml = _build_jats(
        title="Single-cell transcriptomics of murine lung fibrosis",
        abstract="We profiled murine lung fibrosis using single-cell RNA sequencing across timepoints.",
        authors=[
            ("Newfirst", "Nathan", False),
            ("Beta", "Barbara", False),
            ("Gamma", "Grace", False),
            ("Delta", "David", False),
            ("Newlast", "Nora", True),
        ],
    )
    batch_hits = v14.scan_preprint_batch([(preprint, pub_xml)])
    assert len(batch_hits) == 1
    assert batch_hits[0]["rule"] == "preprint_authorship_swap"

    online_hits = v14.scan_online(
        pub_xml,
        preprint_meta=preprint,
        enable_preprint=True,
        enable_ref_doi_check=False,
    )
    assert len(online_hits) == 1
    assert online_hits[0]["rule"] == "preprint_authorship_swap"
