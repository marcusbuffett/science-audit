"""Offline controls for clinical trial registration, table arithmetic and registry comparisons."""

import json

import pytest
from lxml import etree

from batch_scanner.detectors import xml_forensics_v4 as v4
from batch_scanner.detectors import xml_forensics_v7 as v7
from scripts import clinical_trial_registry_audit as audit


@pytest.mark.parametrize(
    "statement,expected",
    [
        (
            "After a median follow-up of 3 years. (Funded by Novo Nordisk; ClinicalTrials.gov number, <ext-link>NCT01179048</ext-link>.)",
            "NCT01179048",
        ),
        (
            "This trial is registered with ClinicalTrials.gov, number NCT03036124.",
            "NCT03036124",
        ),
        (
            "<title>Trial Registration</title><p>ClinicalTrials.gov Identifier: NCT01131676</p>",
            "NCT01131676",
        ),
        ("Trial registration ISRCTN 12345678.", "ISRCTN12345678"),
        ("Trial registration: EudraCT number 2019-123456-78.", "2019-123456-78"),
        (
            "Registration: URL: https://clinicaltrials.gov; Unique identifier: NCT12345678",
            "NCT12345678",
        ),
        ("Clinical trial information: ClinicalTrials.gov NCT12345678", "NCT12345678"),
        (
            "An earlier trial (ClinicalTrials.gov NCT11111111) was small. Trial registration: NCT22222222.",
            "NCT22222222",
        ),
        (
            "A previous trial (ClinicalTrials.gov number, NCT11111111) reported this.",
            None,
        ),
        ("This was a secondary analysis of trial registration NCT11111111.", None),
        ("Trial registration: NCT12345678 and NCT87654321", None),
    ],
)
def test_registration(statement, expected):
    root = etree.XML(f"<article><abstract>{statement}</abstract></article>")
    assert v4._own_trial(root) == expected


def test_secondary_title():
    root = etree.XML(
        "<article><front><article-title>Post-hoc analysis of trial</article-title><abstract>Trial registration: NCT12345678</abstract></front></article>"
    )
    assert v4._own_trial(root) is None


def table(tmp_path, caption, rows):
    def tr(row):
        return "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"

    path = tmp_path / "trial.xml"
    path.write_text(
        f"<article><body><table-wrap><caption><p>{caption}</p></caption><table><thead>{tr(['Characteristic', 'Treatment (N=100)', 'Placebo (N=150)', 'Total (N=250)'])}</thead><tbody>{''.join(map(tr, rows))}</tbody></table></table-wrap></body></article>"
    )
    return {h["rule"]: h["evidence"]["rows"] for h in v7.scan_xml(path)}


def test_row_denominators(tmp_path):
    rows = [
        ["Women, n/N (%)", "33/99 (33.3)", "50/148 (34)", "83/247 (33.6)"],
        ["History, n/N (%)", "10/80 (12.5)", "20/110 (18.2)", "30/190 (15.8)"],
    ]
    assert not table(tmp_path, "Table 1 Baseline characteristics", rows)
    rows[1][1] = "10/80 (22.5)"
    rows[0][3] = "85/247 (34.4)"
    hits = table(tmp_path, "Primary outcomes", rows)
    assert hits["fraction_pct_mismatch"][0]["exact_pct"] == 12.5
    assert hits["arm_sum_mismatch"][0]["gap"] == 2


def test_consort(tmp_path):
    rows = [
        ["Randomized", "100", "150", "250"],
        ["Completed", "93", "141", "235"],
        ["Age", "52", "53", "53"],
    ]
    assert table(tmp_path, "CONSORT participant flow", rows)["arm_sum_mismatch"][0][
        "arms"
    ] == [93, 141]
    rows[1][3] = "234"
    assert not table(tmp_path, "CONSORT participant flow", rows)


def study(effect="Hazard Ratio (HR)", values=("0.868", "0.778", "0.968"), level="95"):
    def milestone(key, counts):
        return {
            "type": key,
            "achievements": [
                {"groupId": str(i), "numSubjects": str(n)} for i, n in enumerate(counts)
            ],
        }

    analysis = {
        "paramType": effect,
        "paramValue": values[0],
        "ciLowerLimit": values[1],
        "ciUpperLimit": values[2],
        "ciPctValue": level,
    }
    return {
        "protocolSection": {
            "designModule": {"enrollmentInfo": {"count": 12345}},
            "identificationModule": {"nctId": "NCT01179048"},
        },
        "resultsSection": {
            "participantFlowModule": {
                "periods": [
                    {
                        "milestones": [
                            milestone("STARTED", [4668, 4672]),
                            milestone("COMPLETED", [4529, 4513]),
                        ]
                    }
                ]
            },
            "outcomeMeasuresModule": {
                "outcomeMeasures": [
                    {"type": "PRIMARY", "analyses": [analysis, analysis]}
                ]
            },
        },
    }


def test_participant_flow():
    s = study()
    text = "9,340 patients underwent randomization. 9042 patients completed the study."
    checks = audit.reconcile(s, text)
    assert [c["posted"] for c in checks] == [9340, 9042]
    assert all(c["match"] for c in checks)
    assert not audit.reconcile(s, "We randomly assigned 9400 patients.")[0]["match"]
    assert not audit.reconcile(
        s, "7020 patients were treated. We evaluated 17,160 patients."
    )
    s["resultsSection"]["participantFlowModule"]["periods"] *= 2
    assert not audit.reconcile(s, text)


@pytest.mark.parametrize(
    "values,printed,level",
    [
        (
            ("0.868", "0.778", "0.968"),
            "hazard ratio, 0.87; 95% confidence interval [CI], 0.78 to 0.97",
            "95",
        ),
        (("0.74", "0.65", "0.85"), "HR 0.74 (95% CI 0.65–0.85)", "95"),
        (
            ("0.86", "0.74", "0.99"),
            "hazard ratio in the empagliflozin group, 0.86; 95.02% confidence interval, 0.74 to 0.99",
            "95.02",
        ),
    ],
)
def test_trial_controls(values, printed, level):
    checks = audit.reconcile(
        study(values=values, level=level),
        "The primary outcome occurred less often (" + printed + ").",
    )
    assert [c["metric"] for c in checks] == ["HR", "ci_lower", "ci_upper"]
    assert all(c["match"] for c in checks)


@pytest.mark.parametrize("label", ["HR", "RR", "OR"])
def test_injected_effect(label):
    text = f"Primary endpoint: {label} 0.93, 95% CI 0.78–1.12."
    checks = audit.reconcile(study(label), text)
    assert [c["metric"] for c in checks if not c["match"]] == [label, "ci_upper"]
    assert not audit.reconcile(study(label), text.replace("Primary", "Secondary"))
    assert not audit.rounded_equal("0.87", "0.88")


def test_events():
    s = study()
    outcome = s["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][0]
    outcome.update(
        unitOfMeasure="Participants",
        denoms=[{"counts": [{"groupId": "A", "value": "2373"}]}],
        classes=[
            {"categories": [{"measurements": [{"groupId": "A", "value": "386"}]}]}
        ],
    )
    text = "The primary outcome occurred in 386 of 2373 patients."
    assert audit.reconcile(s, text)[0]["match"]
    assert not audit.reconcile(s, text.replace("386", "396"))[0]["match"]
    outcome["unitOfMeasure"] = "percentage of subjects"
    outcome["classes"][0]["categories"][0]["measurements"][0]["value"] = "16.3"
    assert audit.reconcile(s, text)[0]["match"]


def test_cli(monkeypatch, capsys):
    s = study()
    s["protocolSection"]["referencesModule"] = {
        "references": [{"type": "DERIVED", "pmid": "123"}]
    }

    def get(url, **params):
        assert url == audit.API and params["filter.ids"] == "NCT01179048"
        assert (
            params["filter.overallStatus"] == "COMPLETED"
            and "HasResults" in params["query.term"]
        )
        return type("Response", (), {"json": lambda self: {"studies": [s]}})()

    def fetch(db, ids):
        if db == "pmc":
            return etree.XML(
                "<article><body><p>9340 patients were randomized.</p></body></article>"
            )
        return etree.XML("""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
        <ISOAbbreviation>N Engl J Med</ISOAbbreviation><ArticleTitle>Trial</ArticleTitle>
        <AbstractText>We randomly assigned patients. The primary safety outcome occurred less often.</AbstractText>
        </MedlineCitation><ArticleId IdType="pmc">PMC123</ArticleId></PubmedArticle></PubmedArticleSet>""")

    monkeypatch.setattr(audit, "get", get)
    monkeypatch.setattr(audit, "fetch", fetch)
    monkeypatch.setattr(
        "sys.argv", ["audit", "--nct", "NCT01179048", "--journal", "NEJM", "--dry-run"]
    )
    assert audit.main() == 0
    paper = json.loads(capsys.readouterr().out)["studies"][0]["publications"][0]
    assert paper["checks"][0]["source"] == "pmc"
    assert not audit.primary_publication(
        "Subgroup analysis", "Randomized trial primary outcome", "NCT01179048"
    )


def test_header_denominator_lower_bound(tmp_path):
    rows = [["Women, n (%)", "33 (33)", "50 (33.3)", "83 (33.2)"]]
    assert not table(tmp_path, "Baseline", rows)
    rows[0][1] = "33 (37)"  # missing cases may shrink the denominator
    assert not table(tmp_path, "Baseline", rows)
    rows[0][1] = "33 (23)"
    assert table(tmp_path, "Baseline", rows)["fraction_pct_mismatch"][0]["gap"] == 9.5


def test_fda_protocol_match(monkeypatch):
    import pymupdf

    s = study()
    s["protocolSection"]["identificationModule"]["orgStudyIdInfo"] = {
        "id": "EX2211-3748"
    }
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Protocol EX2211 3748")
        data = pdf.tobytes()

    def get(url, **params):
        if url.endswith(".pdf"):
            return type("Pdf", (), {"content": data})()
        assert params["search"] == 'application_number:"NDA022341"'
        doc = {"type": "Review", "url": "https://www.accessdata.fda.gov/review.pdf"}
        return type(
            "Response",
            (),
            {
                "json": lambda self: {
                    "results": [{"submissions": [{"application_docs": [doc]}]}]
                }
            },
        )()

    monkeypatch.setattr(audit, "get", get)
    assert audit.fda_link(s, "NDA022341")["reviews"][0]["match_page"] == 1


def test_abstract_background_citation():
    root = etree.XML("""<article><abstract>
    <sec><title>Background</title><p>ClinicalTrials.gov number, NCT12345678.</p></sec>
    <sec><title>Trial Registration</title><p>NCT01179048</p></sec></abstract></article>""")
    assert v4._own_trial(root) == "NCT01179048"


def test_row_percentages(tmp_path):
    rows = [["Women, n (%)", "90 (45)", "110 (55)", "200 (100)"]]
    assert not table(tmp_path, "Baseline", rows)


# ---------------------------------------------------------------------------
# ClinicalTrials.gov v2 SAE / All-Cause Mortality Cross-Checks & hint_ncts
# ---------------------------------------------------------------------------


def _ctgov_jats(
    *,
    title: str = "A Phase 3 Randomized Trial of Drug X versus Placebo in Heart Failure",
    abstract: str = "",
    methods: str = "Patients were randomized 1:1 to Drug X or placebo.",
    results: str = "",
    pmid: str = "39000123",
    pmcid: str = "PMC9100123",
    article_type: str = "research-article",
) -> bytes:
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<article article-type="{article_type}">
  <front>
    <article-meta>
      <article-id pub-id-type="pmcid">{pmcid}</article-id>
      <article-id pub-id-type="pmid">{pmid}</article-id>
      <title-group><article-title>{title}</article-title></title-group>
      <abstract><p>{abstract}</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec><title>Methods</title><p>{methods}</p></sec>
    <sec><title>Results</title><p>{results}</p></sec>
  </body>
</article>"""
    return xml.encode("utf-8")


def _ctgov_ae_study(
    *,
    nct_id: str = "NCT05551234",
    status: str = "COMPLETED",
    enrollment: int = 303,
    event_groups: list[dict] | None = None,
    periods: int = 1,
    refs: list[dict] | None = None,
    ae_time_frame: str = "Up to 52 weeks",
    brief_title: str = "Phase 3 Randomized Trial of Drug X vs Placebo in Heart Failure",
) -> dict:
    groups = (
        event_groups
        if event_groups is not None
        else [
            {
                "id": "EG000",
                "title": "Drug X",
                "deathsNumAffected": 4,
                "deathsNumAtRisk": 151,
                "seriousNumAffected": 22,
                "seriousNumAtRisk": 151,
            },
            {
                "id": "EG001",
                "title": "Placebo",
                "deathsNumAffected": 3,
                "deathsNumAtRisk": 152,
                "seriousNumAffected": 14,
                "seriousNumAtRisk": 152,
            },
        ]
    )
    flow_periods = [
        {
            "title": f"Period {idx + 1}",
            "milestones": [
                {
                    "type": "STARTED",
                    "achievements": [
                        {"groupId": "FG000", "numSubjects": "151"},
                        {"groupId": "FG001", "numSubjects": "152"},
                    ],
                }
            ],
        }
        for idx in range(periods)
    ]
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id, "briefTitle": brief_title},
            "statusModule": {"overallStatus": status},
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": ["PHASE3"],
                "enrollmentInfo": {"count": enrollment, "type": "ACTUAL"},
            },
            "referencesModule": {
                "references": refs
                if refs is not None
                else [{"pmid": "39000123", "type": "RESULT"}]
            },
        },
        "resultsSection": {
            "participantFlowModule": {
                "groups": [
                    {"id": "FG000", "title": "Drug X"},
                    {"id": "FG001", "title": "Placebo"},
                ],
                "periods": flow_periods,
            },
            "adverseEventsModule": {
                "timeFrame": ae_time_frame,
                "eventGroups": groups,
            },
        },
    }


def test_ctgov_zero_deaths_contradiction_true_positive():
    from batch_scanner.detectors import clinical_omics_registry as reg

    xml = _ctgov_jats(
        abstract="In this randomized trial (ClinicalTrials.gov, NCT05551234), 303 patients were randomized.",
        results="Safety was favorable and no deaths occurred during the study.",
    )
    study = _ctgov_ae_study()
    client = reg.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = reg.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert "adverse_events_zero_deaths_contradiction" in hits[0]["evidence"]["subchecks"]
    detail = hits[0]["evidence"]["details"][0]
    assert detail["ctgov_total_deaths"] == 7
    assert detail["ctgov_deaths_at_risk"] == 303


def test_ctgov_zero_sae_contradiction_true_positive():
    from batch_scanner.detectors import clinical_omics_registry as reg

    xml = _ctgov_jats(
        abstract="In this randomized trial (ClinicalTrials.gov, NCT05551234), 303 patients were randomized.",
        results="Overall tolerability was high and there were no serious adverse events.",
    )
    study = _ctgov_ae_study(
        event_groups=[
            {
                "id": "EG000",
                "title": "Drug X",
                "deathsNumAffected": 0,
                "deathsNumAtRisk": 151,
                "seriousNumAffected": 9,
                "seriousNumAtRisk": 151,
            },
            {
                "id": "EG001",
                "title": "Placebo",
                "deathsNumAffected": 0,
                "deathsNumAtRisk": 152,
                "seriousNumAffected": 6,
                "seriousNumAtRisk": 152,
            },
        ]
    )
    client = reg.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = reg.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits) == 1
    assert "adverse_events_zero_sae_contradiction" in hits[0]["evidence"]["subchecks"]
    assert hits[0]["evidence"]["details"][0]["ctgov_total_serious"] == 15


def test_ctgov_arm_denominator_deaths_and_sae_numeric_mismatch():
    from batch_scanner.detectors import clinical_omics_registry as reg

    study = _ctgov_ae_study(
        event_groups=[
            {
                "id": "EG000",
                "title": "Drug X",
                "deathsNumAffected": 18,
                "deathsNumAtRisk": 151,
                "seriousNumAffected": 28,
                "seriousNumAtRisk": 151,
            },
            {
                "id": "EG001",
                "title": "Placebo",
                "deathsNumAffected": 12,
                "deathsNumAtRisk": 152,
                "seriousNumAffected": 20,
                "seriousNumAtRisk": 152,
            },
        ]
    )
    client = reg.RegistryClient(ctgov_fetcher=lambda _: study)

    xml_deaths = _ctgov_jats(
        abstract="In this randomized trial (ClinicalTrials.gov, NCT05551234), 303 patients were randomized.",
        results="All-cause deaths occurred in 5 of 151 patients in the Drug X arm and 12 of 152 patients in the placebo arm.",
    )
    hits_d = reg.scan_xml_bytes(xml_deaths, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits_d) == 1
    assert "adverse_events_deaths_count_contradiction" in hits_d[0]["evidence"]["subchecks"]
    assert hits_d[0]["evidence"]["details"][0]["paper_deaths"] == 5
    assert hits_d[0]["evidence"]["details"][0]["ctgov_deaths"] == 18

    xml_sae = _ctgov_jats(
        abstract="In this randomized trial (ClinicalTrials.gov, NCT05551234), 303 patients were randomized.",
        results="Serious adverse events were experienced by 8 of 151 patients in the Drug X arm and 20 of 152 patients in the placebo arm.",
    )
    hits_s = reg.scan_xml_bytes(xml_sae, client=client, enable_carlisle=False, enable_geo=False)
    assert len(hits_s) == 1
    assert "adverse_events_sae_count_contradiction" in hits_s[0]["evidence"]["subchecks"]
    assert hits_s[0]["evidence"]["details"][0]["paper_serious_affected"] == 8
    assert hits_s[0]["evidence"]["details"][0]["ctgov_serious_affected"] == 28


@pytest.mark.parametrize(
    "results_sentence",
    [
        "No treatment-related deaths occurred during the study.",
        "No drug-related deaths were reported.",
        "No deaths were attributed to study medication.",
        "No deaths were considered related to Drug X.",
        "No cardiovascular deaths occurred during follow-up.",
        "No deaths occurred in the placebo group.",
        "No deaths occurred during the double-blind phase.",
        "At the primary data cutoff, no deaths were observed.",
        "No treatment-related serious adverse events were reported.",
        "No drug-related serious adverse events occurred.",
        "No serious adverse events led to discontinuation.",
        "No treatment-emergent serious adverse events were observed.",
        "No serious adverse events occurred in the elderly subgroup.",
        # Event count (not affected participants) must not trigger participant-count mismatch
        "A total of 45 serious adverse events occurred in 151 patients in the Drug X arm.",
        # Small discrepancy below threshold (<5 absolute gap or <25% relative gap)
        "Serious adverse events were experienced by 19 of 151 patients in the Drug X arm.",
        # ITT denominator ambiguity
        "In the intention-to-treat population, deaths occurred in 5 of 151 patients.",
    ],
)
def test_ctgov_ae_false_positive_guards(results_sentence):
    from batch_scanner.detectors import clinical_omics_registry as reg

    xml = _ctgov_jats(
        abstract="In this randomized trial (ClinicalTrials.gov, NCT05551234), 303 patients were randomized.",
        results=results_sentence,
    )
    study = _ctgov_ae_study()
    client = reg.RegistryClient(ctgov_fetcher=lambda _: study)
    hits = reg.scan_xml_bytes(xml, client=client, enable_carlisle=False, enable_geo=False)
    assert hits == []


def test_ctgov_ae_skips_multi_period_extension_and_below_threshold_counts():
    from batch_scanner.detectors import clinical_omics_registry as reg

    xml = _ctgov_jats(
        abstract="In this randomized trial (ClinicalTrials.gov, NCT05551234), 303 patients were randomized.",
        results="No deaths occurred and there were no serious adverse events.",
    )
    # Multi-period / open-label extension study -> must not false-fire on study-level zero claim
    study_ext = _ctgov_ae_study(
        periods=2,
        event_groups=[
            {
                "id": "EG000",
                "title": "Double-Blind Part: Drug X",
                "deathsNumAffected": 0,
                "deathsNumAtRisk": 151,
                "seriousNumAffected": 2,
                "seriousNumAtRisk": 151,
            },
            {
                "id": "EG001",
                "title": "Open-Label Extension: Drug X",
                "deathsNumAffected": 5,
                "deathsNumAtRisk": 120,
                "seriousNumAffected": 12,
                "seriousNumAtRisk": 120,
            },
        ],
    )
    client_ext = reg.RegistryClient(ctgov_fetcher=lambda _: study_ext)
    assert reg.scan_xml_bytes(xml, client=client_ext, enable_carlisle=False, enable_geo=False) == []

    # Below thresholds: 2 deaths (<3) and 4 SAEs (<5) -> must not fire
    study_small = _ctgov_ae_study(
        event_groups=[
            {
                "id": "EG000",
                "title": "Drug X",
                "deathsNumAffected": 1,
                "deathsNumAtRisk": 151,
                "seriousNumAffected": 2,
                "seriousNumAtRisk": 151,
            },
            {
                "id": "EG001",
                "title": "Placebo",
                "deathsNumAffected": 1,
                "deathsNumAtRisk": 152,
                "seriousNumAffected": 2,
                "seriousNumAtRisk": 152,
            },
        ]
    )
    client_small = reg.RegistryClient(ctgov_fetcher=lambda _: study_small)
    assert reg.scan_xml_bytes(xml, client=client_small, enable_carlisle=False, enable_geo=False) == []


def test_ctgov_hint_ncts_fallback_and_strict_relevance_guards():
    from batch_scanner.detectors import clinical_omics_registry as reg

    # Paper does NOT contain the NCT string in XML, only resolved via candidate hint_ncts
    xml_no_nct = _ctgov_jats(
        abstract="In this double-blind randomized controlled trial, 303 patients were randomized to Drug X or placebo.",
        results="Safety was favorable and no deaths occurred during the study.",
        pmid="39000123",
    )
    study = _ctgov_ae_study(nct_id="NCT05551234", refs=[{"pmid": "39000123", "type": "RESULT"}])
    client = reg.RegistryClient(ctgov_fetcher=lambda nct: study if nct == "NCT05551234" else None)

    # Without hint_ncts: no hit
    assert reg.scan_xml_bytes(xml_no_nct, client=client, enable_carlisle=False, enable_geo=False) == []

    # With verified candidate hint_ncts: resolves via RESULT PMID and catches zero-deaths mismatch
    hits = reg.scan_xml_bytes(
        xml_no_nct,
        client=client,
        enable_carlisle=False,
        enable_geo=False,
        hint_ncts=["NCT05551234"],
    )
    assert len(hits) == 1
    assert hits[0]["evidence"]["nct_id"] == "NCT05551234"
    assert hits[0]["evidence"]["nct_source"] == "candidate_hint"
    assert "adverse_events_zero_deaths_contradiction" in hits[0]["evidence"]["subchecks"]

    # Guard 1: If PMID is only a BACKGROUND reference on CT.gov -> MUST NOT fire!
    study_bg = _ctgov_ae_study(
        nct_id="NCT05551234",
        refs=[{"pmid": "39000123", "type": "BACKGROUND"}],
        brief_title="Unrelated Dermatology Study",
    )
    client_bg = reg.RegistryClient(ctgov_fetcher=lambda _: study_bg)
    assert (
        reg.scan_xml_bytes(
            xml_no_nct,
            client=client_bg,
            enable_carlisle=False,
            enable_geo=False,
            hint_ncts=["NCT05551234"],
        )
        == []
    )

    # Guard 2: Subgroup / secondary analysis paper -> MUST NOT fire even with hint_ncts!
    xml_subgroup = _ctgov_jats(
        title="Subgroup analysis of Drug X in elderly heart failure patients",
        abstract="In this subgroup analysis of the randomized trial, 120 patients were evaluated.",
        results="No deaths occurred during the study.",
        pmid="39000123",
    )
    assert (
        reg.scan_xml_bytes(
            xml_subgroup,
            client=client,
            enable_carlisle=False,
            enable_geo=False,
            hint_ncts=["NCT05551234"],
        )
        == []
    )

    # Guard 3: Multi-trial pooled paper mentioning 2 NCTs in XML -> MUST NOT fall back to hint_ncts!
    xml_pooled = _ctgov_jats(
        abstract="Pooled trial registrations NCT01111111 and NCT02222222 enrolled patients.",
        results="No deaths occurred during the study.",
        pmid="39000123",
    )
    assert (
        reg.scan_xml_bytes(
            xml_pooled,
            client=client,
            enable_carlisle=False,
            enable_geo=False,
            hint_ncts=["NCT05551234"],
        )
        == []
    )


def test_worker_extract_candidate_ncts_and_forwards_hints(tmp_path, monkeypatch):
    from batch_scanner import worker
    from batch_scanner.detectors import clinical_omics_registry as reg

    # Helper deduplicates NCTs from citing_ncts (list or JSON string) and impact_signals.ctgov.nct_ids
    assert worker._extract_candidate_ncts(
        {
            "citing_ncts": ["NCT01111111", "nct02222222"],
            "impact_signals": {"ctgov": {"nct_ids": ["NCT02222222", "NCT03333333"]}},
        }
    ) == ["NCT01111111", "NCT02222222", "NCT03333333"]
    assert worker._extract_candidate_ncts(
        {
            "citing_ncts": '["NCT04444444"]',
            "impact_signals": '{"ctgov": {"nct_ids": ["NCT05555555"]}}',
        }
    ) == ["NCT04444444", "NCT05555555"]
    assert worker._extract_candidate_ncts(None) == []

    # Verify worker.scan forwards hint_ncts and enables CT.gov in normal mode when hints exist
    (tmp_path / "article.xml").write_bytes(
        _ctgov_jats(abstract="A randomized trial.", results="No deaths occurred.")
    )
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    monkeypatch.setattr(worker.xml_forensics_v4, "scan_xml", lambda *a, **kw: [])
    monkeypatch.setattr(worker.xml_forensics_v5, "scan_xml", lambda *a, **kw: [])
    monkeypatch.setattr(worker.xml_forensics_v7, "scan_xml", lambda *a, **kw: [])
    monkeypatch.setattr(worker.clinical_diag_forensics, "scan", lambda *a, **kw: [])
    monkeypatch.setattr(worker.preprint_registry_text_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.reagent_bio_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.microdata_psychometrics_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.omics_deg_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.qpcr_pharma_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.genetics_pk_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.materials_physics_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.discovery_flywheel_v18, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(worker.closures_v20, "scan_paper", lambda *a, **kw: [])

    seen = []

    def spy_scan_xml(xf, **kw):
        seen.append(kw)
        return []

    monkeypatch.setattr(reg, "scan_xml", spy_scan_xml)
    worker.scan(tmp_path, hint_ncts=["NCT05551234"])
    assert len(seen) == 1
    assert seen[0]["enable_ctgov"] is True
    assert seen[0]["hint_ncts"] == ["NCT05551234"]

    # Without hint_ncts: enable_ctgov stays False
    seen.clear()
    worker.scan(tmp_path)
    assert len(seen) == 1
    assert seen[0]["enable_ctgov"] is False
    assert seen[0]["hint_ncts"] is None

