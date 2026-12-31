from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_db_invariants, seed_big_pharma_corpus as seeder  # noqa: E402
from scripts.lib import blood_runner as worker  # noqa: E402


def _make_inst(
    iid: str,
    name: str,
    *,
    country: str = "US",
    inst_type: str = "company",
    lineage: list[str] | None = None,
) -> dict[str, Any]:
    full_id = f"https://openalex.org/{iid}"
    lin = [f"https://openalex.org/{x}" for x in (lineage or [iid])]
    return {
        "id": full_id,
        "display_name": name,
        "country_code": country,
        "type": inst_type,
        "lineage": lin,
    }


def _make_work(
    *,
    work_id: str = "https://openalex.org/W1000001",
    pmcid: str | None = "https://www.ncbi.nlm.nih.gov/pmc/articles/9876543",
    pmid: str | None = "https://pubmed.ncbi.nlm.nih.gov/38000001",
    doi: str | None = "https://doi.org/10.1038/s41586-024-00001-1",
    title: str = "Phase 3 randomized clinical trial of novel monoclonal antibody",
    journal: str = "Nature",
    year: int = 2024,
    citations: int = 120,
    work_type: str = "article",
    authorships: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ids: dict[str, Any] = {"openalex": work_id}
    if doi:
        ids["doi"] = doi
    if pmcid:
        ids["pmcid"] = pmcid
    if pmid:
        ids["pmid"] = pmid
    if authorships is None:
        authorships = [
            {
                "author_position": "first",
                "is_corresponding": True,
                "countries": ["US"],
                "institutions": [_make_inst("I180857899", "Pfizer (United States)")],
                "raw_affiliation_strings": ["Pfizer Inc., New York, NY, USA"],
            }
        ]
    return {
        "id": work_id,
        "doi": doi,
        "ids": ids,
        "title": title,
        "type": work_type,
        "publication_year": year,
        "cited_by_count": citations,
        "primary_location": {"source": {"display_name": journal}},
        "authorships": authorships,
    }


def test_roster_has_25_unique_brands_and_clean_ids():
    assert len(seeder.PHARMA_ROSTER) == 25
    brands = [c.brand for c in seeder.PHARMA_ROSTER]
    assert len(set(brands)) == 25
    for c in seeder.PHARMA_ROSTER:
        assert c.openalex_lineage_ids
        for iid in (*c.openalex_lineage_ids, *c.extra_known_ids):
            assert iid.startswith("I") and iid[1:].isdigit()
            assert iid not in seeder.EXCLUDED_INSTITUTION_IDS


@pytest.mark.parametrize(
    ("inst", "expected_brand"),
    [
        (_make_inst("I180857899", "Pfizer (United States)"), "Pfizer"),
        (
            _make_inst(
                "I189718659",
                "Pfizer (United Kingdom)",
                country="GB",
                lineage=["I180857899", "I189718659"],
            ),
            "Pfizer",
        ),
        (
            _make_inst(
                "I183934855",
                "Genentech",
                lineage=["I118019719", "I129302853", "I183934855"],
            ),
            "Roche",
        ),
        (
            _make_inst(
                "I1285764155",
                "Merck & Co., Inc., Rahway, NJ, USA (United States)",
            ),
            "Merck & Co",
        ),
        (
            _make_inst(
                "I4210087189",
                "MSD (UK) Limited (United Kingdom)",
                country="GB",
                lineage=["I1285764155", "I4210087189"],
            ),
            "Merck & Co",
        ),
        (
            _make_inst(
                "I4405282460",
                "Janssen Research & Development (United States)",
                lineage=["I1330063522", "I4405282460"],
            ),
            "Johnson & Johnson",
        ),
        (
            _make_inst(
                "I4210139498",
                "Allergan (United States)",
                lineage=["I2948728702", "I4210139498"],
            ),
            "AbbVie",
        ),
        (
            _make_inst(
                "I4387155837",
                "Celgene (United States)",
                lineage=["I4210091812", "I4387155837"],
            ),
            "Bristol Myers Squibb",
        ),
        (_make_inst("I4210125492", "Alexion Pharmaceuticals (United States)"), "AstraZeneca"),
        (_make_inst("I99319750", "Seagen (United States)"), "Pfizer"),
        (_make_inst("I4210103149", "ViiV Healthcare (United Kingdom)", country="GB"), "GSK"),
        (
            _make_inst(
                "I4388891806",
                "Sandoz Group AG (Switzerland)",
                country="CH",
                lineage=["I1283582996", "I4388891806"],
            ),
            "Novartis",
        ),
        (
            _make_inst(
                "I4387155000",
                "Shire (United States)",
                lineage=["I44892455", "I4210140176", "I4387155000"],
            ),
            "Takeda",
        ),
        (_make_inst("I4405261804", "Kite Pharma (United States)"), "Gilead"),
        (
            _make_inst(
                "I4210106615",
                "Novo Nordisk (United States)",
                lineage=["I189090001", "I2801134892", "I4210106615"],
            ),
            "Novo Nordisk",
        ),
        (_make_inst("I85722119", "UCB Pharma (Belgium)", country="BE"), "UCB"),
    ],
)
def test_match_institution_brand_positive(inst, expected_brand):
    assert seeder.match_institution_brand(inst) == expected_brand


@pytest.mark.parametrize(
    "inst",
    [
        _make_inst("I164928964", "Merck KGaA, Darmstadt (Germany)", country="DE"),
        _make_inst(
            "I4405266695",
            "Merck Healthcare KGaA, Darmstadt (Germany)",
            country="DE",
            lineage=["I164928964", "I4405266695"],
        ),
        _make_inst("I4405272585", "MilliporeSigma (United States)", country="US"),
        _make_inst("I4387155949", "Sigma-Aldrich (United States)", country="US"),
        _make_inst(
            "I4210111614",
            "EMD Serono, Inc. (United States)",
            country="US",
            lineage=["I164928964", "I4210111614"],
        ),
        _make_inst(
            "I4210123531",
            "Merck Biopharma Co., Ltd. (Japan)",
            country="JP",
            lineage=["I164928964", "I4210123531"],
        ),
        _make_inst(
            "I95457486",
            "University of California, Berkeley",
            country="US",
            inst_type="education",
        ),
        _make_inst(
            "I2801134892",
            "Novo Nordisk Foundation",
            country="DK",
            inst_type="facility",
        ),
        _make_inst(
            "I4391767703",
            "Novo Nordisk Foundation Center for Basic Metabolic Research",
            country="DK",
            inst_type="other",
            lineage=["I2801134892", "I4391767703"],
        ),
        _make_inst("I4405291570", "SeaGen Aquaculture (Australia)", country="AU"),
        _make_inst("I4391767726", "Genentech Foundation", country="US", inst_type="nonprofit"),
        _make_inst("I4210149382", "Johnson Space Center", country="US", inst_type="facility"),
        _make_inst(
            "I4405262945",
            'Instituto de Historia Antigua, Medieval y Moderna "Prof. José Luis Romero"',
            country="AR",
            inst_type="education",
        ),
    ],
)
def test_match_institution_brand_exclusions(inst):
    assert seeder.match_institution_brand(inst) is None


def test_raw_affiliation_merck_kgaa_and_subsidiaries():
    assert seeder.match_text_brands("Merck & Co., Inc., Rahway, NJ, USA") == {"Merck & Co"}
    assert seeder.match_text_brands("Merck Sharp & Dohme LLC, Kenilworth, NJ") == {"Merck & Co"}
    assert seeder.match_text_brands("MSD (UK) Limited, London, UK") == {"Merck & Co"}
    assert seeder.match_text_brands("Sanofi Genzyme, Cambridge, MA, USA") == {"Sanofi"}
    assert seeder.match_text_brands("MedImmune LLC, Gaithersburg, MD, USA") == {"AstraZeneca"}
    assert seeder.match_text_brands("Seattle Genetics, Bothell, WA, USA") == {"Pfizer"}

    # Strict exclusions
    assert seeder.match_text_brands("Merck KGaA, Darmstadt, Germany") == set()
    assert seeder.match_text_brands("MilliporeSigma, Burlington, MA, USA") == set()
    assert seeder.match_text_brands("EMD Millipore Corporation, Billerica, MA") == set()
    assert seeder.match_text_brands("EMD Serono Research & Development Institute") == set()
    assert seeder.match_text_brands("Sigma-Aldrich Co., St. Louis, MO, USA") == set()
    assert seeder.match_text_brands("Merck, Darmstadt, Germany") == set()
    assert seeder.match_text_brands("Merck, Germany") == set()
    assert seeder.match_text_brands("Medical Sciences Division (MSD), University of Oxford") == set()
    assert seeder.match_text_brands("UCB, Berkeley, CA, USA") == set()
    assert seeder.match_text_brands("Novo Nordisk Foundation Center, Copenhagen") == set()

    # Co-occurrence with Merck KGaA in separate semicolon segment still keeps Pfizer
    assert seeder.match_text_brands(
        "Merck KGaA, Darmstadt, Germany; Pfizer Inc., Groton, CT, USA"
    ) == {"Pfizer"}


def test_pharma_led_detection_and_us_classification():
    academic = {
        "author_position": "first",
        "is_corresponding": False,
        "countries": ["GB"],
        "institutions": [
            _make_inst("I40120149", "University of Oxford", country="GB", inst_type="education")
        ],
        "raw_affiliation_strings": ["University of Oxford, Oxford, UK"],
    }
    middle_pharma = {
        "author_position": "middle",
        "is_corresponding": False,
        "countries": ["CH"],
        "institutions": [_make_inst("I1283582996", "Novartis (Switzerland)", country="CH")],
        "raw_affiliation_strings": ["Novartis Pharma AG, Basel, Switzerland"],
    }
    last_academic = {
        "author_position": "last",
        "is_corresponding": True,
        "countries": ["GB"],
        "institutions": [
            _make_inst("I40120149", "University of Oxford", country="GB", inst_type="education")
        ],
        "raw_affiliation_strings": ["University of Oxford, Oxford, UK"],
    }

    non_led = seeder.classify_authorships([academic, middle_pharma, last_academic])
    assert non_led == {
        "brands": ["Novartis"],
        "lead_brands": [],
        "is_pharma_led": False,
        "is_us": False,
    }

    # Middle corresponding author at pharma counts as pharma-led
    middle_corr = dict(middle_pharma, is_corresponding=True)
    corr_led = seeder.classify_authorships([academic, middle_corr, last_academic])
    assert corr_led["is_pharma_led"] is True
    assert corr_led["lead_brands"] == ["Novartis"]

    # Last author at US pharma
    last_us_pharma = {
        "author_position": "last",
        "is_corresponding": False,
        "countries": ["US"],
        "institutions": [_make_inst("I168537998", "Eli Lilly (United States)", country="US")],
        "raw_affiliation_strings": ["Eli Lilly and Company, Indianapolis, IN, USA"],
    }
    last_led = seeder.classify_authorships([academic, middle_pharma, last_us_pharma])
    assert last_led == {
        "brands": ["Eli Lilly", "Novartis"],
        "lead_brands": ["Eli Lilly"],
        "is_pharma_led": True,
        "is_us": True,
    }


def test_pmcid_pmid_doi_normalization():
    assert seeder.normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/7745181") == "PMC7745181"
    assert seeder.normalize_pmcid("https://pmc.ncbi.nlm.nih.gov/articles/PMC10987654/") == "PMC10987654"
    assert seeder.normalize_pmcid("pmc123456") == "PMC123456"
    assert seeder.normalize_pmcid("7745181") == "PMC7745181"
    assert seeder.normalize_pmcid("") is None
    assert seeder.normalize_pmcid("not-a-pmcid") is None

    assert seeder.normalize_pmid("https://pubmed.ncbi.nlm.nih.gov/33301246") == "33301246"
    assert seeder.normalize_pmid("33301246") == "33301246"
    assert seeder.normalize_pmid(None) is None

    assert (
        seeder.normalize_doi("https://doi.org/10.1038/S41586-024-07123-4")
        == "10.1038/s41586-024-07123-4"
    )
    assert seeder.normalize_doi("doi: 10.1056/NEJMoa2034577") == "10.1056/nejmoa2034577"
    assert seeder.normalize_doi("https://dx.doi.org/10.7554/eLife.12345") == "10.7554/elife.12345"
    assert seeder.normalize_doi("not-a-doi") is None


def test_priority_score_bounds_and_components():
    # Exact floor and ceiling
    floor = seeder.compute_priority_score(
        is_pharma_led=False,
        has_source_data=False,
        is_us=False,
        is_flagship=False,
        citations=0,
        year=2015,
    )
    assert floor == 15000.0

    ceiling = seeder.compute_priority_score(
        is_pharma_led=True,
        has_source_data=True,
        is_us=True,
        is_flagship=True,
        citations=10_000_000,
        year=2026,
    )
    assert ceiling == 25000.0

    # Check exact deltas for each flag at citations=0, year=2015
    assert (
        seeder.compute_priority_score(
            is_pharma_led=True, has_source_data=False, is_us=False, is_flagship=False, citations=0, year=2015
        )
        == 18000.0
    )
    assert (
        seeder.compute_priority_score(
            is_pharma_led=False, has_source_data=True, is_us=False, is_flagship=False, citations=0, year=2015
        )
        == 17500.0
    )
    assert (
        seeder.compute_priority_score(
            is_pharma_led=False, has_source_data=False, is_us=True, is_flagship=False, citations=0, year=2015
        )
        == 17000.0
    )
    assert (
        seeder.compute_priority_score(
            is_pharma_led=False, has_source_data=False, is_us=False, is_flagship=True, citations=0, year=2015
        )
        == 16500.0
    )

    # Sweep combinations and extreme values to verify strict [15000, 25000] bounds
    for led in (False, True):
        for sd in (False, True):
            for us in (False, True):
                for fl in (False, True):
                    for cites in (-5, 0, 1, 50, 5000, 10**9):
                        for yr in (None, 2015, 2021, 2024, 2026):
                            s = seeder.compute_priority_score(
                                is_pharma_led=led,
                                has_source_data=sd,
                                is_us=us,
                                is_flagship=fl,
                                citations=cites,
                                year=yr,
                            )
                            assert 15000.0 <= s <= 25000.0


def test_work_to_candidate_and_non_pmc_springer():
    work = _make_work()
    cand = seeder.work_to_candidate(work, seeded_at="2026-12-31")
    assert cand is not None
    assert cand.pmcid == "PMC9876543"
    assert cand.pmid == "38000001"
    assert cand.doi == "10.1038/s41586-024-00001-1"
    assert cand.corpus_source == "pmc_oa"
    assert cand.has_source_data is True
    assert cand.is_flagship is True
    assert cand.predicted_grade == "S"
    assert 15000.0 <= cand.priority_score <= 25000.0
    assert cand.impact_signals() == {
        "big_pharma": {
            "cohort": "top25_big_pharma",
            "brands": ["Pfizer"],
            "lead_brands": ["Pfizer"],
            "is_pharma_led": True,
            "is_us": True,
            "seeded_at": "2026-12-31",
        }
    }

    # Correction notice is filtered out
    corr = _make_work(title="Author Correction: Phase 3 randomized clinical trial")
    assert seeder.work_to_candidate(corr, seeded_at="2026-12-31") is None

    # Merck KGaA-only paper is rejected
    kgaa = _make_work(
        authorships=[
            {
                "author_position": "first",
                "is_corresponding": True,
                "countries": ["DE"],
                "institutions": [_make_inst("I164928964", "Merck KGaA, Darmstadt (Germany)", country="DE")],
                "raw_affiliation_strings": ["Merck KGaA, Darmstadt, Germany"],
            }
        ]
    )
    assert seeder.work_to_candidate(kgaa, seeded_at="2026-12-31") is None

    # Non-PMC Springer Nature article ignored by default, included when enabled
    non_pmc = _make_work(pmcid=None, pmid="https://pubmed.ncbi.nlm.nih.gov/39111111")
    assert seeder.work_to_candidate(non_pmc, seeded_at="2026-12-31", allow_non_pmc_springer=False) is None
    sn = seeder.work_to_candidate(non_pmc, seeded_at="2026-12-31", allow_non_pmc_springer=True)
    assert sn is not None
    assert sn.pmcid == "PMID39111111"
    assert sn.corpus_source == "springer_nature"


def test_resumable_cache_and_cursor_pagination(tmp_path):
    w1 = _make_work(
        work_id="https://openalex.org/W1",
        pmcid="https://www.ncbi.nlm.nih.gov/pmc/articles/1111111",
        citations=500,
    )
    w2 = _make_work(
        work_id="https://openalex.org/W2",
        pmcid="https://www.ncbi.nlm.nih.gov/pmc/articles/2222222",
        citations=200,
    )
    w3 = _make_work(
        work_id="https://openalex.org/W3",
        pmcid="https://www.ncbi.nlm.nih.gov/pmc/articles/3333333",
        citations=50,
    )

    class FakeClient:
        def __init__(self):
            self.calls = []
            self.stats = {"requests": 0, "retries": 0}

        def get(self, endpoint, params):
            assert endpoint == "works"
            self.calls.append(params["cursor"])
            self.stats["requests"] += 1
            if params["cursor"] == "*":
                return {
                    "meta": {"count": 3, "next_cursor": "CUR_PAGE_2"},
                    "results": [w1, w2],
                }
            if params["cursor"] == "CUR_PAGE_2":
                return {
                    "meta": {"count": 3, "next_cursor": None},
                    "results": [w3],
                }
            raise AssertionError(f"Unexpected cursor {params['cursor']}")

    cache_file = tmp_path / "works.jsonl"
    roster = [seeder.BRAND_BY_LOWER["pfizer"]]

    # First run with limit=2 fetches page 1 only and saves cursor CUR_PAGE_2
    c1 = FakeClient()
    res1, st1 = seeder.fetch_and_classify_works(
        c1,
        roster=roster,
        min_year=2015,
        max_year=2026,
        limit=2,
        us_only=False,
        include_non_pmc_springer=False,
        sort="cited_by_count:desc",
        cache_file=cache_file,
        refresh_cache=False,
        skip_resolve_institutions=True,
        seeded_at="2026-12-31",
    )
    assert [c.pmcid for c in res1] == ["PMC1111111", "PMC2222222"]
    assert c1.calls == ["*"]
    assert st1["completed"] is False

    # Second run with same limit=2 uses cache with 0 API calls
    c2 = FakeClient()
    res2, st2 = seeder.fetch_and_classify_works(
        c2,
        roster=roster,
        min_year=2015,
        max_year=2026,
        limit=2,
        us_only=False,
        include_non_pmc_springer=False,
        sort="cited_by_count:desc",
        cache_file=cache_file,
        refresh_cache=False,
        skip_resolve_institutions=True,
        seeded_at="2026-12-31",
    )
    assert [c.pmcid for c in res2] == ["PMC1111111", "PMC2222222"]
    assert c2.calls == []
    assert st2["cached_works_loaded"] == 2

    # Third run with limit=0 resumes seamlessly at CUR_PAGE_2 and completes
    c3 = FakeClient()
    res3, st3 = seeder.fetch_and_classify_works(
        c3,
        roster=roster,
        min_year=2015,
        max_year=2026,
        limit=0,
        us_only=False,
        include_non_pmc_springer=False,
        sort="cited_by_count:desc",
        cache_file=cache_file,
        refresh_cache=False,
        skip_resolve_institutions=True,
        seeded_at="2026-12-31",
    )
    assert [c.pmcid for c in res3] == ["PMC1111111", "PMC2222222", "PMC3333333"]
    assert c3.calls == ["CUR_PAGE_2"]
    assert st3["completed"] is True


def test_upsert_idempotency_and_non_destructive_semantics(scratch_db):
    c_new = seeder.work_to_candidate(
        _make_work(
            pmcid="PMC7000001",
            pmid="39000001",
            doi="https://doi.org/10.1038/s41591-025-00001-1",
            journal="Nature Medicine",
            year=2025,
            citations=85,
        ),
        seeded_at="2026-12-31",
    )
    c_scanned = seeder.work_to_candidate(
        _make_work(
            pmcid="PMC7000002",
            pmid="39000002",
            doi="https://doi.org/10.1038/s41467-023-00002-2",
            title="Full Title From OpenAlex For Scanned Paper",
            journal="Nature Communications",
            year=2023,
            citations=250,
        ),
        seeded_at="2026-12-31",
    )
    c_breaking = seeder.work_to_candidate(
        _make_work(
            pmcid="PMC7000003",
            pmid="39000003",
            doi="https://doi.org/10.1056/NEJMoa2500003",
            title="OpenAlex Title Should Not Overwrite Existing",
            journal="New England Journal of Medicine",
            year=2025,
            citations=15,
        ),
        seeded_at="2026-12-31",
    )
    c_private = seeder.work_to_candidate(
        _make_work(
            pmcid="PMC7000004",
            pmid="39000004",
            doi="https://doi.org/10.1371/journal.pmed.1000004",
            journal="PLOS Medicine",
            year=2024,
            citations=40,
        ),
        seeded_at="2026-12-31",
    )
    assert c_new and c_scanned and c_breaking and c_private

    with psycopg.connect(
        seeder.audit_db.require_env("DATABASE_URL"),
        row_factory=dict_row,
    ) as conn:
        with conn.transaction():
            conn.execute("TRUNCATE TABLE grade_s_candidates")
            # Pre-seed 3 existing rows with different statuses/priorities/privacy
            conn.execute(
                """
                INSERT INTO grade_s_candidates (
                    pmcid, pmid, doi, title, journal, year, citations,
                    corpus_source, source_urls, has_source_data,
                    predicted_grade, priority_score, impact_signals, scan_status
                ) VALUES (
                    'PMC7000002', NULL, '', '', '', NULL, 12,
                    'nih_author_manuscript', '{"xml": "s3://pmc/PMC7000002.xml"}'::jsonb, FALSE,
                    'B', 420.0, '{"v6_done": true}'::jsonb, 'scanned_clean'
                )
                """
            )
            conn.execute(
                """
                INSERT INTO grade_s_candidates (
                    pmcid, pmid, doi, title, journal, year, citations,
                    corpus_source, source_urls, has_source_data,
                    predicted_grade, priority_score, impact_signals, scan_status
                ) VALUES (
                    'PMC7000003', '39000003', '10.1056/nejmoa2500003',
                    'Existing Curated Title', 'NEJM', 2025, 999,
                    'blast_radius_pmc', '{}'::jsonb, FALSE,
                    'S', 75000.0, '{"blast_radius": {"critical": true}}'::jsonb, 'pending'
                )
                """
            )
            conn.execute(
                """
                INSERT INTO grade_s_candidates (
                    pmcid, pmid, doi, title, journal, year, citations,
                    corpus_source, has_source_data, predicted_grade, priority_score,
                    impact_signals, scan_status, is_private, private_scope
                ) VALUES (
                    'PMC7000004', '39000004', '10.1371/journal.pmed.1000004',
                    'Private Biotech Diligence Paper', 'PLOS Medicine', 2024, 40,
                    'pmc_oa', FALSE, 'A', 500.0,
                    '{"existing_key": 1}'::jsonb, 'pending', TRUE, 'public_biotech'
                )
                """
            )

        # Include a duplicate pmcid in the batch to prove pre-deduplication prevents CardinalityViolation
        stats1 = seeder.upsert_candidates(
            conn,
            [c_new, c_new, c_scanned, c_breaking, c_private],
            batch_size=2,
        )
        assert stats1["total"] == 4
        assert stats1["inserted"] == 1
        assert stats1["updated"] == 3

        # Re-running the exact same upsert is idempotent
        stats2 = seeder.upsert_candidates(
            conn,
            [c_new, c_scanned, c_breaking, c_private],
            batch_size=500,
        )
        assert stats2["inserted"] == 0
        assert stats2["updated"] == 4

        rows = {
            r["pmcid"]: r
            for r in conn.execute("SELECT * FROM grade_s_candidates").fetchall()
        }

        # 1. Freshly inserted row
        r_new = rows["PMC7000001"]
        assert r_new["scan_status"] == "pending"
        assert r_new["is_private"] is False
        assert r_new["corpus_source"] == "pmc_oa"
        assert r_new["has_source_data"] is True
        assert 15000.0 <= r_new["priority_score"] <= 25000.0
        assert r_new["impact_signals"]["big_pharma"]["cohort"] == "top25_big_pharma"

        # 2. Existing scanned_clean row: scan_status & corpus_source & existing impact_signals preserved,
        #    blank metadata filled, priority boosted, has_source_data upgraded.
        r_scan = rows["PMC7000002"]
        assert r_scan["scan_status"] == "scanned_clean"
        assert r_scan["corpus_source"] == "nih_author_manuscript"
        assert r_scan["pmid"] == "39000002"
        assert r_scan["doi"] == "10.1038/s41467-023-00002-2"
        assert r_scan["title"] == "Full Title From OpenAlex For Scanned Paper"
        assert r_scan["journal"] == "Nature Communications"
        assert r_scan["year"] == 2023
        assert r_scan["citations"] == 250
        assert r_scan["has_source_data"] is True
        assert r_scan["predicted_grade"] == "S"
        assert r_scan["priority_score"] == c_scanned.priority_score
        assert r_scan["source_urls"]["xml"] == "s3://pmc/PMC7000002.xml"
        assert "pmc" in r_scan["source_urls"]
        assert r_scan["impact_signals"]["v6_done"] is True
        assert r_scan["impact_signals"]["big_pharma"]["cohort"] == "top25_big_pharma"

        # 3. Existing 75,000 breaking/blast-radius spike: priority NEVER downgraded, title/citations preserved
        r_brk = rows["PMC7000003"]
        assert r_brk["priority_score"] == 75000.0
        assert r_brk["title"] == "Existing Curated Title"
        assert r_brk["citations"] == 999
        assert r_brk["corpus_source"] == "blast_radius_pmc"
        assert r_brk["impact_signals"]["blast_radius"] == {"critical": True}
        assert r_brk["impact_signals"]["big_pharma"]["cohort"] == "top25_big_pharma"

        # 4. Existing private row: is_private and private_scope untouched
        r_priv = rows["PMC7000004"]
        assert r_priv["is_private"] is True
        assert r_priv["private_scope"] == "public_biotech"
        assert r_priv["impact_signals"]["existing_key"] == 1
        assert r_priv["impact_signals"]["big_pharma"]["cohort"] == "top25_big_pharma"

    # Fresh-connection readback verification passes
    seeder.verify_upserts([c_new, c_scanned, c_breaking, c_private])

    # Batch worker claims public pending rows in priority_score DESC order (skipping private & scanned_clean)
    with worker.connect() as wdb:
        first_claim = worker.claim(wdb, "test-big-pharma-job", 1, "all")
        second_claim = worker.claim(wdb, "test-big-pharma-job", 1, "all")
        third_claim = worker.claim(wdb, "test-big-pharma-job", 10, "all")
        assert [r["pmcid"] for r in first_claim] == ["PMC7000003"]
        assert [r["pmcid"] for r in second_claim] == ["PMC7000001"]
        assert third_claim == []

    # Strict DB invariants pass with 0 errors and 0 warnings
    with psycopg.connect(seeder.audit_db.require_env("DATABASE_URL"), autocommit=True) as inv_conn:
        errors, warnings = check_db_invariants.check_invariants(inv_conn)
        assert errors == []
        assert warnings == []
