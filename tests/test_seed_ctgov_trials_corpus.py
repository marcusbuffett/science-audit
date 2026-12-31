"""Unit tests for scripts/seed_ctgov_trials_corpus.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import seed_ctgov_trials_corpus as seeder


def _make_study(
    *,
    nct_id: str = "NCT01234567",
    sponsor: str = "Acme Pharma Inc",
    sponsor_class: str = "INDUSTRY",
    phases: list[str] | None = None,
    enrollment: int = 350,
    status: str = "COMPLETED",
    references: list[dict] | None = None,
    event_groups: list[dict] | None = None,
) -> dict:
    study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": nct_id,
                "briefTitle": f"Trial {nct_id} of Drug X",
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": sponsor, "class": sponsor_class},
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": phases if phases is not None else ["PHASE3"],
                "enrollmentInfo": {"count": enrollment, "type": "ACTUAL"},
            },
            "statusModule": {
                "overallStatus": status,
                "primaryCompletionDateStruct": {"date": "2023-06", "type": "ACTUAL"},
            },
            "referencesModule": {
                "references": references
                if references is not None
                else [{"pmid": "38000001", "type": "RESULT"}]
            },
        }
    }
    if event_groups is not None:
        study["resultsSection"] = {"adverseEventsModule": {"eventGroups": event_groups}}
    return study


# ---------------------------------------------------------------------------
# 1. Pagination, Filtering & Caching
# ---------------------------------------------------------------------------


def test_fetch_ctgov_studies_pagination_dedup_and_cache(tmp_path: Path):
    pages = {
        None: {
            "studies": [
                _make_study(nct_id="NCT00000001"),
                _make_study(nct_id="NCT00000002"),
            ],
            "nextPageToken": "tok-2",
        },
        "tok-2": {
            "studies": [
                _make_study(nct_id="NCT00000002"),  # duplicate across page boundary
                _make_study(nct_id="NCT00000003"),
                _make_study(nct_id="NCT00000004"),
            ],
            "nextPageToken": "tok-3",
        },
    }
    seen_params: list[dict] = []

    def fake_fetch(params: dict) -> dict:
        seen_params.append(dict(params))
        return pages[params.get("pageToken")]

    cache_file = tmp_path / "ctgov_cache.jsonl.gz"
    studies = seeder.fetch_ctgov_studies(
        max_studies=3,
        page_size=2,
        cache_file=cache_file,
        fetch_page=fake_fetch,
    )
    assert len(studies) == 3
    assert [
        s["protocolSection"]["identificationModule"]["nctId"] for s in studies
    ] == ["NCT00000001", "NCT00000002", "NCT00000003"]
    assert len(seen_params) == 2
    assert "AREA[LeadSponsorClass]INDUSTRY" in seen_params[0]["filter.advanced"]
    assert "AREA[HasResults]true" in seen_params[0]["filter.advanced"]
    assert seen_params[1]["pageToken"] == "tok-2"
    assert cache_file.is_file()

    # Reload from cache without touching fetch_page
    def boom(_params):
        raise AssertionError("should have loaded from cache")

    cached = seeder.fetch_ctgov_studies(cache_file=cache_file, fetch_page=boom)
    assert len(cached) == 3
    assert (
        seeder.build_ctgov_filter(include_non_industry=True) == "AREA[HasResults]true"
    )


# ---------------------------------------------------------------------------
# 2. RESULT vs DERIVED vs BACKGROUND Reference Filtering & AE Parsing
# ---------------------------------------------------------------------------


def test_parse_ctgov_study_filters_background_and_prioritizes_result():
    study = _make_study(
        nct_id="NCT04444444",
        references=[
            {"pmid": "11111111", "type": "BACKGROUND"},
            {"pmid": "22222222", "type": "DERIVED"},
            {"pmid": "22222222", "type": "RESULT"},  # RESULT must override DERIVED
            {"pmid": "33333333", "type": "DERIVED"},
            {"pmid": "not-a-pmid", "type": "RESULT"},
        ],
        event_groups=[
            {
                "id": "EG000",
                "deathsNumAffected": 4,
                "deathsNumAtRisk": 120,
                "seriousNumAffected": 18,
                "seriousNumAtRisk": 120,
                "otherNumAffected": 65,
            },
            {
                "id": "EG001",
                "deathsNumAffected": 2,
                "deathsNumAtRisk": 118,
                "seriousNumAffected": 12,
                "seriousNumAtRisk": 118,
                "otherNumAffected": 52,
            },
        ],
    )
    rec = seeder.parse_ctgov_study(study)
    assert rec is not None
    assert "11111111" not in rec.references
    assert rec.references == {"22222222": "RESULT", "33333333": "DERIVED"}
    assert rec.deaths_affected == 6
    assert rec.deaths_at_risk == 238
    assert rec.serious_affected == 30
    assert rec.serious_at_risk == 238
    assert rec.other_affected == 117
    assert rec.event_group_count == 2


# ---------------------------------------------------------------------------
# 3. Priority Score Band Strictly in [10000.0, 14999.0]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,expected_min,expected_max",
    [
        ({}, 10000.0, 10000.0),
        ({"phases": ["PHASE2"], "enrollment": 50, "citations": 0, "year": 2015}, 10000.0, 10000.0),
        ({"phases": ["PHASE3"], "enrollment": 150, "has_result_ref": False}, 11900.0, 11900.0),
        (
            {
                "phases": ["PHASE3"],
                "journal": "N Engl J Med",
                "enrollment": 500,
                "has_result_ref": True,
                "citations": 50000,
                "year": 2026,
            },
            14999.0,
            14999.0,
        ),
        (
            {
                "phases": ["PHASE4"],
                "journal": "The Lancet Oncology",
                "enrollment": 10000,
                "has_result_ref": True,
                "citations": 9999999,
                "year": 2026,
            },
            14999.0,
            14999.0,
        ),
    ],
)
def test_priority_score_strictly_bounded_in_10000_to_14999(kwargs, expected_min, expected_max):
    score = seeder.compute_priority_score(**kwargs)
    assert 10000.0 <= score <= 14999.0
    assert expected_min <= score <= expected_max


def test_priority_score_bonuses_are_additive_and_flagship_detection_works():
    assert seeder.is_flagship_clinical_venue("N Engl J Med")
    assert seeder.is_flagship_clinical_venue("The New England Journal of Medicine")
    assert seeder.is_flagship_clinical_venue("Lancet Oncol.")
    assert seeder.is_flagship_clinical_venue("J Clin Oncol")
    assert seeder.is_flagship_clinical_venue("Annals of Oncology")
    assert seeder.is_flagship_clinical_venue("Nature Medicine")
    assert not seeder.is_flagship_clinical_venue("Journal of Obscure Case Reports")

    base = seeder.compute_priority_score(phases=["PHASE2"], enrollment=50, citations=10, year=2019)
    with_phase3 = seeder.compute_priority_score(phases=["PHASE3"], enrollment=50, citations=10, year=2019)
    with_flagship = seeder.compute_priority_score(
        phases=["PHASE3"], journal="JAMA", enrollment=50, citations=10, year=2019
    )
    with_large_n = seeder.compute_priority_score(
        phases=["PHASE3"], journal="JAMA", enrollment=400, citations=10, year=2019
    )
    with_result = seeder.compute_priority_score(
        phases=["PHASE3"], journal="JAMA", enrollment=400, has_result_ref=True, citations=10, year=2019
    )
    assert pytest.approx(with_phase3 - base) == 1500.0
    assert pytest.approx(with_flagship - with_phase3) == 1200.0
    assert pytest.approx(with_large_n - with_flagship) == 800.0
    assert pytest.approx(with_result - with_large_n) == 700.0
    assert with_result < 15000.0


# ---------------------------------------------------------------------------
# 4. Resolution, Open-Access Filter, Multi-NCT Merge & Fallback
# ---------------------------------------------------------------------------


def test_resolve_studies_dedups_by_pmcid_merges_ncts_and_filters_closed_access():
    studies = [
        _make_study(
            nct_id="NCT01111111",
            sponsor="Sponsor A",
            phases=["PHASE2"],
            enrollment=120,
            references=[
                {"pmid": "38000001", "type": "DERIVED"},
                {"pmid": "38000002", "type": "RESULT"},  # closed access -> filtered out
                {"pmid": "38000099", "type": "BACKGROUND"},  # background -> ignored
            ],
        ),
        _make_study(
            nct_id="NCT02222222",
            sponsor="Sponsor B",
            phases=["PHASE3"],
            enrollment=450,
            references=[
                {"pmid": "38000001", "type": "RESULT"},  # same PMCID as NCT01111111!
            ],
        ),
        _make_study(
            nct_id="NCT03333333",
            sponsor="Sponsor C",
            phases=["PHASE3"],
            enrollment=600,
            references=[],  # triggers ACCESSION_ID fallback
        ),
    ]

    def fake_epmc(params: dict) -> dict:
        q = params["query"]
        if "EXT_ID:" in q:
            assert "38000099" not in q
            return {
                "resultList": {
                    "result": [
                        {
                            "pmid": "38000001",
                            "pmcid": "PMC10000001",
                            "doi": "10.1056/NEJMoa2400001",
                            "title": "Pooled Phase 3 Trial of Drug X",
                            "journalTitle": "N Engl J Med",
                            "pubYear": "2024",
                            "citedByCount": 85,
                            "isOpenAccess": "Y",
                            "inPMC": "Y",
                        },
                        {
                            "pmid": "38000002",
                            "pmcid": "PMC10000002",
                            "doi": "10.1056/NEJMoa2400002",
                            "title": "Closed Access Paper",
                            "journalTitle": "Lancet",
                            "pubYear": "2024",
                            "citedByCount": 200,
                            "isOpenAccess": "N",
                            "inPMC": "Y",
                        },
                    ]
                }
            }
        if "ACCESSION_ID:NCT03333333" in q:
            return {
                "resultList": {
                    "result": [
                        {
                            "pmid": "38000010",
                            "pmcid": "PMC10000010",
                            "doi": "10.1000/review.1",
                            "title": "A Systematic Review of Trials",
                            "journalTitle": "BMJ",
                            "pubYear": "2024",
                            "citedByCount": 10,
                            "isOpenAccess": "Y",
                            "inPMC": "Y",
                            "pubType": "review; systematic review",
                        },
                        {
                            "pmid": "38000011",
                            "pmcid": "PMC10000011",
                            "doi": "10.1000/rct.1",
                            "title": "Phase 3 Randomized Trial of Drug Z",
                            "journalTitle": "Blood",
                            "pubYear": "2025",
                            "citedByCount": 12,
                            "isOpenAccess": "Y",
                            "inPMC": "Y",
                            "pubType": "randomized controlled trial; journal article",
                        },
                    ]
                }
            }
        return {"resultList": {"result": []}}

    candidates, stats = seeder.resolve_studies_to_candidates(
        studies,
        fetch_epmc=fake_epmc,
        enable_nct_fallback=True,
        max_nct_fallback_queries=5,
    )

    assert stats["studies_fetched"] == 3
    assert stats["pmids_resolved_oa"] == 1
    assert [c["pmcid"] for c in candidates] == ["PMC10000001", "PMC10000011"]

    merged = candidates[0]
    assert merged["citing_ncts"] == ["NCT01111111", "NCT02222222"]
    assert merged["impact_signals"]["ctgov"]["nct_ids"] == ["NCT01111111", "NCT02222222"]
    assert merged["impact_signals"]["ctgov"]["has_result_ref"] is True
    assert merged["impact_signals"]["ctgov"]["max_enrollment"] == 450
    assert merged["impact_signals"]["ctgov"]["phases"] == ["PHASE2", "PHASE3"]
    assert merged["corpus_source"] == "pmc_oa"
    assert 10000.0 <= merged["priority_score"] <= 14999.0
    assert merged["predicted_grade"] == "S"

    # Fallback matched the primary RCT and skipped the systematic review
    fb = candidates[1]
    assert fb["citing_ncts"] == ["NCT03333333"]
    assert fb["impact_signals"]["ctgov"]["has_result_ref"] is False
    assert 10000.0 <= fb["priority_score"] <= 14999.0


# ---------------------------------------------------------------------------
# 5. Safe, Idempotent Non-Destructive Upsert Against Real Postgres Schema
# ---------------------------------------------------------------------------


def test_upsert_preserves_big_pharma_priority_merges_ncts_and_keeps_status_and_privacy(
    scratch_db,
):
    from scripts.audit_db import connect

    with connect() as db:
        db.execute(
            "CREATE TEMPORARY TABLE grade_s_candidates "
            "(LIKE public.grade_s_candidates INCLUDING ALL)"
        )
        db.execute("SET search_path TO pg_temp")
        # Pre-seed an existing Big Pharma row at priority 22,500 already scanned_clean,
        # and a private biotech row that must keep is_private=TRUE and scan_status='flagged'.
        db.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, pmid, doi, title, journal, year, citations,
                corpus_source, citing_ncts, predicted_grade, priority_score,
                impact_signals, scan_status, is_private, private_scope
            ) VALUES
            (
                'PMC10000001', '38000001', '10.1056/nejmoa1', 'Big Pharma Trial',
                'N Engl J Med', 2024, 100, 'pmc_oa', '["NCT00000001"]'::jsonb,
                'S', 22500.0, '{"big_pharma": {"company": "Pfizer"}}'::jsonb,
                'scanned_clean', FALSE, NULL
            ),
            (
                'PMC10000002', '38000002', '10.1000/priv', 'Private Biotech Trial',
                'Blood', 2025, 10, 'public_biotech', '["NCT00000002"]'::jsonb,
                'A', 1200.0, '{"public_biotech": {"tickers": ["ACME"]}}'::jsonb,
                'flagged', TRUE, 'public_biotech'
            )
            """
        )

        batch = [
            {
                "pmcid": "PMC10000001",
                "pmid": "38000001",
                "doi": "10.1056/nejmoa1",
                "title": "Big Pharma Trial",
                "journal": "N Engl J Med",
                "year": 2024,
                "citations": 150,
                "corpus_source": "pmc_oa",
                "source_urls": {"pmc": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10000001/"},
                "citing_ncts": ["NCT00000001", "NCT01111111"],
                "predicted_grade": "S",
                "priority_score": 14650.0,
                "impact_signals": {"ctgov": {"nct_ids": ["NCT00000001", "NCT01111111"]}},
            },
            {
                "pmcid": "PMC10000002",
                "pmid": "38000002",
                "doi": "10.1000/priv",
                "title": "Private Biotech Trial",
                "journal": "Blood",
                "year": 2025,
                "citations": 15,
                "corpus_source": "pmc_oa",
                "source_urls": {"pmc": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10000002/"},
                "citing_ncts": ["NCT02222222"],
                "predicted_grade": "S",
                "priority_score": 13500.0,
                "impact_signals": {"ctgov": {"nct_ids": ["NCT02222222"]}},
            },
            {
                "pmcid": "PMC10000003",
                "pmid": "38000003",
                "doi": "10.1000/new",
                "title": "Brand New CT.gov Trial",
                "journal": "Lancet",
                "year": 2025,
                "citations": 40,
                "corpus_source": "pmc_oa",
                "source_urls": {"pmc": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10000003/"},
                "citing_ncts": ["NCT03333333"],
                "predicted_grade": "S",
                "priority_score": 14200.0,
                "impact_signals": {"ctgov": {"nct_ids": ["NCT03333333"]}},
            },
        ]

        res = seeder.upsert_candidates(batch, conn=db)
        assert res == {"processed": 3, "inserted": 1, "updated": 2}

        rows = {
            r["pmcid"]: r
            for r in db.execute(
                "SELECT pmcid, priority_score, citing_ncts, impact_signals, "
                "scan_status, is_private, private_scope, citations, corpus_source "
                "FROM grade_s_candidates"
            ).fetchall()
        }

        # Big Pharma row kept its higher priority_score (22500), scan_status, and big_pharma signal
        r1 = rows["PMC10000001"]
        assert r1["priority_score"] == 22500.0
        assert r1["scan_status"] == "scanned_clean"
        assert r1["is_private"] is False
        assert r1["citations"] == 150
        assert r1["citing_ncts"] == ["NCT00000001", "NCT01111111"]
        assert r1["impact_signals"]["big_pharma"] == {"company": "Pfizer"}
        assert r1["impact_signals"]["ctgov"]["nct_ids"] == ["NCT00000001", "NCT01111111"]

        # Private row kept is_private=TRUE, private_scope, corpus_source, scan_status='flagged',
        # upgraded priority_score via GREATEST, and merged citing_ncts
        r2 = rows["PMC10000002"]
        assert r2["is_private"] is True
        assert r2["private_scope"] == "public_biotech"
        assert r2["corpus_source"] == "public_biotech"
        assert r2["scan_status"] == "flagged"
        assert r2["priority_score"] == 13500.0
        assert r2["citing_ncts"] == ["NCT00000002", "NCT02222222"]
        assert r2["impact_signals"]["public_biotech"] == {"tickers": ["ACME"]}
        assert "ctgov" in r2["impact_signals"]

        # Brand new row inserted cleanly as pending public pmc_oa
        r3 = rows["PMC10000003"]
        assert r3["corpus_source"] == "pmc_oa"
        assert r3["scan_status"] == "pending"
        assert r3["is_private"] is False
        assert r3["priority_score"] == 14200.0
        assert r3["citing_ncts"] == ["NCT03333333"]

        # Second run is fully idempotent
        res2 = seeder.upsert_candidates(batch, conn=db)
        assert res2 == {"processed": 3, "inserted": 0, "updated": 3}
