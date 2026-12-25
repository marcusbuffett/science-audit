"""Unit and DB-trigger privacy tests for the private public-biotech & pharma pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.biotech_sec_ctgov_audit import (
    audit_overdue_results,
    audit_sec_vs_ctgov,
    extract_primary_pvalues,
    parse_pvalue,
)
from scripts.biotech_universe import (
    _sponsor_matches_company,
    clean_company_for_query,
    normalize_company_stem,
)


def test_company_normalization_and_sponsor_matching():
    assert normalize_company_stem("Sarepta Therapeutics, Inc.") == "Sarepta"
    assert normalize_company_stem("VERTEX PHARMACEUTICALS INC / MA") == "VERTEX"
    assert clean_company_for_query("Moderna, Inc.") == "Moderna"
    assert _sponsor_matches_company("Sarepta Therapeutics, Inc.", "Sarepta Therapeutics, Inc.", [])
    assert _sponsor_matches_company("ModernaTX, Inc.", "Moderna, Inc.", [])
    assert not _sponsor_matches_company("Pfizer", "Moderna, Inc.", [])


def test_sec_vs_ctgov_flags_significance_and_n_and_effect_mismatches():
    study = {
        "hasResults": True,
        "protocolSection": {
            "statusModule": {"overallStatus": "COMPLETED"},
            "designModule": {"phases": ["PHASE3"]},
            "armsInterventionsModule": {
                "interventions": [{"type": "DRUG", "name": "TestDrug-101"}]
            },
        },
        "resultsSection": {
            "participantFlowModule": {
                "groups": [{"id": "FG000"}, {"id": "FG001"}],
                "periods": [
                    {
                        "milestones": [
                            {
                                "type": "STARTED",
                                "achievements": [
                                    {"groupId": "FG000", "numSubjects": "100"},
                                    {"groupId": "FG001", "numSubjects": "100"},
                                ],
                            }
                        ]
                    }
                ],
            },
            "outcomeMeasuresModule": {
                "outcomeMeasures": [
                    {
                        "type": "PRIMARY",
                        "title": "Overall survival",
                        "analyses": [
                            {
                                "pValue": "0.42",
                                "paramType": "Hazard Ratio (HR)",
                                "paramValue": "0.94",
                                "ciPctValue": "95",
                                "ciLowerLimit": "0.78",
                                "ciUpperLimit": "1.14",
                            }
                        ],
                    }
                ]
            },
        },
    }
    pvals = extract_primary_pvalues(study)
    assert len(pvals) == 1 and pvals[0]["val"] == 0.42

    # Claiming positive significant results + different N + different HR should trigger all three checks
    mentions = [
        {
            "accession": "0001234567-26-000001",
            "form": "10-K",
            "filing_date": "2026-02-28",
            "url": "https://www.sec.gov/example",
            "snippet": (
                "In NCT09999999, we randomized 260 patients and met its primary endpoint "
                "with p = 0.012 and hazard ratio of 0.65 (95% CI, 0.50 to 0.85)."
            ),
        }
    ]
    claims = audit_sec_vs_ctgov("TEST", "NCT09999999", study, mentions)
    checks = {c["evidence_json"]["check"] for c in claims}
    assert "primary_endpoint_significance_conflict" in checks
    assert "explicit_pvalue_conflict" in checks
    assert "randomized_n_mismatch" in checks
    assert "effect_size_mismatch" in checks

    # Negated honest disclosure in SEC filing must NOT falsely trigger significance conflicts
    honest_mentions = [
        {
            "accession": "0001234567-26-000002",
            "form": "10-K",
            "filing_date": "2026-02-28",
            "url": "https://www.sec.gov/example2",
            "snippet": (
                "In NCT09999999, 200 patients were randomized; the trial did not meet its "
                "primary endpoint (p = 0.42, hazard ratio 0.94, 95% CI 0.78 to 1.14)."
            ),
        }
    ]
    honest_claims = audit_sec_vs_ctgov("TEST", "NCT09999999", study, honest_mentions)
    assert honest_claims == []


def test_sec_vs_ctgov_terminated_safety_and_overdue_results():
    stopped_study = {
        "hasResults": False,
        "protocolSection": {
            "statusModule": {
                "overallStatus": "TERMINATED",
                "whyStopped": "Terminated due to DSMB safety and futility interim review",
            },
            "designModule": {"phases": ["PHASE3"]},
            "armsInterventionsModule": {"interventions": [{"type": "BIOLOGICAL", "name": "BioX"}]},
        },
    }
    claims = audit_sec_vs_ctgov(
        "TEST",
        "NCT08888888",
        stopped_study,
        [{"accession": "acc1", "form": "10-K", "filing_date": "2026-03-01", "url": "u", "snippet": "NCT08888888"}],
    )
    assert len(claims) == 1
    assert claims[0]["claim_kind"] == "terminated_or_safety_stop"
    assert claims[0]["severity"] == "high"

    overdue = audit_overdue_results(
        "TEST",
        [
            {"nct_id": "NCT01111111", "status": "COMPLETED", "phase": "PHASE3", "has_results": False, "primary_completion": "2023-01-15"},
            {"nct_id": "NCT02222222", "status": "COMPLETED", "phase": "PHASE1", "has_results": False, "primary_completion": "2020-01-15"},
            {"nct_id": "NCT03333333", "status": "COMPLETED", "phase": "PHASE3", "has_results": True, "primary_completion": "2020-01-15"},
        ],
        {"NCT01111111"},
    )
    assert len(overdue) == 1
    assert overdue[0]["nct_id"] == "NCT01111111"
    assert overdue[0]["severity"] == "high"


def test_parse_pvalue():
    assert parse_pvalue("<0.001") == ("<", 0.001)
    assert parse_pvalue("0.42") == ("=", 0.42)
    assert parse_pvalue("invalid") is None


def test_db_fail_closed_private_embargo_triggers(scratch_db):
    """Verify against a throwaway database that PostgreSQL refuses to create public rows for private biotech targets."""
    from scripts.audit_db import connect

    test_pmcid = "PMC999999999"
    with connect() as conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO grade_s_candidates (
                        pmcid, title, journal, corpus_source, is_private, private_scope
                    ) VALUES (%s, 'Synthetic Private Test', 'Test J', 'public_biotech', TRUE, 'public_biotech')
                    """,
                    (test_pmcid,),
                )
                # Attempt to insert a paper with is_embargoed = FALSE -> trigger MUST force TRUE!
                cur.execute(
                    """
                    INSERT INTO papers (pmcid, title, is_embargoed)
                    VALUES (%s, 'Synthetic Private Test', FALSE)
                    RETURNING is_embargoed, embargo_reason
                    """,
                    (test_pmcid,),
                )
                prow = cur.fetchone()
                assert prow["is_embargoed"] is True
                assert prow["embargo_reason"] == "public_biotech"

                # Attempt to insert a finding with is_embargoed = FALSE -> trigger MUST force TRUE!
                cur.execute("SELECT COALESCE(MAX(id), 0) + 500000 AS fid FROM findings")
                fid = cur.fetchone()["fid"]
                cur.execute(
                    """
                    INSERT INTO findings (id, paper_id, title, is_embargoed)
                    VALUES (%s, %s, 'Synthetic Private Finding', FALSE)
                    RETURNING is_embargoed, embargo_reason
                    """,
                    (fid, test_pmcid),
                )
                frow = cur.fetchone()
                assert frow["is_embargoed"] is True
                assert frow["embargo_reason"] == "public_biotech"

                # Attempt to UPDATE finding to is_embargoed = FALSE -> trigger MUST block!
                cur.execute(
                    """
                    UPDATE findings SET is_embargoed = FALSE WHERE id = %s
                    RETURNING is_embargoed
                    """,
                    (fid,),
                )
                assert cur.fetchone()["is_embargoed"] is True
        finally:
            conn.rollback()
