"""Scratch-DB tests for Top-25 Big Pharma Stage-1 triage prioritization."""

from __future__ import annotations

import json
import os

import psycopg
import pytest
from psycopg.rows import dict_row

from scripts import audit_queue_cli as qcli


def _claim_one(
    capsys: pytest.CaptureFixture[str],
    *,
    min_expected_impact: float = 0.0,
    rules: str = "",
) -> list[dict]:
    argv = [
        "claim-s1",
        "--worker",
        "pool-s1-pharma-test",
        "--limit",
        "1",
    ]
    if min_expected_impact > 0.0:
        argv.extend(["--min-expected-impact", str(min_expected_impact)])
    if rules:
        argv.extend(["--rules", rules])
    args = qcli.build_parser().parse_args(argv)
    assert qcli.cmd_claim_s1(args) == 0
    return json.loads(capsys.readouterr().out)["claimed"]


def test_big_pharma_sql_constant() -> None:
    assert qcli.BIG_PHARMA_HIT_SQL == "(COALESCE(g.impact_signals ? 'big_pharma', FALSE))"


def test_claim_s1_ranks_big_pharma_after_breaking_and_before_regular_preserving_gates(
    scratch_db: None, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        conn.execute("ALTER TABLE scanner_hits ADD COLUMN IF NOT EXISTS expected_impact DOUBLE PRECISION")
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations, corpus_source,
                predicted_grade, priority_score, scan_status, impact_signals
            )
            VALUES
                (
                    'PMC7000001', '10.1038/s41586-026-00001-1', 'Breaking Nature Paper',
                    'Nature', 2026, 2, 'pmc_oa', 'S', 15000.0, 'flagged', '{}'::jsonb
                ),
                (
                    'PMC7000002', '10.1016/j.cell.2025.00002', 'Big Pharma Mid-Rule Study',
                    'Journal of Experimental Medicine', 2025, 15, 'pmc_oa', 'S', 22000.0, 'flagged',
                    '{"big_pharma": {"cohort": "top25_big_pharma", "company": "Pfizer"}}'::jsonb
                ),
                (
                    'PMC7000003', '10.1038/s41586-022-00003-3', 'High-Impact Non-Pharma Study',
                    'Nature', 2022, 1500, 'pmc_oa', 'S', 95.0, 'flagged', '{}'::jsonb
                ),
                (
                    'PMC7000004', '10.1000/unvetted-pharma', 'Big Pharma Unvetted Rule Study',
                    'Nature', 2025, 800, 'pmc_oa', 'S', 22000.0, 'flagged',
                    '{"big_pharma": {"cohort": "top25_big_pharma", "company": "Novartis"}}'::jsonb
                ),
                (
                    'PMC7000005', '10.1000/low-ei-pharma', 'Big Pharma Low Expected Impact Study',
                    'Nature Medicine', 2025, 60, 'pmc_oa', 'S', 22000.0, 'flagged',
                    '{"big_pharma": {"cohort": "top25_big_pharma", "company": "Roche"}}'::jsonb
                )
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (
                id, paper_id, scanner_name, score, status, summary,
                evidence_json, source_metadata, expected_impact, is_private
            )
            VALUES
                (
                    101, 'PMC7000001', 'batch_v3/raw_replicate_formula', 0.90, 'new', 'Breaking hit',
                    '{"breaking_flagship": true}'::jsonb, '{"breaking_flagship": true}'::jsonb, 2.0, FALSE
                ),
                (
                    102, 'PMC7000002', 'batch_v3/duplicate_column', 0.85, 'new', 'Big pharma mid hit',
                    '{"rule": "duplicate_column"}'::jsonb, '{}'::jsonb, 3.0, FALSE
                ),
                (
                    103, 'PMC7000003', 'batch_v21/asift_stretched_reuse', 0.99, 'new', 'Regular high-EI hit',
                    '{"rule": "asift_stretched_reuse"}'::jsonb, '{}'::jsonb, 9.9, FALSE
                ),
                (
                    104, 'PMC7000004', 'batch_v99/unvetted_low_tier_rule', 0.99, 'new', 'Unvetted rule hit',
                    '{"rule": "unvetted_low_tier_rule"}'::jsonb, '{}'::jsonb, 50.0, FALSE
                ),
                (
                    105, 'PMC7000005', 'batch_v3/wrong_gene_primers', 0.95, 'new', 'Low-EI big pharma hit',
                    '{"rule": "wrong_gene_primers"}'::jsonb, '{}'::jsonb, 0.5, FALSE
                )
            """
        )

    # 1. Breaking flagship is claimed first despite lower expected_impact and citations.
    first = _claim_one(capsys, min_expected_impact=1.0, rules="batch_v21/asift_stretched_reuse")
    assert [h["paper_id"] for h in first] == ["PMC7000001"]

    # 2. Big Pharma MID-rule hit is claimed second (higher expected_impact first),
    #    even when --rules does not list its rule.
    second = _claim_one(capsys, min_expected_impact=1.0, rules="batch_v21/asift_stretched_reuse")
    assert [h["paper_id"] for h in second] == ["PMC7000002"]

    # 3. Low-EI GOLD Big Pharma hit is claimed third (bypasses min_expected_impact floor
    #    because risk_prioritizer down-weights Big Pharma's low base error rate).
    third = _claim_one(capsys, min_expected_impact=1.0, rules="batch_v21/asift_stretched_reuse")
    assert [h["paper_id"] for h in third] == ["PMC7000005"]

    # 4. Regular non-pharma hit is claimed fourth.
    fourth = _claim_one(capsys, min_expected_impact=1.0, rules="batch_v21/asift_stretched_reuse")
    assert [h["paper_id"] for h in fourth] == ["PMC7000003"]

    # 5. Unvetted low-tier Big Pharma rule (PMC7000004) remains strictly blocked.
    fifth = _claim_one(capsys, min_expected_impact=0.0, rules="batch_v21/asift_stretched_reuse")
    assert fifth == []
