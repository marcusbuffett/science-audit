"""Unit and real-Postgres scratch_db tests for the High-FP Rule-Repair Loop
and Retirement Registry (scripts/rule_repair_watchdog.py + scripts/audit_queue_cli.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row

from scripts import audit_queue_cli as qcli
from scripts import rule_repair_watchdog as rrw


def _clean_db(db_url: str) -> None:
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("TRUNCATE TABLE reviews, findings, scanner_hits, papers, grade_s_candidates CASCADE")
        conn.execute("ALTER TABLE scanner_hits ADD COLUMN IF NOT EXISTS expected_impact DOUBLE PRECISION")


def _seed_dismissals(
    conn: psycopg.Connection[Any],
    *,
    start_id: int,
    rule_name: str,
    count: int,
    metadata_fn,
    hours_ago: int = 2,
) -> None:
    for i in range(count):
        meta = dict(metadata_fn(i))
        conn.execute(
            """
            INSERT INTO scanner_hits (
                id, paper_id, scanner_name, score, status, summary,
                evidence_json, source_metadata, created_at, is_private
            ) VALUES (
                %s, %s, %s, 0.85, 'dismissed', %s,
                '{"panel":"A"}'::jsonb,
                (%s::jsonb || jsonb_build_object('dismissed_at', NOW() - (%s * INTERVAL '1 hour'))),
                NOW() - (%s * INTERVAL '1 hour'),
                FALSE
            )
            """,
            (
                start_id + i,
                f"PMC95{start_id + i:05d}",
                rule_name,
                f"Synthetic hit {i} for {rule_name}",
                json.dumps(meta),
                hours_ago,
                hours_ago + 1,
            ),
        )


def _seed_confirmed(
    conn: psycopg.Connection[Any],
    *,
    start_id: int,
    rule_name: str,
    count: int,
    days_ago: int = 30,
) -> None:
    for i in range(count):
        pid = f"PMC96{start_id + i:05d}"
        hid = start_id + i
        fid = start_id + i
        conn.execute(
            """
            INSERT INTO papers (pmcid, title, journal_canonical, year, citations)
            VALUES (%s, %s, 'Nature', 2023, %s)
            """,
            (pid, f"Confirmed paper {i}", 120 + i * 10),
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (
                id, paper_id, scanner_name, score, status, summary, created_at, is_private
            ) VALUES (
                %s, %s, %s, 0.96, 'promoted', 'Real overlap', NOW() - (%s * INTERVAL '1 day'), FALSE
            )
            """,
            (hid, pid, rule_name, days_ago),
        )
        conn.execute(
            """
            INSERT INTO findings (
                id, paper_id, title, summary, effective_verdict, effective_severity,
                conclusion_impact, source_hit_id, created_at
            ) VALUES (
                %s, %s, %s, 'Confirmed visual overlap in Fig. 2', 'confirmed', 'critical',
                'changes_or_invalidates_outcome', %s, NOW() - (%s * INTERVAL '1 day')
            )
            """,
            (fid, pid, f"Duplicated panel in {pid}", hid, days_ago),
        )


# ---------------------------------------------------------------------------
# 1. Failure-Mode Clustering & Detector Source Mapping
# ---------------------------------------------------------------------------


def test_cluster_dismissals_handles_all_metadata_fields_and_diverse_sampling() -> None:
    rows = [
        # Generic dismiss_reason='fp' with rich triage_note -> boilerplate cluster
        {
            "id": 1,
            "paper_id": "PMC1001",
            "score": 0.9,
            "summary": "Overlap",
            "source_metadata": {
                "dismiss_reason": "fp",
                "triage_note": "Matches publisher banner and journal logo on cover page",
            },
        },
        {
            "id": 2,
            "paper_id": "PMC1002",
            "score": 0.88,
            "summary": "Overlap",
            "source_metadata": {
                "reason": "Creative Commons license badge watermark repeated across PDFs",
            },
        },
        # Legitimate replot / zoom inset via dismiss_note
        {
            "id": 3,
            "paper_id": "PMC1003",
            "score": 0.91,
            "summary": "Overlap",
            "source_metadata": {
                "dismiss_reason": "false_positive",
                "dismiss_note": "Explicitly labeled zoom inset of the same specimen in Fig 2B",
            },
        },
        # Structured non-generic reason code
        {
            "id": 4,
            "paper_id": "PMC1004",
            "score": 0.8,
            "summary": "Overlap",
            "source_metadata": {
                "dismiss_reason": "out_of_scope_patient_privacy_phi",
                "triage_note": "Patient identifier exposure is out of scope",
            },
        },
        # Rounding / precision via reason field
        {
            "id": 5,
            "paper_id": "PMC1005",
            "score": 0.77,
            "summary": "Grid",
            "source_metadata": {
                "dismiss_reason": "benign",
                "reason": "Coarse 1-decimal rounding produces integer grid ties",
            },
        },
    ]

    clusters = rrw.cluster_dismissals(rows)
    by_id = {c["cluster_id"]: c for c in clusters}
    assert clusters[0]["cluster_id"] == "cover_or_boilerplate_template"
    assert by_id["cover_or_boilerplate_template"]["count"] == 2
    assert by_id["cover_or_boilerplate_template"]["share_pct"] == 40.0
    assert by_id["same_specimen_or_legitimate_replot"]["count"] == 1
    assert by_id["out_of_scope_patient_privacy_phi"]["is_editorial"] is True
    assert by_id["rounding_or_quantization_artifact"]["count"] == 1

    # Round-robin diverse sample picks one from each cluster before repeating the largest cluster
    samples = rrw.select_diverse_dismissed_samples(rows, limit=4)
    assert len(samples) == 4
    assert len({s["cluster_id"] for s in samples}) == 4


def test_locate_detector_sources_maps_blood_rust_and_sweep_files() -> None:
    # Real Blood detector file (prefers implementation over review.blood registry)
    blot_sources = rrw.locate_detector_sources("batch_v13/blot_rank_ecc_reuse")
    assert blot_sources
    assert blot_sources[0]["role"] == "implementation"
    assert blot_sources[0]["path"].startswith("blood_scanner/src/")
    assert blot_sources[0]["line_numbers"]

    # Real Rust scanner file
    rust_sources = rrw.locate_detector_sources("batch_v3/reagent_control_duplicate")
    assert any(s["path"].startswith("crates/scanners/src/") and s["role"] == "implementation" for s in rust_sources)

    # Real sweep script
    sweep_sources = rrw.locate_detector_sources("batch_v17/cross_paper_image_reuse")
    assert any(s["path"].startswith("scripts/sweep_") and s["role"] == "implementation" for s in sweep_sources)

    # Nonexistent rule yields empty list
    assert rrw.locate_detector_sources("batch_v99/totally_nonexistent_rule_xyz") == []


# ---------------------------------------------------------------------------
# 2. Ticket Generation, Max-2-Attempt Auto-Escalation & escalations.md
# ---------------------------------------------------------------------------


def test_ticket_generation_max_two_attempts_auto_escalation_and_markdown_cards(
    scratch_db: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    _clean_db(db_url)
    state_dir = tmp_path / "rule_repair"

    # Use a real mapped rule with historical confirmed findings (soft-quarantined)
    # and a real mapped zero-TP rule (hard-quarantined), plus an unmapped rule.
    soft_rule = "batch_v13/blot_rank_ecc_reuse"
    hard_rule = "batch_v10/fractional_tail_null_scored"
    unmapped_rule = "batch_v99/legacy_orphan_rule"
    editorial_rule = "batch_v3/duplicate_column"

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        # 1) soft_rule: 12 confirmed findings + 82 dismissed (0 recent promotions -> soft quarantined) + 25 pending
        _seed_confirmed(conn, start_id=100, rule_name=soft_rule, count=12, days_ago=30)
        _seed_dismissals(
            conn,
            start_id=1000,
            rule_name=soft_rule,
            count=82,
            metadata_fn=lambda i: (
                {
                    "dismiss_reason": "fp",
                    "triage_note": "Low contrast blank blot lane produces high rank correlation",
                }
                if i < 60
                else {
                    "dismiss_reason": "fp",
                    "dismiss_note": "Explicitly labeled same control blot replot across subpanels",
                }
            ),
            hours_ago=2,
        )
        for i in range(25):
            conn.execute(
                """
                INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, is_private)
                VALUES (%s, %s, %s, 0.88, 'new', FALSE)
                """,
                (1500 + i, f"PMC9715{i:03d}", soft_rule),
            )

        # 2) hard_rule: 0 confirmed + 65 dismissed -> hard quarantined + 40 pending
        _seed_dismissals(
            conn,
            start_id=2000,
            rule_name=hard_rule,
            count=65,
            metadata_fn=lambda i: {
                "dismiss_reason": "fp",
                "reason": "Normalized percentage fold change derived column formula",
            },
            hours_ago=2,
        )
        for i in range(40):
            conn.execute(
                """
                INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, is_private)
                VALUES (%s, %s, %s, 0.82, 'new', FALSE)
                """,
                (2500 + i, f"PMC9725{i:03d}", hard_rule),
            )

        # 3) unmapped_rule: 0 confirmed + 62 dismissed -> immediately escalated (no detector source)
        _seed_dismissals(
            conn,
            start_id=3000,
            rule_name=unmapped_rule,
            count=62,
            metadata_fn=lambda i: {"dismiss_reason": "fp", "triage_note": "Parser error on legacy XML"},
            hours_ago=2,
        )
        for i in range(10):
            conn.execute(
                """
                INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, is_private)
                VALUES (%s, %s, %s, 0.75, 'new', FALSE)
                """,
                (3500 + i, f"PMC9735{i:03d}", unmapped_rule),
            )

        # 4) editorial_rule: 62 dismissals mostly editorial/out-of-scope -> immediately escalated
        _seed_dismissals(
            conn,
            start_id=4000,
            rule_name=editorial_rule,
            count=62,
            metadata_fn=lambda i: {
                "dismiss_reason": "fp",
                "triage_note": "Minor reporting discrepancy below the bar for public findings (editorial scope)",
            },
            hours_ago=2,
        )

        # Initial report-only sync (no dispatch)
        sync1 = rrw.sync_rules(conn, state_dir=state_dir)

    assert sync1["ok"] is True
    assert sync1["quarantined_count"] == 4

    soft_ticket = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(soft_rule)}.json").read_text())
    hard_ticket = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(hard_rule)}.json").read_text())
    unmapped_ticket = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(unmapped_rule)}.json").read_text())
    editorial_ticket = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(editorial_rule)}.json").read_text())

    assert soft_ticket["state"] == "open"
    assert soft_ticket["quarantine_tier"] == "soft"
    assert soft_ticket["metrics"]["confirmed_total"] == 12
    assert soft_ticket["metrics"]["pending_new"] == 25
    assert len(soft_ticket["historical_confirmed_findings"]) == 10  # capped at 10
    assert soft_ticket["failure_clusters"][0]["cluster_id"] == "low_information_or_sparse_signal"
    assert any(s["role"] == "implementation" for s in soft_ticket["detector_sources"])

    assert hard_ticket["state"] == "open"
    assert hard_ticket["quarantine_tier"] == "hard"
    assert hard_ticket["metrics"]["pending_new"] == 40
    assert hard_ticket["failure_clusters"][0]["cluster_id"] == "legitimate_normalization_or_formula"

    assert unmapped_ticket["state"] == "escalated_to_marcus"
    assert unmapped_ticket["escalation_code"] == "no_detector_source_mapped"

    assert editorial_ticket["state"] == "escalated_to_marcus"
    assert editorial_ticket["escalation_code"] == "editorial_judgment_required"

    # Check rule-repair-queue CLI helper reports merged DB + ticket state
    rq_args = qcli.build_parser().parse_args(["rule-repair-queue", "--json", "--state-dir", str(state_dir)])
    assert qcli.cmd_rule_repair_queue(rq_args) == 0
    rq_out = json.loads(capsys.readouterr().out)
    assert rq_out["count"] == 4
    rq_by_name = {r["scanner_name"]: r for r in rq_out["rules"]}
    assert rq_by_name[hard_rule]["repair_state"] == "open"
    assert rq_by_name[unmapped_rule]["repair_state"] == "escalated_to_marcus"

    # Now test bounded dispatch with strict MAX_REPAIR_ATTEMPTS = 2 on hard_rule
    calls: list[tuple[str, str]] = []

    def fake_runner(provider: str, prompt: str, timeout_sec: int, log_path: Path, repo_root: Path):
        calls.append((provider, log_path.name))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("simulated run\n", encoding="utf-8")
        # Attempt 1 fails; attempt 2 exits 0 cleanly (pretending patch landed)
        if len(calls) == 1:
            return 1, "Attempt 1 failed tests", "mock-model"
        return 0, '{"status": "fixed", "summary": "Narrowed rank-1 threshold"}', "mock-model"

    # Attempt 1
    d1 = rrw.dispatch_repair_agents(
        state_dir=state_dir,
        max_dispatches=1,
        provider="codex",
        rule_filter=hard_rule,
        runner=fake_runner,
    )
    assert d1["dispatched_count"] == 1
    t_after_1 = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(hard_rule)}.json").read_text())
    assert t_after_1["attempt_count"] == 1
    assert t_after_1["state"] == "open"

    # Attempt 2
    d2 = rrw.dispatch_repair_agents(
        state_dir=state_dir,
        max_dispatches=1,
        provider="codex",
        rule_filter=hard_rule,
        runner=fake_runner,
    )
    assert d2["dispatched_count"] == 1
    t_after_2 = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(hard_rule)}.json").read_text())
    assert t_after_2["attempt_count"] == 2

    # Next watchdog sync sees hard_rule STILL quarantined after 2 attempts -> auto-escalates!
    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        sync2 = rrw.sync_rules(conn, state_dir=state_dir)
    assert any(tr["rule"] == hard_rule and tr["to"] == "escalated_to_marcus" for tr in sync2["transitions"])

    t_after_sync2 = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(hard_rule)}.json").read_text())
    assert t_after_sync2["state"] == "escalated_to_marcus"
    assert t_after_sync2["escalation_code"] == "max_attempts_exceeded"
    assert t_after_sync2["attempt_count"] == 2

    # Attempt 3 MUST be refused — runner must NOT be called a 3rd time!
    d3 = rrw.dispatch_repair_agents(
        state_dir=state_dir,
        max_dispatches=3,
        provider="codex",
        rule_filter=hard_rule,
        runner=fake_runner,
    )
    assert d3["dispatched_count"] == 0
    assert len(calls) == 2

    # Verify escalations.md rendering: exactly 3 plain-English bullets per escalated card
    esc_md = (state_dir / "escalations.md").read_text(encoding="utf-8")
    sections = [s.strip() for s in esc_md.split("\n## ") if s.strip()]
    # First chunk is header; remaining 3 are escalated rules (hard_rule, unmapped_rule, editorial_rule)
    card_sections = sections[1:]
    assert len(card_sections) == 3
    # Ordered by pending_new DESC: hard_rule (40) -> unmapped_rule (10) -> editorial_rule (0)
    assert hard_rule in card_sections[0]
    assert unmapped_rule in card_sections[1]
    assert editorial_rule in card_sections[2]
    for card in card_sections:
        bullets = [line for line in card.splitlines() if line.startswith("- **")]
        assert len(bullets) == 3, f"Expected exactly 3 bullets in card:\n{card}"
        assert bullets[0].startswith("- **What is happening:**")
        assert bullets[1].startswith("- **Why it needs your call:**")
        assert bullets[2].startswith("- **Recommended action:**")
    assert f"retire-rule {hard_rule} --apply" in card_sections[0]

    # Verify agent self-reporting needs_retirement escalates immediately on attempt 1
    def retire_runner(provider: str, prompt: str, timeout_sec: int, log_path: Path, repo_root: Path):
        return 0, '{"status": "needs_retirement", "summary": "Signal indistinguishable from control"}', "mock-model"

    d_soft = rrw.dispatch_repair_agents(
        state_dir=state_dir,
        max_dispatches=1,
        provider="claude",
        rule_filter=soft_rule,
        runner=retire_runner,
    )
    assert d_soft["dispatched_count"] == 1
    assert d_soft["dispatched"][0]["new_state"] == "escalated_to_marcus"
    t_soft_esc = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(soft_rule)}.json").read_text())
    assert t_soft_esc["state"] == "escalated_to_marcus"
    assert t_soft_esc["escalation_code"] == "agent_needs_retirement"


# ---------------------------------------------------------------------------
# 3. RETIRED_RULES Global Exclusion & retire-rule CLI
# ---------------------------------------------------------------------------


def test_retired_rules_globally_excluded_and_retire_rule_cli_dry_run_vs_apply(
    scratch_db: None, capsys: pytest.CaptureFixture[str]
) -> None:
    expected_retired = {
        "batch_v1/trace_clone",
        "batch_v15/row_stratified_keyboard_mashing",
        "batch_v15/piecewise_linear_spectral_patch",
        "batch_v14/xlsx_very_hidden_sheet",
        "batch_v16/cross_paper_workbook_genealogy",
        "batch_v16/supp_pdf_phash_overlap",
        "batch_v16/cross_paper_tail_dx_reuse",
    }
    assert expected_retired.issubset(set(qcli.RETIRED_RULES))
    assert not (expected_retired & set(qcli.ALL_ACTIVE_RULES))

    db_url = os.environ["DATABASE_URL"]
    _clean_db(db_url)

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        # Seed 500-citation Nature papers for retired rules (including cross-paper retired rules!)
        # plus one active control hit so we confirm claim-s1 only claims the active hit.
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, title, journal, year, citations, corpus_source,
                predicted_grade, scan_status, impact_signals
            ) VALUES
                ('PMC9800001', 'Retired genealogy 500c', 'Nature', 2024, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC9800002', 'Retired tail dx 500c', 'Nature', 2024, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC9800003', 'Retired hidden sheet 500c', 'Nature', 2024, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC9800004', 'Retired spectral patch 500c', 'Nature', 2024, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC9800005', 'Active PRNG 500c', 'Nature', 2024, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb)
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, expected_impact, is_private)
            VALUES
                (7001, 'PMC9800001', 'batch_v16/cross_paper_workbook_genealogy', 0.99, 'new', 99.0, FALSE),
                (7002, 'PMC9800002', 'batch_v16/cross_paper_tail_dx_reuse', 0.99, 'new', 98.0, FALSE),
                (7003, 'PMC9800003', 'batch_v14/xlsx_very_hidden_sheet', 0.99, 'new', 97.0, FALSE),
                (7004, 'PMC9800004', 'batch_v15/piecewise_linear_spectral_patch', 0.99, 'new', 96.0, FALSE),
                (7005, 'PMC9800005', 'batch_v6/seeded_stream_affine', 0.95, 'new', 50.0, FALSE)
            """
        )
        # Also seed 65 dismissals for a retired rule to verify _quarantine_tiers skips it
        _seed_dismissals(
            conn,
            start_id=8000,
            rule_name="batch_v14/xlsx_very_hidden_sheet",
            count=65,
            metadata_fn=lambda i: {"dismiss_reason": "fp", "triage_note": "Excel template metadata sheet"},
            hours_ago=2,
        )

        hard_q, soft_q = qcli._quarantine_tiers(conn)
        assert "batch_v14/xlsx_very_hidden_sheet" not in hard_q
        assert "batch_v14/xlsx_very_hidden_sheet" not in soft_q

    # claim-s1 in both 'all' and 'high_impact' lanes must exclude all RETIRED_RULES
    hi_args = qcli.build_parser().parse_args(["claim-s1", "--worker", "pool-s1-test", "--lane", "high_impact", "--limit", "10"])
    assert qcli.cmd_claim_s1(hi_args) == 0
    hi_out = json.loads(capsys.readouterr().out)
    assert [h["paper_id"] for h in hi_out["claimed"]] == ["PMC9800005"]

    # rule-health must tag retired rules as RETIRED
    rh_args = qcli.build_parser().parse_args(["rule-health", "--json"])
    assert qcli.cmd_rule_health(rh_args) == 0
    rh_rows = {r["scanner_name"]: r for r in json.loads(capsys.readouterr().out)}
    assert rh_rows["batch_v14/xlsx_very_hidden_sheet"]["tier"] == "RETIRED"
    assert rh_rows["batch_v16/cross_paper_workbook_genealogy"]["tier"] == "RETIRED"

    # retire-rule default is dry-run: reports count without mutating DB
    rr_dry = qcli.build_parser().parse_args(["retire-rule", "batch_v14/xlsx_very_hidden_sheet"])
    assert qcli.cmd_retire_rule(rr_dry) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["ok"] is True
    assert dry_out["dry_run"] is True
    assert dry_out["in_retired_registry"] is True
    assert dry_out["pending_new_hits"] == 1
    assert dry_out["dismissed_hits"] == 0

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        row = conn.execute("SELECT status, source_metadata FROM scanner_hits WHERE id = 7003").fetchone()
        assert row["status"] == "new"

    # retire-rule --apply dismisses remaining new hits with dismiss_reason='rule_retired'
    rr_apply = qcli.build_parser().parse_args(
        ["retire-rule", "batch_v14/xlsx_very_hidden_sheet", "--apply", "--note", "0 TP across corpus"]
    )
    assert qcli.cmd_retire_rule(rr_apply) == 0
    apply_out = json.loads(capsys.readouterr().out)
    assert apply_out["ok"] is True
    assert apply_out["dry_run"] is False
    assert apply_out["dismissed_hits"] == 1

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        row = conn.execute("SELECT status, source_metadata FROM scanner_hits WHERE id = 7003").fetchone()
        assert row["status"] == "dismissed"
        assert row["source_metadata"]["dismiss_reason"] == "rule_retired"
        assert row["source_metadata"]["retire_note"] == "0 TP across corpus"
        # Other retired rule hits untouched
        other = conn.execute("SELECT status FROM scanner_hits WHERE id = 7001").fetchone()
        assert other["status"] == "new"


def test_sync_transitions_resolved_rule_to_fixed_and_retired_rule_to_retired(
    scratch_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = os.environ["DATABASE_URL"]
    _clean_db(db_url)
    state_dir = tmp_path / "rule_repair"
    rule_name = "batch_v13/blot_rank_ecc_reuse"

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        _seed_dismissals(
            conn,
            start_id=9000,
            rule_name=rule_name,
            count=65,
            metadata_fn=lambda i: {"dismiss_reason": "fp", "triage_note": "Low contrast empty background"},
            hours_ago=2,
        )
        rrw.sync_rules(conn, state_dir=state_dir)
        t1 = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(rule_name)}.json").read_text())
        assert t1["state"] == "open"

        # Simulate fix clearing quarantine (e.g. circuit breaker reset after fix)
        conn.execute("DELETE FROM scanner_hits WHERE scanner_name = %s", (rule_name,))
        sync_fixed = rrw.sync_rules(conn, state_dir=state_dir)
        assert any(tr["rule"] == rule_name and tr["to"] == "fixed" for tr in sync_fixed["transitions"])
        t2 = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(rule_name)}.json").read_text())
        assert t2["state"] == "fixed"

        # Simulate adding rule to EXCLUDED_STATIC_RULES -> transitions to retired
        monkeypatch.setattr(qcli, "EXCLUDED_STATIC_RULES", (*qcli.EXCLUDED_STATIC_RULES, rule_name))
        sync_retired = rrw.sync_rules(conn, state_dir=state_dir)
        assert any(tr["rule"] == rule_name and tr["to"] == "retired" for tr in sync_retired["transitions"])
        t3 = json.loads((state_dir / "tickets" / f"{rrw.rule_slug(rule_name)}.json").read_text())
        assert t3["state"] == "retired"
