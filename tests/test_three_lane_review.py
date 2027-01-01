"""Unit and real-Postgres scratch_db tests for the 3-Lane Review Engine,
Super-Linear EV Risk Scoring, and Impact-Tiered Auto-Quarantine.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psycopg
import pytest
from psycopg.rows import dict_row

from scripts import audit_queue_cli as qcli
from scripts import audit_worker_pool as pool
from scripts import risk_prioritizer as rp


class _ConstantProbaModel:
    """Picklable constant-probability stub classifier for end-to-end score-queue tests."""

    def __init__(self, prob: float) -> None:
        self.prob = float(prob)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        p = np.full(n, self.prob, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


def _clean_db(db_url: str) -> None:
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("TRUNCATE TABLE reviews, findings, scanner_hits, papers, grade_s_candidates CASCADE")
        conn.execute("ALTER TABLE scanner_hits ADD COLUMN IF NOT EXISTS expected_impact DOUBLE PRECISION")
        if conn.execute(
            "SELECT to_regclass('public.paper_risk_profiles') IS NOT NULL"
        ).fetchone()[0]:
            conn.execute("TRUNCATE TABLE paper_risk_profiles")


def _claim_s1(capsys: pytest.CaptureFixture[str], *extra_args: str) -> dict[str, Any]:
    argv = ["claim-s1", "--worker", "pool-s1-test", *extra_args]
    args = qcli.build_parser().parse_args(argv)
    assert qcli.cmd_claim_s1(args) == 0
    return json.loads(capsys.readouterr().out)


def _claim_discovery(capsys: pytest.CaptureFixture[str]) -> dict[str, Any] | None:
    args = qcli.build_parser().parse_args(["claim-discovery", "--worker", "pool-s5-test"])
    assert qcli.cmd_claim_discovery(args) == 0
    return json.loads(capsys.readouterr().out)["claimed"]


# ---------------------------------------------------------------------------
# 1. Super-Linear Outcome-Changing EV Scoring
# ---------------------------------------------------------------------------


def test_super_linear_impact_weight_and_prestige_floor_and_cross_paper_bonus() -> None:
    # 500-citation Nature / Cell / NEJM paper must score ~10-20x higher than a 10-citation PLOS ONE paper
    imp_plos, _ = rp.compute_impact_weight(10, 2022, "PLOS ONE", False)
    for venue in ("Nature", "Cell", "New England Journal of Medicine"):
        imp_flagship, _ = rp.compute_impact_weight(500, 2022, venue, False)
        ratio = imp_flagship / imp_plos
        assert 10.0 <= ratio <= 25.0, f"{venue} 500c vs PLOS ONE 10c ratio={ratio:.2f}"

    # Outcome-changing weight uses 0.85 * p_out + 0.15 * p_conf on standard low-cite papers
    p_std = rp.compute_effective_probability(
        0.10,
        0.50,
        "batch_v6/seeded_stream_affine",
        eff_cites=15,
        journal_norm="PLOS ONE",
    )
    assert p_std == pytest.approx(0.85 * 0.10 + 0.15 * 0.50)

    # Reporting error (1.4% p_out, 40% p_conf) gets much lower p_eff under 0.85/0.15 than old 0.65/0.35
    p_rep = rp.compute_effective_probability(
        0.014,
        0.40,
        "batch_v7/fraction_pct_mismatch",
        eff_cites=15,
        journal_norm="PLOS ONE",
    )
    assert p_rep < 0.08

    # Prestige / base-rate floor: 400c Cell / NEJM / Big Pharma / blast_radius never crushed by low priors
    priors = {"batch_v6/seeded_stream_affine": {"n": 40, "p_out": 0.42, "p_conf": 0.55}}
    expected_floor = 0.85 * 0.42 + 0.15 * 0.55

    for kwargs in (
        {"eff_cites": 400, "journal_norm": "PLOS ONE"},
        {"eff_cites": 5, "journal_norm": "Cell"},
        {"eff_cites": 5, "journal_norm": "New England Journal of Medicine"},
        {"eff_cites": 20, "journal_norm": "PLOS ONE", "is_big_pharma": True},
        {"eff_cites": 20, "journal_norm": "PLOS ONE", "has_blast_radius": True},
    ):
        p_protected = rp.compute_effective_probability(
            0.005,
            0.01,
            "batch_v6/seeded_stream_affine",
            scanner_priors=priors,
            **kwargs,
        )
        assert p_protected == pytest.approx(expected_floor)

    # Cross-paper bonus >= 3.0x for both image and numeric cross-paper reuse rules
    base_img = rp.modality_multiplier("image", "batch_v12/sift_overlap", "US", 10.0, False, False, 0.9)
    cp_img = rp.modality_multiplier("image", "batch_v17/cross_paper_image_reuse", "US", 10.0, False, False, 0.9)
    assert cp_img / base_img >= 3.0

    base_sd = rp.modality_multiplier("sd_prng", "batch_v3/duplicate_column", "US", 10.0, False, False, 0.9)
    cp_sd = rp.modality_multiplier("sd_prng", "batch_v16/cross_paper_column_affine", "US", 10.0, False, False, 0.9)
    assert cp_sd / base_sd >= 3.0


def test_score_queue_scores_all_active_rules_skips_zero_tp_and_applies_floors(
    scratch_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    assert rp.cmd_init_schema(argparse.Namespace()) == 0
    capsys.readouterr()
    _clean_db(db_url)

    # Build a minimal picklable bundle with harsh low-prior predictions (p_out=0.01, p_conf=0.02)
    dummy_df = pd.DataFrame(
        [
            {col: "Unknown" for col in rp.CAT_COLS_FULL}
            | {col: 0.0 for col in rp.NUM_COLS_FULL}
        ]
    )
    _, enc_full = rp._encode_matrix(dummy_df, rp.CAT_COLS_FULL, rp.NUM_COLS_FULL)
    bundle_path = tmp_path / "scorer.joblib"
    joblib.dump(
        {
            "enc_full": enc_full,
            "clf_conf": _ConstantProbaModel(0.02),
            "clf_out": _ConstantProbaModel(0.01),
            "scanner_priors": {
                "batch_v6/seeded_stream_affine": {"n": 50, "p_out": 0.40, "p_conf": 0.50},
                "batch_v20/hematology_subset_conservation": {"n": 25, "p_out": 0.35, "p_conf": 0.45},
            },
        },
        bundle_path,
    )
    monkeypatch.setattr(rp, "MODEL_PATH", bundle_path)

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations, corpus_source,
                predicted_grade, scan_status, impact_signals
            ) VALUES
                ('PMC9100001', '10.1038/nat1', 'Flagship 500c', 'Nature', 2022, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC9100002', '10.1371/plos1', 'Standard 10c', 'PLOS ONE', 2022, 10, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC9100003', '10.1371/cp1', 'Cross Paper 10c', 'PLOS ONE', 2022, 10, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC9100004', '10.1000/pharma1', 'Big Pharma 15c', 'PLOS ONE', 2022, 15, 'pmc_oa', 'S', 'flagged', '{"big_pharma":{"company":"Pfizer"}}'::jsonb),
                ('PMC9100005', '10.1000/zerotp1', 'Zero TP 500c', 'Nature', 2022, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb)
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, summary, evidence_json, is_private)
            VALUES
                (1, 'PMC9100001', 'batch_v20/hematology_subset_conservation', 0.95, 'new', 'Flagship hit', '{}'::jsonb, FALSE),
                (2, 'PMC9100002', 'batch_v20/hematology_subset_conservation', 0.95, 'new', 'Standard hit', '{}'::jsonb, FALSE),
                (3, 'PMC9100003', 'batch_v17/cross_paper_image_reuse', 0.95, 'new', 'Cross-paper hit', '{}'::jsonb, FALSE),
                (4, 'PMC9100004', 'batch_v6/seeded_stream_affine', 0.95, 'new', 'Pharma hit', '{}'::jsonb, FALSE),
                (5, 'PMC9100005', 'batch_v18/bh_rank_inversion', 0.99, 'new', 'Zero-TP hit', '{}'::jsonb, FALSE)
            """
        )

    assert rp.cmd_score_queue(argparse.Namespace()) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scored_hits"] == 4

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        eis = {
            r["id"]: r["expected_impact"]
            for r in conn.execute("SELECT id, expected_impact FROM scanner_hits ORDER BY id")
        }

    # ZERO_TP_RULES stays NULL; active GOLD/MID/cross-paper rules NOT in old config.json are scored
    assert eis[5] is None
    assert all(eis[k] is not None and eis[k] > 0 for k in (1, 2, 3, 4))
    # 500c Nature outranks 10c PLOS ONE by far more than 10x (super-linear impact + prestige floor)
    assert eis[1] / eis[2] > 10.0
    # Cross-paper reuse gets >= 3x bonus over same-tier standard hit
    assert eis[3] / eis[2] >= 3.0
    # Big Pharma hit gets prestige/base-rate floor and is NOT crushed to ~0.02 like unfloored standard hit
    assert eis[4] / eis[2] > 15.0


# ---------------------------------------------------------------------------
# 2. Impact-Tiered Auto-Quarantine
# ---------------------------------------------------------------------------


def test_impact_tiered_quarantine_soft_vs_hard_and_zero_tp(
    scratch_db: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qcli, "CIRCUIT_BREAKER_RESET_AFTER", {})
    db_url = os.environ["DATABASE_URL"]
    _clean_db(db_url)

    with psycopg.connect(db_url, autocommit=True, row_factory=dict_row) as conn:
        # 1) Make batch_v3/sift_overlap SOFT-QUARANTINED:
        #    - 12 historical confirmed findings (30 days ago)
        #    - 85 recent dismissed reviews (within 14d, 0 recent promotions -> 0% < 4%)
        for i in range(12):
            pid = f"PMC8100{i:03d}"
            hid = 1000 + i
            fid = 1000 + i
            conn.execute(
                "INSERT INTO papers (pmcid, title, journal_canonical, year, citations) VALUES (%s, 'Hist', 'Nature', 2021, 100)",
                (pid,),
            )
            conn.execute(
                """
                INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, created_at, is_private)
                VALUES (%s, %s, 'batch_v3/sift_overlap', 0.9, 'promoted', NOW() - INTERVAL '30 days', FALSE)
                """,
                (hid, pid),
            )
            conn.execute(
                """
                INSERT INTO findings (
                    id, paper_id, title, effective_verdict, effective_severity,
                    source_hit_id, created_at
                ) VALUES (%s, %s, 'Confirmed sift', 'confirmed', 'critical', %s, NOW() - INTERVAL '30 days')
                """,
                (fid, pid, hid),
            )
        for i in range(85):
            conn.execute(
                """
                INSERT INTO scanner_hits (
                    id, paper_id, scanner_name, score, status, source_metadata, created_at, is_private
                ) VALUES (
                    %s, %s, 'batch_v3/sift_overlap', 0.7, 'dismissed',
                    jsonb_build_object('dismissed_at', NOW() - INTERVAL '1 hour', 'dismiss_reason', 'fp'),
                    NOW() - INTERVAL '2 hours', FALSE
                )
                """,
                (2000 + i, f"PMC8200{i:03d}"),
            )
        # Add 2 recent promotions so 14d yield is 2/87 = 2.3% (< 4% threshold)
        for i in range(2):
            conn.execute(
                """
                INSERT INTO scanner_hits (
                    id, paper_id, scanner_name, score, status, claimed_at, created_at, is_private
                ) VALUES (
                    %s, %s, 'batch_v3/sift_overlap', 0.9, 'promoted',
                    NOW() - INTERVAL '1 hour', NOW() - INTERVAL '2 hours', FALSE
                )
                """,
                (2500 + i, f"PMC8250{i:03d}"),
            )

        # 2) Make batch_v10/rank1_synthetic_replicates HARD-QUARANTINED:
        #    - 65 dismissed reviews, 0 promotions, 0 confirmed
        for i in range(65):
            conn.execute(
                """
                INSERT INTO scanner_hits (
                    id, paper_id, scanner_name, score, status, source_metadata, created_at, is_private
                ) VALUES (
                    %s, %s, 'batch_v10/rank1_synthetic_replicates', 0.7, 'dismissed',
                    jsonb_build_object('dismissed_at', NOW() - INTERVAL '2 days', 'dismiss_reason', 'fp'),
                    NOW() - INTERVAL '3 days', FALSE
                )
                """,
                (3000 + i, f"PMC8300{i:03d}"),
            )

        # Verify tier classification directly
        hard_q, soft_q = qcli._quarantine_tiers(conn)
        assert "batch_v3/sift_overlap" in soft_q and "batch_v3/sift_overlap" not in hard_q
        assert "batch_v10/rank1_synthetic_replicates" in hard_q
        assert "batch_v10/rank1_synthetic_replicates" not in soft_q

        # 3) Seed candidate new hits to test gating:
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, title, journal, year, citations, corpus_source,
                predicted_grade, scan_status, impact_signals
            ) VALUES
                ('PMC8400001', 'Low-cite standard sift', 'PLOS ONE', 2022, 10, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8400002', 'High-cite 150c sift', 'PLOS ONE', 2022, 150, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8400003', 'OpenAlex landmark sift', 'PLOS ONE', 2022, 10, 'pmc_oa', 'A', 'flagged', '{"openalex_pdf_gcs_uri": "gs://b/p.pdf"}'::jsonb),
                ('PMC8400004', 'Blast-radius sift', 'PLOS ONE', 2022, 10, 'pmc_oa', 'A', 'flagged', '{"blast_radius": {"score": 9.2}}'::jsonb),
                ('PMC8400005', 'High-cite hard-quarantined', 'Nature', 2022, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC8400006', 'High-cite zero-tp', 'Nature', 2022, 500, 'pmc_oa', 'S', 'flagged', '{}'::jsonb)
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (id, paper_id, scanner_name, score, status, expected_impact, is_private)
            VALUES
                (4001, 'PMC8400001', 'batch_v3/sift_overlap', 0.99, 'new', 50.0, FALSE),
                (4002, 'PMC8400002', 'batch_v3/sift_overlap', 0.90, 'new', 20.0, FALSE),
                (4003, 'PMC8400003', 'batch_v3/sift_overlap', 0.90, 'new', 18.0, FALSE),
                (4004, 'PMC8400004', 'batch_v3/sift_overlap', 0.90, 'new', 16.0, FALSE),
                (4005, 'PMC8400005', 'batch_v10/rank1_synthetic_replicates', 0.99, 'new', 99.0, FALSE),
                (4006, 'PMC8400006', 'batch_v18/bh_rank_inversion', 0.99, 'new', 99.0, FALSE)
            """
        )

    res = _claim_s1(capsys, "--lane", "all", "--limit", "10")
    claimed_pids = [h["paper_id"] for h in res["claimed"]]
    # Allowed: 150c, OpenAlex landmark, blast_radius
    assert claimed_pids == ["PMC8400002", "PMC8400003", "PMC8400004"]
    # Blocked: 10c standard sift (4001), hard-quarantined 500c Nature (4005), ZERO_TP 500c Nature (4006)
    assert "PMC8400001" not in claimed_pids
    assert "PMC8400005" not in claimed_pids
    assert "PMC8400006" not in claimed_pids


# ---------------------------------------------------------------------------
# 3. Low-Impact Reporting Noise Cutoff
# ---------------------------------------------------------------------------


def test_low_impact_reporting_rules_blocked_below_100c_allowed_at_150c(
    scratch_db: None, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    _clean_db(db_url)

    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, title, journal, year, citations, corpus_source, predicted_grade, scan_status
            ) VALUES
                ('PMC8500001', 'Low-cite pct mismatch', 'PLOS ONE', 2022, 15, 'pmc_oa', 'A', 'flagged'),
                ('PMC8500002', 'High-cite pct mismatch', 'PLOS ONE', 2022, 150, 'pmc_oa', 'A', 'flagged'),
                ('PMC8500003', 'Breaking pct mismatch', 'Nature', 2026, 0, 'pmc_oa', 'S', 'flagged')
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (
                id, paper_id, scanner_name, score, status, source_metadata, expected_impact, is_private
            ) VALUES
                (5001, 'PMC8500001', 'batch_v7/fraction_pct_mismatch', 0.99, 'new', '{}'::jsonb, 10.0, FALSE),
                (5002, 'PMC8500002', 'batch_v7/fraction_pct_mismatch', 0.95, 'new', '{}'::jsonb, 8.0, FALSE),
                (5003, 'PMC8500003', 'batch_v7/fraction_pct_mismatch', 0.90, 'new', '{"breaking_flagship": true}'::jsonb, 100.0, FALSE)
            """
        )

    res = _claim_s1(capsys, "--lane", "all", "--limit", "10")
    claimed_pids = [h["paper_id"] for h in res["claimed"]]
    assert claimed_pids == ["PMC8500003", "PMC8500002"]
    assert "PMC8500001" not in claimed_pids


# ---------------------------------------------------------------------------
# 4. Two S1 Lanes (--lane high_impact, --lane open_data_precision) + Worker Pool Scheduler
# ---------------------------------------------------------------------------


def test_claim_s1_lanes_filter_and_order_strictly(
    scratch_db: None, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    _clean_db(db_url)

    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, title, journal, year, citations, corpus_source, predicted_grade, scan_status, impact_signals
            ) VALUES
                ('PMC8600001', 'Breaking Nature', 'Nature', 2026, 1, 'pmc_oa', 'S', 'flagged', '{}'::jsonb),
                ('PMC8600002', 'Cross-Paper 8c', 'PLOS ONE', 2023, 8, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8600003', 'High-Impact 220c Image', 'Scientific Reports', 2021, 220, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8600004', 'OpenData 35c PRNG', 'PLOS ONE', 2022, 35, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8600005', 'OpenData 2025 Nature 5c RAND', 'Nature', 2025, 5, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8600006', 'OpenData Too-Low 10c 2021', 'PLOS ONE', 2021, 10, 'pmc_oa', 'A', 'flagged', '{}'::jsonb),
                ('PMC8600007', 'Mid-cite 40c non-precision', 'PLOS ONE', 2022, 40, 'pmc_oa', 'A', 'flagged', '{}'::jsonb)
            """
        )
        conn.execute(
            """
            INSERT INTO scanner_hits (
                id, paper_id, scanner_name, score, status, source_metadata, expected_impact, is_private
            ) VALUES
                (6001, 'PMC8600001', 'batch_v21/asift_stretched_reuse', 0.90, 'new', '{"breaking_flagship": true}'::jsonb, 10.0, FALSE),
                (6002, 'PMC8600002', 'batch_v17/cross_paper_image_reuse', 0.90, 'new', '{}'::jsonb, 15.0, FALSE),
                (6003, 'PMC8600003', 'batch_v21/asift_stretched_reuse', 0.95, 'new', '{}'::jsonb, 30.0, FALSE),
                (6004, 'PMC8600004', 'batch_v6/seeded_stream_affine', 0.99, 'new', '{}'::jsonb, 40.0, FALSE),
                (6005, 'PMC8600005', 'batch_v8/volatile_rand_formula', 0.95, 'new', '{}'::jsonb, 25.0, FALSE),
                (6006, 'PMC8600006', 'batch_v6/seeded_stream_affine', 0.99, 'new', '{}'::jsonb, 99.0, FALSE),
                (6007, 'PMC8600007', 'batch_v3/duplicate_column', 0.99, 'new', '{}'::jsonb, 99.0, FALSE)
            """
        )

    hi = _claim_s1(capsys, "--lane", "high_impact", "--limit", "10")
    assert hi["lane"] == "high_impact"
    # Order: breaking_flagship (6001) -> cross_paper (6002) -> high_impact 220c (6003).
    # Must NOT claim open-data standard 35c (6004), 2025 Nature 5c grade A (6005), 10c (6006), or 40c dup_col (6007).
    assert [h["paper_id"] for h in hi["claimed"]] == ["PMC8600001", "PMC8600002", "PMC8600003"]
    assert all(h["lane"] == "high_impact" for h in hi["claimed"])

    od = _claim_s1(capsys, "--lane", "open_data_precision", "--limit", "10")
    assert od["lane"] == "open_data_precision"
    # Must claim 35c seeded_stream_affine (EI 40) then 2025 Nature volatile_rand_formula (EI 25).
    # Must NOT claim 10c 2021 standard (6006) or non-precision duplicate_column (6007).
    assert [h["paper_id"] for h in od["claimed"]] == ["PMC8600004", "PMC8600005"]
    assert all(h["lane"] == "open_data_precision" for h in od["claimed"])


def test_worker_pool_lane_allocation_spillover_and_observability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Pure allocator math: cold start, second batch, steady-state replenishment
    assert pool.allocate_s1_lane_slots(10, {"high_impact": 0.55, "open_data_precision": 0.45}) == {
        "high_impact": 6,
        "open_data_precision": 4,
    }
    assert pool.allocate_s1_lane_slots(
        10,
        {"high_impact": 0.55, "open_data_precision": 0.45},
        active_by_lane={"high_impact": 6, "open_data_precision": 4},
    ) == {"high_impact": 5, "open_data_precision": 5}
    # Steady-state: 1 open_data_precision worker finishes -> next 1 slot goes to open_data_precision
    assert pool.allocate_s1_lane_slots(
        1,
        {"high_impact": 0.55, "open_data_precision": 0.45},
        active_by_lane={"high_impact": 11, "open_data_precision": 8},
    ) == {"high_impact": 0, "open_data_precision": 1}

    # 2) Supervisor _spawn_s1_batch: proportional split + automatic spillover + no stale --rules + observability
    log_path = tmp_path / "events.jsonl"
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(pool, "LOG_PATH", log_path)
    monkeypatch.setattr(pool, "STATE_PATH", state_path)
    monkeypatch.setattr(pool, "WORKER_LOG_DIR", tmp_path / "logs")
    (tmp_path / "logs").mkdir()

    fake_bin = tmp_path / "fake_bin"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)

    cfg = json.loads(json.dumps(pool.DEFAULT_CONFIG))
    cfg["s1_lanes_enabled"] = True
    cfg["s1_lane_weights"] = {"high_impact": 0.55, "open_data_precision": 0.45}
    # Stale s1_rules MUST be ignored when s1_lanes_enabled is True
    cfg["s1_rules"] = ["batch_v3/stale_only_rule"]
    cfg["s1_providers"] = ["claude"]
    cfg["providers"]["claude"]["bin"] = str(fake_bin)
    cfg["providers"]["claude"]["max_concurrency"] = 20

    sup = pool.WorkerPoolSupervisor()
    claim_calls: list[list[str]] = []
    next_hit_id = 1

    def fake_claim(cli_args: list[str]) -> tuple[int, dict[str, Any]]:
        nonlocal next_hit_id
        claim_calls.append(cli_args)
        assert "--rules" not in cli_args
        lane = cli_args[cli_args.index("--lane") + 1]
        wids = cli_args[cli_args.index("--workers") + 1].split(",")
        # High-impact lane only has 2 hits left; open_data_precision has plenty!
        n_ret = min(2, len(wids)) if lane == "high_impact" else len(wids)
        hits = []
        for wid in wids[:n_ret]:
            hits.append(
                {
                    "id": next_hit_id,
                    "paper_id": f"PMC900{next_hit_id:04d}",
                    "scanner_name": "batch_v21/asift_stretched_reuse"
                    if lane == "high_impact"
                    else "batch_v6/seeded_stream_affine",
                    "claimed_by": wid,
                    "lane": lane,
                }
            )
            next_hit_id += 1
        return 0, {"claimed": hits}

    class _DummyProc:
        def poll(self) -> None:
            return None

    def fake_launch(
        _cfg: dict[str, Any],
        worker_id: str,
        provider: str,
        pcfg: dict[str, Any],
        hit: dict[str, Any],
        lane: str = "",
    ) -> None:
        sup.slots[worker_id] = pool.ActiveSlot(
            slot_id=worker_id,
            stage="s1",
            provider=provider,
            model=pcfg["model"],
            item_id=int(hit["id"]),
            proc=_DummyProc(),  # type: ignore[arg-type]
            scratch_dir=tmp_path / worker_id,
            log_file=tmp_path / f"{worker_id}.log",
            log_fh=None,
            started_at=0.0,
            timeout_sec=60,
            lane=lane,
        )
        pool.append_event(
            {
                "event": "spawn",
                "stage": "s1",
                "lane": lane,
                "worker_id": worker_id,
                "hit_id": hit["id"],
            }
        )

    monkeypatch.setattr(sup, "_claim", fake_claim)
    monkeypatch.setattr(sup, "_launch_s1_hit", fake_launch)

    spawned = sup._spawn_s1_batch(cfg, 10)
    assert spawned == 10
    # 3 CLI calls: high_impact (6 requested, 2 returned), open_data_precision (4 requested, 4 returned),
    # then spillover open_data_precision (4 remaining requested, 4 returned)
    assert len(claim_calls) == 3
    assert [c[c.index("--lane") + 1] for c in claim_calls] == [
        "high_impact",
        "open_data_precision",
        "open_data_precision",
    ]
    assert [int(c[c.index("--limit") + 1]) for c in claim_calls] == [6, 4, 4]

    # Check ActiveSlot + state.json + events.jsonl observability
    sup._write_state(cfg)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["active_s1_by_lane"] == {"high_impact": 2, "open_data_precision": 8}
    assert sum(1 for s in state["active_slots"] if s["lane"] == "high_impact") == 2
    assert sum(1 for s in state["active_slots"] if s["lane"] == "open_data_precision") == 8

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 10
    assert sum(1 for e in events if e["lane"] == "high_impact") == 2
    assert sum(1 for e in events if e["lane"] == "open_data_precision") == 8

    # 3) Backwards compatibility when s1_lanes_enabled is explicitly False
    legacy_calls: list[list[str]] = []
    cfg_legacy = json.loads(json.dumps(cfg))
    cfg_legacy["s1_lanes_enabled"] = False
    sup_legacy = pool.WorkerPoolSupervisor()

    def fake_legacy_claim(cli_args: list[str]) -> tuple[int, dict[str, Any]]:
        legacy_calls.append(cli_args)
        return 0, {"claimed": []}

    monkeypatch.setattr(sup_legacy, "_claim", fake_legacy_claim)
    assert sup_legacy._spawn_s1_batch(cfg_legacy, 2) == 0
    assert len(legacy_calls) == 1
    assert "--lane" not in legacy_calls[0]
    assert "--rules" in legacy_calls[0]


# ---------------------------------------------------------------------------
# 5. Tightened Lane 3 (claim-discovery / Stage 5)
# ---------------------------------------------------------------------------


def test_claim_discovery_rejects_44c_mid_tier_and_selects_top_tier_impact(
    scratch_db: None, capsys: pytest.CaptureFixture[str]
) -> None:
    db_url = os.environ["DATABASE_URL"]
    assert rp.cmd_init_schema(argparse.Namespace()) == 0
    capsys.readouterr()
    _clean_db(db_url)

    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, title, journal, year, citations, corpus_source,
                has_source_data, predicted_grade, scan_status, impact_signals
            ) VALUES
                ('PMC8700001', '44c 2021 mid-tier Cell Rep', 'Cell Reports', 2021, 44, 'pmc_oa', FALSE, 'A', 'scanned_clean', '{}'::jsonb),
                ('PMC8700002', '44c 2025 non-flagship PLOS ONE', 'PLOS ONE', 2025, 44, 'pmc_oa', TRUE, 'A', 'scanned_clean', '{}'::jsonb),
                ('PMC8700003', '300c high-cite paper', 'PLOS ONE', 2020, 300, 'pmc_oa', FALSE, 'A', 'scanned_clean', '{}'::jsonb),
                ('PMC8700004', '120c open-data paper', 'Scientific Reports', 2021, 120, 'pmc_oa', TRUE, 'A', 'scanned_clean', '{}'::jsonb),
                ('PMC8700005', '2025 Nature recent flagship', 'Nature', 2025, 12, 'pmc_oa', FALSE, 'S', 'scanned_clean', '{}'::jsonb),
                ('PMC8700006', '30c CTgov trial paper', 'PLOS ONE', 2021, 30, 'pmc_oa', FALSE, 'A', 'scanned_clean', '{"ctgov": {"nct_id": "NCT00000001"}}'::jsonb),
                ('PMC8700007', '30c OpenAlex landmark PDF', 'PLOS ONE', 2021, 30, 'pmc_oa', FALSE, 'A', 'scanned_clean', '{"openalex_pdf_gcs_uri": "gs://b/p.pdf"}'::jsonb)
            """
        )

    claimed_pmcids: list[str] = []
    for _ in range(10):
        row = _claim_discovery(capsys)
        if row is None:
            break
        claimed_pmcids.append(row["pmcid"])

    assert set(claimed_pmcids) == {
        "PMC8700003",
        "PMC8700004",
        "PMC8700005",
        "PMC8700006",
        "PMC8700007",
    }
    assert "PMC8700001" not in claimed_pmcids
    assert "PMC8700002" not in claimed_pmcids
