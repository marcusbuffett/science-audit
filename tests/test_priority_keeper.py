"""Unit and scratch-DB tests for the priority-gated Spot Scanner Auto-Keeper."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from contextlib import nullcontext
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import dict_row

from scripts import ensure_spot_scanners as keeper
from scripts.lib import blood_runner as worker

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SCRIPT = ROOT / "infra/launch_spot_scanner.sh"
SERVICE_FILE = ROOT / "infra/systemd/science-audit-priority-keeper.service"
TIMER_FILE = ROOT / "infra/systemd/science-audit-priority-keeper.timer"
RISK_SCORER_SERVICE_FILE = ROOT / "infra/systemd/science-audit-risk-scorer.service"
RISK_SCORER_TIMER_FILE = ROOT / "infra/systemd/science-audit-risk-scorer.timer"


class _FakeResult:
    def __init__(self, rows=None):
        self._rows = rows or []

    def fetchall(self):
        return self._rows


class _FakeDB:
    def __init__(self):
        self.calls: list[tuple[str, object]] = []

    def transaction(self):
        return nullcontext()

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return _FakeResult()


def test_worker_min_priority_threshold_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BATCH_MIN_PRIORITY", raising=False)
    assert worker.min_priority_threshold() == 0.0

    monkeypatch.setenv("BATCH_MIN_PRIORITY", "")
    assert worker.min_priority_threshold() == 0.0

    monkeypatch.setenv("BATCH_MIN_PRIORITY", "10000")
    assert worker.min_priority_threshold() == 10000.0

    monkeypatch.setenv("BATCH_MIN_PRIORITY", "1234.5")
    assert worker.min_priority_threshold() == 1234.5

    for bad in ("-1", "nan", "inf", "not-a-number"):
        monkeypatch.setenv("BATCH_MIN_PRIORITY", bad)
        with pytest.raises(ValueError):
            worker.min_priority_threshold()


def test_worker_claim_sql_filters_by_min_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.delenv("BATCH_MIN_PRIORITY", raising=False)

    db_unfiltered = _FakeDB()
    worker.claim(db_unfiltered, "job-1", 10, "pmc_oa")
    sql0, params0 = db_unfiltered.calls[0]
    assert "priority_score >=" not in sql0
    assert "min_priority" not in params0

    monkeypatch.setenv("BATCH_MIN_PRIORITY", "10000")
    db_filtered = _FakeDB()
    worker.claim(db_filtered, "job-2", 10, "pmc_oa")
    sql1, params1 = db_filtered.calls[0]
    assert "AND priority_score >= %(min_priority)s" in sql1
    assert params1["min_priority"] == 10000.0

    monkeypatch.setenv("BATCH_SCAN_MODE", "v16_rescan")
    db_rescan = _FakeDB()
    worker.claim(db_rescan, "job-3", 10, "pmc_oa")
    sql2, params2 = db_rescan.calls[0]
    assert "AND priority_score >= %(min_priority)s" in sql2
    assert params2["min_priority"] == 10000.0


def test_worker_claim_min_priority_scratch_db(scratch_db, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setenv("BATCH_MIN_PRIORITY", "10000")
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        conn.execute("TRUNCATE grade_s_candidates")
        rows = [
            ("PMC9000001", "pmc_oa", 25000.0, False, "pending"),
            ("PMC9000002", "pmc_oa", 10000.0, False, "pending"),
            ("PMC9000003", "pmc_oa", 9999.9, False, "pending"),
            ("PMC9000004", "pmc_oa", 50.0, False, "pending"),
        ]
        for pmcid, source, prio, is_priv, status in rows:
            conn.execute(
                """
                INSERT INTO grade_s_candidates (pmcid, corpus_source, priority_score, is_private, scan_status)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (pmcid, source, prio, is_priv, status),
            )
        conn.commit()

        claimed = worker.claim(conn, "prio-job", 10, "pmc_oa")
        assert sorted(r["pmcid"] for r in claimed) == ["PMC9000001", "PMC9000002"]

        # Once high-priority rows are exhausted, priority-gated worker receives empty batch.
        assert worker.claim(conn, "prio-job", 10, "pmc_oa") == []

        remaining = conn.execute(
            "SELECT pmcid FROM grade_s_candidates WHERE scan_status = 'pending' ORDER BY pmcid"
        ).fetchall()
        assert [r["pmcid"] for r in remaining] == ["PMC9000003", "PMC9000004"]


@pytest.mark.parametrize(
    ("pending", "cap_vms", "papers_per_vm", "expected"),
    [
        (0, 6, 12000, 0),
        (-5, 6, 12000, 0),
        (200, 6, 12000, 1),
        (500, 6, 12000, 1),
        (12000, 6, 12000, 1),
        (12001, 6, 12000, 2),
        (48000, 6, 12000, 4),
        (50000, 6, 12000, 5),
        (200000, 6, 12000, 6),
        (50000, 0, 12000, 0),
    ],
)
def test_desired_spot_vms_proportional_scaling(
    pending: int, cap_vms: int, papers_per_vm: int, expected: int
) -> None:
    assert (
        keeper.desired_spot_vms(pending, cap_vms=cap_vms, papers_per_vm=papers_per_vm)
        == expected
    )


@pytest.mark.parametrize(
    ("pending", "min_pending", "expected"),
    [
        (0, 25, 0),
        (1, 25, 0),
        (24, 25, 0),
        (25, 25, 1),
        (26, 25, 1),
        (12000, 25, 1),
        (12001, 25, 2),
        (0, 0, 0),
        (1, 0, 1),
        (1, -5, 1),
    ],
)
def test_desired_spot_vms_min_pending_floor(
    pending: int, min_pending: int, expected: int
) -> None:
    assert (
        keeper.desired_spot_vms(
            pending, cap_vms=6, papers_per_vm=12000, min_pending=min_pending
        )
        == expected
    )


def test_vm_prefix_normalization_and_isolated_state_file() -> None:
    assert keeper.normalize_vm_prefix("science-audit-spot-prio") == "science-audit-spot-prio-"
    assert keeper.normalize_vm_prefix("science-audit-spot-prio-") == "science-audit-spot-prio-"
    assert keeper.normalize_vm_prefix("") == keeper.VM_PREFIX
    assert keeper.state_file_for_prefix(keeper.VM_PREFIX) == keeper.STATE_FILE
    prio_state = keeper.state_file_for_prefix("science-audit-spot-prio")
    assert prio_state != keeper.STATE_FILE
    assert prio_state.name == "fleet_keeper_state_science-audit-spot-prio.json"


def test_keeper_min_priority_queue_status_and_requeue_scratch_db(scratch_db) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        conn.execute("TRUNCATE grade_s_candidates")
        conn.execute(
            """
            INSERT INTO grade_s_candidates
                (pmcid, corpus_source, priority_score, is_private, scan_status, claimed_at, impact_signals)
            VALUES
                ('PMC1', 'pmc_oa', 20000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('PMC2', 'europe_pmc_ft', 15000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('PMC3', 'nih_author_manuscript', 12000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('PMC4', 'blast_radius_pmc', 10000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('PMC5', 'pmc_oa', 9999, FALSE, 'pending', NULL, '{}'::jsonb),
                ('PMC6', 'pmc_oa', 25000, TRUE, 'pending', NULL, '{}'::jsonb),
                ('PMC7', 'springer_nature', 22000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('PMC8', 'pmc_oa', 18000, FALSE, 'pending', NULL,
                    jsonb_build_object('scan_deferred_until', (now() + interval '2 hours')::text)),
                ('PMC9', 'pmc_oa', 16000, FALSE, 'claimed', now() - interval '90 minutes', '{}'::jsonb),
                ('PMC10', 'pmc_oa', 50, FALSE, 'claimed', now() - interval '90 minutes', '{}'::jsonb),
                ('PMC11', 'pmc_oa', 17000, FALSE, 'claimed', now() - interval '10 minutes', '{}'::jsonb)
            """
        )
        conn.commit()

    requeued = keeper.requeue_stale_oa_claims(75, min_priority=10000)
    assert requeued == 1

    status = keeper.queue_status(mode="normal", pending_limit=72000, min_priority=10000)
    # PMC1 + requeued PMC9 = 2 for pmc_oa; plus 1 each for europe_pmc_ft, nihms, blast_radius_pmc
    assert status["pmc_oa_pending"] == 2
    assert status["europe_pmc_ft_pending"] == 1
    assert status["nihms_pending"] == 1
    assert status["blast_radius_pmc_pending"] == 1
    # Only PMC11 remains claimed at >= 10000 (PMC10 is < 10000 and stays claimed)
    assert status["oa_claimed"] == 1

    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        still_claimed = conn.execute(
            "SELECT pmcid FROM grade_s_candidates WHERE scan_status = 'claimed' ORDER BY pmcid"
        ).fetchall()
        assert [r["pmcid"] for r in still_claimed] == ["PMC10", "PMC11"]


def test_keeper_main_idle_and_active_json_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(keeper, "STATE_DIR", tmp_path)
    monkeypatch.setattr(keeper, "STATE_FILE", tmp_path / "fleet_keeper_state.json")
    monkeypatch.setattr(keeper, "requeue_stale_oa_claims", lambda *_a, **_kw: 0)
    monkeypatch.setattr(keeper, "global_cpu_quota", lambda _project: (512, 64))
    monkeypatch.setattr(keeper, "resolve_scanner_image", lambda _project: "us-central1-docker.pkg.dev/p/r/img:blood-v1")
    monkeypatch.setattr(keeper, "list_active_spot_vms", lambda _project, vm_prefix=keeper.VM_PREFIX: [])
    monkeypatch.setattr(keeper.time, "sleep", lambda _s: None)

    refill_calls: list[tuple] = []
    monkeypatch.setattr(keeper, "maybe_refill_queue", lambda *a, **kw: refill_calls.append(a) or False)

    launches: list[dict] = []
    monkeypatch.setattr(keeper, "launch_vm", lambda **kw: launches.append(kw) or True)

    # Case 1: 0 high-priority pending -> 0 VMs launched, no refill
    monkeypatch.setattr(
        keeper,
        "queue_status",
        lambda **_kw: {
            "pmc_oa_pending": 0,
            "europe_pmc_ft_pending": 0,
            "nihms_pending": 0,
            "blast_radius_pmc_pending": 0,
            "oa_claimed": 0,
        },
    )
    keeper.main(
        [
            "--min-priority",
            "10000",
            "--vm-prefix",
            "science-audit-spot-prio",
            "--target-vms",
            "6",
            "--papers-per-vm",
            "12000",
        ]
    )
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    status_idle = json.loads(out_lines[-1])
    assert status_idle["min_priority"] == 10000.0
    assert status_idle["high_priority_pending"] == 0
    assert status_idle["desired_vms"] == 0
    assert status_idle["launched_vms"] == 0
    assert launches == []
    assert refill_calls == []

    # Case 2: 50,000 high-priority pending -> 5 VMs launched with BATCH_MIN_PRIORITY and isolated prefix
    monkeypatch.setattr(
        keeper,
        "queue_status",
        lambda **_kw: {
            "pmc_oa_pending": 48000,
            "europe_pmc_ft_pending": 1000,
            "nihms_pending": 1000,
            "blast_radius_pmc_pending": 0,
            "oa_claimed": 12,
        },
    )
    keeper.main(
        [
            "--min-priority",
            "10000",
            "--vm-prefix",
            "science-audit-spot-prio",
            "--target-vms",
            "6",
            "--papers-per-vm",
            "12000",
        ]
    )
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    status_active = json.loads(out_lines[-1])
    assert status_active["min_priority"] == 10000.0
    assert status_active["high_priority_pending"] == 50000
    assert status_active["desired_vms"] == 5
    assert status_active["launched_vms"] == 5
    assert len(launches) == 5
    assert all(call["vm_name"].startswith("science-audit-spot-prio-") for call in launches)
    assert all(call["min_priority"] == 10000.0 for call in launches)
    assert all(call["vm_tag"] == "science-audit-spot,science-audit-spot-prio" for call in launches)
    assert refill_calls == []


def test_keeper_main_min_pending_floor_and_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(keeper, "STATE_DIR", tmp_path)
    monkeypatch.setattr(keeper, "STATE_FILE", tmp_path / "fleet_keeper_state.json")
    monkeypatch.setattr(keeper, "requeue_stale_oa_claims", lambda *_a, **_kw: 0)
    monkeypatch.setattr(keeper, "global_cpu_quota", lambda _project: (512, 64))
    monkeypatch.setattr(keeper, "resolve_scanner_image", lambda _project: "us-central1-docker.pkg.dev/p/r/img:blood-v1")
    monkeypatch.setattr(keeper, "list_active_spot_vms", lambda _project, vm_prefix=keeper.VM_PREFIX: [])
    monkeypatch.setattr(keeper.time, "sleep", lambda _s: None)

    launches: list[dict] = []
    monkeypatch.setattr(keeper, "launch_vm", lambda **kw: launches.append(kw) or True)

    # Below --min-pending 25 (e.g. 24 stray papers) -> 0 VMs launched
    monkeypatch.setattr(
        keeper,
        "queue_status",
        lambda **_kw: {
            "pmc_oa_pending": 24,
            "europe_pmc_ft_pending": 0,
            "nihms_pending": 0,
            "blast_radius_pmc_pending": 0,
            "oa_claimed": 0,
        },
    )
    keeper.main(
        [
            "--min-priority",
            "10000",
            "--min-pending",
            "25",
            "--vm-prefix",
            "science-audit-spot-prio",
            "--target-vms",
            "6",
            "--papers-per-vm",
            "12000",
        ]
    )
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    below = json.loads(out_lines[-1])
    assert below["min_pending"] == 25
    assert below["pending_total"] == 24
    assert below["desired_vms"] == 0
    assert below["launched_vms"] == 0
    assert launches == []

    # At --min-pending 25 -> 1 VM launched
    monkeypatch.setattr(
        keeper,
        "queue_status",
        lambda **_kw: {
            "pmc_oa_pending": 25,
            "europe_pmc_ft_pending": 0,
            "nihms_pending": 0,
            "blast_radius_pmc_pending": 0,
            "oa_claimed": 0,
        },
    )
    keeper.main(
        [
            "--min-priority",
            "10000",
            "--min-pending",
            "25",
            "--vm-prefix",
            "science-audit-spot-prio",
            "--target-vms",
            "6",
            "--papers-per-vm",
            "12000",
        ]
    )
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    at_floor = json.loads(out_lines[-1])
    assert at_floor["min_pending"] == 25
    assert at_floor["pending_total"] == 25
    assert at_floor["desired_vms"] == 1
    assert at_floor["launched_vms"] == 1
    assert len(launches) == 1

    # Invalid --min-pending < 1 is rejected by CLI parser
    with pytest.raises(SystemExit):
        keeper.main(["--min-pending", "0"])


def test_launch_vm_env_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_envs: list[dict[str, str]] = []

    def fake_run(_cmd, *, env, **_kw):
        captured_envs.append(dict(env))
        return subprocess.CompletedProcess(args=_cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(keeper.subprocess, "run", fake_run)
    monkeypatch.setenv("BATCH_MIN_PRIORITY", "99999")

    assert keeper.launch_vm(
        project="mbuffett-personal",
        image="img:blood-v1",
        vm_name="science-audit-spot-prio-0101-1",
        zone="us-central1-a",
        machine_type="n2-highcpu-32",
        workers=28,
        scan_mode="normal",
        corpus_filter="pmc_oa",
        max_hours=4,
        max_papers=15000,
        min_priority=10000.0,
        vm_tag="science-audit-spot,science-audit-spot-prio",
    )
    assert captured_envs[-1]["BATCH_MIN_PRIORITY"] == "10000"
    assert captured_envs[-1]["SPOT_VM_TAG"] == "science-audit-spot,science-audit-spot-prio"

    # Unfiltered launch must not inherit ambient BATCH_MIN_PRIORITY
    assert keeper.launch_vm(
        project="mbuffett-personal",
        image="img:blood-v1",
        vm_name="science-audit-spot-oa-0101-1",
        zone="us-central1-a",
        machine_type="n2-highcpu-32",
        workers=28,
        scan_mode="normal",
        corpus_filter="pmc_oa",
        max_hours=8,
        max_papers=150000,
        min_priority=0.0,
    )
    assert "BATCH_MIN_PRIORITY" not in captured_envs[-1]
    assert "SPOT_VM_TAG" not in captured_envs[-1]


def test_launch_spot_scanner_sh_syntax_and_env_passthrough(tmp_path: Path) -> None:
    syntax = subprocess.run(["bash", "-n", str(LAUNCH_SCRIPT)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()

    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" > "{capture_dir}/args.txt"
for arg in "$@"; do
  case "$arg" in
    --metadata-from-file=startup-script=*)
      src="${{arg#--metadata-from-file=startup-script=}}"
      cp "$src" "{capture_dir}/startup.sh"
      ;;
  esac
done
"""
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)

    base_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "BATCH_SCANNER_IMAGE": "us-central1-docker.pkg.dev/mbuffett-personal/cloud-run-source-deploy/science-audit-batch-scanner:blood-v1",
        "SPOT_VM_NAME": "science-audit-spot-prio-test-1",
    }

    # 1. With BATCH_MIN_PRIORITY and SPOT_VM_TAG set
    env_prio = {
        **base_env,
        "BATCH_MIN_PRIORITY": "10000",
        "SPOT_VM_TAG": "science-audit-spot,science-audit-spot-prio",
    }
    res_prio = subprocess.run(["bash", str(LAUNCH_SCRIPT)], env=env_prio, capture_output=True, text=True)
    assert res_prio.returncode == 0, res_prio.stderr
    args_prio = (capture_dir / "args.txt").read_text()
    startup_prio = (capture_dir / "startup.sh").read_text()
    assert "--tags=science-audit-spot,science-audit-spot-prio" in args_prio
    assert "if [[ -n \"10000\" ]]; then\n    printf 'BATCH_MIN_PRIORITY=%s\\n' \"10000\"" in startup_prio

    # 2. Without BATCH_MIN_PRIORITY or SPOT_VM_TAG -> existing defaults preserved
    res_default = subprocess.run(["bash", str(LAUNCH_SCRIPT)], env=base_env, capture_output=True, text=True)
    assert res_default.returncode == 0, res_default.stderr
    args_default = (capture_dir / "args.txt").read_text()
    startup_default = (capture_dir / "startup.sh").read_text()
    assert "--tags=science-audit-spot\n" in args_default
    assert 'if [[ -n "" ]]; then' in startup_default


def test_priority_keeper_systemd_units() -> None:
    service = SERVICE_FILE.read_text()
    timer = TIMER_FILE.read_text()

    assert "Type=oneshot" in service
    assert "Environment=GCP_PROJECT=mbuffett-personal" in service
    for flag in (
        "--project mbuffett-personal",
        "--min-priority 10000",
        "--min-pending 25",
        "--vm-prefix science-audit-spot-prio",
        "--target-vms 6",
        "--papers-per-vm 12000",
        "--machine-type n2-highcpu-32",
        "--workers 28",
        "--max-hours 4",
        "--max-papers 15000",
        "--cloud-run-tasks 0",
    ):
        assert flag in service
    assert "--auto-refill" not in service

    assert "OnBootSec=3min" in timer
    assert "OnUnitActiveSec=10min" in timer
    assert "Persistent=true" in timer
    assert "Unit=science-audit-priority-keeper.service" in timer


def test_risk_scorer_systemd_units() -> None:
    assert RISK_SCORER_SERVICE_FILE.is_file()
    assert RISK_SCORER_TIMER_FILE.is_file()

    service = RISK_SCORER_SERVICE_FILE.read_text()
    timer = RISK_SCORER_TIMER_FILE.read_text()

    assert "[Unit]" in service
    assert "[Service]" in service
    assert "Type=oneshot" in service
    assert "WorkingDirectory=%h/projects/science-audit" in service
    assert "Environment=PYTHONUNBUFFERED=1" in service
    assert "Environment=PYTHONPATH=%h/projects/science-audit" in service
    assert "%h/.local/share/mise/shims" in service
    assert "uv run %h/projects/science-audit/scripts/risk_prioritizer.py score-queue" in service
    assert "Nice=10" in service

    assert "[Unit]" in timer
    assert "[Timer]" in timer
    assert "[Install]" in timer
    assert "OnBootSec=5min" in timer
    assert "OnUnitActiveSec=30min" in timer
    assert "Persistent=true" in timer
    assert "Unit=science-audit-risk-scorer.service" in timer
    assert "WantedBy=timers.target" in timer
