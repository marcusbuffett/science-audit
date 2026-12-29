# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2"]
# ///
"""Keep GCE Spot scanners (and budget-capped Cloud Run burst) running until all PMC OA drains.

Designed to be invoked every 5 minutes by science-audit-spot-keeper.timer:
  1. Requeues stale OA claims older than 75 minutes.
  2. Auto-refills grade_s_candidates with the next full-corpus PMC OA tier from
     pmc.duckdb whenever pmc_oa_pending drops below --refill-threshold.
  3. Reads live CPUS_ALL_REGIONS quota and active `science-audit-spot-oa-*` VMs,
     asks each RUNNING one over SSH how many scanner containers are alive, and
     deletes a VM seen below half strength on two cycles so step 4 replaces it.
  4. Launches Spot VMs across us-central1 and us-east1 (up to --target-vms or
     live CPUS_ALL_REGIONS quota).
  5. While CPUS_ALL_REGIONS <= 32 AND Cloud Run spend < --cloud-run-max-usd,
     keeps 1 budget-capped Cloud Run Jobs execution (--cloud-run-tasks) running
     back-to-back until Spot quota increases or budget cap is reached.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_db import connect

ZONES = tuple(
    z.strip()
    for z in os.getenv(
        "SPOT_ZONES",
        "us-central1-a,us-central1-b,us-central1-c,us-central1-f,"
        "us-east1-b,us-east1-c,us-east1-d,"
        "us-east4-a,us-east4-b,us-east4-c,"
        "us-west1-a,us-west1-b,us-south1-a",
    ).split(",")
    if z.strip()
)
VM_PREFIX = "science-audit-spot-oa-"
RESCAN_QUEUES = {
    "v16_rescan": ("v16_rescan", "v16"),
    "panel_index_backfill": ("panel_idx", "panel_idx"),
    "images_only": ("images_only", "v21_img"),
}
PAPERS_PER_VM = 5000
MAX_VMS_PER_REGION = 8  # 8 * 16 = 128 vCPUs <= 200 N2_CPUS and <= 8 IN_USE_ADDRESSES
STATE_DIR = Path.home() / ".cache/science-audit-scanner"
STATE_FILE = STATE_DIR / "fleet_keeper_state.json"
REFILL_ORDER = (
    "wiley_elsevier_oup_oa",
    "bmc_all",
    "remaining_pmc_oa",
    "frontiers_all",
    "mdpi_all",
    "hindawi_dove_spandidos",
)
BOOT_GRACE_MINUTES = 15
DEGRADED_STRIKES = 2
WORKER_PROBE = (
    "live=0; if command -v docker >/dev/null; then "
    "ids=$(sudo -n docker ps -q --filter name=^scanner-) || exit 1; "
    "live=$(echo $ids | wc -w); fi; "
    'echo "$live $(ls /var/log/workers/worker-*.log 2>/dev/null | wc -l)"'
)
# Cloud Run Gen2 1 vCPU + 2 GiB ≈ $0.1044/task-hr
USD_PER_CR_TASK_HOUR = 0.1044


def load_state() -> dict:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text())
        except (OSError, ValueError):
            pass
    return {"cloud_run_spent_usd": 0.0, "cloud_run_executions": [], "ingested_presets": []}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_FILE)


def vcpus_for_machine(machine_type: str) -> int:
    try:
        return int(machine_type.rsplit("-", 1)[-1])
    except ValueError:
        return 32


def global_cpu_quota(project: str) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "gcloud",
            "compute",
            "project-info",
            "describe",
            "--project",
            project,
            "--format=json(quotas)",
        ],
        text=True,
    )
    data = json.loads(out or "{}")
    for q in data.get("quotas", []):
        if q.get("metric") == "CPUS_ALL_REGIONS":
            return int(float(q.get("limit", 32))), int(float(q.get("usage", 0)))
    return 32, 0


def resolve_scanner_image(project: str) -> str:
    return subprocess.check_output(
        [
            "gcloud",
            "run",
            "jobs",
            "describe",
            "science-audit-batch-scanner",
            "--project",
            project,
            "--region",
            "us-central1",
            "--format=value(spec.template.spec.template.spec.containers[0].image)",
        ],
        text=True,
    ).strip()


def queue_status(mode: str = "normal", *, pending_limit: int = 150000) -> dict[str, int]:
    status = dict.fromkeys((
        "pmc_oa_pending", "europe_pmc_ft_pending", "nihms_pending", "oa_claimed",
        "plos_one_pending", "plos_one_done", "v16_rescan_pending", "v16_rescan_done",
        "panel_idx_pending", "panel_idx_done", "images_only_pending",
    ), 0)
    with connect() as conn:
        conn.execute("SET LOCAL statement_timeout = '10000'")
        if mode == "normal":
            remaining = pending_limit
            for source, key in (
                ("pmc_oa", "pmc_oa_pending"),
                ("europe_pmc_ft", "europe_pmc_ft_pending"),
                ("nih_author_manuscript", "nihms_pending"),
            ):
                row = conn.execute(
                    """
                    SELECT count(*) AS pending FROM (
                        SELECT 1 FROM grade_s_candidates
                        WHERE scan_status = 'pending' AND corpus_source = %(source)s
                        LIMIT %(limit)s OFFSET (
                            SELECT count(*) FROM grade_s_candidates
                            WHERE scan_status = 'pending' AND corpus_source = %(source)s AND is_private
                        )
                    ) pending
                    """,
                    {"source": source, "limit": max(1, remaining)},
                ).fetchone()
                status[key] = row["pending"]
                remaining -= row["pending"]
            status["oa_claimed"] = conn.execute(
                """
                SELECT count(*) AS claimed FROM grade_s_candidates
                WHERE scan_status = 'claimed'
                  AND corpus_source IN ('pmc_oa', 'europe_pmc_ft', 'nih_author_manuscript')
                """
            ).fetchone()["claimed"]
        else:
            prefix, key = RESCAN_QUEUES[mode]
            scope = "scan_status IN ('scanned_clean', 'flagged')"
            if mode == "images_only":
                scope = """scan_status=states.status AND NOT is_private
                    AND corpus_source='pmc_oa' AND priority_score >= 70
                    AND (NOT (impact_signals ? 'v21_img_claimed')
                         OR (impact_signals->>'v21_img_claimed')::timestamptz < now()-interval '65 minutes')"""
            candidates = f"""
                SELECT 1 FROM grade_s_candidates
                WHERE {scope} AND NOT (impact_signals ? %(done)s)
                  AND COALESCE((impact_signals->>%(deferred)s)::timestamptz <= now(), true)"""
            if mode == "images_only":
                candidates = f"""
                    SELECT 1 FROM (VALUES ('pending'),('scanned_clean'),('flagged')) AS states(status)
                    CROSS JOIN LATERAL (
                        {candidates} LIMIT %(limit)s
                    ) candidates"""
            row = conn.execute(
                f"SELECT count(*) AS pending FROM ({candidates} LIMIT %(limit)s) pending",
                {"done": f"{key}_done", "deferred": f"{key}_deferred_until", "limit": pending_limit},
            ).fetchone()
            status[f"{prefix}_pending"] = row["pending"]
    return status


def requeue_stale_oa_claims(stale_minutes: int = 75) -> int:
    with connect() as conn:
        with conn.transaction():
            res = conn.execute(
                """
                UPDATE grade_s_candidates
                SET scan_status='pending', claimed_at=NULL, batch_job_id=NULL, updated_at=now()
                WHERE corpus_source IN ('pmc_oa', 'europe_pmc_ft', 'nih_author_manuscript', 'blast_radius_pmc')
                  AND scan_status='claimed'
                  AND claimed_at < now() - make_interval(mins => %s)
                """,
                (stale_minutes,),
            )
            return res.rowcount


def list_active_spot_vms(project: str) -> list[dict]:
    out = subprocess.check_output(
        [
            "gcloud",
            "compute",
            "instances",
            "list",
            "--project",
            project,
            f"--filter=name~'^{VM_PREFIX}' AND status:(PROVISIONING,STAGING,RUNNING)",
            "--format=json(name,zone,status,machineType,creationTimestamp)",
        ],
        text=True,
    )
    return json.loads(out or "[]")


def probe_workers(project: str, vm: dict) -> tuple[int, int] | None:
    try:
        proc = subprocess.run(
            [
                "gcloud",
                "compute",
                "ssh",
                vm["name"],
                "--project",
                project,
                "--zone",
                vm["zone"].rsplit("/", 1)[-1],
                "--quiet",
                "--ssh-flag=-oConnectTimeout=10",
                "--ssh-flag=-oBatchMode=yes",
                "--command",
                WORKER_PROBE,
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if proc.returncode != 0:
            return None
        live, launched = proc.stdout.split()[-2:]
        return int(live), int(launched)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None


def replace_degraded_vms(
    project: str, active: list[dict], workers: int, state: dict, *, dry_run: bool
) -> list[dict]:
    now = datetime.now(timezone.utc)
    booted = [
        vm
        for vm in active
        if vm.get("status") == "RUNNING"
        and vm.get("creationTimestamp")
        and (now - datetime.fromisoformat(vm["creationTimestamp"])).total_seconds()
        >= BOOT_GRACE_MINUTES * 60
    ]
    with ThreadPoolExecutor(8) as pool:
        probes = list(pool.map(lambda vm: probe_workers(project, vm), booted))
    previous = state.get("degraded_vms", {})
    strikes = {vm["name"]: previous[vm["name"]] for vm in active if vm["name"] in previous}
    deleted = set()
    for vm, probe in zip(booted, probes):
        name = vm["name"]
        if probe is None:
            print(f"Worker probe failed on {name}; leaving it alone.", flush=True)
            continue
        live, launched = probe
        expected = launched or workers
        if 2 * live >= expected:
            strikes.pop(name, None)
            continue
        strikes[name] = strikes.get(name, 0) + 1
        print(f"DEGRADED {name}: {live}/{expected} workers alive (strike {strikes[name]})", flush=True)
        if strikes[name] < DEGRADED_STRIKES:
            continue
        if dry_run:
            print(f"[dry-run] would delete {name}", flush=True)
            continue
        proc = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "delete",
                name,
                "--project",
                project,
                "--zone",
                vm["zone"].rsplit("/", 1)[-1],
                "--quiet",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            print(f"DELETED degraded {name}", flush=True)
            deleted.add(name)
            strikes.pop(name)
        else:
            print(f"FAILED delete {name}: {proc.stderr.strip()[:300]}", flush=True)
    if not dry_run:
        state["degraded_vms"] = strikes
        save_state(state)
    return [vm for vm in active if vm["name"] not in deleted]


def list_running_cloud_run_executions(project: str) -> list[str]:
    out = subprocess.check_output(
        [
            "gcloud",
            "run",
            "jobs",
            "executions",
            "list",
            "--job=science-audit-batch-scanner",
            "--project",
            project,
            "--region=us-central1",
            "--limit=10",
            "--format=json(metadata.name,status.runningCount,status.completionTime)",
        ],
        text=True,
    )
    items = json.loads(out or "[]")
    running = []
    for item in items:
        st = item.get("status") or {}
        if not st.get("completionTime"):
            running.append((item.get("metadata") or {}).get("name", ""))
    return [n for n in running if n]


def launch_cloud_run_burst(project: str, tasks: int, corpus_filter: str) -> str | None:
    proc = subprocess.run(
        [
            "gcloud",
            "run",
            "jobs",
            "execute",
            "science-audit-batch-scanner",
            "--project",
            project,
            "--region=us-central1",
            "--tasks",
            str(tasks),
            "--update-env-vars",
            (
                f"BATCH_CORPUS_FILTER={corpus_filter},"
                "BATCH_MAX_PAPERS=2000,"
                "BATCH_CLAIM_SIZE=25,"
                "BATCH_RUST_THREADS=1,"
                "BATCH_SKIP_HIGH_FP=0,"
                "BATCH_SOFT_DEADLINE_SEC=3400,"
                "PUBLISHER_MIN_INTERVAL_SEC=0"
            ),
            "--async",
            "--quiet",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        msg = (proc.stdout + "\n" + proc.stderr).strip()
        print(f"LAUNCHED Cloud Run burst ({tasks} tasks, filter={corpus_filter}): {msg[:240]}", flush=True)
        return datetime.now(timezone.utc).isoformat()
    print(f"FAILED Cloud Run burst: {proc.stderr.strip()[:300]}", flush=True)
    return None


def maybe_refill_queue(state: dict, pmc_oa_pending: int, threshold: int) -> bool:
    if pmc_oa_pending >= threshold:
        return False
    done = set(state.get("ingested_presets", []))
    for preset in REFILL_ORDER:
        if preset in done:
            continue
        print(f"pmc_oa_pending={pmc_oa_pending:,} < {threshold:,}; ingesting next preset '{preset}'...", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/ingest_full_oa_journals.py"),
                "--preset",
                preset,
                "--apply",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        print(proc.stdout[-800:] if proc.stdout else "", flush=True)
        if proc.returncode == 0:
            state.setdefault("ingested_presets", []).append(preset)
            save_state(state)
            # Enrich newly ingested pending papers with NIH iCite citation counts
            # so Spot scanners work highest-citation / highest-impact first.
            backfill_script = ROOT / "scripts/backfill_pending_citations.py"
            if backfill_script.is_file():
                bf = subprocess.run(
                    [sys.executable, str(backfill_script), "--apply"],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                if bf.stdout:
                    print(bf.stdout[-400:], flush=True)
            return True
        print(f"Refill preset '{preset}' failed: {proc.stderr[-400:]}", flush=True)
        return False
    return False


def launch_vm(
    *,
    project: str,
    image: str,
    vm_name: str,
    zone: str,
    machine_type: str,
    workers: int,
    scan_mode: str,
    corpus_filter: str,
    max_hours: int,
    max_papers: int,
) -> bool:
    env = os.environ.copy()
    if scan_mode == "images_only":
        env.pop("BATCH_EMIT_NUMERIC_INDEX_GCS", None)
    env.update(
        {
            "GCP_PROJECT": project,
            "BATCH_SCANNER_IMAGE": image,
            "SPOT_ZONE": zone,
            "SPOT_VM_NAME": vm_name,
            "SPOT_MACHINE_TYPE": machine_type,
            "SPOT_WORKERS": str(workers),
            "BATCH_SCAN_MODE": scan_mode,
            "BATCH_CORPUS_FILTER": corpus_filter,
            "BATCH_MAX_PAPERS": str(max_papers),
            "BATCH_CLAIM_SIZE": "25",
            "SPOT_MAX_HOURS": str(max_hours),
            "PUBLISHER_MIN_INTERVAL_SEC": "0",
            **(
                {"BATCH_EMIT_NUMERIC_INDEX_GCS": "gs://mbuffett-science-audit-corpus/numeric_index/shards"}
                if scan_mode not in ("panel_index_backfill", "images_only")
                else {}
            ),
            **(
                {
                    "BATCH_EMIT_PANEL_INDEX_GCS": (
                        "gs://mbuffett-science-audit-corpus/panel_index/shards_sscd"
                        if ":sscd-" in image or ":blood-" in image or scan_mode == "images_only"
                        else "gs://mbuffett-science-audit-corpus/panel_index/shards"
                    )
                }
                if scan_mode in ("normal", "panel_index_backfill", "images_only")
                else {}
            ),
        }
    )
    proc = subprocess.run(
        ["bash", str(ROOT / "infra/launch_spot_scanner.sh")],
        env=env,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        print(f"LAUNCHED {vm_name} in {zone} ({machine_type}, {workers}w, mode={scan_mode}, filter={corpus_filter})", flush=True)
        return True
    print(f"FAILED {vm_name} in {zone}: {proc.stderr.strip()[:400]}", flush=True)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="mbuffett-personal")
    parser.add_argument("--scan-mode", default="normal", choices=("normal", *RESCAN_QUEUES))
    parser.add_argument("--target-vms", type=int, default=12)
    parser.add_argument("--auto-scale-to-quota", action="store_true")
    parser.add_argument("--machine-type", default="n2-highcpu-32")
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--max-hours", type=int, default=8)
    parser.add_argument("--max-papers", type=int, default=150000)
    parser.add_argument("--cloud-run-tasks", type=int, default=0,
                        help="If >0 and CPUS_ALL_REGIONS<=32, keep 1 Cloud Run burst execution running up to budget cap")
    parser.add_argument("--cloud-run-max-usd", type=float, default=110.0)
    parser.add_argument("--auto-refill", action="store_true",
                        help="Automatically ingest next PMC OA S3 tier when pending drops below --refill-threshold")
    parser.add_argument("--refill-threshold", type=int, default=150000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    state = load_state()
    requeued = requeue_stale_oa_claims(75) if not args.dry_run and args.scan_mode != "images_only" else 0
    refill = args.scan_mode == "normal" and args.auto_refill and not args.dry_run
    pending_limit = max(1, args.target_vms * PAPERS_PER_VM, args.refill_threshold if refill else 0)
    status = queue_status(mode=args.scan_mode, pending_limit=pending_limit)
    if refill and maybe_refill_queue(state, status["pmc_oa_pending"], args.refill_threshold):
        status = queue_status(mode=args.scan_mode, pending_limit=pending_limit)

    active = list_active_spot_vms(args.project)
    if args.scan_mode in RESCAN_QUEUES:
        prefix, _ = RESCAN_QUEUES[args.scan_mode]
        pending_total = status[f"{prefix}_pending"]
        corpus_filter = "all" if args.scan_mode == "v16_rescan" else "pmc_oa"
    else:
        pending_total = status["pmc_oa_pending"] + status["europe_pmc_ft_pending"] + status["nihms_pending"]
        if status["pmc_oa_pending"] > 0:
            corpus_filter = "pmc_oa"
        elif status["europe_pmc_ft_pending"] > 0:
            corpus_filter = "europe_pmc_ft"
        else:
            corpus_filter = "nih_author_manuscript"
    if pending_total > 0:
        active = replace_degraded_vms(
            args.project, active, args.workers, state, dry_run=args.dry_run
        )
    vcpus_per_vm = vcpus_for_machine(args.machine_type)
    cpu_limit, cpu_usage = global_cpu_quota(args.project)

    region_counts: Counter[str] = Counter()
    zone_counts: Counter[str] = Counter()
    for vm in active:
        z = vm["zone"].rsplit("/", 1)[-1]
        zone_counts[z] += 1
        region_counts[z.rsplit("-", 1)[0]] += 1

    free_vcpus = max(0, cpu_limit - cpu_usage)
    quota_max_vms = len(active) + (free_vcpus // vcpus_per_vm)
    cap_vms = min(args.target_vms, quota_max_vms) if args.auto_scale_to_quota or args.scan_mode == "images_only" else args.target_vms

    print(
        json.dumps(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "scan_mode": args.scan_mode,
                "requeued_stale": requeued,
                "cpu_quota_limit": cpu_limit,
                "cpu_quota_usage": cpu_usage,
                "cap_vms": cap_vms,
                "active_vms": [vm["name"] for vm in active],
                "cloud_run_spent_usd": round(state.get("cloud_run_spent_usd", 0.0), 2),
                "pending_limit": pending_limit,
                **status,
            }
        ),
        flush=True,
    )

    if pending_total <= 0:
        print(f"Queue empty for mode={args.scan_mode}; no Spot VMs needed.", flush=True)
        return

    # 1. Keep GCE Spot VMs at target capacity (auto-scales the instant CPUS_ALL_REGIONS increases)
    desired = min(cap_vms, max(1, (pending_total + PAPERS_PER_VM - 1) // PAPERS_PER_VM))
    need = desired - len(active)
    if need > 0:
        image = resolve_scanner_image(args.project)
        stamp = datetime.now(timezone.utc).strftime("%m%d%H%M")
        launched = 0
        for idx in range(need):
            eligible_zones = [
                z for z in ZONES if region_counts[z.rsplit("-", 1)[0]] < MAX_VMS_PER_REGION
            ]
            if not eligible_zones:
                break
            eligible_zones.sort(key=lambda z: (region_counts[z.rsplit("-", 1)[0]], zone_counts[z]))
            vm_name = f"{VM_PREFIX}{stamp}-{idx + 1}"
            if args.dry_run:
                zone = eligible_zones[0]
                zone_counts[zone] += 1
                region_counts[zone.rsplit("-", 1)[0]] += 1
                print(f"[dry-run] would launch {vm_name} in {zone}", flush=True)
                launched += 1
                continue
            ok = False
            for zone in eligible_zones:
                if launch_vm(
                    project=args.project,
                    image=image,
                    vm_name=vm_name,
                    zone=zone,
                    machine_type=args.machine_type,
                    workers=args.workers,
                    scan_mode=args.scan_mode,
                    corpus_filter=corpus_filter,
                    max_hours=args.max_hours,
                    max_papers=args.max_papers,
                ):
                    zone_counts[zone] += 1
                    region_counts[zone.rsplit("-", 1)[0]] += 1
                    launched += 1
                    ok = True
                    time.sleep(2)
                    break
            if not ok:
                break
        print(f"Spot cycle: launched {launched}/{need} VMs.", flush=True)

    # 2. Budget-capped Cloud Run burst ONLY while GCE quota is still capped at <= 32 vCPUs
    if args.cloud_run_tasks > 0 and cpu_limit <= 32 and args.scan_mode != "images_only":
        exec_cost = round(args.cloud_run_tasks * USD_PER_CR_TASK_HOUR, 2)
        spent = float(state.get("cloud_run_spent_usd", 0.0))
        running_cr = list_running_cloud_run_executions(args.project)
        if running_cr:
            print(f"Cloud Run burst active: {running_cr} (est spent=${spent:.2f}/${args.cloud_run_max_usd:.0f})", flush=True)
        elif spent + exec_cost <= args.cloud_run_max_usd:
            if args.dry_run:
                print(f"[dry-run] would launch Cloud Run burst ({args.cloud_run_tasks} tasks, ~${exec_cost})", flush=True)
            else:
                ts = launch_cloud_run_burst(args.project, args.cloud_run_tasks, corpus_filter)
                if ts:
                    state["cloud_run_spent_usd"] = round(spent + exec_cost, 2)
                    state.setdefault("cloud_run_executions", []).append(
                        {"ts": ts, "tasks": args.cloud_run_tasks, "est_usd": exec_cost, "filter": corpus_filter}
                    )
                    save_state(state)
        else:
            print(
                f"Cloud Run budget cap reached (${spent:.2f}/${args.cloud_run_max_usd:.0f}); Spot VM continues alone.",
                flush=True,
            )


if __name__ == "__main__":
    main()
