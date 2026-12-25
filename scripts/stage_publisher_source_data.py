"""Run the publisher source-data downloader with per-host pacing and optional concurrency."""
import argparse
import json
import os
import re
import signal
import sys
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
from datetime import datetime, timedelta, timezone
from pathlib import Path

from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "python"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
from batch_scanner import worker
from batch_scanner.fetch import FetchError, Package
from batch_scanner.pacing import HostPacer, RateLimited
from batch_scanner.staged import doi_prefix_sql, matches_doi_prefixes, parse_doi_prefixes, publish
from scripts.audit_db import connect, get_env

CORPORA = {key: worker.FILTERS[key] for key in (
    "springer_nature", "blast_radius_springer", "blast_radius_non_pmc", "non_pmc", "datacite_repo")}
CORPORA["springer_all"] = "corpus_source IN ('blast_radius_springer','springer_nature')"

RETRY_BASE = timedelta(hours=1)
RETRY_CAP = timedelta(hours=72)
TERMINAL_AFTER = {"gone": 5, "denied": 8}
GAVE_UP = "publisher staging gave up"


def _failure_kind(error):
    match = re.search(r"\bHTTP (\d{3})\b", error)
    return {"404": "gone", "410": "gone", "401": "denied", "403": "denied"}.get(
        match and match[1], "other")


def next_failure(previous, error, now):
    previous = previous or {}
    kind = _failure_kind(error)
    attempts = int(previous.get("attempts") or 0) + 1
    streak = int(previous.get("streak") or 0) + 1 if previous.get("kind") == kind else 1
    delay = min(RETRY_CAP, RETRY_BASE * 4 ** min(attempts - 1, 8))
    record = dict(kind=kind, error=error[:200], attempts=attempts, streak=streak,
                  failed_at=now.isoformat(), retry_at=(now + delay).isoformat())
    return record, streak >= TERMINAL_AFTER.get(kind, float("inf"))


def stage(paper, pacer, local_dir, bucket_name):
    pmcid = paper["pmcid"]
    if not worker.valid_identifier(pmcid):
        raise FetchError("invalid identifier")
    with tempfile.TemporaryDirectory(dir=local_dir) as directory:
        root = Path(directory)
        package = Package(root)
        with package.session:
            package.publisher_direct(paper, pacer=pacer)
        return publish(root, pmcid, package.staged_urls, local_dir, bucket_name)


def _install_signal_handlers(stop_event):
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous = {}

    def handle(signum, _frame):
        if stop_event.is_set():
            prev = previous.get(signum)
            if callable(prev):
                prev(signum, _frame)
            elif signum == signal.SIGINT:
                raise KeyboardInterrupt
            else:
                raise SystemExit(128 + signum)
        stop_event.set()
        print(json.dumps({"signal": signal.Signals(signum).name, "status": "draining"}), flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.getsignal(sig)
        signal.signal(sig, handle)
    return previous


def _restore_signal_handlers(previous):
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def _fetch_candidates(db, corpus, doi_clause, doi_params, excluded, count):
    where = (
        f"{corpus} AND scan_status='pending' AND NOT (impact_signals ? 'staged_at') "
        "AND NOT (pmcid = ANY(%s::text[])) "
        "AND COALESCE((impact_signals->'stage_failure'->>'retry_at')::timestamptz <= now(), TRUE)"
    )
    params = [list(excluded)]
    if doi_clause:
        where += f" AND {doi_clause}"
        params.extend(doi_params)
    order = (
        f"ORDER BY {worker.FILTERS['blast_radius_springer']} DESC, "
        "(predicted_grade='S') DESC NULLS LAST, "
        "(COALESCE(year, 0) >= 2018) DESC, "
        "priority_score DESC,citations DESC,pmcid"
    )
    if count == 1:
        row = db.execute(
            f"SELECT pmcid,doi,source_urls,impact_signals->'stage_failure' AS stage_failure FROM grade_s_candidates WHERE {where} {order} LIMIT 1",
            tuple(params),
        ).fetchone()
        return [row] if row else []
    params.append(count)
    return db.execute(
        f"SELECT pmcid,doi,source_urls,impact_signals->'stage_failure' AS stage_failure FROM grade_s_candidates WHERE {where} {order} LIMIT %s",
        tuple(params),
    ).fetchall()


def _record_staged(db, pmcid, signals):
    count = signals["staged_files"]
    result = db.execute("""UPDATE grade_s_candidates SET impact_signals=(impact_signals - 'stage_failure') || %s,
        scan_status=CASE WHEN %s THEN 'scanned_clean' ELSE scan_status END,
        scanned_at=CASE WHEN %s THEN now() ELSE scanned_at END, updated_at=now()
        WHERE pmcid=%s AND scan_status='pending' AND NOT (impact_signals ? 'staged_at')""",
        (Jsonb(signals), count == 0, count == 0, pmcid))
    if result.rowcount != 1:
        raise RuntimeError("candidate claimed concurrently")
    return count


def _record_failure(db, paper, error):
    record, terminal = next_failure(paper.get("stage_failure"), error, datetime.now(timezone.utc))
    message = f"{GAVE_UP} after {record['attempts']} attempts: {record['error']}"
    db.execute("""UPDATE grade_s_candidates SET impact_signals=impact_signals || %s,
        scan_status=CASE WHEN %s THEN 'failed' ELSE scan_status END,
        error_message=CASE WHEN %s THEN %s ELSE error_message END, updated_at=now()
        WHERE pmcid=%s AND scan_status='pending' AND NOT (impact_signals ? 'staged_at')""",
        (Jsonb({"stage_failure": record}), terminal, terminal, message, paper["pmcid"]))
    print(paper["pmcid"], "failed" if terminal else "pending", error, flush=True)


def run(db, args, pacer, *, stop_event=None):
    corpus = CORPORA[args.corpus]
    concurrency = max(1, int(getattr(args, "concurrency", 1) or 1))
    continuous = bool(getattr(args, "continuous", False))
    cooldown_sec = max(1.0, float(getattr(args, "cooldown_sec", 300.0) or 300.0))
    idle_sleep = max(1.0, float(getattr(args, "idle_sleep", 300.0) or 300.0))
    lock_id = int(getattr(args, "lock_id", 99002) or 99002)
    doi_prefixes = parse_doi_prefixes(getattr(args, "doi_prefix", None))
    doi_clause, doi_params = doi_prefix_sql(doi_prefixes)
    if not db.execute("SELECT pg_try_advisory_lock(%s) AS locked", (lock_id,)).fetchone()["locked"]:
        raise SystemExit("publisher downloader already running")
    if args.reset_429:
        reset_where = f"{corpus} AND scan_status='failed' AND error_message LIKE %s"
        reset_params = ["%HTTP 429%"]
        if doi_clause:
            reset_where += f" AND {doi_clause}"
            reset_params.extend(doi_params)
        result = db.execute(f"""UPDATE grade_s_candidates SET scan_status='pending',
            error_message=NULL,claimed_at=NULL,batch_job_id=NULL,updated_at=now()
            WHERE {reset_where}""",
            tuple(reset_params))
        print("requeued", result.rowcount, flush=True)
    if getattr(args, "retry_failures", False):
        retry_where = (
            f"{corpus} AND impact_signals ? 'stage_failure' AND "
            "(scan_status='pending' OR (scan_status='failed' AND error_message LIKE %s))"
        )
        retry_params = [f"{GAVE_UP}%"]
        if doi_clause:
            retry_where += f" AND {doi_clause}"
            retry_params.extend(doi_params)
        result = db.execute(f"""UPDATE grade_s_candidates SET scan_status='pending',
            error_message=NULL,impact_signals=impact_signals - 'stage_failure',updated_at=now()
            WHERE {retry_where}""", tuple(retry_params))
        print("retrying failures", result.rowcount, flush=True)
    if stop_event is None:
        stop_event = threading.Event()
    previous_handlers = _install_signal_handlers(stop_event)
    deferred = []
    staged = files = empty = 0
    consecutive_rl = 0
    try:
        while not stop_event.is_set():
            pass_start_staged = staged
            rate_limited = False
            exhausted = False
            if concurrency == 1:
                while not stop_event.is_set() and (args.limit is None or staged + len(deferred) < args.limit):
                    rows = _fetch_candidates(db, corpus, doi_clause, doi_params, deferred, 1)
                    if not rows:
                        exhausted = True
                        break
                    paper = rows[0]
                    if doi_prefixes and not matches_doi_prefixes(paper, doi_prefixes):
                        deferred.append(paper["pmcid"])
                        continue
                    try:
                        signals = stage(paper, pacer, args.local_dir, args.gcs_bucket)
                    except RateLimited as exc:
                        print(paper["pmcid"], "pending", str(exc), flush=True)
                        deferred.append(paper["pmcid"])
                        rate_limited = True
                        break
                    except FetchError as exc:
                        deferred.append(paper["pmcid"])
                        _record_failure(db, paper, str(exc))
                        continue
                    count = _record_staged(db, paper["pmcid"], signals)
                    staged += 1
                    files += count
                    empty += count == 0
                    if staged % 10 == 0:
                        report(pacer, staged, files, empty, deferred)
            else:
                in_flight = {}
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    try:
                        while True:
                            if not stop_event.is_set() and not rate_limited and not exhausted:
                                slots = concurrency - len(in_flight)
                                if args.limit is not None:
                                    remaining = args.limit - (staged + len(deferred) + len(in_flight))
                                    slots = min(slots, remaining)
                                if slots > 0:
                                    excluded = deferred + [p["pmcid"] for p in in_flight.values()]
                                    rows = _fetch_candidates(db, corpus, doi_clause, doi_params, excluded, slots)
                                    if len(rows) < slots:
                                        exhausted = True
                                    for paper in rows:
                                        if doi_prefixes and not matches_doi_prefixes(paper, doi_prefixes):
                                            deferred.append(paper["pmcid"])
                                            continue
                                        fut = pool.submit(stage, paper, pacer, args.local_dir, args.gcs_bucket)
                                        in_flight[fut] = paper
                            if not in_flight:
                                break
                            done, _ = wait_futures(in_flight, timeout=0.5, return_when=FIRST_COMPLETED)
                            for fut in done:
                                paper = in_flight.pop(fut)
                                try:
                                    signals = fut.result()
                                except RateLimited as exc:
                                    print(paper["pmcid"], "pending", str(exc), flush=True)
                                    deferred.append(paper["pmcid"])
                                    rate_limited = True
                                    continue
                                except FetchError as exc:
                                    deferred.append(paper["pmcid"])
                                    _record_failure(db, paper, str(exc))
                                    continue
                                count = _record_staged(db, paper["pmcid"], signals)
                                staged += 1
                                files += count
                                empty += count == 0
                                if staged % 10 == 0:
                                    report(pacer, staged, files, empty, deferred)
                    except BaseException:
                        for fut in in_flight:
                            fut.cancel()
                        raise
            report(pacer, staged, files, empty, deferred)
            if not continuous:
                break
            if args.limit is not None and staged + len(deferred) >= args.limit:
                break
            if stop_event.is_set():
                break
            if rate_limited:
                consecutive_rl = 1 if staged > pass_start_staged else consecutive_rl + 1
                sleep_sec = min(1800.0, cooldown_sec * (2 ** min(consecutive_rl - 1, 3)))
                print(json.dumps({
                    "status": "rate_limited_cooldown",
                    "sleep_sec": round(sleep_sec, 1),
                    "consecutive_rl": consecutive_rl,
                    "staged": staged,
                    "files": files,
                    "deferred": len(deferred),
                }), flush=True)
                stop_event.wait(sleep_sec)
                # Retry deferred items after cooldown; keep memory bounded on long runs.
                if len(deferred) > 200:
                    deferred = deferred[-200:]
            else:
                consecutive_rl = 0
                print(json.dumps({
                    "status": "idle",
                    "sleep_sec": round(idle_sleep, 1),
                    "staged": staged,
                    "files": files,
                    "deferred": len(deferred),
                }), flush=True)
                deferred.clear()
                stop_event.wait(idle_sleep)
    finally:
        _restore_signal_handlers(previous_handlers)


def report(pacer, staged, files, empty, deferred):
    throttles, intervals = pacer.snapshot()
    print(json.dumps(dict(staged=staged, files=files, zero_files=empty, pending=len(deferred),
        http_429=throttles, intervals=intervals)), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=CORPORA, default="springer_all")
    parser.add_argument("--doi-prefix", action="append", default=[],
                        help="Filter candidates by DOI prefix (repeatable or comma-separated, e.g. 10.1038/)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of concurrent papers to stage while keeping strict per-host pacing")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-interval", type=float, default=2.5)
    parser.add_argument("--max-interval", type=float, default=30)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--gcs-bucket", default=get_env("GCS_CORPUS_BUCKET"))
    parser.add_argument("--no-gcs", action="store_true")
    parser.add_argument("--reset-429", action="store_true")
    parser.add_argument("--retry-failures", action="store_true",
                        help="Forget stored download failures, including given-up papers, and retry them now "
                             "(use once after a parser fix)")
    parser.add_argument("--continuous", action="store_true",
                        help="Keep running across rate-limit cooldowns and idle periods (for systemd service)")
    parser.add_argument("--cooldown-sec", type=float, default=300.0,
                        help="Base cooldown in seconds after a host exhausts 429 retries in --continuous mode")
    parser.add_argument("--idle-sleep", type=float, default=300.0,
                        help="Sleep duration in seconds when queue is empty in --continuous mode")
    parser.add_argument("--lock-id", type=int, default=99002,
                        help="PostgreSQL advisory lock ID (use distinct IDs for independent publisher services)")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    if args.no_gcs:
        args.gcs_bucket = None
    if not args.gcs_bucket and not args.local_dir:
        parser.error("provide --gcs-bucket (or GCS_CORPUS_BUCKET) or --local-dir")
    return args


def main():
    args = parse_args()
    if args.local_dir:
        args.local_dir.mkdir(parents=True, exist_ok=True)
    if get_env("GCP_PROJECT"):
        os.environ["GCP_PROJECT"] = get_env("GCP_PROJECT")
    with connect() as db:
        db.autocommit = True
        run(db, args, HostPacer(args.min_interval, args.max_interval))


if __name__ == "__main__":
    main()
