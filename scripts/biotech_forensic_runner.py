#!/usr/bin/env python3
"""Run the existing Science Audit forensic detector suite privately on public-biotech papers.

Reuses `batch_scanner.worker` (Package fetch + full Python/Rust forensic detectors across
source data workbooks v3-v15, XML stats/reagent v4/v5/v7/v14, visual SIFT/v12/v13, vector
plots & figure-vs-sourcedata v11, and Carlisle-Stouffer RCT checks) strictly scoped to
`is_private = TRUE, private_scope = 'public_biotech'`.

All produced `scanner_hits` inherit `is_private = TRUE, private_scope = 'public_biotech'`
and are excluded from all public audit.science views and public worker pools.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.audit_db import get_env


def ensure_env() -> None:
    if not os.environ.get("DATABASE_URL"):
        db_url = get_env("DATABASE_URL")
        if db_url:
            os.environ["DATABASE_URL"] = db_url
    # Ensure Rust scanner binary on PATH if built locally
    for candidate in (REPO_ROOT / "target" / "release", REPO_ROOT / "target" / "debug"):
        if (candidate / "science-audit-scanners").exists():
            os.environ["PATH"] = f"{candidate}:{os.environ.get('PATH', '')}"
            break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-papers", type=int, default=20, help="Max private biotech papers to scan")
    ap.add_argument("--claim-size", type=int, default=5)
    ap.add_argument("--mode", default="normal", choices=["normal", "v15_rescan", "v14_rescan", "v10_rescan"])
    ap.add_argument("--tickers", default="", help="Optional comma-separated ticker filter (prioritizes their pending papers)")
    ap.add_argument("--pmc-only", action="store_true", help="Scan only PMC* open-access papers with full XML/figures/workbooks")
    ap.add_argument("--skip-high-fp", action="store_true", default=True)
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "data_tmp" / "biotech_scan_work"))
    args = ap.parse_args()

    ensure_env()
    os.environ["BATCH_CORPUS_FILTER"] = "public_biotech"
    os.environ["BATCH_SCAN_MODE"] = args.mode
    os.environ["BATCH_SKIP_HIGH_FP"] = "1" if args.skip_high_fp else "0"
    os.environ["BATCH_WORK_DIR"] = args.work_dir
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)

    from batch_scanner import worker

    # If science-audit-scanners or GENCODE isn't present locally, gracefully bypass the Rust subprocess
    # while running all Python forensic engines (source data v3-v15, XML v4/v5/v7/v14, visual SIFT/v12/v13, PDF v11/v14).
    if not shutil.which("science-audit-scanners") or not os.environ.get("GENCODE"):
        worker.rust = lambda root, *, fast=False: []  # type: ignore[assignment]

    job_id = f"biotech-private-{int(time.time())}"
    ticker_filter = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    scanned = 0
    flagged = 0
    failed = 0
    total_hits = 0
    details = []

    while scanned < args.max_papers:
        want = min(args.claim_size, args.max_papers - scanned)
        with worker.connect() as db:
            if (ticker_filter or args.pmc_only) and args.mode == "normal":
                extra = []
                qparams: list = [job_id]
                join_sql = ""
                if ticker_filter:
                    join_sql = "JOIN issuer_paper_links l ON l.paper_id = g.pmcid"
                    extra.append("l.ticker = ANY(%s)")
                    qparams.append(ticker_filter)
                if args.pmc_only:
                    extra.append("g.pmcid LIKE 'PMC%%'")
                qparams.append(want)
                extra_sql = (" AND " + " AND ".join(extra)) if extra else ""
                with db.transaction():
                    batch = db.execute(
                        f"""
                        UPDATE grade_s_candidates
                        SET scan_status = 'claimed', batch_job_id = %s, claimed_at = now(), updated_at = now()
                        WHERE pmcid IN (
                            SELECT g.pmcid
                            FROM grade_s_candidates g
                            {join_sql}
                            WHERE g.is_private = TRUE
                              AND g.private_scope = 'public_biotech'
                              AND g.scan_status = 'pending'
                              {extra_sql}
                            ORDER BY g.priority_score DESC, g.citations DESC, g.pmcid
                            FOR UPDATE OF g SKIP LOCKED
                            LIMIT %s
                        )
                        RETURNING *
                        """,
                        qparams,
                    ).fetchall()
            else:
                batch = worker.claim(db, job_id, want, "public_biotech")

        if not batch:
            break

        for paper in batch:
            t0 = time.monotonic()
            error = provider = assets = None
            hits = []
            try:
                hits, provider, assets = worker.process(paper)
            except Exception as exc:
                failed += 1
                error = f"{type(exc).__name__}: {str(exc)[:180]}"
            with worker.connect() as db:
                state, ids = worker.finish(db, paper, hits, error, assets=assets)
            scanned += 1
            if ids:
                flagged += 1
                total_hits += len(ids)
            entry = {
                "pmcid": paper["pmcid"],
                "journal": paper.get("journal") or "",
                "year": paper.get("year"),
                "state": state,
                "new_hit_ids": ids,
                "rules": [worker.scanner_name(h) for h in hits[:10]],
                "assets": assets,
                "error": error,
                "seconds": round(time.monotonic() - t0, 2),
            }
            details.append(entry)
            print(json.dumps(entry), flush=True)

    print(
        json.dumps(
            {
                "ok": True,
                "job_id": job_id,
                "scanned": scanned,
                "flagged": flagged,
                "failed": failed,
                "new_private_hits": total_hits,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
