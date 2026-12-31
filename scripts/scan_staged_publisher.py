"""Check staged publisher tables without contacting publishers."""
import argparse
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.lib import blood_runner
from scripts.lib.fetch import FetchError
from scripts.lib.staged import load_bundle
from scripts.audit_db import connect, get_env


def check(paper):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        load_bundle(paper, root)
        return blood_runner.scan_paper(root)


def _prune_local_bundle(paper, prune_root: Path | None):
    if prune_root is None:
        return
    signals = paper.get("impact_signals") or {}
    if not signals.get("staged_gcs_prefix"):
        return
    local_dir = signals.get("staged_local_dir")
    if not local_dir:
        return
    try:
        target = Path(local_dir).resolve()
        root = prune_root.resolve()
        if target.is_dir() and root in target.parents:
            shutil.rmtree(target, ignore_errors=True)
    except OSError:
        return


def run(db, pool, workers, watch, prune_local_root=None):
    job = str(uuid.uuid4())
    while True:
        batch = blood_runner.claim(db, job, workers, "staged_offline")
        if not batch:
            if not watch:
                return
            time.sleep(15)
            continue
        tasks = [(paper, pool.submit(check, paper)) for paper in batch]
        for paper, task in tasks:
            try:
                hits, error = task.result(), None
            except Exception as exc:
                detail = f" {exc}" if isinstance(exc, FetchError) else ""
                hits, error = [], f"staged check: {type(exc).__name__}{detail}"
            state, ids = blood_runner.finish(db, paper, hits, error)
            if error is None:
                _prune_local_bundle(paper, prune_local_root)
            print(paper["pmcid"], state, ids, error or "", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument(
        "--prune-local-root",
        type=Path,
        help="After a clean/flagged scan, remove local staged dirs under this root if also archived in GCS",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if blood_runner.fast_mode():
        parser.error("staged checking requires normal scan mode")
    if get_env("GCP_PROJECT"):
        os.environ["GCP_PROJECT"] = get_env("GCP_PROJECT")
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, connect() as db:
        db.autocommit = True
        run(db, pool, args.workers, args.watch, prune_local_root=args.prune_local_root)


if __name__ == "__main__":
    main()
