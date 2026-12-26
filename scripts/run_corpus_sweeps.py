#!/usr/bin/env python3
"""Automated incremental full-corpus sweep:
1. Checks Postgres v16_done progress vs local watermark (or --force).
2. Syncs numeric_index Parquet shards from GCS via `gcloud storage rsync`.
3. Rebuilds cross-paper numeric index (`compact-and-index` + `query-and-verify`)
   and enqueues deduplicated top cross-paper hits into `scanner_hits`.
4. Exports flat binary corpus (`export_prng_corpus.py`), runs Rust `prng-sweep`
   (`deep` + `ultra-deep` + `wide`), and enqueues all novel PRNG papers into
   `scanner_hits` (`batch_v16/prng_deep_stream`).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
GCS_SHARDS_URI = "gs://mbuffett-science-audit-corpus/numeric_index/shards"
LOCK_PATH = Path("/tmp/science-audit-corpus-sweeps.lock")
PYTHON_BIN = sys.executable
RUST_BIN = ROOT / "target" / "release" / "science-audit-scanners"


def _load_env() -> None:
    env_file = ROOT / ".env.local"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _available_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def _v16_progress() -> tuple[int, int]:
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*) FILTER (WHERE (impact_signals->>'v16_done')::boolean),
                   count(*) FILTER (WHERE COALESCE((impact_signals->>'v16_done')::boolean, false) = false)
            FROM grade_s_candidates
            WHERE scan_status = 'scanned_clean'
            """
        )
        done, rem = cur.fetchone()
        return int(done or 0), int(rem or 0)


def _run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print(f"[corpus-sweeps] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _enqueue_prng_hits(prng_dir: Path, sweep_tag: str) -> int:
    by_col: dict[int, dict] = {}
    for fn in ("hits_deep.jsonl", "hits_ultradeep.jsonl", "hits_wide.jsonl"):
        p = prng_dir / fn
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            h = json.loads(line)
            h["source_sweep"] = fn.replace("hits_", "").replace(".jsonl", "")
            cid = int(h["col_idx"])
            if cid not in by_col or float(h["bits_raw"]) > float(by_col[cid]["bits_raw"]):
                by_col[cid] = h
    if not by_col:
        return 0

    meta = pq.read_table(prng_dir / "columns_meta.parquet")
    sub = meta.take(pa.array(sorted(by_col.keys()), type=pa.int64())).to_pylist()
    by_idx = {int(r["rust_col_idx"]): r for r in sub}

    by_paper: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for h in by_col.values():
        m = by_idx[int(h["col_idx"])]
        by_paper[m["paper_id"]].append((h, m))

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        pmcids = list(by_paper.keys())
        cur.execute("SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s)", (pmcids,))
        already_findings = {r[0] for r in cur.fetchall()}
        cur.execute(
            "SELECT DISTINCT paper_id FROM scanner_hits WHERE paper_id = ANY(%s) AND scanner_name = 'batch_v16/prng_deep_stream'",
            (pmcids,),
        )
        already_hits = {r[0] for r in cur.fetchall()}

        inserted = 0
        for pid, items in sorted(by_paper.items()):
            if pid in already_findings or pid in already_hits:
                continue
            items.sort(key=lambda x: float(x[0]["bits_raw"]), reverse=True)
            best_h, best_m = items[0]
            sheets = sorted({(m["sheet"] or "") for _, m in items if m["sheet"]})
            hdrs = sorted({(m["header"] or "") for _, m in items if m["header"]})[:6]
            summary = (
                f"Rust deep-offset PRNG match ({best_h['generator']} seed={best_h['seed']} "
                f"offset={best_h['stream_offset']:,}, {len(items)} col(s), best {best_h['bits_raw']:.0f} bits, "
                f"r={best_h['r']:.6f}, transform={best_h['transform']}): "
                f"{best_m['asset']}:{best_m['sheet']} (headers={hdrs[:3]})"
            )
            cols_ev = [
                {
                    "asset": m["asset"],
                    "sheet": m["sheet"],
                    "col_idx": m["col_idx"],
                    "start_row": m["start_row"],
                    "end_row": m["end_row"],
                    "header": m["header"],
                    "generator": h["generator"],
                    "seed": h["seed"],
                    "stream_offset": h["stream_offset"],
                    "n": h["n"],
                    "matched": h["matched"],
                    "loc": h["loc"],
                    "scale": h["scale"],
                    "r": h["r"],
                    "max_resid": h["max_resid"],
                    "q": h["q"],
                    "bits_raw": round(float(h["bits_raw"]), 1),
                    "outlier_offsets": h["outlier_offsets"],
                    "transform": h["transform"],
                    "source_sweep": h["source_sweep"],
                }
                for h, m in items[:25]
            ]
            ev = {
                "rule": "prng_deep_stream",
                "sweep": sweep_tag,
                "doi": best_m["doi"],
                "journal": best_m["journal"],
                "year": best_m["year"],
                "book": best_m["asset"],
                "n_matched_cols": len(items),
                "best_generator": best_h["generator"],
                "best_seed": best_h["seed"],
                "best_stream_offset": best_h["stream_offset"],
                "best_bits_raw": round(float(best_h["bits_raw"]), 1),
                "sheets": sheets[:10],
                "columns": cols_ev,
            }
            score = min(0.9999, 0.95 + min(float(best_h["bits_raw"]), 5000.0) / 100000.0)
            cur.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                VALUES (%s, 'batch_v16/prng_deep_stream', %s, 'new', %s, %s::jsonb, FALSE)
                """,
                (pid, score, summary, json.dumps(ev)),
            )
            inserted += 1
        conn.commit()
    return inserted


def _enqueue_cross_paper_hits(verified_jsonl: Path, sweep_tag: str, max_per_rule: int = 120) -> int:
    if not verified_jsonl.is_file():
        return 0
    best_by_pair: dict[tuple[str, str, str], dict] = {}
    with verified_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            h = json.loads(line)
            sname = h.get("scanner_name") or ""
            if not sname.startswith("batch_v16/cross_paper_"):
                continue
            ev = h.get("evidence_json") or {}
            if ev.get("author_relation") == "shared_author":
                continue
            pid_a = h.get("paper_id") or ""
            pid_b = ev.get("paper_id_b") or ev.get("pmcid_b") or ""
            if not pid_a or not pid_b or pid_a == pid_b:
                continue
            pair = (sname, min(pid_a, pid_b), max(pid_a, pid_b))
            score = float(h.get("score") or 0.0)
            if pair not in best_by_pair or score > float(best_by_pair[pair].get("score") or 0.0):
                best_by_pair[pair] = h

    by_rule: dict[str, list[dict]] = defaultdict(list)
    for (sname, _, _), h in best_by_pair.items():
        by_rule[sname].append(h)

    candidates: list[dict] = []
    for sname, items in by_rule.items():
        items.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
        candidates.extend(items[:max_per_rule])
    if not candidates:
        return 0

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        pids = list({h["paper_id"] for h in candidates})
        cur.execute("SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s)", (pids,))
        already_findings = {r[0] for r in cur.fetchall()}
        cur.execute(
            "SELECT paper_id, scanner_name FROM scanner_hits WHERE paper_id = ANY(%s) AND scanner_name LIKE 'batch_v16/cross_paper_%%'",
            (pids,),
        )
        already_hits = {(r[0], r[1]) for r in cur.fetchall()}

        inserted = 0
        for h in candidates:
            pid = h["paper_id"]
            sname = h["scanner_name"]
            if pid in already_findings or (pid, sname) in already_hits:
                continue
            ev = dict(h.get("evidence_json") or {})
            ev["sweep"] = sweep_tag
            cur.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                VALUES (%s, %s, %s, 'new', %s, %s::jsonb, FALSE)
                """,
                (pid, sname, float(h.get("score") or 0.9), h.get("summary") or sname, json.dumps(ev)),
            )
            already_hits.add((pid, sname))
            inserted += 1
        conn.commit()
    return inserted


def main() -> None:
    _load_env()
    ap = argparse.ArgumentParser(description="Incremental full-corpus PRNG + cross-paper sweep")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data_tmp" / "cross_paper_450k")
    ap.add_argument("--min-new-papers", type=int, default=200_000)
    ap.add_argument("--min-free-ram-gb", type=float, default=14.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-cross-paper", action="store_true")
    args = ap.parse_args()

    lock_f = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[corpus-sweeps] another sweep is already running; exiting", flush=True)
        return

    work_dir: Path = args.work_dir
    state_path = work_dir / "sweep_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"last_v16_done": 450_000}
    last_done = int(state.get("last_v16_done") or 0)
    cur_done, cur_rem = _v16_progress()
    delta = cur_done - last_done
    drained = cur_rem <= 5_000 and delta >= 25_000

    print(
        f"[corpus-sweeps] v16_done={cur_done:,} remaining={cur_rem:,} last_swept={last_done:,} delta={delta:,}",
        flush=True,
    )
    if not args.force and delta < args.min_new_papers and not drained:
        print(
            f"[corpus-sweeps] waiting for +{args.min_new_papers:,} new papers (or Spot drain); skipping",
            flush=True,
        )
        return

    avail_ram = _available_ram_gb()
    if avail_ram < args.min_free_ram_gb:
        print(
            f"[corpus-sweeps] MemAvailable={avail_ram:.1f}GB < {args.min_free_ram_gb:.1f}GB; deferring to avoid OOM",
            flush=True,
        )
        return

    t0 = time.time()
    sweep_tag = f"auto_sweep_{cur_done // 1000}k_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}"
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    prng_dir = work_dir / "prng_corpus"

    gcloud = shutil.which("gcloud")
    if not gcloud:
        raise SystemExit("gcloud CLI not found in PATH")
    _run([gcloud, "storage", "rsync", "-r", GCS_SHARDS_URI, str(shards_dir)])

    # 1. Rebuild compacted index (needed for both cross-paper and PRNG corpus metadata)
    compact_ok = True
    try:
        _run(
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "cross_paper_numeric_index.py"),
                "compact-and-index",
                "--work-dir",
                str(work_dir),
                "--duckdb-memory",
                "24GB",
            ]
        )
    except subprocess.CalledProcessError as exc:
        compact_ok = False
        print(f"[corpus-sweeps] WARN compact-and-index failed ({exc}); continuing to PRNG sweep if cols.parquet exists", flush=True)

    # 2. Export binary corpus & run Rust deep-offset PRNG sweeps (low worker count to protect RAM)
    prng_added = 0
    if (work_dir / "index" / "cols.parquet").is_file() and (work_dir / "index" / "meta.parquet").is_file():
        _run(
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "export_prng_corpus.py"),
                "--work-dir",
                str(work_dir),
                "--workers",
                "3",
            ]
        )
        if not RUST_BIN.is_file():
            _run(["cargo", "build", "--release", "-p", "science-audit-scanners"])

        cols_bin = prng_dir / "columns.bin"
        _run(
            [
                str(RUST_BIN),
                "--threads",
                "10",
                "prng-sweep",
                "--corpus",
                str(cols_bin),
                "--mode",
                "deep",
                "--depth",
                "200000",
                "--min-bits",
                "85",
                "--out",
                str(prng_dir / "hits_deep.jsonl"),
            ]
        )
        _run(
            [
                str(RUST_BIN),
                "--threads",
                "10",
                "prng-sweep",
                "--corpus",
                str(cols_bin),
                "--mode",
                "ultra-deep",
                "--depth",
                "2000000",
                "--min-bits",
                "85",
                "--out",
                str(prng_dir / "hits_ultradeep.jsonl"),
            ]
        )
        _run(
            [
                str(RUST_BIN),
                "--threads",
                "10",
                "prng-sweep",
                "--corpus",
                str(cols_bin),
                "--mode",
                "wide",
                "--max-seed",
                "20000",
                "--depth",
                "1000",
                "--min-bits",
                "90",
                "--out",
                str(prng_dir / "hits_wide.jsonl"),
            ]
        )
        prng_added = _enqueue_prng_hits(prng_dir, sweep_tag)

    # 3. Cross-paper verify & enqueue
    cp_added = 0
    if compact_ok and not args.skip_cross_paper:
        verified_out = work_dir / "verified_hits.jsonl"
        _run(
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "cross_paper_numeric_index.py"),
                "query-and-verify",
                "--work-dir",
                str(work_dir),
                "--out",
                str(verified_out),
                "--workers",
                "6",
            ]
        )
        cp_added = _enqueue_cross_paper_hits(verified_out, sweep_tag)

    if not compact_ok and prng_added == 0:
        raise SystemExit(1)

    state.update(
        {
            "last_v16_done": cur_done,
            "last_remaining": cur_rem,
            "last_sweep_tag": sweep_tag,
            "last_prng_enqueued": prng_added,
            "last_cross_paper_enqueued": cp_added,
            "last_elapsed_sec": round(time.time() - t0, 1),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print(f"[corpus-sweeps] COMPLETE: {json.dumps(state)}", flush=True)


if __name__ == "__main__":
    main()
