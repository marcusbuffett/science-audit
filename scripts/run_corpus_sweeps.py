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
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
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
    for fn in ("hits_deep.jsonl", "hits_short_deep.jsonl", "hits_ultradeep.jsonl", "hits_wide.jsonl"):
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


_SEDIVY_NORM_RX = re.compile(
    r"(?:norm(?:al[iz]+ed)?|raw[_\s-]?data|relative[_\s-]?data|fold[\s_-]*change|fpkm|rpkm|tpm|cpm|"
    r"uncertaint|uncertan|error|\berr\b|stdev|\bstd\b|\bsem\b|\bsd\b|\bse\b|ci95|lower|upper|percent|\bpct\b|%|\bnor\b|"
    r"scaled|rescaled|ratio|baseline|bg[\s_-]?sub|subtract|calibrat|corrected|\bavg\b|\bmean\b|median|total|sum\b|"
    r"se\s+amp|sd\s+amp|cohend|tvalue|zscore|z-score)",
    re.IGNORECASE,
)
_SEDIVY_PRESTIGE_RX = re.compile(
    r"^(?:Nature|Science|Cell|Lancet|NEJM|N Engl J Med|JAMA|BMJ|PNAS|Proc Natl Acad Sci|"
    r"Nat |Sci |Cell |Mol Cell|Dev Cell|Immunity|Neuron|Cancer Cell|Ann Intern Med|Circulation|"
    r"J Clin Invest|J Clin Oncol|Gastroenterology|Hepatology|Eur Heart J|Blood|Gut|eLife|PLoS Biol|EMBO)",
    re.IGNORECASE,
)


def _is_sqrt_n_ratio(k: float) -> bool:
    ak = abs(k)
    if ak <= 0:
        return True
    for n in range(2, 65):
        s = math.sqrt(n)
        if abs(ak - s) <= 1e-4 * s or abs(ak - 1.0 / s) <= 1e-4 / s:
            return True
    for p in range(1, 13):
        for q in range(1, 13):
            if p != q:
                r = math.sqrt(p / q)
                if abs(ak - r) <= 1e-4 * r:
                    return True
    return False


def _build_sedivy_groups_bin(prng_dir: Path) -> Path:
    t = pq.read_table(prng_dir / "columns_meta.parquet", columns=["book_id", "sheet", "header"])
    n = len(t)
    book_ids = t["book_id"].to_pylist()
    sheets = t["sheet"].to_pylist()
    headers = t["header"].to_pylist()
    book_map: dict[str, int] = {}
    sh_cache: dict[str, int] = {}
    hh_cache: dict[str, int] = {}
    out_grp = prng_dir / "groups.bin"
    with out_grp.open("wb") as f:
        f.write(b"SEDI_GRP" + struct.pack("<II", n, 1))
        chunk = bytearray()
        for b, s, h in zip(book_ids, sheets, headers):
            bg = book_map.get(b)
            if bg is None:
                bg = len(book_map)
                book_map[b] = bg
            s = s or ""
            sh = sh_cache.get(s)
            if sh is None:
                sh = struct.unpack("<Q", hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest())[0]
                sh_cache[s] = sh
            h = h or ""
            hh = hh_cache.get(h)
            if hh is None:
                hh = struct.unpack("<Q", hashlib.blake2b(h.encode("utf-8"), digest_size=8).digest())[0]
                hh_cache[h] = hh
            chunk += struct.pack("<IQQ", bg, sh, hh)
            if len(chunk) >= 4_000_000:
                f.write(chunk)
                chunk.clear()
        if chunk:
            f.write(chunk)
    return out_grp


def _enqueue_sedivy_hits(prng_dir: Path, sweep_tag: str, max_papers: int = 40) -> int:
    hits_path = prng_dir / "hits_sedivy.jsonl"
    if not hits_path.is_file():
        return 0
    rc = []
    with hits_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            h = json.loads(line)
            if (
                h.get("kind") == "noisy_rescaled_copy"
                and float(h["max_inlier_rel_err"]) <= 1e-10
                and int(h["edited"]) >= 1
                and int(h["matched"]) >= 7
                and int(h["distinct_matched_vals"]) >= 7
                and float(h["median_edit_rel_err"]) >= 0.03
                and 0.05 <= (int(h["edited"]) / max(int(h["n"]), 1)) <= 0.45
                and not _is_sqrt_n_ratio(float(h["ratio_k"]))
            ):
                rc.append(h)
    if not rc:
        return 0
    col_ids = sorted({int(h["col_a"]) for h in rc} | {int(h["col_b"]) for h in rc})
    meta = pq.read_table(prng_dir / "columns_meta.parquet")
    sub = meta.take(pa.array(col_ids, type=pa.int64())).to_pylist()
    by_idx = {int(r["rust_col_idx"]): r for r in sub}

    by_paper: dict[str, list[tuple[dict, dict, dict]]] = defaultdict(list)
    for h in rc:
        ma, mb = by_idx[int(h["col_a"])], by_idx[int(h["col_b"])]
        sa, sb = (ma["sheet"] or ""), (mb["sheet"] or "")
        ha, hb = (ma["header"] or ""), (mb["header"] or "")
        if _SEDIVY_NORM_RX.search(sa) or _SEDIVY_NORM_RX.search(sb) or _SEDIVY_NORM_RX.search(ha) or _SEDIVY_NORM_RX.search(hb):
            continue
        k = abs(float(h["ratio_k"]))
        if abs(k - round(k, 2)) < 1e-9 and h["same_sheet"]:
            continue
        if h["same_sheet"] and (not ha.strip() or not hb.strip() or ha.strip().lower() == hb.strip().lower()):
            continue
        if not _SEDIVY_PRESTIGE_RX.search(ma["journal"] or ""):
            continue
        by_paper[ma["paper_id"]].append((h, ma, mb))
    if not by_paper:
        return 0

    ranked = sorted(
        by_paper.items(),
        key=lambda kv: (
            any(not it[0]["same_sheet"] for it in kv[1]),
            min(len(kv[1]), 6),
            max(float(it[0]["bits_est"]) for it in kv[1]),
        ),
        reverse=True,
    )
    inserted = 0
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        pids = [p for p, _ in ranked]
        cur.execute("SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s)", (pids,))
        in_f = {r[0] for r in cur.fetchall()}
        cur.execute(
            "SELECT DISTINCT paper_id FROM scanner_hits WHERE paper_id = ANY(%s) AND scanner_name = 'batch_v16/noisy_rescaled_copy'",
            (pids,),
        )
        in_h = {r[0] for r in cur.fetchall()}
        for pid, items in ranked:
            if inserted >= max_papers:
                break
            if pid in in_f or pid in in_h:
                continue
            items.sort(key=lambda it: (not it[0]["same_sheet"], float(it[0]["bits_est"])), reverse=True)
            h, ma, mb = items[0]
            summary = (
                f"Partial rescaled column copy ({h['matched']}/{h['n']} rows match k={h['ratio_k']:.6g} "
                f"to {h['max_inlier_rel_err']:.1e}, {h['edited']} edited rows med_err={h['median_edit_rel_err']:.2f}, "
                f"{len(items)} pair(s)): {ma['asset']} [{ma['sheet']}:{ma['header']}] <-> [{mb['sheet']}:{mb['header']}]"
            )
            ev = {
                "rule": "noisy_rescaled_copy",
                "sweep": sweep_tag,
                "doi": ma["doi"],
                "journal": ma["journal"],
                "year": ma["year"],
                "book": ma["asset"],
                "n_pairs": len(items),
                "best_ratio_k": h["ratio_k"],
                "best_matched": h["matched"],
                "best_n": h["n"],
                "best_edited": h["edited"],
                "best_bits_est": round(float(h["bits_est"]), 1),
                "pairs": [
                    {
                        "asset": a["asset"],
                        "sheet_a": a["sheet"], "header_a": a["header"], "col_idx_a": a["col_idx"],
                        "start_row_a": a["start_row"], "end_row_a": a["end_row"],
                        "sheet_b": b["sheet"], "header_b": b["header"], "col_idx_b": b["col_idx"],
                        "start_row_b": b["start_row"], "end_row_b": b["end_row"],
                        "same_sheet": x["same_sheet"], "n": x["n"], "matched": x["matched"],
                        "edited": x["edited"], "ratio_k": x["ratio_k"],
                        "max_inlier_rel_err": x["max_inlier_rel_err"],
                        "median_edit_rel_err": x["median_edit_rel_err"],
                        "bits_est": round(float(x["bits_est"]), 1),
                        "edited_offsets": x["edited_offsets"][:25],
                    }
                    for x, a, b in items[:15]
                ],
            }
            score = min(0.995, 0.90 + min(float(h["bits_est"]), 2000.0) / 25000.0)
            cur.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                VALUES (%s, 'batch_v16/noisy_rescaled_copy', %s, 'new', %s, %s::jsonb, FALSE)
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


def _run_v17_external_sweeps(work_dir: Path) -> dict[str, str]:
    results: dict[str, str] = {}
    env = os.environ.copy()
    if not env.get("GITHUB_TOKEN") and not env.get("GH_TOKEN"):
        try:
            tok = subprocess.check_output(["gh", "auth", "token"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
            if tok:
                env["GITHUB_TOKEN"] = tok
        except (OSError, subprocess.SubprocessError):
            print("[corpus-sweeps] GitHub CLI token unavailable", flush=True)
    sweeps = []
    if _available_ram_gb() >= 48.0:
        bucket = os.getenv("GCS_CORPUS_BUCKET", "mbuffett-science-audit-corpus")
        for name, directory, prefix, modes, incremental in (
            ("panel_index_sscd_v2", "panel_index_sscd_v2", "shards_sscd_v2", "auto", True),
            ("panel_index_sscd", "panel_index_sscd", "shards_sscd", "auto", False),
            ("panel_index_legacy_hashes_blots", "panel_index_legacy", "shards", "hashes,blots", False),
        ):
            cmd = [
                PYTHON_BIN,
                str(ROOT / "scripts" / "sweep_panel_index_gcs.py"),
                "--work-dir",
                str(work_dir / directory),
                "--gcs-uri",
                f"gs://{bucket}/panel_index/{prefix}",
                "--modes",
                modes,
                "--verify-sift",
                "--max-pairs",
                "150",
                "--enqueue",
            ]
            if incremental:
                cmd.extend([
                    "--state-file",
                    str(work_dir / directory / "state.json"),
                    "--only-new-shards",
                ])
            sweeps.append((name, cmd, 2400))
    sweeps.extend(
        [
            (
            "code_leakage",
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "audit_linked_code_repos.py"),
                "--since-year",
                "2021",
                "--pmc-only",
                "--min-citations",
                "25",
                "--limit",
                "150",
                "--checked-file",
                str(work_dir / "v17_checked_code_leakage.txt"),
                "--enqueue",
            ],
            900,
        ),
        (
            "geo_sra",
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "audit_geo_sra_genomics.py"),
                "--min-citations",
                "25",
                "--limit",
                "150",
                "--checked-file",
                str(work_dir / "v17_checked_geo_sra.txt"),
                "--out",
                str(work_dir / "v17_geo_sra_latest.jsonl"),
                "--enqueue",
            ],
            900,
        ),
        (
            "ctgov_history",
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "audit_ctgov_history_and_km_hr.py"),
                "ctgov-history",
                "--limit",
                "150",
                "--checked-file",
                str(work_dir / "v17_checked_ctgov_history.txt"),
                "--out",
                str(work_dir / "v17_ctgov_latest.jsonl"),
                "--enqueue",
            ],
            900,
        ),
        (
            "pdb_crystallography_risk",
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "audit_raw_instrument_files.py"),
                "pdb",
                "--min-year",
                "1995",
                "--max-year",
                "2026",
                "--risk-filter",
                "high_risk",
                "--limit",
                "250",
                "--checked-file",
                str(work_dir / "v17_checked_pdb_risk.txt"),
                "--enqueue",
            ],
            600,
        ),
        (
            "pdb_crystallography_hist",
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "audit_raw_instrument_files.py"),
                "pdb",
                "--min-year",
                "1995",
                "--max-year",
                "2023",
                "--limit",
                "250",
                "--checked-file",
                str(work_dir / "v17_checked_pdb_hist.txt"),
                "--enqueue",
            ],
            600,
        ),
        (
            "social_science_replications",
            [
                PYTHON_BIN,
                str(ROOT / "scripts" / "audit_social_science_replications.py"),
                "--sources",
                "osf,zenodo,openalex",
                "--min-citations",
                "15",
                "--since-year",
                "2016",
                "--limit",
                "75",
                "--checked-file",
                str(work_dir / "v18_checked_social_science.txt"),
                "--out",
                str(work_dir / "v18_social_science_latest.jsonl"),
                "--enqueue",
            ],
            900,
        ),
    ]
    )
    for name, cmd, timeout_sec in sweeps:
        print(f"[corpus-sweeps] v17/{name} $ {' '.join(cmd)}", flush=True)
        try:
            subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=timeout_sec, check=True)
            results[name] = "ok"
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[corpus-sweeps] WARN v17/{name} failed: {exc}", flush=True)
            results[name] = f"err:{type(exc).__name__}"
    return results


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
    v17_status = _run_v17_external_sweeps(work_dir)
    if not args.force and delta < args.min_new_papers and not drained:
        print(
            f"[corpus-sweeps] v17 sweeps={v17_status}; waiting for +{args.min_new_papers:,} new papers for full DuckDB/Rust sweep",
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
    sweep_tag = f"auto_sweep_{cur_done // 1000}k_{datetime.now(UTC).strftime('%Y%m%d_%H%M')}"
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

    # 2. Export binary corpus & run Rust deep-offset PRNG + Sedivy sweeps (low worker count to protect RAM)
    prng_added = 0
    sedivy_added = 0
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
                "short-deep",
                "--depth",
                "200000",
                "--min-bits",
                "85",
                "--out",
                str(prng_dir / "hits_short_deep.jsonl"),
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

        groups_bin = _build_sedivy_groups_bin(prng_dir)
        _run(
            [
                str(RUST_BIN),
                "--threads",
                "10",
                "sedivy-sweep",
                "--corpus",
                str(cols_bin),
                "--groups",
                str(groups_bin),
                "--rel-tol",
                "1e-5",
                "--min-bits",
                "100",
                "--out",
                str(prng_dir / "hits_sedivy.jsonl"),
            ]
        )
        sedivy_added = _enqueue_sedivy_hits(prng_dir, sweep_tag)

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
            "last_sedivy_enqueued": sedivy_added,
            "last_cross_paper_enqueued": cp_added,
            "last_elapsed_sec": round(time.time() - t0, 1),
            "updated_at": datetime.now(UTC).isoformat(),
        }
    )
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print(f"[corpus-sweeps] COMPLETE: {json.dumps(state)}", flush=True)


if __name__ == "__main__":
    main()
