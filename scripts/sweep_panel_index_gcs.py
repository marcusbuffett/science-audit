#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import psycopg
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from batch_scanner.detectors import visual_sift_forensics as visual
from batch_scanner.fetch import Package
from batch_scanner.image_embeddings import sift_features
from batch_scanner.panel_index import BLOT_DCT_DIM, EMBED_DIM, read_parquet_shards

GCS_PANEL_SHARDS = "gs://mbuffett-science-audit-corpus/panel_index/shards"


def _load_env() -> None:
    env_file = ROOT / ".env.local"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _author_tokens(authors_json: str | None) -> set[str]:
    if not authors_json:
        return set()
    try:
        items = json.loads(authors_json)
    except ValueError:
        return set()
    out: set[str] = set()
    for a in items if isinstance(items, list) else []:
        s = a.get("name", "") if isinstance(a, dict) else str(a)
        toks = re.findall(r"[a-z]{3,}", s.lower())
        if toks:
            out.add(toks[-1])
    return out


def _shared_paper_or_author(a: dict, b: dict) -> bool:
    if a["paper_id"] == b["paper_id"]:
        return True
    if a["doi"] and b["doi"] and a["doi"] == b["doi"]:
        return True
    if a["title_norm"] and b["title_norm"] and a["title_norm"] == b["title_norm"]:
        return True
    aa, bb = _author_tokens(a.get("authors_json")), _author_tokens(b.get("authors_json"))
    return bool(aa and bb and (aa & bb))


def find_candidates(
    shards_dir: Path,
    *,
    min_cosine: float = 0.92,
    min_blot_cosine: float = 0.95,
    max_phash_dist: int = 4,
    top_k: int = 8,
    max_pairs: int = 200,
) -> list[dict]:
    table = read_parquet_shards(shards_dir)
    n = table.num_rows
    if n < 2:
        return []

    meta_cols = [
        "panel_id",
        "paper_id",
        "doi",
        "year",
        "journal",
        "title_norm",
        "authors_json",
        "figure",
        "x",
        "y",
        "w",
        "h",
        "modality",
        "channel",
        "sha256",
        "phash64",
        "dhash64",
        "entropy",
    ]
    rows = table.select(meta_cols).to_pylist()
    best_by_paper_pair: dict[tuple[str, str], dict] = {}

    def _record(i: int, j: int, score: float, via: str) -> None:
        ra, rb = rows[i], rows[j]
        if _shared_paper_or_author(ra, rb):
            return
        if ra["paper_id"] > rb["paper_id"]:
            ra, rb = rb, ra
        key = (ra["paper_id"], rb["paper_id"])
        prev = best_by_paper_pair.get(key)
        if prev is None or score > prev["score"]:
            best_by_paper_pair[key] = {
                "paper_a": ra["paper_id"],
                "paper_b": rb["paper_id"],
                "doi_a": ra["doi"],
                "doi_b": rb["doi"],
                "journal_a": ra["journal"],
                "journal_b": rb["journal"],
                "year_a": ra["year"],
                "year_b": rb["year"],
                "figure_a": ra["figure"],
                "figure_b": rb["figure"],
                "box_a": [ra["x"], ra["y"], ra["w"], ra["h"]],
                "box_b": [rb["x"], rb["y"], rb["w"], rb["h"]],
                "modality": ra["modality"],
                "channel_a": ra["channel"],
                "channel_b": rb["channel"],
                "score": round(float(score), 5),
                "via": via,
            }

    # 1. Exact SHA-256 and 16-bit pHash band buckets (ignore ubiquitous logos/banners across >= 4 papers)
    by_sha: dict[str, list[int]] = defaultdict(list)
    by_phash: dict[int, set[str]] = defaultdict(set)
    for idx, r in enumerate(rows):
        if float(r["entropy"] or 0.0) < 3.5:
            continue
        by_sha[r["sha256"]].append(idx)
        by_phash[int(r["phash64"])].add(r["paper_id"])

    banned_sha = {
        sha for sha, idxs in by_sha.items() if len({rows[i]["paper_id"] for i in idxs}) >= 4
    }
    banned_phash = {ph for ph, pids in by_phash.items() if len(pids) >= 4}
    valid_mask = [
        float(r["entropy"] or 0.0) >= 3.5
        and r["sha256"] not in banned_sha
        and int(r["phash64"]) not in banned_phash
        for r in rows
    ]

    by_band: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        if not valid_mask[idx]:
            continue
        ph = int(r["phash64"])
        for b in range(4):
            by_band[(b, (ph >> (b * 16)) & 0xFFFF)].append(idx)

    for sha, idxs in by_sha.items():
        if sha in banned_sha:
            continue
        if 1 < len(idxs) <= 12:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    _record(idxs[a_i], idxs[b_i], 1.0, "exact_sha256")

    seen_hash_pair: set[tuple[int, int]] = set()
    for idxs in by_band.values():
        if len(idxs) < 2 or len(idxs) > 40:
            continue
        for a_i in range(len(idxs)):
            i = idxs[a_i]
            pi, di = int(rows[i]["phash64"]), int(rows[i]["dhash64"])
            for b_i in range(a_i + 1, len(idxs)):
                j = idxs[b_i]
                pair = (i, j) if i < j else (j, i)
                if pair in seen_hash_pair:
                    continue
                seen_hash_pair.add(pair)
                pdist = (pi ^ int(rows[j]["phash64"])).bit_count()
                ddist = (di ^ int(rows[j]["dhash64"])).bit_count()
                if pdist <= max_phash_dist and ddist <= max_phash_dist + 4:
                    _record(i, j, 0.99 - 0.01 * pdist, f"phash_d{pdist}")

    # 2. USearch HNSW cosine search on 512-D SQ8 embeddings (and 216-D blot DCT)
    try:
        from usearch.index import Index

        vecs = np.asarray(table.column("vec_i8").to_pylist(), dtype=np.int8)
        if vecs.ndim == 2 and vecs.shape[1] == EMBED_DIM and n >= 2:
            index = Index(ndim=EMBED_DIM, metric="cos", dtype="i8")
            keys = np.arange(n, dtype=np.uint64)
            index.add(keys, vecs)
            res = index.search(vecs, min(top_k, n))
            for i in range(n):
                nbrs = res.keys[i] if n > 1 else [res.keys[0]]
                dists = res.distances[i] if n > 1 else [res.distances[0]]
                for k_raw, dist in zip(nbrs, dists):
                    j = int(k_raw)
                    if j <= i or not valid_mask[i] or not valid_mask[j]:
                        continue
                    sim = 1.0 - float(dist)
                    if sim >= min_cosine:
                        _record(i, j, sim, "embed_cos")

        blot_col = table.column("blot_dct_i8").to_pylist()
        blot_idxs = [i for i, v in enumerate(blot_col) if v is not None and len(v) == BLOT_DCT_DIM]
        if len(blot_idxs) >= 2:
            bvecs = np.asarray([blot_col[i] for i in blot_idxs], dtype=np.int8)
            bindex = Index(ndim=BLOT_DCT_DIM, metric="cos", dtype="i8")
            bkeys = np.asarray(blot_idxs, dtype=np.uint64)
            bindex.add(bkeys, bvecs)
            bres = bindex.search(bvecs, min(top_k, len(blot_idxs)))
            for row_pos, i in enumerate(blot_idxs):
                if not valid_mask[i]:
                    continue
                for k_raw, dist in zip(bres.keys[row_pos], bres.distances[row_pos]):
                    j = int(k_raw)
                    if j <= i or not valid_mask[j]:
                        continue
                    sim = 1.0 - float(dist)
                    if sim >= min_blot_cosine:
                        _record(i, j, sim, "blot_dct_cos")
    except ImportError:
        pass

    ranked = sorted(best_by_paper_pair.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:max_pairs]


def _load_crop(paper_dir: Path, figure_name: str, box: list[int]) -> np.ndarray | None:
    target = None
    for f in paper_dir.iterdir():
        if f.name == figure_name or f.name.endswith(figure_name):
            target = f
            break
    if target is None:
        return None
    img = cv.imread(str(target))
    if img is None:
        return None
    x, y, w, h = (int(v) for v in box)
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x0 + max(w, 1)), min(H, y0 + max(h, 1))
    if x1 - x0 < 48 or y1 - y0 < 48:
        return img
    return img[y0:y1, x0:x1]


def verify_candidates_sift(candidates: list[dict], *, min_inliers: int = 20, min_zncc: float = 0.80) -> list[dict]:
    verified: list[dict] = []
    if not candidates:
        return verified
    with tempfile.TemporaryDirectory() as td:
        cache_root = Path(td)

        def _fetch_figs(pmcid: str, doi: str) -> Path | None:
            pdir = cache_root / pmcid
            if pdir.exists():
                return pdir
            pdir.mkdir(parents=True, exist_ok=True)
            try:
                Package(pdir).fetch(
                    {"pmcid": pmcid, "doi": doi or "", "corpus_source": "pmc_oa"},
                    figures_and_xml_only=True,
                    fetch_publisher_books=False,
                )
                return pdir
            except Exception:
                return None

        for cand in candidates:
            da = _fetch_figs(cand["paper_a"], cand["doi_a"])
            db = _fetch_figs(cand["paper_b"], cand["doi_b"])
            if not da or not db:
                continue
            ca = _load_crop(da, cand["figure_a"], cand["box_a"])
            cb = _load_crop(db, cand["figure_b"], cand["box_b"])
            if ca is None or cb is None:
                continue
            ga, gb = visual.sift.plane(ca), visual.sift.plane(cb)
            xya, da_s = sift_features(ga, limit=512, mask=visual.overlay_mask(ca))
            xyb, db_s = sift_features(gb, limit=512, mask=visual.overlay_mask(cb))
            fa = visual.sift.Features(cand["figure_a"], tuple(cand["box_a"]), xya, da_s.astype("f"))
            fb = visual.sift.Features(cand["figure_b"], tuple(cand["box_b"]), xyb, db_s.astype("f"))
            res = visual.compare(fa, fb, ca, cb)
            if not res:
                continue
            if (res.get("inliers") or 0) >= min_inliers and (res.get("zncc") or 0) >= min_zncc:
                verified.append({**cand, "sift_inliers": res["inliers"], "sift_zncc": round(float(res["zncc"]), 4)})
    return verified


def enqueue_hits(verified: list[dict], sweep_tag: str) -> int:
    if not verified:
        return 0
    inserted = 0
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        pids = list({h["paper_a"] for h in verified})
        cur.execute("SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s)", (pids,))
        in_f = {r[0] for r in cur.fetchall()}
        cur.execute(
            "SELECT DISTINCT paper_id FROM scanner_hits WHERE paper_id = ANY(%s) AND scanner_name = 'batch_v17/cross_paper_image_reuse'",
            (pids,),
        )
        in_h = {r[0] for r in cur.fetchall()}
        for h in verified:
            pid = h["paper_a"]
            if pid in in_f or pid in in_h:
                continue
            summary = (
                f"Cross-paper image reuse ({h['via']}, SIFT {h['sift_inliers']} inliers, ZNCC={h['sift_zncc']}): "
                f"{h['paper_a']}:{h['figure_a']} <-> {h['paper_b']}:{h['figure_b']}"
            )
            ev = {**h, "rule": "cross_paper_image_reuse", "sweep": sweep_tag}
            score = min(0.995, 0.90 + min(float(h["sift_zncc"]), 1.0) * 0.09)
            cur.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, is_private)
                VALUES (%s, 'batch_v17/cross_paper_image_reuse', %s, 'new', %s, %s::jsonb, FALSE)
                """,
                (pid, score, summary, json.dumps(ev)),
            )
            in_h.add(pid)
            inserted += 1
        conn.commit()
    return inserted


def main() -> None:
    _load_env()
    ap = argparse.ArgumentParser(description="Sync GCS panel shards and detect cross-paper image reuse")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data_tmp" / "panel_index_sweep")
    ap.add_argument("--shards-dir", type=Path, default=None)
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--verify-sift", action="store_true")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    shards_dir = args.shards_dir or (args.work_dir / "shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_sync:
        gcloud = shutil.which("gcloud")
        if not gcloud:
            raise SystemExit("gcloud CLI not found in PATH")
        subprocess.run([gcloud, "storage", "rsync", "-r", GCS_PANEL_SHARDS, str(shards_dir)], check=True)

    cands = find_candidates(shards_dir, max_pairs=args.max_pairs)
    print(f"[panel-sweep] candidates={len(cands)}", flush=True)
    results = verify_candidates_sift(cands) if args.verify_sift else cands
    if args.verify_sift:
        print(f"[panel-sweep] sift_verified={len(results)}", flush=True)

    out_path = args.out or (args.work_dir / "cross_paper_image_hits.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    if args.enqueue and args.verify_sift:
        added = enqueue_hits(results, "v17_panel_index_gcs")
        print(f"[panel-sweep] enqueued={added}", flush=True)


if __name__ == "__main__":
    main()
