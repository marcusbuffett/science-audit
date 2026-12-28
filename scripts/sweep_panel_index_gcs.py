#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]

from batch_scanner.detectors import visual_sift_forensics as visual
from batch_scanner.fetch import FetchError, Package
from batch_scanner.image_embeddings import sift_features
from batch_scanner.panel_index import (
    BLOT_DCT_DIM,
    EMBED_DIM,
    normalize_channel_clahe,
    normalize_title,
)

PAPER = ["doi", "journal", "year", "title_norm", "authors_json"]
LOCATION = ["paper_id", "figure", "x", "y", "w", "h", "modality", "channel"]
HASHES = ["sha256", "phash64", "dhash64"]
LOCATION_DTYPE = [(key, "i4") for key in LOCATION]
MODES = {"hashes", "blots", "sscd"}
BATCH = 4096


@dataclass(slots=True)
class Paper:
    index: int
    paper_id: str
    doi: str
    journal: str
    year: int | None
    title_norm: str
    author_surnames: frozenset[str]


def _author_tokens(raw: str | None) -> frozenset[str]:
    try:
        authors = json.loads(raw or "[]")
    except ValueError:
        return frozenset()
    names = set()
    for entry in authors if isinstance(authors, list) else []:
        if isinstance(entry, dict):
            entry = entry.get("surname") or entry.get("family") or entry.get("name")
        if entry:
            name = str(entry).split(",")[0]
            tokens = re.findall(r"[^\W\d_]{2,}", name.casefold())
            if tokens:
                names.add(tokens[-1])
    return frozenset(names)


def _log(message):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[panel-sweep] {message} peak_rss_mb={peak:.1f}", flush=True)


class Sweep:
    def __init__(self, paths, version, max_pairs):
        self.paper_meta: dict[str, Paper] = {}
        self.papers: list[Paper] = []
        self.best = {}
        self.max_pairs = max_pairs
        self.shards = {}
        self.path_count = len(paths)
        self.capacity = 0
        self.errors = set()
        self.loaded = set()
        self.total = 0
        for path in paths:
            try:
                with pq.ParquetFile(path) as pf:
                    meta = pf.schema_arrow.metadata or {}
                    actual = meta.get(b"embedder_version", b"").decode()
                    if (
                        version
                        and actual != version
                        and not (version.endswith("_") and actual.startswith(version))
                    ):
                        continue
                    self.shards[path] = actual
                    self.capacity += pf.metadata.num_rows
            except (OSError, pa.ArrowException, ValueError) as exc:
                self.warn(path, exc)
        _log(f"shards={len(self.shards)} versions={dict(Counter(self.shards.values()))}")

    def warn(self, path, exc):
        self.errors.add(path)
        if len(self.errors) <= 10:
            _log(f"WARN skipped {path.name} {exc}")

    def paper_indices(self, table):
        ids = table["paper_id"].combine_chunks().dictionary_encode()
        codes = ids.indices.to_numpy()
        first = np.unique(codes, return_index=True)[1]
        indices = []
        for pid, row in zip(ids.dictionary.to_pylist(), first, strict=True):
            if pid not in self.paper_meta:
                doi, journal, year, title, authors = (table[k][int(row)].as_py() for k in PAPER)
                paper = Paper(len(self.papers), pid, doi, journal, year, title, _author_tokens(authors))
                self.paper_meta[pid] = paper
                self.papers.append(paper)
            indices.append(self.paper_meta[pid].index)
        return np.asarray(indices, dtype=np.int32)[codes]

    def batches(self, mode, vector=None, dim=None):
        self.labels = {key: [] for key in ("figure", "modality", "channel")}
        cols = [*LOCATION, "entropy", *([vector] if vector else HASHES)]
        for number, (path, version) in enumerate(self.shards.items(), 1):
            if path in self.errors or (mode == "sscd" and not version.startswith("sscd_")):
                continue
            try:
                with pq.ParquetFile(path) as pf:
                    table = pf.read(columns=cols if path in self.loaded else cols + PAPER, use_threads=False)
                if not vector and any(table[k].null_count for k in HASHES):
                    raise ValueError("missing hashes")
                if not vector and any(not pa.types.is_integer(table[k].type) for k in HASHES[1:]):
                    raise ValueError("expected integer hashes")
                if any(table[k].null_count for k in LOCATION[:6]):
                    raise ValueError("missing panel location")
                papers = self.paper_indices(table)
                if path not in self.loaded:
                    self.total += len(table)
                    self.loaded.add(path)
                entropy = table["entropy"].to_numpy()
                keep = entropy >= (3.8 if vector else 3.5)
                if vector:
                    width, height = (72, 24) if mode == "blots" else (64, 64)
                    keep &= (table["w"].to_numpy() >= width) & (table["h"].to_numpy() >= height)
                    keep &= pc.is_valid(table[vector]).to_numpy()
                if not keep.any():
                    continue
                table = table.filter(keep)
                loc = np.empty(len(table), dtype=LOCATION_DTYPE)
                loc["paper_id"] = papers[keep]
                for key in ("x", "y", "w", "h"):
                    loc[key] = table[key].to_numpy()
                for key, labels in self.labels.items():
                    encoded = pc.fill_null(table[key].combine_chunks(), "").dictionary_encode()
                    loc[key] = encoded.indices.to_numpy() + len(labels)
                    labels.extend(encoded.dictionary.to_pylist())
                if vector:
                    arr = table[vector].combine_chunks()
                    if arr.type != pa.list_(pa.int8(), dim) or arr.values.null_count:
                        raise ValueError(f"unexpected {vector} layout")
                    data = arr.values.to_numpy(zero_copy_only=True).reshape(len(table), dim)
                else:
                    data = (
                        table["sha256"].to_numpy().astype("S64"),
                        table["phash64"].to_numpy(),
                        table["dhash64"].to_numpy(),
                        entropy[keep] >= 4.2,
                    )
            except (OSError, pa.ArrowException, KeyError, ValueError, TypeError) as exc:
                self.warn(path, exc)
                continue
            if number % 100 == 0:
                _log(f"{mode} shard={number}/{len(self.shards)} distinct_papers={len(self.papers)}")
            yield loc, data

    def record(self, left, right, score, via):
        a, b = (self.papers[row["paper_id"]] for row in (left, right))
        if (
            a is b
            or (a.doi and a.doi == b.doi)
            or (a.title_norm and a.title_norm == b.title_norm)
            or not a.author_surnames.isdisjoint(b.author_surnames)
        ):
            return
        if a.paper_id > b.paper_id:
            a, b, left, right = b, a, right, left
        key = a.paper_id, b.paper_id
        score = round(float(score), 5)
        if key in self.best and self.best[key]["score"] >= score:
            return
        hit = {"via": via, "score": score, "modality": self.labels["modality"][left["modality"]]}
        for side, paper, row in (("a", a, left), ("b", b, right)):
            hit[f"paper_{side}"] = paper.paper_id
            for field in ("doi", "year", "journal"):
                hit[f"{field}_{side}"] = getattr(paper, field)
            for field in ("figure", "channel"):
                hit[f"{field}_{side}"] = self.labels[field][row[field]]
            hit[f"box_{side}"] = [int(row[k]) for k in ("x", "y", "w", "h")]
        self.best[key] = hit
        if len(self.best) >= 2 * self.max_pairs:
            self.best = {(r["paper_a"], r["paper_b"]): r for r in self.ranked()}

    def ranked(self):
        return sorted(self.best.values(), key=lambda r: -r["score"])[: self.max_pairs]

    def hashes(self, max_dist):
        locations = np.empty(self.capacity, dtype=LOCATION_DTYPE)
        sha = np.empty(self.capacity, dtype="S64")
        phash = np.empty(self.capacity, dtype=np.uint64)
        dhash = np.empty(self.capacity, dtype=np.uint64)
        eligible = np.empty(self.capacity, dtype=bool)
        n = 0
        for loc, data in self.batches("hashes"):
            rows = slice(n, n + len(loc))
            locations[rows] = loc
            sha[rows], phash[rows], dhash[rows], eligible[rows] = data
            n += len(loc)
        if not n:
            return
        locations, sha, phash, dhash, eligible = (a[:n] for a in (locations, sha, phash, dhash, eligible))
        papers = locations["paper_id"]
        valid = np.ones(n, dtype=bool)
        for values in (phash, sha):
            order = np.argsort(values)
            sorted_values = values[order]
            starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1], True])
            for pos in np.flatnonzero(np.diff(starts) > 1):
                group = order[starts[pos] : starts[pos + 1]]
                unique, first = np.unique(papers[group], return_index=True)
                if len(unique) >= 4:
                    valid[group] = False
                elif values is sha and len(unique) > 1:
                    for i, j in combinations(group[first], 2):
                        if valid[i] and valid[j]:
                            self.record(locations[i], locations[j], 1.0, "exact_sha256")
            del order, sorted_values, starts
        del values, sha
        eligible &= valid & (locations["w"] >= 64) & (locations["h"] >= 64)
        indices = np.flatnonzero(eligible)
        for shift in range(0, 64, 16):
            band = (phash[indices] >> shift).astype(np.uint16)
            sizes = np.bincount(band, minlength=65536)
            starts = sizes.cumsum() - sizes
            order = indices[np.argsort(band, kind="stable")]
            for size in range(2, 65):
                offsets = starts[sizes == size]
                if not len(offsets):
                    continue
                x, y = np.triu_indices(size, k=1)
                step = max(1, 262144 // len(x))
                for start in range(0, len(offsets), step):
                    base = offsets[start : start + step, None]
                    i, j = order[base + x], order[base + y]
                    dist = np.bitwise_count(phash[i] ^ phash[j])
                    good = (dist <= max_dist) & (papers[i] != papers[j])
                    good &= np.bitwise_count(dhash[i] ^ dhash[j]) <= max_dist + 4
                    for a, b, d in zip(i[good], j[good], dist[good], strict=True):
                        self.record(locations[a], locations[b], 0.99 - 0.01 * int(d), f"phash_d{d}")
        _log(f"hashes indexed={len(locations)}")

    def ann(self, mode, threshold, top_k):
        from usearch.index import Index

        vector, dim, via = (
            ("vec_i8", EMBED_DIM, "sscd_cos")
            if mode == "sscd"
            else ("blot_dct_i8", BLOT_DCT_DIM, "blot_dct_cos")
        )
        index = Index(ndim=dim, metric="cos", dtype="i8")
        chunks = []
        for loc, data in self.batches(mode, vector, dim):
            index.add(np.arange(len(index), len(index) + len(data), dtype=np.uint64), data, threads=0)
            chunks.append(loc)
        n = len(index)
        _log(f"{mode} indexed={n}")
        if n < 2:
            return
        locations = np.concatenate(chunks)
        del chunks
        papers = locations["paper_id"]
        veto = np.zeros(n, dtype=bool)
        edge = np.dtype([("i", "i4"), ("j", "i4"), ("score", "f4")])
        count = min(n, max(16, top_k + 1))
        with tempfile.TemporaryFile() as edges:
            for start in range(0, n, BATCH):
                keys = np.arange(start, min(n, start + BATCH), dtype=np.uint64)
                query = np.stack(index.get(keys))
                matches = index.search(query, count, threads=0)
                neighbors = matches.keys.reshape(len(keys), count)
                scores = 1 - matches.distances.reshape(len(keys), count)
                other = papers[neighbors]
                good = (scores >= threshold) & (other != papers[keys, None])
                if mode == "sscd":
                    distinct = np.sort(np.where(good, other, -1), axis=1)
                    degree = (distinct[:, 0] >= 0) + np.count_nonzero(np.diff(distinct), axis=1)
                else:
                    degree = np.count_nonzero(good, axis=1)
                veto[keys] = degree >= 8
                rows, cols = np.nonzero(good & ~veto[keys, None] & (good.cumsum(axis=1) <= top_k))
                batch = np.empty(len(rows), dtype=edge)
                batch["i"], batch["j"], batch["score"] = keys[rows], neighbors[rows, cols], scores[rows, cols]
                batch.tofile(edges)
                if start % (100 * BATCH) == 0:
                    _log(f"{mode} queried={start + len(keys)}/{n}")
            del index
            edges.seek(0)
            while len(batch := np.fromfile(edges, dtype=edge, count=65536)):
                for i, j, score in batch[~veto[batch["j"]]]:
                    self.record(locations[i], locations[j], score, via)
        _log(f"{mode} high_degree={veto.sum()}")


def find_candidates(
    shards_dir: Path,
    *,
    modes="auto",
    embedder_version=None,
    max_shards=None,
    min_cosine=0.80,
    min_blot_cosine=0.96,
    max_phash_dist=3,
    top_k=8,
    max_pairs=300,
):
    started = time.monotonic()
    selected = MODES if modes == "auto" else set(modes.split(","))
    if not selected <= MODES:
        raise ValueError("expected auto or a subset of hashes,blots,sscd")
    sweep = Sweep(sorted(shards_dir.rglob("*.parquet"))[:max_shards], embedder_version, max_pairs)
    if "hashes" in selected:
        sweep.hashes(max_phash_dist)
    if "blots" in selected:
        sweep.ann("blots", min_blot_cosine, top_k)
    if "sscd" in selected:
        if any(v.startswith("sscd_") for v in sweep.shards.values()):
            sweep.ann("sscd", min_cosine, top_k)
        else:
            _log("sscd skipped (no sscd_* shards, dct_fallback_v1 excluded)")
    hits = sweep.ranked()
    read = len(sweep.loaded - sweep.errors)
    _log(
        f"shards_read={read} shards_skipped={sweep.path_count - read} unreadable={len(sweep.errors)} "
        f"total_panels={sweep.total} distinct_papers={len(sweep.papers)} "
        f"candidates_by_via={dict(Counter(h['via'] for h in hits))} elapsed_sec={time.monotonic() - started:.2f}"
    )
    return hits


PDF_IMAGE = re.compile(r"(.+)-p\d+-(?:render|\d+)-[0-9a-f]{12}\.png$")


def _asset_name(name):
    return re.sub(r"^\d+-", "", name)


def _fetch_figures(root, pid, doi, figures):
    from batch_scanner import safe_etree
    from batch_scanner.detectors.supp_pdf_image_extract import extract_supp_pdf_images
    from batch_scanner.fetch import FIGURES, XML

    directory = Path(tempfile.mkdtemp(dir=root))
    package = Package(directory)
    pdfs = {_asset_name(m[1]) for f in figures if (m := PDF_IMAGE.fullmatch(f))}
    package.assets = FIGURES | XML | ({".pdf"} if pdfs else set())
    package.fetch({"pmcid": pid, "doi": doi or "", "corpus_source": "pmc_oa"}, fetch_publisher_books=False)
    files = {}
    surnames = set()
    title = ""
    for path in list(directory.iterdir()):
        if path.suffix.lower() == ".pdf" and _asset_name(path.stem) in pdfs:
            for record in extract_supp_pdf_images(path, directory, render=True, max_pages=40):
                image = Path(record["path"])
                files[_asset_name(image.name)] = image
        elif path.suffix.lower() in FIGURES:
            files[_asset_name(path.name)] = path
        elif path.suffix.lower() in XML:
            try:
                doc = safe_etree.parse(path)
            except (safe_etree.ParseError, ValueError):
                continue
            article_title = doc.find(".//{*}article-meta/{*}title-group/{*}article-title")
            if article_title is not None:
                title = normalize_title("".join(article_title.itertext()))
            for node in doc.findall(
                ".//{*}article-meta/{*}contrib-group/{*}contrib[@contrib-type='author']//{*}surname"
            ):
                if node.text:
                    surnames.add(node.text.strip().casefold())
    wanted = {_asset_name(name) for name in figures}
    files = {name: path for name, path in files.items() if name in wanted}
    keep = set(files.values())
    for path in directory.iterdir():
        if path.is_file() and path not in keep:
            path.unlink()
    return files, surnames, title


def _load_crop(files, cand, side):
    path = files.get(_asset_name(cand[f"figure_{side}"]))
    if not path:
        return None
    img = cv.imread(str(path))
    x, y, w, h = cand[f"box_{side}"]
    if img is None or min(x, y) < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        return None
    crop = img[y : y + h, x : x + w]
    channel = cand[f"channel_{side}"]
    if channel in ("R", "G", "B"):
        return normalize_channel_clahe(crop[:, :, "BGR".index(channel)])
    return crop


def _verify_pair(cand, a, b, min_inliers, min_zncc):
    def features(img, side):
        xy, desc = sift_features(visual.sift.plane(img), limit=512, mask=visual.overlay_mask(img))
        return visual.sift.Features(cand[f"figure_{side}"], tuple(cand[f"box_{side}"]), xy, desc.astype("f"))

    result = visual.compare(features(a, "a"), features(b, "b"), a, b)
    method = "sift"
    if not result or result["inliers"] < min_inliers:
        if cand["via"] not in ("sscd_cos", "blot_dct_cos") or cand["score"] < 0.95:
            return None
        from batch_scanner.detectors import visual_transforms_v21 as transforms

        result = transforms.detect(transforms.Panel(a, "a"), transforms.Panel(b, "b"), time.monotonic() + 3)
        if not result or result["inliers"] < min_inliers:
            return None
        method = result["rule"]
    score = result["zncc"] if method == "sift" else result["score"]
    if score >= min_zncc:
        return {
            **cand,
            "verify_method": method,
            "sift_inliers": result["inliers"],
            "sift_zncc": round(float(score), 4),
        }
    return None


def verify_candidates_sift(candidates: list[dict], *, min_inliers=20, min_zncc=0.80):
    wanted = {}
    for cand in candidates:
        for side in ("a", "b"):
            wanted.setdefault(cand[f"paper_{side}"], set()).add(cand[f"figure_{side}"])
    cache = {}
    verified = []
    counts = Counter()
    with tempfile.TemporaryDirectory() as root:
        for cand in candidates:
            for side in ("a", "b"):
                pid = cand[f"paper_{side}"]
                if pid not in cache:
                    try:
                        cache[pid] = _fetch_figures(root, pid, cand[f"doi_{side}"], wanted[pid])
                    except (FetchError, OSError, ValueError, RuntimeError, cv.error) as exc:
                        _log(f"WARN {pid} fetch failed {type(exc).__name__}")
                        cache[pid] = ({}, set(), "")
            fa, authors_a, title_a = cache[cand["paper_a"]]
            fb, authors_b, title_b = cache[cand["paper_b"]]
            try:
                a, b = _load_crop(fa, cand, "a"), _load_crop(fb, cand, "b")
                if a is None or b is None:
                    counts["missing_crop"] += 1
                    _log(f"WARN unavailable crop {cand['figure_a'] if a is None else cand['figure_b']}")
                    continue
                counts["compared"] += 1
                hit = _verify_pair(cand, a, b, min_inliers, min_zncc)
                if hit:
                    counts[hit["verify_method"]] += 1
                if hit and not authors_a.isdisjoint(authors_b):
                    counts["shared_author"] += 1
                elif hit and title_a and title_a == title_b:
                    counts["same_title"] += 1
                elif hit:
                    verified.append(hit)
            except (OSError, ValueError, cv.error, np.linalg.LinAlgError) as exc:
                counts["errors"] += 1
                _log(f"WARN {cand['paper_a']} {cand['paper_b']} verification failed {type(exc).__name__}")
    _log(f"verification={dict(counts)} sift_verified={len(verified)}")
    return verified


def enqueue_hits(verified: list[dict], sweep_tag: str) -> int:
    if not verified:
        return 0
    import psycopg

    from scripts.audit_db import require_env

    inserted = 0
    with psycopg.connect(require_env("DATABASE_URL")) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(99001)")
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
                f"Cross-paper image reuse ({h['via']}, {h['verify_method']} {h['sift_inliers']} inliers, ZNCC={h['sift_zncc']}): "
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


def main():
    started = time.monotonic()
    bucket = os.getenv("GCS_CORPUS_BUCKET", "mbuffett-science-audit-corpus")
    ap = argparse.ArgumentParser(description="Sync GCS panel shards and detect cross-paper image reuse")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "data_tmp" / "panel_index_sweep")
    ap.add_argument("--shards-dir", type=Path)
    ap.add_argument("--gcs-uri", default=f"gs://{bucket}/panel_index/shards_sscd")
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--embedder-version", help="Exact version or prefix ending in an underscore, e.g. sscd_")
    ap.add_argument("--modes", default="auto", help="auto or comma-separated hashes,blots,sscd")
    ap.add_argument("--max-shards", type=int)
    ap.add_argument("--min-cosine", type=float, default=0.80)
    ap.add_argument("--min-blot-cosine", type=float, default=0.96)
    ap.add_argument("--max-phash-dist", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=300)
    ap.add_argument("--verify-sift", action="store_true")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.modes != "auto" and not set(args.modes.split(",")) <= MODES:
        ap.error("expected auto or a subset of hashes,blots,sscd")
    if min(args.max_pairs, args.top_k) < 1 or (args.max_shards is not None and args.max_shards < 1):
        ap.error("limits must be positive")
    if args.enqueue and not args.dry_run and not args.verify_sift:
        ap.error("--enqueue requires --verify-sift")

    uri = args.gcs_uri.rstrip("/")
    shards_dir = args.shards_dir or (args.work_dir / Path(uri).name)
    if not args.no_sync:
        shards_dir.mkdir(parents=True, exist_ok=True)
        probe = subprocess.run(
            ["gcloud", "storage", "ls", f"{uri}/*.parquet"],
            check=False,
            text=True,
            capture_output=True,
        )
        files = [line for line in probe.stdout.splitlines() if line.strip()]
        if not files:
            _log(f"no shards found at {uri}; nothing to sync")
        elif args.max_shards:
            subprocess.run(
                ["gcloud", "storage", "cp", "-I", str(shards_dir) + "/"],
                input="\n".join(files[: args.max_shards]) + "\n",
                text=True,
                check=True,
            )
        else:
            subprocess.run(["gcloud", "storage", "rsync", "-r", uri, str(shards_dir)], check=True)
    if not shards_dir.is_dir():
        ap.error(f"no such directory {shards_dir}")
    cands = find_candidates(
        shards_dir,
        modes=args.modes,
        embedder_version=args.embedder_version,
        max_shards=args.max_shards,
        min_cosine=args.min_cosine,
        min_blot_cosine=args.min_blot_cosine,
        max_phash_dist=args.max_phash_dist,
        top_k=args.top_k,
        max_pairs=args.max_pairs,
    )
    results = verify_candidates_sift(cands) if args.verify_sift else cands
    out_path = args.out or (args.work_dir / "cross_paper_image_hits.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    if args.enqueue and not args.dry_run:
        added = enqueue_hits(results, "v17_panel_index_gcs")
        _log(f"enqueued={added}")
    _log(f"output={out_path} rows={len(results)} elapsed_sec={time.monotonic() - started:.2f}")


if __name__ == "__main__":
    main()
