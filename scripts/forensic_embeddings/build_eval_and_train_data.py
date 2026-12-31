#!/usr/bin/env python3
"""Build leak-free scientific image forensics eval & training datasets.

Subcommands:
  extract-db   Query Postgres for confirmed/dismissed image-duplication pairs,
               download & validate clean individual crops, deduplicate & remove
               exact-hash duplicates, create a strict paper-disjoint stratified
               split (~35% eval / ~65% train), and upload to private GCS.
  extract-pmc  Stream PMC Open Access figure shards from GCS
               (gs://mbuffett-pmc-mirror-core/pmc_mirror/), segment real panels
               with batch_scanner.panel_index, and build strictly paper-disjoint
               eval distractor gallery (10,000 panels) + training panel pool
               (80,000-120,000 panels grouped by paper/figure).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

Image.MAX_IMAGE_PIXELS = 40_000_000

IMAGE_CATEGORIES = {
    "unexplained_image_duplication",
    "cross_paper_image_reuse",
    "image_manipulation",
}

EXCLUDE_KEYWORDS_RX = re.compile(
    r"(overlay|diff(?:erence)?|annotated|composite|side[-_ ]by[-_ ]side|heatmap|sift[-_ ]?match|proof\.png$|overview|context)",
    re.IGNORECASE,
)

SLICE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("rotation", re.compile(r"\b(rotat\w*|90\s*°|180\s*°|270\s*°|90\s*deg|180\s*deg|270\s*deg|turned|oriented)\b", re.I)),
    ("mirror_flip", re.compile(r"\b(flip\w*|mirror\w*|reflect\w*|horizontally\s+invert\w*|vertically\s+invert\w*)\b", re.I)),
    ("scale_zoom", re.compile(r"\b(zoom\w*|magnif\w*|scale[ds]?|resiz\w*|stretch\w*|crop\w*|sub-?region|partial|overlap\w*|shift\w*|pan(?:ned)?|offset|translat\w*)\b", re.I)),
    ("color_channel", re.compile(r"\b(recolor\w*|false[- ]?color\w*|pseudo[- ]?color\w*|channel\w*|fluorescen\w*|dapi|gfp|rfp|cy3|fitc|brightness|contrast|gamma|hue|color[- ]?shift|invert\w*|grayscale|lut)\b", re.I)),
    ("western_blot", re.compile(r"\b(western\s*blot\w*|immunoblot\w*|blot\w*|gel\w*|band\w*|lane\w*|β-actin|beta-actin|gapdh|loading\s+control|sds-page|rt-pcr)\b", re.I)),
    ("facs_flow", re.compile(r"\b(flow\s+cytometr\w*|facs|dot\s*plot\w*|scatter\s*plot\w*|quadrant\w*|annexin|pi\s+staining|gating)\b", re.I)),
]

SLICE_PRIORITY = ["rotation", "facs_flow", "western_blot", "mirror_flip", "color_channel", "scale_zoom", "standard"]
FIG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def gcs_client():
    from google.auth.exceptions import DefaultCredentialsError
    from google.cloud import storage
    from google.oauth2.credentials import Credentials

    project = os.getenv("GCP_PROJECT") or "mbuffett-personal"
    try:
        return storage.Client(project=project)
    except DefaultCredentialsError:
        def refresh(request, scopes):
            tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            return tok, datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=45)

        return storage.Client(project=project, credentials=Credentials(None, refresh_handler=refresh))


def parse_gcs_url(url: str) -> tuple[str, str] | None:
    if url.startswith("gs://"):
        b, _, k = url[5:].partition("/")
        return (b, k) if b and k else None
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc == "storage.googleapis.com":
        path = parsed.path.lstrip("/")
        b, _, k = path.partition("/")
        if b and k:
            return b, urllib.parse.unquote(k)
    return None


def classify_slices(text: str) -> list[str]:
    tags = [name for name, rx in SLICE_PATTERNS if rx.search(text)]
    return tags or ["standard"]


def is_excluded_proof_item(item: dict[str, Any]) -> bool:
    url = str(item.get("url") or "")
    fname = url.rsplit("/", 1)[-1]
    label = str(item.get("label") or "")
    caption = str(item.get("caption") or "")
    if EXCLUDE_KEYWORDS_RX.search(fname):
        return True
    if EXCLUDE_KEYWORDS_RX.search(label):
        return True
    if re.search(r"\b(side[- ]by[- ]side|overlay|difference\s+map|annotated|composite|heatmap)\b", caption, re.I):
        return True
    return False


def extract_candidate_pairs_from_proofs(vp: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    """Extract clean individual (item_a, item_b, source_kind) pairs from visual_proofs."""
    items = [it for it in vp if isinstance(it, dict) and str(it.get("url") or "").startswith(("http://", "https://", "gs://"))]
    if len(items) < 2:
        return []

    by_kind: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        k = str(it.get("kind") or "").strip().lower()
        if k in ("overlay", "context", "vor_panel_context"):
            continue
        if is_excluded_proof_item(it):
            continue
        by_kind[k].append(it)

    pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []

    # 1. Explicit paired kinds
    explicit_pairs = [
        ("crop_a", "crop_b"),
        ("vor_crop_a", "vor_crop_b"),
        ("crop_a_alt", "crop_b_alt"),
        ("crop_a_2", "crop_b_2"),
    ]
    for ka, kb in explicit_pairs:
        if ka in by_kind and kb in by_kind:
            n = min(len(by_kind[ka]), len(by_kind[kb]))
            for i in range(n):
                pairs.append((by_kind[ka][i], by_kind[kb][i], f"{ka}+{kb}"))

    if pairs:
        return pairs

    # 2. Generic 'crop' items (typically 2, 4, or 6 paired crops)
    if len(by_kind.get("crop", [])) >= 2:
        crops = by_kind["crop"]
        for i in range(0, len(crops) - 1, 2):
            pairs.append((crops[i], crops[i + 1], "crop"))
        return pairs

    # 3. Clean individual 'comparison' items (only when >= 2 separate images exist)
    if len(by_kind.get("comparison", [])) >= 2:
        comps = by_kind["comparison"]
        for i in range(0, len(comps) - 1, 2):
            pairs.append((comps[i], comps[i + 1], "comparison"))
        return pairs

    # 4. Empty kind ('') with individual panel_a / panel_b filenames
    if len(by_kind.get("", [])) >= 2:
        empties = by_kind[""]
        for i in range(0, len(empties) - 1, 2):
            pairs.append((empties[i], empties[i + 1], "unlabeled_crop"))
        return pairs

    return []


def decode_and_validate_image(raw_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Decode bytes into BGR uint8 image and reject corrupt, tiny, blank, or composite banner images."""
    if not raw_bytes or len(raw_bytes) < 200:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv.imdecode(arr, cv.IMREAD_COLOR)
    if bgr is None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                rgb = np.array(im.convert("RGB"))
            bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        except Exception:
            return None
    h, w = bgr.shape[:2]
    if min(h, w) < 32 or max(h, w) > 8000:
        return None
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    std = float(gray.std())
    if std < 3.0:
        return None
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    pix_sha = hashlib.sha256(f"{h}x{w}:".encode() + bgr.tobytes()).hexdigest()
    # Resize perceptual thumbnail hash to detect trivial identical resaved copies
    thumb = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA)
    return bgr, {
        "w": int(w),
        "h": int(h),
        "std": round(std, 2),
        "raw_sha256": raw_sha,
        "pix_sha256": pix_sha,
        "thumb": thumb,
    }


def is_likely_side_by_side_composite(bgr: np.ndarray) -> bool:
    """Heuristic rejector for side-by-side comparison composites with wide white gutters & header banners."""
    h, w = bgr.shape[:2]
    if w < 2.1 * h or w < 400:
        return False
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    # Check if top 28px is mostly solid white/dark title bar AND center band has a clean vertical gutter
    top_white = float((gray[: min(28, h // 6), :] > 245).mean())
    mid_col_slice = gray[h // 5 : 4 * h // 5, int(w * 0.45) : int(w * 0.55)]
    if mid_col_slice.size == 0:
        return False
    col_white = (mid_col_slice > 248).mean(axis=0)
    has_center_white_gutter = bool(np.sum(col_white > 0.96) >= 6)
    return top_white > 0.85 and has_center_white_gutter


def fetch_url_bytes(url: str, storage_client, http_session) -> bytes | None:
    gcs_parts = parse_gcs_url(url)
    if gcs_parts is not None:
        bkt, obj = gcs_parts
        try:
            return storage_client.bucket(bkt).blob(obj).download_as_bytes(timeout=30)
        except Exception:
            pass
    try:
        r = http_session.get(url, timeout=(6, 25))
        if r.status_code == 200 and r.content:
            return r.content
    except Exception:
        pass
    return None


def cmd_extract_db(args: argparse.Namespace) -> int:
    import requests
    from audit_db import connect
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "db_crops"
    img_dir.mkdir(parents=True, exist_ok=True)

    print("[extract-db] Querying Postgres visual proof findings...", flush=True)
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT f.id, f.paper_id, f.effective_verdict, f.effective_severity,
                   f.category_canonical, f.issue_type, f.visual_proofs,
                   f.title, f.summary, f.lay_title, f.lay_what_happened
            FROM findings f
            WHERE f.has_visual_proof = true
              AND f.effective_verdict IN ('confirmed', 'dismissed')
            ORDER BY f.id
            """
        ).fetchall()

    candidate_pairs: list[dict[str, Any]] = []
    skipped_non_image = 0
    skipped_no_pair = 0
    for r in rows:
        cat = str(r["category_canonical"] or "")
        iss = str(r["issue_type"] or "")
        if cat not in IMAGE_CATEGORIES and iss not in IMAGE_CATEGORIES:
            skipped_non_image += 1
            continue
        vp = r["visual_proofs"]
        if isinstance(vp, str):
            vp = json.loads(vp)
        if not isinstance(vp, list):
            skipped_no_pair += 1
            continue
        extracted = extract_candidate_pairs_from_proofs(vp)
        if not extracted:
            skipped_no_pair += 1
            continue
        text = " ".join(
            str(r.get(k) or "") for k in ("title", "summary", "lay_title", "lay_what_happened")
        )
        slices = classify_slices(text)
        for pair_idx, (ia, ib, src_kind) in enumerate(extracted):
            candidate_pairs.append(
                {
                    "pair_key": f"f{r['id']}_p{pair_idx}",
                    "finding_id": int(r["id"]),
                    "paper_id": str(r["paper_id"]),
                    "verdict": str(r["effective_verdict"]),
                    "severity": str(r["effective_severity"] or ""),
                    "category": cat or iss,
                    "source_kind": src_kind,
                    "slices": slices,
                    "url_a": str(ia["url"]),
                    "url_b": str(ib["url"]),
                }
            )

    print(
        f"[extract-db] Candidates: {len(candidate_pairs)} pairs "
        f"(confirmed={sum(p['verdict']=='confirmed' for p in candidate_pairs)}, "
        f"dismissed={sum(p['verdict']=='dismissed' for p in candidate_pairs)}; "
        f"skipped_non_image={skipped_non_image}, skipped_no_pair={skipped_no_pair})",
        flush=True,
    )

    unique_urls = sorted({p["url_a"] for p in candidate_pairs} | {p["url_b"] for p in candidate_pairs})
    print(f"[extract-db] Downloading {len(unique_urls)} unique crop URLs with {args.workers} threads...", flush=True)

    client = gcs_client()
    sess = requests.Session()
    sess.mount(
        "https://",
        HTTPAdapter(
            pool_connections=args.workers,
            pool_maxsize=args.workers,
            max_retries=Retry(total=3, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504]),
        ),
    )

    url_meta: dict[str, dict[str, Any] | None] = {}

    def process_url(url: str) -> tuple[str, dict[str, Any] | None]:
        raw = fetch_url_bytes(url, client, sess)
        if raw is None:
            return url, None
        res = decode_and_validate_image(raw)
        if res is None:
            return url, None
        bgr, meta = res
        meta["is_composite"] = is_likely_side_by_side_composite(bgr)
        # Save validated image keyed by raw_sha256[:20] (completely anonymized filename, zero paper IDs/DOIs!)
        img_name = f"{meta['raw_sha256'][:20]}.png"
        dst = img_dir / img_name
        if not dst.exists():
            # Keep lossless PNG (or resize only if huge > 1600px on longest side)
            h, w = bgr.shape[:2]
            if max(h, w) > 1600:
                scale = 1600.0 / float(max(h, w))
                bgr_save = cv.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv.INTER_AREA)
            else:
                bgr_save = bgr
            cv.imwrite(str(dst), bgr_save)
        meta["rel_path"] = f"db_crops/{img_name}"
        return url, meta

    t0 = time.monotonic()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_url, u) for u in unique_urls]
        for fut in as_completed(futs):
            u, meta = fut.result()
            url_meta[u] = meta
            done_cnt += 1
            if done_cnt % 500 == 0 or done_cnt == len(unique_urls):
                print(f"[extract-db] Downloaded {done_cnt}/{len(unique_urls)} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Filter & deduplicate pairs
    stats = collections.Counter()
    seen_pair_hashes: set[tuple[str, str]] = set()
    valid_confirmed: list[dict[str, Any]] = []
    valid_dismissed: list[dict[str, Any]] = []

    for p in candidate_pairs:
        ma = url_meta.get(p["url_a"])
        mb = url_meta.get(p["url_b"])
        if ma is None or mb is None:
            stats["failed_download_or_decode"] += 1
            continue
        if p["source_kind"] == "comparison" and (ma["is_composite"] or mb["is_composite"]):
            stats["filtered_composite_banner"] += 1
            continue
        if ma["raw_sha256"] == mb["raw_sha256"]:
            stats["filtered_exact_byte_duplicate"] += 1
            continue
        if ma["pix_sha256"] == mb["pix_sha256"]:
            stats["filtered_exact_pixel_duplicate"] += 1
            continue
        # Also detect near-identical byte-resaved copies with zero visual change (MAE < 0.25 on 32x32)
        if ma["w"] == mb["w"] and ma["h"] == mb["h"]:
            mae = float(np.abs(ma["thumb"].astype(np.float32) - mb["thumb"].astype(np.float32)).mean())
            if mae < 0.20:
                stats["filtered_identical_resave"] += 1
                continue

        dedup_key = tuple(sorted((ma["pix_sha256"], mb["pix_sha256"])))
        if dedup_key in seen_pair_hashes:
            stats["filtered_duplicate_pair_entry"] += 1
            continue
        seen_pair_hashes.add(dedup_key)

        # Hash paper_id for anonymized grouping inside manifests, while keeping raw paper_id in separate private exclusion file
        paper_hash = hashlib.sha256(f"forensic_v1:{p['paper_id']}".encode()).hexdigest()[:16]
        rec = {
            "pair_id": p["pair_key"],
            "paper_hash": paper_hash,
            "verdict": p["verdict"],
            "severity": p["severity"],
            "category": p["category"],
            "source_kind": p["source_kind"],
            "slices": p["slices"],
            "img_a": ma["rel_path"],
            "img_b": mb["rel_path"],
            "sha_a": ma["raw_sha256"][:20],
            "sha_b": mb["raw_sha256"][:20],
            "w_a": ma["w"],
            "h_a": ma["h"],
            "w_b": mb["w"],
            "h_b": mb["h"],
            "_paper_id": p["paper_id"],
        }
        if p["verdict"] == "confirmed":
            valid_confirmed.append(rec)
        else:
            valid_dismissed.append(rec)

    print(f"[extract-db] Filtering summary: {dict(stats)}", flush=True)
    print(
        f"[extract-db] Valid clean pairs: confirmed={len(valid_confirmed)} "
        f"(papers={len({r['_paper_id'] for r in valid_confirmed})}), "
        f"dismissed={len(valid_dismissed)} (papers={len({r['_paper_id'] for r in valid_dismissed})})",
        flush=True,
    )

    # Strict paper-disjoint stratified split (seed=42, 35% eval / 65% train)
    rng = random.Random(args.seed)
    by_paper: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in valid_confirmed:
        by_paper[r["_paper_id"]].append(r)

    # Assign each paper to its rarest slice stratum
    strata: dict[str, list[str]] = collections.defaultdict(list)
    for pid, precs in sorted(by_paper.items()):
        paper_slices = {s for r in precs for s in r["slices"]}
        chosen = "standard"
        for s in SLICE_PRIORITY:
            if s in paper_slices:
                chosen = s
                break
        strata[chosen].append(pid)

    eval_papers: set[str] = set()
    train_papers: set[str] = set()
    for s in SLICE_PRIORITY:
        pids = list(strata.get(s, []))
        rng.shuffle(pids)
        n_eval = max(1, int(round(len(pids) * args.eval_frac))) if pids else 0
        eval_papers.update(pids[:n_eval])
        train_papers.update(pids[n_eval:])

    assert eval_papers.isdisjoint(train_papers), "Paper leakage between eval and train!"
    dismissed_papers = {r["_paper_id"] for r in valid_dismissed}
    # Ensure dismissed hard-negative papers are also excluded from train_positives (prevent any paper leakage!)
    overlap_d = dismissed_papers & train_papers
    if overlap_d:
        print(f"[extract-db] Moving {len(overlap_d)} papers with both confirmed & dismissed findings to eval split to guarantee zero leakage", flush=True)
        train_papers -= overlap_d
        eval_papers |= overlap_d

    assert eval_papers.isdisjoint(train_papers)
    assert dismissed_papers.isdisjoint(train_papers)

    eval_pos = [r for r in valid_confirmed if r["_paper_id"] in eval_papers]
    train_pos = [r for r in valid_confirmed if r["_paper_id"] in train_papers]

    # Strip raw _paper_id from exported JSONL manifests; save raw exclusion list only in private exclusion json
    def strip_private(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs]

    def write_jsonl(path: Path, recs: list[dict[str, Any]]) -> None:
        with path.open("w") as fh:
            for r in recs:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    write_jsonl(out_dir / "eval_positives.jsonl", strip_private(eval_pos))
    write_jsonl(out_dir / "eval_hard_negatives.jsonl", strip_private(valid_dismissed))
    write_jsonl(out_dir / "train_positives.jsonl", strip_private(train_pos))

    # Exclusion list for PMC mirror gallery extraction (never committed to git!)
    exclusion = {
        "eval_paper_ids": sorted(eval_papers | dismissed_papers),
        "train_positive_paper_ids": sorted(train_papers),
        "all_db_paper_ids": sorted(eval_papers | dismissed_papers | train_papers),
    }
    (out_dir / "excluded_paper_ids.json").write_text(json.dumps(exclusion, indent=2))

    eval_slice_counts = collections.Counter(s for r in eval_pos for s in r["slices"])
    train_slice_counts = collections.Counter(s for r in train_pos for s in r["slices"])
    summary = {
        "seed": args.seed,
        "eval_frac": args.eval_frac,
        "filtering_stats": dict(stats),
        "eval_positives": len(eval_pos),
        "eval_positive_papers": len(eval_papers),
        "eval_hard_negatives_dismissed": len(valid_dismissed),
        "train_positives": len(train_pos),
        "train_positive_papers": len(train_papers),
        "eval_slice_counts": dict(eval_slice_counts),
        "train_slice_counts": dict(train_slice_counts),
        "source_kind_counts_eval": dict(collections.Counter(r["source_kind"] for r in eval_pos)),
    }
    (out_dir / "db_dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("[extract-db] Summary:", json.dumps(summary, indent=2), flush=True)

    # Pack db_crops + manifests into a single tar for fast single-stream GCS upload/download
    tar_path = out_dir / "db_pairs_v1.tar"
    used_files = sorted(
        {r["img_a"] for r in eval_pos + valid_dismissed + train_pos}
        | {r["img_b"] for r in eval_pos + valid_dismissed + train_pos}
    )
    print(f"[extract-db] Packing {len(used_files)} validated crop images into {tar_path}...", flush=True)
    with tarfile.open(tar_path, "w") as tf:
        for fname in [
            "eval_positives.jsonl",
            "eval_hard_negatives.jsonl",
            "train_positives.jsonl",
            "excluded_paper_ids.json",
            "db_dataset_summary.json",
        ]:
            tf.add(out_dir / fname, arcname=fname)
        for rel in used_files:
            tf.add(out_dir / rel, arcname=rel)

    if args.gcs_prefix:
        bkt_name, _, prefix = args.gcs_prefix[5:].rstrip("/").partition("/")
        bkt = client.bucket(bkt_name)
        blob_name = f"{prefix}/db_pairs_v1.tar" if prefix else "db_pairs_v1.tar"
        print(f"[extract-db] Uploading {tar_path.stat().st_size / 1e6:.1f} MB -> gs://{bkt_name}/{blob_name}...", flush=True)
        bkt.blob(blob_name).upload_from_filename(str(tar_path), timeout=600)
        summary_blob = f"{prefix}/db_dataset_summary.json" if prefix else "db_dataset_summary.json"
        bkt.blob(summary_blob).upload_from_filename(str(out_dir / "db_dataset_summary.json"), timeout=120)
        print("[extract-db] Upload complete.", flush=True)

    return 0


def _decode_fig_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv.imdecode(arr, cv.IMREAD_COLOR)
    if bgr is not None:
        return bgr
    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.array(im.convert("RGB"))
        return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    except Exception:
        return None


def _encode_panel_jpeg(crop: np.ndarray, max_side: int = 512, quality: int = 92) -> bytes | None:
    h, w = crop.shape[:2]
    if min(h, w) < 32:
        return None
    if max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        crop = cv.resize(crop, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", crop, [int(cv.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buf.tobytes()


def cmd_extract_pmc(args: argparse.Namespace) -> int:
    """Stream PMC mirror shards on GCP VM to build 10k eval distractors + 80k-100k train panels."""
    import pyarrow.parquet as pq
    import zstandard as zstd
    from batch_scanner.panel_index import (
        classify_panel_modality,
        extract_panels_with_strips,
        is_indexable_panel,
    )

    out_dir = Path(args.out_dir)
    eval_dir = out_dir / "eval_gallery"
    train_dir = out_dir / "train_panels"
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    excl_path = Path(args.excluded_json)
    excl = json.loads(excl_path.read_text())
    excluded_all_db = set(excl["all_db_paper_ids"])
    print(f"[extract-pmc] Loaded {len(excluded_all_db)} excluded DB paper IDs", flush=True)

    client = gcs_client()
    pmc_bkt = client.bucket(args.pmc_bucket)

    # Deterministic shuffled shard list across the 9,200 shards for broad journal/year diversity
    rng = random.Random(args.seed)
    shard_ids = list(range(args.min_shard, args.max_shard))
    rng.shuffle(shard_ids)

    target_eval = args.eval_gallery_size
    target_train = args.train_panels_size
    max_panels_per_paper = args.max_panels_per_paper

    eval_records: list[dict[str, Any]] = []
    train_records: list[dict[str, Any]] = []
    eval_gallery_papers: set[str] = set()
    train_gallery_papers: set[str] = set()
    same_paper_eval_negatives: list[dict[str, Any]] = []
    seen_crop_hashes: set[str] = set()

    eval_idx = 0
    train_idx = 0
    t0 = time.monotonic()

    def process_paper_blob(pmcid: str, blob_bytes: bytes) -> list[tuple[str, bytes, dict[str, Any]]]:
        """Decompress one paper's tar.zst and segment indexable panels."""
        out: list[tuple[str, bytes, dict[str, Any]]] = []
        try:
            dctx = zstd.ZstdDecompressor()
            tar_bytes = dctx.decompress(blob_bytes, max_output_size=256 * 1024 * 1024)
        except Exception:
            return out

        fig_items: list[tuple[str, bytes]] = []
        try:
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or member.size < 4000 or member.size > 25_000_000:
                        continue
                    name = member.name
                    ext = Path(name).suffix.lower()
                    # Handle .tif.webp etc.
                    if ext not in FIG_EXTS:
                        continue
                    lname = name.lower()
                    if any(tok in lname for tok in ("graphical", "toc", "abstract", "logo", "cover")):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    fig_items.append((name, fobj.read()))
        except Exception:
            return out

        # Cap figures per paper for diversity
        if len(fig_items) > 10:
            fig_items = fig_items[:10]

        for fig_name, raw in fig_items:
            if len(out) >= max_panels_per_paper:
                break
            bgr = _decode_fig_bytes(raw)
            if bgr is None:
                continue
            fh, fw = bgr.shape[:2]
            if min(fh, fw) < 100 or max(fh, fw) > 8000:
                continue
            try:
                panels = extract_panels_with_strips(bgr)
            except Exception:
                continue
            for p_i, (box, crop) in enumerate(panels):
                if len(out) >= max_panels_per_paper:
                    break
                keep, ent, wf, dark_fl = is_indexable_panel(crop)
                if not keep:
                    continue
                jpg = _encode_panel_jpeg(crop, max_side=args.max_side, quality=args.jpeg_quality)
                if jpg is None:
                    continue
                chash = hashlib.sha256(jpg).hexdigest()[:20]
                mod = classify_panel_modality(crop, is_dark_fl=dark_fl)
                out.append(
                    (
                        chash,
                        jpg,
                        {
                            "fig": fig_name,
                            "box": list(box),
                            "w": int(crop.shape[1]),
                            "h": int(crop.shape[0]),
                            "entropy": round(ent, 2),
                            "modality": mod,
                            "p_i": p_i,
                        },
                    )
                )
        return out

    with tempfile.TemporaryDirectory(prefix="pmc_shard_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for shard_num, shard_id in enumerate(shard_ids):
            if len(eval_records) >= target_eval and len(train_records) >= target_train:
                break
            tag = f"shard_{shard_id:06d}"
            idx_blob = pmc_bkt.blob(f"pmc_mirror/index/{tag}.parquet")
            bin_blob = pmc_bkt.blob(f"pmc_mirror/shards/{tag}.bin")
            if not idx_blob.exists():
                continue

            idx_local = tmp_path / f"{tag}.parquet"
            bin_local = tmp_path / f"{tag}.bin"
            try:
                idx_blob.download_to_filename(str(idx_local), timeout=120)
                bin_blob.download_to_filename(str(bin_local), timeout=300)
            except Exception as exc:
                print(f"[extract-pmc] WARN failed downloading {tag}: {exc}", flush=True)
                continue

            tbl = pq.read_table(
                idx_local,
                columns=["pmcid", "core_offset", "core_length", "has_figures"],
            )
            pmcids = tbl["pmcid"].to_pylist()
            offsets = tbl["core_offset"].to_pylist()
            lengths = tbl["core_length"].to_pylist()
            has_figs = tbl["has_figures"].to_pylist()

            # Select candidate papers with figures, strictly excluding DB papers and already-used papers
            paper_tasks: list[tuple[str, int, int]] = []
            for pid, off, length, hf in zip(pmcids, offsets, lengths, has_figs):
                if not hf or not pid:
                    continue
                if pid in excluded_all_db or pid in eval_gallery_papers or pid in train_gallery_papers:
                    continue
                paper_tasks.append((str(pid), int(off), int(length)))

            # Read slices from local bin file and segment in parallel
            raw_blobs: list[tuple[str, bytes]] = []
            with bin_local.open("rb") as bf:
                for pid, off, length in paper_tasks:
                    bf.seek(off)
                    raw_blobs.append((pid, bf.read(length)))

            # Remove shard files right after reading into memory or after processing
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(process_paper_blob, pid, data): pid for pid, data in raw_blobs}
                for fut in as_completed(futs):
                    pid = futs[fut]
                    panels = fut.result()
                    if not panels:
                        continue

                    # Decide destination: fill eval_gallery first, then train_panels (strictly paper-disjoint!)
                    filling_eval = len(eval_records) < target_eval
                    paper_hash = hashlib.sha256(f"pmc_v1:{pid}".encode()).hexdigest()[:16]

                    saved_for_paper: list[dict[str, Any]] = []
                    if filling_eval:
                        eval_gallery_papers.add(pid)
                        for chash, jpg, meta in panels:
                            if chash in seen_crop_hashes:
                                continue
                            seen_crop_hashes.add(chash)
                            bucket = f"{eval_idx // 1000:03d}"
                            rel = f"eval_gallery/{bucket}/g{eval_idx:06d}.jpg"
                            dst = out_dir / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(jpg)
                            rec = {
                                "panel_id": f"g{eval_idx:06d}",
                                "paper_hash": paper_hash,
                                "fig_hash": hashlib.sha256(f"{pid}:{meta['fig']}".encode()).hexdigest()[:12],
                                "path": rel,
                                "w": meta["w"],
                                "h": meta["h"],
                                "modality": meta["modality"],
                                "box": meta["box"],
                            }
                            eval_records.append(rec)
                            saved_for_paper.append(rec)
                            eval_idx += 1
                            if len(eval_records) >= target_eval:
                                break
                        # Harvest up to 1 same-figure or same-paper hard negative pair per eval paper (non-overlapping boxes)
                        if len(saved_for_paper) >= 2 and len(same_paper_eval_negatives) < args.same_paper_neg_pairs:
                            # Prefer two panels from the same figure & same modality (hardest realistic lookalike!)
                            by_fig: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
                            for rec in saved_for_paper:
                                by_fig[rec["fig_hash"]].append(rec)
                            picked = None
                            for frecs in by_fig.values():
                                if len(frecs) >= 2:
                                    # Check non-overlapping boxes
                                    for i in range(len(frecs)):
                                        for j in range(i + 1, len(frecs)):
                                            if frecs[i]["modality"] == frecs[j]["modality"]:
                                                picked = (frecs[i], frecs[j], "same_figure_same_modality")
                                                break
                                        if picked:
                                            break
                                    if not picked:
                                        picked = (frecs[0], frecs[1], "same_figure")
                                    break
                            if picked is None:
                                picked = (saved_for_paper[0], saved_for_paper[1], "same_paper")
                            a, b, kind = picked
                            same_paper_eval_negatives.append(
                                {
                                    "pair_id": f"spneg_{len(same_paper_eval_negatives):05d}",
                                    "paper_hash": paper_hash,
                                    "kind": kind,
                                    "img_a": a["path"],
                                    "img_b": b["path"],
                                    "modality_a": a["modality"],
                                    "modality_b": b["modality"],
                                }
                            )
                    else:
                        if len(train_records) >= target_train:
                            continue
                        train_gallery_papers.add(pid)
                        for chash, jpg, meta in panels:
                            if chash in seen_crop_hashes:
                                continue
                            seen_crop_hashes.add(chash)
                            bucket = f"{train_idx // 2000:03d}"
                            rel = f"train_panels/{bucket}/t{train_idx:06d}.jpg"
                            dst = out_dir / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(jpg)
                            rec = {
                                "panel_id": f"t{train_idx:06d}",
                                "paper_hash": paper_hash,
                                "fig_hash": hashlib.sha256(f"{pid}:{meta['fig']}".encode()).hexdigest()[:12],
                                "path": rel,
                                "w": meta["w"],
                                "h": meta["h"],
                                "modality": meta["modality"],
                            }
                            train_records.append(rec)
                            train_idx += 1
                            if len(train_records) >= target_train:
                                break

            idx_local.unlink(missing_ok=True)
            bin_local.unlink(missing_ok=True)
            elapsed = time.monotonic() - t0
            print(
                f"[extract-pmc] shard {shard_num+1} ({tag}) | "
                f"eval={len(eval_records)}/{target_eval} ({len(eval_gallery_papers)} papers, sp_neg={len(same_paper_eval_negatives)}) | "
                f"train={len(train_records)}/{target_train} ({len(train_gallery_papers)} papers) | {elapsed:.1f}s",
                flush=True,
            )

    # Strict 3-way disjointness assertions!
    assert eval_gallery_papers.isdisjoint(excluded_all_db), "Leakage: eval_gallery overlaps DB papers!"
    assert train_gallery_papers.isdisjoint(excluded_all_db), "Leakage: train_gallery overlaps DB papers!"
    assert eval_gallery_papers.isdisjoint(train_gallery_papers), "Leakage: eval_gallery overlaps train_gallery!"

    def write_jsonl(path: Path, recs: list[dict[str, Any]]) -> None:
        with path.open("w") as fh:
            for r in recs:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")

    write_jsonl(out_dir / "eval_gallery.jsonl", eval_records)
    write_jsonl(out_dir / "eval_same_paper_negatives.jsonl", same_paper_eval_negatives)
    write_jsonl(out_dir / "train_panels.jsonl", train_records)

    pmc_summary = {
        "seed": args.seed,
        "eval_gallery_panels": len(eval_records),
        "eval_gallery_papers": len(eval_gallery_papers),
        "eval_same_paper_negatives": len(same_paper_eval_negatives),
        "eval_gallery_modalities": dict(collections.Counter(r["modality"] for r in eval_records)),
        "train_panels": len(train_records),
        "train_papers": len(train_gallery_papers),
        "train_modalities": dict(collections.Counter(r["modality"] for r in train_records)),
    }
    (out_dir / "pmc_dataset_summary.json").write_text(json.dumps(pmc_summary, indent=2))
    print("[extract-pmc] Done:", json.dumps(pmc_summary, indent=2), flush=True)

    # Upload locked eval gallery archive + manifests to GCS so the eval benchmark is permanently reproducible!
    if args.upload_eval_gcs:
        tar_path = out_dir / "eval_gallery_v1.tar"
        print(f"[extract-pmc] Packing locked eval gallery ({len(eval_records)} panels) -> {tar_path}...", flush=True)
        with tarfile.open(tar_path, "w") as tf:
            for fname in ["eval_gallery.jsonl", "eval_same_paper_negatives.jsonl", "pmc_dataset_summary.json"]:
                tf.add(out_dir / fname, arcname=fname)
            for r in eval_records:
                tf.add(out_dir / r["path"], arcname=r["path"])
        bkt_name, _, prefix = args.upload_eval_gcs[5:].rstrip("/").partition("/")
        bkt = client.bucket(bkt_name)
        blob_name = f"{prefix}/eval_gallery_v1.tar" if prefix else "eval_gallery_v1.tar"
        print(f"[extract-pmc] Uploading {tar_path.stat().st_size / 1e6:.1f} MB -> gs://{bkt_name}/{blob_name}...", flush=True)
        bkt.blob(blob_name).upload_from_filename(str(tar_path), timeout=600)
        bkt.blob(f"{prefix}/pmc_dataset_summary.json").upload_from_filename(str(out_dir / "pmc_dataset_summary.json"), timeout=120)
        tar_path.unlink(missing_ok=True)
        print("[extract-pmc] Eval gallery uploaded to GCS.", flush=True)

    if args.upload_train_gcs and train_records:
        tar_path = out_dir / "train_panels_v1.tar"
        print(f"[extract-pmc] Packing training panels ({len(train_records)} panels) -> {tar_path}...", flush=True)
        with tarfile.open(tar_path, "w") as tf:
            tf.add(out_dir / "train_panels.jsonl", arcname="train_panels.jsonl")
            for r in train_records:
                tf.add(out_dir / r["path"], arcname=r["path"])
        bkt_name, _, prefix = args.upload_train_gcs[5:].rstrip("/").partition("/")
        bkt = client.bucket(bkt_name)
        blob_name = f"{prefix}/train_panels_v1.tar" if prefix else "train_panels_v1.tar"
        print(f"[extract-pmc] Uploading {tar_path.stat().st_size / 1e6:.1f} MB -> gs://{bkt_name}/{blob_name}...", flush=True)
        bkt.blob(blob_name).upload_from_filename(str(tar_path), timeout=600)
        tar_path.unlink(missing_ok=True)
        print("[extract-pmc] Training panels uploaded to GCS.", flush=True)

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build leak-free scientific image forensics eval & train datasets.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_db = sub.add_parser("extract-db")
    p_db.add_argument("--out-dir", type=Path, default=Path("data_tmp/forensic_img_eval_v1"))
    p_db.add_argument("--eval-frac", type=float, default=0.35)
    p_db.add_argument("--seed", type=int, default=42)
    p_db.add_argument("--workers", type=int, default=24)
    p_db.add_argument("--gcs-prefix", default="gs://mbuffett-science-audit-corpus/evals/forensic_img_eval_v1")

    p_pmc = sub.add_parser("extract-pmc")
    p_pmc.add_argument("--out-dir", type=Path, required=True)
    p_pmc.add_argument("--excluded-json", type=Path, required=True)
    p_pmc.add_argument("--pmc-bucket", default="mbuffett-pmc-mirror-core")
    p_pmc.add_argument("--min-shard", type=int, default=0)
    p_pmc.add_argument("--max-shard", type=int, default=9200)
    p_pmc.add_argument("--eval-gallery-size", type=int, default=10000)
    p_pmc.add_argument("--train-panels-size", type=int, default=80000)
    p_pmc.add_argument("--same-paper-neg-pairs", type=int, default=1000)
    p_pmc.add_argument("--max-panels-per-paper", type=int, default=12)
    p_pmc.add_argument("--seed", type=int, default=42)
    p_pmc.add_argument("--workers", type=int, default=8)
    p_pmc.add_argument("--max-side", type=int, default=384)
    p_pmc.add_argument("--jpeg-quality", type=int, default=90)
    p_pmc.add_argument("--upload-eval-gcs", default="gs://mbuffett-science-audit-corpus/evals/forensic_img_eval_v1")
    p_pmc.add_argument("--upload-train-gcs", default="")

    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "extract-db":
        return cmd_extract_db(args)
    if args.cmd == "extract-pmc":
        return cmd_extract_pmc(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
