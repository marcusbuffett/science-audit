#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb>=1.4", "requests>=2.31", "pillow>=10.0", "pymupdf>=1.24", "zstandard>=0.23", "pyarrow>=17.0", "google-cloud-storage>=2.18"]
# ///
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pymupdf
import requests
import zstandard as zstd
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DUCKDB = Path("/home/marcus/projects/science-audit/data_tmp/corpus_expansion_v3/pmc.duckdb")
S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"

XML_EXTS = {".xml", ".nxml", ".json"}
FIG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
TIF_EXTS = {".tif", ".tiff"}
BOOK_EXTS = {".xlsx", ".xls", ".csv", ".tsv", ".fcs"}
ZIP_TAIL_BYTES = 256 << 10
SKIP_EXTS = {".docx", ".doc", ".pptx", ".ppt", ".mp4", ".mov", ".avi", ".wmv", ".mkv", ".eps", ".txt", ".psd", ".ai"}


def make_session() -> requests.Session:
    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            pool_connections=32,
            pool_maxsize=32,
            max_retries=Retry(
                total=3,
                backoff_factor=0.4,
                status_forcelist=[429, 500, 502, 503, 504],
            ),
        ),
    )
    return s


def gcs_bucket(bucket_name: str):
    from google.auth.exceptions import DefaultCredentialsError
    from google.cloud import storage
    from google.oauth2.credentials import Credentials

    project = os.getenv("GCP_PROJECT") or "mbuffett-personal"
    try:
        client = storage.Client(project=project)
    except DefaultCredentialsError:
        def refresh(request, scopes):
            tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            return tok, datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=45)

        client = storage.Client(project=project, credentials=Credentials(None, refresh_handler=refresh))
    return client.bucket(bucket_name)


def list_article_objects(sess: requests.Session, pmcid: str, ver: str | int) -> list[tuple[str, int]]:
    prefix = f"{pmcid}.{ver}/"
    params: dict[str, Any] = {"list-type": 2, "prefix": prefix}
    objs: list[tuple[str, int]] = []
    while True:
        r = sess.get(S3_BASE, params=params, timeout=15)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for item in root.findall("{*}Contents"):
            k = item.findtext("{*}Key") or ""
            sz = int(item.findtext("{*}Size") or 0)
            objs.append((k, sz))
        tok = root.findtext("{*}NextContinuationToken")
        if not tok:
            break
        params["continuation-token"] = tok
    return objs


def zip_has_useful_members(sess: requests.Session, key: str, size: int) -> bool:
    if size <= ZIP_TAIL_BYTES:
        return True
    try:
        r = sess.get(
            S3_BASE + urllib.parse.quote(key),
            headers={"Range": f"bytes={size - ZIP_TAIL_BYTES}-{size - 1}"},
            timeout=(6, 15),
        )
        if r.status_code != 206:
            return False
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            names = zf.namelist()
        if len(names) > 5000:
            return False
        return any(Path(n).suffix.lower() in BOOK_EXTS | FIG_EXTS for n in names)
    except Exception:
        return False


def strip_pdf_rasters(pdf_bytes: bytes) -> bytes:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page in doc:
            for img in page.get_images(full=True):
                try:
                    page.delete_image(img[0])
                except Exception:
                    pass
        stripped = doc.tobytes(garbage=4, deflate=True)
        return stripped if len(stripped) < len(pdf_bytes) else pdf_bytes
    finally:
        doc.close()


Image.MAX_IMAGE_PIXELS = 40_000_000


def compress_tiff_lossless(tif_bytes: bytes) -> tuple[bytes, bool]:
    try:
        with Image.open(io.BytesIO(tif_bytes)) as im:
            if im.width * im.height > 40_000_000 or getattr(im, "n_frames", 1) > 1:
                return tif_bytes, False
            buf = io.BytesIO()
            im.save(buf, format="WEBP", lossless=True, quality=50, method=1)
            out = buf.getvalue()
            if out and len(out) < len(tif_bytes):
                return out, True
    except Exception:
        pass
    return tif_bytes, False


def pack_tar_zst(files: dict[str, bytes], level: int = 6) -> bytes:
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    cctx = zstd.ZstdCompressor(level=level)
    return cctx.compress(tar_buf.getvalue())


def mirror_one_paper(
    sess: requests.Session,
    pmcid: str,
    ver: str | int,
    *,
    max_file_bytes: int,
    strip_main_pdf_rasters: bool,
    include_supp_pdf: bool,
    split_supp_pdf: bool,
    zstd_level: int,
) -> dict[str, Any]:
    objs = list_article_objects(sess, pmcid, ver)
    raw_total_bytes = sum(sz for _, sz in objs)
    core_files: dict[str, bytes] = {}
    supp_pdf_files: dict[str, bytes] = {}
    mirror_meta: dict[str, Any] = {"pmcid": pmcid, "ver": str(ver), "transforms": {}, "skipped": []}

    has_separate_figures = any(Path(k).suffix.lower() in FIG_EXTS for k, _ in objs)
    main_pdf_rx = re.compile(rf"^{re.escape(pmcid)}(?:\.\d+)?\.pdf$", re.I)

    for key, sz in objs:
        name = key.split("/", 1)[-1]
        if not name or "/" in name:
            continue
        ext = Path(name).suffix.lower()
        if ext in SKIP_EXTS:
            mirror_meta["skipped"].append([name, sz, "non_forensic_ext"])
            continue
        if sz > max_file_bytes:
            mirror_meta["skipped"].append([name, sz, "over_max_file_bytes"])
            continue

        if ext in XML_EXTS | BOOK_EXTS | FIG_EXTS:
            data = sess.get(S3_BASE + urllib.parse.quote(key), timeout=(6, 30)).content
            if ext in TIF_EXTS:
                webp_bytes, converted = compress_tiff_lossless(data)
                if converted:
                    mirror_meta["transforms"][name + ".webp"] = {"orig_name": name, "orig_bytes": len(data), "kind": "lossless_webp"}
                    core_files[name + ".webp"] = webp_bytes
                else:
                    core_files[name] = data
            else:
                core_files[name] = data
        elif ext == ".zip":
            if not zip_has_useful_members(sess, key, sz):
                mirror_meta["skipped"].append([name, sz, "zip_no_forensic_assets"])
                continue
            zdata = sess.get(S3_BASE + urllib.parse.quote(key), timeout=(6, 30)).content
            try:
                with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                    extracted = 0
                    for idx, info in enumerate(zf.infolist()[:5000]):
                        if info.is_dir() or info.file_size > max_file_bytes:
                            continue
                        mpath = Path(info.filename)
                        mext = mpath.suffix.lower()
                        if mext not in BOOK_EXTS | FIG_EXTS:
                            continue
                        member_bytes = zf.read(info)
                        out_name = f"zip_{Path(name).stem[:25]}_{idx}_{mpath.name[-90:]}"
                        if mext in TIF_EXTS:
                            wb, conv = compress_tiff_lossless(member_bytes)
                            if conv:
                                core_files[out_name + ".webp"] = wb
                                mirror_meta["transforms"][out_name + ".webp"] = {"from_zip": name, "member": info.filename, "kind": "lossless_webp"}
                            else:
                                core_files[out_name] = member_bytes
                        else:
                            core_files[out_name] = member_bytes
                        extracted += 1
                        if extracted >= 40:
                            break
            except Exception:
                mirror_meta["skipped"].append([name, sz, "bad_zip"])
        elif ext == ".pdf":
            is_main = bool(main_pdf_rx.match(name))
            if is_main:
                pdata = sess.get(S3_BASE + urllib.parse.quote(key), timeout=(6, 30)).content
                if strip_main_pdf_rasters and has_separate_figures:
                    try:
                        stripped = strip_pdf_rasters(pdata)
                        if len(stripped) < len(pdata):
                            mirror_meta["transforms"][name] = {"orig_bytes": len(pdata), "kind": "rasters_stripped_vec_preserved"}
                            pdata = stripped
                    except Exception:
                        pass
                core_files[name] = pdata
            elif include_supp_pdf:
                pdata = sess.get(S3_BASE + urllib.parse.quote(key), timeout=(6, 30)).content
                if split_supp_pdf:
                    supp_pdf_files[name] = pdata
                else:
                    core_files[name] = pdata
            else:
                mirror_meta["skipped"].append([name, sz, "supp_pdf_excluded"])
        else:
            mirror_meta["skipped"].append([name, sz, "other_ext"])

    core_files["_mirror_meta.json"] = json.dumps(mirror_meta, separators=(",", ":")).encode("utf-8")
    core_blob = pack_tar_zst(core_files, level=zstd_level)
    supp_blob = pack_tar_zst(supp_pdf_files, level=zstd_level) if supp_pdf_files else b""

    return {
        "pmcid": pmcid,
        "ver": str(ver),
        "raw_total_bytes": raw_total_bytes,
        "core_blob": core_blob,
        "supp_blob": supp_blob,
        "n_core_files": len(core_files) - 1,
        "n_supp_pdfs": len(supp_pdf_files),
        "has_xml": any(n.endswith((".xml", ".nxml")) for n in core_files),
        "has_figures": any(Path(n).suffix.lower() in FIG_EXTS for n in core_files),
        "has_books": any(Path(n).suffix.lower() in BOOK_EXTS for n in core_files),
        "has_main_pdf": any(main_pdf_rx.match(n) for n in core_files),
        "has_supp_pdf": bool(supp_pdf_files) or any(n.endswith(".pdf") and not main_pdf_rx.match(n) for n in core_files),
    }


def load_shard_pmcids(
    duckdb_path: Path,
    shard_id: int,
    papers_per_shard: int,
    *,
    inventory_parquet: str | None = None,
) -> list[tuple[str, str]]:
    offset = shard_id * papers_per_shard
    if inventory_parquet:
        local_pq = Path(inventory_parquet)
        if inventory_parquet.startswith("gs://"):
            parsed = urllib.parse.urlparse(inventory_parquet)
            cache_pq = Path(tempfile.gettempdir()) / "pmc_mirror_inventory.parquet"
            if not cache_pq.is_file() or cache_pq.stat().st_size == 0:
                gcs_bucket(parsed.netloc).blob(parsed.path.lstrip("/")).download_to_filename(str(cache_pq))
            local_pq = cache_pq
        with duckdb.connect(":memory:") as db:
            rows = db.execute(
                "SELECT pmcid, ver FROM read_parquet(?) LIMIT ? OFFSET ?",
                [str(local_pq), papers_per_shard, offset],
            ).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]
    with duckdb.connect(str(duckdb_path), read_only=True) as db:
        rows = db.execute(
            """
            SELECT pmcid, ver
            FROM inventory
            ORDER BY pmcid
            LIMIT ? OFFSET ?
            """,
            [papers_per_shard, offset],
        ).fetchall()
    return [(str(r[0]), str(r[1])) for r in rows]


def process_shard(
    shard_id: int,
    *,
    duckdb_path: Path,
    inventory_parquet: str | None = None,
    papers_per_shard: int,
    bucket_name: str,
    prefix: str,
    supp_bucket_name: str | None,
    supp_prefix: str,
    workers: int,
    max_file_mb: int,
    strip_main_pdf_rasters: bool,
    include_supp_pdf: bool,
    split_supp_pdf: bool,
    zstd_level: int,
    dry_run: bool,
) -> dict[str, Any]:
    shard_tag = f"shard_{shard_id:06d}"
    idx_blob_name = f"{prefix.rstrip('/')}/index/{shard_tag}.parquet"
    core_blob_name = f"{prefix.rstrip('/')}/shards/{shard_tag}.bin"
    supp_blob_name = f"{supp_prefix.rstrip('/')}/{shard_tag}.bin"

    bkt = None if dry_run else gcs_bucket(bucket_name)
    if bkt is not None and bkt.blob(idx_blob_name).exists():
        return {"shard_id": shard_id, "skipped_existing": True}

    papers = load_shard_pmcids(duckdb_path, shard_id, papers_per_shard, inventory_parquet=inventory_parquet)
    if not papers:
        return {"shard_id": shard_id, "empty": True}

    t0 = time.monotonic()
    max_file_bytes = max_file_mb * (1 << 20)

    def fetch_worker(pair: tuple[str, str]):
        sess = make_session()
        try:
            return mirror_one_paper(
                sess,
                pair[0],
                pair[1],
                max_file_bytes=max_file_bytes,
                strip_main_pdf_rasters=strip_main_pdf_rasters,
                include_supp_pdf=include_supp_pdf,
                split_supp_pdf=split_supp_pdf,
                zstd_level=zstd_level,
            )
        except Exception as exc:
            return {"pmcid": pair[0], "ver": pair[1], "error": f"{type(exc).__name__}: {exc}"}
        finally:
            sess.close()

    import gc
    import threading
    from concurrent.futures import FIRST_COMPLETED, wait

    _pdf_lock = threading.Lock()
    orig_strip = strip_pdf_rasters

    def safe_strip(pdf_bytes: bytes) -> bytes:
        with _pdf_lock:
            return orig_strip(pdf_bytes)

    records = []
    raw_sum = 0
    core_sum = 0
    supp_sum = 0
    errors = 0

    globals()["strip_pdf_rasters"] = safe_strip
    try:
        with tempfile.TemporaryDirectory(prefix=f"pmc_{shard_tag}_") as td:
            td_path = Path(td)
            core_path = td_path / f"{shard_tag}.bin"
            supp_path = td_path / f"{shard_tag}_supp.bin"
            core_uri = f"gs://{bucket_name}/{core_blob_name}"
            supp_target_bucket = supp_bucket_name or bucket_name
            supp_uri = f"gs://{supp_target_bucket}/{supp_blob_name}"

            core_off = 0
            supp_off = 0
            max_in_flight = max(workers * 2, 16)
            paper_iter = iter(papers)

            with core_path.open("wb") as cf, supp_path.open("wb") as sf, ThreadPoolExecutor(max_workers=workers) as pool:
                pending = set()
                for _ in range(max_in_flight):
                    nxt = next(paper_iter, None)
                    if nxt is None:
                        break
                    pending.add(pool.submit(fetch_worker, nxt))

                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        item = fut.result()
                        if "error" in item:
                            errors += 1
                        else:
                            cb = item["core_blob"]
                            sb = item["supp_blob"]
                            cf.write(cb)
                            if sb:
                                sf.write(sb)
                            raw_sum += item["raw_total_bytes"]
                            core_sum += len(cb)
                            supp_sum += len(sb)
                            records.append(
                                {
                                    "pmcid": item["pmcid"],
                                    "ver": item["ver"],
                                    "core_uri": core_uri,
                                    "core_offset": core_off,
                                    "core_length": len(cb),
                                    "core_sha256": hashlib.sha256(cb).hexdigest(),
                                    "supp_uri": supp_uri if sb else "",
                                    "supp_offset": supp_off if sb else 0,
                                    "supp_length": len(sb),
                                    "raw_total_bytes": item["raw_total_bytes"],
                                    "n_core_files": item["n_core_files"],
                                    "n_supp_pdfs": item["n_supp_pdfs"],
                                    "has_xml": item["has_xml"],
                                    "has_figures": item["has_figures"],
                                    "has_books": item["has_books"],
                                    "has_main_pdf": item["has_main_pdf"],
                                    "has_supp_pdf": item["has_supp_pdf"],
                                }
                            )
                            core_off += len(cb)
                            if sb:
                                supp_off += len(sb)
                        nxt = next(paper_iter, None)
                        if nxt is not None:
                            pending.add(pool.submit(fetch_worker, nxt))

            if not dry_run and records:
                assert bkt is not None
                bkt.blob(core_blob_name).upload_from_filename(str(core_path), timeout=600)
                if supp_off > 0:
                    sbkt = gcs_bucket(supp_target_bucket)
                    sbkt.blob(supp_blob_name).upload_from_filename(str(supp_path), timeout=600)
                idx_path = td_path / f"{shard_tag}.parquet"
                pq.write_table(pa.Table.from_pylist(records), idx_path, compression="zstd")
                bkt.blob(idx_blob_name).upload_from_filename(str(idx_path), timeout=300)
    finally:
        globals()["strip_pdf_rasters"] = orig_strip
        gc.collect()

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "shard_id": shard_id,
        "papers": len(records),
        "errors": errors,
        "raw_mb": round(raw_sum / 1e6, 2),
        "core_mb": round(core_sum / 1e6, 2),
        "supp_mb": round(supp_sum / 1e6, 2),
        "compression_ratio": round(raw_sum / max(1, core_sum + supp_sum), 2),
        "elapsed_sec": elapsed,
        "papers_per_sec": round(len(records) / max(0.1, elapsed), 2),
        "dry_run": dry_run,
    }


def fetch_bundle_from_mirror(uri: str, offset: int, length: int, dest_dir: Path) -> list[Path]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "gs":
        raise ValueError(f"Unsupported mirror URI: {uri}")
    bkt = gcs_bucket(parsed.netloc)
    blob = bkt.blob(parsed.path.lstrip("/"))
    raw = blob.download_as_bytes(start=offset, end=offset + length - 1)
    dctx = zstd.ZstdDecompressor()
    tar_bytes = dctx.decompress(raw)
    out: list[Path] = []
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name or name == "_mirror_meta.json":
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            target = dest_dir / name
            target.write_bytes(src.read())
            out.append(target)
    return out


def sync_mirror_index_to_db(bucket_name: str, prefix: str) -> dict[str, int]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from audit_db import connect

    bkt = gcs_bucket(bucket_name)
    idx_prefix = f"{prefix.rstrip('/')}/index/"
    blobs = sorted(
        (b for b in bkt.list_blobs(prefix=idx_prefix) if b.name.endswith(".parquet")),
        key=lambda b: b.name,
    )
    updated_total = 0
    shards_synced = 0
    with tempfile.TemporaryDirectory(prefix="pmc_sync_") as td, connect() as conn:
        for blob in blobs:
            local_p = Path(td) / Path(blob.name).name
            blob.download_to_filename(str(local_p))
            rows = pq.read_table(local_p).to_pylist()
            if not rows:
                continue
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TEMP TABLE stage_mirror (
                        pmcid TEXT PRIMARY KEY,
                        core_uri TEXT,
                        core_offset BIGINT,
                        core_length BIGINT,
                        core_sha256 TEXT,
                        supp_uri TEXT,
                        supp_offset BIGINT,
                        supp_length BIGINT
                    ) ON COMMIT DROP
                    """
                )
                with cur.copy(
                    "COPY stage_mirror (pmcid, core_uri, core_offset, core_length, core_sha256, supp_uri, supp_offset, supp_length) FROM STDIN"
                ) as cp:
                    for r in rows:
                        cp.write_row(
                            (
                                r["pmcid"],
                                r["core_uri"],
                                int(r["core_offset"]),
                                int(r["core_length"]),
                                r["core_sha256"],
                                r["supp_uri"] or "",
                                int(r["supp_offset"] or 0),
                                int(r["supp_length"] or 0),
                            )
                        )
                cur.execute(
                    """
                    UPDATE grade_s_candidates c
                    SET impact_signals = COALESCE(c.impact_signals, '{}'::jsonb) || jsonb_strip_nulls(jsonb_build_object(
                        'mirror_core_uri', s.core_uri,
                        'mirror_core_offset', s.core_offset,
                        'mirror_core_length', s.core_length,
                        'mirror_core_sha256', s.core_sha256,
                        'mirror_supp_uri', NULLIF(s.supp_uri, ''),
                        'mirror_supp_offset', CASE WHEN s.supp_length > 0 THEN s.supp_offset ELSE NULL END,
                        'mirror_supp_length', CASE WHEN s.supp_length > 0 THEN s.supp_length ELSE NULL END
                    )),
                        updated_at = now()
                    FROM stage_mirror s
                    WHERE c.pmcid = s.pmcid
                      AND COALESCE(c.impact_signals->>'mirror_core_sha256', '') <> s.core_sha256
                    """
                )
                updated_total += cur.rowcount
            shards_synced += 1
    return {"shards_synced": shards_synced, "rows_updated": updated_total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duckdb", type=Path, default=DEFAULT_DUCKDB)
    ap.add_argument("--inventory-parquet", default=None, help="Local or gs:// path to sorted inventory.parquet")
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=1, help="Exclusive shard end index")
    ap.add_argument("--papers-per-shard", type=int, default=1000)
    ap.add_argument("--bucket", default="mbuffett-pmc-mirror-core")
    ap.add_argument("--prefix", default="pmc_mirror")
    ap.add_argument("--supp-bucket", default="mbuffett-pmc-mirror-supp", help="Optional separate Coldline bucket for supplementary PDFs")
    ap.add_argument("--supp-prefix", default="pmc_mirror/supp_shards")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-file-mb", type=int, default=25)
    ap.add_argument("--keep-main-pdf-rasters", action="store_true")
    ap.add_argument("--skip-supp-pdf", action="store_true")
    ap.add_argument("--inline-supp-pdf", action="store_true")
    ap.add_argument("--zstd-level", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cloud-run-task", action="store_true", help="Slice [shard-start, shard-end) by CLOUD_RUN_TASK_INDEX / CLOUD_RUN_TASK_COUNT")
    ap.add_argument("--sync-db", action="store_true", help="Sync uploaded mirror index Parquet manifests into grade_s_candidates.impact_signals")
    args = ap.parse_args()

    if args.sync_db:
        print(json.dumps(sync_mirror_index_to_db(args.bucket, args.prefix)), flush=True)
        return

    s_start, s_end = args.shard_start, args.shard_end
    if args.cloud_run_task:
        task_idx = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
        task_cnt = max(1, int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
        shard_ids = list(range(s_start + task_idx, s_end, task_cnt))
    else:
        shard_ids = list(range(s_start, s_end))

    for sid in shard_ids:
        res = process_shard(
            sid,
            duckdb_path=args.duckdb,
            inventory_parquet=args.inventory_parquet,
            papers_per_shard=args.papers_per_shard,
            bucket_name=args.bucket,
            prefix=args.prefix,
            supp_bucket_name=args.supp_bucket,
            supp_prefix=args.supp_prefix,
            workers=args.workers,
            max_file_mb=args.max_file_mb,
            strip_main_pdf_rasters=not args.keep_main_pdf_rasters,
            include_supp_pdf=not args.skip_supp_pdf,
            split_supp_pdf=not args.inline_supp_pdf,
            zstd_level=args.zstd_level,
            dry_run=args.dry_run,
        )
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
