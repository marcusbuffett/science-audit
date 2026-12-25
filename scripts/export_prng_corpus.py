#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

MAGIC = b"PRNGCORP"
VERSION = 1
MAX_LEN = 4096

_WORKER_CID_TO_ROW: dict[str, int] | None = None


def _init_worker(cid_to_row: dict[str, int]) -> None:
    global _WORKER_CID_TO_ROW
    _WORKER_CID_TO_ROW = cid_to_row


def _process_shard_batch(shard_paths: list[str]) -> tuple[list[int], list[int], bytes, int]:
    cid_to_row = _WORKER_CID_TO_ROW
    assert cid_to_row is not None
    kept_rows: list[int] = []
    kept_lens: list[int] = []
    chunks: list[bytes] = []
    skipped = 0
    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["col_id", "vals_f64"])
        cids = tbl["col_id"].to_pylist()
        vals_col = tbl["vals_f64"].combine_chunks()
        offsets = vals_col.offsets.to_numpy(zero_copy_only=False)
        flat = vals_col.values.to_numpy(zero_copy_only=False)
        for i, cid in enumerate(cids):
            mrow = cid_to_row.get(cid)
            if mrow is None:
                continue
            s = int(offsets[i])
            e = int(offsets[i + 1])
            n = e - s
            if n < 10:
                skipped += 1
                continue
            if n > MAX_LEN:
                e = s + MAX_LEN
                n = MAX_LEN
            arr = flat[s:e]
            if not np.all(np.isfinite(arr)):
                skipped += 1
                continue
            d = np.diff(arr)
            if np.all(d >= -1e-12) or np.all(d <= 1e-12):
                skipped += 1
                continue
            ptp = float(arr.max() - arr.min())
            if ptp <= 1e-15 or float(d.max() - d.min()) <= 1e-10 * ptp:
                skipped += 1
                continue
            # Fast unique check: only check full unique if first 32 has < 8 unique
            if len(np.unique(arr[: min(n, 32)])) < 8 and len(np.unique(arr)) < 8:
                skipped += 1
                continue
            kept_rows.append(mrow)
            kept_lens.append(n)
            chunks.append(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return kept_rows, kept_lens, b"".join(chunks), skipped


def export_corpus(index_dir: Path, shards_dir: Path, out_dir: Path, workers: int) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_tbl = pq.read_table(index_dir / "meta.parquet", columns=["book_id", "created_ts_sec"])
    book_ts: dict[str, int] = dict(
        zip(
            meta_tbl["book_id"].to_pylist(),
            (int(v or 0) for v in meta_tbl["created_ts_sec"].to_pylist()),
        )
    )
    del meta_tbl

    cols_tbl = pq.read_table(
        index_dir / "cols.parquet",
        columns=[
            "col_id",
            "book_id",
            "paper_id",
            "doi",
            "year",
            "journal",
            "asset",
            "sheet",
            "col_idx",
            "start_row",
            "end_row",
            "header",
            "window_tag",
            "length",
            "n_unique",
        ],
    )
    mask = pc.and_(
        pc.equal(cols_tbl["window_tag"], "full"),
        pc.and_(
            pc.greater_equal(cols_tbl["length"], 10),
            pc.greater_equal(cols_tbl["n_unique"], 8),
        ),
    )
    cols_tbl = cols_tbl.filter(mask)
    col_ids = cols_tbl["col_id"].to_pylist()
    col_id_to_row = {cid: i for i, cid in enumerate(col_ids)}
    book_ids = cols_tbl["book_id"].to_pylist()
    years = cols_tbl["year"].to_pylist()
    print(
        f"[export] loaded {len(col_ids):,} eligible full-col metadata rows in {time.time() - t0:.1f}s",
        flush=True,
    )

    shard_paths = sorted(glob.glob(str(shards_dir / "raw_vals" / "*.parquet")))
    batch_size = 32
    batches = [shard_paths[i : i + batch_size] for i in range(0, len(shard_paths), batch_size)]
    print(
        f"[export] streaming {len(shard_paths):,} raw_vals shards in {len(batches)} batches ({workers} workers)...",
        flush=True,
    )

    vals_tmp = out_dir / "vals.f64.tmp"
    seen: set[int] = set()
    kept_meta_rows: list[int] = []
    index_records = bytearray()
    vals_offset = 0
    total_skipped = 0

    with (
        open(vals_tmp, "wb", buffering=16 * 1024 * 1024) as fvals,
        ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(col_id_to_row,)
        ) as ex,
    ):
        for bi, (rows, lens, raw_bytes, sk) in enumerate(
            ex.map(_process_shard_batch, batches), 1
        ):
            total_skipped += sk
            pos = 0
            for mrow, n in zip(rows, lens):
                nbytes = n * 8
                if mrow not in seen:
                    seen.add(mrow)
                    kept_meta_rows.append(mrow)
                    ts = book_ts.get(book_ids[mrow], 0)
                    yr = int(years[mrow] or 0)
                    index_records.extend(struct.pack("<QIqi", vals_offset, n, ts, yr))
                    fvals.write(raw_bytes[pos : pos + nbytes])
                    vals_offset += n
                pos += nbytes
            if bi % 15 == 0 or bi == len(batches):
                print(
                    f"[export] batches {bi}/{len(batches)}: kept={len(kept_meta_rows):,} "
                    f"skipped={total_skipped:,} floats={vals_offset:,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    bin_path = out_dir / "columns.bin"
    n_cols = len(kept_meta_rows)
    with open(bin_path, "wb", buffering=16 * 1024 * 1024) as fout:
        fout.write(MAGIC)
        fout.write(struct.pack("<IIQ", VERSION, n_cols, vals_offset))
        fout.write(index_records)
        with open(vals_tmp, "rb") as fvals:
            while True:
                buf = fvals.read(16 * 1024 * 1024)
                if not buf:
                    break
                fout.write(buf)
    vals_tmp.unlink()

    kept_idx = pa.array(kept_meta_rows, type=pa.int64())
    kept_tbl = cols_tbl.take(kept_idx)
    ts_arr = pa.array([book_ts.get(book_ids[i], 0) for i in kept_meta_rows], type=pa.int64())
    kept_tbl = kept_tbl.append_column("created_ts_sec", ts_arr)
    kept_tbl = kept_tbl.append_column("rust_col_idx", pa.array(range(n_cols), type=pa.uint32()))
    pq.write_table(kept_tbl, out_dir / "columns_meta.parquet", compression="zstd")

    manifest = {
        "n_cols": n_cols,
        "total_floats": vals_offset,
        "bin_bytes": bin_path.stat().st_size,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[export] DONE: {json.dumps(manifest)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out_dir = args.out_dir or (args.work_dir / "prng_corpus")
    export_corpus(args.work_dir / "index", args.work_dir / "shards", out_dir, args.workers)


if __name__ == "__main__":
    main()
