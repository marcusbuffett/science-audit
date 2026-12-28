from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import re
import struct
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

FACTORS = (
    2 * math.pi,
    180 / math.pi,
    60,
    3600,
    273.15,
    1239.84,
    2.54,
    0.3937,
    1.8,
    24,
    86400,
)
DERIVED = re.compile(
    r"\b(?:time|date|index|timestamp|cumulative|cumsum|running total|elapsed|"
    r"usd|capex|opex|cost|msd|rmsd|rmsf|\w*lag\s*\d+|"
    r"z(?:[ _-]?scores?)?|standard(?:ized| deviation| error)|norm|scaled|adjusted|"
    r"standards?|relative units|normalization|enrichment|ratio|tpm|fpkm|rpkm|logfc|density|foldenrichment|richfactor|counts?|scores?|"
    r"simulat\w*|theor\w*|calculat\w*|normalized|normalised|fitted|control|inset)\b",
    re.IGNORECASE,
)


SIGNAL = re.compile(
    r"potential|voltage|current|intensity|signal|stress|absorbance|transmittance|"
    r"pressure|force|amplitude|fluorescence|power|strain|capacity|resistance|conductivity|"
    r"\b(?:volts?|mv|ma|mau|gpa|mpa|kpa)\b",
    re.IGNORECASE,
)


def conversion(a):
    a = abs(a)
    if not a:
        return True
    return any(
        math.isclose(a, f, rel_tol=1e-5)
        for f in (10 ** round(math.log10(a)), *FACTORS, *(1 / f for f in FACTORS))
    )


def fit(x, y):
    if not np.ptp(x) or not np.ptp(y):
        return None
    u = x - x.mean()
    v = y - y.mean()
    if not (xx := u @ u) or not (yy := v @ v):
        return None
    a = float((u @ v) / xx)
    b = float(y.mean() - a * x.mean())
    return (
        a,
        b,
        float((u @ v) / (np.sqrt(xx) * np.sqrt(yy))),
        float(abs(y - (a * x + b)).max()),
    )


def diversity(d, scale):
    return int(1 + np.count_nonzero(np.diff(np.sort(d)) > scale * 1e-12))


def increment(x):
    scale = float(np.max(abs(x)))
    floor = scale * 1e-12
    q = 10.0 ** math.floor(math.log10(scale))
    while q > floor:
        if np.max(abs(x - np.rint(x / q) * q)) <= scale * 1e-14:
            return q
        q /= 10
    return floor


def signal_lags(columns):
    if len(columns) < 2:
        return
    ends = np.cumsum([len(x) for x in columns])
    d = np.diff(np.concatenate(columns))
    d[ends[:-1] - 1] = 0
    pos = np.flatnonzero(d)
    if len(pos) < 64:
        return
    packed = np.packbits(d[pos] > 0)
    words = np.lib.stride_tricks.sliding_window_view(packed, 5)
    high = words[:, :4].view(">u4").ravel().astype(np.uint32)
    low = words[:, 4].astype(np.uint32)
    indices, keys = [], []
    for shift in range(8):
        code = (high << shift) | (low >> (8 - shift))
        keep = np.flatnonzero(((code * np.uint32(2654435761)) >> 28) == 7)
        indices.append(keep * 8 + shift)
        keys.append(code[keep])
    keys = np.concatenate(keys)
    offsets = np.concatenate(indices)
    complete = offsets + 31 < len(pos)
    keys, offsets = keys[complete], offsets[complete]
    order = keys.argsort(kind="stable")
    boundaries = np.flatnonzero(np.diff(keys[order])) + 1
    sizes = np.diff(np.r_[0, boundaries, len(keys)])
    starts = np.r_[0, boundaries]
    offsets = offsets[order]
    points = pos[offsets]
    source = np.searchsorted(ends, points, side="right")
    valid = pos[offsets + 31] < ends[source]
    local = points - np.r_[0, ends[:-1]][source]
    votes = Counter()
    for distance in range(1, min(12, int(sizes.max()))):
        left = starts[(sizes > distance) & (sizes <= 12)]
        right = left + distance
        good = valid[left] & valid[right] & (source[left] != source[right])
        left, right = left[good], right[good]
        reverse = source[left] > source[right]
        left[reverse], right[reverse] = right[reverse], left[reverse]
        votes.update(
            zip(
                source[left].tolist(),
                source[right].tolist(),
                (local[right] - local[left]).tolist(),
            )
        )
    seen = Counter()
    for (i, j, lag), count in votes.most_common():
        if count < 3:
            break
        if seen[i, j] < 3:
            seen[i, j] += 1
            yield i, j, lag


def signal_spans(x, y, lag):
    i, j = max(0, -lag), max(0, lag)
    n = min(len(x) - i, len(y) - j)
    if n < 1000:
        return []
    x, y = x[i : i + n], y[j : j + n]
    if np.array_equal(x, y):
        return []
    starts = np.arange(0, n - 255, 128)
    if starts[-1] != n - 256:
        starts = np.append(starts, n - 256)
    blocks = [np.lib.stride_tricks.sliding_window_view(z, 256)[starts] for z in (x, y)]
    u, v = [z - z.mean(axis=1, keepdims=True) for z in blocks]
    xy = np.einsum("ij,ij->i", u, v)
    xx = np.einsum("ij,ij->i", u, u)
    yy = np.einsum("ij,ij->i", v, v)
    good = xy > 0.999 * np.sqrt(xx) * np.sqrt(yy)
    if not good.any():
        return []
    qx, qy = increment(x), increment(y)
    runs = []
    for start in starts[good].tolist():
        end = start + 256
        model = fit(x[start:end], y[start:end])
        if not model:
            continue
        a, b, r, err = model
        tol = qy + abs(a) * qx
        if r < 0.999 or err > tol:
            continue
        if (
            runs
            and start <= runs[-1][1]
            and math.isclose(a, runs[-1][2], rel_tol=0.005)
            and abs(b - runs[-1][3]) <= 2 * tol
        ):
            runs[-1][1] = end
        else:
            runs.append([start, end, a, b])
    spans = []
    for start, end, a, b in runs:
        if end - start < 384:
            continue
        tol = qy + abs(a) * qx
        left, right = max(0, start - 256), min(n, end + 256)
        outside = (
            np.flatnonzero(abs(y[left:right] - (a * x[left:right] + b)) > tol) + left
        )
        start = int(outside[outside < start].max(initial=left - 1)) + 1
        end = int(outside[outside >= end].min(initial=right))
        if spans:
            start = max(start, spans[-1]["x_start"] - i + spans[-1]["n"])
        if end - start < 500:
            continue
        u, v = x[start:end], y[start:end]
        model = fit(u, v)
        if not model:
            continue
        a, b, _, err = model
        if conversion(a) or abs(a - 1) < 1e-4 or err > qy + abs(a) * qx:
            continue
        dx, dy = np.diff(u), np.diff(v)
        mask = (u[:-1] * u[1:] >= 0) & (v[:-1] * v[1:] >= 0)
        for z in (dx, dy):
            mask &= abs(z) <= np.quantile(abs(z), 0.95)
        dx, dy = dx[mask], dy[mask]
        if (
            len(dx) < 100
            or min(diversity(dx, np.ptp(u)), diversity(dy, np.ptp(v))) < 30
        ):
            continue
        if not (dx.min() < 0 < dx.max() and dy.min() < 0 < dy.max()):
            continue
        r = float(np.corrcoef(dx, dy)[0, 1])
        if r > 0.999:
            spans.append(
                {
                    "x_start": i + start,
                    "y_start": j + start,
                    "n": end - start,
                    "a": a,
                    "b": b,
                    "r": r,
                    "max_error": err,
                }
            )
    piecewise = any(
        max(s["a"], t["a"]) > 1.1 * min(s["a"], t["a"])
        for s, t in combinations(spans, 2)
    )
    if piecewise:
        return spans
    return [s for s in spans if s["n"] >= 1000 and abs(s["a"] - 1) >= 0.05]


def axis_steps(x):
    d = np.diff(x)
    if not (np.all(d > 0) or np.all(d < 0)):
        return 0
    if len(x) < 100 or np.all(x == np.rint(x)) or d.std() <= 1e-6 * abs(d).mean():
        return 0
    if abs(x.mean()) < 1e-7 and min(abs(x.std(ddof=k) - 1) for k in (0, 1)) < 1e-6:
        return 0
    if np.all((x > 20000) & (x < 80000)) and np.allclose(
        x * 86400, np.rint(x * 86400), atol=1e-6, rtol=0
    ):
        return 0
    return diversity(d, np.max(abs(x)))


def lattice(x):
    d = abs(np.diff(x))
    steps = np.sort(d)
    gaps = np.diff(steps)
    gaps = gaps[gaps > np.max(abs(x)) * 1e-12]
    if not len(gaps):
        return None
    q = float(gaps.min())
    multiples = np.rint(d / q)
    if np.min(multiples) < 1:
        return None
    q = float((multiples @ d) / (multiples @ multiples))
    error = float(np.max(abs(d / q - multiples)))
    factor = q / 10 ** round(math.log10(q))
    if (
        error < 1e-7
        and abs(factor - 1) >= 0.02
        and not conversion(factor)
        and np.max(abs(d - np.round(d, 3))) > 1e-10
    ):
        return {"quantum": q, "scale": factor, "max_lattice_error": error, "n": len(x)}
    return None


def axis_windows(x):
    base = x[:-99]
    return np.column_stack(
        [(x[k : k + len(base)] - base) / (x[99:] - base) for k in (49, 23, 73, 7, 91)]
    )


def axis_match(x, y, min_steps):
    u, v = axis_windows(x), axis_windows(y)
    order = u[:, 0].argsort()
    ranks = u[order, 0]
    lo, hi = np.searchsorted(ranks, [v[:, 0] - 3e-7, v[:, 0] + 3e-7])
    matched = defaultdict(list)
    for j in np.flatnonzero((hi > lo) & (hi - lo <= 128)):
        candidates = order[lo[j] : hi[j]]
        for i in candidates[np.max(abs(u[candidates] - v[j]), axis=1) < 3e-7]:
            matched[int(j - i)].append(int(i))
    for lag, starts in matched.items():
        for run in np.split(starts, np.flatnonzero(np.diff(starts) > 1) + 1):
            i = int(run[0])
            j = i + lag
            n = int(run[-1]) - i + 100
            left, right = x[i : i + n], y[j : j + n]
            model = fit(left, right)
            if not model:
                continue
            a, b, r, err = model
            if abs(a - 1) < 0.02 or abs(b) <= 0.01 * abs(right).mean() or conversion(a):
                continue
            tol = (
                1e-7
                if any(np.array_equal(z, z.astype(np.float32)) for z in (left, right))
                else 1e-8
            )
            if (
                err < tol * np.ptp(right)
                and min(axis_steps(left), axis_steps(right)) >= min_steps
            ):
                yield {
                    "x_start": i,
                    "y_start": j,
                    "n": n,
                    "a": a,
                    "b": b,
                    "r": r,
                    "max_error": err,
                }


def scan(paper, signals, axes, meta, min_steps=10):
    hits = []
    keys = list(signals)
    for i, j, lag in signal_lags(list(signals.values())):
        first, second = keys[i], keys[j]
        x, y = meta(first), meta(second)
        if any(
            DERIVED.search(m["header"] or "")
            or re.search(
                r"\bx[ -]?axis\b|norm(?:ali[sz]|to)|z[ _-]?score|simulat|\binset\b",
                f"{m.get('sheet', '')} {m['header'] or ''}",
                re.IGNORECASE,
            )
            for m in (x, y)
        ):
            continue
        spans = signal_spans(signals[first], signals[second], lag)
        if not spans:
            continue
        kinds = [set(SIGNAL.findall((m["header"] or "").lower())) for m in (x, y)]
        gains = [s["a"] for s in spans]
        if kinds[0] and kinds[1] and kinds[0].isdisjoint(kinds[1]):
            continue
        same_sheet = (x.get("asset"), x.get("sheet")) == (
            y.get("asset"),
            y.get("sheet"),
        )
        aligned = not lag or (
            same_sheet and lag == x.get("start_row", 0) - y.get("start_row", 0)
        )
        proportional = all(
            abs(span["b"]) <= max(1e-12, span["max_error"] * 2) for span in spans
        )
        if (
            aligned
            and not (kinds[0] & kinds[1])
            and (max(gains) <= 1.1 * min(gains) or (same_sheet and proportional))
        ):
            continue
        hits.append(
            {
                "paper_id": paper,
                "detector": 2554,
                "x": x,
                "y": y,
                "lag": lag,
                "spans": spans,
            }
        )
    eligible = []
    for key, values in axes.items():
        steps = axis_steps(values)
        if steps >= min_steps and not DERIVED.search(meta(key)["header"] or ""):
            eligible.append((key, values))
    for (first, u), (second, v) in combinations(
        sorted(eligible, key=lambda pair: -len(pair[1])), 2
    ):
        for span in axis_match(u, v, min_steps):
            hits.append(
                {
                    "paper_id": paper,
                    "detector": 348,
                    "x": meta(first),
                    "y": meta(second),
                    "spans": [span],
                }
            )
    return hits


def sweep(bounds):
    signals, axes = {}, {}
    lo, hi = bounds
    for key in order[lo:hi]:
        start = int(index["offset"][key])
        n = int(index["n"][key])
        x = values[start : start + n]
        if (x[0] < x[1] < x[2] and x[0] < x[-1] and np.all(x[1:] > x[:-1])) or (
            x[0] > x[1] > x[2] and x[0] > x[-1] and np.all(x[1:] < x[:-1])
        ):
            axes[key] = x
            continue
        if n >= 1000:
            signals[key] = x

    def meta(key):
        return {k: metadata[k][int(key)].as_py() for k in fields}

    paper = paper_ids[codes[order[lo]]]
    return len(signals), len(axes), scan(paper, signals, axes, meta)


def corpus(args):
    global index, values, metadata, order, fields, codes, paper_ids
    import pyarrow.parquet as pq

    path = args.corpus / "columns.bin"
    with path.open("rb") as f:
        magic, version, n, total = struct.unpack("<8sIIQ", f.read(24))
    if magic != b"PRNGCORP" or version != 1:
        raise ValueError("Unknown binary corpus format")
    dtype = np.dtype([("offset", "<u8"), ("n", "<u4"), ("ts", "<i8"), ("year", "<i4")])
    index = np.memmap(path, dtype=dtype, mode="r", offset=24, shape=(n,))
    values = np.memmap(
        path, dtype="<f8", mode="r", offset=24 + n * dtype.itemsize, shape=(total,)
    )
    fields = [
        "journal",
        "asset",
        "sheet",
        "header",
        "col_idx",
        "start_row",
        "rust_col_idx",
    ]
    metadata = pq.read_table(
        args.corpus / "columns_meta.parquet", columns=["paper_id", *fields]
    )
    if not np.array_equal(
        metadata["rust_col_idx"].to_numpy(), np.arange(n, dtype=np.uint32)
    ):
        raise ValueError("Metadata is out of order")
    labels = metadata["paper_id"].combine_chunks().dictionary_encode()
    codes, paper_ids = labels.indices.to_numpy(), labels.dictionary.to_pylist()
    keep = index["n"] >= 100
    if args.paper:
        keep &= codes == paper_ids.index(args.paper)
    order = np.flatnonzero(keep)
    order = order[codes[order].argsort(kind="stable")]
    limits = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1, len(order)]
    summary = {
        "papers": 1 if args.paper else len(paper_ids),
        "columns": int(np.sum(codes == paper_ids.index(args.paper)))
        if args.paper
        else n,
        "length_100": len(order),
        "signals": 0,
        "monotonic": 0,
    }
    hits = []
    if len(order):
        with mp.get_context("fork").Pool(args.workers) as pool:
            for count, (ns, na, found) in enumerate(
                pool.imap(sweep, pairwise(limits), chunksize=48), 1
            ):
                if count % 10000 == 0:
                    print(count, len(hits), file=sys.stderr, flush=True)
                summary["signals"] += ns
                summary["monotonic"] += na
                hits.extend(found)
    return summary, hits


def sheets(path):
    if path.suffix.lower() == ".xlsx":
        import openpyxl

        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book:
                if sheet.max_row is None or sheet.max_row >= 100:
                    yield sheet.title, sheet.iter_rows(values_only=True)
        finally:
            book.close()
    else:
        with path.open(encoding="utf-8-sig", errors="replace") as f:
            yield (
                "",
                csv.reader(f, delimiter="," if path.suffix.lower() == ".csv" else "\t"),
            )


def directory(args):
    signals, axes, info = {}, {}, {}
    for path in sorted(args.paper_dir.rglob("*")):
        if path.suffix.lower() not in {".xlsx", ".txt", ".tsv", ".csv"}:
            continue
        for sheet, rows in sheets(path):
            columns = defaultdict(list)
            labels = {}
            for row, cells in enumerate(rows, 1):
                for col, cell in enumerate(cells, 1):
                    try:
                        number = float(cell)
                    except (TypeError, ValueError):
                        if isinstance(cell, str) and cell.strip() and not columns[col]:
                            labels[col] = cell.strip()
                        continue
                    if math.isfinite(number):
                        columns[col].append((row, number))
            for col, entries in columns.items():
                if len(entries) < 100:
                    continue
                data = np.asarray(entries)
                for run in np.split(data, np.flatnonzero(np.diff(data[:, 0]) != 1) + 1):
                    if len(run) < 100:
                        continue
                    x = run[:, 1].copy()
                    key = len(info)
                    info[key] = {
                        "asset": path.name,
                        "sheet": sheet,
                        "header": labels.get(col, ""),
                        "col_idx": col,
                        "start_row": int(run[0, 0]),
                    }
                    d = np.diff(x)
                    if np.all(d > 0) or np.all(d < 0):
                        axes[key] = x
                    elif len(x) >= 1000 and d.min() < 0 < d.max():
                        signals[key] = x
    summary = {
        "papers": 1,
        "length_100": len(info),
        "signals": len(signals),
        "monotonic": len(axes),
    }
    summary["lattice_diagnostics"] = [
        {"column": info[k], **result}
        for k, x in axes.items()
        if axis_steps(x) >= args.min_steps and (result := lattice(x))
    ]
    return summary, scan(
        args.paper or args.paper_dir.name, signals, axes, info.get, args.min_steps
    )


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Shadow scan a PRNGCORP export or one source directory. JSON to stdout. Lag and sample offsets are zero-based. For overlapping samples y[i+lag] = a*x[i]+b."
    )
    parser.add_argument(
        "--corpus", type=Path, default=Path("data_tmp/cross_paper_450k/prng_corpus")
    )
    parser.add_argument("--paper")
    parser.add_argument("--paper-dir", type=Path)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument(
        "--min-steps",
        type=int,
        default=10,
        help="Source replay diagnostic only. Lower values relax the 10-step axis guard.",
    )
    args = parser.parse_args()
    if args.min_steps != 10 and not args.paper_dir:
        parser.error("Step diversity override only available for source diagnostics")
    summary, hits = directory(args) if args.paper_dir else corpus(args)
    summary["min_steps"] = args.min_steps
    for detector in (2554, 348):
        found = [h for h in hits if h["detector"] == detector]
        papers = len({h["paper_id"] for h in found})
        summary[str(detector)] = {
            "hits": len(found),
            "papers": papers,
            "percent": 100 * papers / summary["papers"],
        }
    summary["seconds"] = round(time.perf_counter() - start, 3)
    print(json.dumps(summary), file=sys.stderr)
    print(json.dumps({"summary": summary, "hits": hits}, allow_nan=False))


if __name__ == "__main__":
    main()
