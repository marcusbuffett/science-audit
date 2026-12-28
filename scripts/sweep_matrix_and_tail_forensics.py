from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing as mp
import os
import re
import struct
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

HEAT = "heatmap_single_sample_zscore_recovery"
FRACTION = "multi_endpoint_ordered_fraction_fingerprint"
REUSE = "interior_cohort_and_dose_mosaic_reuse"
SUMMARY = re.compile(
    r"(?<![a-z])(?:means?|avg|average[ds]?|sum|total|median|s\.?d|s\.?e\.?m|std(?:dev)?|interpolat\w*|imput\w*)(?![a-z])",
    re.IGNORECASE,
)
AXIS = re.compile(
    r"(?<![a-z])(?:ids?|index|times?|hours?|dates?|days?|weeks?|weights?|mass|age|baseline|reference|normalized?|ratio|offset|fold|log\d*|rank|counts?|number|dose|conc(?:entration)?|control|ctrl|vehicle|sham|bias|voltage|frequency|wavelength)(?![a-z])",
    re.IGNORECASE,
)


@dataclass(slots=True, eq=False)
class Vector:
    asset: str
    sheet: str
    row: int
    col: int
    header: str
    x: np.ndarray
    across: bool = False
    book: int | None = None

    def loc(self, offset=0):
        return {
            "asset": self.asset,
            "sheet": self.sheet,
            "row": self.row + (0 if self.across else offset),
            "col": self.col + (offset if self.across else 0),
            "header": self.header,
            "direction": "right" if self.across else "down",
        }

    def line(self):
        return self.row if self.across else self.col

    def start(self):
        return self.col if self.across else self.row

    def block(self):
        return self.asset, self.sheet, self.across, self.start(), len(self.x), self.book


@dataclass(slots=True, eq=False)
class Table:
    cols: list[Vector]
    x: np.ndarray

    def loc(self):
        return {
            **self.cols[0].loc(),
            "headers": [c.header for c in self.cols],
            "shape": list(self.x.shape),
        }


@lru_cache(100000)
def summary(label):
    return bool(SUMMARY.search(label))


def tables(vectors):
    for _, group in groupby(vectors, Vector.block):
        run = []
        for c in group:
            excluded = summary(c.header)
            if excluded or (run and c.line() != run[-1].line() + 1):
                if len(run) >= 3:
                    yield Table(run, np.array([v.x for v in run]).T)
                run = []
            if not excluded:
                run.append(c)
        if len(run) >= 3:
            yield Table(run, np.array([v.x for v in run]).T)


def recovery(x):
    m, n = x.shape
    if m < 20 or not 6 <= n <= 50:
        return
    if (np.abs(x) > math.sqrt(n)).sum(axis=1).min() > 1:
        return
    total = x.sum(axis=1, keepdims=True)
    t = x - total
    error = (x * x).sum(axis=1, keepdims=True) - x * x + t * t
    if (
        np.count_nonzero(
            (np.abs(error - n) <= 1e-4) | (np.abs(error - (n - 1)) <= 1e-4)
        )
        < 19
    ):
        return
    x, idx = np.unique(x, axis=0, return_index=True)
    if len(x) < 20:
        return
    t, total, error = t[idx], total[idx], error[idx]
    change = float(np.median(np.abs(total)))
    if change <= 0.01:
        return
    for target in (n - 1, n):
        residual = np.abs(error - target)
        counts = (residual <= 1e-4).sum(axis=0)
        j = int(counts.argmax())
        if counts[j] < 0.95 * len(x) or (counts >= 0.05 * len(x)).sum() != 1:
            continue
        if np.ptp(t[:, j]) < 1e-5:
            continue
        relation = None
        other = [i for i in range(n) if i != j]
        for a, b in [*combinations(other, 2), *((a, a) for a in other)]:
            close = np.abs(x[:, j] - (x[:, a] + x[:, b]) / 2) <= 1.00001e-5
            if close.mean() >= 0.9:
                relation = {
                    "kind": "clone" if a == b else "midpoint",
                    "indices": [a, b],
                    "count": int(close.sum()),
                }
                break
        return {
            "sample_index": j,
            "target": target,
            "rows": len(x),
            "fit_counts": counts.tolist(),
            "median_change": change,
            "relation": relation,
            "observed": x[:6, j].tolist(),
            "recovered": t[:6, j].tolist(),
            "residuals": residual[:6, j].tolist(),
        }


def heatmaps(blocks, direct):
    panels = defaultdict(list)
    for b in blocks:
        if 6 <= len(b.cols) <= 50:
            labels = tuple(c.header for c in b.cols)
            if direct and all(labels) and len(set(labels)) == len(labels):
                panels[b.cols[0].block()[:3], labels].append(b)
            elif result := recovery(b.x):
                yield dict(**result, panels=[b.loc()])
        if not direct and (result := recovery(b.x.T)):
            yield dict(**result, panels=[b.loc()], transposed=True)
    for group in panels.values():
        if len(group) > 1 and (
            result := recovery(np.concatenate([b.x for b in group]))
        ):
            yield dict(**result, panels=[b.loc() for b in group])
        else:
            for b in group:
                if result := recovery(b.x):
                    yield dict(**result, panels=[b.loc()])


@lru_cache(100000)
def group_name(header):
    if (
        not header
        or summary(header)
        or AXIS.search(header)
        or re.search(
            r"frametime|timestamp|onset|windowstop|minus2ll|increase|decrease|axis|\b(?:aic|bic|aicc)\b",
            header,
            re.IGNORECASE,
        )
        or not re.search("[a-zA-Z]", header)
    ):
        return ""
    return " ".join(header.casefold().split())


def separate(a, b):
    if (a.asset, a.sheet, a.book) != (b.asset, b.sheet, b.book):
        return True
    if a.across != b.across:
        return False
    if a.across and abs(a.row - b.row) > 1:
        return True
    return a.start() + len(a.x) < b.start() or b.start() + len(b.x) < a.start()


def fraction_pairs(cols):
    ends = np.cumsum([len(c.x) for c in cols])
    x = np.concatenate([c.x for c in cols])
    scaled = x * 1000
    q = np.rint(scaled)
    valid = (np.abs(scaled - q) <= 1e-5) & (np.abs(x) < 1e10)
    q = np.where(valid, q, 0).astype(np.int64)
    r = q % 1000
    good = r != 0
    seeds = good[:-3] & good[1:-2] & good[2:-1] & good[3:]
    for d in (1, 2, 3):
        seeds[ends[:-1] - d] = False
    i = np.flatnonzero(seeds)
    if len(i) < 2:
        return
    a, b, c, d = (r[i + k] for k in range(4))
    keep = (a != b) & (a != c) & (a != d) & (b != c) & (b != d) & (c != d)
    keys = (((a * 1000 + b) * 1000 + c) * 1000 + d)[keep]
    i = i[keep]
    order = np.argsort(keys)
    keys = keys[order]
    starts = np.flatnonzero(keys[:-1] == keys[1:])
    seen = set()
    quantized = {}

    def low_entropy(c, offset):
        if c not in quantized:
            residues = r[offset : offset + len(c.x)]
            quantized[c] = np.unique(residues).size < min(200, len(residues) * 0.25)
        return quantized[c]

    for s in starts:
        if s and keys[s - 1] == keys[s]:
            continue
        hits = i[order[s : np.searchsorted(keys, keys[s], side="right")]]
        if len(hits) > 64:
            continue
        for u, v in combinations(hits.tolist(), 2):
            ci, cj = ends.searchsorted([u, v], side="right")
            left, right = cols[ci], cols[cj]
            if group_name(left.header) == group_name(right.header):
                continue
            if group_name(left.header) > group_name(right.header):
                left, right, ci, cj, u, v = right, left, cj, ci, v, u
            lo, ro = int(ends[ci]) - len(left.x), int(ends[cj]) - len(right.x)
            if (u, v) in seen or low_entropy(left, lo) or low_entropy(right, ro):
                continue
            while (
                u > lo
                and v > ro
                and valid[u - 1]
                and valid[v - 1]
                and r[u - 1] == r[v - 1]
            ):
                u -= 1
                v -= 1
            n = 4
            while (
                u + n < ends[ci]
                and v + n < ends[cj]
                and valid[u + n]
                and valid[v + n]
                and r[u + n] == r[v + n]
            ):
                n += 1
            seen.update((u + k, v + k) for k in range(n - 3))
            shifts = (q[v : v + n] - q[u : u + n]) // 1000
            if left.across != right.across:
                continue
            if np.unique(shifts).size < 2 or np.count_nonzero(shifts) < 2:
                continue
            if any(
                np.ptp(np.diff(q[p : p + n])) == 0
                or np.count_nonzero(q[p : p + n] % 10) < 2
                for p in (u, v)
            ):
                continue
            yield left, right, u - lo, v - ro, n, shifts.tolist()


def fractions(vectors):
    counts = Counter(group_name(c.header) for c in vectors)
    names = {h for h, n in counts.items() if h and n >= 2}
    if len(names) < 2:
        return
    cols = [c for c in vectors if group_name(c.header) in names]
    matches = defaultdict(list)
    for pair in fraction_pairs(cols):
        a, b = pair[:2]
        matches[group_name(a.header), group_name(b.header)].append(pair)
    for labels, pairs in matches.items():
        if len(pairs) < 2:
            continue
        accepted = []
        fingerprints = set()
        for pair in sorted(pairs, key=lambda p: -p[4]):
            a, b, u, v, n, shifts = pair
            if a.block() == b.block() and u == v:
                difference = b.x - a.x
                if any(
                    c is not a
                    and c is not b
                    and c.block() == a.block()
                    and any(
                        np.mean(np.abs(difference - sign * c.x) <= 0.00100001) >= 0.95
                        for sign in (1, -1)
                    )
                    for c in vectors
                ):
                    accepted.clear()
                    break
            signature = tuple(np.rint(a.x[u : u + n] * 1000).astype(np.int64) % 1000)
            if signature in fingerprints:
                continue
            if any(
                not separate(a, p[0]) or not separate(b, p[1]) or shifts == p[-1]
                for p in accepted
            ):
                continue
            fingerprints.add(signature)
            accepted.append(pair)
        shifts = [s for p in accepted for s in p[-1]]
        if (
            len(accepted) >= 2
            and len(shifts) >= 10
            and np.count_nonzero(shifts) >= 8
            and len(set(shifts)) >= 4
            and not (
                math.gcd(*shifts) > 1
                and all(len(p[0].x) > 100 * p[4] for p in accepted)
            )
            and not any(
                all(
                    abs(r * d - round(r * d / 1000) * 1000) <= d / 2
                    for sig in fingerprints
                    for r in sig
                )
                for d in range(2, 21)
            )
        ):
            return {
                "headers": labels,
                "matches": len(shifts),
                "endpoints": [
                    {
                        "left": a.loc(u),
                        "right": b.loc(v),
                        "x": a.x[u : u + n].tolist(),
                        "y": b.x[v : v + n].tolist(),
                        "shifts": ds,
                    }
                    for a, b, u, v, n, ds in accepted
                ],
            }


def precise(x):
    y = np.abs(x)
    return (y > 0) & (
        (np.abs(y - np.round(y, 1)) > 1e-9)
        | ((y >= 10) & (y != np.rint(y)))
        | ((y >= 100) & (y % 10 != 0))
    )


def rich(x):
    return np.unique(x[precise(x)]).size >= 0.8 * x.size


def interior(a, b, i, j):
    x, y = a.x, b.x
    p = np.lexsort(x[:, i : i + 3].T)
    q = np.lexsort(y[:, j : j + 3].T)
    if not np.array_equal(x[p, i : i + 3], y[q, j : j + 3]):
        return
    if i and j and np.array_equal(x[p, i - 1], y[q, j - 1]):
        return
    w = 3
    while (
        i + w < x.shape[1]
        and j + w < y.shape[1]
        and np.array_equal(x[p, i + w], y[q, j + w])
    ):
        w += 1
    flanks = []
    for l, r in ((i - 1, j - 1), (i + w, j + w)):
        if 0 <= l < x.shape[1] and 0 <= r < y.shape[1]:
            diff = x[p, l] != y[q, r]
            if diff.mean() < 0.75:
                return
            flanks.append(
                {
                    "indices": [l, r],
                    "changed": int(diff.sum()),
                    "x": x[p[:6], l].tolist(),
                    "y": y[q[:6], r].tolist(),
                }
            )

    def cohort(table, start):
        names = [
            v.header.split(" | ")[0].strip().casefold()
            for v in table.cols[start : start + w]
        ]
        if start and len(set(names)) == 1 and " | " in table.cols[start - 1].header:
            names.insert(
                0, table.cols[start - 1].header.split(" | ")[0].strip().casefold()
            )
        return {name for name in names if name}

    first, second = cohort(a, i), cohort(b, j)
    if (
        not first - second
        or not second - first
        or any(AXIS.search(label) for label in first | second)
    ):
        return
    if len(flanks) != 2 or not rich(x[:, i : i + w]):
        return
    shared = {col.tobytes() for col in x[p].T} & {col.tobytes() for col in y[q].T}
    if len(shared) - w > max(1, 0.2 * min(x.shape[1], y.shape[1])):
        return
    aligned = zip(a.cols[i : i + w], b.cols[j : j + w])
    for ca, cb in aligned:
        la, lb = ca.header.casefold().strip(), cb.header.casefold().strip()
        if (
            la
            and lb
            and la != lb
            and (la in lb or lb in la)
            and min(len(la), len(lb)) >= 3
        ):
            return
        if (
            la
            and la == lb
            and len(first) > 1
            and not (" | " in a.cols[i - 1].header and " | " in b.cols[j - 1].header)
        ):
            return
    if any(
        re.search(
            r"ctrl|normalis|normaliz|\b(?:ci|control|ctr\d*|vehicle|sham|input|baseline|reference)\b",
            c.header,
            re.IGNORECASE,
        )
        for c in a.cols[i : i + w] + b.cols[j : j + w]
    ):
        return
    return {
        "kind": "interior",
        "left": a.loc(),
        "right": b.loc(),
        "indices": [i, j],
        "width": w,
        "permutation": q[np.argsort(p)].tolist(),
        "values": x[:6, i : i + w].tolist(),
        "flanks": flanks,
    }


def mosaic(a, b):
    x, y = a.x, b.x
    same = x == y
    count = int(same.sum())
    if count == x.size or count < max(12, x.size * 0.5):
        return
    if any(
        re.search(
            r"normali[sz]|baseline|reference|offset|\bci\b", c.header, re.IGNORECASE
        )
        for c in a.cols + b.cols
    ):
        return
    if any(
        re.search(r"[-−]\s*blank|blank\s*(subtr|correct)", c.sheet, re.IGNORECASE)
        for c in (a.cols[0], b.cols[0])
    ):
        return
    full_rows = same.all(axis=1)
    if (
        (~full_rows).sum() > 1
        and full_rows.any()
        and np.count_nonzero(np.diff(full_rows)) == 1
    ):
        return
    if (same.sum(axis=1) >= 3).sum() < 3:
        return
    d = y - x
    uniform = (np.abs(d) > 0.0008) & ~same
    starts = np.argwhere(uniform[:, 2:] & uniform[:, 1:-1] & uniform[:, :-2])
    if not len(starts):
        return
    common = np.unique(x[same & precise(x) & (x != np.rint(x))])
    if len(common) < 12:
        return
    best = None
    for row, start in starts.tolist():
        end = start + 3
        if np.std(d[row, start:end]) >= 1e-4:
            continue
        while end < x.shape[1] and np.std(d[row, start : end + 1]) < 1e-4:
            end += 1
        delta = d[row, start:end]
        source = x[row, start:end]
        if (
            np.unique(source[precise(source) & (source != np.rint(source))]).size < 3
            or np.unique(source).size < 0.8 * len(source)
            or np.unique(y[row, start:end]).size < 0.8 * len(source)
            or np.ptp(np.diff(source)) < 1e-8
            or delta.std() > 0.001 * abs(delta.mean())
            or abs(delta.mean()) < 1e-5 * np.median(np.abs(source))
            or not same[:, start:end].any()
            or abs(delta.mean()) <= 0.001 + 1e-12
            or np.ptp(x[row, start:end]) < 1e-4
        ):
            continue
        if best is None or (len(delta), abs(delta.mean())) > (
            len(best["x"]),
            abs(best["offset"]),
        ):
            best = {
                "row": row,
                "col": start,
                "offset": float(delta.mean()),
                "std": float(delta.std()),
                "x": x[row, start:end].tolist(),
                "y": y[row, start:end].tolist(),
            }
    if best:
        changed = ~full_rows
        if changed.sum() > 1 and np.all(d[changed].std(axis=1) < 1e-4):
            return
        return {
            "kind": "dose_mosaic",
            "left": a.loc(),
            "right": b.loc(),
            "exact": count,
            "distinct": len(common),
            "examples": common[:12].tolist(),
            "shift": best,
        }


def reuses(blocks):
    by_size = defaultdict(list)
    for b in blocks:
        if len(b.x) >= 4:
            by_size[len(b.x)].append(b)
    for n, group in by_size.items():
        if len(group) < 2:
            continue
        triples = defaultdict(list)
        shapes = defaultdict(list)
        for b in group:
            if not rich(b.x):
                continue
            mins = list(zip(b.x.min(axis=0).tolist(), b.x.max(axis=0).tolist()))
            for j in range(len(mins) - 2):
                key = tuple(mins[j : j + 3])
                for a, i in triples[key]:
                    if a is b or a.cols[0].across != b.cols[0].across:
                        continue
                    if result := interior(a, b, i, j):
                        yield result
                triples[key].append((b, j))
            if n >= 5:
                bucket = shapes[len(b.cols), b.cols[0].across]
                for a in bucket:
                    if result := mosaic(a, b):
                        yield result
                bucket.append(b)


def scan(paper, journal, vectors, direct=False):
    blocks = list(tables(vectors))
    results = {}
    with np.errstate(over="ignore", invalid="ignore"):
        if hit := next(heatmaps(blocks, direct), None):
            results[HEAT] = hit
        if hit := fractions(vectors):
            results[FRACTION] = hit
        if hit := next(reuses(blocks), None):
            results[REUSE] = hit
    return [
        dict(paper_id=paper, journal=journal, detector=k, **h)
        for k, h in results.items()
    ]


def numeric(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def sheet_vectors(asset, sheet, rows):
    cells = {}
    lines = defaultdict(list)
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row, 1):
            if value is None or value == "":
                continue
            x = numeric(value)
            if x is None:
                if isinstance(value, str) and not value.startswith("="):
                    cells[i, j] = value.strip()
            else:
                lines[False, j].append((i, x))
                lines[True, i].append((j, x))
    for (across, line), items in lines.items():
        for _, run in groupby(enumerate(items), lambda t: t[1][0] - t[0]):
            pairs = [p for _, p in run]
            if len(pairs) < 4:
                continue
            start = pairs[0][0]
            row, col = (line, start) if across else (start, line)
            x = np.array([p[1] for p in pairs])
            if not across:
                label = cells.get((row - 1, col), "")
                for r in range(row - 1, max(0, row - 5), -1):
                    if (h := cells.get((r, col))) and h != label:
                        label = h + " | " + label if label else h
                        break
                if np.all(np.diff(x) > 0) and (
                    not label or AXIS.search(label) or "μM" in label or "µM" in label
                ):
                    continue
            else:
                label = cells.get((row, col - 1), "")
                for r in range(row - 1, max(0, row - 5), -1):
                    starts = [k for k in range(col, col + len(x)) if (r, k) in cells]
                    if not starts:
                        continue
                    if 2 <= len(starts) <= len(x) // 4 and starts[0] == col:
                        label = ""
                        for l, u in zip(starts, starts[1:] + [col + len(x)]):
                            if u - l >= 4:
                                yield Vector(
                                    asset,
                                    sheet,
                                    row,
                                    l,
                                    cells[r, l],
                                    x[l - col : u - col],
                                    True,
                                )
                    break
            yield Vector(asset, sheet, row, col, label, x, across)


def read_book(asset, stream):
    import openpyxl

    if asset.lower().endswith((".csv", ".tsv")):
        with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
            yield from sheet_vectors(
                asset,
                "",
                csv.reader(
                    f, delimiter="\t" if asset.lower().endswith(".tsv") else ","
                ),
            )
    else:
        wb = openpyxl.load_workbook(stream, read_only=True, data_only=False)
        try:
            for ws in wb:
                yield from sheet_vectors(asset, ws.title, ws.values)
        finally:
            wb.close()


def paper_vectors(path):
    exts = (".xlsx", ".xlsm", ".csv", ".tsv")
    for file in sorted(path.rglob("*")):
        asset = str(file.relative_to(path))
        if file.name.startswith("~$") or not file.is_file():
            continue
        if file.suffix.lower() in exts:
            with file.open("rb") as stream:
                yield from read_book(asset, stream)
        elif file.suffix.lower() == ".zip":
            with ZipFile(file) as z:
                for name in z.namelist():
                    if name.lower().endswith(exts) and not name.startswith("__MACOSX/"):
                        yield from read_book(
                            asset + "!" + name, io.BytesIO(z.read(name))
                        )


def load(path, papers):
    global data, meta, labels, order, edges
    with (path / "columns.bin").open("rb") as f:
        magic, version, n, size = struct.unpack("<8sIIQ", f.read(24))
    if (magic, version) != (b"PRNGCORP", 1):
        raise ValueError("Unknown columns.bin format")
    index = np.memmap(
        path / "columns.bin", mode="r", dtype="<u8,<u4,<i8,<i4", offset=24, shape=n
    )
    data = np.memmap(
        path / "columns.bin", mode="r", dtype="<f8", offset=24 + 24 * n, shape=size
    )
    data = data.view(np.ndarray)
    fields = [
        "paper_id",
        "journal",
        "book_id",
        "asset",
        "sheet",
        "header",
        "start_row",
        "col_idx",
        "rust_col_idx",
    ]
    table = pq.read_table(
        path / "columns_meta.parquet",
        columns=fields,
        filters=[("paper_id", "in", papers)] if papers else None,
    )
    meta = {}
    labels = {}
    for key in fields:
        arr = table[key].combine_chunks()
        if key in fields[:6]:
            arr = arr.fill_null("").dictionary_encode()
            labels[key] = arr.dictionary.to_pylist()
            arr = arr.indices
        meta[key] = arr.to_numpy()
    if not papers and (
        len(table) != n or not np.array_equal(meta["rust_col_idx"], np.arange(n))
    ):
        raise ValueError("Misaligned corpus index")
    subset = index[meta["rust_col_idx"]] if papers else index
    meta["length"] = subset["f1"].astype(np.int32)
    meta["offset"] = subset["f0"].astype(np.int64)
    order = np.lexsort(
        tuple(
            meta[k]
            for k in ("col_idx", "length", "start_row", "sheet", "book_id", "paper_id")
        )
    )
    edges = (
        np.r_[0, np.flatnonzero(np.diff(meta["paper_id"][order])) + 1, len(order)]
        if len(order)
        else np.array([0])
    )


def scan_range(span):
    hits = []
    for p in range(*span):
        idx = order[edges[p] : edges[p + 1]]
        if len(idx) < 3:
            continue
        first = idx[0]
        paper = labels["paper_id"][meta["paper_id"][first]]
        journal = labels["journal"][meta["journal"][first]]
        vectors = [
            Vector(
                labels["asset"][asset],
                labels["sheet"][sheet],
                row,
                col,
                labels["header"][header],
                data[o : o + n],
                book=book,
            )
            for asset, sheet, row, col, header, o, n, book in zip(
                *(
                    meta[k][idx].tolist()
                    for k in (
                        "asset",
                        "sheet",
                        "start_row",
                        "col_idx",
                        "header",
                        "offset",
                        "length",
                        "book_id",
                    )
                )
            )
        ]
        hits.extend(scan(paper, journal, vectors))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--corpus",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data_tmp/cross_paper_450k/prng_corpus",
    )
    ap.add_argument("--paper-dir", type=Path)
    ap.add_argument("--paper-id", action="append")
    ap.add_argument("--journal", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 16))
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    start = time.monotonic()
    if args.paper_dir:
        if not args.paper_dir.is_dir():
            ap.error("Missing paper directory")
        vectors = sorted(
            paper_vectors(args.paper_dir), key=lambda v: (v.block(), v.line())
        )
        count, total = 1, len(vectors)
        hits = scan(
            (args.paper_id or [args.paper_dir.name])[0], args.journal, vectors, True
        )
    else:
        load(args.corpus, args.paper_id)
        count = min(len(edges) - 1, args.limit or len(edges) - 1)
        total = int(edges[count])
        print(
            f"{count} papers, {total} columns loaded in {time.monotonic() - start:.2f}s",
            file=sys.stderr,
            flush=True,
        )
        spans = [(i, min(i + 64, count)) for i in range(0, count, 64)]
        hits = []
        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, batch in enumerate(pool.imap_unordered(scan_range, spans), 1):
                hits.extend(batch)
                if i % 200 == 0:
                    print(
                        f"{i}/{len(spans)} batches, {len(hits)} hits, {time.monotonic() - start:.2f}s",
                        file=sys.stderr,
                        flush=True,
                    )
    hits.sort(key=lambda h: (h["paper_id"], h["detector"]))
    counts = Counter(h["detector"] for h in hits)
    report = {
        "papers": count,
        "columns": total,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "counts": {k: counts[k] for k in (HEAT, FRACTION, REUSE)},
        "unique_papers": len({h["paper_id"] for h in hits}),
    }
    report["hit_rate_percent"] = (
        100 * report["unique_papers"] / count if count else None
    )
    print(json.dumps(report), file=sys.stderr)
    output = json.dumps(dict(**report, hits=hits), ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
