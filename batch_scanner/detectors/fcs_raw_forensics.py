from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
from itertools import combinations
from pathlib import Path

import numpy as np

MIB = 1 << 20
V17_RULES = {"fcs_raw_forensics"}


def matching_blocks(arrays, size):
    anchors = defaultdict(list)
    half = size // 2
    for key, rows in arrays.items():
        if len(rows) < size:
            continue
        bits = rows.astype("<f8", copy=False).reshape(len(rows), -1).view("<u8")
        mixed = (bits ^ (bits >> 29)) * np.uint64(0x9E3779B97F4A7C15)
        sums = np.cumsum(mixed.sum(axis=1), dtype=np.uint64)
        windows = sums[half - 1 :].copy()
        windows[1:] -= sums[:-half]
        seen = set()
        for j, value in enumerate(windows.tolist()):
            for other, i in anchors.get((bits.shape[1], value), ()):
                if other in seen:
                    continue
                prev = arrays[other]
                if not np.array_equal(prev[i : i + half], rows[j : j + half]):
                    continue
                a, b, n = i, j, half
                while a and b and np.array_equal(prev[a - 1], rows[b - 1]):
                    a -= 1
                    b -= 1
                    n += 1
                while a + n < len(prev) and b + n < len(rows) and np.array_equal(prev[a + n], rows[b + n]):
                    n += 1
                if n >= size and len(np.unique(rows[b : b + n], axis=0)) >= 10:
                    seen.add(other)
                    yield other, key, a, b, n
        for i in range(0, len(windows), half):
            if np.any(rows[i : i + half] != rows[i]):
                anchors[bits.shape[1], int(windows[i])].append((key, i))


@dataclass
class Tube:
    name: str
    meta: dict
    events: np.ndarray
    digest: str

    def timestamp(self, field):
        date = self.meta.get("$DATE", "")
        clock = self.meta.get(field, "")
        for fmt in ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d"):
            try:
                base = datetime.strptime(date, fmt)
                parts = re.fullmatch(r"(\d{1,2}):(\d\d):(\d\d)(?:[.:](\d+))?", clock)
                if parts:
                    h, m, s, fraction = parts.groups()
                    return base.replace(
                        hour=int(h),
                        minute=int(m),
                        second=int(s),
                        microsecond=int(((fraction or "") + "000000")[:6]),
                    )
            except ValueError:
                continue

    @cached_property
    def interval(self):
        start, end = self.timestamp("$BTIM"), self.timestamp("$ETIM")
        if start and end and end < start:
            end += timedelta(days=1)
        return start, end

    @cached_property
    def day(self):
        for label in (self.name, self.meta.get("$FIL", "")):
            match = re.search(r"(?i)(?<![a-z])day[ _-]*(\d{1,5})(?![a-z0-9])", label)
            if match:
                return int(match[1]), (label[: match.start()] + label[match.end() :]).casefold()

    @cached_property
    def evidence(self):
        fields = ("$FIL", "$CYT", "$CYTSN", "$DATE", "$BTIM", "$ETIM", "$TOT", "$PAR", "$DATATYPE")
        return {
            "file": self.name,
            "data_sha256": self.digest,
            **{k: self.meta[k] for k in fields if k in self.meta},
        }


def parse_fcs(data, name):
    if len(data) < 58 or data[:6] not in (b"FCS2.0", b"FCS3.0", b"FCS3.1"):
        raise ValueError("invalid FCS header")
    start, end, first, last = (int(data[i : i + 8].strip() or 0) for i in range(10, 42, 8))
    if not 58 <= start < end < len(data) or end - start > 4 * MIB:
        raise ValueError("invalid TEXT bounds")
    text = data[start : end + 1].decode("latin1")
    delim = text[0]
    fields = text[1:].removesuffix(delim).split(delim)
    meta = {}
    i = 0
    while i < len(fields) - 1:
        key, val = fields[i : i + 2]
        i += 2
        while i + 1 < len(fields) and not fields[i]:
            val += delim + fields[i + 1]
            i += 2
        meta[key.strip().upper()] = val.strip()
    first = first or int(meta["$BEGINDATA"])
    last = last or int(meta["$ENDDATA"])
    total, count = int(meta["$TOT"]), int(meta["$PAR"])
    if not end < first <= last < len(data) or not 1 <= count <= 1024 or total <= 0:
        raise ValueError("invalid DATA bounds or event dimensions")
    if meta.get("$MODE", "L").upper() != "L":
        raise ValueError("expected list mode")
    order = meta["$BYTEORD"].replace(" ", "")
    endian = {"1,2": "<", "1,2,3,4": "<", "4,3,2,1": ">", "2,1": ">"}[order]
    kind = meta["$DATATYPE"].upper()
    types = {("F", 32): "f4", ("D", 64): "f8", ("I", 16): "u2", ("I", 32): "u4"}
    dtypes = [endian + types[kind, int(meta[f"$P{p}B"])] for p in range(1, count + 1)]
    stride = sum(np.dtype(t).itemsize for t in dtypes)
    raw = memoryview(data)[first : last + 1]
    if len(raw) != stride * total:
        raise ValueError("DATA length disagrees with event dimensions")
    sample = min(50000, total)
    if len(set(dtypes)) == 1:
        events = np.frombuffer(raw, dtypes[0], sample * count).reshape(sample, count).copy()
    else:
        table = np.frombuffer(raw, np.dtype([(str(i), t) for i, t in enumerate(dtypes)]), sample)
        events = np.column_stack([table[c] for c in table.dtype.names])
    return Tube(name, meta, events, hashlib.sha256(raw).hexdigest())


def fcs_hits(tubes):
    for x, y in combinations(tubes, 2):
        pair = {"tubes": [x.evidence, y.evidence]}
        if x.digest == y.digest:
            yield dict(pair, subrule="identical_data")
            continue
        (a, c), (b, d) = x.interval, y.interval
        if not a or not b:
            continue
        serial = x.meta.get("$CYTSN", "").casefold()
        if (
            c
            and d
            and serial not in ("", "unknown", "n/a", "0", "none")
            and serial == y.meta.get("$CYTSN", "").casefold()
        ):
            overlap = (min(c, d) - max(a, b)).total_seconds()
            if overlap > 0:
                yield dict(pair, subrule="overlapping_acquisition", overlap_seconds=overlap)
        dx, dy = x.day, y.day
        if dx and dy and dx[1] == dy[1] and dx[0] != dy[0]:
            delta = ((b - a) if dx[0] < dy[0] else (a - b)).total_seconds()
            if delta <= 600:
                yield dict(
                    pair,
                    subrule="day_label_timing",
                    days=[dx[0], dy[0]],
                    elapsed_seconds=delta,
                )
    unique = {}
    for tube in tubes:
        if tube.events.shape[1] >= 2:
            unique.setdefault(tube.digest, tube)
    arrays = {digest: t.events for digest, t in unique.items()}
    for i, j, a, b, n in matching_blocks(arrays, 500):
        x, y = unique[i], unique[j]
        yield {
            "subrule": "shared_events",
            "tubes": [x.evidence, y.evidence],
            "first_events_1_based": [a + 1, b + 1],
            "events": n,
        }


def scan_paper(fcs_paths, *, max_files=24, max_bytes=20 * MIB):
    tubes = []
    for p in list(fcs_paths)[:max_files]:
        path = Path(p)
        try:
            if path.stat().st_size > max_bytes:
                continue
            tubes.append(parse_fcs(path.read_bytes(), path.name))
        except Exception:
            continue
    if len(tubes) < 2:
        return []
    out = []
    for item in fcs_hits(tubes):
        out.append(
            {
                "rule": "fcs_raw_forensics",
                "file": item["tubes"][0]["file"],
                "score": 0.96 if item["subrule"] in ("identical_data", "shared_events") else 0.92,
                **item,
            }
        )
    return out
