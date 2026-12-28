from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from csv import Error as CSVError
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, groupby, islice
from pathlib import Path
from time import monotonic
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

import numpy as np

from . import source_data_forensics as sdf

MODULE = "high_prec_v19"
SIGNAL_RULE = "lagged_piecewise_gain_cycling_noise"
HEAT = "heatmap_single_sample_zscore_recovery"
FRACTION = "multi_endpoint_ordered_fraction_fingerprint"
REUSE = "interior_cohort_and_dose_mosaic_reuse"
V19_RULES = {SIGNAL_RULE, HEAT, FRACTION, REUSE}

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


def cycling(signals, deadline):
    best = None
    for i, j, lag in signal_lags([entry[1] for entry in signals]):
        if monotonic() >= deadline:
            break
        (x, first), (y, second) = signals[i], signals[j]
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
        spans = signal_spans(first, second, lag)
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
        if best is None or len(spans) > len(best["spans"]):
            best = {"x": x, "y": y, "lag": lag, "spans": spans}
    return best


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
        return self.asset, self.sheet, self.across, self.start(), len(self.x)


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


@lru_cache(4096)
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


def heatmaps(blocks, deadline):
    panels = defaultdict(list)
    for b in blocks:
        if monotonic() >= deadline:
            return
        if 6 <= len(b.cols) <= 50:
            labels = tuple(c.header for c in b.cols)
            if all(labels) and len(set(labels)) == len(labels):
                panels[b.cols[0].block()[:3], labels].append(b)
            elif result := recovery(b.x):
                yield dict(**result, panels=[b.loc()])
    for group in panels.values():
        if monotonic() >= deadline:
            return
        if len(group) > 1 and (
            result := recovery(np.concatenate([b.x for b in group]))
        ):
            yield dict(**result, panels=[b.loc() for b in group])
        else:
            for b in group:
                if result := recovery(b.x):
                    yield dict(**result, panels=[b.loc()])


@lru_cache(4096)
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
    if (a.asset, a.sheet) != (b.asset, b.sheet):
        return True
    if a.across != b.across:
        return False
    if a.across and abs(a.row - b.row) > 1:
        return True
    return a.start() + len(a.x) < b.start() or b.start() + len(b.x) < a.start()


def fraction_pairs(cols, deadline):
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
        if monotonic() >= deadline:
            return
        if s and keys[s - 1] == keys[s]:
            continue
        hits = i[order[s : np.searchsorted(keys, keys[s], side="right")]]
        if len(hits) > 64:
            continue
        for u, v in combinations(hits.tolist(), 2):
            if monotonic() >= deadline:
                return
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


def fractions(vectors, deadline):
    counts = Counter(group_name(c.header) for c in vectors)
    names = {h for h, n in counts.items() if h and n >= 2}
    if len(names) < 2:
        return
    cols = [c for c in vectors if group_name(c.header) in names]
    matches = defaultdict(list)
    for pair in fraction_pairs(cols, deadline):
        a, b = pair[:2]
        matches[group_name(a.header), group_name(b.header)].append(pair)
    for labels, pairs in matches.items():
        if monotonic() >= deadline:
            return
        if len(pairs) < 2:
            continue
        accepted = []
        fingerprints = set()
        for pair in sorted(pairs, key=lambda p: -p[4]):
            if monotonic() >= deadline:
                return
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


def mosaic(a, b, deadline):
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
        if monotonic() >= deadline:
            return
        end = start + 3
        if np.std(d[row, start:end]) >= 1e-4:
            continue
        while end < x.shape[1] and np.std(d[row, start : end + 1]) < 1e-4:
            if monotonic() >= deadline:
                return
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


def reuses(blocks, deadline):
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
                    if monotonic() >= deadline:
                        return
                    if a is b or a.cols[0].across != b.cols[0].across:
                        continue
                    if result := interior(a, b, i, j):
                        yield result
                triples[key].append((b, j))
            if n >= 5:
                bucket = shapes[len(b.cols), b.cols[0].across]
                for a in bucket:
                    if monotonic() >= deadline:
                        return
                    if result := mosaic(a, b, deadline):
                        yield result
                bucket.append(b)


def numeric(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def sheet_vectors(asset, sheet, rows, signals, deadline):
    cells = {}
    lines = defaultdict(list)
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row, 1):
            if value is None or value == "":
                continue
            x = numeric(value)
            if x is None:
                if isinstance(value, str) and not value.startswith("="):
                    cells[i, j] = value.strip()[:256]
            else:
                lines[False, j].append((i, x))
                if i <= 10_000:
                    lines[True, i].append((j, x))
    for (across, line), items in lines.items():
        if monotonic() >= deadline:
            return
        for _, run in groupby(enumerate(items), lambda t: t[1][0] - t[0]):
            pairs = [p for _, p in run]
            if len(pairs) < 4:
                continue
            start = pairs[0][0]
            row, col = (line, start) if across else (start, line)
            x = np.array([p[1] for p in pairs])
            if not across:
                if len(x) >= 1000:
                    d = np.diff(x)
                    if d.min() < 0 < d.max():
                        header = next(
                            (
                                cells[r, col]
                                for r in range(row - 1, 0, -1)
                                if (r, col) in cells
                            ),
                            "",
                        )
                        signals.append(
                            (
                                {
                                    "asset": asset,
                                    "sheet": sheet,
                                    "header": header,
                                    "col_idx": col,
                                    "start_row": row,
                                },
                                x,
                            )
                        )
                if row + len(x) - 1 > 10_000:
                    continue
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


BOOK_ERRORS = (
    BadZipFile,
    OSError,
    ValueError,
    KeyError,
    ParseError,
    CSVError,
    IndexError,
)


def _books(paths, seen, deadline):
    books = []
    for path in map(Path, paths):
        if monotonic() >= deadline:
            break
        if path.name in seen:
            continue
        try:
            if path.stat().st_size > 25 << 20:
                continue
            if path.suffix.lower() in {".xlsx", ".xlsm"}:
                with ZipFile(path) as z:
                    count = sum(
                        name.startswith("xl/worksheets/sheet") for name in z.namelist()
                    )
            elif path.suffix.lower() in {".csv", ".tsv"}:
                count = 1
            else:
                continue
            books.append((-count, path))
        except BOOK_ERRORS:
            continue
    return sorted(books)


def _sheets(paths, loaded, deadline):
    seen = Counter()
    for sheet in loaded or ():
        if monotonic() >= deadline:
            return
        seen[sheet.asset] += 1
        if seen[sheet.asset] > 64:
            continue

        def rows(sheet):
            for i, values in enumerate(sheet.values[:26000, :128], 1):
                yield [sheet.text.get((i, j), v) for j, v in enumerate(values, 1)]

        yield sheet.asset, sheet.name, rows(sheet)
    for _, path in _books(paths, seen, deadline):
        if monotonic() >= deadline:
            return
        try:
            for name, rows, values in islice(sdf.sheets(path), 64):
                if monotonic() >= deadline:
                    return
                yield (
                    path.name,
                    name,
                    sdf._cached_rows(rows, values) if values is not None else rows,
                )
        except BOOK_ERRORS:
            continue


def scan_paper(
    xml_paths=(), workbook_paths=(), pdf_paths=(), loaded_sheets=None
) -> list[dict]:
    deadline = monotonic() + 4
    remaining = 1_500_000
    vectors, signals, hits = [], [], []

    def bounded(rows):
        nonlocal remaining
        for row in islice(rows, 26_000):
            remaining -= max(1, len(row))
            if remaining < 0 or monotonic() >= deadline - 0.6:
                return
            yield row[:128]

    for asset, name, rows in _sheets(workbook_paths, loaded_sheets, deadline - 0.6):
        try:
            vectors.extend(
                sheet_vectors(asset, name, bounded(rows), signals, deadline - 0.35)
            )
        except BOOK_ERRORS:
            continue
        if remaining <= 0 or monotonic() >= deadline - 0.6:
            break

    def add(rule, loc, summary, evidence):
        hits.append(
            {
                "rule": rule,
                "module": MODULE,
                "tier": "high",
                "score": 0.98,
                "file": loc["asset"],
                "asset": loc["asset"],
                "summary": summary,
                "evidence": evidence,
            }
        )

    with np.errstate(over="ignore", invalid="ignore"):
        if monotonic() >= deadline:
            return hits
        if hit := cycling(signals, deadline):
            add(
                SIGNAL_RULE,
                hit["x"],
                f"Two signals share fine fluctuations at a lag of {hit['lag']} samples across {len(hit['spans'])} scaled intervals.",
                hit,
            )
        if monotonic() >= deadline:
            return hits
        vectors.sort(key=lambda v: (v.block(), v.line()))
        blocks = list(tables(vectors))
        if hit := next(heatmaps(blocks, deadline), None):
            add(
                HEAT,
                hit["panels"][0],
                f"Replacing one sample restores the z-score constraints in {max(hit['fit_counts'])} of {hit['rows']} distinct rows.",
                hit,
            )
        if monotonic() >= deadline:
            return hits
        if hit := fractions(vectors, deadline):
            add(
                FRACTION,
                hit["endpoints"][0]["left"],
                f"Ordered fractional parts match at {hit['matches']} positions across {len(hit['endpoints'])} endpoints.",
                hit,
            )
        if monotonic() >= deadline:
            return hits
        if hit := next(reuses(blocks, deadline), None):
            summary = (
                f"Two cohort tables share {hit['width']} interior columns with different flanking values."
                if hit["kind"] == "interior"
                else f"Two dose grids share {hit['exact']} identical cells and a shifted run."
            )
            add(REUSE, hit["left"], summary, hit)
    return hits
