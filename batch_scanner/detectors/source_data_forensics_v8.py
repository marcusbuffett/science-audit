"""Paper-local workbook evidence. Float32 tables select candidates only."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from .. import safe_etree as ET
from defusedxml.common import DefusedXmlException
from openpyxl.utils import get_column_letter

from . import source_data_forensics as sdf

V8_RULES = {
    "order_invariant_prng",
    "chained_short_group_prng",
    "volatile_rand_formula",
    "unseeded_lattice_2m32",
    "offset_clone_splice",
}
CORPUS = 50_000_000
MIN_BITS = 75
MAX_GROUPS = 2000
MAX_GAP = 64
MAX_STRIDE = 12
SIMULATION = re.compile(
    r"\b(?:simulat(?:ed|ion|ions)|synthetic data|monte carlo|bootstrap|permutation test)\b", re.IGNORECASE
)
HELPER = re.compile(
    r"random|permut|simulat|allocat|bootstrap|shuffl|\border\b|\bhelper\b|\bx[-_ ]?val(?:ue)?s?\b|\bjitter\b|\bx[-_ ]?(?:pos|coord)\b",
    re.IGNORECASE,
)
AXIS = re.compile(
    r"\b(?:time(?:stamp)?|date|wave ?(?:number|length)|2\s*(?:theta|θ)|m\s*/?\s*z|axis|grid|index|calibration|standard)\b",
    re.IGNORECASE,
)
VOLATILE = re.compile(r"(?<![\w])(?:RAND|RANDBETWEEN|RANDARRAY)\s*\(", re.IGNORECASE)
RANK = re.compile(r"\b(?:RANK(?:\.EQ|\.AVG)?|SORTBY)\s*\(", re.IGNORECASE)


def disclosed_books(books, xml_files):
    """Scope a JATS simulation caption to the supplementary file it links."""
    names = set()
    for path in xml_files:
        if path.stat().st_size > 8 << 20:
            continue
        try:
            root = ET.parse(path)
        except (ET.ParseError, DefusedXmlException):
            continue
        for item in root.findall(".//{*}supplementary-material"):
            caption = item.find("{*}caption")
            if caption is None or not Paper.disclosed(" ".join(caption.itertext())):
                continue
            for element in item.iter():
                href = element.get("{http://www.w3.org/1999/xlink}href") or element.get("href")
                if href:
                    names.add(Path(unquote(href.split("?")[0])).name)
    return {
        book.name
        for book in books
        for name in names
        if name and (book.name == name or book.name.endswith("-" + name))
    }


def _score(bits, trials):
    return {"B_raw": bits, "T_local": trials, "B_net": bits - math.log2(trials) - math.log2(CORPUS)}


def _precision(x):
    """Use the coarsest consistent decimal step, with a double-precision floor."""
    floor = 1e-14 * max(1.0, float(np.max(np.abs(x))))
    for d in range(10):
        if np.count_nonzero(abs(x - x.round(d)) <= floor) >= 0.95 * len(x):
            return max(floor, 10.0**-d)
    return max(floor, 1e-10)


def _sigma(x):
    return float(1.4826 * np.median(abs(x - np.median(x))))


def _bits(x, q, matched, unordered=False):
    width = min(_sigma(x) * math.sqrt(2 * math.pi) / 1.1, float(np.ptp(x)))
    bits = (matched - 2) * math.log2(max(1.0, width / q))
    if unordered:
        bits -= math.lgamma(len(x) + 1) / math.log(2)
    return bits


@dataclass
class Column:
    asset: str
    ref: list
    rows: list
    x: np.ndarray
    q: float


def _fit(col, z, *, unordered=False, allow_edit=False):
    """OLS, then intersect the rounding intervals if OLS missed an edge.

    For fixed b all x_i - b*z_i must fit in a band of width 1.1q.
    Every pair therefore gives a lower and upper bound on b.
    """
    x = col.x
    if unordered:
        order = x.argsort()
        x = x[order]
    n = len(x)
    tol = 0.55 * col.q
    keep = np.ones(n, dtype=bool)
    for omit in range(-1, n if allow_edit else 0):
        if omit >= 0:
            keep[:] = True
            keep[omit] = False
        u, v = z[keep], x[keep]
        centered = u - u.mean()
        ss = float(centered @ centered)
        if not ss:
            continue
        b = float(centered @ (v - v.mean()) / ss)
        a = float(v.mean() - b * u.mean())
        if np.max(abs(v - (a + b * u))) > tol:
            i, j = np.triu_indices(len(u), 1)
            dz, dx = u[i] - u[j], v[i] - v[j]
            nz = dz != 0
            slopes, eps = dx[nz] / dz[nz], 2 * tol / abs(dz[nz])
            lo, hi = float(np.max(slopes - eps)), float(np.min(slopes + eps))
            if lo <= hi:
                b = (lo + hi) / 2
                residual = v - b * u
                a = float((residual.min() + residual.max()) / 2)
        pred = a + b * z
        good = abs(x - pred) <= tol
        m = int(good.sum())
        if not b or m < (n - 1 if allow_edit else math.ceil(0.95 * n)):
            continue
        if unordered:
            pred = pred[order.argsort()]
            good = good[order.argsort()]
        return {
            "asset": col.asset,
            "column": col.ref,
            "rows": col.rows,
            "n": n,
            "matched": m,
            "q": col.q,
            "loc": a,
            "scale": b,
            "bits": _bits(x, col.q, m, unordered),
            "outlier_rows": [col.rows[i] for i in np.flatnonzero(~good)],
            "observed": col.x.tolist(),
            "predicted": pred.tolist(),
        }


@lru_cache(maxsize=8)
def _sorted_bank(n):
    _, prefixes = sdf.prefix_bank()
    bank = prefixes[:, :n].copy()
    bank.sort(axis=1)
    bank -= bank.mean(axis=1, keepdims=True)
    bank /= np.sqrt(np.einsum("ij,ij->i", bank, bank))[:, None]
    return bank


def _unordered(col):
    x, q = col.x, col.q
    n = len(x)
    if not 8 <= n <= sdf.PREFIX_LENGTH or len(np.unique(x)) < 8:
        return
    sigma = _sigma(x)
    if q > 0.05 * sigma or _bits(x, q, n, True) < MIN_BITS:
        return
    y = np.sort(x)
    if np.ptp(np.diff(y)) < 1e-10 * np.ptp(y):
        return
    unit = sdf._unit_vec(y)
    if unit is None:
        return
    meta, _ = sdf.prefix_bank()
    bank = _sorted_bank(n)
    for sign in (1, -1):
        target = unit if sign == 1 else -unit[::-1]
        corr = np.einsum("ij,j->i", bank, target.astype("f"))
        # Unit-vector squared distance = 2(1-r). Only verify the nearest candidates.
        candidates = np.flatnonzero(corr >= 1 - max(2e-6, 50 * (q / sigma) ** 2))
        for idx in candidates[np.argsort(-corr[candidates])[:8]]:
            method, seed = meta[idx]
            z = np.sort(sdf._prng_stream(method, seed, n))[::sign]
            fit = _fit(col, z, unordered=True)
            if fit and fit["bits"] >= MIN_BITS:
                return dict(method=method, seed=seed, **fit, **_score(fit["bits"], 2 * len(meta)))


# Ordinal patterns of five consecutive draws are invariant under positive
# affine maps. Complement all ten comparisons for a negative slope.
PAIRS = [(i, j) for i in range(5) for j in range(i)]
LAYOUTS = [(o, 1) for o in range(MAX_GAP + 1)] + [(o, k) for k in range(2, MAX_STRIDE + 1) for o in (0, 1)]


@cache
def _anchor_index():
    _, bank = sdf.prefix_bank()
    codes = np.zeros((len(LAYOUTS), len(bank)), dtype=np.uint16)
    for row, (offset, stride) in zip(codes, LAYOUTS):
        z = bank[:, offset::stride]
        for bit, (i, j) in enumerate(PAIRS):
            row |= (z[:, i] > z[:, j]).astype(np.uint16) << bit
    ends = np.cumsum(np.bincount(codes.ravel(), minlength=1024))
    return np.argsort(codes.ravel(), kind="stable").astype("i"), np.r_[0, ends]


def _anchors(col):
    x, q = col.x, col.q
    meta, bank = sdf.prefix_bank()
    idx, bounds = _anchor_index()
    mask = code = 0
    for bit, (i, j) in enumerate(PAIRS):
        if x[i] != x[j]:
            mask |= 1 << bit
        if x[i] > x[j]:
            code |= 1 << bit
    if mask.bit_count() < 8:
        return
    patterns = np.arange(1024) & mask
    ranks = np.flatnonzero((patterns == code) | (patterns == (mask ^ code)))
    # Endpoints at the observed extremes bound the rounding error for
    # interpolation at every intermediate draw. Verify survivors in float64.
    lo, hi = x.argmin(), x.argmax()
    t = ((x - x[lo]) / np.ptp(x)).astype("f")
    tolerance = 1.2 * q / np.ptp(x) + 2e-6
    survivors = []
    offsets, strides = np.asarray(LAYOUTS).T
    for rank in ranks:
        layout, stream = np.divmod(idx[bounds[rank] : bounds[rank + 1]], len(meta))
        off, step = offsets[layout], strides[layout]
        a = bank[stream, off + lo * step]
        span = bank[stream, off + hi * step] - a
        valid = np.ones(len(a), bool)
        for k in range(len(x)):
            if k != lo and k != hi:
                valid &= abs(bank[stream, off + k * step] - a - t[k] * span) <= tolerance * abs(span)
        survivors.extend(zip(stream[valid].tolist(), off[valid].tolist(), step[valid].tolist()))
    for i, off, stride in sorted(survivors, key=lambda item: item[1])[:32]:
        method, seed = meta[i]
        z = sdf._prng_stream(method, seed, off + stride * len(x))[off::stride]
        if fit := _fit(col, z):
            yield method, seed, off, stride, fit


def _extend(groups, method, seed, offset, stride, first, layout):
    matches = [dict(first, offset=offset, seed=seed)]
    end = offset + first["n"]
    stream = sdf._prng_stream(method, seed, sdf.PREFIX_LENGTH)
    for g, col in enumerate(groups[1:32], 1):
        n = len(col.x)
        current_seed = seed
        if layout == "row_major":
            if (
                offset + g >= stride
                or n != first["n"]
                or col.ref[0] != first["column"][0]
                or col.asset != first["asset"]
            ):
                break
            off = offset + g
            z = stream[off : off + n * stride : stride]
        elif layout == "sequential":
            if end + n + MAX_GAP > len(stream):
                stream = sdf._prng_stream(method, seed, 2 * len(stream))
            windows = np.lib.stride_tricks.sliding_window_view(stream[end : end + n + MAX_GAP], n)
            u = windows - windows.mean(axis=1, keepdims=True)
            v = col.x - col.x.mean()
            r = abs(u @ v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v))
            gap = int(np.argmax(r))
            off = end + gap
            z = windows[gap]
        else:
            off = 0
            if layout == "incremented_seed":
                current_seed += g
            z = sdf._prng_stream(method, current_seed, n)
        if layout == "reseeded":
            # A repeated identical or constant-shifted axis/block is not an independent reseeded draw.
            if any(
                len(m["observed"]) == n
                and np.ptp(col.x - np.asarray(m["observed"])) <= 1.1 * max(col.q, m["q"])
                for m in matches
            ):
                break
        fit = _fit(col, z, allow_edit=layout != "sequential" or off == end)
        if not fit and layout == "sequential" and off != end:
            # An edited row can move the strongest correlation away from gap zero.
            off = end
            fit = _fit(col, stream[off : off + n], allow_edit=True)
        if not fit:
            break
        matches.append(dict(fit, offset=off, seed=current_seed))
        end = off + n
    # A fitted location outside the observations earns no evidence. Preserve
    # its draws in the layout so the next group's offset remains reproducible.
    # Uniform loc is an endpoint, so test the midpoint of its fitted interval.
    for match in matches:
        center = match["loc"] + (0.5 * match["scale"] if method.endswith("uniform") else 0)
        if not min(match["observed"]) <= center <= max(match["observed"]):
            match["bits"] = 0.0
            match["excluded"] = "fitted center outside observed range"
    bits = sum(m["bits"] for m in matches)
    if sum(m["bits"] > 0 and not sdf._is_monotonic(np.asarray(m["observed"])) for m in matches) < 2 or bits < MIN_BITS:
        return
    trials = 2 * len(sdf.prefix_bank()[0]) * (len(LAYOUTS) + 2)
    if layout == "sequential":
        trials *= (MAX_GAP + 1) ** (len(matches) - 1)
    for m in matches:
        if m["outlier_rows"]:
            trials *= m["n"]
    return dict(
        asset=first["asset"],
        method=method,
        seed=seed,
        layout=layout,
        stride=stride,
        groups=matches,
        **_score(bits, trials),
    )


def _grid(x):
    if np.ptp(np.diff(x)) <= 1e-10 * np.ptp(x):
        return True
    if np.all(x > 0) or np.all(x < 0):
        log_x = np.log(abs(x))
        return np.ptp(np.diff(log_x)) <= 1e-10 * np.ptp(log_x)
    return False


def _chains(groups):
    # An intact second group can anchor a stream whose first group has an edit.
    start = 0
    for i, col in enumerate(groups):
        if i < start or (i == start == len(groups) - 1):
            continue
        best = None
        for method, seed, off, stride, first in _anchors(col):
            layouts = ["row_major"] if stride > 1 else ["sequential"]
            if not off and stride == 1:
                layouts.extend(["reseeded", "incremented_seed"])
            for layout in layouts:
                anchor = i
                initial, origin, initial_seed = first, off, seed
                if i > start:
                    prev = groups[i - 1]
                    n = len(prev.x)
                    prev_off = off - n if layout == "sequential" else 0
                    prev_seed = seed - 1 if layout == "incremented_seed" else seed
                    if prev_off >= 0 and prev_seed >= 0 and (stride == 1 or off == 1):
                        z = sdf._prng_stream(method, prev_seed, prev_off + n * stride)
                        prior = _fit(prev, z[prev_off::stride], allow_edit=True)
                        if prior:
                            anchor, initial, origin, initial_seed = i - 1, prior, prev_off, prev_seed
                hit = _extend(
                    groups[anchor : anchor + 32], method, initial_seed, origin, stride, initial, layout
                )
                if hit and (not best or hit["B_raw"] > best["B_raw"]):
                    best = hit
                    end = anchor + len(hit["groups"])
        if best:
            yield best
            start = end


def _lattice(col):
    """Look for 32-bit uniforms after undoing a simple range conversion."""
    x = col.x
    if len(x) < 8 or col.q >= 1e-6 or sdf._is_monotonic(x):
        return
    # XLSX decimal serialization can change the last double-precision bits.
    eps = 8 * np.spacing(np.maximum(abs(x), 1.0))
    with np.errstate(over="ignore"):
        eligible = (abs(x - x.astype("f").astype(float)) > eps) & (abs(x - x.round(6)) > eps)
    if len(np.unique(x[eligible])) < 8:
        return
    lo, hi = float(x.min()), float(x.max())
    if hi - lo > 1e9:
        return
    widths = sorted({0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, math.ceil(hi - lo)})
    ranges = [
        (a, w)
        for w in widths
        for a in sorted(
            {0, math.floor(lo), round(lo, 1), round(lo, 2), math.floor(lo / w) * w, math.ceil(hi) - w, -w / 2}
        )
        if a <= lo and hi < a + w
    ]
    for a, w in ranges:
        u = (x - a) / w
        with np.errstate(over="ignore"):
            u_f32 = abs(u - u.astype("f").astype(float)) <= 1e-11 * np.maximum(abs(u), 1e-12)
            p100 = x / 100.0
            pct_f32 = abs(p100 - p100.astype("f").astype(float)) <= 1e-11 * np.maximum(abs(p100), 1e-12)
            x2 = 2.0 * x
            mid_f32 = abs(x2 - x2.astype("f").astype(float)) <= 1e-11 * np.maximum(abs(x2), 1e-12)
        if np.mean(u_f32) >= 0.8 or np.mean(pct_f32) >= 0.8 or np.mean(mid_f32) >= 0.8:
            continue
        scaled = u * 2**32
        tol = float(max(eps) * 2**32 / w + 2**-20)
        if tol >= 0.001 or np.max(abs(scaled - scaled.round())) > tol:
            continue
        # Reject quantized devices with low bits fixed, even when exported
        # as scaled doubles. Require variation in the least significant bit.
        words = scaled[eligible].round().astype(np.int64)
        if not np.any(words % 2) or np.all(words % 2):
            continue
        bits = len(np.unique(words)) * -math.log2(2 * tol)
        if bits >= MIN_BITS:
            return dict(
                asset=col.asset,
                column=col.ref,
                lower=a,
                upper=a + w,
                n=len(x),
                matched=len(words),
                rows=np.asarray(col.rows)[eligible][:16].tolist(),
                **_score(bits, len(ranges)),
            )


def _volatile(asset, sheet, labels, formulas):
    ranked, other = set(), set()
    for exprs in formulas.values():
        for _, expr in exprs:
            refs = sdf.REF_COLUMN.findall(expr.upper())
            (ranked if RANK.search(expr) else other).update(refs)
    for key, exprs in formulas.items():
        letter = get_column_letter(key[0])
        label = labels.get(key, "")
        if HELPER.search(label) or HELPER.search(sheet) or letter in ranked - other:
            continue
        found = [(r, e) for r, e in exprs if VOLATILE.search(re.sub(r'"[^"]*"', "", e))]
        if found:
            yield {
                "asset": asset,
                "column": [sheet, letter, label],
                "count": len(found),
                "rows": [r for r, _ in found[:16]],
                "formula": found[0][1][:500],
            }


@dataclass
class Trace:
    col: Column
    samples: list
    master: bool
    shared: set


def _complex(x):
    return (
        len(np.unique(x)) >= 12
        and not sdf._is_monotonic(x)
        and len(np.unique(np.diff(x).round(7))) >= 3
        and len(np.unique((x % 1).round(6))) >= 8
    )


def _clones(traces):
    """Equal first differences cover exact copies and arbitrary vertical shifts.

    Quantized five-point keys only start a comparison. Check the original
    values at every position and classify the verified translation.
    """
    index = {}
    trials = sum(len(t.col.x) for t in traces)
    for j, trace in enumerate(traces):
        col = trace.col
        diff = np.diff(col.x).round(7)
        diff[diff == 0] = 0.0  # canonicalize signed zero
        covered = {}
        for pos in range(len(diff) - 3):
            key = diff[pos : pos + 4].tobytes()
            old, start = index.setdefault(key, (j, pos))
            if old == j and pos - start < 5:
                continue
            if covered.get((old, pos - start), 0) > pos:
                continue
            prior = traces[old]
            a, b = prior.col, col
            limit = min(len(a.x) - start, len(b.x) - pos)
            if old == j:
                limit = min(limit, pos - start)
            if limit < 12:
                continue
            delta = float(b.x[pos] - a.x[start])
            tol = max(1e-10, 1e-13 * max(abs(a.x[start]), abs(b.x[pos])))
            n = 0
            while n < limit and abs(b.x[pos + n] - a.x[start + n] - delta) <= tol:
                if n and (a.rows[start + n] != a.rows[start] + n or b.rows[pos + n] != b.rows[pos] + n):
                    break
                if a.rows[start + n] in prior.shared or b.rows[pos + n] in trace.shared:
                    break
                n += 1
            covered[old, pos - start] = pos + n
            if n < 12 or abs(abs(delta) - 273.15) < 1e-8:
                continue
            same_label = a.ref[2] and sdf.normalized(a.ref[2]) == sdf.normalized(b.ref[2])
            if (
                old != j
                and (prior.master or trace.master or same_label)
                and sdf.same_samples(prior.samples[start : start + n], trace.samples[pos : pos + n])
            ):
                continue
            x, y = a.x[start : start + n], b.x[pos : pos + n]
            if not _complex(x) or not _complex(y):
                continue
            if abs(delta) <= tol:
                kind = "exact"
            elif abs(delta - round(delta)) <= tol:
                if min(np.count_nonzero(abs(v - v.round(3)) > tol) for v in (x, y)) < 8:
                    continue
                kind = "decimal_tail"
            else:
                kind = "first_difference"
            # The aligned, complete duplicate and additive rules already
            # report this evidence. Keep integer-tail matches explicitly.
            if (
                kind != "decimal_tail"
                and a.asset == b.asset
                and n == len(a.x) == len(b.x)
                and a.rows == b.rows
            ):
                continue
            q = max(_precision(x), _precision(y), 2 * tol)
            bits = (n - 1) * math.log2(max(1.0, float(np.ptp(x)) / q))
            if bits < 60:
                continue
            yield dict(
                asset=b.asset,
                asset_a=a.asset,
                a=a.ref,
                b=b.ref,
                kind=kind,
                rows_a=[a.rows[start], a.rows[start + n - 1]],
                rows_b=[b.rows[pos], b.rows[pos + n - 1]],
                delta=delta,
                n=n,
                q=q,
                **_score(bits, trials**2),
            )


class Paper:
    """Bound retained data independently of the number of attached workbooks."""

    def __init__(self):
        self.groups = []
        self.traces = []
        self.trace_budget = 40_000
        self.hits = []

    @staticmethod
    def disclosed(text):
        return bool(SIMULATION.search(sdf.normalized(text)))

    def add(self, rule, evidence):
        if len(self.hits) < 256:
            self.hits.append(dict(rule=rule, module="source_data_v8", score=0.98, **evidence))

    def sheet(self, asset, sheet, data, labels, formulas, *, ids, master, seeded, xlsx):
        if xlsx:
            for hit in _volatile(asset, sheet, labels, formulas):
                self.add("volatile_rand_formula", hit)
        shared = set()
        if len(data) >= 4:
            common = Counter(pair for values in data.values() for pair in values.items())
            shared = {row for (row, _), count in common.items() if count >= 0.5 * len(data)}
        for key, values in sorted(data.items()):
            j, _ = key
            label = labels.get(key, "")
            if len(values) < 5 or self.disclosed(label):
                continue
            x = np.fromiter(values.values(), dtype=float)
            if not 0 < np.ptp(x) < 1e100:
                continue
            col = Column(asset, [sheet, get_column_letter(j), label], list(values), x, _precision(x))
            if (
                5 <= len(x) <= 15
                and len(self.groups) < MAX_GROUPS
                and len(set(x)) >= 4
                and col.q <= 0.3 * _sigma(x)
                and not _grid(x)
            ):
                self.groups.append(col)
            if j not in seeded:
                if hit := _unordered(col):
                    self.add("order_invariant_prng", hit)
                if not HELPER.search(label) and not AXIS.search(label) and (hit := _lattice(col)):
                    self.add("unseeded_lattice_2m32", hit)
            if (
                12 <= len(x) <= self.trace_budget
                and not formulas.get(key)
                and not AXIS.search(label)
                and _complex(x)
            ):
                self.traces.append(Trace(col, [ids.get(r) for r in values], master, shared))
                self.trace_budget -= len(x)

    def finish(self):
        for hit in _chains(self.groups):
            self.add("chained_short_group_prng", hit)
        best_clones = {}
        for hit in _clones(self.traces):
            pair_key = (hit["asset_a"], tuple(hit["a"]), hit["asset"], tuple(hit["b"]), hit["kind"])
            existing = best_clones.get(pair_key)
            if existing is None:
                best_clones[pair_key] = dict(hit, block_count=1, total_matched_rows=hit["n"])
            else:
                existing["block_count"] += 1
                existing["total_matched_rows"] += hit["n"]
                if hit["B_raw"] > existing["B_raw"]:
                    bc, tr = existing["block_count"], existing["total_matched_rows"]
                    best_clones[pair_key] = dict(hit, block_count=bc, total_matched_rows=tr)
        for hit in best_clones.values():
            self.add("offset_clone_splice", hit)
        return self.hits
