"""Shadow workbook evidence. All coordinates are one-based and inclusive."""

import hashlib
import logging
import math
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations, groupby
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries

from . import source_data_forensics as sdf
from . import source_data_forensics_v8 as v8

V9_RULES = {
    "cross_sheet_fractional_tail",
    "shared_formula_offset",
    "cross_sheet_x_joined_offset",
    "fractional_carryover",
    "offset_modes",
    "zero_clipped_offset",
    "keyed_offset_pool",
    "rezeroed_windows",
    "replicate_equals_mean",
    "short_period_tile",
    "arithmetic_grid",
    "keyboard_step_runs",
    "seeded_stream_layout",
}
EXCLUDE = re.compile(
    r"\b(?:x|y|schedule\w*|day|hour|minute|second|pooled?|summary|log\w*|dilution|serial|sorted)\b",
    re.IGNORECASE,
)
WINDOW = re.compile(r"window|sliding|rolling|moving average", re.IGNORECASE)
SUFFIX = tuple("01234567890123"[j : j + 5] for j in range(10))
LOG = logging.getLogger(__name__)
# Once a seeded stream is anchored in a workbook, every other trace is searched
# for in its first LOCATE_DRAWS draws (from up to LOCATE_STARTS start rows), so
# columns or rows that pick the stream up after a gap or out of order are found.
LOCATE_DRAWS = 8192
LOCATE_STARTS = 16
LOCATE_WINDOW = 16
# Streams mapped per workbook.
LAYOUT_STREAMS = 16
# Rows of at least LOCATE_WINDOW values join the seeded-stream search
# (row-major layouts: one group per row, draws running along it). They are
# collected before the sheet's segment budget, with their own caps.
ROW_TRACES = 128
ROW_TRACES_BOOK = 512


@dataclass(eq=False)
class Segment:
    sheet: str
    orientation: str
    index: int
    start: int
    label: str
    x: np.ndarray
    q: float
    ids: tuple = ()

    @property
    def ref(self):
        return [
            self.sheet,
            self.orientation,
            self.index,
            self.start,
            self.start + len(self.x) - 1,
            self.label,
        ]


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def compare(a, b, emit):
    x, y = a.x, b.x
    d = y - x
    n = len(d)
    if n < 8 or not np.any(abs(d) > 1e-9):
        return
    integral = (x + np.rint(d) == y) | (y - np.rint(d) == x)
    if (
        integral.mean() >= 0.95
        and np.unique(np.rint(d[integral])).size >= 3
        and max(abs(x).max(), abs(y).max()) < 1e9
        and not MASS.search(a.label + " " + b.label)
        and precise(x[integral])
        and precise(y[integral])
        and len(set(tails(x))) >= 0.8 * n
        and (abs(d) > 1e-7).mean() >= 0.6
    ):
        emit("fractional_carryover", a, b=b.ref, n=n, matched=int(integral.sum()))
    if n < 20:
        return
    for source, target in ((a, b), (b, a)):
        pos = target.x > 0
        if pos.sum() >= 20 and (target.x == 0).sum() >= 3:
            shift = float(np.median((target.x - source.x)[pos]))
            if shift < 0 and np.max(
                abs(target.x - np.maximum(0, source.x + shift))
            ) < min(1e-10, 1e-10 * np.ptp(target.x)):
                emit(
                    "zero_clipped_offset",
                    source,
                    b=target.ref,
                    n=n,
                    delta=shift,
                    positive=int(pos.sum()),
                    clipped=int((~pos).sum()),
                )
    q = max(a.q, b.q)
    if (
        min(np.unique(x).size, np.unique(y).size) < 5
        or min(np.ptp(x), np.ptp(y)) < 6 * q
    ):
        return
    # Require multiple resolved modes. A single shift belongs to v8.
    vals, counts = np.unique(d.round(9), return_counts=True)
    if len(vals) > 6 + 0.1 * n:
        return
    modes = []
    for value, count in zip(vals, counts):
        if abs(value) < 1e-10:
            continue
        if modes and value - modes[-1][0] <= q + 1e-12:
            modes[-1][1] += int(count)
        else:
            modes.append([float(value), int(count)])
    top = sorted(modes, key=lambda m: -m[1])[:3]
    if len(top) >= 2 and top[1][1] >= 2 and sum(c for _, c in top) >= 0.9 * n:
        replay = (x + d.round(8)) == y
        emit(
            "offset_modes",
            a,
            b=b.ref,
            n=n,
            modes=top,
            q=q,
            float64_replay=int(replay.sum()),
            unrounded_replay=int((replay & (y != y.round(8))).sum()),
        )


def period(x, lo, hi, error=False):
    for k in range(lo, hi + 1):
        width = max(2 * k, 0 if error else 16)
        if len(x) < k + width:
            continue
        for l, r in runs(x[k:] == x[:-k]):
            if r - l < width:
                continue
            cycle = x[l : l + k]
            if len(np.unique(cycle)) < (2 if error else 4):
                continue
            # A dilution may begin at any phase within the cycle.
            if any(
                k % p == 0 and np.array_equal(cycle[p:], cycle[:-p])
                for p in range(1, k // 2 + 1)
            ):
                continue
            if not error and np.all(cycle > 0):
                ratios = np.diff(np.log(np.roll(cycle, -int(cycle.argmin()))))
                if np.all(ratios > 0) and np.ptp(ratios) < 1e-6:
                    continue
                ratios = np.diff(np.log(np.roll(cycle, -int(cycle.argmax()))))
                if np.all(ratios < 0) and np.ptp(ratios) < 1e-6:
                    continue
            return [k, int(l), int(r + k)]


def single(a, matrix, labels, emit):
    x = a.x
    i = a.index - 1
    l = a.start - 1
    siblings = matrix[:, l : l + len(x)]
    if tile := period(x, 4, 12):
        bars = []
        for j in range(max(i - 2, 0), min(i + 3, len(matrix))):
            if sdf.SD_HEADER.search(labels.get(j, "")) and (
                p := period(siblings[j], 2, 6, True)
            ):
                bars.append([j + 1, p])
        emit("short_period_tile", a, tile=tile, error_periods=bars)
    if (
        len(x) >= 30
        and np.unique(x).size >= 0.7 * len(x)
        and max(abs(x * 1000 - np.rint(x * 1000))) < 1e-7
    ):
        residues = np.rint(x * 1000) % 100
        if np.unique(residues).size >= 15:
            for k in range(2, 13):
                diff = (residues[k:] - residues[:-k]) % 100
                mode, count = Counter(diff).most_common(1)[0]
                if count >= 0.8 * len(diff):
                    emit("arithmetic_grid", a, lag=k, residue=int(mode), matches=count)
                    break
    if len(x) >= 20:
        w = sliding_window_view(np.diff(x), 4)
        mask = (np.ptp(w, axis=1) <= a.q + 1e-10) & (abs(w.mean(1)) > 2 * a.q)
        cells = np.count_nonzero(np.convolve(mask, np.ones(5)))
        if cells >= 20:
            for j in range(max(0, i - 6), min(i + 7, len(matrix))):
                if i == j or excluded(labels.get(j, "")):
                    continue
                suffix = [
                    l + t + 1
                    for t, v in enumerate(siblings[j])
                    if np.isfinite(v)
                    and str(abs(round(v * 1e6))).zfill(6).endswith(SUFFIX)
                ]
                if len(suffix) >= 3:
                    emit(
                        "keyboard_step_runs",
                        a,
                        sibling=j + 1,
                        suffix_positions=suffix[:12],
                        step_cells=int(cells),
                    )
                    break


def windows(group, emit):
    for a in group:
        if a.x[0] != 0 or WINDOW.search(a.sheet + " " + a.label):
            continue
        tol = min(1e-9, 1e-10 * np.ptp(a.x))
        matches = {}
        for b in group:
            if b is a or b.x[0] != 0 or WINDOW.search(b.label):
                continue
            for k in range(1, min(32, len(a.x) // 10) + 1):
                if np.max(abs(b.x[:-k] - (a.x[k:] - a.x[k]))) < tol:
                    matches.setdefault(k, b)
                    break
        for k, h in combinations(sorted(matches), 2):
            # Later window also has to reproduce the earlier window's unseen tail.
            b, c = matches[k], matches[h]
            if np.max(abs(c.x[: k - h] - (b.x[h - k :] - b.x[h - k]))) < tol:
                emit("rezeroed_windows", a, lags=[k, h], siblings=[b.ref, c.ref])
                break


def excluded(label):
    return bool(
        sdf.SUMMARY.search(label)
        or v8.AXIS.search(label)
        or EXCLUDE.search(label)
        or v8.Paper.disclosed(label)
    )


def means(a, matrix, labels, usage, emit):
    i = a.index - 1
    l = a.start - 1
    for width in range(3, 6):
        block = matrix[i : i + width, l : l + len(a.x)]
        if len(block) < width:
            break
        names = [labels.get(j, "") for j in range(i, i + width)]
        if any(map(excluded, names)):
            break
        labeled = all(
            sdf.REP.search(name) or re.fullmatch(r"#?\d+", name) for name in names
        )
        included = usage.get((a.orientation, i, i + width - 1), set())
        if not labeled and len(included) < 8:
            continue
        valid = np.isfinite(block).all(axis=0)
        if valid.sum() < 8:
            continue
        target = block[-1]
        q = v8._precision(target[valid])
        if q > 0.01:
            continue  # coarse integer / 1-decimal grids (90%+ FP rate; WM-767)
        spread = np.ptp(block[:-1], axis=0)
        ok = (
            valid
            & (spread >= max(1e-9, 10.0 * q))
            & (abs(target - block[:-1].mean(0)) <= 0.5 * q + 1e-10)
        )
        if not labeled:
            ok &= np.array([l + t in included for t in range(len(target))])
        for left, right in runs(ok):
            if right - left >= 8:
                emit(
                    "replicate_equals_mean",
                    a,
                    width=width,
                    positions=[int(l + left + 1), int(l + right)],
                    q=q,
                    labels=names,
                    downstream=len(included),
                )
                break


def formulas_into(matrix, formulas):
    """openpyxl translates shared formulas on read. Resolve uncached local averages."""
    usage = defaultdict(set)
    for (j, _), items in formulas.items():
        if j > 64:
            continue
        for r, expr in items:
            if r > len(matrix):
                continue
            match = re.fullmatch(
                r"=\s*(AVERAGE|STDEV(?:\.S)?|SUM)\s*\(\s*([A-Z]{1,3}\d{1,4}:[A-Z]{1,3}\d{1,4})\s*\)",
                expr.upper().replace("$", ""),
            )
            if not match:
                continue
            c, t, d, u = range_boundaries(match[2])
            if not (1 <= c <= d <= matrix.shape[1] and 1 <= t <= u <= len(matrix)):
                continue
            if t == u and 1 <= d - c <= 4:
                usage["column", c - 1, d - 1].add(t - 1)
            elif c == d and 1 <= u - t <= 4:
                usage["row", t - 1, u - 1].add(c - 1)
            else:
                continue
            if match[1] == "AVERAGE" and np.isnan(matrix[r - 1, j - 1]):
                matrix[r - 1, j - 1] = matrix[t - 1 : u, c - 1 : d].mean()
    return usage


def aligned(a, b):
    if (
        not a.ids
        or not b.ids
        or len(set(a.ids)) != len(a.ids)
        or len(set(b.ids)) != len(b.ids)
    ):
        return
    lookup = {key: i for i, key in enumerate(b.ids)}
    pairs = [(i, lookup[key]) for i, key in enumerate(a.ids) if key in lookup]
    if len(pairs) >= 4:
        return np.array(pairs).T


def pooled(segments, emit):
    pools = defaultdict(list)
    siblings = defaultdict(list)
    previous = defaultdict(list)
    for a in segments:
        siblings[a.sheet, a.start, len(a.x)].append(a)
    for b in segments:
        for a in previous[b.index][-80:]:
            if a.sheet == b.sheet:
                continue
            joined = aligned(a, b)
            if joined is not None:
                i, j = joined
                key = "unique_ids"
            else:
                if len(a.x) != len(b.x):
                    continue
                left = siblings[a.sheet, a.start, len(a.x)]
                right = siblings[b.sheet, b.start, len(b.x)]
                witness = next(
                    (
                        (u, v)
                        for u in left
                        if u is not a
                        for v in right
                        if v is not b
                        and u.index == v.index
                        and np.array_equal(u.x, v.x)
                    ),
                    None,
                )
                if not witness:
                    continue
                key = [s.ref for s in witness]
                i = j = np.arange(len(a.x))
            delta = b.x[j] - a.x[i]
            # ID joins can legitimately permute the second sheet.
            cuts = np.flatnonzero((np.diff(i) != 1) | (abs(np.diff(delta)) > 1e-9)) + 1
            for block in np.split(np.arange(len(i)), cuts):
                if len(block) < 4:
                    continue
                d = delta[block[0]]
                if abs(d) < 1e-9 or np.max(abs(delta[block] - d)) > 1e-9:
                    continue
                pool = pools[a.sheet, b.sheet, a.index, b.index, round(float(d), 9)]
                rows_a = set(i[block] + a.start)
                rows_b = set(j[block] + b.start)
                if any(rows_a & u or rows_b & v for u, v, _ in pool):
                    continue
                pool.append(
                    (
                        rows_a,
                        rows_b,
                        {
                            "a": a.ref,
                            "b": b.ref,
                            "key": key,
                            "rows_a": (i[block] + a.start).tolist(),
                            "rows_b": (j[block] + b.start).tolist(),
                        },
                    )
                )
        previous[b.index].append(b)
    for (*_, delta), blocks in pools.items():
        n = sum(len(u) for u, _, _ in blocks)
        if len(blocks) >= 2 and n >= 20:
            emit(
                "keyed_offset_pool",
                None,
                delta=delta,
                n=n,
                blocks=[item for _, _, item in blocks[:10]],
            )


def seed_hints(paths):
    hints = []
    remaining = 8 << 20
    for path in paths:
        if path.stat().st_size > remaining:
            continue
        raw = path.read_bytes()
        remaining -= len(raw)
        text = re.sub(r"<[^>]*>", " ", raw.decode(errors="replace"))
        for token in re.findall(
            r"\b(?:set\.seed|seed|random_state|default_rng)\s*(?:(?:was\s+)?(?:set\s+)?(?:to|of|is)\s+|[=:(]\s*)?(\d{1,10})\b",
            text,
            re.IGNORECASE,
        ):
            seed = int(token)
            if seed < 2**32 and seed not in hints:
                hints.append(seed)
            if len(hints) == 16:
                return hints
    return hints


def replay(y, z, q, floor=None):
    """Intersect all lower/upper intercept constraints, including one-sided floors."""
    slack = 1e-13 * max(1.0, float(np.max(abs(y))))
    tol = q / 2 + slack
    good = np.ones(len(y), bool) if floor is None else y > floor
    if good.sum() < 6 or np.ptp(y[good]) <= q:
        return
    lo, hi = -np.inf, np.inf
    for i in np.flatnonzero(good):
        dz = z[i] - z
        dy = y[i] - y - 2 * tol
        if np.any((dz == 0) & (dy > 0)):
            return
        slopes = dy[dz != 0] / dz[dz != 0]
        signs = dz[dz != 0] > 0
        lo = max(lo, slopes[signs].max(initial=-np.inf))
        hi = min(hi, slopes[~signs].min(initial=np.inf))
        if lo > hi:
            return
    if not math.isfinite(lo + hi):
        return
    slope = float((lo + hi) / 2)
    intercepts = y - slope * z
    loc = float((max(intercepts[good]) + min(intercepts)) / 2)
    pred = loc + slope * z
    if floor is not None:
        pred = np.maximum(pred, floor)
    if np.max(abs(pred - y)) <= tol + slack:
        return {"loc": loc, "scale": slope, "q": q, "floor": floor, "n": len(y)}


def ols(target, predictors, z):
    if not 1 <= len(predictors) <= 5 or len(target.x) < 24:
        return
    columns = []
    for p in predictors:
        match = aligned(target, p)
        if match is None or len(match[0]) != len(target.x):
            return
        columns.append(p.x[match[1]])
    X = np.column_stack([*columns, z, np.ones(len(z))])
    split = 2 * len(z) // 3
    y = target.x
    beta, _, rank, _ = np.linalg.lstsq(X[:split], y[:split], rcond=None)
    if rank < X.shape[1] or abs(beta[-2]) < target.q:
        return
    for coef in [*(beta.round(k) for k in range(7)), beta]:
        if coef[-2] and np.max(abs(X @ coef - y)) <= target.q / 2 + 1e-9:
            return {
                "coefficients": coef.tolist(),
                "predictors": [p.ref for p in predictors],
                "held_out": len(y) - split,
                "n": len(y),
            }


def peaks(a, z):
    """Screen nonoverlapping local starts, then verify the longest feasible prefix."""
    x = a.x
    if len(x) < 8:
        return
    w = min(16, len(x))
    windows_x = sliding_window_view(x, w)
    centered = windows_x - windows_x.mean(axis=1, keepdims=True)
    u = z[:w] - z[:w].mean()
    corr = abs(centered @ u) / np.maximum(
        1e-30, np.linalg.norm(centered, axis=1) * np.linalg.norm(u)
    )
    end = 0
    for start in np.flatnonzero(corr >= 0.945)[:32]:
        if start < end:
            continue
        y = x[start:]
        floor = float(y.min()) if (y == y.min()).sum() >= 2 else None
        # A high-correlation lead may have a single transcription exception.
        # Nominate one coordinate on the prefix, then verify every retained row.
        outlier = None
        if len(y) >= 40 and not replay(y[:w], z[:w], a.q, floor):
            good = np.ones(w, bool) if floor is None else y[:w] > floor
            if good.sum() < 6:
                continue
            slope, loc = np.polyfit(z[:w][good], y[:w][good], 1)
            pred = slope * z[:w] + loc
            if floor is not None:
                pred = np.maximum(pred, floor)
            outlier = int(np.argmax(abs(pred - y[:w])))
        left, right = w - 1, len(y) + 1
        best = None
        while right - left > 1:
            n = (right + left) // 2
            observed, draws = y[:n], z[:n]
            if outlier is not None:
                observed, draws = (
                    np.delete(observed, outlier),
                    np.delete(draws, outlier),
                )
            fit = replay(observed, draws, a.q, floor)
            if fit:
                left, best = n, fit
            else:
                right = n
        if best and (outlier is None or left >= 40):
            end = int(start) + left
            if best["floor"] is not None and (y[:left] == best["floor"]).sum() < 2:
                best = replay(y[:left], z[:left], a.q)
                if not best:
                    continue
            if outlier is not None:
                best.update(n=left, outlier_rows=[a.start + int(start) + outlier])
            yield dict(best, offset=int(start))


def stream_name(method, seed):
    """Legacy seeded_stream hits name streams as sdf.seeds() does; map them to
    the names sdf._prng_stream() accepts (it raises ValueError on the others)."""
    if method == "numpy normal":
        return "numpy RandomState normal", seed
    if method == "numpy uniform":
        return "numpy/MATLAB uniform", seed
    if method == "MATLAB uniform":
        return "numpy/MATLAB uniform", seed or 5489
    return method, seed


def enrich(segments, legacy, hints, emit):
    # Hits keep the legacy name and seed of a stream they map.
    legacy_names = {}
    for h in legacy:
        if "seed" in h and "method" in h:
            name = stream_name(h["method"], h["seed"])
            if name != (h["method"], h["seed"]):
                legacy_names[name] = h["method"], h["seed"]
    leads = {
        stream_name(h["method"], h["seed"])
        for h in legacy
        if h["rule"]
        in {
            "seeded_stream",
            "seeded_stream_affine",
            "chained_short_group_prng",
            "order_invariant_prng",
        }
        and "seed" in h
    }
    # Revisit only seeded columns to recover additional independent seed peaks.
    seeded_columns = {
        tuple(h["column"][:2])
        for h in legacy
        if "column" in h and h["rule"] in {"seeded_stream", "seeded_stream_affine"}
    }
    meta, bank = sdf.affine_prng_bank()
    # No legacy detector reads rows. A row lead is kept only if the stream's
    # prefix replays the row window within rounding, and a peak on a row pays
    # for the whole bank it was picked from unless the paper states the seed.
    row_leads = set()
    for a in segments:
        row = a.orientation == "row"
        if row:
            if len(a.x) < max(LOCATE_WINDOW, bank.shape[1]):
                continue
        elif (
            len(a.x) < 32 or (a.sheet, get_column_letter(a.index)) not in seeded_columns
        ):
            continue
        windows_x = sliding_window_view(a.x, bank.shape[1])
        for start in range(0, len(windows_x), 128):
            w = windows_x[start : start + 128]
            u = w - w.mean(axis=1, keepdims=True)
            u /= np.maximum(1e-30, np.linalg.norm(u, axis=1, keepdims=True))
            r = abs(u.astype(np.float32) @ bank.T)
            if not row:
                for idx in np.unique(r.argmax(axis=1)[r.max(axis=1) >= 0.945]):
                    leads.add(meta[idx])
                continue
            close = r.max(axis=1) >= 0.945
            for i, idx in zip(np.flatnonzero(close), r.argmax(axis=1)[close]):
                if meta[idx] not in row_leads and replay(
                    w[i], sdf._prng_stream(*meta[idx], bank.shape[1]), a.q
                ):
                    row_leads.add(meta[idx])
    leads |= row_leads
    streams = list(
        dict.fromkeys(
            [*sorted(leads), *((m, s) for s in hints for m in sdf.PRNG_METHODS)]
        )
    )
    if not streams or not segments:
        return
    trials = max(1, len(streams) * sum(len(a.x) for a in segments))
    screen = Screen(segments)
    layouts = 0
    for method, seed in streams[:160]:
        z = sdf._prng_stream(method, seed, sum(len(a.x) for a in segments))
        label, label_seed = legacy_names.get((method, seed), (method, seed))
        # MATLAB's rng(0) is the twister's reference seed 5489.
        disclosed = (
            seed in hints
            or label_seed in hints
            or (method == "numpy/MATLAB uniform" and seed == 5489 and 0 in hints)
        )
        cursor = 0
        anchor = None
        found = []
        for a in segments:
            n = len(a.x)

            def report(
                mode,
                fit,
                rule="seeded_stream_affine",
                *,
                a=a,
                method=label,
                seed=label_seed,
                threshold=None,
                **extra,
            ):
                if "loc" in fit:
                    # Cells covered, counting deleted outliers; draws = cells.
                    # The threshold is the one this detector applied, so
                    # layout() can re-check it on the part's own cells.
                    span = n if "draw_offset" in extra else fit["n"]
                    found.append(
                        dict(
                            segment=a,
                            mode=mode,
                            offset=fit.get("offset", 0),
                            span=span,
                            threshold=threshold,
                            draw_offset=extra.get("draw_offset", 0),
                            loc=fit["loc"],
                            scale=fit["scale"],
                            floor=fit.get("floor"),
                            outlier_rows=extra.get(
                                "outlier_rows", fit.get("outlier_rows", [])
                            ),
                        )
                    )
                emit(
                    rule,
                    a,
                    method=method,
                    seed=seed,
                    match_mode=mode,
                    seed_disclosed=disclosed,
                    **fit,
                    **extra,
                )

            if cursor and a.sheet == anchor.sheet and cursor + n <= len(z):
                draws = z[cursor : cursor + n]
                fit = replay(a.x, draws, a.q)
                if (
                    fit
                    and v8._bits(a.x, a.q, n) >= v8.MIN_BITS
                    and rows_hold(a, fit, z, v8.MIN_BITS, span=n, draw_offset=cursor)
                ):
                    report(
                        "continuation",
                        fit,
                        threshold=v8.MIN_BITS,
                        draw_offset=cursor,
                        anchor=anchor.ref,
                    )
                    cursor += n
                    continue
                if 10 <= n <= 15:
                    pair_threshold = v8.MIN_BITS + math.log2(math.comb(n, 2))
                    for drop in combinations(range(n), 2):
                        fit = replay(np.delete(a.x, drop), np.delete(draws, drop), a.q)
                        outliers = [a.start + t for t in drop]
                        if (
                            fit
                            and v8._bits(a.x, a.q, n - 2) >= pair_threshold
                            and rows_hold(
                                a,
                                fit,
                                z,
                                pair_threshold,
                                span=n,
                                draw_offset=cursor,
                                outlier_rows=outliers,
                            )
                        ):
                            report(
                                "two_deletions",
                                fit,
                                "chained_short_group_prng",
                                threshold=pair_threshold,
                                draw_offset=cursor,
                                anchor=anchor.ref,
                                outlier_rows=outliers,
                                T_local=trials * math.comb(n, 2),
                            )
                            break
            cursor = 0
            for fit in peaks(a, z):
                local_trials = trials * (fit["n"] if "outlier_rows" in fit else 1)
                if a.orientation == "row" and not disclosed:
                    local_trials *= len(meta)
                # Rows are new here: score them on the matched cells only.
                spread = (
                    a.x[fit["offset"] : fit["offset"] + fit["n"]]
                    if a.orientation == "row"
                    else a.x
                )
                peak_threshold = v8.MIN_BITS + math.log2(local_trials)
                if v8._bits(
                    spread, a.q, fit["n"] - len(fit.get("outlier_rows", []))
                ) < peak_threshold or not rows_hold(
                    a,
                    fit,
                    z,
                    peak_threshold,
                    offset=fit["offset"],
                    span=fit["n"],
                    draw_offset=0,
                    outlier_rows=fit.get("outlier_rows", []),
                    floor=fit["floor"],
                ):
                    continue
                report(
                    "floor" if fit["floor"] is not None else "peak",
                    fit,
                    threshold=peak_threshold,
                    T_local=local_trials,
                )
                cursor = fit["n"]
                anchor = a
            if a.ids and n >= 24 and (method, seed) in leads:
                candidates = defaultdict(list)
                for p in segments:
                    if p.sheet != a.sheet and p.ids and len(p.x) >= n:
                        candidates[p.sheet].append(p)
                for group in list(candidates.values())[:5]:
                    if fit := ols(a, group[:5], z[:n]):
                        report("ols_residual", fit)
        if found:
            if layouts == LAYOUT_STREAMS:
                LOG.info("v9 layout cap: %s %s not mapped", method, seed)
                continue
            layouts += 1
            layout(
                found,
                screen,
                stream=(method, seed),
                label=(label, label_seed),
                z=z,
                trials=trials,
                disclosed=disclosed,
                emit=emit,
            )


class Screen:
    """Unit-normalised start windows of every trace, built once per workbook."""

    def __init__(self, segments):
        self.parts, starts = [], []
        for a in segments:
            if (
                v8.HELPER.search(a.label)
                or v8.HELPER.search(a.sheet)
                or len(a.x) < LOCATE_WINDOW
            ):
                continue
            u = unit_windows(a.x)
            self.parts.append((a, len(starts), len(u)))
            starts.extend(u)
        self.starts = np.array(starts, np.float32).reshape(-1, LOCATE_WINDOW)

    def candidates(self, windows, skip):
        """(segment, start, draw) pairs whose windows correlate at 0.99 or more."""
        hits = defaultdict(list)
        owner = np.repeat(np.arange(len(self.parts)), [n for _, _, n in self.parts])
        base = np.array([b for _, b, _ in self.parts], int)
        for lo in range(0, len(self.starts), 1024):
            corr = abs(self.starts[lo : lo + 1024] @ windows.T)
            for i, p in zip(*np.nonzero(corr >= 0.99)):
                k = owner[lo + i]
                a = self.parts[k][0]
                if id(a) not in skip:
                    hits[id(a)].append((lo + i - base[k], int(p)))
        return [(a, hits[id(a)]) for a, _, _ in self.parts if hits.get(id(a))]


def unit_windows(x, limit=LOCATE_STARTS):
    u = sliding_window_view(x, LOCATE_WINDOW)[:limit]
    u = u - u.mean(axis=1, keepdims=True)
    return u / np.maximum(1e-30, np.linalg.norm(u, axis=1, keepdims=True))


def strict(y, draws, q, floor=None):
    """replay() on values re-centred on the rounding grid, so an offset (say
    1e13 + one-decimal values) does not widen replay()'s 1e-13 * max|y|
    slack beyond the rounding step. The slack that remains comes from the
    spread; resolution() charges it in the bits."""
    c = float(np.round(np.median(y) / q) * q)
    fit = replay(y - c, draws, q, None if floor is None else floor - c)
    if fit:
        return dict(fit, loc=fit["loc"] + c, floor=floor)
    return None


def resolution(y, q):
    """The step a strict() match actually pins each cell to: the rounding
    step, or replay()'s slack on the spread when that is wider (values with
    14 or more significant digits). Unrelated cells that agree only within
    that slack carry no evidence."""
    return max(q, 2e-13 * float(np.max(abs(y - np.median(y)))))


def verify(y, draws, q):
    """Longest prefix of y that strict() accepts against draws: the whole of
    it if possible, else by binary search (replay() is quadratic, about 0.1 s
    for 4000 cells)."""
    m = min(len(y), len(draws))
    fit = strict(y[:m], draws[:m], q) if m >= LOCATE_WINDOW else None
    if fit:
        return m, fit
    left, right, best = LOCATE_WINDOW - 1, m, None
    while right - left > 1:
        n = (right + left) // 2
        fit = strict(y[:n], draws[:n], q)
        if fit:
            left, best = n, fit
        else:
            right = n
    return left, best


def locate(x, q, pairs, z, threshold, stop=None):
    """Verify screened (start, draw) pairs; yield non-overlapping runs in start order."""
    end = 0
    for s, p in sorted(pairs):
        if s < end:
            continue
        left, best = verify(x[s:stop], z[p:], q)
        # Score the run on its own spread, not the whole trace's.
        run = x[s : s + left]
        if best and v8._bits(run, resolution(run, q), left) >= threshold:
            end = s + left
            yield dict(
                best, offset=int(s), span=left, draw_offset=int(p), threshold=threshold
            )


def cells(a, offset, span):
    first, last = a.start + offset, a.start + offset + span - 1
    if a.orientation == "row":
        return f"{get_column_letter(first)}{a.index}:{get_column_letter(last)}{a.index}"
    letter = get_column_letter(a.index)
    return f"{letter}{first}:{letter}{last}"


def rows_hold(a, fit, z, threshold, *, span, draw_offset, offset=0, **part):
    """Rows are new to these detectors, so a row hit must also fit strictly
    on its retained cells and reach its detector's threshold there; the
    strict line then replaces replay()'s in the hit. Columns pass unchanged."""
    if a.orientation != "row":
        return True
    bits, strict_fit = strength(
        dict(segment=a, offset=offset, span=span, draw_offset=draw_offset, **part), z
    )
    if bits < threshold:
        return False
    fit.update(loc=strict_fit["loc"], scale=strict_fit["scale"])
    return True


def retained(f):
    """Cell offsets of a part within its span, without deleted outliers."""
    a = f["segment"]
    dropped = {r - a.start - f["offset"] for r in f.get("outlier_rows", [])}
    return np.array([t for t in range(f["span"]) if t not in dropped], int)


def ulps(y):
    """About two units in the last place at the trace's largest magnitude."""
    return 2 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(y))))


def finest_step(y):
    """The decimal step every cell is rounded to, to two ulps (v8._precision
    accepts 95% of cells; a coarser step on most cells proves nothing about
    the rest). A part printed at mixed precision is held to its finest step
    and usually fails: conservative. Unrounded values get ulps."""
    tol = ulps(y)
    for d in range(20):
        if 10.0**-d < tol:
            break
        if np.all(abs(y - y.round(d)) <= tol):
            return 10.0**-d
    return tol


def strength(f, z):
    """Re-verify one part strictly on its own retained cells at their finest
    step, widened by two ulps for storage error and charged for it.
    Returns (bits, fit), or (0, None) if they fail."""
    a, t = f["segment"], retained(f)
    y, d = a.x[f["offset"] + t], z[f["draw_offset"] + t]
    q = finest_step(y) + ulps(y)
    fit = strict(y, d, q, f.get("floor"))
    if fit:
        return v8._bits(y, resolution(y, q), len(y)), fit
    return 0.0, None


def layout(found, screen, *, stream, label, z, trials, disclosed, emit):
    """One hit per anchored stream listing every trace it explains, wherever it starts.

    Continuation follows only the trace right after an anchor, so an unrelated
    column in between, a shuffled column order or a row-major layout ends the
    chain; and the separate seeded_stream_affine hits share one scanner name,
    which the worker stores once per paper.
    """
    longest = max(len(a.x) for a, _, _ in screen.parts) if screen.parts else 0
    if len(z) < LOCATE_DRAWS + longest:
        z = sdf._prng_stream(*stream, LOCATE_DRAWS + longest)
    windows = unit_windows(z[:LOCATE_DRAWS], None).astype(np.float32)
    trials = trials * LOCATE_DRAWS * LOCATE_STARTS
    threshold = v8.MIN_BITS + math.log2(trials)
    found = list(found)
    for a, pairs in screen.candidates(windows, {id(f["segment"]) for f in found}):
        found.extend(
            dict(fit, segment=a, mode="located")
            for fit in locate(a.x, a.q, pairs, z, threshold)
        )
    # Gaps of every matched trace (before, between and after its runs), until
    # no gap yields another run. Traces with no match are screened only from
    # their first LOCATE_STARTS cells.
    queue = list({id(f["segment"]): f["segment"] for f in found}.values())
    while queue:
        a = queue.pop()
        if v8.HELPER.search(a.label):
            continue
        taken = sorted(
            (f["offset"], f["offset"] + f["span"]) for f in found if f["segment"] is a
        )
        edges = [0, *[e for span in taken for e in span], len(a.x)]
        for lo, hi in zip(edges[::2], edges[1::2]):
            if hi - lo < LOCATE_WINDOW:
                continue
            u = unit_windows(a.x[lo:hi]).astype(np.float32)
            pairs = [
                (lo + i, int(p))
                for i, p in zip(*np.nonzero(abs(u @ windows.T) >= 0.99))
            ]
            more = [
                dict(fit, segment=a, mode="located")
                for fit in locate(a.x, a.q, pairs, z, threshold, stop=hi)
            ]
            if more:
                found.extend(more)
                queue.append(a)
                break
    # Plotting jitter, permutations and the like are legitimate streams. Every
    # other part is re-verified strictly on its own retained cells and must
    # still reach the threshold its detector applied (peaks() scores a column
    # on its whole spread, which unrelated values can inflate).
    kept = []
    for f in found:
        if v8.HELPER.search(f["segment"].label) or v8.HELPER.search(f["segment"].sheet):
            continue
        bits, fit = strength(f, z)
        if bits >= f["threshold"]:
            kept.append(
                dict(f, loc=fit["loc"], scale=fit["scale"], q=fit["q"], bits=bits)
            )
    found = kept
    draws = set()
    for f in found:
        draws.update((f["draw_offset"] + retained(f)).tolist())
    # Copies of one run (unit conversions, averages, repeated templates) are
    # one piece of evidence: report only when the stream spans more than that.
    # This also hides one seed reused for two groups with different location
    # and scale, which cannot be told apart from an offset unit conversion.
    # A shifted copy plus a stray matching cell adds a draw or two: require at
    # least a window's worth of new draws (or the shortest part's).
    if not found:
        return
    sizes = [len(retained(f)) for f in found]
    if len(draws) - max(sizes) < min(LOCATE_WINDOW, min(sizes)):
        return
    found.sort(key=lambda f: (f["draw_offset"], f["segment"].ref))
    covered, parts = [], []
    for f in found:
        a, lo = f["segment"], f["draw_offset"]
        hi = lo + f["span"]
        parts.append(
            dict(
                a=a.ref,
                mode=f["mode"],
                cells=cells(a, f["offset"], f["span"]),
                draws=[lo, hi - 1],
                n=f["span"],
                loc=f["loc"],
                scale=f["scale"],
                q=f["q"],
                bits=round(f["bits"], 1),
                floor=f.get("floor"),
                outlier_rows=f.get("outlier_rows", []),
                reuses_draws=any(lo < b and c < hi for c, b in covered),
            )
        )
        covered.append((lo, hi))
    emit(
        "seeded_stream_layout",
        None,
        method=label[0],
        seed=label[1],
        match_mode="layout",
        seed_disclosed=disclosed,
        n_segments=len(parts),
        n_cells=sum(p["n"] for p in parts),
        distinct_draws=len(draws),
        segments=parts[:64],
        segments_truncated=len(parts) > 64,
        T_local=trials,
    )


MASS = re.compile(r"mass\s*defect|exact\s*mass|m\s*/\s*z", re.IGNORECASE)
AXIS_LABEL = re.compile(
    r"\b(?:wave\s*(?:length|number)|time|minutes?|min|seconds?|sec|nm|cm\s*\^?[-−]1|cm⁻¹|potential|temp(?:erature)?|hours?|hr|frequency|voltage|axis|index)\b",
    re.IGNORECASE,
)
DERIVED = re.compile(
    r"%|\b(?:mean|average|avg|sd|sem|total|sum|norm|delta|diff|fold|log|ratio|calibrat|baseline|blank|bg|background|pct|percent)\w*",
    re.IGNORECASE,
)
OFFSET = re.compile(
    r"=\s*\$?([A-Z]{1,3})\$?(\d+)\s*([+-])\s*((?:\d*\.\d+|\d+\.?)(?:E[+-]?\d+)?)\s*",
    re.IGNORECASE,
)
DISPLAY = re.compile(
    r"offsets?\s+for\s+clarity|vertically\s+shifted|\bstacked\b", re.IGNORECASE
)


def precise(x):
    return np.count_nonzero(abs(x - x.round(2)) > 1e-6) >= 0.7 * len(x)


def tails(x):
    # Floor residues work across zero. Never round two nearby tails into one.
    for value in x:
        if abs(value) >= 1e9 or 0 < abs(value) < 1e-15:
            yield None
        else:
            residue = Decimal(str(float(value))) % 1
            yield residue + 1 if residue < 0 else residue


def formula_offsets(sheet, data, labels, formulas, emit):
    # sdf.sheets uses openpyxl's raw worksheet XML reader (data_only=False).
    # Its shared-formula Translator expands each empty <f si=...> at its own
    # coordinate, independently of the optional cached numeric result.
    for (j, seg), entries in formulas.items():
        label = labels.get((j, seg), "")
        if excluded(label) or DERIVED.search(label) or AXIS_LABEL.search(label):
            continue
        matches = []
        for row, expression in entries:
            m = OFFSET.fullmatch(expression)
            if not m or int(m[2]) != row:
                continue
            source = column_index_from_string(m[1].upper())
            key = source, seg
            header = labels.get(key, "")
            if (
                source == j
                or row not in data.get(key, {})
                or excluded(header)
                or DERIVED.search(header)
                or AXIS_LABEL.search(header)
            ):
                continue
            delta = float(m[3] + m[4])
            if math.isfinite(delta) and delta:
                matches.append((row, source, delta, expression))
        for (_, source), group in groupby(
            enumerate(matches), lambda t: (t[1][0] - t[0], t[1][1])
        ):
            block = [item for _, item in group]
            parts = [(d, len(list(g))) for d, g in groupby(block, lambda item: item[2])]
            if len(block) >= 4 and all(n >= 2 for _, n in parts):
                start = block[0][0]
                a = Segment(
                    sheet,
                    "column",
                    source,
                    start,
                    labels.get((source, seg), ""),
                    np.array([data[source, seg][item[0]] for item in block]),
                    0,
                )
                emit(
                    "shared_formula_offset",
                    a,
                    b=[sheet, "column", j, start, block[-1][0], label],
                    n=len(block),
                    offsets=parts[:16],
                    formula=block[0][3],
                )


def display_note(path):
    # Captions can be outside the data rectangle or overwritten by headers.
    if path.suffix.lower() != ".xlsx":
        with path.open("rb") as stream:
            text = stream.read(8 << 20).decode(errors="ignore")
        if path.suffix.lower() in (".xml", ".nxml"):
            text = " ".join(
                re.findall(r"<caption\b[^>]*>(.*?)</caption>", text, re.DOTALL)
            )
            text = re.sub(r"<[^>]*>", " ", text)
        return bool(DISPLAY.search(text))
    with zipfile.ZipFile(path) as book:
        if sum(i.file_size for i in book.infolist()) > 256 << 20:
            raise ValueError("oversize workbook")
        for name in book.namelist():
            if (
                name == "xl/sharedStrings.xml"
                or name.startswith("xl/worksheets/")
                and name.endswith(".xml")
            ):
                with book.open(name) as stream:
                    overlap = ""
                    while chunk := stream.read(65536):
                        text = overlap + chunk.decode(errors="ignore")
                        if DISPLAY.search(text):
                            return True
                        overlap = text[-100:]
    return False


class CrossSheets:
    def __init__(self):
        self.windows = {}
        self.axes = defaultdict(list)

    def fraction(self, asset, a, residues, emit):
        # One witness per fixed-size key bounds work even for repetitive grids.
        # Merge consecutive window hits on the same diagonal before validation.
        spans = {}
        for i in range(len(residues) - 4):
            window = tuple(residues[i : i + 5])
            if len(set(window)) < 4:
                window = tuple(residues[i : i + 8])
                if len(window) < 8:
                    continue
            if None in window:
                continue
            key = a.orientation, window
            other, b, j = self.windows.setdefault(key, (asset, a, i))
            if (other, b.sheet) == (asset, a.sheet):
                continue
            diagonal = b, j - i
            if diagonal in spans and spans[diagonal][1] >= i:
                spans[diagonal][1] = max(spans[diagonal][1], i + len(window))
            else:
                if diagonal in spans:
                    self.match(a, b, other, j - i, *spans[diagonal][:2], residues, emit)
                spans[diagonal] = [i, i + len(window), other]
        for (b, shift), (start, stop, other) in spans.items():
            self.match(a, b, other, shift, start, stop, residues, emit)

    @staticmethod
    def match(a, b, other, shift, start, stop, residues, emit):
        n = stop - start
        if Counter(residues[start:stop]).most_common(1)[0][1] >= 0.7 * n:
            return
        x = a.x[start:stop]
        y = b.x[start + shift : stop + shift]
        if not precise(x) or not precise(y) or np.count_nonzero(x != y) < 5:
            return
        emit(
            "cross_sheet_fractional_tail",
            a,
            b=b.ref,
            b_asset=other,
            n=n,
            starts=[a.start + start, b.start + start + shift],
            offsets=np.rint(y - x).astype(int)[:12].tolist(),
        )

    def series(self, asset, sheet, data, labels, emit):
        axis = {}
        for key in sorted(data):
            j, seg = key
            label = labels.get(key, "")
            values = data[key]
            if AXIS_LABEL.search(label):
                axis[seg] = key
                continue
            if (
                seg not in axis
                or len(values) < 20
                or not label
                or excluded(label)
                or DERIVED.search(label)
            ):
                continue
            axis_key = axis[seg]
            points = [(data[axis_key][r], r) for r in values if r in data[axis_key]]
            rows = dict(points)
            if len(rows) < 20 or len(rows) != len(points):
                continue
            name = label.strip().casefold()
            x = np.array(sorted(rows))
            y = np.array([values[rows[t]] for t in x])
            if sdf._is_monotonic(y):
                continue
            a = Segment(sheet, "column", j, min(rows.values()), label, y, 0)
            family = AXIS_LABEL.search(labels[axis_key]).group().casefold()
            for other, b, b_axis, bx, block in self.axes[family]:
                if (asset, sheet, axis_key) == (
                    other,
                    b.sheet,
                    block,
                ) or b.label.strip().casefold() == name:
                    continue
                common, ia, ib = np.intersect1d(
                    x, bx, assume_unique=True, return_indices=True
                )
                if len(common) < 20:
                    continue
                u, v = y[ia], b.x[ib]
                d = v - u
                tol = 1e-4 * min(np.ptp(u), np.ptp(v))
                for left, right in runs(abs(np.diff(d)) <= 2 * tol):
                    right += 1
                    if right - left < 20:
                        continue
                    p, q = u[left:right], v[left:right]
                    delta = float(np.median(q - p))
                    residual = float(abs(q - p - delta).max())
                    scale = float(min(np.ptp(p), np.ptp(q)))
                    if (
                        abs(delta) > 1e-9
                        and residual <= 1e-4 * scale
                        and residual < abs(delta)
                        and min(len(set(p)), len(set(q))) >= 20
                        and not sdf._is_monotonic(p)
                        and not sdf._is_monotonic(q)
                    ):
                        emit(
                            "cross_sheet_x_joined_offset",
                            a,
                            b=b.ref,
                            b_asset=other,
                            axes=[axis_key[0], b_axis],
                            n=int(right - left),
                            delta=delta,
                            x_range=[float(common[left]), float(common[right - 1])],
                            max_residual=residual,
                            scale=scale,
                        )
            self.axes[family].append((asset, a, axis_key[0], x, axis_key))


class Paper(v8.Paper):
    def __init__(self, hints=()):
        super().__init__()
        self.cross = CrossSheets()
        self.display = False
        self.hints = hints
        self.shadow = defaultdict(list)
        self.drops = Counter()
        self.begin("")

    def begin(self, asset):
        self.asset = asset
        self.segments = []
        self.rows = []
        self.remaining = 900
        self.trace_left = 40000

    def emit(self, rule, a, **evidence):
        if len(self.shadow[rule]) >= 16:
            self.drops[rule] += 1
            return
        module = (
            "source_data_v9"
            if rule in V9_RULES
            else "source_data_v8"
            if rule in v8.V8_RULES
            else "source_data_v6"
        )
        if rule == "cross_sheet_fractional_tail" and a and a.orientation == "column":
            # Adjacent diagonals describe one time-by-replicate rectangle.
            for hit in self.shadow[rule]:
                width = hit.get("replicates", 1)
                if (
                    hit.get("asset") == self.asset
                    and hit["a"][:2] == a.ref[:2]
                    and hit["a"][2] + width == a.index
                    and hit["b"][:2] == evidence["b"][:2]
                    and hit["b"][2] + width == evidence["b"][2]
                    and all(hit[k] == evidence[k] for k in ("b_asset", "starts", "n"))
                ):
                    hit["replicates"] = width + 1
                    hit.setdefault("replicate_offsets", [hit["offsets"]]).append(
                        evidence["offsets"]
                    )
                    return
        self.shadow[rule].append(
            dict(
                rule=rule,
                module=module,
                asset=self.asset,
                score=0.98,
                **({"a": a.ref} if a else {}),
                **evidence,
            )
        )

    def sheet(self, asset, sheet, data, labels, formulas, *, ids, master, seeded, xlsx):
        super().sheet(
            asset,
            sheet,
            data,
            labels,
            formulas,
            ids=ids,
            master=master,
            seeded=seeded,
            xlsx=xlsx,
        )
        if xlsx:
            formula_offsets(sheet, data, labels, formulas, self.emit)
        if not self.display and not any(
            DISPLAY.search(t) for t in (sheet, *labels.values())
        ):
            self.cross.series(asset, sheet, data, labels, self.emit)
            self.fractions(asset, sheet, data, labels, ids)
        if not self.remaining:
            self.drops["sheets"] += 1
            return
        matrix = np.full((4000, 64), np.nan)
        height = width = 0
        headers = {}
        for key, col in data.items():
            j, _ = key
            if j > 64:
                continue
            headers[j - 1] = labels.get(key, "")
            width = max(width, j)
            for r, value in col.items():
                if r <= 4000:
                    matrix[r - 1, j - 1] = value
                    height = max(height, r)
        for (j, _), entries in formulas.items():
            if j <= 64 and entries:
                width = max(width, j)
                height = max(
                    height, max((r for r, _ in entries if r <= 4000), default=0)
                )
        usage = formulas_into(matrix, formulas)
        matrix = matrix[:height, :width]
        rows = 0
        for i, x in enumerate(matrix):
            label = ids.get(i + 1, "")
            if excluded(label) or v8.HELPER.search(label) or v8.HELPER.search(sheet):
                continue
            for l, r in runs(np.isfinite(x)):
                y = x[l:r]
                if (
                    r - l < LOCATE_WINDOW
                    or sdf._is_monotonic(y)
                    or np.unique(y).size < 8
                ):
                    continue
                if rows == ROW_TRACES or len(self.rows) == ROW_TRACES_BOOK:
                    self.drops["row_traces"] += 1
                    continue
                rows += 1
                self.rows.append(
                    Segment(
                        sheet,
                        "row",
                        i + 1,
                        int(l) + 1,
                        label,
                        y.copy(),
                        v8._precision(y),
                    )
                )
        budget = min(80, self.remaining)
        for orientation, values, names in (
            ("column", matrix.T, headers),
            ("row", matrix, {r - 1: v for r, v in ids.items()}),
        ):
            groups = defaultdict(list)
            by_length = defaultdict(list)
            for i, x in enumerate(values):
                if not budget:
                    self.drops["segments"] += 1
                    break
                label = names.get(i, "")
                if excluded(label):
                    continue
                for l, r in runs(np.isfinite(x)):
                    # Short columns can contribute only to a keyed multi-block pool.
                    if r - l < (5 if orientation == "column" else 8):
                        continue
                    y = x[l:r]
                    if sdf._is_monotonic(y) or np.unique(y).size < 4:
                        continue
                    if not budget:
                        self.drops["segments"] += 1
                        break
                    budget -= 1
                    self.remaining -= 1
                    keys = ()
                    if orientation == "column":
                        keys = tuple(ids.get(t) for t in range(l + 1, r + 1))
                        if not all(keys) or len(set(keys)) != len(keys):
                            keys = ()
                    a = Segment(
                        sheet,
                        orientation,
                        i + 1,
                        int(l) + 1,
                        label,
                        y.copy(),
                        v8._precision(y),
                        keys,
                    )
                    if len(y) < 8:
                        if len(y) <= self.trace_left:
                            self.segments.append(a)
                            self.trace_left -= len(y)
                        continue
                    single(a, values, names, self.emit)
                    means(a, values, names, usage, self.emit)
                    group = groups[l, r]
                    for other in by_length[len(y)]:
                        if other.start == a.start or other.index == a.index:
                            compare(other, a, self.emit)
                    group.append(a)
                    by_length[len(y)].append(a)
                    if orientation == "column" and len(y) > self.trace_left:
                        self.drops["traces"] += 1
                    elif orientation == "column":
                        self.segments.append(a)
                        self.trace_left -= len(y)
            for group in groups.values():
                if len(group) >= 3:
                    windows(group, self.emit)

    def fractions(self, asset, sheet, data, labels, ids):
        rows = defaultdict(dict)
        for key, values in data.items():
            j, _ = key
            label = labels.get(key, "")
            if excluded(label) or MASS.search(label) or AXIS_LABEL.search(label):
                continue
            if len(values) >= 5:
                residues = list(tails(values.values()))
                # A column-specific background also repeats horizontally on
                # every row. Remove it before indexing either orientation.
                if Counter(residues).most_common(1)[0][1] >= 0.7 * len(residues):
                    continue
                self.tail_runs(asset, sheet, "column", j, label, values, residues)
            if len(data) >= 5:
                for r, value in values.items():
                    rows[r][j] = value
        for r, values in rows.items():
            label = ids.get(r, "")
            if len(values) >= 5 and not MASS.search(label) and not excluded(label):
                self.tail_runs(
                    asset, sheet, "row", r, label, values, list(tails(values.values()))
                )

    def tail_runs(self, asset, sheet, orientation, index, label, values, residues):
        for gap, group in groupby(enumerate(values), lambda pair: pair[1] - pair[0]):
            coords = [r for _, r in group]
            if len(coords) < 5:
                continue
            x = np.array([values[r] for r in coords], dtype=float)
            if np.count_nonzero(abs(x - x.round(2)) > 1e-6) >= 4:
                a = Segment(sheet, orientation, index, coords[0], label, x, 0)
                start = coords[0] - gap
                self.cross.fraction(
                    asset, a, residues[start : start + len(x)], self.emit
                )

    def end(self, legacy):
        pooled(self.segments, self.emit)
        local = [h for h in self.hits if h.get("asset") == self.asset]
        enrich(
            [a for a in self.segments if len(a.x) >= 8] + self.rows,
            legacy + local,
            self.hints,
            self.emit,
        )

    def results(self):
        if self.drops:
            LOG.info("v9 cap drops %s", dict(self.drops))
        return [hit for group in self.shadow.values() for hit in group]


def scan_paper(paths, *, disclosed=(), xml=(), only=False):
    """Use the legacy parser once and add bounded sheet callbacks before reduction."""
    xml = tuple(map(Path, xml))
    paper = Paper(seed_hints(xml))
    caption = any(display_note(p) for p in xml)
    seen = set()
    hits = []
    for path in map(Path, paths):
        key = hashlib.sha256(path.read_bytes()).digest(), path.name in disclosed
        if key in seen:
            continue
        seen.add(key)
        paper.begin(path.name)
        paper.display = caption or display_note(path)
        legacy = sdf._scan_book(path, paper, key[1])
        paper.end(legacy)
        hits.extend(legacy)
    hits.extend(paper.finish())
    shadow = paper.results()
    if only:
        return shadow
    return shadow + hits


def scan(path):
    return scan_paper([path], only=True)
