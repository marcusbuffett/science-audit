from __future__ import annotations

import argparse
import heapq
import json
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, islice, pairwise
from pathlib import Path

import numpy as np
import pymupdf

from .. import safe_etree
from . import _pdf_safe
from . import source_data_forensics as sdf

MODULE = "discovery_flywheel_v18"
BH = "bh_rank_inversion"
F1 = "f1_single_component_ceiling"
SD = "complementary_proportion_sd_consistency"
GROWTH = "growth_rate_doubling_time_closure"
TAIL = "monotonic_axis_tail_splice"
RATIO = "piecewise_xrd_intensity_ratio_runs"
OVERLAY = "vector_pdf_occluded_na_polygon_overlay"
V18_RULES: set[str] = {BH, F1, SD, GROWTH, TAIL, RATIO, OVERLAY}
LOG = logging.getLogger(__name__)
MAX_ROWS = 20000
MAX_COLS = 128
BOOK_EXTS = {".csv", ".tsv", ".xlsx"}
XML_EXTS = {".xml", ".nxml"}


def _hit(rule, score, file, summary, **evidence):
    return {
        "rule": rule,
        "module": MODULE,
        "tier": "high",
        "score": score,
        "file": file,
        "asset": file,
        "summary": summary,
        "evidence": evidence,
    }


def _text(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ""
    return " ".join(str(value).split())


def _label(value):
    return re.sub(r"[_.\s‐‑–-]+", " ", _text(value).lower()).strip()


def _cell(row, col):
    return row[col] if col < len(row) else None


_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e([+-]?\d{1,3}))?", re.IGNORECASE)


def _number(cell):
    if isinstance(cell, str):
        s = cell.strip().removesuffix("%").strip().replace("−", "-")
        match = _NUMBER.fullmatch(s)
        if not match:
            return None
        value = float(s)
        decimals = len(s.lower().partition("e")[0].partition(".")[2])
        exponent = int(match[1] or 0) - decimals
        if exponent > 100:
            return None
        error = 0.5 * 10.0**exponent
    elif isinstance(cell, (float, int, np.number)) and not isinstance(cell, bool):
        value, error = float(cell), 1e-12
    else:
        return None
    if math.isfinite(value) and abs(value) <= 1e100:
        return value, error


@dataclass
class Table:
    file: str
    name: str
    rows: list
    caption: str = ""

    def hit(self, rule, score, summary, **evidence):
        return _hit(rule, score, self.file, summary, sheet=self.name, **evidence)


def _span(td, attribute):
    value = td.get(attribute, "1")
    return max(1, int(value)) if len(value) < 5 and value.isdecimal() else 1


def _xml_rows(table):
    spans = {}
    for r, tr in enumerate(islice(table.iterfind(".//{*}tr"), MAX_ROWS)):
        row = []
        for td in tr:
            if not td.tag.endswith(("td", "th")):
                continue
            while len(row) in spans and spans[len(row)][0] > r:
                row.append(spans[len(row)][1])
            if len(row) >= MAX_COLS:
                break
            value = _text("".join(td.itertext()))
            height = _span(td, "rowspan")
            for offset in range(min(_span(td, "colspan"), MAX_COLS - len(row))):
                cell = value if offset == 0 else None
                if height > 1:
                    spans[len(row)] = (r + height, cell)
                row.append(cell)
        yield row


def _xml_tables(path):
    if path.stat().st_size > 32 << 20:
        return
    root = safe_etree.parse(path).getroot()
    for index, wrap in enumerate(root.iterfind(".//{*}table-wrap"), 1):
        label = wrap.find("{*}label")
        name = (
            _text("".join(label.itertext())) if label is not None else f"Table {index}"
        )
        caption = " ".join(
            "".join(el.itertext())
            for el in wrap
            if el.tag.endswith(("caption", "table-wrap-foot"))
        )
        for table in wrap.iterfind(".//{*}table"):
            rows = list(_xml_rows(table))
            if rows:
                yield Table(path.name, name, rows, caption)


_RAW = re.compile(r"(?:(?:raw|nominal|unadjusted) ?)?p(?: ?val(?:ue)?)?")
_ADJ = re.compile(
    r"(?:p(?: ?val(?:ue)?)? ?adj(?:ust(?:ed)?)?|adj(?:usted)? ?p(?: ?val(?:ue)?)?|"
    r"(?:bh|fdr)(?: ?(?:adjusted|adj))?(?: ?p(?: ?val(?:ue)?)?)?|q ?val(?:ue)?)"
)
_GROUP = re.compile(
    r"(?:group|cohort|tissue|endpoint|pathway type|family|contrast|stratum)(?: id| name)?"
)
_MULTI = re.compile(
    r"\b(?:ihw|weighted|hierarchical|grouped|stratified|independent hypothesis weighting|"
    r"bonferroni|holm|multiple families|separate families)\b"
)
_SCORE = re.compile(r"f ?1(?: score)?")
_COMPONENT = re.compile(r"precision|ppv|recall|sensitivity|tpr")
_SCOPE = re.compile(r"\b(?:macro|micro|per class|class wise)\b")
_EXCLUDE_SCORE = re.compile(
    r"±|\+/-|\b(?:weighted|median|sd|s d|std|sem|standard deviation|f ?(?:beta|β|0[ .]5|2))\b"
)
_RATE = re.compile(r"\b(?:growth rate|r)\b")
_TIME = re.compile(r"\b(?:doubling time|generation time|t ?d)\b")
_UNITS = (r"days?|d", r"hours?|hrs?|h", r"minutes?|mins?", r"years?|yrs?|y")


def _unit(header):
    header = _TIME.sub("", header)
    found = [
        name
        for name, pattern in zip(("day", "hour", "minute", "year"), _UNITS)
        if re.search(rf"\b(?:{pattern})\b", header.replace("⁻", " ").replace("¹", " "))
    ]
    return found[0] if len(found) == 1 else None


def _pairs(headers, left, right):
    first = [i for i, h in enumerate(headers) if left(h)]
    second = [i for i, h in enumerate(headers) if right(h)]
    if len(first) == len(second) == 1 and first[0] != second[0]:
        yield first[0], second[0]
    elif len(first) == len(second):
        for a, b in zip(first, second):
            if abs(a - b) == 1:
                yield a, b


@dataclass
class PRow:
    row: int
    raw: float
    dr: float
    adj: float
    da: float


def _separated(upper, lower):
    return upper < lower and not math.isclose(upper, lower, rel_tol=1e-14)


def _inversions(rows):
    by_upper = iter(sorted(rows, key=lambda p: p.raw + p.dr))
    candidate = next(by_upper, None)
    best = []
    examples = []
    for j in sorted(rows, key=lambda p: p.raw - p.dr):
        while candidate and _separated(candidate.raw + candidate.dr, j.raw - j.dr):
            heapq.heappush(
                best, (candidate.adj - candidate.da, candidate.row, candidate)
            )
            if len(best) > 3:
                heapq.heappop(best)
            candidate = next(by_upper, None)
        for lower, _, i in best:
            if not _separated(j.adj + j.da, lower):
                continue
            examples.append([vars(i), vars(j)])
            if i.raw < 0.05 and i.adj > 0.05 > j.adj:
                return "threshold flip", examples
            if i.adj - j.adj >= max(0.01, 0.1 * j.adj) and j.raw >= 1.25 * max(
                i.raw, 1e-300
            ):
                return "clear inversion", examples
            if len(examples) == 3:
                return "three inversions", examples


def _bh(table, headers, start, stop):
    groups = [c for c, h in enumerate(headers) if _GROUP.fullmatch(h)]
    for a, b in _pairs(headers, _RAW.fullmatch, _ADJ.fullmatch):
        families = defaultdict(list)
        for r in range(start, stop + 1):
            row = table.rows[r] if r < stop else ()
            raw, adj = _number(_cell(row, a)), _number(_cell(row, b))
            key = tuple(_text(_cell(row, c)) for c in groups)
            if raw and adj and 0 < raw[0] <= 1 and 0 < adj[0] <= 1 and all(key):
                families[key].append(PRow(r + 1, *raw, *adj))
                continue
            for family, values in families.items():
                if len(values) >= 8 and (result := _inversions(values)):
                    reason, examples = result
                    yield table.hit(
                        BH,
                        0.97,
                        "Adjusted p-values reverse the raw p-value order within one group.",
                        columns=[a + 1, b + 1],
                        headers=[headers[a], headers[b]],
                        group=dict(zip((headers[c] for c in groups), family)),
                        n=len(values),
                        reason=reason,
                        examples=examples,
                    )
            families.clear()


def _fraction(cell, header):
    pair = _number(cell)
    if pair and 0 <= pair[0] <= 100:
        printed_percent = isinstance(cell, str) and ("%" in cell or "%" in header)
        scale = 100 if pair[0] > 1 or printed_percent else 1
        return pair[0] / scale, pair[1] / scale


def _metric(header):
    return _SCOPE.sub("", header).replace("averaged", "").strip(" (%)")


def _f1(table, headers, start, stop):
    metrics = [_metric(h) for h in headers]
    for scope in sorted({tuple(_SCOPE.findall(h)) for h in headers if "f" in h}):
        scoped = [
            m if tuple(_SCOPE.findall(h)) == scope else ""
            for h, m in zip(headers, metrics)
        ]
        fcols = [i for i, m in enumerate(scoped) if _SCORE.fullmatch(m)]
        if len(fcols) != 1:
            continue
        a = fcols[0]
        comp_cols = [
            (i, metric)
            for i, metric in enumerate(scoped)
            if _COMPONENT.fullmatch(metric) and scoped.count(metric) == 1
        ]
        prec_cols = [i for i, m in comp_cols if m in {"precision", "ppv"}]
        rec_cols = [i for i, m in comp_cols if m not in {"precision", "ppv"}]
        for b, metric in comp_cols:
            for r in range(start, stop):
                row = table.rows[r]
                if prec_cols and rec_cols and any(_fraction(_cell(row, p), headers[p]) for p in prec_cols) and any(_fraction(_cell(row, c), headers[c]) for c in rec_cols):
                    continue
                f = _fraction(_cell(row, a), headers[a])
                x = _fraction(_cell(row, b), headers[b])
                if (
                    not f
                    or not x
                    or any(
                        _EXCLUDE_SCORE.search(_label(v))
                        for v in row
                        if isinstance(v, str)
                    )
                ):
                    continue
                u = min(1.0, x[0] + x[1])
                ceiling = 2 * u / (1 + u)
                if f[0] - f[1] > ceiling + 0.005:
                    yield table.hit(
                        F1,
                        0.98,
                        f"Reported F1 exceeds the maximum possible given {metric}.",
                        row=r + 1,
                        columns=[a + 1, b + 1],
                        headers=[headers[a], headers[b]],
                        f1=f[0],
                        component=x[0],
                        half_ulp=[f[1], x[1]],
                        ceiling=ceiling,
                    )


def _predictions(rate, percent):
    times = {
        "ln(2)/r": math.log(2) / rate,
        "log10(2)/r": math.log10(2) / rate,
        "ln(2)/ln(1+r)": math.log(2) / math.log1p(rate),
        "ln(2)/ln(1+r/100)": math.log(2) / math.log1p(rate / 100),
    }
    if percent:
        times["ln(2)/(r/100)"] = math.log(2) / (rate / 100)
        times["log10(2)/(r/100)"] = math.log10(2) / (rate / 100)
    return times


def _growth(table, headers, start, stop):
    for a, b in _pairs(headers, _RATE.search, _TIME.search):
        unit = _unit(headers[a])
        if not unit or unit != _unit(headers[b]):
            continue
        valid = 0
        discrepancies = []
        for r in range(start, stop):
            row = table.rows[r]
            rate, time = _number(_cell(row, a)), _number(_cell(row, b))
            if not rate or not time:
                continue
            x, dx = rate
            t, dt = time
            if x <= dx or t <= dt or x - dx < 1e-100:
                continue
            valid += 1
            percent = (
                "%" in headers[a]
                or "%" in _text(_cell(row, a))
                or "percent" in headers[a]
            )
            error = min(
                max((t - dt) / hi - 1, 1 - (t + dt) / lo, 0)
                for lo, hi in zip(
                    _predictions(x + dx, percent).values(),
                    _predictions(x - dx, percent).values(),
                )
            )
            if error > 0.15:
                discrepancies.append(
                    {
                        "row": r + 1,
                        "rate": x,
                        "time": t,
                        "expected": _predictions(x, percent),
                        "half_ulp": [dx, dt],
                        "minimum_relative_error": error,
                    }
                )
        if valid >= 2 and (
            len(discrepancies) >= 2
            or any(d["minimum_relative_error"] > 0.30 for d in discrepancies)
        ):
            yield table.hit(
                GROWTH,
                0.94,
                "Doubling times disagree with the reported growth rates.",
                columns=[a + 1, b + 1],
                headers=[headers[a], headers[b]],
                unit=unit,
                valid=valid,
                mismatches=len(discrepancies),
                examples=discrepancies[:5],
            )


_BINARY = {
    frozenset(s.split())
    for s in (
        "yes no",
        "male female",
        "men women",
        "present absent",
        "positive negative",
    )
}
_MEAN_SD = re.compile(r"(\d*\.?\d+)\s*%?\s*(?:±|\+/-|\()\s*(\d*\.?\d+)\s*%?\s*\)?\s*%?")
_SD_CONTEXT = re.compile(r"±|\+/-|\b(?:sd|s d|standard deviation)\b")
_BAD_SD = re.compile(
    r"\b(?:median|iqr|ci|confidence interval|min max|range|sem|se|standard error)\b|n\s*\(\s*%"
)


def _binary_sd(table):
    headers = []
    for row in table.rows[:5]:
        if any(_MEAN_SD.fullmatch(_text(v)) or _number(v) for v in row):
            break
        headers.append(row)
    for r, (first, second) in enumerate(pairwise(table.rows)):
        labels = [_label(_cell(row, 0)).strip(" (%)") for row in (first, second)]
        if frozenset(labels) not in _BINARY:
            continue
        for c in range(1, min(len(first), len(second))):
            a, b = (_MEAN_SD.fullmatch(_text(row[c])) for row in (first, second))
            if not a or not b:
                continue
            context = _label(
                " ".join([table.caption] + [_text(_cell(row, c)) for row in headers])
            )
            if not _SD_CONTEXT.search(context) or _BAD_SD.search(context):
                continue
            numbers = [_number(s) for s in (*a.groups(), *b.groups())]
            if not all(numbers):
                continue
            (m1, _), (s1, e1), (m2, _), (s2, e2) = numbers
            scale = 100 if max(m1, m2) > 1 or "%" in a[0] + b[0] else 1
            if (
                abs(m1 + m2 - scale) > 0.01 * scale + 1e-12
                or max(m1, m2, s1, s2) > scale
            ):
                continue
            if (
                _separated(max(6 * max(e1, e2), 0.15 * max(s1, s2)), abs(s1 - s2))
                and abs(s1 - s2) + 1e-12 >= 0.005 * scale
            ):
                yield table.hit(
                    SD,
                    0.96,
                    "Complementary percentages have different standard deviations.",
                    rows=[r + 1, r + 2],
                    column=c + 1,
                    labels=labels,
                    values=[a[0], b[0]],
                    means=[m1, m2],
                    sd=[s1, s2],
                    scale=scale,
                )


_HEADER = re.compile(
    r"(?i)^(?:p|q|f|bh|adj|raw|nominal|unadjusted|micro|macro|per.class|class.wise|"
    r"t.?d\b)|growth.rate|doubling.time|generation.time"
)


def _statistics(table):
    candidates = []
    for r, row in enumerate(table.rows):
        if not any(isinstance(v, str) and _HEADER.search(v.strip()) for v in row):
            continue
        headers = [_label(v) for v in row]
        if (
            any(_ADJ.fullmatch(h) for h in headers)
            or any(_SCORE.fullmatch(_metric(h)) for h in headers)
            or any(_TIME.search(h) for h in headers)
        ):
            candidates.append((r, headers))
    for (r, headers), (stop, _) in pairwise([*candidates, (len(table.rows), [])]):
        context = _label(
            " ".join(
                [table.name, table.caption, *headers]
                + [
                    _text(v)
                    for row in table.rows[max(0, r - 2) : r]
                    for v in row
                    if isinstance(v, str)
                ]
            )
        )
        if not _MULTI.search(context):
            yield from _bh(table, headers, r + 1, stop)
        if not _EXCLUDE_SCORE.search(context):
            yield from _f1(table, headers, r + 1, stop)
        yield from _growth(table, headers, r + 1, stop)


_LOOP = re.compile(r"\b(?:cyclic|voltammetry|hysteresis|charge discharge|loops?|cv)\b")
_DERIVED = re.compile(
    r"\b(?:fit\w*|calc\w*|sim\w*|model\w*|norm\w*|(?:re)?scaled?|diff\w*|"
    r"resid\w*|bg|background|baseline|offset|shifted)\b"
)


@dataclass
class Curve:
    sheet: str
    start: int
    axis: int
    column: int
    x: np.ndarray
    y: np.ndarray
    dy: np.ndarray | None
    jump: int | None

    def ref(self, offset=0):
        return {
            "sheet": self.sheet,
            "columns": [self.axis + 1, self.column + 1],
            "start": self.start + offset,
        }


def _curves(table):
    if len(table.rows) < 12:
        return
    n = len(table.rows)
    width = max(map(len, table.rows))
    values = np.full((width, n), np.nan)
    errors = np.zeros_like(values)
    for r, row in enumerate(table.rows):
        for c, cell in enumerate(row):
            if cell is not None and (pair := _number(cell)):
                values[c, r], errors[c, r] = pair
    finite = np.isfinite(values)
    for c in range(width - 1):
        mask = finite[c] & finite[c + 1]
        for lo, hi in (
            np.flatnonzero(np.diff(mask, prepend=False, append=False))
            .reshape(-1, 2)
            .tolist()
        ):
            size = hi - lo
            if size < 12:
                continue
            x = values[c, lo:hi]
            dx = np.diff(x)
            bad = np.flatnonzero(dx * np.sign(dx[0]) <= 0)
            jump = None
            if len(bad):
                if len(bad) != 1 or dx[bad[0]] == 0:
                    continue
                jump = int(bad[0]) + 1
                if not 4 <= size - jump < 0.4 * size:
                    continue
            for j in range(c + 1, width):
                if j > c + 1 and (jump or size < 400 or not finite[j, lo:hi].all()):
                    break
                y = values[j, lo:hi]
                if j > c + 1:
                    steps = np.diff(y)
                    if np.all(steps > 0) or np.all(steps < 0):
                        break
                context = _label(
                    " ".join(
                        [table.name]
                        + [
                            _text(_cell(row, k))
                            for row in table.rows[max(0, lo - 4) : lo]
                            for k in (c, j)
                        ]
                    )
                )
                if _LOOP.search(context):
                    continue
                dy = None if _DERIVED.search(context) else errors[j, lo:hi]
                yield Curve(table.name, lo + 1, c, j, x, y, dy, jump)


def _tails(file, curves):
    for target in curves:
        k = target.jump
        if k is None:
            continue
        xs, ys = target.x[k:], target.y[k:]
        if np.count_nonzero(ys) < 4 or np.ptp(ys) == 0:
            continue
        for source in curves:
            if source.jump is not None or len(source.x) < len(xs):
                continue
            starts = np.flatnonzero(np.isclose(source.x, xs[0], atol=0, rtol=1e-9))
            match = False
            for i in starts.tolist():
                end = i + len(xs)
                if end > len(source.x):
                    break
                if np.allclose(source.x[i:end], xs, atol=0, rtol=1e-9) and np.allclose(
                    source.y[i:end], ys, atol=0, rtol=1e-9
                ):
                    yield _hit(
                        TAIL,
                        0.98,
                        file,
                        "After a single axis reversal, the remaining points match another curve.",
                        source=source.ref(i),
                        target=target.ref(k),
                        points=len(xs),
                        previous_x=float(target.x[k - 1]),
                        first_xy=[float(xs[0]), float(ys[0])],
                        last_xy=[float(xs[-1]), float(ys[-1])],
                    )
                    match = True
                    break
            if match:
                break


def _runs(a, b):
    ok = (a.y > 0) & (b.y > 0) & (a.y > a.dy) & (b.y > b.dy)
    if ok.sum() < 400:
        return
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = a.y / b.y
        lower = np.minimum(ratio * (1 - 1e-4), (a.y - a.dy) / (b.y + b.dy))
        upper = np.maximum(ratio * (1 + 1e-4), (a.y + a.dy) / (b.y - b.dy))
    ok &= np.isfinite(upper) & (lower > 0)
    compatible = (
        ok[1:] & ok[:-1] & (lower[1:] <= upper[:-1]) & (lower[:-1] <= upper[1:])
    )
    required = max(200, math.ceil(len(ok) / 2))
    if compatible.sum() < required - required // 40:
        return
    start = 0
    low, high = 0.0, math.inf
    for i, (valid, left, right) in enumerate(
        zip(ok.tolist() + [False], lower.tolist() + [0], upper.tolist() + [0])
    ):
        if not valid or left > high or right < low:
            if i - start >= 40:
                factor = min(high, max(low, float(np.median(ratio[start:i]))))
                yield start, i, factor
            start = i if valid else i + 1
            low, high = 0.0, math.inf
        if valid:
            low, high = max(low, left), min(high, right)


def _spectra(file, curves):
    axes = defaultdict(list)
    for curve in curves:
        if curve.jump is not None or len(curve.x) < 400 or curve.dy is None:
            continue
        diffs = np.diff(curve.y)
        curvature = np.diff(diffs)
        if np.median(np.abs(curvature)) <= 0 or np.ptp(diffs) == 0:
            continue
        if np.ptp(curvature) <= 8 * np.spacing(np.max(np.abs(curve.y))):
            continue
        axes[curve.x.tobytes()].append(curve)
    for siblings in axes.values():
        for a, b in combinations(siblings, 2):
            chain = []
            for start, end, factor in _runs(a, b):
                if chain and (
                    chain[-1][1] != start
                    or abs(factor / chain[-1][2] - 1) < 0.02 - 1e-12
                ):
                    chain.clear()
                chain.append((start, end, factor))
                count = end - chain[0][0]
                if len(chain) >= 2 and count >= max(200, len(a.x) * 0.5):
                    yield _hit(
                        RATIO,
                        0.98,
                        file,
                        "Two traces on the same axis have consecutive runs with different fixed intensity ratios.",
                        numerator=a.ref(),
                        denominator=b.ref(),
                        points=len(a.x),
                        locked=count,
                        runs=[
                            {"start": a.start + i, "end": a.start + j - 1, "ratio": v}
                            for i, j, v in chain
                        ],
                    )
                    break


def _book(file, tables):
    curves = []
    for table in tables:
        yield from _statistics(table)
        curves.extend(_curves(table))
    yield from _tails(file, curves)
    yield from _spectra(file, curves)


def _tables(path):
    remaining = 400_000
    for name, raw, cached in islice(sdf.sheets(path), 64):
        rows = []
        stream = sdf._cached_rows(raw, cached) if cached is not None else raw
        for row in islice(stream, MAX_ROWS):
            row = row[:MAX_COLS]
            remaining -= max(1, len(row))
            if remaining < 0:
                return
            rows.append(row)
        yield Table(path.name, name, rows)


def _preloaded(sheet):
    rows = sheet.values[:MAX_ROWS, :MAX_COLS].tolist()
    for (r, c), text in sheet.text.items():
        if r <= len(rows) and c <= MAX_COLS:
            row = rows[r - 1]
            if c > len(row):
                row.extend([None] * (c - len(row)))
            row[c - 1] = text
    return Table(sheet.asset, sheet.name, rows)


@dataclass
class Polygon:
    box: tuple
    vertices: list
    area: float
    fill: tuple
    sequence: int
    items: int
    opacity: float


def _polygon(d, limit):
    if (
        d.get("fill") is None
        or not 0.9 <= (d.get("fill_opacity") or 0) <= 1
        or not d["rect"]
    ):
        return
    box = tuple(d["rect"])
    if not all(map(math.isfinite, box)) or (box[2] - box[0]) * (box[3] - box[1]) < 25:
        return
    items = d["items"]
    if len(items) == 1 and items[0][0] == "re":
        x, y, u, v = box
        vertices = [(x, y), (u, y), (u, v), (x, v)]
    elif len(items) >= 3 and all(item[0] == "l" for item in items):
        vertices = [item[1] for item in items]
        if any(a[2] != b[1] for a, b in pairwise(items)):
            return
        if items[-1][2] != vertices[0]:
            vertices.append(items[-1][2])
    else:
        return
    if len(set(vertices)) < 4 or not all(
        math.isfinite(v) for pt in vertices for v in pt
    ):
        return
    area = (
        abs(
            sum(
                x * v - y * u
                for (x, y), (u, v) in zip(vertices, vertices[1:] + vertices[:1])
            )
        )
        / 2
    )
    fill = tuple(d["fill"])
    if 25 <= area <= limit and len(fill) == 3 and all(map(math.isfinite, fill)):
        return Polygon(
            box, vertices, area, fill, d["seqno"], len(items), d["fill_opacity"]
        )


def _same_shape(a, b):
    if len(a.vertices) != len(b.vertices) or any(
        abs(x - y) > 0.5 for x, y in zip(a.box, b.box)
    ):
        return False
    for i, p in enumerate(b.vertices):
        if max(abs(x - y) for x, y in zip(a.vertices[0], p)) > 0.5:
            continue
        for step in (1, -1):
            if all(
                abs(x - u) <= 0.5 and abs(y - v) <= 0.5
                for j, (x, y) in enumerate(a.vertices)
                for u, v in [b.vertices[(i + step * j) % len(b.vertices)]]
            ):
                return True
    return False


def _cluster(top, polygons):
    if len(top.vertices) >= 8:
        return True
    x, y, u, v = top.box
    w, h = u - x, v - y
    seen = [(x, y)]
    for p in polygons:
        if (p.items == 1) != (top.items == 1):
            continue
        if not 0.2 * top.area <= p.area <= 5 * top.area:
            continue
        a, b, c, d = p.box
        if top.items == 1:
            if (
                abs(c - a - w) > 0.1 * w
                or abs(d - b - h) > 0.1 * h
                or abs(a - x) > 12 * w
                or abs(b - y) > 12 * h
            ):
                continue
            if any(abs(a - i) < 0.85 * w and abs(b - j) < 0.85 * h for i, j in seen):
                continue
        elif any(abs(a - i) <= 0.5 and abs(b - j) <= 0.5 for i, j in seen):
            continue
        seen.append((a, b))
        if len(seen) == 7:
            return True
    return False


def _overlays(file, page):
    limit = page.rect.get_area() * 0.4
    polygons = [p for d in page.get_cdrawings() if (p := _polygon(d, limit))]
    buckets = defaultdict(list)
    for top in polygons:
        key = math.floor(top.box[0])
        for bottom in (
            p for x in (key - 1, key, key + 1) for p in buckets[x, top.items]
        ):
            distance = math.dist(bottom.fill, top.fill)
            if distance < 0.15 or not _same_shape(bottom, top):
                continue
            if not _cluster(top, polygons):
                continue
            yield _hit(
                OVERLAY,
                0.95,
                file,
                "An opaque polygon covers the same shape in a different fill color.",
                page=page.number + 1,
                bbox=top.box,
                vertices=len(top.vertices),
                area=top.area,
                items=top.items,
                opacity=[bottom.opacity, top.opacity],
                sequence=[bottom.sequence, top.sequence],
                fills=[bottom.fill, top.fill],
                rgb_distance=distance,
            )
            break
        buckets[key, top.items].append(top)


def _pdf(path):
    try:
        with pymupdf.open(path) as doc:
            _pdf_safe.disable_struct_tree(doc)
            for i in range(min(20, len(doc))):
                page = doc[i]
                if _pdf_safe.page_stream_safe(page):
                    yield from _overlays(path.name, page)
    finally:
        _pdf_safe.shrink_store()


def _xml(path):
    for table in _xml_tables(path):
        yield from _statistics(table)
        yield from _binary_sd(table)


def scan_paper(
    xml_paths=(), workbook_paths=(), pdf_paths=(), loaded_sheets=None
) -> list[dict]:
    hits = []

    def collect(file, results):
        counts = defaultdict(int)
        try:
            for hit in results:
                if counts[hit["rule"]] < 5:
                    hits.append(hit)
                    counts[hit["rule"]] += 1
        except Exception:
            LOG.warning("Could not scan %s with %s", file, MODULE, exc_info=True)

    books = defaultdict(list)
    if loaded_sheets is not None:
        for sheet in loaded_sheets:
            books[sheet.asset].append(sheet)
        for file, sheets in books.items():
            collect(file, _book(file, map(_preloaded, sheets)))
    for path in map(Path, xml_paths):
        collect(path.name, _xml(path))
    for path in map(Path, workbook_paths):
        if path.suffix.lower() in BOOK_EXTS and path.name not in books:
            collect(path.name, _book(path.name, _tables(path)))
    for path in map(Path, pdf_paths):
        collect(path.name, _pdf(path))
    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    paths = sorted(p for p in parser.parse_args().directory.rglob("*") if p.is_file())
    hits = scan_paper(
        [p for p in paths if p.suffix.lower() in XML_EXTS],
        [p for p in paths if p.suffix.lower() in BOOK_EXTS],
        [p for p in paths if p.suffix.lower() == ".pdf"],
    )
    print(json.dumps(hits, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
