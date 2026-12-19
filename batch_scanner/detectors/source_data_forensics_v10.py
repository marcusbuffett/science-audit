"""High-precision v10 workbook checks. All coordinates are one-based and inclusive.

v10 reads each workbook once more through a small bounded loader (formula text and
cached values side by side) instead of extending the legacy per-sheet callbacks.
Every rule shares the same false-positive filters: low-denominator grids,
block-local summary/axis headers, evenly or log-spaced axes, percent baselines and
power-of-ten unit conversions.
"""

import hashlib
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import cached_property
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from openpyxl.utils import column_index_from_string, range_boundaries
from openpyxl.worksheet.formula import ArrayFormula
from scipy.stats import binom, chi2, fisher_exact

from . import source_data_forensics as sdf
from . import source_data_forensics_v8 as v8
from . import source_data_forensics_v9 as v9

MODULE = "source_data_v10"
V10_NEW_RULES = {
    "opposing_group_offset_formula",
    "rank1_synthetic_replicates",
    "paired_curve_xshift_or_isotherm_grid",
    "low_rank_replicate_matrix",
    "digit_alphabet_precision_anomaly",
    "within_column_shifted_tails",
    "keyboard_decimal_tail_run",
    "symmetric_triplicate_progression",
    "partial_column_duplicate",
    "replicate_block_embedded_mean",
}
V10_RULES = {
    "cross_panel_sd_scaling",
    "formula_breakpoint_splice",
    "fractional_tail_null_scored",
    "block_reorder_or_lag_shift",
    "any_position_midpoint_and_sd_mean",
    "piecewise_scaled_curve",
    "prism_duplicate_fit_stats",
} | V10_NEW_RULES
LOG = logging.getLogger(__name__)

MAX_SHEETS = 64
MAX_ROWS = 4000
MAX_COLS = 128
PAPER_CELLS = 400_000
BOOK_CELLS = 150_000
MAX_COLUMNS = 800
MIN_RUN = 6
EMIT_CAP = 16
TAIL_PAIRS = 4000
CURVE_PAIRS = 20_000

# ---------------------------------------------------------------------------
# Shared precision and false-positive filters
# ---------------------------------------------------------------------------

DENOMINATORS = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 20, 24, 32, 64)
PERCENT_DENOMINATORS = (3, 6, 8, 12)
HEADER = re.compile(
    r"(?:^|[^a-z0-9])(?:mean|means|basemean|average|avg|ave|sd|s\.d\.?|sem|s\.e\.m\.?|stdev|std|st\.?\s*dev|"
    r"median|total|sum|normali[sz]ed|norm|fold|log2?foldchange|padj|p_?val(?:_?adj)?|pct\.?\d*|"
    r"av|avrg|overall|percentiles?|16th|84th|"
    r"baseline|background|bg|nobg|offset|wavelength|"
    r"time|temp|temperature|mass|m/z|2\s*-?\s*theta|2θ|ppm|bin|bins|coordinates?|position|"
    r"pixels?|age|years?|conc|conc\.|concentration|dose|molar|log\w*|date|days?|hours?|hr|"
    r"min|minutes?|sec|seconds?|timestamp|index|id|x|y|jitter\w*|x-?axis|y-?axis)(?=$|[^a-z])",
    re.IGNORECASE,
)
DERIVED = re.compile(
    r"%|(?:^|[^a-z])(?:norm\w*|fold|ratio|relative|rel\.|percent|pct|delta|diff\w*|"
    r"change|corrected|subtracted|scaled)(?=$|[^a-z])",
    re.IGNORECASE,
)
SD_LABEL = re.compile(
    r"±|\+/-|(?:^|[^a-z])(?:sd|s\.d\.?|stdev\w*|std\.?(?:\s*dev\.?)?|st\.?\s*dev\.?|sem|s\.e\.m\.?|"
    r"se|s\.e\.?|error|err)(?=$|[^a-z])",
    re.IGNORECASE,
)
MEAN_LABEL = re.compile(r"(?:^|[^a-z])(?:mean|means|average|avg|ave)(?=$|[^a-z])", re.IGNORECASE)
PRISM_LABEL = re.compile(
    r"^\s*(?:best[- ]?fit values?|bottom|top|log\s*ic50|log\s*ec50|ic50|ec50|hill\s*slope|"
    r"r\s*square[d]?|r\^?2|r²|sum of squares|sy\.x|span|log\s*ic50\s*std\.?\s*error|"
    r"std\.?\s*error|95% (?:ci|confidence intervals?)|goodness of fit|degrees of freedom|"
    r"absolute sum of squares|k|half[- ]life|tau|plateau|y0|ki|kd|bmax|vmax|km)\b",
    re.IGNORECASE,
)


def is_low_denom_grid(values, tol=1e-4, share=0.8):
    """True when most values sit on k/d (or 100*k/d percent) for a small d."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return False
    on = np.zeros(len(x), bool)
    for d in DENOMINATORS:
        on |= abs(x - np.rint(x * d) / d) <= tol
    for d in PERCENT_DENOMINATORS:
        on |= abs(x - 100 * np.rint(x * d / 100) / d) <= tol
    return bool(on.mean() >= share)


RATIO_DENOMINATORS = (1, 2, 3, 4, 5, 6, 8, 10, 100)
SUMMARY_COLUMN = re.compile(
    r"mean|avg|average|total|sum|summary|median|pool"
    r"|(?:^|[^a-z])(?:av|avrg|ave|overall|percentiles?|16th|84th)(?=$|[^a-z])",
    re.IGNORECASE,
)
# Symmetric interval / error-bar triads: limma logFC + CI.L/CI.R, lower/upper, min/max/mid, Q1/Q3, +/-.
SYMMETRIC_BOUNDS = re.compile(
    r"±|\+/-|(?:^|[^a-z0-9])(?:ci[._\s-]?[lr]|ci|log2?fc|lfc|lower|upper|lwr|upr|lcl|ucl|min|max|mid|q[13])(?=$|[^a-z0-9])",
    re.IGNORECASE,
)


def small_ratio_share(values, tol=1e-4):
    """Share of values within `tol` of k/d for d in RATIO_DENOMINATORS (percentages, means of 3-4 integers)."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0
    on = np.zeros(len(x), bool)
    for d in RATIO_DENOMINATORS:
        on |= abs(x - np.rint(x * d) / d) <= tol
    return float(on.mean())


def is_linear_in_index(v, min_r2=0.999):
    """R^2 >= min_r2 against row index with a non-zero slope."""
    v = np.asarray(v, float)
    if len(v) < 4 or not np.all(np.isfinite(v)) or np.ptp(v) == 0:
        return False
    i = np.arange(len(v), dtype=float)
    slope, icpt = np.polyfit(i, v, 1)
    if slope == 0:
        return False
    resid = v - (slope * i + icpt)
    return bool(1 - (resid @ resid) / ((v - v.mean()) @ (v - v.mean())) >= min_r2)


def has_stepping_tail(tails, mask, tol=1e-4):
    """Fractional tails on consecutive rows advance by one constant (circular) step: a common linear ramp."""
    both = mask[1:] & mask[:-1]
    if both.sum() < 5:
        return False
    d = np.mod(np.diff(tails), 1.0)
    d = (d[both] + 0.5) % 1.0 - 0.5
    return bool(abs(np.median(d)) > tol and np.ptp(d) <= tol)


def is_axis(values):
    """Strictly monotonic and evenly spaced or log-spaced."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return False
    d = np.diff(x)
    if not (np.all(d > 0) or np.all(d < 0)):
        return False
    step = abs(d).mean()
    if np.ptp(d) <= max(1e-9, 1e-3 * step):
        return True
    if np.all(x > 0) or np.all(x < 0):
        g = np.diff(np.log(abs(x)))
        if np.ptp(g) <= max(1e-9, 1e-3 * abs(g).mean()):
            return True
    return False


def is_summary_or_axis_header(label, values=None):
    return bool(HEADER.search(label or "")) or (values is not None and is_axis(values))


def is_baseline_or_unit_shift(a, b):
    """Percent-of-control vs percent-change, 100 - x, or a power-of-ten conversion."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return False
    for target in (b - a, a + b):
        if np.max(abs(abs(target) - 100)) <= 1e-6 and np.ptp(target) <= 1e-6:
            return True
    nz = (a != 0) & (b != 0)
    if nz.sum() >= 3:
        r = b[nz] / a[nz]
        k = float(np.median(r))
        if k > 0 and np.max(abs(r - k)) <= 1e-6 * k:
            e = math.log10(k)
            if abs(e - round(e)) < 1e-9 and round(e) != 0:
                return True
    return False


def decimals(value):
    s = repr(float(value))
    if "e" in s or "E" in s:
        try:
            return max(0, -Decimal(s).as_tuple().exponent)
        except InvalidOperation:
            return 0
    if "." not in s:
        return 0
    frac = s.split(".", 1)[1]
    return 0 if frac == "0" else len(frac)


def decimals_array(x):
    """Vectorized `decimals`: fewest places d with x * 10**d integral to float precision."""
    x = np.asarray(x, float)
    out = np.full(x.shape, 17, dtype=np.int64)
    pending = np.isfinite(x)
    out[~pending] = 0
    ax = abs(x)
    for d in range(17):
        if not pending.any():
            break
        scaled = ax * 10.0**d
        ok = pending & (abs(scaled - np.rint(scaled)) <= scaled * 4.5e-16 + 1e-300)
        out[ok] = d
        pending &= ~ok
    return out


def significant(value):
    try:
        digits = Decimal(repr(float(value))).normalize().as_tuple().digits
    except InvalidOperation:
        return 0
    return len(digits)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def date_serials(x):
    return bool(np.mean((x >= 30000) & (x <= 60000)) >= 0.8)


# ---------------------------------------------------------------------------
# Bounded workbook loader with a tiny evaluator for uncached simple formulas
# ---------------------------------------------------------------------------

_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:E[+-]?\d+)?)"
    r"|(?P<rng>[A-Z]{1,3}\d{1,7}:[A-Z]{1,3}\d{1,7})"
    r"|(?P<ref>[A-Z]{1,3}\d{1,7})(?![A-Z0-9(!_])"
    r"|(?P<fn>[A-Z][A-Z0-9.]*)\s*\("
    r"|(?P<op>[-+*/^(),]))"
)
CELL = re.compile(r"([A-Z]{1,3})(\d{1,7})")


def _stdev(v, pop=False):
    if len(v) < 2:
        return None
    return float(np.std(v, ddof=0 if pop else 1))


FUNCTIONS = {
    "AVERAGE": lambda v: float(np.mean(v)) if v else None,
    "SUM": lambda v: float(np.sum(v)),
    "MEDIAN": lambda v: float(np.median(v)) if v else None,
    "MIN": lambda v: float(np.min(v)) if v else None,
    "MAX": lambda v: float(np.max(v)) if v else None,
    "COUNT": lambda v: float(len(v)),
    "STDEV": _stdev,
    "STDEV.S": _stdev,
    "STDEVA": _stdev,
    "STDEV.P": lambda v: _stdev(v, True),
    "STDEVP": lambda v: _stdev(v, True),
    "SQRT": lambda v: math.sqrt(v[0]) if len(v) == 1 and v[0] >= 0 else None,
    "ABS": lambda v: abs(v[0]) if len(v) == 1 else None,
    "LN": lambda v: math.log(v[0]) if len(v) == 1 and v[0] > 0 else None,
    "LOG10": lambda v: math.log10(v[0]) if len(v) == 1 and v[0] > 0 else None,
    "EXP": lambda v: math.exp(v[0]) if len(v) == 1 and v[0] < 700 else None,
}


def normalize_formula(expr):
    return expr.upper().replace("$", "").replace(" ", "")


class _Unsupported(Exception):
    pass


class Evaluator:
    def __init__(self, sheet):
        self.sheet = sheet
        self.memo = {}

    def cell(self, r, c, depth):
        s = self.sheet
        if not (1 <= r <= s.values.shape[0] and 1 <= c <= s.values.shape[1]):
            return None
        v = s.values[r - 1, c - 1]
        if np.isfinite(v):
            return float(v)
        if (r, c) in s.formulas and depth < 8:
            return self.value(r, c, depth + 1)
        return None

    def value(self, r, c, depth=0):
        key = r, c
        if key not in self.memo:
            self.memo[key] = None
            try:
                self.memo[key] = self.parse(self.sheet.formulas[key], depth)
            except (_Unsupported, ZeroDivisionError, OverflowError, ValueError, KeyError):
                self.memo[key] = None
        return self.memo[key]

    def parse(self, expr, depth):
        text = normalize_formula(expr).lstrip("=")
        tokens, pos = [], 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m or m.end() == pos:
                raise _Unsupported
            tokens.append((m.lastgroup, m[m.lastgroup]))
            pos = m.end()
        self.tokens, self.i, self.depth = tokens, 0, depth
        out = self.expr()
        if self.i != len(tokens) or out is None or isinstance(out, list):
            raise _Unsupported
        return out

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self):
        left = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            right = self.term()
            left = left + right if op == "+" else left - right
        return left

    def term(self):
        left = self.factor()
        while self.peek() in (("op", "*"), ("op", "/")):
            op = self.take()[1]
            right = self.factor()
            left = left * right if op == "*" else left / right
        return left

    def factor(self):
        if self.peek() == ("op", "-"):
            self.take()
            return -self.factor()
        if self.peek() == ("op", "+"):
            self.take()
            return self.factor()
        base = self.atom()
        if self.peek() == ("op", "^"):
            self.take()
            return base ** self.factor()
        return base

    def scalar(self, v):
        if v is None or isinstance(v, list):
            raise _Unsupported
        return v

    def atom(self):
        kind, text = self.take()
        if kind == "num":
            return float(text)
        if kind == "ref":
            col, row = CELL.fullmatch(text).groups()
            return self.scalar(self.cell(int(row), column_index_from_string(col), self.depth))
        if kind == "fn":
            name = text
            if name not in FUNCTIONS:
                raise _Unsupported
            args = []
            if self.peek() != ("op", ")"):
                while True:
                    args.extend(self.argument())
                    if self.peek() == ("op", ","):
                        self.take()
                        continue
                    break
            if self.take() != ("op", ")"):
                raise _Unsupported
            return self.scalar(FUNCTIONS[name](args))
        if (kind, text) == ("op", "("):
            out = self.expr()
            if self.take() != ("op", ")"):
                raise _Unsupported
            return out
        raise _Unsupported

    def argument(self):
        kind, text = self.peek()
        if kind == "rng":
            self.take()
            c0, r0, c1, r1 = range_boundaries(text)
            if (r1 - r0 + 1) * (c1 - c0 + 1) > 4096:
                raise _Unsupported
            vals = []
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    v = self.cell(r, c, self.depth)
                    if v is not None:
                        vals.append(v)
            return vals
        return [self.scalar(self.expr())]


@dataclass(eq=False)
class Sheet:
    asset: str
    name: str
    values: np.ndarray
    text: dict
    formulas: dict

    def header_lines(self, row, col):
        """Text in the 1-5 rows above a numeric block, nearest first (spanning blank separators)."""
        lines = []
        for r in range(row - 1, max(0, row - 6), -1):
            if np.isfinite(self.values[r - 1, col - 1]):
                break
            t = self.text.get((r, col))
            if t:
                lines.append(t)
                if len(lines) >= 3:
                    break
        return tuple(lines)


@dataclass(eq=False)
class Column:
    sheet: Sheet
    index: int
    start: int
    x: np.ndarray
    headers: tuple

    @property
    def end(self):
        return self.start + len(self.x) - 1

    @property
    def label(self):
        return " | ".join(self.headers)

    @property
    def ref(self):
        return [self.sheet.name, "column", self.index, self.start, self.end, self.label]

    @cached_property
    def dec(self):
        return decimals_array(self.x)

    @cached_property
    def t1(self):
        t = np.round(np.mod(self.x, 1.0), 9)
        t[t >= 1] = 0
        return t

    @cached_property
    def t01(self):
        t = np.round(np.mod(self.x * 10, 1.0), 8)
        t[t >= 1] = 0
        return t

    @cached_property
    def formula_rows(self):
        f = self.sheet.formulas
        return np.array([(r, self.index) in f for r in range(self.start, self.end + 1)])

    @cached_property
    def eligible(self):
        """Raw measurement series: no summary/axis header, grid, axis or dates."""
        x = self.x
        return bool(
            not is_summary_or_axis_header(self.label, x)
            and not is_low_denom_grid(x)
            and not date_serials(x)
            and np.unique(x).size >= 0.8 * len(x)
            and not self.formula_rows.mean() > 0.5
        )


def load(path, asset, budget):
    """Yield Sheet objects; `budget` is a one-item list of remaining paper cells."""
    book_left = BOOK_CELLS
    for name, rows, cached in islice(sdf.sheets(path), MAX_SHEETS):
        if budget[0] <= 0 or book_left <= 0:
            return
        values = np.full((MAX_ROWS, MAX_COLS), np.nan)
        text, formulas = {}, {}
        # The cached-value sheet is parsed lazily: only rows holding formulas
        # advance it, so formula-free sheets are read once.
        cached_rows = iter(cached) if cached is not None else None
        last_cached, saved = 0, ()
        height = width = 0
        start = budget[0]
        for r, raw in enumerate(islice(rows, MAX_ROWS), 1):
            if budget[0] <= 0 or book_left - (start - budget[0]) <= 0:
                break
            for c, v in enumerate(raw[:MAX_COLS], 1):
                if v is None:
                    continue
                budget[0] -= 1
                if isinstance(v, ArrayFormula):
                    v = v.text or ""
                if isinstance(v, str) and v.startswith("="):
                    formulas[r, c] = v
                    if cached_rows is not None and r != last_cached:
                        saved = next(islice(cached_rows, r - last_cached - 1, None), ())
                        last_cached = r
                    v = saved[c - 1] if c - 1 < len(saved) else None
                    if v is None:
                        height, width = max(height, r), max(width, c)
                        continue
                if isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    num = float(v)
                elif isinstance(v, str):
                    s = v.strip()
                    try:
                        num = float(s) if cached is None or re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s) else None
                    except ValueError:
                        num = None
                    if num is None:
                        if s and not s.startswith("#"):
                            text[r, c] = s[:100].replace("_", " ")
                        continue
                else:
                    continue
                if math.isfinite(num) and abs(num) <= 1e100:
                    values[r - 1, c - 1] = num
                    height, width = max(height, r), max(width, c)
                elif isinstance(v, str):
                    text[r, c] = str(v)[:100]
        book_left -= start - budget[0]
        sheet = Sheet(asset, name, values[: max(height, 1), : max(width, 1)].copy(), text, formulas)
        if formulas:
            ev = Evaluator(sheet)
            filled = {}
            for (r, c) in formulas:
                if r <= sheet.values.shape[0] and c <= sheet.values.shape[1] and not np.isfinite(sheet.values[r - 1, c - 1]):
                    v = ev.value(r, c)
                    if v is not None and math.isfinite(v):
                        filled[r, c] = v
            for (r, c), v in filled.items():
                sheet.values[r - 1, c - 1] = v
        yield sheet


def columns_of(sheet):
    out = []
    for c in range(1, sheet.values.shape[1] + 1):
        col = sheet.values[:, c - 1]
        for l, r in runs(np.isfinite(col)):
            if r - l >= MIN_RUN:
                out.append(Column(sheet, c, int(l) + 1, col[l:r].copy(), sheet.header_lines(int(l) + 1, c)))
    return out


# ---------------------------------------------------------------------------
# Rule 1: cross_panel_sd_scaling
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class ErrorColumn:
    sd: Column
    mean: np.ndarray
    mean_index: int


def error_columns(columns):
    by_pos = defaultdict(list)
    for col in columns:
        by_pos[col.sheet, col.index].append(col)

    def overlapping(sheet, index, col):
        for other in by_pos.get((sheet, index), ()):
            if other.start <= col.start and other.end >= col.end:
                return other
        return None

    out = []
    for col in columns:
        if len(col.x) < 8:
            continue
        mean = None
        sd_label = bool(SD_LABEL.search(col.label))
        for k in (1, 2, 3):
            left = overlapping(col.sheet, col.index - k, col)
            if left is not None and MEAN_LABEL.search(left.label):
                mean = left
                break
        if mean is None and not sd_label:
            continue
        if mean is not None and not (sd_label or not col.label):
            continue
        if mean is None:
            mean = overlapping(col.sheet, col.index - 1, col)
            if mean is None or SD_LABEL.search(mean.label):
                continue
        if np.any(col.x < 0):
            continue
        m = col.sheet.values[col.start - 1 : col.end, mean.index - 1]
        out.append(ErrorColumn(col, m, mean.index))
    return out[:120]


def _ratio_fit(r, tol=1e-4):
    k = float(np.median(r))
    if k == 0:
        return k, np.zeros(len(r), bool)
    return k, abs(r - k) <= tol * abs(k)


def cross_panel_sd_scaling(errors, emit):
    for e in errors:
        s, m = e.sd.x, e.mean
        nz = np.isfinite(m) & (m != 0) & (s > 0)
        if nz.sum() < 10 or is_low_denom_grid(s[nz]):
            continue
        c = s[nz] / abs(m[nz])
        k, ok = _ratio_fit(c)
        mm = m[nz][ok]
        if (
            ok.sum() >= 10
            and ok.mean() >= 0.85
            and 0.01 <= k <= 0.5
            and np.unique(mm).size >= 0.8 * ok.sum()
            and np.ptp(mm) > 0
            and not is_low_denom_grid(mm)
        ):
            rows = e.sd.start + np.flatnonzero(nz)[ok]
            live = [
                e.sd.sheet.formulas[r, e.sd.index]
                for r in rows
                if (r, e.sd.index) in e.sd.sheet.formulas
            ]
            emit(
                "cross_panel_sd_scaling",
                e.sd,
                mode="fixed_fraction_sd",
                mean_column=e.mean_index,
                fraction=k,
                n=int(ok.sum()),
                max_rel_residual=float(np.max(abs(c[ok] - k)) / k),
                live_formulas=len(live),
                formula_example=live[0] if live else None,
                rows=[int(rows[0]), int(rows[-1])],
            )
    for a, b in combinations(errors, 2):
        if a.sd.sheet is b.sd.sheet and (a.mean_index == b.mean_index or a.sd.index == b.sd.index):
            continue
        # WM-766: skip live-formula summary mirrors (=G21) and non-SD genetic heritability headers (SNPh2).
        if a.sd.formula_rows.mean() > 0.5 or b.sd.formula_rows.mean() > 0.5:
            continue
        if re.search(r"\b(?:snph2|heritability|h2|zscore)\b", a.sd.label + " " + b.sd.label, re.IGNORECASE):
            continue
        n = min(len(a.sd.x), len(b.sd.x))
        sa, sb, ma, mb = a.sd.x[:n], b.sd.x[:n], a.mean[:n], b.mean[:n]
        pos = (sa > 0) & (sb > 0)
        if pos.sum() < 8:
            continue
        if np.unique(sa[pos]).size < 0.8 * pos.sum() or is_low_denom_grid(sa[pos]) or is_low_denom_grid(sb[pos]):
            continue
        r = sb[pos] / sa[pos]
        k, ok = _ratio_fit(r)
        fm = np.isfinite(ma) & np.isfinite(mb)
        if fm.sum() < 8 or np.mean(ma[fm] == mb[fm]) >= 0.5:
            continue  # shared control, or SD vs SEM/CI of the same means
        if ok.sum() >= 10 and ok.mean() >= 0.85:
            both = pos & fm & (ma != 0)
            idx = np.flatnonzero(pos)[ok]
            # Normalization or unit conversion scales means and SDs together.
            explained = both.sum() >= 3 and np.mean(abs(mb[both] / ma[both] - k) <= 1e-4 * k) >= 0.85
            if abs(k - 1) < 1e-6 and np.ptp((mb - ma)[fm]) <= 1e-6 * max(1.0, float(np.ptp(ma[fm]))):
                explained = True  # a pure translation leaves SDs unchanged (SD(X - c) = SD(X))
            if not explained and not is_baseline_or_unit_shift(ma[fm], mb[fm]):
                emit(
                    "cross_panel_sd_scaling",
                    a.sd,
                    b=b.sd.ref,
                    b_asset=b.sd.sheet.asset,
                    mode="constant_sd_ratio",
                    k=k,
                    n=int(ok.sum()),
                    aligned=int(pos.sum()),
                    max_rel_residual=float(np.max(abs(r[ok] - k)) / abs(k)),
                    mean_columns=[a.mean_index, b.mean_index],
                    rows_a=[int(a.sd.start + idx[0]), int(a.sd.start + idx[-1])],
                    rows_b=[int(b.sd.start + idx[0]), int(b.sd.start + idx[-1])],
                )
                continue
        for p, q in ((a, b), (b, a)):
            sp, sq, mq = p.sd.x[:n], q.sd.x[:n], q.mean[:n]
            zero = np.isfinite(mq) & (mq == 0) & (sq > 0) & (sp > 0)
            if zero.sum() < 3 or is_low_denom_grid(sq[zero]):
                continue
            rz = sq[zero] / sp[zero]
            kz, okz = _ratio_fit(rz)
            if okz.sum() >= 3 and okz.mean() >= 0.85 and np.unique(sq[zero]).size >= 3:
                rows = q.sd.start + np.flatnonzero(zero)[okz]
                emit(
                    "cross_panel_sd_scaling",
                    q.sd,
                    b=p.sd.ref,
                    b_asset=p.sd.sheet.asset,
                    mode="nonzero_sd_at_zero_mean",
                    k=kz,
                    n=int(okz.sum()),
                    zero_mean_rows=[int(r) for r in rows[:12]],
                    mean_column=q.mean_index,
                )
                break


# ---------------------------------------------------------------------------
# Rule 2: formula_breakpoint_splice
# ---------------------------------------------------------------------------

FIRST_REF = re.compile(r"(?<![A-Z0-9!])([A-Z]{1,3})(\d{1,7})(?![0-9(])")


def _constant_runs(keys, minimum):
    out = []
    start = 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[start]:
            if i - start >= minimum and keys[start] is not None:
                out.append((start, i, keys[start]))
            start = i
    return out


def _window_matches(values, columns, exclude, previous=None, minimum=10):
    """Find >= minimum consecutive exact/constant-offset matches that begin at values[0].

    A match that also extends to the row before the breakpoint is an ordinary
    copy of the whole column, not a splice, and is ignored.
    """
    v = np.asarray(values, float)
    if len(v) < minimum or not np.all(np.isfinite(v[:minimum])):
        return None
    probe = np.diff(v[:minimum])
    if np.ptp(probe) <= 1e-9 * max(1.0, abs(v).max()) or is_low_denom_grid(v[:minimum]):
        return None
    tol = 1e-9 * max(1.0, float(abs(v[:minimum]).max()))
    for col in columns:
        if (col.sheet, col.index) in exclude or len(col.x) < minimum:
            continue
        d = np.diff(col.x)
        windows = np.lib.stride_tricks.sliding_window_view(d, minimum - 1)
        hit = np.flatnonzero(np.all(abs(windows - probe) <= 4 * tol + 1e-12, axis=1))
        for i in hit:
            offset = float(col.x[i] - v[0])
            n = 0
            while n < len(v) and i + n < len(col.x) and abs(col.x[i + n] - v[n] - offset) <= 4 * tol + 1e-12:
                n += 1
            if n < minimum:
                continue
            if (
                previous is not None
                and i > 0
                and abs(col.x[i - 1] - previous - offset) <= 4 * tol + 1e-12
            ):
                continue
            return col, int(i), n, offset
    return None


def formula_breakpoint_splice(sheet, columns, emit):
    by_col = defaultdict(list)
    for (r, c), f in sheet.formulas.items():
        by_col[c].append((r, normalize_formula(f)))
    for c, items in by_col.items():
        if len(items) < 10:
            continue
        items.sort()
        for block in np.split(np.arange(len(items)), np.flatnonzero(np.diff([r for r, _ in items]) != 1) + 1):
            if len(block) < 10:
                continue
            rows = [items[i][0] for i in block]
            exprs = [items[i][1] for i in block]
            refd = ["#REF!" in e for e in exprs]
            keys = []
            for r, e in zip(rows, exprs):
                m = FIRST_REF.search(e.lstrip("="))
                keys.append(None if not m or "#REF!" in e else (column_index_from_string(m[1]), int(m[2]) - r))
            found = None
            b = next((i for i, flag in enumerate(refd) if flag), None)
            if b is not None and b >= 5 and np.mean(refd[b:]) >= 0.8 and len(refd) - b >= 5 and not any(refd[:b]):
                prev = keys[b - 1]
                found = ("ref_error", b, prev, None)
            else:
                segs = _constant_runs(keys, 5)
                for (s0, e0, k0), (s1, e1, k1) in zip(segs, segs[1:]):
                    if e0 == s1 and k0[0] == k1[0] and k0[1] != k1[1]:
                        found = ("row_jump", s1, k0, k1)
                        break
            if not found:
                continue
            mode, b, before, after = found
            R = rows[b]
            candidates = []
            if after is not None:
                ref_col, off = after
                candidates.append((ref_col, R + off, "referenced_after"))
            if before is not None:
                candidates.append((before[0], R, "referenced_at_breakpoint"))
            candidates += [(c - 1, R, "adjacent_left"), (c + 1, R, "adjacent_right")]
            referenced = {k[0] for k in (before, after) if k is not None}
            exclude_base = {(sheet, c)} | {(sheet, cc) for cc in referenced}
            label = " | ".join(sheet.header_lines(rows[0], c))
            for ref_col, start, why in candidates:
                if not (1 <= ref_col <= sheet.values.shape[1]) or start < 1:
                    continue
                if ref_col == c and why.startswith("adjacent"):
                    continue
                col = sheet.values[start - 1 :, ref_col - 1]
                stop = np.flatnonzero(~np.isfinite(col))
                vals = col[: stop[0]] if len(stop) else col
                if len(vals) < 10:
                    continue
                if is_low_denom_grid(vals) or is_axis(vals):
                    continue
                exclude = exclude_base | {(sheet, ref_col)}
                before_value = sheet.values[start - 2, ref_col - 1] if start >= 2 else np.nan
                match = _window_matches(
                    vals, columns, exclude, before_value if np.isfinite(before_value) else None
                )
                if match:
                    other, i, n, offset = match
                    emit(
                        "formula_breakpoint_splice",
                        None,
                        a=[sheet.name, "column", c, rows[0], rows[-1], label],
                        mode=mode,
                        breakpoint_row=int(R),
                        formula_before=exprs[b - 1],
                        formula_after=exprs[b],
                        source=[sheet.name, "column", int(ref_col), int(start), int(start + n - 1), why],
                        b=[other.sheet.name, "column", other.index, other.start + i, other.start + i + n - 1, other.label],
                        b_asset=other.sheet.asset,
                        n=n,
                        offset=offset,
                    )
                    break


# ---------------------------------------------------------------------------
# Tail candidate pairs (rules 3 and 4)
# ---------------------------------------------------------------------------


def _pair_counts(keys, owners, n):
    """Count, for every column pair, how many keys both columns hold (groups of 2..32)."""
    if not len(keys):
        return {}
    order = np.argsort(keys, kind="stable")
    keys, owners = keys[order], owners[order]
    edges = np.flatnonzero(np.diff(keys)) + 1
    starts = np.r_[0, edges]
    size = np.diff(np.r_[starts, len(keys)])
    codes = []
    for s in range(2, 33):
        first = starts[size == s]
        if not len(first):
            continue
        members = owners[first[:, None] + np.arange(s)]
        i, j = np.triu_indices(s, 1)
        lo, hi = np.minimum(members[:, i], members[:, j]), np.maximum(members[:, i], members[:, j])
        keep = lo != hi
        codes.append((lo * n + hi)[keep])
    if not codes:
        return {}
    code, count = np.unique(np.concatenate(codes), return_counts=True)
    return dict(zip(code.tolist(), count.tolist()))


def tail_candidates(columns, minimum=5):
    """Vectorized hash joins on high-precision tails.

    Aligned rules (null-scored tails, lag shifts) need tails shared at the same
    row or the same index, so key on (mod-0.1 tail, position). Block reorders
    need most whole-number tails shared anywhere, so key on the mod-1 tail.
    Returns (aligned_pairs, multiset_pairs).
    """
    n = len(columns)
    by_row, by_index, multi = ([], []), ([], []), ([], [])
    for i, col in enumerate(columns):
        keep = np.flatnonzero((col.dec >= 3) & (col.t01 != 0))
        t01 = np.rint(col.t01[keep] * 1e8).astype(np.int64)
        for store, key in ((by_row, (t01 << 13) | (keep + col.start)), (by_index, (t01 << 13) | keep)):
            store[0].append(key)
            store[1].append(np.full(len(key), i))
        t1 = np.unique(np.rint(col.t1[keep] * 1e9).astype(np.int64))
        multi[0].append(t1)
        multi[1].append(np.full(len(t1), i))
    if not n:
        return [], []

    def counts(store):
        return _pair_counts(np.concatenate(store[0]), np.concatenate(store[1]), n)

    aligned = Counter(counts(by_row))
    for code, c in counts(by_index).items():
        aligned[code] = max(aligned[code], c)
    pairs_a = [divmod(code, n) for code, c in aligned.most_common(TAIL_PAIRS) if c >= minimum]
    pairs_m = [
        divmod(code, n)
        for code, c in sorted(counts(multi).items(), key=lambda t: -t[1])
        if c >= max(minimum, 0.8 * min(len(columns[code // n].x), len(columns[code % n].x)))
    ][:TAIL_PAIRS]
    return (
        [(columns[i], columns[j]) for i, j in pairs_a],
        [(columns[i], columns[j]) for i, j in pairs_m],
    )


def alignments(a, b):
    out = []
    if a.sheet is b.sheet:
        lo, hi = max(a.start, b.start), min(a.end, b.end)
        if hi - lo + 1 >= MIN_RUN:
            out.append(("row", np.arange(lo - a.start, hi - a.start + 1), np.arange(lo - b.start, hi - b.start + 1)))
    if a.sheet is not b.sheet or a.start != b.start:
        n = min(len(a.x), len(b.x))
        out.append(("index", np.arange(n), np.arange(n)))
    return out


class Background:
    """Sheet-local tail collision rate among high-precision values."""

    def __init__(self):
        self.cache = {}

    def rate(self, sheet, columns, attr):
        """Collisions between values on different rows; same-row pairs are the test."""
        key = id(sheet), attr
        if key not in self.cache:
            tails, cells, rows = Counter(), Counter(), Counter()
            for col in columns:
                if col.sheet is sheet:
                    keep = np.flatnonzero(col.dec >= 4)
                    t = getattr(col, attr)[keep].tolist()
                    r = (keep + col.start).tolist()
                    tails.update(t)
                    cells.update(zip(t, r))
                    rows.update(r)
            n = sum(tails.values())
            same = sum(v * v for v in tails.values()) - sum(v * v for v in cells.values())
            total = n * n - sum(v * v for v in rows.values())
            self.cache[key] = same / total if total > 0 else 0.0
        return self.cache[key]


def _rational_column(col):
    if "ratio" not in col.__dict__:
        col.__dict__["ratio"] = small_ratio_share(col.x) >= 0.75
    return col.__dict__["ratio"]


def _coarse_or_noise_column(col):
    """Mod-0.1 test is meaningless on near-zero noise or 0.1-quantized measurements."""
    return bool(np.median(abs(col.x)) < 1e-6 or (col.dec <= 1).mean() >= 0.9)


_FT_XAXIS_HDR = re.compile(
    r"binding\s*energy|current\s*density|wavenumbers?|wavelengths?|raman\s*shift|2\s*-?\s*theta|2θ|"
    r"m\s*/\s*z|retention\s*time|voltage|potential\s*\(\s*v\s*\)|"
    r"(?<![a-z])(?:range|error|latitude|longitude|lat|lng|lon|barycenter|dpsi|pos(?:_?start|_?end)?)(?![a-z])|magnetic\s*field|"
    r"total\s*gray\s*vol|cortex\s*vol|lin\s*centrality|"
    r"independent\s+variable|(?:^|[^a-z])e[cv]\s*\(\s*ev\s*\)|"
    # WM-594: log2(iBAQ)/log2(LFQ) same-sample pairs, pixel-grid perimeters (a + b*sqrt2),
    # and visit-age columns derived from days/7.
    r"(?<![a-z])(?:ibaq|lfq|perimeter|corr_?age)(?![a-z])|(?<![a-z])age.*weeks?",
    re.IGNORECASE,
)
_FT_CALC_SHEET_CTX = re.compile(
    r"fitnlcurve|calculated\s+(?:interference|spectr\w*|pattern|profile|band|field|curve|intensity)",
    re.IGNORECASE,
)
_FT_DELTA_HDR = re.compile(r"(?:^|[^a-z])(?:delta[_\s]?ct|dct|diff(?:erence)?)(?=$|[^a-z])|Δ\s*ct", re.IGNORECASE)


def _is_derived_difference(a, b, columns, tol=1e-4, share=0.8):
    """WM-590: a third column in the same sheet equals a - b (or b - a) on most shared rows."""
    if a.sheet is not b.sheet:
        return False
    V = a.sheet.values
    va, vb = V[:, a.index - 1], V[:, b.index - 1]
    for c in range(V.shape[1]):
        if c + 1 in (a.index, b.index):
            continue
        vk = V[:, c]
        ok = np.isfinite(va) & np.isfinite(vb) & np.isfinite(vk)
        if ok.sum() < 6:
            continue
        d = va[ok] - vb[ok]
        for sign in (1.0, -1.0):
            if float(np.mean(np.abs(sign * d - vk[ok]) < tol)) >= share:
                return True
    return False


_FT_UNDERFLOW = 1e-6
_FT_SCALE_SHARE = 0.8
_FT_BLANK_MIN_COLS, _FT_BLANK_SHARE, _FT_BLANK_TOL = 4, 0.5, 1e-5
_FT_RATIO_DENOM = re.compile(r"/\s*\(?\s*(lymphocytes?|hdl|tg|creatinine)(?![a-z])", re.IGNORECASE)
_FT_SII = re.compile(r"(?<![a-z])sii(?![a-z])", re.IGNORECASE)
_FT_NLR_PLR = re.compile(r"(?<![a-z])(?:nlr|plr)(?![a-z])", re.IGNORECASE)


def _is_shared_denominator_ratio(a, b):
    """WM-592/593: clinical ratios sharing a denominator (SII vs NLR/PLR, X/HDL vs Y/HDL)."""
    la, lb = a.label, b.label
    for p, q in ((la, lb), (lb, la)):
        if _FT_SII.search(p) and _FT_NLR_PLR.search(q):
            return True
    da = {m.lower().rstrip("s") for m in _FT_RATIO_DENOM.findall(la)}
    db = {m.lower().rstrip("s") for m in _FT_RATIO_DENOM.findall(lb)}
    return bool(da & db)


def _is_exact_scaling(x, y, share=_FT_SCALE_SHARE):
    """y = 100x, 0.01x, or a 1000x + 1 pseudocount fold-change (either direction) on most rows."""
    ok = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    if ok.sum() < 6:
        return False
    xs, ys = x[ok], y[ok]
    r = ys / xs
    tests = [
        abs(r - 100.0) <= 1e-6 * 100.0,
        abs(r - 0.01) <= 1e-6 * 0.01,
        abs(ys - (1000.0 * xs + 1.0)) <= 1e-6 * abs(ys) + 1e-9,
        abs(xs - (1000.0 * ys + 1.0)) <= 1e-6 * abs(xs) + 1e-9,
    ]
    return any(float(np.mean(t)) >= share for t in tests)


_FT_POW10_SHARE = 0.7
_FT_ENTROPY_HDR = re.compile(
    r"entropy|haralick|shannon|information[\s_-]*(?:content|measure)|(?<![a-z])imc[12]?(?![a-z])",
    re.IGNORECASE,
)
_FT_ISOTOPE_HDR = re.compile(
    r"d[\s_-]*excess|dexcess|deuterium[\s_-]*excess|δ\s*(?:2\s*h|d|18\s*o)|"
    r"(?<![a-z0-9])d\s*(?:2\s*h|18\s*o)(?![a-z0-9])|(?<![a-z0-9])dd(?![a-z0-9])",
    re.IGNORECASE,
)


def _is_power_of_ten_conversion(x, y, share=_FT_POW10_SHARE, tol=1e-6):
    """mg/g vs ug/g, mM vs uM: y/x is 10^k (k = +-1..3) within `tol` on most matched rows.

    Raw additive offsets (Ct + 0.1, +1.0) are not ratios and never match.
    """
    ok = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
    if ok.sum() < 6:
        return False
    r = y[ok] / x[ok]
    for k in (10.0, 100.0, 1000.0, 0.1, 0.01, 0.001):
        if float(np.mean(abs(r - k) <= tol * k)) >= share:
            return True
    return False


def _is_isotope_d_excess(a, b, tol=0.06, share=0.8):
    """d-excess = dD - 8*d18O: isotope-labelled pair whose sheet holds the linear relation."""
    if not any(_FT_ISOTOPE_HDR.search(c.label) for c in (a, b)):
        return False
    if a.sheet is not b.sheet:
        return False
    V = a.sheet.values
    ia, ib = a.index - 1, b.index - 1
    for k in range(V.shape[1]):
        if k in (ia, ib):
            continue
        for p, q, r in ((ia, ib, k), (ib, ia, k), (ia, k, ib), (k, ia, ib), (ib, k, ia), (k, ib, ia)):
            # column r  ~  column p - 8 * column q
            ok = np.isfinite(V[:, p]) & np.isfinite(V[:, q]) & np.isfinite(V[:, r])
            if ok.sum() < 6:
                continue
            if float(np.mean(abs(V[ok, p] - 8.0 * V[ok, q] - V[ok, r]) <= tol)) >= share:
                return True
    # d-excess column absent from the sheet: the pair itself is dD vs 8*d18O + 10 (GMWL)
    return False


def _is_shared_blank_subtraction(a, b, ia, matched):
    """188051: >= 4 columns in the same rows share one fractional tail (single blank vector subtracted)."""
    if a.sheet is not b.sheet:
        return False
    V = a.sheet.values
    rows = a.start - 1 + ia[matched]
    rows = rows[(rows >= 0) & (rows < V.shape[0])]
    if len(rows) == 0:
        return False
    ref = np.mod(V[rows, a.index - 1], 1.0)
    agree = np.zeros(len(rows), dtype=int)
    cols_hit = 0
    for c in range(V.shape[1]):
        t = np.mod(V[rows, c], 1.0)
        d = np.abs(t - ref)
        same = np.isfinite(t) & np.isfinite(ref) & (np.minimum(d, 1.0 - d) < _FT_BLANK_TOL)
        if c == a.index - 1:
            continue
        if float(same.mean()) >= _FT_BLANK_SHARE:
            cols_hit += 1
    return cols_hit + 1 >= _FT_BLANK_MIN_COLS


_FT_LOOSE_SHARE = 0.25


def _monotone_share(v):
    """Share of non-zero steps that follow the dominant direction (1.0 = fully monotonic)."""
    d = np.diff(np.asarray(v, float))
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return 0.0
    return max(float(np.mean(d > 0)), float(np.mean(d < 0)))


def _is_residual_axis(a, b, ia, ib, tol=1e-6):
    """219957: b - a is itself an axis (a 1-dp monotonic step grid or another monotonic column of the sheet)."""
    d = b.x[ib] - a.x[ia]
    if len(d) < 6 or not np.all(np.isfinite(d)) or np.ptp(d) == 0 or _monotone_share(d) < 0.9:
        return False
    if float(np.mean(np.abs(d - np.round(d, 1)) < tol)) >= 0.95:
        return True
    if a.sheet is not b.sheet:
        return False
    V = a.sheet.values
    rows = a.start - 1 + ia
    if rows.min() < 0 or rows.max() >= V.shape[0]:
        return False
    for c in range(V.shape[1]):
        if c + 1 in (a.index, b.index):
            continue
        k = V[rows, c]
        if np.all(np.isfinite(k)) and np.ptp(k) > 0 and _monotone_share(k) >= 0.9 and float(np.mean(np.abs(k - d) < tol)) >= 0.8:
            return True
    return False


def _is_nonintegral_shared_tail_clique(a, b, ia):
    """218405: >= 4 columns repeat one fractional tail on >= 25% of rows but differ by non-0.1-multiple amounts.

    A single shared buffer/blank subtracted from every replicate leaves common tails over noisy raw values;
    #9908 shifts by exact integers / 0.1 multiples, which this does not suppress.
    """
    if a.sheet is not b.sheet:
        return False
    V = a.sheet.values
    rows = a.start - 1 + ia
    rows = rows[(rows >= 0) & (rows < V.shape[0])]
    if len(rows) < 6:
        return False
    va = V[rows, a.index - 1]
    ref = np.mod(va, 1.0)
    unclean = []
    for c in range(V.shape[1]):
        if c == a.index - 1:
            continue
        vc = V[rows, c]
        t = np.mod(vc, 1.0)
        d = np.abs(t - ref)
        ok = np.isfinite(t) & np.isfinite(ref)
        same = ok & (np.minimum(d, 1.0 - d) < _FT_BLANK_TOL)
        if float(same.mean()) < _FT_LOOSE_SHARE:
            continue
        diff = (vc - va)[ok]
        unclean.append(float(np.mean(np.abs(diff - np.round(diff, 1)) > 1e-4)))
    return len(unclean) + 1 >= _FT_BLANK_MIN_COLS and float(np.mean(unclean)) >= 0.5


_F32_MIN_MAG = 1e4
_F32_SHARE = 0.75


def _is_float32_quantized(v):
    """220704/245754: large non-integers that are float32 values or 6-dp rounded dyadics k/1024."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return False
    f32 = v.astype(np.float32).astype(float)
    non_int = np.abs(v - np.round(v)) > 1e-3
    dyadic_1024 = np.abs(v * 1024.0 - np.rint(v * 1024.0)) <= 1e-2
    ok = (np.abs(v) >= _F32_MIN_MAG) & non_int & ((np.abs(v - f32) < 1e-6) | dyadic_1024)
    return float(ok.mean()) >= _F32_SHARE


def _is_rational_difference_lattice(diff, min_n=12, max_q=60, share=0.95):
    """244462 (k/23), 244911 (k/21), 245741 (k/2): pairwise differences all sit on k/q for one small q >= 2.

    Excludes 0.1-multiple shifts (#9921) and all-integer shifts (#10215/#10216) so genuine decimal/integer
    tail-shift fabrication is never suppressed.
    """
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if len(d) < min_n:
        return False
    # 245741: long instrument curves quantized to half-integers (k/2) with substantial odd-half share.
    if (
        len(d) >= 50
        and float(np.mean(np.abs(d * 2.0 - np.rint(d * 2.0)) <= 1e-4)) >= share
        and float(np.mean(np.abs(d - np.rint(d)) >= 0.49)) >= 0.30
    ):
        return True
    # 244462 (k/23), 244911 (k/21): require >= 20% genuinely non-0.1-multiple differences.
    if float(np.mean(np.abs(d * 10.0 - np.rint(d * 10.0)) > 1e-4)) < 0.20:
        return False
    for q in range(3, max_q + 1):
        if 10 % q == 0:
            continue
        if float(np.mean(np.abs(d * q - np.rint(d * q)) <= 1e-4 * q)) >= share:
            return True
    return False


def _is_arithmetic_progression_shift(x, y, min_len=5, share=0.8, tol=1e-6):
    """220761: b - a is a uniform linear ramp (e.g. dG(eta) = dG(0) - n*e*eta): constant non-zero second difference."""
    d = np.asarray(y, float) - np.asarray(x, float)
    if len(d) < min_len or not np.all(np.isfinite(d)):
        return False
    dd = np.diff(d)
    step = float(np.median(dd))
    if abs(step) <= tol:
        return False
    return float(np.mean(np.abs(dd - step) < tol)) >= share


def fractional_tail_null_scored(a, b, columns, background, emit):
    if _rational_column(a) or _rational_column(b):
        return False
    if _is_shared_denominator_ratio(a, b):
        return False
    if any(_FT_XAXIS_HDR.search(c.label) or _FT_DELTA_HDR.search(c.label) for c in (a, b)):
        return False
    if any(_FT_CALC_SHEET_CTX.search(_sheet_context(c.sheet)) for c in (a, b)):
        return False
    if any(_FT_ENTROPY_HDR.search(c.label) for c in (a, b)) or _is_isotope_d_excess(a, b):
        return False
    for kind, ia, ib in alignments(a, b):
        x, y = a.x[ia], b.x[ib]
        if is_linear_in_index(y - x):
            continue  # constant-slope row offset, e.g. sloped baselines
        if _is_residual_axis(a, b, ia, ib):
            continue
        # Scientific-notation underflow (1e-51 vs 0) is not a tail match.
        hp = (a.dec[ia] >= 4) & (b.dec[ib] >= 4) & (abs(x) >= _FT_UNDERFLOW) & (abs(y) >= _FT_UNDERFLOW)
        n = int(hp.sum())
        if n < 6:
            continue
        if _is_exact_scaling(x, y) or _is_power_of_ten_conversion(x, y):
            continue
        if _is_rational_difference_lattice((y - x)[hp]):
            continue
        # 234124: piecewise-uniform monotonic time/delay/wavelength X-axis grids shifted by 1 index.
        if len(x) >= 10:
            dx, dy = np.diff(x), np.diff(y)
            if (
                (bool(np.all(dx >= -1e-12)) or bool(np.all(dx <= 1e-12)))
                and (bool(np.all(dy >= -1e-12)) or bool(np.all(dy <= 1e-12)))
                and len(np.unique(np.round(dx, 6))) <= 6
                and len(np.unique(np.round(dy, 6))) <= 6
            ):
                continue
        for attr, unit in (("t1", 1.0), ("t01", 0.1)):
            if attr == "t01" and (_coarse_or_noise_column(a) or _coarse_or_noise_column(b)):
                continue
            tx, ty = getattr(a, attr)[ia], getattr(b, attr)[ib]
            same = hp & (tx == ty)
            matched = same & (x != y)
            if matched.sum() < 6 or (matched.sum() / n) < 0.25:
                continue  # require >=25% match share to reject sparse mod-1 spectroscopy noise (#255566)
            if has_stepping_tail(tx, same):
                continue
            if _is_float32_quantized(x[matched]) and _is_float32_quantized(y[matched]):
                continue
            # WM-766: DMS lat/lon & 60-bin replicate-average 1/60 quantization (#252321, #254775).
            if (
                float(np.mean(np.abs(x[matched] * 60.0 - np.rint(x[matched] * 60.0)) <= 1e-4)) >= 0.8
                and float(np.mean(np.abs(y[matched] * 60.0 - np.rint(y[matched] * 60.0)) <= 1e-4)) >= 0.8
            ):
                continue
            if _is_arithmetic_progression_shift(x[matched], y[matched]):
                continue
            offsets = np.rint((y - x)[matched] / unit) * unit
            nz = offsets[offsets != 0]
            if (
                len(nz) > 0
                and float(
                    np.mean(
                        (np.abs(nz) >= 45.0)
                        & (np.abs(nz) <= 360.0)
                        & (np.abs(nz - 45.0 * np.rint(nz / 45.0)) <= 1e-6)
                    )
                )
                >= 0.9
            ):
                continue  # benign 45/90/180/270-deg angular / principal-axis shifts (225058, 225716)
            distinct = np.unique(np.round(nz, 9))
            if len(distinct) < 3:
                continue
            cx, cy = Counter(tx[hp].tolist()), Counter(ty[hp].tolist())
            # Non-aligned pairs between the two series plus the sheet-local rate.
            shared = sum(v * cy[t] for t, v in cx.items()) - int(same.sum())
            pair_rate = shared / max(1, n * n - n)
            p_null = max(
                pair_rate,
                background.rate(a.sheet, columns, attr),
                background.rate(b.sheet, columns, attr),
            )
            p_value = float(binom.sf(int(matched.sum()) - 1, n, max(p_null, 1e-3)))
            if p_value >= 1e-8:
                continue
            if _is_derived_difference(a, b, columns):
                return False
            if _is_shared_blank_subtraction(a, b, ia, matched) or _is_nonintegral_shared_tail_clique(a, b, ia):
                return False
            rest = hp & ~same & (x != 0) & (y != 0)
            tenfold = int(np.sum(rest & ((abs(y - 10 * x) <= 1e-9 * abs(y)) | (abs(x - 10 * y) <= 1e-9 * abs(x)))))
            rows = np.flatnonzero(matched)
            emit(
                "fractional_tail_null_scored",
                a,
                b=b.ref,
                b_asset=b.sheet.asset,
                alignment=kind,
                modulus=unit,
                n=n,
                matched=int(matched.sum()),
                distinct_offsets=len(distinct),
                offsets=[float(o) for o in offsets[:12]],
                p_null=p_null,
                p_value=p_value,
                zero_sum_offsets=bool(abs(offsets.sum()) <= 1e-9),
                tenfold_decimal_shift=bool(tenfold),
                tenfold_pairs=tenfold,
                rows_a=[int(a.start + ia[rows[0]]), int(a.start + ia[rows[-1]])],
                rows_b=[int(b.start + ib[rows[0]]), int(b.start + ib[rows[-1]])],
            )
            return True
    return False


# ---------------------------------------------------------------------------
# Rule 4: block_reorder_or_lag_shift
# ---------------------------------------------------------------------------


def _unique_tails(col, mask):
    t = col.t1[mask]
    return len(t) and np.unique(t).size >= 0.9 * len(t)


_NESTED_CUTOFF_HDR = re.compile(r"(?:fc|fold\s*change|log2?fc|p_?val|padj|fdr|q_?val)\s*[<>]=?\s*\d", re.IGNORECASE)


def block_reorder(a, b, emit):
    n = min(len(a.x), len(b.x))
    if n < 10:
        return False
    x, y = a.x[:n], b.x[:n]
    hp = (a.dec[:n] >= 3) & (b.dec[:n] >= 3)
    if hp.mean() < 0.9 or not _unique_tails(a, slice(0, n)) or not _unique_tails(b, slice(0, n)):
        return False
    if v9.sdf._is_monotonic(x) or v9.sdf._is_monotonic(y):
        return False  # sorted copies
    ta, tb = a.t1[:n], b.t1[:n]
    if np.mean(ta == tb) >= 0.35:
        return False
    where = {t: i for i, t in enumerate(ta.tolist())}
    perm = np.array([where.get(t, -1) for t in tb.tolist()])
    mapped = perm >= 0
    if mapped.mean() < 0.8:
        return False
    # Contiguous blocks of size >= 4 that keep their internal order.
    cont = np.r_[False, (perm[1:] == perm[:-1] + 1) & mapped[1:] & mapped[:-1]]
    blocks = []
    start = 0
    for i in range(1, n + 1):
        if i == n or not cont[i]:
            if mapped[start] and i - start >= 4:
                blocks.append((start, i, int(perm[start] - start)))
            start = i
    covered = sum(e - s for s, e, _ in blocks)
    if covered < 0.8 * n or len({shift for *_, shift in blocks}) < 2:
        return False
    off = np.rint(y[mapped] - x[perm[mapped]])
    nonzero = off != 0
    # 242640: ranked fold-change list filtered at two nested cutoffs (FC>1.5 vs FC>1.47) with exact zero offsets.
    if not nonzero.any() and _NESTED_CUTOFF_HDR.search(a.label) and _NESTED_CUTOFF_HDR.search(b.label):
        return False
    same_sheet = a.sheet is b.sheet and a.label and b.label and a.label != b.label
    if not (nonzero.mean() >= 0.5 and np.unique(off[nonzero]).size >= 2) and not same_sheet:
        return False
    emit(
        "block_reorder_or_lag_shift",
        a,
        b=b.ref,
        b_asset=b.sheet.asset,
        mode="block_reorder",
        n=n,
        aligned_match_rate=float(np.mean(ta == tb)),
        multiset_match_rate=float(mapped.mean()),
        blocks=[[int(s + b.start), int(e - 1 + b.start), int(shift)] for s, e, shift in blocks[:12]],
        offset_kind="whole_number" if nonzero.any() else "exact",
        offsets=[int(o) for o in off[:12]],
    )
    return True


def lag_shift(a, b, emit):
    for kind, ia, ib in alignments(a, b):
        n = len(ia)
        if n < 11:
            continue
        hpa, hpb = a.dec >= 3, b.dec >= 3
        ta, tb = a.t1, b.t1
        eq0 = (ta[ia] == tb[ib]) & hpa[ia] & hpb[ib]
        for l0, e0 in runs(eq0):
            if e0 - l0 < 5:
                continue
            for L in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
                ja = ia + L
                ok = (ja >= 0) & (ja < len(a.x))
                eqL = np.zeros(n, bool)
                eqL[ok] = (ta[ja[ok]] == tb[ib[ok]]) & hpa[ja[ok]] & hpb[ib[ok]]
                for l1, e1 in runs(eqL):
                    if e1 - l1 < 6 or not (e0 - 1 <= l1 <= e0 + 1):
                        continue
                    seg_a = np.r_[ia[l0:e0], ja[l1:e1]]
                    seg_b = np.r_[ib[l0:e0], ib[l1:e1]]
                    if np.unique(ta[seg_a]).size < 0.9 * len(seg_a):
                        continue
                    off = np.rint(b.x[seg_b] - a.x[seg_a])
                    distinct = np.unique(off[off != 0])
                    if len(distinct) < 3:
                        continue
                    emit(
                        "block_reorder_or_lag_shift",
                        a,
                        b=b.ref,
                        b_asset=b.sheet.asset,
                        mode="lag_shift",
                        alignment=kind,
                        lag=int(L),
                        lag0_rows_b=[int(b.start + ib[l0]), int(b.start + ib[e0 - 1])],
                        lagged_rows_b=[int(b.start + ib[l1]), int(b.start + ib[e1 - 1])],
                        n=int(len(seg_b)),
                        distinct_offsets=len(distinct),
                        offsets=[int(o) for o in off[:12]],
                    )
                    return True
    return False


# ---------------------------------------------------------------------------
# Rule 5: any_position_midpoint_and_sd_mean
# ---------------------------------------------------------------------------

STDEV_RX = re.compile(r"^=(STDEV(?:\.S|\.P)?|STDEVA|STDEVP)\(([A-Z]{1,3}\d+:[A-Z]{1,3}\d+)\)$")
AVERAGE_RX = re.compile(r"^=AVERAGE\(([A-Z]{1,3}\d+:[A-Z]{1,3}\d+)\)$")


def _cells(rng):
    c0, r0, c1, r1 = range_boundaries(rng)
    return {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}


def stdev_includes_mean(sheet, emit):
    norm = {k: normalize_formula(f) for k, f in sheet.formulas.items()}
    rows = []
    for (r, c), f in norm.items():
        m = STDEV_RX.match(f)
        if not m:
            continue
        cells = _cells(m[2])
        if len(cells) > 64:
            continue
        for cell in cells:
            avg = AVERAGE_RX.match(norm.get(cell, ""))
            if avg and (inner := _cells(avg[1])) and inner < cells and cell not in inner and len(inner) >= 2:
                rows.append((r, c, sheet.formulas[r, c], sheet.formulas[cell]))
                break
    if len(rows) >= 4:
        rows.sort()
        r, c, f, g = rows[0]
        emit(
            "any_position_midpoint_and_sd_mean",
            None,
            a=[sheet.name, "column", c, rows[0][0], rows[-1][0], " | ".join(sheet.header_lines(r, c))],
            mode="stdev_includes_own_mean",
            n=len(rows),
            stdev_formula=f,
            average_formula=g,
            rows=[int(t[0]) for t in rows[:12]],
        )


MIDPOINT_HEADER = re.compile(
    r"(?:^|[^a-z])(?:mid\w*|cent(?:er|re)\w*|edges?|lower|upper|bounds?|range|start|end|geomean|gmean)(?=$|[^a-z])",
    re.IGNORECASE,
)


# Log-scale estimate triplets (OR/HR/RR + CI bounds, mle|cilow|cihigh): the estimate is the
# geometric/arithmetic midpoint of its CI by construction.
_ESTIMATE_CI_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:or|hr|rr|odds[\s_-]?ratio|hazard[\s_-]?ratio|risk[\s_-]?ratio|mle|estimate|ci|cilow|cihigh|"
    r"ci_low|ci_high|lcl|ucl|lci|uci|l95|u95|lower[\s_-]?95|upper[\s_-]?95|lb95|ub95|"
    r"hrlowercl|hruppercl|orlower|orupper|lci95|uci95|beta[\s_-]?2\.5|97\.5%|mzmin|mzmax|mzmed|"
    r"syst[\s_-]?(?:low|high)|plus|minus|top|bottom|depth|ssp\d*)(?=$|[^a-z0-9])",
    re.IGNORECASE,
)


def _block_label_ok(sheet, cols, first):
    for c in cols:
        label = " | ".join(sheet.header_lines(first, c))
        if (
            _ESTIMATE_CI_HDR.search(label)
            or is_summary_or_axis_header(label)
            or sdf.INTERVAL.search(label)
            or MIDPOINT_HEADER.search(label)
            or SYMMETRIC_BOUNDS.search(label)
        ):
            return False
    return True


def _constant_pair_sum(B, constants=(1.0, 2.0, 100.0), tol=1e-6, share=0.9):
    """Two columns summing to 1, 2 or 100 on nearly every row (mean-1 / fold-change / percent normalization)."""
    w = B.shape[1]
    for i in range(w):
        for j in range(i + 1, w):
            s = B[:, i] + B[:, j]
            for c in constants:
                if (abs(s - c) <= tol).mean() >= share:
                    return True
    return False


def _is_underflow_or_wide_range(B, max_span=1e6, tiny=1e-10):
    """p-value / FDR style columns: near-zero medians or > 6 orders of magnitude of dynamic range."""
    for j in range(B.shape[1]):
        a = np.abs(B[:, j])
        if np.median(a) < tiny:
            return True
        pos = a[a > 0]
        if len(pos) and pos.max() / pos.min() > max_span:
            return True
    return False


def _is_smooth_curve(col, max_rel_d2=0.1):
    d1 = np.diff(col)
    if len(d1) < 3 or not (np.all(d1 > 0) or np.all(d1 < 0)):
        return False
    return bool(np.median(abs(np.diff(d1))) <= max_rel_d2 * np.median(abs(d1)))


def midpoint_blocks(sheet, emit):
    V = sheet.values
    used = set()
    H, W = V.shape
    for c0 in range(W):
        if c0 in used:
            continue
        for w in range(3, 7):
            if c0 + w > W:
                break
            block = V[:, c0 : c0 + w]
            full = np.isfinite(block).all(axis=1)
            for l, r in runs(full):
                if r - l < 6:
                    continue
                cols = list(range(c0 + 1, c0 + w + 1))
                B = block[l:r]
                # Vectorized screen with the loosest admissible tolerance (3 decimals).
                others = (B.sum(axis=1, keepdims=True) - B) / (w - 1)
                loose = abs(B - others) <= np.maximum(5e-4, 1e-5 * abs(others))
                with np.errstate(divide="ignore", invalid="ignore"):
                    logs = np.log(np.where(B > 0, B, np.nan))
                    geo = np.exp((np.nansum(logs, axis=1, keepdims=True) - logs) / (w - 1))
                loose |= abs(B - geo) <= np.maximum(5e-4, 1e-5 * abs(geo))
                if loose.any(axis=1).sum() < max(6, 0.8 * len(B)):
                    continue
                if not _block_label_ok(sheet, cols, int(l) + 1):
                    continue
                if is_low_denom_grid(B.ravel()) or any(is_axis(B[:, j]) for j in range(w)):
                    continue
                if _constant_pair_sum(B):
                    continue
                if _is_underflow_or_wide_range(B):
                    continue
                # 221867: tiny-dynamic-range (<0.1%) physics heatmaps / constant-step 2D meshgrids (w >= 4).
                if float(np.ptp(B)) <= 1e-3 * max(1.0, abs(float(np.median(B)))):
                    continue
                if w >= 4:
                    hdiff = np.diff(B, axis=1)
                    if float(np.mean(np.ptp(hdiff, axis=1) <= 1e-6 * np.maximum(1.0, np.abs(hdiff[:, 0])))) >= 0.8:
                        continue
                smooth = all(_is_smooth_curve(B[:, j]) for j in range(w))
                dec = decimals_array(B)
                hp = (dec >= 3).all(axis=1) & (abs(B) > 0).all(axis=1)
                if hp.sum() < 6:
                    continue
                hits = []
                for t in np.flatnonzero(hp):
                    row = B[t]
                    for j in range(w):
                        others = np.delete(row, j)
                        tol_abs = 0.5 * 10.0 ** (-dec[t, j]) + 1e-12
                        if np.ptp(others) <= 20 * tol_abs:
                            continue
                        am = others.mean()
                        kinds = []
                        # Interpolated / resampled curves only count when exact to float precision.
                        tol_a = 1e-12 * max(1.0, abs(am)) if smooth else max(tol_abs, 1e-5 * abs(am))
                        if abs(row[j] - am) <= tol_a:
                            kinds.append("arithmetic")
                        if np.all(others > 0):
                            gm = math.exp(np.log(others).mean())
                            tol_g = 1e-12 * max(1.0, gm) if smooth else max(tol_abs, 1e-5 * gm)
                            if abs(row[j] - gm) <= tol_g:
                                kinds.append("geometric")
                        if kinds and (int(l + t + 1), c0 + j + 1) not in sheet.formulas:
                            hits.append((int(l + t + 1), j, kinds))
                            break
                rows_hit = {h[0] for h in hits}
                if len(rows_hit) >= 6 and len(rows_hit) >= 0.8 * hp.sum():
                    downstream = 0
                    lo, hi = int(l) + 1, int(r)
                    for (fr, fc), f in sheet.formulas.items():
                        for m in re.finditer(r"([A-Z]{1,3}\d+:[A-Z]{1,3}\d+)", normalize_formula(f)):
                            cc0, rr0, cc1, rr1 = range_boundaries(m[1])
                            if cc0 <= c0 + w and cc1 >= c0 + 1 and rr0 <= hi and rr1 >= lo:
                                downstream += 1
                                break
                    kinds = Counter(k for h in hits for k in h[2])
                    emit(
                        "any_position_midpoint_and_sd_mean",
                        None,
                        a=[sheet.name, "block", c0 + 1, lo, hi, " | ".join(" / ".join(sheet.header_lines(lo, c)) for c in cols)],
                        mode="any_position_midpoint",
                        width=w,
                        n=int(hp.sum()),
                        matched=len(rows_hit),
                        positions=sorted(Counter(int(h[1]) + 1 for h in hits).items()),
                        kinds=dict(kinds),
                        downstream=downstream,
                        rows=[h[0] for h in hits[:12]],
                    )
                    used.update(range(c0, c0 + w))
                    break
            if c0 in used:
                break


# ---------------------------------------------------------------------------
# Rule 5b: non_adjacent_column_mean
# ---------------------------------------------------------------------------

NAM_POOL = 32
NAM_TOL = 1e-12


def non_adjacent_column_mean(sheet, columns, emit):
    """A hardcoded column equal to the exact mean of k >= 3 other columns anywhere in the sheet.

    One least-squares solve per target (target ~ pool columns); an exact fit whose weights are
    1/k on k columns and 0 elsewhere is then confirmed row by row.
    """
    V = sheet.values
    for t in columns:
        n = len(t.x)
        if n < 8 or t.formula_rows.any() or SUMMARY_COLUMN.search(t.label):
            continue
        if np.unique(t.x).size < 8 or is_axis(t.x) or np.ptp(t.x) == 0 or is_low_denom_grid(t.x):
            continue
        d = np.diff(t.x)
        if np.all(d >= 0) or np.all(d <= 0):
            continue
        block = V[t.start - 1 : t.end]
        pool = [
            j
            for j in np.flatnonzero(np.isfinite(block).all(axis=0))
            if j != t.index - 1 and np.ptp(block[:, j]) > 0
        ]
        if len(pool) < 3:
            continue
        if len(pool) > min(NAM_POOL, n - 2):
            cap = min(NAM_POOL, n - 2)
            if cap < 3:
                continue
            corr = [abs(np.corrcoef(block[:, j], t.x)[0, 1]) for j in pool]
            pool = [pool[i] for i in np.argsort(corr)[::-1][:cap]]
        A = block[:, pool]
        w, *_ = np.linalg.lstsq(A, t.x, rcond=None)
        chosen = np.flatnonzero(abs(w) > 1e-3)
        k = len(chosen)
        if k < 3 or np.any(abs(w[chosen] - 1 / k) > 1e-6):
            continue
        dev = float(np.max(abs(A[:, chosen].mean(axis=1) - t.x)))
        if dev > NAM_TOL * max(1.0, float(np.max(abs(t.x)))):
            continue
        members = [pool[i] + 1 for i in chosen]
        if any(np.array_equal(block[:, m - 1], t.x) for m in members):
            continue
        emit(
            "non_adjacent_column_mean",
            t,
            members=members,
            k=k,
            n=n,
            max_abs_dev=dev,
        )


# ---------------------------------------------------------------------------
# Rule 6: piecewise_scaled_curve
# ---------------------------------------------------------------------------


def piecewise_scaled_curve(columns, emit):
    groups = defaultdict(list)
    for col in columns:
        if (
            len(col.x) >= 20
            and np.all(col.x != 0)
            and col.eligible
            and not DERIVED.search(col.label)
            and np.mean(col.dec >= 3) >= 0.8
        ):
            groups[len(col.x)].append(col)
    budget = CURVE_PAIRS
    for n, group in groups.items():
        if len(group) < 2:
            continue
        X = np.array([c.x for c in group])
        for i, a in enumerate(group):
            if budget <= 0:
                return
            rest = X[i + 1 :]
            budget -= len(rest)
            R = rest / a.x
            jump = abs(np.diff(R, axis=1)) > 1e-4 * np.maximum(abs(R[:, 1:]), abs(R[:, :-1]))
            nb = jump.sum(axis=1)
            for j in np.flatnonzero((nb >= 1) & (nb <= 2)):
                k = np.median(R[j])
                if np.max(abs(R[j] - k)) <= 1e-2 * abs(k):
                    continue  # one global scale already explains the pair
                b = group[i + 1 + j]
                if a.sheet is b.sheet and a.start != b.start:
                    continue
                if b.formula_rows.any() or a.formula_rows.any():
                    continue
                cuts = np.flatnonzero(jump[j]) + 1
                segments = np.split(np.arange(n), cuts)
                if min(map(len, segments)) < 6:
                    continue
                r = R[j]
                ks = []
                for seg in segments:
                    ks.append(float(np.median(r[seg])))
                    if np.max(abs(r[seg] - ks[-1])) >= 1e-4 * abs(ks[-1]):
                        break
                else:
                    if all(abs(p - q) / max(abs(p), abs(q)) >= 0.02 for p, q in zip(ks, ks[1:])):
                        emit(
                            "piecewise_scaled_curve",
                            a,
                            b=b.ref,
                            b_asset=b.sheet.asset,
                            n=n,
                            scales=ks,
                            breakpoints_b=[int(b.start + c) for c in cuts],
                            segment_lengths=[len(s) for s in segments],
                            global_max_rel_err=float(np.max(abs(R[j] - k)) / abs(k)),
                        )


# ---------------------------------------------------------------------------
# Rule 7: prism_duplicate_fit_stats
# ---------------------------------------------------------------------------


def prism_duplicate_fit_stats(sheet, columns, emit):
    labels = defaultdict(list)
    for (r, c), t in sheet.text.items():
        if PRISM_LABEL.match(t):
            labels[c].append(r)
    for c0, rows in labels.items():
        rows = sorted(r for r in rows if 1 <= r <= sheet.values.shape[0])
        if len(rows) < 4:
            continue
        # 245785/245480: proteomics tables with amino-acid 'K' rows repeat one label; real Prism tables have >=4 distinct fit parameters.
        if len({sheet.text[r, c0].strip().casefold() for r in rows}) < 4:
            continue
        first = rows[0]
        right = [c for c in range(c0 + 1, min(c0 + 21, sheet.values.shape[1] + 1))]
        vals = {c: np.array([sheet.values[r - 1, c - 1] for r in rows]) for c in right}

        def name(c):
            for r in range(first - 1, max(0, first - 8), -1):
                t = sheet.text.get((r, c))
                if t and not PRISM_LABEL.match(t):
                    return t
            return ""

        for p, q in combinations(right, 2):
            u, v = vals[p], vals[q]
            same = np.isfinite(u) & (u == v)
            idx = [
                i
                for i in np.flatnonzero(same)
                if u[i] not in (0.0, 1.0) and u[i] != round(u[i]) and significant(u[i]) >= 4
            ]
            if len(idx) < 8:
                continue
            na, nb = name(p), name(q)
            if not na or not nb or na.casefold() == nb.casefold():
                continue
            raw = {}
            for col in columns:
                if col.sheet is sheet and col.index in (p, q) and col.start <= rows[-1] and col.end >= first:
                    continue
                for nm in (na, nb):
                    if nm.casefold() in (h.casefold() for h in col.headers):
                        raw.setdefault(nm, col)
            if len(raw) < 2:
                continue
            xa, xb = raw[na].x, raw[nb].x
            m = min(len(xa), len(xb))
            if np.array_equal(xa[:m], xb[:m]):
                continue
            emit(
                "prism_duplicate_fit_stats",
                None,
                a=[sheet.name, "column", p, first, rows[-1], na],
                b=[sheet.name, "column", q, first, rows[-1], nb],
                b_asset=sheet.asset,
                n=len(idx),
                parameters=[sheet.text[rows[i], c0] for i in idx[:16]],
                values=[float(u[i]) for i in idx[:16]],
                raw_a=raw[na].ref,
                raw_b=raw[nb].ref,
                raw_differs=True,
            )


# ---------------------------------------------------------------------------
# Rule 8: opposing_group_offset_formula
# ---------------------------------------------------------------------------

_OFFSET_REF_FIRST = re.compile(r"^=([A-Z]{1,3})(\d{1,7})([+-])((?:\d+\.?\d*|\.\d+)(?:E[+-]?\d+)?)$")
_OFFSET_NUM_FIRST = re.compile(r"^=([+-]?(?:\d+\.?\d*|\.\d+)(?:E[+-]?\d+)?)\+([A-Z]{1,3})(\d{1,7})$")
_BENIGN_OFFSET_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"blank|blk|bkg|bg|nobg|un-?back|background|baseline|corr(?:ected)?|calibrat\w*|"
    r"net|tare|gross|offset|shift\w*|stacked|waterfall|"
    r"ddct|dct|d+c[tq]|[Δ△]{1,2}\s*c[tqт]|c[tq]|cт|gapdh|substra?ct\w*|"
    r"cent(?:er|re)d?|norm\w*|z[\s_-]?score|zscore|standardi[sz]\w*|"
    r"temp(?:erature)?|kelvin|celsius|fahrenheit|deg[\s_-]?[cfk]|"
    r"angle|deg(?:ree)?s?|phase|azimuth|orientation|"
    r"year|yr|age|date|time\d*|rt|position|pos\.?|start|end|coord\w*|index|id|bin|df|"
    r"stratigraph\w*|strat\.?|height|depth|elevat\w*|datum|outcrop|dbcc|dbsc|bark|"
    r"wavelength|wavenumber|raman|2\s*-?\s*theta|2θ|xrd|ftir|m\s*/\s*z|mz|mass|"
    r"potential|voltage|ljp|rhe|she|sce|ag/?agcl|axis|x-?axis|y-?axis|"
    r"intensity|spectr\w*|absorb[ae]nce|od\d*|counts?|a\.?\s*u\.?|arb\.?|"
    r"differences?|measured|true|container|day|adj(?:usted)?|delta|plus\s*\d+|minus\s*\d+|max|min"
    r")(?=$|[^a-z0-9])|r\s*-\s*b(?=$|[^a-z0-9])|\b0\s*s\b|t\s*=\s*0",
    re.IGNORECASE,
)


def _parse_same_row_offset(expr, row, col):
    """Parse =REF+c or =REF-c or =c+REF where REF is same-row, different column."""
    f = normalize_formula(expr)
    m = _OFFSET_REF_FIRST.match(f)
    if m:
        ref_col = column_index_from_string(m[1])
        ref_row = int(m[2])
        if ref_row != row or ref_col == col:
            return None
        val = float(m[4])
        c = val if m[3] == "+" else -val
        return (ref_col, c) if abs(c) > 1e-12 else None
    m = _OFFSET_NUM_FIRST.match(f)
    if m:
        ref_col = column_index_from_string(m[2])
        ref_row = int(m[3])
        if ref_row != row or ref_col == col:
            return None
        c = float(m[1])
        return (ref_col, c) if abs(c) > 1e-12 else None
    return None


def _is_datum_constant(c, ref_vals):
    ac = abs(c)
    if any(abs(ac - k) <= 1e-3 for k in (273.15, 273.0, 180.0, 360.0, 100.0)):
        return True
    if abs(ac - 1.007276) <= 0.0025:
        return True
    if abs(ac - 1.0) <= 1e-9 and len(ref_vals) >= 4:
        diffs = np.diff(ref_vals)
        if np.all(np.abs(diffs - 1.0) <= 1e-9) or np.all(np.abs(diffs + 1.0) <= 1e-9):
            return True
    return False


def _is_stacked_ladder(constants):
    """True if >= 3 positive constants form a regular arithmetic ladder (or 2-step 100/200 ladder)."""
    uniq = sorted({round(c, 6) for c in constants if c > 0})
    if len(uniq) >= 3:
        diffs = np.diff(uniq)
        step = float(np.median(diffs))
        if step > 0 and np.max(np.abs(diffs - step)) <= 1e-3 * step:
            return True
    if len(uniq) == 2:
        lo, hi = uniq
        if lo >= 10.0 and abs(hi - 2.0 * lo) <= 1e-6 * lo:
            e = math.log10(lo)
            if abs(e - round(e)) < 1e-6:
                return True
    return False


def opposing_group_offset_formula(sheet, emit):
    """Detect opposing-sign (+c vs -d) or unequal group constant-offset Excel formulas."""
    by_col_ref = defaultdict(list)
    for (r, c), expr in sheet.formulas.items():
        parsed = _parse_same_row_offset(expr, r, c)
        if parsed is not None:
            ref_col, off = parsed
            by_col_ref[c, ref_col].append((r, off, expr))

    blocks = []
    all_pos_consts = []
    for (col, ref_col), items in by_col_ref.items():
        if len(items) < 5:
            continue
        items.sort()
        # Split into contiguous same-sign blocks (allow gap <= 1 row)
        cur = [items[0]]
        groups = []
        for it in items[1:]:
            prev_r, prev_o, _ = cur[-1]
            if it[0] - prev_r <= 2 and (it[1] > 0) == (prev_o > 0):
                cur.append(it)
            else:
                if len(cur) >= 5:
                    groups.append(cur)
                cur = [it]
        if len(cur) >= 5:
            groups.append(cur)

        for grp in groups:
            rows = [g[0] for g in grp]
            offs = np.array([g[1] for g in grp], float)
            lbl = " | ".join(sheet.header_lines(rows[0], col))
            ref_lbl = " | ".join(sheet.header_lines(rows[0], ref_col))
            # 225124/233943/234707/246156: top-of-sheet column or merged-banner headers above stacked sub-blocks.
            top_hdr = " | ".join(
                t
                for r_top in range(1, min(5, rows[0]))
                for c_top in (col, ref_col, col - 1)
                if (t := sheet.text.get((r_top, c_top)))
            )
            if (
                _BENIGN_OFFSET_HDR.search(lbl)
                or _BENIGN_OFFSET_HDR.search(ref_lbl)
                or _BENIGN_OFFSET_HDR.search(top_hdr)
            ):
                continue
            ref_vals = np.array(
                [
                    sheet.values[r - 1, ref_col - 1]
                    for r in rows
                    if 1 <= r <= sheet.values.shape[0] and 1 <= ref_col <= sheet.values.shape[1]
                ],
                float,
            )
            ref_vals = ref_vals[np.isfinite(ref_vals)]
            if len(ref_vals) >= 4 and (is_axis(ref_vals) or date_serials(ref_vals) or np.ptp(ref_vals) == 0):
                continue
            # Also split constant sub-blocks within the same sign if the constant changes cleanly
            subgroups = []
            if np.ptp(offs) <= 1e-9 * max(1.0, float(np.max(np.abs(offs)))):
                subgroups.append((grp, True))
            else:
                keys = [round(float(g[1]), 9) for g in grp]
                c_runs = _constant_runs(keys, 5)
                if len(c_runs) >= 2:
                    for s0, e0, _ in c_runs:
                        subgroups.append((grp[s0:e0], True))
                else:
                    subgroups.append((grp, False))
            for sub, is_const in subgroups:
                s_rows = [g[0] for g in sub]
                s_offs = np.array([g[1] for g in sub], float)
                s_ref_vals = np.array(
                    [
                        sheet.values[r - 1, ref_col - 1]
                        for r in s_rows
                        if 1 <= r <= sheet.values.shape[0] and 1 <= ref_col <= sheet.values.shape[1]
                    ],
                    float,
                )
                s_ref_vals = s_ref_vals[np.isfinite(s_ref_vals)]
                c_val = float(s_offs[0]) if is_const else float(np.median(s_offs))
                if is_const and c_val > 0:
                    all_pos_consts.append(c_val)
                if is_const and _is_datum_constant(c_val, s_ref_vals):
                    continue
                blocks.append(
                    {
                        "col": col,
                        "ref_col": ref_col,
                        "start": s_rows[0],
                        "end": s_rows[-1],
                        "n": len(s_rows),
                        "sign": 1 if c_val > 0 else -1,
                        "is_const": is_const,
                        "c": c_val,
                        "min_c": float(np.min(s_offs)),
                        "max_c": float(np.max(s_offs)),
                        "label": lbl,
                        "ref_label": ref_lbl,
                        "formula": sub[0][2],
                        "ref_vals": s_ref_vals,
                    }
                )

    if len(blocks) < 2:
        return

    # Mode 1: opposing_signs (+c on one group, -d on another group)
    emitted_pairs = set()
    pos_blocks = [b for b in blocks if b["sign"] > 0]
    neg_blocks = [b for b in blocks if b["sign"] < 0]
    for p in pos_blocks:
        for n in neg_blocks:
            if not (p["is_const"] or n["is_const"]):
                continue
            overlap = min(p["end"], n["end"]) - max(p["start"], n["start"]) + 1
            gap = max(p["start"] - n["end"], n["start"] - p["end"])
            same_col = p["col"] == n["col"]
            if not (same_col or overlap >= 5 or gap <= 5):
                continue
            # Exclude symmetric +/-0.5 midpoint adjustment on integer bins
            if (
                p["is_const"]
                and n["is_const"]
                and abs(p["c"] - 0.5) <= 1e-9
                and abs(n["c"] + 0.5) <= 1e-9
                and len(p["ref_vals"]) >= 4
                and np.all(np.abs(p["ref_vals"] - np.rint(p["ref_vals"])) <= 1e-9)
            ):
                continue
            emitted_pairs.add((id(p), id(n)))
            emit(
                "opposing_group_offset_formula",
                None,
                a=[sheet.name, "column", p["col"], p["start"], p["end"], p["label"]],
                b=[sheet.name, "column", n["col"], n["start"], n["end"], n["label"]],
                mode="opposing_signs",
                positive_offset=p["c"] if p["is_const"] else [p["min_c"], p["max_c"]],
                negative_offset=n["c"] if n["is_const"] else [n["min_c"], n["max_c"]],
                positive_constant=p["is_const"],
                negative_constant=n["is_const"],
                n_positive=p["n"],
                n_negative=n["n"],
                formula_positive=p["formula"],
                formula_negative=n["formula"],
                blocks_count=len(blocks),
            )

    # Mode 2: unequal_group_offsets (distinct non-zero constants across competing groups/methods)
    const_blocks = [b for b in blocks if b["is_const"]]
    pos_ladder = _is_stacked_ladder(all_pos_consts)
    for b1, b2 in combinations(const_blocks, 2):
        if (id(b1), id(b2)) in emitted_pairs or (id(b2), id(b1)) in emitted_pairs:
            continue
        if b1["sign"] != b2["sign"]:
            continue
        if abs(b1["c"] - b2["c"]) <= 1e-6 * max(abs(b1["c"]), abs(b2["c"]), 1.0):
            continue
        same_col = b1["col"] == b2["col"]
        overlap = min(b1["end"], b2["end"]) - max(b1["start"], b2["start"]) + 1
        # Whole-number same-sign offsets (+30 / +90 days, +1 / +2 steps) are unit or schedule shifts.
        if decimals(b1["c"]) == 0 and decimals(b2["c"]) == 0 and abs(b1["c"]) >= 10 and abs(b2["c"]) >= 10:
            continue
        if b1["sign"] < 0:
            # Strict precision for all-negative: require same column partitioned rows with clean small constants
            if not same_col:
                continue
            if decimals(b1["c"]) > 2 or decimals(b2["c"]) > 2:
                continue
            # 200263: t=0 baseline zeroing where each curve subtracts its own first row's initial value (y[0] == 0).
            if (
                len(b1["ref_vals"]) > 0
                and len(b2["ref_vals"]) > 0
                and abs(float(b1["ref_vals"][0]) + b1["c"]) <= 1e-6 * max(1.0, abs(float(b1["ref_vals"][0])))
                and abs(float(b2["ref_vals"][0]) + b2["c"]) <= 1e-6 * max(1.0, abs(float(b2["ref_vals"][0])))
            ):
                continue
        else:
            if pos_ladder:
                continue
            if not same_col and (overlap < 8 or overlap < 0.8 * min(b1["n"], b2["n"])):
                continue
            if decimals(b1["c"]) > 3 or decimals(b2["c"]) > 3:
                continue
        emit(
            "opposing_group_offset_formula",
            None,
            a=[sheet.name, "column", b1["col"], b1["start"], b1["end"], b1["label"]],
            b=[sheet.name, "column", b2["col"], b2["start"], b2["end"], b2["label"]],
            mode="unequal_group_offsets",
            offsets=[b1["c"], b2["c"]],
            n_a=b1["n"],
            n_b=b2["n"],
            formula_a=b1["formula"],
            formula_b=b2["formula"],
            blocks_count=len(const_blocks),
        )


# ---------------------------------------------------------------------------
# Rule 9: rank1_synthetic_replicates
# ---------------------------------------------------------------------------

_RANK1_EXCLUDE_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"z[\s_-]?score|zscore|standardi[sz]\w*|norm\w*|scaled|cent(?:er|re)d?|"
    r"ci|lcl|ucl|lci\d*|uci\d*|low(?:er)?|upp(?:er)?|high|min|max|bound|limit|tol\w*|"
    r"pred\w*|est\w*|fit\w*|sim\w*|model\w*|calc\w*|theor\w*|"
    r"temp(?:erature)?|celsius|fahrenheit|kelvin|deg[\s_-]?[cfk]|"
    r"pct|percent|ratio|fold|cpm|tpm|fpkm|rpkm"
    r")(?=$|[^a-z0-9])",
    re.IGNORECASE,
)
_NONNEG_PHYSICAL = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"lc[\s_-]*ms|lcms|ms[\s_-]*peak|peak[\s_-]*area|metabolit\w*|lipid\w*|proteom\w*|"
    r"absorb[ae]nce|od\d*|conc(?:entration)?|fluor\w*|rfu|rlu|luminesc\w*|"
    r"distance|length|area|volume|mass|weight|height|width|diameter|thickness|"
    r"intensity|abundance|signal|counts?|viability|activity|uptake|expression|level"
    r")(?=$|[^a-z0-9])",
    re.IGNORECASE,
)


def _robust_affine_block(B, m, rel_tol):
    """Fit B[:, k] ≈ a_k * m + b_k across all columns simultaneously using quantile pairs + OLS."""
    n, w = B.shape
    order = np.argsort(m)
    quantiles = (
        (0.10, 0.90),
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.05, 0.95),
        (0.10, 0.50),
        (0.50, 0.90),
    )
    best_inliers = np.zeros(n, dtype=bool)
    denom = np.maximum(np.abs(B), np.maximum(np.abs(m)[:, None], 1.0))
    for q1, q2 in quantiles:
        i = int(order[min(n - 1, max(0, int(q1 * (n - 1))))])
        j = int(order[min(n - 1, max(0, int(q2 * (n - 1))))])
        dm = m[j] - m[i]
        if abs(dm) <= 1e-12:
            continue
        a = (B[j] - B[i]) / dm
        b = B[i] - a * m[i]
        pred = m[:, None] * a[None, :] + b[None, :]
        err = np.abs(B - pred) / denom
        inliers = np.all(err <= rel_tol, axis=1)
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            if best_inliers.sum() == n:
                break
    if best_inliers.sum() < 4:
        return None
    mi = m[best_inliers]
    if np.ptp(mi) <= 1e-12:
        return None
    A_mat = np.column_stack([mi, np.ones(len(mi))])
    coef, _, _, _ = np.linalg.lstsq(A_mat, B[best_inliers], rcond=None)
    a = coef[0]
    b = coef[1]
    pred = m[:, None] * a[None, :] + b[None, :]
    err = np.abs(B - pred) / denom
    inliers = np.all(err <= rel_tol, axis=1)
    if inliers.sum() < 4:
        return None
    max_err = float(np.max(err[inliers]))
    return a, b, inliers, max_err


def _is_simple_scale_ratio(a):
    """True when all slopes are simple integer multiples (e.g. 1:2:3 or 1:2:4) or negative."""
    if np.any(a <= 0):
        return True
    amin = float(np.min(a))
    ratios = a / amin
    if float(np.max(ratios)) >= 2.0 and np.all(np.abs(ratios - np.rint(ratios)) <= 1e-3):
        return True
    return False


def rank1_synthetic_replicates(sheet, emit):
    """Detect n=3..6 replicate blocks where ALL columns satisfy col_k ≈ a_k*m + b_k."""
    V = sheet.values
    H, W = V.shape
    if H < 10 or W < 3:
        return
    sheet_context = sheet.name + " " + " ".join(
        t for (r, _), t in sheet.text.items() if r <= 5
    )
    used = set()
    for c0 in range(W):
        if c0 in used:
            continue
        for w in (6, 5, 4, 3):
            if c0 + w > W or any(c in used for c in range(c0, c0 + w)):
                continue
            block = V[:, c0 : c0 + w]
            full = np.isfinite(block).all(axis=1)
            hit_here = False
            for l, r in runs(full):
                if r - l < 10:
                    continue
                cols = list(range(c0 + 1, c0 + w + 1))
                lo, hi = int(l) + 1, int(r)
                # Exclude formula columns
                if any((rr, cc) in sheet.formulas for cc in cols for rr in range(lo, hi + 1)):
                    continue
                # Exclude summary / axis / normalized / CI headers
                hdrs = [" | ".join(sheet.header_lines(lo, cc)) for cc in cols]
                if any(
                    is_summary_or_axis_header(h)
                    or DERIVED.search(h)
                    or MIDPOINT_HEADER.search(h)
                    or SD_LABEL.search(h)
                    or sdf.INTERVAL.search(h)
                    or _RANK1_EXCLUDE_HDR.search(h)
                    for h in hdrs
                ):
                    continue
                B = block[l:r]
                # WM-587: constant columns and mixed-scale blocks are not replicate sets.
                col_std = B.std(axis=0)
                if np.any(col_std <= 1e-9 * max(float(np.abs(B).max()), 1.0)):
                    continue
                col_rms = np.sqrt((B**2).mean(axis=0))
                if col_rms.max() > 100.0 * col_rms.min():
                    continue
                if is_low_denom_grid(B.ravel()) or any(is_axis(B[:, j]) or date_serials(B[:, j]) for j in range(w)):
                    continue
                m = B.mean(axis=1)
                if np.ptp(m) <= 1e-12 or np.unique(np.round(m, 9)).size < 0.8 * len(m):
                    continue
                # Exclude linear coordinate grids (m affine in row index)
                idx = np.arange(len(m), dtype=float)
                if np.std(m) > 0:
                    corr_idx = abs(float(np.corrcoef(idx, m)[0, 1]))
                    if corr_idx > 0.9999:
                        continue

                # Try strict < 1e-6 fit first; also check 1e-4 for impossible-negative physical blocks
                fit_strict = _robust_affine_block(B, m, 1e-6)
                fit_loose = fit_strict if fit_strict is not None else _robust_affine_block(B, m, 1e-4)
                if fit_loose is None:
                    continue

                # Evaluate strict mode (>= 90% rows, max rel error < 1e-6)
                chosen = None
                mode = None
                if fit_strict is not None:
                    a, b, inliers, max_err = fit_strict
                    if (
                        inliers.sum() >= 10
                        and inliers.mean() >= 0.90
                        and max_err < 1e-6
                        and np.max(np.abs(a - 1.0)) > 0.01
                        and np.ptp(a) > 0.01
                    ):
                        has_b = bool(np.max(np.abs(b)) > 1e-5 * max(float(np.ptp(m[inliers])), 1.0))
                        unit_like = not has_b and (
                            _is_simple_scale_ratio(a)
                            or any(
                                is_baseline_or_unit_shift(B[inliers, p], B[inliers, q])
                                for p, q in combinations(range(w), 2)
                            )
                        )
                        if (
                            not unit_like
                            and int(np.sum((np.abs(a) > 0.05) & (np.abs(a) < 0.95 * w))) >= 3
                        ):
                            chosen = (a, b, inliers, max_err)
                            mode = "rank1_affine_replicates"

                # Check impossible negative values in non-negative physical measurement block
                a_chk, b_chk, inl_chk, err_chk = chosen if chosen is not None else fit_loose
                physical_hdr = bool(_NONNEG_PHYSICAL.search(" ".join(hdrs) + " " + sheet_context))
                pos_frac = float(np.mean(B[inl_chk] > 0))
                neg_rows = []
                if (physical_hdr and pos_frac >= 0.85) or pos_frac >= 0.92:
                    m_med = float(np.median(m[inl_chk]))
                    for t in np.flatnonzero(inl_chk):
                        if m[t] >= m_med:
                            continue
                        for k in range(w):
                            if a_chk[k] > 0 and b_chk[k] < 0 and B[t, k] < 0:
                                pred_val = a_chk[k] * m[t] + b_chk[k]
                                if abs(B[t, k] - pred_val) <= 1e-4 * max(abs(B[t, k]), abs(b_chk[k]), 1.0):
                                    neg_rows.append([int(lo + t), int(cols[k]), float(m[t]), float(B[t, k])])
                if neg_rows and chosen is None:
                    if (
                        physical_hdr
                        and inl_chk.sum() >= 10
                        and inl_chk.mean() >= 0.80
                        and err_chk < 1e-4
                        and np.max(np.abs(a_chk - 1.0)) > 0.01
                        and np.ptp(a_chk) > 0.01
                    ):
                        chosen = (a_chk, b_chk, inl_chk, err_chk)
                        mode = "rank1_negative_physical"
                elif neg_rows and chosen is not None:
                    mode = "rank1_negative_physical"

                if chosen is None:
                    continue

                a, b, inliers, max_err = chosen
                # Check if row 0 of B is a per-sample scaling factor row (like #9391 row 3)
                scaling_row = None
                unscaled_slopes = None
                unscaled_intercepts = None
                if not inliers[0] and np.all(B[0] > 0) and np.ptp(B[0]) > 0 and len(B) >= 11:
                    U = B[1:] / B[0]
                    um = U.mean(axis=1)
                    ufit = _robust_affine_block(U, um, 1e-6)
                    if ufit is not None and ufit[2].mean() >= 0.90:
                        scaling_row = [float(x) for x in B[0]]
                        unscaled_slopes = [round(float(x), 6) for x in ufit[0]]
                        unscaled_intercepts = [round(float(x), 6) for x in ufit[1]]

                emit(
                    "rank1_synthetic_replicates",
                    None,
                    a=[sheet.name, "block", cols[0], lo, hi, " | ".join(hdrs)],
                    mode=mode,
                    width=w,
                    n=int(len(B)),
                    matched=int(inliers.sum()),
                    slopes=[round(float(x), 6) for x in a],
                    intercepts=[round(float(x), 6) for x in b],
                    max_rel_err=max_err,
                    impossible_negative_count=len(neg_rows),
                    impossible_negatives=neg_rows[:12],
                    scaling_row=scaling_row,
                    unscaled_slopes=unscaled_slopes,
                    unscaled_intercepts=unscaled_intercepts,
                )
                used.update(range(c0, c0 + w))
                hit_here = True
                break
            if hit_here:
                break

# ---------------------------------------------------------------------------
# Rule 11: low_rank_replicate_matrix  (X[i, j] = mean[i] + a[i] * b[j])
# ---------------------------------------------------------------------------

_LR_SUMMARY_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:mean|avg|average|sd|std|stdev|sem|sum|total|min|max|median|cv)(?=$|[^a-z0-9])"
    r"|^\s*(?:n|count|cv)\s*$",
    re.IGNORECASE,
)
_LR_MODEL_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:pca|svd|eigen\w*|projection\w*|model\w*|simulat\w*|theor\w*|synthetic|fit|fitted|"
    r"predict\w*|calibrat\w*|normali[sz]ed|standard[\s_-]?curve|lookup|grid|heat[\s_-]?map|matrix|"
    r"covariance|correlation|weights?|loadings?|pc\d+)(?=$|[^a-z0-9])",
    re.IGNORECASE,
)
# WM-589: confidence-interval / ratio / limit columns are derived, not replicates.
_LR_EXCLUDE_HDR = re.compile(
    _LR_MODEL_HDR.pattern
    + r"|confidence|(?:lower|upper)[\s_-]*(?:limit|bound|ci)|(?:^|[^a-z0-9])(?:lcl|ucl|ci[\s_.-]?(?:low\w*|high\w*|up\w*|[lr])|ci)(?=$|[^a-z0-9])"
    r"|95\s*%\s*ci|(?:^|[^a-z0-9])ratios?(?=$|[^a-z0-9])|\d+\s*:\s*\d+",
    re.IGNORECASE,
)
_LR_MIN_ROWS, _LR_MIN_COLS, _LR_MIN_CELLS = 6, 4, 24
_LR_ID_ROW_NORM = 1000.0  # a row this many times the median row norm is an ID / timestamp, not a measurement
_LR_META_WORDS = {"info", "information", "metadata", "meta", "readme", "summary", "notes", "note", "params", "parameters", "settings"}
_LR_META_FILLER = {"sense", "ro", "hidden", "instrument", "sheet", "run", "file"}


def _is_metadata_sheet(name):
    """Instrument / hidden metadata sheets (senseInfo, ro_HiddenInfo, readme ...), never 'Figure 1' / 'Fig3a'."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(name))
    words = [w for w in re.split(r"[^A-Za-z]+", spaced.lower()) if w]
    return bool(words) and any(w in _LR_META_WORDS for w in words) and all(
        w in _LR_META_WORDS or w in _LR_META_FILLER for w in words
    )
_LR_MAX_RATIO = 1e-5


def _strictly_monotonic(x):
    d = np.diff(x)
    return len(d) >= 5 and bool(np.all(d > 0) or np.all(d < 0))


def _sheet_context(sheet):
    return sheet.name + " " + " ".join(t for (r, _), t in sheet.text.items() if r <= 5)


def _column_candidates(sheet, extra_exclude=None, min_n=6):
    """Per-column header text for formula-free, non-summary, non-axis numeric columns (else None)."""
    V = sheet.values
    formula_cols = {c for (_, c) in sheet.formulas}
    out = {}
    for c in range(V.shape[1]):
        col = V[:, c]
        fin = np.isfinite(col)
        if fin.sum() < min_n or (c + 1) in formula_cols:
            continue
        first = int(np.argmax(fin)) + 1
        header = " | ".join(sheet.header_lines(first, c + 1))
        x = col[fin]
        if _LR_SUMMARY_HDR.search(header) or HEADER.search(header) or _strictly_monotonic(x) or date_serials(x):
            continue
        if extra_exclude is not None and extra_exclude.search(header):
            continue
        out[c] = header
    return out


def _consecutive_groups(indices):
    group = []
    for c in indices:
        if group and c != group[-1] + 1:
            yield group
            group = []
        group.append(c)
    if group:
        yield group


def _lowrank_block(sheet, cols, headers, emit):
    V = sheet.values
    block = V[:, cols]
    full = np.isfinite(block).all(axis=1)
    for l, r in runs(full):
        if r - l < _LR_MIN_ROWS:
            continue
        B = block[l:r]
        norms = np.linalg.norm(B, axis=1)
        id_rows = norms > _LR_ID_ROW_NORM * max(float(np.median(norms)), 1e-300)
        if id_rows.any():
            # An unstripped recording ID / timestamp row dominates the SVD. Trim it off the
            # block edge and judge the genuine measurements alone; interior ID rows reject.
            keep = np.flatnonzero(~id_rows)
            if len(keep) == 0 or not np.array_equal(keep, np.arange(keep[0], keep[-1] + 1)):
                continue
            l, r = l + int(keep[0]), l + int(keep[-1]) + 1
            B = block[l:r]
            if r - l < _LR_MIN_ROWS:
                continue
        n, w = B.shape
        if B.size < _LR_MIN_CELLS:
            continue
        scale = float(np.max(np.abs(B)))
        if scale <= 0 or np.unique(np.round(B, 12)).size < 10:
            continue
        if np.mean(np.abs(B - np.rint(B)) > 1e-9) < 0.70 or is_low_denom_grid(B.ravel()):
            continue
        if np.any(np.ptp(B, axis=0) <= 1e-12 * max(scale, 1.0)):
            continue
        col_rms = np.sqrt(np.mean(B * B, axis=0))
        col_std = np.std(B, axis=0)
        if col_rms.min() <= 0 or col_rms.max() / col_rms.min() > 20.0:
            continue
        if col_std.min() <= 0 or col_std.max() / col_std.min() > 20.0:
            continue
        if np.unique(np.round(B, 12), axis=1).shape[1] < w:
            continue
        rm = B.mean(axis=1)
        active = np.ptp(B, axis=1) > 1e-9 * max(scale, 1.0)
        if np.ptp(rm) <= 1e-12 or active.sum() < _LR_MIN_ROWS:
            continue
        R = B - rm[:, None]
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        s1, s2 = float(S[0]), float(S[1]) if len(S) > 1 else 0.0
        if not (s1 > 1e-9 and s1 > 1e-8 * np.linalg.norm(B) and s2 / s1 < _LR_MAX_RATIO):
            continue
        # Row-normalised residuals stay exactly rank 1 for a[i] * b[j] but expose independent
        # structure hidden beneath one dominant-scale row (mixed count / metric tables).
        row_norm = np.linalg.norm(R, axis=1)
        act = row_norm > 1e-9 * scale
        if act.sum() < _LR_MIN_ROWS:
            continue
        Sn = np.linalg.svd(R[act] / row_norm[act, None], compute_uv=False)
        if len(Sn) > 1 and Sn[1] / Sn[0] >= _LR_MAX_RATIO:
            continue
        a, b = U[:, 0], Vt[0] * s1
        bmax = float(np.max(np.abs(b)))
        if bmax <= 0:
            continue
        if int(np.sum(np.abs(b) >= 0.05 * bmax)) < 3:
            continue
        loadings = np.unique(np.round(b[np.abs(b) > 1e-6 * bmax] / bmax, 6))
        if loadings.size < 3:
            continue
        # benign rescaling: X[:, j] = k_j * X[:, j0]
        j0 = int(np.argmax(np.abs(B).mean(axis=0)))
        ok = np.abs(B[:, j0]) > 1e-9 * scale
        if ok.sum() >= max(_LR_MIN_ROWS, n // 2):
            ratio = B[ok] / B[ok, j0][:, None]
            med = np.median(ratio, axis=0)
            if np.all(np.max(np.abs(ratio - med), axis=0) <= 1e-4 * np.maximum(1.0, np.abs(med))):
                continue
        # benign constant offsets: X[:, j] = X[:, j0] + c_j
        if np.all(np.ptp(B - B[:, [j0]], axis=0) <= 1e-6 * max(scale, 1.0)):
            continue
        err = float(np.max(np.abs(R - s1 * np.outer(a, Vt[0]))))
        ratio_ = max(s2 / s1, 1e-16)
        strength = -math.log10(ratio_)
        score = round(min(0.995, 0.80 + 0.01 * strength + 0.03 * math.log10(max(n * w, 10))), 4)
        lo, hi = int(l) + 1, int(r)
        rows = [[int(lo + i)] + [float(v) for v in B[i, :4]] for i in range(min(3, n))]
        emit(
            "low_rank_replicate_matrix",
            None,
            a=[sheet.name, "block", cols[0] + 1, lo, hi, " | ".join(headers)],
            score=score,
            confidence=score,
            sheet=sheet.name,
            columns=[int(c) + 1 for c in cols],
            n_rows=int(n),
            n_cols=int(w),
            s1=s1,
            s2=s2,
            s2_over_s1=s2 / s1,
            max_rank1_abs_err=err,
            distinct_loadings=int(loadings.size),
            sample_rows=rows,
        )
        return True
    return False


def low_rank_replicate_matrix(sheet, emit):
    """Hardcoded replicate columns whose row-centred residual is exactly rank 1."""
    V = sheet.values
    if V.shape[0] < _LR_MIN_ROWS or V.shape[1] < _LR_MIN_COLS:
        return
    if _LR_MODEL_HDR.search(_sheet_context(sheet)) or _is_metadata_sheet(sheet.name):
        return
    cand = _column_candidates(sheet, _LR_EXCLUDE_HDR)
    for group in _consecutive_groups(sorted(cand)):
        L = len(group)
        if L < _LR_MIN_COLS:
            continue
        top = min(L, 40)
        used = set()
        for w in [top] + [x for x in (20, 16, 12, 10, 8, 6, 5, 4) if x < top]:
            for s0 in range(0, L - w + 1, 1 if w == L else max(1, w // 4)):
                cols = group[s0 : s0 + w]
                if used.intersection(cols):
                    continue
                if _lowrank_block(sheet, cols, [cand[c] for c in cols], emit):
                    used.update(cols)


# ---------------------------------------------------------------------------
# Rule 12: digit_alphabet_precision_anomaly
# ---------------------------------------------------------------------------

_DA_EXCLUDE_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:p|pval\w*|p_?value|fdr|padj|qval\w*|lat\w*|lon\w*|x|y|z|time|conc\w*|dose|mw|mz|m/z|rt|"
    r"ratio|pct|percent\w*)(?=$|[^a-z0-9])|%",
    re.IGNORECASE,
)
_DA_MIN_DIGITS, _DA_MIN_CELLS = 40, 20
_DA_WINDOW = 6  # restricted alphabet width; uniform null mass 0.6


def _tail_digits(v):
    """(non-leading fractional digits, decimal places) of a float, immune to IEEE-754 repr noise."""
    r = round(abs(float(v)), 10)
    s = format(Decimal(repr(r)), "f")
    if "." not in s:
        return "", 0
    ip, fp = s.split(".", 1)
    fp = fp.rstrip("0")
    if not fp:
        return "", 0
    if ip.strip("0"):
        return fp, len(fp)
    return fp.lstrip("0")[1:], len(fp)


def _uniform_step_ramp(x, share=0.8):
    """Monotonic/sweep ramps (DAC/ADC grids): most consecutive steps equal the median step."""
    x = np.asarray(x, float)
    if len(x) < 4:
        return False
    d = np.diff(x)
    med = float(np.median(d))
    if med == 0:
        return False
    return bool(np.mean(np.abs(d - med) <= 1e-3 * max(abs(med), 1e-6)) >= share)


def _near_small_rational(x, max_den=20, tol=1e-7):
    x = np.abs(np.asarray(x, float))
    hit = np.zeros(len(x), bool)
    for d in range(1, max_den + 1):
        hit |= np.abs(x * d - np.rint(x * d)) <= tol * d
    return float(hit.mean())


def _repeating_third_share(x, dp):
    """Share of cells whose fraction is k/3, k/6, k/24, ... to their printed precision (sum/3, counts/0.3 ...) or k/30."""
    x = np.abs(np.asarray(x, float))
    frac = x - np.floor(x)
    tol = np.where(dp >= 2, 0.5 * 10.0 ** -np.minimum(dp, 12).astype(float) + 1e-9, 1e-5)
    hit = np.zeros(len(x), bool)
    for d in (3, 6, 7, 9, 11, 12, 24):  # WM-598/630: k/7, k/9, k/11, k/12, k/24 repeating decimals
        hit |= np.abs(frac - np.rint(frac * d) / d) <= tol
    hit |= np.abs(frac - np.rint(frac * 30) / 30) <= 1e-5
    # WM-589/627/630: k/60, k/300, k/3000, k/300000 leave 3x/6x/24x terminating at <= 5 dp while x itself does not;
    # k/320, k/1600 leave 16x/32x terminating at <= 2 dp.
    long_tail = np.abs(np.round(x, 5) - x) > 1e-7
    for m in (3, 6, 24):
        hit |= long_tail & (np.abs(np.round(m * x, 5) - m * x) <= 1e-7)
    long_tail_2 = np.abs(np.round(x, 2) - x) > 1e-6
    for m in (16, 32):
        hit |= long_tail_2 & (np.abs(np.round(m * x, 2) - m * x) <= 1e-6)
    return float(hit.mean())


def _common_leading_prefix_len(tails, share=0.80):
    """Length of any constant leading fractional-digit prefix shared by >= share of non-empty tails (212583/216814)."""
    if len(tails) < 6:
        return 0
    k = 0
    while True:
        chars = [t[k] for t in tails if len(t) > k]
        if len(chars) < share * len(tails):
            break
        top = Counter(chars).most_common(1)[0][1]
        if top < share * len(tails):
            break
        k += 1
    return k


@dataclass(eq=False)
class _DigitColumn:
    index: int
    header: str
    values: np.ndarray
    counts: np.ndarray  # digit histogram
    cells: int  # cells contributing at least one digit
    dp: np.ndarray  # decimal places per non-integer cell


def _digit_column(index, header, x):
    raw_tails, dp = [], []
    for v in x:
        t, d = _tail_digits(v)
        dp.append(d)
        raw_tails.append(t)
    non_empty = [t for t in raw_tails if t]
    prefix_len = _common_leading_prefix_len(non_empty)
    counts = np.zeros(10, int)
    cells = 0
    for t in raw_tails:
        if prefix_len and len(t) > prefix_len:
            t = t[prefix_len:]
        elif prefix_len:
            t = ""
        if t:
            cells += 1
            for ch in t:
                counts[ord(ch) - 48] += 1
    return _DigitColumn(index, header, x, counts, cells, np.array(dp))


def _best_window(counts):
    n = int(counts.sum())
    best = max(range(10 - _DA_WINDOW + 1), key=lambda s: counts[s : s + _DA_WINDOW].sum())
    k = int(counts[best : best + _DA_WINDOW].sum())
    p = float(binom.sf(k - 1, n, _DA_WINDOW / 10)) * (10 - _DA_WINDOW + 1) if n else 1.0
    return best, k, min(p, 1.0)


def _uniform_like(counts):
    n = int(counts.sum())
    if n < _DA_MIN_DIGITS or int((counts > 0).sum()) < 8:
        return False
    exp = n / 10
    return float(chi2.sf(float(((counts - exp) ** 2 / exp).sum()), 9)) > 0.01


_DA_HI_DP = 5
_DA_LOW_DP_P = 1e-15


def _genuine_precision_anomaly(sdp, p_null):
    """WM-598: ordinary 2-4 dp measurements share small digit subsets by chance or by rational structure.

    Genuinely high-precision tails (>= 5 fractional digits in most cells) keep the base bound; shorter
    suspects must clear a far stricter binomial bound than benign leading-digit clustering reaches.
    The old 'precision_shift' mode (suspects mostly <= 2 dp) flagged exactly those ordinary cells and is gone.
    """
    if float(np.median(sdp)) >= _DA_HI_DP and float(np.mean(sdp >= _DA_HI_DP)) >= 0.6:
        return True
    return p_null < _DA_LOW_DP_P


def _digit_contrast(sus, ctl):
    """Mode 1 / mode 2 statistics for suspect vs control column sets, or None."""
    sc = sum(c.counts for c in sus)
    cc = sum(c.counts for c in ctl)
    s_cells, c_cells = sum(c.cells for c in sus), sum(c.cells for c in ctl)
    ns = int(sc.sum())
    if ns < 20 or s_cells < 20:
        return None
    start, k, p_null = _best_window(sc)
    if k / ns < 0.85 or p_null >= 1e-5:  # cheap digit-count prefilter before touching values
        return None
    sx = np.concatenate([c.values for c in sus])
    if np.unique(sx).size < 0.6 * len(sx) or _near_small_rational(sx) >= 0.5 or is_low_denom_grid(sx):
        return None
    sdp = np.concatenate([c.dp for c in sus])
    if _repeating_third_share(sx, sdp) >= 0.5:
        return None
    nc = int(cc.sum())
    if nc < 20:
        return None
    kc = int(cc[start : start + _DA_WINDOW].sum())
    if kc / nc > 0.75:
        return None
    p_fisher = float(fisher_exact([[k, ns - k], [kc, nc - kc]])[1])
    cdp = np.concatenate([c.dp for c in ctl])
    s_low, c_hi = float(np.mean(sdp <= 2)), float(np.mean(cdp >= 3))
    s_rows = [[int((sdp <= 2).sum()), int((sdp > 2).sum())], [int((cdp <= 2).sum()), int((cdp >= 3).sum())]]
    mode = None
    if (
        ns >= _DA_MIN_DIGITS
        and s_cells >= _DA_MIN_CELLS
        and k / ns >= 0.85
        and _uniform_like(cc)
        and p_null < 1e-8
        and p_fisher < 1e-7
        and float(np.mean(sdp >= 3)) >= 0.5  # coarse 2-dp values cluster biologically in their leading digit
        and _genuine_precision_anomaly(sdp, p_null)
    ):
        mode = "restricted_alphabet_vs_uniform_sibling"
    if mode is None:
        return None
    return dict(
        mode=mode,
        window=(start, start + _DA_WINDOW - 1),
        restricted_fraction=k / ns,
        binomial_p=p_null,
        fisher_p=p_fisher,
        suspect_counts=sc.tolist(),
        control_counts=cc.tolist(),
        precision=dict(
            suspect_share_le2dp=s_low,
            control_share_ge3dp=c_hi,
            suspect_median_dp=float(np.median(sdp)),
            control_median_dp=float(np.median(cdp)),
        ),
        n_cells=s_cells + c_cells,
    )


def _scan_digit_group(sheet, cols_list, lo, hi, emit):
    """Search contiguous suspect column segments inside one subtable block."""
    L = len(cols_list)
    if L < 2:
        return False
    # Fast prefilter: a contiguous segment cannot reach >= 0.85 window fraction unless
    # at least one column in the block reaches >= 0.80.
    col_win_frac = [
        _best_window(c.counts)[1] / int(c.counts.sum()) if int(c.counts.sum()) > 0 else 0.0
        for c in cols_list
    ]
    if max(col_win_frac) < 0.80:
        return False
    best = None
    for i in range(L):
        for j in range(i + 1, L + 1):
            if j - i == L:
                continue
            sus = cols_list[i:j]
            if sum(c.cells for c in sus) < _DA_MIN_CELLS:
                continue
            raw_ctl = cols_list[:i] + cols_list[j:]
            res = _digit_contrast(sus, raw_ctl)
            ctl = raw_ctl
            if res is None:
                # Only exclude other obviously-restricted columns (>= 0.88) when multiple
                # dose/condition blocks in the same table share the defect (e.g. #9786).
                clean_ctl = [
                    cols_list[k]
                    for k in list(range(i)) + list(range(j, L))
                    if col_win_frac[k] < 0.88
                ]
                if len(clean_ctl) < len(raw_ctl) and sum(int(c.counts.sum()) for c in clean_ctl) >= _DA_MIN_DIGITS:
                    res = _digit_contrast(sus, clean_ctl)
                    ctl = clean_ctl
            if res and (best is None or res["fisher_p"] < best[0]["fisher_p"]):
                best = res, sus, ctl
    if best is None:
        return False
    res, sus, ctl = best
    emit(
        "digit_alphabet_precision_anomaly",
        None,
        a=[sheet.name, "block", cols_list[0].index, lo, hi, " | ".join(c.header for c in sus)],
        score=0.97,
        sheet=sheet.name,
        mode=res["mode"],
        suspect_columns=[[c.index, c.header] for c in sus],
        control_columns=[[c.index, c.header] for c in ctl],
        suspect_digit_counts=res["suspect_counts"],
        control_digit_counts=res["control_counts"],
        restricted_alphabet=f"{res['window'][0]}-{res['window'][1]}",
        restricted_fraction=res["restricted_fraction"],
        binomial_p=res["binomial_p"],
        fisher_p=res["fisher_p"],
        precision_summary=res["precision"],
        n_cells=res["n_cells"],
    )
    return True


def digit_alphabet_precision_anomaly(sheet, emit):
    """Replicate columns whose trailing digits are confined to a window their uniform siblings escape."""
    V = sheet.values
    if V.shape[1] < 2:
        return
    cand = _column_candidates(sheet, _DA_EXCLUDE_HDR)
    if len(cand) < 2:
        return
    cand_idx = sorted(cand)
    # Segment vertically stacked subtables first (a narrow panel like Fig 2b above a wider panel
    # like Fig 2c would otherwise fail all(axis=1) across the union of columns).
    row_active = np.isfinite(V[:, cand_idx]).sum(axis=1) >= 2
    bands = [(l, r) for l, r in runs(row_active) if r - l >= 6]
    if bands:
        for l, r in bands:
            band_cols = [c for c in cand_idx if np.isfinite(V[l:r, c]).sum() >= max(6, int(0.8 * (r - l)))]
            for group in _consecutive_groups(band_cols):
                group = group[:48]
                if len(group) < 2:
                    continue
                bcols = []
                for c in group:
                    x = V[l:r, c]
                    x = x[np.isfinite(x)]
                    if len(x) < 6 or np.mean(np.abs(x - np.rint(x)) > 1e-9) < 0.70 or _uniform_step_ramp(x):
                        continue
                    bcols.append(_digit_column(c + 1, cand[c], x))
                if len(bcols) >= 2:
                    _scan_digit_group(sheet, bcols, int(l) + 1, int(r), emit)
        return
    # Fallback to full-column runs only when no aligned multi-column row band exists.
    for group in _consecutive_groups(cand_idx):
        group = group[:48]
        cols = []
        for c in group:
            x = V[:, c][np.isfinite(V[:, c])]
            if np.mean(np.abs(x - np.rint(x)) > 1e-9) < 0.70 or _uniform_step_ramp(x):
                continue
            cols.append(_digit_column(c + 1, cand[c], x))
        if len(cols) >= 2:
            lo = min(int(np.argmax(np.isfinite(V[:, c.index - 1]))) + 1 for c in cols)
            hi = max(int(len(V) - np.argmax(np.isfinite(V[::-1, c.index - 1]))) for c in cols)
            _scan_digit_group(sheet, cols, lo, hi, emit)



# ---------------------------------------------------------------------------
# Rule 11: within_column_shifted_tails
# ---------------------------------------------------------------------------

_WCS_MIN_DP, _WCS_MAX_ROWS, _WCS_P_BOUND = 4, 50, 5e-6


def _on_quantized_grid(x, tol=1e-6, share=0.8):
    """Values on k/N (N <= 40), dyadic k/2^m (m <= 12, e.g. summed float32 exports), or exact float32."""
    if float(np.mean(np.abs(x - x.astype(np.float32).astype(np.float64)) <= 1e-12 * np.maximum(1.0, np.abs(x)))) >= share:
        return True
    frac = np.abs(x) % 1.0
    if float(np.mean(np.abs(frac * 4096 - np.rint(frac * 4096)) <= 1e-5)) >= 0.5:
        return True
    on = np.zeros(len(x), bool)
    for n in (*range(1, 41), 64, 128, 256, 512, 1024):
        on |= np.abs(x - np.rint(x * n) / n) <= tol
    return bool(on.mean() >= share)


def _common_denominator_share(x, dp, max_q=1000, pair_q=100):
    """Largest share of values sitting on k/q (to their printed precision) for one q <= max_q,
    or for the best two denominators q <= pair_q (>= 6 values). Shifted copies a/q, (a+m*q)/q share
    one repeating tail by construction, so such grids carry no evidence of reuse (WM-589)."""
    x = np.abs(np.asarray(x, float))
    tol = 0.5 * 10.0 ** -np.minimum(np.asarray(dp), 12).astype(float) + 1e-9
    q = np.arange(2, max_q + 1, dtype=float)[:, None]
    hits = np.abs(x[None, :] * q - np.rint(x[None, :] * q)) <= tol[None, :] * q
    best = float(hits.sum(axis=1).max()) / len(x)
    if len(x) >= 6:
        small = hits[: pair_q - 1]
        union = (small[:, None, :] | small[None, :, :]).sum(axis=2)
        best = max(best, float(union.max()) / len(x))
    return best


def _shifted_pairs(x, dp):
    """Greedy disjoint pairs differing by an exact multiple of 0.1 with long shared trailing digits."""
    n = len(x)
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            d = x[i] - x[j]
            if abs(d) < 0.099 or abs(d * 10 - round(d * 10)) > 1e-8:
                continue
            m = int(min(dp[i], dp[j]))
            integer = abs(d - round(d)) < 1e-9
            k = min(m if integer else m - 1, 7)
            if k >= _WCS_MIN_DP:
                cand.append((k, i, j))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    used, pairs = set(), []
    for k, i, j in cand:
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append((i, j, k))
    return pairs


def _decimal_suffix(v, k):
    """Last k digits of the shortest decimal representation of |v| ('' when it has no fraction)."""
    r = repr(abs(float(v)))
    frac = r.split(".")[1] if "." in r and "e" not in r else ""
    return frac[-k:]


_WCS_DILUTION_CTX = re.compile(r"log\s*10|log_?10|cfu", re.IGNORECASE)


def _on_arithmetic_progression(v, share=0.6, tol=1e-6):
    """Sorted distinct values whose adjacent gaps are mostly one constant step (e.g. a 10.0 mAh/g grid)."""
    v = np.unique(np.round(np.asarray(v, float), 9))
    if len(v) < 4:
        return False
    d = np.diff(v)
    med = float(np.median(d))
    return bool(med > 0 and np.mean(np.abs(d - med) <= tol * max(1.0, med)) >= share)


_SQRT2_HALF = math.sqrt(2.0) / 2.0


def _is_sqrt2_half_lattice(x: np.ndarray, share: float = 0.80, tol: float = 1e-4) -> bool:
    """Detect ImageJ Gel Analyzer / polygon-perimeter m*sqrt(2)/2 (mod 1) lattices (#247205)."""
    vals = [float(v) for v in x if math.isfinite(float(v))]
    if len(vals) < 4:
        return False
    hits = 0
    non_zero_m = 0
    for v in vals:
        best_res = 1.0
        best_m = 0
        for m in range(-12, 13):
            shifted = v - m * _SQRT2_HALF
            res = abs(shifted - round(shifted))
            if res < best_res:
                best_res = res
                best_m = m
        if best_res <= tol:
            hits += 1
            if best_m != 0:
                non_zero_m += 1
    return (hits / len(vals)) >= share and non_zero_m >= 2


def within_column_shifted_tails(sheet, emit):
    """A 4-50 row column of high-precision decimals holding >= 2 disjoint pairs that differ by
    exact multiples of 0.1 and share >= 4 trailing digits, with >= 2 distinct tails (#9814 Fig 5f)."""
    V = sheet.values
    formula_cols = {c for (_, c) in sheet.formulas}
    for c in range(V.shape[1]):
        if (c + 1) in formula_cols:
            continue
        fin = np.isfinite(V[:, c])
        if fin.sum() < 4:
            continue
        first = int(np.argmax(fin)) + 1
        header = " | ".join(sheet.header_lines(first, c + 1))
        if _DA_EXCLUDE_HDR.search(header):
            continue
        for l, r in runs(fin):
            n = int(r - l)
            if not 4 <= n <= _WCS_MAX_ROWS:
                continue
            x = V[l:r, c].astype(float)
            dp = np.array([_tail_digits(v)[1] for v in x])
            if np.mean(dp >= _WCS_MIN_DP) < 0.8:
                continue
            if date_serials(x) or is_low_denom_grid(x) or _on_quantized_grid(x) or _is_sqrt2_half_lattice(x):
                continue
            # WM-587: a constant blank/background subtraction leaves one shared .xxx667-style suffix.
            nz = [v for v in x if v != 0]
            if nz:
                suffixes = Counter(_decimal_suffix(v, 3) for v in nz)
                if max(suffixes.values()) >= 0.6 * len(nz):
                    continue
            if _repeating_third_share(x, dp) >= 0.35:
                continue
            if _common_denominator_share(x, dp) >= 0.8:
                continue
            if _uniform_step_ramp(x, share=0.6):
                continue
            pairs = _shifted_pairs(x, dp)
            m = len(pairs)
            if m < 2:
                continue
            # WM-590: 10-fold serial dilution log10(CFU) differs by whole log units by construction.
            if _WCS_DILUTION_CTX.search(header + " " + _sheet_context(sheet)) and all(
                0 < abs(x[i] - x[j]) <= 3.0 + 1e-9 and abs(abs(x[i] - x[j]) - round(abs(x[i] - x[j]))) < 1e-9
                for i, j, _ in pairs
            ):
                continue
            # WM-590: stepped grids (GITT 10.0 mAh/g OCV steps), in any row order.
            flagged = [v for i, j, _ in pairs for v in (x[i], x[j])]
            if _on_arithmetic_progression(x) or _on_arithmetic_progression(flagged):
                continue
            # WM-767: integer-pixel atan2(dy, dx) angles in [0, 360] shifted by multiples of 45 deg (#254713).
            if float(np.min(x)) >= -360.0 and float(np.max(x)) <= 360.0:
                pdiffs = np.array([abs(float(x[i] - x[j])) for i, j, _ in pairs])
                if float(np.mean((pdiffs >= 44.9) & (np.abs(pdiffs - 45.0 * np.rint(pdiffs / 45.0)) <= 1e-6))) >= 0.8:
                    continue
            tails = {round(math.fmod(abs(float(x[i])) * 10, 1.0), 6) for i, j, _ in pairs}
            if len(tails) < 2:
                continue
            p_pair = 10.0 ** -min(k for _, _, k in pairs)
            p_bound = (n * (n - 1) / 2 * p_pair) ** m / math.factorial(m)
            if p_bound >= _WCS_P_BOUND:
                continue
            emit(
                "within_column_shifted_tails",
                None,
                a=[sheet.name, "column", c + 1, int(l) + 1, int(r), header],
                score=0.98,
                sheet=sheet.name,
                column=c + 1,
                header=header,
                row_start=int(l) + 1,
                row_end=int(r),
                n_rows=n,
                n_pairs=m,
                n_distinct_tails=len(tails),
                pairs=[[int(l + i) + 1, float(x[i]), int(l + j) + 1, float(x[j]), round(float(x[i] - x[j]), 8), k] for i, j, k in pairs],
                p_bound=p_bound,
            )


# ---------------------------------------------------------------------------
# Rule 12: keyboard_decimal_tail_run
# ---------------------------------------------------------------------------

_KB_MIN_RUN, _KB_LONG_RUN, _KB_MIN_CELLS = 6, 7, 3
_KB_MAX_Q = 200
_KB_TAIL_SLACK = 2  # typed runs end within this many digits of the end
_KB_P_WIN, _KB_P_WIN_LONG = 2e-5, 2e-6  # 20/10^6 and 20/10^7
_KB_MAX_P_VALUE = 1e-6


def _fraction_digits(v):
    """Fractional digit string of the shortest repr of |v| (no float-noise digits), else ''."""
    s = format(Decimal(repr(abs(float(v)))), "f")
    return s.split(".", 1)[1].rstrip("0") if "." in s else ""


def _keyboard_runs(digits, minimum=_KB_MIN_RUN):
    """Maximal contiguous +1 / -1 (mod 10) digit runs of length >= minimum."""
    out = []
    for step in (1, 9):
        start = 0
        for i in range(1, len(digits) + 1):
            if i == len(digits) or (int(digits[i]) - int(digits[i - 1])) % 10 != step:
                if i - start >= minimum:
                    out.append(digits[start:i])
                start = i
    return out


def _keyboard_run_spans(digits, minimum=_KB_MIN_RUN):
    """(end_index, run) for each maximal +1/-1 (mod 10) run; end_index is exclusive."""
    out = []
    for step in (1, 9):
        start = 0
        for i in range(1, len(digits) + 1):
            if i == len(digits) or (int(digits[i]) - int(digits[i - 1])) % 10 != step:
                if i - start >= minimum:
                    out.append((i, digits[start:i]))
                start = i
    return out


def _kb_cell_null(dp):
    """Upper bound on P(cell with dp random digits holds a qualifying tail/long run)."""
    return min(3, dp - 5) * _KB_P_WIN + max(0, dp - 6) * _KB_P_WIN_LONG


def _is_small_rational(v, digits, max_q=_KB_MAX_Q):
    """v (or 10v, 100v) is k/q for q <= 200 to its printed precision: 10/81 = .12345679, 80/81 = .98765432."""
    dp = len(digits)
    for m in (1, 10, 100):
        t = abs(float(v)) * m
        tol = 0.5 * 10.0 ** -dp * m + 1e-12
        for q in range(2, max_q + 1):
            if abs(t * q - round(t * q)) <= tol * q:
                return True
    return False


_KB_RATIONAL_DENOMS = (81, 999, 9999, 2261)
_KB_81_CYCLES = ("012345679" * 3, "987654320" * 3)
_KB_81_SKIP_WINDOWS = {
    cyc[i : i + 8]
    for cyc in _KB_81_CYCLES
    for i in range(9)
    if any(sk in cyc[i : i + 8] for sk in ("679", "320"))
}


def _is_81_family_rational(v, digits):
    """v is the rounding of n / (D * 2^p * 10^k) for D in 81 / 999 / 9999 (1/81 = .012345679...,
    80/81 = .98765432..., and electrochemistry / area grids such as 36^2 = 1296 = 81*16, 72^2 = 5184 = 81*64).

    The tolerance is the printed precision (with a relative float64 floor so 1e-4..1e-5 values
    such as 0.000745716820987654 and 231456/230223 x/(81*2^p*10^k) are caught), while a
    typed truncation such as .2345678 (19/81 = .2345679) is not absorbed.
    """
    if len(digits) < _KB_MIN_RUN:
        return False
    av = abs(float(v))
    tol = max(0.5 * 10.0 ** -len(digits), av * 1e-13)
    for d in _KB_RATIONAL_DENOMS:
        p_range = range(9) if d == 81 else (0,)
        for p in p_range:
            base = d * (1 << p)
            for k in range(14):
                grid = base * 10.0**k
                if grid * tol > 0.001:
                    break
                t = av * grid
                if abs(t - round(t)) <= grid * tol:
                    return True
    return False


def _has_81_cycle_skip(digits):
    """Digits contain an 8-digit window of the 1/81 cycle spanning its 7->9 (or 3->2... 320) skip."""
    return any(w in digits for w in _KB_81_SKIP_WINDOWS)


_KB_SUMMARY_ROW_RX = re.compile(r"^(?:mean|average|avg|total|sum|sd|std|sem)\b", re.IGNORECASE)


def _is_kb_summary_row(sheet, row_1based):
    """238364: summary row ('mean' of N=81 targets) producing 1/81 = .012345679... tails."""
    for c in range(1, 5):
        t = sheet.text.get((row_1based, c))
        if t and _KB_SUMMARY_ROW_RX.match(t.strip()):
            return True
    return False


def keyboard_decimal_tail_run(sheet, emit):
    """>= 3 distinct-valued cells (or 2 with 7-digit runs) whose decimals contain a typed-in
    123456 / 987654 digit run (#9824 .12345678, #9845 98765432)."""
    if _is_metadata_sheet(sheet.name):
        return
    V = sheet.values
    cells, seen = [], set()
    tested_nulls = {}  # distinct printed value -> per-cell null; a repeated constant counts once
    candidates = _column_candidates(sheet, extra_exclude=_DA_EXCLUDE_HDR, min_n=1)
    for c in candidates:
        fin = np.flatnonzero(np.isfinite(V[:, c]))
        x = V[fin, c].astype(float)
        if len(x) >= 4:
            d = np.diff(x)
            if np.ptp(d) <= 1e-9 * max(1.0, abs(float(np.median(d)))) or _uniform_step_ramp(x, share=0.9):
                continue
        for r, v in zip(fin, x):
            if abs(v) >= 1e9 or _is_kb_summary_row(sheet, int(r) + 1):
                continue
            digits = _fraction_digits(v)
            if len(digits) < _KB_MIN_RUN:
                continue
            tested_nulls[float(v)] = _kb_cell_null(len(digits))
            found = [
                run
                for end, run in _keyboard_run_spans(digits)
                if end >= len(digits) - _KB_TAIL_SLACK or len(run) >= _KB_LONG_RUN
            ]
            if (
                not found
                or _is_small_rational(v, digits)
                or _is_81_family_rational(v, digits)
                or _has_81_cycle_skip(digits)
            ):
                continue
            cells.append((int(r) + 1, c + 1, float(v), max(found, key=len)))
            seen.add(float(v))
    if len(seen) < _KB_MIN_CELLS:
        return
    # Exact sheet-size enrichment on distinct values: random 15-digit floats hold qualifying runs by chance,
    # and one repeated simulation constant must not count once per copy.
    n_long_cells = len(tested_nulls)
    p_mean = min(0.5, sum(tested_nulls.values()) / max(1, n_long_cells))
    p_value = float(binom.sf(len(seen) - 1, n_long_cells, max(p_mean, 1e-6)))
    if p_value >= _KB_MAX_P_VALUE:
        return
    first = min(cells, key=lambda t: (t[1], t[0]))
    emit(
        "keyboard_decimal_tail_run",
        None,
        a=[sheet.name, "cell", first[1], first[0], first[0], ""],
        score=0.99,
        sheet=sheet.name,
        n_cells=len(cells),
        n_distinct=len(seen),
        n_distinct_tested=n_long_cells,
        n_long_cells=n_long_cells,
        p_value=p_value,
        examples=[[r, c, v] for r, c, v, _ in cells[:12]],
        runs=sorted({t[3] for t in cells}, key=lambda r: (-len(r), r))[:12],
    )


# ---------------------------------------------------------------------------
# Rule 10: paired_curve_xshift_or_isotherm_grid
# ---------------------------------------------------------------------------

_CURVE_STACK_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:offset|shift(?:ed)?|stacked|waterfall)(?=$|[^a-z0-9])",
    re.IGNORECASE,
)


@dataclass(eq=False)
class _CurvePair:
    cx: Column
    cy: Column
    lo: int
    hi: int
    x: np.ndarray
    y: np.ndarray


def _extract_curve_pairs(columns):
    by_sheet = defaultdict(list)
    for col in columns:
        by_sheet[col.sheet].append(col)
    pairs = []
    for sheet, cols in by_sheet.items():
        by_idx = defaultdict(list)
        for col in cols:
            by_idx[col.index].append(col)
        for idx in sorted(by_idx):
            for cx in by_idx[idx]:
                for cy in by_idx.get(idx + 1, ()):
                    lo = max(cx.start, cy.start)
                    hi = min(cx.end, cy.end)
                    n = hi - lo + 1
                    if n < 20:
                        continue
                    sx = slice(lo - cx.start, hi - cx.start + 1)
                    sy = slice(lo - cy.start, hi - cy.start + 1)
                    if cx.formula_rows[sx].any() or cy.formula_rows[sy].any():
                        continue
                    x = cx.x[sx]
                    y = cy.x[sy]
                    if np.ptp(x) <= 0 or np.ptp(y) <= 0:
                        continue
                    if np.unique(x).size < 0.5 * n or np.unique(y).size < 0.5 * n:
                        continue
                    if date_serials(x) or date_serials(y) or is_axis(y) or is_low_denom_grid(y):
                        continue
                    if SD_LABEL.search(cy.label):
                        continue
                    # X must be monotonic or low-turnaround loop (CV / adsorption-desorption isotherm)
                    dx = np.diff(x)
                    nz = dx[dx != 0]
                    if len(nz) < 15:
                        continue
                    signs = np.sign(nz)
                    if int(np.sum(signs[1:] != signs[:-1])) > 4:
                        continue
                    pairs.append(_CurvePair(cx, cy, lo, hi, x, y))
                    if len(pairs) >= 200:
                        return pairs
    return pairs


def _robust_1d_affine(x, y, rel_tol=1e-4):
    """Robustly fit y ≈ a * x + b via quantile pairs + OLS refinement."""
    n = len(x)
    order = np.argsort(x)
    yscale = max(float(np.ptp(y)), float(np.max(np.abs(y))), 1e-9)
    denom = np.maximum(np.abs(y), yscale)
    best_inl = np.zeros(n, dtype=bool)
    for q1, q2 in ((0.10, 0.90), (0.15, 0.85), (0.20, 0.80), (0.25, 0.75), (0.05, 0.95)):
        i = int(order[int(q1 * (n - 1))])
        j = int(order[int(q2 * (n - 1))])
        dx = x[j] - x[i]
        if abs(dx) <= 1e-12:
            continue
        a = (y[j] - y[i]) / dx
        b = y[i] - a * x[i]
        inl = np.abs(y - (a * x + b)) / denom < rel_tol
        if inl.sum() > best_inl.sum():
            best_inl = inl
            if best_inl.sum() == n:
                break
    if best_inl.sum() < 10:
        return None
    xi, yi = x[best_inl], y[best_inl]
    if np.ptp(xi) <= 1e-12:
        return None
    A_mat = np.column_stack([xi, np.ones(len(xi))])
    coef, _, _, _ = np.linalg.lstsq(A_mat, yi, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    err = np.abs(y - (a * x + b)) / denom
    inl = err < rel_tol
    if inl.sum() < 10:
        return None
    return a, b, inl, float(np.max(err[inl]))


def _int_run_lengths(vals):
    if not len(vals):
        return []
    edges = np.flatnonzero(np.diff(vals) != 0) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(vals)]
    return (ends - starts).tolist()


def paired_curve_xshift_or_isotherm_grid(columns, emit):
    """Detect (a) X-shifted + Y-affine paired curves or (b) shared non-uniform isotherm X grids with integer Y shifts."""
    curves = _extract_curve_pairs(columns)
    if len(curves) < 2:
        return
    for p1, p2 in combinations(curves, 2):
        if (p1.cx.sheet is p2.cx.sheet and p1.cx.index == p2.cx.index) or (
            p1.cy.sheet is p2.cy.sheet and p1.cy.index == p2.cy.index
        ):
            continue
        n1, n2 = len(p1.x), len(p2.x)
        n = min(n1, n2)
        if n < 20 or n < 0.8 * max(n1, n2):
            continue
        x1, y1 = p1.x[:n], p1.y[:n]
        x2, y2 = p2.x[:n], p2.y[:n]

        # Mode (a): X2 = X1 + c (c != 0) AND Y2 = a * Y1 + b (|a - 1| > 0.01 or |b| > 0)
        dx = x2 - x1
        c = float(np.median(dx))
        x_amp = max(1.0, float(np.max(np.abs(x1))))
        if abs(c) > 1e-6 * x_amp:
            xscale = max(abs(c), float(np.ptp(x1)), 1e-9)
            x_ok = np.abs(dx - c) <= 1e-4 * xscale
            if x_ok.sum() >= 20 and x_ok.mean() >= 0.90:
                # Require genuine curvature (exclude straight lines Y1 = m*X1 + k)
                r_xy = abs(float(np.corrcoef(x1[x_ok], y1[x_ok])[0, 1]))
                if math.isfinite(r_xy) and r_xy * r_xy < 0.995:
                    fit = _robust_1d_affine(y1[x_ok], y2[x_ok], rel_tol=1e-4)
                    if fit is not None:
                        a, b, y_inl, max_y_err = fit
                        matched = int(y_inl.sum())
                        if matched >= 20 and matched >= 0.90 * n and max_y_err < 1e-4 and abs(a) > 1e-9:
                            y1_in = y1[x_ok][y_inl]
                            y2_in = y2[x_ok][y_inl]
                            y_span = max(float(np.ptp(y1_in)), 1e-9)
                            non_trivial = abs(a - 1.0) > 0.01 or abs(b) > 1e-4 * y_span
                            derived_scale_only = abs(b) <= 1e-6 * max(y_span, 1.0) and (
                                bool(DERIVED.search(p1.cy.label)) or bool(DERIVED.search(p2.cy.label))
                            )
                            if non_trivial and not derived_scale_only and not is_baseline_or_unit_shift(y1_in, y2_in):
                                max_x_err = float(np.max(np.abs(dx[x_ok][y_inl] - c)))
                                emit(
                                    "paired_curve_xshift_or_isotherm_grid",
                                    p1.cy,
                                    b=p2.cy.ref,
                                    b_asset=p2.cy.sheet.asset,
                                    mode="paired_curve_xshift_yaffine",
                                    x1_ref=p1.cx.ref,
                                    x2_ref=p2.cx.ref,
                                    n=n,
                                    matched=matched,
                                    x_shift=c,
                                    y_scale=a,
                                    y_offset=b,
                                    max_x_err=max_x_err,
                                    max_y_rel_err=max_y_err,
                                )
                                continue

        # Mode (b): Identical non-uniform high-precision X grid with constant or piecewise-constant integer Y offset
        if _CURVE_STACK_HDR.search(p1.cy.label) or _CURVE_STACK_HDR.search(p2.cy.label):
            continue
        x_same = np.abs(x2 - x1) <= 1e-7 * np.maximum(1.0, np.abs(x1))
        if x_same.sum() < 20 or x_same.mean() < 0.90:
            continue
        xm, y1m, y2m = x1[x_same], y1[x_same], y2[x_same]
        if is_axis(xm):
            continue
        step = np.abs(np.diff(xm))
        step = step[step > 0]
        if len(step) < 18:
            continue
        if float(np.std(step)) / float(np.mean(step)) <= 0.15:
            continue
        if np.unique(np.round(step, 6)).size < 0.5 * len(step):
            continue
        sig_ge5 = sum(1 for v in xm if significant(v) >= 5)
        if sig_ge5 < 15 or sig_ge5 < 0.70 * len(xm):
            continue
        if np.mean(decimals_array(y1m) >= 2) < 0.70 or np.mean(decimals_array(y2m) >= 2) < 0.70:
            continue
        dy = y2m - y1m
        if np.mean(np.abs(dy) > 1e-6) < 0.70 or is_baseline_or_unit_shift(y1m, y2m):
            continue
        r_dy = np.rint(dy)
        is_int = (np.abs(dy - r_dy) <= 1e-4) & (r_dy != 0)
        if is_int.sum() < 20 or is_int.mean() < 0.70:
            continue
        ints = r_dy[is_int].astype(np.int64)
        counts = Counter(ints.tolist())
        top_cnt = counts.most_common(1)[0][1]
        is_constant = top_cnt >= 0.70 * len(ints)
        run_ge3 = sum(L for L in _int_run_lengths(ints) if L >= 3)
        is_piecewise = len(counts) <= 10 and run_ge3 >= 0.75 * len(ints)
        if is_constant or is_piecewise:
            emit(
                "paired_curve_xshift_or_isotherm_grid",
                p1.cy,
                b=p2.cy.ref,
                b_asset=p2.cy.sheet.asset,
                mode="isotherm_shared_nonuniform_x_integer_y_offset",
                x1_ref=p1.cx.ref,
                x2_ref=p2.cx.ref,
                n=int(len(xm)),
                x_exact_matches=int(x_same.sum()),
                x_sig5_count=int(sig_ge5),
                int_offset_matches=int(is_int.sum()),
                offsets=[[int(k), int(v)] for k, v in counts.most_common(10)],
                max_x_err=float(np.max(np.abs(x2[x_same] - x1[x_same]))),
                max_y_int_err=float(np.max(np.abs(dy[is_int] - r_dy[is_int]))),
            )


# ---------------------------------------------------------------------------
# Paper driver
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Rule 14: symmetric_triplicate_progression
# ---------------------------------------------------------------------------

_ST_MIN_DP, _ST_MIN_BLOCKS, _ST_MIN_STEPS, _ST_P_BOUND = 4, 4, 3, 1e-6
_ST_P_NULL = 1e-4  # P(third value lands on 2b - a within 1e-7) for >= 4 dp values
_ST_EXCLUDE_HDR = re.compile(
    r"±|(?:^|[^a-z0-9])(?:mean|avg|average|median|sd|sem|se|std|stdev|ci|cl|lcl|ucl|upper|lower|"
    r"min|max|low|high|lo|hi|range|bound|interval|error|err|model|simulat|ode|tpm|fpkm|rpkm|cpm|wavelength|"
    r"absorbance|transmittance|potential|voltage|current|spectrum|spectra)(?=$|[^a-z0-9])|95\s*%|mean\s*[-+]",
    re.IGNORECASE,
)


_ST_EXCLUDE_SHEET = re.compile(r"model|simulat|spectra|spectrum|uv[- ]?vis|ftir|raman|xrd|cv\b", re.IGNORECASE)
_ST_ADC_MAX_MULT, _ST_ADC_SHARE = 6, 0.8
_ST_MIN_HIT_SHARE, _ST_SMOOTH_RATIO, _ST_AXIS_MIN_LEN = 0.03, 0.15, 40


def _small_lattice_triplet(a, step):
    """{0, u, 2u} and {u, 2u, 3u}: low-integer multiples of the step (16S rRNA counts / N), not measurements."""
    if abs(a) <= 1e-12:
        return True
    q = a / step
    return abs(q - round(q)) < 1e-4 and abs(round(q)) <= 3


def _is_smooth_curve(col):
    """Physics/FTIR/climate curves: second differences tiny against first differences. Replicate blocks jump."""
    y = col[np.isfinite(col)]
    if len(y) < 12:
        return False
    d1 = np.diff(y)
    d2 = np.diff(y, 2)
    nz = np.abs(d1[1:]) > 0
    if nz.sum() < 6:
        return False
    return float(np.median(np.abs(d2[nz])) / max(float(np.median(np.abs(d1[1:][nz]))), 1e-12)) < _ST_SMOOTH_RATIO


def _has_long_x_axis(V):
    """First numeric column is a long (>= 40 rows) >= 90 % monotonic axis (Bias, Wavenumber, Year, ...)."""
    for c in range(V.shape[1]):
        col = V[:, c]
        fin = col[np.isfinite(col)]
        if len(fin):
            return len(fin) >= _ST_AXIS_MIN_LEN and _monotone_share(fin) >= 0.9
    return False


def _is_adc_lattice(steps):
    """>= 80 % of step sizes are integer multiples 1..8 of the smallest step (ADC quantum), or steps collapse onto few discrete quanta."""
    a = np.abs(np.asarray(steps, dtype=float))
    if len(a) == 0:
        return False
    u = float(a.min())
    q = a / u
    ok = (np.abs(q - np.round(q)) < 0.05) & (np.round(q) >= 1) & (np.round(q) <= 8)
    if float(ok.mean()) >= _ST_ADC_SHARE:
        return True
    # Discrete quantization collapse: e.g. 51 blocks sharing only 3 step sizes (0.00061 V ADC)
    n_distinct = len({round(float(x), 6) for x in a})
    return len(a) >= 8 and n_distinct / len(a) < 0.40


def _symmetric_blocks(line, dp):
    """Best of three stride-3 alignments on a 1-D line: (tested, [(offset_index, step)])."""
    best = (0, [])
    n = len(line)
    for off in range(3):
        tested, sym = 0, []
        for i in range(off, n - 2, 3):
            tri, d = line[i : i + 3], dp[i : i + 3]
            if not np.all(np.isfinite(tri)) or int((d >= _ST_MIN_DP).sum()) < 2:
                continue
            a, b, c = np.sort(tri)
            tested += 1
            d1, d2 = b - a, c - b
            if abs(d1) > 1e-6 and abs(d1 - d2) <= 1e-7 * max(1.0, abs(b)) and not _small_lattice_triplet(a, d1):
                sym.append((i, float(d1)))
        if len(sym) > len(best[1]) or (len(sym) == len(best[1]) and tested > best[0]):
            best = tested, sym
    return best


def symmetric_triplicate_progression(sheet, emit):
    """Replicate triplicates that are exact arithmetic progressions [m-d, m, m+d] at >= 4 dp."""
    if _ST_EXCLUDE_SHEET.search(sheet.name or ""):
        return
    V = sheet.values
    cand = _column_candidates(sheet, _ST_EXCLUDE_HDR, min_n=9)
    if len(cand) < 1 or _has_long_x_axis(V):
        return
    for orient in ("rows", "columns"):
        tested, blocks = 0, []
        if orient == "rows":  # three consecutive rows of one column
            for c in sorted(cand):
                col = V[:, c]
                if _is_smooth_curve(col):
                    continue
                n, sym = _symmetric_blocks(col, decimals_array(np.nan_to_num(col)))
                if n == 0 or len(sym) / n < _ST_MIN_HIT_SHARE:
                    continue
                tested += n
                blocks += [(i + 1, c + 1, d, [i + 1, i + 3, c + 1, c + 1]) for i, d in sym]
        else:  # three adjacent columns of one row
            for group in _consecutive_groups(sorted(cand)):
                if len(group) < 3:
                    continue
                sub = V[:, group[0] : group[-1] + 1]
                g_tested, g_blocks = 0, []
                for r in range(sub.shape[0]):
                    line = sub[r]
                    n, sym = _symmetric_blocks(line, decimals_array(np.nan_to_num(line)))
                    tested += n
                    g_tested += n
                    g_blocks += [(r + 1, group[0] + i + 1, d, [r + 1, r + 1, group[0] + i + 1, group[0] + i + 3]) for i, d in sym]
                if g_tested and len(g_blocks) / g_tested >= 0.15:
                    blocks += g_blocks
                else:
                    tested -= g_tested
        steps = {round(abs(d), 6) for _, _, d, _ in blocks}
        if len(blocks) < _ST_MIN_BLOCKS or len(steps) < _ST_MIN_STEPS:
            continue
        if _is_adc_lattice([d for _, _, d, _ in blocks]):
            continue
        p = min(1.0, 3.0 * float(binom.sf(len(blocks) - 1, tested, _ST_P_NULL)))
        if p >= _ST_P_BOUND:
            continue
        blocks.sort()
        emit(
            "symmetric_triplicate_progression",
            None,
            a=[sheet.name, "triplicates", orient, blocks[0][3][0], blocks[-1][3][1], blocks[0][3][2]],
            score=0.97,
            sheet=sheet.name,
            orientation=orient,
            blocks=[b[3] for b in blocks[:12]],
            n_symmetric=len(blocks),
            n_tested=tested,
            distinct_steps=len(steps),
            p_value=p,
            examples=[
                [float(x) for x in np.sort(V[b[3][0] - 1 : b[3][1], b[3][2] - 1 : b[3][3]].ravel())] for b in blocks[:4]
            ],
        )


# ---------------------------------------------------------------------------
# Rule 15: partial_column_duplicate (CMV-B212 #10433 secondary lead)
# ---------------------------------------------------------------------------


def partial_column_duplicate(columns, emit):
    """Detect exact partial-column value duplication across distinct sheets/panels
    (e.g., 35/51 exact shared points between two distinct experimental spectra/curves)."""
    eligible = [
        c
        for c in columns
        if c.eligible
        and len(c.x) >= 25
        and not c.formula_rows.any()
        and int(np.sum(c.dec >= 4)) >= 20
        and np.unique(np.round(c.x, 9)).size >= 15
    ]
    if len(eligible) < 2:
        return
    # Inverted index on rounded 6-decimal high-precision values to avoid O(C^2) scans.
    index = defaultdict(list)
    for idx, c in enumerate(eligible):
        hp = c.dec >= 4
        vals = set(np.round(c.x[hp], 6).tolist())
        for v in vals:
            if v != 0.0:
                index[v].append(idx)
    pair_hits = Counter()
    for owners in index.values():
        if len(owners) > 12:
            continue
        for i in range(len(owners)):
            for j in range(i + 1, len(owners)):
                pair_hits[(owners[i], owners[j])] += 1
    checked = 0
    for (i, j), shared_vals in pair_hits.most_common(2000):
        if shared_vals < 20:
            break
        a, b = eligible[i], eligible[j]
        if a.sheet is b.sheet and a.index == b.index:
            continue
        # Skip identical headers across sheets (often replotted shared controls).
        if a.label and b.label and a.label.strip().lower() == b.label.strip().lower():
            continue
        checked += 1
        if checked > 500:
            break
        n = min(len(a.x), len(b.x))
        ax, bx = a.x[:n], b.x[:n]
        hp = (a.dec[:n] >= 4) & (b.dec[:n] >= 4) & (ax != 0) & (bx != 0)
        eq = hp & (np.abs(ax - bx) <= 1e-9 * np.maximum(1.0, np.abs(ax)))
        m = int(eq.sum())
        frac = m / max(1, int(hp.sum()))
        if m < 25 or not (0.40 <= frac < 0.98):
            continue
        uniq_eq = int(np.unique(np.round(ax[eq], 6)).size)
        if uniq_eq < 15:
            continue
        if is_axis(ax[eq]) or is_low_denom_grid(ax[eq]):
            continue
        rows = np.flatnonzero(eq)
        emit(
            "partial_column_duplicate",
            a,
            b=b.ref,
            b_asset=b.sheet.asset,
            n_aligned=n,
            n_hp=int(hp.sum()),
            matched=m,
            match_fraction=round(frac, 4),
            unique_matched=uniq_eq,
            rows_a=[int(a.start + rows[0]), int(a.start + rows[-1])],
            rows_b=[int(b.start + rows[0]), int(b.start + rows[-1])],
        )


# ---------------------------------------------------------------------------
# Rule 16: replicate_block_embedded_mean (#10427 eLife, #10430 Nat Commun, #10439 Nat Microbiol)
# ---------------------------------------------------------------------------

_REP_COL_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:rep(?:licate)?\s*[-_#]?\d+|r\d+|test\s*[-_#]?\d+|sample\s*[-_#]?\d+|"
    r"mouse\s*[-_#]?\d+|animal\s*[-_#]?\d+|parallel\s*[-_#]?\d+|trial\s*[-_#]?\d+|exp\s*[-_#]?\d+)(?=$|[^a-z0-9])",
    re.IGNORECASE,
)


def replicate_block_embedded_mean(sheet, emit):
    """Detect a contiguous replicate block (w=3..8) where one column equals the exact mean
    of the remaining w-1 columns across >=8 high-precision rows — either hardcoded OR via a
    hidden live =AVERAGE(...) formula inside an explicitly replicate-labeled column."""
    V = sheet.values
    H, W = V.shape
    if H < 8 or W < 3:
        return
    used = set()
    for c0 in range(W):
        if c0 in used:
            continue
        for w in (6, 5, 4, 3):
            if c0 + w > W or any(c in used for c in range(c0, c0 + w)):
                continue
            block = V[:, c0 : c0 + w]
            full = np.isfinite(block).all(axis=1)
            for l, r in runs(full):
                if r - l < 8:
                    continue
                cols = list(range(c0 + 1, c0 + w + 1))
                lo, hi = int(l) + 1, int(r)
                hdrs = [" | ".join(sheet.header_lines(lo, cc)) for cc in cols]
                if not _block_label_ok(sheet, cols, lo):
                    continue
                if any(SUMMARY_COLUMN.search(h) or SD_LABEL.search(h) for h in hdrs):
                    continue
                rep_labeled = all(bool(_REP_COL_HDR.search(h)) for h in hdrs)
                B = block[l:r]
                # Fast vectorized pre-screen before expensive decimals_array (keeps 60x2000 sheets <2s).
                others_all = (B.sum(axis=1, keepdims=True) - B) / (w - 1)
                if (np.abs(B - others_all) <= np.maximum(1e-3, 1e-4 * np.abs(others_all))).sum(axis=0).max() < 8:
                    continue
                if is_low_denom_grid(B.ravel()) or any(is_axis(B[:, j]) for j in range(w)):
                    continue
                dec = decimals_array(B)
                hp = (dec >= 3).all(axis=1)
                if hp.sum() < 8:
                    continue
                Bh = B[hp]
                found = None
                for j in range(w):
                    others = np.delete(Bh, j, axis=1)
                    mean_others = others.mean(axis=1)
                    spread = np.ptp(others, axis=1)
                    q = v8._precision(Bh[:, j])
                    if q > 0.01:
                        continue
                    tol = np.maximum(1e-6 * np.maximum(1.0, np.abs(mean_others)), 0.5 * 10.0 ** (-np.minimum(dec[hp, j], 9)) + 1e-12)
                    exact = (spread >= max(1e-6, 10.0 * q)) & (np.abs(Bh[:, j] - mean_others) <= tol)
                    if exact.sum() >= 8 and exact.mean() >= 0.85:
                        live_avg = [
                            sheet.formulas[rr, cols[j]]
                            for rr in range(lo, hi + 1)
                            if (rr, cols[j]) in sheet.formulas
                            and "AVERAGE" in normalize_formula(sheet.formulas[rr, cols[j]])
                        ]
                        any_formula = any((rr, cols[j]) in sheet.formulas for rr in range(lo, hi + 1))
                        # Hardcoded derived column (any unlabeled/replicate block) OR hidden live =AVERAGE inside replicate-labeled column.
                        if (not any_formula) or (rep_labeled and len(live_avg) >= 8):
                            found = (j, int(exact.sum()), int(hp.sum()), q, len(live_avg), live_avg[0] if live_avg else None)
                            break
                if found is not None:
                    j, matched, n_hp, q, n_live, f_ex = found
                    emit(
                        "replicate_block_embedded_mean",
                        None,
                        a=[sheet.name, "block", cols[0], lo, hi, " | ".join(hdrs)],
                        target_column=cols[j],
                        target_header=hdrs[j],
                        width=w,
                        n=n_hp,
                        matched=matched,
                        q=q,
                        rep_labeled=rep_labeled,
                        live_average_formulas=n_live,
                        formula_example=f_ex,
                    )
                    used.update(range(c0, c0 + w))
                    break
            if c0 in used:
                break


class Paper:
    def __init__(self):
        self.sheets = []
        self.columns = []
        self.hits = defaultdict(list)
        self.keys = set()
        self.drops = Counter()
        self.budget = [PAPER_CELLS]
        self.current = ""

    def add(self, path, asset):
        for sheet in load(path, asset, self.budget):
            if v8.Paper.disclosed(sheet.name):
                continue
            self.sheets.append(sheet)
            cols = columns_of(sheet)
            room = MAX_COLUMNS - len(self.columns)
            if len(cols) > room:
                self.drops["columns"] += len(cols) - room
                cols = cols[: max(room, 0)]
            self.columns.extend(cols)

    def emit(self, rule, segment, **evidence):
        ref = evidence.pop("a", None) or (segment.ref if segment is not None else None)
        score = evidence.pop("score", 0.98)
        asset = segment.sheet.asset if segment is not None else self.current
        key = rule, asset, json_key(ref), json_key(evidence.get("b"))
        if key in self.keys:
            return
        self.keys.add(key)
        if len(self.hits[rule]) >= EMIT_CAP:
            self.drops[rule] += 1
            return
        self.hits[rule].append(dict(rule=rule, module=MODULE, asset=asset, score=score, a=ref, **evidence))

    def run(self):
        emit = self.emit
        for sheet in self.sheets:
            self.current = sheet.asset
            if sheet.formulas:
                formula_breakpoint_splice(sheet, self.columns, emit)
                stdev_includes_mean(sheet, emit)
                opposing_group_offset_formula(sheet, emit)
            midpoint_blocks(sheet, emit)
            replicate_block_embedded_mean(sheet, emit)
            non_adjacent_column_mean(sheet, [c for c in self.columns if c.sheet is sheet], emit)
            rank1_synthetic_replicates(sheet, emit)
            low_rank_replicate_matrix(sheet, emit)
            digit_alphabet_precision_anomaly(sheet, emit)
            within_column_shifted_tails(sheet, emit)
            keyboard_decimal_tail_run(sheet, emit)
            symmetric_triplicate_progression(sheet, emit)
            prism_duplicate_fit_stats(sheet, self.columns, emit)
        self.current = ""
        cross_panel_sd_scaling(error_columns(self.columns), emit)
        partial_column_duplicate(self.columns, emit)
        eligible = [c for c in self.columns if c.eligible]
        background = Background()
        aligned, multiset = tail_candidates(eligible)
        for a, b in aligned:
            fractional_tail_null_scored(a, b, eligible, background, emit)
            lag_shift(a, b, emit)
        for a, b in multiset:
            block_reorder(a, b, emit)
        piecewise_scaled_curve(self.columns, emit)
        paired_curve_xshift_or_isotherm_grid(self.columns, emit)
        if self.drops:
            LOG.info("v10 cap drops %s", dict(self.drops))
        return [jsonable(h) for group in self.hits.values() for h in group]


def json_key(value):
    return repr(value)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def scan_paper(paths, *, disclosed=(), xml=(), only=False):
    """Run the v10 rules over every workbook of a paper; add v9 unless `only`."""
    paths = [Path(p) for p in paths]
    xml = tuple(map(Path, xml))
    paper = Paper()
    seen = set()
    for path in paths:
        if path.name in disclosed:
            continue  # disclosed simulations are out of scope for v10
        try:
            digest = hashlib.sha256(path.read_bytes()).digest()
        except OSError:
            continue
        if digest in seen:
            continue
        seen.add(digest)
        try:
            paper.add(path, path.name)
        except Exception as exc:  # malformed workbooks must not abort the paper
            LOG.warning("v10 skipped %s: %s", path.name, exc)
    hits = paper.run()
    if only:
        return hits
    return hits + v9.scan_paper(paths, disclosed=disclosed, xml=xml, only=False)


def scan(path):
    return scan_paper([path], only=True)

