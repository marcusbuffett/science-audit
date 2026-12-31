"""Shared non-scanner schema, parsing, and verification helpers for corpus sweep scripts."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import logging
import math
import multiprocessing as mp
import os
import re
import tempfile
import time
import uuid
import warnings
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import cached_property
from itertools import islice
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from lxml import etree as LET

LOG = logging.getLogger(__name__)


# ============================================================================
# 1. Process-Pool Timeout Helper (used by sweep_wave2_stats_closures.py)
# ============================================================================


def _parallel_child(pipe, fn, item):
    try:
        pipe.send((fn(item), None))
    except Exception as e:
        LOG.debug("Worker failed", exc_info=True)
        pipe.send((None, f"{type(e).__name__}: {e}"[:500]))


def parallel(fn, items, workers, timeout):
    ctx = mp.get_context("fork")
    active = {}
    try:
        while True:
            while len(active) < workers and (item := next(items, None)) is not None:
                read, write = ctx.Pipe(False)
                proc = ctx.Process(target=_parallel_child, args=(write, fn, item))
                proc.start()
                write.close()
                active[read] = (proc, item, time.monotonic())
            if not active:
                return
            ready = wait(active, timeout=0.2)
            for pipe, (proc, item, start) in list(active.items()):
                elapsed = time.monotonic() - start
                if pipe in ready:
                    try:
                        result, error = pipe.recv()
                    except EOFError:
                        proc.join()
                        result, error = None, f"exit {proc.exitcode}"
                elif elapsed >= timeout:
                    proc.kill()
                    result, error = None, "timeout"
                else:
                    continue
                proc.join()
                pipe.close()
                del active[pipe]
                yield item, result, error, elapsed
    finally:
        for proc, _, _ in active.values():
            proc.kill()
            proc.join()


# ============================================================================
# 2. Numeric Parquet Index Schema & Lightweight Workbook/Column Helpers
# ============================================================================

SCHEMA_VERSION = "numeric_index_v1"
EXTRACTOR_VERSION = "num_shazam_v1"

MAX_BOOK_BYTES = 25 * 1024 * 1024
MAX_XML_MEMBER_BYTES = 10 * 1024 * 1024
MAX_JATS_SCAN_BYTES = 256 * 1024

CURVE_VEC_DIM = 64
CURVE_RESAMPLE_N = 128
CURVE_MIN_LEN = 16
CURVE_HALFWIN_MIN_LEN = 100

MIN_COL_LEN = 10
MIN_UNIQUE_VALS = 8
ANGLE_BINS = 64
ANGLE_TUPLE_LEN = 6
ANCHOR_MIN_SEP = 4
WINNOW_WINDOW = 6

MAX_AFFINE_ANCHORS = 5
MAX_D2_ANCHORS = 4
MAX_EXACT_SHINGLES = 4
MAX_TAIL_SHINGLES = 4
MAX_DX_SHINGLES = 4

MINHASH_NUM_PERMS = 16
MINHASH_NUM_BANDS = 4
MINHASH_ROWS_PER_BAND = MINHASH_NUM_PERMS // MINHASH_NUM_BANDS

SHINGLE_AFFINE_ANGLE_G0 = 1
SHINGLE_AFFINE_ANGLE_G1 = 2
SHINGLE_D2_ANGLE_G0 = 3
SHINGLE_D2_ANGLE_G1 = 4
SHINGLE_EXACT_4SIG = 5
SHINGLE_MINHASH_BAND = 6
SHINGLE_TAIL_TUPLE = 7
SHINGLE_TAIL_MINHASH = 8
SHINGLE_DX_4GRAM = 9

BOOK_EXTENSIONS = frozenset({".xlsx", ".xlsm", ".xls", ".csv", ".tsv"})
OOXML_EXTENSIONS = frozenset({".xlsx", ".xlsm"})

MAX_SHEETS = 64
MAX_ROWS = 4000
MAX_COLS = 128
PAPER_CELLS = 400_000
BOOK_CELLS = 150_000
MAX_COLUMNS = 800
MIN_RUN = 6

DENOMINATORS = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 20, 24, 32, 64)
PERCENT_DENOMINATORS = (3, 6, 8, 12)
SUMMARY_COLUMN = re.compile(
    r"mean|avg|average|total|sum|summary|median|pool"
    r"|(?:^|[^a-z])(?:av|avrg|ave|overall|percentiles?|16th|84th)(?=$|[^a-z])",
    re.IGNORECASE,
)

_MH_A = np.array(
    [
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
        0xA0761D6478BD642F,
        0xE7037ED1A0B428DB,
        0x8EBC6AF09C88C6E3,
        0x589965CC75374CC3,
        0x1D8E4E27C47D124F,
        0xEB44ACCAB455D165,
        0xC6A4A7935BD1E995,
        0x2545F4914F6CDD1D,
        0xF1357AEA2E62A9C5,
        0x632BE59BD9B4E019,
        0xB492B66FBE98F273,
        0x4F1BBCDCBA748435,
    ],
    dtype=np.uint64,
)
_MH_B = np.array(
    [
        0x517CC1B727220A95,
        0x27D4EB2F165667C5,
        0x94D049BB133111E9,
        0xC2B2AE3D27D4EB4F,
        0x165667B19E3779F9,
        0x85EBCA77C2B2AE63,
        0x2F6E2B159E3779B1,
        0xA5A3564E27F8862D,
        0x6C62272E07BB0142,
        0x3C79AC492BA7B653,
        0x1C69B3F74AC4AE35,
        0xD1B54A32D192ED03,
        0x9FB21C651E98DF25,
        0x4BE98134A5976FD3,
        0x7F4A7C159E3779B9,
        0xE9846AF9B1A615D1,
    ],
    dtype=np.uint64,
)

_TITLE_PUNCT_RX = re.compile(r"[^a-z0-9]+")

AXIS_HEADER_RX = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"timestamp|date|"
    r"wavelength|wavenumber|cm-?1|m/z|mz|2\s*-?\s*theta|2θ|"
    r"pixel|pixels|px|frame|frames|slice|slices|bin|bins|bucket|"
    r"index|idx|row|rows|rank|ranks|order|serial|number|no\.?|id|ids|"
    r"sample\s*id|subject\s*id|patient\s*id|gene\s*id|probe\s*id|"
    r"x-?axis|x_?val\w*|"
    r"retention\s*time|scan|scans|cycle|cycles|epoch|epochs|step|steps|iteration"
    r")(?=$|[^a-z0-9])",
    re.IGNORECASE,
)

PUBLIC_BENCHMARK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TCGA", re.compile(r"(?:^|[^a-z0-9])tcga(?:[-_\s][a-z0-9]+)?(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("GSE", re.compile(r"(?:^|[^a-z0-9])gse\d{3,}(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("GTEx", re.compile(r"(?:^|[^a-z0-9])gtex(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("NHANES", re.compile(r"(?:^|[^a-z0-9])nhanes(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("SEER", re.compile(r"(?:^|[^a-z0-9])seer(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("MIMIC", re.compile(r"(?:^|[^a-z0-9])mimic(?:[-_\s]?(?:ii|iii|iv|2|3|4))?(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("ImageNet", re.compile(r"(?:^|[^a-z0-9])imagenet(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("MNIST", re.compile(r"(?:^|[^a-z0-9])(?:fashion[-_\s]?)?mnist(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("NIST", re.compile(r"(?:^|[^a-z0-9])nist(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("ERA5", re.compile(r"(?:^|[^a-z0-9])era5(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("CMIP", re.compile(r"(?:^|[^a-z0-9])cmip[356]?(?=$|[^a-z0-9])", re.IGNORECASE)),
)

_SENTINEL_UID_RX = re.compile(
    r"^\{?(?:00000000-[0-9a-f]{4}-[0-9a-f]{4}-(?:0000|ffff)-(?:0000|ffff)00000000"
    r"|00000000-0000-0000-0000-000000000000)\}?$",
    re.IGNORECASE,
)
_GUID_RX = re.compile(
    r"^\{?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}?$",
    re.IGNORECASE,
)

_FORMULA_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:E[+-]?\d+)?)"
    r"|(?P<rng>[A-Z]{1,3}\d{1,7}:[A-Z]{1,3}\d{1,7})"
    r"|(?P<ref>[A-Z]{1,3}\d{1,7})(?![A-Z0-9(!_])"
    r"|(?P<fn>[A-Z][A-Z0-9.]*)\s*\("
    r"|(?P<op>[-+*/^(),]))"
)
_CELL_RX = re.compile(r"([A-Z]{1,3})(\d{1,7})")


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    return _TITLE_PUNCT_RX.sub(" ", str(title).lower()).strip()


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = str(doi).strip().lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def serialize_authors_json(authors: Any) -> str:
    if authors is None:
        return "[]"
    if isinstance(authors, str):
        stripped = authors.strip()
        if not stripped:
            return "[]"
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            parts = [p.strip() for p in re.split(r"[;|]", stripped) if p.strip()]
            return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    if isinstance(authors, (list, tuple)):
        return json.dumps(list(authors), ensure_ascii=False, separators=(",", ":"))
    return json.dumps([str(authors)], ensure_ascii=False, separators=(",", ":"))


def is_low_denom_grid(values, tol=1e-4, share=0.8):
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


def is_linear_in_index(v, min_r2=0.999):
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
    both = mask[1:] & mask[:-1]
    if both.sum() < 5:
        return False
    d = np.mod(np.diff(tails), 1.0)
    d = (d[both] + 0.5) % 1.0 - 0.5
    return bool(abs(np.median(d)) > tol and np.ptp(d) <= tol)


def is_axis(values):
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


def decimals_array(x):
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


def _stdev(v, pop=False):
    if len(v) < 2:
        return None
    return float(np.std(v, ddof=0 if pop else 1))


_FORMULA_FUNCTIONS = {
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


class _UnsupportedFormula(Exception):
    pass


class _FormulaEvaluator:
    def __init__(self, sheet: Sheet):
        self.sheet = sheet
        self.memo: dict[tuple[int, int], float | None] = {}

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
            except (_UnsupportedFormula, ZeroDivisionError, OverflowError, ValueError, KeyError):
                self.memo[key] = None
        return self.memo[key]

    def parse(self, expr, depth):
        text = expr.upper().replace("$", "").replace(" ", "").lstrip("=")
        tokens, pos = [], 0
        while pos < len(text):
            m = _FORMULA_TOKEN.match(text, pos)
            if not m or m.end() == pos:
                raise _UnsupportedFormula
            tokens.append((m.lastgroup, m[m.lastgroup]))
            pos = m.end()
        self.tokens, self.i, self.depth = tokens, 0, depth
        out = self.expr()
        if self.i != len(tokens) or out is None or isinstance(out, list):
            raise _UnsupportedFormula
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
            raise _UnsupportedFormula
        return v

    def atom(self):
        from openpyxl.utils import column_index_from_string

        kind, text = self.take()
        if kind == "num":
            return float(text)
        if kind == "ref":
            col, row = _CELL_RX.fullmatch(text).groups()
            return self.scalar(self.cell(int(row), column_index_from_string(col), self.depth))
        if kind == "fn":
            name = text
            if name not in _FORMULA_FUNCTIONS:
                raise _UnsupportedFormula
            args = []
            if self.peek() != ("op", ")"):
                while True:
                    args.extend(self.argument())
                    if self.peek() == ("op", ","):
                        self.take()
                        continue
                    break
            if self.take() != ("op", ")"):
                raise _UnsupportedFormula
            return self.scalar(_FORMULA_FUNCTIONS[name](args))
        if (kind, text) == ("op", "("):
            out = self.expr()
            if self.take() != ("op", ")"):
                raise _UnsupportedFormula
            return out
        raise _UnsupportedFormula

    def argument(self):
        from openpyxl.utils import range_boundaries

        kind, text = self.peek()
        if kind == "rng":
            self.take()
            c0, r0, c1, r1 = range_boundaries(text)
            if (r1 - r0 + 1) * (c1 - c0 + 1) > 4096:
                raise _UnsupportedFormula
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

    @cached_property
    def dec(self):
        return decimals_array(self.x)

    @cached_property
    def formula_rows(self):
        f = self.sheet.formulas
        return np.array([(r, self.index) in f for r in range(self.start, self.end + 1)])


def _iter_workbook_sheets(path: Path):
    if path.suffix.lower() in (".csv", ".tsv"):
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            yield path.name, csv.reader(f, delimiter=delim), None
        return
    with zipfile.ZipFile(path) as z:
        xml_bytes = sum(
            i.file_size
            for i in z.infolist()
            if not i.filename.startswith(("xl/media/", "xl/embeddings/"))
        )
        if xml_bytes > 256 << 20:
            raise ValueError("oversize workbook")
        if sum(
            i.file_size
            for i in z.infolist()
            if i.filename in {"xl/sharedStrings.xml", "xl/styles.xml"}
        ) > 24 << 20:
            raise ValueError("oversize workbook metadata")
    from openpyxl import load_workbook

    books = [
        load_workbook(path, read_only=True, data_only=b, keep_links=False)
        for b in (False, True)
    ]
    try:
        for raw, values in zip(*books):
            yield raw.title, raw.values, values.values
    finally:
        for b in books:
            b.close()


def load(path, asset, budget):
    from openpyxl.worksheet.formula import ArrayFormula

    book_left = BOOK_CELLS
    for name, rows, cached in islice(_iter_workbook_sheets(Path(path)), MAX_SHEETS):
        if budget[0] <= 0 or book_left <= 0:
            return
        values = np.full((MAX_ROWS, MAX_COLS), np.nan)
        text, formulas = {}, {}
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
                        num = (
                            float(s)
                            if cached is None
                            or re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
                            else None
                        )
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
        sheet = Sheet(
            asset, name, values[: max(height, 1), : max(width, 1)].copy(), text, formulas
        )
        if formulas:
            ev = _FormulaEvaluator(sheet)
            filled = {}
            for r, c in formulas:
                if (
                    r <= sheet.values.shape[0]
                    and c <= sheet.values.shape[1]
                    and not np.isfinite(sheet.values[r - 1, c - 1])
                ):
                    v = ev.value(r, c)
                    if v is not None and math.isfinite(v):
                        filled[r, c] = v
            for (r, c), v in filled.items():
                sheet.values[r - 1, c - 1] = v
        yield sheet


def columns_of(sheet: Sheet) -> list[Column]:
    out = []
    for c in range(1, sheet.values.shape[1] + 1):
        col = sheet.values[:, c - 1]
        for l, r in runs(np.isfinite(col)):
            if r - l >= MIN_RUN:
                out.append(
                    Column(
                        sheet,
                        c,
                        int(l) + 1,
                        col[l:r].copy(),
                        sheet.header_lines(int(l) + 1, c),
                    )
                )
    return out


def quantize_l2_int8(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = arr / safe_norms
    max_abs = np.max(np.abs(unit), axis=1, keepdims=True)
    scale = np.where(max_abs > 1e-12, 127.0 / max_abs, 0.0)
    q = np.clip(np.rint(unit * scale), -127, 127).astype(np.int8)
    return q[0] if is_1d else q


def _blake2b_u64(payload: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def make_book_id(paper_id: str, asset: str) -> str:
    raw = f"{paper_id}|{asset}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def make_col_id(
    paper_id: str,
    asset: str,
    sheet: str,
    col_idx: int,
    start_row: int,
    end_row: int,
    window_tag: str = "full",
) -> str:
    raw = f"{paper_id}|{asset}|{sheet}|{col_idx}|{start_row}|{end_row}|{window_tag}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def detect_public_benchmark_tags(*texts: str | None) -> str:
    joined = " ".join(t for t in texts if t)
    if not joined:
        return ""
    found: list[str] = []
    for tag, rx in PUBLIC_BENCHMARK_PATTERNS:
        if rx.search(joined):
            found.append(tag)
    return ",".join(found)


def _canonical_4sig(v: float) -> str:
    if not math.isfinite(v) or abs(v) < 1e-300:
        return "0"
    s = f"{v:.4g}"
    fv = float(s)
    if fv == 0.0:
        return "0"
    return f"{fv:.4g}"


def _winnow_hashes(hashes: Sequence[int], window: int = WINNOW_WINDOW) -> list[tuple[int, int]]:
    n = len(hashes)
    if n == 0:
        return []
    w = max(1, min(int(window), n))
    selected: list[tuple[int, int]] = []
    last_pos = -1
    for i in range(0, n - w + 1):
        best_val = hashes[i]
        best_pos = i
        for j in range(i + 1, i + w):
            val = hashes[j]
            if val <= best_val:
                best_val = val
                best_pos = j
        if best_pos != last_pos:
            selected.append((int(best_val), int(best_pos)))
            last_pos = best_pos
    return selected


def _minhash_bands(tokens: Iterable[bytes], kind: int) -> list[tuple[int, int]]:
    uniq_vals = sorted({_blake2b_u64(t) for t in tokens})
    if len(uniq_vals) < 4:
        return []
    arr = np.asarray(uniq_vals, dtype=np.uint64)
    with np.errstate(over="ignore"):
        permed = _MH_A[:, None] * arr[None, :] + _MH_B[:, None]
    sig = permed.min(axis=1)
    out: list[tuple[int, int]] = []
    for b in range(MINHASH_NUM_BANDS):
        part = sig[b * MINHASH_ROWS_PER_BAND : (b + 1) * MINHASH_ROWS_PER_BAND]
        payload = bytes([kind, b]) + part.tobytes()
        out.append((_blake2b_u64(payload), b))
    return out


def column_roughness(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < 4:
        return 0.0
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return 0.0
    z = (arr - float(np.mean(arr))) / sd
    d2 = np.diff(z, 2)
    return float(np.std(d2))


def _is_log_linear_in_index(x: np.ndarray, min_r2: float = 0.995) -> bool:
    if len(x) < 4:
        return False
    if np.all(x > 0):
        lx = np.log(x)
    elif np.all(x < 0):
        lx = np.log(-x)
    else:
        return False
    return bool(is_linear_in_index(lx, min_r2=min_r2))


def is_standard_axis_column(x: np.ndarray, header: str = "") -> tuple[bool, str]:
    if header and AXIS_HEADER_RX.search(header):
        return True, "axis_header"
    if date_serials(x):
        return True, "excel_dates"
    if is_axis(x):
        return True, "v10_axis"
    if is_linear_in_index(x, min_r2=0.995):
        return True, "linear_in_index"
    if _is_log_linear_in_index(x, min_r2=0.995):
        return True, "log_linear_in_index"
    dx = np.diff(x)
    is_mono = bool(np.all(dx >= -1e-12) or np.all(dx <= 1e-12))
    rough = column_roughness(x)
    if is_mono and rough < 0.015:
        return True, "smooth_monotonic"
    if len(x) >= 10:
        d2 = np.diff(x, 2)
        sd = max(1e-12, float(np.std(x)))
        if float(np.mean(np.abs(d2) <= 1e-6 * sd)) >= 0.85:
            return True, "piecewise_linear_axis"
    return False, ""


def is_indexable_column(col: Column) -> tuple[bool, str, float]:
    x = np.asarray(col.x, dtype=np.float64)
    n = int(x.size)
    if n < MIN_COL_LEN:
        return False, "too_short", 0.0
    if not np.all(np.isfinite(x)):
        return False, "non_finite", 0.0
    if float(np.ptp(x)) <= 1e-12 or float(np.std(x)) <= 1e-12:
        return False, "constant", 0.0
    if int(np.unique(x).size) < MIN_UNIQUE_VALS:
        return False, "low_unique", 0.0
    _, mode_counts = np.unique(np.round(x, 9), return_counts=True)
    if float(np.max(mode_counts)) / float(n) > 0.50:
        return False, "mode_dominated", 0.0
    if col.label and SUMMARY_COLUMN.search(col.label):
        return False, "summary_header", 0.0
    if float(col.formula_rows.mean()) > 0.5:
        return False, "formula_column", 0.0
    rough = column_roughness(x)
    axis_bad, axis_reason = is_standard_axis_column(x, col.label)
    if axis_bad:
        return False, axis_reason, rough
    if is_low_denom_grid(x):
        return False, "low_denom_grid", rough
    return True, "", rough


def _select_curvature_anchors(
    curv: np.ndarray,
    max_start: int,
    *,
    min_sep: int = ANCHOR_MIN_SEP,
    max_anchors: int = MAX_AFFINE_ANCHORS,
) -> list[int]:
    if max_start < 0:
        return []
    n = int(curv.size)
    radius = max(1, int(min_sep) - 1)
    if n == 0:
        return [0]
    candidates: list[tuple[float, int]] = []
    for i in range(1, min(n, max_start + 1)):
        val = float(curv[i])
        if val <= 0.0:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        win = curv[lo:hi]
        win_max = float(np.max(win))
        if val >= win_max - 1e-15:
            first_max = lo + int(np.argmax(win >= win_max - 1e-15))
            if first_max == i:
                candidates.append((val, i))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    chosen: list[int] = [0]
    for _, idx in candidates:
        if len(chosen) >= max_anchors:
            break
        if all(abs(idx - prev) >= min_sep for prev in chosen):
            chosen.append(idx)
    chosen.sort()
    return chosen


def _angle_shingles_from_diffs(
    diffs: np.ndarray,
    curv: np.ndarray,
    *,
    kind_g0: int,
    kind_g1: int,
    tuple_len: int = ANGLE_TUPLE_LEN,
    bins: int = ANGLE_BINS,
    min_sep: int = ANCHOR_MIN_SEP,
    max_anchors: int = MAX_AFFINE_ANCHORS,
) -> list[tuple[int, int, int]]:
    if diffs.size < tuple_len + 1:
        return []
    theta = np.mod(np.arctan2(diffs[1:], diffs[:-1]), math.pi)
    n_angles = int(theta.size)
    max_start = n_angles - tuple_len
    if max_start < 0:
        return []
    scaled = (theta / math.pi) * float(bins)
    q0 = np.floor(scaled).astype(np.int64) % bins
    q1 = np.floor(scaled + 0.5).astype(np.int64) % bins
    anchors = _select_curvature_anchors(
        curv, max_start, min_sep=min_sep, max_anchors=max_anchors
    )
    out: list[tuple[int, int, int]] = []
    for a in anchors:
        if a + tuple_len > n_angles:
            continue
        s0 = q0[a : a + tuple_len]
        s1 = q1[a : a + tuple_len]
        if int(np.unique(s0).size) < 4 and int(np.unique(s1).size) < 4:
            continue
        h0 = _blake2b_u64(bytes([kind_g0]) + s0.astype(np.uint8).tobytes())
        h1 = _blake2b_u64(bytes([kind_g1]) + s1.astype(np.uint8).tobytes())
        out.append((h0, kind_g0, int(a)))
        out.append((h1, kind_g1, int(a)))
    return out


def _bottom_k_winnow(
    hashes: Sequence[int],
    positions: Sequence[int],
    *,
    window: int = WINNOW_WINDOW,
    max_keep: int = MAX_EXACT_SHINGLES,
) -> list[tuple[int, int]]:
    win = _winnow_hashes(hashes, window=window)
    if not win:
        return []
    by_hash: dict[int, int] = {}
    for h, idx_in_valid in win:
        pos = int(positions[idx_in_valid])
        if h not in by_hash or pos < by_hash[h]:
            by_hash[h] = pos
    ordered = sorted(by_hash.items(), key=lambda kv: kv[0])[:max_keep]
    return [(int(h), int(pos)) for h, pos in ordered]


def extract_track1_shingles(x: np.ndarray) -> list[tuple[int, int, int]]:
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < MIN_COL_LEN:
        return []
    out: list[tuple[int, int, int]] = []
    d1 = np.diff(arr)
    d2 = np.diff(d1)
    out.extend(
        _angle_shingles_from_diffs(
            d1,
            np.abs(d2),
            kind_g0=SHINGLE_AFFINE_ANGLE_G0,
            kind_g1=SHINGLE_AFFINE_ANGLE_G1,
            max_anchors=MAX_AFFINE_ANCHORS,
        )
    )
    if n >= 16:
        d3 = np.diff(d2)
        out.extend(
            _angle_shingles_from_diffs(
                d2,
                np.abs(d3),
                kind_g0=SHINGLE_D2_ANGLE_G0,
                kind_g1=SHINGLE_D2_ANGLE_G1,
                max_anchors=MAX_D2_ANCHORS,
            )
        )
    tokens = [_canonical_4sig(float(v)) for v in arr]
    if len(tokens) >= 6:
        valid_pos: list[int] = []
        gram_hashes: list[int] = []
        for i in range(len(tokens) - 5):
            gram = tokens[i : i + 6]
            if len(set(gram)) < 4:
                continue
            valid_pos.append(i)
            gram_hashes.append(_blake2b_u64((f"e4|{'|'.join(gram)}").encode("ascii")))
        for h, pos in _bottom_k_winnow(
            gram_hashes, valid_pos, window=WINNOW_WINDOW, max_keep=MAX_EXACT_SHINGLES
        ):
            out.append((h, SHINGLE_EXACT_4SIG, pos))
    mh_tokens = [f"v4|{t}".encode("ascii") for t in tokens]
    for h, band in _minhash_bands(mh_tokens, SHINGLE_MINHASH_BAND):
        out.append((h, SHINGLE_MINHASH_BAND, band))
    return out


def compute_curve_vector_i8(x: np.ndarray) -> np.ndarray | None:
    from scipy.fft import dct as scipy_dct
    from scipy.signal import savgol_filter

    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < CURVE_MIN_LEN or float(np.std(arr)) <= 1e-12:
        return None
    grid_src = np.linspace(0.0, 1.0, n)
    grid_dst = np.linspace(0.0, 1.0, CURVE_RESAMPLE_N)
    resampled = np.interp(grid_dst, grid_src, arr)
    sd = float(np.std(resampled))
    if sd <= 1e-12:
        return None
    z = (resampled - float(np.mean(resampled))) / sd
    z_sq = np.sort(z * z)
    top_k_out = max(2, CURVE_RESAMPLE_N // 32)
    if float(z_sq[-top_k_out:].sum()) / max(float(z_sq.sum()), 1e-12) > 0.85:
        return None
    full_dct = scipy_dct(z, type=2, norm="ortho")
    low_ac = full_dct[1:9]
    dom_idx = int(np.argmax(np.abs(low_ac)))
    if low_ac[dom_idx] < 0.0:
        z = -z
        full_dct = -full_dct
    b1 = full_dct[1:33].astype(np.float32)
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm > 1e-8:
        b1 = b1 / b1_norm
    dz = np.diff(z)
    dz_dct = scipy_dct(dz, type=2, norm="ortho")[1:17].astype(np.float32)
    b2_norm = float(np.linalg.norm(dz_dct))
    b2 = dz_dct / b2_norm if b2_norm > 1e-8 else dz_dct
    smooth = savgol_filter(z, window_length=15, polyorder=3)
    hp = z - smooth
    env = np.sqrt(np.mean(hp.reshape(16, CURVE_RESAMPLE_N // 16) ** 2, axis=1)).astype(np.float32)
    env = env - float(np.mean(env))
    b3_norm = float(np.linalg.norm(env))
    b3 = env / b3_norm if b3_norm > 1e-8 else env
    combined = np.concatenate([0.55 * b1, 0.30 * b2, 0.15 * b3]).astype(np.float32)
    if combined.shape != (CURVE_VEC_DIM,):
        raise RuntimeError(f"Expected {CURVE_VEC_DIM}-D curve vector, got {combined.shape}")
    return quantize_l2_int8(combined)


def is_tail_eligible(x: np.ndarray, dec: np.ndarray) -> tuple[bool, int]:
    n = int(x.size)
    if n < MIN_COL_LEN:
        return False, 0
    med_dec = int(np.median(dec))
    if med_dec < 3:
        return False, med_dec
    if is_low_denom_grid(x):
        return False, med_dec
    tails = np.mod(x, 1.0)
    mask = (dec >= 3) & (tails > 1e-6) & (tails < 1.0 - 1e-6)
    if float(mask.mean()) < 0.70:
        return False, med_dec
    if has_stepping_tail(tails, mask):
        return False, med_dec
    uniq_tails = int(np.unique(np.round(tails, 6)).size)
    if uniq_tails < int(math.ceil(0.80 * n)):
        return False, med_dec
    if (
        float(np.ptp(tails)) < 0.25
        or float(np.std(tails)) < 0.08
        or float(np.mean(tails < 0.01)) >= 0.30
    ):
        return False, med_dec
    return True, med_dec


def extract_track3_shingles(
    x: np.ndarray, dec: np.ndarray
) -> tuple[list[tuple[int, int, int]], bool, int]:
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    out: list[tuple[int, int, int]] = []
    tail_ok, med_dec = is_tail_eligible(arr, dec)
    if tail_ok:
        tails = np.mod(arr, 1.0)
        t_q = np.rint(tails * 10000.0).astype(np.int64) % 10000
        if n >= 4:
            valid_pos: list[int] = []
            tuple_hashes: list[int] = []
            for i in range(n - 3):
                g = (int(t_q[i]), int(t_q[i + 1]), int(t_q[i + 2]), int(t_q[i + 3]))
                if 0 in g or len(set(g)) < 3:
                    continue
                valid_pos.append(i)
                tuple_hashes.append(
                    _blake2b_u64(f"t4|{g[0]}|{g[1]}|{g[2]}|{g[3]}".encode("ascii"))
                )
            for h, pos in _bottom_k_winnow(
                tuple_hashes, valid_pos, window=WINNOW_WINDOW, max_keep=MAX_TAIL_SHINGLES
            ):
                out.append((h, SHINGLE_TAIL_TUPLE, pos))
        mh_tokens = [f"tm|{int(v)}".encode("ascii") for v in t_q]
        for h, band in _minhash_bands(mh_tokens, SHINGLE_TAIL_MINHASH):
            out.append((h, SHINGLE_TAIL_MINHASH, band))
    if n >= 5:
        dx = np.diff(arr)
        sd_x = max(1.0, float(np.std(arr)))
        if (
            float(np.std(dx)) > 1e-9 * sd_x
            and int(np.unique(np.round(dx, 6)).size) >= max(5, int(0.5 * dx.size))
            and not is_low_denom_grid(dx)
        ):
            dx_tokens = [_canonical_4sig(float(v)) for v in dx]
            valid_dx_pos: list[int] = []
            dx_hashes: list[int] = []
            for i in range(len(dx_tokens) - 3):
                gram = dx_tokens[i : i + 4]
                if "0" in gram or len(set(gram)) < 3:
                    continue
                valid_dx_pos.append(i)
                dx_hashes.append(_blake2b_u64(f"dx4|{'|'.join(gram)}".encode("ascii")))
            for h, pos in _bottom_k_winnow(
                dx_hashes, valid_dx_pos, window=WINNOW_WINDOW, max_keep=MAX_DX_SHINGLES
            ):
                out.append((h, SHINGLE_DX_4GRAM, pos))
    return out, tail_ok, med_dec


def _safe_xml_parser() -> LET.XMLParser:
    return LET.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=False)


def _normalize_uid(raw: str | None) -> str:
    if not raw:
        return ""
    s = raw.strip().upper()
    if not _GUID_RX.match(s) or _SENTINEL_UID_RX.match(s):
        return ""
    inner = s.strip("{}")
    if inner.startswith("00000000-"):
        return ""
    return "{" + inner + "}"


def _normalize_xml_bytes_sha256(raw: bytes, *, strip_uid_attrs: bool = False) -> str:
    if not raw:
        return ""
    try:
        root = LET.fromstring(raw, parser=_safe_xml_parser())
        if root is None:
            return hashlib.sha256(raw).hexdigest()
        for el in root.iter():
            if el.text is not None:
                el.text = el.text.strip() or None
            if el.tail is not None:
                el.tail = el.tail.strip() or None
            if strip_uid_attrs and el.attrib:
                for k in list(el.attrib):
                    if k.endswith("}uid") or k == "uid":
                        del el.attrib[k]
        canon = LET.tostring(root, encoding="utf-8", xml_declaration=False)
        return hashlib.sha256(canon).hexdigest()
    except Exception:
        collapsed = re.sub(rb"\s+", b" ", raw).strip()
        return hashlib.sha256(collapsed).hexdigest()


def _parse_iso_ts_sec(text: str | None) -> int:
    if not text:
        return 0
    s = text.strip()
    if not s:
        return 0
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = int(dt.timestamp())
        if ts < 631152000 or ts > 2524608000:
            return 0
        return ts
    except ValueError:
        return 0


def _norm_person(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())[:120]


def _file_sha256_bounded(path: Path, max_bytes: int = MAX_BOOK_BYTES) -> tuple[str, int]:
    size = path.stat().st_size
    if size > max_bytes:
        return "", int(size)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest(), int(size)


def extract_ooxml_genealogy(path: Path, *, max_bytes: int = MAX_BOOK_BYTES) -> dict[str, Any]:
    out: dict[str, Any] = {
        "file_size": 0,
        "file_sha256": "",
        "workbook_uid": "",
        "calc_chain_sha256": "",
        "styles_sha256": "",
        "theme_sha256": "",
        "created_ts_sec": 0,
        "dc_creator_norm": "",
        "last_modified_by_norm": "",
        "sheet_names_sig": "",
        "n_sheets": 0,
    }
    try:
        sha, size = _file_sha256_bounded(path, max_bytes=max_bytes)
    except OSError:
        return out
    out["file_size"] = size
    out["file_sha256"] = sha
    if size <= 0 or size > max_bytes:
        return out
    if path.suffix.lower() not in OOXML_EXTENSIONS:
        if path.suffix.lower() in (".csv", ".tsv"):
            out["sheet_names_sig"] = re.sub(r"\s+", " ", path.stem.strip().lower())[:512]
            out["n_sheets"] = 1
        return out
    try:
        with zipfile.ZipFile(path) as zf:
            infos = {info.filename: info for info in zf.infolist()}

            def _read_member(name: str, limit: int = MAX_XML_MEMBER_BYTES) -> bytes | None:
                info = infos.get(name)
                if info is None or info.file_size <= 0 or info.file_size > limit:
                    return None
                return zf.read(info)

            wb_bytes = _read_member("xl/workbook.xml")
            if wb_bytes:
                try:
                    wb_root = LET.fromstring(wb_bytes, parser=_safe_xml_parser())
                    if wb_root is not None:
                        uid = ""
                        for k, v in wb_root.attrib.items():
                            if k.endswith("}uid") or k == "uid":
                                cand = _normalize_uid(v)
                                if cand:
                                    uid = cand
                                    break
                        if not uid:
                            for el in wb_root.iter():
                                local = LET.QName(el).localname if isinstance(el.tag, str) else ""
                                if local == "workbookView":
                                    for k, v in el.attrib.items():
                                        if k.endswith("}uid") or k == "uid":
                                            cand = _normalize_uid(v)
                                            if cand:
                                                uid = cand
                                                break
                                    if uid:
                                        break
                        out["workbook_uid"] = uid
                        sheet_names: list[str] = []
                        for el in wb_root.iter():
                            local = LET.QName(el).localname if isinstance(el.tag, str) else ""
                            if local == "sheet":
                                name = el.attrib.get("name")
                                if name is not None:
                                    sheet_names.append(re.sub(r"\s+", " ", name.strip().lower()))
                        out["n_sheets"] = len(sheet_names)
                        out["sheet_names_sig"] = "|".join(sheet_names)[:512]
                except Exception:
                    pass
            cc_bytes = _read_member("xl/calcChain.xml")
            if cc_bytes:
                out["calc_chain_sha256"] = _normalize_xml_bytes_sha256(cc_bytes)
            st_bytes = _read_member("xl/styles.xml")
            if st_bytes:
                out["styles_sha256"] = _normalize_xml_bytes_sha256(st_bytes, strip_uid_attrs=True)
            th_bytes = _read_member("xl/theme/theme1.xml", limit=5 * 1024 * 1024)
            if th_bytes:
                out["theme_sha256"] = _normalize_xml_bytes_sha256(th_bytes)
            core_bytes = _read_member("docProps/core.xml", limit=1024 * 1024)
            if core_bytes:
                try:
                    core_root = LET.fromstring(core_bytes, parser=_safe_xml_parser())
                    if core_root is not None:
                        for el in core_root.iter():
                            local = LET.QName(el).localname if isinstance(el.tag, str) else ""
                            if local == "created" and el.text:
                                out["created_ts_sec"] = _parse_iso_ts_sec(el.text)
                            elif local == "creator" and el.text:
                                out["dc_creator_norm"] = _norm_person(el.text)
                            elif local == "lastModifiedBy" and el.text:
                                out["last_modified_by_norm"] = _norm_person(el.text)
                except Exception:
                    pass
    except (zipfile.BadZipFile, OSError, KeyError):
        pass
    return out


@dataclass
class WorkbookMetaRecord:
    book_id: str
    paper_id: str
    doi: str
    year: int
    journal: str
    title_norm: str
    authors_json: str
    article_type: str
    asset: str
    source_path: str
    file_size: int
    file_sha256: str
    workbook_uid: str
    calc_chain_sha256: str
    styles_sha256: str
    theme_sha256: str
    created_ts_sec: int
    dc_creator_norm: str
    last_modified_by_norm: str
    sheet_names_sig: str
    n_sheets: int
    n_cols_indexed: int
    public_benchmark_tag: str
    extractor_version: str = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "paper_id": self.paper_id,
            "doi": self.doi,
            "year": int(self.year),
            "journal": self.journal,
            "title_norm": self.title_norm,
            "authors_json": self.authors_json,
            "article_type": self.article_type,
            "asset": self.asset,
            "source_path": self.source_path,
            "file_size": int(self.file_size),
            "file_sha256": self.file_sha256,
            "workbook_uid": self.workbook_uid,
            "calc_chain_sha256": self.calc_chain_sha256,
            "styles_sha256": self.styles_sha256,
            "theme_sha256": self.theme_sha256,
            "created_ts_sec": int(self.created_ts_sec),
            "dc_creator_norm": self.dc_creator_norm,
            "last_modified_by_norm": self.last_modified_by_norm,
            "sheet_names_sig": self.sheet_names_sig,
            "n_sheets": int(self.n_sheets),
            "n_cols_indexed": int(self.n_cols_indexed),
            "public_benchmark_tag": self.public_benchmark_tag,
            "extractor_version": self.extractor_version,
        }


@dataclass
class ColumnRecord:
    col_id: str
    book_id: str
    paper_id: str
    doi: str
    year: int
    journal: str
    title_norm: str
    authors_json: str
    article_type: str
    asset: str
    source_path: str
    sheet: str
    col_idx: int
    start_row: int
    end_row: int
    window_tag: str
    header: str
    length: int
    n_unique: int
    med_dec: int
    val_min: float
    val_max: float
    val_mean: float
    val_std: float
    roughness: float
    tail_eligible: bool
    public_benchmark_tag: str
    curve_vec_i8: np.ndarray | None
    extractor_version: str = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "col_id": self.col_id,
            "book_id": self.book_id,
            "paper_id": self.paper_id,
            "doi": self.doi,
            "year": int(self.year),
            "journal": self.journal,
            "title_norm": self.title_norm,
            "authors_json": self.authors_json,
            "article_type": self.article_type,
            "asset": self.asset,
            "source_path": self.source_path,
            "sheet": self.sheet,
            "col_idx": int(self.col_idx),
            "start_row": int(self.start_row),
            "end_row": int(self.end_row),
            "window_tag": self.window_tag,
            "header": self.header,
            "length": int(self.length),
            "n_unique": int(self.n_unique),
            "med_dec": int(self.med_dec),
            "val_min": float(self.val_min),
            "val_max": float(self.val_max),
            "val_mean": float(self.val_mean),
            "val_std": float(self.val_std),
            "roughness": float(self.roughness),
            "tail_eligible": bool(self.tail_eligible),
            "public_benchmark_tag": self.public_benchmark_tag,
            "curve_vec_i8": (
                self.curve_vec_i8.astype(np.int8).tolist()
                if self.curve_vec_i8 is not None
                else None
            ),
            "extractor_version": self.extractor_version,
        }


@dataclass
class ShingleRecord:
    shingle_hash: int
    kind: int
    col_id: str
    paper_id: str
    offset: int
    extractor_version: str = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "shingle_hash": int(self.shingle_hash),
            "kind": int(self.kind),
            "col_id": self.col_id,
            "paper_id": self.paper_id,
            "offset": int(self.offset),
            "extractor_version": self.extractor_version,
        }


@dataclass
class RawValuesRecord:
    col_id: str
    paper_id: str
    vals: np.ndarray


@dataclass
class ExtractedPaperNumericRecords:
    meta: list[WorkbookMetaRecord] = field(default_factory=list)
    cols: list[ColumnRecord] = field(default_factory=list)
    shingles: list[ShingleRecord] = field(default_factory=list)
    raw_vals: list[RawValuesRecord] = field(default_factory=list)
    rejected_columns: dict[str, int] = field(default_factory=dict)


def _scan_xml_benchmark_text(xml_paths: Sequence[str | Path] | None) -> str:
    if not xml_paths:
        return ""
    chunks: list[str] = []
    for xp in xml_paths:
        p = Path(xp)
        try:
            if p.is_file():
                with p.open("rb") as fh:
                    raw = fh.read(MAX_JATS_SCAN_BYTES)
                chunks.append(raw.decode("utf-8", errors="ignore"))
        except OSError:
            continue
    return " ".join(chunks)


def _normalize_books_arg(
    books: Sequence[str | Path] | Mapping[str, str | Path],
) -> list[tuple[str, Path]]:
    if isinstance(books, Mapping):
        return [(str(asset), Path(p)) for asset, p in sorted(books.items())]
    return [(Path(b).name, Path(b)) for b in books]


def extract_paper_numeric_records(
    paper_meta: dict[str, Any],
    books: Sequence[str | Path] | Mapping[str, str | Path],
    *,
    loaded_sheets: Sequence[Sheet] | None = None,
    xml_paths: Sequence[str | Path] | None = None,
    max_book_bytes: int = MAX_BOOK_BYTES,
) -> ExtractedPaperNumericRecords:
    paper_id = str(paper_meta.get("paper_id") or paper_meta.get("pmcid") or "")
    if not paper_id:
        raise ValueError("paper_meta must contain 'paper_id' or 'pmcid'")
    doi = normalize_doi(paper_meta.get("doi"))
    try:
        year = int(paper_meta.get("year") or 0)
    except (TypeError, ValueError):
        year = 0
    journal = str(paper_meta.get("journal") or "")
    title_raw = str(paper_meta.get("title") or paper_meta.get("title_norm") or "")
    title_norm = normalize_title(title_raw)
    authors_json = serialize_authors_json(
        paper_meta.get("authors_json")
        if "authors_json" in paper_meta
        else paper_meta.get("authors")
    )
    article_type = str(paper_meta.get("article_type") or "research-article").strip().lower()
    xml_text = _scan_xml_benchmark_text(xml_paths)
    paper_bench_tag = detect_public_benchmark_tags(title_raw, journal, xml_text)
    book_items = _normalize_books_arg(books)
    path_by_asset: dict[str, Path] = {asset: path for asset, path in book_items}

    sheets_by_asset: dict[str, list[Sheet]] = {}
    if loaded_sheets is not None:
        for sh in loaded_sheets:
            sheets_by_asset.setdefault(str(sh.asset), []).append(sh)

    result = ExtractedPaperNumericRecords()
    budget = [PAPER_CELLS]
    seen_file_sha: set[str] = set()

    ordered_assets: list[tuple[str, Path | None]] = [(a, p) for a, p in book_items]
    known_assets = {a for a, _ in ordered_assets}
    for asset_name in sorted(sheets_by_asset):
        if asset_name not in known_assets:
            ordered_assets.append((asset_name, path_by_asset.get(asset_name)))

    for asset, path in ordered_assets:
        source_path = str(path) if path is not None else ""
        if path is not None:
            try:
                file_size = path.stat().st_size
            except OSError:
                continue
            if file_size <= 0 or file_size > max_book_bytes:
                continue
            genealogy = extract_ooxml_genealogy(path, max_bytes=max_book_bytes)
        else:
            genealogy = {
                "file_size": 0,
                "file_sha256": "",
                "workbook_uid": "",
                "calc_chain_sha256": "",
                "styles_sha256": "",
                "theme_sha256": "",
                "created_ts_sec": 0,
                "dc_creator_norm": "",
                "last_modified_by_norm": "",
                "sheet_names_sig": "",
                "n_sheets": 0,
            }

        fsha = genealogy["file_sha256"]
        if fsha and fsha in seen_file_sha:
            continue
        if fsha:
            seen_file_sha.add(fsha)

        book_id = make_book_id(paper_id, asset)
        book_bench_tag = detect_public_benchmark_tags(
            paper_bench_tag, asset, genealogy["sheet_names_sig"]
        )

        if loaded_sheets is not None:
            book_sheets = sheets_by_asset.get(asset, [])
        elif path is not None and path.suffix.lower() in (".xlsx", ".xlsm", ".csv", ".tsv"):
            book_sheets = []
            try:
                for sh in load(path, asset, budget):
                    book_sheets.append(sh)
            except Exception as exc:
                LOG.debug("numeric_index skipped %s: %s", asset, exc)
                book_sheets = []
        else:
            book_sheets = []

        if not genealogy["sheet_names_sig"] and book_sheets:
            genealogy["sheet_names_sig"] = "|".join(
                re.sub(r"\s+", " ", str(s.name).strip().lower()) for s in book_sheets
            )[:512]
            genealogy["n_sheets"] = len(book_sheets)

        n_cols_book = 0
        for sh in book_sheets:
            sheet_bench_tag = detect_public_benchmark_tags(book_bench_tag, sh.name)
            try:
                cols = columns_of(sh)
            except Exception:
                continue
            for col in cols:
                if n_cols_book >= MAX_COLUMNS:
                    break
                keep, reject_reason, rough = is_indexable_column(col)
                if not keep:
                    result.rejected_columns[reject_reason] = (
                        result.rejected_columns.get(reject_reason, 0) + 1
                    )
                    continue
                x = np.asarray(col.x, dtype=np.float64)
                n_len = int(x.size)
                n_uniq = int(np.unique(x).size)
                dec = col.dec
                col_bench_tag = detect_public_benchmark_tags(sheet_bench_tag, col.label)
                t1_shingles = extract_track1_shingles(x)
                t3_shingles, tail_ok, med_dec = extract_track3_shingles(x, dec)
                curve_vec = compute_curve_vector_i8(x)
                col_id = make_col_id(
                    paper_id, asset, sh.name, col.index, col.start, col.end, "full"
                )
                result.cols.append(
                    ColumnRecord(
                        col_id=col_id,
                        book_id=book_id,
                        paper_id=paper_id,
                        doi=doi,
                        year=year,
                        journal=journal,
                        title_norm=title_norm,
                        authors_json=authors_json,
                        article_type=article_type,
                        asset=asset,
                        source_path=source_path,
                        sheet=str(sh.name),
                        col_idx=int(col.index),
                        start_row=int(col.start),
                        end_row=int(col.end),
                        window_tag="full",
                        header=str(col.label)[:200],
                        length=n_len,
                        n_unique=n_uniq,
                        med_dec=int(med_dec),
                        val_min=float(np.min(x)),
                        val_max=float(np.max(x)),
                        val_mean=float(np.mean(x)),
                        val_std=float(np.std(x)),
                        roughness=float(rough),
                        tail_eligible=bool(tail_ok),
                        public_benchmark_tag=col_bench_tag,
                        curve_vec_i8=curve_vec,
                    )
                )
                result.raw_vals.append(RawValuesRecord(col_id=col_id, paper_id=paper_id, vals=x))
                n_cols_book += 1

                seen_sh: set[tuple[int, int]] = set()
                for sh_hash, kind, offset in (*t1_shingles, *t3_shingles):
                    key = (kind, sh_hash)
                    if key in seen_sh:
                        continue
                    seen_sh.add(key)
                    result.shingles.append(
                        ShingleRecord(
                            shingle_hash=int(sh_hash),
                            kind=int(kind),
                            col_id=col_id,
                            paper_id=paper_id,
                            offset=int(offset),
                        )
                    )

                if n_len >= CURVE_HALFWIN_MIN_LEN:
                    hw = n_len // 2
                    half_slices = (
                        ("win0", 0, hw),
                        ("win1", n_len // 4, n_len // 4 + hw),
                        ("win2", n_len - hw, n_len),
                    )
                    for wtag, ws, we in half_slices:
                        sub_x = x[ws:we]
                        if is_low_denom_grid(sub_x) or is_standard_axis_column(sub_x, col.label)[0]:
                            continue
                        sub_vec = compute_curve_vector_i8(sub_x)
                        if sub_vec is None:
                            continue
                        w_start = int(col.start) + ws
                        w_end = int(col.start) + we - 1
                        w_col_id = make_col_id(
                            paper_id, asset, sh.name, col.index, w_start, w_end, wtag
                        )
                        result.cols.append(
                            ColumnRecord(
                                col_id=w_col_id,
                                book_id=book_id,
                                paper_id=paper_id,
                                doi=doi,
                                year=year,
                                journal=journal,
                                title_norm=title_norm,
                                authors_json=authors_json,
                                article_type=article_type,
                                asset=asset,
                                source_path=source_path,
                                sheet=str(sh.name),
                                col_idx=int(col.index),
                                start_row=w_start,
                                end_row=w_end,
                                window_tag=wtag,
                                header=str(col.label)[:200],
                                length=int(sub_x.size),
                                n_unique=int(np.unique(sub_x).size),
                                med_dec=int(med_dec),
                                val_min=float(np.min(sub_x)),
                                val_max=float(np.max(sub_x)),
                                val_mean=float(np.mean(sub_x)),
                                val_std=float(np.std(sub_x)),
                                roughness=float(column_roughness(sub_x)),
                                tail_eligible=False,
                                public_benchmark_tag=col_bench_tag,
                                curve_vec_i8=sub_vec,
                            )
                        )

        result.meta.append(
            WorkbookMetaRecord(
                book_id=book_id,
                paper_id=paper_id,
                doi=doi,
                year=year,
                journal=journal,
                title_norm=title_norm,
                authors_json=authors_json,
                article_type=article_type,
                asset=asset,
                source_path=source_path,
                file_size=int(genealogy["file_size"]),
                file_sha256=genealogy["file_sha256"],
                workbook_uid=genealogy["workbook_uid"],
                calc_chain_sha256=genealogy["calc_chain_sha256"],
                styles_sha256=genealogy["styles_sha256"],
                theme_sha256=genealogy["theme_sha256"],
                created_ts_sec=int(genealogy["created_ts_sec"]),
                dc_creator_norm=genealogy["dc_creator_norm"],
                last_modified_by_norm=genealogy["last_modified_by_norm"],
                sheet_names_sig=genealogy["sheet_names_sig"],
                n_sheets=int(genealogy["n_sheets"]),
                n_cols_indexed=int(n_cols_book),
                public_benchmark_tag=book_bench_tag,
            )
        )

    return result


def _require_pyarrow():
    import pyarrow as pa
    import pyarrow.parquet as pq

    return pa, pq


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    bucket, _, prefix = uri[5:].partition("/")
    return bucket, prefix.strip("/")


def get_meta_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("book_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("doi", pa.string()),
            pa.field("year", pa.int32()),
            pa.field("journal", pa.string()),
            pa.field("title_norm", pa.string()),
            pa.field("authors_json", pa.string()),
            pa.field("article_type", pa.string()),
            pa.field("asset", pa.string()),
            pa.field("source_path", pa.string()),
            pa.field("file_size", pa.int64()),
            pa.field("file_sha256", pa.string()),
            pa.field("workbook_uid", pa.string()),
            pa.field("calc_chain_sha256", pa.string()),
            pa.field("styles_sha256", pa.string()),
            pa.field("theme_sha256", pa.string()),
            pa.field("created_ts_sec", pa.int64()),
            pa.field("dc_creator_norm", pa.string()),
            pa.field("last_modified_by_norm", pa.string()),
            pa.field("sheet_names_sig", pa.string()),
            pa.field("n_sheets", pa.int32()),
            pa.field("n_cols_indexed", pa.int32()),
            pa.field("public_benchmark_tag", pa.string()),
            pa.field("extractor_version", pa.string()),
        ]
    )


def get_cols_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("col_id", pa.string()),
            pa.field("book_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("doi", pa.string()),
            pa.field("year", pa.int32()),
            pa.field("journal", pa.string()),
            pa.field("title_norm", pa.string()),
            pa.field("authors_json", pa.string()),
            pa.field("article_type", pa.string()),
            pa.field("asset", pa.string()),
            pa.field("source_path", pa.string()),
            pa.field("sheet", pa.string()),
            pa.field("col_idx", pa.int32()),
            pa.field("start_row", pa.int32()),
            pa.field("end_row", pa.int32()),
            pa.field("window_tag", pa.string()),
            pa.field("header", pa.string()),
            pa.field("length", pa.int32()),
            pa.field("n_unique", pa.int32()),
            pa.field("med_dec", pa.int16()),
            pa.field("val_min", pa.float64()),
            pa.field("val_max", pa.float64()),
            pa.field("val_mean", pa.float64()),
            pa.field("val_std", pa.float64()),
            pa.field("roughness", pa.float32()),
            pa.field("tail_eligible", pa.bool_()),
            pa.field("public_benchmark_tag", pa.string()),
            pa.field("curve_vec_i8", pa.list_(pa.int8(), CURVE_VEC_DIM), nullable=True),
            pa.field("extractor_version", pa.string()),
        ]
    )


def get_shingles_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("shingle_hash", pa.uint64()),
            pa.field("kind", pa.uint8()),
            pa.field("col_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("offset", pa.int32()),
            pa.field("extractor_version", pa.string()),
        ]
    )


def get_raw_vals_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("col_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("vals_f64", pa.list_(pa.float64())),
        ]
    )


_SCHEMA_GETTERS = {
    "raw_vals": get_raw_vals_arrow_schema,
    "meta": get_meta_arrow_schema,
    "cols": get_cols_arrow_schema,
    "shingles": get_shingles_arrow_schema,
}

_PARQUET_WRITE_OPTIONS: dict[str, dict[str, Any]] = {
    "raw_vals": {
        "use_dictionary": ["paper_id"],
        "compression_level": 9,
        "row_group_size": 4096,
    },
}


class NumericIndexEmitter:
    def __init__(
        self,
        output_uri_or_dir: str | Path,
        *,
        flush_every_papers: int = 40,
        flush_interval_sec: float = 300.0,
        worker_id: str | None = None,
        max_book_bytes: int = MAX_BOOK_BYTES,
    ):
        self.output = str(output_uri_or_dir)
        self.is_gcs = self.output.startswith("gs://")
        self.flush_every_papers = max(1, int(flush_every_papers))
        self.flush_interval_sec = float(flush_interval_sec)
        self.worker_id = worker_id or uuid.uuid4().hex[:8]
        self.max_book_bytes = int(max_book_bytes)

        self._meta_buf: list[WorkbookMetaRecord] = []
        self._cols_buf: list[ColumnRecord] = []
        self._shingles_buf: list[ShingleRecord] = []
        self._raw_vals_buf: list[RawValuesRecord] = []
        self._papers_in_buffer: int = 0
        self._shard_seq: int = 0
        self._last_flush_at: float = time.monotonic()

        self.total_papers: int = 0
        self.total_books: int = 0
        self.total_cols: int = 0
        self.total_shingles: int = 0
        self.written_shards: dict[str, list[str]] = {name: [] for name in _SCHEMA_GETTERS}
        self._gcs_bucket = None

    def _get_gcs_bucket(self):
        if self._gcs_bucket is None:
            from google.cloud import storage

            bucket_name, _ = _parse_gcs_uri(self.output)
            self._gcs_bucket = storage.Client().bucket(bucket_name)
        return self._gcs_bucket

    def __enter__(self) -> NumericIndexEmitter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def has_pending(self) -> bool:
        return self._papers_in_buffer > 0

    def should_flush(self) -> bool:
        return self.has_pending() and (
            self._papers_in_buffer >= self.flush_every_papers
            or time.monotonic() - self._last_flush_at >= self.flush_interval_sec
        )

    def add_records(self, extracted: ExtractedPaperNumericRecords) -> dict[str, int]:
        self._meta_buf.extend(extracted.meta)
        self._cols_buf.extend(extracted.cols)
        self._shingles_buf.extend(extracted.shingles)
        self._raw_vals_buf.extend(extracted.raw_vals)
        self._papers_in_buffer += 1
        self.total_papers += 1
        self.total_books += len(extracted.meta)
        self.total_cols += len(extracted.cols)
        self.total_shingles += len(extracted.shingles)
        counts = {
            "books": len(extracted.meta),
            "cols": len(extracted.cols),
            "shingles": len(extracted.shingles),
        }
        if self.should_flush():
            self.flush()
        return counts

    def add_paper(
        self,
        paper_meta: dict[str, Any],
        books: Sequence[str | Path] | Mapping[str, str | Path],
        *,
        loaded_sheets: Sequence[Sheet] | None = None,
        xml_paths: Sequence[str | Path] | None = None,
    ) -> dict[str, int]:
        extracted = extract_paper_numeric_records(
            paper_meta,
            books,
            loaded_sheets=loaded_sheets,
            xml_paths=xml_paths,
            max_book_bytes=self.max_book_bytes,
        )
        return self.add_records(extracted)

    def _write_table(self, table_name: str, records: Sequence[Any], seq: int) -> str | None:
        if not records:
            return None
        pa, pq = _require_pyarrow()
        base_schema = _SCHEMA_GETTERS[table_name]()
        schema = base_schema.with_metadata(
            {
                b"schema_version": SCHEMA_VERSION.encode("utf-8"),
                b"extractor_version": EXTRACTOR_VERSION.encode("utf-8"),
            }
        )
        if table_name == "raw_vals":
            ends = np.cumsum([r.vals.size for r in records], dtype=np.int32)
            table = pa.Table.from_arrays(
                [
                    pa.array([r.col_id for r in records], type=pa.string()),
                    pa.array([r.paper_id for r in records], type=pa.string()),
                    pa.ListArray.from_arrays(
                        pa.array(np.concatenate([[0], ends]).astype(np.int32)),
                        pa.array(np.concatenate([r.vals for r in records]), type=pa.float64()),
                    ),
                ],
                schema=schema,
            )
        else:
            table = pa.Table.from_pylist([r.to_dict() for r in records], schema=schema)
        write_options = {"compression": "zstd", **_PARQUET_WRITE_OPTIONS.get(table_name, {})}
        shard_name = f"{table_name}_{self.worker_id}_{seq:05d}.parquet"

        if self.is_gcs:
            bucket = self._get_gcs_bucket()
            _, prefix = _parse_gcs_uri(self.output)
            blob_path = (
                f"{prefix}/{table_name}/{shard_name}"
                if prefix
                else f"{table_name}/{shard_name}"
            )
            buf = io.BytesIO()
            pq.write_table(table, buf, **write_options)
            bucket.blob(blob_path).upload_from_string(
                buf.getvalue(), content_type="application/octet-stream"
            )
            return f"gs://{bucket.name}/{blob_path}"

        out_dir = Path(self.output) / table_name
        out_dir.mkdir(parents=True, exist_ok=True)
        dest_path = out_dir / shard_name
        with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".parquet.tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            pq.write_table(table, str(tmp_path), **write_options)
            os.replace(tmp_path, dest_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return str(dest_path)

    def flush(self) -> dict[str, str | None]:
        buffers: dict[str, list[Any]] = {
            "raw_vals": self._raw_vals_buf,
            "meta": self._meta_buf,
            "cols": self._cols_buf,
            "shingles": self._shingles_buf,
        }
        written = {
            name: self._write_table(name, records, self._shard_seq)
            for name, records in buffers.items()
        }
        for name, dest in written.items():
            if dest is not None:
                self.written_shards[name].append(dest)
        if any(buffers.values()):
            self._shard_seq += 1
        for records in buffers.values():
            records.clear()
        self._papers_in_buffer = 0
        self._last_flush_at = time.monotonic()
        return written

    def close(self) -> dict[str, list[str]]:
        self.flush()
        return {k: list(v) for k, v in self.written_shards.items()}


# ============================================================================
# 3. PyMuPDF Safety Guards, Panel Index Constants, PDF Image Extract & SIFT Pair Verification
# ============================================================================

EMBED_DIM = 512
BLOT_DCT_DIM = 216

MAX_PAGE_CONTENT_BYTES = 1_000_000
MAX_PDF_PAGES = 60


def disable_struct_tree(doc) -> None:
    try:
        cat = doc.pdf_catalog()
        if cat:
            doc.xref_set_key(cat, "StructTreeRoot", "null")
    except Exception:
        pass


def page_stream_safe(page, max_bytes: int = MAX_PAGE_CONTENT_BYTES) -> bool:
    try:
        return len(page.read_contents()) <= max_bytes
    except Exception:
        return False


def shrink_store() -> None:
    try:
        import pymupdf

        pymupdf.TOOLS.store_shrink(100)
    except Exception:
        pass


def normalize_channel_clahe(plane: np.ndarray) -> np.ndarray:
    import cv2 as cv

    gray = plane if plane.ndim == 2 else cv.cvtColor(plane, cv.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (0.5, 99.5))
    if high > low + 1e-3:
        stretched = np.clip(
            (gray.astype(np.float32) - float(low)) * (255.0 / float(high - low)),
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        stretched = gray.astype(np.uint8, copy=True)
    clahe = cv.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(stretched)
    return cv.cvtColor(clahe, cv.COLOR_GRAY2BGR)


def _phash_gray(gray: np.ndarray) -> int:
    import cv2 as cv

    thumb = cv.resize(gray, (32, 32), interpolation=cv.INTER_AREA)
    low = cv.dct(thumb.astype("f"))[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low)), "big")


def _pdf_raster(doc, xref):
    import cv2 as cv
    import pymupdf as fitz

    pix = fitz.Pixmap(doc, xref)
    if not pix.colorspace:
        return None
    if pix.colorspace.n != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)
    return cv.cvtColor(
        np.frombuffer(pix.samples_mv, "B").reshape(pix.height, pix.width, 3),
        cv.COLOR_RGB2BGR,
    )


def _pdf_page_images(page, render: bool):
    import cv2 as cv
    import pymupdf as fitz

    images = page.get_image_info()
    if any(i["width"] * i["height"] > 40_000_000 for i in images):
        warnings.warn(f"Skipping oversized image on page {page.number + 1}")
        return
    if images:
        images = page.get_image_info(xrefs=True)
    failed = False
    for item in images:
        xref = item["xref"]
        if not xref or min(item["width"], item["height"]) < 120:
            continue
        try:
            image = _pdf_raster(page.parent, xref)
        except (RuntimeError, ValueError, cv.error) as exc:
            warnings.warn(f"Cannot decode xref {xref}: {exc}")
            image = None
        if image is None:
            failed = True
        else:
            yield image, xref, item["bbox"]
    if not render:
        return
    caption = re.search(
        r"(?im)^\s*(?:supplementary\s+)?fig(?:ure)?\.?\s*S?\d", page.get_text()
    )
    large = [i for i in images if min(i["width"], i["height"]) >= 120]
    composite = (
        len(large) > 1
        or any(not i["xref"] or i.get("has-mask") for i in large)
        or (len(images) > 1 and (caption or len(images) >= 4))
    )
    if not (failed or composite or (caption and page.get_cdrawings())):
        return
    scale = min(3, 2400 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    rgb = np.frombuffer(pix.samples_mv, "B").reshape(pix.height, pix.width, 3)
    yield cv.cvtColor(rgb, cv.COLOR_RGB2BGR), None, tuple(page.rect)


def extract_supp_pdf_images(
    pdf, output_dir, *, render: bool = True, max_pages: int = MAX_PDF_PAGES
) -> list[dict[str, Any]]:
    import cv2 as cv
    import pymupdf as fitz

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    by_sha: dict[str, dict[str, Any]] = {}
    by_hash: dict[int, list[tuple[np.ndarray, dict[str, Any]]]] = {}
    try:
        with fitz.open(pdf) as doc:
            disable_struct_tree(doc)
            if len(doc) > max_pages:
                warnings.warn(f"Scanning only {max_pages} of {len(doc)} pages")
            for page in doc.pages(stop=min(max_pages, len(doc))):
                if not page_stream_safe(page):
                    warnings.warn(f"Skipping dense PDF page {page.number + 1}")
                    continue
                for image, xref, bbox in _pdf_page_images(page, render):
                    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                    if min(gray.shape) < 120 or cv.meanStdDev(gray)[1].item() < 4:
                        continue
                    if xref is None and np.mean(gray < 245) < 0.01:
                        continue
                    png = cv.imencode(".png", image)[1]
                    sha = hashlib.sha256(png).hexdigest()
                    key = _phash_gray(gray)
                    thumb = cv.resize(image, (64, 64), interpolation=cv.INTER_AREA)
                    record = by_sha.get(sha)
                    if record is None:
                        record = next(
                            (
                                r
                                for t, r in by_hash.get(key, [])
                                if cv.norm(t, thumb, cv.NORM_L2) / np.sqrt(t.size) <= 3
                            ),
                            None,
                        )
                    if record is None:
                        path = (
                            output
                            / f"{Path(pdf).stem}-p{page.number + 1}-{xref or 'render'}-{sha[:12]}.png"
                        )
                        path.write_bytes(png.tobytes())
                        record = {
                            "path": str(path),
                            "sha256": sha,
                            "phash": f"{key:016x}",
                            "placements": [],
                        }
                        records.append(record)
                        by_hash.setdefault(key, []).append((thumb, record))
                    by_sha[sha] = record
                    placement = {
                        "pdf": str(pdf),
                        "page": page.number + 1,
                        "xref": xref,
                        "bbox": bbox,
                        "sha256": sha,
                    }
                    if placement not in record["placements"]:
                        record["placements"].append(placement)
    finally:
        shrink_store()
    return records


def _lightness_plane(image: np.ndarray) -> np.ndarray:
    import cv2 as cv

    if image.ndim == 2:
        return image
    b, g, r = cv.split(image)
    return cv.addWeighted(cv.max(cv.max(b, g), r), 0.5, cv.min(cv.min(b, g), r), 0.5, 0)


def _channel_range(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2 as cv

    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return image.min(axis=2), image.max(axis=2)
    b, g, r = cv.split(image)
    return cv.min(cv.min(b, g), r), cv.max(cv.max(b, g), r)


def _overlay_mask(image: np.ndarray) -> np.ndarray:
    import cv2 as cv

    h, w = image.shape[:2]
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    lo, hi = _channel_range(image)
    lum = _lightness_plane(image)
    side = min(h, w)
    background = cv.medianBlur(lum, max(3, min(21, (side // 8) | 1)))
    contrast = cv.absdiff(lum, background) >= 60
    white = lo >= 200
    black = (hi <= 35) if lum.mean() > 90 else np.zeros_like(white)
    vivid = (hi >= 230) & (lo <= 40)
    ink = ((white | black | vivid) & contrast).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    bw, bh, area = (stats[:, k].astype(np.float64) for k in (2, 3, 4))
    fill = area / np.maximum(bw * bh, 1.0)
    short, long = np.minimum(bw, bh), np.maximum(bw, bh)
    bar = (short <= max(3, 0.03 * side)) & (long >= 3 * short) & (long >= 8)
    outline = (fill < 0.2) & (long >= 0.15 * side)
    small = (area >= 6) & (bh <= 0.25 * h) & (bw <= 0.5 * w)
    glyph = small & ((fill < 0.62) | (long >= 2.5 * short))
    keep = bar | outline | glyph
    keep[0] = False
    overlay = keep[labels].astype(np.uint8) * 255
    size = max(9, int(0.05 * side) | 1)
    overlay = cv.dilate(overlay, np.ones((size, size), np.uint8))
    flat = ((lo >= 200) | (hi <= 35)).astype(np.float32)
    for axis, band in ((1, flat.mean(axis=1)), (0, flat.mean(axis=0))):
        limit = len(band) // 4
        for order in (range(limit), range(len(band) - 1, len(band) - 1 - limit, -1)):
            for k in order:
                if band[k] < 0.9:
                    break
                if axis == 1:
                    overlay[k] = 255
                else:
                    overlay[:, k] = 255
    return cv.bitwise_not(overlay)


def _interior_mask(image: np.ndarray) -> np.ndarray:
    import cv2 as cv

    h, w = image.shape[:2]
    bgr = cv.cvtColor(image, cv.COLOR_GRAY2BGR) if image.ndim == 2 else image
    ink = cv.inRange(bgr, (247, 247, 247), (255, 255, 255))
    if cv.mean(_lightness_plane(bgr))[0] > 90:
        ink |= cv.inRange(bgr, (0, 0, 0), (15, 15, 15))
    for low, high in [((0, 210, 210), (45, 255, 255)), ((210, 210, 0), (255, 255, 45))]:
        ink |= cv.inRange(bgr, low, high)
    m = cv.bitwise_not(cv.dilate(ink, np.ones((5, 5), np.uint8)))
    edge = max(5, round(0.045 * min(h, w)))
    m[:edge] = m[-edge:] = 0
    m[:, :edge] = m[:, -edge:] = 0
    return m


def _highpass(im: np.ndarray) -> np.ndarray:
    import cv2 as cv

    f = im.astype("f")
    return f - cv.GaussianBlur(f, (0, 0), 2.5)


def _zncc(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
    import cv2 as cv

    if cv.countNonZero(m) < 400:
        return -1.0
    (mx,), (sx,) = cv.meanStdDev(x, mask=m)
    (my,), (sy,) = cv.meanStdDev(y, mask=m)
    if min(sx[0], sy[0]) < 2:
        return -1.0
    return float((cv.mean(cv.multiply(x, y), mask=m)[0] - mx[0] * my[0]) / (sx[0] * sy[0]))


def _reflect_sift_desc(desc: np.ndarray) -> np.ndarray:
    blocks = desc.reshape(-1, 4, 4, 8)
    return np.roll(blocks[:, ::-1, :, ::-1], 1, axis=-1).reshape(-1, 128).copy()


def _ratio_matches(query: np.ndarray, train: np.ndarray, ratio: float = 0.75):
    distance = query @ train.T
    distance *= -2
    distance += np.einsum("ij,ij->i", train, train)
    distance += np.einsum("ij,ij->i", query, query)[:, None]
    distance = np.maximum(distance, 0.0)
    rows = np.arange(len(query))
    nearest = distance.argmin(axis=1)
    first = np.sqrt(distance[rows, nearest]).astype(float)
    distance[rows, nearest] = np.inf
    second = np.sqrt(distance.min(axis=1)).astype(float)
    good = np.flatnonzero(first < ratio * second)
    return good, nearest[good]


def _sift_extract(gray: np.ndarray, *, limit: int = 512, mask: np.ndarray | None = None):
    import cv2 as cv

    points, bins = cv.SIFT_create(nfeatures=limit, contrastThreshold=0.02).detectAndCompute(
        gray, mask
    )
    xy = np.float32([p.pt for p in points]).reshape(-1, 2)
    desc = bins.astype("f") if bins is not None else np.empty((0, 128), "f")
    return xy, desc


def _sift_compare_images(
    ia: np.ndarray,
    ib: np.ndarray,
    *,
    limit: int = 512,
    use_clahe: bool = False,
) -> dict[str, Any] | None:
    import cv2 as cv

    va, vb = _overlay_mask(ia), _overlay_mask(ib)
    pa, pb = _lightness_plane(ia), _lightness_plane(ib)
    if use_clahe:
        clahe = cv.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        pa, pb = clahe.apply(pa), clahe.apply(pb)
    xy_a, desc_a = _sift_extract(pa, limit=limit, mask=va)
    xy_b, desc_b = _sift_extract(pb, limit=limit, mask=vb)
    if min(len(xy_a), len(xy_b)) < 18:
        return None
    reflected_b = _reflect_sift_desc(desc_b)
    for flip in (False, True):
        query, train = _ratio_matches(reflected_b if flip else desc_b, desc_a)
        if len(query) < 18:
            continue
        src, dst = xy_b[query], xy_a[train]
        mat, ok = cv.findHomography(src, dst, cv.RANSAC, 2.0)
        if mat is None or ok.sum() < 18:
            continue
        if any(
            cv.contourArea(cv.convexHull(pts[ok.ravel() > 0])) < 600 for pts in (src, dst)
        ):
            continue

        def warp(z, mat=mat):
            return cv.warpPerspective(z, mat, ia.shape[:2][::-1])

        mask = cv.inRange(
            (_interior_mask(ia) & va) & warp(_interior_mask(ib) & vb), 255, 255
        )
        if cv.countNonZero(mask) < 1600:
            continue

        def detail(im):
            return _highpass(cv.GaussianBlur(_lightness_plane(im), (5, 5), 0.7))

        x, y = detail(ia), detail(warp(ib))
        score = _zncc(x, y, mask)
        if score < 0.72:
            continue
        null = max(
            abs(_zncc(x, np.roll(y, k, axis), mask)) for axis in (0, 1) for k in (-17, 17)
        )
        if score - null >= 0.4:
            return {
                "zncc": score,
                "null": null,
                "mirror": flip,
                "matrix": mat.tolist(),
                "inliers": int(ok.sum()),
            }
    return None


def verify_panel_pair(
    cand: dict[str, Any],
    a: np.ndarray,
    b: np.ndarray,
    *,
    min_inliers: int = 20,
    min_zncc: float = 0.80,
) -> dict[str, Any] | None:
    import cv2 as cv

    result = _sift_compare_images(a, b, limit=512, use_clahe=False)
    method = "sift"
    if not result or result["inliers"] < min_inliers:
        if cand["via"] not in ("sscd_cos", "blot_dct_cos") or cand["score"] < 0.95:
            return None
        # Fallback for contrast-adjusted, mildly blurred, or aspect-stretched high-cosine pairs
        fallback_attempts = [
            ("sift_clahe", a, b, True),
        ]
        if min(a.shape[:2]) >= 120 and min(b.shape[:2]) >= 120:
            a_half = cv.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv.INTER_AREA)
            b_half = cv.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv.INTER_AREA)
            fallback_attempts.append(("blurred_or_noisy_reuse", a_half, b_half, True))
        if a.shape[:2] != b.shape[:2] and min(a.shape[:2]) >= 64 and min(b.shape[:2]) >= 64:
            b_fit = cv.resize(b, (a.shape[1], a.shape[0]), interpolation=cv.INTER_AREA)
            fallback_attempts.append(("asift_stretched_reuse", a, b_fit, True))
        result = None
        for tag, ia, ib, use_clahe in fallback_attempts:
            res = _sift_compare_images(ia, ib, limit=768, use_clahe=use_clahe)
            if res and res["inliers"] >= min_inliers and res["zncc"] >= min_zncc:
                result = res
                method = tag
                break
        if not result:
            return None
    score = result["zncc"]
    if score >= min_zncc:
        return {
            **cand,
            "verify_method": method,
            "sift_inliers": result["inliers"],
            "sift_zncc": round(float(score), 4),
        }
    return None


# ============================================================================
# 4. Linked Code-Repo AST & Link Extraction Helpers (used by audit_linked_code_repos.py)
# ============================================================================

CODE_EXTENSIONS = frozenset({".py", ".ipynb", ".r", ".rmd"})

SKIP_DIR_PARTS = frozenset(
    {
        ".git",
        ".github",
        "__pycache__",
        "node_modules",
        "venv",
        ".venv",
        "env",
        "site-packages",
        "build",
        "dist",
        ".eggs",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
    }
)

GITHUB_RESERVED_OWNERS = frozenset(
    {
        "about",
        "account",
        "apps",
        "blog",
        "collections",
        "contact",
        "customer-stories",
        "enterprise",
        "events",
        "explore",
        "features",
        "gist",
        "issues",
        "join",
        "login",
        "logout",
        "marketplace",
        "new",
        "notifications",
        "organizations",
        "orgs",
        "pricing",
        "pulls",
        "search",
        "security",
        "sessions",
        "settings",
        "signup",
        "site",
        "sponsors",
        "stars",
        "team",
        "topics",
        "trending",
        "users",
    }
)

THIRD_PARTY_LIBRARY_REPOS = frozenset(
    {
        "scikit-learn/scikit-learn",
        "pytorch/pytorch",
        "tensorflow/tensorflow",
        "keras-team/keras",
        "numpy/numpy",
        "scipy/scipy",
        "pandas-dev/pandas",
        "matplotlib/matplotlib",
        "mwaskom/seaborn",
        "statsmodels/statsmodels",
        "dmlc/xgboost",
        "microsoft/lightgbm",
        "catboost/catboost",
        "huggingface/transformers",
        "satijalab/seurat",
        "theislab/scanpy",
        "scverse/scanpy",
        "scverse/anndata",
        "broadinstitute/gatk",
        "broadinstitute/picard",
        "samtools/samtools",
        "samtools/bcftools",
        "samtools/htslib",
        "lh3/bwa",
        "lh3/minimap2",
        "alexdobin/star",
        "arq5x/bedtools2",
        "vcftools/vcftools",
        "igvteam/igv",
        "nextflow-io/nextflow",
        "snakemake/snakemake",
        "tidyverse/ggplot2",
        "tidyverse/dplyr",
        "tidyverse/tidyverse",
        "s-andrews/fastqc",
        "usadellab/trimmomatic",
        "benlangmead/bowtie2",
        "daehwankimlab/hisat2",
        "bioconda/bioconda-recipes",
        "conda/conda",
        "python/cpython",
        "rstudio/rstudio",
        "jupyter/notebook",
        "ipython/ipython",
        "pypa/pip",
        "git/git",
        "cran/caret",
        "cran/randomforest",
        "cran/glmnet",
    }
)

LEAKY_TRANSFORMERS = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "MaxAbsScaler",
        "RobustScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "Imputer",
        "PCA",
        "TruncatedSVD",
        "IncrementalPCA",
        "KernelPCA",
        "FastICA",
        "FactorAnalysis",
        "NMF",
        "LinearDiscriminantAnalysis",
        "PLSRegression",
        "UMAP",
        "SelectKBest",
        "SelectPercentile",
        "SelectFromModel",
        "RFE",
        "RFECV",
        "VarianceThreshold",
        "SequentialFeatureSelector",
        "GenericUnivariateSelect",
        "SelectFpr",
        "SelectFdr",
        "SelectFwe",
        "SMOTE",
        "ADASYN",
        "BorderlineSMOTE",
        "SVMSMOTE",
        "SMOTENC",
        "SMOTEN",
        "SMOTEENN",
        "SMOTETomek",
        "RandomOverSampler",
        "KMeansSMOTE",
        "TargetEncoder",
        "TfidfVectorizer",
    }
)

FUNCTIONAL_SCALERS = frozenset(
    {
        "scale",
        "minmax_scale",
        "robust_scale",
        "maxabs_scale",
        "quantile_transform",
        "power_transform",
    }
)

CV_EVAL_FUNCTIONS = frozenset(
    {"cross_val_score", "cross_validate", "cross_val_predict", "permutation_test_score"}
)

CV_SPLITTER_CLASSES = frozenset(
    {
        "KFold",
        "StratifiedKFold",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "GroupKFold",
        "StratifiedGroupKFold",
        "LeaveOneOut",
        "LeavePOut",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "TimeSeriesSplit",
    }
)

_AVAIL_HEADING_RX = re.compile(
    r"(?:code|data|software|script|material|resource|reproduc\w*)[\s_/-]*"
    r"(?:and[\s_/-]*(?:code|data|material)s?[\s_/-]*)?availab"
    r"|availability\s+of\s+(?:data|code|software|materials?)"
    r"|data\s+and\s+code\s+deposition"
    r"|source\s+code",
    re.IGNORECASE,
)

_URL_OR_DOI_RX = re.compile(
    r"https?://[^\s<>\"'()\[\]{}]+|"
    r"(?:doi:\s*)?10\.(?:5281/zenodo\.\d+|17605/osf\.io/[A-Za-z0-9]+|5061/dryad\.[A-Za-z0-9._-]+)",
    re.IGNORECASE,
)

_GITHUB_RX = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"(?:/(?:tree|blob)/([^/?#\s]+))?",
    re.IGNORECASE,
)
_ZENODO_RX = re.compile(
    r"^(?:https?://)?(?:(?:dx\.)?doi\.org/|www\.)?(?:zenodo\.org/records?/|10\.5281/zenodo\.)(\d+)",
    re.IGNORECASE,
)
_OSF_RX = re.compile(
    r"^(?:https?://)?(?:(?:dx\.)?doi\.org/|www\.)?(?:osf\.io/|10\.17605/osf\.io/)([A-Za-z0-9]{5,12})(?:/|$|\?)",
    re.IGNORECASE,
)
_DRYAD_RX = re.compile(
    r"^(?:https?://)?(?:(?:dx\.)?doi\.org/|www\.)?"
    r"(?:datadryad\.org/(?:stash/)?dataset/(?:doi:)?|)(10\.5061/dryad\.[A-Za-z0-9._-]+)",
    re.IGNORECASE,
)


def _normalize_repo_candidate(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip().rstrip(".,;:)]}'\"")
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    if not cleaned:
        return None
    m = _GITHUB_RX.match(cleaned)
    if m:
        slug = m.group(1).removesuffix(".git")
        parts = slug.split("/")
        if len(parts) != 2:
            return None
        owner, repo = parts[0], parts[1]
        if owner.lower() in GITHUB_RESERVED_OWNERS or owner in (".", "..") or repo in (".", ".."):
            return None
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+", repo
        ):
            return None
        ref = m.group(2)
        if ref and ref.lower() in ("issues", "pulls", "releases", "wiki", "actions", "blob", "tree"):
            ref = None
        return {
            "provider": "github",
            "repo_id": f"{owner}/{repo}",
            "ref": ref,
            "url": f"https://github.com/{owner}/{repo}",
            "raw_url": cleaned,
        }
    m = _ZENODO_RX.match(cleaned)
    if m:
        rec_id = m.group(1)
        return {
            "provider": "zenodo",
            "repo_id": rec_id,
            "ref": None,
            "url": f"https://zenodo.org/records/{rec_id}",
            "raw_url": cleaned,
        }
    m = _OSF_RX.match(cleaned)
    if m:
        node_id = m.group(1).lower()
        if node_id in ("login", "register", "search", "support", "preprints", "registries", "meetings"):
            return None
        return {
            "provider": "osf",
            "repo_id": node_id,
            "ref": None,
            "url": f"https://osf.io/{node_id}/",
            "raw_url": cleaned,
        }
    m = _DRYAD_RX.match(cleaned)
    if m:
        doi = m.group(1).rstrip(".,;:)]}")
        return {
            "provider": "dryad",
            "repo_id": doi,
            "ref": None,
            "url": f"https://datadryad.org/stash/dataset/doi:{doi}",
            "raw_url": cleaned,
        }
    return None


def _local_tag(el) -> str:
    tag = getattr(el, "tag", "")
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _in_ref_list(el) -> bool:
    cur = el
    while cur is not None:
        if _local_tag(cur) in ("ref-list", "ref"):
            return True
        cur = cur.getparent()
    return False


def extract_code_repo_links(
    jats_xml: str | bytes | None = None,
    extra_urls: list[str] | None = None,
    *,
    skip_third_party_libraries: bool = True,
) -> list[dict[str, Any]]:
    found: dict[tuple[str, str], dict[str, Any]] = {}

    def _add(raw_url: str, *, in_availability: bool, source: str, context: str = "") -> None:
        item = _normalize_repo_candidate(raw_url)
        if not item:
            return
        if (
            skip_third_party_libraries
            and item["provider"] == "github"
            and item["repo_id"].lower() in THIRD_PARTY_LIBRARY_REPOS
        ):
            return
        key = (item["provider"], item["repo_id"].lower())
        existing = found.get(key)
        if existing:
            if in_availability and not existing["in_availability_section"]:
                existing["in_availability_section"] = True
                existing["source"] = source
                if context:
                    existing["context"] = context[:300]
            if item.get("ref") and not existing.get("ref"):
                existing["ref"] = item["ref"]
            return
        found[key] = {
            **item,
            "in_availability_section": in_availability,
            "source": source,
            "context": context[:300].strip(),
        }

    if extra_urls:
        for u in extra_urls:
            if isinstance(u, str):
                for m in _URL_OR_DOI_RX.findall(u):
                    _add(m, in_availability=True, source="metadata_source_urls", context=u)

    if jats_xml:
        raw_bytes = jats_xml.encode("utf-8", errors="ignore") if isinstance(jats_xml, str) else jats_xml
        parser = LET.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
        try:
            root = LET.fromstring(raw_bytes, parser=parser)
        except LET.XMLSyntaxError:
            root = None

        if root is not None:
            avail_nodes: set[int] = set()
            for el in root.iter():
                if _in_ref_list(el):
                    continue
                tag = _local_tag(el)
                if tag in ("sec", "notes", "fn", "ack", "custom-meta"):
                    sec_meta = " ".join(
                        [
                            el.get("sec-type", ""),
                            el.get("id", ""),
                            el.get("notes-type", ""),
                            el.get("fn-type", ""),
                        ]
                    )
                    title_text = ""
                    for child in el:
                        if _local_tag(child) in ("title", "label", "meta-name"):
                            title_text += " " + "".join(child.itertext())
                    if _AVAIL_HEADING_RX.search(sec_meta + " " + title_text):
                        for desc in el.iter():
                            avail_nodes.add(id(desc))

            for el in root.iter():
                if _in_ref_list(el):
                    continue
                tag = _local_tag(el)
                in_avail = id(el) in avail_nodes
                if tag in ("ext-link", "uri"):
                    parent = el.getparent()
                    ctx = " ".join(parent.itertext()) if parent is not None else " ".join(el.itertext())
                    if not in_avail and _AVAIL_HEADING_RX.search(ctx[:400]):
                        in_avail = True
                    vals = [v for k, v in el.attrib.items() if k.lower().endswith("href")]
                    vals.append(" ".join(el.itertext()))
                    for val in vals:
                        for match in _URL_OR_DOI_RX.findall(val):
                            _add(match, in_availability=in_avail, source=f"jats_{tag}", context=ctx)

            for el in root.iter():
                if _in_ref_list(el):
                    continue
                tag = _local_tag(el)
                if tag not in ("p", "sec", "notes", "fn", "meta-value"):
                    continue
                in_avail = id(el) in avail_nodes
                text = " ".join(el.itertext())
                if not in_avail and _AVAIL_HEADING_RX.search(text[:300]):
                    in_avail = True
                if not any(tok in text.lower() for tok in ("github.com", "zenodo", "osf.io", "dryad")):
                    continue
                for match in _URL_OR_DOI_RX.findall(text):
                    _add(match, in_availability=in_avail, source="jats_text", context=text)
        else:
            text = raw_bytes.decode("utf-8", errors="ignore")
            for match in _URL_OR_DOI_RX.findall(text):
                _add(match, in_availability=False, source="raw_text")

    results = list(found.values())
    provider_rank = {"github": 0, "zenodo": 1, "osf": 2, "dryad": 3}
    results.sort(
        key=lambda r: (
            0 if r["in_availability_section"] else 1,
            provider_rank.get(r["provider"], 9),
            r["repo_id"].lower(),
        )
    )
    return results


def _sanitize_ipython_cell(source: str) -> str:
    out_lines: list[str] = []
    lines = source.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return "\n".join(f"# {line}" for line in lines)
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")) or stripped.endswith("?") and not stripped.startswith("#"):
            indent = line[: len(line) - len(stripped)]
            out_lines.append(f"{indent}# magic: {stripped}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _extract_notebook_python(raw_text: str) -> tuple[str, list[tuple[int, int, int]]] | None:
    try:
        nb = json.loads(raw_text)
    except (ValueError, TypeError):
        return None
    cells = nb.get("cells")
    if not isinstance(cells, list):
        return None
    chunks: list[str] = []
    line_map: list[tuple[int, int, int]] = []
    cur_line = 1
    for idx, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if not isinstance(src, str) or not src.strip():
            continue
        clean = _sanitize_ipython_cell(src)
        n_lines = len(clean.splitlines())
        chunks.append(clean)
        line_map.append((cur_line, cur_line + n_lines - 1, idx))
        cur_line += n_lines + 1
    return ("\n\n".join(chunks), line_map)


def _extract_rmd_r_chunks(raw_text: str) -> list[tuple[int, str]]:
    in_r = False
    out: list[tuple[int, str]] = []
    for i, line in enumerate(raw_text.splitlines(), 1):
        s = line.strip()
        if s.startswith("```"):
            if not in_r and re.match(r"```\s*\{[rR]\b", s):
                in_r = True
            elif in_r:
                in_r = False
            continue
        if in_r:
            out.append((i, line))
    return out


def _collect_imports(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
    return aliases


def _parse_python_quiet(source: str) -> ast.AST | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(source)
    except SyntaxError:
        return None


# ============================================================================
# 5. ClinicalTrials.gov & JATS Helpers (used by audit_ctgov_history_and_km_hr.py & run_v16_ctgov_reconciler.py)
# ============================================================================

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "v11_registry_cache"

NUM_RX = r"(?:\d+(?:\.\d+)?|\.\d+)"
SIGNED_NUM_RX = r"-?\d+(?:\.\d+)?"
COUNT_RX = r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d{1,3}(?:[ \u00a0\u2009]\d{3})+|\d+)(?!\d)"
NCT_RX = re.compile(r"(?<![A-Za-z0-9])NCT[\s:#–-]*(\d{8})(?!\d)", re.IGNORECASE)
_SPACE_THOUSANDS_BAD_PREFIX_RX = re.compile(
    r"\b(?:group|arm|cohort|phase|stage|table|figure|fig\.?|part|study|trial|"
    r"site|center|centre|day|week|month|year|model|step|tier|level|grade)\s+$",
    re.IGNORECASE,
)

DASHES = str.maketrans({c: "-" for c in "−–—‐"})

CTGOV_EXCLUDE_TITLE_RX = re.compile(
    r"\b(?:protocol|meta[- ]?analysis|systematic review|preprint|post[- ]?hoc|"
    r"secondary analysis|secondary report|subgroup|sub[- ]?study|ancillary|"
    r"exploratory analysis|interim|pooled analysis|baseline characteristics|"
    r"long[- ]?term follow[- ]?up|follow[- ]?up (?:of|study|analysis)|"
    r"open[- ]?label extension|extension study|subanalysis|subcohort|"
    r"rationale and design|study design|trial design|economic evaluation|"
    r"cost[- ]?effectiveness|one[- ]cent(?:er|re)|single[- ]site analysis|"
    r"subsample|correction|erratum|corrigendum|retraction|editorial|commentary|"
    r"mendelian randomi[sz]ation|biomarker analysis|pharmacokinetic|quality[- ]of[- ]life)\b",
    re.IGNORECASE,
)

CTGOV_EXCLUDE_ABSTRACT_RX = re.compile(
    r"\b(?:interim analysis|post[- ]?hoc analysis|secondary analysis|secondary report|"
    r"subgroup analysis of|subset of|sub[- ]?study|pooled analysis|systematic review|"
    r"meta[- ]?analysis|study protocol|trial protocol|exploratory analysis|"
    r"extended follow[- ]?up|follow[- ]?up analysis|open[- ]?label extension|"
    r"subsample of|site[- ]specific analysis|nested (?:prospective |observational )?cohort|"
    r"previously reported primary|primary (?:outcome|endpoint).{0,160}"
    r"(?:previously reported|reported previously|published previously)|"
    r"primary analysis will|we will (?:recruit|randomi[sz]e)|results (?:will|are expected)|"
    r"two (?:phase \d )?(?:randomi[sz]ed )?trials|pooled data from)\b",
    re.IGNORECASE,
)

CTGOV_REG_CONTEXT_RX = re.compile(
    r"clinicaltrials\.gov|regist(?:ration|ered|ry)|trial (?:number|id|identifier)|"
    r"identifier\s*[:#]?\s*NCT|study number|protocol number",
    re.IGNORECASE,
)

CTGOV_BACKGROUND_NCT_RX = re.compile(
    r"\b(?:prior|previous|earlier|another|background|original|reference|ongoing|companion|"
    r"parent|sister|completed) (?:study|trial)|"
    r"(?:study|trial).{0,90}NCT\d{8}.{0,25}(?:showed|demonstrated|reported|found|evaluated)|"
    r"(?:assumptions|data|evidence|based on results|adapted|derived) from|"
    r"similar patients|historical control|compared (?:to|with) (?:the )?NCT|"
    r"in contrast to|as previously described in",
    re.IGNORECASE,
)

PRIMARY_PHRASE_RX = re.compile(
    r"\bprimary (?:efficacy |clinical |safety |composite |study )?(?:outcome|end[- ]?point)(?: measure)?\b",
    re.IGNORECASE,
)

PV_VALUE_RX = r"([<>=≤≥]{0,2})\s*(" + NUM_RX + r")(?!\d|\.\d|[eE][+-]?\d)"

ENDPOINT_SYNONYMS = {
    "deaths": "mortality",
    "death": "mortality",
    "died": "mortality",
    "dying": "mortality",
    "fatal": "mortality",
    "hospitalisation": "hospitalization",
    "hospitalisations": "hospitalization",
    "hospitalizations": "hospitalization",
    "hospitalized": "hospitalization",
    "hospitalised": "hospitalization",
    "admissions": "hospitalization",
    "admission": "hospitalization",
    "haemoglobin": "hemoglobin",
    "a1c": "hba1c",
    "glycated": "hba1c",
    "glycosylated": "hba1c",
    "sbp": "bloodpressure",
    "dbp": "bloodpressure",
    "hypertension": "bloodpressure",
    "mi": "myocardial",
    "infarction": "myocardial",
    "pfs": "progression",
    "os": "survival",
    "dfs": "recurrence",
    "relapse": "recurrence",
    "tumour": "tumor",
    "tumours": "tumor",
    "tumors": "tumor",
    "bleeds": "bleeding",
    "haemorrhage": "bleeding",
    "hemorrhage": "bleeding",
    "infections": "infection",
    "fractures": "fracture",
    "strokes": "stroke",
    "cerebrovascular": "stroke",
    "seizures": "seizure",
    "exacerbations": "exacerbation",
    "responders": "response",
    "remissions": "remission",
}

ENDPOINT_STOPWORDS = {
    "the", "was", "were", "is", "are", "be", "been", "a", "an", "at", "in", "on",
    "of", "for", "and", "or", "by", "from", "to", "as", "with", "without", "between",
    "during", "after", "before", "over", "up", "within", "through", "until", "per",
    "day", "days", "week", "weeks", "month", "months", "year", "years", "hour", "hours",
    "primary", "secondary", "outcome", "outcomes", "endpoint", "endpoints", "end", "point",
    "measure", "measured", "measures", "number", "percentage", "percent", "proportion",
    "rate", "rates", "incidence", "cumulative", "mean", "median", "change", "changes",
    "score", "scores", "total", "overall", "all", "cause", "time", "first", "occurrence",
    "event", "events", "composite", "participants", "patients", "subjects", "individuals",
    "adults", "children", "women", "men", "defined", "assessed", "evaluated", "using",
    "baseline", "treatment", "group", "groups", "arm", "arms", "study", "trial",
}

ENDPOINT_DOMAINS = {
    "mortality", "survival", "progression", "pain", "depression", "anxiety",
    "hospitalization", "stroke", "myocardial", "remission", "recurrence",
    "fatigue", "bleeding", "fracture", "infection", "hba1c", "bloodpressure",
    "seizure", "exacerbation", "response", "cholesterol", "ldl", "weight", "bmi",
    "cognitive", "dementia", "pneumonia", "sepsis", "readmission", "disability",
    "walking", "mobility", "sleep", "insomnia", "nausea", "vomiting", "fever",
}


def parse_int_count(raw: str) -> int:
    return int(re.sub(r"[\s,\u00a0\u2009]+", "", raw))


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.translate(DASHES).replace("\u2009", " ").replace("\u00a0", " ")
    text = re.sub(r"(?<=\d)·(?=\d)", ".", text)
    return " ".join(text.split())


def _plain(node) -> str:
    if node is None:
        return ""
    return _normalize_text("".join(node.itertext()))


def _sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _parse_jats(xml_bytes: bytes) -> LET._Element | None:
    try:
        root = LET.fromstring(
            xml_bytes,
            LET.XMLParser(resolve_entities=False, no_network=True, huge_tree=True),
        )
    except (LET.XMLSyntaxError, ValueError):
        return None
    if isinstance(root.tag, str) and root.tag.startswith("{"):
        for node in root.iter():
            if isinstance(node.tag, str):
                node.tag = LET.QName(node).localname
    if root.tag != "article":
        article = root.find(".//article")
        if article is None:
            return None
        root = article
    return root


def extract_article(root: LET._Element) -> dict:
    def join_xpath(expr: str) -> str:
        return "\n".join(_plain(n) for n in root.xpath(expr) if _plain(n))

    def aid(key: str) -> str:
        vals = [_plain(n) for n in root.xpath(f'front/article-meta/article-id[@pub-id-type="{key}"]')]
        return vals[0] if vals else ""

    pmc = aid("pmcid") or aid("pmc") or aid("pmcaid")
    if pmc and pmc.isdigit():
        pmc = "PMC" + pmc

    sections: dict[str, list[str]] = defaultdict(list)
    data_avail_paras: list[str] = []
    reg_paras: list[str] = []

    for para in root.xpath(
        "body//p[not(ancestor::table-wrap) and not(ancestor::ref-list)]"
        "|back//ack//p|back//notes//p|back//fn-group//p|back//sec//p[not(ancestor::ref-list)]"
        "|front/article-meta/author-notes//p"
    ):
        txt = _plain(para)
        if not txt:
            continue
        heads = " ".join(_plain(x) for x in para.xpath("ancestor::sec/title"))
        sec_types = " ".join(str(x.get("sec-type", "")) for x in para.xpath("ancestor::sec"))
        note_types = " ".join(str(x.get("notes-type", "")) for x in para.xpath("ancestor::notes"))
        head_ctx = f"{heads} {sec_types} {note_types}".strip()

        if re.search(
            r"data[- ]?availab|accession|deposition|data[- ]?sharing|resource availab|"
            r"key resources|data and code|code and data|data statement|availability of data",
            head_ctx,
            re.IGNORECASE,
        ):
            data_avail_paras.append(txt)
        if re.search(r"trial[- ]?regist|clinical[- ]?trial|registration", head_ctx, re.IGNORECASE):
            reg_paras.append(txt)
        if re.search(
            r"\b(?:discussions?|introductions?|background|limitations?|conclusions?|references?|literature)\b",
            head_ctx,
            re.IGNORECASE,
        ) and not re.search(r"data[- ]?availab|registration|accession", head_ctx, re.IGNORECASE):
            tag = "excluded"
        elif re.search(
            r"\b(?:methods?|methodology|design|patients?|participants?|registration|ethics?|funding|"
            r"procedures?|materials?|study population|randomi[sz]\w*|interventions?|data[- ]?availab|accession)\b",
            head_ctx,
            re.IGNORECASE,
        ):
            tag = "methods"
        elif re.search(
            r"\b(?:results?|findings?|safety|efficacy|outcomes?|adverse)\b",
            head_ctx,
            re.IGNORECASE,
        ):
            tag = "results"
        else:
            tag = "other"
        sections[tag].append(txt)

    metadata = join_xpath(
        "front/article-meta/article-id"
        "|front/article-meta/funding-group"
        "|front/article-meta/custom-meta-group"
        "|front/article-meta/related-article"
        "|front/article-meta/clinical-trial-number"
        "|front/article-meta/notes"
    )
    abstract = join_xpath("front/article-meta/abstract")
    tables = join_xpath("body//table-wrap|floats-group//table-wrap")

    return {
        "pmcid": pmc,
        "doi": aid("doi").lower(),
        "pmid": aid("pmid"),
        "title": join_xpath("front/article-meta/title-group/article-title"),
        "journal": join_xpath("front/journal-meta/journal-title-group/journal-title"),
        "kind": (root.get("article-type") or "").lower(),
        "abstract": abstract,
        "metadata": metadata,
        "tables": tables,
        "data_availability": "\n".join(data_avail_paras),
        "registration_section": "\n".join(reg_paras),
        "methods": "\n".join(sections["methods"]),
        "results": "\n".join(sections["results"]),
        "other": "\n".join(sections["other"]),
        "excluded": "\n".join(sections["excluded"]),
    }


def _extract_nct_ids(text: str) -> set[str]:
    return {"NCT" + m for m in NCT_RX.findall(text or "")}


def _is_eligible_primary_trial_article(article: dict) -> bool:
    kind = article.get("kind", "")
    if kind and kind not in (
        "research-article",
        "article",
        "brief-report",
        "clinical-trial",
        "original-article",
    ):
        return False
    title = article.get("title", "")
    abstract = article.get("abstract", "")
    methods = article.get("methods", "")
    if CTGOV_EXCLUDE_TITLE_RX.search(title):
        return False
    if CTGOV_EXCLUDE_ABSTRACT_RX.search(abstract):
        return False
    if CTGOV_EXCLUDE_ABSTRACT_RX.search(methods[:1500]):
        return False
    return True


def _collect_own_ncts(article: dict) -> tuple[set[str], bool]:
    if not _is_eligible_primary_trial_article(article):
        return set(), False
    abstract = article.get("abstract", "")
    own: set[str] = set()
    explicit_reg = False
    for field_name in ("metadata", "registration_section"):
        for para in article.get(field_name, "").splitlines():
            found = _extract_nct_ids(para)
            if found and not CTGOV_BACKGROUND_NCT_RX.search(para):
                own.update(found)
                explicit_reg = True
    for para in abstract.splitlines():
        cleaned = re.sub(
            r"^.{0,50}\b(?:Background|Introduction)\b.*?(?=\b(?:Methods|Design|Results|Trial Registration|Registration|Funding)\b)",
            "",
            para,
            flags=re.IGNORECASE,
        )
        found = _extract_nct_ids(cleaned)
        if found and not CTGOV_BACKGROUND_NCT_RX.search(cleaned):
            own.update(found)
            if CTGOV_REG_CONTEXT_RX.search(cleaned):
                explicit_reg = True
    for field_name in ("methods", "other"):
        for para in article.get(field_name, "").splitlines():
            found = _extract_nct_ids(para)
            if not found or CTGOV_BACKGROUND_NCT_RX.search(para):
                continue
            if CTGOV_REG_CONTEXT_RX.search(para):
                own.update(found)
                explicit_reg = True
    return own, explicit_reg


def extract_own_ncts(article: dict) -> tuple[set[str], bool]:
    own, explicit_reg = _collect_own_ncts(article)
    if len(own) != 1:
        return set(), False
    return own, explicit_reg


def _time_windows(text: str) -> set[tuple[int, str]]:
    matches = re.findall(
        r"\b(?:(\d+)[ -]?(day|week|month|year)s?|(day|week|month|year)\s+(\d+))\b",
        (text or "").lower(),
    )
    return {(int(a or d), b or c) for a, b, c, d in matches}


def _endpoint_terms(text: str) -> set[str]:
    norm = (text or "").lower()
    norm = re.sub(r"\bblood\s+pressure\b", "bloodpressure", norm)
    norm = re.sub(r"\boverall\s+survival\b", "survival mortality", norm)
    norm = re.sub(r"\bprogression[- ]free\s+survival\b", "progression survival", norm)
    norm = re.sub(r"\bdisease[- ]free\s+survival\b", "recurrence survival", norm)
    norm = re.sub(r"\bmyocardial\s+infarction\b", "myocardial", norm)
    tokens = set()
    for tok in re.findall(r"[a-z0-9]+", norm):
        tok = ENDPOINT_SYNONYMS.get(tok, tok)
        if len(tok) >= 2 and tok not in ENDPOINT_STOPWORDS and not tok.isdigit():
            tokens.add(tok)
    return tokens


def _p_band(op: str, value: str) -> str | None:
    try:
        p = float(value)
    except ValueError:
        return None
    if not (0.0 <= p <= 1.0):
        return None
    if (op in ("", "=", "<=", "≤") and p < 0.05) or (op == "<" and p <= 0.05):
        return "sig"
    if op in ("", "=", ">=", "≥", ">") and p >= 0.10:
        return "nonsig"
    return None


def _flow_milestone_totals(flow: dict) -> dict[str, int]:
    periods = flow.get("periods") or []
    if len(periods) != 1:
        return {}
    groups = {g["id"] for g in flow.get("groups") or [] if "id" in g}
    totals: dict[str, int] = {}
    for milestone in periods[0].get("milestones") or []:
        mtype = milestone.get("type")
        if mtype not in ("STARTED", "COMPLETED"):
            continue
        rows = milestone.get("achievements") or []
        ids = {a.get("groupId") for a in rows}
        if not rows or len(ids) != len(rows) or (groups and groups != ids):
            continue
        if all(str(a.get("numSubjects", "")).isdigit() for a in rows):
            totals[mtype] = sum(int(a["numSubjects"]) for a in rows)
    return totals


def _flow_started_by_group(flow: dict) -> dict[str, int]:
    periods = flow.get("periods") or []
    if len(periods) != 1:
        return {}
    starts = [m for m in periods[0].get("milestones") or [] if m.get("type") == "STARTED"]
    if len(starts) != 1:
        return {}
    counts = {
        a["groupId"]: int(a["numSubjects"])
        for a in starts[0].get("achievements") or []
        if str(a.get("numSubjects", "")).isdigit()
    }
    groups = flow.get("groups") or []
    if len(groups) < 2 or len(groups) != len(counts):
        return {}
    if any(g.get("id") not in counts for g in groups):
        return {}
    titles = [g.get("title", "") for g in groups]
    if len(set(titles)) != len(groups):
        return {}
    return {g["title"]: counts[g["id"]] for g in groups}


# ============================================================================
# 6. Kaplan-Meier PDF Vector Extraction Helpers (used by audit_ctgov_history_and_km_hr.py)
# ============================================================================

MIN_Y_AXIS_R2 = 0.9995
MIN_X_AXIS_R2 = 0.999
MIN_PLATEAU_LEN_PT = 1.5
MIN_DROP_DY_PT = 0.35

_KM_DASHES = str.maketrans({c: "-" for c in "\u2212\u2013\u2014\u2010\u2011"})
_MIDDOT_DEC = re.compile(r"(?<=\d)\u00b7(?=\d)")

DELAYED_ENTRY_RX = re.compile(
    r"\b(?:delayed\s+entry|left[- ]truncat\w*|landmark\w*|time[- ]dependent|"
    r"time[- ]varying|dynamic\s+risk|immortal\s+time|switch(?:ed|ing)|"
    r"cross(?:ed)?[- ]?over|multi[- ]?state|entering\s+(?:the\s+)?risk\s+set|"
    r"late\s+entry|staggered\s+entry)\b",
    re.IGNORECASE,
)

CUMULATIVE_INCIDENCE_RX = re.compile(
    r"\b(?:cumulative\s+(?:incidence|mortality|risk|event|failure|death|relapse|hazard)|"
    r"incidence\s*\(%\)|1\s*-\s*(?:survival|km)|event\s+rate|probability\s+of\s+(?:death|event|relapse|progression))\b",
    re.IGNORECASE,
)

RISK_HEADER_RX = re.compile(
    r"(?:no\.?|number|patients?|subjects?|participants?)\s+at\s+risk\b|^at\s+risk\b",
    re.IGNORECASE,
)

NON_RISK_ROW_RX = re.compile(
    r"\b(?:censor\w*|events?|deaths?|cumulative|failed|failures?|relaps\w*|"
    r"progress\w*|p[- ]?value|hazard|ratio|median|%|percent|ci|95%|"
    r"survival|rate|se|sd|iqr|time|months?|years?|days?|weeks?)\b",
    re.IGNORECASE,
)

KM_PAGE_HINT_RX = re.compile(
    r"\b(?:kaplan[- ]meier|overall\s+survival|progression[- ]free\s+survival|"
    r"disease[- ]free\s+survival|event[- ]free\s+survival|recurrence[- ]free|"
    r"relapse[- ]free|survival\s+(?:probability|rate|proportion|fraction|%)|"
    r"percent\s+survival|log[- ]?rank)\b",
    re.IGNORECASE,
)

FIG_NUM_RX = re.compile(
    r"\b(?:extended\s+data\s+|supplementary\s+|supp\.?\s*)?fig(?:ure)?\.?\s*(\d+[a-z]?)\b",
    re.IGNORECASE,
)


@dataclass
class AxisCalibration:
    slope: float
    intercept: float
    r2: float
    ticks: list[tuple[float, float]]
    scale_max: float = 1.0

    def to_data(self, coord: float) -> float:
        return self.slope * coord + self.intercept


@dataclass
class RiskRow:
    arm_label: str
    counts: list[int]
    times: list[float]
    y_pdf: float
    raw_line: str


@dataclass
class StepDrop:
    time: float
    x_pdf: float
    s_before: float
    s_after: float
    y_before_pdf: float
    y_after_pdf: float
    prev_plateau_len_pt: float
    next_plateau_len_pt: float
    q: float
    delta_q: float


@dataclass
class LatticeCurve:
    color: tuple[float, float, float]
    dashed: bool
    drops: list[StepDrop]
    plateaus: list[tuple[float, float, float]]
    t_start: float
    t_end: float
    s_start: float
    s_end: float
    raw_n_segments: int
    label: str = ""
    is_ascending: bool = False


@dataclass
class LatticePanel:
    page_num: int
    plot_rect: tuple[float, float, float, float]
    x_cal: AxisCalibration
    y_cal: AxisCalibration
    h_axis_pt: float
    delta_s: float
    curves: list[LatticeCurve] = field(default_factory=list)
    risk_rows: list[RiskRow] = field(default_factory=list)
    panel_text: str = ""
    caption_text: str = ""
    is_cumulative_incidence: bool = False


def _norm_text(text: str) -> str:
    if not text:
        return ""
    s = _MIDDOT_DEC.sub(".", text.translate(_KM_DASHES))
    s = s.replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    return " ".join(s.split())


def _parse_float_token(tok: str) -> float | None:
    s = _norm_text(tok).strip("()[]*,;:% ")
    if not s:
        return None
    s = s.replace(",", "")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return float(s)
    return None


def _norm_arm_name(name: str) -> str:
    s = _norm_text(name).lower()
    s = re.sub(r"\(\s*n\s*=\s*[\d,]+\s*\)", "", s)
    s = re.sub(r"\bn\s*=\s*[\d,]+\b", "", s)
    s = re.sub(r"\b(?:group|arm|cohort|patients?|participants?|subjects?)\b", "", s)
    s = re.sub(r"[^a-z0-9+/\- ]+", " ", s)
    return " ".join(s.split())


def _arm_similarity(a: str, b: str) -> float:
    na, nb = _norm_arm_name(a), _norm_arm_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter = min(len(na), len(nb))
        longer = max(len(na), len(nb))
        if shorter >= 4 and shorter / longer >= 0.45:
            return 0.85
    ta = {t for t in na.split() if len(t) >= 2}
    tb = {t for t in nb.split() if len(t) >= 2}
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def _fit_linear_r2(xs: list[float], ys: list[float]) -> tuple[float, float, float] | None:
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if np.std(x) < 1e-6 or np.std(y) < 1e-9:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope), float(intercept), float(r2)


def _color_key(col: Any) -> tuple[float, float, float]:
    if not col:
        return (0.0, 0.0, 0.0)
    if isinstance(col, (int, float)):
        v = round(float(col), 2)
        return (v, v, v)
    vals = [round(float(c), 2) for c in col]
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    if len(vals) >= 3:
        return (vals[0], vals[1], vals[2])
    return (0.0, 0.0, 0.0)


def _is_dashed(d: dict[str, Any]) -> bool:
    dashes = d.get("dashes")
    if not dashes:
        return False
    s = str(dashes).strip()
    return bool(s and s not in ("[] 0", "[] 0.0", "None"))


def _get_page_spans(page) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text = _norm_text("".join(s.get("text", "") for s in line.get("spans", [])))
            if not line_text:
                continue
            bbox = line["bbox"]
            spans.append(
                {
                    "text": line_text,
                    "x0": float(bbox[0]),
                    "y0": float(bbox[1]),
                    "x1": float(bbox[2]),
                    "y1": float(bbox[3]),
                    "xc": 0.5 * (bbox[0] + bbox[2]),
                    "yc": 0.5 * (bbox[1] + bbox[3]),
                    "kind": "line",
                }
            )
    return spans


def _get_page_words(page) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for x0, y0, x1, y1, text, block_no, line_no, _word_no in page.get_text("words"):
        t = _norm_text(text)
        if not t:
            continue
        words.append(
            {
                "text": t,
                "x0": float(x0),
                "y0": float(y0),
                "x1": float(x1),
                "y1": float(y1),
                "xc": 0.5 * (x0 + x1),
                "yc": 0.5 * (y0 + y1),
                "block": block_no,
                "line": line_no,
            }
        )
    return words


def _extract_orthogonal_segments(
    drawings: list[dict[str, Any]],
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    verts: list[tuple[float, float, float, float]] = []
    horzs: list[tuple[float, float, float, float]] = []
    for d in drawings:
        if d.get("color") is None and d.get("fill") is None:
            continue
        for item in d.get("items", []):
            op = item[0]
            if op == "l":
                p1, p2 = item[1], item[2]
                dx = abs(p2.x - p1.x)
                dy = abs(p2.y - p1.y)
                if dx <= 1.2 and dy >= 45.0:
                    verts.append((0.5 * (p1.x + p2.x), min(p1.y, p2.y), 0.5 * (p1.x + p2.x), max(p1.y, p2.y)))
                elif dy <= 1.2 and dx >= 60.0:
                    horzs.append((min(p1.x, p2.x), 0.5 * (p1.y + p2.y), max(p1.x, p2.x), 0.5 * (p1.y + p2.y)))
            elif op == "re":
                r = item[1]
                if r.width <= 2.0 and r.height >= 45.0:
                    xc = 0.5 * (r.x0 + r.x1)
                    verts.append((xc, r.y0, xc, r.y1))
                elif r.height <= 2.0 and r.width >= 60.0:
                    yc = 0.5 * (r.y0 + r.y1)
                    horzs.append((r.x0, yc, r.x1, yc))
                elif d.get("color") is not None and r.width >= 60.0 and r.height >= 45.0:
                    verts.append((r.x0, r.y0, r.x0, r.y1))
                    horzs.append((r.x0, r.y1, r.x1, r.y1))
    return verts, horzs


def _find_axis_boxes(
    drawings: list[dict[str, Any]],
) -> list[tuple[float, float, float, float]]:
    verts, horzs = _extract_orthogonal_segments(drawings)
    candidates: list[tuple[float, float, float, float]] = []
    for vx, vy0, _, vy1 in verts:
        for hx0, hy, hx1, _ in horzs:
            if abs(vx - hx0) <= 10.0 and abs(vy1 - hy) <= 10.0:
                if (hx1 - vx) >= 60.0 and (hy - vy0) >= 45.0:
                    candidates.append((min(vx, hx0), vy0, hx1, max(vy1, hy)))
    candidates.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    unique: list[tuple[float, float, float, float]] = []
    for c in candidates:
        dup = False
        for u in unique:
            ix0 = max(c[0], u[0])
            iy0 = max(c[1], u[1])
            ix1 = min(c[2], u[2])
            iy1 = min(c[3], u[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                area_c = (c[2] - c[0]) * (c[3] - c[1])
                area_u = (u[2] - u[0]) * (u[3] - u[1])
                if inter / (area_c + area_u - inter) > 0.80:
                    dup = True
                    break
        if not dup:
            unique.append(c)
    return unique


def _calibrate_y_axis(
    words: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    min_r2: float = 0.999,
) -> AxisCalibration | None:
    x0, y0, x1, y1 = plot_rect
    cand: list[tuple[float, float, float]] = []
    for w in words:
        if x0 - 45.0 <= w["x1"] <= x0 + 4.0 and y0 - 12.0 <= w["yc"] <= y1 + 12.0:
            v = _parse_float_token(w["text"])
            if v is not None and 0.0 <= v <= 100.0 + 1e-6:
                cand.append((w["yc"], v, abs(x0 - w["x1"])))
    if len(cand) < 3:
        return None
    cand.sort(key=lambda t: t[0])
    by_y: list[tuple[float, float, float]] = []
    for yc, v, dist in cand:
        if by_y and abs(yc - by_y[-1][0]) < 4.5:
            if dist < by_y[-1][2]:
                by_y[-1] = (yc, v, dist)
        else:
            by_y.append((yc, v, dist))
    if len(by_y) < 3:
        return None
    dists = sorted(d for _, _, d in by_y)
    med_d = dists[len(dists) // 2]
    aligned = [(yc, v) for yc, v, d in by_y if abs(d - med_d) <= 12.0]
    pts = aligned if len(aligned) >= 3 else [(yc, v) for yc, v, _ in by_y]

    best_seq: list[tuple[float, float]] = []
    n = len(pts)
    dp: list[list[tuple[float, float]]] = [[pts[i]] for i in range(n)]
    for i in range(n):
        for j in range(i):
            if pts[j][1] > pts[i][1] + 1e-6 and len(dp[j]) + 1 > len(dp[i]):
                dp[i] = dp[j] + [pts[i]]
        if len(dp[i]) > len(best_seq):
            best_seq = dp[i]
    if len(best_seq) < 3:
        return None
    max_v = max(v for _, v in best_seq)
    min_v = min(v for _, v in best_seq)
    if 0.4 <= max_v <= 1.05 and min_v >= -0.05:
        scale_max = 1.0
    elif 40.0 <= max_v <= 105.0 and min_v >= -1.0:
        scale_max = 100.0
    else:
        return None
    fit = _fit_linear_r2([yc for yc, _ in best_seq], [v / scale_max for _, v in best_seq])
    if fit is None:
        return None
    slope, intercept, r2 = fit
    if slope >= 0 or r2 < min_r2:
        return None
    return AxisCalibration(
        slope=slope,
        intercept=intercept,
        r2=r2,
        ticks=[(yc, v / scale_max) for yc, v in best_seq],
        scale_max=scale_max,
    )


def _calibrate_x_axis(
    words: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    min_r2: float = 0.999,
) -> AxisCalibration | None:
    x0, y0, x1, y1 = plot_rect
    cand: list[dict[str, Any]] = []
    for w in words:
        if x0 - 14.0 <= w["xc"] <= x1 + 16.0 and y1 - 2.0 <= w["y0"] <= y1 + 26.0:
            v = _parse_float_token(w["text"])
            if v is not None and v >= 0.0:
                cand.append({"xc": w["xc"], "yc": w["yc"], "val": v})
    if len(cand) < 3:
        return None
    cand.sort(key=lambda c: c["yc"])
    rows: list[list[dict[str, Any]]] = []
    for c in cand:
        if rows and abs(c["yc"] - rows[-1][0]["yc"]) <= 4.5:
            rows[-1].append(c)
        else:
            rows.append([c])
    for row in rows:
        row.sort(key=lambda c: c["xc"])
        seq: list[tuple[float, float]] = []
        for c in row:
            if not seq or (c["xc"] > seq[-1][0] + 4.0 and c["val"] > seq[-1][1] + 1e-6):
                seq.append((c["xc"], c["val"]))
        if len(seq) < 3:
            continue
        fit = _fit_linear_r2([xc for xc, _ in seq], [v for _, v in seq])
        if fit is None:
            continue
        slope, intercept, r2 = fit
        if slope > 0 and r2 >= min_r2:
            return AxisCalibration(
                slope=slope, intercept=intercept, r2=r2, ticks=seq, scale_max=1.0
            )
    return None


def _extract_risk_table_for_panel(
    words: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    x_cal: AxisCalibration,
    all_plot_rects: list[tuple[float, float, float, float]],
) -> list[RiskRow]:
    px0, py0, px1, py1 = plot_rect
    left_bound = px0 - 150.0
    right_bound = px1 + 22.0
    for other in all_plot_rects:
        if other == plot_rect:
            continue
        if abs(other[1] - py0) < 120.0:
            if other[2] < px0:
                left_bound = max(left_bound, other[2] + 5.0)
            if other[0] > px1:
                right_bound = min(right_bound, other[0] - 5.0)
    bottom_bound = py1 + 200.0
    for other in all_plot_rects:
        if other == plot_rect:
            continue
        if other[1] > py1 + 10.0 and not (other[2] < px0 or other[0] > px1):
            bottom_bound = min(bottom_bound, other[1] - 12.0)

    header_y: float | None = None
    for sp in spans:
        if (
            py1 + 4.0 <= sp["y0"] <= bottom_bound
            and left_bound <= sp["x0"] <= px0 + 80.0
            and RISK_HEADER_RX.search(sp["text"])
        ):
            header_y = sp["yc"]
            break
    if header_y is None:
        return []
    ticks = x_cal.ticks
    if len(ticks) < 3:
        return []
    tick_xs = [tx for tx, _ in ticks]
    tick_ts = [tv for _, tv in ticks]
    spacings = [tick_xs[i + 1] - tick_xs[i] for i in range(len(tick_xs) - 1) if tick_xs[i + 1] > tick_xs[i]]
    if not spacings:
        return []
    align_tol = min(14.0, 0.38 * min(spacings))
    table_words = [
        w
        for w in words
        if header_y - 3.0 <= w["yc"] <= min(bottom_bound, header_y + 130.0)
        and left_bound <= w["x0"]
        and w["x1"] <= right_bound
    ]
    if not table_words:
        return []
    table_words.sort(key=lambda w: (w["yc"], w["x0"]))
    visual_rows: list[list[dict[str, Any]]] = []
    for w in table_words:
        if visual_rows and abs(w["yc"] - visual_rows[-1][0]["yc"]) <= 4.5:
            visual_rows[-1].append(w)
        else:
            visual_rows.append([w])

    risk_rows: list[RiskRow] = []
    prev_row_y = header_y
    for row_words in visual_rows:
        row_words.sort(key=lambda w: w["x0"])
        row_y = float(np.mean([w["yc"] for w in row_words]))
        if row_y - prev_row_y > 24.0 and risk_rows:
            break
        raw_line = " ".join(w["text"] for w in row_words)
        is_header_line = bool(RISK_HEADER_RX.search(raw_line)) and abs(row_y - header_y) <= 5.0
        if re.match(r"^(?:fig(?:ure)?\.?\s*\d+|abbreviations?:|note:|data\s+are)", raw_line, re.IGNORECASE):
            if risk_rows:
                break
            continue
        matched: dict[int, tuple[int, float]] = {}
        label_words: list[str] = []
        first_tick_x = tick_xs[0]
        for w in row_words:
            txt = w["text"].strip()
            if txt.startswith("(") and txt.endswith(")"):
                continue
            if w["x1"] < first_tick_x - align_tol:
                label_words.append(txt)
                continue
            lead_m = re.match(r"^(\d{1,3}(?:,\d{3})+|\d+)(?:\(\d+\))?$", txt)
            if not lead_m:
                if w["xc"] < first_tick_x:
                    label_words.append(txt)
                continue
            val = int(lead_m.group(1).replace(",", ""))
            best_idx = min(range(len(tick_xs)), key=lambda i: abs(w["xc"] - tick_xs[i]))
            dx = abs(w["xc"] - tick_xs[best_idx])
            if dx <= align_tol:
                if best_idx not in matched or dx < matched[best_idx][1]:
                    matched[best_idx] = (val, dx)
        if len(matched) < 3:
            if not is_header_line and risk_rows and len(raw_line) > 55:
                break
            continue
        arm_label = " ".join(label_words).strip(" :")
        if is_header_line:
            arm_label = RISK_HEADER_RX.sub("", arm_label).strip(" :")
        if arm_label and NON_RISK_ROW_RX.search(arm_label):
            prev_row_y = row_y
            continue
        ordered_idx = sorted(matched.keys())
        times = [float(tick_ts[i]) for i in ordered_idx]
        counts = [int(matched[i][0]) for i in ordered_idx]
        if counts[0] == 0 and counts[-1] > 0:
            prev_row_y = row_y
            continue
        risk_rows.append(
            RiskRow(
                arm_label=arm_label or f"Arm {len(risk_rows) + 1}",
                counts=counts,
                times=times,
                y_pdf=row_y,
                raw_line=raw_line,
            )
        )
        prev_row_y = row_y
    return risk_rows


def _clean_tick_excursions(
    pts: list[tuple[float, float]],
    x_tol: float = 1.2,
    y_tol: float = 0.45,
) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return list(pts)
    cleaned: list[tuple[float, float]] = []
    i = 0
    n = len(pts)
    while i < n:
        p = pts[i]
        jumped = False
        max_k = min(n - 1, i + 8)
        for k in range(max_k, i + 1, -1):
            pk = pts[k]
            if abs(pk[1] - p[1]) <= y_tol and abs(pk[0] - p[0]) <= x_tol:
                max_dx = max(abs(pts[m][0] - p[0]) for m in range(i + 1, k))
                max_dy = max(abs(pts[m][1] - p[1]) for m in range(i + 1, k))
                if max_dx <= 4.5 and max_dy > y_tol:
                    cleaned.append(p)
                    i = k + 1
                    jumped = True
                    break
        if not jumped:
            if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-4:
                cleaned.append(p)
            i += 1
    return cleaned


def extract_plateaus_and_drops(
    pts: list[tuple[float, float]],
    x_cal: AxisCalibration,
    y_cal: AxisCalibration,
    h_axis_pt: float,
    min_plateau_len_pt: float = MIN_PLATEAU_LEN_PT,
    min_drop_dy_pt: float = MIN_DROP_DY_PT,
) -> tuple[list[tuple[float, float, float]], list[StepDrop], int, int]:
    if len(pts) < 3:
        return [], [], 0, 0
    work = list(pts)
    if work[0][0] > work[-1][0] + 5.0:
        work.reverse()
    work = _clean_tick_excursions(work)
    if len(work) < 3:
        return [], [], 0, 0

    primitives: list[tuple[str, float, float, float]] = []
    down_count = 0
    up_count = 0
    for i in range(len(work) - 1):
        x0, y0 = work[i]
        x1, y1 = work[i + 1]
        dx, dy = x1 - x0, y1 - y0
        if abs(dy) <= 0.45 and dx > 0.05:
            y_avg = 0.5 * (y0 + y1)
            if (
                primitives
                and primitives[-1][0] == "H"
                and abs(primitives[-1][3] - y_avg) <= 0.45
                and abs(x0 - primitives[-1][2]) <= 1.2
            ):
                prev = primitives[-1]
                primitives[-1] = ("H", prev[1], max(prev[2], x1), 0.5 * (prev[3] + y_avg))
            else:
                primitives.append(("H", x0, x1, y_avg))
        elif abs(dx) <= 1.0 and abs(dy) > 0.15:
            x_avg = 0.5 * (x0 + x1)
            if primitives and primitives[-1][0] == "V" and abs(primitives[-1][1] - x_avg) <= 1.0:
                prev = primitives[-1]
                primitives[-1] = ("V", 0.5 * (prev[1] + x_avg), prev[2], y1)
            else:
                primitives.append(("V", x_avg, y0, y1))

    compacted: list[tuple[str, float, float, float]] = []
    for prim in primitives:
        if prim[0] == "V" and abs(prim[3] - prim[2]) <= 0.45:
            continue
        if (
            prim[0] == "H"
            and compacted
            and compacted[-1][0] == "H"
            and abs(compacted[-1][3] - prim[3]) <= 0.45
            and abs(prim[1] - compacted[-1][2]) <= 1.5
        ):
            prev = compacted[-1]
            compacted[-1] = ("H", prev[1], max(prev[2], prim[2]), 0.5 * (prev[3] + prim[3]))
        else:
            compacted.append(prim)

    for prim in compacted:
        if prim[0] == "V":
            dy = prim[3] - prim[2]
            if dy > min_drop_dy_pt:
                down_count += 1
            elif dy < -min_drop_dy_pt:
                up_count += 1

    plateaus = [
        (p[1], p[2], p[3])
        for p in compacted
        if p[0] == "H" and (p[2] - p[1]) >= min_plateau_len_pt
    ]
    delta_s = max(0.0025, 0.35 / max(h_axis_pt, 1.0))
    drops: list[StepDrop] = []
    for idx in range(1, len(compacted) - 1):
        cur = compacted[idx]
        if cur[0] != "V":
            continue
        prev_p, next_p = compacted[idx - 1], compacted[idx + 1]
        if prev_p[0] != "H" or next_p[0] != "H":
            continue
        prev_len, next_len = prev_p[2] - prev_p[1], next_p[2] - next_p[1]
        if prev_len < min_plateau_len_pt or next_len < min_plateau_len_pt:
            continue
        if abs(prev_p[2] - cur[1]) > 1.2 or abs(next_p[1] - cur[1]) > 1.2:
            continue
        y_before, y_after = prev_p[3], next_p[3]
        if y_after - y_before <= min_drop_dy_pt:
            continue
        s_before_raw = y_cal.to_data(y_before)
        s_after_raw = y_cal.to_data(y_after)
        if s_before_raw <= 0.02 or s_before_raw > 1.03 or s_after_raw < -0.03:
            continue
        s_before = min(1.0, max(0.0, s_before_raw))
        s_after = min(1.0, max(0.0, s_after_raw))
        if s_after >= s_before - 1e-6:
            continue
        q = 1.0 - (s_after / s_before)
        delta_q = (delta_s / s_before) + (delta_s * s_after / (s_before * s_before))
        t_drop = max(0.0, float(x_cal.to_data(cur[1])))
        drops.append(
            StepDrop(
                time=t_drop,
                x_pdf=float(cur[1]),
                s_before=float(s_before),
                s_after=float(s_after),
                y_before_pdf=float(y_before),
                y_after_pdf=float(y_after),
                prev_plateau_len_pt=float(prev_len),
                next_plateau_len_pt=float(next_len),
                q=float(q),
                delta_q=float(delta_q),
            )
        )
    return plateaus, drops, down_count, up_count


def _split_subpaths(line_items: list[tuple[Any, ...]]) -> list[list[tuple[float, float]]]:
    if not line_items:
        return []
    subpaths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = [
        (float(line_items[0][1].x), float(line_items[0][1].y)),
        (float(line_items[0][2].x), float(line_items[0][2].y)),
    ]
    for _, p1, p2 in line_items[1:]:
        p1t = (float(p1.x), float(p1.y))
        p2t = (float(p2.x), float(p2.y))
        if math.hypot(p1t[0] - cur[-1][0], p1t[1] - cur[-1][1]) <= 1.5:
            cur.append(p2t)
        else:
            subpaths.append(cur)
            cur = [p1t, p2t]
    subpaths.append(cur)
    return subpaths


def _extract_lattice_curves_in_panel(
    drawings: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    x_cal: AxisCalibration,
    y_cal: AxisCalibration,
    h_axis_pt: float,
) -> list[LatticeCurve]:
    px0, py0, px1, py1 = plot_rect
    pad = 6.0
    raw_polylines: list[tuple[tuple[float, float, float], bool, list[tuple[float, float]], int]] = []
    fragments_by_style: dict[
        tuple[tuple[float, float, float], bool], list[tuple[tuple[float, float], tuple[float, float]]]
    ] = {}

    for d in drawings:
        if d.get("color") is None or d.get("fill") is not None:
            continue
        r = d["rect"]
        if r.x1 < px0 - pad or r.x0 > px1 + pad or r.y1 < py0 - pad or r.y0 > py1 + pad:
            continue
        if r.width <= 1.5 and abs(r.x0 - px0) <= 2.5:
            continue
        if r.height <= 1.5 and abs(r.y0 - py1) <= 2.5:
            continue
        line_items = [it for it in d.get("items", []) if it[0] == "l"]
        if not line_items:
            continue
        col = _color_key(d.get("color"))
        dashed = _is_dashed(d)
        for sp in _split_subpaths(line_items):
            n_segs = len(sp) - 1
            if n_segs >= 4:
                if (
                    n_segs >= 5
                    and math.hypot(sp[-1][0] - sp[0][0], sp[-1][1] - sp[0][1]) <= 1.5
                    and abs(sp[-1][0] - sp[-2][0]) > 5.0
                    and abs(sp[-1][1] - sp[-2][1]) > 5.0
                ):
                    sp = sp[:-1]
                    n_segs -= 1
                ortho = sum(
                    1
                    for i in range(len(sp) - 1)
                    if abs(sp[i + 1][0] - sp[i][0]) <= 1.0 or abs(sp[i + 1][1] - sp[i][1]) <= 1.0
                )
                if n_segs > 0 and ortho / n_segs >= 0.80:
                    raw_polylines.append((col, dashed, sp, n_segs))
            else:
                for i in range(len(sp) - 1):
                    p1t, p2t = sp[i], sp[i + 1]
                    dx, dy = abs(p2t[0] - p1t[0]), abs(p2t[1] - p1t[1])
                    if dx > 1.0 and dy > 1.0:
                        continue
                    if dx <= 0.8 and dy <= 0.35:
                        continue
                    if dy <= 0.8 and dx < MIN_PLATEAU_LEN_PT:
                        continue
                    if px0 - 3 <= min(p1t[0], p2t[0]) and max(p1t[0], p2t[0]) <= px1 + 3:
                        if py0 - 3 <= min(p1t[1], p2t[1]) and max(p1t[1], p2t[1]) <= py1 + 3:
                            fragments_by_style.setdefault((col, dashed), []).append((p1t, p2t))

    for (col, dashed), segs in fragments_by_style.items():
        if len(segs) < 5:
            continue
        horiz_pts = [
            pt
            for a, b in segs
            if abs(b[1] - a[1]) <= 0.8 and abs(b[0] - a[0]) >= MIN_PLATEAU_LEN_PT
            for pt in (a, b)
        ]
        filtered_segs = []
        for a, b in segs:
            if abs(b[0] - a[0]) <= 0.8:
                has_a = any(math.hypot(a[0] - hp[0], a[1] - hp[1]) <= 1.6 for hp in horiz_pts)
                has_b = any(math.hypot(b[0] - hp[0], b[1] - hp[1]) <= 1.6 for hp in horiz_pts)
                if not (has_a and has_b):
                    continue
            filtered_segs.append((a, b))
        used = [False] * len(filtered_segs)
        for start_idx in sorted(
            range(len(filtered_segs)), key=lambda i: min(filtered_segs[i][0][0], filtered_segs[i][1][0])
        ):
            if used[start_idx]:
                continue
            a, b = filtered_segs[start_idx]
            if a[0] > b[0]:
                a, b = b, a
            chain = [a, b]
            used[start_idx] = True
            n_seg = 1
            while True:
                tail = chain[-1]
                best_j, best_next, best_dist = None, None, 1.6
                for j, (u, v) in enumerate(filtered_segs):
                    if used[j]:
                        continue
                    du = math.hypot(u[0] - tail[0], u[1] - tail[1])
                    dv = math.hypot(v[0] - tail[0], v[1] - tail[1])
                    if du < best_dist and v[0] >= tail[0] - 0.8:
                        best_dist, best_j, best_next = du, j, v
                    if dv < best_dist and u[0] >= tail[0] - 0.8:
                        best_dist, best_j, best_next = dv, j, u
                if best_j is None or best_next is None:
                    break
                used[best_j] = True
                chain.append(best_next)
                n_seg += 1
            if n_seg >= 5:
                raw_polylines.append((col, dashed, chain, n_seg))

    curves: list[LatticeCurve] = []
    for col, dashed, pts, n_seg in raw_polylines:
        if pts[0][0] > pts[-1][0] + 5.0:
            pts = list(reversed(pts))
        if (pts[-1][0] - pts[0][0]) < 0.20 * (px1 - px0):
            continue
        plateaus, drops, down_cnt, up_cnt = extract_plateaus_and_drops(
            pts, x_cal, y_cal, h_axis_pt
        )
        if not plateaus:
            continue
        s_start = y_cal.to_data(plateaus[0][2])
        s_end = y_cal.to_data(plateaus[-1][2])
        t_start = max(0.0, float(x_cal.to_data(plateaus[0][0])))
        t_end = max(0.0, float(x_cal.to_data(plateaus[-1][1])))
        is_survival = (
            0.80 <= s_start <= 1.05
            and down_cnt >= 2
            and up_cnt <= max(1, int(0.05 * (down_cnt + up_cnt)))
        )
        is_cuminc = (
            -0.05 <= s_start <= 0.15
            and up_cnt >= 2
            and down_cnt <= max(1, int(0.05 * (down_cnt + up_cnt)))
        )
        if not (is_survival or is_cuminc):
            continue
        curves.append(
            LatticeCurve(
                color=col,
                dashed=dashed,
                drops=drops if is_survival else [],
                plateaus=plateaus,
                t_start=t_start,
                t_end=t_end,
                s_start=min(1.0, max(0.0, float(s_start))),
                s_end=min(1.0, max(0.0, float(s_end))),
                raw_n_segments=n_seg,
                is_ascending=is_cuminc,
            )
        )

    solid_colors = {c.color for c in curves if not c.dashed}
    filtered: list[LatticeCurve] = []
    for c in curves:
        if c.dashed and c.color in solid_colors:
            if len([x for x in curves if x.dashed and x.color == c.color]) >= 2:
                continue
        filtered.append(c)
    return filtered


def _match_lattice_legend_labels(
    drawings: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    curves: list[LatticeCurve],
) -> None:
    px0, py0, px1, py1 = plot_rect
    swatches: list[tuple[tuple[float, float, float], bool, tuple[float, float, float, float]]] = []
    for d in drawings:
        col = d.get("color") or d.get("fill")
        if col is None:
            continue
        r = d["rect"]
        if not (px0 - 20 <= r.x0 <= px1 + 160 and py0 - 35 <= r.y0 <= py1 + 15):
            continue
        if 4.0 <= r.width <= 36.0 and r.height <= 8.0:
            swatches.append((_color_key(col), _is_dashed(d), (r.x0, r.y0, r.x1, r.y1)))
    if not swatches:
        return
    for curve in curves:
        best_label = ""
        best_dist = 1e9
        for scol, sdash, (sx0, sy0, sx1, sy1) in swatches:
            cdist = math.sqrt(sum((a - b) ** 2 for a, b in zip(curve.color, scol)))
            if cdist > 0.12:
                continue
            if curve.dashed != sdash and any(
                c2 is not curve
                and math.sqrt(sum((a - b) ** 2 for a, b in zip(c2.color, scol))) <= 0.12
                for c2 in curves
            ):
                continue
            syc = 0.5 * (sy0 + sy1)
            for sp in spans:
                if abs(sp["yc"] - syc) <= 6.5 and sx1 - 1.0 <= sp["x0"] <= sx1 + 32.0:
                    txt = sp["text"].strip()
                    if not txt or _parse_float_token(txt) is not None:
                        continue
                    dist = abs(sp["x0"] - sx1) + abs(sp["yc"] - syc)
                    if dist < best_dist:
                        best_dist = dist
                        best_label = txt
        if best_label:
            curve.label = best_label


def _y_axis_starts_at_zero(
    y_cal: AxisCalibration, plot_rect: tuple[float, float, float, float]
) -> bool:
    if not y_cal.ticks:
        return False
    min_tick = min(v for _, v in y_cal.ticks)
    max_tick = max(v for _, v in y_cal.ticks)
    if min_tick > 0.005 or max_tick < 0.90:
        return False
    y_bottom_val = y_cal.to_data(plot_rect[3])
    return not (y_bottom_val > 0.02 or y_bottom_val < -0.10)


def _extract_lattice_panels_from_page(
    page,
    page_num: int,
    xml_caps_by_num: dict[str, str],
    xml_all_caps: list[str],
) -> list[LatticePanel]:
    page_text = _norm_text(page.get_text())
    if not (RISK_HEADER_RX.search(page_text) or KM_PAGE_HINT_RX.search(page_text)):
        return []
    drawings = page.get_drawings()
    if len(drawings) < 2:
        return []
    axis_boxes = _find_axis_boxes(drawings)
    if not axis_boxes:
        return []
    words = _get_page_words(page)
    spans = _get_page_spans(page)

    cap_parts = [
        sp["text"]
        for sp in spans
        if re.match(
            r"^(?:fig(?:ure)?\.?\s*\d+|extended\s+data\s+fig|supplementary\s+fig)",
            sp["text"],
            re.IGNORECASE,
        )
    ]
    page_caption = " ".join(cap_parts)
    matched_xml_caps: list[str] = []
    for m in FIG_NUM_RX.finditer(page_text):
        key = m.group(1).lower()
        if key in xml_caps_by_num and xml_caps_by_num[key] not in matched_xml_caps:
            matched_xml_caps.append(xml_caps_by_num[key])
    if not matched_xml_caps and not page_caption and xml_all_caps:
        matched_xml_caps = xml_all_caps
    full_caption = _norm_text(f"{page_caption} {' '.join(matched_xml_caps)}")

    calibrated = []
    for box in axis_boxes:
        y_cal = _calibrate_y_axis(words, box, min_r2=MIN_Y_AXIS_R2)
        if y_cal is None or not _y_axis_starts_at_zero(y_cal, box):
            continue
        x_cal = _calibrate_x_axis(words, box, min_r2=MIN_X_AXIS_R2)
        if x_cal is None:
            continue
        h_axis_pt = 1.0 / abs(y_cal.slope)
        if h_axis_pt < 45.0:
            continue
        calibrated.append((box, x_cal, y_cal, h_axis_pt))

    cal_rects = [b for b, _, _, _ in calibrated]
    panels: list[LatticePanel] = []
    for box, x_cal, y_cal, h_axis_pt in calibrated:
        curves = _extract_lattice_curves_in_panel(drawings, box, x_cal, y_cal, h_axis_pt)
        if not curves:
            continue
        _match_lattice_legend_labels(drawings, spans, box, curves)
        risk_rows = _extract_risk_table_for_panel(words, spans, box, x_cal, cal_rects)
        px0, py0, px1, py1 = box
        p_spans = [
            sp["text"]
            for sp in spans
            if px0 - 75.0 <= sp["xc"] <= px1 + 120.0 and py0 - 40.0 <= sp["yc"] <= py1 + 60.0
        ]
        panel_text = _norm_text(" ".join(p_spans))
        y_axis_region_text = " ".join(
            sp["text"]
            for sp in spans
            if px0 - 80.0 <= sp["x1"] <= px0 + 10.0 and py0 - 20.0 <= sp["yc"] <= py1 + 20.0
        )
        is_cuminc = bool(
            CUMULATIVE_INCIDENCE_RX.search(y_axis_region_text)
            or all(c.is_ascending for c in curves)
        )
        combined_caption = _norm_text(f"{full_caption} {page_text if not full_caption else ''}")
        delta_s = max(0.0025, 0.35 / h_axis_pt)
        panels.append(
            LatticePanel(
                page_num=page_num,
                plot_rect=box,
                x_cal=x_cal,
                y_cal=y_cal,
                h_axis_pt=h_axis_pt,
                delta_s=delta_s,
                curves=curves,
                risk_rows=risk_rows,
                panel_text=panel_text,
                caption_text=combined_caption,
                is_cumulative_incidence=is_cuminc,
            )
        )
    return panels


def _match_lattice_curves_to_risk_rows(
    curves: list[LatticeCurve], risk_rows: list[RiskRow]
) -> list[tuple[LatticeCurve, RiskRow]] | None:
    if len(curves) == 1 and len(risk_rows) == 1:
        return [(curves[0], risk_rows[0])]
    if len(curves) != len(risk_rows) or not curves:
        return None
    pairs: list[tuple[LatticeCurve, RiskRow]] = []
    used: set[int] = set()
    for c in curves:
        if not c.label:
            return None
        best_i = None
        best_sim = 0.0
        for i, rr in enumerate(risk_rows):
            if i in used:
                continue
            sim = _arm_similarity(c.label, rr.arm_label)
            if sim > best_sim:
                best_sim = sim
                best_i = i
        if best_i is None or best_sim < 0.55:
            return None
        used.add(best_i)
        pairs.append((c, risk_rows[best_i]))
    return pairs
