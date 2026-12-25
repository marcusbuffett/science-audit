"""Pillar 1 (batch_v11): Automated Source-Data-vs-Published-Figure & P-Value Contradiction Detector.

Extracts calibrated vector plots (axes, bars, error bars, scatter dots, and significance
brackets/annotations) from published PDFs via PyMuPDF, matches them to deposited
Source Data Excel workbooks (.xlsx) and JATS XML figure captions, and emits
high-precision, mathematically verified contradictions:

- fig_vs_sd_phantom_significance
- fig_vs_sd_sd_sem_or_bar_mismatch
- fig_vs_sd_sample_count_mismatch
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import openpyxl
import pymupdf
from defusedxml import ElementTree as ET
from openpyxl.utils import get_column_letter
from scipy import stats

from ._pdf_safe import disable_struct_tree, page_stream_safe, shrink_store

LOG = logging.getLogger(__name__)

MODULE = "figure_vs_sourcedata_v11"
V11_RULES = {
    "fig_vs_sd_phantom_significance",
    "fig_vs_sd_sd_sem_or_bar_mismatch",
    "fig_vs_sd_sample_count_mismatch",
}

MAX_PDF_PAGES = 60
MAX_PAGE_DRAWINGS = 80_000
MAX_SHEETS = 64
MAX_ROWS = 2000
MAX_COLS = 64

MIN_AXIS_R2 = 0.999
MIN_AXIS_TICKS = 3

SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
MINUS_TRANS = str.maketrans({"−": "-", "–": "-", "—": "-", "﹣": "-", "－": "-"})

SUMMARY_LABEL_RX = re.compile(
    r"(?:^|[^a-z0-9])(?:mean|means|average|avg|ave|sd|s\.d\.?|stdev|std\.?(?:\s*dev\.?)?|"
    r"st\.?\s*dev\.?|sem|s\.e\.m\.?|se|s\.e\.?|error|err|median|iqr|min|max|"
    r"total|sum|count|n|p[ _-]?val(?:ue)?s?|padj|q[ _-]?val|ci|95%\s*ci|"
    r"cv|rsd|variance|var)(?=$|[^a-z0-9])",
    re.IGNORECASE,
)

INDEX_LABEL_RX = re.compile(
    r"^(?:id|index|no\.?|#|sample(?:\s*(?:id|no\.?|#))?|replicate(?:\s*(?:id|no\.?|#))?|"
    r"rep\.?\s*\d*|set\s*\d*|exp\.?\s*\d*|mouse|mice|animal|subject|patient|donor|"
    r"cell|well|trial|repeat|run|n\s*=\s*\d*)$",
    re.IGNORECASE,
)

REPLICATE_COL_RX = re.compile(
    r"^(?:rep(?:licate)?\s*\d+|set\s*\d+|exp(?:eriment)?\s*\d+|sample\s*\d+|"
    r"n\s*=?\s*\d+|mouse\s*\d+|animal\s*\d+|donor\s*\d+|trial\s*\d+|#\d+|r\d+)$",
    re.IGNORECASE,
)

SUMMARY_FORMULA_RX = re.compile(
    r"^=\s*(?:AVERAGE|STDEV(?:\.[SP])?|STDDEV|VAR(?:\.[SP])?|MEDIAN|SUM|COUNT|TTEST|T\.TEST|MIN|MAX)\s*\(",
    re.IGNORECASE,
)

PANEL_ID_PATTERNS = [
    # Extended Data Fig. 3a / EDF 3a / ED Fig 3a
    re.compile(
        r"\b(?:extended\s*data\s*fig(?:ure)?s?\.?|ext\.?\s*data\s*fig(?:ure)?\.?|"
        r"ed\s*fig(?:ure)?\.?|edf)\s*(\d+)\s*([a-z])?(?![a-z0-9])",
        re.IGNORECASE,
    ),
    # Supplementary Fig. 2b / Supp Fig 2b / Fig. S2b / SFig 2b / Figure S2b
    re.compile(
        r"\b(?:supp(?:lementary|l)?\.?\s*fig(?:ure)?s?\.?\s*s?|s\s*fig(?:ure)?\.?\s*|"
        r"fig(?:ure)?s?\.?\s*s)\s*(\d+)\s*([a-z])?(?![a-z0-9])",
        re.IGNORECASE,
    ),
    # Main Fig. 1b / Figure 2c / Fig1E
    re.compile(
        r"\bfig(?:ure)?s?\.?\s*(\d+)\s*([a-z])?(?![a-z0-9])",
        re.IGNORECASE,
    ),
]

SUBPANEL_ONLY_RX = re.compile(
    r"^(?:panel\s+)?([a-z])(?:\s*[:.)\-]|$)",
    re.IGNORECASE,
)

EXACT_P_RX = re.compile(
    r"(?:^|[\s(,;:])(?:p|P)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:\s*[×xX*]\s*10\s*\^?\s*[-−–+]?\s*\d+|\s*[eE]\s*[-−–+]?\s*\d+)?)"
)

INEQ_P_RX = re.compile(
    r"(?:^|[\s(,;:])(?:p|P)\s*(<|≤|<=|>|≥|>=)\s*([0-9]+(?:\.[0-9]+)?(?:\s*[×xX*]\s*10\s*\^?\s*[-−–+]?\s*\d+|\s*[eE]\s*[-−–+]?\s*\d+)?)"
)

STARS_RX = re.compile(r"^[\*∗﹡＊]{1,4}$")
NS_RX = re.compile(r"^(?:ns|n\.s\.?)$", re.IGNORECASE)

SD_CLAIM_RX = re.compile(
    r"(?:mean\s*(?:±|\+/-|\+\s*/\s*-|and)\s*(?:s\.?d\.?|standard\s+deviations?)\b|"
    r"error\s+bars?\s+(?:represent|indicate|show|denote|are|correspond\s+to)\s+(?:the\s+)?(?:±\s*)?(?:s\.?d\.?|standard\s+deviations?)\b|"
    r"bars?\s+show\s+mean\s*(?:±|\+/-)\s*(?:s\.?d\.?|standard\s+deviations?)\b|"
    r"data\s+(?:are|shown\s+as)\s+(?:the\s+)?means?\s*(?:±|\+/-)\s*(?:s\.?d\.?|standard\s+deviations?)\b)",
    re.IGNORECASE,
)

SEM_CLAIM_RX = re.compile(
    r"(?:mean\s*(?:±|\+/-|\+\s*/\s*-|and)\s*(?:s\.?e\.?m\.?|standard\s+errors?(?:\s+of\s+the\s+mean)?)\b|"
    r"error\s+bars?\s+(?:represent|indicate|show|denote|are|correspond\s+to)\s+(?:the\s+)?(?:±\s*)?(?:s\.?e\.?m\.?|standard\s+errors?(?:\s+of\s+the\s+mean)?)\b|"
    r"bars?\s+show\s+mean\s*(?:±|\+/-)\s*(?:s\.?e\.?m\.?|standard\s+errors?)\b|"
    r"data\s+(?:are|shown\s+as)\s+(?:the\s+)?means?\s*(?:±|\+/-)\s*(?:s\.?e\.?m\.?|standard\s+errors?)\b)",
    re.IGNORECASE,
)

OTHER_ERR_CLAIM_RX = re.compile(
    r"(?:95%\s*(?:ci|confidence\s+interval)|interquartile\s+range|\biqr\b|min(?:imum)?\s+to\s+max|median\s+and\s+(?:iqr|range)|box[- ]and[- ]whisker)",
    re.IGNORECASE,
)

ONE_SIDED_RX = re.compile(r"\bone[- ](?:sided|tailed)\b", re.IGNORECASE)
TECH_REP_RX = re.compile(
    r"\b(?:technical\s+replicates?|triplicates?\s+averaged|mean\s+of\s+\d+\s+technical)\b",
    re.IGNORECASE,
)
CAPTION_N_RX = re.compile(
    r"\bn\s*=\s*(\d+)(?:\s*(?:mice|animals|samples|cells|patients|donors|independent|biological|replicates|experiments|per\s+group))?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TextToken:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold: bool = False

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


@dataclass
class AxisCalibration:
    scale: str  # "linear" or "log10"
    slope: float  # dy / dval (or dy / dlog10val), negative
    intercept: float
    r2: float
    ticks: list[tuple[float, float]]  # (data_value, y_pdf)
    spine_x: float
    label_x0: float
    label_x1: float
    top_y: float
    bottom_y: float
    refined_with_tickmarks: bool = False

    def y_to_val(self, y: float) -> float:
        if self.scale == "linear":
            return (y - self.intercept) / self.slope
        log_v = (y - self.intercept) / self.slope
        if log_v > 300:
            return float("inf")
        if log_v < -300:
            return 0.0
        return 10.0**log_v

    def val_to_y(self, val: float) -> float:
        if self.scale == "linear":
            return self.intercept + self.slope * val
        if val <= 0:
            return self.bottom_y
        return self.intercept + self.slope * math.log10(val)

    @property
    def span_data(self) -> float:
        vals = [v for v, _ in self.ticks]
        return max(vals) - min(vals) if vals else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "r2": round(self.r2, 6),
            "n_ticks": len(self.ticks),
            "slope": round(self.slope, 6),
            "intercept": round(self.intercept, 4),
            "refined_with_tickmarks": self.refined_with_tickmarks,
            "ticks": [{"value": v, "y_pt": round(y, 2)} for v, y in self.ticks],
        }


@dataclass
class PDFBarGroup:
    index: int
    cx: float
    width: float
    x0: float
    x1: float
    y_tip: float
    y_base: float
    bar_value: float | None = None
    bar_height_pt: float = 0.0
    err_upper: float | None = None
    err_lower: float | None = None
    err_half: float | None = None
    err_upper_pt: float = 0.0
    err_has_cap: bool = False
    err_asymmetric: bool = False
    label: str = ""
    dot_coords: list[tuple[float, float]] = field(default_factory=list)
    dot_values: list[float] = field(default_factory=list)


@dataclass
class PDFSignificance:
    raw_text: str
    kind: str  # "exact", "lt", "gt", "stars", "ns"
    p_value: float | None  # exact p or upper bound for lt/stars
    stars: int
    x0: float
    y0: float
    x1: float
    y1: float
    group_a: int | None = None
    group_b: int | None = None
    bracket_x0: float | None = None
    bracket_x1: float | None = None
    bracket_y: float | None = None
    bracket_inferred: bool = False


@dataclass
class PDFPanel:
    pdf_file: str
    page_num: int  # 1-based
    panel_id: tuple[str, int, str] | None  # (kind, fig_num, panel_letter)
    panel_label_raw: str
    axis: AxisCalibration
    plot_box: tuple[float, float, float, float]  # x0, y0, x1, y1
    y_zero: float
    groups: list[PDFBarGroup] = field(default_factory=list)
    annotations: list[PDFSignificance] = field(default_factory=list)


@dataclass
class SDGroup:
    label: str
    values: list[float]
    cell_range: str
    reported_mean: float | None = None
    reported_sd: float | None = None
    reported_sem: float | None = None
    has_formulas: bool = False

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else float("nan")

    @property
    def median(self) -> float:
        return float(np.median(self.values)) if self.values else float("nan")

    @property
    def sd(self) -> float:
        return float(np.std(self.values, ddof=1)) if len(self.values) >= 2 else 0.0

    @property
    def sd_pop(self) -> float:
        return float(np.std(self.values, ddof=0)) if len(self.values) >= 1 else 0.0

    @property
    def sem(self) -> float:
        return self.sd / math.sqrt(len(self.values)) if len(self.values) >= 2 else 0.0


@dataclass
class SDPanelTable:
    workbook: str
    sheet: str
    panel_id: tuple[str, int, str] | None
    raw_header: str
    orientation: str  # "col" or "row"
    groups: list[SDGroup]
    summary_only: bool = False


@dataclass
class CaptionInfo:
    panel_id: tuple[str, int, str]  # panel_letter="" for whole figure
    full_text: str
    error_claim: str | None  # "sd", "sem", "other", or None
    one_sided: bool = False
    mentions_tech_reps: bool = False
    stated_ns: list[int] = field(default_factory=list)
    panel_texts: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def parse_panel_id(
    text: str, default_fig: tuple[str, int] | None = None
) -> tuple[str, int, str] | None:
    """Normalize a figure/panel string into (kind, fig_num, panel_letter)."""
    if not text:
        return None
    s = re.sub(r"[_]+", " ", text).strip()
    # Extended Data
    m = PANEL_ID_PATTERNS[0].search(s)
    if m:
        return ("ext", int(m.group(1)), (m.group(2) or "").lower())
    # Supplementary
    m = PANEL_ID_PATTERNS[1].search(s)
    if m:
        return ("supp", int(m.group(1)), (m.group(2) or "").lower())
    # Main Fig
    m = PANEL_ID_PATTERNS[2].search(s)
    if m:
        return ("fig", int(m.group(1)), (m.group(2) or "").lower())
    # Short forms like "1b", "2c", "S2a", "ED3b"
    m = re.fullmatch(r"(?:ed|edf)\s*(\d+)\s*([a-z])?", s, re.IGNORECASE)
    if m:
        return ("ext", int(m.group(1)), (m.group(2) or "").lower())
    m = re.fullmatch(r"s\s*(\d+)\s*([a-z])?", s, re.IGNORECASE)
    if m:
        return ("supp", int(m.group(1)), (m.group(2) or "").lower())
    m = re.fullmatch(r"(\d+)\s*([a-z])", s, re.IGNORECASE)
    if m:
        kind = default_fig[0] if default_fig else "fig"
        return (kind, int(m.group(1)), m.group(2).lower())
    if default_fig is not None:
        m = SUBPANEL_ONLY_RX.match(s)
        if m and len(s) <= 24:
            return (default_fig[0], default_fig[1], m.group(1).lower())
    return None


def format_panel_id(pid: tuple[str, int, str] | None, fallback: str = "") -> str:
    if pid is None:
        return fallback or "Unknown panel"
    kind, num, letter = pid
    prefix = {"fig": "Fig.", "ext": "Extended Data Fig.", "supp": "Supplementary Fig."}.get(
        kind, "Fig."
    )
    return f"{prefix} {num}{letter}"


def parse_numeric_token(text: str) -> float | None:
    """Parse a clean numeric axis tick or p-value string (handles unicode minus, 10^k, commas)."""
    if not text:
        return None
    s = text.strip().translate(MINUS_TRANS)
    if not s or len(s) > 28:
        return None
    # Strip trailing % only if strictly numeric before it
    if s.endswith("%") and len(s) > 1:
        s = s[:-1].strip()
    # Handle 10² / 10⁻³ (unicode superscripts) OR explicit 10^3 / 10^-2
    m = re.fullmatch(r"10\s*(?:\^\s*([+-]?\d+)|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))", s)
    if m:
        exp_raw = (m.group(1) or m.group(2)).translate(SUPERSCRIPT_MAP)
        try:
            exp_i = int(exp_raw)
            if -30 <= exp_i <= 30:
                return 10.0**exp_i
        except ValueError:
            return None
    # Handle a × 10^b or a × 10³
    m = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*[×xX*]\s*10\s*(?:\^\s*([+-]?\d+)|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))", s
    )
    if m:
        try:
            mant = float(m.group(1))
            exp_raw = (m.group(2) or m.group(3)).translate(SUPERSCRIPT_MAP)
            exp_i = int(exp_raw)
            if -30 <= exp_i <= 30:
                return mant * (10.0**exp_i)
        except ValueError:
            return None
    # Remove thousands commas like 1,000 or 10,000
    if "," in s:
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            s = s.replace(",", "")
        else:
            return None
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def label_similarity(a: str, b: str) -> float:
    na, nb = norm_label(a), norm_label(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        return min(len(na), len(nb)) / max(len(na), len(nb))
    ta = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---------------------------------------------------------------------------
# Component 1: PDF Vector Plot Extractor
# ---------------------------------------------------------------------------


def _extract_text_tokens(page: pymupdf.Page) -> list[TextToken]:
    """Extract text tokens, merging adjacent spans on the same line (e.g. italic P + '= 0.002')
    and merging superscript exponents onto '10' (e.g. '10' + '3' -> '10^3')."""
    td = page.get_text("dict", sort=True)
    raw_spans: list[TextToken] = []
    for block in td.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            # Skip rotated vertical text when extracting horizontal tokens; keep horizontal
            dir_vec = line.get("dir", (1.0, 0.0))
            if abs(dir_vec[1]) > 0.5:
                continue
            line_spans: list[TextToken] = []
            for sp in line.get("spans", []):
                txt = sp.get("text", "")
                if not txt or not txt.strip():
                    continue
                x0, y0, x1, y1 = sp["bbox"]
                flags = int(sp.get("flags", 0))
                font = sp.get("font", "")
                bold = bool(flags & 16) or ("bold" in font.lower()) or ("black" in font.lower())
                line_spans.append(
                    TextToken(
                        text=txt.strip(),
                        x0=float(x0),
                        y0=float(y0),
                        x1=float(x1),
                        y1=float(y1),
                        size=float(sp.get("size", 8.0)),
                        bold=bold,
                    )
                )
            if not line_spans:
                continue
            line_spans.sort(key=lambda t: t.x0)
            merged: list[TextToken] = [line_spans[0]]
            for sp in line_spans[1:]:
                prev = merged[-1]
                gap = sp.x0 - prev.x1
                # Detect superscript exponent after '10' or '× 10'
                if (
                    re.search(r"(?:^|[×xX*\s])10$", prev.text)
                    and re.fullmatch(r"[-−–+]?\d+", sp.text)
                    and -1.5 <= gap <= max(3.5, 0.7 * prev.size)
                    and sp.size <= 0.85 * prev.size
                    and sp.y0 < prev.y0 + 1.5
                ):
                    merged[-1] = TextToken(
                        text=f"{prev.text}^{sp.text}",
                        x0=min(prev.x0, sp.x0),
                        y0=min(prev.y0, sp.y0),
                        x1=max(prev.x1, sp.x1),
                        y1=max(prev.y1, sp.y1),
                        size=prev.size,
                        bold=prev.bold,
                    )
                    continue
                # Merge closely adjacent spans on the same baseline (e.g., italic 'P' + '= 0.002')
                v_overlap = min(prev.y1, sp.y1) - max(prev.y0, sp.y0)
                min_h = max(1.0, min(prev.y1 - prev.y0, sp.y1 - sp.y0))
                # Do NOT merge two separate plain numbers far apart (could be x-axis tick labels)
                both_plain_nums = (
                    parse_numeric_token(prev.text) is not None
                    and parse_numeric_token(sp.text) is not None
                    and gap > 0.35 * max(prev.size, sp.size)
                )
                if (
                    not both_plain_nums
                    and -1.5 <= gap <= max(4.0, 0.85 * max(prev.size, sp.size))
                    and v_overlap / min_h >= 0.4
                ):
                    sep = "" if (gap <= 1.2 or sp.text.startswith(("=", ",", ".", ")", "%"))) else " "
                    merged[-1] = TextToken(
                        text=prev.text + sep + sp.text,
                        x0=min(prev.x0, sp.x0),
                        y0=min(prev.y0, sp.y0),
                        x1=max(prev.x1, sp.x1),
                        y1=max(prev.y1, sp.y1),
                        size=max(prev.size, sp.size),
                        bold=prev.bold and sp.bold,
                    )
                else:
                    merged.append(sp)
            raw_spans.extend(merged)
    return raw_spans


def _extract_page_figure_anchors(page: pymupdf.Page) -> list[tuple[float, tuple[str, int]]]:
    """Find figure caption headers (e.g. 'Fig. 1 | ...', 'Extended Data Fig. 2') and their y-pos."""
    anchors: list[tuple[float, tuple[str, int]]] = []
    td = page.get_text("dict")
    for block in td.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines_txt = []
        for ln in block.get("lines", [])[:3]:
            lines_txt.append("".join(s.get("text", "") for s in ln.get("spans", [])))
        head = " ".join(lines_txt).strip()
        if not head:
            continue
        # Caption lines start with Fig. N / Figure N / Extended Data Fig. N / Supplementary Fig. N
        m = re.match(
            r"^\s*(?:(Extended\s*Data\s*Fig(?:ure)?\.?|Supplementary\s*Fig(?:ure)?\.?|"
            r"Supp\.?\s*Fig(?:ure)?\.?|Fig(?:ure)?\.?)\s*(S?\d+))\s*(?:[|.:—–\-]|\s|$)",
            head,
            re.IGNORECASE,
        )
        if m:
            pid = parse_panel_id(m.group(1) + " " + m.group(2))
            if pid is not None:
                anchors.append((float(block["bbox"][1]), (pid[0], pid[1])))
    anchors.sort(key=lambda t: t[0])
    return anchors


@dataclass
class _Segment:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def is_vertical(self) -> bool:
        return abs(self.x1 - self.x0) <= 1.2 and abs(self.y1 - self.y0) >= 1.5

    @property
    def is_horizontal(self) -> bool:
        return abs(self.y1 - self.y0) <= 1.2 and abs(self.x1 - self.x0) >= 1.5


@dataclass
class _RectPrim:
    x0: float
    y0: float
    x1: float
    y1: float
    has_fill: bool
    has_stroke: bool
    fill: Any = None

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


@dataclass
class _MarkerPrim:
    cx: float
    cy: float
    w: float
    h: float
    has_fill: bool
    has_stroke: bool
    kind: str  # "curve", "poly", "rect"


def _unpack_page_drawings(
    page: pymupdf.Page,
) -> tuple[list[_Segment], list[_Segment], list[_RectPrim], list[_MarkerPrim]]:
    """Unpack PyMuPDF drawings into vertical segments, horizontal segments, bars/rects, and markers."""
    drawings = page.get_drawings()
    if len(drawings) > MAX_PAGE_DRAWINGS:
        return [], [], [], []

    v_segs: list[_Segment] = []
    h_segs: list[_Segment] = []
    rects: list[_RectPrim] = []
    markers: list[_MarkerPrim] = []

    def add_seg(p0x: float, p0y: float, p1x: float, p1y: float) -> None:
        dx = abs(p1x - p0x)
        dy = abs(p1y - p0y)
        if dx <= 1.2 and dy >= 1.2:
            cx = 0.5 * (p0x + p1x)
            v_segs.append(_Segment(cx, min(p0y, p1y), cx, max(p0y, p1y)))
        elif dy <= 1.2 and dx >= 1.2:
            cy = 0.5 * (p0y + p1y)
            h_segs.append(_Segment(min(p0x, p1x), cy, max(p0x, p1x), cy))

    def is_white_fill(fill: Any) -> bool:
        if fill is None:
            return False
        if isinstance(fill, (tuple, list)):
            return all(c >= 0.985 for c in fill)
        return False

    for d in drawings:
        fill = d.get("fill")
        stroke = d.get("color")
        has_fill = fill is not None
        has_stroke = stroke is not None
        if not has_fill and not has_stroke:
            continue
        items = d.get("items", [])
        if not items:
            continue

        # Check if the whole drawing is a small closed scatter marker (circle/triangle/diamond/square)
        dr = d.get("rect")
        if dr is not None:
            dw = float(dr.x1 - dr.x0)
            dh = float(dr.y1 - dr.y0)
            n_items = len(items)
            item_types = {it[0] for it in items}
            if 1.0 <= dw <= 9.0 and 1.0 <= dh <= 9.0 and 0.5 <= (dw / max(dh, 1e-6)) <= 2.0:
                if "c" in item_types and n_items <= 12:
                    markers.append(
                        _MarkerPrim(
                            0.5 * (dr.x0 + dr.x1),
                            0.5 * (dr.y0 + dr.y1),
                            dw,
                            dh,
                            has_fill and not is_white_fill(fill),
                            has_stroke,
                            "curve",
                        )
                    )
                    continue
                if item_types <= {"l", "qu"} and 1 <= n_items <= 8:
                    # Triangle / diamond / small polygon marker (not a single tick/line)
                    if "qu" in item_types or n_items >= 3:
                        # Exclude T-shaped error bars (purely orthogonal lines with open ends)
                        diag_count = sum(
                            1
                            for it in items
                            if it[0] == "l"
                            and abs(it[1].x - it[2].x) > 0.3
                            and abs(it[1].y - it[2].y) > 0.3
                        )
                        if "qu" in item_types or diag_count >= 2:
                            markers.append(
                                _MarkerPrim(
                                    0.5 * (dr.x0 + dr.x1),
                                    0.5 * (dr.y0 + dr.y1),
                                    dw,
                                    dh,
                                    has_fill and not is_white_fill(fill),
                                    has_stroke,
                                    "poly",
                                )
                            )
                            continue
                if item_types == {"re"} and n_items == 1 and 1.2 <= dw <= 6.5 and 1.2 <= dh <= 6.5:
                    # Could be a square scatter dot OR a very short bar — keep in BOTH rects & markers
                    markers.append(
                        _MarkerPrim(
                            0.5 * (dr.x0 + dr.x1),
                            0.5 * (dr.y0 + dr.y1),
                            dw,
                            dh,
                            has_fill and not is_white_fill(fill),
                            has_stroke,
                            "rect",
                        )
                    )

        # Check for 4-line closed axis-aligned rectangle polyline (common in matplotlib/Prism)
        if len(items) in (4, 5) and all(it[0] == "l" for it in items) and dr is not None:
            dw = float(dr.x1 - dr.x0)
            dh = float(dr.y1 - dr.y0)
            if dw > 1.8 and dh > 1.8:
                hv_ok = all(
                    abs(it[1].x - it[2].x) <= 0.8 or abs(it[1].y - it[2].y) <= 0.8
                    for it in items
                )
                xs = [round(it[1].x, 1) for it in items] + [round(it[2].x, 1) for it in items]
                ys = [round(it[1].y, 1) for it in items] + [round(it[2].y, 1) for it in items]
                if hv_ok and len(set(xs)) <= 3 and len(set(ys)) <= 3:
                    # Verify all 4 sides exist (2 vertical + 2 horizontal)
                    n_v = sum(1 for it in items if abs(it[1].x - it[2].x) <= 0.8 and abs(it[1].y - it[2].y) > 1.2)
                    n_h = sum(1 for it in items if abs(it[1].y - it[2].y) <= 0.8 and abs(it[1].x - it[2].x) > 1.2)
                    if n_v >= 2 and n_h >= 2:
                        rects.append(
                            _RectPrim(
                                float(dr.x0),
                                float(dr.y0),
                                float(dr.x1),
                                float(dr.y1),
                                has_fill and not is_white_fill(fill),
                                has_stroke,
                                fill,
                            )
                        )
                        if has_fill or dh > 8.0:
                            continue

        # Unpack individual items (handles compound drawings like all bars in one path!)
        for it in items:
            op = it[0]
            if op == "re":
                rr = it[1]
                x0, y0, x1, y1 = float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)
                w, h = x1 - x0, y1 - y0
                if w <= 1.5 and h >= 0.7:
                    cx = 0.5 * (x0 + x1)
                    v_segs.append(_Segment(cx, y0, cx, y1))
                elif h <= 1.5 and w >= 0.7:
                    cy = 0.5 * (y0 + y1)
                    h_segs.append(_Segment(x0, cy, x1, cy))
                elif w > 1.5 and h > 1.5:
                    rects.append(
                        _RectPrim(
                            x0,
                            y0,
                            x1,
                            y1,
                            has_fill and not is_white_fill(fill),
                            has_stroke,
                            fill,
                        )
                    )
            elif op == "l":
                p1, p2 = it[1], it[2]
                add_seg(float(p1.x), float(p1.y), float(p2.x), float(p2.y))
            elif op == "qu":
                q = it[1]
                pts = [q.ul, q.ur, q.lr, q.ll]
                xs = [float(p.x) for p in pts]
                ys = [float(p.y) for p in pts]
                w = max(xs) - min(xs)
                h = max(ys) - min(ys)
                if w > 1.5 and h > 1.5:
                    rects.append(
                        _RectPrim(
                            min(xs),
                            min(ys),
                            max(xs),
                            max(ys),
                            has_fill and not is_white_fill(fill),
                            has_stroke,
                            fill,
                        )
                    )

    # Deduplicate overlapping rects (fill + stroke emitted as 2 separate drawings)
    dedup_rects: list[_RectPrim] = []
    rects.sort(key=lambda r: (round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)))
    for r in rects:
        merged = False
        for ex in dedup_rects[-8:]:
            if (
                abs(ex.x0 - r.x0) <= 0.8
                and abs(ex.y0 - r.y0) <= 0.8
                and abs(ex.x1 - r.x1) <= 0.8
                and abs(ex.y1 - r.y1) <= 0.8
            ):
                ex.has_fill = ex.has_fill or r.has_fill
                ex.has_stroke = ex.has_stroke or r.has_stroke
                merged = True
                break
        if not merged:
            dedup_rects.append(r)

    # Deduplicate concentric / fill+stroke duplicate scatter markers at the same center
    dedup_markers: list[_MarkerPrim] = []
    markers.sort(key=lambda m: (round(m.cx, 1), round(m.cy, 1)))
    for m in markers:
        merged = False
        for ex in reversed(dedup_markers):
            if m.cx - ex.cx > 1.2:
                break
            dist = math.hypot(ex.cx - m.cx, ex.cy - m.cy)
            if dist <= 0.55:
                # Concentric rings (e.g. Illustrator "Outline Stroke" annular ring around filled circle)
                # share the exact same center within 0.25 pt regardless of radius or fill/stroke flags.
                concentric = dist <= 0.25
                complementary = (ex.has_fill != m.has_fill) or (ex.has_stroke != m.has_stroke)
                exact_dup = dist <= 0.35 and abs(ex.w - m.w) <= 0.4 and abs(ex.h - m.h) <= 0.4
                if concentric or complementary or exact_dup:
                    ex.has_fill = ex.has_fill or m.has_fill
                    ex.has_stroke = ex.has_stroke or m.has_stroke
                    merged = True
                    break
        if not merged:
            dedup_markers.append(m)

    return v_segs, h_segs, dedup_rects, dedup_markers


def _fit_axis_model(
    ticks: list[tuple[float, float]],
) -> tuple[str, float, float, float] | None:
    """Fit linear and log10 y_pdf = intercept + slope * f(val) models; return best if R² >= 0.999."""
    if len(ticks) < MIN_AXIS_TICKS:
        return None
    vals = np.array([v for v, _ in ticks], dtype=float)
    ys = np.array([y for _, y in ticks], dtype=float)
    if np.ptp(ys) < 12.0 or np.ptp(vals) <= 0:
        return None

    def linreg(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float] | None:
        if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
            return None
        slope, intercept = np.polyfit(x, y, 1)
        if slope >= 0:  # Higher value MUST be higher up on page (smaller PDF y)
            return None
        pred = intercept + slope * x
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        return float(slope), float(intercept), float(r2)

    lin = linreg(vals, ys)
    log_fit = None
    if np.all(vals > 0):
        log_fit = linreg(np.log10(vals), ys)

    candidates = []
    if lin is not None and lin[2] >= MIN_AXIS_R2:
        candidates.append(("linear", lin[0], lin[1], lin[2]))
    if log_fit is not None and log_fit[2] >= MIN_AXIS_R2:
        candidates.append(("log10", log_fit[0], log_fit[1], log_fit[2]))
    if not candidates:
        return None
    if len(candidates) == 2:
        # Prefer linear if linear R² is essentially perfect and equal/better
        if candidates[0][3] >= candidates[1][3] - 1e-5:
            return candidates[0]
        return candidates[1]
    return candidates[0]


def _detect_y_axes(
    tokens: list[TextToken],
    v_segs: list[_Segment],
    h_segs: list[_Segment],
) -> list[AxisCalibration]:
    """Find all calibrated y-axes on a page (R² >= 0.999 across >= 3 monotonic ticks)."""
    num_tokens: list[tuple[TextToken, float]] = []
    for tok in tokens:
        if tok.size > 11.5:
            continue
        v = parse_numeric_token(tok.text)
        if v is not None:
            num_tokens.append((tok, v))

    if len(num_tokens) < MIN_AXIS_TICKS:
        return []

    # Cluster numeric tokens by right-edge x1 (y-axis labels are right-aligned) OR center cx
    # Sort by x1 and form columns within 5.5 pt tolerance
    num_tokens.sort(key=lambda pair: (pair[0].x1, pair[0].cy))
    columns: list[list[tuple[TextToken, float]]] = []
    for pair in num_tokens:
        tok, _ = pair
        placed = False
        for col in columns:
            ref_x1 = float(np.median([t.x1 for t, _ in col]))
            ref_cx = float(np.median([t.cx for t, _ in col]))
            if abs(tok.x1 - ref_x1) <= 5.5 or abs(tok.cx - ref_cx) <= 3.0:
                # Ensure not duplicate on same horizontal row
                if not any(abs(tok.cy - t.cy) < 2.5 for t, _ in col):
                    col.append(pair)
                    placed = True
                    break
        if not placed:
            columns.append([pair])

    axes: list[AxisCalibration] = []
    for col in columns:
        if len(col) < MIN_AXIS_TICKS:
            continue
        col.sort(key=lambda pair: pair[0].cy)
        # Split into contiguous monotonic strictly-decreasing-value runs (top -> bottom)
        runs: list[list[tuple[TextToken, float]]] = []
        cur: list[tuple[TextToken, float]] = [col[0]]
        for nxt in col[1:]:
            prev_tok, prev_val = cur[-1]
            nxt_tok, nxt_val = nxt
            dy = nxt_tok.cy - prev_tok.cy
            # Monotonic decreasing value as y increases, reasonable gap, similar font size
            if (
                nxt_val < prev_val
                and 3.0 <= dy <= 85.0
                and abs(nxt_tok.size - prev_tok.size) <= 2.2
            ):
                cur.append(nxt)
            else:
                if len(cur) >= MIN_AXIS_TICKS:
                    runs.append(cur)
                cur = [nxt]
        if len(cur) >= MIN_AXIS_TICKS:
            runs.append(cur)

        for run in runs:
            # Guard against year sequences like 2024, 2023, 2022 or table indices 1, 2, 3 (already filtered by decreasing)
            vals = [v for _, v in run]
            if all(1980 <= v <= 2035 and v == int(v) for v in vals) and len(vals) <= 6:
                continue

            label_x0 = min(t.x0 for t, _ in run)
            label_x1 = max(t.x1 for t, _ in run)
            top_y = run[0][0].cy
            bot_y = run[-1][0].cy
            span_y = bot_y - top_y
            if span_y < 18.0:
                continue

            # Look for a vertical y-axis spine to the right of the tick labels
            spine_candidates = [
                s
                for s in v_segs
                if label_x1 - 1.5 <= s.x0 <= label_x1 + 20.0
                and s.y0 <= top_y + 12.0
                and s.y1 >= bot_y - 12.0
                and (s.y1 - s.y0) >= 0.65 * span_y
            ]
            if spine_candidates:
                # Pick closest vertical spine to the right of label_x1
                spine = min(spine_candidates, key=lambda s: abs(s.x0 - (label_x1 + 3.0)))
                spine_x = spine.x0
            else:
                # Require at least a nearby horizontal baseline or tick marks so we don't pick up table columns!
                nearby_h = [
                    s
                    for s in h_segs
                    if s.x0 >= label_x1 - 2.0
                    and s.x0 <= label_x1 + 20.0
                    and abs(s.y0 - bot_y) <= 10.0
                    and (s.x1 - s.x0) >= 20.0
                ]
                if not nearby_h:
                    continue
                spine_x = nearby_h[0].x0

            # Try refining tick y-coordinates using vector tick marks near spine_x
            tickmarks = [
                s
                for s in h_segs
                if 0.8 <= (s.x1 - s.x0) <= 8.0
                and abs(s.x1 - spine_x) <= 5.0
                and top_y - 10.0 <= s.y0 <= bot_y + 10.0
            ]
            raw_ticks = [(v, t.cy) for t, v in run]
            refined_ticks: list[tuple[float, float]] = []
            for t, v in run:
                best_tm = None
                best_dy = 4.5
                for tm in tickmarks:
                    d_y = abs(tm.y0 - t.cy)
                    if d_y < best_dy:
                        best_dy = d_y
                        best_tm = tm
                if best_tm is not None:
                    refined_ticks.append((v, best_tm.y0))

            fit = None
            used_refined = False
            if len(refined_ticks) == len(run):
                fit = _fit_axis_model(refined_ticks)
                if fit is not None:
                    used_refined = True
            if fit is None:
                fit = _fit_axis_model(raw_ticks)
            if fit is None:
                continue

            scale, slope, intercept, r2 = fit
            used_ticks = refined_ticks if used_refined else raw_ticks
            axes.append(
                AxisCalibration(
                    scale=scale,
                    slope=slope,
                    intercept=intercept,
                    r2=r2,
                    ticks=used_ticks,
                    spine_x=spine_x,
                    label_x0=label_x0,
                    label_x1=label_x1,
                    top_y=min(y for _, y in used_ticks),
                    bottom_y=max(y for _, y in used_ticks),
                    refined_with_tickmarks=used_refined,
                )
            )

    # Deduplicate overlapping axes (e.g., if a sub-run also fit)
    axes.sort(key=lambda a: (-len(a.ticks), -a.r2))
    kept: list[AxisCalibration] = []
    for ax in axes:
        dup = False
        for ex in kept:
            if (
                abs(ax.spine_x - ex.spine_x) <= 10.0
                and min(ax.bottom_y, ex.bottom_y) - max(ax.top_y, ex.top_y) > 10.0
            ):
                dup = True
                break
        if not dup:
            kept.append(ax)
    kept.sort(key=lambda a: (round(a.top_y / 30.0), a.spine_x))
    return kept


def _merge_vertical_segments(v_segs: list[_Segment], x_tol: float = 0.8, y_gap: float = 1.6) -> list[_Segment]:
    """Merge collinear touching/overlapping vertical segments (e.g. split upper+lower error bars)."""
    if not v_segs:
        return []
    ordered = sorted(v_segs, key=lambda s: (round(s.x0, 1), s.y0))
    merged: list[_Segment] = []
    for s in ordered:
        placed = False
        for ex in reversed(merged):
            if s.x0 - ex.x0 > x_tol:
                # Could still have earlier segment with close x if sorted by round(x0, 1), check back a bit
                pass
            if abs(ex.x0 - s.x0) <= x_tol and s.y0 <= ex.y1 + y_gap and s.y1 >= ex.y0 - y_gap:
                ex.y0 = min(ex.y0, s.y0)
                ex.y1 = max(ex.y1, s.y1)
                ex.x0 = 0.5 * (ex.x0 + s.x0)
                ex.x1 = ex.x0
                placed = True
                break
        if not placed:
            merged.append(_Segment(s.x0, s.y0, s.x1, s.y1))
    return merged


def _find_bracket_horizontal_bridges(
    panel_h_segs: list[_Segment],
    groups: list[PDFBarGroup],
    plot_x0: float,
    plot_w: float,
    y_zero: float,
    axis_bottom_y: float,
    min_dx: float,
) -> list[_Segment]:
    """Identify horizontal segments acting as significance-bracket bridges across two distinct bars."""
    if len(groups) < 2:
        return []
    tol_x = max(5.0, 0.52 * min_dx)
    min_w = max(5.0, 0.45 * min_dx)
    bridges: list[_Segment] = []
    for hs in panel_h_segs:
        w = hs.x1 - hs.x0
        if hs.y0 >= y_zero - 3.0 or abs(hs.y0 - axis_bottom_y) <= 3.0:
            continue
        # Exclude full-width gridlines / frame borders anchored on the y-axis spine
        if hs.x0 <= plot_x0 + 1.5 or w > 0.92 * plot_w or w < min_w:
            continue
        ga = min(groups, key=lambda g: abs(g.cx - hs.x0))
        gb = min(groups, key=lambda g: abs(g.cx - hs.x1))
        if ga.index != gb.index and abs(ga.cx - hs.x0) <= tol_x and abs(gb.cx - hs.x1) <= tol_x:
            bridges.append(hs)
    return bridges


def _is_significance_bracket_leg(
    seg: _Segment,
    bracket_bridges: list[_Segment],
    panel_h_segs: list[_Segment],
    groups: list[PDFBarGroup],
    plot_x0: float,
    plot_w: float,
    y_zero: float,
    axis_bottom_y: float,
    min_dx: float,
) -> bool:
    """Return True if a vertical segment is a downward leg attached to a significance bracket.

    Significance brackets place a horizontal bridge across two distinct bars with
    downward vertical legs whose top endpoint ``seg.y0`` meets the bridge. Filtering
    them before vertical-segment merging prevents bracket legs directly above an error
    bar (e.g. PMC9834297 Fig. 6e/6j) from fusing with or replacing the error bar.
    """
    if seg.y1 <= seg.y0 + 0.5 or not groups:
        return False

    nearest_g = min(groups, key=lambda g: abs(g.cx - seg.x0))
    # 1) Downward leg attached to a horizontal bracket bridge spanning two distinct bars
    for br in bracket_bridges:
        if abs(seg.y0 - br.y0) > 2.0:
            continue
        # Left or right endpoint leg of the horizontal bracket bridge
        if abs(seg.x0 - br.x0) <= 2.5 or abs(seg.x0 - br.x1) <= 2.5:
            return True
        # Intermediate downward tick on a multi-bar comb bracket (strictly above bar top)
        if (br.x0 - 2.5 <= seg.x0 <= br.x1 + 2.5) and (
            nearest_g.bar_value is None or seg.y1 < nearest_g.y_tip - 1.0
        ):
            return True

    # 2) Downward leg attached to a split/broken horizontal bracket half-bridge (strictly
    #    one-sided L-corner extending toward another bar above the bar top, never a symmetric T-cap)
    if nearest_g.bar_value is not None and seg.y0 < nearest_g.y_tip - 1.5:
        min_arm = max(6.0, 0.35 * min_dx)
        for hs in panel_h_segs:
            if hs.y0 >= y_zero - 3.0 or abs(hs.y0 - axis_bottom_y) <= 3.0:
                continue
            if hs.x0 <= plot_x0 + 1.5 or (hs.x1 - hs.x0) > 0.92 * plot_w:
                continue
            if abs(seg.y0 - hs.y0) > 2.0:
                continue
            is_left_corner = abs(seg.x0 - hs.x0) <= 1.8 and (hs.x1 - seg.x0) >= min_arm
            is_right_corner = abs(seg.x0 - hs.x1) <= 1.8 and (seg.x0 - hs.x0) >= min_arm
            if is_left_corner or is_right_corner:
                return True

    return False


def _parse_significance_token(tok: TextToken) -> PDFSignificance | None:
    txt = tok.text.strip()
    if not txt or len(txt) > 35:
        return None
    m = EXACT_P_RX.search(txt)
    if m:
        val = parse_numeric_token(m.group(1))
        if val is not None and 0.0 <= val <= 1.0:
            return PDFSignificance(
                raw_text=txt,
                kind="exact",
                p_value=val,
                stars=0,
                x0=tok.x0,
                y0=tok.y0,
                x1=tok.x1,
                y1=tok.y1,
            )
    m = INEQ_P_RX.search(txt)
    if m:
        op = m.group(1)
        val = parse_numeric_token(m.group(2))
        if val is not None and 0.0 <= val <= 1.0:
            kind = "lt" if op in ("<", "≤", "<=") else "gt"
            return PDFSignificance(
                raw_text=txt,
                kind=kind,
                p_value=val,
                stars=0,
                x0=tok.x0,
                y0=tok.y0,
                x1=tok.x1,
                y1=tok.y1,
            )
    if STARS_RX.fullmatch(txt):
        n_stars = len(txt)
        bound = {1: 0.05, 2: 0.01, 3: 0.001, 4: 0.0001}.get(n_stars, 0.05)
        return PDFSignificance(
            raw_text=txt,
            kind="stars",
            p_value=bound,
            stars=n_stars,
            x0=tok.x0,
            y0=tok.y0,
            x1=tok.x1,
            y1=tok.y1,
        )
    if NS_RX.fullmatch(txt):
        return PDFSignificance(
            raw_text=txt,
            kind="ns",
            p_value=None,
            stars=0,
            x0=tok.x0,
            y0=tok.y0,
            x1=tok.x1,
            y1=tok.y1,
        )
    return None


def extract_pdf_panels(pdf_path: Path) -> list[PDFPanel]:
    """Extract all calibrated vector plot panels from a PDF file."""
    panels: list[PDFPanel] = []
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        LOG.debug("Failed to open PDF %s: %s", pdf_path, exc)
        return panels

    try:
        disable_struct_tree(doc)
        n_pages = min(len(doc), MAX_PDF_PAGES)
        for page_idx in range(n_pages):
            page = doc[page_idx]
            if not page_stream_safe(page):
                continue
            pw = float(page.rect.width)
            ph = float(page.rect.height)
            tokens = _extract_text_tokens(page)
            if not tokens:
                continue
            v_segs, h_segs, rects, markers = _unpack_page_drawings(page)
            if not v_segs and not h_segs and not rects:
                continue

            axes = _detect_y_axes(tokens, v_segs, h_segs)
            if not axes:
                continue

            fig_anchors = _extract_page_figure_anchors(page)
            # Candidate panel letters on the page (single letters, typically bold or >= 7.5pt)
            letter_tokens = [
                t
                for t in tokens
                if re.fullmatch(r"[a-zA-Z]", t.text)
                and (t.bold or t.size >= 7.5)
                and t.size <= 16.0
            ]

            for ax_i, ax in enumerate(axes):
                # Find x-axis baseline
                if ax.scale == "linear":
                    tick_vals = [v for v, _ in ax.ticks]
                    if min(tick_vals) <= 0.0 <= max(tick_vals):
                        y_zero_est = ax.val_to_y(0.0)
                    else:
                        y_zero_est = ax.bottom_y
                else:
                    y_zero_est = ax.bottom_y

                # Locate horizontal x-axis spine near bottom_y or y_zero_est
                x_axis_cands = [
                    s
                    for s in h_segs
                    if abs(s.x0 - ax.spine_x) <= 6.0
                    and (s.x1 - s.x0) >= 18.0
                    and (abs(s.y0 - y_zero_est) <= 5.0 or abs(s.y0 - ax.bottom_y) <= 5.0)
                ]
                if x_axis_cands:
                    x_spine = max(x_axis_cands, key=lambda s: s.x1 - s.x0)
                    # Refine y_zero if x_spine sits right at y_zero_est
                    if abs(x_spine.y0 - y_zero_est) <= 3.0:
                        y_zero = x_spine.y0
                    else:
                        y_zero = y_zero_est
                    est_x1 = x_spine.x1 + 6.0
                else:
                    y_zero = y_zero_est
                    est_x1 = pw - 12.0

                # Clamp plot_x1 against any panel to the right on the same horizontal band
                for j, other in enumerate(axes):
                    if j == ax_i:
                        continue
                    v_ov = min(ax.bottom_y, other.bottom_y) - max(ax.top_y, other.top_y)
                    if v_ov > 10.0 and other.label_x0 > ax.spine_x + 15.0:
                        est_x1 = min(est_x1, other.label_x0 - 3.0)

                plot_x0 = ax.spine_x
                plot_x1 = max(plot_x0 + 20.0, est_x1)

                # Clamp plot_y0 against any panel directly above
                plot_y0 = max(0.0, ax.top_y - 55.0)
                for j, other in enumerate(axes):
                    if j == ax_i:
                        continue
                    if other.bottom_y < ax.top_y - 5.0 and not (
                        other.spine_x > plot_x1 or (other.spine_x + 180.0) < plot_x0
                    ):
                        plot_y0 = max(plot_y0, other.bottom_y + 10.0)

                plot_y1 = min(ph, max(ax.bottom_y, y_zero) + 36.0)
                for j, other in enumerate(axes):
                    if j == ax_i:
                        continue
                    if other.top_y > ax.bottom_y + 5.0 and abs(other.spine_x - ax.spine_x) < 120.0:
                        plot_y1 = min(plot_y1, other.top_y - 6.0)

                plot_w = plot_x1 - plot_x0
                plot_h = max(10.0, ax.bottom_y - ax.top_y)

                # Assign panel letter (nearest bold/large single letter upper-left of axis)
                panel_letter = ""
                best_let_score = 1e9
                for lt in letter_tokens:
                    if (
                        ax.label_x0 - 45.0 <= lt.cx <= ax.spine_x + 15.0
                        and plot_y0 - 25.0 <= lt.cy <= ax.top_y + 14.0
                    ):
                        # Prefer bold, upper-left, close to (label_x0 - 10, top_y - 14)
                        dist = math.hypot(lt.cx - (ax.label_x0 - 10.0), lt.cy - (ax.top_y - 14.0))
                        if not lt.bold:
                            dist += 15.0
                        if dist < best_let_score:
                            best_let_score = dist
                            panel_letter = lt.text.lower()

                # Assign figure number from page caption anchor
                fig_pair: tuple[str, int] | None = None
                if len(fig_anchors) == 1:
                    fig_pair = fig_anchors[0][1]
                elif len(fig_anchors) > 1:
                    # Prefer first caption below the plot, else nearest
                    below = [a for a in fig_anchors if a[0] >= ax.bottom_y - 10.0]
                    if below:
                        fig_pair = below[0][1]
                    else:
                        fig_pair = min(fig_anchors, key=lambda a: abs(a[0] - ax.bottom_y))[1]

                pid = (fig_pair[0], fig_pair[1], panel_letter) if fig_pair else None

                # --- Extract Bars ---
                cand_bars: list[_RectPrim] = []
                for r in rects:
                    if r.x0 < plot_x0 - 2.0 or r.x1 > plot_x1 + 2.0:
                        continue
                    if r.y0 < plot_y0 - 5.0 or r.y1 > max(ax.bottom_y, y_zero) + 12.0:
                        continue
                    if r.w < 2.0 or r.w > min(65.0, 0.55 * plot_w):
                        continue
                    if r.h < 1.2:
                        continue
                    # Reject full-frame boxes
                    if r.w > 0.72 * plot_w and r.h > 0.72 * plot_h:
                        continue
                    # Bar must sit on y_zero (upward bar: y1 ~= y_zero; downward bar: y0 ~= y_zero)
                    on_base_up = abs(r.y1 - y_zero) <= 2.6 and r.y0 < y_zero - 0.8
                    on_base_dn = abs(r.y0 - y_zero) <= 2.6 and r.y1 > y_zero + 0.8
                    if not (on_base_up or on_base_dn):
                        continue
                    # Must have either fill or stroke
                    if not (r.has_fill or r.has_stroke):
                        continue
                    cand_bars.append(r)

                # Filter out stray width outliers if we have >= 3 bars
                if len(cand_bars) >= 3:
                    med_w = float(np.median([b.w for b in cand_bars]))
                    cand_bars = [b for b in cand_bars if 0.4 * med_w <= b.w <= 2.4 * med_w]

                # Deduplicate bars sharing the same horizontal slot (keep tallest non-background bar)
                cand_bars.sort(key=lambda b: b.cx)
                bar_rects: list[_RectPrim] = []
                for b in cand_bars:
                    if bar_rects and abs(b.cx - bar_rects[-1].cx) <= min(b.w, bar_rects[-1].w) * 0.5:
                        if b.h > bar_rects[-1].h:
                            bar_rects[-1] = b
                    else:
                        bar_rects.append(b)

                groups: list[PDFBarGroup] = []
                for idx, br in enumerate(bar_rects):
                    is_up = abs(br.y1 - y_zero) <= abs(br.y0 - y_zero)
                    y_tip = br.y0 if is_up else br.y1
                    y_base = br.y1 if is_up else br.y0
                    val = ax.y_to_val(y_tip)
                    groups.append(
                        PDFBarGroup(
                            index=idx,
                            cx=br.cx,
                            width=br.w,
                            x0=br.x0,
                            x1=br.x1,
                            y_tip=y_tip,
                            y_base=y_base,
                            bar_value=val,
                            bar_height_pt=br.h,
                        )
                    )

                # --- Extract Scatter Dots ---
                panel_markers: list[_MarkerPrim] = []
                bar_boxes = [(g.x0, g.y_tip if g.y_tip < g.y_base else g.y_base, g.x1, max(g.y_tip, g.y_base)) for g in groups]
                for m in markers:
                    if not (plot_x0 + 1.0 <= m.cx <= plot_x1 - 1.0):
                        continue
                    if not (plot_y0 <= m.cy <= max(ax.bottom_y, y_zero) + 3.0):
                        continue
                    # If marker is a rect, make sure it's not literally one of the extracted bars
                    if m.kind == "rect":
                        is_a_bar = any(
                            abs(m.cx - 0.5 * (bx0 + bx1)) <= 0.8
                            and abs(m.w - (bx1 - bx0)) <= 0.8
                            and abs(m.h - (by1 - by0)) <= 0.8
                            for bx0, by0, bx1, by1 in bar_boxes
                        )
                        if is_a_bar:
                            continue
                    panel_markers.append(m)

                # If no bars were found, try forming groups by 1D clustering of scatter dots!
                if not groups and len(panel_markers) >= 4:
                    sorted_m = sorted(panel_markers, key=lambda m: m.cx)
                    clusters: list[list[_MarkerPrim]] = [[sorted_m[0]]]
                    xs_m = [m.cx for m in sorted_m]
                    diffs = [xs_m[i + 1] - xs_m[i] for i in range(len(xs_m) - 1)]
                    max_gap = max(diffs) if diffs else 0.0
                    # Use 45% of max inter-group gap (min 9 pt) so 2-column beeswarm jitters (~4-7 pt)
                    # are NOT split into fake separate groups!
                    gap_thr = max(9.0, 0.45 * max_gap)
                    for m in sorted_m[1:]:
                        if m.cx - clusters[-1][-1].cx <= gap_thr:
                            clusters[-1].append(m)
                        else:
                            clusters.append([m])
                    if 2 <= len(clusters) <= 16 and all(len(c) >= 2 for c in clusters):
                        for idx, cl in enumerate(clusters):
                            cx = float(np.mean([m.cx for m in cl]))
                            x0_c = min(m.cx for m in cl) - 3.0
                            x1_c = max(m.cx for m in cl) + 3.0
                            dot_vals = [ax.y_to_val(m.cy) for m in cl]
                            mean_v = float(np.mean(dot_vals))
                            groups.append(
                                PDFBarGroup(
                                    index=idx,
                                    cx=cx,
                                    width=max(6.0, x1_c - x0_c),
                                    x0=x0_c,
                                    x1=x1_c,
                                    y_tip=ax.val_to_y(mean_v),
                                    y_base=y_zero,
                                    bar_value=None,  # dot-only plot
                                    dot_coords=[(m.cx, m.cy) for m in cl],
                                    dot_values=dot_vals,
                                )
                            )
                elif groups and panel_markers:
                    # Assign scatter dots to nearest bar group
                    min_dx = (
                        min(groups[i + 1].cx - groups[i].cx for i in range(len(groups) - 1))
                        if len(groups) >= 2
                        else plot_w
                    )
                    for m in panel_markers:
                        best_g = min(groups, key=lambda g: abs(m.cx - g.cx))
                        max_x_dist = min(0.48 * min_dx, max(4.5, 0.85 * best_g.width))
                        if abs(m.cx - best_g.cx) <= max_x_dist:
                            best_g.dot_coords.append((m.cx, m.cy))
                            best_g.dot_values.append(ax.y_to_val(m.cy))

                if len(groups) < 2:
                    continue

                # --- Extract Error Bars aligned to bars ---
                min_dx = (
                    min(groups[i + 1].cx - groups[i].cx for i in range(len(groups) - 1))
                    if len(groups) >= 2
                    else plot_w
                )
                panel_h_segs = [
                    s
                    for s in h_segs
                    if plot_x0 - 2.0 <= s.x0
                    and s.x1 <= plot_x1 + 2.0
                    and plot_y0 - 10.0 <= s.y0 <= max(ax.bottom_y, y_zero) + 5.0
                ]
                bracket_bridges = _find_bracket_horizontal_bridges(
                    panel_h_segs,
                    groups,
                    plot_x0,
                    plot_w,
                    y_zero,
                    ax.bottom_y,
                    min_dx,
                )
                raw_panel_v_segs = [
                    s
                    for s in v_segs
                    if plot_x0 + 1.5 <= s.x0 <= plot_x1
                    and plot_y0 - 10.0 <= s.y1
                    and s.y0 <= max(ax.bottom_y, y_zero) + 5.0
                    and not _is_significance_bracket_leg(
                        s,
                        bracket_bridges,
                        panel_h_segs,
                        groups,
                        plot_x0,
                        plot_w,
                        y_zero,
                        ax.bottom_y,
                        min_dx,
                    )
                ]
                panel_v_segs = _merge_vertical_segments(raw_panel_v_segs)

                for g in groups:
                    if g.bar_value is None:
                        continue
                    x_tol = max(2.2, 0.35 * g.width)
                    best_eb: _Segment | None = None
                    best_score = 1e9
                    for s in panel_v_segs:
                        if abs(s.x0 - g.cx) > x_tol:
                            continue
                        # Exclude bar left/right vertical border strokes
                        if abs(s.x0 - g.x0) <= 0.6 or abs(s.x0 - g.x1) <= 0.6:
                            continue
                        seg_len = s.y1 - s.y0
                        if seg_len < 1.2:
                            continue
                        is_up_bar = g.y_tip <= g.y_base
                        two_sided = (s.y0 < g.y_tip - 0.5) and (s.y1 > g.y_tip + 0.5)
                        one_sided_up = is_up_bar and abs(s.y1 - g.y_tip) <= 2.5 and s.y0 < g.y_tip - 0.8
                        one_sided_dn = (not is_up_bar) and abs(s.y0 - g.y_tip) <= 2.5 and s.y1 > g.y_tip + 0.8
                        if not (two_sided or one_sided_up or one_sided_dn):
                            continue
                        if two_sided and ax.scale == "linear":
                            frac = (g.y_tip - s.y0) / max(seg_len, 1e-6)
                            if not (0.22 <= frac <= 0.78):
                                continue
                        sc = abs(s.x0 - g.cx) + (0.0 if two_sided else 0.5)
                        if sc < best_score:
                            best_score = sc
                            best_eb = s

                    if best_eb is not None:
                        is_up_bar = g.y_tip <= g.y_base
                        # Check for T-cap horizontal segment at top (or bottom) of error bar
                        cap_found = any(
                            1.0 <= (hs.x1 - hs.x0) <= max(12.0, 1.2 * g.width)
                            and hs.x0 - 1.0 <= best_eb.x0 <= hs.x1 + 1.0
                            and (abs(hs.y0 - best_eb.y0) <= 1.5 or abs(hs.y0 - best_eb.y1) <= 1.5)
                            for hs in panel_h_segs
                        )
                        g.err_has_cap = cap_found
                        if is_up_bar:
                            up_pt = max(0.0, g.y_tip - best_eb.y0)
                            dn_pt = max(0.0, best_eb.y1 - g.y_tip)
                            err_up = ax.y_to_val(best_eb.y0) - g.bar_value
                            g.err_upper = err_up
                            g.err_upper_pt = up_pt
                            if dn_pt > 0.8:
                                err_dn = g.bar_value - ax.y_to_val(best_eb.y1)
                                g.err_lower = err_dn
                                if ax.scale == "linear":
                                    if abs(err_up - err_dn) / max(abs(err_up), abs(err_dn), 1e-9) <= 0.15:
                                        g.err_half = 0.5 * (err_up + err_dn)
                                    else:
                                        g.err_half = err_up
                                        g.err_asymmetric = True
                                else:
                                    g.err_half = err_up
                            else:
                                g.err_half = err_up
                        else:
                            dn_pt = max(0.0, best_eb.y1 - g.y_tip)
                            err_dn = abs(ax.y_to_val(best_eb.y1) - g.bar_value)
                            g.err_lower = err_dn
                            g.err_upper_pt = dn_pt
                            g.err_half = err_dn

                # --- Extract X-Axis Group Labels ---
                x_label_toks = [
                    t
                    for t in tokens
                    if plot_x0 - 10.0 <= t.cx <= plot_x1 + 10.0
                    and max(ax.bottom_y, y_zero) - 1.5 <= t.y0 <= plot_y1
                    and t.size <= 10.5
                ]
                group_toks: dict[int, list[TextToken]] = defaultdict(list)
                for xt in x_label_toks:
                    best_g = min(groups, key=lambda g: abs(xt.cx - g.cx))
                    if abs(xt.cx - best_g.cx) <= max(6.0, 0.52 * min_dx):
                        # Only take top 2 lines closest to baseline (skip axis title below labels)
                        if xt.y0 <= max(ax.bottom_y, y_zero) + 22.0:
                            group_toks[best_g.index].append(xt)
                for g in groups:
                    toks_g = sorted(group_toks.get(g.index, []), key=lambda t: (t.y0, t.x0))
                    g.label = " ".join(t.text for t in toks_g).strip()

                # --- Extract Significance Annotations & Brackets ---
                bracket_h_segs = [
                    s
                    for s in panel_h_segs
                    if s.y0 < y_zero - 3.0
                    and 5.0 <= (s.x1 - s.x0) <= 0.92 * plot_w
                    and abs(s.y0 - ax.bottom_y) > 3.0
                ]
                # Exclude error-bar T-caps from brackets
                eb_xs = [(g.cx, g.y_tip - g.err_upper_pt) for g in groups if g.err_upper_pt > 0]
                bracket_h_segs = [
                    s
                    for s in bracket_h_segs
                    if not any(
                        abs(0.5 * (s.x0 + s.x1) - gx) <= 2.0
                        and abs(s.y0 - gy) <= 1.5
                        and (s.x1 - s.x0) <= 10.0
                        for gx, gy in eb_xs
                    )
                ]

                annots: list[PDFSignificance] = []
                for tok in tokens:
                    if not (plot_x0 - 4.0 <= tok.cx <= plot_x1 + 4.0):
                        continue
                    if not (plot_y0 - 8.0 <= tok.cy <= y_zero - 2.0):
                        continue
                    sig = _parse_significance_token(tok)
                    if sig is None:
                        continue
                    # Match to closest horizontal bracket directly below the annotation
                    acx = 0.5 * (sig.x0 + sig.x1)
                    best_br = None
                    best_dy = 15.0
                    for br in bracket_h_segs:
                        dy = br.y0 - sig.y1
                        if -3.0 <= dy <= best_dy and (br.x0 - 5.0) <= acx <= (br.x1 + 5.0):
                            # Check that bracket endpoints align to two distinct groups
                            ga = min(groups, key=lambda g: abs(g.cx - br.x0))
                            gb = min(groups, key=lambda g: abs(g.cx - br.x1))
                            tol_x = max(5.0, 0.52 * min_dx)
                            if (
                                ga.index != gb.index
                                and abs(ga.cx - br.x0) <= tol_x
                                and abs(gb.cx - br.x1) <= tol_x
                            ):
                                best_dy = dy
                                best_br = (br, min(ga.index, gb.index), max(ga.index, gb.index))
                    if best_br is not None:
                        br, ia, ib = best_br
                        sig.group_a = ia
                        sig.group_b = ib
                        sig.bracket_x0 = br.x0
                        sig.bracket_x1 = br.x1
                        sig.bracket_y = br.y0
                        annots.append(sig)
                    elif len(groups) == 2:
                        # Unambiguous 2-group panel: centered annotation compares Group 0 vs Group 1
                        if groups[0].cx - 8.0 <= acx <= groups[1].cx + 8.0:
                            sig.group_a = 0
                            sig.group_b = 1
                            sig.bracket_inferred = True
                            annots.append(sig)

                panels.append(
                    PDFPanel(
                        pdf_file=pdf_path.name,
                        page_num=page_idx + 1,
                        panel_id=pid,
                        panel_label_raw=panel_letter,
                        axis=ax,
                        plot_box=(plot_x0, plot_y0, plot_x1, plot_y1),
                        y_zero=y_zero,
                        groups=groups,
                        annotations=annots,
                    )
                )
    finally:
        doc.close()
        shrink_store()

    return panels


# ---------------------------------------------------------------------------
# Component 2: Source Data .xlsx Parser
# ---------------------------------------------------------------------------


_MISSING_CELL_RX = re.compile(
    r"^(?:n/?a|nd|n\.?d\.?|nan|null|none|nil|missing|blank|bdl|lod|lloq|uloq|"
    r"[-–—]+|\*+|ns|n\.?s\.?)$",
    re.IGNORECASE,
)

_EXPLICIT_PANEL_TITLE_RX = re.compile(
    r"^(?:extended\s*data\s*fig(?:ure)?s?\.?|ext\.?\s*data\s*fig(?:ure)?\.?|"
    r"ed\s*fig(?:ure)?\.?|edf|supp(?:lementary|l)?\.?\s*fig(?:ure)?s?\.?|"
    r"s\s*fig(?:ure)?\.?|fig(?:ure)?s?\.?|panel)\s*",
    re.IGNORECASE,
)


def _cell_float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    if isinstance(v, str):
        s = v.strip()
        if not s or len(s) > 24:
            return None
        return parse_numeric_token(s)
    return None


def _is_summary_header(text: str) -> str | None:
    t = (text or "").strip().lower()
    if not t:
        return None
    if re.search(r"\b(?:sem|s\.e\.m\.?|standard\s*error)\b", t):
        return "sem"
    if re.search(r"\b(?:sd|s\.d\.?|stdev|std\.?\s*dev\.?|st\.?\s*dev\.?)\b", t):
        return "sd"
    if re.search(r"\b(?:mean|average|avg|ave)\b", t):
        return "mean"
    if SUMMARY_LABEL_RX.search(t):
        return "other"
    return None


def _extract_block_tables(
    workbook_name: str,
    sheet_name: str,
    panel_id: tuple[str, int, str] | None,
    raw_header: str,
    val_grid: list[list[Any]],
    fml_grid: list[list[Any]],
    row_offset: int,  # 1-based Excel row index of val_grid[0]
) -> list[SDPanelTable]:
    """Parse column-oriented and/or row-oriented group tables from a sheet sub-block."""
    if not val_grid:
        return []
    n_rows = len(val_grid)
    n_cols = max((len(r) for r in val_grid), default=0)
    if n_rows < 2 or n_cols < 2:
        return []

    def get_v(r: int, c: int) -> Any:
        return val_grid[r][c] if c < len(val_grid[r]) else None

    def get_f(r: int, c: int) -> Any:
        if r < len(fml_grid) and c < len(fml_grid[r]):
            return fml_grid[r][c]
        return None

    def is_summary_formula(r: int, c: int) -> bool:
        f = get_f(r, c)
        return isinstance(f, str) and bool(SUMMARY_FORMULA_RX.match(f.strip()))

    tables: list[SDPanelTable] = []

    # --- Try Column-Oriented Parse ---
    # Find the lowest text header row immediately above numeric data (handles 2-level super-headers!)
    header_row_idx = None
    for r in range(min(n_rows - 1, 6)):
        str_cells = [
            c
            for c in range(n_cols)
            if isinstance(get_v(r, c), str) and get_v(r, c).strip() and _cell_float(get_v(r, c)) is None
        ]
        # Count numeric cells in the row immediately below r (or within 2 rows if blank separator)
        num_next = sum(
            1
            for c in str_cells
            if any(_cell_float(get_v(rr, c)) is not None for rr in range(r + 1, min(n_rows, r + 5)))
        )
        if num_next >= 2:
            # If the next row is ALSO a text sub-header row (super-header -> sub-header), advance to it!
            header_row_idx = r
            next_str = sum(
                1
                for c in range(n_cols)
                if isinstance(get_v(r + 1, c), str)
                and get_v(r + 1, c).strip()
                and _cell_float(get_v(r + 1, c)) is None
            )
            next_num = sum(1 for c in range(n_cols) if _cell_float(get_v(r + 1, c)) is not None)
            if next_str >= 2 and next_num == 0 and r + 2 < n_rows:
                continue
            break

    if header_row_idx is not None:
        # Identify summary rows at the bottom (e.g., Mean, SD, SEM)
        summary_rows: dict[int, str] = {}
        for r in range(header_row_idx + 1, n_rows):
            r0 = str(get_v(r, 0) or "").strip()
            sk = _is_summary_header(r0)
            if sk is not None:
                summary_rows[r] = sk

        col_groups: list[SDGroup] = []
        # Check if header row looks like replicate names (e.g. set1, set2, average, stdev)
        hdr_texts = [str(get_v(header_row_idx, c) or "").strip() for c in range(n_cols)]
        rep_hdr_hits = sum(1 for h in hdr_texts if REPLICATE_COL_RX.match(h))
        sum_hdr_hits = sum(1 for h in hdr_texts if _is_summary_header(h) in ("mean", "sd", "sem"))
        looks_row_oriented = (rep_hdr_hits >= 2) or (
            sum_hdr_hits >= 1
            and sum(
                1
                for r in range(header_row_idx + 1, n_rows)
                if isinstance(get_v(r, 0), str)
                and get_v(r, 0).strip()
                and _cell_float(get_v(r, 0)) is None
                and _is_summary_header(get_v(r, 0)) is None
            )
            >= 2
        )

        # Detect Prism merged-header multi-replicate sub-columns:
        # e.g. G4="GroupA", H4=None, I4=None where H and I contain numeric data in the same rows.
        # In that layout, col G alone is only 1/3 of the replicates (2-way grouped table).
        merged_subcol_groups = 0
        for c in range(n_cols - 1):
            if hdr_texts[c] and not hdr_texts[c + 1]:
                if any(_cell_float(get_v(rr, c + 1)) is not None for rr in range(header_row_idx + 1, min(n_rows, header_row_idx + 6))):
                    merged_subcol_groups += 1

        if not looks_row_oriented and merged_subcol_groups < 2:
            embedded_breaks: list[int] = []
            for c in range(n_cols):
                lbl = str(get_v(header_row_idx, c) or "").strip()
                if not lbl:
                    continue
                if _is_summary_header(lbl) is not None or INDEX_LABEL_RX.match(lbl):
                    continue
                vals: list[float] = []
                data_rows: list[int] = []
                has_fml = False
                rep_mean = rep_sd = rep_sem = None
                for r in range(header_row_idx + 1, n_rows):
                    raw_cell = get_v(r, c)
                    fv = _cell_float(raw_cell)
                    if fv is None:
                        if vals and r not in summary_rows and isinstance(raw_cell, str):
                            cell_txt = raw_cell.strip()
                            if (
                                cell_txt
                                and not _MISSING_CELL_RX.match(cell_txt)
                                and _is_summary_header(cell_txt) is None
                            ):
                                # Embedded text sub-header / panel title mid-column: stop
                                # collecting so stacked sub-panels are never concatenated.
                                embedded_breaks.append(r)
                                break
                        continue
                    if r in summary_rows:
                        sk = summary_rows[r]
                        if sk == "mean":
                            rep_mean = fv
                        elif sk == "sd":
                            rep_sd = fv
                        elif sk == "sem":
                            rep_sem = fv
                        continue
                    if is_summary_formula(r, c):
                        continue
                    f_raw = get_f(r, c)
                    if isinstance(f_raw, str) and f_raw.startswith("="):
                        has_fml = True
                    vals.append(fv)
                    data_rows.append(row_offset + r)
                if len(vals) >= 2:
                    col_l = get_column_letter(c + 1)
                    cell_rng = f"{col_l}{min(data_rows)}:{col_l}{max(data_rows)}"
                    col_groups.append(
                        SDGroup(
                            label=lbl,
                            values=vals,
                            cell_range=cell_rng,
                            reported_mean=rep_mean,
                            reported_sd=rep_sd,
                            reported_sem=rep_sem,
                            has_formulas=has_fml,
                        )
                    )
            if len(col_groups) >= 2:
                tables.append(
                    SDPanelTable(
                        workbook=workbook_name,
                        sheet=sheet_name,
                        panel_id=panel_id,
                        raw_header=raw_header,
                        orientation="col",
                        groups=col_groups,
                    )
                )
            if len(embedded_breaks) >= 2:
                next_r = min(embedded_breaks)
                if next_r > header_row_idx + 1 and n_rows - next_r >= 2:
                    sub_tables = _extract_block_tables(
                        workbook_name,
                        sheet_name,
                        panel_id,
                        raw_header,
                        val_grid[next_r:],
                        fml_grid[next_r:] if fml_grid else [],
                        row_offset=row_offset + next_r,
                    )
                    tables.extend(sub_tables)

    # --- Try Row-Oriented Parse ---
    # Each row has group label in col 0 (or first non-empty text col) and replicates across cols
    # Detect summary columns from top header rows, and guard against 2-way grouped merged headers
    # (e.g. R1: [None, 'WT', None, None, None, 'CKO', None, None, None]) where concatenating
    # across columns would falsely combine two separate treatment groups into one row vector!
    summary_cols: dict[int, str] = {}
    hdr_r = header_row_idx if header_row_idx is not None else 0
    row_has_merged_groups = False
    for r in range(min(hdr_r + 1, n_rows)):
        hdr_row_vals = [str(get_v(r, c) or "").strip() for c in range(n_cols)]
        subcol_spans = 0
        for c in range(1, n_cols - 1):
            if (
                hdr_row_vals[c]
                and not hdr_row_vals[c + 1]
                and not REPLICATE_COL_RX.match(hdr_row_vals[c])
                and _is_summary_header(hdr_row_vals[c]) is None
            ):
                if any(
                    _cell_float(get_v(rr, c + 1)) is not None
                    for rr in range(r + 1, min(n_rows, r + 6))
                ):
                    subcol_spans += 1
        if subcol_spans >= 2:
            row_has_merged_groups = True
        for c in range(1, n_cols):
            sk = _is_summary_header(hdr_row_vals[c])
            if sk is not None:
                summary_cols[c] = sk

    row_groups: list[SDGroup] = []
    start_r = (header_row_idx + 1) if header_row_idx is not None else 0
    for r in range(start_r, n_rows) if not row_has_merged_groups else ():
        lbl_raw = get_v(r, 0)
        if not isinstance(lbl_raw, str) or not lbl_raw.strip():
            continue
        lbl = lbl_raw.strip()
        if _cell_float(lbl) is not None:
            continue
        if _is_summary_header(lbl) is not None or INDEX_LABEL_RX.match(lbl):
            continue
        vals = []
        data_cols = []
        has_fml = False
        rep_mean = rep_sd = rep_sem = None
        for c in range(1, n_cols):
            fv = _cell_float(get_v(r, c))
            if fv is None:
                continue
            if c in summary_cols:
                sk = summary_cols[c]
                if sk == "mean":
                    rep_mean = fv
                elif sk == "sd":
                    rep_sd = fv
                elif sk == "sem":
                    rep_sem = fv
                continue
            if is_summary_formula(r, c):
                continue
            f_raw = get_f(r, c)
            if isinstance(f_raw, str) and f_raw.startswith("="):
                has_fml = True
            vals.append(fv)
            data_cols.append(c + 1)
        if len(vals) >= 2:
            excel_r = row_offset + r
            cell_rng = f"{get_column_letter(min(data_cols))}{excel_r}:{get_column_letter(max(data_cols))}{excel_r}"
            row_groups.append(
                SDGroup(
                    label=lbl,
                    values=vals,
                    cell_range=cell_rng,
                    reported_mean=rep_mean,
                    reported_sd=rep_sd,
                    reported_sem=rep_sem,
                    has_formulas=has_fml,
                )
            )
    if len(row_groups) >= 2:
        tables.append(
            SDPanelTable(
                workbook=workbook_name,
                sheet=sheet_name,
                panel_id=panel_id,
                raw_header=raw_header,
                orientation="row",
                groups=row_groups,
            )
        )

    return tables


def _split_sheet_into_blocks(
    val_rows: list[list[Any]],
    fml_rows: list[list[Any]],
    sheet_name: str,
    sheet_pid: tuple[str, int, str] | None,
    sheet_default_fig: tuple[str, int] | None,
) -> list[tuple[tuple[str, int, str] | None, str, int, int]]:
    """Split a worksheet vertically into separate sub-panel blocks.

    Triggers a new block whenever a row is:
    1. An explicit panel-ID title row (e.g. "Fig. 2a", "Figure 2b", single-cell "b"),
    2. After numeric data has appeared: blank row(s) followed by non-summary content,
    3. After numeric data has appeared: an embedded pure-text sub-header/title row
       (e.g. "AF", "CD81", "293T", or repeated column headers "Sal" / "CQ"), or
    4. After numeric data has appeared: a row repeating >= 2 column-header labels
       from the current block in the same columns.
    """
    blocks: list[tuple[tuple[str, int, str] | None, str, int, int]] = []
    cur_pid = sheet_pid
    cur_hdr = sheet_name
    cur_start = 0
    seen_numeric = False
    blank_streak = 0
    first_blank_row: int | None = None
    block_hdr_map: dict[int, str] = {}

    for r_i, row in enumerate(val_rows):
        fml_row = fml_rows[r_i] if r_i < len(fml_rows) else []
        non_empty = [
            (c_i, v)
            for c_i, v in enumerate(row)
            if v is not None and str(v).strip() != ""
        ]
        if not non_empty:
            if seen_numeric:
                if blank_streak == 0:
                    first_blank_row = r_i
                blank_streak += 1
            continue

        num_cols = {c_i for c_i, v in non_empty if _cell_float(v) is not None}
        text_items: list[tuple[int, str]] = []
        for c_i, v in non_empty:
            if isinstance(v, str):
                s = v.strip()
                if s and _cell_float(s) is None and not _MISSING_CELL_RX.match(s):
                    text_items.append((c_i, s))

        first_txt = text_items[0][1] if text_items else ""
        has_summary_formula = any(
            isinstance(fv, str) and bool(SUMMARY_FORMULA_RX.match(fv.strip()))
            for fv in fml_row
        )
        is_summary_row = (
            bool(first_txt and _is_summary_header(first_txt) is not None)
            or has_summary_formula
        )

        # 1) Explicit panel-ID title row (single string OR 0-numeric row starting with "Fig. 2a" / "Panel b")
        explicit_pid: tuple[str, int, str] | None = None
        explicit_txt = ""
        if len(non_empty) == 1 and isinstance(non_empty[0][1], str):
            txt = non_empty[0][1].strip()
            cand_pid = parse_panel_id(txt, default_fig=sheet_default_fig)
            if cand_pid is not None and cand_pid[2]:
                explicit_pid = cand_pid
                explicit_txt = txt
        elif not num_cols and text_items and _EXPLICIT_PANEL_TITLE_RX.match(first_txt):
            cand_pid = parse_panel_id(first_txt, default_fig=sheet_default_fig)
            if cand_pid is not None and cand_pid[2]:
                explicit_pid = cand_pid
                explicit_txt = first_txt

        if explicit_pid is not None:
            end_r = first_blank_row if (blank_streak > 0 and first_blank_row is not None) else r_i
            if end_r > cur_start:
                blocks.append((cur_pid, cur_hdr, cur_start, end_r))
            cur_pid = explicit_pid
            cur_hdr = explicit_txt
            cur_start = r_i + 1
            seen_numeric = False
            blank_streak = 0
            first_blank_row = None
            block_hdr_map = {}
            continue

        # 2) Stacked sub-panel separators after numeric data has been seen
        if seen_numeric and not is_summary_row:
            repeated_hdr_hits = sum(
                1
                for c_i, s in text_items
                if c_i in block_hdr_map and norm_label(s) == block_hdr_map[c_i] and block_hdr_map[c_i]
            )
            is_blank_break = blank_streak >= 1
            is_pure_text_break = (len(num_cols) == 0) and (len(text_items) >= 1)
            is_repeated_hdr_break = len(block_hdr_map) >= 2 and repeated_hdr_hits >= 2

            if is_blank_break or is_pure_text_break or is_repeated_hdr_break:
                end_r = first_blank_row if (blank_streak > 0 and first_blank_row is not None) else r_i
                if end_r > cur_start:
                    blocks.append((cur_pid, cur_hdr, cur_start, end_r))
                if len(num_cols) == 0 and len(text_items) == 1:
                    sub_txt = text_items[0][1]
                    sub_pid = parse_panel_id(sub_txt, default_fig=sheet_default_fig)
                    cur_pid = sub_pid if (sub_pid is not None and sub_pid[2]) else sheet_pid
                    cur_hdr = sub_txt
                else:
                    cur_hdr = sheet_name
                cur_start = r_i
                seen_numeric = False
                blank_streak = 0
                first_blank_row = None
                block_hdr_map = {}

        blank_streak = 0
        first_blank_row = None
        if len(num_cols) >= 1 and not is_summary_row:
            seen_numeric = True
        elif not seen_numeric and len(text_items) >= 2 and not is_summary_row:
            block_hdr_map = {c_i: norm_label(s) for c_i, s in text_items}

    if cur_start < len(val_rows):
        blocks.append((cur_pid, cur_hdr, cur_start, len(val_rows)))
    return blocks


def parse_source_data_workbook(xlsx_path: Path) -> list[SDPanelTable]:
    """Load an Excel Source Data workbook (both values and formulas) and extract panel tables."""
    tables: list[SDPanelTable] = []
    try:
        if xlsx_path.stat().st_size > 25 * 1024 * 1024:
            LOG.debug("Skipping oversize workbook (>25 MB): %s", xlsx_path)
            return tables
    except OSError:
        return tables
    file_pid = parse_panel_id(xlsx_path.stem)
    file_default_fig = (file_pid[0], file_pid[1]) if file_pid is not None else None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            wb_val = openpyxl.load_workbook(str(xlsx_path), data_only=True, read_only=True)
    except Exception as exc:
        LOG.debug("Failed to open workbook (values) %s: %s", xlsx_path, exc)
        return tables

    wb_fml = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            wb_fml = openpyxl.load_workbook(str(xlsx_path), data_only=False, read_only=True)
    except Exception:
        wb_fml = None

    try:
        for s_idx, sheet_name in enumerate(wb_val.sheetnames[:MAX_SHEETS]):
            ws_val = wb_val[sheet_name]
            ws_fml = wb_fml[sheet_name] if (wb_fml and sheet_name in wb_fml.sheetnames) else None

            val_rows: list[list[Any]] = []
            for r_i, row in enumerate(ws_val.iter_rows(max_row=MAX_ROWS, max_col=MAX_COLS, values_only=True)):
                val_rows.append(list(row))
                if r_i + 1 >= MAX_ROWS:
                    break

            fml_rows: list[list[Any]] = []
            if ws_fml is not None:
                for r_i, row in enumerate(ws_fml.iter_rows(max_row=len(val_rows), max_col=MAX_COLS, values_only=True)):
                    fml_rows.append(list(row))
                    if r_i + 1 >= len(val_rows):
                        break

            if not val_rows:
                continue

            sheet_pid = parse_panel_id(sheet_name, default_fig=file_default_fig)
            sheet_default_fig = (
                (sheet_pid[0], sheet_pid[1]) if sheet_pid is not None else file_default_fig
            )

            blocks = _split_sheet_into_blocks(
                val_rows, fml_rows, sheet_name, sheet_pid, sheet_default_fig
            )

            prev_col_hdr_row: list[Any] | None = None
            prev_min_c: int | None = None

            for b_pid, b_hdr, r0, r1 in blocks:
                # Trim leading/trailing empty rows
                while r0 < r1 and not any(v is not None and str(v).strip() != "" for v in val_rows[r0]):
                    r0 += 1
                while r1 > r0 and not any(v is not None and str(v).strip() != "" for v in val_rows[r1 - 1]):
                    r1 -= 1
                if r1 - r0 < 2:
                    continue
                sub_val = val_rows[r0:r1]
                sub_fml = fml_rows[r0:r1] if fml_rows else []
                # Trim leading completely empty columns
                min_c = min(
                    (
                        c
                        for row in sub_val
                        for c, v in enumerate(row)
                        if v is not None and str(v).strip() != ""
                    ),
                    default=0,
                )
                if min_c > 0:
                    sub_val = [row[min_c:] for row in sub_val]
                    sub_fml = [row[min_c:] for row in sub_fml]
                extracted = _extract_block_tables(
                    xlsx_path.name,
                    sheet_name,
                    b_pid,
                    b_hdr,
                    sub_val,
                    sub_fml,
                    row_offset=r0 + 1,
                )
                # If a stacked numeric sub-block has no header row of its own (e.g. separated
                # only by blank row(s) from the preceding sub-panel), inherit column headers
                # from the preceding column-oriented block when columns align.
                if (
                    not extracted
                    and prev_col_hdr_row is not None
                    and prev_min_c == min_c
                    and sum(1 for v in sub_val[0] if _cell_float(v) is not None) >= 2
                ):
                    extracted = _extract_block_tables(
                        xlsx_path.name,
                        sheet_name,
                        b_pid,
                        b_hdr,
                        [prev_col_hdr_row] + sub_val,
                        ([[None] * len(prev_col_hdr_row)] + sub_fml) if sub_fml else [],
                        row_offset=r0,
                    )
                else:
                    if any(t.orientation == "col" for t in extracted):
                        # Capture the column header row for potential headerless stacked blocks below
                        hdr_cand = None
                        for rr in range(min(len(sub_val) - 1, 6)):
                            n_str = sum(
                                1
                                for v in sub_val[rr]
                                if isinstance(v, str) and v.strip() and _cell_float(v) is None
                            )
                            n_num = sum(1 for v in sub_val[rr] if _cell_float(v) is not None)
                            if n_str >= 2 and n_num == 0:
                                hdr_cand = sub_val[rr]
                        if hdr_cand is not None:
                            prev_col_hdr_row = hdr_cand
                            prev_min_c = min_c
                    elif any(t.orientation == "row" for t in extracted):
                        prev_col_hdr_row = None
                        prev_min_c = None

                tables.extend(extracted)
    finally:
        wb_val.close()
        if wb_fml is not None:
            wb_fml.close()

    return tables


# ---------------------------------------------------------------------------
# Component 3: JATS XML Caption Parser
# ---------------------------------------------------------------------------


def _extract_error_claim(text: str) -> str | None:
    if not text:
        return None
    if OTHER_ERR_CLAIM_RX.search(text):
        return "other"
    has_sd = bool(SD_CLAIM_RX.search(text))
    has_sem = bool(SEM_CLAIM_RX.search(text))
    if has_sd and has_sem:
        return "ambiguous"
    if has_sd:
        return "sd"
    if has_sem:
        return "sem"
    return None


def _split_caption_by_panel(text: str) -> dict[str, str]:
    """Split a figure caption into per-panel segments like '(a) ... (b) ...' or 'a, ... b, ...'."""
    out: dict[str, str] = {}
    matches = list(
        re.finditer(
            r"(?:^|[.;\s])(?:\(([a-zA-Z])\)|\b([a-z])\s*[,)])\s+",
            text,
        )
    )
    for i, m in enumerate(matches):
        letter = (m.group(1) or m.group(2) or "").lower()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        seg = text[start:end].strip()
        if letter and letter not in out:
            out[letter] = seg
    return out


def parse_jats_captions(xml_paths: Iterable[Path]) -> dict[tuple[str, int], CaptionInfo]:
    """Parse figure captions from JATS XML files keyed by (kind, fig_num)."""
    result: dict[tuple[str, int], CaptionInfo] = {}
    for xp in xml_paths:
        try:
            body = xp.read_bytes()
            root = ET.fromstring(body)
        except Exception as exc:
            LOG.debug("Failed to parse XML %s: %s", xp, exc)
            continue

        for fig in root.findall(".//{*}fig"):
            label_el = fig.find("{*}label")
            cap_el = fig.find("{*}caption")
            label_txt = " ".join(label_el.itertext()).strip() if label_el is not None else ""
            cap_txt = " ".join(cap_el.itertext()).strip() if cap_el is not None else ""
            combined = f"{label_txt} {cap_txt}".strip()
            pid = parse_panel_id(label_txt) or parse_panel_id(cap_txt[:80])
            if pid is None:
                continue
            key = (pid[0], pid[1])
            stated_ns = [int(m.group(1)) for m in CAPTION_N_RX.finditer(combined) if 2 <= int(m.group(1)) <= 500]
            result[key] = CaptionInfo(
                panel_id=(pid[0], pid[1], ""),
                full_text=combined,
                error_claim=_extract_error_claim(combined),
                one_sided=bool(ONE_SIDED_RX.search(combined)),
                mentions_tech_reps=bool(TECH_REP_RX.search(combined)),
                stated_ns=stated_ns,
                panel_texts=_split_caption_by_panel(cap_txt),
            )
    return result


# ---------------------------------------------------------------------------
# Statistical Re-computation Suite
# ---------------------------------------------------------------------------


def compute_all_two_group_tests(
    a: list[float],
    b: list[float],
    all_panel_groups: list[list[float]] | None = None,
    include_one_sided: bool = False,
) -> dict[str, float]:
    """Compute all plausible parametric and nonparametric two-group p-values."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    if len(xa) < 2 or len(xb) < 2:
        return {}

    out: dict[str, float] = {}

    def record(name: str, pval: Any) -> None:
        try:
            p = float(pval)
            if math.isfinite(p) and 0.0 <= p <= 1.0:
                out[name] = p
                if include_one_sided:
                    out[name + "_one_sided"] = min(1.0, 0.5 * p)
        except (TypeError, ValueError):
            pass

    # If both arrays are identical constants, p = 1.0
    if np.ptp(xa) == 0.0 and np.ptp(xb) == 0.0:
        if xa[0] == xb[0]:
            return {"student_t": 1.0, "welch_t": 1.0, "mann_whitney_u": 1.0}
        return {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # 1. Student's two-sample t-test
        res = stats.ttest_ind(xa, xb, equal_var=True)
        record("student_t", res.pvalue)

        # 2. Welch's two-sample t-test
        res_w = stats.ttest_ind(xa, xb, equal_var=False)
        record("welch_t", res_w.pvalue)

        # 3. Mann-Whitney U test (two-sided)
        try:
            res_u = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            record("mann_whitney_u", res_u.pvalue)
        except ValueError:
            pass

        # 4. Paired t-test (and Wilcoxon signed-rank) when equal n
        if len(xa) == len(xb):
            diffs = xa - xb
            if np.ptp(diffs) > 0:
                res_p = stats.ttest_rel(xa, xb)
                record("paired_t", res_p.pvalue)
            elif diffs[0] == 0:
                record("paired_t", 1.0)
            if len(xa) >= 6 and np.any(diffs != 0):
                try:
                    res_wx = stats.wilcoxon(xa, xb, alternative="two-sided")
                    record("wilcoxon", res_wx.pvalue)
                except ValueError:
                    pass

        # 5. Log-transformed t-tests when all values strictly positive
        if np.all(xa > 0) and np.all(xb > 0):
            lxa, lxb = np.log(xa), np.log(xb)
            if np.ptp(lxa) > 0 or np.ptp(lxb) > 0:
                record("log_student_t", stats.ttest_ind(lxa, lxb, equal_var=True).pvalue)
                record("log_welch_t", stats.ttest_ind(lxa, lxb, equal_var=False).pvalue)
                if len(lxa) == len(lxb) and np.ptp(lxa - lxb) > 0:
                    record("log_paired_t", stats.ttest_rel(lxa, lxb).pvalue)

        # 6. Pooled-variance one-way ANOVA Fisher's LSD (strict lower bound for Tukey/Dunnett/Bonferroni/Sidak)
        if all_panel_groups and len(all_panel_groups) >= 3:
            valid_gs = [np.asarray(g, dtype=float) for g in all_panel_groups if len(g) >= 2]
            df_within = sum(len(g) - 1 for g in valid_gs)
            if df_within >= 2:
                ss_within = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in valid_gs)
                mse = ss_within / df_within
                if mse > 0:
                    se = math.sqrt(mse * (1.0 / len(xa) + 1.0 / len(xb)))
                    t_stat = abs(float(np.mean(xa) - np.mean(xb))) / se
                    p_lsd = 2.0 * float(stats.t.sf(t_stat, df_within))
                    record("anova_lsd_t", p_lsd)

    return out


# ---------------------------------------------------------------------------
# Panel Matching & Contradiction Detectors
# ---------------------------------------------------------------------------


def _rel_err(measured: float, expected: float, axis_span: float) -> float:
    denom = max(abs(expected), 0.05 * max(axis_span, 1e-9), 1e-9)
    return abs(measured - expected) / denom


def _align_groups(
    pdf_panel: PDFPanel, sd_table: SDPanelTable
) -> list[tuple[PDFBarGroup, SDGroup]] | None:
    """Align PDF groups to Source Data groups cleanly (never blindly permuting)."""
    pgs = pdf_panel.groups
    sgs = sd_table.groups
    if len(pgs) != len(sgs) or len(pgs) < 2:
        return None
    # Check direct left-to-right alignment
    direct = list(zip(pgs, sgs))
    # If PDF labels exist and explicitly match a clean permutation (>= 80% strong match), allow it
    labeled_pdf = [g for g in pgs if g.label]
    if len(labeled_pdf) == len(pgs):
        direct_sim = float(np.mean([label_similarity(pg.label, sg.label) for pg, sg in direct]))
        if direct_sim < 0.7:
            # Check if a 1-to-1 greedy label match is dramatically better (>= 0.85)
            used: set[int] = set()
            perm_pairs: list[tuple[PDFBarGroup, SDGroup]] = []
            sims: list[float] = []
            for pg in pgs:
                best_j = None
                best_s = 0.0
                for j, sg in enumerate(sgs):
                    if j in used:
                        continue
                    sim = label_similarity(pg.label, sg.label)
                    if sim > best_s:
                        best_s = sim
                        best_j = j
                if best_j is not None and best_s >= 0.75:
                    used.add(best_j)
                    perm_pairs.append((pg, sgs[best_j]))
                    sims.append(best_s)
            if len(perm_pairs) == len(pgs) and float(np.mean(sims)) >= 0.85:
                return perm_pairs
    return direct


def _best_unit_scale(
    pairs: list[tuple[PDFBarGroup, SDGroup]], axis: AxisCalibration
) -> float:
    """Detect exact percent-vs-fraction unit scale (1.0, 100.0, or 0.01) if it makes bars align tightly."""
    span = axis.span_data

    def score_scale(f: float) -> tuple[int, float]:
        errs = []
        for pg, sg in pairs:
            if pg.bar_value is not None:
                errs.append(_rel_err(pg.bar_value, sg.mean * f, span))
            elif pg.dot_values:
                errs.append(_rel_err(float(np.mean(pg.dot_values)), sg.mean * f, span))
        if not errs:
            return 0, 1.0
        tight = sum(1 for e in errs if e < 0.04)
        return tight, float(np.median(errs))

    base_tight, base_med = score_scale(1.0)
    if base_med < 0.05:
        return 1.0
    best_f = 1.0
    best_tight, best_med = base_tight, base_med
    for f in (100.0, 0.01):
        t, m = score_scale(f)
        if t >= 2 and m < 0.04 and (t > best_tight or (t == best_tight and m < best_med * 0.5)):
            best_f, best_tight, best_med = f, t, m
    return best_f


def _alignment_quality(
    pairs: list[tuple[PDFBarGroup, SDGroup]], axis: AxisCalibration
) -> tuple[int, int, float, float, float]:
    """Return (n_tight_bars_2pct, n_bar_pairs, median_rel_err, avg_label_sim, unit_scale)."""
    span = axis.span_data
    scale = _best_unit_scale(pairs, axis)
    bar_errs: list[float] = []
    for pg, sg in pairs:
        if pg.bar_value is not None:
            bar_errs.append(_rel_err(pg.bar_value, sg.mean * scale, span))
        elif pg.dot_values:
            bar_errs.append(_rel_err(float(np.mean(pg.dot_values)), sg.mean * scale, span))
    n_tight = sum(1 for e in bar_errs if e < 0.02)
    med_err = float(np.median(bar_errs)) if bar_errs else 1.0
    lbl_sim = float(np.mean([label_similarity(pg.label, sg.label) for pg, sg in pairs]))
    return n_tight, len(bar_errs), med_err, lbl_sim, scale


def _match_panels_to_tables(
    pdf_panels: list[PDFPanel], sd_tables: list[SDPanelTable]
) -> list[tuple[PDFPanel, SDPanelTable, list[tuple[PDFBarGroup, SDGroup]], bool]]:
    """Match each PDF panel to its best Source Data table with strict panel-ID / alignment gating."""
    matches: list[tuple[PDFPanel, SDPanelTable, list[tuple[PDFBarGroup, SDGroup]], bool]] = []
    for panel in pdf_panels:
        best_choice = None
        best_rank = (-1, -1, -1.0, -1.0)
        for tbl in sd_tables:
            # Strict Panel ID gating:
            # 1) Exact (kind, fig_num, panel_letter) match when both have panel_id + letter
            # 2) Same (kind, fig_num) when one lacks panel_letter (e.g. sheet named "Figure 1")
            # 3) If panel_id is missing on PDF (e.g. standalone figure PDF without caption), allow
            #    matching ONLY if tight bar heights (< 2% across >= 3 bars) OR strong label match proves it!
            exact_pid = False
            if panel.panel_id is not None and tbl.panel_id is not None:
                pk, pf, pl = panel.panel_id
                tk, tf, tl = tbl.panel_id
                if pk != tk or pf != tf:
                    continue
                if pl and tl and pl != tl:
                    continue
                exact_pid = bool(pl and tl and pl == tl)
            elif panel.panel_id is not None and tbl.panel_id is None:
                # Sheet had no figure ID; allow only if tight proof
                exact_pid = False

            pairs = _align_groups(panel, tbl)
            if pairs is None:
                continue
            n_tight, n_bars, med_err, lbl_sim, _scale = _alignment_quality(pairs, panel.axis)
            # Without exact panel_id match, require airtight proof of match:
            # >= 3 bars within 2% OR (all bars within 3% AND strong label match >= 0.6)
            if not exact_pid:
                if not (n_tight >= 3 or (n_bars >= 2 and med_err < 0.03 and lbl_sim >= 0.6)):
                    continue

            rank = (int(exact_pid), n_tight, -med_err, lbl_sim)
            if rank > best_rank:
                best_rank = rank
                best_choice = (panel, tbl, pairs, exact_pid)
        if best_choice is not None:
            matches.append(best_choice)
    return matches


def _panel_caption_info(
    panel: PDFPanel, captions: dict[tuple[str, int], CaptionInfo]
) -> tuple[str | None, bool, bool, list[int], str]:
    """Return (error_claim, one_sided, mentions_tech_reps, stated_ns, excerpt)."""
    if panel.panel_id is None:
        return None, False, False, [], ""
    cap = captions.get((panel.panel_id[0], panel.panel_id[1]))
    if cap is None:
        return None, False, False, [], ""
    letter = panel.panel_id[2]
    seg = cap.panel_texts.get(letter, "") if letter else ""
    # Check panel-specific claim first; fall back to whole-figure caption claim
    seg_err = _extract_error_claim(seg) if seg else None
    err_claim = seg_err if seg_err is not None else cap.error_claim
    # Panel-specific stated n takes precedence over figure-wide stated n
    seg_ns = [int(m.group(1)) for m in CAPTION_N_RX.finditer(seg) if 2 <= int(m.group(1)) <= 500] if seg else []
    stated_ns = seg_ns if seg_ns else cap.stated_ns
    excerpt = (seg or cap.full_text)[:320]
    return err_claim, cap.one_sided, cap.mentions_tech_reps, stated_ns, excerpt


def _check_phantom_significance(
    panel: PDFPanel,
    tbl: SDPanelTable,
    pairs: list[tuple[PDFBarGroup, SDGroup]],
    exact_pid: bool,
    one_sided: bool,
    caption_excerpt: str,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if not panel.annotations:
        return hits

    span = panel.axis.span_data
    n_tight, n_bars, med_err, lbl_sim, unit_scale = _alignment_quality(pairs, panel.axis)
    # Require verified panel alignment before checking p-values
    if not (n_tight >= 2 or (exact_pid and med_err < 0.05)):
        return hits

    all_sd_vals = [sg.values for _, sg in pairs]
    for ann in panel.annotations:
        if ann.kind == "ns" or ann.kind == "gt":
            continue
        if ann.group_a is None or ann.group_b is None:
            continue
        if ann.group_a >= len(pairs) or ann.group_b >= len(pairs):
            continue
        pg_a, sg_a = pairs[ann.group_a]
        pg_b, sg_b = pairs[ann.group_b]
        if sg_a.n < 2 or sg_b.n < 2 or (sg_a.n + sg_b.n) < 4:
            continue

        # Verify the two compared groups themselves match the PDF bars/dots reasonably (< 8%)
        for pg_x, sg_x in ((pg_a, sg_a), (pg_b, sg_b)):
            if pg_x.bar_value is not None and _rel_err(pg_x.bar_value, sg_x.mean * unit_scale, span) > 0.08:
                break
        else:
            tests = compute_all_two_group_tests(
                sg_a.values,
                sg_b.values,
                all_panel_groups=all_sd_vals,
                include_one_sided=one_sided,
            )
            if not tests:
                continue
            min_p_name = min(tests, key=lambda k: tests[k])
            min_p = tests[min_p_name]

            # Condition A: Printed significance (* / p < 0.05 / exact p < 0.05) while ALL tests >= 0.10
            claims_sig = (
                ann.kind == "stars"
                or (ann.kind == "lt" and ann.p_value is not None and ann.p_value <= 0.05 + 1e-9)
                or (ann.kind == "exact" and ann.p_value is not None and ann.p_value < 0.05)
            )
            cond_a = claims_sig and min_p >= 0.10

            # Condition B: Printed exact p = X (< 0.05) differs from ALL tests by > 3x AND crosses 0.05
            cond_b = (
                ann.kind == "exact"
                and ann.p_value is not None
                and ann.p_value < 0.05
                and min_p > 0.05
                and (min_p / max(ann.p_value, 1e-12)) > 3.0
            )
            if not (cond_a or cond_b):
                continue

            ratio = (min_p / max(ann.p_value, 1e-12)) if (ann.p_value and ann.p_value > 0) else None
            score = 0.96 if cond_a and min_p >= 0.20 else 0.93 if cond_a else 0.90
            panel_name = format_panel_id(panel.panel_id or tbl.panel_id, tbl.sheet)
            summary = (
                f"{panel_name}: figure prints '{ann.raw_text}' between '{sg_a.label}' (n={sg_a.n}) "
                f"and '{sg_b.label}' (n={sg_b.n}), whereas all standard tests on Source Data yield "
                f"p >= {min_p:.4f} (lowest: {min_p_name}={min_p:.4f})"
            )
            hits.append(
                {
                    "module": MODULE,
                    "rule": "fig_vs_sd_phantom_significance",
                    "score": round(score, 4),
                    "summary": summary,
                    "panel": panel_name,
                    "pdf_file": panel.pdf_file,
                    "pdf_page": panel.page_num,
                    "workbook": tbl.workbook,
                    "sheet": tbl.sheet,
                    "cells": f"{sg_a.cell_range}, {sg_b.cell_range}",
                    "axis_calibration": panel.axis.to_dict(),
                    "annotation": {
                        "raw_text": ann.raw_text,
                        "kind": ann.kind,
                        "printed_p": ann.p_value,
                        "stars": ann.stars,
                        "bracket_inferred": ann.bracket_inferred,
                    },
                    "group_a": {
                        "label": sg_a.label,
                        "pdf_label": pg_a.label,
                        "n": sg_a.n,
                        "mean": round(sg_a.mean, 6),
                        "sd": round(sg_a.sd, 6),
                        "pdf_bar": round(pg_a.bar_value, 6) if pg_a.bar_value is not None else None,
                        "cells": sg_a.cell_range,
                    },
                    "group_b": {
                        "label": sg_b.label,
                        "pdf_label": pg_b.label,
                        "n": sg_b.n,
                        "mean": round(sg_b.mean, 6),
                        "sd": round(sg_b.sd, 6),
                        "pdf_bar": round(pg_b.bar_value, 6) if pg_b.bar_value is not None else None,
                        "cells": sg_b.cell_range,
                    },
                    "tests": {k: round(v, 6) for k, v in tests.items()},
                    "min_p": round(min_p, 6),
                    "min_p_test": min_p_name,
                    "p_ratio": round(ratio, 2) if ratio is not None else None,
                    "trigger": "all_tests_ge_0.10" if cond_a else "exact_p_gt_3x_crossing_0.05",
                    "caption_excerpt": caption_excerpt,
                }
            )
    return hits


def _check_sd_sem_or_bar_mismatch(
    panel: PDFPanel,
    tbl: SDPanelTable,
    pairs: list[tuple[PDFBarGroup, SDGroup]],
    error_claim: str | None,
    caption_excerpt: str,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    bar_pairs = [(pg, sg) for pg, sg in pairs if pg.bar_value is not None]
    if len(bar_pairs) < 3:
        return hits

    span = panel.axis.span_data
    unit_scale = _best_unit_scale(bar_pairs, panel.axis)
    bar_rels = [
        (pg, sg, _rel_err(pg.bar_value, sg.mean * unit_scale, span))  # type: ignore[arg-type]
        for pg, sg in bar_pairs
    ]
    tight_bars = [item for item in bar_rels if item[2] < 0.02]
    if len(tight_bars) < 3:
        # Must prove airtight panel/axis alignment with >= 3 bars matching < 2%
        return hits

    panel_name = format_panel_id(panel.panel_id or tbl.panel_id, tbl.sheet)
    cells_all = ", ".join(sg.cell_range for _, sg in bar_pairs)

    # --- Sub-case A: SD vs SEM Swap ---
    if error_claim in ("sd", "sem") and len(tight_bars) == len(bar_pairs):
        swap_rows = []
        for pg, sg, rel_b in bar_rels:
            if pg.err_half is None or pg.err_half <= 0 or pg.err_upper_pt < 2.0:
                continue
            sd_scaled = sg.sd * unit_scale
            sem_scaled = sg.sem * unit_scale
            if sg.n < 4 or sd_scaled <= 0 or sem_scaled <= 0:
                continue
            sqrt_n = math.sqrt(sg.n)
            if error_claim == "sd":
                # Caption claims SD, check if plotted error bar actually matches SEM within 5%
                # (equivalently sd / eb within 5% of sqrt(n))
                ratio_err = abs((sd_scaled / pg.err_half) - sqrt_n) / sqrt_n
                sem_rel = abs(pg.err_half - sem_scaled) / sem_scaled
                if ratio_err <= 0.05 and sem_rel <= 0.05:
                    swap_rows.append(
                        {
                            "group": sg.label,
                            "cells": sg.cell_range,
                            "n": sg.n,
                            "sqrt_n": round(sqrt_n, 4),
                            "pdf_bar": round(pg.bar_value, 4),  # type: ignore[arg-type]
                            "sd_mean": round(sg.mean * unit_scale, 4),
                            "pdf_err": round(pg.err_half, 4),
                            "sd_sd": round(sd_scaled, 4),
                            "sd_sem": round(sem_scaled, 4),
                            "ratio_sd_to_pdf_err": round(sd_scaled / pg.err_half, 4),
                            "ratio_rel_err": round(ratio_err, 4),
                        }
                    )
            else:
                # Caption claims SEM, check if plotted error bar actually matches SD within 5%
                ratio_err = abs((pg.err_half / sem_scaled) - sqrt_n) / sqrt_n
                sd_rel = abs(pg.err_half - sd_scaled) / sd_scaled
                if ratio_err <= 0.05 and sd_rel <= 0.05:
                    swap_rows.append(
                        {
                            "group": sg.label,
                            "cells": sg.cell_range,
                            "n": sg.n,
                            "sqrt_n": round(sqrt_n, 4),
                            "pdf_bar": round(pg.bar_value, 4),  # type: ignore[arg-type]
                            "sd_mean": round(sg.mean * unit_scale, 4),
                            "pdf_err": round(pg.err_half, 4),
                            "sd_sd": round(sd_scaled, 4),
                            "sd_sem": round(sem_scaled, 4),
                            "ratio_pdf_err_to_sem": round(pg.err_half / sem_scaled, 4),
                            "ratio_rel_err": round(ratio_err, 4),
                        }
                    )

        if len(swap_rows) >= 3:
            plotted_metric = "SEM" if error_claim == "sd" else "SD"
            claimed_metric = error_claim.upper()
            summary = (
                f"{panel_name}: bar heights match Source Data means (<2% error across {len(tight_bars)} bars), "
                f"but error bars match {plotted_metric} (sqrt(n) ratio within 5% across {len(swap_rows)} bars, n>=4) "
                f"while caption states {claimed_metric}"
            )
            hits.append(
                {
                    "module": MODULE,
                    "rule": "fig_vs_sd_sd_sem_or_bar_mismatch",
                    "subtype": "sd_sem_swap",
                    "score": 0.95,
                    "summary": summary,
                    "panel": panel_name,
                    "pdf_file": panel.pdf_file,
                    "pdf_page": panel.page_num,
                    "workbook": tbl.workbook,
                    "sheet": tbl.sheet,
                    "cells": cells_all,
                    "axis_calibration": panel.axis.to_dict(),
                    "caption_claim": claimed_metric,
                    "plotted_metric": plotted_metric,
                    "measured_vs_computed": swap_rows,
                    "caption_excerpt": caption_excerpt,
                }
            )

    # --- Sub-case B1: Selective Bar Height Divergence (> 15% while >= 3 siblings match < 2%) ---
    diverging_bars = []
    for pg, sg, rel_b in bar_rels:
        if rel_b <= 0.15:
            continue
        # Ensure visually unmistakable PDF height difference (>= 3.0 pt)
        exp_mean = sg.mean * unit_scale
        exp_y = panel.axis.val_to_y(exp_mean)
        pt_diff = abs(pg.y_tip - exp_y)
        if pt_diff < 3.0:
            continue
        # Guard: ensure the bar doesn't simply match the median
        med_rel = _rel_err(pg.bar_value, sg.median * unit_scale, span)  # type: ignore[arg-type]
        if med_rel <= 0.10:
            continue
        diverging_bars.append(
            {
                "group": sg.label,
                "pdf_label": pg.label,
                "cells": sg.cell_range,
                "n": sg.n,
                "pdf_bar": round(pg.bar_value, 4),  # type: ignore[arg-type]
                "sd_mean": round(exp_mean, 4),
                "sd_median": round(sg.median * unit_scale, 4),
                "rel_err": round(rel_b, 4),
                "pt_diff": round(pt_diff, 2),
            }
        )

    if diverging_bars:
        siblings = [
            {
                "group": sg.label,
                "cells": sg.cell_range,
                "pdf_bar": round(pg.bar_value, 4),  # type: ignore[arg-type]
                "sd_mean": round(sg.mean * unit_scale, 4),
                "rel_err": round(rel_b, 4),
            }
            for pg, sg, rel_b in tight_bars
        ]
        worst = max(diverging_bars, key=lambda d: d["rel_err"])
        summary = (
            f"{panel_name}: {len(tight_bars)} sibling bars match Source Data means (<2% error), "
            f"but '{worst['group']}' bar measures {worst['pdf_bar']} vs Source Data mean {worst['sd_mean']} "
            f"({worst['rel_err']*100:.1f}% discrepancy, {worst['pt_diff']:.1f} pt)"
        )
        hits.append(
            {
                "module": MODULE,
                "rule": "fig_vs_sd_sd_sem_or_bar_mismatch",
                "subtype": "selective_bar_mismatch",
                "score": round(min(0.98, 0.90 + 0.1 * min(worst["rel_err"], 0.8)), 4),
                "summary": summary,
                "panel": panel_name,
                "pdf_file": panel.pdf_file,
                "pdf_page": panel.page_num,
                "workbook": tbl.workbook,
                "sheet": tbl.sheet,
                "cells": cells_all,
                "axis_calibration": panel.axis.to_dict(),
                "measured_vs_computed": {
                    "diverging_bars": diverging_bars,
                    "matching_siblings": siblings,
                },
                "caption_excerpt": caption_excerpt,
            }
        )
        return hits  # Already emitted for this panel

    # --- Sub-case B2: Selective Error-Bar Divergence (> 15% while >= 3 siblings match metric < 3%) ---
    eb_pairs = [
        (pg, sg)
        for pg, sg, _ in tight_bars
        if pg.err_half is not None and pg.err_half > 0 and sg.n >= 3 and sg.sd > 0
    ]
    if len(eb_pairs) >= 4:
        for metric_name, fn in (("SD", lambda s: s.sd * unit_scale), ("SEM", lambda s: s.sem * unit_scale)):
            tight_eb = []
            div_eb = []
            for pg, sg in eb_pairs:
                exp_e = fn(sg)
                if exp_e <= 0:
                    continue
                rel_e = abs(pg.err_half - exp_e) / exp_e  # type: ignore[operator]
                if rel_e < 0.03:
                    tight_eb.append((pg, sg, exp_e, rel_e))
                elif rel_e > 0.15:
                    # Must differ by >= 3.0 pt in PDF space AND not match SD, SD_pop, or SEM within 10%
                    exp_pt = abs(
                        panel.axis.val_to_y(sg.mean * unit_scale + exp_e)
                        - panel.axis.val_to_y(sg.mean * unit_scale)
                    )
                    pt_diff = abs(pg.err_upper_pt - exp_pt)
                    other_match = any(
                        alt > 0 and abs(pg.err_half - alt) / alt <= 0.10  # type: ignore[operator]
                        for alt in (sg.sd * unit_scale, sg.sd_pop * unit_scale, sg.sem * unit_scale)
                    )
                    if pt_diff >= 3.0 and not other_match:
                        div_eb.append(
                            {
                                "group": sg.label,
                                "cells": sg.cell_range,
                                "n": sg.n,
                                "pdf_err": round(pg.err_half, 4),  # type: ignore[arg-type]
                                "expected_err": round(exp_e, 4),
                                "metric": metric_name,
                                "rel_err": round(rel_e, 4),
                                "pt_diff": round(pt_diff, 2),
                            }
                        )
            if len(tight_eb) >= 3 and div_eb:
                worst = max(div_eb, key=lambda d: d["rel_err"])
                summary = (
                    f"{panel_name}: {len(tight_eb)} sibling error bars match Source Data {metric_name} (<3%), "
                    f"but '{worst['group']}' error bar measures {worst['pdf_err']} vs expected {worst['expected_err']} "
                    f"({worst['rel_err']*100:.1f}% discrepancy)"
                )
                hits.append(
                    {
                        "module": MODULE,
                        "rule": "fig_vs_sd_sd_sem_or_bar_mismatch",
                        "subtype": "selective_errorbar_mismatch",
                        "score": 0.92,
                        "summary": summary,
                        "panel": panel_name,
                        "pdf_file": panel.pdf_file,
                        "pdf_page": panel.page_num,
                        "workbook": tbl.workbook,
                        "sheet": tbl.sheet,
                        "cells": cells_all,
                        "axis_calibration": panel.axis.to_dict(),
                        "measured_vs_computed": {
                            "metric": metric_name,
                            "diverging_error_bars": div_eb,
                            "matching_siblings": [
                                {
                                    "group": sg.label,
                                    "pdf_err": round(pg.err_half, 4),  # type: ignore[arg-type]
                                    "expected_err": round(exp_e, 4),
                                    "rel_err": round(rel_e, 4),
                                }
                                for pg, sg, exp_e, rel_e in tight_eb
                            ],
                        },
                        "caption_excerpt": caption_excerpt,
                    }
                )
                break

    return hits


def _count_distinct_y_points(values: list[float], axis: AxisCalibration, tol_pt: float = 1.5) -> int:
    """Count how many values are separated by > tol_pt vertically (guards against unjittered overlap)."""
    ys = sorted(axis.val_to_y(v) for v in values)
    if not ys:
        return 0
    distinct = 1
    last_y = ys[0]
    for y in ys[1:]:
        if abs(y - last_y) > tol_pt:
            distinct += 1
            last_y = y
    return distinct


def _check_sample_count_mismatch(
    panel: PDFPanel,
    tbl: SDPanelTable,
    pairs: list[tuple[PDFBarGroup, SDGroup]],
    exact_pid: bool,
    mentions_tech_reps: bool,
    stated_ns: list[int],
    caption_excerpt: str,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if len(pairs) < 2:
        return hits

    # Must have scatter dots plotted on >= 2 groups
    dot_pairs = [(pg, sg) for pg, sg in pairs if len(pg.dot_coords) >= 2 and sg.n >= 3]
    if len(dot_pairs) < 2:
        return hits

    # Alignment proof: either tight bar match OR tight dot-mean match
    n_tight, n_bars, med_err, lbl_sim, unit_scale = _alignment_quality(pairs, panel.axis)
    if not (n_tight >= 2 or (exact_pid and med_err < 0.05)):
        return hits

    # Zero-FP guard for dot-only plots (no bar anchors): require uniform group x-spacing AND
    # either exact panel_id or matching x-axis labels so a split beeswarm cluster cannot misfire!
    has_bars = any(pg.bar_value is not None for pg, _ in pairs)
    if not has_bars:
        if not exact_pid and lbl_sim < 0.5:
            return hits
        if len(pairs) >= 3:
            cxs = [pg.cx for pg, _ in pairs]
            dxs = [cxs[i + 1] - cxs[i] for i in range(len(cxs) - 1)]
            if min(dxs) < 0.55 * float(np.median(dxs)):
                return hits

    mismatches = []
    directions: list[int] = []
    for pg, sg in dot_pairs:
        k_pdf = len(pg.dot_coords)
        n_sd = sg.n
        if k_pdf == n_sd:
            continue
        diff = k_pdf - n_sd
        # Zero-FP overlap guard: if k_pdf < n_sd and dots are NOT horizontally jittered,
        # verify k_pdf is still strictly less than distinct-y count (so ties overlapping can't explain it)
        dot_x_std = float(np.std([x for x, _ in pg.dot_coords])) if len(pg.dot_coords) >= 2 else 0.0
        if diff < 0 and dot_x_std < 0.8:
            n_distinct_y = _count_distinct_y_points([v * unit_scale for v in sg.values], panel.axis, tol_pt=1.5)
            if k_pdf >= n_distinct_y:
                continue
        # Zero-FP technical replicate guard (e.g. 3 technical replicates averaged into 1 dot)
        if mentions_tech_reps and diff < 0 and n_sd % k_pdf == 0:
            continue
        # Require substantive per-group discrepancy: BOTH >= 2 dots AND >= 20% relative difference
        # (prevents dense strip-plot overlap like 71 vs 77 = 7.8% from firing)
        if abs(diff) >= 2 and (abs(diff) / max(n_sd, 1)) >= 0.20:
            mismatches.append(
                {
                    "group": sg.label,
                    "pdf_label": pg.label,
                    "cells": sg.cell_range,
                    "pdf_dot_count": k_pdf,
                    "sd_row_count": n_sd,
                    "delta": diff,
                    "dot_x_std_pt": round(dot_x_std, 2),
                }
            )
            directions.append(1 if diff > 0 else -1)

    # Require systematic mismatch across >= 2 matched groups in consistent direction
    if len(mismatches) >= 2 and len(set(directions)) == 1:
        total_delta = sum(abs(m["delta"]) for m in mismatches)
        if total_delta >= 3:
            panel_name = format_panel_id(panel.panel_id or tbl.panel_id, tbl.sheet)
            cells_all = ", ".join(m["cells"] for m in mismatches)
            desc_parts = [f"{m['group']}: {m['pdf_dot_count']} dots vs n={m['sd_row_count']}" for m in mismatches[:4]]
            summary = (
                f"{panel_name}: plotted scatter dot count systematically differs from Source Data row count "
                f"across {len(mismatches)} matched groups ({'; '.join(desc_parts)})"
            )
            hits.append(
                {
                    "module": MODULE,
                    "rule": "fig_vs_sd_sample_count_mismatch",
                    "score": round(min(0.96, 0.86 + 0.02 * len(mismatches)), 4),
                    "summary": summary,
                    "panel": panel_name,
                    "pdf_file": panel.pdf_file,
                    "pdf_page": panel.page_num,
                    "workbook": tbl.workbook,
                    "sheet": tbl.sheet,
                    "cells": cells_all,
                    "axis_calibration": panel.axis.to_dict(),
                    "measured_vs_computed": mismatches,
                    "caption_stated_ns": stated_ns,
                    "caption_excerpt": caption_excerpt,
                }
            )
            return hits

    # Secondary check: plotted dot count matches neither Source Data nor explicit single caption-stated n
    # (when caption explicitly states a single n, e.g. "n = 8 per group", while >= 2 groups plot fewer/more)
    if len(set(stated_ns)) == 1 and stated_ns[0] >= 4:
        cap_n = stated_ns[0]
        cap_mismatches = []
        cap_dirs = []
        for pg, sg in dot_pairs:
            k_pdf = len(pg.dot_coords)
            if k_pdf != cap_n and abs(k_pdf - cap_n) >= 2 and sg.n == cap_n:
                dot_x_std = float(np.std([x for x, _ in pg.dot_coords]))
                if k_pdf < cap_n and dot_x_std < 0.8:
                    if k_pdf >= _count_distinct_y_points(sg.values, panel.axis, tol_pt=1.5):
                        continue
                cap_mismatches.append(
                    {
                        "group": sg.label,
                        "cells": sg.cell_range,
                        "pdf_dot_count": k_pdf,
                        "caption_n": cap_n,
                        "sd_row_count": sg.n,
                        "delta": k_pdf - cap_n,
                    }
                )
                cap_dirs.append(1 if k_pdf > cap_n else -1)
        if len(cap_mismatches) >= 2 and len(set(cap_dirs)) == 1:
            panel_name = format_panel_id(panel.panel_id or tbl.panel_id, tbl.sheet)
            summary = (
                f"{panel_name}: plotted scatter dot count systematically differs from caption-stated n={cap_n} "
                f"across {len(cap_mismatches)} matched groups"
            )
            hits.append(
                {
                    "module": MODULE,
                    "rule": "fig_vs_sd_sample_count_mismatch",
                    "score": 0.88,
                    "summary": summary,
                    "panel": panel_name,
                    "pdf_file": panel.pdf_file,
                    "pdf_page": panel.page_num,
                    "workbook": tbl.workbook,
                    "sheet": tbl.sheet,
                    "cells": ", ".join(m["cells"] for m in cap_mismatches),
                    "axis_calibration": panel.axis.to_dict(),
                    "measured_vs_computed": cap_mismatches,
                    "caption_stated_ns": stated_ns,
                    "caption_excerpt": caption_excerpt,
                }
            )

    return hits


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def scan_paper(
    pdf_paths: Iterable[Path],
    xlsx_paths: Iterable[Path],
    xml_paths: Iterable[Path] = (),
) -> list[dict[str, Any]]:
    """Run all Pillar 1 checks across a paper's PDF(s), Source Data .xlsx file(s), and JATS XML(s)."""
    pdfs = [Path(p) for p in pdf_paths if Path(p).is_file()]
    xlsxs = [Path(x) for x in xlsx_paths if Path(x).is_file()]
    xmls = [Path(x) for x in xml_paths if Path(x).is_file()]
    if not pdfs or not xlsxs:
        return []

    captions = parse_jats_captions(xmls) if xmls else {}

    sd_tables: list[SDPanelTable] = []
    for xp in xlsxs:
        sd_tables.extend(parse_source_data_workbook(xp))
    if not sd_tables:
        return []

    pdf_panels: list[PDFPanel] = []
    for pp in pdfs:
        pdf_panels.extend(extract_pdf_panels(pp))
    if not pdf_panels:
        return []

    matched = _match_panels_to_tables(pdf_panels, sd_tables)
    hits: list[dict[str, Any]] = []
    for panel, tbl, pairs, exact_pid in matched:
        err_claim, one_sided, tech_reps, stated_ns, excerpt = _panel_caption_info(panel, captions)
        hits.extend(_check_phantom_significance(panel, tbl, pairs, exact_pid, one_sided, excerpt))
        hits.extend(_check_sd_sem_or_bar_mismatch(panel, tbl, pairs, err_claim, excerpt))
        hits.extend(
            _check_sample_count_mismatch(panel, tbl, pairs, exact_pid, tech_reps, stated_ns, excerpt)
        )

    # Sort strongest hits first
    hits.sort(key=lambda h: (-float(h.get("score", 0.0)), h["rule"], h.get("panel", "")))
    return hits


def scan_directory(directory: Path) -> list[dict[str, Any]]:
    """Convenience entry point to scan all PDF, .xlsx, and .xml/.nxml files in a directory."""
    root = Path(directory)
    if not root.is_dir():
        return []
    pdfs = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    xlsxs = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".xlsx")
    xmls = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".xml", ".nxml"})
    return scan_paper(pdfs, xlsxs, xmls)
