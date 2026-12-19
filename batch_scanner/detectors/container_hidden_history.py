"""PDF X-Ray & Excel/OOXML Hidden-History Forensics (batch_v14).

Detects hidden-history and container-level tampering artifacts inside `.xlsx`
OOXML packages and `.pdf` documents:

XLSX / OOXML rules:
  1. ``xlsx_chart_cache_contradiction`` — embedded chart ``<c:numCache>``
     values materially contradicting the referenced worksheet cells.
  2. ``xlsx_pivot_cache_contradiction`` — unpurged ``pivotCacheRecords``
     contradicting visible source ranges or retaining hidden extra records.
  3. ``xlsx_hidden_row_pvalue_flip`` — manually hidden worksheet rows
     (``<row hidden="1">``) inside experimental numeric tables whose inclusion
     flips a two-group p-value across 0.05 (with >=2x ratio) or shifts a
     group mean by >=15%.
  4. ``xlsx_very_hidden_sheet`` — ``state="veryHidden"`` worksheets containing
     substantial numeric experimental data (>=10 non-trivial numeric cells).
  5. ``xlsx_ooxml_style_leverage`` — silent OOXML ``xl/styles.xml`` style-index
     (``s="..."``) fracture on 1-4 extreme leverage cells inside a homogeneous
     experimental numeric column that materially shift group mean or p-value.

PDF rules:
  6. ``pdf_whitebox_occluded_text`` — opaque white/solid filled rectangles
     drawn after (higher z-order than) underlying non-whitespace scientific
     text spans, occluding meaningful tokens (especially with differing
     replacement text drawn on top).
  7. ``pdf_incremental_save_revision`` — multiple ``%%EOF`` incremental-save
     revisions whose earlier valid PDF revision differs substantively in
     scientific numbers, statistics, labels, or authors.
  8. ``pdf_clipped_xobject_overhang`` — embedded raster ``/XObject`` panels
     with >=45% of their pixel area hidden outside all visible clipping boxes
     where the hidden overhang contains genuine high-energy structured content.
"""

from __future__ import annotations

import difflib
import io
import logging
import math
import posixpath
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pymupdf
from lxml import etree
from PIL import Image
from scipy.stats import mannwhitneyu, spearmanr, ttest_ind

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

LOG = logging.getLogger(__name__)

MODULE = "container_v14"

V14_CONTAINER_RULES = {
    "xlsx_chart_cache_contradiction",
    "xlsx_pivot_cache_contradiction",
    "xlsx_hidden_row_pvalue_flip",
    "xlsx_ooxml_style_leverage",
    "xlsx_very_hidden_sheet",
    "pdf_whitebox_occluded_text",
    "pdf_incremental_save_revision",
    "pdf_clipped_xobject_overhang",
}
V14_RULES = V14_CONTAINER_RULES

# Safety / resource caps
MAX_XLSX_BYTES = 80 << 20
MAX_XML_MEMBER_BYTES = 16 << 20
MAX_SHARED_STRINGS = 50_000
MAX_SHEETS = 48
MAX_CELLS_PER_SHEET = 35_000
MAX_WORKBOOK_CELLS = 150_000
MAX_PDF_BYTES = 80 << 20
MAX_PDF_PAGES = 60
MAX_PAGE_CONTENT_BYTES = 400_000
MAX_PAGE_COMPRESSED_BYTES = 180_000
MAX_PAGE_DRAWINGS = 60_000
MAX_SHEET_ROWS = 6_000
MAX_PLAIN_SHEET_ROWS = 1_500
MAX_SHEET_COLS = 128
MAX_HITS_PER_FILE = 16
MAX_HITS_PER_RULE_PER_FILE = 5

XML_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)

PDF_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    IndexError,
    TypeError,
    EOFError,
    MemoryError,
    ArithmeticError,
    KeyError,
)

# ---------------------------------------------------------------------------
# Shared Regexes & Constants
# ---------------------------------------------------------------------------

_COL_LETTERS_RX = re.compile(r"^([A-Z]+)(\d+)$")
_RANGE_PART_RX = re.compile(
    r"^(?:(?:'((?:[^']|'')+)'|([^'!:\[\]]+))!)?\$?([A-Z]{1,3})\$?(\d+)(?::\$?([A-Z]{1,3})\$?(\d+))?$"
)

# Built-in Excel date/time and percentage number format IDs
_BUILTIN_DATE_FMT_IDS = set(range(14, 23)) | {27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 45, 46, 47, 50, 51, 52, 53, 54, 55, 56, 57, 58}
_BUILTIN_PERCENT_FMT_IDS = {9, 10}
_DATE_FMTCODE_RX = re.compile(r"(?:yy|dd|mm/dd|dd/mm|yyyy|hh:mm|am/pm)", re.IGNORECASE)

_SUMMARY_OR_AXIS_HEADER_RX = re.compile(
    r"(?:^|[^a-z0-9])("
    r"mean|means|average|avg|ave|sd|s\.d\.?|sem|s\.e\.m\.?|stdev|std|st\.?\s*dev|"
    r"median|total|sum|summary|subtotal|count|counts|cases|probes|n\b|min|max|range|iqr|percentile|"
    r"p[-_ ]?val(?:ue)?|padj|fdr|q[-_ ]?val|t[-_ ]?stat|z[-_ ]?score|f[-_ ]?stat|df\b|"
    r"fold|log2?fc|log2?fold|ratio|percent|pct|%|prop|proportion|fraction|rate|norm(?:alized)?|cv\b|"
    r"time|day|days|hour|hours|hr|hrs|min|mins|minute|minutes|sec|secs|second|seconds|"
    r"date|year|month|age|temp|temperature|wavelength|nm|mz|m/z|2theta|ppm|"
    r"dose|conc|concentration|molar|um|mm|mg|ug|ng|bin|bins|coord|position|pos|"
    r"longitude|latitude|lat|lon|distance|tech\.?\s*errors?|f\s*location|f\s*study|"
    r"chr|start|end|bp|kb|mb|index|idx|id|rank|order|row|col|no\.?|num|number|"
    r"sample\s*id|patient\s*id|subject\s*id|gene\s*id|probe|x[-_ ]?axis|y[-_ ]?axis|x|y|na|ne"
    r")(?=$|[^a-z0-9])",
    re.IGNORECASE,
)

_SUMMARY_ROW_RX = re.compile(
    r"(?:^|[^a-z])("
    r"total|sum|subtotal|mean|average|avg|ave|sd|s\.d\.?|sem|s\.e\.m\.?|stdev|std|"
    r"median|min|max|count|n\s*=|p[-_ ]?val|t[-_ ]?test|anova|mann[- ]?whitney|"
    r"cv\s*%|ratio|fold|diff|delta|blank|background|qc|calib|standard|pool"
    r")(?=$|[^a-z])",
    re.IGNORECASE,
)

_EXCLUSION_DISCLOSURE_RX = re.compile(
    r"(?:^|[^a-z])("
    r"exclud\w*|outlier\w*|remov\w*|omit\w*|drop(?:ped|ping)?|fail(?:ed|ure)?|"
    r"invalid|reject\w*|contaminat\w*|died|dead|censor\w*|flag(?:ged)?|"
    r"not\s+included|discard\w*|corrupt\w*|error|artifact|qc\s*fail|bad\s+sample"
    r")(?=$|[^a-z])",
    re.IGNORECASE,
)

_SUMMARY_FORMULA_RX = re.compile(
    r"\b(?:SUM|AVERAGE|AVERAGEIF|STDEV|STDEVP|STDEV\.S|STDEV\.P|VAR|MEDIAN|COUNT|COUNTA|COUNTIF|"
    r"MIN|MAX|TTEST|T\.TEST|SUBTOTAL|AGGREGATE|PERCENTILE|QUARTILE|RANK)\s*\(",
    re.IGNORECASE,
)

_VERY_HIDDEN_SKIP_NAME_RX = re.compile(
    r"(?:^|[_\-\s])("
    r"lookup|lists?|dropdown|validation|settings?|config|template|schema|"
    r"picklist|codes?|constants?|help|instructions?|xl4|macro|metadata|ref|cache"
    r")(?:$|[_\-\s])",
    re.IGNORECASE,
)

# PDF regexes
_PDF_BOILERPLATE_RX = re.compile(
    r"(?:"
    r"https?://|www\.|\bdoi\s*:?\s*10\.|\b10\.\d{4,9}/|"
    r"copyright|©|all\s+rights\s+reserved|creative\s+commons|\bcc[\-\s]?by\b|"
    r"downloaded\s+from|manuscript|preprint|author\s+manuscript|"
    r"accepted\s*:|published\s*:|received\s*:|revised\s*:|available\s+online|"
    r"\bissn\b|\bisbn\b|\bpmcid\b|\bpmc\d{5,}\b|\barxiv\b|\bbiorxiv\b|\bmedrxiv\b|"
    r"\bpage\s+\d+(?:\s+of\s+\d+)?\b|^\s*\d{1,4}\s*$|"
    r"\bnature\s+(?:communications|medicine|genetics|methods|biotechnology|protocols|portfolio)?\b|"
    r"\belsevier\b|\bspringer\b|\bwiley\b|\bplos\s+one\b|\belife\b|\bcell\s+press\b|"
    r"\boxford\s+university\s+press\b|\bamerican\s+chemical\s+society\b|\bopen\s+access\b|"
    r"licensed\s+under|for\s+personal\s+use|reprints\s+and\s+permissions|"
    r"supplementary\s+(?:information|material|table|figure|data)|"
    r"correspondence|corresponding\s+author|orcid"
    r")",
    re.IGNORECASE,
)

_SCIENTIFIC_NUM_TOKEN_RX = re.compile(
    r"(?:"
    r"\bp\s*[=<>≤≥]\s*(?:0?\.\d+|10\s*\^\s*[-−]?\d+|\d+(?:\.\d+)?\s*[×x]\s*10\s*\^?\s*[-−]?\d+)|"
    r"\bn\s*=\s*\d+|"
    r"\br\s*[²2]?\s*=\s*[-−]?\d*\.?\d+|"
    r"[-−+]?\d+\.\d+%?|"
    r"\b\d{1,4}\s*%"
    r")",
    re.IGNORECASE,
)

_MEANINGFUL_TEXT_RX = re.compile(
    r"(?:"
    r"\bp\s*[=<>≤≥]\s*[\d.]|"
    r"\bn\s*=\s*\d+|"
    r"[-−+]?\d+(?:\.\d+)?\s*%?|"
    r"\b[A-Za-z][A-Za-z0-9_\-]{2,}\b|"
    r"\*{2,4}|\bn\.?\s*s\.?\b"
    r")",
    re.IGNORECASE,
)

_NUM_EXTRACT_RX = re.compile(r"(?<![A-Za-z0-9_])[-−+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![A-Za-z0-9_])")
_YEAR_OR_DATE_RX = re.compile(
    r"\b(?:19|20)\d{2}\b|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?\b|"
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _make_hit(rule: str, path: Path, score: float, evidence: dict, tier: str = "high") -> dict:
    return {
        "rule": rule,
        "module": MODULE,
        "tier": tier,
        "score": round(float(score), 4),
        "file": path.name,
        "evidence": evidence,
    }


def _col_to_idx(col_str: str) -> int:
    """Convert Excel column letters ('A' -> 1, 'AA' -> 27)."""
    n = 0
    for ch in col_str:
        n = n * 26 + (ord(ch) - 64)
    return n


def _idx_to_col(idx: int) -> str:
    """Convert 1-based column index to Excel column letters."""
    chars = []
    n = idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(65 + rem))
    return "".join(reversed(chars))


def _resolve_zip_target(base_xml_path: str, target: str) -> str:
    """Resolve an OOXML relationship target relative to a source XML file."""
    target = target.replace("\\", "/")
    if target.startswith("/"):
        return posixpath.normpath(target.lstrip("/"))
    base_dir = posixpath.dirname(base_xml_path)
    return posixpath.normpath(posixpath.join(base_dir, target))


def _read_zip_xml(zf: zipfile.ZipFile, member: str) -> etree._Element | None:
    """Safely read and parse an XML member from a ZipFile."""
    try:
        info = zf.getinfo(member)
    except KeyError:
        return None
    if info.file_size > MAX_XML_MEMBER_BYTES:
        return None
    try:
        raw = zf.read(info)
        return etree.fromstring(raw, parser=XML_PARSER)
    except Exception:
        return None


def _parse_rels(zf: zipfile.ZipFile, xml_path: str) -> dict[str, tuple[str, str]]:
    """Return {rId: (type_uri, resolved_target_path)} for an OOXML part."""
    d = posixpath.dirname(xml_path)
    b = posixpath.basename(xml_path)
    rels_path = posixpath.join(d, "_rels", f"{b}.rels") if d else f"_rels/{b}.rels"
    root = _read_zip_xml(zf, rels_path)
    if root is None:
        return {}
    out: dict[str, tuple[str, str]] = {}
    for rel in root:
        if not isinstance(rel.tag, str) or not rel.tag.endswith("Relationship"):
            continue
        rid = rel.get("Id")
        target = rel.get("Target")
        rtype = rel.get("Type", "")
        mode = rel.get("TargetMode", "")
        if not rid or not target or mode.lower() == "external":
            continue
        out[rid] = (rtype, _resolve_zip_target(xml_path, target))
    return out


def _try_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _is_display_rounding(a: float, b: float) -> bool:
    """True if ``a`` looks like ``b`` rounded to 0-4 decimal places (or sig figs)."""
    for d in (0, 1, 2, 3, 4):
        tol = 0.5001 * (10.0 ** (-d))
        if abs(a - round(a, d)) < 1e-9 and abs(a - b) <= tol:
            return True
        if abs(b - round(b, d)) < 1e-9 and abs(a - b) <= tol:
            return True
    # Also check significant-figure rounding (2-4 sig figs)
    mag = max(abs(a), abs(b))
    if mag > 0:
        exp = math.floor(math.log10(mag))
        for sf in (2, 3):
            step = 10.0 ** (exp - sf + 1)
            if abs(a - round(a / step) * step) < 1e-9 * max(1.0, abs(a)) and abs(a - b) <= 0.5001 * step:
                return True
            if abs(b - round(b / step) * step) < 1e-9 * max(1.0, abs(b)) and abs(a - b) <= 0.5001 * step:
                return True
    return False


def _is_constant_power10_or_pct_scaling(pairs: list[tuple[float, float]]) -> bool:
    """True if all non-zero differing pairs share a power-of-10 / x100 ratio."""
    ratios = []
    for a, b in pairs:
        if abs(a) < 1e-12 or abs(b) < 1e-12:
            if abs(a - b) < 1e-9:
                continue
            return False
        ratios.append(a / b)
    if not ratios:
        return False
    # Check common exact power-of-10 factors
    for factor in (100.0, 0.01, 1000.0, 0.001, 10.0, 0.1, 1e6, 1e-6, 1e4, 1e-4):
        if all(abs(r - factor) / factor <= 0.025 for r in ratios):
            return True
    return False


def _is_date_1904_offset(pairs: list[tuple[float, float]]) -> bool:
    """True if all pairs differ by Excel's 1900 vs 1904 date offset (1462 days)."""
    if not pairs:
        return False
    return all(abs(abs(a - b) - 1462.0) <= 1.01 for a, b in pairs)


def _is_trivial_sequence(vals: list[float]) -> bool:
    """True if values are a trivial integer/arithmetic sequence or constant/binary."""
    if len(vals) < 3:
        return True
    arr = np.asarray(vals, dtype=float)
    uniq = np.unique(np.round(arr, 6))
    if len(uniq) <= 2:
        return True
    # Strictly monotonic with nearly constant step (axis, time, index, dose grid)
    diffs = np.diff(arr)
    if np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9):
        nonzero = diffs[np.abs(diffs) > 1e-12]
        if len(nonzero) >= 2:
            med = float(np.median(np.abs(nonzero)))
            if med > 0 and np.all(np.abs(np.abs(nonzero) - med) / med <= 0.02):
                return True
        # Check geometric / log-spaced grid (e.g., 1, 2, 4, 8 or 0.1, 1, 10, 100)
        if np.all(arr > 0):
            log_diffs = np.diff(np.log10(arr))
            nz_ld = log_diffs[np.abs(log_diffs) > 1e-9]
            if len(nz_ld) >= 2:
                med_ld = float(np.median(np.abs(nz_ld)))
                if med_ld > 0 and np.all(np.abs(np.abs(nz_ld) - med_ld) / med_ld <= 0.03):
                    return True
    return False


# ---------------------------------------------------------------------------
# OOXML Workbook Fast Loader (Raw XML + Styles + Hidden Rows + Formulas)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StyleInfo:
    xf_index: int
    num_fmt_id: int
    num_fmt_code: str
    is_date: bool
    is_percent: bool
    font_id: int
    font_name: str
    font_size: float | None
    font_bold: bool
    font_italic: bool
    font_underline: bool
    font_color: str
    fill_id: int
    fill_pattern: str
    fill_color: str
    border_id: int
    align_key: str

    def has_visual_highlight_vs(self, base: StyleInfo) -> bool:
        """True if this style adds intentional visual highlighting over base."""
        if self.font_bold and not base.font_bold:
            return True
        if self.font_italic and not base.font_italic:
            return True
        if self.font_underline and not base.font_underline:
            return True
        if self.font_color != base.font_color and self.font_color not in ("", "000000", "FF000000", "theme:1", "auto"):
            return True
        if self.fill_pattern not in ("", "none", "gray125") and (
            self.fill_pattern != base.fill_pattern or self.fill_color != base.fill_color
        ):
            # Ignore white/transparent fills
            if self.fill_color not in ("", "FFFFFF", "FFFFFFFF", "theme:0", "auto"):
                return True
        return False

    def differs_only_in_border(self, base: StyleInfo) -> bool:
        """True if the only difference from base is borderId."""
        return (
            self.border_id != base.border_id
            and self.num_fmt_id == base.num_fmt_id
            and self.font_id == base.font_id
            and self.fill_id == base.fill_id
            and self.align_key == base.align_key
        )


@dataclass(slots=True)
class CellData:
    row: int
    col: int
    value: float | str | None
    num: float | None
    style_idx: int
    formula: str | None = None
    cell_type: str = ""


@dataclass
class SheetData:
    name: str
    path: str
    state: str  # "visible", "hidden", "veryHidden"
    cells: dict[tuple[int, int], CellData] = field(default_factory=dict)
    rows: dict[int, dict[int, CellData]] = field(default_factory=lambda: defaultdict(dict))
    hidden_rows: set[int] = field(default_factory=set)
    outline_rows: set[int] = field(default_factory=set)
    hidden_cols: set[int] = field(default_factory=set)
    has_active_autofilter: bool = False
    cf_ranges: list[tuple[int, int, int, int]] = field(default_factory=list)  # (r1, c1, r2, c2)
    dv_formulas: list[str] = field(default_factory=list)
    max_row: int = 0
    max_col: int = 0


def _color_str(elem: etree._Element | None) -> str:
    if elem is None:
        return ""
    if elem.get("rgb"):
        return elem.get("rgb", "").upper()
    if elem.get("theme") is not None:
        tint = elem.get("tint", "")
        return f"theme:{elem.get('theme')}:{tint[:5]}" if tint else f"theme:{elem.get('theme')}"
    if elem.get("indexed") is not None:
        return f"idx:{elem.get('indexed')}"
    if elem.get("auto"):
        return "auto"
    return ""


def _parse_styles(zf: zipfile.ZipFile) -> dict[int, StyleInfo]:
    root = _read_zip_xml(zf, "xl/styles.xml")
    if root is None:
        return {}

    custom_fmts: dict[int, str] = {}
    for nf in root.xpath(".//*[local-name()='numFmts']/*[local-name()='numFmt']"):
        try:
            fid = int(nf.get("numFmtId", "-1"))
            custom_fmts[fid] = nf.get("formatCode", "")
        except ValueError:
            pass

    fonts: list[tuple[str, float | None, bool, bool, bool, str]] = []
    for f in root.xpath(".//*[local-name()='fonts']/*[local-name()='font']"):
        name_el = f.find("./{*}name")
        sz_el = f.find("./{*}sz")
        b_el = f.find("./{*}b")
        i_el = f.find("./{*}i")
        u_el = f.find("./{*}u")
        col_el = f.find("./{*}color")
        fname = name_el.get("val", "") if name_el is not None else ""
        fsz = _try_float(sz_el.get("val")) if sz_el is not None else None
        bold = b_el is not None and b_el.get("val", "1") not in ("0", "false")
        italic = i_el is not None and i_el.get("val", "1") not in ("0", "false")
        underline = u_el is not None and u_el.get("val", "single") not in ("none", "0", "false")
        fcolor = _color_str(col_el)
        fonts.append((fname, fsz, bold, italic, underline, fcolor))

    fills: list[tuple[str, str]] = []
    for fl in root.xpath(".//*[local-name()='fills']/*[local-name()='fill']"):
        pf = fl.find("./{*}patternFill")
        if pf is not None:
            pat = pf.get("patternType", "none")
            fg = _color_str(pf.find("./{*}fgColor"))
            bg = _color_str(pf.find("./{*}bgColor"))
            fills.append((pat, fg or bg))
        else:
            gf = fl.find("./{*}gradientFill")
            fills.append(("gradient" if gf is not None else "none", ""))

    styles: dict[int, StyleInfo] = {}
    xfs = root.xpath(".//*[local-name()='cellXfs']/*[local-name()='xf']")
    for idx, xf in enumerate(xfs):
        num_fmt_id = int(xf.get("numFmtId", "0") or 0)
        font_id = int(xf.get("fontId", "0") or 0)
        fill_id = int(xf.get("fillId", "0") or 0)
        border_id = int(xf.get("borderId", "0") or 0)
        al = xf.find("./{*}alignment")
        align_key = ""
        if al is not None:
            align_key = f"{al.get('horizontal', '')}|{al.get('vertical', '')}|{al.get('wrapText', '')}"

        fmt_code = custom_fmts.get(num_fmt_id, "")
        is_date = num_fmt_id in _BUILTIN_DATE_FMT_IDS or bool(fmt_code and _DATE_FMTCODE_RX.search(fmt_code))
        is_percent = num_fmt_id in _BUILTIN_PERCENT_FMT_IDS or ("%" in fmt_code)

        fname, fsz, bold, italic, underline, fcolor = (
            fonts[font_id] if 0 <= font_id < len(fonts) else ("", None, False, False, False, "")
        )
        fpat, fcol = fills[fill_id] if 0 <= fill_id < len(fills) else ("none", "")

        styles[idx] = StyleInfo(
            xf_index=idx,
            num_fmt_id=num_fmt_id,
            num_fmt_code=fmt_code,
            is_date=is_date,
            is_percent=is_percent,
            font_id=font_id,
            font_name=fname,
            font_size=fsz,
            font_bold=bold,
            font_italic=italic,
            font_underline=underline,
            font_color=fcolor,
            fill_id=fill_id,
            fill_pattern=fpat,
            fill_color=fcol,
            border_id=border_id,
            align_key=align_key,
        )
    return styles


_SS_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_SI_TAGS = (f"{_SS_NS}si", "si")
_WS_TAGS = (
    f"{_SS_NS}col", "col",
    f"{_SS_NS}filterColumn", "filterColumn",
    f"{_SS_NS}conditionalFormatting", "conditionalFormatting",
    f"{_SS_NS}dataValidation", "dataValidation",
    f"{_SS_NS}row", "row",
)


def _clear_elem(elem: etree._Element) -> None:
    """Free lxml iterparse element AND preceding sibling stubs to keep RSS bounded."""
    elem.clear()
    parent = elem.getparent()
    if parent is not None:
        while elem.getprevious() is not None:
            del parent[0]


def _parse_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        info = zf.getinfo("xl/sharedStrings.xml")
    except KeyError:
        return []
    if info.file_size > MAX_XML_MEMBER_BYTES:
        return []
    strings: list[str] = []
    try:
        with zf.open(info) as fh:
            for _ev, elem in etree.iterparse(
                fh, events=("end",), tag=_SI_TAGS, resolve_entities=False, no_network=True, recover=True
            ):
                # Fast path: single <t> child (98% of Excel shared strings)
                if len(elem) == 1 and isinstance(elem[0].tag, str) and elem[0].tag.endswith("t"):
                    strings.append(elem[0].text or "")
                else:
                    parts = [
                        t.text or ""
                        for t in elem.iter()
                        if isinstance(t.tag, str) and (t.tag.endswith("}t") or t.tag == "t")
                    ]
                    strings.append("".join(parts))
                _clear_elem(elem)
                if len(strings) >= MAX_SHARED_STRINGS:
                    break
    except Exception:
        return strings
    return strings


def _parse_sqref_ranges(sqref: str) -> list[tuple[int, int, int, int]]:
    out = []
    for token in sqref.split():
        m = _RANGE_PART_RX.match(token.strip())
        if not m:
            continue
        c1 = _col_to_idx(m.group(3))
        r1 = int(m.group(4))
        c2 = _col_to_idx(m.group(5)) if m.group(5) else c1
        r2 = int(m.group(6)) if m.group(6) else r1
        out.append((min(r1, r2), min(c1, c2), max(r1, r2), max(c1, c2)))
    return out


def _parse_worksheet(
    zf: zipfile.ZipFile,
    name: str,
    path: str,
    state: str,
    shared_strings: list[str],
    styles: dict[int, StyleInfo],
    max_rows: int = MAX_SHEET_ROWS,
    max_cells: int = MAX_CELLS_PER_SHEET,
) -> SheetData | None:
    try:
        info = zf.getinfo(path)
    except KeyError:
        return None
    if info.file_size > MAX_XML_MEMBER_BYTES:
        return None

    sheet = SheetData(name=name, path=path, state=state)
    row_count = 0
    truncated = False

    try:
        with zf.open(info) as fh:
            for _ev, elem in etree.iterparse(
                fh, events=("end",), tag=_WS_TAGS, resolve_entities=False, no_network=True, recover=True
            ):
                tag = elem.tag
                if not isinstance(tag, str):
                    continue
                lname = tag.rsplit("}", 1)[-1]

                if lname == "col":
                    if elem.get("hidden") in ("1", "true"):
                        try:
                            cmin = int(elem.get("min", "0"))
                            cmax = int(elem.get("max", "0"))
                            if 1 <= cmin <= cmax <= 1024:
                                for c in range(cmin, cmax + 1):
                                    sheet.hidden_cols.add(c)
                        except ValueError:
                            pass
                    _clear_elem(elem)

                elif lname == "filterColumn":
                    sheet.has_active_autofilter = True
                    _clear_elem(elem)

                elif lname == "conditionalFormatting":
                    sqref = elem.get("sqref", "")
                    if sqref:
                        sheet.cf_ranges.extend(_parse_sqref_ranges(sqref))
                    _clear_elem(elem)

                elif lname == "dataValidation":
                    for f_el in elem:
                        if isinstance(f_el.tag, str) and (
                            f_el.tag.endswith("formula1") or f_el.tag.endswith("formula2")
                        ):
                            if f_el.text:
                                sheet.dv_formulas.append(f_el.text)
                    _clear_elem(elem)

                elif lname == "row":
                    row_count += 1
                    if row_count > max_rows or len(sheet.cells) >= max_cells:
                        truncated = True
                        _clear_elem(elem)
                        break
                    r_attr = elem.get("r")
                    r_idx = int(r_attr) if r_attr and r_attr.isdigit() else row_count
                    if elem.get("hidden") in ("1", "true"):
                        sheet.hidden_rows.add(r_idx)
                    ol = elem.get("outlineLevel")
                    if ol and ol.isdigit() and int(ol) > 0:
                        sheet.outline_rows.add(r_idx)
                    if elem.get("collapsed") in ("1", "true"):
                        sheet.outline_rows.add(r_idx)

                    col_cursor = 0
                    for c_el in elem:
                        if not isinstance(c_el.tag, str) or not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                            continue
                        ref = c_el.get("r", "")
                        if ref:
                            m = _COL_LETTERS_RX.match(ref)
                            if m:
                                c_idx = _col_to_idx(m.group(1))
                                r_idx = int(m.group(2))
                            else:
                                col_cursor += 1
                                c_idx = col_cursor
                        else:
                            col_cursor += 1
                            c_idx = col_cursor
                        col_cursor = c_idx
                        if c_idx > MAX_SHEET_COLS:
                            continue

                        ctype = c_el.get("t", "")
                        s_attr = c_el.get("s")
                        style_idx = int(s_attr) if s_attr and s_attr.isdigit() else 0

                        formula_text: str | None = None
                        val_text: str | None = None
                        inline_text: str | None = None

                        for sub in c_el:
                            if not isinstance(sub.tag, str):
                                continue
                            if sub.tag.endswith("}f") or sub.tag == "f":
                                formula_text = sub.text if sub.text is not None else ""
                                if not formula_text and sub.get("t") == "shared":
                                    formula_text = "__SHARED_FORMULA__"
                            elif sub.tag.endswith("}v") or sub.tag == "v":
                                val_text = sub.text
                            elif sub.tag.endswith("}is") or sub.tag == "is":
                                parts = [
                                    t.text or ""
                                    for t in sub.iter()
                                    if isinstance(t.tag, str) and (t.tag.endswith("}t") or t.tag == "t")
                                ]
                                inline_text = "".join(parts)

                        value: float | str | None = None
                        num: float | None = None

                        if ctype == "s":
                            if val_text is not None and val_text.isdigit():
                                si_idx = int(val_text)
                                if 0 <= si_idx < len(shared_strings):
                                    value = shared_strings[si_idx]
                        elif ctype == "inlineStr":
                            value = inline_text
                        elif ctype == "str":
                            value = val_text
                        elif ctype in ("b", "e"):
                            value = val_text
                        else:
                            if val_text is not None:
                                num = _try_float(val_text)
                                value = num if num is not None else val_text

                        if value is None and formula_text is None:
                            continue

                        cd = CellData(
                            row=r_idx,
                            col=c_idx,
                            value=value,
                            num=num,
                            style_idx=style_idx,
                            formula=formula_text,
                            cell_type=ctype,
                        )
                        sheet.cells[(r_idx, c_idx)] = cd
                        sheet.rows[r_idx][c_idx] = cd
                        if r_idx > sheet.max_row:
                            sheet.max_row = r_idx
                        if c_idx > sheet.max_col:
                            sheet.max_col = c_idx
                    _clear_elem(elem)
        # If truncated early on a huge sheet, still check trailing metadata for active autofilter / CF
        if truncated and sheet.hidden_rows:
            raw_tail = zf.read(info)[-65536:]
            if b"filterColumn" in raw_tail:
                sheet.has_active_autofilter = True
    except Exception:
        return sheet

    return sheet


def _load_workbook_ooxml(path: Path) -> tuple[zipfile.ZipFile, dict[str, SheetData], dict[int, StyleInfo]] | None:
    try:
        if path.stat().st_size > MAX_XLSX_BYTES:
            return None
        zf = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile):
        return None

    try:
        wb_root = _read_zip_xml(zf, "xl/workbook.xml")
        if wb_root is None:
            zf.close()
            return None
        wb_rels = _parse_rels(zf, "xl/workbook.xml")
        styles = _parse_styles(zf)
        shared_strings = _parse_shared_strings(zf)

        names_low = {n.lower(): n for n in zf.namelist()}
        chart_or_pivot_members = [
            orig for low, orig in names_low.items()
            if low.startswith("xl/charts/chart") or low.startswith("xl/pivotcache/pivotcachedefinition")
        ]
        # Identify specific sheet names referenced by charts/pivots so only those get higher caps
        referenced_sheets_ci: set[str] = set()
        for mem in chart_or_pivot_members[:40]:
            croot = _read_zip_xml(zf, mem)
            if croot is None:
                continue
            for f_el in croot.xpath(".//*[local-name()='numRef']/*[local-name()='f']"):
                if f_el.text and "!" in f_el.text:
                    sn = f_el.text.split("!", 1)[0].strip("() '").replace("''", "'")
                    if sn:
                        referenced_sheets_ci.add(sn.lower())
            for ws_el in croot.xpath(".//*[local-name()='worksheetSource']"):
                sn = ws_el.get("sheet", "")
                if sn:
                    referenced_sheets_ci.add(sn.lower())

        sheets: dict[str, SheetData] = {}
        total_cells = 0
        sheet_els = wb_root.xpath(".//*[local-name()='sheets']/*[local-name()='sheet']")
        for sh_idx, sh_el in enumerate(sheet_els):
            name = sh_el.get("name", "")
            state = sh_el.get("state", "visible")
            rid = None
            for k, v in sh_el.attrib.items():
                if k.endswith("}id") or k == "id":
                    rid = v
                    break
            if not name or not rid or rid not in wb_rels:
                continue
            rtype, target = wb_rels[rid]
            if "worksheet" not in rtype.lower() and "/worksheets/" not in target.lower():
                continue
            is_priority_sheet = (state == "veryHidden") or (name.lower() in referenced_sheets_ci)
            if not is_priority_sheet and (sh_idx >= MAX_SHEETS or total_cells >= MAX_WORKBOOK_CELLS):
                continue
            row_cap = MAX_SHEET_ROWS if is_priority_sheet else MAX_PLAIN_SHEET_ROWS
            per_sheet_cap = MAX_CELLS_PER_SHEET * 2 if is_priority_sheet else MAX_CELLS_PER_SHEET
            sd = _parse_worksheet(
                zf, name, target, state, shared_strings, styles, max_rows=row_cap, max_cells=per_sheet_cap
            )
            if sd is not None:
                sheets[name] = sd
                total_cells += len(sd.cells)
        return zf, sheets, styles
    except Exception:
        zf.close()
        return None


# ---------------------------------------------------------------------------
# Rule 1: xlsx_chart_cache_contradiction
# ---------------------------------------------------------------------------


def _parse_formula_cells(formula: str) -> list[tuple[str, int, int]] | None:
    """Expand an A1 range formula (or simple union) into [(sheet_name, row, col), ...]."""
    f = formula.strip()
    if not f or "#REF!" in f or "[" in f or "]" in f:
        return None
    if f.startswith("(") and f.endswith(")"):
        parts = [p.strip() for p in f[1:-1].split(",") if p.strip()]
    else:
        parts = [f]

    coords: list[tuple[str, int, int]] = []
    for part in parts:
        m = _RANGE_PART_RX.match(part)
        if not m:
            return None
        sheet_name = (m.group(1).replace("''", "'") if m.group(1) is not None else m.group(2)) or ""
        if not sheet_name:
            return None
        c1 = _col_to_idx(m.group(3))
        r1 = int(m.group(4))
        c2 = _col_to_idx(m.group(5)) if m.group(5) else c1
        r2 = int(m.group(6)) if m.group(6) else r1
        if r2 < r1 or c2 < c1:
            r1, r2 = min(r1, r2), max(r1, r2)
            c1, c2 = min(c1, c2), max(c1, c2)
        # Only handle clean 1D ranges (single column or single row) to avoid 2D ambiguity
        if (r2 - r1 > 0) and (c2 - c1 > 0):
            return None
        if (r2 - r1 + 1) * (c2 - c1 + 1) > 5000:
            return None
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                coords.append((sheet_name, r, c))
    return coords or None


def _check_xlsx_chart_cache_contradiction(
    path: Path,
    zf: zipfile.ZipFile,
    sheets: dict[str, SheetData],
) -> list[dict]:
    hits: list[dict] = []
    chart_members = [
        m for m in zf.namelist()
        if re.match(r"^xl/charts/chart\d+\.xml$", m, re.IGNORECASE)
    ]
    if not chart_members:
        return hits

    # Case-insensitive sheet lookup fallback
    sheets_ci = {k.lower(): v for k, v in sheets.items()}

    for member in sorted(chart_members):
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        root = _read_zip_xml(zf, member)
        if root is None:
            continue

        # Skip PivotCharts: Excel omits PivotTable subtotal/grand-total rows from <c:numCache>
        # while keeping the full PivotTable range in <c:f>, causing benign index shifts.
        if root.xpath(".//*[local-name()='pivotSource']"):
            continue

        # Check plotVisOnly (default True in Excel when omitted)
        pvo_els = root.xpath(".//*[local-name()='plotVisOnly']")
        plot_vis_only = True
        if pvo_els:
            plot_vis_only = pvo_els[0].get("val", "1") not in ("0", "false")

        for num_ref in root.xpath(".//*[local-name()='numRef']"):
            if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
                break
            f_el = num_ref.find("./{*}f")
            cache_el = num_ref.find("./{*}numCache")
            if f_el is None or cache_el is None or not f_el.text:
                continue

            formula = f_el.text.strip()
            coords = _parse_formula_cells(formula)
            if not coords or len(coords) < 3:
                continue

            fmt_el = cache_el.find("./{*}formatCode")
            fmt_code = fmt_el.text if fmt_el is not None and fmt_el.text else ""

            cached_pts: dict[int, float] = {}
            for pt in cache_el.findall("./{*}pt"):
                idx_s = pt.get("idx")
                v_el = pt.find("./{*}v")
                if idx_s is None or not idx_s.isdigit() or v_el is None:
                    continue
                val = _try_float(v_el.text)
                if val is not None:
                    cached_pts[int(idx_s)] = val

            if len(cached_pts) < 3:
                continue

            # Resolve cells on worksheet; test both full coords and visible-only coords
            # because Excel strips hidden rows/cols from chart caches when plotVisOnly=1.
            def _eval_alignment(coord_list: list[tuple[str, int, int]]) -> tuple[list[dict], list[tuple[float, float]], int, int]:
                diffs: list[dict] = []
                all_pairs: list[tuple[float, float]] = []
                formula_diffs = 0
                for idx, c_val in sorted(cached_pts.items()):
                    if idx >= len(coord_list):
                        continue
                    sname, r, c = coord_list[idx]
                    sh = sheets.get(sname) or sheets_ci.get(sname.lower())
                    if sh is None:
                        continue
                    cd = sh.cells.get((r, c))
                    if cd is None or cd.num is None:
                        # Skip empty / uncached formula / non-numeric cells
                        continue
                    s_val = cd.num
                    all_pairs.append((c_val, s_val))
                    abs_d = abs(c_val - s_val)
                    denom = max(abs(c_val), abs(s_val), 1e-12)
                    rel_d = abs_d / denom
                    if abs_d > 1e-3 and rel_d > 0.02 and not _is_display_rounding(c_val, s_val):
                        if cd.formula is not None:
                            formula_diffs += 1
                        diffs.append({
                            "idx": idx,
                            "cell": f"{sname}!{_idx_to_col(c)}{r}",
                            "chart_cached": round(c_val, 6),
                            "sheet_value": round(s_val, 6),
                            "rel_diff": round(rel_d, 4),
                            "abs_diff": round(abs_d, 6),
                            "sign_flip": (c_val * s_val < 0 and abs(c_val) > 1e-2 and abs(s_val) > 1e-2),
                            "has_formula": cd.formula is not None,
                        })
                return diffs, all_pairs, formula_diffs, len(all_pairs)

            diffs_full, pairs_full, fdiffs_full, n_compared = _eval_alignment(coords)
            if not diffs_full:
                continue

            # Check visible-only alignment if any referenced row/col is hidden
            has_hidden = any(
                (sheets.get(sn) or sheets_ci.get(sn.lower())) is not None
                and (
                    r in (sheets.get(sn) or sheets_ci.get(sn.lower())).hidden_rows
                    or c in (sheets.get(sn) or sheets_ci.get(sn.lower())).hidden_cols
                )
                for sn, r, c in coords
            )
            if has_hidden and plot_vis_only:
                vis_coords = [
                    (sn, r, c)
                    for sn, r, c in coords
                    if (sh := (sheets.get(sn) or sheets_ci.get(sn.lower()))) is not None
                    and r not in sh.hidden_rows
                    and c not in sh.hidden_cols
                ]
                diffs_vis, pairs_vis, fdiffs_vis, n_vis_compared = _eval_alignment(vis_coords)
                if len(diffs_vis) < len(diffs_full):
                    diffs_full, pairs_full, fdiffs_full, n_compared = diffs_vis, pairs_vis, fdiffs_vis, n_vis_compared

            if len(diffs_full) < 2 or n_compared < 3:
                continue

            diff_pairs = [(d["chart_cached"], d["sheet_value"]) for d in diffs_full]
            if "%" in fmt_code and _is_constant_power10_or_pct_scaling(diff_pairs):
                continue
            if _is_constant_power10_or_pct_scaling(diff_pairs):
                continue
            if _is_date_1904_offset(diff_pairs):
                continue

            # Check if chart cache is simply a cumulative sum, reversed order, or order-preserving
            # subsequence of the sheet range (e.g. skipping blank/subtotal rows in grouped tables)
            if len(pairs_full) >= 3:
                sheet_arr = np.array([p[1] for p in pairs_full], dtype=float)
                chart_arr = np.array([p[0] for p in pairs_full], dtype=float)
                if np.allclose(chart_arr, np.cumsum(sheet_arr), rtol=0.02, atol=1e-3):
                    continue
                if np.allclose(chart_arr, sheet_arr[::-1], rtol=0.02, atol=1e-3):
                    continue
                # Order-preserving subsequence check against all numeric values in the referenced range
                full_sheet_vals = []
                for sn, rr, cc in coords:
                    sh_ref = sheets.get(sn) or sheets_ci.get(sn.lower())
                    if sh_ref is not None:
                        cd_ref = sh_ref.cells.get((rr, cc))
                        if cd_ref is not None and cd_ref.num is not None:
                            full_sheet_vals.append(cd_ref.num)
                ordered_cached = [cached_pts[k] for k in sorted(cached_pts)]
                s_pos = 0
                matched_subseq = 0
                for cv in ordered_cached:
                    while s_pos < len(full_sheet_vals):
                        sv = full_sheet_vals[s_pos]
                        s_pos += 1
                        if abs(cv - sv) <= max(1e-3, 0.02 * max(abs(cv), abs(sv))):
                            matched_subseq += 1
                            break
                if matched_subseq == len(ordered_cached):
                    continue

            sign_flips = sum(1 for d in diffs_full if d["sign_flip"])
            rho = None
            if len(pairs_full) >= 4:
                c_arr = np.array([p[0] for p in pairs_full], dtype=float)
                s_arr = np.array([p[1] for p in pairs_full], dtype=float)
                if np.std(c_arr) > 1e-12 and np.std(s_arr) > 1e-12:
                    rho_val = spearmanr(c_arr, s_arr).statistic
                    if math.isfinite(rho_val):
                        rho = round(float(rho_val), 4)

            max_rel = max(d["rel_diff"] for d in diffs_full)
            material = (
                len(diffs_full) >= 3
                or (sign_flips >= 2)
                or (len(diffs_full) >= 2 and rho is not None and rho < 0.85)
            )
            if not material:
                continue

            # Skip if sheet range is an uncalculated volatile formula like RAND()
            # (still record formula_diffs so downstream review can see hardcoded vs formula)
            score = 0.96 if (len(diffs_full) >= 4 and fdiffs_full == 0) else 0.92
            hits.append(
                _make_hit(
                    "xlsx_chart_cache_contradiction",
                    path,
                    score=score,
                    evidence={
                        "chart_xml": member,
                        "formula_ref": formula,
                        "n_compared": n_compared,
                        "n_contradictions": len(diffs_full),
                        "n_formula_contradictions": fdiffs_full,
                        "sign_flips": sign_flips,
                        "max_rel_diff": round(max_rel, 4),
                        "spearman_rho": rho,
                        "samples": diffs_full[:10],
                    },
                )
            )
    return hits


# ---------------------------------------------------------------------------
# Rule 2: xlsx_pivot_cache_contradiction
# ---------------------------------------------------------------------------


def _parse_pivot_shared_items(field_el: etree._Element) -> list[float | str | None]:
    items: list[float | str | None] = []
    si = field_el.find("./{*}sharedItems")
    if si is None:
        return items
    for child in si:
        if not isinstance(child.tag, str):
            continue
        lname = child.tag.rsplit("}", 1)[-1]
        if lname == "n":
            items.append(_try_float(child.get("v")))
        elif lname in ("s", "d", "e"):
            items.append(child.get("v", ""))
        elif lname == "b":
            items.append(child.get("v", ""))
        elif lname == "m":
            items.append(None)
        else:
            items.append(child.get("v"))
    return items


def _check_xlsx_pivot_cache_contradiction(
    path: Path,
    zf: zipfile.ZipFile,
    sheets: dict[str, SheetData],
) -> list[dict]:
    hits: list[dict] = []
    def_members = [
        m for m in zf.namelist()
        if re.match(r"^xl/pivotCache/pivotCacheDefinition\d+\.xml$", m, re.IGNORECASE)
    ]
    if not def_members:
        return hits

    sheets_ci = {k.lower(): v for k, v in sheets.items()}

    for def_member in sorted(def_members):
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        def_root = _read_zip_xml(zf, def_member)
        if def_root is None:
            continue

        ws_src = def_root.xpath(".//*[local-name()='cacheSource']/*[local-name()='worksheetSource']")
        if not ws_src:
            continue
        src_el = ws_src[0]
        src_sheet_name = src_el.get("sheet", "")
        src_ref = src_el.get("ref", "")
        if not src_sheet_name or not src_ref:
            continue

        # Resolve pivotCacheRecords XML via rels
        rels = _parse_rels(zf, def_member)
        rec_member = None
        for _rid, (rtype, target) in rels.items():
            if "pivotcacherecords" in rtype.lower() or "pivotcacherecords" in target.lower():
                rec_member = target
                break
        if not rec_member:
            continue

        rec_root = _read_zip_xml(zf, rec_member)
        if rec_root is None:
            continue

        # Parse field names & shared item lookup tables
        field_els = def_root.xpath(".//*[local-name()='cacheFields']/*[local-name()='cacheField']")
        if not field_els:
            continue
        field_names = [f.get("name", f"col_{i}") for i, f in enumerate(field_els)]
        shared_tables = [_parse_pivot_shared_items(f) for f in field_els]

        # Reconstruct cached rows
        cached_rows: list[list[float | str | None]] = []
        for r_el in rec_root:
            if not isinstance(r_el.tag, str) or not (r_el.tag.endswith("}r") or r_el.tag == "r"):
                continue
            row_vals: list[float | str | None] = []
            for idx, child in enumerate(r_el):
                if not isinstance(child.tag, str):
                    continue
                lname = child.tag.rsplit("}", 1)[-1]
                if lname == "x":
                    sidx = int(child.get("v", "0") or 0)
                    tbl = shared_tables[idx] if idx < len(shared_tables) else []
                    row_vals.append(tbl[sidx] if 0 <= sidx < len(tbl) else None)
                elif lname == "n":
                    row_vals.append(_try_float(child.get("v")))
                elif lname in ("s", "d", "b", "e"):
                    row_vals.append(child.get("v", ""))
                elif lname == "m":
                    row_vals.append(None)
                else:
                    row_vals.append(child.get("v"))
            if any(v is not None and v != "" for v in row_vals):
                cached_rows.append(row_vals)
            if len(cached_rows) >= 10_000:
                break

        if len(cached_rows) < 3:
            continue

        # Parse worksheet source ref
        m = _RANGE_PART_RX.match(src_ref)
        if not m:
            continue
        c1 = _col_to_idx(m.group(3))
        r1 = int(m.group(4))
        c2 = _col_to_idx(m.group(5)) if m.group(5) else c1
        r2 = int(m.group(6)) if m.group(6) else r1
        sh = sheets.get(src_sheet_name) or sheets_ci.get(src_sheet_name.lower())
        if sh is None:
            # Skip missing/renamed source tabs (e.g. tab renamed after creating summary pivot)
            continue

        # Guard against sheet truncation: if source ref exceeds MAX_SHEET_ROWS, we cannot compare row counts
        sheet_truncated = (r2 - r1) >= (MAX_SHEET_ROWS - 1)

        # Extract current worksheet rows (r1+1..r2, assuming r1 is header row)
        sheet_rows: list[list[float | str | None]] = []
        n_cols = min(len(field_names), c2 - c1 + 1)
        for r in range(r1 + 1, min(r2 + 1, r1 + 10_005)):
            rdict = sh.rows.get(r)
            if not rdict:
                continue
            vals = []
            for offset in range(n_cols):
                cd = rdict.get(c1 + offset)
                if cd is None:
                    vals.append(None)
                elif cd.num is not None:
                    vals.append(cd.num)
                else:
                    vals.append(cd.value)
            if any(v is not None and v != "" for v in vals):
                sheet_rows.append(vals)

        # Case A: Retained extra/deleted rows in pivot cache not in visible source range
        extra_rows = len(cached_rows) - len(sheet_rows)
        if not sheet_truncated and extra_rows >= 3 and (len(sheet_rows) == 0 or extra_rows / max(len(cached_rows), 1) >= 0.05):
            # Check if numeric totals materially differ across any numeric field
            col_shifts = []
            for j in range(n_cols):
                if _SUMMARY_OR_AXIS_HEADER_RX.search(field_names[j]):
                    continue
                c_nums = [row[j] for row in cached_rows if j < len(row) and isinstance(row[j], (int, float))]
                s_nums = [row[j] for row in sheet_rows if j < len(row) and isinstance(row[j], (int, float))]
                if len(c_nums) >= 4 and len(c_nums) > len(s_nums):
                    c_sum = float(np.sum(c_nums))
                    s_sum = float(np.sum(s_nums)) if s_nums else 0.0
                    rel_shift = abs(c_sum - s_sum) / max(abs(c_sum), abs(s_sum), 1e-9)
                    if rel_shift >= 0.05 and abs(c_sum - s_sum) > 1e-3:
                        col_shifts.append({
                            "field": field_names[j],
                            "cached_count": len(c_nums),
                            "sheet_count": len(s_nums),
                            "cached_sum": round(c_sum, 4),
                            "sheet_sum": round(s_sum, 4),
                            "rel_shift": round(rel_shift, 4),
                        })
            if col_shifts:
                hits.append(
                    _make_hit(
                        "xlsx_pivot_cache_contradiction",
                        path,
                        score=0.95,
                        evidence={
                            "kind": "retained_extra_rows_in_pivot_cache",
                            "pivot_def": def_member,
                            "pivot_records": rec_member,
                            "source_sheet": src_sheet_name,
                            "source_ref": src_ref,
                            "cached_row_count": len(cached_rows),
                            "sheet_row_count": len(sheet_rows),
                            "extra_cached_rows": extra_rows,
                            "material_column_shifts": col_shifts[:8],
                        },
                    )
                )
                continue

        # Case B: Same-length (or aligned) numeric value contradictions between cache and source sheet
        if len(cached_rows) == len(sheet_rows) and len(cached_rows) >= 3:
            diffs = []
            diff_pairs = []
            for i, (crow, srow) in enumerate(zip(cached_rows, sheet_rows)):
                for j in range(min(len(crow), len(srow), n_cols)):
                    cv = crow[j]
                    sv = srow[j]
                    if not (isinstance(cv, (int, float)) and isinstance(sv, (int, float))):
                        continue
                    abs_d = abs(cv - sv)
                    rel_d = abs_d / max(abs(cv), abs(sv), 1e-12)
                    if abs_d > 1e-3 and rel_d > 0.02 and not _is_display_rounding(cv, sv):
                        diff_pairs.append((cv, sv))
                        diffs.append({
                            "row_offset": i + 1,
                            "field": field_names[j],
                            "cached_value": round(cv, 6),
                            "sheet_value": round(sv, 6),
                            "rel_diff": round(rel_d, 4),
                        })
            if len(diffs) >= 3 and not _is_constant_power10_or_pct_scaling(diff_pairs) and not _is_date_1904_offset(diff_pairs):
                hits.append(
                    _make_hit(
                        "xlsx_pivot_cache_contradiction",
                        path,
                        score=0.95,
                        evidence={
                            "kind": "value_contradiction_vs_source_sheet",
                            "pivot_def": def_member,
                            "pivot_records": rec_member,
                            "source_sheet": src_sheet_name,
                            "source_ref": src_ref,
                            "n_rows": len(cached_rows),
                            "n_contradictions": len(diffs),
                            "samples": diffs[:10],
                        },
                    )
                )
    return hits


# ---------------------------------------------------------------------------
# Rule 3: xlsx_hidden_row_pvalue_flip
# ---------------------------------------------------------------------------


def _row_text_summary(sheet: SheetData, r: int) -> str:
    rdict = sheet.rows.get(r)
    if not rdict:
        return ""
    parts = []
    for c in sorted(rdict):
        cd = rdict[c]
        if isinstance(cd.value, str) and cd.value.strip():
            parts.append(cd.value.strip())
    return " ".join(parts)


def _find_col_header(sheet: SheetData, col: int, first_data_row: int) -> str:
    """Look 1-3 rows above first_data_row for a text header in this column."""
    parts = []
    for r in range(max(1, first_data_row - 3), first_data_row):
        cd = sheet.cells.get((r, col))
        if cd is not None and isinstance(cd.value, str) and cd.value.strip():
            parts.append(cd.value.strip())
    return " | ".join(parts)


def _check_xlsx_hidden_row_pvalue_flip(
    path: Path,
    sheets: dict[str, SheetData],
    styles: dict[int, StyleInfo],
) -> list[dict]:
    hits: list[dict] = []
    for sheet in sheets.values():
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        if sheet.state != "visible":
            continue
        if sheet.has_active_autofilter:
            # AutoFilter sets hidden="1" on filtered rows — not manual row hiding!
            continue

        # Manual hidden rows = hidden rows that are NOT outline/grouped collapse rows
        manual_hidden = sheet.hidden_rows - sheet.outline_rows
        if not manual_hidden:
            continue

        # If a huge sheet has >50% of all populated rows hidden, likely an unfiltered view/collapse
        populated_rows = sorted(sheet.rows.keys())
        if len(populated_rows) < 6:
            continue
        if len(populated_rows) > 80 and len(manual_hidden) / len(populated_rows) > 0.50:
            continue

        # Segment populated rows into contiguous table blocks (split by >=2 blank rows)
        blocks: list[list[int]] = []
        cur_block: list[int] = []
        for r in populated_rows:
            if cur_block and (r - cur_block[-1]) >= 3:
                blocks.append(cur_block)
                cur_block = [r]
            else:
                cur_block.append(r)
        if cur_block:
            blocks.append(cur_block)

        for block_rows in blocks:
            if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
                break
            block_hidden = [r for r in block_rows if r in manual_hidden]
            block_visible = [r for r in block_rows if r not in sheet.hidden_rows]
            if not block_hidden or len(block_visible) < 4:
                continue

            # Collect all row numbers referenced by visible formulas on this sheet
            # (hidden rows feeding visible ratio/normalization formulas like LC-MS internal standards are benign)
            formula_ref_rows: set[int] = set()
            for vr in block_visible:
                for cd in sheet.rows.get(vr, {}).values():
                    if cd.formula:
                        for m_ref in re.finditer(r"\$?[A-Z]{1,3}\$?(\d+)", cd.formula):
                            formula_ref_rows.add(int(m_ref.group(1)))

            # Filter candidate hidden rows to data rows (not summary/excluded/formula-input/draft-duplicate/header)
            valid_hidden_rows: list[int] = []
            for hr in block_hidden:
                if hr in formula_ref_rows:
                    continue
                rtxt = _row_text_summary(sheet, hr)
                if rtxt and (_SUMMARY_ROW_RX.search(rtxt) or _EXCLUSION_DISCLOSURE_RX.search(rtxt)):
                    continue
                rdict = sheet.rows.get(hr, {})
                num_cells = [cd for cd in rdict.values() if cd.num is not None]
                str_cells = [cd for cd in rdict.values() if isinstance(cd.value, str) and cd.value.strip()]
                if not num_cells:
                    continue
                # Skip if mostly strings (header row)
                if len(str_cells) >= 3 and len(str_cells) > len(num_cells):
                    continue
                # Skip if any numeric cell uses a summary formula or references another hidden row
                if any(cd.formula and _SUMMARY_FORMULA_RX.search(cd.formula) for cd in num_cells):
                    continue
                # Skip if this hidden row is a swapped/backup duplicate of an adjacent visible row (>=75% shared numeric multiset)
                hid_rounded = Counter(round(cd.num, 4) for cd in num_cells if cd.num is not None)
                is_dup_draft = False
                for adj_r in (hr - 1, hr + 1, hr - 2, hr + 2):
                    if adj_r in sheet.hidden_rows or adj_r not in sheet.rows:
                        continue
                    adj_nums = Counter(
                        round(cd.num, 4) for cd in sheet.rows[adj_r].values() if cd.num is not None
                    )
                    if len(hid_rounded) >= 3 and adj_nums:
                        overlap = sum((hid_rounded & adj_nums).values())
                        if overlap / max(sum(hid_rounded.values()), 1) >= 0.75:
                            is_dup_draft = True
                            break
                if is_dup_draft:
                    continue
                valid_hidden_rows.append(hr)

            if not valid_hidden_rows:
                continue

            # Identify experimental numeric columns in this block
            # First detect if the table has a disclosed exclusion column
            first_row = block_rows[0]
            all_cols = sorted({c for r in block_rows for c in sheet.rows.get(r, {})})
            if len(all_cols) > 120:
                continue

            has_exclusion_col = False
            for c in all_cols:
                hdr = _find_col_header(sheet, c, first_row + 1)
                if hdr and _EXCLUSION_DISCLOSURE_RX.search(hdr):
                    has_exclusion_col = True
                    break
            if has_exclusion_col:
                continue

            # Collect column data: visible vs hidden numeric observations
            col_vis: dict[int, list[float]] = {}
            col_hid: dict[int, list[float]] = {}
            col_headers: dict[int, str] = {}

            for c in all_cols:
                if c in sheet.hidden_cols:
                    continue
                vis_vals: list[float] = []
                hid_vals: list[float] = []
                vis_rows_c: list[int] = []
                hid_rows_c: list[int] = []
                is_date_col = False
                summary_formula_cnt = 0

                for r in block_rows:
                    cd = sheet.cells.get((r, c))
                    if cd is None or cd.num is None:
                        continue
                    st = styles.get(cd.style_idx)
                    if st and st.is_date:
                        is_date_col = True
                        break
                    if cd.formula and _SUMMARY_FORMULA_RX.search(cd.formula):
                        summary_formula_cnt += 1
                    if r in valid_hidden_rows:
                        hid_vals.append(cd.num)
                        hid_rows_c.append(r)
                    elif r not in sheet.hidden_rows:
                        # Skip visible summary rows
                        rtxt = _row_text_summary(sheet, r)
                        if rtxt and _SUMMARY_ROW_RX.search(rtxt):
                            continue
                        vis_vals.append(cd.num)
                        vis_rows_c.append(r)

                if is_date_col or len(vis_vals) < 3:
                    continue
                if summary_formula_cnt >= max(1, len(vis_vals) // 2):
                    continue
                # Find column header above first numeric row
                first_num_r = min(vis_rows_c + hid_rows_c)
                hdr = _find_col_header(sheet, c, first_num_r)
                if not hdr:
                    # Require labeled experimental columns!
                    continue
                if _SUMMARY_OR_AXIS_HEADER_RX.search(hdr) or _EXCLUSION_DISCLOSURE_RX.search(hdr):
                    continue
                if _is_trivial_sequence(vis_vals):
                    continue
                # Ensure hidden rows are interleaved/adjacent AND same scale (not a separate sub-table)
                if hid_rows_c:
                    min_v, max_v = min(vis_rows_c), max(vis_rows_c)
                    # Reject hidden rows separated from visible rows by a text sub-header row
                    sub_header_rows = {
                        rr for rr in block_rows
                        if sum(1 for cd in sheet.rows.get(rr, {}).values() if isinstance(cd.value, str) and cd.value.strip()) >= 2
                        and sum(1 for cd in sheet.rows.get(rr, {}).values() if cd.num is not None) == 0
                    }
                    kept_hid = []
                    for rr, vv in zip(hid_rows_c, hid_vals):
                        if not ((min_v - 3) <= rr <= (max_v + 3)):
                            continue
                        # Check no text sub-header lies strictly between rr and the visible data range
                        if rr > max_v and any(max_v < sh_r < rr for sh_r in sub_header_rows):
                            continue
                        if rr < min_v and any(rr < sh_r < min_v for sh_r in sub_header_rows):
                            continue
                        kept_hid.append(vv)
                    if kept_hid:
                        # Scale guard: hidden rows must be within 5x order-of-magnitude of visible rows
                        vis_med = float(np.median(np.abs(vis_vals))) + 1e-9
                        hid_med = float(np.median(np.abs(kept_hid))) + 1e-9
                        if max(vis_med, hid_med) / min(vis_med, hid_med) <= 5.0:
                            col_hid[c] = kept_hid
                col_vis[c] = vis_vals
                col_headers[c] = hdr

            if not col_hid:
                continue

            # Check 1: Two-group p-value flip across 0.05 with >= 2x p-value ratio
            best_flip = None
            candidate_cols = sorted(col_vis.keys())
            for i in range(len(candidate_cols)):
                c1 = candidate_cols[i]
                for j in range(i + 1, min(i + 8, len(candidate_cols))):
                    c2 = candidate_cols[j]
                    if c1 not in col_hid and c2 not in col_hid:
                        continue
                    v1 = np.asarray(col_vis[c1], dtype=float)
                    v2 = np.asarray(col_vis[c2], dtype=float)
                    a1 = np.asarray(col_vis[c1] + col_hid.get(c1, []), dtype=float)
                    a2 = np.asarray(col_vis[c2] + col_hid.get(c2, []), dtype=float)
                    if np.std(v1) < 1e-12 and np.std(v2) < 1e-12:
                        continue
                    if np.std(a1) < 1e-12 and np.std(a2) < 1e-12:
                        continue

                    # Require similar order-of-magnitude scales (same experimental assay)
                    med1 = float(np.median(np.abs(v1))) + 1e-9
                    med2 = float(np.median(np.abs(v2))) + 1e-9
                    if max(med1, med2) / min(med1, med2) > 50.0:
                        continue

                    # Welch's t-test
                    try:
                        p_vis_t = float(ttest_ind(v1, v2, equal_var=False).pvalue)
                        p_all_t = float(ttest_ind(a1, a2, equal_var=False).pvalue)
                    except Exception:
                        p_vis_t = p_all_t = float("nan")

                    # Mann-Whitney U
                    try:
                        p_vis_mw = float(mannwhitneyu(v1, v2, alternative="two-sided").pvalue)
                        p_all_mw = float(mannwhitneyu(a1, a2, alternative="two-sided").pvalue)
                    except Exception:
                        p_vis_mw = p_all_mw = float("nan")

                    for test_name, pv, pa in (("welch_t", p_vis_t, p_all_t), ("mann_whitney", p_vis_mw, p_all_mw)):
                        if not (math.isfinite(pv) and math.isfinite(pa)):
                            continue
                        # Require hiding the rows to have CREATED significance (p_visible < 0.05 <= p_with_hidden)
                        if not (pv < 0.05 <= pa):
                            continue
                        ratio = pa / max(pv, 1e-12)
                        if ratio < 2.0:
                            continue
                        cand = {
                            "trigger": "pvalue_flip",
                            "test": test_name,
                            "sheet": sheet.name,
                            "col1": f"{_idx_to_col(c1)} ({col_headers[c1]})",
                            "col2": f"{_idx_to_col(c2)} ({col_headers[c2]})",
                            "n_vis": [len(v1), len(v2)],
                            "n_hidden": [len(col_hid.get(c1, [])), len(col_hid.get(c2, []))],
                            "hidden_rows": sorted(valid_hidden_rows)[:15],
                            "p_visible": round(pv, 6),
                            "p_with_hidden": round(pa, 6),
                            "p_ratio": round(min(ratio, 1e6), 2),
                            "means_visible": [round(float(np.mean(v1)), 5), round(float(np.mean(v2)), 5)],
                            "means_with_hidden": [round(float(np.mean(a1)), 5), round(float(np.mean(a2)), 5)],
                        }
                        if best_flip is None or cand["p_ratio"] > best_flip["p_ratio"]:
                            best_flip = cand

            if best_flip is not None:
                hits.append(_make_hit("xlsx_hidden_row_pvalue_flip", path, score=0.95, evidence=best_flip))
                continue

            # Check 2: Group mean shift >= 15% with >= 3 hidden numeric values ONLY when >= 2 experimental
            # numeric columns exist on the same block and the column has no formula cells (raw replicate table)
            best_shift = None
            if len(col_vis) >= 2:
                for c, hvals in col_hid.items():
                    if len(hvals) < 3:
                        continue
                    # Require raw numeric cells (no mixed formula/ratio rows like LC-MS standards)
                    if any(
                        sheet.cells.get((r, c)) is not None and sheet.cells[(r, c)].formula is not None
                        for r in block_rows
                    ):
                        continue
                    v_arr = np.asarray(col_vis[c], dtype=float)
                    a_arr = np.asarray(col_vis[c] + hvals, dtype=float)
                    m_vis = float(np.mean(v_arr))
                    m_all = float(np.mean(a_arr))
                    if abs(m_vis) < 1e-6 and abs(m_all) < 1e-6:
                        continue
                    shift = abs(m_all - m_vis) / max(abs(m_vis), 1e-9)
                    if shift >= 0.15:
                        cand = {
                            "trigger": "mean_shift",
                            "sheet": sheet.name,
                            "col": f"{_idx_to_col(c)} ({col_headers[c]})",
                            "n_vis": len(v_arr),
                            "n_hidden": len(hvals),
                            "hidden_rows": sorted(valid_hidden_rows)[:15],
                            "mean_visible": round(m_vis, 5),
                            "mean_with_hidden": round(m_all, 5),
                            "rel_mean_shift": round(shift, 4),
                            "hidden_sample_values": [round(x, 5) for x in hvals[:8]],
                        }
                        if best_shift is None or cand["rel_mean_shift"] > best_shift["rel_mean_shift"]:
                            best_shift = cand

            if best_shift is not None:
                hits.append(_make_hit("xlsx_hidden_row_pvalue_flip", path, score=0.91, evidence=best_shift))

    return hits


# ---------------------------------------------------------------------------
# Rule 4a: xlsx_very_hidden_sheet
# ---------------------------------------------------------------------------


def _check_xlsx_very_hidden_sheet(
    path: Path,
    sheets: dict[str, SheetData],
    styles: dict[int, StyleInfo],
) -> list[dict]:
    hits: list[dict] = []
    # Collect all dataValidation references across visible sheets
    all_dv_text = "\n".join(
        f for sh in sheets.values() if sh.state == "visible" for f in sh.dv_formulas
    ).lower()

    for sheet in sheets.values():
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        if sheet.state != "veryHidden":
            continue
        if _VERY_HIDDEN_SKIP_NAME_RX.search(sheet.name):
            continue
        if sheet.name.lower() in all_dv_text:
            continue

        nums: list[float] = []
        cols_with_nums: set[int] = set()
        for cd in sheet.cells.values():
            if cd.num is None:
                continue
            st = styles.get(cd.style_idx)
            if st and st.is_date:
                continue
            nums.append(cd.num)
            cols_with_nums.add(cd.col)

        if len(nums) < 10:
            continue
        uniq = np.unique(np.round(np.asarray(nums, dtype=float), 6))
        if len(uniq) < 5:
            continue
        if len(cols_with_nums) == 1 and _is_trivial_sequence(nums):
            continue

        sample_headers = []
        for r in sorted(sheet.rows)[:5]:
            txt = _row_text_summary(sheet, r)
            if txt:
                sample_headers.append(txt[:100])

        hits.append(
            _make_hit(
                "xlsx_very_hidden_sheet",
                path,
                score=0.96,
                evidence={
                    "sheet_name": sheet.name,
                    "sheet_xml": sheet.path,
                    "state": sheet.state,
                    "numeric_cell_count": len(nums),
                    "distinct_numeric_values": int(len(uniq)),
                    "numeric_columns": len(cols_with_nums),
                    "sample_headers": sample_headers[:3],
                    "sample_values": [round(x, 5) for x in nums[:10]],
                },
            )
        )
    return hits


# ---------------------------------------------------------------------------
# Rule 4b: xlsx_ooxml_style_leverage
# ---------------------------------------------------------------------------


def _in_cf_range(r: int, c: int, cf_ranges: list[tuple[int, int, int, int]]) -> bool:
    for r1, c1, r2, c2 in cf_ranges:
        if r1 <= r <= r2 and c1 <= c <= c2:
            return True
    return False


def _check_xlsx_ooxml_style_leverage(
    path: Path,
    sheets: dict[str, SheetData],
    styles: dict[int, StyleInfo],
) -> list[dict]:
    hits: list[dict] = []
    if not styles:
        return hits

    for sheet in sheets.values():
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        if sheet.state != "visible":
            continue
        if sheet.max_col > 120 or sheet.max_row < 8:
            continue

        # Gather contiguous numeric runs per column (excluding hidden rows & summary rows)
        col_runs: dict[int, list[list[CellData]]] = defaultdict(list)
        all_cols = sorted({c for rdict in sheet.rows.values() for c in rdict})
        for c in all_cols:
            if c in sheet.hidden_cols:
                continue
            cur_run: list[CellData] = []
            last_r = -10
            for r in sorted(sheet.rows.keys()):
                if r in sheet.hidden_rows:
                    continue
                cd = sheet.rows[r].get(c)
                if cd is None or cd.num is None:
                    if len(cur_run) >= 8:
                        col_runs[c].append(cur_run)
                    cur_run = []
                    continue
                st = styles.get(cd.style_idx)
                if st and st.is_date:
                    if len(cur_run) >= 8:
                        col_runs[c].append(cur_run)
                    cur_run = []
                    continue
                if cur_run and (r - last_r) > 2:
                    if len(cur_run) >= 8:
                        col_runs[c].append(cur_run)
                    cur_run = []
                cur_run.append(cd)
                last_r = r
            if len(cur_run) >= 8:
                col_runs[c].append(cur_run)

        # Build row-level style map across numeric columns to filter row-wide styling
        row_styles: dict[int, Counter] = defaultdict(Counter)
        row_num_cols: dict[int, int] = defaultdict(int)
        for c, runs in col_runs.items():
            for run in runs:
                for cd in run:
                    row_styles[cd.row][cd.style_idx] += 1
                    row_num_cols[cd.row] += 1

        # Map (first_row, last_row) -> sibling columns for two-group p-value check
        run_lookup: dict[int, list[CellData]] = {}
        for c, runs in col_runs.items():
            # Keep longest run per column
            longest = max(runs, key=len)
            run_lookup[c] = longest

        for c, runs in col_runs.items():
            if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
                break
            for run in runs:
                if len(run) < 8 or len(run) > 500:
                    continue
                first_r, last_r = run[0].row, run[-1].row
                hdr = _find_col_header(sheet, c, first_r)
                # Require a labeled experimental column (skip unlabeled database slices & summary/axis/geo cols)
                if not hdr or _SUMMARY_OR_AXIS_HEADER_RX.search(hdr):
                    continue

                vals = [cd.num for cd in run if cd.num is not None]
                if _is_trivial_sequence(vals):
                    continue
                # Skip formula-dominated columns (except if style-fractured cells are hardcoded!)
                n_formula = sum(1 for cd in run if cd.formula is not None)
                if n_formula > 0 and n_formula == len(run):
                    continue

                style_counts = Counter(cd.style_idx for cd in run)
                if len(style_counts) < 2:
                    continue
                s_dom, dom_cnt = style_counts.most_common(1)[0]
                if dom_cnt / len(run) < 0.72:
                    continue
                st_dom = styles.get(s_dom)
                if st_dom is None:
                    continue

                # Inspect minority styles (1-4 cells, NOT first/last row, NOT border-only, NOT highlight, NOT CF, NOT row-wide)
                for s_alt, alt_cnt in style_counts.items():
                    if s_alt == s_dom or not (1 <= alt_cnt <= 4):
                        continue
                    if alt_cnt / len(run) > 0.25:
                        continue
                    st_alt = styles.get(s_alt)
                    if st_alt is None:
                        continue
                    if st_alt.differs_only_in_border(st_dom):
                        continue
                    if st_alt.has_visual_highlight_vs(st_dom):
                        continue
                    # Also skip if base style was highlighted and alt is plain
                    if st_dom.has_visual_highlight_vs(st_alt):
                        continue

                    # Require a genuine silent FONT family or FONT size fracture (Data Colada paste artifact).
                    # Never fire on numFmt-only (Excel auto-applies numFmt=11 scientific / numFmt=3 comma to
                    # extreme magnitudes!), align-only, or identical duplicate_xf styles.
                    has_font_fracture = (
                        st_alt.font_name != st_dom.font_name
                        or (
                            st_alt.font_size is not None
                            and st_dom.font_size is not None
                            and abs(st_alt.font_size - st_dom.font_size) >= 0.5
                        )
                    )
                    if not has_font_fracture:
                        continue

                    alt_cells = [cd for cd in run if cd.style_idx == s_alt]
                    # Fractured cells must be hardcoded values (not formula-computed cells)
                    if any(cd.formula is not None for cd in alt_cells):
                        continue
                    # Exclude boundary rows (first/last row of block)
                    if any(cd.row in (first_r, last_r) for cd in alt_cells):
                        continue
                    # Exclude conditional-formatted cells
                    if any(_in_cf_range(cd.row, cd.col, sheet.cf_ranges) for cd in alt_cells):
                        continue
                    # Exclude summary rows
                    if any(_SUMMARY_ROW_RX.search(_row_text_summary(sheet, cd.row)) for cd in alt_cells):
                        continue
                    # Exclude row-wide styling (same alt style across >= 2 cols AND >= 50% of numeric cols on that row)
                    if any(
                        row_styles[cd.row][s_alt] >= 2
                        and row_num_cols[cd.row] >= 2
                        and row_styles[cd.row][s_alt] / row_num_cols[cd.row] >= 0.5
                        for cd in alt_cells
                    ):
                        continue
                    dom_cells = [cd for cd in run if cd.style_idx == s_dom]
                    alt_vals = np.asarray([cd.num for cd in alt_cells], dtype=float)
                    dom_vals = np.asarray([cd.num for cd in dom_cells], dtype=float)

                    # Statistical leverage test: alt cells must be extreme AND shift mean >= 15% OR flip p-value
                    dom_mean = float(np.mean(dom_vals))
                    dom_std = float(np.std(dom_vals, ddof=1)) if len(dom_vals) > 1 else 0.0
                    all_vals = np.asarray([cd.num for cd in run], dtype=float)
                    all_mean = float(np.mean(all_vals))

                    if dom_std < 1e-12:
                        continue
                    z_scores = np.abs(alt_vals - dom_mean) / dom_std
                    min_z = float(np.min(z_scores))
                    mean_z = float(np.mean(z_scores))
                    # Require alt cells to be genuine outliers relative to the rest of the column
                    if min_z < 1.8 or mean_z < 2.2:
                        continue
                    # All alt cells must pull in the same direction (one tail)
                    signs = np.sign(alt_vals - dom_mean)
                    if not (np.all(signs > 0) or np.all(signs < 0)):
                        continue

                    mean_shift = abs(all_mean - dom_mean) / max(abs(dom_mean), 1e-9)

                    # Check p-value flip against an adjacent sibling column
                    p_flip_info = None
                    for sib_c in (c - 1, c + 1, c - 2, c + 2):
                        sib_run = run_lookup.get(sib_c)
                        if sib_run is None or len(sib_run) < 6:
                            continue
                        if abs(sib_run[0].row - first_r) > 2:
                            continue
                        sib_hdr = _find_col_header(sheet, sib_c, sib_run[0].row)
                        if sib_hdr and _SUMMARY_OR_AXIS_HEADER_RX.search(sib_hdr):
                            continue
                        sib_vals = np.asarray([cd.num for cd in sib_run], dtype=float)
                        if np.std(sib_vals) < 1e-12:
                            continue
                        # Sibling group must be on comparable scale (avoid comparing raw vs log10 or F vs DF)
                        med_a = float(np.median(np.abs(dom_vals))) + 1e-9
                        med_b = float(np.median(np.abs(sib_vals))) + 1e-9
                        if max(med_a, med_b) / min(med_a, med_b) > 20.0:
                            continue
                        try:
                            p_all = float(ttest_ind(all_vals, sib_vals, equal_var=False).pvalue)
                            p_no_alt = float(ttest_ind(dom_vals, sib_vals, equal_var=False).pvalue)
                        except Exception:
                            continue
                        if math.isfinite(p_all) and math.isfinite(p_no_alt):
                            # Require fractured cells to CREATE statistical significance (p_with < 0.05 <= p_without)
                            flips = (p_all < 0.05 <= p_no_alt)
                            ratio = p_no_alt / max(p_all, 1e-12)
                            if flips and ratio >= 2.0:
                                p_flip_info = {
                                    "sibling_col": f"{_idx_to_col(sib_c)} ({sib_hdr or 'unlabeled'})",
                                    "p_with_fractured": round(p_all, 6),
                                    "p_without_fractured": round(p_no_alt, 6),
                                    "p_ratio": round(min(ratio, 1e6), 2),
                                }
                                break

                    if mean_shift < 0.15 and p_flip_info is None:
                        continue

                    # Describe exact silent style difference
                    style_diffs = []
                    if st_alt.font_name != st_dom.font_name:
                        style_diffs.append(f"font:{st_dom.font_name}->{st_alt.font_name}")
                    if st_alt.font_size != st_dom.font_size:
                        style_diffs.append(f"size:{st_dom.font_size}->{st_alt.font_size}")
                    if st_alt.num_fmt_id != st_dom.num_fmt_id:
                        style_diffs.append(f"numFmt:{st_dom.num_fmt_id}->{st_alt.num_fmt_id}")
                    if st_alt.align_key != st_dom.align_key:
                        style_diffs.append(f"align:{st_dom.align_key}->{st_alt.align_key}")
                    if not style_diffs:
                        style_diffs.append(f"duplicate_xf:s={s_dom}->s={s_alt}")

                    hits.append(
                        _make_hit(
                            "xlsx_ooxml_style_leverage",
                            path,
                            score=0.93 if p_flip_info else 0.88,
                            evidence={
                                "sheet": sheet.name,
                                "col": f"{_idx_to_col(c)} ({hdr or 'unlabeled'})",
                                "row_range": f"{first_r}:{last_r}",
                                "n_total": len(run),
                                "dominant_style": s_dom,
                                "fractured_style": s_alt,
                                "style_diff": style_diffs,
                                "fractured_cells": [
                                    {
                                        "cell": f"{_idx_to_col(cd.col)}{cd.row}",
                                        "value": round(float(cd.num), 6),
                                        "z_score": round(float(abs(cd.num - dom_mean) / dom_std), 2),
                                        "has_formula": cd.formula is not None,
                                    }
                                    for cd in alt_cells
                                ],
                                "mean_all": round(all_mean, 5),
                                "mean_without_fractured": round(dom_mean, 5),
                                "rel_mean_shift": round(mean_shift, 4),
                                "pvalue_flip": p_flip_info,
                            },
                        )
                    )
                    break  # One hit per column run

    return hits


def scan_xlsx(path: Path) -> list[dict]:
    """Run all v14 OOXML/Excel hidden-history rules on one `.xlsx` file."""
    loaded = _load_workbook_ooxml(path)
    if loaded is None:
        return []
    zf, sheets, styles = loaded
    hits: list[dict] = []
    try:
        hits.extend(_check_xlsx_chart_cache_contradiction(path, zf, sheets))
        hits.extend(_check_xlsx_pivot_cache_contradiction(path, zf, sheets))
        hits.extend(_check_xlsx_hidden_row_pvalue_flip(path, sheets, styles))
        hits.extend(_check_xlsx_very_hidden_sheet(path, sheets, styles))
        hits.extend(_check_xlsx_ooxml_style_leverage(path, sheets, styles))
    finally:
        zf.close()
    return hits[:MAX_HITS_PER_FILE]


# ---------------------------------------------------------------------------
# Rule 5: pdf_whitebox_occluded_text
# ---------------------------------------------------------------------------


def _is_opaque_solid_box(d: dict) -> tuple[bool, str]:
    """Return (is_solid_opaque_box, fill_kind) for a PyMuPDF drawing dict."""
    dtype = d.get("type", "")
    if dtype not in ("f", "fs"):
        return False, ""
    fill = d.get("fill")
    if fill is None:
        return False, ""
    opacity = d.get("fill_opacity")
    if opacity is not None and opacity < 0.85:
        return False, ""
    # Reject compound / even-odd cutout paths (e.g. frames with holes)
    if d.get("even_odd") and len(d.get("items", [])) > 5:
        return False, ""
    items = d.get("items", [])
    if not items or len(items) > 8:
        return False, ""
    # Must be a simple rectangle ('re') or closed 4-5 segment polygon
    is_rect_like = False
    if len(items) == 1 and items[0][0] == "re":
        is_rect_like = True
    elif all(it[0] == "l" for it in items) and 3 <= len(items) <= 5:
        is_rect_like = True
    if not is_rect_like:
        return False, ""

    # Classify fill color
    if isinstance(fill, (tuple, list)):
        if all(c >= 0.92 for c in fill):
            return True, "white"
        if all(c <= 0.08 for c in fill):
            return True, "black"
        return True, "solid_color"
    return False, ""


def _rect_intersection_area(r1: pymupdf.Rect, r2: pymupdf.Rect) -> float:
    inter = r1 & r2
    if inter.is_empty or inter.width <= 0 or inter.height <= 0:
        return 0.0
    return float(inter.width * inter.height)


def _norm_text(s: str) -> str:
    return re.sub(r"[\s=:,;.\-_/\u00a0]+", "", s.strip()).lower()


_MANUSCRIPT_ID_RX = re.compile(r"\b[A-Z]{2,10}-\d{2}-\d{2,6}[A-Z]?\b")
_CITATION_BRACKET_RX = re.compile(r"(?:\[\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]|\(\s*\d{1,3}(?:\s*[-–,]\s*\d{1,3})*\s*\))")
_REF_META_NUM_RX = re.compile(
    r"\b(?:fig(?:ure)?s?|tables?|supp(?:lement(?:ary)?)?|extended\s+data|reviewer|ref(?:erence)?|"
    r"license|version|step|panel|section|page|line|appendix)\s*\.?\s*#?\s*\d+(?:\.\d+)*",
    re.IGNORECASE,
)
_PEER_REVIEW_FILE_RX = re.compile(
    r"(?:transrepform|mdarchecklist|peer[-_ ]?review|reviewer[-_ ]?response|reporting[-_ ]?summary)",
    re.IGNORECASE,
)
_PEER_REVIEW_PAGE_RX = re.compile(
    r"\b(?:reviewer\s+figure|response\s+to\s+reviewers?|peer\s+review\s+file|point-by-point\s+response)\b",
    re.IGNORECASE,
)


def _page_content_too_large(page: pymupdf.Page) -> bool:
    """Guard against dense vector pages or giant Form XObjects that stall MuPDF C code."""
    try:
        doc = page.parent
        if doc is not None:
            # 1. Check compressed /Contents stream lengths BEFORE decompressing via read_contents()
            total_comp = 0
            for cxref in page.get_contents():
                ktype, kval = doc.xref_get_key(int(cxref), "Length")
                if ktype == "int" and kval.isdigit():
                    total_comp += int(kval)
                    if total_comp > MAX_PAGE_COMPRESSED_BYTES:
                        return True
            # 2. Check Form XObject stream lengths (e.g. embedded single-cell UMAPs / scatter plots)
            xobjs = page.get_xobjects()
            if len(xobjs) > 120:
                return True
            total_xobj_len = 0
            for xo in xobjs:
                xref = int(xo[0])
                ktype, kval = doc.xref_get_key(xref, "Length")
                if ktype == "int" and kval.isdigit():
                    xlen = int(kval)
                    if xlen > 150_000:
                        return True
                    total_xobj_len += xlen
                    if total_xobj_len > 250_000:
                        return True
        # 3. Check uncompressed content length
        if len(page.read_contents()) > MAX_PAGE_CONTENT_BYTES:
            return True
        return False
    except PDF_ERRORS:
        return True


def _check_pdf_whitebox_occluded_text(path: Path, doc: pymupdf.Document) -> list[dict]:
    hits: list[dict] = []
    n_pages = min(len(doc), MAX_PDF_PAGES)

    for page_idx in range(n_pages):
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        try:
            page = doc[page_idx]
            if _page_content_too_large(page):
                continue
            page_rect = page.rect
            page_area = float(page_rect.width * page_rect.height)
            if page_area <= 0:
                continue
            drawings = page.get_drawings()
            if not drawings or len(drawings) > MAX_PAGE_DRAWINGS:
                continue

            # Filter candidate opaque solid boxes (skip tiny scatter/heatmap cells & huge pages)
            boxes: list[tuple[int, pymupdf.Rect, str, str, float]] = []
            for d in drawings:
                ok, fill_kind = _is_opaque_solid_box(d)
                if not ok:
                    continue
                rect = pymupdf.Rect(d["rect"]) & page_rect
                if rect.is_empty or rect.width < 10.0 or rect.height < 6.0:
                    continue
                box_area = float(rect.width * rect.height)
                if box_area > 0.35 * page_area:
                    continue
                boxes.append((int(d["seqno"]), rect, fill_kind, d.get("layer", ""), box_area))
                if len(boxes) > 2500:
                    break

            if not boxes:
                continue
            # On dense vector pages (e.g. heatmaps/histograms with >400 colored cells), only keep white/black boxes
            if len(boxes) > 400:
                boxes = [b for b in boxes if b[2] in ("white", "black")]
                if not boxes or len(boxes) > 1200:
                    continue

            # Extract text spans with exact z-order seqno
            traces = page.get_texttrace()
            if not traces or len(traces) > 15_000:
                continue

            spans: list[tuple[int, pymupdf.Rect, str, str, float]] = []
            for tr in traces:
                # Skip invisible OCR rendering mode (type == 3)
                if tr.get("type", 0) == 3:
                    continue
                if tr.get("opacity", 1.0) < 0.2:
                    continue
                size = float(tr.get("size", 0.0) or 0.0)
                if size < 4.0:
                    continue
                color = tr.get("color")
                if isinstance(color, (tuple, list)) and len(color) > 0 and all(c >= 0.95 for c in color):
                    # White text (often invisible spacer/watermark)
                    continue
                chars = tr.get("chars") or ()
                txt = "".join(chr(c[0]) for c in chars if c[0] >= 32).strip()
                if not txt or len(txt) < 2:
                    continue
                bbox = pymupdf.Rect(tr["bbox"])
                # Must be visibly inside page cropbox
                if _rect_intersection_area(bbox, page_rect) < 0.85 * max(bbox.width * bbox.height, 1e-6):
                    continue
                spans.append((int(tr["seqno"]), bbox, txt, tr.get("layer", ""), size))

            if not spans:
                continue

            # Margin thresholds (skip top/bottom 7.5% headers/footers)
            top_cut = page_rect.y0 + 0.075 * page_rect.height
            bot_cut = page_rect.y1 - 0.075 * page_rect.height

            # Vectorized NumPy bbox arrays for O(1) C-speed overlap pre-filtering (avoids O(B*S) Python loops)
            s_seq_arr = np.array([s[0] for s in spans], dtype=np.int64)
            s_x0 = np.array([s[1].x0 for s in spans], dtype=np.float32)
            s_y0 = np.array([s[1].y0 for s in spans], dtype=np.float32)
            s_x1 = np.array([s[1].x1 for s in spans], dtype=np.float32)
            s_y1 = np.array([s[1].y1 for s in spans], dtype=np.float32)
            s_area_arr = np.maximum((s_x1 - s_x0) * (s_y1 - s_y0), 1e-6)
            s_in_body = (s_y1 >= top_cut) & (s_y0 <= bot_cut)

            page_hits = 0
            for b_seq, b_rect, fill_kind, b_layer, b_area in boxes:
                if page_hits >= 2 or len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
                    break
                # Reject large square plot/panel canvases (e.g. inset plots or flow-cytometry panels)
                if b_area > 12_000.0 or (b_rect.width > 95.0 and b_rect.height > 75.0):
                    continue
                # Fast vectorized intersection with b_rect
                ix0 = np.maximum(s_x0, b_rect.x0)
                iy0 = np.maximum(s_y0, b_rect.y0)
                ix1 = np.minimum(s_x1, b_rect.x1)
                iy1 = np.minimum(s_y1, b_rect.y1)
                inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)

                # Require strict containment inside b_rect (<= 0.5pt slack) to avoid plot-edge grazing
                strict_inside = (
                    (s_x0 >= b_rect.x0 - 0.5)
                    & (s_y0 >= b_rect.y0 - 0.5)
                    & (s_x1 <= b_rect.x1 + 0.5)
                    & (s_y1 <= b_rect.y1 + 0.5)
                )
                occ_idxs = np.flatnonzero(
                    (s_seq_arr < b_seq) & s_in_body & strict_inside & (inter >= 0.90 * s_area_arr)
                )
                if len(occ_idxs) == 0:
                    continue

                occluded: list[tuple[int, pymupdf.Rect, str]] = []
                for idx in occ_idxs:
                    s_seq, s_rect, s_txt, s_layer, _sz = spans[int(idx)]
                    if s_layer != b_layer:
                        continue
                    if _PDF_BOILERPLATE_RX.search(s_txt):
                        continue
                    if not _MEANINGFUL_TEXT_RX.search(s_txt):
                        continue
                    occluded.append((s_seq, s_rect, s_txt))

                if not occluded:
                    continue

                rep_idxs = np.flatnonzero((s_seq_arr > b_seq) & (inter > 0.0))
                replacements: list[tuple[int, pymupdf.Rect, str]] = []
                for idx in rep_idxs:
                    s_seq, s_rect, s_txt, s_layer, _sz = spans[int(idx)]
                    if s_layer == b_layer:
                        replacements.append((s_seq, s_rect, s_txt))

                # Evaluate each occluded span
                overwrite_pairs = []
                silent_occlusions = []
                for o_seq, o_rect, o_txt in occluded:
                    o_norm = _norm_text(o_txt)
                    o_vert = o_rect.height > 2.2 * max(o_rect.width, 1.0)
                    # Check if exact same text is redrawn on top (label halo / Illustrator redraw)
                    same_redrawn = False
                    diff_repls = []
                    for r_seq, r_rect, r_txt in replacements:
                        # Skip orientation mismatches (e.g. horizontal plot text vs vertical y-axis label)
                        r_vert = r_rect.height > 2.2 * max(r_rect.width, 1.0)
                        if o_vert != r_vert:
                            continue
                        ov = _rect_intersection_area(o_rect, r_rect)
                        min_area = max(min(float(o_rect.width * o_rect.height), float(r_rect.width * r_rect.height)), 1e-6)
                        # Require real direct spatial overlap between occluded span and replacement span
                        if ov / min_area >= 0.25:
                            r_norm = _norm_text(r_txt)
                            if r_norm == o_norm or o_norm in r_norm or r_norm in o_norm:
                                same_redrawn = True
                                break
                            # Guard against single-char typographic/Greek symbol swaps (e.g. FcgRIIA -> FcγRIIA)
                            o_nums = _extract_substantive_numbers(o_txt)
                            r_nums = _extract_substantive_numbers(r_txt)
                            if o_nums == r_nums and difflib.SequenceMatcher(None, o_norm, r_norm).ratio() >= 0.80:
                                same_redrawn = True
                                break
                            if not _PDF_BOILERPLATE_RX.search(r_txt):
                                diff_repls.append(r_txt)
                    if same_redrawn:
                        continue
                    if diff_repls:
                        overwrite_pairs.append({
                            "occluded_text": o_txt[:120],
                            "replacement_text": " | ".join(diff_repls)[:120],
                            "bbox": [round(x, 1) for x in (o_rect.x0, o_rect.y0, o_rect.x1, o_rect.y1)],
                        })
                    else:
                        # No direct overlapping replacement — require tight patch & scientific token
                        if (
                            fill_kind in ("white", "black")
                            and b_area <= 0.05 * page_area
                            and b_rect.width <= 240.0
                            and b_rect.height <= 60.0
                            and len(replacements) == 0
                            and _SCIENTIFIC_NUM_TOKEN_RX.search(o_txt)
                        ):
                            silent_occlusions.append({
                                "occluded_text": o_txt[:120],
                                "bbox": [round(x, 1) for x in (o_rect.x0, o_rect.y0, o_rect.x1, o_rect.y1)],
                            })

                if overwrite_pairs:
                    # Prefer scientific / numeric overwrites or clean localized patch overwrites
                    has_sci_diff = any(
                        _SCIENTIFIC_NUM_TOKEN_RX.search(p["occluded_text"])
                        or _SCIENTIFIC_NUM_TOKEN_RX.search(p["replacement_text"])
                        for p in overwrite_pairs
                    )
                    if has_sci_diff or (fill_kind == "white" and b_area <= 0.05 * page_area):
                        hits.append(
                            _make_hit(
                                "pdf_whitebox_occluded_text",
                                path,
                                score=0.96 if has_sci_diff else 0.90,
                                evidence={
                                    "kind": "whitebox_overwrite",
                                    "page": page_idx + 1,
                                    "fill_kind": fill_kind,
                                    "box_bbox": [round(x, 1) for x in (b_rect.x0, b_rect.y0, b_rect.x1, b_rect.y1)],
                                    "box_seqno": b_seq,
                                    "overwrites": overwrite_pairs[:6],
                                },
                            )
                        )
                        page_hits += 1
                elif silent_occlusions:
                    hits.append(
                        _make_hit(
                            "pdf_whitebox_occluded_text",
                            path,
                            score=0.90,
                            evidence={
                                "kind": "whitebox_occlusion",
                                "page": page_idx + 1,
                                "fill_kind": fill_kind,
                                "box_bbox": [round(x, 1) for x in (b_rect.x0, b_rect.y0, b_rect.x1, b_rect.y1)],
                                "box_seqno": b_seq,
                                "occluded_spans": silent_occlusions[:6],
                            },
                        )
                    )
                    page_hits += 1
        except PDF_ERRORS:
            continue

    return hits


# ---------------------------------------------------------------------------
# Rule 6: pdf_incremental_save_revision
# ---------------------------------------------------------------------------


def _extract_body_lines(doc: pymupdf.Document, max_pages: int = MAX_PDF_PAGES) -> list[list[str]]:
    """Extract normalized body-text lines (excluding top/bottom 8% margins) per page."""
    pages_lines: list[list[str]] = []
    for i in range(min(len(doc), max_pages)):
        page = doc[i]
        if _page_content_too_large(page):
            pages_lines.append([])
            continue
        rect = page.rect
        clip = pymupdf.Rect(rect.x0, rect.y0 + 0.08 * rect.height, rect.x1, rect.y1 - 0.08 * rect.height)
        raw = page.get_text("text", clip=clip) or ""
        lines = []
        for ln in raw.splitlines():
            s = re.sub(r"\s+", " ", ln).strip()
            if len(s) >= 4:
                lines.append(s)
        pages_lines.append(lines)
    return pages_lines


def _extract_substantive_numbers(line: str) -> list[str]:
    """Return non-year, non-date, non-citation, non-ID numeric tokens from a line."""
    cleaned = _YEAR_OR_DATE_RX.sub(" ", line)
    cleaned = _MANUSCRIPT_ID_RX.sub(" ", cleaned)
    cleaned = _CITATION_BRACKET_RX.sub(" ", cleaned)
    cleaned = _REF_META_NUM_RX.sub(" ", cleaned)
    nums = _NUM_EXTRACT_RX.findall(cleaned)
    out = []
    for n in nums:
        norm = n.replace("−", "-").replace(",", "")
        out.append(norm)
    return out


def _word_tokens(line: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z]{2,}", line.lower()))


def _check_pdf_incremental_save_revision(path: Path, raw_bytes: bytes, doc_final: pymupdf.Document) -> list[dict]:
    hits: list[dict] = []
    eof_matches = [m.end() for m in re.finditer(rb"%%EOF(?:\r\n|\r|\n)?", raw_bytes)]
    if len(eof_matches) < 2:
        return hits

    # Linearized PDFs always have an initial %%EOF right after page 1's linearization table
    is_linearized = b"/Linearized" in raw_bytes[:1024]
    candidate_offsets = eof_matches[1:-1] if is_linearized else eof_matches[:-1]
    candidate_offsets = [off for off in candidate_offsets if 256 <= off <= len(raw_bytes) - 64]
    if not candidate_offsets:
        return hits

    # Check earliest and penultimate intermediate revisions (bounded cost)
    to_check = [candidate_offsets[0]]
    if len(candidate_offsets) > 1 and candidate_offsets[-1] != candidate_offsets[0]:
        to_check.append(candidate_offsets[-1])

    final_pages = _extract_body_lines(doc_final)
    if not final_pages:
        return hits

    for rev_idx, off in enumerate(to_check):
        try:
            doc_prev = pymupdf.open(stream=raw_bytes[:off], filetype="pdf")
            try:
                doc_prev.xref_set_key(doc_prev.pdf_catalog(), "StructTreeRoot", "null")
            except PDF_ERRORS:
                pass
        except PDF_ERRORS:
            continue
        try:
            if len(doc_prev) == 0:
                continue
            prev_pages = _extract_body_lines(doc_prev)
        except PDF_ERRORS:
            doc_prev.close()
            continue
        doc_prev.close()

        # Align pages (handle 0, +1, or -1 cover-page shift)
        shift = 0
        if len(final_pages) == len(prev_pages) + 1 and len(prev_pages) >= 1:
            # Test if final page 1 matches prev page 0 better than final page 0
            s0 = difflib.SequenceMatcher(None, prev_pages[0][:30], final_pages[0][:30]).ratio()
            s1 = difflib.SequenceMatcher(None, prev_pages[0][:30], final_pages[1][:30]).ratio()
            if s1 > s0 + 0.15:
                shift = 1

        substantive_diffs = []
        n_compare = min(len(prev_pages), len(final_pages) - shift)
        for p_i in range(n_compare):
            l_prev = prev_pages[p_i]
            l_curr = final_pages[p_i + shift]
            if l_prev == l_curr:
                continue
            sm = difflib.SequenceMatcher(None, l_prev, l_curr)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "replace":
                    continue
                block_prev = l_prev[i1:i2]
                block_curr = l_curr[j1:j2]
                if len(block_prev) > 8 or len(block_curr) > 8:
                    continue
                for idx_off, (a, b) in enumerate(zip(block_prev, block_curr)):
                    if _PDF_BOILERPLATE_RX.search(a) or _PDF_BOILERPLATE_RX.search(b):
                        continue
                    # Skip lines where digit sequences are identical (e.g. F4 80 VIP -> F480+VIP+ or hyphen encoding glitch)
                    if "".join(re.findall(r"\d+", a)) == "".join(re.findall(r"\d+", b)):
                        continue
                    wa, wb = _word_tokens(a), _word_tokens(b)
                    union = wa | wb
                    if not union:
                        continue
                    jaccard = len(wa & wb) / len(union)
                    na = _extract_substantive_numbers(a)
                    nb = _extract_substantive_numbers(b)
                    # Require high surrounding word overlap AND an actual numeric replacement (both non-empty!)
                    if jaccard >= 0.45 and na and nb and na != nb:
                        # Adjacent-line reflow guard: verify changed numbers did not simply wrap onto nearby lines
                        prev_win_nums = set(
                            n for ln in l_prev[max(0, i1 - 2) : min(len(l_prev), i2 + 2)]
                            for n in _extract_substantive_numbers(ln)
                        )
                        curr_win_nums = set(
                            n for ln in l_curr[max(0, j1 - 2) : min(len(l_curr), j2 + 2)]
                            for n in _extract_substantive_numbers(ln)
                        )
                        if set(na).issubset(curr_win_nums) and set(nb).issubset(prev_win_nums):
                            continue
                        # Verify at least one genuinely different numerical value (not just formatting like 0.05 vs .05)
                        fa = [_try_float(x.rstrip("%")) for x in na]
                        fb = [_try_float(x.rstrip("%")) for x in nb]
                        fa = [x for x in fa if x is not None]
                        fb = [x for x in fb if x is not None]
                        if not fa or not fb or fa == fb:
                            continue
                        # Ensure at least one value differs meaningfully (not 1-digit section/page ref)
                        has_sci = bool(_SCIENTIFIC_NUM_TOKEN_RX.search(a) or _SCIENTIFIC_NUM_TOKEN_RX.search(b))
                        if not has_sci and len(fa) == 1 and len(fb) == 1 and fa[0].is_integer() and fb[0].is_integer():
                            if abs(fa[0] - fb[0]) <= 2 and len(wa & wb) < 4:
                                continue
                        substantive_diffs.append({
                            "page": p_i + 1,
                            "before": a[:180],
                            "after": b[:180],
                            "numbers_before": na[:8],
                            "numbers_after": nb[:8],
                            "context_jaccard": round(jaccard, 3),
                        })

        if substantive_diffs:
            hits.append(
                _make_hit(
                    "pdf_incremental_save_revision",
                    path,
                    score=0.95,
                    evidence={
                        "total_eof_markers": len(eof_matches),
                        "is_linearized": is_linearized,
                        "earlier_revision_bytes": off,
                        "final_bytes": len(raw_bytes),
                        "n_substantive_diffs": len(substantive_diffs),
                        "diffs": substantive_diffs[:10],
                    },
                )
            )
            break

    return hits


# ---------------------------------------------------------------------------
# Rule 7: pdf_clipped_xobject_overhang
# ---------------------------------------------------------------------------


def _polygon_mask_from_clip(
    clipped_rect: pymupdf.Rect,
    transform: tuple[float, ...],
    img_w: int,
    img_h: int,
) -> np.ndarray | None:
    """Project a page-space clipped bbox into a boolean (H, W) mask in raw image pixels."""
    mat = pymupdf.Matrix(*transform)
    if abs(mat.a * mat.d - mat.b * mat.c) < 1e-9:
        return None
    inv = ~mat
    corners_page = [
        pymupdf.Point(clipped_rect.x0, clipped_rect.y0),
        pymupdf.Point(clipped_rect.x1, clipped_rect.y0),
        pymupdf.Point(clipped_rect.x1, clipped_rect.y1),
        pymupdf.Point(clipped_rect.x0, clipped_rect.y1),
    ]
    pts = []
    for pt in corners_page:
        uv = pt * inv
        px = int(round(max(0.0, min(1.0, uv.x)) * img_w))
        py = int(round(max(0.0, min(1.0, uv.y)) * img_h))
        pts.append([px, py])

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    poly = np.array([pts], dtype=np.int32)
    cv2.fillConvexPoly(mask, poly, 1)
    return mask.astype(bool)


def _analyze_overhang_content(gray: np.ndarray, vis_mask: np.ndarray) -> dict | None:
    """Measure genuine structured visual content in the hidden (unclipped) region."""
    h, w = gray.shape
    hid_mask = ~vis_mask
    vis_ratio = float(vis_mask.mean())
    hid_ratio = float(hid_mask.mean())
    if vis_ratio < 0.05 or hid_ratio < 0.45:
        return None

    # Erode hidden mask by 3px so the clip seam edge does not inflate gradients
    kernel = np.ones((7, 7), np.uint8)
    hid_inner = cv2.erode(hid_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    if hid_inner.sum() < 1500:
        return None

    # Smooth lightly to suppress JPEG 8x8 ringing
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    hid_vals = gray[hid_inner]
    hid_std = float(np.std(hid_vals))
    if hid_std < 18.0:
        return None

    # Estimate dominant background intensity from image border pixels
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_val = float(np.median(border))
    non_bg_frac = float((np.abs(hid_vals.astype(np.float32) - bg_val) >= 18.0).mean())
    if non_bg_frac < 0.12:
        return None

    hid_edge_density = float((grad[hid_inner] >= 30.0).mean())
    if hid_edge_density < 0.035:
        return None

    # Compare hidden edge density against visible edge density
    vis_inner = cv2.erode(vis_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    vis_edge_density = float((grad[vis_inner] >= 30.0).mean()) if vis_inner.sum() >= 500 else 0.0
    if vis_edge_density > 0.01 and hid_edge_density < 0.20 * vis_edge_density and hid_edge_density < 0.05:
        return None

    # Count distinct structured connected components (edges) in the hidden region
    edges = cv2.Canny(blur, 40, 120)
    edges[~hid_inner] = 0
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(edges, connectivity=8)
    n_components = sum(1 for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 12)
    if n_components < 6:
        return None

    return {
        "visible_ratio": round(vis_ratio, 4),
        "hidden_ratio": round(hid_ratio, 4),
        "hidden_std": round(hid_std, 2),
        "hidden_non_bg_frac": round(non_bg_frac, 4),
        "hidden_edge_density": round(hid_edge_density, 4),
        "visible_edge_density": round(vis_edge_density, 4),
        "hidden_edge_components": int(n_components),
    }


_BLOCK_IMG_DIM_RX = re.compile(r"width:\s*(\d+),\s*height:\s*(\d+)")


def _check_pdf_clipped_xobject_overhang(path: Path, doc: pymupdf.Document) -> list[dict]:
    hits: list[dict] = []
    # Skip peer-review / checklist / reporting-summary PDFs (frequently contain benign Word-cropped reviewer figures)
    if _PEER_REVIEW_FILE_RX.search(path.name):
        return hits
    n_pages = min(len(doc), MAX_PDF_PAGES)

    # Pass 1: collect all image placements across the document grouped by (xref, digest)
    # so we know: (a) whether an image is a repeated header/logo across >=3 pages,
    # and (b) the UNION of all visible clips when one sprite/composite is placed multiple times!
    flags_clipped = pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_MEDIABOX_CLIP | pymupdf.TEXT_CLIP

    xref_pages: dict[int, set[int]] = defaultdict(set)
    digest_pages: dict[bytes, set[int]] = defaultdict(set)
    # Store placements per xref: list of (page_idx, page_rect, info, clipped_rect)
    xref_placements: dict[int, list[tuple[int, pymupdf.Rect, dict, pymupdf.Rect]]] = defaultdict(list)

    for page_idx in range(n_pages):
        try:
            page = doc[page_idx]
            if _page_content_too_large(page):
                continue
            page_rect = page.rect
            infos = page.get_image_info(xrefs=True)
            if not infos:
                continue

            # Track pages for repeated logo/watermark filtering
            cand_infos = []
            for info in infos:
                xref = int(info.get("xref", 0) or 0)
                if xref <= 0:
                    continue
                xref_pages[xref].add(page_idx)
                dig = info.get("digest") or b""
                if dig:
                    digest_pages[dig].add(page_idx)
                w, h = int(info.get("width", 0)), int(info.get("height", 0))
                if w >= 150 and h >= 150:
                    cand_infos.append(info)

            if not cand_infos:
                continue

            # Fast clipped image bboxes via get_text("blocks", TEXT_CLIP) — ~90x faster than rawdict
            # because MuPDF computes exact clip boxes without decoding raw image bytes!
            img_blocks: list[tuple[pymupdf.Rect, int, int]] = []
            for blk in page.get_text("blocks", flags=flags_clipped):
                if len(blk) >= 7 and blk[6] == 1:
                    m = _BLOCK_IMG_DIM_RX.search(str(blk[4]))
                    if not m:
                        continue
                    crect = pymupdf.Rect(blk[0], blk[1], blk[2], blk[3]) & page_rect
                    if not crect.is_empty:
                        img_blocks.append((crect, int(m.group(1)), int(m.group(2))))

            if not img_blocks:
                continue

            # Match each candidate info to its clipped block by (width, height) + containment in unclipped bbox
            used_blocks: set[int] = set()
            for info in cand_infos:
                w_info, h_info = int(info["width"]), int(info["height"])
                urect = pymupdf.Rect(info["bbox"])
                u_exp = pymupdf.Rect(urect.x0 - 2.0, urect.y0 - 2.0, urect.x1 + 2.0, urect.y1 + 2.0)
                best_i: int | None = None
                best_inter = -1.0
                for b_i, (crect, bw, bh) in enumerate(img_blocks):
                    if b_i in used_blocks or bw != w_info or bh != h_info:
                        continue
                    # Clipped bbox must lie inside (expanded) unclipped bbox
                    if (
                        crect.x0 >= u_exp.x0
                        and crect.y0 >= u_exp.y0
                        and crect.x1 <= u_exp.x1
                        and crect.y1 <= u_exp.y1
                    ):
                        inter = _rect_intersection_area(crect, urect)
                        if inter > best_inter:
                            best_inter = inter
                            best_i = b_i
                if best_i is None:
                    continue
                used_blocks.add(best_i)
                xref_placements[int(info["xref"])].append(
                    (page_idx, page_rect, info, img_blocks[best_i][0])
                )
        except PDF_ERRORS:
            continue

    # Pass 2: evaluate each candidate xref using the union of all its visible clips
    for xref, placements in xref_placements.items():
        if len(hits) >= MAX_HITS_PER_RULE_PER_FILE:
            break
        if len(xref_pages[xref]) >= 3:
            # Repeated publisher logo/header/watermark across pages
            continue
        first_page_idx, first_page_rect, first_info, first_clipped = placements[0]
        dig = first_info.get("digest") or b""
        if dig and len(digest_pages[dig]) >= 3:
            continue

        img_w = int(first_info["width"])
        img_h = int(first_info["height"])
        if max(img_w, img_h) > 8000 or img_w * img_h > 25_000_000:
            continue
        if max(img_w / max(img_h, 1), img_h / max(img_w, 1)) > 8.0:
            continue

        # Quick geometric pre-filter before extracting pixels:
        # Check if sum of visible areas across all placements is < 58% of unclipped area
        page_area = float(first_page_rect.width * first_page_rect.height)
        any_valid_panel = False
        union_est_vis = 0.0
        for _pidx, prect, info, crect in placements:
            urect = pymupdf.Rect(info["bbox"])
            u_area = float(urect.width * urect.height)
            c_area = float(crect.width * crect.height)
            if u_area <= 0 or c_area <= 0:
                continue
            union_est_vis += c_area / u_area
            # Panel geometry checks: not tiny icon, not full-page scan, not header/footer logo
            if (
                crect.width >= 36.0
                and crect.height >= 36.0
                and c_area < 0.85 * page_area
                and crect.y1 >= prect.y0 + 0.11 * prect.height
                and crect.y0 <= prect.y1 - 0.10 * prect.height
                and max(crect.width / crect.height, crect.height / crect.width) <= 8.0
            ):
                any_valid_panel = True

        if not any_valid_panel or union_est_vis >= 0.56:
            continue

        # Build exact union visible pixel mask across ALL placements of this xref
        union_mask = np.zeros((img_h, img_w), dtype=bool)
        for _pidx, _prect, info, crect in placements:
            pmask = _polygon_mask_from_clip(crect, info["transform"], img_w, img_h)
            if pmask is not None:
                union_mask |= pmask

        hid_ratio_pre = 1.0 - float(union_mask.mean())
        vis_ratio_pre = float(union_mask.mean())
        if hid_ratio_pre < 0.45 or vis_ratio_pre < 0.05:
            continue

        # Extract raw image pixels and analyze hidden overhang content
        try:
            extracted = doc.extract_image(xref)
            if not extracted or not extracted.get("image"):
                continue
            with Image.open(io.BytesIO(extracted["image"])) as pil_img:
                gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
        except Exception:
            continue

        if gray.shape != (img_h, img_w):
            # Resize mask if PDF metadata dimensions differed slightly from decoded stream
            union_mask = cv2.resize(
                union_mask.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST
            ).astype(bool)

        stats = _analyze_overhang_content(gray, union_mask)
        if stats is None:
            continue

        # Skip pages that are clearly Peer Review / Response to Reviewers figures
        try:
            page_txt = doc[first_page_idx].get_text("text")[:1500]
            if _PEER_REVIEW_PAGE_RX.search(page_txt):
                continue
        except PDF_ERRORS:
            pass

        hits.append(
            _make_hit(
                "pdf_clipped_xobject_overhang",
                path,
                score=0.92 if stats["hidden_ratio"] >= 0.60 else 0.88,
                evidence={
                    "page": first_page_idx + 1,
                    "xref": xref,
                    "placements_count": len(placements),
                    "intrinsic_px": [int(gray.shape[1]), int(gray.shape[0])],
                    "unclipped_bbox": [round(x, 1) for x in first_info["bbox"]],
                    "visible_clipped_bbox": [round(x, 1) for x in (first_clipped.x0, first_clipped.y0, first_clipped.x1, first_clipped.y1)],
                    **stats,
                },
            )
        )

    return hits


def scan_pdf(path: Path) -> list[dict]:
    """Run all v14 PDF hidden-history / X-ray rules on one `.pdf` file."""
    try:
        size = path.stat().st_size
        if size == 0 or size > MAX_PDF_BYTES:
            return []
        raw_bytes = path.read_bytes()
    except OSError:
        return []

    if not raw_bytes.lstrip().startswith(b"%PDF"):
        return []

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except PDF_ERRORS:
        return []

    hits: list[dict] = []
    try:
        if doc.is_encrypted:
            return []
        # Disable StructTreeRoot in memory to avoid MuPDF 1.28's O(N^3) BDC/MCID stall on tagged PDFs
        try:
            doc.xref_set_key(doc.pdf_catalog(), "StructTreeRoot", "null")
        except PDF_ERRORS:
            pass
        hits.extend(_check_pdf_whitebox_occluded_text(path, doc))
        hits.extend(_check_pdf_incremental_save_revision(path, raw_bytes, doc))
        hits.extend(_check_pdf_clipped_xobject_overhang(path, doc))
    finally:
        doc.close()
        pymupdf.TOOLS.store_shrink(100)

    return hits[:MAX_HITS_PER_FILE]


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def scan_paper(files: Iterable[Path | str], *, xml: Path | str | None = None) -> list[dict]:
    """Scan all `.xlsx` and `.pdf` files belonging to one paper."""
    del xml  # Reserved for future XML cross-checks; keeps signature consistent across batch modules
    hits: list[dict] = []
    for raw_file in files:
        path = Path(raw_file)
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        try:
            if ext == ".xlsx":
                hits.extend(scan_xlsx(path))
            elif ext == ".pdf":
                hits.extend(scan_pdf(path))
        except Exception as exc:
            LOG.debug("container_v14 failed on %s: %s", path.name, exc)
            continue
    return hits
