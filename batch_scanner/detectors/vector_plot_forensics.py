"""Pre-2020 flagship PDF vector plot digitizer and statistical forensics (v11).

Extracts Cartesian plot frames, linear y-axis calibrations, grouped scatter/dot
markers, summary bars + T-shaped error bars, panel labels, and significance
brackets directly from PDF vector drawings (PyMuPDF / fitz) with NO Excel
Source Data required.

High-precision rules (calibrated for near-zero false positives):
  - vector_dot_vs_bar_or_errorbar_mismatch
  - vector_dot_exact_symmetric_or_midpoint
  - vector_dot_phantom_pvalue

All coordinates are unrotated PDF points (origin top-left, y increasing
downward); page numbers are 1-based.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from statistics import mean, median, pstdev, quantiles, stdev

import numpy as np
import pymupdf
from scipy.stats import binom, mannwhitneyu, t as student_t, ttest_ind, ttest_rel

from ._pdf_safe import disable_struct_tree, page_stream_safe, shrink_store

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

LOG = logging.getLogger(__name__)

MODULE = "vector_plot_v11"
V11_RULES = {
    "vector_dot_vs_bar_or_errorbar_mismatch",
    "vector_dot_exact_symmetric_or_midpoint",
    "vector_dot_phantom_pvalue",
}

MAX_PAGE_PATHS = 80_000
MAX_PAGE_ITEMS = 250_000
MAX_FRAMES_PER_PAGE = 64
MAX_HITS_PER_PDF = 24

PDF_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    IndexError,
    TypeError,
    EOFError,
    MemoryError,
    ArithmeticError,
)

# Text patterns that disqualify a panel from linear-axis dot/bar checks
_LOG_AXIS_RX = re.compile(
    r"\b(?:log(?:10|2|e)?|ln|logarithmic|geometric\s+mean|geo\.?\s*mean)\b"
    r"|10\s*\^\s*[-−+]?\d|10[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+",
    re.IGNORECASE,
)
_EXCLUDED_CONTEXT_RX = re.compile(
    r"\b(?:inset|zoom|overview|schematic|watermark|enlarged|boxplot|box\s+plot|violin)\b",
    re.IGNORECASE,
)
_NUM_TOKEN_RX = re.compile(r"^([−–\-+]?)\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)(%?)$")
_SCI_TOKEN_RX = re.compile(r"^([−–\-+]?\d+(?:\.\d+)?)[eE]([−–\-+]?\d+)$")
_SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_POW10_RX = re.compile(r"^10(?:\^\s*([−–\-+]?\d+)|([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+))$")
_PANEL_LABEL_RX = re.compile(r"^(?:\(?([a-zA-Z])\)?\.?|Fig\.?\s*\d+([a-zA-Z]))$")
_NS_RX = re.compile(r"^(?:n\.?\s*s\.?|not\s+sig(?:nificant)?)$", re.IGNORECASE)
_STARS_RX = re.compile(r"^(\*{2,4})$")
_PVAL_NUM_RX = re.compile(
    r"\bp\s*([=<≤])\s*"
    r"(?:(?:10\s*\^?\s*([−–\-+]?\d+))|"
    r"((?:\d+(?:\.\d+)?|\.\d+)(?:\s*(?:[x×]\s*10\s*\^?\s*[−–\-+]?\d+|e[−–\-+]?\d+))?))",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class YCalibration:
    slope: float  # data_val = intercept + slope * y_pt  (slope < 0 for standard upward axis)
    intercept: float
    r2: float
    ticks: list[tuple[float, float]]  # (y_pt, data_val) sorted bottom-to-top
    is_log: bool = False
    y_zero: float | None = None

    def to_data(self, y_pt: float) -> float:
        return self.intercept + self.slope * y_pt

    def span_to_data(self, dy_pt: float) -> float:
        return abs(self.slope) * dy_pt


@dataclass
class DotMarker:
    x: float
    y: float
    diameter: float
    shape: str  # "circle" | "square" | "poly"
    draw_type: str  # "f" | "s" | "fs"
    fill: tuple | None = None
    stroke: tuple | None = None


@dataclass
class BarGroup:
    index: int
    x0: float
    y0: float
    x1: float
    y1: float
    bar_top_y: float
    bar_base_y: float
    cx: float
    width: float
    error_bar_pt: float | None = None
    error_bar_kind: str | None = None  # "one_sided_up" | "one_sided_down" | "two_sided"
    error_bar_capped: bool = False
    dots: list[DotMarker] = field(default_factory=list)


@dataclass
class DotGroup:
    index: int
    cx: float
    x0: float
    x1: float
    dots: list[DotMarker]
    bar: BarGroup | None = None


@dataclass
class PValueBracket:
    group_i: int
    group_j: int
    x0: float
    x1: float
    y: float
    raw_label: str
    p_printed: float
    is_upper_bound: bool
    has_ticks: bool = False


@dataclass
class ExtractedPanel:
    page: int
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    x_axis_y: float
    panel_label: str
    y_axis_text: str
    context_text: str
    y_cal: YCalibration
    groups: list[DotGroup]
    bars: list[BarGroup]
    brackets: list[PValueBracket]
    all_dots_count: int
    has_clipped_dots: bool = False
    has_clipped_bars: bool = False


# ---------------------------------------------------------------------------
# Low-level geometry & vector primitive extraction
# ---------------------------------------------------------------------------


def _color_key(val) -> tuple | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return (round(float(val), 3),)
    return tuple(round(float(c), 3) for c in val)


def _subpaths(items) -> list[list]:
    """Split a compound drawing item list into contiguous subpaths."""
    out: list[list] = []
    cur: list = []
    last_pt = None
    for it in items:
        op = it[0]
        if op in ("re", "qu"):
            if cur:
                out.append(cur)
                cur = []
                last_pt = None
            out.append([it])
            continue
        if op == "l":
            p_start, p_end = it[1], it[2]
        elif op == "c":
            p_start, p_end = it[1], it[4]
        else:
            continue
        if last_pt is not None and (
            abs(p_start[0] - last_pt[0]) > 0.35 or abs(p_start[1] - last_pt[1]) > 0.35
        ):
            if cur:
                out.append(cur)
            cur = []
        cur.append(it)
        last_pt = p_end
    if cur:
        out.append(cur)
    return out


def _subpath_bbox(seg) -> tuple[float, float, float, float] | None:
    op0 = seg[0][0]
    if op0 == "re":
        r = seg[0][1]
        return float(r[0]), float(r[1]), float(r[2]), float(r[3])
    if op0 == "qu":
        pts = seg[0][1]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
    xs: list[float] = []
    ys: list[float] = []
    for it in seg:
        if it[0] == "l":
            xs.extend((it[1][0], it[2][0]))
            ys.extend((it[1][1], it[2][1]))
        elif it[0] == "c":
            # Include start, end, and control points conservatively
            xs.extend((it[1][0], it[2][0], it[3][0], it[4][0]))
            ys.extend((it[1][1], it[2][1], it[3][1], it[4][1]))
    if not xs:
        return None
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def _subpath_is_closed(seg, tol: float = 0.6) -> bool:
    op0 = seg[0][0]
    if op0 in ("re", "qu"):
        return True
    p0 = seg[0][1]
    p_end = seg[-1][-1]
    return abs(p0[0] - p_end[0]) <= tol and abs(p0[1] - p_end[1]) <= tol


def _polygon_area_ratio(seg: list, w: float, h: float) -> float:
    """Estimate filled polygon area / bbox area for 'l' polygons (rejects thin diagonal hatches)."""
    if w <= 0 or h <= 0 or not all(it[0] == "l" for it in seg):
        return 1.0
    pts = [it[1] for it in seg]
    if len(pts) < 3:
        return 0.0
    area2 = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area2 += x1 * y2 - x2 * y1
    return abs(0.5 * area2) / (w * h)


def _classify_marker(
    bbox: tuple[float, float, float, float],
    seg: list,
    dtype: str,
    fill_k: tuple | None,
    stroke_k: tuple | None,
) -> DotMarker | None:
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    if w < 0.8 or h < 0.8 or max(w, h) > 13.0:
        return None
    ratio = w / h
    if not (0.68 <= ratio <= 1.48):
        return None
    op0 = seg[0][0]
    n = len(seg)
    is_filled = dtype in ("f", "fs")
    if op0 in ("re", "qu") and n == 1:
        shape = "square"
    elif 2 <= n <= 16 and all(i[0] == "c" for i in seg) and (is_filled or _subpath_is_closed(seg)):
        shape = "circle"
    elif 3 <= n <= 36 and all(i[0] in ("l", "c") for i in seg) and (
        is_filled or _subpath_is_closed(seg)
    ):
        if all(i[0] == "l" for i in seg) and _polygon_area_ratio(seg, w, h) < 0.35:
            # Thin diagonal hatch stripe / slash inside a bar fill
            return None
        shape = "circle" if any(i[0] == "c" for i in seg) else "poly"
    else:
        return None
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return DotMarker(
        x=cx,
        y=cy,
        diameter=0.5 * (w + h),
        shape=shape,
        draw_type=dtype,
        fill=fill_k,
        stroke=stroke_k,
    )


def _coalesce_h(segs: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Merge collinear overlapping/touching horizontal segments."""
    if not segs:
        return []
    segs_sorted = sorted(segs, key=lambda s: (round(s[1] * 2), s[0], s[2]))
    buckets: list[list[tuple[float, float, float]]] = []
    for s in segs_sorted:
        if buckets and abs(s[1] - buckets[-1][0][1]) <= 0.35:
            buckets[-1].append(s)
        else:
            buckets.append([s])
    merged: list[tuple[float, float, float]] = []
    for b in buckets:
        b.sort(key=lambda s: (s[0], s[2]))
        cur_x0, cur_y, cur_x1 = b[0]
        for x0, y, x1 in b[1:]:
            if x0 <= cur_x1 + 0.8:
                cur_x1 = max(cur_x1, x1)
                cur_y = 0.5 * (cur_y + y)
            else:
                merged.append((cur_x0, cur_y, cur_x1))
                cur_x0, cur_y, cur_x1 = x0, y, x1
        merged.append((cur_x0, cur_y, cur_x1))
    return merged


def _coalesce_v(segs: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Merge collinear overlapping/touching vertical segments."""
    if not segs:
        return []
    segs_sorted = sorted(segs, key=lambda s: (round(s[0] * 2), s[1], s[2]))
    buckets: list[list[tuple[float, float, float]]] = []
    for s in segs_sorted:
        if buckets and abs(s[0] - buckets[-1][0][0]) <= 0.35:
            buckets[-1].append(s)
        else:
            buckets.append([s])
    merged: list[tuple[float, float, float]] = []
    for b in buckets:
        b.sort(key=lambda s: (s[1], s[2]))
        cur_x, cur_y0, cur_y1 = b[0]
        for x, y0, y1 in b[1:]:
            if y0 <= cur_y1 + 0.8:
                cur_y1 = max(cur_y1, y1)
                cur_x = 0.5 * (cur_x + x)
            else:
                merged.append((cur_x, cur_y0, cur_y1))
                cur_x, cur_y0, cur_y1 = x, y0, y1
        merged.append((cur_x, cur_y0, cur_y1))
    return merged


def _dedup_markers(raw: list[DotMarker]) -> list[DotMarker]:
    """Collapse concentric fill+stroke overlays in O(N) via spatial hashing while preserving stacked ties."""
    if len(raw) <= 1:
        return list(raw)
    cell_size = 4.0

    def _cell(x: float, y: float) -> tuple[int, int]:
        return int(math.floor(x / cell_size)), int(math.floor(y / cell_size))

    # 1. Pair fill-only ("f") with stroke-only ("s") at the same center (1-to-1)
    fs_list = [m for m in raw if m.draw_type == "fs"]
    f_list = [m for m in raw if m.draw_type == "f"]
    s_list = [m for m in raw if m.draw_type == "s"]

    s_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for j, sm in enumerate(s_list):
        s_grid[_cell(sm.x, sm.y)].append(j)

    used_s = [False] * len(s_list)
    merged: list[DotMarker] = list(fs_list)

    for fm in f_list:
        cx, cy = _cell(fm.x, fm.y)
        best_j = -1
        best_dist = 1e9
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in s_grid.get((cx + dx, cy + dy), ()):
                    if used_s[j]:
                        continue
                    sm = s_list[j]
                    tol = max(0.45, 0.25 * min(fm.diameter, sm.diameter))
                    if abs(fm.x - sm.x) > tol or abs(fm.y - sm.y) > tol:
                        continue
                    d = math.hypot(fm.x - sm.x, fm.y - sm.y)
                    if d <= tol and abs(fm.diameter - sm.diameter) <= max(
                        1.4, 0.4 * max(fm.diameter, sm.diameter)
                    ):
                        if d < best_dist:
                            best_dist = d
                            best_j = j
        if best_j >= 0:
            used_s[best_j] = True
            sm = s_list[best_j]
            merged.append(
                DotMarker(
                    x=0.5 * (fm.x + sm.x),
                    y=0.5 * (fm.y + sm.y),
                    diameter=max(fm.diameter, sm.diameter),
                    shape=fm.shape,
                    draw_type="fs",
                    fill=fm.fill,
                    stroke=sm.stroke,
                )
            )
        else:
            merged.append(fm)

    for j, sm in enumerate(s_list):
        if not used_s[j]:
            merged.append(sm)

    # 2. Collapse concentric multi-layer halos (same center <= 0.35 pt, different style/color)
    out: list[DotMarker] = []
    out_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for m in merged:
        cx, cy = _cell(m.x, m.y)
        duplicate_layer = False
        for dx in (-1, 0, 1):
            if duplicate_layer:
                break
            for dy in (-1, 0, 1):
                for k in out_grid.get((cx + dx, cy + dy), ()):
                    prev = out[k]
                    if (
                        math.hypot(m.x - prev.x, m.y - prev.y) <= 0.35
                        and abs(m.diameter - prev.diameter) <= 1.5
                        and (m.draw_type, m.fill, m.stroke)
                        != (prev.draw_type, prev.fill, prev.stroke)
                    ):
                        out[k] = DotMarker(
                            x=0.5 * (m.x + prev.x),
                            y=0.5 * (m.y + prev.y),
                            diameter=max(m.diameter, prev.diameter),
                            shape=prev.shape,
                            draw_type="fs",
                            fill=prev.fill or m.fill,
                            stroke=prev.stroke or m.stroke,
                        )
                        duplicate_layer = True
                        break
                if duplicate_layer:
                    break
        if not duplicate_layer:
            out_grid[(cx, cy)].append(len(out))
            out.append(m)

    return out


def _collapse_universal_exact_twins(markers: list[DotMarker]) -> list[DotMarker]:
    """If >=80% of markers in a frame are exact-coordinate twins (PDF double-draw), collapse."""
    if len(markers) < 6:
        return markers
    by_key: dict[tuple[int, int], list[DotMarker]] = defaultdict(list)
    for m in markers:
        by_key[(round(m.x * 20), round(m.y * 20))].append(m)
    twinned = sum(len(v) for v in by_key.values() if len(v) >= 2)
    if twinned >= 0.8 * len(markers) and len(by_key) >= 3:
        return [v[0] for v in by_key.values()]
    return markers


def _extract_page_primitives(page: pymupdf.Page):
    paths = page.get_cdrawings()
    if not paths or len(paths) > MAX_PAGE_PATHS:
        return None
    if sum(len(p["items"]) for p in paths) > MAX_PAGE_ITEMS:
        return None

    h_raw: list[tuple[float, float, float]] = []
    v_raw: list[tuple[float, float, float]] = []
    rects: list[tuple[float, float, float, float, str]] = []
    markers: list[DotMarker] = []

    for p in paths:
        r = p["rect"]
        x0, y0, x1, y1 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        w, h = x1 - x0, y1 - y0
        items = p.get("items") or ()
        if not items or (w < 0.25 and h < 0.25):
            continue
        dtype = p.get("type") or ""
        fill_k = _color_key(p.get("fill"))
        stroke_k = _color_key(p.get("color"))

        # Thin filled strokes (Illustrator / Nature production converts strokes to filled strips)
        if dtype == "f" and len(items) <= 8:
            if h <= 1.8 and w >= 2.0:
                h_raw.append((x0, 0.5 * (y0 + y1), x1))
                continue
            if w <= 1.8 and h >= 2.0:
                v_raw.append((0.5 * (x0 + x1), y0, y1))
                continue

        # Decompose multi-item filled/stroked rect paths (e.g. packed axes/ticks/bars)
        if len(items) >= 2 and all(it[0] in ("re", "qu") for it in items) and len(items) <= 4000:
            for it in items:
                sb = _subpath_bbox([it])
                if sb is None:
                    continue
                sx0, sy0, sx1, sy1 = sb
                sw, sh = sx1 - sx0, sy1 - sy0
                if dtype == "f" and sh <= 1.8 and sw >= 2.0:
                    h_raw.append((sx0, 0.5 * (sy0 + sy1), sx1))
                elif dtype == "f" and sw <= 1.8 and sh >= 2.0:
                    v_raw.append((0.5 * (sx0 + sx1), sy0, sy1))
                elif max(sw, sh) <= 13.0:
                    mk = _classify_marker(sb, [it], dtype, fill_k, stroke_k)
                    if mk is not None:
                        markers.append(mk)
                if sw >= 2.0 and sh >= 1.5 and not (dtype == "f" and (sw <= 1.8 or sh <= 1.8)):
                    rects.append((sx0, sy0, sx1, sy1, dtype))
                    if sw >= 20.0 or sh >= 20.0:
                        h_raw.append((sx0, sy0, sx1))
                        h_raw.append((sx0, sy1, sx1))
                        v_raw.append((sx0, sy0, sy1))
                        v_raw.append((sx1, sy0, sy1))
            continue

        # Single-path rectangle (4-sided re/qu or 3-to-4 orthogonal line bar)
        op0 = items[0][0]
        is_rect = False
        if len(items) == 1 and op0 in ("re", "qu"):
            is_rect = True
        elif (
            3 <= len(items) <= 4
            and all(
                it[0] == "l"
                and (abs(it[1][0] - it[2][0]) <= 0.25 or abs(it[1][1] - it[2][1]) <= 0.25)
                for it in items
            )
            and w >= 2.0
            and h >= 1.5
        ):
            is_rect = True

        if is_rect and w >= 2.0 and h >= 1.5:
            rects.append((x0, y0, x1, y1, dtype))
            if w >= 20.0 or h >= 20.0:
                h_raw.append((x0, y0, x1))
                h_raw.append((x0, y1, x1))
                v_raw.append((x0, y0, y1))
                v_raw.append((x1, y0, y1))

        # Check single-glyph marker
        if max(w, h) <= 13.0:
            mk = _classify_marker((x0, y0, x1, y1), items, dtype, fill_k, stroke_k)
            if mk is not None:
                markers.append(mk)
                continue
        elif len(items) > 4 and len(items) <= 4000:
            # Compound path: inspect subpaths for packed markers or rects
            for seg in _subpaths(items):
                sb = _subpath_bbox(seg)
                if sb is None:
                    continue
                sw, sh = sb[2] - sb[0], sb[3] - sb[1]
                if seg[0][0] in ("re", "qu") and sw >= 2.0 and sh >= 1.5:
                    rects.append((sb[0], sb[1], sb[2], sb[3], dtype))
                if max(sw, sh) <= 13.0:
                    mk = _classify_marker(sb, seg, dtype, fill_k, stroke_k)
                    if mk is not None:
                        markers.append(mk)

        # Extract line segments for axes, error bars, brackets
        if len(items) <= 5000:
            for it in items:
                if it[0] == "l":
                    (ax, ay), (bx, by) = it[1], it[2]
                    if abs(ay - by) <= 0.25 and abs(bx - ax) >= 1.2:
                        h_raw.append((min(ax, bx), 0.5 * (ay + by), max(ax, bx)))
                    elif abs(ax - bx) <= 0.25 and abs(by - ay) >= 1.2:
                        v_raw.append((0.5 * (ax + bx), min(ay, by), max(ay, by)))

    h_segs = _coalesce_h(h_raw)
    v_segs = _coalesce_v(v_raw)
    deduped_markers = _dedup_markers(markers)
    return h_segs, v_segs, rects, deduped_markers


# ---------------------------------------------------------------------------
# Frame detection & Y-axis calibration
# ---------------------------------------------------------------------------


def _detect_candidate_frames(
    h_segs: list[tuple[float, float, float]],
    v_segs: list[tuple[float, float, float]],
    rects: list[tuple[float, float, float, float, str]],
    page_rect: pymupdf.Rect,
) -> list[tuple[tuple[float, float, float, float], float]]:
    """Return candidate (bbox, x_axis_y) pairs."""
    page_area = float(page_rect.get_area()) or 1.0
    candidates: list[tuple[tuple[float, float, float, float], float]] = []

    long_h = [s for s in h_segs if s[2] - s[0] >= 32.0]
    long_v = [s for s in v_segs if s[2] - s[1] >= 28.0]

    # L-shaped / T-shaped Cartesian axes
    for vx, vy0, vy1 in long_v:
        for hx0, hy, hx1 in long_h:
            if abs(vx - hx0) <= 3.5 and (vy0 + 12.0 <= hy <= vy1 + 3.5):
                box = (vx, vy0, hx1, max(vy1, hy))
                candidates.append((box, hy))

    # Enclosed rectangular frames
    for x0, y0, x1, y1, _dtype in rects:
        if x1 - x0 >= 32.0 and y1 - y0 >= 28.0:
            candidates.append(((x0, y0, x1, y1), y1))

    # Filter aspect ratio, area, and deduplicate
    valid: list[tuple[tuple[float, float, float, float], float]] = []
    for box, x_axis_y in sorted(
        candidates, key=lambda c: ((c[0][2] - c[0][0]) * (c[0][3] - c[0][1]), c[0])
    ):
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if w < 32.0 or h < 28.0:
            continue
        aspect = w / h
        if not (0.18 <= aspect <= 6.5):
            continue
        if w * h > 0.85 * page_area:
            continue
        if any(
            max(abs(a - b) for a, b in zip(box, prev_box)) < 3.5
            for prev_box, _ in valid
        ):
            continue
        valid.append((box, x_axis_y))
        if len(valid) >= MAX_FRAMES_PER_PAGE:
            break
    return valid


def _parse_numeric_word(text: str) -> tuple[float | None, bool]:
    """Return (value, is_power_of_10_notation)."""
    t = text.strip()
    if not t:
        return None, False
    m_pow = _POW10_RX.match(t)
    if m_pow:
        raw_exp = m_pow.group(1) or m_pow.group(2)
        exp_str = raw_exp.translate(_SUP_MAP).replace("−", "-").replace("–", "-")
        try:
            return 10.0 ** int(exp_str), True
        except (ValueError, OverflowError):
            return None, False
    m_sci = _SCI_TOKEN_RX.match(t)
    if m_sci:
        try:
            mant = float(m_sci.group(1).replace("−", "-").replace("–", "-"))
            exp = int(m_sci.group(2).replace("−", "-").replace("–", "-"))
            return mant * (10.0 ** exp), True
        except (ValueError, OverflowError):
            return None, False
    m = _NUM_TOKEN_RX.match(t)
    if m:
        sign = "-" if m.group(1) in ("-", "−", "–") else ""
        num = m.group(2).replace(",", "")
        try:
            return float(sign + num), False
        except ValueError:
            return None, False
    return None, False


def _linear_fit(ys: list[float], vals: list[float]) -> tuple[float, float, float]:
    """Fit val = intercept + slope * y_pt and return (slope, intercept, r2)."""
    y_arr = np.asarray(ys, dtype=float)
    v_arr = np.asarray(vals, dtype=float)
    y_mean = float(y_arr.mean())
    v_mean = float(v_arr.mean())
    dy = y_arr - y_mean
    dv = v_arr - v_mean
    denom = float(np.dot(dy, dy))
    ss_tot = float(np.dot(dv, dv))
    if denom <= 1e-12 or ss_tot <= 1e-12:
        return 0.0, v_mean, 0.0
    slope = float(np.dot(dy, dv) / denom)
    intercept = v_mean - slope * y_mean
    pred = intercept + slope * y_arr
    ss_res = float(np.sum((v_arr - pred) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return slope, intercept, r2


def _has_superscript_log_ticks(
    text_dict: dict | None,
    box: tuple[float, float, float, float],
) -> bool:
    """Detect log-scale y-ticks rendered as '10' + smaller/raised superscript span (e.g. 10^5)."""
    if not text_dict:
        return False
    x0, y0, _x1, y1 = box
    hits = 0
    for block in text_dict.get("blocks", ()):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", ()):
            spans = line.get("spans", ())
            if len(spans) < 2:
                continue
            for i in range(len(spans) - 1):
                s1, s2 = spans[i], spans[i + 1]
                t1 = (s1.get("text") or "").strip()
                t2 = (s2.get("text") or "").strip()
                if t1 not in ("10", "2") or not re.fullmatch(r"[−–\-+]?\d+", t2):
                    continue
                b1 = s1["bbox"]
                b2 = s2["bbox"]
                scy = 0.5 * (b1[1] + b1[3])
                if not (x0 - 52.0 <= b2[2] <= x0 + 4.0 and y0 - 10.0 <= scy <= y1 + 10.0):
                    continue
                smaller = s2.get("size", 10.0) < 0.88 * s1.get("size", 10.0)
                raised = b2[1] < b1[1] - 0.8 or b2[3] < b1[3] - 1.2
                if smaller or raised:
                    hits += 1
                    break
    return hits >= 2


def _calibrate_y_axis(
    words: list,
    box: tuple[float, float, float, float],
    y_axis_text: str,
    text_dict: dict | None = None,
) -> YCalibration | None:
    """Extract monotonic numeric y-tick labels and fit linear calibration (R² >= 0.999, >= 3 ticks)."""
    x0, y0, _x1, y1 = box
    frame_h = y1 - y0

    # Check span-level superscript log ticks first (catches PyMuPDF '10' + '5' -> '105' gluing!)
    if _has_superscript_log_ticks(text_dict, box):
        return YCalibration(slope=0.0, intercept=0.0, r2=0.0, ticks=[], is_log=True)

    # Collect words to the left of y-axis
    left_words = []
    for w in words:
        wx0, wy0, wx1, wy1, text = w[0], w[1], w[2], w[3], w[4]
        wcy = 0.5 * (wy0 + wy1)
        if (x0 - 48.0 <= wx1 <= x0 + 3.5) and (y0 - 8.0 <= wcy <= y1 + 8.0):
            left_words.append((wx0, wy0, wx1, wy1, text.strip()))

    if len(left_words) < 3:
        return None

    # Sort top-to-bottom, left-to-right
    left_words.sort(key=lambda w: (round(0.5 * (w[1] + w[3]) / 2.5), w[0]))

    # Detect superscript log-10 ticks: repeated "10" paired with adjacent superscript digit(s)
    pow10_pairs = 0
    for i, (ax0, ay0, ax1, ay1, atxt) in enumerate(left_words):
        if atxt != "10":
            continue
        acy = 0.5 * (ay0 + ay1)
        ah = ay1 - ay0
        for j, (bx0, by0, bx1, by1, btxt) in enumerate(left_words):
            if i == j:
                continue
            bcy = 0.5 * (by0 + by1)
            if (
                -1.0 <= bx0 - ax1 <= 5.0
                and -0.9 * ah - 3.0 <= bcy - acy <= 1.5
                and re.fullmatch(r"[−–\-+]?\d+", btxt)
            ):
                pow10_pairs += 1
                break
    if pow10_pairs >= 2:
        return YCalibration(slope=0.0, intercept=0.0, r2=0.0, ticks=[], is_log=True)

    # Merge standalone minus signs immediately left of a numeric word
    merged_tokens: list[tuple[float, float, float, float, str]] = []
    skip_idx: set[int] = set()
    for i, w in enumerate(left_words):
        if i in skip_idx:
            continue
        wx0, wy0, wx1, wy1, txt = w
        if txt in ("-", "−", "–"):
            wcy = 0.5 * (wy0 + wy1)
            for j in range(i + 1, len(left_words)):
                if j in skip_idx:
                    continue
                nx0, ny0, nx1, ny1, ntxt = left_words[j]
                ncy = 0.5 * (ny0 + ny1)
                if abs(ncy - wcy) <= 3.0 and -1.0 <= nx0 - wx1 <= 4.5:
                    val_test, _ = _parse_numeric_word(ntxt)
                    if val_test is not None:
                        merged_tokens.append((wx0, min(wy0, ny0), nx1, max(wy1, ny1), "-" + ntxt))
                        skip_idx.add(j)
                        break
            continue
        merged_tokens.append(w)

    # Parse numeric tick candidates
    raw_ticks: list[tuple[float, float, float, bool]] = []  # (y_cy, val, x_right, is_pow10)
    has_pow10_text = False
    for wx0, wy0, wx1, wy1, txt in merged_tokens:
        val, is_p10 = _parse_numeric_word(txt)
        if val is not None:
            if is_p10:
                has_pow10_text = True
            raw_ticks.append((0.5 * (wy0 + wy1), val, wx1, is_p10))

    if len(raw_ticks) < 3:
        return None

    # Deduplicate same-y numeric words: prefer the one closest to the y-axis (largest x_right)
    raw_ticks.sort(key=lambda t: t[0])
    by_y: list[tuple[float, float, float, bool]] = []
    for t in raw_ticks:
        if by_y and abs(t[0] - by_y[-1][0]) <= 3.0:
            if t[2] > by_y[-1][2]:
                by_y[-1] = t
        else:
            by_y.append(t)

    if len(by_y) < 3:
        return None

    # Filter to tick column aligned in x_right (within 10 pt of median x_right)
    med_xr = median(t[2] for t in by_y)
    col_ticks = [(t[0], t[1]) for t in by_y if abs(t[2] - med_xr) <= 10.0]
    if len(col_ticks) < 3:
        col_ticks = [(t[0], t[1]) for t in by_y]

    # Sort bottom-to-top (y_pt descending)
    col_ticks.sort(key=lambda t: -t[0])

    # Detect concatenated power-of-10 tick labels (e.g. '105','106','107','108','109','1010')
    raw_tick_texts = [t[4] for t in merged_tokens if _parse_numeric_word(t[4])[0] is not None]
    if len(raw_tick_texts) >= 3 and all(s.startswith("10") and len(s) in (3, 4) for s in raw_tick_texts):
        if any(s in ("1010", "1011", "1012") for s in raw_tick_texts) or all(
            100.0 <= v <= 109.0 for _, v in col_ticks
        ):
            # Confirm suffixes form a monotonic exponent sequence
            exps = [int(s[2:]) for s in raw_tick_texts if re.fullmatch(r"\d+", s[2:])]
            if len(exps) >= 3 and (all(exps[i] < exps[i + 1] for i in range(len(exps) - 1)) or all(exps[i] > exps[i + 1] for i in range(len(exps) - 1))):
                return YCalibration(slope=0.0, intercept=0.0, r2=0.0, ticks=col_ticks, is_log=True)

    # Check log-scale indicators BEFORE subset pruning
    is_log_label = bool(_LOG_AXIS_RX.search(y_axis_text)) or has_pow10_text
    if len(col_ticks) >= 3 and all(v > 0 for _, v in col_ticks):
        ys_all = [t[0] for t in col_ticks]
        vs_all = [t[1] for t in col_ticks]
        _, _, r2_lin_all = _linear_fit(ys_all, vs_all)
        _, _, r2_log_all = _linear_fit(ys_all, [math.log10(v) for v in vs_all])
        if r2_log_all >= 0.995 and r2_lin_all < 0.995:
            return YCalibration(slope=0.0, intercept=0.0, r2=r2_lin_all, ticks=col_ticks, is_log=True)

    # Try full monotonic tick set first
    def _validate_subset(subset: list[tuple[float, float]]) -> YCalibration | None:
        if len(subset) < 3:
            return None
        # Strictly increasing values bottom-to-top (y descending)
        vals = [v for _, v in subset]
        ys = [y for y, _ in subset]
        if not all(vals[i + 1] > vals[i] for i in range(len(vals) - 1)):
            return None
        if not all(ys[i] > ys[i + 1] + 2.0 for i in range(len(ys) - 1)):
            return None
        if (ys[0] - ys[-1]) < 0.35 * frame_h:
            return None
        slope, intercept, r2 = _linear_fit(ys, vals)
        if slope >= 0 or r2 < 0.999:
            return None
        y_zero = -intercept / slope
        return YCalibration(
            slope=slope,
            intercept=intercept,
            r2=r2,
            ticks=subset,
            is_log=is_log_label,
            y_zero=y_zero,
        )

    cal = _validate_subset(col_ticks)
    if cal is not None:
        return cal

    # Robust subset fallback (e.g., 1 stray panel/footnote digit near the axis)
    if len(col_ticks) >= 4:
        best_cal: YCalibration | None = None
        best_key = (0, 0.0)
        for (ya, va), (yb, vb) in combinations(col_ticks, 2):
            if ya <= yb + 0.35 * frame_h or vb <= va:
                continue
            s_try = (vb - va) / (yb - ya)
            b_try = va - s_try * ya
            val_span = vb - va
            inliers = [
                (y, v)
                for y, v in col_ticks
                if abs(v - (b_try + s_try * y)) <= max(0.015 * val_span, 1e-6)
            ]
            if len(inliers) < max(3, math.ceil(0.75 * len(col_ticks))):
                continue
            cand = _validate_subset(inliers)
            if cand is not None:
                key = (len(inliers), cand.r2)
                if key > best_key:
                    best_key = key
                    best_cal = cand
        if best_cal is not None:
            return best_cal

    return None


# ---------------------------------------------------------------------------
# Panel context, bars, error bars, dot grouping, significance brackets
# ---------------------------------------------------------------------------


def _extract_panel_label(words: list, box: tuple[float, float, float, float]) -> str:
    x0, y0, _x1, _y1 = box
    best = ""
    best_dist = 1e9
    for w in words:
        wx0, wy0, wx1, wy1, txt = w[0], w[1], w[2], w[3], w[4].strip()
        wcx, wcy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if not (x0 - 52.0 <= wcx <= x0 + 12.0 and y0 - 34.0 <= wcy <= y0 + 12.0):
            continue
        m = _PANEL_LABEL_RX.match(txt)
        if not m:
            continue
        letter = m.group(1) or m.group(2)
        if not letter:
            continue
        # Exclude single-letter axis words like "P" or "n" right next to bracket/title if far right
        dist = math.hypot(wcx - (x0 - 16.0), wcy - (y0 - 8.0))
        if dist < best_dist:
            best_dist = dist
            best = letter
    return best


def _extract_context_texts(words: list, box: tuple[float, float, float, float]) -> tuple[str, str]:
    x0, y0, x1, y1 = box
    y_axis_words = []
    all_local = []
    for w in words:
        wx0, wy0, wx1, wy1, txt = w[0], w[1], w[2], w[3], w[4].strip()
        wcx, wcy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if x0 - 85.0 <= wcx <= x0 + 8.0 and y0 - 16.0 <= wcy <= y1 + 12.0:
            y_axis_words.append(txt)
        if x0 - 65.0 <= wcx <= x1 + 25.0 and y0 - 35.0 <= wcy <= y1 + 35.0:
            all_local.append(txt)
    return " ".join(y_axis_words)[:240], " ".join(all_local)[:400]


def _find_error_bar(
    bar: BarGroup,
    h_segs: list[tuple[float, float, float]],
    v_segs: list[tuple[float, float, float]],
    box: tuple[float, float, float, float],
) -> tuple[float | None, str | None, bool]:
    """Find T-shaped (or centered stem) error bar aligned to bar top."""
    _fx0, fy0, _fx1, fy1 = box
    upward = bar.bar_top_y < bar.bar_base_y
    cx = bar.cx
    top_y = bar.bar_top_y
    x_tol = max(2.2, 0.28 * bar.width)

    def has_cap(vx: float, cap_y: float) -> bool:
        for hx0, hy, hx1 in h_segs:
            cw = hx1 - hx0
            if (
                abs(hy - cap_y) <= 1.4
                and 1.2 <= cw <= bar.width + 4.5
                and abs(0.5 * (hx0 + hx1) - vx) <= max(1.8, 0.25 * cw)
            ):
                return True
        return False

    best: tuple[int, float, float, str, bool] | None = None
    for vx, vy0, vy1 in v_segs:
        if abs(vx - cx) > x_tol:
            continue
        if vy1 - vy0 < 1.5:
            continue
        # Reject full-height vertical gridlines
        if (vy1 - vy0) >= 0.90 * (fy1 - fy0):
            continue
        # Must lie roughly within plot vertical range (allowing whisker slightly above frame top)
        if vy0 < fy0 - 15.0 or vy1 > fy1 + 3.0:
            continue

        # Check two-sided symmetric error bar straddling bar_top_y
        if vy0 < top_y - 0.8 and vy1 > top_y + 0.8 and abs(0.5 * (vy0 + vy1) - top_y) <= 2.5:
            elen = 0.5 * (vy1 - vy0)
            c_top = has_cap(vx, vy0)
            c_bot = has_cap(vx, vy1)
            capped = c_top and c_bot
            if capped or abs(vx - cx) <= 1.2:
                prio = 2 if capped else 1
                cand = (prio, -abs(vx - cx), elen, "two_sided", capped)
                if best is None or cand[:2] > best[:2]:
                    best = cand
            continue

        # Check one-sided upward error bar
        if upward and abs(vy1 - top_y) <= 2.5 and vy0 < top_y - 0.8:
            elen = top_y - vy0
            capped = has_cap(vx, vy0)
            if capped or abs(vx - cx) <= 1.2:
                prio = 2 if capped else 1
                cand = (prio, -abs(vx - cx), elen, "one_sided_up", capped)
                if best is None or cand[:2] > best[:2]:
                    best = cand
            continue

        # Check one-sided downward error bar
        if (not upward) and abs(vy0 - top_y) <= 2.5 and vy1 > top_y + 0.8:
            elen = vy1 - top_y
            capped = has_cap(vx, vy1)
            if capped or abs(vx - cx) <= 1.2:
                prio = 2 if capped else 1
                cand = (prio, -abs(vx - cx), elen, "one_sided_down", capped)
                if best is None or cand[:2] > best[:2]:
                    best = cand

    if best is None:
        return None, None, False
    return best[2], best[3], best[4]


def _extract_bars(
    rects: list[tuple[float, float, float, float, str]],
    h_segs: list[tuple[float, float, float]],
    v_segs: list[tuple[float, float, float]],
    box: tuple[float, float, float, float],
    x_axis_y: float,
    y_cal: YCalibration,
) -> tuple[list[BarGroup], bool]:
    """Extract summary bars anchored on the baseline + their error bars."""
    fx0, fy0, fx1, fy1 = box
    fw = fx1 - fx0
    fh = fy1 - fy0

    # Determine candidate baselines (x_axis_y and y_zero if inside frame)
    y_base = x_axis_y
    if y_cal.y_zero is not None and fy0 + 2.0 <= y_cal.y_zero <= fy1 - 2.0:
        if abs(y_cal.y_zero - x_axis_y) <= 3.0:
            y_base = x_axis_y

    raw_bars: list[tuple[float, float, float, float, float, float]] = []
    for rx0, ry0, rx1, ry1, _dtype in rects:
        bw, bh = rx1 - rx0, ry1 - ry0
        if not (3.5 <= bw <= 0.45 * fw) or bh < 1.5:
            continue
        if rx0 < fx0 - 0.8 or rx1 > fx1 + 0.8 or ry0 < fy0 - 1.5 or ry1 > fy1 + 1.5:
            continue
        # Reject full-height background stripes
        if bh >= 0.96 * fh and bw <= 0.5 * fw:
            continue
        if abs(ry1 - y_base) <= 2.5:
            raw_bars.append((rx0, ry0, rx1, ry1, ry0, y_base))
        elif abs(ry0 - y_base) <= 2.5:
            raw_bars.append((rx0, ry0, rx1, ry1, ry1, y_base))

    # Deduplicate fill+stroke versions of the same bar
    dedup: list[tuple[float, float, float, float, float, float]] = []
    for b in sorted(raw_bars, key=lambda r: (r[0], r[1])):
        if any(
            abs(b[0] - o[0]) <= 1.8
            and abs(b[2] - o[2]) <= 1.8
            and abs(b[1] - o[1]) <= 1.8
            and abs(b[3] - o[3]) <= 1.8
            for o in dedup
        ):
            continue
        dedup.append(b)

    if len(dedup) < 2:
        return [], False

    # Reject stacked/overlapping bars at the same horizontal position
    dedup.sort(key=lambda r: 0.5 * (r[0] + r[2]))
    for i in range(len(dedup) - 1):
        a, b = dedup[i], dedup[i + 1]
        overlap = min(a[2], b[2]) - max(a[0], b[0])
        if overlap > 0.35 * min(a[2] - a[0], b[2] - b[0]):
            return [], False

    # Check if there are floating stacked segments directly above any bar (stacked bar chart!)
    for rx0, ry0, rx1, ry1, _dtype in rects:
        bw, bh = rx1 - rx0, ry1 - ry0
        if not (3.5 <= bw <= 0.45 * fw) or bh < 2.0:
            continue
        for b in dedup:
            if (
                abs(rx0 - b[0]) <= 2.0
                and abs(rx1 - b[2]) <= 2.0
                and abs(ry1 - b[1]) <= 2.0
                and ry0 < b[1] - 2.0
            ):
                return [], False

    bars: list[BarGroup] = []
    has_clipped = False
    for idx, (rx0, ry0, rx1, ry1, top_y, base_y) in enumerate(dedup):
        bg = BarGroup(
            index=idx,
            x0=rx0,
            y0=ry0,
            x1=rx1,
            y1=ry1,
            bar_top_y=top_y,
            bar_base_y=base_y,
            cx=0.5 * (rx0 + rx1),
            width=rx1 - rx0,
        )
        if top_y <= fy0 + 1.0:
            has_clipped = True
        elen, ekind, ecapped = _find_error_bar(bg, h_segs, v_segs, box)
        bg.error_bar_pt = elen
        bg.error_bar_kind = ekind
        bg.error_bar_capped = ecapped
        bars.append(bg)
    return bars, has_clipped


def _filter_legend_markers(
    markers: list[DotMarker],
    words: list,
    bars: list[BarGroup],
) -> list[DotMarker]:
    """Remove legend keys and outlined text glyphs anywhere inside the plot frame."""
    if not markers or not words:
        return markers
    alpha_words = [
        (w[0], w[1], w[2], w[3], w[4].strip())
        for w in words
        if re.search(r"[a-zA-ZΔαβγμ]", w[4])
    ]
    if not alpha_words:
        return markers
    out: list[DotMarker] = []
    for m in markers:
        r = 0.5 * m.diameter
        # 1. Exclude outlined text glyphs whose center sits inside/on a text word box
        if any(
            wx0 - 2.0 <= m.x <= wx1 + 2.0 and wy0 - 2.0 <= m.y <= wy1 + 2.0
            for wx0, wy0, wx1, wy1, _txt in alpha_words
        ):
            continue
        # 2. Exclude legend swatches immediately left of a text label (even if above a bar!)
        in_bar_body = any(
            b.x0 - 1.5 <= m.x <= b.x1 + 1.5 and min(b.y0, b.y1) - 1.0 <= m.y <= max(b.y0, b.y1) + 1.0
            for b in bars
        )
        if not in_bar_body:
            is_legend = any(
                0.5 <= wx0 - (m.x + r) <= 15.0
                and abs(0.5 * (wy0 + wy1) - m.y) <= max(5.0, 0.9 * m.diameter)
                for wx0, wy0, wx1, wy1, _txt in alpha_words
            )
            if is_legend:
                continue
        out.append(m)
    return out


def _group_dots(
    markers: list[DotMarker],
    bars: list[BarGroup],
    box: tuple[float, float, float, float],
    words: list,
) -> tuple[list[DotGroup], int, bool]:
    """Assign interior dots to bars (if present) or cluster into x-groups."""
    fx0, fy0, fx1, fy1 = box
    fw = fx1 - fx0

    interior: list[DotMarker] = []
    for m in markers:
        if not (fx0 + 0.3 <= m.x <= fx1 - 0.3 and fy0 - 0.5 <= m.y <= fy1 + 0.5):
            continue
        # Do not count a small square bar itself as a dot marker
        if any(
            abs(m.x - b.cx) <= 0.8
            and abs(m.y - 0.5 * (b.y0 + b.y1)) <= 0.8
            and abs(m.diameter - 0.5 * (b.width + (b.y1 - b.y0))) <= 1.2
            for b in bars
        ):
            continue
        interior.append(m)

    interior = _collapse_universal_exact_twins(interior)
    interior = _filter_legend_markers(interior, words, bars)
    if not interior:
        return [], 0, False

    has_clipped = any(m.y <= fy0 + 0.8 or m.y >= fy1 + 0.3 for m in interior)

    if len(bars) >= 2:
        min_gap = min(
            bars[i + 1].x0 - bars[i].x1 for i in range(len(bars) - 1)
        )
        for b in bars:
            b.dots = []
        assigned = 0
        for m in interior:
            best_b: BarGroup | None = None
            best_dx = 1e9
            for b in bars:
                pad = min(0.35 * b.width, max(1.0, 0.40 * max(0.0, min_gap)))
                if b.x0 - pad <= m.x <= b.x1 + pad:
                    dx = abs(m.x - b.cx)
                    if dx < best_dx:
                        best_dx = dx
                        best_b = b
            if best_b is not None:
                best_b.dots.append(m)
                assigned += 1
        if assigned < 0.80 * len(interior):
            # Significant fraction of dots lie outside bars — fall back to pure dot clustering
            # so we don't mistakenly treat a mismatched overlay as bar dots
            return [], len(interior), has_clipped
        groups = [
            DotGroup(
                index=b.index,
                cx=b.cx,
                x0=b.x0,
                x1=b.x1,
                dots=b.dots,
                bar=b,
            )
            for b in bars
        ]
        return groups, len(interior), has_clipped

    # Pure dot / strip plot clustering along x
    if len(interior) < 6 or len(interior) > 600:
        return [], len(interior), has_clipped

    sorted_dots = sorted(interior, key=lambda m: (m.x, m.y))
    med_diam = median(m.diameter for m in sorted_dots)
    gap_thresh = max(3.5, 2.0 * med_diam, 0.04 * fw)

    clusters: list[list[DotMarker]] = [[sorted_dots[0]]]
    for m in sorted_dots[1:]:
        if m.x - clusters[-1][-1].x > gap_thresh:
            clusters.append([m])
        else:
            clusters[-1].append(m)

    # Filter out single stray dots
    clusters = [c for c in clusters if len(c) >= 2]
    if not (2 <= len(clusters) <= 24):
        return [], len(interior), has_clipped

    # Verify discrete grouped columns (NOT a continuous 2D scatter cloud)
    spans = [max(m.x for m in c) - min(m.x for m in c) for c in clusters]
    centers = [mean(m.x for m in c) for c in clusters]
    max_span = max(spans)
    min_center_gap = min(centers[i + 1] - centers[i] for i in range(len(centers) - 1))
    if max_span > max(24.0, 0.24 * fw):
        return [], len(interior), has_clipped
    if min_center_gap < max(4.0, 1.15 * max_span):
        return [], len(interior), has_clipped

    groups = [
        DotGroup(
            index=idx,
            cx=centers[idx],
            x0=min(m.x for m in c),
            x1=max(m.x for m in c),
            dots=c,
            bar=None,
        )
        for idx, c in enumerate(clusters)
    ]
    return groups, len(interior), has_clipped


def _parse_pvalue_label(raw: str) -> tuple[float | None, bool]:
    """Parse significance string ('***', 'p = 0.002', 'P < 1e-4') -> (p_val, is_upper_bound)."""
    s = raw.strip()
    if not s:
        return None, False
    # Normalize unicode stars/minus/spaces
    s_norm = (
        s.replace("∗", "*")
        .replace("⁎", "*")
        .replace("﹡", "*")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )
    if _NS_RX.match(s_norm):
        return None, False

    compact_stars = re.sub(r"\s+", "", s_norm)
    m_star = _STARS_RX.match(compact_stars)
    if m_star:
        n_stars = len(m_star.group(1))
        mapping = {2: 0.01, 3: 0.001, 4: 0.0001}
        return mapping.get(n_stars), True

    m_num = _PVAL_NUM_RX.search(s_norm)
    if m_num:
        op = m_num.group(1)
        is_ub = op in ("<", "≤")
        if m_num.group(2) is not None:
            try:
                val = 10.0 ** int(m_num.group(2))
            except (ValueError, OverflowError):
                return None, False
        else:
            num_str = m_num.group(3)
            # Handle "1.2 x 10^-4" or "1.2 × 10-4"
            m_x10 = re.match(
                r"^(\d+(?:\.\d+)?|\.\d+)\s*[x×]\s*10\s*\^?\s*([-+]?\d+)$",
                num_str,
                re.IGNORECASE,
            )
            try:
                if m_x10:
                    val = float(m_x10.group(1)) * (10.0 ** int(m_x10.group(2)))
                else:
                    val = float(num_str)
            except (ValueError, OverflowError):
                return None, False
        if 0.0 <= val <= 1.0:
            return val, is_ub
    return None, False


def _extract_brackets(
    h_segs: list[tuple[float, float, float]],
    v_segs: list[tuple[float, float, float]],
    words: list,
    groups: list[DotGroup],
    box: tuple[float, float, float, float],
) -> list[PValueBracket]:
    """Extract significance brackets and printed p-values above group pairs."""
    if len(groups) < 2:
        return []
    fx0, fy0, fx1, fy1 = box
    fw = fx1 - fx0
    min_g_gap = min(groups[i + 1].cx - groups[i].cx for i in range(len(groups) - 1))
    x_tol = min(7.0, 0.35 * min_g_gap)

    # Candidate bracket horizontal bars
    cand_h: list[tuple[float, float, float, int, int, bool]] = []
    for hx0, hy, hx1 in h_segs:
        hw = hx1 - hx0
        if hw < 6.0 or hx0 < fx0 - 2.0 or hx1 > fx1 + 2.0:
            continue
        if not (fy0 - 42.0 <= hy <= fy1 - 4.0):
            continue
        # Exclude frame top border or full-width horizontal gridlines
        if hw >= 0.85 * fw and abs(hy - fy0) <= 2.0:
            continue
        # Match left & right endpoints to distinct groups
        gi = min(range(len(groups)), key=lambda idx: abs(groups[idx].cx - hx0))
        gj = min(range(len(groups)), key=lambda idx: abs(groups[idx].cx - hx1))
        if gi >= gj:
            continue
        if abs(groups[gi].cx - hx0) > x_tol or abs(groups[gj].cx - hx1) > x_tol:
            continue
        g_left, g_right = groups[gi], groups[gj]
        if not g_left.dots or not g_right.dots:
            continue
        # Bracket must sit strictly ABOVE both groups' bars and dots (rejects line-plot curves passing through dots!)
        top_dots = min(min(d.y for d in g_left.dots), min(d.y for d in g_right.dots))
        top_bars = min(
            (g_left.bar.bar_top_y if g_left.bar else top_dots),
            (g_right.bar.bar_top_y if g_right.bar else top_dots),
        )
        if hy > min(top_dots, top_bars) - 2.5:
            continue

        # Reject forked / nested sub-brackets that have a vertical stem rising UP from their interior
        has_upward_fork = any(
            (hx0 + 1.2 < vx < hx1 - 1.2)
            and abs(vy1 - hy) <= 1.8
            and (hy - vy0) >= 2.0
            for vx, vy0, vy1 in v_segs
        )
        if has_upward_fork:
            continue

        # Check for downward end ticks at hx0 and hx1
        def _has_tick(x_end: float) -> bool:
            return any(
                abs(vx - x_end) <= 1.5 and abs(vy0 - hy) <= 1.5 and 1.2 <= (vy1 - vy0) <= 30.0
                for vx, vy0, vy1 in v_segs
            )

        has_ticks = _has_tick(hx0) and _has_tick(hx1)
        cand_h.append((hx0, hy, hx1, gi, gj, has_ticks))

    if not cand_h:
        return []

    brackets: list[PValueBracket] = []
    seen_pairs: set[tuple[int, int, int]] = set()
    for hx0, hy, hx1, gi, gj, has_ticks in cand_h:
        mx = 0.5 * (hx0 + hx1)
        # Find words immediately above this bracket (with NO horizontal bar sitting between text and hy)
        above_words = []
        for w in words:
            wx0, wy0, wx1, wy1, txt = w[0], w[1], w[2], w[3], w[4].strip()
            wcx, wcy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
            if not (hy - 18.0 <= wcy <= hy - 0.5):
                continue
            if not (hx0 - 14.0 <= wcx <= hx1 + 14.0):
                continue
            # Check ALL horizontal segments (including upper forked brackets!) between wcy and hy
            blocked = any(
                (ohx1 - ohx0) >= 5.0
                and (ohx0 - 2.0 <= wcx <= ohx1 + 2.0)
                and (wcy + 0.5 < ohy < hy - 1.5)
                for ohx0, ohy, ohx1 in h_segs
            )
            if blocked:
                continue
            above_words.append((wx0, wy0, wx1, wy1, txt))

        if not above_words:
            continue

        # Group above_words by text line (y proximity <= 4.0 pt), then split horizontally
        # disconnected clusters (gap > 6 pt) so separate single '*' over distinct groups never merge into '**'!
        above_words.sort(key=lambda w: -(0.5 * (w[1] + w[3])))
        lines: list[list] = []
        for w in above_words:
            wcy = 0.5 * (w[1] + w[3])
            if lines and abs(wcy - 0.5 * (lines[-1][0][1] + lines[-1][0][3])) <= 4.5:
                lines[-1].append(w)
            else:
                lines.append([w])

        for line in lines:
            line.sort(key=lambda w: w[0])
            # Split horizontally wide gaps (> 6 pt) into separate phrases
            phrases: list[list] = [[line[0]]]
            for w in line[1:]:
                gap = w[0] - phrases[-1][-1][2]
                if gap > 6.0:
                    phrases.append([w])
                else:
                    phrases[-1].append(w)
            # Pick the phrase closest to bracket midpoint mx
            phrases.sort(key=lambda ph: abs(0.5 * (ph[0][0] + ph[-1][2]) - mx))
            found_label = False
            for ph in phrases:
                ph_cx = 0.5 * (ph[0][0] + ph[-1][2])
                if abs(ph_cx - mx) > max(15.0, 0.45 * (hx1 - hx0)):
                    continue
                joined = " ".join(w[4] for w in ph)
                p_val, is_ub = _parse_pvalue_label(joined)
                if p_val is not None:
                    key = (gi, gj, round(hy))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        brackets.append(
                            PValueBracket(
                                group_i=gi,
                                group_j=gj,
                                x0=hx0,
                                x1=hx1,
                                y=hy,
                                raw_label=joined,
                                p_printed=p_val,
                                is_upper_bound=is_ub,
                                has_ticks=has_ticks,
                            )
                        )
                    found_label = True
                    break
            if found_label:
                break

    return brackets


def extract_panels(
    page: pymupdf.Page,
    page_number: int | None = None,
    *,
    _prims=None,
) -> list[ExtractedPanel]:
    """Extract all calibrated Cartesian panels with vector dots/bars/brackets from one PDF page."""
    prims = _prims if _prims is not None else _extract_page_primitives(page)
    if prims is None:
        return []
    h_segs, v_segs, rects, markers = prims
    if not markers:
        return []

    cand_frames = _detect_candidate_frames(h_segs, v_segs, rects, page.rect)
    if not cand_frames:
        return []

    words = page.get_text("words")
    text_dict = page.get_text("dict")
    pno = page_number if page_number is not None else (page.number + 1)

    calibrated: list[tuple[tuple[float, float, float, float], float, YCalibration, str, str]] = []
    for box, x_axis_y in cand_frames:
        y_axis_text, context_text = _extract_context_texts(words, box)
        y_cal = _calibrate_y_axis(words, box, y_axis_text, text_dict=text_dict)
        if y_cal is None or y_cal.is_log:
            continue
        if _EXCLUDED_CONTEXT_RX.search(context_text):
            continue
        calibrated.append((box, x_axis_y, y_cal, y_axis_text, context_text))

    if not calibrated:
        return []

    # Drop outer container frames enclosing >= 2 calibrated child frames
    non_container = []
    for i, item in enumerate(calibrated):
        bx0, by0, bx1, by1 = item[0]
        children = sum(
            1
            for j, other in enumerate(calibrated)
            if i != j
            and bx0 - 2.0 <= other[0][0]
            and by0 - 2.0 <= other[0][1]
            and other[0][2] <= bx1 + 2.0
            and other[0][3] <= by1 + 2.0
        )
        if children >= 2:
            continue
        non_container.append(item)

    # Deduplicate heavily overlapping frames (e.g., an internal horizontal reference line forming a sub-frame)
    kept_frames = []
    for item in sorted(
        non_container,
        key=lambda it: -((it[0][2] - it[0][0]) * (it[0][3] - it[0][1])),
    ):
        bx0, by0, bx1, by1 = item[0]
        b_area = max(1.0, (bx1 - bx0) * (by1 - by0))
        dup = False
        for prev in kept_frames:
            px0, py0, px1, py1 = prev[0]
            ix = max(0.0, min(bx1, px1) - max(bx0, px0))
            iy = max(0.0, min(by1, py1) - max(by0, py0))
            inter = ix * iy
            p_area = max(1.0, (px1 - px0) * (py1 - py0))
            if inter / min(b_area, p_area) >= 0.70:
                dup = True
                break
        if not dup:
            kept_frames.append(item)

    panels: list[ExtractedPanel] = []
    for box, x_axis_y, y_cal, y_axis_text, context_text in kept_frames:
        bars, has_clipped_bars = _extract_bars(rects, h_segs, v_segs, box, x_axis_y, y_cal)
        groups, n_dots, has_clipped_dots = _group_dots(markers, bars, box, words)
        if not groups:
            continue
        brackets = _extract_brackets(h_segs, v_segs, words, groups, box)
        label = _extract_panel_label(words, box)
        panels.append(
            ExtractedPanel(
                page=pno,
                bbox=tuple(round(v, 3) for v in box),
                x_axis_y=round(x_axis_y, 3),
                panel_label=label,
                y_axis_text=y_axis_text,
                context_text=context_text,
                y_cal=y_cal,
                groups=groups,
                bars=bars,
                brackets=brackets,
                all_dots_count=n_dots,
                has_clipped_dots=has_clipped_dots,
                has_clipped_bars=has_clipped_bars,
            )
        )
    return panels


# ---------------------------------------------------------------------------
# Forensic Detectors
# ---------------------------------------------------------------------------


def _is_quantized_or_lattice(
    all_ys: list[float],
    y_cal: YCalibration,
) -> bool:
    """Rule out integer-quantized data and small-step uniform grids."""
    if len(all_ys) < 6:
        return True
    y_min, y_max = min(all_ys), max(all_ys)
    y_span = y_max - y_min
    if y_span < 5.0:
        return True

    # 1. Calibrated data-unit integer / half-integer lattice check
    data_vals = [y_cal.to_data(y) for y in all_ys]
    d_span = max(data_vals) - min(data_vals)
    if d_span > 0:
        for step in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0):
            if d_span / step > 40.0 or d_span / step < 1.5:
                continue
            on_grid = sum(
                abs(v / step - round(v / step)) <= 0.08
                for v in data_vals
            )
            if on_grid >= 0.80 * len(data_vals):
                return True

    # 2. Scale-free affine lattice check directly in PDF y-coordinates
    norm = [(y - y_min) / y_span for y in all_ys]
    for k in range(2, 36):
        step_pt = y_span / k
        if step_pt < 1.0:
            break
        on_grid = sum(abs(u * k - round(u * k)) <= 0.06 for u in norm)
        if on_grid >= 0.85 * len(norm):
            return True

    return False


def _detect_dot_vs_bar_or_errorbar(panel: ExtractedPanel, asset: str) -> list[dict]:
    """Rule 1: batch_v11/vector_dot_vs_bar_or_errorbar_mismatch."""
    if panel.has_clipped_dots or panel.has_clipped_bars:
        return []
    eligible = [
        b for b in panel.bars if 3 <= len(b.dots) <= 80
    ]
    if len(eligible) < 3:
        return []

    _x0, y0, _x1, y1 = panel.bbox
    axis_span = y1 - y0
    if axis_span < 25.0:
        return []

    group_stats = []
    n_match_mean_2pct = 0
    n_match_loc_3pct = 0
    bar_mismatches = []
    err_mismatches = []

    for b in eligible:
        ys = [d.y for d in b.dots]
        n = len(ys)
        mu = mean(ys)
        med = median(ys)
        sd_s = stdev(ys)
        sd_p = pstdev(ys)
        sem_s = sd_s / math.sqrt(n)
        sem_p = sd_p / math.sqrt(n)
        q1, _, q3 = quantiles(ys, n=4, method="inclusive")
        iqr_half = 0.5 * (q3 - q1)
        iqr_up = abs(med - q1)  # upper whisker in PDF y (smaller y = higher)
        iqr_dn = abs(q3 - med)
        t_crit = float(student_t.ppf(0.975, df=n - 1))
        ci95_t = t_crit * sem_s
        ci95_z = 1.96 * sem_s

        dev_mean = abs(b.bar_top_y - mu) / axis_span
        dev_med = abs(b.bar_top_y - med) / axis_span
        dev_both = min(dev_mean, dev_med)

        # Extra FP guard: check geometric mean in calibrated positive data units
        dev_geom = dev_both
        d_vals = [panel.y_cal.to_data(y) for y in ys]
        if all(v > 1e-6 for v in d_vals) and panel.y_cal.slope != 0:
            geom_val = math.exp(mean(math.log(v) for v in d_vals))
            geom_y = (geom_val - panel.y_cal.intercept) / panel.y_cal.slope
            dev_geom = abs(b.bar_top_y - geom_y) / axis_span

        if dev_mean <= 0.02:
            n_match_mean_2pct += 1
        if min(dev_mean, dev_med) <= 0.03:
            n_match_loc_3pct += 1

        bar_bad = dev_both > 0.12 and dev_geom > 0.05
        if bar_bad:
            bar_mismatches.append(b.index)

        err_bad = False
        err_min_rel = None
        if b.error_bar_pt is not None and b.error_bar_pt > 1.5 and sd_s > 1.5:
            refs = [sd_s, sd_p, sem_s, sem_p, iqr_half, ci95_t, ci95_z]
            # Include asymmetric IQR bounds if bar aligns with median
            if dev_med <= 0.03:
                refs.extend([iqr_up, iqr_dn])
            pos_refs = [r for r in refs if r > 1e-6]
            if pos_refs:
                rel_errs = [abs(b.error_bar_pt - r) / r for r in pos_refs]
                abs_errs = [abs(b.error_bar_pt - r) for r in pos_refs]
                err_min_rel = min(rel_errs)
                err_min_abs = min(abs_errs)
                if err_min_rel > 0.35 and err_min_abs > max(2.0, 0.02 * axis_span):
                    err_bad = True
                    err_mismatches.append(b.index)

        group_stats.append(
            {
                "group": b.index,
                "n": n,
                "bar_bbox": [round(b.x0, 2), round(b.y0, 2), round(b.x1, 2), round(b.y1, 2)],
                "bar_top_y": round(b.bar_top_y, 3),
                "bar_top_data": round(panel.y_cal.to_data(b.bar_top_y), 4),
                "dot_ys_pt": [round(y, 3) for y in sorted(ys)],
                "dot_vals_data": [round(panel.y_cal.to_data(y), 4) for y in sorted(ys, reverse=True)],
                "mean_y": round(mu, 3),
                "median_y": round(med, 3),
                "dev_mean_frac": round(dev_mean, 4),
                "dev_median_frac": round(dev_med, 4),
                "sd_pt": round(sd_s, 3),
                "sem_pt": round(sem_s, 3),
                "iqr_half_pt": round(iqr_half, 3),
                "ci95_pt": round(ci95_t, 3),
                "error_bar_pt": round(b.error_bar_pt, 3) if b.error_bar_pt is not None else None,
                "error_bar_kind": b.error_bar_kind,
                "err_min_rel_dev": round(err_min_rel, 4) if err_min_rel is not None else None,
                "bar_mismatch": bar_bad,
                "errorbar_mismatch": err_bad,
            }
        )

    min_majority = max(2, math.ceil(0.5 * len(eligible)))
    cond_a = n_match_mean_2pct >= min_majority and len(bar_mismatches) >= 1
    cond_b = n_match_loc_3pct >= min_majority and len(err_mismatches) >= 2

    if not (cond_a or cond_b):
        return []

    subkind = "both" if (cond_a and cond_b) else ("bar_mismatch" if cond_a else "errorbar_mismatch")
    max_bar_dev = max(
        (min(g["dev_mean_frac"], g["dev_median_frac"]) for g in group_stats if g["bar_mismatch"]),
        default=0.0,
    )
    max_err_dev = max(
        (g["err_min_rel_dev"] or 0.0 for g in group_stats if g["errorbar_mismatch"]),
        default=0.0,
    )
    score = 0.98 if (cond_a and cond_b) else (
        min(0.98, round(0.90 + 0.3 * max_bar_dev, 3)) if cond_a
        else min(0.96, round(0.88 + 0.1 * min(max_err_dev, 0.8), 3))
    )
    return [
        {
            "module": MODULE,
            "rule": "vector_dot_vs_bar_or_errorbar_mismatch",
            "score": score,
            "asset": asset,
            "page": panel.page,
            "panel_label": panel.panel_label,
            "panel_bbox": list(panel.bbox),
            "subkind": subkind,
            "n_groups": len(eligible),
            "n_groups_matching_mean_2pct": n_match_mean_2pct,
            "n_groups_matching_loc_3pct": n_match_loc_3pct,
            "bar_mismatch_groups": bar_mismatches,
            "errorbar_mismatch_groups": err_mismatches,
            "max_bar_dev_frac": round(max_bar_dev, 4),
            "max_err_rel_dev": round(max_err_dev, 4),
            "y_cal_r2": round(panel.y_cal.r2, 6),
            "groups": group_stats,
        }
    ]


def _detect_symmetric_or_midpoint(
    panel: ExtractedPanel,
    v_segs: list[tuple[float, float, float]],
    asset: str,
) -> list[dict]:
    """Rule 2: batch_v11/vector_dot_exact_symmetric_or_midpoint."""
    if panel.has_clipped_dots:
        return []
    eligible = [g for g in panel.groups if 3 <= len(g.dots) <= 40]
    if len(eligible) < 4:
        return []

    _x0, y0, _x1, y1 = panel.bbox
    axis_span = y1 - y0
    if axis_span < 25.0:
        return []

    all_ys = [d.y for g in eligible for d in g.dots]
    if _is_quantized_or_lattice(all_ys, panel.y_cal):
        return []

    matched = []
    null_probs: list[float] = []

    for g in eligible:
        dots_sorted = sorted(g.dots, key=lambda d: d.y)
        ys = [d.y for d in dots_sorted]
        n = len(ys)
        span = ys[-1] - ys[0]
        if span < 5.0 or span < 0.03 * axis_span:
            continue

        # Exclude mixed-size summary+bounds markers (e.g. big circle mean + small dot whiskers)
        diams = [d.diameter for d in dots_sorted]
        if max(diams) - min(diams) > 0.65:
            continue

        # Exclude unbarred point-range glyphs where outer dots sit at endpoints of a vertical stem
        if g.bar is None:
            xs = [d.x for d in dots_sorted]
            if max(xs) - min(xs) <= 0.35:
                gx = mean(xs)
                if any(
                    abs(vx - gx) <= 0.6 and abs(vy0 - ys[0]) <= 0.8 and abs(vy1 - ys[-1]) <= 0.8
                    for vx, vy0, vy1 in v_segs
                ):
                    continue

        if n == 3:
            if (ys[1] - ys[0]) < 1.0 or (ys[2] - ys[1]) < 1.0:
                continue
            mid_pred = 0.5 * (ys[0] + ys[2])
            err = abs(ys[1] - mid_pred)
            ratio = span / max(err, 1e-6)
            p_i = min(0.5, (2.0 * min(0.15, span / 50.0)) / span)
            null_probs.append(p_i)
            if err < 0.15 and ratio > 50.0:
                matched.append(
                    {
                        "group": g.index,
                        "n": 3,
                        "kind": "symmetric_triplet",
                        "dot_ys_pt": [round(y, 4) for y in ys],
                        "dot_vals_data": [round(panel.y_cal.to_data(y), 4) for y in reversed(ys)],
                        "midpoint_err_pt": round(err, 5),
                        "span_pt": round(span, 3),
                        "tightness_ratio": round(min(ratio, 1e6), 1),
                    }
                )
        else:
            # Structural symmetry for n >= 4: full mirror symmetry OR interior midpoint imputation
            center = 0.5 * (ys[0] + ys[-1])
            sym_err = max(abs(0.5 * (ys[k] + ys[-1 - k]) - center) for k in range(n // 2 + 1))
            # Reject uniform arithmetic ladders / hatched-bar fill stripes
            steps = [ys[k + 1] - ys[k] for k in range(n - 1)]
            med_step = median(steps)
            uniform_count = (
                sum(abs(s - med_step) <= max(0.25, 0.04 * med_step) for s in steps)
                if med_step >= 1.5
                else 0
            )
            is_uniform_ladder = (
                (max(steps) - min(steps) < 0.35 and min(steps) >= 1.0)
                or (len(steps) >= 5 and med_step >= 1.5 and uniform_count >= math.ceil(0.70 * len(steps)))
            )
            if is_uniform_ladder:
                continue
            ratio_sym = span / max(sym_err, 1e-6)

            best_imp_err = 1e9
            best_imp_j = -1
            for j in range(1, n - 1):
                others = ys[:j] + ys[j + 1 :]
                e_imp = abs(ys[j] - mean(others))
                if e_imp < best_imp_err:
                    best_imp_err = e_imp
                    best_imp_j = j

            imp_tol = min(0.12, span / (50.0 * n))
            p_i = min(0.5, (2.0 * min(0.15, span / 50.0)) / span)
            null_probs.append(p_i)

            if (not is_uniform_ladder) and sym_err < 0.15 and ratio_sym > 50.0:
                matched.append(
                    {
                        "group": g.index,
                        "n": n,
                        "kind": "full_mirror_symmetric",
                        "dot_ys_pt": [round(y, 4) for y in ys],
                        "dot_vals_data": [round(panel.y_cal.to_data(y), 4) for y in reversed(ys)],
                        "midpoint_err_pt": round(sym_err, 5),
                        "span_pt": round(span, 3),
                        "tightness_ratio": round(min(ratio_sym, 1e6), 1),
                    }
                )
            elif best_imp_err < imp_tol and best_imp_j >= 0:
                ratio_imp = span / max(best_imp_err, 1e-6)
                matched.append(
                    {
                        "group": g.index,
                        "n": n,
                        "kind": "interior_mean_imputation",
                        "imputed_index": best_imp_j,
                        "dot_ys_pt": [round(y, 4) for y in ys],
                        "dot_vals_data": [round(panel.y_cal.to_data(y), 4) for y in reversed(ys)],
                        "midpoint_err_pt": round(best_imp_err, 5),
                        "span_pt": round(span, 3),
                        "tightness_ratio": round(min(ratio_imp, 1e6), 1),
                    }
                )

    if len(matched) < 4:
        return []

    # Require at least 3 distinct center y-values (rules out repeated template icons)
    distinct_centers = {round(mean(m["dot_ys_pt"]), 1) for m in matched}
    if len(distinct_centers) < 3:
        return []

    # Binomial upper-bound tail p-value across eligible groups
    p_max = max(null_probs) if null_probs else 0.04
    m_total = len(null_probs)
    p_panel = float(binom.sf(len(matched) - 1, m_total, p_max))
    if p_panel >= 1e-4:
        return []

    max_err = max(m["midpoint_err_pt"] for m in matched)
    score = 0.99 if (len(matched) >= 5 or max_err < 0.02) else 0.96
    return [
        {
            "module": MODULE,
            "rule": "vector_dot_exact_symmetric_or_midpoint",
            "score": score,
            "asset": asset,
            "page": panel.page,
            "panel_label": panel.panel_label,
            "panel_bbox": list(panel.bbox),
            "matched_groups": len(matched),
            "eligible_groups": m_total,
            "max_midpoint_err_pt": round(max_err, 5),
            "p_panel": float(f"{p_panel:.3e}"),
            "y_cal_r2": round(panel.y_cal.r2, 6),
            "groups": matched,
        }
    ]


def _safe_pvalue(val: float, default_equal: bool = False) -> float:
    if math.isnan(val):
        return 1.0 if default_equal else 0.0
    return float(max(0.0, min(1.0, val)))


def _compute_four_tests(v1: list[float], v2: list[float]) -> dict[str, float | None]:
    """Compute Student t, Welch t, Mann-Whitney U, and conservative paired t."""
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)

    same_const = (np.ptp(a) == 0.0 and np.ptp(b) == 0.0)
    equal_means = abs(float(a.mean() - b.mean())) <= 1e-9

    p_student = _safe_pvalue(float(ttest_ind(a, b, equal_var=True).pvalue), default_equal=equal_means)
    p_welch = _safe_pvalue(float(ttest_ind(a, b, equal_var=False).pvalue), default_equal=equal_means)
    if same_const and equal_means:
        p_mwu = 1.0
    else:
        p_mwu = _safe_pvalue(float(mannwhitneyu(a, b, alternative="two-sided").pvalue), default_equal=equal_means)

    p_paired: float | None = None
    if len(a) == len(b):
        # Evaluate BOTH raw extraction order and rank-paired (rearrangement-inequality lower bound)
        # so genuine paired before/after experiments with large subject variance are never falsely flagged.
        diffs_raw = a - b
        diffs_sorted = np.sort(a) - np.sort(b)
        p_raw = (
            (1.0 if abs(float(diffs_raw.mean())) <= 1e-9 else 0.0)
            if np.ptp(diffs_raw) == 0.0
            else _safe_pvalue(float(ttest_rel(a, b).pvalue), default_equal=equal_means)
        )
        p_rank = (
            (1.0 if abs(float(diffs_sorted.mean())) <= 1e-9 else 0.0)
            if np.ptp(diffs_sorted) == 0.0
            else _safe_pvalue(float(ttest_rel(np.sort(a), np.sort(b)).pvalue), default_equal=equal_means)
        )
        p_paired = min(p_raw, p_rank)

    return {
        "student_t": round(p_student, 5),
        "welch_t": round(p_welch, 5),
        "mann_whitney_u": round(p_mwu, 5),
        "paired_t": round(p_paired, 5) if p_paired is not None else None,
    }


def _detect_phantom_pvalue(panel: ExtractedPanel, asset: str) -> list[dict]:
    """Rule 3: batch_v11/vector_dot_phantom_pvalue."""
    if panel.has_clipped_dots or not panel.brackets:
        return []

    _x0, _y0, _x1, y1 = panel.bbox
    hits: list[dict] = []

    for br in panel.brackets:
        # Flag ONLY strong significance claims: printed p <= 0.01 (** / *** / **** / numeric <= 0.01)
        if br.p_printed > 0.01 + 1e-12:
            continue
        g1 = panel.groups[br.group_i]
        g2 = panel.groups[br.group_j]
        if not (3 <= len(g1.dots) <= 100 and 3 <= len(g2.dots) <= 100):
            continue

        # Scale-invariant height above bottom axis in PDF points
        v1 = [y1 - d.y for d in g1.dots]
        v2 = [y1 - d.y for d in g2.dots]
        tests = _compute_four_tests(v1, v2)

        applicable = [
            v for v in (tests["student_t"], tests["welch_t"], tests["mann_whitney_u"], tests["paired_t"])
            if v is not None
        ]
        min_p = min(applicable)
        if min_p < 0.15:
            continue

        score = 0.99 if (br.p_printed <= 0.001 and min_p >= 0.25) else 0.96
        hits.append(
            {
                "module": MODULE,
                "rule": "vector_dot_phantom_pvalue",
                "score": score,
                "asset": asset,
                "page": panel.page,
                "panel_label": panel.panel_label,
                "panel_bbox": list(panel.bbox),
                "bracket": {
                    "group_i": br.group_i,
                    "group_j": br.group_j,
                    "x0": round(br.x0, 2),
                    "x1": round(br.x1, 2),
                    "y": round(br.y, 2),
                    "raw_label": br.raw_label,
                    "p_printed": br.p_printed,
                    "is_upper_bound": br.is_upper_bound,
                    "has_ticks": br.has_ticks,
                },
                "group_i_n": len(v1),
                "group_j_n": len(v2),
                "group_i_ys_pt": [round(d.y, 3) for d in sorted(g1.dots, key=lambda d: d.y)],
                "group_j_ys_pt": [round(d.y, 3) for d in sorted(g2.dots, key=lambda d: d.y)],
                "group_i_data": [round(panel.y_cal.to_data(d.y), 4) for d in sorted(g1.dots, key=lambda d: -d.y)],
                "group_j_data": [round(panel.y_cal.to_data(d.y), 4) for d in sorted(g2.dots, key=lambda d: -d.y)],
                "recomputed_p": tests,
                "min_recomputed_p": round(min_p, 5),
                "y_cal_r2": round(panel.y_cal.r2, 6),
            }
        )
    return hits


def analyze_panel(
    panel: ExtractedPanel,
    *,
    v_segs: list[tuple[float, float, float]] | None = None,
    asset: str = "",
) -> list[dict]:
    """Run all three v11 vector-plot forensic detectors on one extracted panel."""
    hits: list[dict] = []
    hits.extend(_detect_dot_vs_bar_or_errorbar(panel, asset=asset))
    hits.extend(_detect_symmetric_or_midpoint(panel, v_segs or [], asset=asset))
    hits.extend(_detect_phantom_pvalue(panel, asset=asset))
    return hits


def scan_pdf(
    pdf_path: str | Path,
    *,
    max_pages: int = 80,
) -> tuple[list[dict], dict]:
    """Scan a single PDF and return (hits, stats)."""
    path = Path(pdf_path)
    asset = path.name
    hits: list[dict] = []
    stats = {
        "asset": asset,
        "pages": 0,
        "panels": 0,
        "bar_dot_panels": 0,
        "dot_panels": 0,
        "brackets": 0,
        "errors": 0,
    }
    try:
        with pymupdf.open(path) as doc:
            disable_struct_tree(doc)
            n_pages = min(len(doc), max_pages)
            stats["pages"] = n_pages
            for idx in range(n_pages):
                try:
                    page = doc[idx]
                    if not page_stream_safe(page):
                        continue
                    prims = _extract_page_primitives(page)
                    if prims is None:
                        continue
                    v_segs = prims[1]
                    panels = extract_panels(page, page_number=idx + 1, _prims=prims)
                    stats["panels"] += len(panels)
                    for panel in panels:
                        if len(panel.bars) >= 3 and sum(len(b.dots) >= 3 for b in panel.bars) >= 3:
                            stats["bar_dot_panels"] += 1
                        if len(panel.groups) >= 2:
                            stats["dot_panels"] += 1
                        stats["brackets"] += len(panel.brackets)
                        panel_hits = analyze_panel(panel, v_segs=v_segs, asset=asset)
                        hits.extend(panel_hits)
                        if len(hits) >= MAX_HITS_PER_PDF:
                            return hits[:MAX_HITS_PER_PDF], stats
                except PDF_ERRORS:
                    stats["errors"] += 1
    except PDF_ERRORS as exc:
        stats["errors"] += 1
        LOG.debug("PDF open/scan error on %s: %s", path, exc)
    finally:
        shrink_store()
    return hits, stats


def scan_paper(paths: list[Path]) -> list[dict]:
    """Batch-scanner compatible entry point over a paper's PDF files."""
    out: list[dict] = []
    for path in sorted(paths):
        if path.suffix.lower() != ".pdf":
            continue
        pdf_hits, _ = scan_pdf(path)
        out.extend(pdf_hits)
        if len(out) >= MAX_HITS_PER_PDF:
            break
    return out[:MAX_HITS_PER_PDF]
