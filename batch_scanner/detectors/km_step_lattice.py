"""High-precision Kaplan-Meier Vector Step Quantization & Risk-Set Lattice Detector.

Rule: ``km_vector_step_quantization_and_risk_lattice``

Operates on calibrated vector Kaplan-Meier survival step polylines extracted
from PDFs (requiring y-axis R^2 >= 0.9995, y_min == 0 within tolerance, and
strictly excluding adjusted / weighted / IPTW / propensity / Cox / model-
predicted / standardized / delayed-entry / cumulative-incidence figures).

Strictly distinguishes true event step drops from censoring ticks by counting
only vertical drops directly connecting two distinct horizontal plateaus of
length >= 1.5 pt (rejecting '+' or '|' tick excursions returning to the same y).

Implements three exact mathematical impossibility tests (works with OR without
a Number-at-Risk table by parsing ``n = K`` from curve legends/captions for
``N_0 <= 60``):
  1. Sub-quantum step impossibility: >= 2 drops satisfy
     ``0 < q_j + delta_q < 1 / r_max``.
  2. Monotone integer risk-set DP feasibility: across >= 5 drops (for
     ``N_0 <= 60`` without risk table, or risk-table bounds ``[n_{k+1}, n_k]``
     with ``n_k <= 80``), enumerates all feasible integer ``(d_j, r_j)`` with
     ``d_j / r_j in [q_j - delta_q, q_j + delta_q]`` and runs exact
     reachability DP requiring ``N_0 >= r_1`` and ``r_{j+1} <= r_j - d_j``.
     Flags when zero feasible integer risk-set trajectories exist.
  3. Per-interval step-count conservation (when risk table present): inside
     ``(t_k, t_{k+1}]``, distinct event drop count ``m_k >= (n_k - n_{k+1}) + 2``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
from defusedxml import ElementTree as ET

from ._pdf_safe import MAX_PDF_PAGES, disable_struct_tree, page_stream_safe, shrink_store
from .cross_modal_closure import (
    CUMULATIVE_INCIDENCE_RX,
    DELAYED_ENTRY_RX,
    RISK_HEADER_RX,
    AxisCalibration,
    RiskRow,
    _arm_similarity,
    _calibrate_x_axis,
    _calibrate_y_axis,
    _color_key,
    _extract_risk_table_for_panel,
    _find_axis_boxes,
    _fingerprint,
    _get_page_spans,
    _get_page_words,
    _is_dashed,
    _norm_text,
    _parse_float_token,
)

MODULE = "km_step_lattice"
RULE = "km_vector_step_quantization_and_risk_lattice"
RULES = {RULE}

MIN_Y_AXIS_R2 = 0.9995
MIN_X_AXIS_R2 = 0.999
MIN_PLATEAU_LEN_PT = 1.5
MIN_DROP_DY_PT = 0.35
MAX_N0_NO_RISK_TABLE = 60
MAX_NK_WITH_RISK_TABLE = 80
MIN_DROPS_SUB_QUANTUM = 2
MIN_DROPS_DP = 5

XML_EXTS = {".xml", ".nxml"}

# Exclude any adjusted, weighted, model-based, or competing-risk survival plots
# where step heights are NOT rational integer fractions d_j / r_j.
ADJUSTED_OR_MODEL_KM_RX = re.compile(
    r"\b(?:"
    r"adjusted|weighted|iptw|ipw|propensity|cox|model[- ]?predicted|"
    r"standardized|standardised|marginal|inverse\s+probability|"
    r"overlap\s+weight\w*|smrw|g[- ]?formula|direct\s+adjusted|"
    r"aalen[- ]?johansen|competing\s+risk|fine[- ]?gray|parametric|"
    r"weibull|smoothed|spline|predicted\s+survival|expected\s+survival|"
    r"relative\s+survival|net\s+survival|pooled\s+survival"
    r")\b",
    re.IGNORECASE,
)

KM_PAGE_HINT_RX = re.compile(
    r"\b(?:kaplan[- ]meier|overall\s+survival|progression[- ]free\s+survival|"
    r"disease[- ]free\s+survival|event[- ]free\s+survival|recurrence[- ]free|"
    r"relapse[- ]free|survival\s+(?:probability|rate|proportion|fraction|%)|"
    r"percent\s+survival|log[- ]?rank)\b",
    re.IGNORECASE,
)

# Parse "n = K" from legend labels or captions while rejecting replicates/experiments
N_EQ_RX = re.compile(
    r"(?:^|[\s(,;:])n\s*=\s*(\d{1,4})(?!\s*(?:independent|experiments?|replicates?|"
    r"trials?|wells?|fields?|sections?|slides?|images?|studies|batches|runs|"
    r"times?|repeats?|plates?|dishes?|cultures?|passages?))\b",
    re.IGNORECASE,
)

N_PER_GROUP_RX = re.compile(
    r"\bn\s*=\s*(\d{1,4})\s*(?:(?:\w+\s+){0,2}(?:per|/|each)\s*(?:group|arm|cohort|curve|condition|treatment))\b",
    re.IGNORECASE,
)

FIG_NUM_RX = re.compile(
    r"\b(?:extended\s+data\s+|supplementary\s+|supp\.?\s*)?fig(?:ure)?\.?\s*(\d+[a-z]?)\b",
    re.IGNORECASE,
)


@dataclass
class StepDrop:
    """A single verified KM vertical step drop connecting two >= 1.5 pt plateaus."""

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
    """A calibrated vector survival curve with strictly extracted step drops."""

    color: tuple[float, float, float]
    dashed: bool
    drops: list[StepDrop]
    plateaus: list[tuple[float, float, float]]  # (x_start_pt, x_end_pt, y_pt)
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


# =============================================================================
# PART 1: STRICT STEP-DROP EXTRACTION (CENSORING-TICK IMMUNE)
# =============================================================================


def _clean_tick_excursions(
    pts: list[tuple[float, float]],
    x_tol: float = 1.2,
    y_tol: float = 0.45,
) -> list[tuple[float, float]]:
    """Remove embedded '+' or '|' censoring-tick excursions returning to same y.

    When a plotting library draws censoring ticks inside the same stroked path
    as the step curve (e.g. ``(x, y) -> (x, y-3) -> (x, y+3) -> (x, y) -> ...``
    or a small ``+`` cross returning to ``(x, y)``), collapse the excursion so
    the surrounding horizontal segments at ``y`` merge cleanly into a single
    plateau.
    """
    if len(pts) < 3:
        return list(pts)

    cleaned: list[tuple[float, float]] = []
    i = 0
    n = len(pts)
    while i < n:
        p = pts[i]
        # Look ahead a short window for a return to the same (y) within small x excursion
        # (a '+' or '|' tick typically uses 2..7 vertices and stays within +-4 pt of x)
        jumped = False
        max_k = min(n - 1, i + 8)
        for k in range(max_k, i + 1, -1):
            pk = pts[k]
            if abs(pk[1] - p[1]) <= y_tol and abs(pk[0] - p[0]) <= x_tol:
                # Check that intermediate vertices all stayed near p[0] (vertical/cross tick)
                # and actually moved away in y (so we don't collapse long horizontal runs)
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
    """Decompose a PDF-space orthogonal polyline into horizontal plateaus and step drops.

    Returns ``(plateaus, drops, down_count, up_count)`` where:
    - ``plateaus`` is a list of ``(x_start_pt, x_end_pt, y_pt)`` horizontal segments
      with length ``>= min_plateau_len_pt``.
    - ``drops`` contains ONLY downward survival drops (increasing ``y`` in PDF coords)
      that directly connect two distinct horizontal plateaus each of length
      ``>= min_plateau_len_pt`` with no intervening plateau and ``|dx| <= 1.2 pt``.
    - ``down_count`` / ``up_count`` count raw vertical transitions (used to distinguish
      descending survival curves from ascending cumulative-incidence curves).
    """
    if len(pts) < 3:
        return [], [], 0, 0

    work = list(pts)
    if work[0][0] > work[-1][0] + 5.0:
        work.reverse()
    work = _clean_tick_excursions(work)
    if len(work) < 3:
        return [], [], 0, 0

    # Parse into ordered primitives: ("H", x0, x1, y) or ("V", x, y0, y1)
    # Merge consecutive collinear horizontal segments at the same y (even if a tiny
    # non-returning jitter happened) and consecutive vertical segments at the same x.
    primitives: list[tuple[str, float, float, float]] = []
    down_count = 0
    up_count = 0

    for i in range(len(work) - 1):
        x0, y0 = work[i]
        x1, y1 = work[i + 1]
        dx = x1 - x0
        dy = y1 - y0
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
            if (
                primitives
                and primitives[-1][0] == "V"
                and abs(primitives[-1][1] - x_avg) <= 1.0
            ):
                prev = primitives[-1]
                primitives[-1] = ("V", 0.5 * (prev[1] + x_avg), prev[2], y1)
            else:
                primitives.append(("V", x_avg, y0, y1))
        # Ignore diagonal/backtracking segments (e.g. malformed tick strokes)

    # Collapse any remaining V primitive that starts and ends at the same y (net zero drop)
    # and re-merge flanking H primitives at that same y.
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

    # Count genuine vertical transitions
    for prim in compacted:
        if prim[0] == "V":
            dy = prim[3] - prim[2]
            if dy > min_drop_dy_pt:
                down_count += 1
            elif dy < -min_drop_dy_pt:
                up_count += 1

    plateaus: list[tuple[float, float, float]] = [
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
        prev_p = compacted[idx - 1]
        next_p = compacted[idx + 1]
        if prev_p[0] != "H" or next_p[0] != "H":
            continue
        prev_len = prev_p[2] - prev_p[1]
        next_len = next_p[2] - next_p[1]
        if prev_len < min_plateau_len_pt or next_len < min_plateau_len_pt:
            continue
        # Ensure direct geometric connection between the two plateaus and the vertical drop
        if abs(prev_p[2] - cur[1]) > 1.2 or abs(next_p[1] - cur[1]) > 1.2:
            continue
        y_before = prev_p[3]
        y_after = next_p[3]
        dy = y_after - y_before
        if dy <= min_drop_dy_pt:
            continue

        s_before_raw = y_cal.to_data(y_before)
        s_after_raw = y_cal.to_data(y_after)
        # Reject out-of-range artifacts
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
    """Split a PDF drawing's line items into connected polylines."""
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
    """Extract calibrated vector KM step curves inside a panel with strict drop parsing."""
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
        # Exclude axes themselves
        if r.width <= 1.5 and abs(r.x0 - px0) <= 2.5:
            continue
        if r.height <= 1.5 and abs(r.y0 - py1) <= 2.5:
            continue

        line_items = [it for it in d.get("items", []) if it[0] == "l"]
        if not line_items:
            continue
        col = _color_key(d.get("color"))
        dashed = _is_dashed(d)

        subpaths = _split_subpaths(line_items)
        for sp in subpaths:
            n_segs = len(sp) - 1
            if n_segs >= 4:
                # Strip trailing closePath diagonal if present
                if n_segs >= 5:
                    if (
                        math.hypot(sp[-1][0] - sp[0][0], sp[-1][1] - sp[0][1]) <= 1.5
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
                    dx = abs(p2t[0] - p1t[0])
                    dy = abs(p2t[1] - p1t[1])
                    if dx > 1.0 and dy > 1.0:
                        continue
                    # Skip isolated small vertical censor ticks (<= 6 pt) and tiny horizontal ticks
                    if dx <= 0.8 and dy <= 0.35:
                        continue
                    if dy <= 0.8 and dx < MIN_PLATEAU_LEN_PT:
                        continue
                    if px0 - 3 <= min(p1t[0], p2t[0]) and max(p1t[0], p2t[0]) <= px1 + 3:
                        if py0 - 3 <= min(p1t[1], p2t[1]) and max(p1t[1], p2t[1]) <= py1 + 3:
                            fragments_by_style.setdefault((col, dashed), []).append((p1t, p2t))

    # Stitch fragmented step segments of matching style (rejecting detached vertical ticks)
    for (col, dashed), segs in fragments_by_style.items():
        if len(segs) < 5:
            continue
        # Filter out isolated vertical ticks whose endpoints don't touch any horizontal segment
        horiz_pts = [
            pt
            for a, b in segs
            if abs(b[1] - a[1]) <= 0.8 and abs(b[0] - a[0]) >= MIN_PLATEAU_LEN_PT
            for pt in (a, b)
        ]
        filtered_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for a, b in segs:
            if abs(b[0] - a[0]) <= 0.8:
                # Vertical segment: keep only if BOTH endpoints connect near horizontal segments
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
                best_j = None
                best_next = None
                best_dist = 1.6
                for j, (u, v) in enumerate(filtered_segs):
                    if used[j]:
                        continue
                    du = math.hypot(u[0] - tail[0], u[1] - tail[1])
                    dv = math.hypot(v[0] - tail[0], v[1] - tail[1])
                    if du < best_dist and v[0] >= tail[0] - 0.8:
                        best_dist = du
                        best_j = j
                        best_next = v
                    if dv < best_dist and u[0] >= tail[0] - 0.8:
                        best_dist = dv
                        best_j = j
                        best_next = u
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

    # Filter out dashed 95% CI envelopes flanking a solid curve of the exact same color
    solid_colors = {c.color for c in curves if not c.dashed}
    filtered: list[LatticeCurve] = []
    for c in curves:
        if c.dashed and c.color in solid_colors:
            same_dashed = [x for x in curves if x.dashed and x.color == c.color]
            if len(same_dashed) >= 2:
                continue
        filtered.append(c)

    return filtered


def _match_lattice_legend_labels(
    drawings: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    curves: list[LatticeCurve],
) -> None:
    """Bind legend labels to LatticeCurve instances via nearby colored swatches."""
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


def _y_axis_starts_at_zero(y_cal: AxisCalibration, plot_rect: tuple[float, float, float, float]) -> bool:
    """Verify y_min == 0 within tolerance (reject truncated y-axes)."""
    if not y_cal.ticks:
        return False
    min_tick = min(v for _, v in y_cal.ticks)
    max_tick = max(v for _, v in y_cal.ticks)
    if min_tick > 0.005 or max_tick < 0.90:
        return False
    # Check bottom of axis box (allow up to ~6% ggplot expand padding below 0, never truncated > 0.02)
    y_bottom_val = y_cal.to_data(plot_rect[3])
    if y_bottom_val > 0.02 or y_bottom_val < -0.10:
        return False
    return True


def _extract_xml_fig_captions(xml_paths: list[Path]) -> tuple[dict[str, str], list[str]]:
    """Return ({fig_num_lower: caption}, [all_captions]) from JATS XML files."""
    by_num: dict[str, str] = {}
    all_caps: list[str] = []
    for xp in xml_paths:
        if not xp.is_file():
            continue
        try:
            root = ET.parse(xp).getroot()
        except Exception:
            continue
        for fig in root.findall(".//{*}fig"):
            txt = _norm_text(" ".join(fig.itertext()))
            if not txt:
                continue
            all_caps.append(txt)
            m = FIG_NUM_RX.search(txt[:80])
            if m:
                by_num[m.group(1).lower()] = txt
    return by_num, all_caps


def _extract_lattice_panels_from_page(
    page: pymupdf.Page,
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

    # Collect figure caption text on this page (figure lines + following lines on the page)
    cap_parts: list[str] = []
    for sp in spans:
        if re.match(
            r"^(?:fig(?:ure)?\.?\s*\d+|extended\s+data\s+fig|supplementary\s+fig)",
            sp["text"],
            re.IGNORECASE,
        ):
            cap_parts.append(sp["text"])
    page_caption = " ".join(cap_parts)
    # Match corresponding XML figure caption(s) by figure number if present on page
    matched_xml_caps: list[str] = []
    for m in FIG_NUM_RX.finditer(page_text):
        key = m.group(1).lower()
        if key in xml_caps_by_num and xml_caps_by_num[key] not in matched_xml_caps:
            matched_xml_caps.append(xml_caps_by_num[key])
    if not matched_xml_caps and not page_caption and xml_all_caps:
        matched_xml_caps = xml_all_caps
    full_caption = _norm_text(f"{page_caption} {' '.join(matched_xml_caps)}")

    calibrated: list[tuple[tuple[float, float, float, float], AxisCalibration, AxisCalibration, float]] = []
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

        # Include full page text when checking exclusions if panel has no standalone caption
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


# =============================================================================
# PART 2: EXACT MATHEMATICAL TESTS
# =============================================================================


def _compute_drop_risk_bounds(
    drops: list[StepDrop],
    *,
    n0: int | None = None,
    risk_row: RiskRow | None = None,
    x_eps: float = 1e-3,
) -> tuple[int, list[int], list[int]] | None:
    """Return ``(effective_n0, r_max_per_drop, r_after_min_per_drop)`` or None.

    Uses ``x_eps`` around risk-table tick boundaries so boundary ties cannot
    cause false positives under either ``Y(t^-)`` or ``Y(t^+)`` conventions.
    """
    if risk_row is not None and len(risk_row.counts) >= 2 and risk_row.counts[0] >= 2:
        eff_n0 = int(risk_row.counts[0])
        r_max_list: list[int] = []
        r_after_min_list: list[int] = []
        times = risk_row.times
        counts = risk_row.counts
        for drop in drops:
            # Largest tick <= drop.time - x_eps gives guaranteed upper bound r_max
            rmax = eff_n0
            for tk, nk in zip(times, counts):
                if tk <= drop.time - x_eps:
                    rmax = min(rmax, int(nk))
            # Smallest tick >= drop.time + x_eps gives guaranteed lower bound on r_j - d_j
            r_after_min = 0
            for tk, nk in zip(times, counts):
                if tk >= drop.time + x_eps:
                    r_after_min = max(r_after_min, int(nk))
                    break
            r_max_list.append(rmax)
            r_after_min_list.append(r_after_min)
        return eff_n0, r_max_list, r_after_min_list

    if n0 is not None and n0 >= 2:
        return int(n0), [int(n0)] * len(drops), [0] * len(drops)

    return None


def check_sub_quantum_steps(
    drops: list[StepDrop],
    *,
    n0: int | None = None,
    risk_row: RiskRow | None = None,
    x_eps: float = 1e-3,
) -> dict[str, Any] | None:
    """Test 1: Sub-quantum step impossibility.

    Flags when >= 2 verified drops satisfy ``0 < q_j + delta_q < 1 / r_max_j``,
    where ``r_max_j <= N_0`` (or interval risk-table upper bound ``n_k``).
    """
    bounds = _compute_drop_risk_bounds(drops, n0=n0, risk_row=risk_row, x_eps=x_eps)
    if bounds is None:
        return None
    eff_n0, r_max_list, _ = bounds
    max_cap = MAX_NK_WITH_RISK_TABLE if risk_row is not None else MAX_N0_NO_RISK_TABLE
    if eff_n0 > max_cap:
        return None

    impossible_drops: list[dict[str, Any]] = []
    for idx, (drop, rmax) in enumerate(zip(drops, r_max_list)):
        if rmax < 2 or rmax > max_cap:
            continue
        quantum = 1.0 / rmax
        if drop.q > 0.0 and (drop.q + drop.delta_q) < quantum - 1e-12:
            impossible_drops.append(
                {
                    "drop_index": idx,
                    "time": round(drop.time, 4),
                    "s_before": round(drop.s_before, 5),
                    "s_after": round(drop.s_after, 5),
                    "q": round(drop.q, 6),
                    "delta_q": round(drop.delta_q, 6),
                    "q_upper": round(drop.q + drop.delta_q, 6),
                    "r_max": rmax,
                    "min_possible_quantum": round(quantum, 6),
                }
            )

    if len(impossible_drops) >= MIN_DROPS_SUB_QUANTUM:
        return {
            "subrule": "km_sub_quantum_step_impossibility",
            "n0": eff_n0,
            "n_total_drops": len(drops),
            "n_sub_quantum_drops": len(impossible_drops),
            "sub_quantum_drops": impossible_drops[:12],
        }
    return None


def check_risk_set_dp_feasibility(
    drops: list[StepDrop],
    *,
    n0: int | None = None,
    risk_row: RiskRow | None = None,
    x_eps: float = 1e-3,
) -> dict[str, Any] | None:
    """Test 2: Exact monotone integer risk-set DP feasibility.

    Across >= 5 drops (for ``N_0 <= 60`` without risk table, or risk-table
    bounds with ``n_k <= 80``), enumerates all feasible integer ``(d_j, r_j)``
    with ``d_j / r_j in [q_j - delta_q, q_j + delta_q]``, ``r_j <= r_max_j``,
    and ``r_j - d_j >= r_after_min_j``, and runs exact reachability DP requiring
    ``N_0 >= r_1`` and ``r_{j+1} <= r_j - d_j``.

    Flags when ZERO feasible integer risk-set trajectories exist.
    """
    if len(drops) < MIN_DROPS_DP:
        return None
    bounds = _compute_drop_risk_bounds(drops, n0=n0, risk_row=risk_row, x_eps=x_eps)
    if bounds is None:
        return None
    eff_n0, r_max_list, r_after_min_list = bounds

    max_cap = MAX_NK_WITH_RISK_TABLE if risk_row is not None else MAX_N0_NO_RISK_TABLE
    # Filter to drops where r_max <= max_cap (for risk tables starting > 80 but dropping <= 80 later)
    eligible_indices = [i for i, rm in enumerate(r_max_list) if 1 <= rm <= max_cap]
    if len(eligible_indices) < MIN_DROPS_DP:
        return None

    # Exact reachability DP: reachable_avail = set of achievable (r_j - d_j) after drop j
    first_idx = eligible_indices[0]
    reachable_avail: set[int] = {r_max_list[first_idx]}
    first_fail_step: int | None = None
    step_diagnostics: list[dict[str, Any]] = []

    for step_pos, idx in enumerate(eligible_indices):
        drop = drops[idx]
        rmax = r_max_list[idx]
        r_after_min = r_after_min_list[idx]
        max_prev_avail = max(reachable_avail) if reachable_avail else -1
        r_upper = min(rmax, max_prev_avail)

        q_lo = max(0.0, drop.q - drop.delta_q)
        q_hi = min(1.0, drop.q + drop.delta_q)

        next_avail: set[int] = set()
        n_local_pairs = 0
        # Also count unconstrained pairs in [1, rmax] for diagnostics
        for r in range(1, rmax + 1):
            d_lo = max(1, math.ceil(r * q_lo - 1e-12))
            d_hi = min(r - r_after_min, math.floor(r * q_hi + 1e-12))
            if d_lo <= d_hi:
                n_local_pairs += (d_hi - d_lo + 1)
                if r <= r_upper:
                    for d in range(d_lo, d_hi + 1):
                        next_avail.add(r - d)

        step_diagnostics.append(
            {
                "drop_index": idx,
                "time": round(drop.time, 4),
                "s_before": round(drop.s_before, 5),
                "s_after": round(drop.s_after, 5),
                "q": round(drop.q, 6),
                "delta_q": round(drop.delta_q, 6),
                "r_max": rmax,
                "r_after_min": r_after_min,
                "max_prev_avail": max_prev_avail,
                "local_feasible_pairs": n_local_pairs,
                "reachable_after_states": len(next_avail),
            }
        )

        reachable_avail = next_avail
        if not reachable_avail:
            first_fail_step = step_pos
            break

    if first_fail_step is not None:
        return {
            "subrule": "km_risk_set_dp_infeasible",
            "n0": eff_n0,
            "n_tested_drops": len(eligible_indices),
            "first_infeasible_step": first_fail_step,
            "first_infeasible_drop": step_diagnostics[first_fail_step],
            "trace": step_diagnostics[:15],
        }
    return None


def check_interval_step_count_conservation(
    drops: list[StepDrop],
    risk_row: RiskRow,
    x_eps: float = 1e-3,
) -> dict[str, Any] | None:
    """Test 3: Per-interval step-count conservation when a risk table is present.

    Inside ``(t_k, t_{k+1}]``, each distinct vertical step drop represents >= 1
    event, so distinct event drop count ``m_k <= n_k - n_{k+1}``.
    Flags when ``m_k >= (n_k - n_{k+1}) + 2`` (excluding boundary tie at ``t_k``
    so at least ``(n_k - n_{k+1}) + 1`` drops lie strictly inside ``(t_k, t_{k+1})``).
    """
    if len(risk_row.times) < 2 or len(risk_row.times) != len(risk_row.counts):
        return None

    worst: dict[str, Any] | None = None
    for k in range(len(risk_row.times) - 1):
        t0, t1 = risk_row.times[k], risk_row.times[k + 1]
        n0, n1 = risk_row.counts[k], risk_row.counts[k + 1]
        if t1 <= t0 or n0 <= 0 or n1 < 0 or n1 > n0:
            continue
        risk_drop = n0 - n1
        in_interval = [
            d for d in drops if (t0 + x_eps) < d.time <= (t1 + x_eps)
        ]
        m_k = len(in_interval)
        if m_k >= risk_drop + 2:
            excess = m_k - risk_drop
            cand = {
                "subrule": "km_interval_step_count_conservation",
                "arm_label": risk_row.arm_label,
                "interval": [round(t0, 4), round(t1, 4)],
                "n_start": n0,
                "n_end": n1,
                "risk_drop": risk_drop,
                "distinct_step_drops": m_k,
                "excess_drops": excess,
                "drop_times": [round(d.time, 4) for d in in_interval[:15]],
            }
            if worst is None or cand["excess_drops"] > worst["excess_drops"]:
                worst = cand
    return worst


# =============================================================================
# PART 3: CURVE-TO-N0 / RISK-ROW BINDING & PANEL AUDITING
# =============================================================================


def _parse_n0_for_curve(
    curve: LatticeCurve,
    panel: LatticePanel,
    n_surv_curves: int,
) -> tuple[int | None, str]:
    """Infer a safe upper-bound ``N_0`` for a curve when no risk table is present.

    Returns ``(n0, source)`` where ``source`` documents where ``N_0`` came from.
    Because overestimating ``N_0`` only weakens both sub-quantum and DP tests
    (zero FP risk), we never risk underestimating ``N_0`` when labels are ambiguous.
    """
    # 1. Direct "n = K" inside the curve's own legend label
    if curve.label:
        m = N_EQ_RX.search(curve.label)
        if m:
            val = int(m.group(1))
            if 2 <= val <= MAX_N0_NO_RISK_TABLE:
                return val, f"legend:{curve.label}"

    ctx = f"{panel.panel_text} {panel.caption_text}"

    # 2. Explicit "n = K per group / arm / cohort"
    per_group = [int(m.group(1)) for m in N_PER_GROUP_RX.finditer(ctx) if int(m.group(1)) >= 2]
    if per_group:
        val = max(per_group)
        if val <= MAX_N0_NO_RISK_TABLE:
            return val, "caption_per_group"

    # 3. Arm-specific "ArmName (n = K)" in panel/caption matching curve.label
    if curve.label:
        arm_n_rx = re.compile(
            r"([A-Za-z0-9][A-Za-z0-9 +/_\-]{1,35}?)\s*(?:\(\s*n\s*=\s*(\d{1,4})\s*\)|,\s*n\s*=\s*(\d{1,4})\b)",
            re.IGNORECASE,
        )
        best_n: int | None = None
        best_sim = 0.0
        for m in arm_n_rx.finditer(ctx):
            arm_txt = m.group(1).strip()
            n_val = int(m.group(2) or m.group(3))
            sim = _arm_similarity(curve.label, arm_txt)
            if sim > best_sim and sim >= 0.60:
                best_sim = sim
                best_n = n_val
        if best_n is not None and 2 <= best_n <= MAX_N0_NO_RISK_TABLE:
            return best_n, "caption_matched_arm"

    # 4. Single survival curve with unambiguous "n = K" in panel/caption
    all_ns = [int(m.group(1)) for m in N_EQ_RX.finditer(ctx) if int(m.group(1)) >= 2]
    if all_ns:
        # Use max(all_ns) as guaranteed upper bound so we never underestimate N_0
        upper = max(all_ns)
        if n_surv_curves == 1 and upper <= MAX_N0_NO_RISK_TABLE:
            return upper, "single_curve_caption_n"
        # For multi-curve unlabeled panels, max(all_ns) is still a guaranteed upper bound
        # on every individual arm's N_0 (total N >= arm N_0)!
        if upper <= MAX_N0_NO_RISK_TABLE:
            return upper, "panel_upper_bound_n"

    return None, ""


def _match_lattice_curves_to_risk_rows(
    curves: list[LatticeCurve], risk_rows: list[RiskRow]
) -> list[tuple[LatticeCurve, RiskRow]] | None:
    """Deterministically pair survival curves with risk-table rows when unambiguous."""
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


def _audit_single_curve(
    curve: LatticeCurve,
    panel: LatticePanel,
    *,
    n0: int | None,
    n0_source: str,
    risk_row: RiskRow | None,
    x_eps: float,
) -> list[dict[str, Any]]:
    """Run all three exact lattice tests on one survival curve."""
    findings: list[dict[str, Any]] = []

    sub_q = check_sub_quantum_steps(curve.drops, n0=n0, risk_row=risk_row, x_eps=x_eps)
    if sub_q is not None:
        sub_q["n0_source"] = n0_source
        findings.append(sub_q)

    dp_res = check_risk_set_dp_feasibility(curve.drops, n0=n0, risk_row=risk_row, x_eps=x_eps)
    if dp_res is not None:
        dp_res["n0_source"] = n0_source
        findings.append(dp_res)

    if risk_row is not None:
        cnt_res = check_interval_step_count_conservation(curve.drops, risk_row, x_eps=x_eps)
        if cnt_res is not None:
            findings.append(cnt_res)

    return findings


def audit_lattice_panels(
    panels: list[LatticePanel],
    *,
    file_name: str,
) -> list[dict[str, Any]]:
    """Run exact KM step quantization and risk-set lattice checks across panels."""
    hits: list[dict[str, Any]] = []

    for panel_idx, panel in enumerate(panels):
        if panel.is_cumulative_incidence:
            continue
        ctx_all = f"{panel.panel_text} {panel.caption_text}"
        if ADJUSTED_OR_MODEL_KM_RX.search(ctx_all):
            continue
        if DELAYED_ENTRY_RX.search(ctx_all):
            continue

        surv_curves = [c for c in panel.curves if not c.is_ascending and c.drops]
        if not surv_curves:
            continue

        # 0.5 pt in x-data units (x_cal.slope is data_units per pt) for tick boundary safety
        x_eps = max(1e-4, 0.5 * abs(panel.x_cal.slope))

        def _emit(
            curve: LatticeCurve,
            finding: dict[str, Any],
            extra: dict[str, Any] | None = None,
        ) -> None:
            subrule = finding["subrule"]
            ev: dict[str, Any] = {
                "check": subrule,
                "page": panel.page_num,
                "panel_index": panel_idx,
                "curve_label": curve.label,
                "curve_color": list(curve.color),
                "h_axis_pt": round(panel.h_axis_pt, 2),
                "delta_s": round(panel.delta_s, 6),
                "y_r2": round(panel.y_cal.r2, 6),
                "x_r2": round(panel.x_cal.r2, 6),
                **{k: v for k, v in finding.items() if k != "subrule"},
            }
            if extra:
                ev.update(extra)

            if subrule == "km_sub_quantum_step_impossibility":
                summary = (
                    f"KM sub-quantum step impossibility on p.{panel.page_num}"
                    f"{f' ({curve.label})' if curve.label else ''}: "
                    f"{finding['n_sub_quantum_drops']}/{finding['n_total_drops']} step drops "
                    f"strictly smaller than 1/N0 (N0={finding['n0']})"
                )
                score = 0.97
            elif subrule == "km_risk_set_dp_infeasible":
                summary = (
                    f"KM integer risk-set lattice infeasible on p.{panel.page_num}"
                    f"{f' ({curve.label})' if curve.label else ''}: "
                    f"0 feasible integer (d_j, r_j) trajectories across "
                    f"{finding['n_tested_drops']} drops (N0={finding['n0']})"
                )
                score = 0.96
            else:
                summary = (
                    f"KM interval step-count conservation violated on p.{panel.page_num} "
                    f"({finding['arm_label']}): {finding['distinct_step_drops']} distinct drops "
                    f"in ({finding['interval'][0]}, {finding['interval'][1]}] vs risk drop "
                    f"{finding['risk_drop']} ({finding['n_start']}->{finding['n_end']})"
                )
                score = 0.97

            fp = _fingerprint({"rule": RULE, "subrule": subrule, "file": file_name, "evidence": ev})
            hits.append(
                {
                    "module": MODULE,
                    "rule": RULE,
                    "subrule": subrule,
                    "tier": "high",
                    "score": score,
                    "file": file_name,
                    "summary": summary,
                    "evidence": ev,
                    "fingerprint": fp,
                }
            )

        # Path A: Risk table present
        if panel.risk_rows:
            matched = _match_lattice_curves_to_risk_rows(surv_curves, panel.risk_rows)
            if matched is not None:
                for curve, rr in matched:
                    for finding in _audit_single_curve(
                        curve,
                        panel,
                        n0=rr.counts[0] if rr.counts else None,
                        n0_source="risk_table",
                        risk_row=rr,
                        x_eps=x_eps,
                    ):
                        _emit(curve, finding, {"risk_times": rr.times, "n_at_risk": rr.counts})
            elif len(surv_curves) == len(panel.risk_rows) == 2:
                # Permutation-invariant check when 2 curves lack unambiguous legend matching
                for c_idx, curve in enumerate(surv_curves):
                    f0 = _audit_single_curve(
                        curve, panel, n0=panel.risk_rows[0].counts[0],
                        n0_source="risk_table_perm0", risk_row=panel.risk_rows[0], x_eps=x_eps,
                    )
                    f1 = _audit_single_curve(
                        curve, panel, n0=panel.risk_rows[1].counts[0],
                        n0_source="risk_table_perm1", risk_row=panel.risk_rows[1], x_eps=x_eps,
                    )
                    by_sub0 = {f["subrule"]: f for f in f0}
                    by_sub1 = {f["subrule"]: f for f in f1}
                    for sub in by_sub0.keys() & by_sub1.keys():
                        _emit(
                            curve,
                            by_sub0[sub],
                            {
                                "permutation_invariant": True,
                                "alt_pairing_finding": by_sub1[sub],
                            },
                        )
            continue

        # Path B: No risk table — parse n = K from curve legend / caption
        for curve in surv_curves:
            n0, src = _parse_n0_for_curve(curve, panel, len(surv_curves))
            if n0 is None:
                continue
            for finding in _audit_single_curve(
                curve, panel, n0=n0, n0_source=src, risk_row=None, x_eps=x_eps
            ):
                _emit(curve, finding)

    return hits


# =============================================================================
# PUBLIC ENTRY POINTS
# =============================================================================


def scan_pdf(
    pdf_path: Path | str,
    *,
    xml_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Scan a single PDF for KM vector step quantization & risk-set lattice impossibilities."""
    pp = Path(pdf_path)
    if not pp.is_file():
        return []

    xml_caps_by_num, xml_all_caps = _extract_xml_fig_captions(xml_paths or [])
    all_panels: list[LatticePanel] = []
    try:
        with pymupdf.open(pp) as doc:
            disable_struct_tree(doc)
            for idx in range(min(len(doc), MAX_PDF_PAGES)):
                page = doc[idx]
                if not page_stream_safe(page):
                    continue
                all_panels.extend(
                    _extract_lattice_panels_from_page(
                        page, idx + 1, xml_caps_by_num, xml_all_caps
                    )
                )
    except Exception:
        return []
    finally:
        shrink_store()

    if not all_panels:
        return []
    return audit_lattice_panels(all_panels, file_name=pp.name)


def scan_paper(
    files: Iterable[Path | str] | Path | str,
    *,
    xml: Path | str | Iterable[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Scan a paper's PDF files (with optional JATS XML caption context).

    Returns structured hit dicts with keys:
      ``module``, ``rule``, ``subrule``, ``tier``, ``score``, ``file``,
      ``summary``, ``evidence``, ``fingerprint``.
    """
    if isinstance(files, (str, Path)):
        file_paths = [Path(files)]
    else:
        file_paths = [Path(f) for f in files]

    xml_paths: list[Path] = []
    if xml is not None:
        if isinstance(xml, (str, Path)):
            xml_paths.append(Path(xml))
        else:
            xml_paths.extend(Path(x) for x in xml)
    for fp in file_paths:
        if fp.suffix.lower() in XML_EXTS and fp not in xml_paths:
            xml_paths.append(fp)

    hits: list[dict[str, Any]] = []
    seen_fp: set[str] = set()
    for fp in file_paths:
        if fp.suffix.lower() != ".pdf" or not fp.is_file():
            continue
        for h in scan_pdf(fp, xml_paths=xml_paths):
            if h["fingerprint"] not in seen_fp:
                seen_fp.add(h["fingerprint"])
                hits.append(h)
    return hits
