#!/usr/bin/env python3
"""High-Throughput batch_v3/sift_overlap Contact-Sheet Vision Triage Pipeline.

Queries untouched `batch_v3/sift_overlap` scanner hits from Postgres, applies
deterministic metadata and geometric pre-filters before downloading anything,
fetches only the target figure assets from s3://pmc-oa-opendata (with PMC/Springer
fallbacks and local disk caching), verifies pixel quality + SIFT-aligned ZNCC,
and packs surviving pairs into high-resolution 3x4 PNG contact sheets with a
companion manifest.json ready for cheap single-pass vision triage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import hashlib
import math
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import cv2
import numpy as np
import requests
from defusedxml import ElementTree as ET
from PIL import Image, ImageDraw, ImageFont
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.audit_db import connect

S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
OA_FCGI = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
SPRINGER_MEDIA = "https://media.springernature.com/full/springer-static/image/art%3A"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
ARTIFACT_NAME_RX = re.compile(
    r"(?:^|[_\-.])(?:table|tbl|toc|graphical[_\-]?abstract|logo|banner|cover|equation|eq\d+|scheme|sch\d+)(?:$|[_\-.0-9])",
    re.IGNORECASE,
)

# Pure methods/protocol/bioinformatics venues excluded by default in --journal prestigious
EXCLUDED_METHODS_JOURNALS: frozenset[str] = frozenset(
    {
        "nature methods",
        "nat methods",
        "nature protocols",
        "nat protoc",
        "nature biomedical engineering",
        "nat biomed eng",
        "bmc bioinformatics",
        "bioinformatics",
    }
)


def is_methods_journal(journal: str | None) -> bool:
    """Return True if `journal` is an excluded methods/protocol/bioinformatics venue."""
    norm = re.sub(r"\s+", " ", (journal or "").strip().lower()).rstrip(".")
    return norm in EXCLUDED_METHODS_JOURNALS

# Contact sheet visual layout constants
CELL_W = 820
CELL_H = 440
HEADER_H = 50
PANEL_PAD = 6
DIVIDER_W = 4
SHEET_PAD = 12
CELL_GAP = 10


def normalize_asset_name(name: str) -> str:
    """Strip leading numeric archive index prefix (e.g. '5-nihms316493f3.jpg' -> 'nihms316493f3.jpg')."""
    return re.sub(r"^\d+-", "", Path(str(name)).name)


TF_VARIANT_RX = re.compile(r"^(?P<stem>.+?)(?:_(?:oc|pb))?$", re.IGNORECASE)
ELIFE_RESPONSE_RX = re.compile(
    r"-sa\d+-fig|-resp-fig|author-response|decision-letter", re.IGNORECASE
)


def _tf_variant_key(name: str) -> tuple[str, str]:
    """(stem without Taylor & Francis _OC/_PB suffix, extension), lower-cased."""
    p = Path(normalize_asset_name(name))
    m = TF_VARIANT_RX.match(p.stem)
    return (m.group("stem") if m else p.stem).lower(), p.suffix.lower()


def is_tf_color_print_duplicate(name_a: str, name_b: str) -> bool:
    """Two different filenames that differ only by T&F _OC/_PB suffix or by file format."""
    a, b = normalize_asset_name(name_a), normalize_asset_name(name_b)
    if a.lower() == b.lower():
        return False
    return _tf_variant_key(a)[0] == _tf_variant_key(b)[0]


# Published correction / erratum / retraction notices re-print figures of the original paper.
CORRECTION_NOTICE_TITLE_SQL = (
    "COALESCE(p.title, g.title, '') !~* "
    "'^(Author |Publisher |Editorial )?(Correction|Erratum|Corrigendum|Retraction|Expression of Concern)\\y'"
)
GRAPHICAL_ABSTRACT_RX = re.compile(
    r"(?:^|[^a-z0-9])(?:figa(?:_html)?|(?:ga|fx|gra)\d*)(?:[^a-z0-9]|$)", re.IGNORECASE
)


def is_graphical_abstract(name: str) -> bool:
    """Graphical-abstract asset (Figa_HTML, ga1.jpg) that restates a main figure."""
    return bool(GRAPHICAL_ABSTRACT_RX.search(Path(normalize_asset_name(name)).stem))


def is_elife_response_figure(name: str) -> bool:
    """eLife author-response / decision-letter figure filename."""
    return bool(ELIFE_RESPONSE_RX.search(normalize_asset_name(name)))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_diagonal_mirror_self_match(
    matrix: Any,
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    *,
    scale: float,
    same_figure: bool,
    mode: str = "high_yield",
) -> bool:
    """Symmetric Hi-C / correlation matrix: same-figure pair whose homography is a pure
    transpose (reflection across +/-45 deg, scale ~1) AND whose boxes are mirror images
    across a common diagonal. Horizontal/vertical flips and rot90/rot180 never match.
    """
    if mode != "high_yield" or not same_figure:
        return False
    if not (0.9 <= scale <= 1.1):
        return False
    try:
        H = np.asarray(matrix, dtype=np.float64)
        if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-9:
            return False
        H = H / H[2, 2]
    except (TypeError, ValueError):
        return False
    l00, l01, l10, l11 = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
    if max(abs(l00), abs(l11)) > 0.1:
        return False
    if abs(abs(l01) - 1.0) > 0.1 or abs(abs(l10) - 1.0) > 0.1:
        return False
    if l01 * l10 <= 0.0:  # opposite signs => rot90, not a reflection
        return False
    xa, ya, wa, ha = box_a
    xb, yb, wb, hb = box_b
    tol = max(8.0, 0.1 * max(wa, ha, wb, hb))
    if abs(wa - hb) > tol or abs(ha - wb) > tol:
        return False
    if l01 > 0:  # reflection across y = x + c
        return abs((yb - xa) - (ya - xb)) <= tol
    # reflection across y = -x + c
    return abs((xa + yb + hb) - (ya + xb + wb)) <= tol


def short_fig_label(name: str, max_len: int = 22) -> str:
    """Compact human-readable figure identifier for contact-sheet headers."""
    stem = Path(normalize_asset_name(name)).stem
    # Try to extract concise fig tag if present (e.g. Fig3, f0003, gr1, g002)
    m = re.search(r"(?:^|[_\-.])(s?fig(?:ure)?[_\-]?\d+[a-z]?|f0*\d+[a-z]?|gr\d+|g0*\d+)(?:$|[_\-.])", stem, re.IGNORECASE)
    if m:
        label = m.group(1)
        if len(label) <= max_len:
            return label
    if len(stem) <= max_len:
        return stem
    return stem[: max_len - 1] + "…"


def parse_box(raw: Any) -> tuple[int, int, int, int] | None:
    """Parse [x, y, w, h] into an integer 4-tuple, or None if invalid."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x, y, w, h = (int(round(float(v))) for v in raw)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        return None
    return (x, y, w, h)


def box_iou_and_overlap(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Return (IoU, intersection / min_area) for two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    iou = inter / float(union) if union > 0 else 0.0
    min_area = min(area_a, area_b)
    overlap_min = inter / float(min_area) if min_area > 0 else 0.0
    return iou, overlap_min


def homography_metrics(
    matrix: Any,
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> dict[str, float] | None:
    """Validate 3x3 homography mapping panel B -> panel A and return geometric metrics."""
    try:
        H = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    if abs(H[2, 2]) < 1e-9:
        return None
    H = H / H[2, 2]

    # Reject severe projective distortion (common in collinear axis/text false matches)
    if abs(H[2, 0]) > 0.005 or abs(H[2, 1]) > 0.005:
        return None

    lin = H[:2, :2]
    det = float(lin[0, 0] * lin[1, 1] - lin[0, 1] * lin[1, 0])
    if abs(det) < 0.08 or abs(det) > 12.0:
        return None

    sx = math.hypot(float(lin[0, 0]), float(lin[1, 0]))
    sy = math.hypot(float(lin[0, 1]), float(lin[1, 1]))
    if min(sx, sy) < 0.25 or max(sx, sy) > 4.0:
        return None
    aniso = max(sx, sy) / max(min(sx, sy), 1e-9)
    if aniso > 1.85:
        return None

    aw, ah = float(box_a[2]), float(box_a[3])
    bw, bh = float(box_b[2]), float(box_b[3])
    corners_a = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]])
    corners_b = np.float32([[[0, 0], [bw, 0], [bw, bh], [0, bh]]])
    projected = cv2.perspectiveTransform(corners_b, H)[0]
    if not np.all(np.isfinite(projected)) or not cv2.isContourConvex(projected):
        return None
    overlap_area = max(0.0, float(cv2.intersectConvexConvex(corners_a, projected)[0]))
    min_area = min(aw * ah, bw * bh)
    overlap_frac = overlap_area / min_area if min_area > 0 else 0.0

    shift = float(max(abs(H[0, 2]), abs(H[1, 2])))
    rotation = abs(math.degrees(math.atan2(float(lin[1, 0]), float(lin[0, 0]))))
    if rotation > 180.0:
        rotation = 360.0 - rotation

    scale = math.sqrt(sx * sy)
    center_b = np.float32([[[0.5 * bw, 0.5 * bh]]])
    proj_center_b = cv2.perspectiveTransform(center_b, H)[0, 0]
    center_dx = abs(float(proj_center_b[0]) - 0.5 * aw)
    center_dy = abs(float(proj_center_b[1]) - 0.5 * ah)
    shift_frac = max(
        center_dx / max(1.0, min(aw, bw)),
        center_dy / max(1.0, min(ah, bh)),
    )
    cov_a = overlap_area / max(1.0, aw * ah)
    cov_b = (overlap_area / max(abs(det), 1e-9)) / max(1.0, bw * bh)
    min_cov = min(cov_a, cov_b)

    return {
        "det": det,
        "scale_x": sx,
        "scale_y": sy,
        "scale": scale,
        "aniso": aniso,
        "overlap_area": overlap_area,
        "overlap_frac": overlap_frac,
        "min_cov": min_cov,
        "shift": shift,
        "shift_frac": shift_frac,
        "rotation": rotation,
    }


def is_rotated_or_mirrored(mirror: bool, det: float, rotation: float) -> bool:
    """Return True if the pair is mirrored/flipped or rotated by >= 8 degrees."""
    return bool(mirror) or (float(det) < 0.0) or (abs(float(rotation)) >= 8.0)


def high_yield_rank_tier(
    *,
    same_figure: bool,
    rotated_or_mirrored: bool,
    is_non_dark: bool | None = None,
) -> int:
    """Priority tier for high_yield mode (higher is better):
      5: cross-figure + rotated/mirrored (|angle| >= 8 deg or flipped)
      4: cross-figure any
      3: same-figure rotated/mirrored
      2: brightfield / non-dark same-figure
      1: remaining fluorescence (with substantial internal FOV shift)
    """
    if not same_figure:
        return 5 if rotated_or_mirrored else 4
    if rotated_or_mirrored:
        return 3
    if is_non_dark:
        return 2
    return 1


def _is_same_row_or_col(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
    *,
    fig_width: int | None = None,
    fig_height: int | None = None,
) -> tuple[bool, bool]:
    """Return (same_row, same_col) using center alignment or projection-interval overlap."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    min_w = float(max(1, min(aw, bw)))
    min_h = float(max(1, min(ah, bh)))

    y_overlap = max(0, min(ay + ah, by + bh) - max(ay, by))
    acy = ay + 0.5 * ah
    bcy = by + 0.5 * bh
    same_row = (
        (y_overlap / min_h) >= 0.50
        or abs(acy - bcy) <= 0.35 * min_h
        or (fig_height is not None and fig_height > 0 and abs(ay - by) <= 0.05 * float(fig_height))
    )

    x_overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    acx = ax + 0.5 * aw
    bcx = bx + 0.5 * bw
    same_col = (
        (x_overlap / min_w) >= 0.50
        or abs(acx - bcx) <= 0.35 * min_w
        or (fig_width is not None and fig_width > 0 and abs(ax - bx) <= 0.05 * float(fig_width))
    )
    return same_row, same_col


def detect_zoom_inset(
    *,
    same_figure: bool,
    rotation: float,
    det: float,
    mirror: bool = False,
    scale: float,
    overlap_frac: float,
    min_cov: float | None = None,
    box_a: tuple[int, int, int, int] | None = None,
    box_b: tuple[int, int, int, int] | None = None,
    fig_width: int | None = None,
    fig_height: int | None = None,
    allow_zoom_insets: bool = False,
    mode: str = "high_yield",
) -> tuple[bool, str]:
    """Reject disclosed same-figure ~2x-4x zoom insets in high_yield mode.

    Requires unrotated (|angle| < 5 deg), non-flipped, clear magnification
    (scale >= 1.80 or scale <= 0.55), low-to-moderate overlap (<= 0.35),
    and adjacent row/column placement when boxes are available.
    """
    if mode != "high_yield" or allow_zoom_insets:
        return False, "ok"
    if not same_figure:
        return False, "ok"
    if mirror or det <= 0.0 or abs(rotation) >= 5.0:
        return False, "ok"
    if not (scale >= 1.80 or scale <= 0.55):
        return False, "ok"
    eff_overlap = min(overlap_frac, min_cov) if min_cov is not None else overlap_frac
    if eff_overlap > 0.35:
        return False, "ok"
    if box_a is not None and box_b is not None:
        same_row, same_col = _is_same_row_or_col(
            box_a, box_b, fig_width=fig_width, fig_height=fig_height
        )
        if not (same_row or same_col):
            return False, "ok"
    return True, "zoom_inset"


def prefilter_pair(
    pair: dict[str, Any],
    *,
    min_inliers: int = 25,
    min_score: float = 0.70,
    hit_score: float = 0.95,
    min_box_side: int = 48,
    min_box_area: int = 4800,
    mode: str = "high_yield",
    allow_zoom_insets: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Deterministic metadata & geometry pre-filter before downloading any image.

    Returns (passed, reason, enriched_metrics).
    """
    if hit_score < min_score:
        return False, "low_hit_score", {}

    a = pair.get("a")
    b = pair.get("b")
    if (
        not isinstance(a, (list, tuple))
        or len(a) != 2
        or not isinstance(b, (list, tuple))
        or len(b) != 2
    ):
        return False, "malformed_ab", {}

    file_a, raw_box_a = str(a[0]), a[1]
    file_b, raw_box_b = str(b[0]), b[1]
    box_a = parse_box(raw_box_a)
    box_b = parse_box(raw_box_b)
    if box_a is None or box_b is None:
        return False, "malformed_box", {}

    try:
        inliers = int(pair.get("inliers", 0))
        stored_zncc = float(pair.get("zncc", 0.0))
        stored_null = float(pair.get("null", 0.0))
    except (TypeError, ValueError):
        return False, "malformed_metrics", {}

    if inliers < min_inliers:
        return False, "low_inliers", {}

    if stored_zncc < 0.65:
        return False, "low_stored_zncc", {}
    if stored_null > 0.35 or (stored_zncc - stored_null) < 0.35:
        return False, "high_null_periodic", {}

    # Reject tiny boxes or extreme thin-strip boxes (axes, scale bars, text lines, legends)
    for _, _, w, h in (box_a, box_b):
        if min(w, h) < min_box_side or (w * h) < min_box_area:
            return False, "tiny_box", {}
        aspect = max(w / float(h), h / float(w))
        if aspect > 5.0:
            return False, "extreme_aspect_ratio", {}

    asset_a = normalize_asset_name(file_a)
    asset_b = normalize_asset_name(file_b)
    same_figure = asset_a == asset_b

    # eLife author-response / decision-letter figures embed cropped copies of main figures
    if is_elife_response_figure(asset_a) or is_elife_response_figure(asset_b):
        return False, "elife_author_response", {}

    # Graphical abstracts recycle panels of a main figure
    if not same_figure and (is_graphical_abstract(asset_a) or is_graphical_abstract(asset_b)):
        return False, "graphical_abstract", {}

    # Taylor & Francis colour (_OC) vs print-grayscale (_PB) duplicates / same stem in other format
    if not same_figure and is_tf_color_print_duplicate(asset_a, asset_b):
        return False, "tf_color_print_duplicate", {}

    # Reject obvious non-experimental figure filenames (tables, TOC icons, logos, schemes)
    if ARTIFACT_NAME_RX.search(asset_a) and ARTIFACT_NAME_RX.search(asset_b):
        return False, "artifact_filename", {}

    # Same-figure self-overlap / identical-box / same-panel check
    if same_figure:
        iou, overlap_min = box_iou_and_overlap(box_a, box_b)
        if iou > 0.15 or overlap_min > 0.25:
            return False, "self_overlap", {}
        if (
            abs(box_a[0] - box_b[0]) < 10
            and abs(box_a[1] - box_b[1]) < 10
            and abs(box_a[2] - box_b[2]) < 10
            and abs(box_a[3] - box_b[3]) < 10
        ):
            return False, "identical_box", {}

    geom = homography_metrics(pair.get("matrix"), box_a, box_b)
    if geom is None:
        return False, "bad_homography", {}
    if geom["overlap_area"] < 1600.0 or geom["overlap_frac"] < 0.10:
        return False, "low_homography_overlap", {}

    if detect_diagonal_mirror_self_match(
        pair.get("matrix"),
        box_a,
        box_b,
        scale=geom["scale"],
        same_figure=same_figure,
        mode=mode,
    ):
        return False, "diagonal_mirror_self_match", {}

    channels = pair.get("channels") or ["lightness", "lightness"]
    mirror = bool(pair.get("mirror", False))

    # Reject obvious same-figure fluorescence channel-merge registration slots
    if (
        same_figure
        and isinstance(channels, (list, tuple))
        and len(channels) == 2
        and channels[0] != channels[1]
        and not mirror
        and geom["rotation"] < 3.0
        and geom["shift"] <= 5.0
        and abs(box_a[2] - box_b[2]) <= 4
        and abs(box_a[3] - box_b[3]) <= 4
        and (abs(box_a[0] - box_b[0]) <= 12 or abs(box_a[1] - box_b[1]) <= 12)
    ):
        return False, "channel_merge_grid", {}

    # Reject disclosed same-figure ~2x-4x zoom insets in high_yield mode
    is_zoom_fp, zoom_reason = detect_zoom_inset(
        same_figure=same_figure,
        rotation=geom["rotation"],
        det=geom["det"],
        mirror=mirror,
        scale=geom["scale"],
        overlap_frac=geom["overlap_frac"],
        min_cov=geom["min_cov"],
        box_a=box_a,
        box_b=box_b,
        allow_zoom_insets=allow_zoom_insets,
        mode=mode,
    )
    if is_zoom_fp:
        return False, zoom_reason, {}

    # Compute priority score favoring cross-figure, mirror/rotation/partial-overlap, high inliers, large area
    rotated_or_mirrored = is_rotated_or_mirrored(mirror, geom["det"], geom["rotation"])
    is_transformed = (
        mirror
        or (geom["det"] < 0.0)
        or (geom["rotation"] > 5.0)
        or (geom["overlap_frac"] < 0.85)
    )
    margin = max(0.0, stored_zncc - stored_null)
    min_area = float(min(box_a[2] * box_a[3], box_b[2] * box_b[3]))
    priority = margin * math.log1p(inliers) * math.log1p(geom["overlap_area"])
    if mode == "high_yield":
        if not same_figure:
            priority *= 2.50
        if mirror or geom["det"] < 0.0:
            priority *= 2.00
        if geom["rotation"] >= 8.0:
            priority *= 1.80
        elif geom["rotation"] > 5.0:
            priority *= 1.35
        if geom["overlap_frac"] < 0.85:
            priority *= 1.45
        if min_area >= 25000.0:
            priority *= 1.10
    else:
        if not same_figure:
            priority *= 1.45
        if mirror:
            priority *= 1.25
        if geom["rotation"] >= 10.0:
            priority *= 1.15
        if min_area >= 25000.0:
            priority *= 1.10

    return True, "ok", {
        "file_a": file_a,
        "file_b": file_b,
        "asset_a": asset_a,
        "asset_b": asset_b,
        "box_a": box_a,
        "box_b": box_b,
        "same_figure": same_figure,
        "inliers": inliers,
        "stored_zncc": stored_zncc,
        "stored_null": stored_null,
        "mirror": mirror,
        "rotated_or_mirrored": rotated_or_mirrored,
        "is_transformed": is_transformed,
        "channels": list(channels) if isinstance(channels, (list, tuple)) else ["lightness", "lightness"],
        "matrix": pair.get("matrix"),
        "priority": round(priority, 4),
        **geom,
    }


def select_best_pair(
    evidence_json: dict[str, Any],
    *,
    min_inliers: int = 25,
    min_score: float = 0.70,
    hit_score: float = 0.95,
    mode: str = "high_yield",
    allow_zoom_insets: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Evaluate top-level hit + any `other_examples`, returning the highest-priority passing pair."""
    if not isinstance(evidence_json, dict):
        return None, "missing_evidence"

    candidates = [evidence_json]
    others = evidence_json.get("other_examples")
    if isinstance(others, list):
        candidates.extend(o for o in others if isinstance(o, dict))

    best: dict[str, Any] | None = None
    first_reason = "no_candidates"
    for idx, cand in enumerate(candidates):
        ok, reason, info = prefilter_pair(
            cand,
            min_inliers=min_inliers,
            min_score=min_score,
            hit_score=hit_score,
            mode=mode,
            allow_zoom_insets=allow_zoom_insets,
        )
        if not ok:
            if idx == 0:
                first_reason = reason
            continue
        if best is None or info["priority"] > best["priority"]:
            best = info

    if best is None:
        return None, first_reason
    return best, "ok"


def query_candidates(
    conn: Any,
    *,
    journal: str = "prestigious",
    min_inliers: int = 25,
    min_score: float = 0.70,
    max_fetch: int = 300,
    include_methods: bool = False,
    mode: str = "high_yield",
    skip_corrected: bool = False,
    min_citations: int = 0,
) -> list[dict[str, Any]]:
    """Query untouched batch_v3/sift_overlap hits from Postgres (max 1 hit per paper)."""
    journal_clause = ""
    extra_params: list[Any] = []
    if journal == "prestigious":
        journal_clause = (
            "AND LOWER(COALESCE(p.journal_canonical, g.journal, '')) NOT LIKE '%%plos one%%'"
        )
        if not include_methods:
            excluded = sorted(EXCLUDED_METHODS_JOURNALS)
            placeholders = ", ".join(["%s"] * len(excluded))
            journal_clause += (
                f"\n              AND LOWER(TRIM(TRAILING '.' FROM COALESCE(p.journal_canonical, g.journal, '')))"
                f" NOT IN ({placeholders})"
            )
            extra_params.extend(excluded)
    elif journal == "plos_one":
        journal_clause = (
            "AND LOWER(COALESCE(p.journal_canonical, g.journal, '')) LIKE '%%plos one%%'"
        )
    elif journal != "all":
        raise ValueError(f"Unsupported --journal value: {journal!r}")

    journal_clause += f"\n              AND {CORRECTION_NOTICE_TITLE_SQL}"
    journal_clause += "\n              AND NOT COALESCE(p.is_retracted, false)"

    if skip_corrected:
        journal_clause += "\n              AND NOT COALESCE(p.has_correction, false)"

    cite_params: list[Any] = []
    if min_citations > 0:
        journal_clause += "\n              AND COALESCE(p.citations, g.citations, 0) >= %s"
        cite_params.append(int(min_citations))

    if mode == "high_yield":
        rot_or_mirror_sql = """(
            COALESCE((evidence_json->>'mirror')::boolean, false)
            OR (
                jsonb_typeof(evidence_json->'matrix') = 'array'
                AND jsonb_array_length(evidence_json->'matrix') = 3
                AND jsonb_typeof(evidence_json->'matrix'->0) = 'array'
                AND jsonb_typeof(evidence_json->'matrix'->1) = 'array'
                AND (
                    (
                        (evidence_json#>>'{matrix,0,0}')::double precision
                        * (evidence_json#>>'{matrix,1,1}')::double precision
                        - (evidence_json#>>'{matrix,0,1}')::double precision
                        * (evidence_json#>>'{matrix,1,0}')::double precision
                    ) < 0.0
                    OR ABS(ATAN2(
                        (evidence_json#>>'{matrix,1,0}')::double precision,
                        (evidence_json#>>'{matrix,0,0}')::double precision
                    )) >= 0.13962634
                )
            )
        )"""
        outer_order = f"""
            (
                (evidence_json#>>'{{a,0}}' <> evidence_json#>>'{{b,0}}')
                AND {rot_or_mirror_sql}
            ) DESC,
            (evidence_json#>>'{{a,0}}' <> evidence_json#>>'{{b,0}}') DESC,
            {rot_or_mirror_sql} DESC,
            citations DESC NULLS LAST,
            COALESCE((evidence_json->>'inliers')::int, 0) DESC,
            hit_id ASC
        """
    else:
        outer_order = """
            citations DESC NULLS LAST,
            (evidence_json#>>'{a,0}' <> evidence_json#>>'{b,0}') DESC,
            COALESCE((evidence_json->>'inliers')::int, 0) DESC,
            hit_id ASC
        """

    sql = f"""
        WITH per_paper AS (
            SELECT DISTINCT ON (sh.paper_id)
                sh.id AS hit_id,
                sh.paper_id,
                sh.score,
                sh.evidence_json,
                sh.source_metadata,
                COALESCE(p.doi, g.doi) AS doi,
                COALESCE(p.journal_canonical, g.journal, '') AS journal,
                COALESCE(p.year, g.year) AS year,
                COALESCE(p.citations, g.citations, 0) AS citations,
                g.s3_key,
                g.ftp_path
            FROM scanner_hits sh
            JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
            LEFT JOIN papers p ON p.pmcid = sh.paper_id
            WHERE sh.scanner_name = 'batch_v3/sift_overlap'
              AND sh.status = 'new'
              AND sh.score >= %s
              AND (
                  COALESCE((sh.evidence_json->>'inliers')::int, 0) >= %s
                  OR sh.evidence_json ? 'other_examples'
              )
              AND NOT EXISTS (
                  SELECT 1 FROM findings f
                  WHERE f.paper_id = sh.paper_id
                    AND f.effective_verdict = 'confirmed'
              )
              AND NOT EXISTS (
                  SELECT 1 FROM scanner_hits sh2
                  WHERE sh2.paper_id = sh.paper_id
                    AND sh2.status = 'promoted'
              )
              {journal_clause}
            ORDER BY
                sh.paper_id,
                sh.score DESC,
                COALESCE((sh.evidence_json->>'inliers')::int, 0) DESC,
                sh.id ASC
        )
        SELECT *
        FROM per_paper
        ORDER BY
            {outer_order}
        LIMIT %s
    """
    with conn.cursor() as cur:
        cur.execute(sql, (min_score, min_inliers, *extra_params, *cite_params, max_fetch))
        return list(cur.fetchall())


def make_http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "ScienceAuditSiftContactSheet/1.0"})
    adapter = HTTPAdapter(
        max_retries=Retry(
            total=2,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
        ),
        pool_connections=16,
        pool_maxsize=16,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _download_url_to_file(session: requests.Session, url: str, dest: Path, max_bytes: int = 80 << 20) -> bool:
    tmp = dest.with_suffix(dest.suffix + f".tmp.{id(dest)}")
    try:
        with session.get(url, stream=True, timeout=(6, 25)) as resp:
            if resp.status_code != 200:
                return False
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return False
            written = 0
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        tmp.unlink(missing_ok=True)
                        return False
                    out.write(chunk)
        if written == 0:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def _render_pdf_first_page(pdf_path: Path, out_png: Path) -> Path | None:
    """Render first page of a PDF figure to PNG if pdftoppm is available."""
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        return None
    prefix = out_png.with_suffix("")
    try:
        subprocess.run(
            [pdftoppm, "-png", "-r", "150", "-f", "1", "-l", "1", "-singlefile", str(pdf_path), str(prefix)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        rendered = prefix.with_suffix(".png")
        return rendered if rendered.is_file() else None
    except Exception:
        return None


def fetch_paper_assets(
    paper_id: str,
    needed_assets: set[str],
    *,
    s3_key: str | None = None,
    doi: str | None = None,
    ftp_path: str | None = None,
    cache_dir: Path = Path("/tmp/sift_sheets/cache"),
    session: requests.Session | None = None,
) -> dict[str, Path]:
    """Fetch only the needed figure assets for `paper_id`, using local disk cache.

    Priority order:
      1. Local cache (<cache_dir>/<paper_id>/<asset>)
      2. Direct S3 GET using s3_key prefix (<S3_BASE>/<prefix>/<asset>)
      3. S3 ListObjectsV2 under <paper_id>. -> download only matching files
      4. Springer Nature media fallback (for 10.1038/ 10.1007/ 10.1186/ DOIs)
      5. PMC OA FTP .tar.gz fallback -> extract only matching files
    """
    sess = session or make_http_session()
    paper_cache = cache_dir / paper_id
    paper_cache.mkdir(parents=True, exist_ok=True)

    found: dict[str, Path] = {}
    missing: set[str] = set()
    for asset in needed_assets:
        cached = paper_cache / asset
        if cached.is_file() and cached.stat().st_size > 0:
            found[asset] = cached
        else:
            missing.add(asset)

    if not missing:
        return found

    # Strategy 1: Direct S3 GET from s3_key prefix
    if s3_key and "/" in s3_key and not s3_key.endswith((".tar.gz", ".tgz")):
        prefix = s3_key.split("/", 1)[0]
        for asset in list(missing):
            url = S3_BASE + quote(f"{prefix}/{asset}")
            dest = paper_cache / asset
            if _download_url_to_file(sess, url, dest):
                found[asset] = dest
                missing.discard(asset)

    if not missing:
        return found

    # Strategy 2: S3 ListObjectsV2 for <paper_id>. (handles missing s3_key or different version/subdir)
    try:
        params: dict[str, Any] = {"list-type": 2, "prefix": f"{paper_id}."}
        versions: dict[int, list[str]] = {}
        while True:
            resp = sess.get(S3_BASE, params=params, timeout=15)
            if resp.status_code != 200:
                break
            root = ET.fromstring(resp.content)
            for item in root.findall("{*}Contents"):
                k = item.findtext("{*}Key") or ""
                m = re.match(re.escape(paper_id) + r"\.(\d+)/", k)
                if m:
                    versions.setdefault(int(m.group(1)), []).append(k)
            token = root.findtext("{*}NextContinuationToken")
            if not token:
                break
            params["continuation-token"] = token
        if versions:
            latest_keys = versions[max(versions)]
            by_name = {Path(k).name: k for k in latest_keys}
            by_lower = {Path(k).name.lower(): k for k in latest_keys}
            for asset in list(missing):
                key = by_name.get(asset) or by_lower.get(asset.lower())
                if key:
                    dest = paper_cache / asset
                    if _download_url_to_file(sess, S3_BASE + quote(key), dest):
                        found[asset] = dest
                        missing.discard(asset)
    except Exception:
        pass

    if not missing:
        return found

    # Strategy 3: Springer Nature direct media fallback
    if doi and any(doi.startswith(pfx) for pfx in ("10.1038/", "10.1007/", "10.1186/")):
        doi_enc = quote(doi, safe="")
        for asset in list(missing):
            # Springer serves both .png and .jpg under springer-static
            candidates = [asset]
            if asset.lower().endswith(".jpg"):
                candidates.append(asset[:-4] + ".png")
            for cand_name in candidates:
                url = f"{SPRINGER_MEDIA}{doi_enc}/{quote(cand_name)}"
                dest = paper_cache / asset
                if _download_url_to_file(sess, url, dest):
                    found[asset] = dest
                    missing.discard(asset)
                    break

    if not missing:
        return found

    # Strategy 4: PMC OA FTP tar.gz fallback (extract only needed files)
    try:
        path = urlparse(ftp_path or "").path.lstrip("/")
        if not path:
            resp = sess.get(OA_FCGI, params={"id": paper_id}, timeout=15)
            if resp.status_code == 200:
                link = ET.fromstring(resp.content).find(".//link[@format='tgz']")
                if link is not None:
                    path = urlparse(link.attrib["href"]).path.lstrip("/")
        if path:
            tgz_url = (
                "https://ftp.ncbi.nlm.nih.gov/"
                + ("" if path.startswith("pub/") else "pub/pmc/")
                + quote(path)
            )
            with tempfile.TemporaryDirectory() as tmp:
                tgz_path = Path(tmp) / "article.tgz"
                if _download_url_to_file(sess, tgz_url, tgz_path, max_bytes=120 << 20):
                    missing_lower = {m.lower(): m for m in missing}
                    with tarfile.open(tgz_path, "r:gz") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            bname = Path(member.name).name
                            target_asset = missing_lower.get(bname.lower())
                            if not target_asset:
                                continue
                            src = tf.extractfile(member)
                            if src is None:
                                continue
                            dest = paper_cache / target_asset
                            dest.write_bytes(src.read())
                            found[target_asset] = dest
                            missing.discard(target_asset)
                            if not missing:
                                break
    except Exception:
        pass

    return found


def load_image_bgr(path: Path) -> np.ndarray | None:
    """Load an image (or first page of a PDF) into OpenCV BGR format."""
    if path.suffix.lower() == ".pdf":
        rendered = _render_pdf_first_page(path, path.with_suffix(".page1.png"))
        if rendered is None:
            return None
        path = rendered
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    # Fallback via Pillow (handles CMYK JPEGs, unusual TIFFs, WebP)
    try:
        with Image.open(path) as pil_im:
            rgb = pil_im.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def extract_crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Safely extract (x, y, w, h) crop from BGR image, allowing minor 2px boundary clamp."""
    ih, iw = image.shape[:2]
    x, y, w, h = box
    if x >= iw or y >= ih or x + w <= 0 or y + h <= 0:
        return None
    # Reject wildly out-of-bounds coordinates (indicates mismatched figure resolution)
    if x + w > iw + max(6, int(0.05 * iw)) or y + h > ih + max(6, int(0.05 * ih)):
        return None
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(iw, x + w)
    y2 = min(ih, y + h)
    if (x2 - x1) < 24 or (y2 - y1) < 24:
        return None
    return image[y1:y2, x1:x2].copy()


def check_crop_quality(crop: np.ndarray) -> tuple[bool, str]:
    """Reject degenerate flat/blank crops and obvious text/table/bar-chart/axis line-art."""
    if crop is None or crop.size == 0:
        return False, "empty_crop"
    h, w = crop.shape[:2]
    if min(h, w) < 24:
        return False, "tiny_crop"

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    std = float(gray.std())
    p2, p98 = np.percentile(gray, [2, 98])
    if std < 8.0 or (p98 - p2) < 20.0:
        return False, "flat_crop"

    near_white = float((gray > 245).mean())
    near_black = float((gray < 10).mean())
    if near_white > 0.96 or near_black > 0.96:
        return False, "blank_crop"

    # Text / table / line-chart / axis artifact detector:
    # Pure white background + bimodal sharp ink with very few midtones (unlike gels/H&E/microscopy)
    bright_bg = float((gray > 235).mean())
    midtones = float(((gray >= 70) & (gray <= 220)).mean())
    if bright_bg > 0.78 and midtones < 0.06:
        # Check for text-like glyph connected components or long thin axis lines
        ink = (gray < 170).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if n_labels > 1:
            comp = stats[1:]
            # Text glyphs: small, regular height
            glyphs = comp[(comp[:, 4] >= 4) & (comp[:, 3] >= 3) & (comp[:, 2] <= 2.2 * comp[:, 3])]
            if len(glyphs) >= 8:
                med_h = float(np.median(glyphs[:, 3]))
                regular = glyphs[np.abs(glyphs[:, 3] - med_h) <= 0.45 * med_h]
                if len(regular) >= 8 and regular[:, 4].sum() >= 0.30 * max(1, int(ink.sum())):
                    return False, "text_panel"
            # Axis / table rules: long thin horizontal or vertical strokes
            thin_h = comp[(comp[:, 2] >= 0.45 * w) & (comp[:, 3] <= max(4, int(0.03 * h)))]
            thin_v = comp[(comp[:, 3] >= 0.45 * h) & (comp[:, 2] <= max(4, int(0.03 * w)))]
            if (len(thin_h) + len(thin_v)) >= 2:
                return False, "chart_or_table_lines"
        # Even without detected glyphs, >88% pure white with <3% midtones is sparse line-art
        if bright_bg > 0.88 and midtones < 0.03:
            return False, "sparse_line_art"

    return True, "ok"


def _active_color_channels(crop: np.ndarray) -> tuple[set[str], bool]:
    """Return (active_channels, is_pure_grayscale) for a BGR crop.

    A channel c in {'B', 'G', 'R'} is active if >1.5% of pixels exceed 25,
    or if mean(c) > 8 and p95(c) > 35. `is_pure_grayscale` is True when
    foreground pixels (max channel > 25) have mean(|R-G|) < 8 and mean(|G-B|) < 8.
    """
    b = crop[:, :, 0]
    g = crop[:, :, 1]
    r = crop[:, :, 2]

    active: set[str] = set()
    for name, ch in (("B", b), ("G", g), ("R", r)):
        frac_gt_25 = float((ch > 25).mean())
        mean_c = float(ch.mean())
        p95_c = float(np.percentile(ch, 95))
        if frac_gt_25 > 0.015 or (mean_c > 8.0 and p95_c > 35.0):
            active.add(name)

    fg_mask = np.max(crop, axis=2) > 25
    if int(fg_mask.sum()) >= 20:
        r_fg = r[fg_mask].astype(np.float32)
        g_fg = g[fg_mask].astype(np.float32)
        b_fg = b[fg_mask].astype(np.float32)
    else:
        r_fg = r.astype(np.float32)
        g_fg = g.astype(np.float32)
        b_fg = b.astype(np.float32)

    is_gray = (
        float(np.mean(np.abs(r_fg - g_fg))) < 8.0
        and float(np.mean(np.abs(g_fg - b_fg))) < 8.0
    )
    return active, is_gray


def _is_dark_fluorescence(crop: np.ndarray) -> bool:
    """Return True if crop has the dark background typical of fluorescence microscopy."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    if med < 40.0:
        return True
    dark_frac = float((gray < 50).mean())
    return med < 50.0 and dark_frac >= 0.55


def _best_channel_zncc(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
    """Compute max exact-framing (0-shift) ZNCC across grayscale and B/G/R channels."""
    if crop_a.shape[:2] != crop_b.shape[:2]:
        crop_b = cv2.resize(
            crop_b, (crop_a.shape[1], crop_a.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    ga = cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY)
    best = _zncc_1d(ga.ravel(), gb.ravel())
    for c in range(3):
        z = _zncc_1d(crop_a[:, :, c].ravel(), crop_b[:, :, c].ravel())
        if z > best:
            best = z
    return best


def _is_channel_subset_pair(crop_a: np.ndarray, crop_b: np.ndarray) -> bool:
    """Return True if one crop is monochrome/subset-channel of the other multi-channel crop."""
    active_a, is_gray_a = _active_color_channels(crop_a)
    active_b, is_gray_b = _active_color_channels(crop_b)

    mono_a = is_gray_a or len(active_a) == 1
    mono_b = is_gray_b or len(active_b) == 1
    multi_color_a = (not is_gray_a) and len(active_a) >= 2
    multi_color_b = (not is_gray_b) and len(active_b) >= 2

    if (mono_a and multi_color_b) or (mono_b and multi_color_a):
        return True
    if (1 <= len(active_a) <= 2 and active_a < active_b) or (
        1 <= len(active_b) <= 2 and active_b < active_a
    ):
        return True
    return False


def _detect_split_panel_merge(crop_a: np.ndarray, crop_b: np.ndarray) -> bool:
    """Detect when one dark-background fluorescence crop spans ~2 stacked or side-by-side
    subpanels while the other is a single subpanel matching one half at ~0 shift.
    """
    ah, aw = crop_a.shape[:2]
    bh, bw = crop_b.shape[:2]
    if min(ah, aw, bh, bw) < 24:
        return False

    w_ratio = max(aw / float(bw), bw / float(aw))
    h_ratio = max(ah / float(bh), bh / float(ah))

    halves: list[np.ndarray] = []
    single: np.ndarray | None = None

    if w_ratio >= 1.65 and 0.80 <= (ah / float(bh)) <= 1.25:
        double, single = (crop_a, crop_b) if aw > bw else (crop_b, crop_a)
        dw = double.shape[1]
        sw = min(single.shape[1], dw)
        if sw >= 24:
            halves = [double[:, :sw], double[:, max(0, dw - sw) :]]
    elif h_ratio >= 1.65 and 0.80 <= (aw / float(bw)) <= 1.25:
        double, single = (crop_a, crop_b) if ah > bh else (crop_b, crop_a)
        dh = double.shape[0]
        sh = min(single.shape[0], dh)
        if sh >= 24:
            halves = [double[:sh, :], double[max(0, dh - sh) :, :]]

    if not halves or single is None:
        return False

    for half in halves:
        zncc_half = _best_channel_zncc(half, single)
        if zncc_half >= 0.65:
            return True
        if zncc_half >= 0.45 and _is_channel_subset_pair(half, single):
            return True
    return False


def _compute_shift_frac(
    matrix: Any | None,
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    shift_frac: float | None = None,
) -> float | None:
    """Compute normalized center-to-center internal FOV shift fraction from homography."""
    if shift_frac is not None:
        return float(shift_frac)
    if matrix is None:
        return None
    try:
        H = np.asarray(matrix, dtype=np.float64)
        if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-9:
            return None
        H = H / H[2, 2]
        ah, aw = float(crop_a.shape[0]), float(crop_a.shape[1])
        bh, bw = float(crop_b.shape[0]), float(crop_b.shape[1])
        center_b = np.float32([[[0.5 * bw, 0.5 * bh]]])
        proj = cv2.perspectiveTransform(center_b, H)[0, 0]
        dx = abs(float(proj[0]) - 0.5 * aw)
        dy = abs(float(proj[1]) - 0.5 * ah)
        return max(dx / max(1.0, min(aw, bw)), dy / max(1.0, min(ah, bh)))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# V3.3: sparse-channel same-field split filter, corner-label inlier guard
# ---------------------------------------------------------------------------

SPARSE_CHANNEL_PRESENT_P995 = 25.0
SPARSE_CHANNEL_ABSENT_P995 = 10.0


def _channel_excess_p995(crop: np.ndarray) -> tuple[float, float, float]:
    """p99.5 of per-pixel channel excess (R-0.5B, G-0.5B, B-0.5max(R,G)).

    Catches a sparse (>=0.5% coverage) extra channel that mean/fraction tests miss.
    """
    b = crop[:, :, 0].astype(np.float32)
    g = crop[:, :, 1].astype(np.float32)
    r = crop[:, :, 2].astype(np.float32)
    return (
        float(np.percentile(r - 0.5 * b, 99.5)),
        float(np.percentile(g - 0.5 * b, 99.5)),
        float(np.percentile(b - 0.5 * np.maximum(r, g), 99.5)),
    )


def _origin_translation_and_scale(matrix: Any | None) -> tuple[float, float, float] | None:
    """(dx, dy, scale) of crop-B origin in crop-A coordinates from homography B->A."""
    if matrix is None:
        return None
    try:
        H = np.asarray(matrix, dtype=np.float64)
        if H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-9:
            return None
        H = H / H[2, 2]
        det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
        if det <= 0.0:
            return None
        return float(H[0, 2]), float(H[1, 2]), math.sqrt(det)
    except Exception:
        return None


def detect_sparse_channel_subset_merge(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    same_figure: bool,
    rotation: float,
    det: float,
    matrix: Any | None,
    box_a: tuple[int, int, int, int] | None = None,
    box_b: tuple[int, int, int, int] | None = None,
    mirror: bool = False,
    allow_same_row_fluorescence: bool = False,
) -> tuple[bool, str]:
    """Reject frame-for-frame same-field fluorescence channel splits (DAPI vs sparse Merge, etc.).

    Fires only for same-figure, same-row/column, same-size, dark-background crops whose
    homography is ~identity (origin shift <= 6 px, |angle| < 1.5 deg, scale 0.96-1.04) AND
    where a colour channel is present (excess p99.5 >= 25) in one crop but absent (<= 10)
    in the other. A true exact copy has identical channel statistics, so it survives.
    """
    if allow_same_row_fluorescence or not same_figure or mirror or det <= 0.0:
        return False, "ok"
    if abs(rotation) >= 1.5:
        return False, "ok"
    geo = _origin_translation_and_scale(matrix)
    if geo is None:
        return False, "ok"
    dx, dy, scale = geo
    if abs(dx) > 6.0 or abs(dy) > 6.0 or not (0.96 <= scale <= 1.04):
        return False, "ok"

    ah, aw = crop_a.shape[:2]
    bh, bw = crop_b.shape[:2]
    if not (0.92 <= aw / float(max(1, bw)) <= 1.08 and 0.92 <= ah / float(max(1, bh)) <= 1.08):
        return False, "ok"
    if box_a is not None and box_b is not None:
        ax, ay, baw, bah = box_a
        bx, by, bbw, bbh = box_b
        same_row = abs(ay - by) <= 0.15 * max(bah, bbh)
        same_col = abs(ax - bx) <= 0.15 * max(baw, bbw)
        if not (same_row or same_col):
            return False, "ok"

    for crop in (crop_a, crop_b):
        if float(np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))) >= 55.0:
            return False, "ok"

    ex_a = _channel_excess_p995(crop_a)
    ex_b = _channel_excess_p995(crop_b)
    for va, vb in zip(ex_a, ex_b):
        if (va >= SPARSE_CHANNEL_PRESENT_P995 and vb <= SPARSE_CHANNEL_ABSENT_P995) or (
            vb >= SPARSE_CHANNEL_PRESENT_P995 and va <= SPARSE_CHANNEL_ABSENT_P995
        ):
            return True, "sparse_channel_subset_merge"
    return False, "ok"


CORNER_STRIP_V = 0.22
CORNER_STRIP_H = 0.45
CORNER_INLIER_FRAC = 0.85
CORNER_MIN_INLIERS = 10
CORNER_REST_ZNCC_MAX = 0.25


def _corner_masks(h: int, w: int) -> dict[str, np.ndarray]:
    ys, xs = np.mgrid[0:h, 0:w]
    top, bottom = ys < CORNER_STRIP_V * h, ys >= (1.0 - CORNER_STRIP_V) * h
    left, right = xs < CORNER_STRIP_H * w, xs >= (1.0 - CORNER_STRIP_H) * w
    return {"tl": top & left, "tr": top & right, "bl": bottom & left, "br": bottom & right}


def _sift_inlier_points_in_a(
    crop_a: np.ndarray, crop_b: np.ndarray, matrix: Any, *, reproj_px: float = 4.0
) -> np.ndarray:
    """SIFT ratio-test matches that agree with homography B->A; returns Nx2 points in A."""
    empty = np.zeros((0, 2), dtype=np.float32)
    try:
        H = np.asarray(matrix, dtype=np.float64)
        if H.shape != (3, 3) or not np.all(np.isfinite(H)):
            return empty
        sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.025)
        kp_a, des_a = sift.detectAndCompute(cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY), None)
        kp_b, des_b = sift.detectAndCompute(cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY), None)
        if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
            return empty
        matches = cv2.BFMatcher().knnMatch(des_b, des_a, k=2)
        good = [p[0] for p in matches if len(p) == 2 and p[0].distance < 0.78 * p[1].distance]
        if not good:
            return empty
        pts_b = np.float32([kp_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_a = np.float32([kp_a[m.trainIdx].pt for m in good])
        proj = cv2.perspectiveTransform(pts_b, H).reshape(-1, 2)
        err = np.linalg.norm(proj - pts_a, axis=1)
        return pts_a[err < reproj_px]
    except Exception:
        return empty


def detect_corner_label_inliers_only(
    crop_a: np.ndarray, crop_b: np.ndarray, matrix: Any
) -> tuple[bool, str]:
    """Reject pairs whose SIFT inliers sit (>=85%) in one corner strip (genotype/text label)
    while the high-pass ZNCC outside that strip is < 0.25."""
    pts = _sift_inlier_points_in_a(crop_a, crop_b, matrix)
    if len(pts) < CORNER_MIN_INLIERS:
        return False, "ok"
    ah, aw = crop_a.shape[:2]
    xi = np.clip(pts[:, 0].astype(int), 0, aw - 1)
    yi = np.clip(pts[:, 1].astype(int), 0, ah - 1)
    for mask in _corner_masks(ah, aw).values():
        if float(mask[yi, xi].mean()) < CORNER_INLIER_FRAC:
            continue
        hp, _ = compute_highpass_zncc_with_null(crop_a, crop_b, matrix, exclude_mask=mask)
        if math.isfinite(hp) and hp < CORNER_REST_ZNCC_MAX:
            return True, "corner_label_inliers_only"
    return False, "ok"


def detect_channel_subset_merge(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    same_figure: bool,
    rotation: float,
    det: float,
    box_a: tuple[int, int, int, int] | None = None,
    box_b: tuple[int, int, int, int] | None = None,
    fig_width: int | None = None,
    fig_height: int | None = None,
    scale_x: float | None = None,
    scale_y: float | None = None,
    shift_frac: float | None = None,
    matrix: Any | None = None,
    mode: str = "high_yield",
    allow_same_row_fluorescence: bool = False,
) -> tuple[bool, str]:
    """Reject same-figure dark-background fluorescence split-channel/merge and grid FPs.

    Returns (rejected, reason) with reason in:
      - 'split_panel_merge': 2-subpanel double box vs single subpanel merge
      - 'channel_subset_merge': monochrome/subset-channel vs multi-channel merge
      - 'same_row_fluorescence': same-row/column tint shift
      - 'same_grid_fluorescence': same-row/column exact-framing (~0 shift) empty-channel merge
      - 'ok': not rejected
    """
    if not same_figure:
        return False, "ok"
    if det <= 0.0 or abs(rotation) >= 6.0:
        return False, "ok"

    if not (_is_dark_fluorescence(crop_a) and _is_dark_fluorescence(crop_b)):
        return False, "ok"

    # 1. 2-subpanel-box merge filter (side-by-side or stacked double box vs single subpanel)
    if mode == "high_yield" and not allow_same_row_fluorescence:
        if _detect_split_panel_merge(crop_a, crop_b):
            return True, "split_panel_merge"

    eff_shift_frac = _compute_shift_frac(matrix, crop_a, crop_b, shift_frac=shift_frac)

    # Protect shifted-FOV fluorescence composites (e.g. shifted nuclei/vasculature across conditions)
    if eff_shift_frac is not None and eff_shift_frac >= 0.12:
        return False, "ok"

    # 2. Monochrome / single-channel vs multi-channel color merge, or strict 1-2 channel subset
    if abs(rotation) < 5.0 and _is_channel_subset_pair(crop_a, crop_b):
        return True, "channel_subset_merge"

    # 3. Same-row or same-column dark-background fluorescence filters
    if not allow_same_row_fluorescence and box_a is not None and box_b is not None:
        same_row, same_col = _is_same_row_or_col(
            box_a, box_b, fig_width=fig_width, fig_height=fig_height
        )
        if same_row or same_col:
            # 3a. RGB channel ratio / tint shift
            def _rgb_ratio_vec(crop: np.ndarray) -> np.ndarray:
                fg = np.max(crop, axis=2) > 25
                if int(fg.sum()) >= 20:
                    means = crop[fg].mean(axis=0).astype(np.float64)
                else:
                    means = crop.reshape(-1, 3).mean(axis=0).astype(np.float64)
                total = float(means.sum())
                return means / total if total > 1e-6 else np.zeros(3, dtype=np.float64)

            vec_a = _rgb_ratio_vec(crop_a)
            vec_b = _rgb_ratio_vec(crop_b)
            if float(np.max(np.abs(vec_a - vec_b))) >= 0.08:
                return True, "same_row_fluorescence"

            # 3b. Same-row/same-column exact-framing fluorescence grid (catches empty-channel merges)
            if mode == "high_yield" and eff_shift_frac is not None and eff_shift_frac < 0.08:
                sx = float(scale_x) if scale_x is not None else 1.0
                sy = float(scale_y) if scale_y is not None else 1.0
                scale = math.sqrt(sx * sy)
                aw, ah = float(box_a[2]), float(box_a[3])
                bw, bh = float(box_b[2]), float(box_b[3])
                dims_similar = (
                    0.80 <= (aw / max(1.0, bw)) <= 1.25
                    and 0.80 <= (ah / max(1.0, bh)) <= 1.25
                )
                if 0.85 <= scale <= 1.18 and dims_similar:
                    return True, "same_grid_fluorescence"

    return False, "ok"


# ---------------------------------------------------------------------------
# V3.2: compound-subpanel gutters, ROI zoom boxes, high-pass ZNCC null, text mask
# ---------------------------------------------------------------------------

GUTTER_MIN_SPAN = 0.85
GUTTER_MIN_PX = 2
GUTTER_MAX_FRAC = 0.12
GUTTER_ZONE = (0.20, 0.80)


def _find_gutters(crop: np.ndarray) -> dict[str, list[tuple[int, int]]]:
    """Find straight uniform white (>=240) / pure-black (<=10) divider bands.

    Returns {'h': [(start_row, end_row_exclusive), ...], 'v': [(start_col, end_col), ...]}.
    A band must span >= 85% of the crop's width/height, be >= 2 px thick (and
    <= 12% of the dimension, so an all-black background is not a "gutter"), and
    lie entirely inside the middle [20%, 80%] of the crop.
    """
    out: dict[str, list[tuple[int, int]]] = {"h": [], "v": []}
    if crop.ndim != 3 or min(crop.shape[:2]) < 24:
        return out
    white = np.all(crop >= 240, axis=2)
    black = np.all(crop <= 10, axis=2)
    for axis, key in ((1, "h"), (0, "v")):
        length = crop.shape[0] if key == "h" else crop.shape[1]
        span = crop.shape[1] if key == "h" else crop.shape[0]
        lo, hi = GUTTER_ZONE[0] * length, GUTTER_ZONE[1] * length
        w_flags = white.mean(axis=axis) >= GUTTER_MIN_SPAN
        b_flags = black.mean(axis=axis) >= GUTTER_MIN_SPAN
        flags = w_flags | b_flags  # white and black rows adjoining each other form one divider
        row_mean = crop.mean(axis=(1, 2) if key == "h" else (0, 2))
        i = 0
        while i < length:
            if not flags[i]:
                i += 1
                continue
            j = i
            while j < length and flags[j]:
                j += 1
            thick = j - i
            if GUTTER_MIN_PX <= thick <= GUTTER_MAX_FRAC * length and i >= lo and j <= hi:
                is_white = int(w_flags[i:j].sum()) >= GUTTER_MIN_PX
                # A black-only band must stand out from both neighbours; otherwise it is
                # just the empty background between objects of a dark panel.
                if is_white or (
                    i >= 3 and j + 3 <= length
                    and row_mean[i - 3 : i].mean() - row_mean[i:j].mean() >= 6.0
                    and row_mean[j : j + 3].mean() - row_mean[i:j].mean() >= 6.0
                ):
                    out[key].append((i, j))
            i = j
    out["h"].sort()
    out["v"].sort()
    return out


def _split_by_gutters(crop: np.ndarray, gutters: dict[str, list[tuple[int, int]]]) -> list[np.ndarray]:
    """Cut a crop into raster-ordered sub-panels along its gutters."""
    def segments(bands: list[tuple[int, int]], length: int) -> list[tuple[int, int]]:
        segs, prev = [], 0
        for a, b in bands:
            segs.append((prev, a))
            prev = b
        segs.append((prev, length))
        return [(a, b) for a, b in segs if b - a >= 8]

    rows = segments(gutters["h"], crop.shape[0])
    cols = segments(gutters["v"], crop.shape[1])
    return [crop[r0:r1, c0:c1] for r0, r1 in rows for c0, c1 in cols]


def _dominant_channel(crop: np.ndarray) -> int | None:
    fg = np.max(crop, axis=2) > 25
    if int(fg.sum()) < 20:
        return None
    means = crop[fg].mean(axis=0)
    top = int(np.argmax(means))
    # Near-equal channels (grayscale / white) carry no dominant colour.
    if float(means[top] - np.median(means)) < 12.0:
        return None
    return top


def split_compound_subpanel_merge(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    *,
    same_figure: bool,
    rotation: float,
    det: float,
    box_a: tuple[int, int, int, int] | None = None,
    box_b: tuple[int, int, int, int] | None = None,
    shift_frac: float | None = None,
    matrix: Any | None = None,
    mode: str = "high_yield",
    allow_same_row_fluorescence: bool = False,
) -> tuple[bool, str]:
    """Reject 2-up / 2x2 fluorescence channel-split compounds (V3.2).

    Both crops must contain the same straight white/black gutter layout inside a
    dark-background fluorescence figure, with ~identity geometry (det ~ 1, ~0
    rotation, no FOV shift) and different dominant colour channels in at least
    one pair of matching sub-panels. Shifted / rotated cross-condition
    duplicates are preserved.
    """
    if mode != "high_yield" or allow_same_row_fluorescence or not same_figure:
        return False, "ok"
    if abs(det - 1.0) > 0.15 or abs(rotation) >= 3.0:
        return False, "ok"
    if not (_is_dark_fluorescence(crop_a) and _is_dark_fluorescence(crop_b)):
        return False, "ok"
    eff_shift = _compute_shift_frac(matrix, crop_a, crop_b, shift_frac=shift_frac)
    if eff_shift is not None and eff_shift >= 0.12:
        return False, "ok"

    ga, gb = _find_gutters(crop_a), _find_gutters(crop_b)
    if not (ga["h"] or ga["v"]) or not (gb["h"] or gb["v"]):
        return False, "ok"
    if len(ga["h"]) != len(gb["h"]) or len(ga["v"]) != len(gb["v"]):
        return False, "ok"
    # Same relative gutter positions => same grid geometry.
    for key, ia in (("h", 0), ("v", 1)):
        la, lb = crop_a.shape[ia], crop_b.shape[ia]
        for (a0, a1), (b0, b1) in zip(ga[key], gb[key]):
            if abs((a0 + a1) / (2.0 * la) - (b0 + b1) / (2.0 * lb)) > 0.08:
                return False, "ok"

    subs_a, subs_b = _split_by_gutters(crop_a, ga), _split_by_gutters(crop_b, gb)
    if len(subs_a) != len(subs_b) or len(subs_a) < 2:
        return False, "ok"
    for sa, sb in zip(subs_a, subs_b):
        da, db = _dominant_channel(sa), _dominant_channel(sb)
        if da is not None and db is not None and da != db:
            return True, "compound_subpanel_split"
    return False, "ok"


ZOOM_ROI_SCALE_RANGE = (1.35, 6.0)
_STROKE_PAD = 4  # extra sampled lines on each side used only as contrast references


def _edge_has_stroke(samples: np.ndarray) -> bool:
    """samples: (n_lines, L, 3) BGR lines running parallel to a projected edge.

    Candidate stroke lines are those at least _STROKE_PAD from either end; the
    outer lines serve as the contrast reference.
    """
    n = samples.shape[0]
    classes = (
        np.all(samples >= 200, axis=2),                                                # white
        (samples[..., 0] < 110) & (samples[..., 1] >= 170) & (samples[..., 2] >= 170),  # yellow
        (samples[..., 2] >= 170) & (samples[..., 0] < 100) & (samples[..., 1] < 100),   # red
        np.all(samples <= 40, axis=2),                                                 # black
    )
    for cls in classes:
        frac = cls.mean(axis=1)  # share of the edge matching the stroke colour (dashed ~0.5-0.7)
        frac[:_STROKE_PAD] = 0.0
        frac[n - _STROKE_PAD :] = 0.0
        k = int(np.argmax(frac))
        if frac[k] < 0.55:
            continue
        stroke_px = samples[k][cls[k]].mean(axis=0)
        side = 0.5 * (samples[k - _STROKE_PAD].mean(axis=0) + samples[k + _STROKE_PAD].mean(axis=0))
        if float(np.max(np.abs(stroke_px - side))) >= 50.0:
            return True
    return False


def detect_zoom_inset_roi_box(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    H: Any,
    *,
    same_figure: bool,
    mode: str = "high_yield",
    allow_zoom_insets: bool = False,
    search_px: int = 4,
) -> tuple[bool, str]:
    """Reject same-figure zoom insets whose low-mag panel draws an explicit ROI rectangle.

    H maps crop_b pixels into crop_a. The higher-magnification crop's bounds are
    projected into the lower-magnification crop and the four projected edges are
    checked for a uniform, high-contrast axis-aligned stroke (solid or dashed
    white / yellow / red / black); >= 3 of 4 edges must show one. Unboxed
    overlaps (e.g. unboxed ~1.35x cross-condition) are preserved.
    """
    if mode != "high_yield" or allow_zoom_insets or not same_figure:
        return False, "ok"
    try:
        Hn = np.asarray(H, dtype=np.float64)
        Hn = Hn / Hn[2, 2]
        s = math.sqrt(abs(float(np.linalg.det(Hn[:2, :2]))))
        if not np.all(np.isfinite(Hn)) or s <= 0:
            return False, "ok"
        if not (ZOOM_ROI_SCALE_RANGE[0] <= max(s, 1.0 / s) <= ZOOM_ROI_SCALE_RANGE[1]):
            return False, "ok"
        # x_a = s * x_b: crop_a is the zoomed crop when s > 1, so the ROI box lives in crop_b.
        high, low, T = (crop_a, crop_b, np.linalg.inv(Hn)) if s >= 1.0 else (crop_b, crop_a, Hn)
        hh, hw = high.shape[:2]
        lh, lw = low.shape[:2]
        corners = np.float32([[[0, 0], [hw, 0], [hw, hh], [0, hh]]])
        pts = cv2.perspectiveTransform(corners, T)[0]
    except Exception:
        return False, "ok"
    xs, ys = pts[:, 0], pts[:, 1]
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    if (x1 - x0) < 12 or (y1 - y0) < 12:
        return False, "ok"
    skew = max(
        float(np.ptp(xs[[0, 3]])), float(np.ptp(xs[[1, 2]])),
        float(np.ptp(ys[[0, 1]])), float(np.ptp(ys[[2, 3]])),
    )
    if skew > 0.07 * max(x1 - x0, y1 - y0):  # not axis-aligned
        return False, "ok"
    m = search_px + _STROKE_PAD
    if x0 < m or y0 < m or x1 > lw - 1 - m or y1 > lh - 1 - m:
        return False, "ok"  # no room to see a stroke around the box

    ix0, ix1, iy0, iy1 = (int(round(v)) for v in (x0, x1, y0, y1))
    tx0, tx1 = ix0 + (ix1 - ix0) // 10, ix1 - (ix1 - ix0) // 10
    ty0, ty1 = iy0 + (iy1 - iy0) // 10, iy1 - (iy1 - iy0) // 10
    offs = range(-(search_px + _STROKE_PAD), search_px + _STROKE_PAD + 1)
    edges = (
        np.stack([low[iy0 + d, tx0:tx1] for d in offs]),
        np.stack([low[iy1 + d, tx0:tx1] for d in offs]),
        np.stack([low[ty0:ty1, ix0 + d] for d in offs]),
        np.stack([low[ty0:ty1, ix1 + d] for d in offs]),
    )
    hits = sum(1 for e in edges if e.shape[1] > 0 and _edge_has_stroke(e))
    return (True, "zoom_inset_roi_box") if hits >= 3 else (False, "ok")


def _text_scalebar_mask(crop: np.ndarray) -> np.ndarray:
    """Boolean mask of in-panel text / scale-bar pixels (True = text).

    Extreme-contrast (pure white, or pure black on bright panels) small connected
    components lying wholly inside the outer 12% border strips are text/scale
    bars; they are dilated slightly to cover anti-aliased halos.
    """
    h, w = crop.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    if min(h, w) < 24:
        return mask
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    med = float(np.median(gray))
    bh, bw = max(1, int(round(0.12 * h))), max(1, int(round(0.12 * w)))
    max_area = 0.04 * h * w
    extreme = [gray >= 245]
    if med >= 60.0:
        extreme.append(gray <= 10)
    for ext in extreme:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ext.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, cw, ch, area = (int(v) for v in stats[i])
            if area > max_area or area < 3:
                continue
            in_strip = x + cw <= bw or x >= w - bw or y + ch <= bh or y >= h - bh
            if not in_strip:
                continue
            mask |= labels == i
    if mask.any():
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return mask


HP_SIGMA = 3.0
HP_BORDER_TRIM = 0.06
NULL_MARGIN_MIN = 0.20


def _highpass(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), HP_SIGMA)


def compute_highpass_zncc_with_null(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    H: Any,
    exclude_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """(hp_zncc, shift_null_max): border-trimmed high-pass ZNCC in the aligned overlap,
    and the max high-pass ZNCC over a deterministic ring of shifted decoy offsets.

    Returns (nan, nan) when the overlap is too small to score. A real overlap
    scores well above its decoys; smooth dark-background glow / frame artifacts
    score about as high at wrong offsets.
    """
    nan = float("nan")
    try:
        Hn = np.asarray(H, dtype=np.float64)
        if Hn.shape != (3, 3) or not np.all(np.isfinite(Hn)):
            return nan, nan
        ah, aw = crop_a.shape[:2]
        bh, bw = crop_b.shape[:2]
        gb = cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY)
        warped = cv2.warpPerspective(gb, Hn, (aw, ah), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(np.full((bh, bw), 255, np.uint8), Hn, (aw, ah), flags=cv2.INTER_NEAREST) > 127
    except Exception:
        return nan, nan
    ga = cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY)
    # Mask: valid warp (eroded past the high-pass kernel), trimmed outer borders, no text.
    k = int(2 * math.ceil(2 * HP_SIGMA) + 1)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    ty, tx = int(round(HP_BORDER_TRIM * ah)), int(round(HP_BORDER_TRIM * aw))
    valid[:ty] = False
    valid[ah - ty :] = False
    valid[:, :tx] = False
    valid[:, aw - tx :] = False
    valid &= ~_text_scalebar_mask(crop_a)
    if exclude_mask is not None:
        # dilate past the high-pass kernel so label edges don't leak into the scored region
        valid &= ~(cv2.dilate(exclude_mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0)
    if int(valid.sum()) < 400:
        return nan, nan
    hpa, hpb = _highpass(ga), _highpass(warped)
    hp = _zncc_1d(hpa[valid], hpb[valid])

    r = max(8, int(round(0.15 * min(aw, ah))))
    offsets = [
        (int(round(r * math.cos(t))), int(round(r * math.sin(t))))
        for t in (i * math.pi / 4.0 for i in range(8))
    ] + [(2 * dx, 2 * dy) for dx, dy in ((r, 0), (0, r), (-r, 0), (0, -r))]
    null_max = -1.0
    for dx, dy in offsets:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(hpb, M, (aw, ah))
        sv = cv2.warpAffine(valid.astype(np.uint8), M, (aw, ah)) > 0
        m = valid & sv
        if int(m.sum()) < 400:
            continue
        null_max = max(null_max, _zncc_1d(hpa[m], shifted[m]))
    if null_max < -0.999:
        return nan, nan
    return hp, null_max


def detect_dark_bg_null_fail(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    hp_zncc: float,
    null_max: float,
    *,
    margin_min: float = NULL_MARGIN_MIN,
) -> tuple[bool, str]:
    """Dark-background (median luminance < 45) pairs must beat shifted decoys by margin_min."""
    if not (math.isfinite(hp_zncc) and math.isfinite(null_max)):
        return False, "ok"
    meds = [float(np.median(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))) for c in (crop_a, crop_b)]
    if not all(m < 45.0 for m in meds):
        return False, "ok"
    if hp_zncc - null_max < margin_min:
        return True, "dark_bg_null_fail"
    return False, "ok"


# --- V3.2 pre-triage correction filter -------------------------------------

CORRECTION_NOTICE_TYPES = frozenset(
    {"corrected-article", "retracted-article", "correction", "retraction", "erratum"}
)


def _norm_doi(raw: Any) -> str:
    d = str(raw or "").strip().lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d)
    return d.removeprefix("doi:").strip()


def _norm_pmcid(raw: Any) -> str:
    m = re.search(r"(\d+)", str(raw or ""))
    return m.group(1) if m else ""


def filter_matching_notices(
    target_doi: str | None,
    target_pmcid: str | None,
    related_articles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only correction/retraction notices whose *target* is this paper.

    Each related article is {'type', 'doi'?, 'pmcid'?, 'href'?}. Notice-direction
    links (corrected-article / retracted-article ...) are accepted only when
    their DOI or PMCID equals target_doi / target_pmcid. Forward links and links
    to other papers (retraction-forward, generic related-article) are ignored.
    """
    t_doi, t_pmc = _norm_doi(target_doi), _norm_pmcid(target_pmcid)
    out: list[dict[str, Any]] = []
    for ra in related_articles or []:
        if str(ra.get("type") or "").strip().lower() not in CORRECTION_NOTICE_TYPES:
            continue
        r_doi = _norm_doi(ra.get("doi") or ra.get("href"))
        r_pmc = _norm_pmcid(ra.get("pmcid")) if ra.get("pmcid") else ""
        if (t_doi and r_doi and r_doi == t_doi) or (t_pmc and r_pmc and r_pmc == t_pmc):
            out.append(ra)
    return out


def parse_related_articles(xml_text: str) -> list[dict[str, Any]]:
    """Extract JATS <related-article> elements as dicts."""
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return []
    out = []
    for el in root.iter("related-article"):
        attrs = {k.split("}")[-1]: v for k, v in el.attrib.items()}
        ids = attrs.get("href", "")
        entry: dict[str, Any] = {"type": attrs.get("related-article-type", ""), "href": ids}
        id_type = attrs.get("ext-link-type", "")
        if id_type == "pmc" or re.match(r"(?i)^pmc\d+$", ids):
            entry["pmcid"] = ids
        elif id_type == "doi" or ids.startswith("10."):
            entry["doi"] = ids
        out.append(entry)
    return out


def is_paper_already_corrected(
    paper_meta: dict[str, Any], xml_or_notices: str | list[dict[str, Any]] | None = None
) -> bool:
    """True when the paper has a correction/retraction: DB flag, or a matching notice link."""
    if paper_meta.get("has_correction") or paper_meta.get("is_retracted"):
        return True
    if not xml_or_notices:
        return False
    notices = parse_related_articles(xml_or_notices) if isinstance(xml_or_notices, str) else xml_or_notices
    return bool(filter_matching_notices(paper_meta.get("doi"), paper_meta.get("pmcid"), notices))



def _zncc_1d(u: np.ndarray, v: np.ndarray) -> float:
    u = u.astype(np.float64)
    v = v.astype(np.float64)
    u -= u.mean()
    v -= v.mean()
    denom = math.sqrt(float((u * u).sum() * (v * v).sum()))
    if denom < 1e-9:
        return 0.0
    return float((u * v).sum() / denom)


def _overlap_zncc_homography(
    crop_a: np.ndarray, crop_b: np.ndarray, H: np.ndarray
) -> tuple[float, float]:
    """Warp crop_b into crop_a via 3x3 homography H and compute best ZNCC + overlap fraction (single pass)."""
    ah, aw = crop_a.shape[:2]
    bh, bw = crop_b.shape[:2]
    warped = cv2.warpPerspective(
        crop_b, H, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    mask = (
        cv2.warpPerspective(
            np.full((bh, bw), 255, dtype=np.uint8), H, (aw, ah), flags=cv2.INTER_NEAREST
        )
        > 127
    )
    if int(mask.sum()) < 400:
        return 0.0, 0.0
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1) > 0
    area = int(mask.sum())
    overlap_frac = area / float(aw * ah)
    if area < 400 or overlap_frac < 0.08:
        return 0.0, overlap_frac
    # V3.2: score only tissue/cell pixels; text and scale bars must not carry the match.
    text = _text_scalebar_mask(crop_a)
    text_b = _text_scalebar_mask(crop_b)
    if text_b.any():
        text |= (
            cv2.warpPerspective(text_b.astype(np.uint8) * 255, H, (aw, ah), flags=cv2.INTER_NEAREST) > 127
        )
    if text.any():
        mask = mask & ~text
        if int(mask.sum()) < 400:
            return 0.0, overlap_frac

    ga_gray = cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY)
    gb_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    best = _zncc_1d(ga_gray[mask], gb_gray[mask])

    # Individual color channels (handles fluorescence / pseudocolor shifts)
    for c in range(3):
        z = _zncc_1d(crop_a[:, :, c][mask], warped[:, :, c][mask])
        if z > best:
            best = z

    # Gradient magnitude ZNCC (invariant to stain/brightness/contrast inversion)
    grad_a = np.hypot(
        cv2.Sobel(ga_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(ga_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    grad_b = np.hypot(
        cv2.Sobel(gb_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gb_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    gz = _zncc_1d(grad_a[mask], grad_b[mask])
    return max(best, gz), overlap_frac


CROSS_RES_SCALE_RATIO = 1.5


def compute_overlap_zncc_homography(
    crop_a: np.ndarray, crop_b: np.ndarray, H: np.ndarray
) -> tuple[float, float]:
    """Best ZNCC + overlap fraction; for cross-resolution pairs (|scale| ratio > 1.5)
    also scores a scale-matched Gaussian-blurred variant and keeps the max."""
    raw, overlap = _overlap_zncc_homography(crop_a, crop_b, H)
    try:
        Hn = np.asarray(H, dtype=np.float64)
        Hn = Hn / Hn[2, 2]
        ratio = math.sqrt(abs(float(Hn[0, 0] * Hn[1, 1] - Hn[0, 1] * Hn[1, 0])))
    except Exception:
        return raw, overlap
    if not np.isfinite(ratio) or ratio <= 0.0:
        return raw, overlap
    if ratio > CROSS_RES_SCALE_RATIO:  # crop_a is the higher-resolution one
        sigma = min(4.0, 0.5 * ratio)
        blurred = cv2.GaussianBlur(crop_a, (0, 0), sigma)
        z, ov = _overlap_zncc_homography(blurred, crop_b, H)
    elif ratio < 1.0 / CROSS_RES_SCALE_RATIO:  # crop_b is the higher-resolution one
        sigma = min(4.0, 0.5 / ratio)
        blurred = cv2.GaussianBlur(crop_b, (0, 0), sigma)
        z, ov = _overlap_zncc_homography(crop_a, blurred, H)
    else:
        return raw, overlap
    return (z, ov) if z > raw else (raw, overlap)


def compute_aligned_zncc(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    matrix: Any,
    *,
    fallback_sift: bool = True,
) -> tuple[float, float]:
    """Compute aligned ZNCC using stored homography, with optional fast SIFT fallback."""
    best_zncc = 0.0
    best_overlap = 0.0

    try:
        H = np.asarray(matrix, dtype=np.float64)
        if H.shape == (3, 3) and np.all(np.isfinite(H)):
            best_zncc, best_overlap = compute_overlap_zncc_homography(crop_a, crop_b, H)
    except Exception:
        pass

    if best_zncc >= 0.55 or not fallback_sift:
        return best_zncc, best_overlap

    # Fast SIFT re-alignment fallback (handles minor crop-box shifts or mirror flips)
    try:
        sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.025)
        bf = cv2.BFMatcher()
        ga = cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY)
        mask_a = (~_text_scalebar_mask(crop_a)).astype(np.uint8) * 255
        mask_b = (~_text_scalebar_mask(crop_b)).astype(np.uint8) * 255
        kp_a, des_a = sift.detectAndCompute(ga, mask_a)
        if des_a is None or len(kp_a) < 8:
            return best_zncc, best_overlap
        bh, bw = gb.shape[:2]
        flips = [
            (None, np.eye(3, dtype=np.float64)),
            (1, np.array([[-1.0, 0.0, float(bw)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
            (0, np.array([[1.0, 0.0, 0.0], [0.0, -1.0, float(bh)], [0.0, 0.0, 1.0]])),
        ]
        for flip_code, F_mat in flips:
            gb_f = gb if flip_code is None else cv2.flip(gb, flip_code)
            mb_f = mask_b if flip_code is None else cv2.flip(mask_b, flip_code)
            kp_b, des_b = sift.detectAndCompute(gb_f, mb_f)
            if des_b is None or len(kp_b) < 8:
                continue
            matches = bf.knnMatch(des_b, des_a, k=2)
            good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
            if len(good) < 8:
                continue
            pts_b = np.float32([kp_b[m.queryIdx].pt for m in good])
            pts_a = np.float32([kp_a[m.trainIdx].pt for m in good])
            M_aff, inl = cv2.estimateAffinePartial2D(pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=3.5)
            if M_aff is None or inl is None or int(inl.sum()) < 8:
                continue
            H_cand = np.vstack([M_aff, [0.0, 0.0, 1.0]]) @ F_mat
            z, ov = compute_overlap_zncc_homography(crop_a, crop_b, H_cand)
            if z > best_zncc:
                best_zncc, best_overlap = z, ov
    except Exception:
        pass

    return best_zncc, best_overlap


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _fit_panel_rgb(bgr: np.ndarray, slot_w: int, slot_h: int) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    iw, ih = im.size
    if iw <= 0 or ih <= 0:
        return Image.new("RGB", (slot_w, slot_h), (241, 245, 249))
    scale = min(slot_w / float(iw), slot_h / float(ih))
    # Cap upscaling at 2.5x so tiny panels don't look overly blurry
    scale = min(scale, 2.5)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def format_cell_header(entry: dict[str, Any]) -> tuple[str, str]:
    """Build concise 2-line header text matching the required spec."""
    hit_id = entry["hit_id"]
    paper_id = entry["paper_id"]
    journal = (entry.get("journal") or "Unknown").strip()
    if len(journal) > 22:
        journal = journal[:21] + "…"
    year = entry.get("year") or "?"
    cites = entry.get("citations") or 0
    inl = entry["sift_inliers"]
    zncc = entry["aligned_zncc"]
    fig_a = short_fig_label(entry["fig_a"], max_len=18)
    fig_b = short_fig_label(entry["fig_b"], max_len=18)

    line1 = f"Hit #{hit_id} | {paper_id} ({journal} {year}, {cites}c)"
    tags: list[str] = []
    if not entry.get("same_figure", True):
        tags.append("XFIG")
    if entry.get("mirror") or float(entry.get("det", 1.0)) < 0.0:
        tags.append("MIRROR")
    if abs(float(entry.get("rotation", 0.0))) > 5.0:
        tags.append(f"ROT{abs(float(entry.get('rotation', 0.0))):.0f}")
    if entry.get("is_brightfield"):
        tags.append("BF")
    tag_str = f" [{','.join(tags)}]" if tags else ""
    line2 = f"inl={inl} zncc={zncc:.2f} | {fig_a} vs {fig_b}{tag_str}"
    return line1, line2


def compose_contact_sheet(
    entries: list[dict[str, Any]],
    out_path: Path,
    *,
    cols: int = 3,
    sheet_index: int = 1,
) -> Path:
    """Pack candidate pairs into a crisp high-resolution PNG contact sheet."""
    if not entries:
        raise ValueError("Cannot compose an empty contact sheet")

    n = len(entries)
    rows = math.ceil(n / float(cols))
    sheet_w = SHEET_PAD * 2 + cols * CELL_W + (cols - 1) * CELL_GAP
    sheet_h = SHEET_PAD * 2 + rows * CELL_H + (rows - 1) * CELL_GAP

    canvas = Image.new("RGB", (sheet_w, sheet_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font_bold = _load_font(15, bold=True)
    font_sub = _load_font(14, bold=False)
    font_badge = _load_font(12, bold=True)

    body_h = CELL_H - HEADER_H
    slot_w = (CELL_W - DIVIDER_W - PANEL_PAD * 4) // 2
    slot_h = body_h - PANEL_PAD * 2

    for idx, entry in enumerate(entries):
        r = idx // cols
        c = idx % cols
        cx = SHEET_PAD + c * (CELL_W + CELL_GAP)
        cy = SHEET_PAD + r * (CELL_H + CELL_GAP)

        # Cell background + border
        draw.rectangle([cx, cy, cx + CELL_W - 1, cy + CELL_H - 1], fill=(241, 245, 249), outline=(71, 85, 105), width=2)
        # Header strip
        draw.rectangle([cx, cy, cx + CELL_W - 1, cy + HEADER_H - 1], fill=(30, 41, 59))

        line1, line2 = format_cell_header(entry)
        draw.text((cx + 10, cy + 6), line1, fill=(248, 250, 252), font=font_bold)
        draw.text((cx + 10, cy + 27), line2, fill=(148, 163, 184), font=font_sub)

        # Divider between Panel A and Panel B
        div_x = cx + (CELL_W - DIVIDER_W) // 2
        draw.rectangle([div_x, cy + HEADER_H, div_x + DIVIDER_W - 1, cy + CELL_H - 1], fill=(51, 65, 85))

        for side_idx, (crop_key, badge) in enumerate((("crop_a_path", "A"), ("crop_b_path", "B"))):
            crop_bgr = cv2.imread(str(entry[crop_key]), cv2.IMREAD_COLOR)
            slot_x0 = cx + PANEL_PAD if side_idx == 0 else div_x + DIVIDER_W + PANEL_PAD
            slot_y0 = cy + HEADER_H + PANEL_PAD

            if crop_bgr is not None:
                tile = _fit_panel_rgb(crop_bgr, slot_w, slot_h)
                px = slot_x0 + (slot_w - tile.width) // 2
                py = slot_y0 + (slot_h - tile.height) // 2
                canvas.paste(tile, (px, py))

            # Compact corner badge
            bx, by = slot_x0 + 2, slot_y0 + 2
            draw.rectangle([bx, by, bx + 18, by + 18], fill=(15, 23, 42))
            draw.text((bx + 5, by + 2), badge, fill=(248, 250, 252), font=font_badge)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def process_candidate(
    item: dict[str, Any],
    *,
    crops_dir: Path,
    cache_dir: Path,
    min_zncc: float,
    mode: str = "high_yield",
    allow_same_row_fluorescence: bool = False,
    allow_zoom_insets: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Download figure(s), crop matched regions, run pixel & ZNCC checks, save crops."""
    pair = item["pair"]
    paper_id = item["paper_id"]
    hit_id = item["hit_id"]
    needed = {pair["asset_a"], pair["asset_b"]}

    session = make_http_session()
    assets = fetch_paper_assets(
        paper_id,
        needed,
        s3_key=item.get("s3_key"),
        doi=item.get("doi"),
        ftp_path=item.get("ftp_path"),
        cache_dir=cache_dir,
        session=session,
    )
    if pair["asset_a"] not in assets or pair["asset_b"] not in assets:
        return None, "download_missing"

    if pair["asset_a"] != pair["asset_b"] and file_sha256(assets[pair["asset_a"]]) == file_sha256(
        assets[pair["asset_b"]]
    ):
        return None, "identical_file_bytes"

    img_a = load_image_bgr(assets[pair["asset_a"]])
    img_b = img_a if pair["asset_a"] == pair["asset_b"] else load_image_bgr(assets[pair["asset_b"]])
    if img_a is None or img_b is None:
        return None, "decode_failed"

    crop_a = extract_crop(img_a, pair["box_a"])
    crop_b = extract_crop(img_b, pair["box_b"])
    if crop_a is None or crop_b is None:
        return None, "crop_out_of_bounds"

    ok_a, reason_a = check_crop_quality(crop_a)
    ok_b, reason_b = check_crop_quality(crop_b)
    if not ok_a and reason_a in ("empty_crop", "tiny_crop", "flat_crop", "blank_crop"):
        return None, f"crop_a_{reason_a}"
    if not ok_b and reason_b in ("empty_crop", "tiny_crop", "flat_crop", "blank_crop"):
        return None, f"crop_b_{reason_b}"
    # Reject text/chart/table line-art if BOTH panels look like text/charts
    if not ok_a and not ok_b:
        return None, f"both_{reason_a}"

    is_split_fp, split_reason = split_compound_subpanel_merge(
        crop_a,
        crop_b,
        same_figure=pair["same_figure"],
        rotation=pair["rotation"],
        det=pair["det"],
        box_a=pair["box_a"],
        box_b=pair["box_b"],
        shift_frac=pair.get("shift_frac"),
        matrix=pair.get("matrix"),
        mode=mode,
        allow_same_row_fluorescence=allow_same_row_fluorescence,
    )
    if is_split_fp:
        return None, split_reason

    is_chan_fp, chan_reason = detect_channel_subset_merge(
        crop_a,
        crop_b,
        same_figure=pair["same_figure"],
        rotation=pair["rotation"],
        det=pair["det"],
        box_a=pair["box_a"],
        box_b=pair["box_b"],
        fig_width=img_a.shape[1] if pair["same_figure"] else None,
        fig_height=img_a.shape[0] if pair["same_figure"] else None,
        scale_x=pair.get("scale_x"),
        scale_y=pair.get("scale_y"),
        shift_frac=pair.get("shift_frac"),
        matrix=pair.get("matrix"),
        mode=mode,
        allow_same_row_fluorescence=allow_same_row_fluorescence,
    )
    if is_chan_fp:
        return None, chan_reason

    is_sparse_fp, sparse_reason = detect_sparse_channel_subset_merge(
        crop_a,
        crop_b,
        same_figure=pair["same_figure"],
        rotation=pair["rotation"],
        det=pair["det"],
        matrix=pair.get("matrix"),
        box_a=pair["box_a"],
        box_b=pair["box_b"],
        mirror=bool(pair["mirror"]),
        allow_same_row_fluorescence=allow_same_row_fluorescence,
    )
    if is_sparse_fp:
        return None, sparse_reason

    aligned_zncc, overlap_frac = compute_aligned_zncc(crop_a, crop_b, pair["matrix"])
    if aligned_zncc < min_zncc:
        return None, "low_aligned_zncc"

    # Secondary post-alignment zoom-inset check (catches cases where post-alignment overlap <= 0.35)
    is_zoom_fp, zoom_reason = detect_zoom_inset(
        same_figure=pair["same_figure"],
        rotation=pair["rotation"],
        det=pair["det"],
        mirror=pair["mirror"],
        scale=float(pair.get("scale", math.sqrt(pair.get("scale_x", 1.0) * pair.get("scale_y", 1.0)))),
        overlap_frac=overlap_frac,
        min_cov=pair.get("min_cov"),
        box_a=pair["box_a"],
        box_b=pair["box_b"],
        fig_width=img_a.shape[1] if pair["same_figure"] else None,
        fig_height=img_a.shape[0] if pair["same_figure"] else None,
        allow_zoom_insets=allow_zoom_insets,
        mode=mode,
    )
    if is_zoom_fp:
        return None, zoom_reason

    is_roi_fp, roi_reason = detect_zoom_inset_roi_box(
        crop_a,
        crop_b,
        pair["matrix"],
        same_figure=pair["same_figure"],
        mode=mode,
        allow_zoom_insets=allow_zoom_insets,
    )
    if is_roi_fp:
        return None, roi_reason

    is_corner_fp, corner_reason = detect_corner_label_inliers_only(crop_a, crop_b, pair["matrix"])
    if is_corner_fp:
        return None, corner_reason

    hp_zncc, null_max = compute_highpass_zncc_with_null(crop_a, crop_b, pair["matrix"])
    is_null_fp, null_reason = detect_dark_bg_null_fail(crop_a, crop_b, hp_zncc, null_max)
    if is_null_fp:
        return None, null_reason
    finite = math.isfinite(hp_zncc) and math.isfinite(null_max)

    med_a = float(np.median(cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY)))
    med_b = float(np.median(cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY)))
    median_brightness = round(0.5 * (med_a + med_b), 1)
    is_brightfield = (med_a > 100.0) and (med_b > 100.0)
    is_non_dark = not (_is_dark_fluorescence(crop_a) and _is_dark_fluorescence(crop_b))
    rotated_or_mirrored = is_rotated_or_mirrored(
        bool(pair["mirror"]), float(pair["det"]), float(pair["rotation"])
    )
    is_transformed = (
        bool(pair["mirror"])
        or (float(pair["det"]) < 0.0)
        or (abs(float(pair["rotation"])) > 5.0)
        or (overlap_frac < 0.85)
    )
    is_high_yield = (
        (not pair["same_figure"]) or rotated_or_mirrored or is_transformed or is_non_dark
    )
    rank_tier = high_yield_rank_tier(
        same_figure=pair["same_figure"],
        rotated_or_mirrored=rotated_or_mirrored,
        is_non_dark=is_non_dark,
    )

    priority_score = float(pair["priority"])
    if mode == "high_yield":
        if is_brightfield:
            priority_score *= 2.0
        elif is_non_dark:
            priority_score *= 1.5
        elif not is_high_yield and median_brightness < 60.0:
            priority_score *= 0.25
    priority_score = round(priority_score, 4)

    crops_dir.mkdir(parents=True, exist_ok=True)
    crop_a_path = crops_dir / f"hit_{hit_id}_a.png"
    crop_b_path = crops_dir / f"hit_{hit_id}_b.png"
    cv2.imwrite(str(crop_a_path), crop_a)
    cv2.imwrite(str(crop_b_path), crop_b)

    return {
        "hit_id": hit_id,
        "paper_id": paper_id,
        "doi": item.get("doi"),
        "journal": item.get("journal") or "",
        "year": item.get("year"),
        "citations": int(item.get("citations") or 0),
        "score": float(item.get("score") or 0.0),
        "fig_a": pair["asset_a"],
        "fig_b": pair["asset_b"],
        "box_a": list(pair["box_a"]),
        "box_b": list(pair["box_b"]),
        "same_figure": pair["same_figure"],
        "mirror": pair["mirror"],
        "rotation": round(float(pair["rotation"]), 2),
        "det": round(float(pair["det"]), 4),
        "median_brightness": median_brightness,
        "is_brightfield": is_brightfield,
        "is_non_dark": is_non_dark,
        "rotated_or_mirrored": rotated_or_mirrored,
        "rank_tier": rank_tier,
        "is_transformed": is_transformed,
        "is_high_yield": is_high_yield,
        "channels": pair["channels"],
        "sift_inliers": pair["inliers"],
        "stored_zncc": round(pair["stored_zncc"], 4),
        "stored_null_zncc": round(pair["stored_null"], 4),
        "aligned_zncc": round(aligned_zncc, 4),
        "overlap_frac": round(overlap_frac, 4),
        "hp_zncc": round(hp_zncc, 4) if finite else None,
        "shift_null_margin": round(hp_zncc - null_max, 4) if finite else None,
        "priority_score": priority_score,
        "crop_a_path": str(crop_a_path),
        "crop_b_path": str(crop_b_path),
    }, "ok"


def build_manifest(
    *,
    params: dict[str, Any],
    stats: dict[str, Any],
    sheets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Construct the companion manifest.json structure."""
    all_cells = [cell for s in sheets for cell in s["cells"]]
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "stats": stats,
        "sheets": sheets,
        "cells": all_cells,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--journal",
        choices=("prestigious", "plos_one", "all"),
        default="prestigious",
        help="Journal slice to query (default: prestigious)",
    )
    parser.add_argument(
        "--mode",
        choices=("high_yield", "all"),
        default="high_yield",
        help="Prioritization mode: high_yield (cross-fig/transformed/brightfield first) or all (default: high_yield)",
    )
    parser.add_argument(
        "--include-methods",
        action="store_true",
        help="Include pure methods/protocol/bioinformatics venues in --journal prestigious",
    )
    parser.add_argument(
        "--allow-same-row-fluorescence",
        action="store_true",
        help="Disable same-row/column & split-panel dark-background fluorescence merge filters",
    )
    parser.add_argument(
        "--allow-zoom-insets",
        action="store_true",
        help="Disable disclosed same-figure ~2x-4x zoom-inset filter in high_yield mode",
    )
    parser.add_argument(
        "--skip-corrected",
        action="store_true",
        help="Skip papers already flagged papers.has_correction (default: off)",
    )
    parser.add_argument(
        "--min-citations",
        type=int,
        default=0,
        help="Only hits whose paper has >= N citations (default: 0)",
    )
    parser.add_argument("--min-inliers", type=int, default=25, help="Minimum SIFT inliers (default: 25)")
    parser.add_argument("--min-score", type=float, default=0.70, help="Minimum scanner_hits.score (default: 0.70)")
    parser.add_argument("--min-zncc", type=float, default=0.45, help="Minimum post-alignment ZNCC (default: 0.45)")
    parser.add_argument("--limit", type=int, default=60, help="Target max surviving pairs (default: 60)")
    parser.add_argument("--max-fetch", type=int, default=None, help="Override max DB rows inspected")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/sift_sheets"), help="Output directory")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/sift_sheets/cache"), help="Asset cache directory")
    parser.add_argument("--pairs-per-sheet", type=int, default=12, help="Pairs per PNG sheet (default: 12)")
    parser.add_argument("--cols", type=int, default=3, help="Columns per contact sheet (default: 3)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download/alignment workers (default: 8)")
    parser.add_argument("--dry-run", action="store_true", help="Only query DB and run deterministic pre-filter")
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    mode = getattr(args, "mode", "high_yield")
    include_methods = bool(getattr(args, "include_methods", False))
    allow_same_row_fluorescence = bool(getattr(args, "allow_same_row_fluorescence", False))
    allow_zoom_insets = bool(getattr(args, "allow_zoom_insets", False))
    max_fetch = args.max_fetch or (
        max(args.limit * 12, 400) if mode == "high_yield" else max(args.limit * 6, 120)
    )

    with connect() as conn:
        conn.read_only = True
        rows = query_candidates(
            conn,
            journal=args.journal,
            min_inliers=args.min_inliers,
            min_score=args.min_score,
            max_fetch=max_fetch,
            include_methods=include_methods,
            mode=mode,
            skip_corrected=bool(getattr(args, "skip_corrected", False)),
            min_citations=int(getattr(args, "min_citations", 0) or 0),
        )

    prefilter_rejected: Counter[str] = Counter()
    prefiltered: list[dict[str, Any]] = []
    for row in rows:
        if args.journal == "prestigious" and not include_methods and is_methods_journal(row.get("journal")):
            prefilter_rejected["methods_journal"] += 1
            continue
        best_pair, reason = select_best_pair(
            row["evidence_json"],
            min_inliers=args.min_inliers,
            min_score=args.min_score,
            hit_score=float(row.get("score") or 0.0),
            mode=mode,
            allow_zoom_insets=allow_zoom_insets,
        )
        if best_pair is None:
            prefilter_rejected[reason] += 1
            continue
        prefiltered.append({**row, "pair": best_pair})

    if mode == "high_yield":
        prefiltered.sort(
            key=lambda r: (
                high_yield_rank_tier(
                    same_figure=r["pair"]["same_figure"],
                    rotated_or_mirrored=bool(r["pair"].get("rotated_or_mirrored")),
                ),
                r["pair"]["is_transformed"],
                r["pair"]["priority"] * math.log1p(max(0, int(r.get("citations") or 0)) + 10),
            ),
            reverse=True,
        )

    stats: dict[str, Any] = {
        "db_queried": len(rows),
        "prefilter_passed": len(prefiltered),
        "prefilter_rejected": sum(prefilter_rejected.values()),
        "prefilter_rejected_reasons": dict(prefilter_rejected),
    }

    if args.dry_run:
        stats["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        print(json.dumps(stats, indent=2))
        return stats

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"

    post_rejected: Counter[str] = Counter()
    high_yield_surviving: list[dict[str, Any]] = []
    other_surviving: list[dict[str, Any]] = []
    attempted = 0

    # Process in bounded waves to avoid downloading far more than --limit
    wave_size = max(args.workers * 2, 16)
    cursor = 0
    while cursor < len(prefiltered):
        primary_count = (
            len(high_yield_surviving)
            if mode == "high_yield"
            else len(high_yield_surviving) + len(other_surviving)
        )
        if primary_count >= args.limit:
            break
        need = args.limit - primary_count
        batch_len = min(max(need + args.workers, wave_size), len(prefiltered) - cursor)
        batch = prefiltered[cursor : cursor + batch_len]
        cursor += batch_len

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    process_candidate,
                    item,
                    crops_dir=crops_dir,
                    cache_dir=args.cache_dir,
                    min_zncc=args.min_zncc,
                    mode=mode,
                    allow_same_row_fluorescence=allow_same_row_fluorescence,
                    allow_zoom_insets=allow_zoom_insets,
                )
                for item in batch
            ]
            # Preserve citation/priority ordering within each wave
            for fut in futs:
                attempted += 1
                entry, reason = fut.result()
                if entry is None:
                    post_rejected[reason] += 1
                else:
                    if entry.get("is_high_yield"):
                        high_yield_surviving.append(entry)
                    else:
                        other_surviving.append(entry)
                    cur_primary = (
                        len(high_yield_surviving)
                        if mode == "high_yield"
                        else len(high_yield_surviving) + len(other_surviving)
                    )
                    if cur_primary >= args.limit:
                        break

    if mode == "high_yield":
        all_surviving = high_yield_surviving + other_surviving
        all_surviving.sort(
            key=lambda e: (
                high_yield_rank_tier(
                    same_figure=e["same_figure"],
                    rotated_or_mirrored=bool(e.get("rotated_or_mirrored")),
                    is_non_dark=bool(e.get("is_non_dark", e.get("is_brightfield"))),
                ),
                bool(e.get("is_brightfield", False)),
                e["priority_score"],
                e["citations"],
            ),
            reverse=True,
        )
        surviving = all_surviving[: args.limit]
    else:
        surviving = (high_yield_surviving + other_surviving)[: args.limit]

    sheets_meta: list[dict[str, Any]] = []
    for s_idx in range(0, len(surviving), args.pairs_per_sheet):
        chunk = surviving[s_idx : s_idx + args.pairs_per_sheet]
        sheet_num = (s_idx // args.pairs_per_sheet) + 1
        sheet_path = out_dir / f"sheet_{sheet_num:03d}.png"
        compose_contact_sheet(chunk, sheet_path, cols=args.cols, sheet_index=sheet_num)
        cells = []
        for c_idx, entry in enumerate(chunk):
            cells.append(
                {
                    "sheet_index": sheet_num,
                    "sheet_path": str(sheet_path),
                    "cell_index": c_idx,
                    "row": c_idx // args.cols,
                    "col": c_idx % args.cols,
                    **entry,
                }
            )
        sheets_meta.append(
            {
                "sheet_index": sheet_num,
                "sheet_path": str(sheet_path),
                "num_pairs": len(chunk),
                "cells": cells,
            }
        )

    elapsed = round(time.monotonic() - t0, 2)
    stats.update(
        {
            "candidates_attempted": attempted,
            "postfilter_rejected": sum(post_rejected.values()),
            "postfilter_rejected_reasons": dict(post_rejected),
            "surviving_pairs": len(surviving),
            "high_yield_pairs": sum(1 for e in surviving if e.get("is_high_yield")),
            "cross_figure_pairs": sum(1 for e in surviving if not e.get("same_figure", True)),
            "transformed_pairs": sum(1 for e in surviving if e.get("is_transformed")),
            "brightfield_pairs": sum(1 for e in surviving if e.get("is_brightfield")),
            "sheets_written": len(sheets_meta),
            "elapsed_seconds": elapsed,
        }
    )

    params = {
        "journal": args.journal,
        "mode": mode,
        "include_methods": include_methods,
        "allow_same_row_fluorescence": allow_same_row_fluorescence,
        "allow_zoom_insets": allow_zoom_insets,
        "min_inliers": args.min_inliers,
        "min_score": args.min_score,
        "min_zncc": args.min_zncc,
        "limit": args.limit,
        "pairs_per_sheet": args.pairs_per_sheet,
        "cols": args.cols,
        "out_dir": str(out_dir),
        "cache_dir": str(args.cache_dir),
    }
    manifest = build_manifest(params=params, stats=stats, sheets=sheets_meta)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(
        f"[sift_contact_sheet] queried={stats['db_queried']} "
        f"prefilter_ok={stats['prefilter_passed']} "
        f"attempted={stats['candidates_attempted']} "
        f"survived={stats['surviving_pairs']} "
        f"sheets={stats['sheets_written']} "
        f"elapsed={elapsed}s -> {manifest_path}",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
