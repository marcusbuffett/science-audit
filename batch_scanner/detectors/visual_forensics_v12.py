"""Track 4C: High-yield visual forensics detectors (v12).

Four targeted detectors for fluorescence channel-mismatch reuse, scale-bar
magnification conflicts, mirrored/anisotropic affine microscopy duplicates, and
duplicated Western-blot densitometry number strips.

All detectors return JSON-serializable hit dicts compatible with
``batch_scanner/worker.py`` (``rule``, ``module``, ``scanner_name``, ``score``,
``summary``, ``evidence_json``).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np
from PIL import Image

MODULE = "visual_v12"
V12_RULES = {
    "dapi_channel_mismatch",
    "scale_bar_conflict",
    "mirror_affine_overlap",
    "blot_densitometry_dup",
}

# Caption guard for benign co-staining / RNAscope HiPlex / channel-split figures.
COSTAIN_CAPTION_RX = re.compile(
    r"\b(?:"
    r"hiplex|"
    r"sequential\s+rounds?|"
    r"cyclic(?:\s+immunofluorescence|\s+staining|\s+imaging)?|"
    r"co[-\s]?stain(?:ed|ing)?|"
    r"same\s+section|"
    r"single[-\s]?channels?|"
    r"split[-\s]?channels?|"
    r"merg(?:e|ed|ing)"
    r")\b",
    re.IGNORECASE,
)

# Caption guard for symmetric Hi-C / contact-matrix figures.
HIC_CAPTION_RX = re.compile(
    r"\b(?:hi[-\s]?c|contact\s+(?:map|matrix|matrices)|"
    r"correlation\s+matrix|interaction\s+matrix)\b",
    re.IGNORECASE,
)

# Scale-bar label parser (e.g. "50 µm", "100 um", "0.5 mm", "200 nm").
SCALE_LABEL_RX = re.compile(
    r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*(µm|μm|um|mm|nm)\b",
    re.IGNORECASE,
)

_UNIT_TO_UM = {
    "nm": 1e-3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "mm": 1e3,
}

# Standard protein molecular-weight ladder values (kDa).
STANDARD_MW_LADDER = frozenset(
    {
        10, 11, 15, 17, 20, 25, 26, 30, 34, 35, 37, 40, 43, 45, 50, 55, 60,
        65, 70, 72, 75, 80, 90, 95, 100, 110, 120, 130, 135, 140, 150, 170,
        180, 200, 245, 250, 260, 300,
    }
)

# Unit/axis tokens that indicate a line is a ladder, dose, or axis, not densitometry.
NON_DENSITOMETRY_LINE_RX = re.compile(
    r"\b(?:kda|kd|mw|marker|ladder|bp|kb|µm|μm|um|mm|nm|µg|μg|ug|mg|ng|"
    r"ml|µl|μl|ul|min|hr|hrs|sec|days?|weeks?|months?|years?|°c|kd\b)\b",
    re.IGNORECASE,
)

# Standalone numeric token (not glued to letters or units).
NUMBER_TOKEN_RX = re.compile(
    r"(?<![A-Za-z0-9._-])(\d+(?:\.\d+)?)(?![A-Za-z0-9._-])"
)


# ---------------------------------------------------------------------------
# Shared image, masking, segmentation, and correlation helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def tesseract_available() -> bool:
    """Return True if the ``tesseract`` CLI binary is installed on PATH."""
    return shutil.which("tesseract") is not None


def _run_tesseract(
    images: list[np.ndarray], *args: str, timeout: float
) -> subprocess.CompletedProcess[str] | None:
    with tempfile.TemporaryDirectory() as folder:
        names = [f"{folder}/{i}.png" for i in range(len(images))]
        for name, image in zip(names, images):
            cv.imwrite(name, image)
        source = names[0]
        if len(names) > 1:
            source = f"{folder}/images.txt"
            Path(source).write_text("\n".join(names) + "\n")
        try:
            return subprocess.run(
                ["tesseract", source, "stdout", *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
        except (OSError, subprocess.SubprocessError):
            return None


def _load_image(image_or_path: str | Path | np.ndarray) -> tuple[np.ndarray, str]:
    """Load a BGR uint8 numpy array from a path or pass through an existing array."""
    if isinstance(image_or_path, np.ndarray):
        img = image_or_path
        if img.ndim == 2:
            img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
        return img, ""

    path = Path(image_or_path)
    img = cv.imread(str(path), cv.IMREAD_COLOR)
    if img is None:
        with Image.open(path) as src:
            img = cv.cvtColor(np.asarray(src.convert("RGB")), cv.COLOR_RGB2BGR)
    return img, path.name


def _lightness(image: np.ndarray) -> np.ndarray:
    """HSL lightness plane: preserves structure across stain hue changes."""
    if image.ndim == 2:
        return image
    b, g, r = cv.split(image)
    hi = cv.max(cv.max(b, g), r)
    lo = cv.min(cv.min(b, g), r)
    return cv.addWeighted(hi, 0.5, lo, 0.5, 0)


def _highpass(plane: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    """Zero-mean local high-pass filter removing illumination gradients."""
    f = plane.astype(np.float32)
    return f - cv.GaussianBlur(f, (0, 0), sigma)


def _zncc(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    *,
    min_pixels: int = 400,
    min_std: float = 1.5,
) -> float:
    """Masked zero-mean normalized cross-correlation."""
    if cv.countNonZero(mask) < min_pixels:
        return -1.0
    (mx,), (sx,) = cv.meanStdDev(x, mask=mask)
    (my,), (sy,) = cv.meanStdDev(y, mask=mask)
    if min(float(sx[0]), float(sy[0])) < min_std:
        return -1.0
    cov = cv.mean(cv.multiply(x, y), mask=mask)[0] - float(mx[0]) * float(my[0])
    return float(cov / (float(sx[0]) * float(sy[0])))


def _shifted_null_max(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    shifts: tuple[int, ...] = (-17, 17),
) -> float:
    """Maximum absolute ZNCC across spatial shifts (shifted-offset null control)."""
    vals = []
    for axis in (0, 1):
        for k in shifts:
            m = mask & np.roll(mask, k, axis=axis)
            c = _zncc(x, np.roll(y, k, axis=axis), m)
            if c > -0.99:
                vals.append(abs(c))
    return max(vals) if vals else 0.0


def _annotation_mask(image: np.ndarray, *, trim_frac: float = 0.045) -> np.ndarray:
    """Return 255 on specimen pixels and 0 on corner text, scale bars, and borders."""
    h, w = image.shape[:2]
    if image.ndim == 2:
        bgr = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    else:
        bgr = image
    lo = bgr.min(axis=2)
    hi = bgr.max(axis=2)
    lum = _lightness(bgr)
    side = min(h, w)
    ksize = max(3, min(21, (side // 8) | 1))
    bg = cv.medianBlur(lum, ksize)
    contrast = cv.absdiff(lum, bg) >= 55

    white = lo >= 205
    black = (hi <= 30) if float(lum.mean()) > 90 else np.zeros_like(white)
    vivid = (hi >= 230) & (lo <= 40)
    ink = ((white | black | vivid) & contrast).astype(np.uint8)

    _, labels, stats, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    bw = stats[:, cv.CC_STAT_WIDTH].astype(np.float64)
    bh = stats[:, cv.CC_STAT_HEIGHT].astype(np.float64)
    area = stats[:, cv.CC_STAT_AREA].astype(np.float64)
    fill = area / np.maximum(bw * bh, 1.0)
    short = np.minimum(bw, bh)
    long_ = np.maximum(bw, bh)

    bar = (short <= max(4, 0.035 * side)) & (long_ >= 3.0 * short) & (long_ >= 8)
    outline = (fill < 0.22) & (long_ >= 0.15 * side)
    small = (area >= 6) & (bh <= 0.25 * h) & (bw <= 0.50 * w)
    glyph = small & ((fill < 0.65) | (long_ >= 2.5 * short))

    keep = bar | outline | glyph
    if len(keep):
        keep[0] = False
    overlay = keep[labels].astype(np.uint8) * 255
    dil = max(7, int(0.04 * side) | 1)
    overlay = cv.dilate(overlay, np.ones((dil, dil), np.uint8))

    valid = cv.bitwise_not(overlay)
    edge = max(4, int(round(trim_frac * side)))
    if edge * 2 < h:
        valid[:edge, :] = 0
        valid[-edge:, :] = 0
    if edge * 2 < w:
        valid[:, :edge] = 0
        valid[:, -edge:] = 0
    return valid


def _split_by_gutters(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    min_panel: int = 52,
) -> list[tuple[int, int, int, int]]:
    """Split a composite box along uniform white or black horizontal/vertical gutters."""
    x0, y0, w, h = box
    crop = image[y0 : y0 + h, x0 : x0 + w]
    if crop.ndim == 3:
        min_ch = crop.min(axis=2)
        max_ch = crop.max(axis=2)
    else:
        min_ch = crop
        max_ch = crop

    def _find_cuts(line_white: np.ndarray, line_black: np.ndarray, length: int) -> list[tuple[int, int]]:
        is_gutter = (line_white >= 0.94) | (line_black >= 0.98)
        # Keep contiguous non-gutter segments >= min_panel
        segs: list[tuple[int, int]] = []
        start = None
        for idx, flag in enumerate(is_gutter):
            if not flag and start is None:
                start = idx
            elif flag and start is not None:
                if idx - start >= min_panel:
                    segs.append((start, idx))
                start = None
        if start is not None and length - start >= min_panel:
            segs.append((start, length))
        return segs

    row_white = (min_ch >= 242).mean(axis=1)
    row_black = (max_ch <= 4).mean(axis=1)
    col_white = (min_ch >= 242).mean(axis=0)
    col_black = (max_ch <= 4).mean(axis=0)

    y_segs = _find_cuts(row_white, row_black, h)
    x_segs = _find_cuts(col_white, col_black, w)

    if len(y_segs) <= 1 and len(x_segs) <= 1:
        return [box]

    boxes = []
    for ys, ye in (y_segs or [(0, h)]):
        for xs, xe in (x_segs or [(0, w)]):
            boxes.append((x0 + xs, y0 + ys, xe - xs, ye - ys))
    return boxes


def _split_by_gutters_recursive(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    min_panel: int = 52,
    max_depth: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a composite box along uniform white/black gutters up to max_depth."""
    children = _split_by_gutters(image, box, min_panel=min_panel)
    if len(children) <= 1 or max_depth <= 1:
        return children
    out: list[tuple[int, int, int, int]] = []
    for child in children:
        if child == box:
            out.append(child)
        else:
            out.extend(
                _split_by_gutters_recursive(
                    image, child, min_panel=min_panel, max_depth=max_depth - 1
                )
            )
    return out


def extract_panels(
    image: np.ndarray,
    panel_boxes: list[tuple[int, int, int, int]] | None = None,
    *,
    min_side: int = 52,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract subpanels from a composite figure as ``((x, y, w, h), crop)``."""
    h, w = image.shape[:2]
    if panel_boxes is not None:
        out = []
        for x, y, bw, bh in panel_boxes:
            x1 = max(0, min(w, int(x)))
            y1 = max(0, min(h, int(y)))
            x2 = max(x1, min(w, int(x + bw)))
            y2 = max(y1, min(h, int(y + bh)))
            if x2 - x1 >= min_side and y2 - y1 >= min_side:
                out.append(((x1, y1, x2 - x1, y2 - y1), image[y1:y2, x1:x2]))
        return out

    factor = max(1, int(math.ceil(max(h, w) / 1800)))
    thumb = (
        cv.resize(image, (w // factor, h // factor), interpolation=cv.INTER_AREA)
        if factor > 1
        else image
    )
    ink = cv.bitwise_not(cv.inRange(thumb, (242, 242, 242), (255, 255, 255)))
    opened = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv.findContours(opened, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int]] = []
    for c in contours:
        cx, cy, cw, ch = cv.boundingRect(c)
        if min(cw, ch) * factor < min_side:
            continue
        if cv.contourArea(c) < 0.50 * cw * ch:
            continue
        if cv.mean(ink[cy : cy + ch, cx : cx + cw])[0] < 165:
            continue
        bx = min(w - 1, cx * factor)
        by = min(h - 1, cy * factor)
        bw = min(w - bx, cw * factor)
        bh = min(h - by, ch * factor)
        raw_boxes.append((bx, by, bw, bh))

    # Run recursive internal gutter splitting on EVERY raw_box (up to depth 2) so
    # dark-gutter fluorescence grids sitting next to charts/blots are cleanly split.
    seeds = raw_boxes if raw_boxes else [(0, 0, w, h)]
    refined: list[tuple[int, int, int, int]] = []
    for rb in seeds:
        refined.extend(
            _split_by_gutters_recursive(image, rb, min_panel=min_side, max_depth=2)
        )

    panels: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for bx, by, bw, bh in sorted(refined, key=lambda b: (b[1], b[0])):
        if min(bw, bh) < min_side or max(bw, bh) > 3.2 * min(bw, bh):
            continue
        crop = image[by : by + bh, bx : bx + bw]
        panels.append(((bx, by, bw, bh), crop))
    return panels


def _is_dark_fluorescence(crop: np.ndarray) -> bool:
    """Return True if crop looks like a dark-background fluorescence micrograph."""
    if crop.ndim != 3 or crop.shape[2] < 3:
        return False
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    mean_gray = float(gray.mean())
    if mean_gray >= 110.0:
        return False
    chroma = float(np.ptp(crop, axis=2).mean())
    if chroma <= 3.5:
        return False
    return max(float(crop[:, :, c].std()) for c in range(3)) >= 6.0


def _is_text_or_flat_panel(crop: np.ndarray) -> bool:
    """Reject near-flat panels or white-background text/plot panels."""
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if float(gray.std()) < 8.0:
        return True
    if float((gray > 235).mean()) > 0.78:
        return True
    return False


def _make_hit(
    *,
    rule: str,
    score: float,
    summary: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Build a worker.py-compatible hit dict."""
    return {
        "rule": rule,
        "module": MODULE,
        "scanner_name": f"batch_v12/{rule}",
        "score": round(float(score), 4),
        "summary": summary,
        "evidence_json": evidence,
    }


def _inlier_hull_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    hull = cv.convexHull(pts.astype(np.float32))
    return float(cv.contourArea(hull))


def _homography_linear_sv(mat: np.ndarray) -> tuple[float, float, float]:
    """Return (s_max, s_min, det) of the 2x2 linear part of a 2x3 or 3x3 matrix."""
    a = np.asarray(mat, dtype=np.float64)[:2, :2]
    if mat.shape == (3, 3) and abs(float(mat[2, 2])) > 1e-9:
        a = a / float(mat[2, 2])
    _, sv, _ = np.linalg.svd(a)
    det = float(np.linalg.det(a))
    return float(sv[0]), float(sv[1]), det


# ---------------------------------------------------------------------------
# Detector 1: CLAHE Blue/DAPI-Channel-Only SIFT + Non-DAPI Channel-Diff
# ---------------------------------------------------------------------------


MIN_NON_DAPI_ENERGY = 18.0
CHANNEL_DOMINANCE_RATIO = 2.5
GRID_AXIS_MIN_LINES = 3


def _intersection_area(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> int:
    """Pixel overlap of two ``(x, y, w, h)`` boxes (0 when disjoint)."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _non_dapi_energy(crop: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Return (red, green) energy: mean of the top 5% of ``R/G - 0.5*B`` (0-255)."""
    valid = mask > 0
    if not valid.any():
        return 0.0, 0.0
    b = crop[:, :, 0].astype(np.float32)
    out = []
    for idx in (2, 1):
        ex = np.clip(crop[:, :, idx].astype(np.float32) - 0.5 * b, 0, None)[valid]
        k = max(1, int(round(0.05 * ex.size)))
        out.append(float(np.partition(ex, ex.size - k)[ex.size - k :].mean()))
    return out[0], out[1]


def _same_marker_channels(
    energy_a: tuple[float, float], energy_b: tuple[float, float]
) -> bool:
    """True when both panels carry non-DAPI signal in the same dominant channel.

    Rejects DAPI-only vs Merge splits and Red+DAPI vs Green+DAPI multiplex splits.
    """
    for r, g in (energy_a, energy_b):
        if max(r, g) < MIN_NON_DAPI_ENERGY:
            return False
    ra, ga = energy_a
    rb, gb = energy_b
    k = CHANNEL_DOMINANCE_RATIO
    if (ra > k * ga and gb > k * rb) or (ga > k * ra and rb > k * gb):
        return False
    return True


def _grid_index(values: list[int], tol: float) -> list[int]:
    """Cluster 1-D positions into consecutive grid indices (gap > tol starts a new one)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0] * len(values)
    idx = 0
    for n, i in enumerate(order):
        if n and values[i] - values[order[n - 1]] > tol:
            idx += 1
        out[i] = idx
    return out


def _systematic_grid_pairs(
    boxes: list[tuple[int, int, int, int]],
    matches: list[tuple[int, int]],
    *,
    subtypes: dict[tuple[int, int], str] | None = None,
) -> set[tuple[int, int]]:
    """Return panel-index pairs that belong to a systematic channel-split grid axis
    or a 2x2 wrapped single-specimen channel-split cluster (Track 4Y).

    ``matches`` are pairs of indices into ``boxes`` with a blue-channel match.
    A column pair matched on >= 3 distinct rows (or a row pair matched on >= 3
    distinct columns) is a benign multi-channel figure layout.
    For non-full-reuse pairs (``channel_divergent_reuse`` / ``partial_non_dapi_reuse``),
    a 2x2 diagonal pair ``(|dr| == 1 and |dc| == 1)`` sharing a blue-channel match with
    at least one of the other two corners of that 2x2 square is a wrapped channel split.
    """
    if not matches:
        return set()
    tol_x = 0.5 * float(np.median([b[2] for b in boxes]))
    tol_y = 0.5 * float(np.median([b[3] for b in boxes]))
    col = _grid_index([b[0] for b in boxes], tol_x)
    row = _grid_index([b[1] for b in boxes], tol_y)

    by_cols: dict[tuple[int, int], set[int]] = {}
    by_rows: dict[tuple[int, int], set[int]] = {}
    adj: dict[int, set[int]] = {}
    for i, j in matches:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
        if row[i] == row[j] and col[i] != col[j]:
            by_cols.setdefault(tuple(sorted((col[i], col[j]))), set()).add(row[i])
        if col[i] == col[j] and row[i] != row[j]:
            by_rows.setdefault(tuple(sorted((row[i], row[j]))), set()).add(col[i])

    suppressed: set[tuple[int, int]] = set()
    for i, j in matches:
        if row[i] == row[j] and col[i] != col[j]:
            if len(by_cols[tuple(sorted((col[i], col[j])))]) >= GRID_AXIS_MIN_LINES:
                suppressed.add((i, j))
        if col[i] == col[j] and row[i] != row[j]:
            if len(by_rows[tuple(sorted((row[i], row[j])))]) >= GRID_AXIS_MIN_LINES:
                suppressed.add((i, j))
        if (
            subtypes is not None
            and subtypes.get((i, j)) != "full_fluorescence_reuse"
            and abs(row[i] - row[j]) == 1
            and abs(col[i] - col[j]) == 1
        ):
            corners = {(row[i], col[j]), (row[j], col[i])}
            shared_neighbors = (adj.get(i, set()) | adj.get(j, set())) - {i, j}
            if any((row[k], col[k]) in corners for k in shared_neighbors):
                suppressed.add((i, j))
    return suppressed


_CH_NAME_TO_IDX = {"blue": 0, "green": 1, "red": 2}


def _active_fluorescence_channels(
    crop: np.ndarray,
    mask: np.ndarray,
    energy: tuple[float, float],
) -> frozenset[str]:
    """Return active fluorescence channels among {'blue', 'green', 'red'}."""
    valid = mask > 0
    if not valid.any():
        return frozenset()
    active: set[str] = set()
    b_vals = crop[:, :, 0][valid]
    if float(b_vals.std()) >= 6.0:
        k = max(1, int(round(0.05 * b_vals.size)))
        b_top = float(np.partition(b_vals, b_vals.size - k)[b_vals.size - k :].mean())
        if b_top >= 24.0:
            active.add("blue")
    ra, ga = energy
    if ga >= MIN_NON_DAPI_ENERGY and float(crop[:, :, 1][valid].std()) >= 6.0:
        active.add("green")
    if ra >= MIN_NON_DAPI_ENERGY and float(crop[:, :, 2][valid].std()) >= 6.0:
        active.add("red")
    return frozenset(active)


def _prepare_fluorescence_panels(
    panel_records: list[tuple[str, tuple[int, int, int, int], np.ndarray]],
) -> list[dict[str, Any]]:
    """Precompute CLAHE SIFT features on active R/G/B channels (original + H-flip)."""
    clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    sift = cv.SIFT_create(nfeatures=600)

    prepared: list[dict[str, Any]] = []
    for fig_name, box, crop in panel_records:
        if not _is_dark_fluorescence(crop):
            continue
        mask = _annotation_mask(crop)
        energy = _non_dapi_energy(crop, mask)
        active = _active_fluorescence_channels(crop, mask, energy)
        if not active:
            continue

        ch_features: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        mask_hflip = cv.flip(mask, 1)
        for ch_name in ("blue", "green", "red"):
            if ch_name not in active:
                continue
            plane = crop[:, :, _CH_NAME_TO_IDX[ch_name]]
            plane_eq = clahe.apply(plane)
            feats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for mode, img_o, mask_o in (
                ("none", plane_eq, mask),
                ("hflip", cv.flip(plane_eq, 1), mask_hflip),
            ):
                kps, desc = sift.detectAndCompute(img_o, mask_o)
                if desc is not None and len(kps) >= 12:
                    xy = np.asarray([k.pt for k in kps], dtype=np.float32)
                    feats[mode] = (xy, desc)
            if "none" in feats:
                ch_features[ch_name] = feats

        if not ch_features:
            continue

        prepared.append(
            {
                "figure": fig_name,
                "box": box,
                "crop": crop,
                "mask": mask,
                "energy": energy,
                "active": active,
                "ch_features": ch_features,
            }
        )
    return prepared


def _match_fluorescence_channel_pair(
    matcher: cv.BFMatcher,
    pa: dict[str, Any],
    pb: dict[str, Any],
    ch_a: str,
    ch_b: str,
    *,
    cross_figure: bool,
    cross_channel: bool,
) -> dict[str, Any] | None:
    """Try original and H-flipped CLAHE SIFT alignment between ch_a of pa and ch_b of pb."""
    fa = pa["ch_features"].get(ch_a)
    fb = pb["ch_features"].get(ch_b)
    if not fa or not fb or "none" not in fa:
        return None

    xy_a, desc_a = fa["none"]
    plane_a = pa["crop"][:, :, _CH_NAME_TO_IDX[ch_a]]
    plane_b_orig = pb["crop"][:, :, _CH_NAME_TO_IDX[ch_b]]
    mask_a = pa["mask"]
    mask_b_orig = pb["mask"]
    ha, wa = plane_a.shape[:2]

    min_inliers = 14 if cross_channel else 12
    min_zncc = 0.78 if cross_channel else (0.70 if (cross_figure or ch_a != "blue") else 0.65)
    min_margin = 0.35 if cross_channel else (0.30 if (cross_figure or ch_a != "blue") else 0.25)

    best: dict[str, Any] | None = None
    for mode in ("none", "hflip"):
        if mode not in fb:
            continue
        mirror = mode == "hflip"
        xy_b, desc_b = fb[mode]
        pairs = matcher.knnMatch(desc_b, desc_a, k=2)
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        if len(good) < min_inliers:
            continue

        src = np.float32([xy_b[m.queryIdx] for m in good])
        dst = np.float32([xy_a[m.trainIdx] for m in good])
        mat, inlier_mask = cv.findHomography(src, dst, cv.RANSAC, 3.0)
        if mat is None or inlier_mask is None:
            continue
        inl = inlier_mask.ravel() > 0
        n_inliers = int(inl.sum())
        if n_inliers < min_inliers:
            continue
        if _inlier_hull_area(src[inl]) < 400.0 or _inlier_hull_area(dst[inl]) < 400.0:
            continue

        s_max, s_min, det = _homography_linear_sv(mat)
        if s_min < 0.4 or s_max > 2.5:
            continue
        if mirror and det <= 0.0:
            # Flip composed with negative-det homography would cancel the reflection.
            continue

        plane_b = cv.flip(plane_b_orig, 1) if mirror else plane_b_orig
        mask_b = cv.flip(mask_b_orig, 1) if mirror else mask_b_orig

        warped_b = cv.warpPerspective(plane_b, mat, (wa, ha))
        warped_mask_b = cv.warpPerspective(
            mask_b, mat, (wa, ha), flags=cv.INTER_NEAREST
        )
        valid = (mask_a > 0) & (warped_mask_b > 0)
        valid_u8 = valid.astype(np.uint8) * 255
        if cv.countNonZero(valid_u8) < 900:
            continue

        hp_a = _highpass(plane_a)
        hp_b = _highpass(warped_b)
        zncc = _zncc(hp_a, hp_b, valid_u8)
        if zncc < min_zncc:
            continue
        null_max = _shifted_null_max(hp_a, hp_b, valid_u8)
        margin = zncc - null_max
        if margin < min_margin:
            continue

        if mirror:
            self_sym = max(
                _self_symmetry(plane_a, mask_a, 1),
                _self_symmetry(plane_b_orig, mask_b_orig, 1),
            )
            if self_sym > MIRROR_MAX_SELF_SYMMETRY or zncc - self_sym < MIRROR_MIN_SELF_SYM_MARGIN:
                continue

        if best is None or zncc > best["zncc"]:
            best = {
                "mirror": mirror,
                "mat": mat,
                "inliers": n_inliers,
                "zncc": zncc,
                "null": null_max,
                "margin": margin,
                "valid_u8": valid_u8,
            }
    return best


def _match_fluorescence_panels(prepared: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run within-figure and cross-figure DAPI + R/G/B + H-flip fluorescence matching."""
    if len(prepared) < 2:
        return []

    matcher = cv.BFMatcher(cv.NORM_L2)
    candidates: list[tuple[int, int, bool, dict[str, Any]]] = []
    same_fig_matches: dict[str, list[tuple[int, int]]] = {}

    for (ia, pa), (ib, pb) in combinations(enumerate(prepared), 2):
        fig_a, fig_b = pa["figure"], pb["figure"]
        box_a, box_b = pa["box"], pb["box"]
        cross_fig = fig_a != fig_b
        if not cross_fig and _intersection_area(box_a, box_b) > 0:
            continue

        active_a = pa["active"]
        active_b = pb["active"]
        energy_a = pa["energy"]
        energy_b = pb["energy"]
        is_proper_subset = (active_a < active_b) or (active_b < active_a)

        # Build prioritized channel pairs to test:
        # 1) Blue-Blue (classic DAPI), 2) Green-Green / Red-Red, 3) Single-channel cross-recolor (G<->R, etc.)
        channel_pairs: list[tuple[str, str, bool]] = []
        if "blue" in active_a and "blue" in active_b:
            channel_pairs.append(("blue", "blue", False))
        if "green" in active_a and "green" in active_b:
            channel_pairs.append(("green", "green", False))
        if "red" in active_a and "red" in active_b:
            channel_pairs.append(("red", "red", False))
        if len(active_a) == 1 and len(active_b) == 1 and active_a != active_b:
            ca_only = next(iter(active_a))
            cb_only = next(iter(active_b))
            channel_pairs.append((ca_only, cb_only, True))

        matched_hit: dict[str, Any] | None = None
        for ch_a, ch_b, cross_ch in channel_pairs:
            res = _match_fluorescence_channel_pair(
                matcher,
                pa,
                pb,
                ch_a,
                ch_b,
                cross_figure=cross_fig,
                cross_channel=cross_ch,
            )
            if res is None:
                continue

            mirror = res["mirror"]
            mat = res["mat"]
            valid_u8 = res["valid_u8"]
            zncc = res["zncc"]
            null_max = res["null"]
            margin = res["margin"]
            n_inliers = res["inliers"]

            if not cross_fig and not mirror and not cross_ch:
                same_fig_matches.setdefault(fig_a, []).append((ia, ib))

            # Unflipped proper-subset splits (DAPI-only vs Merge, Green-only vs Merge,
            # dual-vs-single Merge) are benign same-specimen channel splits (within or Main/Supp).
            if not mirror and is_proper_subset:
                continue

            crop_a = pa["crop"]
            crop_b = cv.flip(pb["crop"], 1) if mirror else pb["crop"]
            ha, wa = crop_a.shape[:2]

            if cross_ch:
                subtype = "cross_channel_recolor_reuse"
                score = min(0.99, 0.82 + 0.17 * max(0.0, zncc - 0.78) / 0.22)
                other_scores: dict[str, float] = {}
                non_dapi_zncc = 0.0
            else:
                if ch_a == "blue" and not mirror:
                    # Preserve Track 4Y / WM-V12 same-marker guards for unflipped DAPI matches.
                    if not _same_marker_channels(energy_a, energy_b):
                        continue
                    ra, ga = energy_a
                    rb, gb = energy_b
                    a_dual_b_single = (ra >= 20.0 and ga >= 20.0) and min(rb, gb) < 8.0
                    b_dual_a_single = (rb >= 20.0 and gb >= 20.0) and min(ra, ga) < 8.0
                    if a_dual_b_single or b_dual_a_single:
                        continue

                # Evaluate the other two channels at the exact aligned transform.
                other_channels = [c for c in ("blue", "green", "red") if c != ch_a]
                other_scores = {}
                for oc in other_channels:
                    cidx = _CH_NAME_TO_IDX[oc]
                    oa = crop_a[:, :, cidx]
                    ob = cv.warpPerspective(crop_b[:, :, cidx], mat, (wa, ha))
                    std_a = float(cv.meanStdDev(oa, mask=valid_u8)[1][0, 0])
                    std_b = float(cv.meanStdDev(ob, mask=valid_u8)[1][0, 0])
                    if max(std_a, std_b) < 4.0:
                        continue
                    if min(std_a, std_b) < 2.0:
                        other_scores[oc] = 0.0
                    else:
                        other_scores[oc] = _zncc(
                            _highpass(oa), _highpass(ob), valid_u8, min_std=1.0
                        )

                non_dapi_zncc = max(other_scores.values()) if other_scores else 0.0

                if non_dapi_zncc < 0.25:
                    subtype = "channel_divergent_reuse"
                    score = min(0.99, 0.80 + 0.19 * max(0.0, zncc - 0.65) / 0.35)
                elif non_dapi_zncc >= 0.50:
                    subtype = "full_fluorescence_reuse"
                    score = min(0.98, 0.78 + 0.20 * max(0.0, zncc - 0.65) / 0.35)
                else:
                    if zncc < 0.72 or margin < 0.30:
                        continue
                    if ch_a == "blue":
                        ra, ga = energy_a
                        rb, gb = energy_b
                        if max(ra, ga) < 24.0 or max(rb, gb) < 24.0:
                            continue
                    subtype = "partial_non_dapi_reuse"
                    score = min(0.95, 0.75 + 0.20 * max(0.0, zncc - 0.72) / 0.28)

            matched_label = f"{ch_a}_vs_{ch_b}" if cross_ch else ch_a
            evidence: dict[str, Any] = {
                "figure": fig_a,
                "subtype": subtype,
                "matched_channel": matched_label,
                "mirror": mirror,
                "box_a": list(box_a),
                "box_b": list(box_b),
                "inliers": n_inliers,
                "dapi_hp_zncc": round(zncc, 4),
                "dapi_null_max": round(null_max, 4),
                "dapi_margin": round(margin, 4),
                "non_dapi_zncc": round(non_dapi_zncc, 4),
                "green_zncc": round(other_scores["green"], 4) if "green" in other_scores else None,
                "red_zncc": round(other_scores["red"], 4) if "red" in other_scores else None,
                "blue_zncc": round(other_scores["blue"], 4) if "blue" in other_scores else None,
                "matrix": [[round(float(v), 6) for v in row] for row in mat],
            }
            if cross_fig:
                evidence["figure_a"] = fig_a
                evidence["figure_b"] = fig_b
                evidence["cross_figure"] = True
            mirror_tag = " [hflip]" if mirror else ""
            summary = (
                f"Fluorescence {matched_label} match ({subtype}{mirror_tag}): "
                f"hp_zncc={zncc:.2f} (margin={margin:.2f}), other_zncc={non_dapi_zncc:.2f}"
            )
            matched_hit = _make_hit(
                rule="dapi_channel_mismatch",
                score=score,
                summary=summary,
                evidence=evidence,
            )
            break

        if matched_hit is not None:
            candidates.append((ia, ib, cross_fig, matched_hit))

    # Apply systematic 3-row / 2x2 grid suppression per figure on unflipped same-figure matches.
    suppressed_global: set[tuple[int, int]] = set()
    for fig, pairs in same_fig_matches.items():
        fig_indices = sorted({idx for pair in pairs for idx in pair})
        idx_map = {g: l for l, g in enumerate(fig_indices)}
        local_boxes = [prepared[g]["box"] for g in fig_indices]
        local_matches = [(idx_map[i], idx_map[j]) for i, j in pairs]
        local_subtypes = {
            (idx_map[ia], idx_map[ib]): hit["evidence_json"]["subtype"]
            for ia, ib, cfig, hit in candidates
            if not cfig and prepared[ia]["figure"] == fig and ia in idx_map and ib in idx_map
            and not hit["evidence_json"].get("mirror")
        }
        local_sup = _systematic_grid_pairs(local_boxes, local_matches, subtypes=local_subtypes)
        for li, lj in local_sup:
            gi, gj = fig_indices[li], fig_indices[lj]
            suppressed_global.add((min(gi, gj), max(gi, gj)))

    return [
        hit
        for ia, ib, cfig, hit in candidates
        if cfig
        or hit["evidence_json"].get("mirror")
        or (min(ia, ib), max(ia, ib)) not in suppressed_global
    ]


def detect_dapi_channel_mismatch(
    image: str | Path | np.ndarray,
    *,
    caption: str = "",
    panel_boxes: list[tuple[int, int, int, int]] | None = None,
    figure_name: str = "",
) -> list[dict[str, Any]]:
    """Detect DAPI/fluorescence channel reuse (including H-flip and R/G/B channels).

    Isolates dark-background fluorescence panels, applies CLAHE
    (``clipLimit=3.0, tileGridSize=(8, 8)``) to active channels, masks corner
    text/scale bars, and runs SIFT + RANSAC matching (original and H-flipped)
    across distinct subpanels. Verifies aligned match via border-trimmed
    high-pass ZNCC against a shifted-offset null, then measures the remaining
    channels at the exact aligned transform.
    """
    if caption and COSTAIN_CAPTION_RX.search(caption):
        return []

    img, loaded_name = _load_image(image)
    fig_name = figure_name or loaded_name
    if is_reprint_or_abstract_figure(fig_name, caption):
        return []
    panels = extract_panels(img, panel_boxes=panel_boxes)
    prepared = _prepare_fluorescence_panels([(fig_name, box, crop) for box, crop in panels])
    return _match_fluorescence_panels(prepared)


# ---------------------------------------------------------------------------
# Detector 2: Scale-Bar Conflict Detector
# ---------------------------------------------------------------------------


def parse_scale_label_um(text: str | None) -> tuple[float, str] | None:
    """Parse scale-bar text into ``(value_in_um, matched_label)`` or ``None``."""
    if not text:
        return None
    m = SCALE_LABEL_RX.search(text)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if val <= 0 or unit not in _UNIT_TO_UM:
        return None
    return val * _UNIT_TO_UM[unit], m.group(0).strip()


def _ocr_scale_label_from_crop(crop: np.ndarray) -> str | None:
    """Extract a scale-bar text label from corner ROIs using tesseract if installed."""
    if not tesseract_available():
        return None
    h, w = crop.shape[:2]
    rh = max(24, int(round(0.32 * h)))
    rw = max(48, int(round(0.45 * w)))
    corners = [
        crop[h - rh : h, w - rw : w],  # bottom-right (most common)
        crop[h - rh : h, 0:rw],        # bottom-left
        crop[0:rh, w - rw : w],        # top-right
        crop[0:rh, 0:rw],              # top-left
    ]
    candidates = []
    for roi in corners:
        gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        up = cv.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv.INTER_CUBIC)
        # Try both polarities (white text on dark, black text on bright).
        candidates += [
            cv.threshold(up, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)[1],
            cv.threshold(255 - up, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)[1],
        ]
    res = _run_tesseract(candidates, "--psm", "6", timeout=5)
    if res and res.returncode == 0 and res.stdout.count("\f") == len(candidates):
        texts = res.stdout.split("\f")
        return next((t.strip() for t in texts if parse_scale_label_um(t)), None)
    for proc in candidates:
        res = _run_tesseract([proc], "--psm", "6", timeout=5)
        if res is None:
            return None
        if res.returncode == 0 and parse_scale_label_um(res.stdout):
            return res.stdout.strip()
    return None


def measure_scale_bar_px(crop: np.ndarray) -> float | None:
    """Measure the pixel length of a horizontal scale bar in corner ROIs."""
    h, w = crop.shape[:2]
    if min(h, w) < 24:
        return None
    bgr = cv.cvtColor(crop, cv.COLOR_GRAY2BGR) if crop.ndim == 2 else crop
    rh = max(24, int(round(0.35 * h)))
    rw = max(40, int(round(0.55 * w)))
    corners = [
        (0, bgr[h - rh : h, w - rw : w]),  # bottom-right
        (1, bgr[h - rh : h, 0:rw]),        # bottom-left
        (2, bgr[0:rh, w - rw : w]),        # top-right
        (3, bgr[0:rh, 0:rw]),              # top-left
    ]

    best_score = -1.0
    best_len: float | None = None

    for priority, roi in corners:
        roi_h, roi_w = roi.shape[:2]
        lo = roi.min(axis=2)
        hi = roi.max(axis=2)
        mean_lum = float(cv.cvtColor(roi, cv.COLOR_BGR2GRAY).mean())

        masks = [(lo >= 210).astype(np.uint8)]
        if mean_lum > 80.0:
            masks.append((hi <= 40).astype(np.uint8))

        for binary in masks:
            n_labels, _, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)
            for idx in range(1, n_labels):
                bw = int(stats[idx, cv.CC_STAT_WIDTH])
                bh = int(stats[idx, cv.CC_STAT_HEIGHT])
                area = int(stats[idx, cv.CC_STAT_AREA])
                if bw < 12 or bw > int(0.70 * roi_w):
                    continue
                if bh < 1 or bh > max(14, int(0.10 * h)):
                    continue
                aspect = bw / max(bh, 1)
                if aspect < 4.0:
                    continue
                fill = area / max(bw * bh, 1)
                if fill < 0.72:
                    continue
                # Prefer solid, elongated bars in bottom-right / bottom-left corners.
                cand_score = fill * math.log1p(bw) * (1.25 if priority < 2 else 1.0)
                if cand_score > best_score:
                    best_score = cand_score
                    best_len = float(bw)

    return best_len


def detect_scale_bar_conflict(
    crop_a: np.ndarray,
    crop_b: np.ndarray,
    homography_scale: float,
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    bar_px_a: float | None = None,
    bar_px_b: float | None = None,
    box_a: tuple[int, int, int, int] | None = None,
    box_b: tuple[int, int, int, int] | None = None,
    figure_name: str = "",
    figure_a: str = "",
    figure_b: str = "",
    read_label: Callable[[np.ndarray], str | None] = _ocr_scale_label_from_crop,
) -> dict[str, Any] | None:
    """Detect magnification conflict between SIFT homography and printed scale bars.

    Parameters
    ----------
    crop_a, crop_b:
        Matched panel crops (BGR or grayscale numpy arrays).
    homography_scale:
        Ratio of feature pixel size in ``crop_b`` relative to ``crop_a``
        (``> 1`` means features in B appear larger in pixels than in A).
    label_a, label_b:
        Optional pre-extracted OCR scale labels (e.g. ``"100 µm"``, ``"50 µm"``).
        When omitted, falls back to ``tesseract`` if installed.
    bar_px_a, bar_px_b:
        Optional pre-measured scale-bar pixel widths. When omitted, measured
        automatically from corner ROIs.
    """
    if homography_scale <= 0 or not math.isfinite(homography_scale):
        return None

    txt_a = label_a if label_a is not None else read_label(crop_a)
    parsed_a = parse_scale_label_um(txt_a)
    if parsed_a is None:
        return None
    txt_b = label_b if label_b is not None else read_label(crop_b)
    parsed_b = parse_scale_label_um(txt_b)
    if parsed_b is None:
        return None

    um_a, raw_label_a = parsed_a
    um_b, raw_label_b = parsed_b

    px_a = bar_px_a if bar_px_a is not None else measure_scale_bar_px(crop_a)
    px_b = bar_px_b if bar_px_b is not None else measure_scale_bar_px(crop_b)

    assumed_equal_bar = False
    if px_a is not None and px_b is not None and px_a > 0 and px_b > 0:
        implied_scale_ratio = (px_b / um_b) / (px_a / um_a)
    elif abs(um_a - um_b) > 1e-9:
        # Fallback when bar lines couldn't be measured: assume equal bar pixel lengths.
        implied_scale_ratio = um_a / um_b
        assumed_equal_bar = True
    else:
        return None

    if implied_scale_ratio <= 0:
        return None

    discrepancy = max(
        implied_scale_ratio / homography_scale,
        homography_scale / implied_scale_ratio,
    )
    if discrepancy < 1.8:
        return None

    score = min(0.99, 0.85 + 0.14 * min(1.0, (discrepancy - 1.8) / 2.2))
    fig_a = figure_a or figure_name
    fig_b = figure_b or figure_name
    evidence: dict[str, Any] = {
        "figure": figure_name or fig_a,
        "box_a": list(box_a) if box_a is not None else None,
        "box_b": list(box_b) if box_b is not None else None,
        "label_a": raw_label_a,
        "label_b": raw_label_b,
        "um_a": round(um_a, 4),
        "um_b": round(um_b, 4),
        "bar_px_a": round(px_a, 2) if px_a is not None else None,
        "bar_px_b": round(px_b, 2) if px_b is not None else None,
        "bar_length_assumed_equal": assumed_equal_bar,
        "homography_scale": round(float(homography_scale), 4),
        "implied_scale_ratio": round(float(implied_scale_ratio), 4),
        "discrepancy_ratio": round(float(discrepancy), 4),
    }
    if fig_a and fig_b and fig_a != fig_b:
        evidence["figure_a"] = fig_a
        evidence["figure_b"] = fig_b
        evidence["cross_figure"] = True
    summary = (
        f"Scale-bar conflict ({raw_label_a} vs {raw_label_b}): "
        f"implied_scale={implied_scale_ratio:.2f}x vs homography={homography_scale:.2f}x "
        f"(discrepancy={discrepancy:.2f}x)"
    )
    return _make_hit(
        rule="scale_bar_conflict",
        score=score,
        summary=summary,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Detector 3: Mirror + Anisotropic Affine Microscopy Grid Pass
# ---------------------------------------------------------------------------


def _is_diagonal_transpose_matrix(a_eff: np.ndarray) -> bool:
    """Return True if 2x2 matrix A_eff is close to [[0, ±1], [±1, 0]] up to scale."""
    det = abs(float(np.linalg.det(a_eff)))
    if det < 1e-6:
        return False
    norm = a_eff / math.sqrt(det)
    diag_small = abs(norm[0, 0]) < 0.25 and abs(norm[1, 1]) < 0.25
    off_unit = abs(abs(norm[0, 1]) - 1.0) < 0.25 and abs(abs(norm[1, 0]) - 1.0) < 0.25
    return diag_small and off_unit


def _is_symmetric_matrix_panel(crop: np.ndarray) -> bool:
    """Return True if a panel is symmetric across its main or anti-diagonal (Hi-C)."""
    h, w = crop.shape[:2]
    if max(h, w) > 1.25 * min(h, w):
        return False
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    side = min(128, h, w)
    sq = cv.resize(gray, (side, side), interpolation=cv.INTER_AREA).astype(np.float32)
    if float(sq.std()) < 5.0:
        return False
    # Trim border ticks/labels
    t = max(4, side // 12)
    core = sq[t:-t, t:-t]
    if float(core.std()) < 4.0:
        return False
    main_corr = float(np.corrcoef(core.ravel(), core.T.ravel())[0, 1])
    anti = np.rot90(core.T, 2)
    anti_corr = float(np.corrcoef(core.ravel(), anti.ravel())[0, 1])
    return max(main_corr, anti_corr) >= 0.65


GRAPHICAL_ABSTRACT_RX = re.compile(
    r"(?:^|[/\\])(?:ga\d+|graphical[_-]?abstract)\b", re.IGNORECASE
)
# WM-V12-596: schematics, 3D structure renders, embeddings and whole-animal
# imaging legitimately repeat/mirror motifs.
MIRROR_SKIP_CAPTION_RX = re.compile(
    r"graphical\s+abstract|schematic|illustration|workflow|\bumap\b|t-?sne|\bpdb\b|"
    r"electrostatic\s+surface|pymol|chimerax|\bivis\b|"
    r"in\s+vivo\s+(?:fluorescence\s+|bioluminescence\s+)?imaging|"
    r"data\s+augmentation|horizontal\s+flip|parcellation|connectome|\bfmri\b|"
    r"x-?ray\s+diffraction|2d\s+class\s+averages?|enantiomers?|\bchiral\b",
    re.IGNORECASE,
)
# Correction/erratum reprints re-show figures that were already published.
REPRINT_NAME_RX = re.compile(r"Figa_HTML|graphical[_-]?abstract|(?:^|[/\\])(?:ga|fx)\d+\b", re.IGNORECASE)
REPRINT_CAPTION_RX = re.compile(
    r"original\s+figure|corrected\s+figure|incorrect\s+fig(?:ure)?|graphical\s+abstract", re.IGNORECASE
)
CORRECTION_ARTICLE_TYPES = frozenset({"correction", "erratum", "retraction"})


def is_reprint_or_abstract_figure(figure_name: str = "", caption: str = "") -> bool:
    """True for graphical abstracts and correction 'original/corrected figure' reprints."""
    return bool(
        (figure_name and REPRINT_NAME_RX.search(figure_name))
        or (caption and REPRINT_CAPTION_RX.search(caption))
    )


def is_correction_article_xml(xml: bytes | str) -> bool:
    """True if the JATS root article-type is correction/erratum/retraction."""
    head = xml[:4096] if isinstance(xml, str) else xml[:4096].decode("utf-8", "ignore")
    m = re.search(r"<article\b[^>]*?\barticle-type\s*=\s*[\"']([^\"']+)[\"']", head)
    return bool(m and m.group(1).strip().lower() in CORRECTION_ARTICLE_TYPES)


def _tile_hp_zncc_min(
    hp_a: np.ndarray, hp_b: np.ndarray, valid_u8: np.ndarray, min_pixels: int = 100
) -> float | None:
    """Minimum high-pass ZNCC over a 2x2 grid of the valid overlap.

    Uniform ~0.95+ means pixel-identical reuse; patchy values (~0.45) suggest
    serial sections. Tiles with fewer than ``min_pixels`` valid pixels are skipped.
    """
    h, w = valid_u8.shape[:2]
    ys, xs = (0, h // 2, h), (0, w // 2, w)
    vals = []
    for i in range(2):
        for j in range(2):
            sl = (slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
            tile_mask = np.ascontiguousarray(valid_u8[sl])
            if cv.countNonZero(tile_mask) < min_pixels:
                continue
            z = _zncc(
                np.ascontiguousarray(hp_a[sl]),
                np.ascontiguousarray(hp_b[sl]),
                tile_mask,
                min_pixels=min_pixels,
            )
            if z > -1.0:
                vals.append(z)
    return min(vals) if vals else None


MIRROR_MIN_PANEL_SIDE = 100
MIRROR_MAX_SELF_SYMMETRY = 0.60
MIRROR_MIN_SELF_SYM_MARGIN = 0.15
MIRROR_MIN_ANISOTROPY = 1.35
MIRROR_MAX_NULL = 0.15


def _is_vector_or_low_entropy_panel(crop: np.ndarray) -> bool:
    """Reject flat-colour / bilevel vector art and chart tiles (not photographic texture)."""
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64) / gray.size
    if int((hist >= 2e-4).sum()) < 32:
        return True
    return float(np.sort(hist)[-3:].sum()) > 0.85


MIRROR_WHITE_LEVEL = 252
MIRROR_MAX_WHITE_FRACTION = 0.45
# anisotropic_affine needs a stricter bar so white-lumen H&E/IHC and light-background
# photos survive, while white-canvas tSNE/UMAP and axis-tick strips are rejected.
ANISO_MAX_WHITE_FRACTION = 0.60
SHEAR_BIMODAL_FRACTION = 0.70


def _is_pure_horizontal_shear(a_eff: np.ndarray) -> bool:
    """Unit diagonal, no vertical shear, material horizontal shear (italic-font look)."""
    return bool(
        abs(a_eff[0, 0] - 1.0) < 0.04
        and abs(a_eff[1, 1] - 1.0) < 0.04
        and abs(a_eff[1, 0]) < 0.04
        and abs(a_eff[0, 1]) > 0.10
    )


def _is_bimodal_bw_hatching(lum: np.ndarray, valid_u8: np.ndarray) -> bool:
    """True for black-and-white hatching/line-art: >=70% near white/black WITH >=10% black ink."""
    vals = lum[valid_u8 > 0]
    if vals.size == 0:
        return False
    dark = float((vals <= 30).mean())
    bright = float((vals >= 245).mean())
    return dark >= 0.10 and (dark + bright) >= SHEAR_BIMODAL_FRACTION


def _is_bimodal_text_patch(lum: np.ndarray, valid_u8: np.ndarray) -> bool:
    """>=70% of matched pixels are near pure white (>=245) or near pure black (<=30)."""
    vals = lum[valid_u8 > 0]
    if vals.size == 0:
        return False
    return float(((vals >= 245) | (vals <= 30)).mean()) >= SHEAR_BIMODAL_FRACTION
NEURO_HEMISPHERE_CAPTION_RX = re.compile(
    r"\b(?:left|right)\s+hemispheres?\b|\bfNIRS\b|\bFreeSurfer\b|\btractography\b|"
    r"\bMNI\b|\bcortical\s+surface\b",
    re.IGNORECASE,
)


def _pure_white_fraction(crop: np.ndarray) -> float:
    """Fraction of clipped pure-digital-white pixels (all channels >= 252)."""
    white = crop >= MIRROR_WHITE_LEVEL
    if white.ndim == 3:
        white = white.all(axis=2)
    return float(white.mean())


def _self_symmetry(lum: np.ndarray, mask: np.ndarray, flip_code: int) -> float:
    """High-pass ZNCC of a panel against its own flip (glyph/icon/tile symmetry)."""
    hp = _highpass(lum)
    m = ((mask > 0) & (cv.flip(mask, flip_code) > 0)).astype(np.uint8) * 255
    return _zncc(hp, cv.flip(hp, flip_code), m)


def _prepare_mirror_panels(
    panel_records: list[tuple[str, tuple[int, int, int, int], np.ndarray, bool, bool]],
) -> list[dict[str, Any]]:
    """Precompute CLAHE SIFT features (original, hflip, vflip) for mirror/anisotropic matching."""
    clahe = cv.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    sift = cv.SIFT_create(nfeatures=600)

    prepared: list[dict[str, Any]] = []
    for fig_name, box, crop, hic_caption, neuro_caption in panel_records:
        if min(box[2], box[3]) < MIRROR_MIN_PANEL_SIDE:
            continue
        if _is_text_or_flat_panel(crop) or _is_vector_or_low_entropy_panel(crop):
            continue
        lum = _lightness(crop)
        mask = _annotation_mask(crop)
        norm = clahe.apply(lum)

        orientations = {}
        for mode, flip_code in (("none", None), ("hflip", 1), ("vflip", 0)):
            im_o = norm if flip_code is None else cv.flip(norm, flip_code)
            m_o = mask if flip_code is None else cv.flip(mask, flip_code)
            kps, desc = sift.detectAndCompute(im_o, m_o)
            if desc is not None and len(kps) >= 16:
                xy = np.asarray([k.pt for k in kps], dtype=np.float32)
                orientations[mode] = (xy, desc)
        if "none" not in orientations:
            continue
        prepared.append(
            {
                "figure": fig_name,
                "box": box,
                "crop": crop,
                "lum": lum,
                "mask": mask,
                "orientations": orientations,
                "mean_lum": float(lum.mean()),
                "sym_matrix": _is_symmetric_matrix_panel(crop),
                "white_frac": _pure_white_fraction(crop),
                "hic_caption": hic_caption,
                "neuro_caption": neuro_caption,
            }
        )
    return prepared


def _match_mirror_panels(prepared: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run within-figure and cross-figure mirror / anisotropic affine overlap detection."""
    if len(prepared) < 2:
        return []

    matcher = cv.BFMatcher(cv.NORM_L2)
    hits: list[dict[str, Any]] = []

    for pa, pb in combinations(prepared, 2):
        fig_a, fig_b = pa["figure"], pb["figure"]
        box_a, box_b = pa["box"], pb["box"]
        cross_fig = fig_a != fig_b
        if not cross_fig and _intersection_area(box_a, box_b) > 0:
            continue

        lum_a, mask_a, orient_a = pa["lum"], pa["mask"], pa["orientations"]
        lum_b, mask_b, orient_b = pb["lum"], pb["mask"], pb["orientations"]
        mean_a, mean_b = pa["mean_lum"], pb["mean_lum"]
        sym_a, sym_b = pa["sym_matrix"], pb["sym_matrix"]
        white_a, white_b = pa["white_frac"], pb["white_frac"]
        hic_caption = pa["hic_caption"] or pb["hic_caption"]
        neuro_caption = pa["neuro_caption"] or pb["neuro_caption"]

        xy_a, desc_a = orient_a["none"]
        ha, wa = lum_a.shape[:2]

        best_hit: dict[str, Any] | None = None

        for mode, flip_code in (("hflip", 1), ("vflip", 0), ("none", None)):
            if mode not in orient_b:
                continue
            xy_b, desc_b = orient_b[mode]
            pairs = matcher.knnMatch(desc_b, desc_a, k=2)
            good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
            if len(good) < 16:
                continue

            src = np.float32([xy_b[m.queryIdx] for m in good])
            dst = np.float32([xy_a[m.trainIdx] for m in good])
            mat, inlier_mask = cv.estimateAffine2D(
                src, dst, method=cv.RANSAC, ransacReprojThreshold=3.0
            )
            if mat is None or inlier_mask is None:
                continue
            inl = inlier_mask.ravel() > 0
            n_inliers = int(inl.sum())
            if n_inliers < 16:
                continue
            if _inlier_hull_area(src[inl]) < 500.0 or _inlier_hull_area(dst[inl]) < 500.0:
                continue

            # Compose flip matrix into effective linear transform A_eff (unflipped B -> A).
            a_lin = np.asarray(mat[:, :2], dtype=np.float64)
            if mode == "hflip":
                f_mat = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
            elif mode == "vflip":
                f_mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
            else:
                f_mat = np.eye(2, dtype=np.float64)
            a_eff = a_lin @ f_mat

            s_max, s_min, det_a = _homography_linear_sv(a_eff)
            if s_min < 0.5 or s_max > 2.2:
                continue
            anisotropy = s_max / max(s_min, 1e-6)

            is_mirror = mode in ("hflip", "vflip") and det_a < 0.0
            is_anisotropic = (
                mode == "none" and det_a > 0.0 and anisotropy >= MIRROR_MIN_ANISOTROPY
            )
            if not (is_mirror or is_anisotropic):
                continue

            # Exclude symmetric Hi-C diagonal transpose matches.
            if _is_diagonal_transpose_matrix(a_eff) and (
                sym_a or sym_b or hic_caption
            ):
                continue

            lum_b_o = lum_b if flip_code is None else cv.flip(lum_b, flip_code)
            mask_b_o = mask_b if flip_code is None else cv.flip(mask_b, flip_code)
            warped_b = cv.warpAffine(lum_b_o, mat, (wa, ha))
            warped_mb = cv.warpAffine(
                mask_b_o, mat, (wa, ha), flags=cv.INTER_NEAREST
            )
            valid_u8 = (((mask_a > 0) & (warped_mb > 0)).astype(np.uint8)) * 255
            if cv.countNonZero(valid_u8) < 1200:
                continue

            hp_a = _highpass(lum_a)
            hp_b = _highpass(warped_b)
            hp_zncc = _zncc(hp_a, hp_b, valid_u8)
            null_max = _shifted_null_max(hp_a, hp_b, valid_u8)
            margin = hp_zncc - null_max

            # Stricter threshold for dark-background panels to suppress low-margin FPs.
            is_dark = min(mean_a, mean_b) < 60.0
            min_zncc = 0.72 if is_dark else 0.65
            min_margin = 0.30 if is_dark else 0.25
            if hp_zncc < min_zncc or margin < min_margin:
                continue
            if (
                null_max >= MIRROR_MAX_NULL
                or hp_zncc < 0.45
                or hp_zncc < 4.0 * max(null_max, 0.03)
            ):
                continue

            if is_mirror and neuro_caption:
                continue
            if is_mirror and min(white_a, white_b) >= MIRROR_MAX_WHITE_FRACTION:
                continue

            if is_anisotropic:
                if min(white_a, white_b) >= ANISO_MAX_WHITE_FRACTION:
                    continue
                if _is_pure_horizontal_shear(a_eff) and _is_bimodal_text_patch(lum_a, valid_u8):
                    continue

            if is_mirror:
                if _is_bimodal_bw_hatching(lum_a, valid_u8) and _is_bimodal_bw_hatching(lum_b, mask_b):
                    continue
                self_sym = max(
                    _self_symmetry(lum, msk, code)
                    for lum, msk in ((lum_a, mask_a), (lum_b, mask_b))
                    for code in (0, 1)
                )
                if (
                    self_sym > MIRROR_MAX_SELF_SYMMETRY
                    or hp_zncc - self_sym < MIRROR_MIN_SELF_SYM_MARGIN
                ):
                    continue

            tile_min = _tile_hp_zncc_min(hp_a, hp_b, valid_u8)
            if is_mirror:
                t_type = "mirror_horizontal" if mode == "hflip" else "mirror_vertical"
                if anisotropy >= 1.08:
                    t_type += "_anisotropic"
            else:
                t_type = "anisotropic_affine"

            score = min(
                0.99,
                0.80 + 0.12 * max(0.0, hp_zncc - min_zncc) / (1.0 - min_zncc)
                + 0.07 * min(1.0, (margin - min_margin) / 0.35),
            )
            evidence: dict[str, Any] = {
                "figure": fig_a,
                "transform_type": t_type,
                "box_a": list(box_a),
                "box_b": list(box_b),
                "det": round(det_a, 4),
                "singular_values": [round(s_max, 4), round(s_min, 4)],
                "anisotropy": round(anisotropy, 4),
                "inliers": n_inliers,
                "hp_zncc": round(hp_zncc, 4),
                "null_max": round(null_max, 4),
                "margin": round(margin, 4),
                "tile_hp_zncc_min": (
                    None if tile_min is None else round(float(tile_min), 4)
                ),
                "affine_matrix": [[round(float(v), 6) for v in row] for row in mat],
            }
            if cross_fig:
                evidence["figure_a"] = fig_a
                evidence["figure_b"] = fig_b
                evidence["cross_figure"] = True
            summary = (
                f"Mirror/anisotropic overlap ({t_type}): hp_zncc={hp_zncc:.2f} "
                f"(margin={margin:.2f}), sv=[{s_max:.2f}, {s_min:.2f}], det={det_a:.2f}"
            )
            cand = _make_hit(
                rule="mirror_affine_overlap",
                score=score,
                summary=summary,
                evidence=evidence,
            )
            if best_hit is None or cand["score"] > best_hit["score"]:
                best_hit = cand

        if best_hit is not None:
            hits.append(best_hit)

    return hits


def detect_mirror_affine_overlap(
    image: str | Path | np.ndarray,
    *,
    caption: str = "",
    panel_boxes: list[tuple[int, int, int, int]] | None = None,
    figure_name: str = "",
) -> list[dict[str, Any]]:
    """Detect mirrored (det(A) < 0) and anisotropic affine microscopy overlaps.

    Tests SIFT against original, horizontally-flipped, and vertically-flipped
    copies of each subpanel, estimates a 2D affine transform via RANSAC,
    verifies high-pass ZNCC against a shifted-offset null, and excludes
    symmetric Hi-C diagonal transpose self-matches and dark-background
    low-margin false positives.
    """
    img, loaded_name = _load_image(image)
    fig_name = figure_name or loaded_name
    if GRAPHICAL_ABSTRACT_RX.search(fig_name) or is_reprint_or_abstract_figure(fig_name, caption):
        return []
    if caption and MIRROR_SKIP_CAPTION_RX.search(caption):
        return []
    hic_caption = bool(caption and HIC_CAPTION_RX.search(caption))
    neuro_caption = bool(caption and NEURO_HEMISPHERE_CAPTION_RX.search(caption))
    panels = extract_panels(
        img, panel_boxes=panel_boxes, min_side=MIRROR_MIN_PANEL_SIDE
    )
    prepared = _prepare_mirror_panels(
        [(fig_name, box, crop, hic_caption, neuro_caption) for box, crop in panels]
    )
    return _match_mirror_panels(prepared)


# ---------------------------------------------------------------------------
# Detector 4: Western-Blot Densitometry Number-Strip Duplicate Detector
# ---------------------------------------------------------------------------


def _is_nontrivial_decimal(raw_token: str) -> bool:
    """Return True if token is an explicit non-integer decimal (e.g. '3.6', '0.3')."""
    if "." not in raw_token:
        return False
    try:
        val = float(raw_token)
    except ValueError:
        return False
    return abs(val - round(val)) > 1e-9


def _is_trivial_sequence(values: list[float], raw_tokens: list[str]) -> bool:
    """Exclude monotonic sequences (1 2 3 4), arithmetic/dose ladders, and MW ladders."""
    n = len(values)
    if n < 3:
        return True
    # Constant sequence (e.g. 1.0, 1.0, 1.0)
    if max(values) - min(values) < 1e-9:
        return True

    # Arithmetic progression (e.g. 1 2 3 4, 0 0.5 1.0 1.5, 0.1 0.2 0.3 0.4)
    diffs = [values[i + 1] - values[i] for i in range(n - 1)]
    if max(abs(d - diffs[0]) for d in diffs) <= 1e-6:
        return True

    # Strictly monotonic geometric / power-of-10 / dose ladder
    if all(v > 0 for v in values):
        ratios = [values[i + 1] / values[i] for i in range(n - 1)]
        if max(abs(r - ratios[0]) for r in ratios) <= 1e-4:
            return True

    # Standard molecular-weight ladder or pure monotonic integer sequence
    all_int = all(not _is_nontrivial_decimal(tok) for tok in raw_tokens)
    if all_int:
        int_vals = [int(round(v)) for v in values]
        if all(d > 0 for d in diffs) or all(d < 0 for d in diffs):
            return True
        mw_hits = sum(1 for v in int_vals if v in STANDARD_MW_LADDER)
        if mw_hits >= math.ceil(0.75 * n):
            return True

    return False


def _parse_densitometry_row(text: str) -> tuple[tuple[float, ...], list[str], int] | None:
    """Parse a text line into ``(canonical_floats, raw_tokens, nontrivial_dec_count)``."""
    if not text or NON_DENSITOMETRY_LINE_RX.search(text):
        return None
    raw_tokens = NUMBER_TOKEN_RX.findall(text)
    if len(raw_tokens) < 3:
        return None
    values = [round(float(t), 4) for t in raw_tokens]
    nontrivial = sum(1 for t in raw_tokens if _is_nontrivial_decimal(t))
    if nontrivial < 2:
        return None
    if _is_trivial_sequence(values, raw_tokens):
        return None
    return tuple(values), raw_tokens, nontrivial


def _normalize_bbox(entry: dict[str, Any], fallback_idx: int) -> tuple[float, float, float, float]:
    """Return ``(x, y, w, h)`` from an OCR line dict."""
    box = entry.get("bbox") or entry.get("box")
    if box is None or len(box) != 4:
        return (0.0, float(fallback_idx * 30), 100.0, 20.0)
    x, y, w, h = (float(v) for v in box)
    return (x, y, max(w, 1.0), max(h, 1.0))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-6)


def _extract_ocr_lines_from_image(image: np.ndarray) -> list[dict[str, Any]]:
    """Run tesseract TSV OCR on a figure image if tesseract is installed."""
    if not tesseract_available():
        return []
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    res = _run_tesseract([gray], "--psm", "11", "tsv", timeout=15)
    if res is None or res.returncode != 0 or not res.stdout:
        return []

    grouped: dict[tuple[str, str, str], list[tuple[int, int, int, int, str]]] = {}
    for line in res.stdout.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        text = parts[11].strip()
        if not text:
            continue
        key = (parts[2], parts[3], parts[4])  # block_num, par_num, line_num
        try:
            x, y, w, h = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
        except ValueError:
            continue
        grouped.setdefault(key, []).append((x, y, w, h, text))

    out: list[dict[str, Any]] = []
    for words in grouped.values():
        words.sort(key=lambda t: t[0])
        x0 = min(w[0] for w in words)
        y0 = min(w[1] for w in words)
        x1 = max(w[0] + w[2] for w in words)
        y1 = max(w[1] + w[3] for w in words)
        out.append(
            {
                "text": " ".join(w[4] for w in words),
                "bbox": [x0, y0, x1 - x0, y1 - y0],
            }
        )
    return out


def _cluster_rows_into_blocks(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group parsed densitometry rows into distinct blot blocks/panels."""
    # If callers provided explicit panel/block labels, honor them directly.
    if all(r.get("block_id") is not None for r in rows):
        blocks: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            blocks.setdefault(str(r["block_id"]), []).append(r)
        return blocks

    # Step 1: cluster into columns by horizontal x-overlap.
    cols: list[list[dict[str, Any]]] = []
    for r in sorted(rows, key=lambda item: (item["bbox"][0], item["bbox"][1])):
        rx, _, rw, _ = r["bbox"]
        placed = False
        for col in cols:
            cx0 = min(item["bbox"][0] for item in col)
            cx1 = max(item["bbox"][0] + item["bbox"][2] for item in col)
            overlap = min(rx + rw, cx1) - max(rx, cx0)
            if overlap > 0.25 * min(rw, cx1 - cx0):
                col.append(r)
                placed = True
                break
        if not placed:
            cols.append([r])

    # Step 2: within each column, split on large vertical gaps or repeated sequences.
    blocks = {}
    b_idx = 0
    for col in cols:
        col.sort(key=lambda item: item["bbox"][1])
        gaps = [
            col[i + 1]["bbox"][1] - (col[i]["bbox"][1] + col[i]["bbox"][3])
            for i in range(len(col) - 1)
        ]
        pos_gaps = [g for g in gaps if g > 0]
        med_gap = float(np.median(pos_gaps)) if pos_gaps else 0.0
        gap_thresh = max(120.0, 2.8 * med_gap) if med_gap > 0 else 120.0

        cur: list[dict[str, Any]] = []
        seen_in_cur: set[tuple[float, ...]] = set()
        for i, item in enumerate(col):
            split_here = False
            if cur:
                prev_gap = gaps[i - 1]
                if prev_gap > gap_thresh or item["seq"] in seen_in_cur:
                    split_here = True
            if split_here:
                blocks[f"block_{b_idx}"] = cur
                b_idx += 1
                cur = []
                seen_in_cur = set()
            cur.append(item)
            seen_in_cur.add(item["seq"])
        if cur:
            blocks[f"block_{b_idx}"] = cur
            b_idx += 1
    return blocks


def _parse_densitometry_blocks_for_figure(
    lines: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    parsed_rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(lines):
        text = str(entry.get("text", "")).strip()
        parsed = _parse_densitometry_row(text)
        if parsed is None:
            continue
        seq, raw_tokens, nontrivial = parsed
        bbox = _normalize_bbox(entry, idx)
        block_id = entry.get("panel") if entry.get("panel") is not None else entry.get("block")

        if any(
            r["seq"] == seq and _bbox_iou(r["bbox"], bbox) >= 0.5
            for r in parsed_rows
        ):
            continue

        parsed_rows.append(
            {
                "seq": seq,
                "raw_tokens": raw_tokens,
                "nontrivial_decimals": nontrivial,
                "text": text,
                "bbox": bbox,
                "block_id": block_id,
            }
        )
    if not parsed_rows:
        return {}
    return _cluster_rows_into_blocks(parsed_rows)


def _match_densitometry_blocks(
    blocks_with_fig: list[tuple[str, str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Compare densitometry blocks across one or more figures."""
    if len(blocks_with_fig) < 2:
        return []
    hits: list[dict[str, Any]] = []
    for (fig_a, id_a, rows_a), (fig_b, id_b, rows_b) in combinations(blocks_with_fig, 2):
        map_a = {r["seq"]: r for r in rows_a}
        map_b = {r["seq"]: r for r in rows_b}
        shared_seqs = sorted(set(map_a) & set(map_b))
        if not shared_seqs:
            continue

        multi_row_match = len(shared_seqs) >= 2
        long_single_match = any(
            len(s) >= 5 and map_a[s]["nontrivial_decimals"] >= 4
            for s in shared_seqs
        )
        if not (multi_row_match or long_single_match):
            continue

        matched_details = [
            {
                "sequence": list(s),
                "text_a": map_a[s]["text"],
                "text_b": map_b[s]["text"],
                "bbox_a": [round(v, 1) for v in map_a[s]["bbox"]],
                "bbox_b": [round(v, 1) for v in map_b[s]["bbox"]],
                "length": len(s),
                "nontrivial_decimals": map_a[s]["nontrivial_decimals"],
            }
            for s in shared_seqs
        ]
        score = min(0.99, 0.88 + 0.04 * min(3, len(shared_seqs)))
        cross_fig = fig_a != fig_b
        evidence: dict[str, Any] = {
            "figure": fig_a,
            "block_a": id_a,
            "block_b": id_b,
            "shared_row_count": len(shared_seqs),
            "trigger": "multi_row" if multi_row_match else "long_single_row",
            "matched_rows": matched_details,
        }
        if cross_fig:
            evidence["figure_a"] = fig_a
            evidence["figure_b"] = fig_b
            evidence["cross_figure"] = True
        seq_preview = "; ".join(
            "/".join(map_a[s]["raw_tokens"]) for s in shared_seqs[:3]
        )
        label_a = f"{fig_a}:{id_a}" if cross_fig else id_a
        label_b = f"{fig_b}:{id_b}" if cross_fig else id_b
        summary = (
            f"Duplicate blot densitometry strip between {label_a} and {label_b}: "
            f"{len(shared_seqs)} identical row(s) [{seq_preview}]"
        )
        hits.append(
            _make_hit(
                rule="blot_densitometry_dup",
                score=score,
                summary=summary,
                evidence=evidence,
            )
        )
    return hits


def detect_blot_densitometry_dup(
    image: str | Path | np.ndarray | None = None,
    *,
    ocr_lines: list[dict[str, Any]] | None = None,
    figure_name: str = "",
) -> list[dict[str, Any]]:
    """Detect duplicated Western-blot densitometry number strips across panels.

    Flags when two distinct blot blocks/panels in the same figure share:
    - ``>= 2`` identical multi-number rows of length ``>= 3`` (each with ``>= 2``
      non-trivial decimals), OR
    - a single identical row of length ``>= 5`` with ``>= 4`` non-trivial decimals.

    Excludes trivial monotonic sequences (``1 2 3 4``), arithmetic/dose ladders,
    and standard molecular-weight ladders (``25 35 55 70 100 130 kDa``).
    """
    fig_name = figure_name
    lines = ocr_lines
    if lines is None:
        if image is None:
            return []
        img, loaded_name = _load_image(image)
        if not fig_name:
            fig_name = loaded_name
        lines = _extract_ocr_lines_from_image(img)

    if not lines:
        return []

    blocks = _parse_densitometry_blocks_for_figure(lines)
    if len(blocks) < 2:
        return []
    return _match_densitometry_blocks(
        [(fig_name, bid, rows) for bid, rows in blocks.items()]
    )


# ---------------------------------------------------------------------------
# Unified Figure & Paper Entry Points
# ---------------------------------------------------------------------------


def _scale_from_hit(hit: dict[str, Any]) -> float | None:
    """Extract B-vs-A homography scale ratio from a SIFT/v12 hit dict."""
    ev = hit.get("evidence_json", hit)
    if "homography_scale" in ev and ev["homography_scale"]:
        return float(ev["homography_scale"])
    if "homography_scale" in hit and hit["homography_scale"]:
        return float(hit["homography_scale"])
    mat = ev.get("matrix") or ev.get("affine_matrix") or hit.get("matrix")
    if mat is None:
        return None
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return None
    det = abs(float(np.linalg.det(arr[:2, :2])))
    if arr.shape == (3, 3) and abs(float(arr[2, 2])) > 1e-9:
        det /= float(arr[2, 2]) ** 2
    if det <= 1e-9:
        return None
    # B -> A homography shrinks B by 1/scale; so feature size ratio (B / A) is 1 / sqrt(|det|).
    return 1.0 / math.sqrt(det)


def _crop_from_box(image: np.ndarray, box: list[int] | tuple[int, int, int, int]) -> np.ndarray | None:
    h, w = image.shape[:2]
    x, y, bw, bh = (int(round(v)) for v in box)
    x1 = max(0, min(w, x))
    y1 = max(0, min(h, y))
    x2 = max(x1, min(w, x + bw))
    y2 = max(y1, min(h, y + bh))
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None
    return image[y1:y2, x1:x2]


def _lookup_image(
    fig_name: str | None,
    images_by_name: dict[str, np.ndarray],
    fallback_img: np.ndarray | None = None,
    fallback_name: str = "",
) -> np.ndarray | None:
    """Resolve a figure name to its BGR image, never cropping from the wrong figure."""
    if not fig_name:
        return fallback_img
    if fig_name in images_by_name:
        return images_by_name[fig_name]
    stem = Path(fig_name).stem
    for name, im in images_by_name.items():
        if Path(name).stem == stem:
            return im
    if fallback_img is not None and (
        not fallback_name or fig_name == fallback_name or stem == Path(fallback_name).stem
    ):
        return fallback_img
    return None


def _pixel_key(image: np.ndarray) -> tuple[tuple[int, ...], bytes]:
    return image.shape, hashlib.sha256(image.tobytes()).digest()


def _run_scale_bar_checks(
    candidate_pairs: list[dict[str, Any]],
    images_by_name: dict[str, np.ndarray],
    *,
    default_img: np.ndarray | None = None,
    default_fig_name: str = "",
) -> list[dict[str, Any]]:
    """Run scale-bar conflict verification cropping box_a from fig_a and box_b from fig_b."""
    hits: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, tuple[int, ...], str, tuple[int, ...]]] = set()
    labels: dict[tuple[tuple[int, ...], bytes], str | None] = {}

    def read_label(crop: np.ndarray) -> str | None:
        key = _pixel_key(crop)
        if key not in labels:
            labels[key] = _ocr_scale_label_from_crop(crop)
        return labels[key]

    for pair in candidate_pairs:
        ev = pair.get("evidence_json", pair)
        box_a = ev.get("box_a")
        box_b = ev.get("box_b")
        fig_a = ev.get("figure_a") or ev.get("figure") or ""
        fig_b = ev.get("figure_b") or ev.get("figure") or ""

        if isinstance(pair.get("a"), (list, tuple)) and len(pair["a"]) == 2:
            if not fig_a and isinstance(pair["a"][0], str):
                fig_a = pair["a"][0]
            if box_a is None:
                box_a = pair["a"][1]
        if isinstance(pair.get("b"), (list, tuple)) and len(pair["b"]) == 2:
            if not fig_b and isinstance(pair["b"][0], str):
                fig_b = pair["b"][0]
            if box_b is None:
                box_b = pair["b"][1]
        if box_a is None or box_b is None:
            continue

        fig_a = fig_a or default_fig_name
        fig_b = fig_b or default_fig_name
        key_a = tuple(int(round(v)) for v in box_a)
        key_b = tuple(int(round(v)) for v in box_b)
        pair_key = (fig_a, key_a, fig_b, key_b)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        h_scale = _scale_from_hit(pair)
        if h_scale is None:
            continue

        img_a = _lookup_image(fig_a, images_by_name, default_img, default_fig_name)
        img_b = _lookup_image(fig_b, images_by_name, default_img, default_fig_name)
        if img_a is None or img_b is None:
            continue

        crop_a = _crop_from_box(img_a, box_a)
        crop_b = _crop_from_box(img_b, box_b)
        if crop_a is None or crop_b is None:
            continue

        sb_hit = detect_scale_bar_conflict(
            crop_a,
            crop_b,
            h_scale,
            label_a=ev.get("label_a") or pair.get("label_a"),
            label_b=ev.get("label_b") or pair.get("label_b"),
            bar_px_a=ev.get("bar_px_a") or pair.get("bar_px_a"),
            bar_px_b=ev.get("bar_px_b") or pair.get("bar_px_b"),
            box_a=key_a,
            box_b=key_b,
            figure_name=fig_a or default_fig_name,
            figure_a=fig_a,
            figure_b=fig_b,
            read_label=read_label,
        )
        if sb_hit is not None:
            hits.append(sb_hit)

    return hits


def scan_figure_v12(
    image_path: str | Path | np.ndarray,
    caption: str = "",
    existing_sift_hits: list[dict[str, Any]] | None = None,
    ocr_lines: list[dict[str, Any]] | None = None,
    images_by_name: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Run all four v12 visual forensics detectors on a single figure.

    Returns a list of worker.py-compatible hit dicts. When ``existing_sift_hits``
    includes cross-figure pairs, pass ``images_by_name`` so ``box_a`` and
    ``box_b`` are each cropped from their own source figure.
    """
    img, fig_name = _load_image(image_path)
    hits: list[dict[str, Any]] = []

    dapi_hits = detect_dapi_channel_mismatch(img, caption=caption, figure_name=fig_name)
    hits.extend(dapi_hits)

    mirror_hits = detect_mirror_affine_overlap(img, caption=caption, figure_name=fig_name)
    hits.extend(mirror_hits)

    blot_hits = detect_blot_densitometry_dup(img, ocr_lines=ocr_lines, figure_name=fig_name)
    hits.extend(blot_hits)

    candidate_pairs: list[dict[str, Any]] = []
    if existing_sift_hits:
        candidate_pairs.extend(existing_sift_hits)
    candidate_pairs.extend(dapi_hits)
    candidate_pairs.extend(mirror_hits)

    lookup = dict(images_by_name) if images_by_name else {}
    if fig_name:
        lookup.setdefault(fig_name, img)
    hits.extend(
        _run_scale_bar_checks(
            candidate_pairs,
            lookup,
            default_img=img,
            default_fig_name=fig_name,
        )
    )
    return hits


def _cap_panels_round_robin(
    panels_by_fig: list[tuple[str, list[tuple[tuple[int, int, int, int], np.ndarray]]]],
    max_panels: int,
) -> list[tuple[str, tuple[int, int, int, int], np.ndarray]]:
    """Cap total panels across all figures fairly using round-robin selection."""
    if max_panels <= 0:
        return []
    total = sum(len(ps) for _, ps in panels_by_fig)
    if total <= max_panels:
        return [
            (fig, box, crop)
            for fig, ps in panels_by_fig
            for box, crop in ps
        ]
    selected: list[tuple[str, tuple[int, int, int, int], np.ndarray]] = []
    idx = 0
    while len(selected) < max_panels:
        added = False
        for fig, ps in panels_by_fig:
            if idx < len(ps):
                box, crop = ps[idx]
                selected.append((fig, box, crop))
                added = True
                if len(selected) >= max_panels:
                    break
        if not added:
            break
        idx += 1
    return selected


def scan_paper_v12(
    images_by_name: dict[str, np.ndarray | str | Path],
    captions_by_name: dict[str, str] | None = None,
    existing_sift_hits: list[dict[str, Any]] | None = None,
    *,
    max_panels: int = 60,
    ocr_lines_by_name: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Run all four v12 visual forensics detectors across ALL figures of a paper.

    Extracts panels once per figure (capped at ``max_panels`` across the paper
    so large 30-figure papers remain fast) and runs both within-figure and
    cross-figure:
    - ``dapi_channel_mismatch`` (with H-flip and R/G/B single-channel reuse),
    - ``mirror_affine_overlap`` (respecting per-figure caption/reprint guards),
    - ``blot_densitometry_dup`` (within-figure and cross-figure),
    - ``scale_bar_conflict`` (cropping ``box_a`` from ``fig_a`` and ``box_b`` from ``fig_b``).
    """
    if not images_by_name:
        return []

    caps = captions_by_name or {}
    loaded_images: dict[str, np.ndarray] = {}
    fig_captions: dict[str, str] = {}
    panels_by_fig: list[tuple[str, list[tuple[tuple[int, int, int, int], np.ndarray]]]] = []

    for name, img_or_path in images_by_name.items():
        cap = caps.get(name, "") or caps.get(Path(name).stem, "")
        if is_reprint_or_abstract_figure(name, cap):
            continue
        img, _ = _load_image(img_or_path)
        loaded_images[name] = img
        fig_captions[name] = cap
        panels_by_fig.append((name, extract_panels(img)))

    if not loaded_images:
        return []

    bounded_panels = _cap_panels_round_robin(panels_by_fig, max_panels=max_panels)

    # 1. Cross-figure + within-figure fluorescence (DAPI + H-flip + R/G/B)
    fluor_inputs = [
        (fig, box, crop)
        for fig, box, crop in bounded_panels
        if not (fig_captions[fig] and COSTAIN_CAPTION_RX.search(fig_captions[fig]))
    ]
    dapi_hits = _match_fluorescence_panels(_prepare_fluorescence_panels(fluor_inputs))

    # 2. Cross-figure + within-figure mirror / anisotropic affine overlap
    mirror_inputs = []
    for fig, box, crop in bounded_panels:
        cap = fig_captions[fig]
        if GRAPHICAL_ABSTRACT_RX.search(fig):
            continue
        if cap and MIRROR_SKIP_CAPTION_RX.search(cap):
            continue
        hic_cap = bool(cap and HIC_CAPTION_RX.search(cap))
        neuro_cap = bool(cap and NEURO_HEMISPHERE_CAPTION_RX.search(cap))
        mirror_inputs.append((fig, box, crop, hic_cap, neuro_cap))
    mirror_hits = _match_mirror_panels(_prepare_mirror_panels(mirror_inputs))

    # 3. Cross-figure + within-figure blot densitometry number-strip duplicates
    dens_blocks: list[tuple[str, str, list[dict[str, Any]]]] = []
    ocr_map = ocr_lines_by_name or {}
    read_figures: dict[tuple[tuple[int, ...], bytes], list[dict[str, Any]]] = {}
    for fig, img in loaded_images.items():
        if fig in ocr_map:
            lines = ocr_map[fig]
        elif Path(fig).stem in ocr_map:
            lines = ocr_map[Path(fig).stem]
        else:
            key = _pixel_key(img)
            if key not in read_figures:
                read_figures[key] = _extract_ocr_lines_from_image(img)
            lines = read_figures[key]
        if not lines:
            continue
        for bid, rows in _parse_densitometry_blocks_for_figure(lines).items():
            dens_blocks.append((fig, bid, rows))
    blot_hits = _match_densitometry_blocks(dens_blocks)

    # 4. Cross-figure + within-figure scale-bar conflicts (cropping each box from its own figure)
    candidate_pairs: list[dict[str, Any]] = []
    if existing_sift_hits:
        candidate_pairs.extend(existing_sift_hits)
    candidate_pairs.extend(dapi_hits)
    candidate_pairs.extend(mirror_hits)
    scale_hits = _run_scale_bar_checks(candidate_pairs, loaded_images)

    return [*dapi_hits, *mirror_hits, *blot_hits, *scale_hits]
