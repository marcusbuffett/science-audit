"""Phase 1 Visual Forensics Upgrades (v13).

Two high-precision, CPU-fast detectors filling major blind spots:
1. ``intra_panel_clone_stamp``: detects cloned cells/colonies/patches inside a
   single microscopy/histology/blot panel using RootSIFT self-matching,
   offset/RANSAC clustering, patch-level high-pass ZNCC, and a periodic-texture
   / grid / hatching autocorrelation veto.
2. ``blot_rank_ecc_reuse``: detects reused Western blot / agarose gel strips
   (aspect ratios up to 10:1) under 10-40% anisotropic horizontal stretch,
   gamma/brightness/contrast manipulation, H/V flip, 180-degree rotation, and
   polarity inversion using rank normalization + multi-orientation affine ECC
   alignment + dual band-interior and background-flank high-pass ZNCC.

All detectors return JSON-serializable hit dicts compatible with
``batch_scanner/worker.py`` (``rule``, ``module``, ``scanner_name``, ``score``,
``summary``, ``evidence_json``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from tools.scanners.pixels import channel_spread

from . import visual_forensics_v12 as v12
from . import visual_sift_forensics as visual_sift

MODULE = "visual_v13"
V13_RULES = {
    "intra_panel_clone_stamp",
    "blot_rank_ecc_reuse",
}


def _make_hit(
    *,
    rule: str,
    score: float,
    summary: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "rule": rule,
        "module": MODULE,
        "scanner_name": f"batch_v13/{rule}",
        "score": round(float(score), 4),
        "summary": summary,
        "evidence_json": evidence,
    }


def _rootsift(desc: np.ndarray) -> np.ndarray:
    """Convert SIFT uint8/float32 descriptors into L2-normalized RootSIFT."""
    d = desc.astype(np.float32)
    d /= np.maximum(d.sum(axis=1, keepdims=True), 1e-6)
    np.sqrt(d, out=d)
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    d /= np.maximum(norms, 1e-6)
    return d


def _reflect_sift(desc: np.ndarray) -> np.ndarray:
    """Reflect SIFT descriptors in the keypoint's canonical orientation frame."""
    blocks = desc.reshape(-1, 4, 4, 8)
    return np.roll(blocks[:, ::-1, :, ::-1], 1, axis=-1).reshape(-1, 128).copy()


def _shift_autocorr(
    hp: np.ndarray,
    mask: np.ndarray,
    dx: int,
    dy: int,
    *,
    min_pixels: int = 200,
) -> float:
    """Non-wrapping spatial shift autocorrelation of ``hp`` on ``mask``."""
    h, w = hp.shape[:2]
    if abs(dx) >= w - 4 or abs(dy) >= h - 4 or (dx == 0 and dy == 0):
        return 0.0
    x1_a = max(0, dx)
    x2_a = min(w, w + dx)
    y1_a = max(0, dy)
    y2_a = min(h, h + dy)

    x1_b = x1_a - dx
    x2_b = x2_a - dx
    y1_b = y1_a - dy
    y2_b = y2_a - dy

    if x2_a - x1_a < 10 or y2_a - y1_a < 10:
        return 0.0

    m = np.ascontiguousarray(mask[y1_a:y2_a, x1_a:x2_a] & mask[y1_b:y2_b, x1_b:x2_b])
    if cv.countNonZero(m) < min_pixels:
        return 0.0
    a = np.ascontiguousarray(hp[y1_a:y2_a, x1_a:x2_a])
    b = np.ascontiguousarray(hp[y1_b:y2_b, x1_b:x2_b])
    val = v12._zncc(a, b, m, min_pixels=min_pixels, min_std=1.5)
    return abs(val) if val > -0.99 else 0.0


def _periodic_autocorr_veto(
    hp: np.ndarray,
    valid_mask: np.ndarray,
    patch_mask: np.ndarray,
    dx: int,
    dy: int,
) -> tuple[bool, float]:
    """Return (is_periodic, max_periodic_corr) for crystal/lattice/grid/hatching veto.

    Rejects if shifted patch correlates > 0.45 at 2x the offset (or step-continuation
    along the offset vector) or at orthogonal shifts, or if the patch exhibits strong
    local axis-aligned grid periodicity (> 0.55).
    """
    dist = math.hypot(dx, dy)
    # Note: in the non-wrapping shift below, (sx, sy) compares hp[y, x] (inside
    # patch_mask at dst) against hp[y - sy, x - sx]. Thus (sx, sy) = (+dx, +dy)
    # compares dst to src (the clone match itself!), whereas (-dx, -dy) compares
    # dst to dst + d (2x the offset from src) and (+2*dx, +2*dy) compares dst to
    # src - d.
    check_shifts: list[tuple[int, int]] = [
        (-dx, -dy),         # dst -> dst + d (2x offset from src)
        (2 * dx, 2 * dy),   # dst -> src - d
        (-2 * dx, -2 * dy), # dst -> dst + 2d
        (-dy, dx),          # orthogonal +90 deg
        (dy, -dx),          # orthogonal -90 deg
    ]
    if dist >= 24.0:
        check_shifts.extend(
            [
                (dx // 2, dy // 2),
                (-dx // 2, -dy // 2),
                (-dy // 2, dx // 2),
                (dy // 2, -dx // 2),
            ]
        )

    max_corr = 0.0
    h, w = hp.shape[:2]
    for sx, sy in check_shifts:
        if sx == 0 and sy == 0:
            continue
        if abs(sx) >= w - 4 or abs(sy) >= h - 4:
            continue
        # Evaluate patch_mask against valid_mask shifted by (sx, sy) without wrapping.
        x1_a = max(0, sx)
        x2_a = min(w, w + sx)
        y1_a = max(0, sy)
        y2_a = min(h, h + sy)
        x1_b = x1_a - sx
        x2_b = x2_a - sx
        y1_b = y1_a - sy
        y2_b = y2_a - sy
        if x2_a - x1_a < 10 or y2_a - y1_a < 10:
            continue
        m = np.ascontiguousarray(
            patch_mask[y1_a:y2_a, x1_a:x2_a] & valid_mask[y1_b:y2_b, x1_b:x2_b]
        )
        if cv.countNonZero(m) < 200:
            continue
        c = v12._zncc(
            np.ascontiguousarray(hp[y1_a:y2_a, x1_a:x2_a]),
            np.ascontiguousarray(hp[y1_b:y2_b, x1_b:x2_b]),
            m,
            min_pixels=200,
            min_std=1.5,
        )
        if c > -0.99:
            max_corr = max(max_corr, abs(c))
            if max_corr > 0.45:
                return True, max_corr

    # Local grid/hatching lag check inside the patch (catches regular patterns even
    # when 2x the matched offset lands outside the image bounds).
    local_max = 0.0
    for k in (10, 14, 18, 24, 30):
        for sx, sy in ((k, 0), (-k, 0), (0, k), (0, -k)):
            c = _shift_autocorr(hp, patch_mask, sx, sy, min_pixels=200)
            if c > local_max:
                local_max = c
                if local_max > 0.55:
                    return True, max(max_corr, local_max)

    return False, max(max_corr, local_max)


def _hull_mask(pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    hull = cv.convexHull(pts.astype(np.float32))
    cv.fillConvexPoly(m, np.rint(hull).astype(np.int32), 255)
    return m


def _cluster_translation_pairs(
    src: np.ndarray, dst: np.ndarray, bin_size: float = 8.0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return candidate (src, dst) subsets: global set plus dominant offset bin."""
    subsets = [(src, dst)]
    if len(src) < 10:
        return subsets
    offsets = dst - src
    bx = np.floor(offsets[:, 0] / bin_size).astype(np.int32)
    by = np.floor(offsets[:, 1] / bin_size).astype(np.int32)
    counts: dict[tuple[int, int], int] = {}
    for x, y in zip(bx.tolist(), by.tolist()):
        counts[(x, y)] = counts.get((x, y), 0) + 1
    top_bins = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:2]
    for (tx, ty), cnt in top_bins:
        if cnt < 6:
            continue
        in_cluster = (np.abs(bx - tx) <= 1) & (np.abs(by - ty) <= 1)
        if int(in_cluster.sum()) >= 10 and int(in_cluster.sum()) < len(src):
            subsets.insert(0, (src[in_cluster], dst[in_cluster]))
    return subsets


def _non_dark_flat_fill_fraction(
    lum: np.ndarray,
    region_mask: np.ndarray | None = None,
    *,
    dark_thresh: int = 18,
    flat_range_thresh: int = 2,
    min_non_dark: int = 150,
) -> float:
    """Fraction of non-dark pixels whose 3x3 local range is flat (vector/schematic/text fill)."""
    kernel = np.ones((3, 3), np.uint8)
    local_range = cv.dilate(lum, kernel) - cv.erode(lum, kernel)
    non_dark = lum > dark_thresh
    if region_mask is not None:
        non_dark = non_dark & (region_mask > 0)
    n_non_dark = int(non_dark.sum())
    if n_non_dark < min_non_dark:
        return 0.0
    return float((local_range[non_dark] <= flat_range_thresh).mean())


def _is_flat_vector_patch(lum: np.ndarray, patch_mask: np.ndarray) -> bool:
    """Reject matched intra-panel regions dominated by flat vector fills or discrete glyph levels."""
    if _non_dark_flat_fill_fraction(lum, patch_mask, min_non_dark=100) >= 0.45:
        return True
    non_dark_vals = lum[(patch_mask > 0) & (lum > 15)]
    if non_dark_vals.size >= 150:
        hist = np.bincount(non_dark_vals.ravel(), minlength=256)
        top12_share = float(np.sort(hist)[-12:].sum()) / float(non_dark_vals.size)
        if top12_share >= 0.85:
            return True
    return False


def _scan_single_panel_clone_stamp(
    crop: np.ndarray,
    box: tuple[int, int, int, int],
    figure_name: str,
) -> dict[str, Any] | None:
    """Run intra-panel copy-move detection on one segmented panel."""
    if (
        v12._is_text_or_flat_panel(crop)
        or v12._is_vector_or_low_entropy_panel(crop)
        or v12._pure_white_fraction(crop) >= 0.35
        or visual_sift.text_panel(crop)
    ):
        return None

    orig_h, orig_w = crop.shape[:2]
    if min(orig_h, orig_w) < 80:
        return None

    scale_down = min(1.0, 900.0 / max(orig_h, orig_w))
    work = (
        cv.resize(
            crop,
            (max(80, int(round(orig_w * scale_down))), max(80, int(round(orig_h * scale_down)))),
            interpolation=cv.INTER_AREA,
        )
        if scale_down < 1.0
        else crop
    )
    h, w = work.shape[:2]
    lum = v12._lightness(work)
    if _non_dark_flat_fill_fraction(lum, min_non_dark=200) >= 0.55:
        return None
    mask = v12._annotation_mask(work, trim_frac=0.03)
    norm = cv.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6)).apply(lum)

    sift = cv.SIFT_create(nfeatures=900, contrastThreshold=0.025)
    kps, desc = sift.detectAndCompute(norm, mask)
    if desc is None or len(kps) < 20:
        return None

    xy = np.asarray([k.pt for k in kps], dtype=np.float32)
    root = _rootsift(desc)
    min_sep = max(24.0, 0.10 * min(h, w))

    diff_x = xy[:, 0:1] - xy[None, :, 0]
    diff_y = xy[:, 1:2] - xy[None, :, 1]
    too_close = (diff_x * diff_x + diff_y * diff_y) < (min_sep * min_sep)

    hp_full = v12._highpass(lum, sigma=2.0)
    best_hit: dict[str, Any] | None = None

    for flip in (False, True):
        query = _reflect_sift(root) if flip else root
        sim = query @ root.T
        sim[too_close] = -1.0

        best_j = sim.argmax(axis=1)
        best_s = sim[np.arange(len(best_j)), best_j]
        multiplicity = (sim >= 0.90).sum(axis=1)
        keep = (best_s >= 0.90) & (multiplicity <= 6)
        idx_i = np.flatnonzero(keep)
        if len(idx_i) < 10:
            continue

        idx_j = best_j[idx_i]
        a_pts = xy[idx_i]
        b_pts = xy[idx_j]

        # Canonical ordering prevents reciprocal (i->j, j->i) pairs from corrupting RANSAC.
        canon = (a_pts[:, 1] < b_pts[:, 1]) | (
            (a_pts[:, 1] == b_pts[:, 1]) & (a_pts[:, 0] < b_pts[:, 0])
        )
        src_all = a_pts[canon]
        dst_all = b_pts[canon]
        if len(src_all) < 10:
            continue

        subsets = [(src_all, dst_all)] if flip else _cluster_translation_pairs(src_all, dst_all)
        for src_cand, dst_cand in subsets:
            fit_src = src_cand.copy()
            if flip:
                fit_src[:, 0] *= -1.0
            mat, inlier_mask = cv.estimateAffinePartial2D(
                fit_src,
                dst_cand,
                method=cv.RANSAC,
                ransacReprojThreshold=2.5,
                maxIters=2000,
                confidence=0.999,
                refineIters=15,
            )
            if mat is None or inlier_mask is None:
                continue
            inl = inlier_mask.ravel() > 0
            n_inliers = int(inl.sum())
            if n_inliers < 10:
                continue
            if flip:
                mat = mat.copy()
                mat[:, 0] *= -1.0

            src_in = src_cand[inl]
            dst_in = dst_cand[inl]
            if (
                len(np.unique(np.rint(src_in), axis=0)) < 8
                or len(np.unique(np.rint(dst_in), axis=0)) < 8
            ):
                continue

            src_hull_area = v12._inlier_hull_area(src_in)
            dst_hull_area = v12._inlier_hull_area(dst_in)
            if src_hull_area < 250.0 or dst_hull_area < 250.0:
                continue

            scale = float(math.hypot(mat[0, 0], mat[1, 0]))
            if not (0.75 <= scale <= 1.33):
                continue

            src_center = src_in.mean(axis=0)
            dst_center = dst_in.mean(axis=0)
            dx = float(dst_center[0] - src_center[0])
            dy = float(dst_center[1] - src_center[1])
            if math.hypot(dx, dy) < min_sep:
                continue

            src_poly = _hull_mask(src_in, (h, w))
            dst_poly = _hull_mask(dst_in, (h, w))
            inter_hull = cv.countNonZero(src_poly & dst_poly)
            union_hull = cv.countNonZero(src_poly | dst_poly)
            if union_hull == 0 or (inter_hull / union_hull) >= 0.25:
                continue

            # Expand destination hull gently to cover the cloned cell/colony body while
            # excluding the source hull and any overlaid annotations.
            dil_k = max(9, int(round(0.03 * min(h, w))) | 1)
            dst_region = cv.dilate(dst_poly, np.ones((dil_k, dil_k), np.uint8))
            dst_region[src_poly > 0] = 0

            warped_mask = cv.warpAffine(mask, mat, (w, h), flags=cv.INTER_NEAREST)
            patch_mask = ((dst_region > 0) & (mask > 0) & (warped_mask > 0)).astype(np.uint8) * 255
            n_pixels = cv.countNonZero(patch_mask)
            if n_pixels < 400:
                continue

            if v12._is_bimodal_bw_hatching(lum, patch_mask) or _is_flat_vector_patch(lum, patch_mask):
                continue

            warped_lum = cv.warpAffine(lum, mat, (w, h), flags=cv.INTER_CUBIC)
            hp_warped = v12._highpass(warped_lum, sigma=2.0)
            patch_zncc = v12._zncc(hp_full, hp_warped, patch_mask, min_pixels=400, min_std=2.0)
            if patch_zncc < 0.88:
                continue

            null_max = v12._shifted_null_max(hp_full, hp_warped, patch_mask, shifts=(-13, 13))
            margin = patch_zncc - null_max
            if margin < 0.45:
                continue

            is_periodic, periodic_corr = _periodic_autocorr_veto(
                hp_full, mask, patch_mask, int(round(dx)), int(round(dy))
            )
            if is_periodic:
                continue

            inv_s = 1.0 / scale_down
            px0, py0 = box[0], box[1]
            sx1, sy1, sw, sh = cv.boundingRect(src_poly)
            dx1, dy1, dw, dh = cv.boundingRect(dst_poly)
            src_box_native = [
                int(round(px0 + sx1 * inv_s)),
                int(round(py0 + sy1 * inv_s)),
                int(round(sw * inv_s)),
                int(round(sh * inv_s)),
            ]
            dst_box_native = [
                int(round(px0 + dx1 * inv_s)),
                int(round(py0 + dy1 * inv_s)),
                int(round(dw * inv_s)),
                int(round(dh * inv_s)),
            ]
            angle_deg = float(
                math.degrees(math.atan2(mat[1, 0] * (-1.0 if flip else 1.0), mat[0, 0] * (-1.0 if flip else 1.0))) % 360.0
            )
            score = min(
                0.99,
                0.86
                + 0.08 * min(1.0, (patch_zncc - 0.88) / 0.12)
                + 0.05 * min(1.0, (n_inliers - 10) / 25.0),
            )
            evidence = {
                "figure": figure_name,
                "panel_box": list(box),
                "source_box": src_box_native,
                "dest_box": dst_box_native,
                "mirror": flip,
                "angle_deg": round(angle_deg, 2),
                "scale": round(scale, 4),
                "offset_px": [round(dx * inv_s, 1), round(dy * inv_s, 1)],
                "inliers": n_inliers,
                "hull_area_src": round(src_hull_area * (inv_s**2), 1),
                "hull_area_dst": round(dst_hull_area * (inv_s**2), 1),
                "patch_pixels": int(n_pixels),
                "hp_zncc": round(patch_zncc, 4),
                "null_max": round(null_max, 4),
                "margin": round(margin, 4),
                "periodic_autocorr_max": round(periodic_corr, 4),
                "affine_matrix": [[round(float(v), 6) for v in row] for row in mat],
            }
            tag = "mirrored" if flip else f"rot={angle_deg:.0f}deg"
            summary = (
                f"Intra-panel clone stamp ({tag}): hp_zncc={patch_zncc:.2f} "
                f"(margin={margin:.2f}), inliers={n_inliers}, offset=({dx*inv_s:.0f},{dy*inv_s:.0f})px"
            )
            cand = _make_hit(
                rule="intra_panel_clone_stamp",
                score=score,
                summary=summary,
                evidence=evidence,
            )
            if best_hit is None or cand["score"] > best_hit["score"]:
                best_hit = cand
            break

    return best_hit


def detect_intra_panel_clone_stamp(
    image: str | Path | np.ndarray,
    *,
    caption: str = "",
    panel_boxes: list[tuple[int, int, int, int]] | None = None,
    figure_name: str = "",
) -> list[dict[str, Any]]:
    """Detect intra-panel copy-move / clone-stamp reuse inside each panel of a figure."""
    img, loaded_name = v12._load_image(image)
    fig_name = figure_name or loaded_name
    if v12.GRAPHICAL_ABSTRACT_RX.search(fig_name) or v12.is_reprint_or_abstract_figure(fig_name, caption):
        return []
    if caption and (v12.MIRROR_SKIP_CAPTION_RX.search(caption) or v12.HIC_CAPTION_RX.search(caption)):
        return []

    panels = v12.extract_panels(img, panel_boxes=panel_boxes, min_side=80)
    if not panels and panel_boxes is None:
        h, w = img.shape[:2]
        if min(h, w) >= 80 and max(h, w) <= 3.2 * min(h, w):
            panels = [((0, 0, w, h), img)]

    hits: list[dict[str, Any]] = []
    for box, crop in panels:
        hit = _scan_single_panel_clone_stamp(crop, box, fig_name)
        if hit is not None:
            hits.append(hit)
    return hits


# ---------------------------------------------------------------------------
# Detector 2: Multi-Orientation Rank-ECC Western Blot / Agarose Gel Reuse
# ---------------------------------------------------------------------------


@dataclass
class _BlotStrip:
    figure: str
    box: tuple[int, int, int, int]
    norm_gray: np.ndarray  # canonical dark-bands-on-light-background uint8
    rank: np.ndarray       # float32 in [0, 1]
    is_dark_bg: bool
    thumb_rank: np.ndarray  # (12, 40) zero-mean unit-norm rank thumbnail
    thumb_hp: np.ndarray    # (12, 40) zero-mean unit-norm high-pass thumbnail


def _rank_norm(gray: np.ndarray) -> np.ndarray:
    """Monotonic rank/percentile normalization in [0, 1] (invariant to gamma/contrast)."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = (hist.cumsum() - 0.5 * hist) / max(gray.size, 1)
    return cdf[gray].astype(np.float32)


def _unit_vec(arr: np.ndarray) -> np.ndarray:
    x = arr.astype(np.float32) - float(arr.mean())
    n = float(cv.norm(x))
    return x / max(n, 1e-6)


def _corr_1d(a: np.ndarray, b: np.ndarray, min_std: float = 1e-4) -> float:
    if a.size < 30 or b.size < 30:
        return -1.0
    sa = float(a.std())
    sb = float(b.std())
    if min(sa, sb) < min_std:
        return -1.0
    am = a - float(a.mean())
    bm = b - float(b.mean())
    return float(np.dot(am, bm) / (a.size * sa * sb))


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    inter = v12._intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / max(union, 1)


def _split_horizontal_strips(
    gray: np.ndarray, box: tuple[int, int, int, int]
) -> list[tuple[int, int, int, int]]:
    """Split a vertically stacked blot block along thin white or black gutters."""
    x0, y0, w, h = box
    crop = gray[y0 : y0 + h, x0 : x0 + w]
    row_white = (crop >= 245).mean(axis=1)
    row_black = (crop <= 5).mean(axis=1)
    is_gutter = (row_white >= 0.94) | (row_black >= 0.98)

    segs: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(is_gutter):
        if not flag and start is None:
            start = idx
        elif flag and start is not None:
            if idx - start >= 18:
                segs.append((start, idx))
            start = None
    if start is not None and h - start >= 18:
        segs.append((start, h))

    if len(segs) <= 1:
        return [box]
    return [(x0, y0 + ys, w, ye - ys) for ys, ye in segs]


def _extract_blot_strips(
    image: np.ndarray,
    figure_name: str,
    *,
    strip_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[_BlotStrip]:
    """Extract horizontal Western blot / agarose gel strips (aspect ratios up to 10:1)."""
    gray = image if image.ndim == 2 else cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    candidates: list[tuple[int, int, int, int]] = []
    if strip_boxes is not None:
        for x, y, bw, bh in strip_boxes:
            x1 = max(0, min(w, int(x)))
            y1 = max(0, min(h, int(y)))
            x2 = max(x1, min(w, int(x + bw)))
            y2 = max(y1, min(h, int(y + bh)))
            if x2 - x1 >= 48 and y2 - y1 >= 18:
                candidates.append((x1, y1, x2 - x1, y2 - y1))
    else:
        raw: set[tuple[int, int, int, int]] = set()
        if h >= 18 and w >= 56 and 1.5 <= w / h <= 10.5:
            raw.add((0, 0, w, h))

        # Detect strips on white canvases and dark canvases.
        binaries = [
            cv.threshold(gray, level, 255, cv.THRESH_BINARY_INV)[1]
            for level in (246, 232, 195)
        ]
        binaries.append(cv.threshold(gray, 35, 255, cv.THRESH_BINARY)[1])

        for binary in binaries:
            contours, _ = cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
            for c in contours:
                x, y, bw, bh = cv.boundingRect(c)
                if bh < 18 or bw < 56:
                    continue
                if cv.contourArea(c) < 0.68 * bw * bh:
                    continue
                for sx, sy, sw, sh in _split_horizontal_strips(gray, (x, y, bw, bh)):
                    if sh < 18 or sw < 56:
                        continue
                    aspect = sw / sh
                    if not (1.5 <= aspect <= 10.5):
                        continue
                    pad_y = min(3, max(1, int(round(0.05 * sh))))
                    pad_x = min(4, max(1, int(round(0.02 * sw))))
                    if sw - 2 * pad_x >= 48 and sh - 2 * pad_y >= 16:
                        raw.add((sx + pad_x, sy + pad_y, sw - 2 * pad_x, sh - 2 * pad_y))

        # Prefer larger non-overlapping boxes first, dedup high-IoU duplicates.
        for box in sorted(raw, key=lambda b: (-b[2] * b[3], b)):
            if any(_box_iou(box, kept) > 0.65 for kept in candidates):
                continue
            candidates.append(box)

    strips: list[_BlotStrip] = []
    for box in candidates:
        x, y, bw, bh = box
        crop_gray = gray[y : y + bh, x : x + bw]
        if image.ndim == 3:
            crop_bgr = image[y : y + bh, x : x + bw]
            # Reject colourful microscopy/plots (blots and gels are low-saturation).
            if float((channel_spread(crop_bgr) > 28).mean()) > 0.12:
                continue
        else:
            crop_bgr = cv.cvtColor(crop_gray, cv.COLOR_GRAY2BGR)

        # Auto-detect background polarity (light film vs dark UV/chemiluminescence gel).
        edge_rows = max(2, bh // 6)
        outer_med = float(
            np.median(np.concatenate([crop_gray[:edge_rows, :].ravel(), crop_gray[-edge_rows:, :].ravel()]))
        )
        is_dark_bg = outer_med < 120.0
        norm_gray = (255 - crop_gray) if is_dark_bg else crop_gray

        if not is_dark_bg and visual_sift.text_panel(crop_bgr):
            continue

        # Contrast & continuous-tone film checks.
        p5, p92 = np.percentile(norm_gray, [5, 92])
        if float(p92 - p5) < 20.0:
            continue
        mid_frac = float(((norm_gray > 10) & (norm_gray < 245)).mean())
        if mid_frac < 0.35:
            continue
        hist = np.bincount(norm_gray.ravel(), minlength=256)
        if int((hist > 0).sum()) < 20:
            continue

        # Must possess actual film/gel texture (reject noiseless vector art).
        hp_raw = v12._highpass(norm_gray, sigma=1.5)
        if float(hp_raw.std()) < 0.65:
            continue

        # Reject strips where almost everything is near-white or near-black text strokes.
        if float(((norm_gray <= 20) | (norm_gray >= 245)).mean()) > 0.78:
            continue

        rnk = _rank_norm(norm_gray)
        t_r = cv.resize(rnk, (40, 12), interpolation=cv.INTER_AREA)
        t_hp = t_r - cv.GaussianBlur(t_r, (0, 0), 1.2)
        strips.append(
            _BlotStrip(
                figure=figure_name,
                box=box,
                norm_gray=norm_gray,
                rank=rnk,
                is_dark_bg=is_dark_bg,
                thumb_rank=_unit_vec(t_r),
                thumb_hp=_unit_vec(t_hp),
            )
        )
    return strips


def _orient_array(arr: np.ndarray, orient: str) -> np.ndarray:
    if orient == "hflip":
        return np.ascontiguousarray(arr[:, ::-1])
    if orient == "vflip":
        return np.ascontiguousarray(arr[::-1, :])
    if orient == "180deg":
        return np.ascontiguousarray(arr[::-1, ::-1])
    return arr


def _ecc_align_rank(
    left: np.ndarray,
    right: np.ndarray,
    *,
    init_sx_mult: float = 1.0,
) -> tuple[float, np.ndarray] | None:
    ha, wa = left.shape[:2]
    hb, wb = right.shape[:2]
    sx = (wb / max(wa, 1)) * init_sx_mult
    sy = hb / max(ha, 1)
    tx = (wb - wa * sx) * 0.5
    ty = (hb - ha * sy) * 0.5
    warp = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 45, 1e-5)
    try:
        ecc_corr, warp = cv.findTransformECC(
            left, right, warp, cv.MOTION_AFFINE, criteria, None, 3
        )
    except cv.error:
        return None
    return float(ecc_corr), warp


def _verify_blot_pair_orientation(
    sa: _BlotStrip,
    sb: _BlotStrip,
    orient: str,
    extra_pol_invert: bool,
) -> dict[str, Any] | None:
    """Run rank-ECC affine alignment and verify band + flank high-pass ZNCC."""
    a_gray = _orient_array(sa.norm_gray, orient)
    left = _orient_array(sa.rank, orient)
    if extra_pol_invert:
        b_gray = 255 - sb.norm_gray
        right = 1.0 - sb.rank
    else:
        b_gray = sb.norm_gray
        right = sb.rank

    ha, wa = left.shape[:2]
    hb, wb = right.shape[:2]
    sx_nom = wb / max(wa, 1)
    sy_nom = hb / max(ha, 1)

    best_ecc: tuple[float, np.ndarray] | None = _ecc_align_rank(left, right, init_sx_mult=1.0)
    # If strips have similar nominal aspect ratio but one was stretched & cropped,
    # also probe stretched initializations when the default ECC fit is weak.
    if (best_ecc is None or best_ecc[0] < 0.78) and 0.85 <= (sx_nom / max(sy_nom, 1e-6)) <= 1.18:
        for mult in (0.76, 1.30):
            cand_ecc = _ecc_align_rank(left, right, init_sx_mult=mult)
            if cand_ecc is not None and (best_ecc is None or cand_ecc[0] > best_ecc[0]):
                best_ecc = cand_ecc

    if best_ecc is None:
        return None
    ecc_corr, warp = best_ecc
    if ecc_corr < 0.72:
        return None

    # Validate affine transform sanity (allow up to ~1.5x anisotropic horizontal stretch).
    if (
        warp[0, 0] <= 0.0
        or warp[1, 1] <= 0.0
        or not (0.60 * sx_nom <= warp[0, 0] <= 1.65 * sx_nom)
        or not (0.65 * sy_nom <= warp[1, 1] <= 1.50 * sy_nom)
        or abs(float(warp[1, 0])) > 0.15 * sy_nom
        or abs(float(warp[0, 1])) > 0.28 * sx_nom
    ):
        return None

    stretch_ratio = max(
        float(warp[0, 0]) / max(float(warp[1, 1]), 1e-6),
        float(warp[1, 1]) / max(float(warp[0, 0]), 1e-6),
    )
    if stretch_ratio > 1.60:
        return None

    def _warp_b(im: np.ndarray, interp: int = cv.INTER_CUBIC) -> np.ndarray:
        return cv.warpAffine(im, warp, (wa, ha), flags=interp | cv.WARP_INVERSE_MAP)

    valid_raw = _warp_b(np.ones((hb, wb), dtype=np.uint8) * 255, cv.INTER_LINEAR)
    valid = (
        cv.erode(
            (valid_raw >= 250).astype(np.uint8),
            np.ones((5, 5), dtype=np.uint8),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    if int(valid.sum()) < max(180, int(0.25 * left.size)):
        return None

    aligned_right = _warp_b(right, cv.INTER_CUBIC)
    aligned_b_gray = _warp_b(b_gray.astype(np.float32), cv.INTER_CUBIC)

    # Separate band interior from background flanks using lightly smoothed rank
    # so pixel-level film grain does not punch holes in the background flank mask.
    min_rank = np.minimum(left, aligned_right)
    smooth_rank = cv.GaussianBlur(min_rank, (5, 5), 1.2)
    band_mask = valid & (smooth_rank < 0.36)
    flank_raw = (smooth_rank > 0.42).astype(np.uint8)
    flank_mask = valid & (cv.erode(flank_raw, np.ones((3, 3), dtype=np.uint8)) > 0)

    if int(band_mask.sum()) < max(60, int(0.05 * left.size)):
        return None
    if int(flank_mask.sum()) < max(100, int(0.12 * left.size)):
        return None

    # Verify genuine film/gel grain on background flanks in raw intensity space.
    raw_hp_a = v12._highpass(a_gray, sigma=1.5)
    raw_hp_b = v12._highpass(aligned_b_gray, sigma=1.5)
    flank_noise_std = min(float(raw_hp_a[flank_mask].std()), float(raw_hp_b[flank_mask].std()))
    if flank_noise_std < 0.65:
        return None

    # Compute high-pass ZNCC on rank-normalized images (gamma/contrast invariant!).
    hp_a = left - cv.GaussianBlur(left, (0, 0), 1.5)
    hp_b = aligned_right - cv.GaussianBlur(aligned_right, (0, 0), 1.5)

    band_zncc = _corr_1d(hp_a[band_mask], hp_b[band_mask])
    if band_zncc < 0.72:
        return None
    flank_zncc = _corr_1d(hp_a[flank_mask], hp_b[flank_mask])
    if flank_zncc < 0.70:
        return None

    # Shifted-offset null control across both flank and band masks.
    null_vals: list[float] = []
    for k in (-15, -9, 9, 15):
        if abs(k) < wa // 2:
            rolled = np.roll(hp_b, k, axis=1)
            nf = _corr_1d(hp_a[flank_mask], rolled[flank_mask])
            nb = _corr_1d(hp_a[band_mask], rolled[band_mask])
            if nf > -0.99:
                null_vals.append(abs(nf))
            if nb > -0.99:
                null_vals.append(abs(nb))
    for k in (-5, 5):
        if abs(k) < ha // 2:
            rolled = np.roll(hp_b, k, axis=0)
            nf = _corr_1d(hp_a[flank_mask], rolled[flank_mask])
            if nf > -0.99:
                null_vals.append(abs(nf))
    null_max = max(null_vals) if null_vals else 0.0

    margin = min(band_zncc, flank_zncc) - null_max
    if margin < 0.32:
        return None

    pol_inverted = (sa.is_dark_bg != sb.is_dark_bg) ^ extra_pol_invert
    cross_fig = sa.figure != sb.figure
    score = min(
        0.99,
        0.84
        + 0.08 * min(1.0, (flank_zncc - 0.70) / 0.25)
        + 0.07 * min(1.0, (band_zncc - 0.72) / 0.25),
    )
    evidence: dict[str, Any] = {
        "figure": sa.figure,
        "box_a": list(sa.box),
        "box_b": list(sb.box),
        "orientation": orient,
        "polarity_inverted": bool(pol_inverted),
        "ecc_corr": round(float(ecc_corr), 4),
        "band_hp_zncc": round(float(band_zncc), 4),
        "flank_hp_zncc": round(float(flank_zncc), 4),
        "flank_noise_std": round(float(flank_noise_std), 3),
        "null_max": round(float(null_max), 4),
        "margin": round(float(margin), 4),
        "anisotropic_stretch": round(float(stretch_ratio), 4),
        "warp_matrix": [[round(float(v), 6) for v in row] for row in warp],
    }
    if cross_fig:
        evidence["figure_a"] = sa.figure
        evidence["figure_b"] = sb.figure
        evidence["cross_figure"] = True
    inv_tag = "+inverted" if pol_inverted else ""
    summary = (
        f"Blot/gel rank-ECC reuse ({orient}{inv_tag}, stretch={stretch_ratio:.2f}x): "
        f"band_zncc={band_zncc:.2f}, flank_zncc={flank_zncc:.2f} (margin={margin:.2f})"
    )
    return _make_hit(
        rule="blot_rank_ecc_reuse",
        score=score,
        summary=summary,
        evidence=evidence,
    )


def _match_blot_strips(strips: list[_BlotStrip]) -> list[dict[str, Any]]:
    """Compare extracted blot/gel strips using fast rank prefilter + affine ECC."""
    if len(strips) < 2:
        return []

    hits: list[dict[str, Any]] = []
    orientations = ("0deg", "hflip", "vflip", "180deg")

    for sa, sb in combinations(strips, 2):
        if sa.figure == sb.figure and v12._intersection_area(sa.box, sb.box) > 0:
            continue

        aspect_a = sa.box[2] / max(sa.box[3], 1)
        aspect_b = sb.box[2] / max(sb.box[3], 1)
        aspect_ratio = aspect_b / max(aspect_a, 1e-6)
        if not (0.52 <= aspect_ratio <= 1.92):
            continue

        # Fast (40x12) rank + high-pass prefilter across orientations and polarity.
        cand_modes: list[tuple[float, str, bool]] = []
        for orient in orientations:
            ta_r = _orient_array(sa.thumb_rank, orient)
            ta_hp = _orient_array(sa.thumb_hp, orient)
            sim_pos = 0.5 * (
                float(np.sum(ta_r * sb.thumb_rank)) + float(np.sum(ta_hp * sb.thumb_hp))
            )
            if sim_pos >= 0.45:
                cand_modes.append((sim_pos, orient, False))
            sim_neg = -sim_pos
            if sim_neg >= 0.45:
                cand_modes.append((sim_neg, orient, True))

        if not cand_modes:
            continue

        cand_modes.sort(key=lambda t: t[0], reverse=True)
        best_hit: dict[str, Any] | None = None
        for _, orient, extra_pol_inv in cand_modes[:3]:
            hit = _verify_blot_pair_orientation(sa, sb, orient, extra_pol_inv)
            if hit is not None:
                if best_hit is None or hit["score"] > best_hit["score"]:
                    best_hit = hit
                if hit["score"] >= 0.94:
                    break
        if best_hit is not None:
            hits.append(best_hit)

    return hits


def detect_blot_rank_ecc_reuse(
    images: str | Path | np.ndarray | dict[str, np.ndarray | str | Path],
    *,
    caption: str = "",
    strip_boxes: list[tuple[int, int, int, int]] | None = None,
    figure_name: str = "",
    max_strips: int = 60,
) -> list[dict[str, Any]]:
    """Detect reused Western blot / agarose gel strips within or across figures."""
    if isinstance(images, dict):
        strips_by_fig: list[list[_BlotStrip]] = []
        for name, img_or_path in images.items():
            if v12.is_reprint_or_abstract_figure(name, caption):
                continue
            img, _ = v12._load_image(img_or_path)
            s = _extract_blot_strips(img, name)
            if s:
                strips_by_fig.append(s)
        # Round-robin cap across figures.
        all_strips: list[_BlotStrip] = []
        idx = 0
        while len(all_strips) < max_strips:
            added = False
            for group in strips_by_fig:
                if idx < len(group):
                    all_strips.append(group[idx])
                    added = True
                    if len(all_strips) >= max_strips:
                        break
            if not added:
                break
            idx += 1
        return _match_blot_strips(all_strips)

    img, loaded_name = v12._load_image(images)
    fig_name = figure_name or loaded_name
    if v12.is_reprint_or_abstract_figure(fig_name, caption):
        return []
    strips = _extract_blot_strips(img, fig_name, strip_boxes=strip_boxes)[:max_strips]
    return _match_blot_strips(strips)


# ---------------------------------------------------------------------------
# Unified Paper Entry Point
# ---------------------------------------------------------------------------


def scan_paper_v13(
    images_by_name: dict[str, np.ndarray | str | Path],
    captions_by_name: dict[str, str] | None = None,
    *,
    max_panels: int = 60,
    max_strips: int = 60,
) -> list[dict[str, Any]]:
    """Run all v13 visual forensics detectors across all eligible figures of a paper."""
    if not images_by_name:
        return []

    caps = captions_by_name or {}
    loaded: list[tuple[str, np.ndarray, str]] = []
    for name, img_or_path in images_by_name.items():
        cap = caps.get(name, "") or caps.get(Path(name).stem, "")
        if v12.is_reprint_or_abstract_figure(name, cap):
            continue
        img, _ = v12._load_image(img_or_path)
        loaded.append((name, img, cap))

    if not loaded:
        return []

    hits: list[dict[str, Any]] = []

    # 1. Intra-panel clone stamp (bounded across paper via round-robin panel cap)
    panels_by_fig: list[tuple[str, list[tuple[tuple[int, int, int, int], np.ndarray]]]] = []
    for name, img, cap in loaded:
        if v12.GRAPHICAL_ABSTRACT_RX.search(name):
            continue
        if cap and (v12.MIRROR_SKIP_CAPTION_RX.search(cap) or v12.HIC_CAPTION_RX.search(cap)):
            continue
        ps = v12.extract_panels(img, min_side=80)
        if not ps:
            h, w = img.shape[:2]
            if min(h, w) >= 80 and max(h, w) <= 3.2 * min(h, w):
                ps = [((0, 0, w, h), img)]
        if ps:
            panels_by_fig.append((name, ps))

    for fig_name, box, crop in v12._cap_panels_round_robin(panels_by_fig, max_panels=max_panels):
        hit = _scan_single_panel_clone_stamp(crop, box, fig_name)
        if hit is not None:
            hits.append(hit)

    # 2. Multi-orientation rank-ECC blot/gel reuse (within-figure + cross-figure)
    strips_by_fig: list[list[_BlotStrip]] = []
    for name, img, _cap in loaded:
        if v12.GRAPHICAL_ABSTRACT_RX.search(name):
            continue
        s = _extract_blot_strips(img, name)
        if s:
            strips_by_fig.append(s)

    bounded_strips: list[_BlotStrip] = []
    idx = 0
    while len(bounded_strips) < max_strips:
        added = False
        for group in strips_by_fig:
            if idx < len(group):
                bounded_strips.append(group[idx])
                added = True
                if len(bounded_strips) >= max_strips:
                    break
        if not added:
            break
        idx += 1

    hits.extend(_match_blot_strips(bounded_strips))
    return hits
