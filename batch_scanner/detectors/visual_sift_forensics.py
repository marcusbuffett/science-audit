"""Distributed SIFT correspondences, homography and pixel-level controls."""

from itertools import combinations

import cv2 as cv
import numpy as np
from tools.scanners import (
    multiscale_rotation_sift_microscopy_zoom_forensics_scanner as sift,
)
from tools.scanners import pixels
from tools.scanners.matching import ratio_matches


def views(image):
    yield "lightness", image
    chroma = float(pixels.channel_spread(image).mean())
    if image.mean() < 110 and chroma > 3.5:
        clahe = None
        for name, plane in zip("BGR", cv.split(image)):
            std = float(plane.std())
            if std > 6.0:
                if std < 18.0:
                    if clahe is None:
                        clahe = cv.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                    out = clahe.apply(plane)
                else:
                    out = plane
                yield name, cv.cvtColor(out, cv.COLOR_GRAY2BGR)
    if chroma <= 18.0:
        inv = 255 - sift.plane(image)
        yield "inverted", cv.cvtColor(inv, cv.COLOR_GRAY2BGR)


def overlay_mask(image):
    """Return 255 on specimen pixels and 0 on embedded annotations.

    Lettering, corner panel labels, scale bars, thin annotation boxes and
    uniform white/black borders are drawn in flat white, black or a vivid
    label colour that stands out from the local background. Keep connected
    components shaped like strokes, glyphs, bars or outlines; dense blobs
    (cells, nuclei) stay valid even when saturated.
    """
    h, w = image.shape[:2]
    if image.ndim == 2:
        image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    lo, hi = pixels.channel_range(image)
    lum = sift.plane(image)
    side = min(h, w)
    background = cv.medianBlur(lum, max(3, min(21, (side // 8) | 1)))
    contrast = cv.absdiff(lum, background) >= 60
    white = lo >= 200
    # Dark lettering only exists on bright fields (brightfield, H&E, blots).
    black = (hi <= 35) if lum.mean() > 90 else np.zeros_like(white)
    vivid = (hi >= 230) & (lo <= 40)
    ink = ((white | black | vivid) & contrast).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(ink, connectivity=8)
    bw, bh, area = (stats[:, k].astype(np.float64) for k in (2, 3, 4))
    fill = area / (bw * bh)
    short, long = np.minimum(bw, bh), np.maximum(bw, bh)
    bar = (short <= max(3, 0.03 * side)) & (long >= 3 * short) & (long >= 8)
    outline = (fill < 0.2) & (long >= 0.15 * side)
    small = (area >= 6) & (bh <= 0.25 * h) & (bw <= 0.5 * w)
    glyph = small & ((fill < 0.62) | (long >= 2.5 * short))  # 'I', 'l', '1'
    keep = bar | outline | glyph
    keep[0] = False  # background label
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


def valid_features(features, valid):
    """Drop keypoints on annotations so lettering never drives a homography."""
    if not len(features.xy):
        return features
    h, w = valid.shape[:2]
    x = np.clip(np.rint(features.xy[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.rint(features.xy[:, 1]).astype(int), 0, h - 1)
    ok = valid[y, x] > 0
    return sift.Features(features.path, features.box, features.xy[ok], features.desc[ok])


def text_panel(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    if (gray > 225).mean() < 0.50 or (gray < 105).mean() < 0.005:
        return False
    ink = (gray < 160).astype("B")
    stats = cv.connectedComponentsWithStats(ink)[2][1:]
    # Count similarly sized characters and blank rows between lines. A tinted
    # background and antialiasing can leave very few pure black/white pixels.
    glyphs = stats[
        (stats[:, 4] >= 4) & (stats[:, 3] >= 3) & (stats[:, 2] <= 2 * stats[:, 3])
    ]
    if len(glyphs) < 6:
        return False
    height = np.median(glyphs[:, 3])
    regular = glyphs[abs(glyphs[:, 3] - height) <= 0.45 * height]
    blank = ink.mean(axis=1) < 0.02
    return (
        len(regular) >= 6
        and regular[:, 4].sum() >= 0.35 * ink.sum()
        and (blank.mean() >= 0.12 or ((gray < 75) | (gray > 225)).mean() > 0.88)
    )


def aligned_frames(a, b, matrix):
    x, y, w, h = a.box
    u, v, s, t = b.box
    width, height = min(w, s), min(h, t)
    corners = np.float32([[[0, 0], [s, 0], [s, t], [0, t]]])
    projected = cv.perspectiveTransform(corners, matrix)[0]
    edges = np.roll(projected, -1, axis=0) - projected
    lengths = np.linalg.norm(edges, axis=1)
    scale = lengths / [s, t, s, t]
    if not np.all((scale >= 0.94) & (scale <= 1.06)):
        return False
    along = np.array([edges[0, 0], edges[1, 1], -edges[2, 0], -edges[3, 1]])
    if np.any(along / lengths < np.cos(np.deg2rad(3.5))):
        return False
    dx, dy = projected[0]
    near_x = abs(dx) <= min(0.08 * width, 6 + abs(w - s))
    near_y = abs(dy) <= min(0.08 * height, 6 + abs(h - t))
    row = abs(y + dy - v) <= 3 and abs(h - t) > 0.08 * height
    column = abs(x + dx - u) <= 3 and abs(w - s) > 0.08 * width
    if not ((near_x and near_y) or (near_x and row) or (near_y and column)):
        return False
    frame = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    overlap, _ = cv.intersectConvexConvex(frame, projected)
    return overlap >= 0.85 * min(w * h, cv.contourArea(projected))


def channel_merge(a, b, left, right, hit):
    if a.path != b.path or hit["mirror"]:
        return False
    matrix = np.asarray(hit["matrix"], dtype=float)
    if not aligned_frames(a, b, matrix) or np.array_equal(left, right):
        return False

    size = left.shape[:2][::-1]
    inside = np.zeros(right.shape[:2], dtype="B")
    inside[5:-5, 5:-5] = 255
    mask = cv.warpPerspective(inside, matrix, size) == 255
    mask[:5] = mask[-5:] = False
    mask[:, :5] = mask[:, -5:] = False
    if mask.sum() < 1600:
        return False
    p = left[mask].astype("f")
    q = cv.warpPerspective(right, matrix, size)[mask].astype("f")
    chroma = np.array([(im - im.min(axis=1, keepdims=True)).std(axis=0) for im in (p, q)])
    gray = chroma.max(axis=1) < 8
    if gray.all() or np.any((np.array([p.mean(), q.mean()]) >= 110) & ~gray):
        return False
    active = chroma >= np.maximum(8, 0.25 * chroma.max(axis=1, keepdims=True))
    if gray.any():
        mono, color = (p, q) if gray[0] else (q, p)
        channels = np.flatnonzero(active[~gray][0])
        plane = mono.mean(axis=1)
        if len(channels) < 2 or plane.std() < 10:
            return False
        return any(np.corrcoef(plane, color[:, k])[0, 1] >= 0.90 for k in channels)

    common = active.all(axis=0)
    if not common.any():
        return False
    centered = [im - im.mean(axis=0) for im in (p, q)]
    x, y = [im / np.maximum(np.linalg.norm(im, axis=0), 1) for im in centered]
    correlations = x.T @ y
    shared = np.diag(correlations)[common]
    relative = chroma / chroma.max(axis=1, keepdims=True)
    missing = (relative.min(axis=0) < 0.15) & (relative.max(axis=0) >= 0.30)
    if missing.any():
        return shared.max() >= 0.70

    power = relative**2
    if np.max(abs(power[0] - power[1])) < 0.20 or common.sum() < 2:
        return False
    excess = []
    for im in (p, q):
        second = np.partition(im, 1, axis=1)[:, 1:2]
        energy = np.maximum(im - second, 0).var(axis=0)
        excess.append(energy / max(energy.max(), 1))
    excess = np.array(excess)
    distinct = (excess.min(axis=0) < 0.15) & (excess.max(axis=0) > 0.35)
    if not distinct.any():
        return False
    cross_color = correlations[~np.eye(3, dtype=bool)].max()
    return cross_color >= 0.85 or (
        (shared >= 0.80).sum() >= 2 and np.any(distinct & (power.min(axis=0) < 0.15))
    )


def compare(a, b, ia, ib, va=None, vb=None):
    if min(len(a.xy), len(b.xy)) < 18:
        return
    for flip in (False, True):
        query, train = ratio_matches(b.reflected if flip else b.desc, a.desc)
        if len(query) < 18:
            continue
        src, dst = b.xy[query], a.xy[train]
        mat, ok = cv.findHomography(src, dst, cv.RANSAC, 2.0)
        if mat is None or ok.sum() < 18:
            continue
        if any(
            cv.contourArea(cv.convexHull(pts[ok.ravel() > 0])) < 600
            for pts in (src, dst)
        ):
            continue

        def warp(z, mat=mat):
            return cv.warpPerspective(z, mat, ia.shape[:2][::-1])

        va = overlay_mask(ia) if va is None else va
        vb = overlay_mask(ib) if vb is None else vb
        mask = cv.inRange(
            (sift.interior(ia) & va) & warp(sift.interior(ib) & vb), 255, 255
        )
        if cv.countNonZero(mask) < 1600:
            continue

        def detail(im):
            return sift.fields.highpass(cv.GaussianBlur(sift.plane(im), (5, 5), 0.7))

        x, y = detail(ia), detail(warp(ib))
        score = sift.fields.zncc(x, y, mask)
        if score < 0.72:
            continue
        null = max(
            abs(sift.fields.zncc(x, np.roll(y, k, axis), mask))
            for axis in (0, 1)
            for k in (-17, 17)
        )
        if score - null >= 0.4:
            return {
                "zncc": score,
                "null": null,
                "mirror": flip,
                "matrix": mat.tolist(),
                "inliers": int(ok.sum()),
            }


def scan(images):
    panels = []
    for name, im in images.items():
        for p in sift.segment(im, name):
            tile = sift.crop(im, p.box)
            if text_panel(tile):
                continue
            valid = overlay_mask(tile)
            channels = [
                (
                    channel,
                    img,
                    valid_features(p if img is tile else sift.describe(img), valid),
                )
                for channel, img in views(tile)
            ]
            panels.append((p, channels, valid))
    hits = []
    for (a, left, va), (b, right, vb) in combinations(panels, 2):
        pos = {"a": [a.path, a.box], "b": [b.path, b.box]}
        if not sift.distinct_regions(pos):
            continue
        for ca, ua, fa in left:
            for cb, ub, fb in right:
                if ca == "inverted" and cb == "inverted":
                    continue
                hit = compare(fa, fb, ua, ub, va, vb)
                if hit:
                    if channel_merge(a, b, left[0][1], right[0][1], hit):
                        break
                    hits.append(
                        dict(rule="sift_overlap", channels=[ca, cb], **pos, **hit)
                    )
                    break
            else:
                continue
            break
    return hits
