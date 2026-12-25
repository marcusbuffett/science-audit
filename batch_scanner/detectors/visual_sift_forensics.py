"""Distributed SIFT correspondences, homography and pixel-level controls."""

from itertools import combinations

import cv2 as cv
import numpy as np
from tools.scanners import pixels
from tools.scanners import (
    multiscale_rotation_sift_microscopy_zoom_forensics_scanner as sift,
)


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


def channel_merge(a, b, left, right, hit):
    if a.path != b.path or hit["mirror"]:
        return False
    x, y, w, h = a.box
    u, v, s, t = b.box
    if abs(w - s) > max(2, w * 0.03) or abs(h - t) > max(2, h * 0.03):
        return False
    grid = (abs(x - u) <= 0.08 * w and abs(y - v) >= 0.9 * h) or (
        abs(y - v) <= 0.08 * h and abs(x - u) >= 0.9 * w
    )
    matrix = np.array(hit["matrix"])
    corners = np.float32([[[0, 0], [s, 0], [0, t], [s, t]]])
    shift = cv.perspectiveTransform(corners, matrix) - corners
    if np.max(abs(shift)) > 3.5 or np.max(abs(shift.mean(axis=1))) > 2.5:
        return False

    aligned = cv.warpPerspective(right, matrix, (w, h))
    left, right = (im[5:-5, 5:-5].astype("f") for im in (left, aligned))

    def projections(im):
        # White lettering is not fluorescence. Keep grayscale phase contrast
        # as a single plane so it can also match a pseudocolored projection.
        color = (im - im.min(axis=2, keepdims=True)).std(axis=(0, 1))
        if color.max() < 8:
            return ("gray",), [im.mean(axis=2)]
        channels = tuple(np.flatnonzero(color >= max(8, 0.25 * color.max())))
        return channels, [im[:, :, c] for c in channels]

    ca, planes_a = projections(left)
    cb, planes_b = projections(right)
    sa, sb = set(ca), set(cb)
    is_gray_vs_merge = (
        (ca == ("gray",) and len(sb) >= 2)
        or (cb == ("gray",) and len(sa) >= 2)
    )
    is_proper_subset = (
        "gray" not in sa
        and "gray" not in sb
        and (sa < sb or sb < sa)
    )
    if not (is_proper_subset or is_gray_vs_merge):
        return False  # Never suppress same-channel copies or disjoint single-channel recoloring.
    for p in planes_a:
        for q in planes_b:
            if min(p.std(), q.std()) < 10:
                continue
            if grid and np.corrcoef(p.ravel(), q.ravel())[0, 1] >= 0.90:
                return True
            # Permit nonlinear contrast in a common nuclear mask. Ignore
            # nearly empty or solid masks and require near-identical support.
            m, n = (plane > plane.mean() + plane.std() for plane in (p, q))
            if 0.02 < m.mean() < 0.45 and (m & n).sum() >= 0.95 * (m | n).sum():
                return True
    return False


def compare(a, b, ia, ib, va=None, vb=None):
    if min(len(a.xy), len(b.xy)) < 18:
        return
    for flip in (False, True):
        desc = sift.reflect(b.desc) if flip else b.desc
        pairs = cv.BFMatcher().knnMatch(desc, a.desc, k=2)
        good = [p for p, q in pairs if p.distance < 0.75 * q.distance]
        if len(good) < 18:
            continue
        src = np.float32([b.xy[p.queryIdx] for p in good])
        dst = np.float32([a.xy[p.trainIdx] for p in good])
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
