import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import combinations, islice, product

import cv2 as cv
import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.stats import rankdata

from . import visual_sift_forensics as sharp
from .visual_sift_forensics import channel_merge, overlay_mask, sift, text_panel

STRETCH = "asift_stretched_reuse"
BLUR = "blurred_or_noisy_reuse"
PHOTO = "perspective_and_specimen_rephoto"


RECOLOR = "stain_lut_invariant_reuse"
EDIT = "partial_panel_tampering"
FLOW = "local_liquify_warp"

PARTIAL = "partial_edit_and_liquify_tampering"
BAND = "single_band_blot_reuse"
PATCH = "small_patch_cross_panel_clone"
V21_RULES = {BAND, PATCH, STRETCH, BLUR, PHOTO, RECOLOR, PARTIAL}
logger = logging.getLogger(__name__)


def check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError


OPS = ["identity", "hflip", "vflip", "rot180", "rot90", "rot270"]


def move(a, k):
    if k == 1:
        return a[:, ::-1]
    if k == 2:
        return a[::-1]
    return np.rot90(a, [0, 0, 0, 2, 1, 3][k])


def patch_corr(a, b):
    return (
        float(cv.matchTemplate(a.astype("f"), b.astype("f"), cv.TM_CCOEFF_NORMED)[0, 0])
        if a.std() and b.std()
        else 0.0
    )


def hp(a):
    a = a.astype("f")
    return a - cv.GaussianBlur(a, (7, 7), 1.4)


def unit(a):
    a = a.reshape(len(a), -1).astype("f")
    a -= a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)


def crop(a, box):
    x, y, w, h = box
    return a[y : y + h, x : x + w]


def separate(a, b):
    x, y, w, h = a
    u, v, s, t = b
    return x + w <= u or u + s <= x or y + h <= v or v + t <= y


def bands(a, name):
    for inv in (False, True):
        g = 255 - a if inv else a
        stats = cv.connectedComponentsWithStats((g < 105).astype("B"))[2][1:]
        x, y, w, h, n = stats.T
        rows = stats[
            (w >= 20)
            & (w <= 130)
            & (h >= 6)
            & (h <= 42)
            & (w > 1.6 * h)
            & (w < 6 * h)
            & (n > 0.54 * w * h)
            & (n < 0.97 * w * h)
        ]
        if len(rows) > 120:
            continue
        for x, y, w, h, n in rows.tolist():
            cx, cy = x + w // 2, y + h // 2
            dx = np.abs(rows[:, 0] + rows[:, 2] / 2 - cx)
            dy = np.abs(rows[:, 1] + rows[:, 3] / 2 - cy)
            if (
                not np.any((dy < h * 3.5) & (dx > w * 0.8) & (dx < 6 * w))
                or np.sum((dx < w * 0.4) & (dy < 10 * h)) >= 5
            ):
                continue
            box = [x - w // 5, y - h // 2, w + 2 * (w // 5), h + 2 * (h // 2)]
            if min(box) < 0:
                continue
            p = crop(g, box)
            if (
                p.shape != tuple(box[2:][::-1])
                or (p >= 254).mean() > 0.35
                or p.std() < 18
            ):
                continue
            profile = p.mean(0)
            if min(profile[:3].mean(), profile[-3:].mean()) - profile.min() < 28:
                continue
            r = cv.resize(p.astype("f"), (48, 24))
            micro = hp(r)
            if micro.std() < 1.5 or np.abs(r - r[:, ::-1]).mean() < 3:
                continue
            yield name, box, inv, r, g


def shared_strip(a, b, x, y, k):
    left, top, w, h = x
    u, v, s, t = y
    matches = 0
    for lane in (-3, -2, -1, 1, 2, 3):
        start = left + lane * w
        target = u + (-lane if k in (1, 3) else lane) * s
        if start < 0 or target < 0 or start + w > a.shape[1] or target + s > b.shape[1]:
            continue
        p = move(crop(a, [start, top, w, h]), k)
        q = cv.resize(crop(b, [target, v, s, t]), (w, h))
        if min(p.std(), q.std()) > 18 and patch_corr(p, q) > 0.97:
            matches += 1
    return matches >= 3


def percentile_image(g):
    counts = np.bincount(g.ravel(), minlength=256)
    return (counts.cumsum() - counts * 0.5).astype("f")[g]


def single_band_blot_reuse(items, deadline):
    if len(items) < 3:
        return []
    data = np.stack([r for _, _, _, r, _ in items])
    ranks = rankdata(data.reshape(len(data), -1), axis=1).reshape(data.shape)
    detail = np.stack([hp(r) for r in data])
    scores = []
    for k in range(4):

        def similarity(values, k=k):
            return unit(values) @ unit(np.stack([move(r, k) for r in values])).T

        scores.append((similarity(ranks), similarity(detail)))
    combined = np.stack([0.45 * r + 0.55 * d for r, d in scores])
    np.fill_diagonal(combined[0], -1)
    best = combined.max(0)
    np.fill_diagonal(best, -1)
    hits = []
    candidates = np.argwhere(np.triu(best >= 0.845, 1))
    for i, j in sorted(candidates, key=lambda pair: -best[tuple(pair)])[:100]:
        check(deadline)
        a, x, ia, p, ga = items[i]
        b, y, ib, q, gb = items[j]
        if a == b and not separate(x, y):
            continue
        if not all(0.65 <= s / t <= 1.55 for s, t in zip(x[2:], y[2:])):
            continue
        k = int(combined[:, i, j].argmax())
        rank, high = [float(s[i, j]) for s in scores[k]]
        null = float(np.delete(best[[i, j]], [i, j], axis=1).max())
        value = best[i, j]
        original = y
        for op, scale in product(range(4), (0.75, 0.9, 1.0, 1.15, 1.30, 1.45)):
            if combined[op, i, j] < 0.78:
                continue
            template = move(crop(ga, x), op)
            u, v, w, h = original
            if scale != 1.0:
                template = cv.resize(template, None, fx=scale, fy=1.0)

            left, top = max(0, u - 10), max(0, v - 12)
            window = gb[top : v + h + 12, left : u + w + 10]
            if any(d < e for d, e in zip(window.shape, template.shape)):
                continue
            _, peak, _, (dx, dy) = cv.minMaxLoc(
                cv.matchTemplate(
                    percentile_image(window),
                    percentile_image(template),
                    cv.TM_CCOEFF_NORMED,
                )
            )
            if peak < 0.88:
                continue
            box = [left + dx, top + dy, *template.shape[::-1]]
            if a == b and not separate(x, box):
                continue
            target = crop(gb, box)
            r, d = [percentile_image(z) for z in (template, target)]
            rr = patch_corr(r, d)
            hh = patch_corr(hp(smooth(r, 1.5)), hp(smooth(d, 1.5)))
            if rr - patch_corr(template, target) < 0.01:
                hh = patch_corr(hp(r), hp(d))
            else:
                flank = max(3, len(template) // 6)
                if (
                    min(
                        patch_corr(hp(template)[sl], hp(target)[sl])
                        for sl in (slice(0, flank), slice(-flank, None))
                    )
                    < 0.42
                ):
                    continue
            if 0.45 * rr + 0.55 * hh > value:
                value = 0.45 * rr + 0.55 * hh
                rank, high, k, y, p, q = rr, hh, op, box, move(template, op), target
        if shared_strip(ga, gb, x, y, k):
            continue
        nonlinear = rank - patch_corr(move(p, k), q) >= 0.01
        if (
            rank < (0.985 if nonlinear else 0.995)
            or high < (0.80 if nonlinear else 0.90)
            or value - null < (0.09 if nonlinear else 0.06)
        ):
            continue
        hits.append(
            {
                "rule": BAND,
                "a": a,
                "b": b,
                "box_a": x,
                "box_b": y,
                "transform": OPS[k],
                "invert": ia != ib,
                "rank": rank,
                "highpass": high,
                "null": null,
                "correlation": patch_corr(move(p, k), q),
            }
        )
    return hits


def descriptors(g, size):
    h, w = g.shape
    r = size // 2
    if min(h, w) < size:
        return
    high = hp(g)
    mag = np.abs(high)
    yy, xx = np.mgrid[r : h - r : 16, r : w - r : 16]
    y, x = np.where((mag == cv.dilate(mag, np.ones((11, 11), "B"))) & (mag > 5))
    y, x = np.r_[y, yy.ravel()], np.r_[x, xx.ravel()]
    good = (y >= r) & (x >= r) & (y < h - r) & (x < w - r)
    y, x = y[good], x[good]
    if not len(x):
        return
    step = 5 if size == 40 else 7
    offsets = np.arange(-3, 4) * step
    iy, ix = (
        y[:, None, None] + offsets[None, :, None],
        x[:, None, None] + offsets[None, None, :],
    )

    def pool(a):
        return cv.blur(a, (step, step))[iy, ix]

    gx = cv.Sobel(g, cv.CV_32F, 1, 0)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1)
    energy = pool(mag)
    diverse = cv.blur((mag > 1.5).astype("f"), (size // 2, size // 2))[y, x] > 0.52
    valid = diverse & (energy.min((1, 2)) > 0.65) & (energy.mean((1, 2)) > 2)
    if not valid.any():
        return
    v = pool(high)[valid]
    angle = pool(np.abs(gx) - np.abs(gy))[valid]

    invariant = unit(v[:, 1:-1, 1:-1])
    return (
        np.stack([x[valid], y[valid]], 1),
        invariant,
        unit(v).reshape(-1, 7, 7),
        unit(angle).reshape(-1, 7, 7),
    )


def textured(p):
    hist = np.bincount(p.ravel(), minlength=256) / p.size
    hist = hist[hist > 0]
    if (
        hist.max() > 0.16
        or -hist @ np.log2(hist) < 4.4
        or text_panel(cv.cvtColor(p, cv.COLOR_GRAY2BGR))
    ):
        return False
    return (overlay_mask(p) > 0).mean() > 0.94


def verify_patch(a, b, x, y, u, v, k):

    x += int(k in (1, 3, 4))
    y += int(k in (2, 3, 5))
    if (
        abs(
            patch_corr(
                move(a[y - 10 : y + 10, x - 10 : x + 10], k),
                b[v - 10 : v + 10, u - 10 : u + 10],
            )
        )
        < 0.9
    ):
        return
    if (
        abs(
            patch_corr(
                move(hp(a[y - 13 : y + 13, x - 13 : x + 13])[3:-3, 3:-3], k),
                hp(b[v - 13 : v + 13, u - 13 : u + 13])[3:-3, 3:-3],
            )
        )
        < 0.9
    ):
        return
    radius = 120

    def padded(g, cx, cy):
        tile = np.full((240, 240), np.nan, "f")
        left, top = max(0, cx - radius), max(0, cy - radius)
        piece = g[top : cy + radius, left : cx + radius]
        i, j = top - cy + radius, left - cx + radius
        tile[i : i + piece.shape[0], j : j + piece.shape[1]] = piece
        return tile

    p = move(padded(a, x, y), k)
    q = padded(b, u, v)
    low = radius - 10
    t = radius + 10
    seed = np.s_[low:t, low:t]
    f, h = hp(np.nan_to_num(p)), hp(np.nan_to_num(q))
    sign = 1 if patch_corr(f[seed], h[seed]) > 0 else -1
    h *= sign
    if patch_corr(f[seed], h[seed]) < 0.9:
        return
    gain = h[seed].std() / max(f[seed].std(), 1)
    ok = (
        np.isfinite(p)
        & np.isfinite(q)
        & (np.abs(h - gain * f) < max(4, 0.65 * h[seed].std()))
    )
    left, top, right, bottom = low, low, t, t
    for _ in range(120):
        old = left, top, right, bottom
        if left and ok[top:bottom, left - 1].mean() > 0.83:
            left -= 1
        if top and ok[top - 1, left:right].mean() > 0.83:
            top -= 1
        if right < 2 * radius and ok[top:bottom, right].mean() > 0.83:
            right += 1
        if bottom < 2 * radius and ok[bottom, left:right].mean() > 0.83:
            bottom += 1
        if old == (left, top, right, bottom):
            break
    if min(right - left, bottom - top) < 32 or max(right - left, bottom - top) > 120:
        return
    region = np.s_[top:bottom, left:right]
    if not textured(p[region].astype("B")) or not textured(q[region].astype("B")):
        return
    inner = np.s_[top + 3 : bottom - 3, left + 3 : right - 3]
    score = patch_corr(f[inner], h[inner])
    if score < 0.86 or abs(patch_corr(p[inner], q[inner])) < 0.96:
        return
    null = 0.0
    for z in (f, h):
        m = cv.matchTemplate(
            z[region],
            f[top + 7 : bottom - 7, left + 7 : right - 7],
            cv.TM_CCOEFF_NORMED,
        )
        m[5:10, 5:10] = 0
        null = max(null, float(abs(m).max()))
    for axis in (0, 1):
        z = np.swapaxes(f[region], 0, axis)
        for shift in range(8, len(z) // 2 + 1):
            if patch_corr(z[:-shift], z[shift:]) > 0.65:
                return
    if score - null < 0.45:
        return
    context = np.isfinite(p) & np.isfinite(q)
    context[max(0, top - 5) : bottom + 5, max(0, left - 5) : right + 5] = False
    repeats = 0
    for yy in range(0, 240, 12):
        for xx in range(0, 240, 12):
            sl = np.s_[yy : yy + 12, xx : xx + 12]
            if (
                context[sl].all()
                and f[sl].std() > 1.5
                and h[sl].std() > 1.5
                and patch_corr(f[sl], h[sl]) > 0.72
            ):
                repeats += 1
                if repeats >= 2:
                    return
    mask = np.zeros(p.shape, "B")
    mask[region] = 1
    i, j, w, d = cv.boundingRect(move(mask, [0, 1, 2, 3, 5, 4][k]))
    return {
        "rule": PATCH,
        "box_a": [x + i - radius, y + j - radius, w, d],
        "box_b": [u + left - radius, v + top - radius, right - left, bottom - top],
        "transform": OPS[k],
        "invert": sign < 0,
        "highpass": score,
        "null": null,
        "correlation": patch_corr(p[region], q[region]),
    }


def small_patch_cross_panel_clone(images, size, deadline):
    groups = []
    for name, g in images.items():
        check(deadline)
        d = descriptors(g, size)
        if d:
            groups.append((*d, np.repeat(name, len(d[0]))))
    if not groups:
        return []
    xy, key, vec, ang, names = map(np.concatenate, zip(*groups))
    if len(key) < 2:
        return []
    coords = np.abs(np.arange(5) - 2)
    orbit = np.minimum.outer(coords, coords) * 3 + np.maximum.outer(coords, coords)
    invariant = np.concatenate(
        [np.sort(abs(key[:, orbit.ravel() == o]), axis=1) for o in np.unique(orbit)],
        axis=1,
    )
    cv.setRNGSeed(21)
    index = cv.flann_Index(invariant, {"algorithm": 1, "trees": 2})
    indices, dist = index.knnSearch(invariant, min(4, len(key)), params={"checks": 16})
    rows, cols = np.where((dist < 0.065) & (indices != np.arange(len(key))[:, None]))
    i, j = indices[rows, cols], rows
    hits = []
    for k in range(6):
        check(deadline)

        def dot(z, k=k, i=i, j=j):
            return (z[i] * move(z[j].transpose(1, 2, 0), k).transpose(2, 0, 1)).sum(
                (1, 2)
            )

        good = (
            (abs(dot(key.reshape(-1, 5, 5))) > 0.84)
            & (abs(dot(vec)) > 0.28)
            & (dot(ang) * (-1 if k >= 4 else 1) > 0.18)
        )
        chosen = np.flatnonzero(good)
        if len(chosen) > 12:
            chosen = chosen[np.argsort(dist[rows[chosen], cols[chosen]])[:12]]
        for m, n in zip(j[chosen], i[chosen]):
            check(deadline)
            a, b = names[m], names[n]
            x, y = xy[m].tolist()
            u, v = xy[n].tolist()
            if a == b and np.hypot(x - u, y - v) < 1.5 * size:
                continue
            hit = verify_patch(images[a], images[b], x, y, u, v, k)
            if hit and (a != b or separate(hit["box_a"], hit["box_b"])):
                hits.append(dict(hit, a=str(a), b=str(b)))
    return hits


def smooth(x, s):
    return cv.GaussianBlur(x, (0, 0), s)


def features(gray, mask, m):
    h, w = gray.shape
    xy = np.float32([[0, 0], [w, 0], [0, h], [w, h]]) @ m.T
    size = tuple(np.ceil(np.ptp(xy, axis=0)).astype(int))
    mat = np.column_stack((m, -xy.min(axis=0)))
    view = cv.warpAffine(gray, mat, size)
    valid = cv.warpAffine(mask, mat, size, flags=cv.INTER_NEAREST)
    keys, d = cv.SIFT_create(nfeatures=180, contrastThreshold=0.012).detectAndCompute(
        view, valid
    )
    if d is None:
        return sift.Features("", (), np.empty((0, 2), "f"), np.empty((0, 128), "f"))
    pts = cv.transform(
        np.float32([[k.pt for k in keys]]), cv.invertAffineTransform(mat)
    )[0]
    return sift.Features(
        "", (), pts, np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-8))
    )


class Panel:
    def __init__(self, im, name, box=None, mask=None):
        self.im = im
        self.path = name
        self.gray = sift.plane(im)
        h, w = self.gray.shape
        self.box = box or (0, 0, w, h)
        if mask is not None:
            self.mask = mask
        self.object = mask is not None
        self.scale = 1 if self.object else min(1, 340 / max(w, h))

    @cached_property
    def mask(self):
        return overlay_mask(self.im)

    @cached_property
    def text(self):
        return text_panel(self.im)

    @cached_property
    def eligible(self):
        hist = cv.calcHist([self.gray], [0], self.mask, [256], [0, 256]).ravel()
        p = hist[hist > 0] / max(hist.sum(), 1)
        detail = cv.absdiff(self.gray, smooth(self.gray, 2))
        dense = cv.resize(
            cv.inRange(detail, 3, 120), (5, 5), interpolation=cv.INTER_AREA
        )
        return (
            -(p * np.log2(p)).sum() > 4.2 and (dense > 19).sum() >= 14 and not self.text
        )

    @cached_property
    def specimen(self):
        return specimen(self)

    @cached_property
    def normalized(self):
        view = cv.resize(self.gray, (48, 48), interpolation=cv.INTER_AREA).astype("f")
        return unit((view - smooth(view, 3))[None]).reshape(view.shape)

    @cached_property
    def preview(self):
        return features(
            smooth(self.gray, 1.4),
            np.full(self.gray.shape, 255, "B"),
            np.eye(2) * min(0.6, 128 / max(self.gray.shape)),
        )

    @cached_property
    def native(self):
        return features(self.gray, self.mask, np.eye(2) * self.scale)

    @cached_property
    def tilted(self):
        return [
            features(
                self.gray,
                self.mask,
                (np.eye(2) - (1 - 1 / tilt) * np.outer(v, v))
                * min(self.scale, 245 / max(self.gray.shape)),
            )
            for tilt in (1.75, 2.35)
            for v in ([1, 0], [0, 1], np.array([1, 1]) / np.sqrt(2))
            if tilt == 1.75 or np.sum(v) == 1
        ]

    @cached_property
    def coarse(self):
        return [
            features(smooth(self.gray, 1.2), self.mask, np.eye(2) * k)
            for k in (0.5, 0.33)
        ]

    @cached_property
    def features(self):
        descriptors = []
        detector = cv.SIFT_create(nfeatures=72, contrastThreshold=0.018)
        ratio = min(1, 156 / max(self.mask.shape))
        thumb = cv.resize(
            self.im, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA
        )
        scale = np.array(self.mask.shape[::-1], dtype="f") / thumb.shape[1::-1]
        mask = cv.resize(self.mask, thumb.shape[1::-1])
        for v in views(thumb):
            if v.std() < 1e-4:
                continue
            lo, hi = np.percentile(v, [1, 99])
            if hi <= lo:
                continue
            norm = np.clip((v - lo) * (255 / (hi - lo)), 0, 255).astype("B")
            keys, d = detector.detectAndCompute(norm, mask)
            if d is not None and len(d) >= 12:
                xy = np.float32((np.float32([k.pt for k in keys]) + 0.25) * scale - 0.5)
                descriptors.append((xy, np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))))
        return descriptors

    @cached_property
    def standard(self):
        return sharp.valid_features(
            sift.describe(self.im, self.path, self.box), self.mask
        )


def matches(a, b, flip):
    if min(len(a.xy), len(b.xy)) < 3:
        return
    pairs = cv.BFMatcher().knnMatch(a.reflected if flip else a.desc, b.desc, k=2)
    good = [
        (u.queryIdx, u.trainIdx) for u, v in pairs if u.distance < 0.79 * v.distance
    ]
    if len(good) < 3:
        return
    i, j = np.array(good).T
    x, y = a.xy[i], b.xy[j]
    idx = np.unique(x.round(), axis=0, return_index=True)[1]
    return x[idx], y[idx]


def masked_corr(x, y, m):
    a, b = x[m], y[m]
    if len(a) < 50:
        return 0.0
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    return float((a * b).sum() / max(1e-8, np.sqrt((a * a).sum() * (b * b).sum())))


def gradient(x):
    return np.stack([cv.Sobel(x, cv.CV_32F, i, 1 - i) for i in (0, 1)], axis=-1)


def verify(a, b, H, kind):
    size = b.gray.shape[::-1]

    def warp(x):
        return cv.warpPerspective(x, H, size)

    src = warp(a.mask) > 250
    dst = b.mask > 0
    valid = src & dst
    obj = a.object
    if obj:
        if valid.sum() < 0.82 * (src | dst).sum():
            return
    elif (
        valid.mean() < 0.36
        or (
            cv.warpPerspective(b.mask, np.linalg.inv(H), a.gray.shape[::-1]) > 250
        ).mean()
        < 0.36
    ):
        return
    m = cv.erode(valid.astype("B"), np.ones((7, 7), "B"), borderValue=0) > 0
    if m.sum() < (220 if obj else 1400):
        return
    x, y = warp(a.gray).astype("f"), b.gray.astype("f")
    if kind == BLUR:
        colors = [smooth(z, 2).astype("f")[m] for z in (warp(a.im), b.im)]
        active = [c.std(axis=0) > max(6, 0.2 * c.std(axis=0).max()) for c in colors]
        if not np.array_equal(*active):
            return
        if np.mean(np.abs(colors[0] - colors[1])) > 12:
            return
        high = [z - smooth(z, 1) for z in (x, y)]
        ratios = [
            d[m].std() / max(0.01, (z - smooth(z, 6))[m].std())
            for d, z in zip(high, (x, y))
        ]
        transformed = np.linalg.det(H) < 0 or abs(H[0, 1]) > 0.15
        if max(ratios) < 1.55 * min(ratios):
            return
        if not transformed and masked_corr(*high, m) > 0.55:
            return
        x, y = [smooth(z, 2.6) - smooth(z, 8) for z in (x, y)]
        shift, peak = cv.phaseCorrelate(x * m, y * m)
        if peak < 0.06 or np.linalg.norm(shift) > 3:
            return
    else:
        x, y = [smooth(z, 0.8) for z in (x, y)]
        if not obj:
            x, y = [z - smooth(z, 4) for z in (x, y)]
    score = masked_corr(x, y, m)
    if score < (0.80 if obj or kind == BLUR else 0.74):
        return
    step = max(5, min(size) // 5) if obj else 17
    null = max(
        abs(masked_corr(x, np.roll(y, k, i), m & np.roll(m, k, i)))
        for k in (-step, step)
        for i in (0, 1)
    )
    if score - null < (0.42 if obj else 0.45 if kind == BLUR else 0.40):
        return
    if obj:
        contour = masked_corr(src.astype("f"), dst.astype("f"), np.ones_like(m))
        if contour < 0.8:
            return
        return {"score": score, "null": null, "contour": contour}
    gx, gy = [gradient(smooth(z, 1.2) if kind == BLUR else z) for z in (x, y)]
    if kind == BLUR:
        strength = np.minimum(np.linalg.norm(gx, axis=2), np.linalg.norm(gy, axis=2))
        m = m & (strength > np.median(strength[m]))
        for g in (gx, gy):
            g /= np.maximum(1, np.linalg.norm(g, axis=2, keepdims=True))
        grad = float((gx[m] * gy[m]).sum(axis=1).mean())
    else:
        grad = masked_corr(gx, gy, m)
    if grad < (0.70 if kind == BLUR else 0.74):
        return
    return dict(
        score=score,
        null=null,
        gradient=grad,
        **(
            {
                "phase_peak": peak,
                "detail_ratio": float(max(ratios) / max(1e-6, min(ratios))),
            }
            if kind == BLUR
            else {}
        ),
    )


def fit(a, b, pair, kind):
    required = 4 if a.object else 18 if kind == PHOTO else 14 if kind == BLUR else 10
    if pair is None or len(pair[0]) < required:
        return
    x, y = pair
    extra = {}
    if kind == PHOTO and not a.object:
        H, ok = cv.findHomography(x, y, cv.RANSAC, 2.2)
    else:
        M, ok = cv.estimateAffine2D(x, y, ransacReprojThreshold=2.7)
        if M is None:
            return
        H = np.vstack((M, [0, 0, 1]))
        s, t = np.linalg.svd(M[:, :2], compute_uv=False)
        if t < 0.25 or s > 4:
            return
        if a.object:
            ratio = (
                (a.gray.shape[0] - 20) / a.box[3] * b.box[3] / (b.gray.shape[0] - 20)
            )
            if t * ratio < 0.75 or s * ratio > 1.35 or s / t > 1.14:
                return
        elif kind == STRETCH:
            if not 1.30 <= s / t <= 3.0:
                return
            extra["stretch"] = float(s / t)
        elif s / t > 1.20:
            return
    if H is None or ok.sum() < required or abs(np.linalg.det(H)) < 1e-7:
        return
    x, y = x[ok.ravel() > 0], y[ok.ravel() > 0]
    for pts, p in ((x, a), (y, b)):
        if cv.contourArea(cv.convexHull(pts)) < p.gray.size * (
            0.006 if a.object else 0.09
        ):
            return
    if kind == PHOTO and not a.object:
        X = np.column_stack((x, np.ones(len(x))))
        aff = float(
            np.mean(
                np.linalg.norm(X @ np.linalg.lstsq(X, y, rcond=None)[0] - y, axis=1)
            )
        )
        err = float(
            np.mean(np.linalg.norm(cv.perspectiveTransform(x[None], H)[0] - y, axis=1))
        )
        if aff < 3 or err >= 1.5 or np.linalg.norm(H[2, :2]) < 1e-6:
            return
        extra.update(affine_error=aff, projective_error=err)
    metrics = verify(a, b, H, kind)
    if metrics:
        return dict(
            rule=kind,
            matrix=H.tolist(),
            inliers=len(x),
            mirror=bool(np.linalg.det(H) < 0),
            **metrics,
            **extra,
        )


def baseline(a, b):
    return sharp.compare(b.standard, a.standard, b.im, a.im, b.mask, a.mask)


def candidate(a, b):
    if any(abs((move(a.normalized, k) * b.normalized).sum()) > 0.50 for k in range(6)):
        return True
    for flip in (False, True):
        pair = matches(a.preview, b.preview, flip)
        if pair is not None and len(pair[0]) >= 5:
            matrix, ok = cv.estimateAffine2D(
                *pair,
                ransacReprojThreshold=max(3, max(b.gray.shape) * 0.025),
                maxIters=50,
            )
            if matrix is None or ok.sum() < 5:
                continue
            major, minor = np.linalg.svd(matrix[:, :2], compute_uv=False)
            if (
                minor < 0.2
                or major > 5
                or major > 3 * minor
                or (ok.sum() < 8 and major < 1.30 * minor)
            ):
                continue
            src, dst = (pts[ok.ravel() > 0] for pts in pair)
            if (
                min(
                    cv.contourArea(cv.convexHull(pts)) / p.gray.size
                    for pts, p in ((src, a), (dst, b))
                )
                >= 0.035
            ):
                return True
    return False


def detect(a, b, deadline):
    if not (a.eligible and b.eligible):
        return
    for k in range(4):
        if (move(a.normalized, k) * b.normalized).sum() < 0.55:
            continue
        sx, sy = np.array(b.gray.shape[::-1]) / a.gray.shape[::-1]
        if max(sx, sy) > 3 * min(sx, sy):
            continue
        x = -sx if k in (1, 3) else sx
        y = -sy if k in (2, 3) else sy
        H = np.array(
            [
                [x, 0, (b.gray.shape[1] - 1 - x * (a.gray.shape[1] - 1)) / 2],
                [0, y, (b.gray.shape[0] - 1 - y * (a.gray.shape[0] - 1)) / 2],
                [0, 0, 1],
            ]
        )
        if metrics := verify(a, b, H, BLUR):
            hit = dict(
                rule=BLUR,
                matrix=H.tolist(),
                mirror=bool(x * y < 0),
                inliers=0,
                **metrics,
            )
            if (
                metrics["null"] < 0.25
                and not sharp.channel_merge(b, a, b.im, a.im, hit)
                and (metrics["detail_ratio"] >= 1.8 or not baseline(a, b))
            ):
                return hit
    for flip in (False, True):
        native = matches(a.native, b.native, flip)
        for kind in (PHOTO, STRETCH, BLUR):
            check(deadline)
            if kind == PHOTO:
                pairs = [native]
            elif kind == STRETCH:
                pairs = [native] + [
                    matches(u, v, flip)
                    for u, v in (
                        [(a.native, t) for t in b.tilted]
                        + [(t, b.native) for t in a.tilted]
                    )
                ]
            else:
                pairs = [matches(u, v, flip) for u, v in zip(a.coarse, b.coarse)]
            for pair in pairs:
                hit = fit(a, b, pair, kind)
                if not hit or sharp.channel_merge(b, a, b.im, a.im, hit):
                    continue
                if kind == BLUR and hit["detail_ratio"] < 1.8 and baseline(a, b):
                    continue

                return hit


def objects(p):
    thumb = cv.resize(p.im, (32, 32), interpolation=cv.INTER_AREA)
    if np.max(cv.calcHist([thumb], [0, 1, 2], None, [16] * 3, [0, 256] * 3)) < 320:
        return []
    lab = cv.cvtColor(p.im, cv.COLOR_BGR2LAB)
    bg = np.median(cv.resize(lab, (32, 32)).reshape(-1, 3), axis=0)
    delta = cv.absdiff(lab, tuple(bg))
    dist = (
        cv.sqrt(
            cv.transform(
                cv.multiply(delta, delta, dtype=cv.CV_32F), np.ones((1, 3), "f")
            )
        )
        .clip(0, 255)
        .astype("B")
    )
    if (dist < 20).mean() < 0.45:
        return []
    t, _ = cv.threshold(dist, 0, 255, cv.THRESH_OTSU)
    mask = cv.morphologyEx(
        (dist > max(t, 25)).astype("B"), cv.MORPH_OPEN, np.ones((3, 3), "B")
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    out = []
    for i, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
        if (
            min(w, h) < 16
            or max(w, h) > 2.4 * min(w, h)
            or not 0.38 * w * h < n < 0.93 * w * h
            or n > p.gray.size * 0.25
        ):
            continue
        roi = np.s_[y : y + h, x : x + w]
        m = (labels[roi] == i).astype("B") * 255
        im = p.im[roi]
        if cv.meanStdDev(p.gray[roi], mask=m)[1].item() < 7:
            continue
        scale = 3 if min(w, h) < 45 else 1
        im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
        m = cv.resize(m, im.shape[1::-1])
        out.append(
            Panel(
                cv.copyMakeBorder(im, 10, 10, 10, 10, cv.BORDER_REPLICATE),
                p.path,
                (x, y, w, h),
                cv.copyMakeBorder(m, 10, 10, 10, 10, cv.BORDER_CONSTANT),
            )
        )
    return out if 3 <= len(out) <= 18 else []


def rearrange(left, right, deadline):
    if not left or not right:
        return
    for group in (left, right):
        for a, b in combinations(group, 2):
            check(deadline)
            pair = matches(a.native, b.native, False)
            if pair is not None and len(pair[0]) >= 10 and fit(a, b, pair, PHOTO):
                return
    found = []
    used = set()
    for a in left:
        for b in right:
            check(deadline)
            if b in used:
                continue
            for flip in (False, True):
                hit = fit(a, b, matches(a.native, b.native, flip), PHOTO)
                if hit:
                    found.append(dict(a=a.box, b=b.box, **hit))
                    used.add(b)
                    break
            if b in used:
                break
    if len(found) < 3:
        return

    def centers(key):
        boxes = np.float32([f[key] for f in found])
        return boxes[:, :2] + boxes[:, 2:] / 2

    x, y = centers("a"), centers("b")
    d, e = [np.linalg.norm(z[:, None] - z, axis=2) for z in (x, y)]
    if np.linalg.norm(d / d.max() - e / e.max()) > 0.35:
        return {"rule": PHOTO, "objects": found}


def panels(im, name):
    ink = cv.inRange(im, (243, 243, 243), (255, 255, 255))
    mask = cv.morphologyEx(255 - ink, cv.MORPH_OPEN, np.ones((5, 5), "B"))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        if (
            min(w, h) < 64
            or max(w, h) > 3.5 * min(w, h)
            or cv.contourArea(c) < 0.6 * w * h
        ):
            continue
        yield Panel(im[y : y + h, x : x + w], name, (x, y, w, h))
    if ink.mean() > 125 and min(im.shape[:2]) >= 110:
        yield Panel(im, name)


def gradients(im):
    im = cv.GaussianBlur(im, (5, 5), 0.9)
    x, y = (cv.Sobel(im, cv.CV_32F, i, 1 - i) for i in (1, 0))
    energy = np.sqrt(x * x + y * y).sum(2)
    angle = cv.phase((x * x - y * y).sum(2), (2 * x * y).sum(2))
    return energy, angle


def views(im):
    yield gradients(im)[0]
    rgb = im.reshape(-1, 3).astype("f")
    if rgb.mean() > 110:
        rgb = -np.log((rgb + 1) / 256)
    center, axes = cv.PCACompute(rgb, mean=None, maxComponents=2)
    for axis in axes:
        if axis.sum() < 0:
            axis = -axis
        yield ((rgb - center) @ axis).reshape(im.shape[:2])


def specimen(panel):
    im = panel.im
    if min(im.shape[:2]) < 90 or panel.text or not sift.fields.classify(im):
        return False
    gray = panel.gray
    detail = cv.absdiff(gray, cv.GaussianBlur(gray, (7, 7), 1.6))
    density = cv.resize(cv.inRange(detail, 3, 95), (5, 5), interpolation=cv.INTER_AREA)
    if (
        (density > 22).sum() < 16
        or (gray >= 248).mean() > 0.32
        or (detail < 2).mean() > 0.65
    ):
        return False
    if max(gray.shape) > 240:
        gray = cv.resize(gray, None, fx=240 / max(gray.shape), fy=240 / max(gray.shape))
    edges = cv.Canny(gray, 60, 140)
    lines = cv.HoughLinesP(
        edges, 1, np.pi / 180, 45, minLineLength=min(gray.shape) * 0.42, maxLineGap=3
    )
    return lines is None or len(lines) < 5


def align(a, b):
    if not a.features or not b.features:
        return

    def stack(p):
        return [np.vstack(t) for t in zip(*p.features)]

    x, d = stack(a)
    y, e = stack(b)
    best = 11
    result = None
    for mirror, f in [(False, e), (True, sift.reflect(e))]:
        matches = [
            m
            for m, n in cv.BFMatcher().knnMatch(f, d, k=2)
            if m.distance < 0.79 * n.distance
        ]
        if len(matches) < 12:
            continue
        src = y[[m.queryIdx for m in matches]]
        dst = x[[m.trainIdx for m in matches]]
        matrix, ok = cv.estimateAffine2D(
            src, dst, ransacReprojThreshold=2, maxIters=500
        )
        if matrix is None or (np.linalg.det(matrix[:, :2]) < 0) != mirror:
            continue
        pts = dst[ok.ravel() > 0]
        count = len(np.unique(np.round(pts / 3), axis=0))
        if count <= best or cv.contourArea(cv.convexHull(pts)) < 0.08 * a.mask.size:
            continue
        best = count
        result = np.vstack([matrix, [0, 0, 1]]), mirror, count
    return result


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / max(1e-6, np.sqrt((x * x).sum() * (y * y).sum())))


def margin(x, y, m, r):
    score = corr(x[m], y[m])
    null = []
    for axis in (0, 1):
        for step in (-r, r):
            valid = m & np.roll(m, step, axis)
            if step > 0:
                valid.swapaxes(0, axis)[:step] = False
            else:
                valid.swapaxes(0, axis)[step:] = False
            if valid.sum() > 30:
                null.append(corr(x[valid], np.roll(y, step, axis)[valid]))
    return score, score - max(null, default=1)


def high(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return g - cv.GaussianBlur(g, (0, 0), 2)


def partial_edit_and_liquify_tampering(left, right, valid):
    x, y = map(high, (left, right))
    global_score = corr(x[valid], y[valid])
    if global_score < 0.15:
        return
    h, w = x.shape
    side = max(14, min(32, min(h, w) // 11))
    shape = h // side, w // side
    scores = np.full(shape, np.nan)
    locks = np.zeros(shape, bool)
    change = np.zeros(shape, "B")
    residual = np.zeros(shape)
    suspect = np.zeros_like(valid)
    for i, j in np.ndindex(shape):
        sl = np.s_[i * side : (i + 1) * side, j * side : (j + 1) * side]
        m = valid[sl]
        u, v = x[sl], y[sl]
        if m.mean() < 0.78 or max(u[m].std(), v[m].std()) < 3:
            continue
        score, gap = margin(u, v, m, side // 3)
        scores[i, j] = score
        locks[i, j] = score >= 0.85 and gap >= 0.45
        residual[i, j] = np.sqrt(((u[m] - v[m]) ** 2).mean())
        if score <= 0.45:
            suspect[sl] = m
        if (
            0 < i < shape[0] - 1
            and 0 < j < shape[1] - 1
            and score <= 0.25
            and residual[i, j] >= 4
        ):
            change[i, j] = 1
    n = int(np.isfinite(scores).sum())
    if n < 12:
        return
    stats = {
        "global_zncc": global_score,
        "tiles": n,
        "locked": int(locks.sum()),
        "divergent": int(change.sum()),
    }
    if (scores >= 0.84).sum() >= 0.4 * n and suspect.any():
        a, b = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (left, right)]
        flow = cv.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 23, 6, 5, 1.2, 0)
        flow = cv.GaussianBlur(flow, (0, 0), 1.5)
        mag = cv.magnitude(*cv.split(flow))
        peak = float(mag[valid].max())
        active = float((mag[valid] > 1).mean())
        bg = float(np.median(mag[valid & ~suspect]))
        if 2 <= peak <= 26 and active < 0.48 and bg < 0.5:
            yy, xx = np.indices(x.shape, dtype="f")

            def warp(im):
                return cv.remap(
                    im, xx + flow[:, :, 0], yy + flow[:, :, 1], cv.INTER_LINEAR
                )

            region = suspect & (warp(valid.astype("B")) > 0)
            if region.sum() > 100:
                before = corr(x[region], y[region])
                after = corr(x[region], high(warp(right))[region])
                if before < 0.5 and after >= 0.84:
                    return dict(
                        stats,
                        kind=FLOW,
                        peak=peak,
                        active=active,
                        background=bg,
                        before=before,
                        after=after,
                    )
    if locks.sum() < 0.35 * n or change.sum() < 0.1 * n:
        return
    change[residual < 3 * np.median(residual[locks])] = 0
    sizes = cv.connectedComponentsWithStats(change, connectivity=4)[2][1:, 4]
    if change.sum() >= 0.1 * n and sizes.max(initial=0) >= 2:
        return dict(stats, kind=EDIT, divergent=int(change.sum()))


def stain_lut_invariant_reuse(a, b, m):
    ca, cb = [im[m].astype("f") for im in (a, b)]
    delta = ca - cb
    if (np.ptp(delta, axis=1) > 25).mean() < 0.15:
        return
    chroma_a = ca - ca.mean(axis=1, keepdims=True)
    chroma_b = cb - cb.mean(axis=1, keepdims=True)
    if np.linalg.norm(chroma_a - chroma_b) < 0.55 * max(
        np.linalg.norm(chroma_a), np.linalg.norm(chroma_b)
    ):
        return
    x, p = gradients(a)
    y, q = gradients(b)
    score, gap = margin(x, y, m, 9)
    strong = m & (x > x[m].mean()) & (y > y[m].mean())
    if strong.sum() < 0.08 * m.sum():
        return
    coherence = float(np.cos(p[strong] - q[strong]).mean())
    if score >= 0.76 and gap >= 0.42 and coherence >= 0.72:
        return {
            "kind": RECOLOR,
            "energy": score,
            "margin": gap,
            "orientation": coherence,
        }


def split_grid(a, b, panels, matrix):
    x, y, w, h = a.box
    u, v, s, t = b.box
    corners = np.float32([[[0, 0], [s, 0], [0, t], [s, t]]])
    if (
        a.path != b.path
        or np.abs(cv.perspectiveTransform(corners, matrix) - corners).max() > 3.5
    ):
        return False
    if min(abs(x - u) / w, abs(y - v) / h) > 0.08:
        return False
    for c in panels:
        if c in (a, b) or c.path != a.path:
            continue
        cx, cy, cw, ch = c.box
        if max(abs(cw / w - 1), abs(ch / h - 1)) > 0.06:
            continue
        if (abs(x - u) < 0.08 * w and abs(cx - x) > 0.08 * w) or (
            abs(y - v) < 0.08 * h and abs(cy - y) > 0.08 * h
        ):
            continue
        merged = cv.resize(c.im, (w, h)).astype("f")
        channels = []
        for im in (a.im, b.im):
            p = cv.resize(im, (w, h)).astype("f")
            k = int(p.std(axis=(0, 1)).argmax())
            if corr(p[:, :, k], merged[:, :, k]) > 0.65:
                channels.append(k)
        if len(set(channels)) == 2:
            return True
    return False


def compare(a, b, panels=()):
    fit = align(a, b)
    if fit is None:
        return
    matrix, mirror, count = fit
    if a.gray.shape == b.gray.shape:
        h, w = a.gray.shape
        exact = (
            np.array([[-1.0, 0, w - 1], [0, 1, 0], [0, 0, 1]]) if mirror else np.eye(3)
        )
        if (
            np.max(abs(matrix - exact) @ [w, h, 1]) < 4
            and (a.normalized * move(b.normalized, int(mirror))).sum() > 0.55
        ):
            matrix = exact
    if not mirror and split_grid(a, b, panels, matrix):
        return
    if channel_merge(a, b, a.im, b.im, {"mirror": mirror, "matrix": matrix}):
        return
    size = a.mask.shape[::-1]
    right = cv.warpPerspective(b.im, matrix, size)
    mask = cv.bitwise_and(a.mask, cv.warpPerspective(b.mask, matrix, size))
    for im in (a.im, right):
        ink = ((im.max(2) > 235) & (im.min(2) < 35)).astype("B")
        strokes = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((3, 3), "B"))
        covered = cv.dilate(strokes, np.ones((7, 7), "B")) > 0
        if covered.mean() < 0.10:
            mask[covered] = 0
        edges = cv.Canny(cv.cvtColor(im, cv.COLOR_BGR2GRAY), 40, 100)
        length = max(20, min(edges.shape) // 5)
        lines = cv.HoughLinesP(
            edges, 1, np.pi / 180, length - 4, minLineLength=length, maxLineGap=2
        )
        if lines is not None:
            for x, y, u, v in lines[:, 0]:
                cv.line(mask, (x, y), (u, v), 0, 7)
    valid = cv.erode(mask, np.ones((7, 7), "B"), borderValue=0) == 255
    if valid.mean() < 0.38:
        return
    result = stain_lut_invariant_reuse(a.im, right, valid)
    if not result:
        delta = a.im[valid].astype("f") - right[valid]
        if (np.ptp(delta, axis=1) > 24).mean() > 0.035 and corr(
            high(a.im)[valid], high(right)[valid]
        ) < 0.50:
            return
        result = partial_edit_and_liquify_tampering(a.im, right, valid)
    if result and result["kind"] == RECOLOR and not mirror and abs(matrix[0, 1]) < 0.06:
        if result["energy"] < 0.94 or result["orientation"] < 0.94:
            return
        ca, cb = a.im[valid].astype("f"), right[valid].astype("f")
        for x, y in zip(ca.T, cb.T):
            if min(x.std(), y.std()) > 8 and corr(x, y) > 0.9:
                return
    if result:
        return dict(
            result,
            rule=RECOLOR if result["kind"] == RECOLOR else PARTIAL,
            inliers=count,
            matrix=matrix.tolist(),
            mirror=mirror,
        )


def isolated(fn, *args):
    try:
        return fn(*args)
    except TimeoutError:
        raise
    except Exception:
        logger.exception("Visual scan failed in %s", fn.__name__)
        return None


def prepare(images, deadline):
    valid = {}
    for name, im in images.items():
        check(deadline)
        if (
            not isinstance(im, np.ndarray)
            or im.dtype != np.uint8
            or im.ndim not in (2, 3)
        ):
            continue
        h, w = im.shape[:2]
        if (
            min(h, w) < 12
            or max(h, w) > 32767
            or h * w > 40_000_000
            or (im.ndim == 3 and im.shape[2] not in (1, 3, 4))
        ):
            continue
        valid[name] = im
    scale = min(
        1,
        (1_000_000 / max(1, sum(im.shape[0] * im.shape[1] for im in valid.values())))
        ** 0.5,
    )
    for name, im in valid.items():
        check(deadline)
        h, w = im.shape[:2]
        ratio = min(scale, 900 / max(h, w))
        if min(h, w) * ratio < 12:
            continue
        if ratio < 1:
            im = cv.resize(im, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
        if im.ndim == 2 or im.shape[2] == 1:
            im = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
        elif im.shape[2] == 4:
            im = cv.cvtColor(im, cv.COLOR_BGRA2BGR)
        yield name, im


def panel_hits(tiles, deadline):
    arrays = []
    selected = []
    for p in sorted(tiles, key=lambda p: -p.gray.size):
        check(deadline)
        if len(arrays) < 4 and (group := isolated(objects, p)):
            arrays.append((p, group))
        if cv.meanStdDev(p.gray)[1].item() >= 7 and not p.text:
            selected.append(p)
        if len(selected) >= 6:
            break
    for (a, left), (b, right) in combinations(arrays, 2):
        check(deadline)
        if a.path == b.path and not separate(a.box, b.box):
            continue
        if hit := isolated(rearrange, left, right, deadline):
            yield a, b, hit
    for a, b in combinations(selected, 2):
        check(deadline)
        if a.path == b.path and not separate(a.box, b.box):
            continue
        if not isolated(candidate, a, b):
            continue
        if hit := isolated(detect, a, b, deadline):
            yield a, b, hit
        if (
            isolated(getattr, a, "specimen")
            and isolated(getattr, b, "specimen")
            and (hit := isolated(compare, a, b, selected))
        ):
            yield a, b, hit


def aligned_patch(hit, tiles):
    if hit["transform"] != "identity":
        return False
    offsets = []
    for key in "ab":
        x, y, w, h = hit["box_" + key]
        for panel in tiles:
            u, v, s, t = panel.box
            if (
                panel.path == hit[key]
                and u <= x
                and v <= y
                and x + w <= u + s
                and y + h <= v + t
            ):
                offsets.append((panel, x - u, y - v))
                break
    if len(offsets) != 2:
        return False
    (a, x, y), (b, u, v) = offsets
    return (
        a is not b
        and abs(x - u) <= 3
        and abs(y - v) <= 3
        and all(abs(i - j) <= 0.06 * max(i, j) for i, j in zip(a.box[2:], b.box[2:]))
    )


def channel_evidence(hit, colors):
    a, b = [crop(colors[hit[k]], hit["box_" + k]) for k in "ab"]
    a = move(a, OPS.index(hit["transform"]))
    scores = {}
    active = []
    for name, x, y in zip("bgr", cv.split(a), cv.split(b)):
        scores[name] = patch_corr(x, y)
        if min(x.std(), y.std()) >= 12:
            active.append(scores[name])
    hit["channel_scores"] = scores
    active.sort(reverse=True)
    if len(active) >= 2 and active[0] >= 0.85 and active[1] <= 0.35:
        hit["single_channel_stamp"] = True


def patch_hits(gray, colors, tiles, deadline):
    hits = []
    channels = [{}, {}, {}]
    for name, im in colors.items():
        check(deadline)
        if sharp.pixels.channel_spread(im).mean() > 10:
            for group, plane in zip(channels, cv.split(im)):
                if cv.meanStdDev(plane)[1].item() >= 12 and not np.array_equal(
                    plane, gray[name]
                ):
                    group[name] = plane
    for group in [gray, *channels]:
        if not group:
            continue
        for size in (40, 64):
            for hit in (
                isolated(small_patch_cross_panel_clone, group, size, deadline) or []
            ):
                if not aligned_patch(hit, tiles):
                    channel_evidence(hit, colors)
                    hits.append(hit)
    return hits


def cluster_one_to_many(hits):
    if len(hits) < 2:
        return hits
    locations = [hit[key] for hit in hits for key in "ab"]
    patches = [hit["rule"] in (PATCH, BAND) for hit in hits]
    nodes = DisjointSet(range(len(locations)))
    for i, j in combinations(range(len(locations)), 2):
        file, (x, y, w, h) = locations[i]
        other, (u, v, s, t) = locations[j]
        if file != other or patches[i // 2] != patches[j // 2]:
            continue
        overlap = max(0, min(x + w, u + s) - max(x, u)) * max(
            0, min(y + h, v + t) - max(y, v)
        )
        threshold = 0.35 if patches[i // 2] else 0.50
        if overlap >= threshold * (w * h + s * t - overlap):
            nodes.merge(i, j)

    def position(i):
        name, (x, y, w, h) = locations[i]
        return name, y, x, w, h

    canonical = {
        i: min(group, key=position) for group in nodes.subsets() for i in group
    }
    graph = {}
    components = DisjointSet(set(canonical.values()))
    edges = []
    for i, hit in enumerate(hits):
        a, b = canonical[2 * i], canonical[2 * i + 1]
        edges.append((a, b))
        components.merge(a, b)
        for src, dst in ((a, b), (b, a)):
            neighbors = graph.setdefault(src, {})
            if src != dst and (
                dst not in neighbors or hits[neighbors[dst]]["score"] < hit["score"]
            ):
                neighbors[dst] = i

    result = []
    seen = set()
    for i, (a, b) in enumerate(edges):
        if components.subset_size(a) < 3:
            result.append(hits[i])
            continue
        if a in seen:
            continue
        group = components.subset(a)
        anchor = min(group, key=lambda n: (-len(graph[n]), position(n)))
        best = max(
            (h for h, (src, dst) in zip(hits, edges) if src in group),
            key=lambda h: h["score"],
        )
        derived = []
        queue = [anchor]
        seen.add(anchor)
        for src in queue:
            for dst in sorted(graph[src], key=position):
                if dst in seen:
                    continue
                seen.add(dst)
                queue.append(dst)
                index = graph[src][dst]
                hit = hits[index]
                data = hit["evidence_json"]
                derived.append(
                    dict(
                        target=locations[dst],
                        source=locations[src],
                        reversed=edges[index][0] != src,
                        rule=hit["rule"],
                        score=hit["score"],
                        **{
                            key: data.get(key)
                            for key in (
                                "transform",
                                "matrix",
                                "channel_scores",
                                "single_channel_stamp",
                                "invert",
                            )
                        },
                    )
                )
        cluster = {
            "anchor": locations[anchor],
            "cluster_size": len(group),
            "derived_count": len(derived),
            "kind": "stamped_clones" if patches[i] else "one_to_many_panels",
            "derived": derived,
        }
        summary = f"One-to-many cluster: 1 source → {len(derived)} derived copies"
        if any(item["single_channel_stamp"] for item in derived):
            summary += " (single-channel cell stamp)"
        result.append(
            dict(
                best,
                summary=summary,
                evidence_json=dict(best["evidence_json"], cluster=cluster),
            )
        )
    return result


def scan_paper(images: dict[str, np.ndarray], *, time_budget_s: float = 3.5):
    deadline = time.monotonic() + time_budget_s
    hits = []
    gray = {}
    colors = {}
    tiles = []

    def location(name, box):
        h, w = images[name].shape[:2]
        rows, cols = gray[name].shape
        x, y, s, t = map(int, box)
        left, top = round(x * w / cols), round(y * h / rows)
        return [
            name,
            [
                left,
                top,
                round((x + s) * w / cols) - left,
                round((y + t) * h / rows) - top,
            ],
        ]

    def emit(a, b, data):
        rule = data["rule"]
        score = float(
            data.get(
                "score",
                data.get("highpass", data.get("energy", data.get("global_zncc", 0.95))),
            )
        )
        evidence = dict(data, a=a, b=b)
        hits.append(
            {
                "rule": rule,
                "module": "visual_v21",
                "scanner_name": f"batch_v21/{rule}",
                "score": score,
                "summary": "Review " + rule.replace("_", " "),
                "a": a,
                "b": b,
                "evidence_json": evidence,
            }
        )

    try:
        for name, im in prepare(images, deadline):
            colors[name] = im
            gray[name] = sift.plane(im)
            tiles.extend(
                isolated(lambda im=im, name=name: list(panels(im, name))) or []
            )
        if not gray:
            return hits
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(patch_hits, gray, colors, tiles, deadline)
            items = []
            for name, g in gray.items():
                check(deadline)
                items.extend(
                    isolated(
                        lambda g=g, name=name: list(
                            islice(bands(g, name), 256 - len(items))
                        )
                    )
                    or []
                )
                if len(items) >= 256:
                    break
            for hit in isolated(single_band_blot_reuse, items, deadline) or []:
                emit(
                    location(hit["a"], hit.pop("box_a")),
                    location(hit["b"], hit.pop("box_b")),
                    hit,
                )
            for a, b, hit in panel_hits(tiles, deadline):
                emit(location(a.path, a.box), location(b.path, b.box), hit)
            patches = pending.result()
        for hit in sorted(patches, key=lambda h: -np.prod(h["box_a"][2:])):
            a, b = [location(hit[k], hit.pop("box_" + k)) for k in "ab"]
            if not any(
                a[0] == x[0]
                and b[0] == y[0]
                and not separate(a[1], x[1])
                and not separate(b[1], y[1])
                for other in hits
                if other["rule"] == PATCH
                for x, y in ((other["a"], other["b"]), (other["b"], other["a"]))
            ):
                emit(a, b, hit)
    except TimeoutError:
        logger.warning("Visual scan reached its time budget")
    except Exception:
        logger.exception("Visual scan failed")
    return cluster_one_to_many(hits)
