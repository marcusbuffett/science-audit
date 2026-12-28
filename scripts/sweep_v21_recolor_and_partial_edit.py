import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from batch_scanner.detectors.visual_sift_forensics import (
    channel_merge,
    overlay_mask,
    sift,
    text_panel,
)

DATA = ROOT / "data_tmp/shadow_bench_500"
CROPS = Path("/tmp/v21_track3_crops")
RECOLOR = "stain_lut_invariant_reuse"
EDIT = "partial_panel_tampering"
FLOW = "local_liquify_warp"
cv.setNumThreads(1)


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


def specimen(im):
    if min(im.shape[:2]) < 90 or text_panel(im):
        return False
    gray = sift.plane(im)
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


class Panel:
    def __init__(self, im, path, box):
        self.im, self.path, self.box = im, path, box
        self.mask = overlay_mask(im)
        self.features = []
        detector = cv.SIFT_create(nfeatures=42, contrastThreshold=0.018)
        ratio = min(1, 136 / max(self.mask.shape))
        thumb = cv.resize(im, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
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
                self.features.append(
                    (xy, np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)))
                )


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
    if global_score < 0.25:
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
        flow = cv.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 15, 6, 5, 1.2, 0)
        flow = cv.GaussianBlur(flow, (0, 0), 1.5)
        mag = cv.magnitude(*cv.split(flow))
        peak = float(mag[valid].max())
        active = float((mag[valid] > 1).mean())
        bg = float(np.median(mag[valid & ~suspect]))
        if 2 <= peak <= 18 and active < 0.35 and bg < 0.5:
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
        if strokes.mean() < 0.05:
            mask[cv.dilate(strokes, np.ones((7, 7), "B")) > 0] = 0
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
        if (np.ptp(delta, axis=1) > 24).mean() > 0.035:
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
        return (
            dict(
                result,
                inliers=count,
                matrix=matrix.tolist(),
                mirror=mirror,
                a=[a.path, a.box],
                b=[b.path, b.box],
            ),
            right,
            valid,
        )


def paper(row):
    start = time.monotonic()
    pid = row["paper_id"]
    panels = []
    hits = []
    results = {"paper": pid, "images": 0, "pairs": 0, "hits": hits}
    try:
        for path in sorted((DATA / "papers" / pid).glob("*.jpg")):
            im = sift.fields.decode(str(path))
            results["images"] += 1
            for p in sift.fields.segment(im, path.name):
                if time.monotonic() - start > 3.35:
                    raise TimeoutError
                if specimen(p.image):
                    panels.append(Panel(p.image, path.name, p.box))
        if results["images"] != row["n_images"]:
            raise ValueError("image count")
        for a, b in combinations(panels, 2):
            if time.monotonic() - start > 3.35:
                raise TimeoutError
            results["pairs"] += 1
            hit = compare(a, b, panels)
            if hit:
                data, _, _ = hit
                hits.append(data)
    except (TimeoutError, ValueError, cv.error, OSError) as e:
        results["error"] = repr(e)
    return dict(results, panels=len(panels), seconds=time.monotonic() - start)


def benchmark():
    start = time.monotonic()
    manifest = json.loads((DATA / "manifest.json").read_text())
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(paper, manifest))
    duration = time.monotonic() - start
    hits = [dict(hit, paper=r["paper"]) for r in rows for hit in r["hits"]]
    n = sum(bool(r["hits"]) for r in rows)
    summary = dict(
        seconds=duration,
        max_seconds=max(r["seconds"] for r in rows),
        papers=len(rows),
        hit_papers=n,
        rate=n / len(rows),
        hits=len(hits),
        errors=[(r["paper"], r["error"]) for r in rows if "error" in r],
        **{k: sum(r[k] for r in rows) for k in ["images", "panels", "pairs"]},
    )
    print(summary)
    CROPS.mkdir(exist_ok=True)
    for i, hit in enumerate(hits[:15]):
        a, b = [
            sift.crop(cv.imread(str(DATA / "papers" / hit["paper"] / name)), box)
            for name, box in [hit["a"], hit["b"]]
        ]
        b = cv.warpPerspective(b, np.array(hit["matrix"]), a.shape[1::-1])
        heat = cv.applyColorMap(cv.absdiff(a, b).max(2), cv.COLORMAP_TURBO)
        path = CROPS / f"{i}.png"
        cv.imwrite(str(path), np.hstack([a, b, heat]))
        hit["crop"] = str(path)
    Path("/tmp/v21_track3_hits.json").write_text(
        json.dumps({"summary": summary, "hits": hits, "rows": rows}, indent=2)
    )


def synthetic():
    def crop(path, box):
        return sift.crop(cv.imread(str(DATA / "papers" / path)), box)

    tissue = crop("PMC4379024/pone.0123960.g006.jpg", (46, 347, 300, 210))
    cells = crop("PMC3373505/pone.0038972.g004.jpg", (47, 55, 318, 211))
    green = crop("PMC3794931/pone.0075443.g005.jpg", (6, 73, 208, 160))[:, :, 1]
    green = cv.normalize(green, None, 0, 255, cv.NORM_MINMAX)
    blank = np.zeros_like(green)
    g = cv.merge([blank, green, blank])
    blue = cv.resize(cells[:, :, 0], green.shape[::-1])
    dapi = cv.merge([blue, blank, blank])
    merge = cv.add(g, dapi)
    hsv = cv.cvtColor(tissue, cv.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + 70) % 180
    stain = cv.flip(cv.cvtColor(hsv, cv.COLOR_HSV2BGR), 1)
    scalar = cv.normalize(cells[:, :, 1], None, 0, 255, cv.NORM_MINMAX)
    viridis = cv.applyColorMap(scalar, cv.COLORMAP_VIRIDIS)
    jet = cv.rotate(cv.applyColorMap(scalar, cv.COLORMAP_JET), cv.ROTATE_90_CLOCKWISE)
    mixed = cv.merge([green.copy(), blank.copy(), green])
    mid = green.shape[1] // 2
    mixed[:, :mid, 1] = green[:, :mid]
    mixed[:, :mid, 0] = 0
    mask = np.zeros(cells.shape[:2], "B")
    nuclei = [
        (90, 42),
        (86, 86),
        (95, 112),
        (151, 121),
        (173, 79),
        (193, 148),
        (211, 198),
        (257, 155),
        (8, 17),
        (34, 57),
        (20, 89),
        (46, 116),
        (39, 129),
        (81, 139),
        (144, 13),
        (172, 33),
        (254, 5),
        (255, 35),
        (298, 39),
        (296, 73),
        (246, 80),
        (289, 90),
        (238, 101),
        (284, 109),
        (214, 121),
        (193, 124),
        (137, 163),
        (160, 169),
        (295, 167),
        (246, 208),
        (308, 3),
        (315, 26),
    ]
    for center in nuclei[: len(nuclei) // 4]:
        cv.ellipse(mask, center, (25, 21), 0, 0, 360, 255, -1)
    healed = cv.inpaint(cells, mask, 5, cv.INPAINT_TELEA)
    noise = np.random.default_rng(3).normal(0, 3, mask.shape)
    healed[mask > 0] = np.clip(healed[mask > 0] + noise[mask > 0, None], 0, 255)
    yy, xx = np.indices(mask.shape, dtype="f")
    d2 = (xx - 179) ** 2 + (yy - 114) ** 2
    shift = 7 * np.exp(-d2 / (2 * 13**2)) * (d2 <= 900)
    warp = cv.remap(cells, xx + shift, yy, cv.INTER_CUBIC)
    stitch = cells.copy()
    cut = round(0.55 * mask.shape[1])
    stitch[:, cut:] = cells[:, cut - 25 : -25]
    label = cells.copy()
    cv.rectangle(label, (85, 50), (205, 140), (0, 0, 255), 3)
    cv.arrowedLine(label, (40, 125), (160, 90), (255, 255, 255), 4)
    cv.putText(label, "Control", (100, 175), 0, 1, (255, 255, 255), 2)
    grid_image = crop("PMC7359333/41467_2020_17300_Fig3_HTML.jpg", (379, 641, 116, 359))
    grid = [
        Panel(grid_image[y : y + 118], "channels", (0, y, 116, 118))
        for y in (0, 120, 240)
    ]
    cases = [
        ("stain", tissue, stain, RECOLOR),
        ("lut", viridis, jet, RECOLOR),
        ("mixed", g, cv.flip(mixed, 1), RECOLOR),
        ("heal", cells, healed, EDIT),
        ("warp", cells, warp, FLOW),
        ("stitch", cells, stitch, EDIT),
        ("annotation", cells, label, None),
        ("DAPI", dapi, merge, None),
        ("GFP", g, merge, None),
        ("split", dapi, g, None),
        ("gray", cv.merge([green] * 3), merge, None),
        ("unchanged", cells, cells, None),
    ]
    results = {}
    for name, left, right, expected in cases:
        figure = np.full(
            (
                max(left.shape[0], right.shape[0]) + 20,
                left.shape[1] + right.shape[1] + 30,
                3,
            ),
            255,
            "B",
        )
        for x, im in [(10, left), (20 + left.shape[1], right)]:
            figure[10 : 10 + im.shape[0], x : x + im.shape[1]] = im
        panels = [
            Panel(p.image, "grid", p.box)
            for p in sift.fields.segment(figure)
            if specimen(p.image)
        ]
        eligible = len(panels) == 2
        hit = compare(*panels, panels) if eligible else None
        actual = hit[0]["kind"] if hit else None
        results[name] = {
            "eligible": eligible,
            "expected": expected,
            "actual": actual,
            "passed": eligible and actual == expected,
            "evidence": hit[0] if hit else None,
        }
    grid_hits = [
        hit[0] for a, b in combinations(grid, 2) if (hit := compare(a, b, grid))
    ]
    results["published_split_grid"] = {
        "passed": not grid_hits,
        "evidence": grid_hits,
        "expected": None,
    }
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    if parser.parse_args().synthetic:
        synthetic()
    else:
        benchmark()
