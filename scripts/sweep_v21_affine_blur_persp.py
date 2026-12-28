import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from batch_scanner.detectors import visual_sift_forensics as sharp

sift = sharp.sift
cv.setNumThreads(1)
BENCH = ROOT / "data_tmp/shadow_bench_500"
CROPS = Path("/tmp/v21_track2_crops")
STRETCH = "asift_stretched_reuse"
BLUR = "blurred_or_noisy_reuse"
PHOTO = "perspective_and_specimen_rephoto"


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
        self.mask = mask if mask is not None else sharp.overlay_mask(im)
        self.object = mask is not None
        self.scale = 1 if self.object else min(1, 340 / max(w, h))

    @cached_property
    def eligible(self):
        hist = cv.calcHist([self.gray], [0], self.mask, [256], [0, 256]).ravel()
        p = hist[hist > 0] / max(hist.sum(), 1)
        detail = cv.absdiff(self.gray, smooth(self.gray, 2))
        dense = cv.resize(
            cv.inRange(detail, 3, 120), (5, 5), interpolation=cv.INTER_AREA
        )
        return (
            -(p * np.log2(p)).sum() > 4.2
            and (dense > 19).sum() >= 14
            and not sharp.text_panel(self.im)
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
                (np.eye(2) - (1 - 1 / 1.75) * np.outer(v, v)) * self.scale,
            )
            for v in ([1, 0], [0, 1], np.array([1, 1]) / np.sqrt(2))
        ]

    @cached_property
    def coarse(self):
        return [
            features(smooth(self.gray, 1.2), self.mask, np.eye(2) * k)
            for k in (0.5, 0.33)
        ]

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


def corr(x, y, m):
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
        if max(ratios) < 1.8 * min(ratios) and not (
            transformed and corr(*high, m) < 0.65
        ):
            return
        if not transformed and corr(*high, m) > 0.55:
            return
        x, y = [smooth(z, 1.5) - smooth(z, 6) for z in (x, y)]
        shift, peak = cv.phaseCorrelate(x * m, y * m)
        if peak < 0.06 or np.linalg.norm(shift) > 3:
            return
    else:
        x, y = [smooth(z, 0.8) for z in (x, y)]
        if not obj:
            x, y = [z - smooth(z, 4) for z in (x, y)]
    score = corr(x, y, m)
    if score < (0.80 if obj or kind == BLUR else 0.74):
        return
    step = max(5, min(size) // 5) if obj else 17
    null = max(
        abs(corr(x, np.roll(y, k, i), m & np.roll(m, k, i)))
        for k in (-step, step)
        for i in (0, 1)
    )
    if score - null < (0.42 if obj else 0.45 if kind == BLUR else 0.40):
        return
    if obj:
        contour = corr(src.astype("f"), dst.astype("f"), np.ones_like(m))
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
        grad = corr(gx, gy, m)
    if grad < (0.70 if kind == BLUR else 0.74):
        return
    return dict(
        score=score,
        null=null,
        gradient=grad,
        **({"phase_peak": peak} if kind == BLUR else {}),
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
            if not 1.30 <= s / t <= 2.80:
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


def detect(a, b):
    if not (a.eligible and b.eligible):
        return
    for flip in (False, True):
        native = matches(a.native, b.native, flip)
        for kind in (PHOTO, STRETCH, BLUR):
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
                hit["sharp_match"] = bool(baseline(a, b))

                return hit


def objects(p):
    lab = cv.cvtColor(p.im, cv.COLOR_BGR2LAB)
    bg = np.median(cv.resize(lab, (32, 32)).reshape(-1, 3), axis=0)
    dist = np.minimum(255, np.linalg.norm(lab.astype("f") - bg, axis=2)).astype("B")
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


def rearrange(left, right):
    if not left or not right:
        return
    for group in (left, right):
        for a, b in combinations(group, 2):
            pair = matches(a.native, b.native, False)
            if pair is not None and len(pair[0]) >= 10 and fit(a, b, pair, PHOTO):
                return
    found = []
    used = set()
    for a in left:
        for b in right:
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


def synthetic():
    def read(path):
        return cv.imread(str(BENCH / "papers" / path))

    micro = read("PMC4237405/pone.0113273.g004.jpg")[32:264, 51:285]
    hist = read("PMC3983216/pone.0094701.g002.jpg")[25:164, 6:185]
    tissue = read("PMC4481269/pone.0131105.g004.jpg")[59:248, 32:345]
    h, w = micro.shape[:2]
    rot = cv.getRotationMatrix2D((w * 0.9, h * 0.5), 15, 1)
    rot[:, 2] += 30, 52
    stretched = cv.warpAffine(
        cv.resize(micro, None, fx=1.8, fy=1), rot, (int(w * 1.8) + 60, h + 104)
    )
    blur = cv.resize(cv.resize(smooth(micro, 3), None, fx=0.4, fy=0.4), (w, h))
    noise = np.clip(
        tissue + np.random.default_rng(11).normal(0, 22, tissue.shape), 0, 255
    ).astype("B")
    noisy = cv.imdecode(cv.imencode(".jpg", noise, [cv.IMWRITE_JPEG_QUALITY, 18])[1], 1)
    h, w = tissue.shape[:2]
    quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    trap = quad.copy()
    trap[:2, 0] += [0.18 * w, -0.18 * w]
    perspective = cv.warpPerspective(
        tissue, cv.getPerspectiveTransform(quad, trap), (w, h)
    )
    pieces = [
        read("PMC7782532/41467_2020_20208_Fig6b_HTML.jpg")[66:115, x : x + 38]
        for x in (32, 70, 108)
    ]

    def row(order, angles):
        canvas = np.full((180, 510, 3), 220, "B")
        for pos, (idx, angle) in enumerate(zip(order, angles)):
            im = pieces[idx]
            m = (cv.cvtColor(im, cv.COLOR_BGR2LAB)[:, :, 1] > 140).astype("B")
            M = cv.getRotationMatrix2D((19, 24), angle, 3.5)
            M[:, 2] += 66, 66
            tile = canvas[:, pos * 170 : pos * 170 + 170]
            cv.copyTo(
                cv.warpAffine(im, M, (170, 180)), cv.warpAffine(m, M, (170, 180)), tile
            )
        return canvas

    cases = [
        ("stretch", micro, cv.flip(stretched, 1), STRETCH),
        (
            "squash",
            hist,
            cv.convertScaleAbs(
                cv.resize(hist, None, fx=1, fy=0.5), alpha=0.82, beta=18
            ),
            STRETCH,
        ),
        ("blur", micro, cv.flip(blur, 1), BLUR),
        ("noise", tissue, cv.rotate(noisy, 0), BLUR),
        ("tilt", tissue, perspective, PHOTO),
        ("objects", row([0, 1, 2], [0] * 3), row([2, 0, 1], [35, -55, 105]), PHOTO),
    ]
    controls = [
        Panel(im, "control")
        for im in [
            read("PMC4368616/pone.0120046.g005.jpg")[470:580, 235:410],
            read("PMC7782532/41467_2020_20208_Fig2_HTML.jpg")[23:93, 107:225],
            read("PMC3983216/pone.0094701.g002.jpg")[25:164, 195:365],
        ]
    ]
    results = {}
    for name, x, y, rule in cases:
        a, b = Panel(x, "a"), Panel(y, "b")
        hit = rearrange(objects(a), objects(b)) if name == "objects" else detect(a, b)
        results[name] = {
            "recalled": bool(hit and hit["rule"] == rule),
            "sharp_match": bool(baseline(a, b)),
            "hit": hit,
        }
        if name in ("stretch", "squash", "noise"):
            controls.append(a)
    return {
        "attacks": results,
        "control_pairs": 15,
        "control_hits": sum(
            bool(detect(a, b) or rearrange(objects(a), objects(b)))
            for a, b in combinations(controls, 2)
        ),
    }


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


def load_figure(path):
    im = cv.imread(str(path))
    scale = min(1, 1200 / max(im.shape[:2]))
    return (
        cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        if scale < 1
        else im
    )


def scan(row):
    start = time.monotonic()
    paper = row["paper_id"]
    paths = sorted((BENCH / "papers" / paper).glob("*.jpg"))
    tiles = []
    hits = []
    pairs = 0
    arrays = []
    timed = False
    for path in paths:
        im = load_figure(path)
        tiles.extend(panels(im, path.name))
    selected = []
    for p in sorted(tiles, key=lambda p: -p.gray.size):
        if time.monotonic() - start > 3.1:
            timed = True
            break
        if len(arrays) < 4:
            objs = objects(p)
            if objs:
                arrays.append((p, objs))
        if len(selected) < 10 and p.eligible:
            selected.append(p)
        if len(selected) == 10:
            break
    for group, is_obj in ((arrays, True), ([(p, None) for p in selected], False)):
        for (a, left), (b, right) in combinations(group, 2):
            if time.monotonic() - start > 3.1:
                timed = True
                break
            pos = {"a": [a.path, a.box], "b": [b.path, b.box]}
            if not sift.distinct_regions(pos):
                continue
            pairs += 1
            hit = rearrange(left, right) if is_obj else detect(a, b)
            if hit:
                if is_obj:
                    hit["sharp_match"] = bool(baseline(a, b))
                hits.append(dict(paper=paper, **pos, **hit))
    return {
        "paper": paper,
        "images": len(paths),
        "panels": len(selected),
        "arrays": len(arrays),
        "candidates": len(tiles),
        "pairs": pairs,
        "seconds": time.monotonic() - start,
        "timeout": timed,
        "hits": hits,
    }


def render(hit, index):
    def crop(side):
        name, (x, y, w, h) = hit[side]
        return load_figure(BENCH / "papers" / hit["paper"] / name)[y : y + h, x : x + w]

    a, b = crop("a"), crop("b")
    if "objects" in hit:
        rows = []
        for obj in hit["objects"]:
            left, right = [
                next(o.im for o in objects(Panel(im, "")) if tuple(obj[key]) == o.box)
                for key, im in zip("ab", (a, b))
            ]
            rows.append(
                np.hstack(
                    (
                        cv.warpPerspective(
                            left, np.array(obj["matrix"]), right.shape[1::-1]
                        ),
                        right,
                    )
                )
            )
        width = max(r.shape[1] for r in rows)
        out = np.vstack(
            [
                cv.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv.BORDER_CONSTANT)
                for r in rows
            ]
        )
    else:
        out = np.hstack(
            (cv.warpPerspective(a, np.array(hit["matrix"]), b.shape[1::-1]), b)
        )
    path = CROPS / f"{index}_{hit['paper']}.png"
    if not cv.imwrite(str(path), out):
        raise OSError(path)
    return str(path)


def main():
    synth = synthetic()
    print(
        {k: (v["recalled"], v["sharp_match"]) for k, v in synth["attacks"].items()},
        flush=True,
    )
    manifest = json.loads((BENCH / "manifest.json").read_text())
    start = time.monotonic()
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(scan, manifest))
    elapsed = time.monotonic() - start
    raw = [h for r in rows for h in r.pop("hits")]
    hits = [h for h in raw if not h["sharp_match"]]
    CROPS.mkdir(exist_ok=True)
    for i, hit in enumerate(sorted(raw, key=lambda h: h["sharp_match"])[:15]):
        hit["crop"] = render(hit, i)
    Path("/tmp/v21_track2_hits.json").write_text(json.dumps(hits, indent=2))
    count = len({h["paper"] for h in hits})
    summary = dict(
        seconds=elapsed,
        max_seconds=max(r["seconds"] for r in rows),
        papers=len(rows),
        crashes=0,
        raw_hits=len(raw),
        raw_papers=len({h["paper"] for h in raw}),
        sharp_matches=len(raw) - len(hits),
        hits=len(hits),
        hit_papers=count,
        rate=count / len(rows),
        net_new=sum(not h["sharp_match"] for h in hits),
        by_rule={k: sum(h["rule"] == k for h in hits) for k in (STRETCH, BLUR, PHOTO)},
        **{
            k: sum(r[k] for r in rows)
            for k in ("images", "timeout", "panels", "arrays", "pairs", "candidates")
        },
    )
    print(summary)
    Path("/tmp/v21_track2_audit.json").write_text(
        json.dumps(
            {"summary": summary, "synthetic": synth, "raw_matches": raw, "rows": rows},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
