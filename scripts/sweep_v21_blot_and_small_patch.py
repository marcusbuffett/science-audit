import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]
from batch_scanner.detectors.visual_sift_forensics import overlay_mask, text_panel

cv.setNumThreads(1)
BASE = ROOT / "data_tmp/shadow_bench_500"
OUT = Path("/tmp/v21_track1_crops")
OPS = ["identity", "hflip", "vflip", "rot180", "rot90", "rot270"]


def move(a, k):
    if k == 1:
        return a[:, ::-1]
    if k == 2:
        return a[::-1]
    return np.rot90(a, [0, 0, 0, 2, 1, 3][k])


def corr(a, b):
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
        if min(p.std(), q.std()) > 18 and corr(p, q) > 0.97:
            matches += 1
    return matches >= 3


def single_band_blot_reuse(items):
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
        for op, scale in product(range(4), (1.0, 0.8, 1.25)):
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
                cv.matchTemplate(window, template, cv.TM_CCOEFF_NORMED)
            )
            if peak < 0.96:
                continue
            box = [left + dx, top + dy, *template.shape[::-1]]
            if a == b and not separate(x, box):
                continue
            target = crop(gb, box)
            r, d = [
                rankdata(z).reshape(z.shape).astype("f") for z in (template, target)
            ]
            rr = corr(r, d)
            hh = corr(hp(r), hp(d))
            if 0.45 * rr + 0.55 * hh > value:
                value = 0.45 * rr + 0.55 * hh
                rank, high, k, y, p, q = rr, hh, op, box, move(template, op), target
        if shared_strip(ga, gb, x, y, k):
            continue
        if rank < 0.995 or high < 0.90 or value - null < 0.06:
            continue
        hits.append(
            {
                "detector": "single_band_blot_reuse",
                "a": a,
                "b": b,
                "box_a": x,
                "box_b": y,
                "transform": OPS[k],
                "invert": ia != ib,
                "rank": rank,
                "highpass": high,
                "null": null,
                "correlation": corr(move(p, k), q),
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


def verify(a, b, x, y, u, v, k, size):

    x += int(k in (1, 3, 4))
    y += int(k in (2, 3, 5))
    if (
        abs(
            corr(
                move(a[y - 10 : y + 10, x - 10 : x + 10], k),
                b[v - 10 : v + 10, u - 10 : u + 10],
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
    l = radius - 10
    t = radius + 10
    seed = np.s_[l:t, l:t]
    f, h = hp(np.nan_to_num(p)), hp(np.nan_to_num(q))
    sign = 1 if corr(f[seed], h[seed]) > 0 else -1
    h *= sign
    if corr(f[seed], h[seed]) < 0.9:
        return
    gain = np.std(q[seed]) / max(np.std(p[seed]), 1) * sign
    diff = q.astype("f") - gain * p
    ok = np.abs(diff - np.median(diff[seed])) < max(3, 0.12 * np.std(q[seed]))
    left, top, right, bottom = l, l, t, t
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
    score = corr(f[inner], h[inner])
    if score < 0.86:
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
            if corr(z[:-shift], z[shift:]) > 0.65:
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
                and corr(f[sl], h[sl]) > 0.72
            ):
                repeats += 1
                if repeats >= 2:
                    return
    mask = np.zeros(p.shape, "B")
    mask[region] = 1
    i, j, w, d = cv.boundingRect(move(mask, [0, 1, 2, 3, 5, 4][k]))
    return {
        "detector": "small_patch_cross_panel_clone",
        "box_a": [x + i - radius, y + j - radius, w, d],
        "box_b": [u + left - radius, v + top - radius, right - left, bottom - top],
        "transform": OPS[k],
        "invert": sign < 0,
        "highpass": score,
        "null": null,
        "correlation": corr(p[region], q[region]),
    }


def small_patch_cross_panel_clone(images, size, deadline):
    groups = []
    for name, g in images.items():
        if time.monotonic() > deadline:
            raise TimeoutError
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
    rows, cols = np.where(
        (dist < 0.024)
        & (dist[:, -1:] > 0.0001)
        & (indices != np.arange(len(key))[:, None])
    )
    i, j = indices[rows, cols], rows
    hits = []
    for k in range(6):
        if time.monotonic() > deadline:
            raise TimeoutError

        def dot(z, k=k, i=i, j=j):
            return (z[i] * move(z[j].transpose(1, 2, 0), k).transpose(2, 0, 1)).sum(
                (1, 2)
            )

        good = (
            (abs(dot(key.reshape(-1, 5, 5))) > 0.91)
            & (abs(dot(vec)) > 0.28)
            & (dot(ang) * (-1 if k >= 4 else 1) > 0.18)
        )
        chosen = np.flatnonzero(good)
        if len(chosen) > 48:
            chosen = chosen[np.argsort(dist[rows[chosen], cols[chosen]])[:48]]
        for m, n in zip(j[chosen], i[chosen]):
            if time.monotonic() > deadline:
                raise TimeoutError
            a, b = names[m], names[n]
            x, y = xy[m].tolist()
            u, v = xy[n].tolist()
            if a == b and np.hypot(x - u, y - v) < 1.5 * size:
                continue
            hit = verify(images[a], images[b], x, y, u, v, k, size)
            if hit and (a != b or separate(hit["box_a"], hit["box_b"])):
                hits.append(dict(hit, a=str(a), b=str(b)))
    return hits


def scan(images, deadline=float("inf")):
    hits = single_band_blot_reuse([b for n, g in images.items() for b in bands(g, n)])
    patches = []
    for size in (40, 64):
        patches.extend(small_patch_cross_panel_clone(images, size, deadline))
    for hit in sorted(patches, key=lambda h: -np.prod(h["box_a"][2:])):
        if not any(
            h["a"] == hit["b"]
            and h["b"] == hit["a"]
            and not separate(h["box_a"], hit["box_b"])
            and not separate(h["box_b"], hit["box_a"])
            or h["a"] == hit["a"]
            and h["b"] == hit["b"]
            and not separate(h["box_a"], hit["box_a"])
            and not separate(h["box_b"], hit["box_b"])
            for h in hits
        ):
            hits.append(hit)
    return hits


def synthetic():
    paths = BASE / "papers"
    blot = cv.imread(str(paths / "PMC11344038/42003_2024_6715_Fig2_HTML.jpg"), 0)[
        755:877, 206:508
    ]
    cells = cv.imread(str(paths / "PMC10185340/elife-78558-fig3-figsupp1.jpg"), 0)[
        60:190, :
    ]
    panels = {"a": cells[:, :132], "b": cells[:, 140:270]}
    controls = [
        {"blot": blot},
        {
            "blot": cv.imread(
                str(paths / "PMC11344038/42003_2024_6715_Fig3_HTML.jpg"), 0
            )[799:, 55:]
        },
        panels,
        {"grid": np.tile(cells[:36, :36], (5, 5))},
    ]
    tissue = cv.imread(str(paths / "PMC10709594/41467_2023_43915_Fig6_HTML.jpg"), 0)[
        646:814, 167:399
    ]
    clusters = cv.imread(str(paths / "PMC11224303/41467_2024_50071_Fig7_HTML.jpg"), 0)
    fields = {"a": clusters[645:736, 68:189], "b": clusters[645:736, 203:324]}
    controls.extend([{"a": tissue}, fields])
    results = {"controls": [scan(c) for c in controls], "attacks": []}

    def record(images, src, dst, k, detector, inverted=False):
        hits = scan(images)

        def covers(box, plant):
            x, y, w, h = box
            u, v, s, t = plant
            return u <= x + w / 2 < u + s and v <= y + h / 2 < v + t

        found = any(
            h["detector"] == detector
            and h["invert"] == inverted
            and (
                covers(h["box_a"], src)
                and covers(h["box_b"], dst)
                and h["transform"] == OPS[k]
                or covers(h["box_b"], src)
                and covers(h["box_a"], dst)
                and h["transform"] == OPS[[0, 1, 2, 3, 5, 4][k]]
            )
            for h in hits
        )
        results["attacks"].append(
            {"source": src, "target": dst, "found": found, "hits": hits}
        )

    for x, y, w, h, u, v, k, scale, fn in [
        (6, 68, 64, 50, 80, 18, 1, 1, lambda p: 255 * (p / 255) ** 1.8),
        (8, 69, 60, 48, 74, 19, 0, 1.3, lambda p: 1.15 * p - 16),
        (143, 69, 146, 48, 3, 18, 3, 1, lambda p: p + 12),
    ]:
        g = blot.copy()
        p = move(g[y : y + h, x : x + w], k)
        p = cv.resize(p, (round(w * scale), h))
        g[v : v + h, u : u + p.shape[1]] = fn(p.astype("f")).clip(0, 255)
        record(
            {"blot": g},
            [x, y, w, h],
            [u, v, p.shape[1], h],
            k,
            "single_band_blot_reuse",
        )
    for original, x, y, u, v, s, k, b, fn in [
        (panels, 7, 6, 72, 70, 48, 4, "b", lambda p: p + 12),
        ({"a": tissue}, 108, 70, 12, 88, 56, 1, "a", lambda p: p),
        (fields, 3, 6, 64, 28, 44, 0, "b", lambda p: 270 - 1.1 * p),
    ]:
        imgs = {n: g.copy() for n, g in original.items()}
        p = move(imgs["a"][y : y + s, x : x + s], k)
        imgs[b][v : v + s, u : u + s] = fn(p.astype("f")).clip(0, 255)
        record(
            imgs,
            [x, y, s, s],
            [u, v, s, s],
            k,
            "small_patch_cross_panel_clone",
            s == 44,
        )
    return results


def paper(row):
    start = time.monotonic()
    name = row["paper_id"]
    images = {}
    scale = 1.0
    status = "ok"
    hits = []
    try:
        for path in sorted((BASE / "papers" / name).glob("*.jpg")):
            g = cv.imread(str(path), 0)
            images[path.name] = g
        assert len(images) == row["n_images"]
        scale = (
            min(1.0, (8500000 / sum(g.size for g in images.values())) ** 0.5)
            if images
            else 1.0
        )
        if scale < 1:
            images = {
                n: cv.resize(g, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                for n, g in images.items()
            }
        hits = scan(images, start + 2.9)
        for hit in hits:
            for key in ("box_a", "box_b"):
                hit[key] = [round(v / scale) for v in hit[key]]
    except TimeoutError:
        status = "timeout"
    except (cv.error, ValueError, AssertionError, OSError, RuntimeError) as exc:
        status = repr(exc)
    return {
        "scale": scale,
        "paper": name,
        "images": len(images),
        "seconds": time.monotonic() - start,
        "status": status,
        "hits": hits,
    }


def sweep():
    start = time.monotonic()
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(paper, json.loads((BASE / "manifest.json").read_text())))
    elapsed = time.monotonic() - start
    Path("/tmp/v21_track1_hits.json").write_text(json.dumps(rows, indent=2))
    hit_papers = sum(bool(r["hits"]) for r in rows)
    summary = {
        "wall_seconds": elapsed,
        "papers": len(rows),
        "images": sum(r["images"] for r in rows),
        "resized_papers": sum(r["scale"] < 1 for r in rows),
        "total_hits": sum(len(r["hits"]) for r in rows),
        "papers_hit": hit_papers,
        "hit_rate": hit_papers / len(rows),
        "max_seconds": max(r["seconds"] for r in rows),
        "timeouts": sum(r["status"] == "timeout" or r["seconds"] > 3 for r in rows),
        "crashes": sum(r["status"] not in ("ok", "timeout") for r in rows),
    }
    OUT.mkdir(exist_ok=True)
    crops = []
    for row in rows:
        for hit in row["hits"]:
            if len(crops) >= 15:
                break
            crops.append(save_crop(row["paper"], hit, len(crops)))
    return summary, crops


def save_crop(paper_id, hit, index):
    views = []
    for side in "ab":
        image = cv.imread(str(BASE / "papers" / paper_id / hit[side]))
        tile = crop(image, hit["box_" + side])
        views.append(
            cv.resize(
                tile,
                (round(240 * tile.shape[1] / tile.shape[0]), 240),
                interpolation=cv.INTER_CUBIC,
            )
        )
    path = OUT / f"{index:02d}_{paper_id}.png"
    if not cv.imwrite(str(path), np.hstack(views)):
        raise OSError(path)
    return str(path)


if __name__ == "__main__":
    suite = synthetic()
    print(
        sum(case["found"] for case in suite["attacks"]),
        sum(map(len, suite["controls"])),
    )
    if "sweep" in sys.argv:
        summary, crops = sweep()
        print(summary)
        Path("/tmp/v21_track1_audit.json").write_text(
            json.dumps(
                {"synthetic": suite, "benchmark": summary, "crops": crops}, indent=2
            )
        )
