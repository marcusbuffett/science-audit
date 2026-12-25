"""Blot registration triage, not a decision about experimental identity.

Run as a module with a JSON list of {paper, path, sha} input records. The
scanner never writes audit records. Boxes use original raster coordinates.
"""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

from tools.scanners.pixels import channel_spread
from tools.scanners.western_blot_flow_forensics_scanner import crop, intersection

H = 32
MODES = ("normal", "horizontal", "vertical", "180")
OUT = Path("data/sweeps/blot_v2_w13")


@dataclass
class Strip:
    paper: str
    path: str
    box: tuple
    inverted: bool
    pixels: np.ndarray
    peaks: tuple


def highpass(a):
    a = a.astype(np.float32)
    return a - cv.GaussianBlur(a, (0, 0), 1.25)


def clahe(a):
    return cv.createCLAHE(3, (max(2, a.shape[1] // 24), 2)).apply(a.astype("uint8"))


def profile(a):
    # Darkness along x and its vertical centre of mass.
    ink = np.maximum(0, np.percentile(a, 80) - a.astype(np.float32))
    mass = ink.sum(axis=0)
    return mass / a.shape[0], ((np.arange(len(a))[:, None] + 0.5) * ink).sum(axis=0) / (
        mass + 1e-5
    )


def band_peaks(a):
    h, w = a.shape
    blur = cv.GaussianBlur(a, (5, 5), 1)
    low, base = np.percentile(blur, [4, 80])
    contrast = base - low
    if contrast < 24 or base < 85:
        return ()
    mask = (blur < base - 0.46 * contrast).astype("uint8")
    if not 0.04 < mask.mean() < 0.49:
        return ()
    stats = cv.connectedComponentsWithStats(mask)[2]
    islands = [
        (x, x + s, y + t / 2)
        for x, y, s, t, n in stats[1:].tolist()
        if max(7, 0.36 * h, 1.08 * t) <= s < 0.69 * w
        and 3 <= t < 0.83 * h
        and n >= 0.40 * s * t
        and 0.18 * h < y + t / 2 < 0.82 * h
    ]
    if len(islands) < 2:
        return ()
    grad = np.abs(np.diff(a.astype("float32"), axis=0))
    if (grad > 0.55 * contrast).mean() > 0.055 or grad.mean() < 0.85 * np.abs(
        np.diff(a.astype("float32"), axis=1)
    ).mean():
        return ()
    hp = highpass(a)
    if (np.abs(hp) > 1.3).mean() < 0.12 or hp.std() < 1.2:
        return ()
    p, _ = profile(blur)
    p = cv.GaussianBlur(p[None, :], (0, 1), max(1, h * 0.047))[0]
    idx = find_peaks(p, prominence=max(2, 0.10 * p.max()), distance=max(6, 0.4 * h))[0]
    cy = np.median([b[2] for b in islands])
    peaks = []
    for l, r, y in sorted(islands):
        if abs(y - cy) > 0.22 * h or (peaks and l <= peaks[-1][1]):
            continue
        if np.any((idx >= l) & (idx < r)):
            # Subpixel centre survives broad flat-topped bands.
            peaks.append(
                (l, r, float(np.average(np.arange(l, r) + 0.5, weights=p[l:r])))
            )
    return tuple(peaks) if len(peaks) >= 2 else ()


def extract(image, paper="", path=""):
    gray = image if image.ndim == 2 else cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    boxes = set()
    if 1.8 <= w / h <= 24 and h >= 12:
        boxes.add((0, 0, w, h))
    for level in (246, 185, 95):
        binary = cv.threshold(gray, level, 255, cv.THRESH_BINARY_INV)[1]
        for c in cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, s, t = cv.boundingRect(c)
            if (
                t >= 14
                and s >= 38
                and 1.8 <= s / t <= 24
                and cv.contourArea(c) >= 0.72 * s * t
            ):
                pad = max(2, round(0.08 * t))
                boxes.add((x + pad, y + pad, s - 2 * pad, t - 2 * pad))
    strips = []
    for box in sorted(boxes, key=lambda b: (-b[2] * b[3], b)):
        x, y, s, t = box
        if any(intersection(box, r.box) > 0.75 * s * t for r in strips):
            continue
        a = crop(gray, box)
        if image.ndim == 3 and (channel_spread(crop(image, box)) > 24).mean() > 0.08:
            continue
        # Use outer rows to choose the background, even on black film.
        inv = bool(np.median(a[[1, -2]]) < 128)
        if inv:
            a = 255 - a
        spans = band_peaks(a)
        if spans:
            size = round(s * H / t)
            strips.append(
                Strip(
                    paper,
                    str(path),
                    box,
                    inv,
                    cv.resize(a, (size, H)),
                    tuple(tuple(z * size / s for z in span) for span in spans),
                )
            )
    return strips


def read(record):
    path = record["path"]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != record["sha"]:
        raise ValueError(path)
    image = cv.imread(path)
    if image is None:
        raise ValueError(path)
    return extract(image, record["paper"], path)


def setup():
    cv.setNumThreads(1)


def prepare(files, folder, workers):
    # Store lossless normalized strips in one packed array, with no pickle.
    with ProcessPoolExecutor(workers, initializer=setup) as pool:
        strips = [s for rows in pool.map(read, files, chunksize=12) for s in rows]
    meta = [
        {
            "paper": s.paper,
            "path": s.path,
            "box": s.box,
            "inverted": s.inverted,
            "peaks": s.peaks,
            "width": s.pixels.shape[1],
        }
        for s in strips
    ]
    (folder / "strips.json").write_text(json.dumps(meta))
    np.save(
        folder / "pixels.npy",
        np.hstack([s.pixels for s in strips]) if strips else np.empty((H, 0), np.uint8),
    )
    return strips


def load(folder):
    pixels = np.load(folder / "pixels.npy", mmap_mode="r")
    strips = []
    x = 0
    for m in json.loads((folder / "strips.json").read_bytes()):
        w = m.pop("width")
        strips.append(Strip(pixels=pixels[:, x : x + w], **m))
        x += w
    return strips


@dataclass(frozen=True)
class Anchor:
    index: int
    left: int
    right: int
    full: bool

    @property
    def width(self):
        return self.right - self.left


def windows(i, s):
    w = s.pixels.shape[1]
    yield Anchor(i, 0, w, True)
    for (_, _, a), (_, _, b) in zip(s.peaks, s.peaks[1:]):
        d = b - a
        l = max(0, round(a - 0.48 * d))
        r = min(w, round(b + 0.48 * d))
        if r - l >= 24:
            yield Anchor(i, l, r, False)


def unit(a):
    x = a.astype("float32")
    x -= x.mean()
    return x / max(1e-6, float(cv.norm(x)))


def descriptor(s):
    # All four descriptor blocks are spatial, so flipping needs no re-extraction.
    a = s.pixels
    p, c = profile(a)
    # Weight uncertain background centroids by signal strength.
    return (p, (c - H / 2) * p, clahe(a), highpass(a))


def encode(parts, anchor):
    sl = slice(anchor.left, anchor.right)
    p, c, eq, hp = parts
    blocks = [
        unit(
            cv.resize(
                x[..., sl].reshape(-1, anchor.width),
                (16, h),
                interpolation=cv.INTER_AREA,
            )
        )
        for x, h in zip((p, c, eq, hp), (1, 1, 6, 4))
    ]
    return np.vstack([b * w for b, w in zip(blocks, (0.4, 0.2, 0.8, 0.4))])


def orient(a, mode):
    if mode & 1:
        a = a[:, ::-1]
    if mode & 2:
        a = a[::-1]
    return a


def transformed(x, mode):
    if mode & 1:
        x = x[:, :, ::-1]
    if mode & 2:
        x = x[:, [0, 1, 7, 6, 5, 4, 3, 2, 11, 10, 9, 8]]
        x[:, 1] *= -1
    return np.ascontiguousarray(x.reshape(len(x), -1))


def proposals(strips):
    """Compare every within-paper descriptor. Approximate kNN across papers."""
    anchors = []
    groups = defaultdict(list)
    rows = []
    for i, s in enumerate(strips):
        parts = descriptor(s)
        for a in windows(i, s):
            groups[s.paper].append(len(rows))
            anchors.append(a)
            rows.append(encode(parts, a))
    if len(rows) < 2:
        return
    x = np.stack(rows)
    base = transformed(x, 0)
    cv.setRNGSeed(13)
    index = cv.flann_Index(base, {"algorithm": int(len(x) > 64), "trees": 4})
    for mode in range(4):
        query = transformed(x, mode)
        for ids in groups.values():
            sim = query[ids] @ base[ids].T
            for u, v in zip(*np.where(np.triu(sim >= 0.77, 1))):
                a, b = anchors[ids[u]], anchors[ids[v]]
                if a.index != b.index and 0.69 <= b.width / a.width <= 1.44:
                    yield a, b, mode
        for start in range(0, len(x), 4096):
            nn, dist = index.knnSearch(
                query[start : start + 4096], min(len(x), 8), params={"checks": 80}
            )
            for u, k in zip(*np.where(dist <= 0.22)):
                a, b = anchors[start + u], anchors[nn[u, k]]
                if (
                    strips[a.index].paper != strips[b.index].paper
                    and 0.69 <= b.width / a.width <= 1.44
                ):
                    yield (a, b, mode) if a.index < b.index else (b, a, mode)


def ncc(a, b):
    return (
        float(
            cv.matchTemplate(
                np.ascontiguousarray(a, np.float32),
                np.ascontiguousarray(b, np.float32),
                cv.TM_CCOEFF_NORMED,
            )[0, 0]
        )
        if a.size and np.ptp(b) > 0
        else 0.0
    )


def score(a, b):
    z = ncc(a, b)
    if z < 0.90:
        return
    ha, hb = highpass(a), highpass(b)
    hp = ncc(ha, hb)
    if hp < 0.72:
        return
    controls = []
    for axis, d in ((0, 5), (1, 6), (1, 11)):
        left, right = [slice(None)] * 2, [slice(None)] * 2
        left[axis], right[axis] = slice(None, -d), slice(d, None)
        controls.extend(
            [
                ncc(ha[tuple(left)], hb[tuple(right)]),
                ncc(ha[tuple(right)], hb[tuple(left)]),
            ]
        )
    margin = hp - max(controls)
    if margin < 0.38:
        return

    # Exclude halos around the bands before evaluating the shared grain.
    def bg(x):
        low, high = np.percentile(x, [5, 80])
        mask = cv.GaussianBlur(x, (5, 5), 1) > high - 0.14 * (high - low)
        return cv.erode(mask.astype("uint8"), np.ones((5, 5), np.uint8)) > 0

    mask = bg(a) & bg(b)
    mask[:2] = mask[-2:] = False
    mask[:, :2] = mask[:, -2:] = False
    if mask.sum() < max(80, 0.07 * a.size):
        return
    xa, xb = ha[mask], hb[mask]
    if min(xa.std(), xb.std()) < 0.85:
        return
    grain = ncc(xa[None, :], xb[None, :])
    if grain < 0.72:
        return
    # Suppress isolated frame edges, smooth halos and shared row shading.
    ga, gb = texture(a)[mask], texture(b)[mask]
    if min(np.median(np.abs(ga)), np.median(np.abs(gb))) < 0.5:
        return
    detail = ncc(ga[None, :], gb[None, :])
    if detail < 0.55:
        return

    # Both members must independently resolve at least two different bands.
    def different(x):
        bands = band_peaks(x)
        if len(bands) < 2:
            return False
        shapes = [
            cv.resize(x[:, int(l) : int(r)], (16, 16)).astype(float)
            for l, r, _ in bands
        ]
        widths = [r - l for l, r, _ in bands]
        return max(widths) / min(widths) > 1.1 or any(
            np.abs(s - shapes[0]).mean() > max(6, np.ptp(x) * 0.045) for s in shapes[1:]
        )

    if different(a) and different(b):
        return {
            "zncc": z,
            "hp_ncc": hp,
            "shifted": controls,
            "margin": margin,
            "grain_ncc": grain,
            "detail_ncc": detail,
            "background_pixels": int(mask.sum()),
        }


def aligned(s, t, hit):
    # A is transformed into B's frame. Intervals are half-open.
    a = orient(s.pixels, MODES.index(hit["transform"]))
    a = cv.resize(a, (hit["scaled_width"], H))
    return crop(a, hit["window_a"]), crop(t.pixels, hit["window_b"])


def register(s, t, a, b, mode):
    """Slide full/adjacent-lane anchors at estimated scale and nearby scales."""
    u = orient(s.pixels, mode)
    v = t.pixels
    w = u.shape[1]
    cx = (a.right + a.left) / 2
    if mode & 1:
        cx = w - cx
    cy = (b.right + b.left) / 2
    ratio = b.width / a.width
    # Model scale in integer pixels over the short anchor. Include common
    # exact resamplings for noisy estimates from two isolated peaks.
    scales = [ratio, 1, 1.25, 0.8, 0.75, 1.35]
    scales.extend(ratio + k / a.width for k in (-2, 2, -1, 1))
    tested = set()
    best = None
    for scale in scales:
        # Allow 1/1.35 for a pair presented in reverse order.
        width = round(np.clip(scale, 1 / 1.35, 1.35) * w)
        if width in tested or abs(width / w - ratio) * a.width > max(
            5, 0.055 * b.width
        ):
            continue
        tested.add(width)
        ac = cx * width / w
        minwidth = int(np.ceil(0.45 * min(width, v.shape[1])))
        span = max(minwidth, round(min(a.width * width / w, b.width)))
        span = min(span, width, v.shape[1])
        x = int(np.clip(round(ac - span / 2), 0, width - span))
        y = round(cy - ac + x)
        # Keep the template inside B including partial edge crops.
        x += max(0, -y) - max(0, y + span - v.shape[1])
        if x < 0 or x + span > width:
            x = max(0, x)
            span = min(span, width - x, v.shape[1] - max(y, 0))
        if span < minwidth or span < 24:
            continue
        y = round(cy - ac + x)
        l, r = max(0, y - 5), min(v.shape[1], y + span + 5)
        if r - l < span:
            continue
        patch = cv.resize(u, (width, H))[:, x : x + span]
        res = cv.matchTemplate(v[:, l:r], patch[4:-4], cv.TM_CCOEFF_NORMED)
        _, val, _, (dx, dy) = cv.minMaxLoc(res)
        if val < 0.86:
            continue
        dy -= 4
        h = H - abs(dy)
        hit = {
            "transform": MODES[mode],
            "stretch": width / w,
            "scaled_width": width,
            "window_a": [x, max(0, -dy), span, h],
            "window_b": [l + dx, max(0, dy), span, h],
            "coverage": span / min(width, v.shape[1]),
            "shift": [l + dx - x, dy],
        }
        scores = score(*aligned(s, t, hit))
        if scores and (best is None or scores["hp_ncc"] > best["hp_ncc"]):
            best = dict(hit, **scores)
            if scores["hp_ncc"] > 0.998:
                break
    return best


def compare(strips, pair):
    a, b, m = pair
    match = register(strips[a.index], strips[b.index], a, b, m)
    if match:
        return dict(i=a.index, j=b.index, **match)


def keep_best(results):
    found = {}
    for hit in results:
        if hit:
            key = (hit["i"], hit["j"])
            if key not in found or (hit["coverage"], hit["hp_ncc"]) > (
                found[key]["coverage"],
                found[key]["hp_ncc"],
            ):
                found[key] = hit
    return [found[k] for k in sorted(found)]


def scan(strips):
    setup()
    with threadpool_limits(1):
        residuals = [texture(s.pixels) for s in strips]
        return keep_best(
            compare(strips, (a, b, m))
            for a, b, m in dict.fromkeys(proposals(strips))
            if plausible(residuals[a.index], residuals[b.index], a, b, m)
        )


def texture(x):
    return np.clip(cv.Sobel(highpass(x), cv.CV_32F, 1, 0, ksize=1), -5, 5)


def plausible(ha, hb, a, b, m):
    # Horizontal derivatives reverse sign on reflection. Limit edge energy
    # so the texture gate cannot be dominated by a frame or lane divider.
    x = orient(ha[:, a.left : a.right], m)
    u = cv.resize(x, (56, 24))[3:-3, 5:-5]
    v = cv.resize(hb[:, b.left : b.right], (56, 24))
    scoremap = cv.matchTemplate(v, -u if m & 1 else u, cv.TM_CCOEFF_NORMED)
    return cv.minMaxLoc(scoremap)[1] >= 0.48


def init_match(folder):
    global _strips, _residuals
    setup()
    _strips = load(folder)
    _residuals = [texture(s.pixels) for s in _strips]


def batch(lines):
    hits = []
    passed = 0
    for line in lines:
        first, second, m = json.loads(line)
        a, b = Anchor(**first), Anchor(**second)
        if plausible(_residuals[a.index], _residuals[b.index], a, b, m):
            passed += 1
            hit = compare(_strips, (a, b, m))
            if hit:
                hits.append(hit)
    return passed, hits


def original_box(s, hit, first):
    x, y, w, h = hit["window_a" if first else "window_b"]
    width = hit["scaled_width"] if first else s.pixels.shape[1]
    if first:
        mode = MODES.index(hit["transform"])
        if mode & 1:
            x = width - x - w
        if mode & 2:
            y = H - h - y
    l, t, sw, sh = s.box
    return [
        round(l + x * sw / width),
        round(t + y * sh / H),
        round(w * sw / width),
        round(h * sh / H),
    ]


def overlay(path, s, t, hit):
    """Full-source boxes, aligned copies, local contrast and red/cyan composite."""
    rows = []
    width = 1480

    def label(text):
        bar = np.full((50, width, 3), (41, 28, 16), "uint8")
        cv.putText(
            bar,
            text,
            (18, 33),
            cv.FONT_HERSHEY_SIMPLEX,
            0.72,
            (245, 245, 245),
            1,
            cv.LINE_AA,
        )
        rows.append(bar)

    for first, r in ((True, s), (False, t)):
        im = cv.imread(r.path)
        name = "A" if first else "B"
        box = original_box(r, hit, first)
        label(
            f"{name}    {r.paper}    {Path(r.path).name}    {box}    inverted={r.inverted}"
        )
        scale = min((width - 32) / im.shape[1], 1300 / im.shape[0], 2)
        im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_LANCZOS4)
        x, y, w, h = [round(k * scale) for k in box]
        cv.rectangle(
            im, (x - 3, y - 3), (x + w + 3, y + h + 3), (0, 50, 255), 3, cv.LINE_AA
        )
        row = np.full((im.shape[0] + 24, width, 3), 255, "uint8")
        left = (width - im.shape[1]) // 2
        row[12:-12, left : left + im.shape[1]] = im
        rows.append(row)
    a, b = aligned(s, t, hit)
    height = min(362, round(720 * a.shape[0] / a.shape[1]))

    def zoom(x):
        return cv.resize(x, (720, height), interpolation=cv.INTER_CUBIC)

    def pair(x, y):
        pad = np.full((height, 40, 3), 248, "uint8")
        rows.append(np.hstack((zoom(x), pad, zoom(y))))

    label("Aligned, polarity normalized     A  /  B")
    pair(*(cv.cvtColor(x, cv.COLOR_GRAY2BGR) for x in (a, b)))
    label("Local contrast (CLAHE)     A  /  B")
    pair(*(cv.applyColorMap(clahe(x), cv.COLORMAP_VIRIDIS) for x in (a, b)))
    label(
        f"Red A / cyan B     |     absolute difference x4     |     {hit['transform']}    x{hit['stretch']:.6f}    offset {hit['shift']}"
    )
    pair(
        cv.merge((b, b, a)),
        cv.cvtColor(cv.convertScaleAbs(cv.absdiff(a, b), alpha=4), cv.COLOR_GRAY2BGR),
    )
    label(
        "    ".join(
            f"{key} {hit[key]:.6f}"
            for key in ("zncc", "hp_ncc", "margin", "grain_ncc", "detail_ncc")
        )
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv.imwrite(str(path), np.vstack(rows)):
        raise OSError(path)


def render(folder, strips, hits):
    for i, hit in enumerate(hits):
        s, t = strips[hit["i"]], strips[hit["j"]]
        path = folder / "overlays" / f"{i:04d}.png"
        overlay(path, s, t, hit)
        hit["overlay_path"] = str(path)
        for name, r in [("a", s), ("b", t)]:
            hit[name] = {
                "paper": r.paper,
                "path": r.path,
                "box": original_box(r, hit, name == "a"),
                "inverted": r.inverted,
            }
    (folder / "candidates.json").write_text(json.dumps(hits, indent=1))


def main():
    from itertools import batched

    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("manifest", type=Path)
    arg.add_argument("output", type=Path)
    arg.add_argument("--workers", type=int, default=6)
    args = arg.parse_args()
    start = time.monotonic()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    files = json.loads(args.manifest.read_bytes())
    strips = prepare(files, folder, args.workers)
    stats = {
        "figures": len(files),
        "papers": len({x["paper"] for x in files}),
        "strips": len(strips),
    }
    print(stats, flush=True)

    # Deduplicate reciprocal nearest neighbors. Within-paper pairs occur once.
    def jobs():
        seen = set()
        for a, b, m in proposals(strips):
            if strips[a.index].paper != strips[b.index].paper:
                if (a, b, m) in seen:
                    continue
                seen.add((a, b, m))
            yield json.dumps([vars(a), vars(b), m])

    hits = []
    passed = total = 0
    setup()
    with (
        threadpool_limits(1),
        ProcessPoolExecutor(
            args.workers, initializer=init_match, initargs=(folder,)
        ) as pool,
    ):
        for group in batched(batched(jobs(), 2000), 80):
            for count, results in pool.map(batch, group):
                passed += count
                hits.extend(results)
            total += sum(map(len, group))
            print(total, passed, len(hits), flush=True)
    hits = keep_best(hits)
    render(folder, strips, hits)
    stats.update(
        proposals=total,
        registrations=passed,
        candidates=len(hits),
        seconds=time.monotonic() - start,
    )
    (folder / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
