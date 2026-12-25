"""Within-paper field correspondence screen. Coordinates are native xywh.

Angles are counterclockwise, mapping B onto A after optional horizontal
reflection. Geometry only proposes image correspondences. Incompatible
experimental assignments require explicit review in both publication formats.
"""

import argparse
import json
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.scanners import border_overlap_single_channel_fluorescence_scanner as fields

OUT = Path("data/sweeps/multiscale_zoom_rot_sift_w34")


def setup():
    cv.setNumThreads(1)
    cv.setRNGSeed(0)


def plane(image):
    # HSL lightness preserves structure when the stain hue changes.
    b, g, r = cv.split(image)
    return cv.addWeighted(cv.max(cv.max(b, g), r), 0.5, cv.min(cv.min(b, g), r), 0.5, 0)


def interior(image):
    h, w = image.shape[:2]
    ink = cv.inRange(image, (247, 247, 247), (255, 255, 255))
    if cv.mean(plane(image))[0] > 90:
        ink |= cv.inRange(image, (0, 0, 0), (15, 15, 15))
    for low, high in [((0, 210, 210), (45, 255, 255)), ((210, 210, 0), (255, 255, 45))]:
        ink |= cv.inRange(image, low, high)
    m = cv.bitwise_not(cv.dilate(ink, np.ones((5, 5), np.uint8)))
    edge = max(5, round(0.045 * min(h, w)))
    m[:edge] = m[-edge:] = 0
    m[:, :edge] = m[:, -edge:] = 0
    return m


@dataclass
class Features:
    path: str
    box: tuple[int, int, int, int]
    xy: np.ndarray
    desc: np.ndarray

    @cached_property
    def reflected(self):
        return reflect(self.desc)


def describe(image, path="", box=None):
    h, w = image.shape[:2]
    mask = interior(image)
    lum = plane(image)
    ratio = min(1, 560 / max(h, w))
    if ratio < 1:
        lum = cv.resize(lum, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
        mask = cv.resize(mask, lum.shape[::-1], interpolation=cv.INTER_NEAREST)
    norm = cv.createCLAHE(2.5, (4, 4)).apply(lum)
    keys, d = cv.SIFT_create(nfeatures=250).detectAndCompute(norm, mask)
    xy = np.asarray([k.pt for k in keys[:250]], np.float32).reshape(-1, 2)
    xy = (xy + 0.5) * np.array([w / lum.shape[1], h / lum.shape[0]], np.float32) - 0.5
    return Features(
        path,
        box or (0, 0, w, h),
        xy,
        d[:250] if d is not None else np.empty((0, 128), "f"),
    )


def segment(image, path=""):
    for panel in fields.segment(image, path):
        _x, _y, w, h = panel.box
        if min(w, h) < 54 or max(w, h) > 2.4 * min(w, h):
            continue
        # Reject flat background, bands and sparse axes around dense plot centers.
        l = plane(panel.image)
        detail = cv.absdiff(l, cv.GaussianBlur(l, (7, 7), 1.6))
        tiles = cv.resize(
            cv.inRange(detail, 4, 100), (5, 5), interpolation=cv.INTER_AREA
        )
        if (tiles >= 18).sum() < 17 or (tiles.max(axis=1) < 25).sum() >= 2:
            continue
        yield describe(panel.image, path, panel.box)


def extract(job):
    out, pmcid, paths = job
    arrays = {}
    meta = []
    for path in paths:
        for item in segment(fields.decode(path), path):
            i = str(len(meta))
            meta.append((path, item.box))
            arrays["d" + i] = item.desc.astype(np.uint8)
            arrays["x" + i] = item.xy
    np.savez(out / (pmcid + ".npz"), meta=json.dumps(meta), **arrays)
    n = len(meta)
    return {
        "paper": pmcid,
        "figures": len(paths),
        "panels": n,
        "pairs": n * (n - 1) // 2,
    }


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return [
            Features(p, tuple(box), f[f"x{i}"], f[f"d{i}"].astype("f"))
            for i, (p, box) in enumerate(json.loads(str(f["meta"])))
        ]


def run(fn, jobs, name, workers):
    t = time.perf_counter()
    with (
        ProcessPoolExecutor(workers, initializer=setup) as pool,
        name.open("w") as file,
    ):
        for i, row in enumerate(pool.map(fn, jobs, chunksize=2), 1):
            print(json.dumps(row), file=file, flush=True)
            if i % 250 == 0:
                print(i, round(time.perf_counter() - t, 2), flush=True)
    print(name, len(jobs), time.perf_counter() - t, flush=True)


def extract_all(name, workers):
    groups = defaultdict(list)
    for r in json.loads((OUT / f"{name}.json").read_text()):
        groups[r["paper"]].append(r["path"])
    out = OUT / name
    out.mkdir(exist_ok=True)
    run(
        extract,
        [(out, k, sorted(v)) for k, v in sorted(groups.items())],
        OUT / f"{name}.panels",
        workers,
    )


VETO = re.compile(
    r"""\b(?:insets?|zoom\w*|boxed|box(?:es)?\s+(?:indicate|show|represent)|
    magnif(?:ied|ication)\s+(?:view|region|image|area|of\s+the\s+same)|
    (?:higher|lower|high|low|different|increased|greater|various|multiple)[-\s]+magnif\w*|
    enlarge(?:d|ment)\b|close[- ]?ups?|time[- ]?lapse|same\s+(?:field|region|area|section)|
    serial\s+(?:sections?|imag\w*)|shared\s+control|same\s+control|live[- ]cell\s+imaging|
    successive\s+time|wound[- ]?healing|scratch\s+assay)\b""",
    re.IGNORECASE | re.VERBOSE,
)


def declared(*captions):
    s = " ".join(captions)
    mags = re.findall(
        r"(?<![.\w])(\d{2,4})\s*[×xX](?![a-zA-Z])|(?<!\w)[×xX]\s*(\d{2,4})\b", s
    )
    return bool(VETO.search(s)) or len({a or b for a, b in mags}) > 1


def boxed(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    for m in (
        cv.Canny(gray, 60, 150),
        cv.inRange(gray, 0, 22),
        cv.inRange(gray, 236, 255),
    ):
        for contour in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(contour)
            if (
                min(a, b) < 18
                or min(x, y, w - x - a, h - y - b) < 3
                or a * b < 0.015 * h * w
            ):
                continue
            if (
                cv.contourArea(contour) > 0.89 * a * b
                and len(cv.approxPolyDP(contour, 0.025 * min(a, b), True)) == 4
            ):
                return True
    return False


def reflect(desc):
    # In the keypoint's orientation frame a reflection reverses row order
    # and maps each relative gradient bin k to -k modulo eight.
    blocks = desc.reshape(-1, 4, 4, 8)
    return np.roll(blocks[:, ::-1, :, ::-1], 1, axis=-1).reshape(-1, 128).copy()


def fit(a, b, mirrored, desc):
    # Exact squared Euclidean distances. SIFT entries are integer-valued.
    dist = (desc @ a.desc.T) * -2
    dist += np.einsum("ij,ij->i", a.desc, a.desc)[None, :]
    dist += np.einsum("ij,ij->i", desc, desc)[:, None]
    j = dist.argmin(axis=1)
    rows = np.arange(len(j))
    best = dist[rows, j]
    dist[rows, j] = np.inf
    good = best < (0.75**2) * dist.min(axis=1)
    if good.sum() < 18:
        return
    src = b.xy[good].copy()
    dst = a.xy[j[good]]
    if mirrored:
        src[:, 0] = b.box[2] - 1 - src[:, 0]
    mat, inliers = cv.estimateAffinePartial2D(
        src,
        dst,
        method=cv.RANSAC,
        ransacReprojThreshold=2,
        maxIters=1500,
        confidence=0.999,
        refineIters=15,
    )
    if mat is None:
        return
    s = math.hypot(*mat[:, 0])
    if not 0.4 <= s <= 2.5:
        return
    mask = inliers.ravel().astype(bool)
    if mask.sum() < 18:
        return
    for pts in [src[mask], dst[mask]]:
        if (
            len(np.unique(np.rint(pts), axis=0)) < 12
            or min(np.ptp(pts, axis=0)) < 22
            or cv.contourArea(cv.convexHull(pts)) < 450
        ):
            return
    return {
        "scale": s,
        "angle": math.degrees(math.atan2(-mat[1, 0], mat[0, 0])) % 360,
        "flip": mirrored,
        "matrix": mat.tolist(),
        "inliers": int(mask.sum()),
    }


def warp(im, model, shape):
    if model["flip"]:
        im = cv.flip(im, 1)
    return cv.warpAffine(im, np.array(model["matrix"]), shape[:2][::-1])


def verify(a, b, model):
    valid = interior(a) & warp(interior(b), model, a.shape)
    valid = cv.inRange(valid, 255, 255)
    _, _, w, h = cv.boundingRect(valid)
    area = cv.countNonZero(valid)
    if area < 1600 or min(w, h) < 40:
        return
    aligned = warp(b, model, a.shape)

    def detail(im):
        return fields.highpass(cv.GaussianBlur(plane(im), (5, 5), 0.7))

    x, y = detail(a), detail(aligned)
    z = fields.zncc(x, y, valid)
    if z < 0.85:
        return
    rng = np.random.default_rng(34)
    ys = y[valid > 0]
    null = max(
        abs(float(np.corrcoef(x[valid > 0], rng.permutation(ys))[0, 1]))
        for _ in range(4)
    )
    if z - null < 0.45:
        return
    change = max(cv.mean(cv.absdiff(a, aligned), mask=valid))
    return dict(**model, zncc=z, null=null, pixels=area, change=change)


def crop(image, box):
    x, y, w, h = box
    return image[y : y + h, x : x + w]


def compare(a, b, images, reverse=None):
    if min(len(a.xy), len(b.xy)) < 18:
        return
    for flip in (False, True):
        model = fit(
            a,
            b,
            flip,
            (reverse if reverse is not None else reflect(b.desc)) if flip else b.desc,
        )
        if model is None:
            continue
        first, second = [crop(images(p.path), p.box) for p in (a, b)]
        evidence = verify(first, second, model)
        if evidence:
            return dict(
                **evidence,
                a=[a.path, a.box],
                b=[b.path, b.box],
                box_veto=boxed(first) or boxed(second),
            )


def distinct_regions(hit):
    """Contours of irregular shapes can have intersecting bounding rectangles."""
    (file_a, (x, y, w, h)), (file_b, (u, v, a, b)) = hit["a"], hit["b"]
    return file_a != file_b or x + w <= u or u + a <= x or y + h <= v or v + b <= y


def eligible(hit, xml, pdf, labels):
    """Require reviewed, incompatible assignments and complete caption evidence."""
    return bool(
        hit
        and not hit["box_veto"]
        and distinct_regions(hit)
        and all(xml)
        and all(pdf)
        and len(xml) == len(pdf) == 2
        and not declared(*xml, *pdf)
        and len(labels) == 2
        and all(labels)
        and labels[0] != labels[1]
    )


def corroborated(jpeg, pdf, captions, labels):
    """PDF estimates use the JPEG coordinate frame, with a fresh SIFT fit.

    Captions must cover the reviewed panels. Pass only the applicable
    subcaption when nearby panels depict a different assay.
    """
    return bool(
        pdf
        and not pdf["box_veto"]
        and eligible(jpeg, *captions, labels)
        and jpeg["flip"] == pdf["flip"]
        and abs(jpeg["scale"] / pdf["scale"] - 1) < 0.03
        and abs((jpeg["angle"] - pdf["angle"] + 180) % 360 - 180) < 1
        and np.linalg.norm(
            np.array(jpeg["matrix"])[:, 2] - np.array(pdf["matrix"])[:, 2]
        )
        < 5
    )


def scan(path):
    from functools import lru_cache

    panels = read(path)
    flipped = [reflect(p.desc) for p in panels]
    images = lru_cache(maxsize=4)(fields.decode)
    hits = []
    tested = 0
    cross = 0
    for j, b in enumerate(panels):
        for i in range(j):
            a = panels[i]
            if min(len(a.xy), len(b.xy)) < 18:
                continue
            tested += 1
            cross += a.path != b.path
            if hit := compare(a, b, images, flipped[j]):
                hits.append(hit)
    return {"paper": path.stem, "tested": tested, "cross": cross, "hits": hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--match", action="store_true")
    args = parser.parse_args()
    if args.match:
        run(
            scan,
            sorted((OUT / args.name).glob("*.npz")),
            OUT / f"{args.name}.matches",
            args.workers,
        )
    else:
        extract_all(args.name, args.workers)
