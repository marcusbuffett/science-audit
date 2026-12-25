from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tools.scanners import (
    multiscale_rotation_sift_microscopy_zoom_forensics_scanner as s,
)

s.setup()


def tissue(seed=34):
    rng = np.random.default_rng(seed)
    im = np.full((320, 320, 3), (202, 178, 230), np.uint8)
    for _ in range(450):
        xy = tuple(rng.integers(0, 320, size=2))
        color = tuple(map(int, rng.integers([80, 38, 74], [180, 165, 175])))
        cv.ellipse(
            im,
            xy,
            tuple(rng.integers(2, 10, size=2)),
            float(rng.uniform(0, 180)),
            0,
            360,
            color,
            -1,
            cv.LINE_AA,
        )
    return cv.GaussianBlur(im, (3, 3), 0.6)


def pair(a, b):
    images = {"A": a, "B": b}
    p, q = [list(s.segment(im, key)) for key, im in images.items()]
    assert len(p) == len(q) == 1
    return s.compare(p[0], q[0], images.get)


@pytest.mark.parametrize(
    "scale,angle,flip,color",
    [
        (1.4, 0, False, ""),
        (1.8, 0, False, ""),
        (2.2, 0, False, ""),
        (0.6, 0, False, ""),
        (1, 23, False, ""),
        (1, 90, False, ""),
        (1, 147, False, ""),
        (1, 215, False, ""),
        (1.26, 44, True, ""),
        (0.87, 272, True, ""),
        (1, 0, False, "hue"),
        (1, 0, False, "contrast"),
    ],
)
def test_transform(scale, angle, flip, color):
    b = tissue()
    a = cv.warpAffine(
        cv.flip(b, 1) if flip else b,
        cv.getRotationMatrix2D((159.5, 159.5), angle, scale),
        (320, 320),
        borderMode=cv.BORDER_REFLECT_101,
    )
    if color == "hue":
        a = a[:, :, [1, 2, 0]].copy()
    if color == "contrast":
        a = cv.convertScaleAbs(a, alpha=0.65, beta=32)
    hit = pair(a, b)
    assert s.eligible(hit, ["IHC cells"] * 2, ["IHC cells"] * 2, ["drug", "vehicle"]), (
        hit
    )
    assert (
        abs(hit["scale"] - scale) < 0.02
        and abs((hit["angle"] - angle + 180) % 360 - 180) < 0.5
        and hit["flip"] == flip
    )
    assert (
        hit["inliers"] >= 18
        and hit["zncc"] >= 0.85
        and hit["zncc"] - hit["null"] >= 0.45
    )


@pytest.mark.parametrize(
    "caption",
    [
        "boxed region",
        "higher magnification",
        "100× and 400×",
        "enlarged inset",
        "time-lapse",
        "zoomed detail",
    ],
)
def test_declared(caption):
    a = tissue()
    hit = pair(a, a)
    assert hit
    assert not s.eligible(
        hit, ["control", caption], ["control", "treatment"], ["a", "b"]
    )
    assert not s.eligible(
        hit, ["control", "treatment"], ["control", caption], ["a", "b"]
    )


def test_box():
    a = tissue()
    b = cv.rectangle(a.copy(), (65, 60), (165, 160), (255, 255, 255), 2)
    hit = pair(a, b)
    assert hit and hit["box_veto"]


@pytest.mark.parametrize("seed", range(6))
def test_null(seed):
    a, b = tissue(seed), tissue(seed + 12)
    if seed % 2:
        for m in (a, b):
            cv.rectangle(m, (202, 292), (300, 301), (0, 0, 0), -1)
            cv.putText(m, "50 um", (210, 280), 0, 0.6, (0, 0, 0), 2)
    assert pair(a, b) is None


@pytest.mark.parametrize("kind", ["bars", "blot", "text", "facs", "line"])
def test_art(kind):
    a = np.full((240, 300, 3), 255, np.uint8)
    ink = (20, 20, 20)
    if kind == "facs":
        for p in (
            np.random.default_rng(21).normal((125, 100), 28, (1400, 2)).astype(int)
        ):
            cv.circle(a, tuple(p), 1, (0, 50, 175), -1)
    for i in range(8):
        x = i * 34
        if kind == "bars":
            cv.rectangle(a, (x, 235), (x + 21, 20 + i * 19), ink, -1)
        if kind == "blot":
            cv.rectangle(a, (x, 100), (x + 24, 111), ink, -1)
            a = cv.GaussianBlur(a, (7, 7), 2)
        if kind == "text":
            cv.putText(a, "Example caption", (15, 20 + 28 * i), 0, 0.6, ink)
        if kind == "line":
            cv.line(a, (x, 10), (x + 30, 230), ink, 2)
    assert not list(s.segment(a))


@pytest.mark.corpus(
    "data/papers/{paper}/figures/{file_a}",
    "data/papers/{paper}/figures/{file_b}",
)
@pytest.mark.parametrize(
    "paper,file_a,file_b,origin_a,origin_b,scale,angle,flip",
    [
        (
            "PMC5543473",
            "CAS-108-1681-g002.jpg",
            "CAS-108-1681-g002.jpg",
            (546, 52),
            (630, 52),
            0.995,
            216.48,
            True,
        ),
        (
            "PMC4029244",
            "1476-4598-12-157-3.jpg",
            "1476-4598-12-157-4.jpg",
            (21, 158),
            (25, 498),
            1.122,
            90,
            False,
        ),
        (
            "PMC4884997",
            "oncotarget-07-8341-g003a.jpg",
            "oncotarget-07-8341-g003b.jpg",
            (343, 1053),
            (240, 356),
            0.771,
            0.08,
            False,
        ),
    ],
)
def test_historical(paper, file_a, file_b, origin_a, origin_b, scale, angle, flip):
    root = Path("data/papers") / paper / "figures"

    def panel(name, origin):
        path = str(root / name)
        return next(
            p for p in s.segment(s.fields.decode(path), path) if p.box[:2] == origin
        )

    a, b = panel(file_a, origin_a), panel(file_b, origin_b)
    hit = s.compare(a, b, s.fields.decode)
    assert hit and hit["zncc"] >= 0.85 and hit["inliers"] >= 18
    assert (
        hit["flip"] == flip
        and abs(hit["scale"] - scale) < 0.01
        and abs(hit["angle"] - angle) < 0.1
    )
    assert hit == s.compare(a, b, s.fields.decode)


def test_magnification_context():
    assert not s.declared("Tca8113 xenografts (original magnification, x400)")
    assert s.declared("Tca8113 xenografts (x100)", "same sample, x400")


def test_dual_review():
    hit = pair(tissue(), tissue())
    captions = (["IHC"] * 2, ["IHC"] * 2)
    labels = ["vehicle", "drug"]
    assert s.corroborated(hit, hit, captions, labels)
    assert not s.corroborated(hit, dict(hit, flip=True), captions, labels)
    assert not s.corroborated(hit, None, captions, labels)
    assert not s.corroborated(hit, hit, captions, ["vehicle"] * 2)
    assert not s.corroborated(dict(hit, b=hit["a"]), hit, captions, labels)
