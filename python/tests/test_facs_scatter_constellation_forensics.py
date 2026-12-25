"""End-to-end raster regressions. Historical boxes are assertions, never inputs."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tools.scanners import facs_scatter_constellation_forensics_scanner as scan


def draw(
    seed,
    angle=0,
    mirror=False,
    stretch=1,
    shift=(0, 0),
    gate=125,
    color=(0, 0, 180),
    label="6.68%",
    frame=True,
    bimodal=False,
):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.195, (210, 2))
    if bimodal:
        x[:105, 0] += 0.18
        x[105:, 0] -= 0.18
    x = x[np.max(abs(x), axis=1) < 0.465]
    if mirror:
        x[:, 0] *= -1
    x = x @ cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2] + 0.5
    w, h = round(320 * stretch), 320
    img = np.full((h + 40, w + 40, 3), 255, np.uint8)
    if frame:
        cv.rectangle(img, (20, 20), (w + 20, h + 20), (0, 0, 0), 2)
    for a, b in np.rint(x * [w, h] + 20 + np.array(shift)).astype(int):
        if 22 < a < w + 18 and 22 < b < h + 18:
            cv.circle(img, (a, b), 2, color, -1, cv.LINE_AA)
    if gate:
        cv.line(img, (gate, 20), (gate, h + 20), (30, 30, 30), 1)
        cv.line(img, (20, gate), (w + 20, gate), (30, 30, 30), 1)
        cv.putText(
            img,
            label,
            (w - 46, 45),
            cv.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv.LINE_AA,
        )
    return cv.imdecode(cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 89])[1], 1)


def match(a, b, cross=False):
    panels = []
    for i, image in enumerate((a, b)):
        panels.extend(
            dict(p, side=i, paper=str(i if cross else 0)) for p in scan.segment(image)
        )
    if len(panels) < 2:
        return False
    for i, j in scan.candidates(panels):
        p, q = panels[i], panels[j]
        if p["side"] == q["side"]:
            continue
        hit = scan.consensus(p, q)
        if hit and scan.confirm(hit, p, q, [a, b], [])["passed"]:
            return True
    return False


@pytest.mark.parametrize(
    "seed,change",
    list(
        enumerate(
            [
                {"gate": 193, "label": "7.06%"},
                {"color": (213, 10, 0)},
                {"stretch": 1.35},
                {"shift": (22, -16)},
                {"angle": 90},
                {"mirror": True},
                {"angle": 180},
                {"angle": 23},
                {"color": (0, 0, 0), "gate": 152},
                {"shift": (-29, 22), "gate": 180},
                {"mirror": True, "angle": 90},
                {"gate": 0, "color": (135, 55, 0)},
            ]
        )
    ),
)
def test_positive(seed, change):
    assert match(draw(seed), draw(seed, **change), cross=seed in (1, 5, 10, 11))


def distractor(seed, kind):
    rng = np.random.default_rng(seed)
    img = np.full((360, 360, 3), 255, np.uint8)
    cv.rectangle(img, (20, 20), (340, 340), (0, 0, 0), 2)
    if kind == "grid":
        for x, y in rng.integers(2, 16, (220, 2)) * 20:
            cv.circle(img, (x, y), 2, (0, 0, 0), -1)
    elif kind in ("bars", "boxes", "blot"):
        for x in range(36, 312, 35):
            y = int(rng.integers(75, 270))
            cv.rectangle(
                img,
                (x, y),
                (x + 20, 338 if kind == "bars" else y + 15),
                (0, 0, 0),
                2 if kind == "boxes" else -1,
            )
        if kind == "blot":
            img = cv.GaussianBlur(img, (13, 13), 3)
    elif kind == "microscopy":
        img[22:338, 22:338] = rng.integers(0, 210, (316, 316, 3), dtype="uint8")
    else:
        img[22:338, 22:338] = rng.integers(230, 256, (316, 316, 3), dtype="uint8")
    return img


@pytest.mark.parametrize("seed", range(18))
def test_negative(seed):
    if seed < 12:
        a, b = [draw(s, bimodal=seed >= 6) for s in (seed, seed + 50)]
    else:
        kind = ["grid", "bars", "boxes", "blot", "microscopy", "empty"][seed - 12]
        a = distractor(seed, kind)
        b = a.copy()
    assert not match(a, b)


@pytest.mark.corpus("data/papers/PMC{pmc}/figures")
@pytest.mark.parametrize(
    "pmc,patterns,expected",
    [
        ("4255101", ["*f6.jpg"], [(176, 38), (465, 37)]),
        ("13649496", ["*001.webp", "*004.webp"], [(70, 60), (70, 59)]),
        ("6307767", ["*004.jpg"], [(543, 453), (50, 452)]),
    ],
)
def test_confirmed(pmc, patterns, expected):
    folder = Path("data/papers/PMC" + pmc + "/figures")
    panels = []
    for pattern in patterns:
        path = next(folder.glob(pattern))
        panels.extend(scan.job({"path": str(path), "paper": pmc}))
    for i, j in scan.candidates(panels):
        p, q = panels[i], panels[j]
        hit = scan.screen_pair(p, q, [])
        if (
            hit
            and hit["raster"]["passed"]
            and np.allclose([p["box"][:2], q["box"][:2]], expected, atol=3)
        ):
            return
    pytest.fail("missed confirmed panel pair")


def test_frameless_cross_paper():
    a = draw(17, gate=0, frame=False)
    b = draw(17, gate=0, frame=False, color=(0, 110, 0))
    assert match(a, b, True)


def test_identical_core_independent_periphery():
    a, b = draw(32), draw(72)
    for image in (a, b):
        cv.ellipse(image, (180, 180), (65, 42), 25, 0, 360, (40, 35, 180), -1)
    assert not match(a, b)


def test_shuffle_preserves_marginals():
    rng = np.random.default_rng(81)
    x = rng.normal(0.5, 0.16, (120, 2))
    y = x.copy()
    rng.shuffle(y[:, 1])
    assert (
        scan.consensus(
            {"points": x, "box": [0, 0, 310, 310]},
            {"points": y, "box": [0, 0, 310, 310]},
        )
        is None
    )
