"""Synthetic geometry controls and paper-local, unseeded benchmark retrieval."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tools.scanners import crosschannel_rot_if_dapi_clonestamp_v2_scanner as s

s.setup()


def nuclei(seed, shape=(210, 210)):
    rng = np.random.default_rng(seed)
    a = np.zeros(shape, "u1")
    for _ in range(320):
        x, y = rng.integers((0, 0), shape[::-1])
        cv.ellipse(
            a,
            (int(x), int(y)),
            (int(rng.integers(2, 8)), int(rng.integers(2, 5))),
            int(rng.integers(180)),
            0,
            360,
            int(rng.integers(55, 245)),
            -1,
        )
    return cv.GaussianBlur(a, (5, 5), 0.9)


def color(a, ch):
    im = np.zeros((*a.shape, 3), "u1")
    im[:, :, ch] = a
    return im


def planes(images):
    out = []
    for name, image in images.items():
        for p in s.segment(image, name):
            for ch in p.channels if p.fluorescence else "Y":
                f = s.Plane(name, p.box, ch, None, None)
                f.xy, d = s.describe(*s.raw_mask(f, image))
                f.root = s.roots(d)
                out.append(f)
    return out


def detect(images):
    return s.scan(planes(images), images)


def warp(a, angle, mirror, scale):
    if mirror:
        a = cv.flip(a, 1)
    n = a.shape[0]
    return cv.warpAffine(
        a, cv.getRotationMatrix2D(((n - 1) / 2,) * 2, angle, scale), (n, n)
    )


@pytest.mark.parametrize(
    "angle,mirror,scale",
    [
        (0, False, 1),
        (45, False, 1),
        (90, True, 1),
        (163, False, 1.28),
        (210, True, 0.8),
        (270, False, 1),
        (0, True, 0.5),
        (30, False, 2),
    ],
)
def test_dapi(angle, mirror, scale):
    a = nuclei(1)
    imgs = {
        "a": color(a, 0) + color(nuclei(8), 1),
        "b": color(warp(a, angle, mirror, scale), 0) + color(nuclei(9), 1),
    }
    hits = detect(imgs)
    assert any(
        h["module"] == "F1"
        and h["a"][2] == "B"
        and h["mirror"] == mirror
        and abs(h["scale"] - scale) < 0.04
        and abs((h["angle"] + angle + 180) % 360 - 180) < 2
        for h in hits
    ), hits


@pytest.mark.parametrize(
    "source,target,angle,mirror",
    [
        (1, 2, 0, False),
        (1, 2, 90, True),
        (0, 2, 180, False),
        (2, 0, 270, True),
        (0, 1, 33, False),
    ],
)
def test_swap(source, target, angle, mirror):
    a = nuclei(3)
    hits = detect(
        {"a": color(a, source), "b": color(warp(a, angle, mirror, 1), target)}
    )
    assert any(
        h["module"] == "F2"
        and h["a"][2] == "BGR"[source]
        and h["b"][2] == "BGR"[target]
        and h["mirror"] == mirror
        for h in hits
    )


@pytest.mark.parametrize(
    "angle,mirror",
    [
        (0, False),
        (90, True),
        (180, False),
        (270, False),
        (48, False),
        (0, True),
        (27, True),
    ],
)
def test_patch(angle, mirror):
    a = cv.GaussianBlur(
        np.random.default_rng(6).integers(18, 233, (205, 232), dtype="u1"), (3, 3), 0.78
    )
    a[102:190, 133:221] = warp(a[11:99, 14:102], angle, mirror, 1)
    hits = detect({"a": cv.cvtColor(a, cv.COLOR_GRAY2BGR)})
    assert any(
        h["module"] == "F3"
        and h["mirror"] == mirror
        and abs((h["angle"] + angle + 180) % 360 - 180) < 2
        for h in hits
    ), hits


@pytest.mark.parametrize("dx", [142, 154])
def test_border(dx):
    a = nuclei(9, (210, 390))
    hits = detect({"a": color(a[:, :210], 1), "b": color(a[:, dx : dx + 210], 1)})
    assert any(h["module"] == "F1" and abs(h["matrix"][0][2] + dx) < 1 for h in hits)


@pytest.mark.parametrize("seed", range(4))
def test_split_merge(seed):
    ims = [color(nuclei(seed + 10 * j), j) for j in range(3)]
    row = np.full((210, 870, 3), 255, "u1")
    for i, a in enumerate([*ims, sum(ims)]):
        row[:, 220 * i : 220 * i + 210] = a
    assert len(planes({"a": row})) >= 5
    assert not detect({"a": row})


@pytest.mark.parametrize("seed", range(4))
def test_colocalized(seed):
    a = nuclei(seed)
    assert not detect({"p": color(a, 1) + color(a, 2)})


@pytest.mark.parametrize(
    "caption",
    [
        "Inset shows the same cells",
        "higher magnification of A",
        "magnified region in B",
        "enlarged view of panel C",
    ],
)
def test_caption(caption):
    p, q = planes({"a": color(nuclei(9), 0), "b": color(nuclei(8), 0)})
    assert not s.valid_pair(p, q, np.eye(2, 3), caption)


@pytest.mark.parametrize("seed", range(3))
def test_grid(seed):
    grid = np.tile(nuclei(seed, (42, 42)), (5, 5))
    assert not detect({"a": color(grid, 1)})


@pytest.mark.parametrize("level", [0, 12, 38])
def test_dark(level):
    a = np.full((210, 210, 3), level, "u1")
    cv.line(a, (10, 70), (70, 70), (255,) * 3, 3)
    cv.line(a, (40, 140), (100, 140), (255,) * 3, 3)
    assert not detect({"a": a, "b": a})


@pytest.mark.parametrize("seed", range(3))
def test_distinct(seed):
    assert not detect({"a": color(nuclei(seed), 0), "b": color(nuclei(seed + 57), 0)})


def test_replay():
    a = nuclei(47)
    ims = {"a": color(a, 1), "b": color(warp(a, 99, True, 1), 2)}
    hits = detect(ims)
    assert hits and hits == detect(ims)


@pytest.mark.corpus("data/papers/{pmc}/figures/{pat}")
@pytest.mark.parametrize(
    "pmc,pat,channel,dx,dy",
    [
        ("PMC5112592", "*g00.jpg", "Y", 14, 50),
        ("PMC3920940", "*f3.jpg", "R", 111, 333),
        ("PMC7502795", "*fig3.jpg", "R", 167, 40),
    ],
)
def test_history(pmc, pat, channel, dx, dy):
    path = next((Path("data/papers") / pmc / "figures").glob(pat))
    hits = detect({str(path): s.fields.decode(str(path))})
    for h in hits:
        if h["a"][2] != channel or h["b"][2] != channel:
            continue
        delta = np.array(h["b"][1][:2]) - h["a"][1][:2] + np.array(h["matrix"])[:, 2]
        if (
            min(np.linalg.norm(delta - sign * np.array([dx, dy])) for sign in [-1, 1])
            < 1.5
        ):
            return
    pytest.fail(str(hits))


@pytest.mark.corpus("data/papers/PMC3920940/figures/*f3.jpg")
def test_real_distinct():
    path = next(Path("data/papers/PMC3920940/figures").glob("*f3.jpg"))
    im = s.fields.decode(str(path))
    assert not detect({"a": im[18:93, 80:177], "b": im[101:176, 303:399]})
