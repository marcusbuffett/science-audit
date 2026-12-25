"""Cross-paper controls. Synthetic and held-out real image crops are distinct tests."""

import json
import sqlite3
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tests.test_facs_scatter_constellation_forensics import distractor, draw
from tests.test_multiscale_rotation_sift_microscopy_zoom import tissue
from tests.test_within_paper_blot_rotation_flip_speckle_v4 import synthetic
from tools.scanners import cross_corpus_multiscale_visual_facs_blot_index_v6 as v


@pytest.mark.parametrize(
    "scale,angle,mirror",
    [
        (0.6, 0, False),
        (1.7, 0, False),
        (1, 37, False),
        (1, 143, False),
        (1, 215, False),
        (1, 0, True),
        (1, 180, True),
        (1, 37, True),
        (0.85, 143, True),
        (1.35, 215, True),
    ],
)
def test_field(scale, angle, mirror):
    b = tissue(140 + angle)
    a = cv.warpAffine(
        cv.flip(b, 1) if mirror else b,
        cv.getRotationMatrix2D((159.5, 159.5), angle, scale),
        (320, 320),
        borderMode=cv.BORDER_REFLECT101,
    )
    h = v.field_match(a, b)
    assert h and h["flip"] == mirror and abs(h["scale"] - scale) < 0.02
    assert abs((h["angle"] - angle + 180) % 360 - 180) < 0.6
    assert h["hp"] > 0.82 and h["hull"] > 450


@pytest.mark.parametrize("seed", [24, 25])
def test_channel(seed):
    g = 255 - tissue(seed)[:, :, 1]
    z = np.zeros_like(g)
    assert v.field_match(cv.merge((z, g, z)), cv.merge((g, z, z)))


@pytest.mark.parametrize("seed", range(4))
def test_flow(seed):
    a, b = draw(seed), draw(seed, color=(170, 0, 0), gate=185, label="8.7%")
    p, q = [max(v.facs.segment(im), key=lambda p: len(p["points"])) for im in (a, b)]
    keys = [v.facs.hashes(np.array(t["points"])) for t in (p, q)]
    assert v.constellation(keys, np.array([0, 1])) == [(0, 1)]
    assert not v.constellation(keys, np.array([0, 0]))
    assert v.flow_match(v.ms.crop(a, p["box"]), v.ms.crop(b, q["box"]))["matched"] >= 18


@pytest.mark.parametrize("mode", range(4))
def test_strip(mode):
    a = synthetic(130 + mode)
    b = v.blot.film.orient(a, mode).copy()
    d = np.stack([v.strip_vector(t) for t in (a, b)])
    assert list(v.prev.neighbors(d, np.array([0, 1]), 0.112)) == [(0, 1)]
    assert not list(v.prev.neighbors(d, np.array([1, 1]), 0.112))
    assert v.strip_match(a, b)["mode"] == v.blot.MODES[mode]


@pytest.mark.parametrize("i", range(24))
def test_negative(i):
    if i < 6:
        assert not v.field_match(tissue(i), tissue(i + 8))
    elif i < 12:
        assert not v.strip_match(synthetic(i), synthetic(100 + i))
    elif i < 18:
        assert not v.flow_match(draw(i), draw(i + 3))
    else:
        kind = ["bars", "boxes", "grid", "blot", "axes", "grid"][i - 18]
        a, b = distractor(i, kind), distractor(i + 7, kind)
        assert not v.field_match(a, b)
        assert not v.flow_match(a, b)


@pytest.mark.parametrize("kind", ["grid", "boxes", "bars"])
def test_same_graphic(kind):
    im = distractor(25, kind)
    assert not list(v.ms.segment(im))


def test_mirror_projection():
    d = v.ms.describe(tissue()).desc
    m, w = v.planes(d)
    assert np.array_equal(v.signatures(d, m, w), v.signatures(v.ms.reflect(d), m, w))


def historical(hit):
    if not Path("audit.db").exists():
        pytest.skip("local historical fixture")
    with sqlite3.connect("file:audit.db?mode=ro", uri=True) as db:
        return json.loads(
            db.execute(
                "select evidence_json from scanner_hits where id=?", (hit,)
            ).fetchone()[0]
        )


@pytest.mark.parametrize("hit,mirror", [(1453, False), (1455, True)])
def test_historical_field_verifier(hit, mirror):
    refs = historical(hit)["regions"][0]["registration"]["papers"]
    assert refs[0]["paper"] != refs[1]["paper"]
    crops = []
    for r in refs:
        im = v.ms.fields.decode(r["path"])
        size = v.prev.fields.v1.read(r["path"]).shape[::-1]
        crops.append(
            v.ms.crop(cv.resize(im, size, interpolation=cv.INTER_AREA), r["box"])
        )
    h = v.field_match(*crops)
    assert h and h["flip"] == mirror and h["hp"] > 0.85


def test_colony_figures():
    from tools.scanners import colony_plate_xenograft_tumor_forensics_scanner as wells

    pair = historical(1526)["comparisons"][0]["jpeg"]
    regions = []
    for side in ("a", "b"):
        r = pair[side]
        regions.extend(
            wells.locate(v.ms.fields.decode(r["path"]), r["paper"], r["path"])
        )
    result = wells.scan(regions)
    assert any(
        {x["a"]["paper"], x["b"]["paper"]} == {"PMC7381747", "PMC7481213"}
        for x in result["hits"]
    )


@pytest.mark.parametrize("i", range(4))
def test_distinct_real_fields(i):
    refs = [historical(n)["regions"][0]["registration"]["papers"] for n in [1453, 1455]]
    crops = []
    for p in (refs[0][i // 2], refs[1][i % 2]):
        im = v.ms.fields.decode(p["path"])
        crops.append(
            v.ms.crop(
                cv.resize(
                    im,
                    v.prev.fields.v1.read(p["path"]).shape[::-1],
                    interpolation=cv.INTER_AREA,
                ),
                p["box"],
            )
        )
    assert not v.field_match(*crops)


def test_full_hash_uses_both_orientations():
    d = v.ms.describe(tissue(85)).desc
    m, w = v.planes(d)

    def encode(x):
        return np.packbits((v.rootsift(x) - m) @ w[:, :128] > 0, axis=1)

    assert np.array_equal(encode(d), encode(v.ms.reflect(d)))


@pytest.mark.parametrize(
    "i,j", [(657, 6271), (1698, 22847), (1772, 3303), (1920, 3037)]
)
def test_unrelated_real_strips(i, j):
    if not (v.D / "strips.json").exists():
        pytest.skip("requires frozen strip manifest")
    rows = v.read(v.D / "strips.json")
    assert rows[i]["paper"] != rows[j]["paper"]
    assert not v.strip_match(v.pixels(rows[i]), v.pixels(rows[j]))


def test_unrelated_real_flow():
    crops = []
    for i in [1373, 1374]:
        ref = historical(i)
        path = Path(ref["xml"]).parent / Path(ref["source_hashes"]["url"]).name
        if not path.exists():
            path = next(
                Path(p["path"])
                for p in v.read(v.facs.OUT / "figures.json")
                if p["sha"] == ref["source_hashes"]["sha"]
            )
        image = v.facs.load(str(path))
        r = max(v.facs.segment(image), key=lambda x: len(x["points"]))
        crops.append(v.ms.crop(image, r["box"]))
    assert not v.flow_match(*crops)
