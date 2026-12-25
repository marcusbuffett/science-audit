"""Seeded controls and historical localization. No network or audit writes."""

import cv2 as cv
import numpy as np
import pytest

from tests.test_blot_band_clone_v2 import film
from tests.test_facs_corpus_forensics import plot
from tests.test_papermill_cross_corpus_v3 import synthetic
from tools.scanners import cross_corpus_visual_blot_facs_index_v4 as v4


def test_rotated_crops_and_identical_schematics(tmp_path):
    files, expected = synthetic(tmp_path)
    v4.fields.v2.prepare(files, tmp_path / "features", 2)
    hits = v4.field_scan([vars(r) for r in files], tmp_path)
    assert {
        tuple(sorted(int(p["paper"][3:]) for p in h["papers"])) for h in hits
    } == expected
    assert len(expected) == 15
    assert all(h["ncc"] >= 0.72 and h["delta"] >= 0.45 for h in hits)


@pytest.mark.parametrize("mode", range(4))
def test_aspect_and_reflection(tmp_path, mode):
    rows = []
    for i in range(24):
        rows.extend(v4.blot.film.extract(film(40 + i), str(i), str(i)))
    variant = cv.resize(v4.blot.film.orient(film(40), mode), None, fx=1.25, fy=1)
    rows.extend(v4.blot.film.extract(variant, "other", "changed"))
    hits = v4.scan_strips(rows, tmp_path)
    assert [(h["i"], h["j"], h["transform"]) for h in hits] == [
        (0, 24, v4.blot.film.MODES[mode])
    ]
    assert abs(hits[0]["stretch"] - 1.25) < 0.01
    assert hits == v4.scan_strips(rows, tmp_path)


def test_flat_saturated_and_duplicated_bands():
    for a in [
        np.full_like(film(), 255),
        np.where(film() < 160, 0, 255).astype("uint8"),
        np.tile(film()[:, :32], (1, 5)),
    ]:
        assert v4.blot.score(a, a) is None


def test_event_clouds(tmp_path):
    panels = []
    clouds = []

    def add(image, paper):
        [(box, _)] = list(v4.flow.extract(image, True))
        x, y, w, h = box
        clouds.append(v4.events(image[y : y + h, x : x + w]))
        panels.append({"paper": paper})

    for i in range(16):
        add(plot(i), str(i))
    for i in range(4):
        add(plot(i, edit=True, shift=(5, -4) if i % 2 else (0, 0)), str(i + 16))
    hits = v4.event_scan(panels, clouds, tmp_path)
    assert {(h["i"], h["j"]) for h in hits} == {(i, 16 + i) for i in range(4)}
    assert not list(
        v4.event_pairs([{"paper": "same"}] * 2, np.ones((2, 4)), np.ones((2, 4)))
    )


def test_attribution():
    def article(doi, kind, caption, ref):
        root = v4.fields.parse(
            f"""<article article-type="{kind}" xmlns:xlink="http://www.w3.org/1999/xlink">
        <front><article-meta><article-id pub-id-type="doi">{doi}</article-id>
        <contrib-group><contrib contrib-type="author"><name><surname>Tester</surname></name></contrib></contrib-group></article-meta></front>
        <fig><caption>{caption}</caption><graphic xlink:href="fig.jpg"/></fig>
        <ref-list><ref><pub-id>{ref}</pub-id></ref></ref-list></article>""".encode()
        )
        return v4.context(root, "fig")

    a = article("10.1/a", "research-article", "Cells", "10.1/c")
    b = article("10.1/b", "review-article", "Reproduced with permission", "10.1/a")
    result = v4.adjudicate(a, b)
    assert len(result["hold"]) == 3 and result["shared_authors"] == ["tester"]
    assert v4.adjudicate(
        a, article("10.1/c2", "research-article", "Protein atlas", "10.2/z")
    )["hold"]
    assert not v4.adjudicate(
        a, article("10.1/b", "research-article", "Cells", "10.1/c")
    )["hold"]


def test_historical():
    path = v4.OUT / "history" / "registrations.json"
    if not path.exists():
        pytest.skip("archived scan absent")
    result = v4.historical_recall(v4.read(path))
    assert len(result) == 7 and all(r["matches"] for r in result)


def test_scaled_reflected_recolored_field(tmp_path):
    from tests.test_papermill_image_index import field

    source = field(2026)
    crop = cv.resize(source[26:212, 44:242][:, ::-1], None, fx=1.21, fy=1.21)
    target = cv.merge([crop // 2, crop, cv.convertScaleAbs(crop, alpha=0.8, beta=20)])
    files = []
    for name, image in [("A", source), ("B", target)]:
        path = tmp_path / (name + ".png")
        assert cv.imwrite(str(path), image)
        files.append(v4.Raster(name, str(path), v4.flow.sha(path.read_bytes())))
    v4.fields.v2.prepare(files, tmp_path / "features", 2)
    hits = v4.field_scan([vars(r) for r in files], tmp_path)
    assert {v4.pair(h) for h in hits} == {("A", "B")}
    assert hits[0]["horizontal_flip"]


def test_partition_equivalence():
    root = v4.OUT / "history"
    if not (root / "files.json").exists():
        pytest.skip("requires small historical index")
    files = [v4.Raster(**r) for r in v4.read(root / "files.json")]
    jobs, stats = v4.field_query(root, files)
    plain, baseline = v4.fields.query(root, workers=1)
    assert stats["matches"] == baseline["matches"] > 0
    for a, b in zip(jobs, plain, strict=True):
        assert a[:3] == b[:3]
        assert np.array_equal(a[3], b[3]) and np.array_equal(a[4], b[4])


def test_resume_after_interrupted_panel_write(tmp_path, monkeypatch):
    monkeypatch.setattr(v4, "OUT", tmp_path)
    path = tmp_path / "panel-index.jsonl"
    path.write_bytes(b'["previous", []]\n["incom')
    image = tmp_path / "blank.png"
    assert cv.imwrite(str(image), np.full((180, 180, 3), 255, np.uint8))
    row = {"paper": "PMC1", "path": str(image), "sha": v4.flow.sha(image.read_bytes())}
    v4.panel_index([{"sha": "previous"}, row])
    assert not v4.read(tmp_path / "panels.json")
    assert path.read_text().splitlines() == [
        '["previous", []]',
        f'["{row["sha"]}", []]',
    ]
    first = path.read_bytes()
    v4.panel_index([row])
    assert path.read_bytes() == first
