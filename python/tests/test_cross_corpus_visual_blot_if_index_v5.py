"""End-to-end positive and adversarial cross-paper fixtures."""

import cv2 as cv
import numpy as np
import pytest

from tests.test_blot_band_clone_v2 import film
from tests.test_papermill_cross_corpus_v3 import sample
from tools.scanners import cross_corpus_visual_blot_if_index_v5 as v5


def write(rows, folder, im, pid=None):
    path = folder / f"f{len(rows)}.png"
    assert cv.imwrite(str(path), im)
    rows.append(
        {
            "paper": pid or f"PMC{len(rows):02d}",
            "path": str(path),
            "sha": v5.flow.sha(path.read_bytes()),
        }
    )


def check_pairs(hits, n):
    assert {v5.v4.pair(h) for h in hits} == {
        (f"PMC{2 * i:02d}", f"PMC{2 * i + 1:02d}") for i in range(n)
    }


def well(seed):
    g = sample("Transwell", seed)
    mask = cv.circle(np.zeros_like(g), (145, 118), 111, 255, -1)
    return np.where(mask, g, 255).astype(np.uint8)


def test_eight_fields_six_negatives(tmp_path):
    rows = []
    for i in range(8):
        a = (
            sample(("microscopy", "Transwell", "IHC")[i % 3], 200 + i)
            if i < 6
            else well(i)
        )
        b = a[25:210, 55:241] if i < 6 else a
        if i in (0, 1, 2):
            b = np.rot90(b, i + 1)
        if i in (3, 4, 6):
            b = cv.flip(b, int(i != 4))
        if i in (4, 5, 7):
            b = cv.resize(b, None, fx=1.19, fy=1.19)
        write(rows, tmp_path, a)
        write(rows, tmp_path, b)
    for i in range(12):
        a = sample("microscopy", 300 + i)
        if i >= 6:
            cv.rectangle(a, (3, 3), (285, 230), 255, 3)
            cv.line(a, (210, 209), (277, 209), 255, 5)
        write(rows, tmp_path, a)
    write(rows, tmp_path, a, "PMC27")
    v5.prepare(rows, tmp_path)
    hits = v5.v4.field_scan(rows, tmp_path)
    check_pairs(hits, 8)


def dye(seed):
    rng = np.random.default_rng(seed)
    a = np.uint8(rng.uniform(6, 22, (144, 168)))
    for x, y in rng.integers((4, 4), (164, 140), size=(125, 2)):
        cv.ellipse(
            a,
            (x, y),
            (3, 5),
            int(rng.integers(180)),
            0,
            360,
            int(rng.integers(90, 216)),
            -1,
        )
    return cv.GaussianBlur(a, (3, 3), 0.7)


def test_six_split_merges_six_negatives(tmp_path):
    rows = []
    for i in range(12):
        a = [dye(6 * i + c) for c in range(3)]
        b = [dye(6 * i + 3 + c) for c in range(3)]
        if i < 6:
            k = i % 3
            b[k] = np.rot90(a[k], 2) if i >= 3 else a[k]
        assert abs(np.corrcoef(np.stack(a).ravel(), np.stack(b).ravel())[0, 1]) < 0.45
        write(rows, tmp_path, cv.merge(a))
        write(rows, tmp_path, cv.merge(b))
    write(rows, tmp_path, cv.merge(b), "PMC23")
    v5.index_planes(rows, tmp_path)
    assert v5.read(tmp_path / "stats.json")["planes"] == 75
    hits = v5.scan_planes(rows, [tmp_path], tmp_path / "first")
    check_pairs(hits, 6)
    assert all(
        v5.supported_by_interior(v5.interior_evidence(dict(h, kind="V2"))) for h in hits
    )
    assert {h["papers"][0]["channel"] for h in hits} == set("BGR")
    assert hits == v5.scan_planes(rows, [tmp_path], tmp_path / "again")


def test_four_films_six_negatives(tmp_path):
    items = []

    def add(a, pid):
        items.extend(v5.blot.film.extract(a, f"PMC{pid:02d}", str(pid)))

    for i in range(4):
        a = film(215 + i)
        b = cv.convertScaleAbs(cv.flip(a, 1 if i % 2 else -1), alpha=0.87, beta=17)
        add(a, i * 2)
        add(b, i * 2 + 1)
    for j in range(6):
        if j < 3:
            a, b = film(300 + j), film(340 + j)
            b[9:23] = a[9:23]
            assert v5.flank_scores(a, b) is None
        else:
            a = np.full_like(film(), 205)
            b = a.copy()
            cv.ellipse(a, (60, 15), (24, 5), 0, 0, 360, 65, -1)
            cv.ellipse(b, (63, 17), (23, 4), 0, 0, 360, 60, -1)
            assert v5.blot.score(a, b) is None
        add(a, 8 + 2 * j)
        add(b, 9 + 2 * j)
    hits = v5.scan_strips(items, tmp_path)
    check_pairs(hits, 4)
    assert {h["transform"] for h in hits} == {"horizontal", "180"}
    assert hits == v5.scan_strips(items, tmp_path / "again")


def test_historical_localization_and_exclusion(tmp_path):
    if not (v5.v4.OUT / "registrations.json").exists():
        pytest.skip("local benchmark absent")
    references = v5.history_refs()
    rows = {p["sha"]: p for ref in references for p in ref["papers"]}
    v5.prepare(list(rows.values()), tmp_path)
    hits = v5.v4.field_scan(list(rows.values()), tmp_path)
    assert all(v5.recall(hits))
    assert len(references) == 3
    assert all(v5.v4.pair(h) in v5.exclusions() for h in references)


@pytest.mark.parametrize("mode", range(4))
def test_flank_invariance_and_one_sided_rejection(mode):
    raw = film(348)
    target = v5.blot.film.orient(raw, mode)
    _, _, a = v5.strip_vectors(0, v5.blot.film.extract(raw)[0])[0]
    _, _, b = v5.strip_vectors(0, v5.blot.film.extract(target)[0])[0]
    assert np.linalg.norm(a - b) < 1e-4
    altered = raw.copy()
    altered[-10:] = film(841)[-10:]
    assert v5.flank_scores(raw, altered) is None
    assert v5.flank_scores(raw, raw) is not None
    blank = raw.copy()
    blank[:11] = blank[-11:] = 205
    assert v5.flank_scores(blank, blank) is None


def test_same_paper_suppressed():
    desc = np.ones((4, 196), np.float32)
    assert not list(v5.neighbors(desc, np.zeros(4), 0.12))
    assert len(list(v5.neighbors(desc, np.array([0, 0, 1, 1]), 0.12))) == 4


def test_whole_box_and_within_article_registration():
    a = sample("Transwell", 101)
    off = cv.warpAffine(a, np.float32([[1, 0, 3], [0, 1, -4]]), a.shape[::-1])
    box = [44, 51, 112, 105]
    registered, delta = v5.within_article(a, off, box)
    assert delta[:2] == pytest.approx([3, -4], abs=0.05)
    h = {"kind": "V1", "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "target_box": box}
    stats = v5.score_alignment(*v5.align(h, a, registered))
    assert stats["hp"] > 0.995 and stats["margin"] > 0.8
    assert v5.score_alignment(*v5.align(h, a, off))["hp"] < 0.3


def test_attribution_and_affiliation():
    def article(identifier, ref):
        return v5.context(
            v5.fields.parse(
                f"""<article article-type="research-article">
        <front><article-meta><article-id pub-id-type="doi">{identifier}</article-id>
        <contrib-group><contrib contrib-type="author"><name><surname>Tester</surname></name></contrib></contrib-group>
        <aff>Example Institute</aff></article-meta></front>
        <ref-list><ref><pub-id>{ref}</pub-id></ref></ref-list></article>""".encode()
            ),
            "absent",
        )

    a, b = article("10.2/test", "10.3/other"), article("10.3/other", "10.4/else")
    notes = v5.v4.adjudicate(a, b)
    assert "cross-citation" in notes["hold"]
    assert notes["shared_authors"] == ["tester"]
    assert a["affiliations"] == b["affiliations"] == ["Example Institute"]


def test_unrelated_fields_with_the_same_white_grid(tmp_path):
    rows = []
    for seed in [129, 392]:
        image = cv.merge([dye(seed + k) for k in range(3)])
        image[:, 82:86] = 255
        image[70:74] = 255
        write(rows, tmp_path, image)
        rows[-1].update(box=[0, 0, 168, 144], channel="B")
    h = {
        "papers": rows,
        "kind": "V2",
        "rotation": 0,
        "flip": False,
        "overlap": [0, 0, 0, 0, 168, 144],
    }
    assert not v5.supported_by_interior(v5.interior_evidence(h))
    h["papers"][1] = h["papers"][0].copy()
    assert v5.supported_by_interior(v5.interior_evidence(h))
