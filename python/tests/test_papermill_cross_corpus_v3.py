"""End-to-end controls including hash, vote, registration and shifted null."""

import hashlib
import tempfile
import time
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from tests.test_papermill_image_index import diagrams, field
from tools.scanners import papermill_cross_corpus_v3_scanner as v3


def sample(kind, seed):
    g = field(seed)
    if kind == "microscopy":
        return g
    rng = np.random.default_rng(seed)
    if kind == "Transwell":
        g = np.uint8(180 + g * 0.23)
        for x, y in rng.integers([0, 0], g.shape[::-1], (320, 2)):
            cv.circle(
                g, (x, y), int(rng.integers(2, 6)), int(rng.integers(25, 145)), -1
            )
        return cv.GaussianBlur(g, (3, 3), 0.75)
    return cv.merge([g // 2 + 60, g, np.uint8(65 + g * 0.7)])


def synthetic(folder):
    files = []
    expected = set()

    def add(g):
        path = folder / f"{len(files)}.png"
        assert cv.imwrite(str(path), g)
        files.append(
            v3.v1.Raster(
                "PMC" + str(len(files)),
                str(path),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )

    for kind in ("microscopy", "Transwell", "IHC"):
        for transform in (
            lambda g: g,
            np.fliplr,
            np.rot90,
            lambda g: cv.convertScaleAbs(g, alpha=0.76, beta=33),
            lambda g: cv.imdecode(
                cv.imencode(".jpg", g, [cv.IMWRITE_JPEG_QUALITY, 72])[1],
                cv.IMREAD_UNCHANGED,
            ),
        ):
            i = len(files)
            src = sample(kind, i)
            dst = sample(kind, i + 200)
            patch = transform(src[35:192, 63:220])
            dst[55:212, 22:179] = patch
            add(src)
            add(dst)
            expected.add((i, i + 1))
        for _ in range(8):
            add(sample(kind, len(files) + 400))
    for g in diagrams():
        add(g)
        add(g)
    return files, expected


def measure(folder, files):
    start = time.monotonic()
    v3.v2.prepare(files, folder / "features", 2)
    v3.build(files, folder, 2)
    hits = v3.scan(folder, folder, 2)
    return hits, {
        "seconds": time.monotonic() - start,
        "figures": len(files),
        "papers": len({r.paper for r in files}),
        "registrations": len(hits),
    }


class CrossCorpus(unittest.TestCase):
    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files, expected = synthetic(folder)
            hits, stats = measure(folder, files)
            pairs = set()
            for h in hits:
                pair = tuple(sorted(int(p["paper"][3:]) for p in h["papers"]))
                pairs.add(pair)
                self.assertGreaterEqual(h["inliers"], 8)
                self.assertGreaterEqual(h["pixels"], 1000)
                self.assertAlmostEqual(
                    h["max_abs_control"], max(map(abs, h["controls"].values()))
                )
                self.assertGreaterEqual(h["delta"], 0.45)
                self.assertGreaterEqual(h["ncc"], 0.72)
            self.assertEqual(expected, pairs)
            self.assertEqual(
                [
                    sorted(p["paper"] for p in h["papers"])
                    for h in v3.scan(folder, folder / "replay", 2)
                ],
                [sorted(p["paper"] for p in h["papers"]) for h in hits],
            )
            print("synthetic", stats, len(pairs))

    def test_historical(self):
        if not Path("data/sweeps/papermill_network_w12/historical.json").exists():
            self.skipTest("archived reference absent")
        files = list(
            dict.fromkeys(
                v3.v1.Raster(**p)
                for group in v3.historical().values()
                for h in group
                for p in h["papers"]
            )
        )
        self.assertEqual(
            set(v3.historical()), {"260", "261", "270", "306", "348", "349", "425"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            hits, stats = measure(Path(tmp), files)
            gate = v3.recover(hits)
            print("historical", stats, gate)
            self.assertTrue(all(all(group) for group in gate.values()), gate)
            self.assertEqual(len(gate["425"]), 5)

    def test_author_rule(self):
        a = {"authors": ["Jun Zhang"], "surnames": ["zhang"], "complete": True}
        b = {"authors": ["Qian Zhang"], "surnames": ["zhang"], "complete": True}
        self.assertEqual(v3.classify(a, b)["author_status"], "partial_or_shared_author")
        b.update(authors=["Di Ma"], surnames=["ma"])
        self.assertEqual(v3.classify(a, b)["author_status"], "zero_author_overlap")
        b.update(complete=False, article_type="correction")
        self.assertEqual(v3.classify(a, b)["author_status"], "unknown")
        self.assertTrue(v3.classify(a, b)["notice_or_same_doi"])

    def test_filter(self):
        for s in [
            "overlay",
            "annotated",
            "diff",
            "crops",
            "checker",
            "thumb",
            "render",
            "match-",
            "pair_",
            "self_",
            "normalized",
        ]:
            self.assertIsNone(
                v3.original(Path(f"data/papers/PMC6/figures/{s}1.png"), {})
            )
        self.assertEqual(
            v3.original(Path("data/sweeps/w1/papers/PMC6/f1.jpg"), {}), "PMC6"
        )

    def test_nested_review_ownership(self):
        nested = Path(
            "data/papers/PMC6435535/PMC6865000/figures/12935_2019_1030_Fig3_HTML.jpg"
        )
        self.assertEqual(v3.original(nested, {}), "PMC6865000")

    def test_neighbor_probe(self):
        d = np.random.default_rng(71).integers(0, 41, (1, 128), dtype=np.uint8)
        descriptors = np.vstack((d, v3.v1.reflected(d)))
        # Key 6, parity 0 and key 7, parity 1 collide only on the adjacent probe.
        keys = np.array([12 << 32, (15 << 32) + 1], np.uint64)
        sig = np.array([37, 37 << 32], np.uint64)
        votes = np.concatenate(list(v3.probe(keys, sig, descriptors, np.arange(2))))
        self.assertEqual(votes.tolist(), [3])
