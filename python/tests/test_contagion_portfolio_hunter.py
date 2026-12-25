"""Fixed paired positives and independent lookalikes. No network or DB writes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

from tests.test_blot_band_clone_v2 import film
from tests.test_intrapaper_multimodal_forensics_v2 import bright
from tools.scanners import blot_cross_corpus_v3_scanner as blot
from tools.scanners import contagion_portfolio_hunter as hunter
from tools.scanners.intrapaper_multimodal_forensics_v2_scanner import Figure

OID = "0000-0002-1825-0097"


def article(given="Alex", org="Alpha University", city="Taipei", oid="", co=()):
    def contributor(first, last, identifier=""):
        return f'<contrib contrib-type="author"><contrib-id contrib-id-type="orcid">{identifier}</contrib-id><name><surname>{last}</surname><given-names>{first}</given-names></name><xref ref-type="aff" rid="B"/></contrib>'

    others = "".join(contributor(n, "Tran") for n in co)
    xml = f'<article><front><article-meta><contrib-group>{others}{contributor(given, "Lee", oid)}</contrib-group><aff id="A">Alpha University, Taipei</aff><aff id="B">Department of Medicine, {org}, {city}</aff></article-meta></front></article>'
    return hunter.extract(xml.encode())


class Portfolio(unittest.TestCase):
    def test_identity(self):
        seed = article(oid=OID, co=("Ben", "Cara"))
        for args, basis in [
            ({"given": "A", "org": "Beta University"}, None),
            ({"given": "Alice", "co": ("Ben", "Cara")}, None),
            ({"org": "Beta University"}, None),
            ({"city": "Oxford"}, None),
            ({"org": "Beta University", "co": ("Ben", "Ben")}, None),
            ({"oid": "0000-0003-3308-4127"}, None),
            (
                {
                    "given": "A",
                    "org": "Beta University",
                    "oid": "https://orcid.org/" + OID,
                },
                "orcid",
            ),
            ({"org": "THE ALPHA UNIVERSITY"}, "institution"),
            ({"org": "Beta University", "co": ("Ben", "Cara")}, "coauthors"),
        ]:
            with self.subTest(args=args):
                links, _ = hunter.identify(seed, article(**args))
                self.assertEqual([l["basis"] for l in links], [basis] if basis else [])

    def test_panel(self):
        cv.setNumThreads(1)
        for k in range(4):
            a = bright(k + 3)
            for b, expected in [
                (np.rot90(a[:, ::-1], k)[20:220, 25:210], True),
                (bright(500 + k), False),
            ]:
                hs = hunter.visual_pairs({"P": [Figure("a", a)], "Q": [Figure("b", b)]})
                self.assertEqual(bool(hs), expected)
                if hs:
                    self.assertLess(hs[0]["max_abs_control"], 0.24)

    def test_blot(self):
        for k in range(3, 7):
            a = film(k)
            for b, expected in [(a[:, ::-1][:, 6:-6], True), (film(k + 90), False)]:
                strips = blot.film.extract(a, "P", "a") + blot.film.extract(b, "Q", "b")
                self.assertEqual(len(strips), 2)
                hits = hunter.blot_pairs(strips, "P")
                self.assertEqual(bool(hits), expected)
                if hits:
                    self.assertEqual(hits[0]["transform"], "horizontal")

    def test_manifest(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(hunter, "ROOT", Path(temp)),
        ):
            for seed in ["P", "Q"]:
                base = Path(temp) / "portfolios" / seed
                hunter.save(base / "selection.json", {"accepted": {}})
                (base / seed).mkdir()
                (base / seed / "x.jpg").write_bytes(b"ab")
            a = hunter.encode(hunter.manifest(["P", "Q"]))
            self.assertEqual(a, hunter.encode(hunter.manifest(["Q", "P"])))
            (base / seed / "x.jpg").write_bytes(b"cd")
            self.assertNotEqual(a, hunter.encode(hunter.manifest(["P", "Q"])))
