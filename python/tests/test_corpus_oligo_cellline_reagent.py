"""Wave 21 hand-written classification controls. No calibration on corpus hits."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.scanners import corpus_oligo_cellline_reagent_scanner as s

POSITIVE = {
    "MDA-MB-435 breast cancer cells": "CVCL_0417",
    "SW626 ovarian cancer cells": "CVCL_1725",
    "Human liver cell line L‑02": "CVCL_6926",
    "HL-7702 hepatocytes": "CVCL_6926",
    "HCC cell line SMMC7721": "CVCL_0534",
    "NPC cell line CNE-2": "CVCL_6889",
    "nasopharyngeal carcinoma cells CNE1": "CVCL_6888",
    "gastric carcinoma cells SGC7901": "CVCL_0520",
    "EC9706 esophageal cells": "CVCL_E307",
    "breast cancer cell line NCI/ADR-RES": "CVCL_1452",
    "oral carcinoma KB cells": "CVCL_0372",
    "WISH amnion cells": "CVCL_1909",
}
NEGATIVE = [
    "MDA-MB-435 melanoma cells.",
    "MDA-MB-435 melanoma cells and breast tissue.",
    "SW626 cells from colonic carcinoma.",
    "SW626 ovarian cells. We tested for cross-contamination.",
    "SW626 ovarian cancer cells. STR profiling was performed.",
    "CNE-2 nasopharyngeal cells. The line is misidentified.",
    "L-02 liver cells. We also used Huh7 cells.",
    "SMMC-7721 HCC cells. HepG2 cells were tested in parallel.",
    "MDA-MB-435 breast cancer cells. We authenticated all lines.",
    "MDA-MB-435 breast cancer cells. We also used MCF-7.",
    "CNE-2 nasopharyngeal cells with C666-1.",
    "We excluded SGC-7901 gastric cells.",
    "U-373MG Uppsala glioma cells.",
    "T-24 bladder cancer cells.",
    "A 3 kb oral cell transcript.",
    "Normal liver cells from XL-02.",
    "ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß ﬁß oral KB cells. STR testing.",
]


def info(sentence):
    return s.cell_screen(
        s.parse(
            f"<body><p>{sentence}</p><p>We measured cell viability.</p></body>".encode()
        )
    )[0]


class PublishedLabels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        excerpt = Path(__file__).parent / "fixtures/cellosaurus_excerpt.txt"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cellosaurus.txt").write_text(excerpt.read_text())
            with patch.object(s, "OUT", Path(tmp)):
                s.init()

    def test_accessions(self):
        for sentence, ac in POSITIVE.items():
            with self.subTest(sentence=sentence):
                result = info(sentence)
                self.assertTrue(s.sole_candidate(result), result)
                self.assertEqual(result["witnesses"][0]["ac"], ac)

    def test_exclusions(self):
        for sentence in NEGATIVE:
            with self.subTest(sentence=sentence):
                self.assertFalse(s.sole_candidate(info(sentence)))

    def test_registry_scope(self):
        # Only records flagged as problematic are loaded.
        self.assertIn("SGC-7901", s.records)
        self.assertNotIn("T24", s.records)

    def test_duplicate_print_only(self):
        a = "ACGT" * 5
        b = "TGCA" * 5

        def table(second, label="Y"):
            return s.parse(
                f"<body><table-wrap><caption>Primers</caption><table><tr><td>X</td><td>{a}</td><td>{b}</td></tr><tr><td>{label}</td><td>{second}</td></tr></table></table-wrap></body>".encode()
            )

        hits = s.duplicate_text(table("5′- " + a + "-3′"))
        self.assertEqual(hits[0]["print_sha256"], s.digest(a.encode()))
        self.assertNotIn(a, str(hits))
        self.assertFalse(s.duplicate_text(table(a, "X")))
        self.assertFalse(s.duplicate_text(table(a[:-1] + "A")))
        self.assertFalse(s.duplicate_text(table(a[:17])))
        self.assertTrue(s.duplicate_text(table(b, "X")))

    def test_no_functional_endpoint(self):
        self.assertFalse(
            s.sole_candidate(
                s.cell_screen(s.parse(b"<body><p>SW626 ovarian cells.</p></body>"))[0]
            )
        )


if __name__ == "__main__":
    unittest.main()
