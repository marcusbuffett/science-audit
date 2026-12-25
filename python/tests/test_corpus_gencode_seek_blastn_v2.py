"""Invented strings in toy spliced records. No assays or biological sequences."""

import unittest
from pathlib import Path
from unittest.mock import patch

from tools.scanners import corpus_gencode_seek_blastn_v2_scanner as v
from tools.scanners import oligo_blast_scanner

HGNC = Path(__file__).parent / "fixtures/hgnc_subset.tsv"  # real rows, only the genes used here

A = "ATAGGATAGCGTTCGATACT"
B = "CGATCGGCTTAGCAACTGAC"
C = "TATCTGCATCATCAGACGTA"
D = "GATCTCGTACTATGACTTGC"
E = "ACATCACGGTTTAGTCTGAC"
Z = "CGATGTAAGCACTACGGACT"


def rev(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


RB = rev(B)


def table(label="TP53", f=A, r=RB, context="Human RT-qPCR primers", direction="5′→3′"):
    return f"""<table-wrap><caption>{context}</caption><table>
    <thead><tr><th>Gene</th><th>Forward {direction}</th><th>Reverse {direction}</th></tr></thead>
    <tbody><tr><td>{label}</td><td>{f}</td><td>{r}</td></tr></tbody></table></table-wrap>"""


def run(xml, sy, extra=(), papers=("P1",)):
    root = v.parse(("<article><body>" + xml + "</body></article>").encode())
    entries = [c for pid in papers for c in v.extract(pid, root, sy)]
    lines = [
        f"{g}\tT{i}\t{s}"
        for i, (g, s) in enumerate(
            [
                ("TP53", A + "AAAA" + B),
                ("GAPDH", C),
                ("EGFR", D),
                ("ACTB", E),
                ("KRAS", "C" * 40),
                *extra,
            ]
        )
    ]
    sites, ref = v.match(entries, lines)
    return entries, v.classify(entries, sites, ref, sy)


def scenarios():
    return [
        ("wrong", table(f=C, r=""), ["assignment"]),
        (
            "interference",
            f"<p>Human KRAS siRNA: 5′-{D.replace('T', 'U')}-3′.</p>",
            ["assignment"],
        ),
        ("scramble", f"<p>Human scramble siRNA: 5′-{E}-3′.</p>", ["control"]),
        ("same", table(f=A, r=B), ["same_strand"]),
        ("cross", table(f=C, r=rev(B)), ["assignment", "cross_gene"]),
        ("outward", table(f=B, r=rev(A)), ["outward"]),
        ("shRNA", f"<p>Human KRAS shRNA: 5′-{rev(D)}-3′.</p>", ["assignment"]),
    ]


class TestScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(oligo_blast_scanner, "HGNC", HGNC), patch.object(v, "HGNC", HGNC):
            cls.sy = v.Registry()

    def test_planted(self):
        for name, xml, expected in scenarios():
            with self.subTest(name=name):
                entries, hits = run(xml, self.sy)
                self.assertTrue(entries)
                self.assertEqual([h["reason"] for h in hits], expected)

    def test_shared(self):
        _, h = run(table(f=C, r=""), self.sy, papers=("P1", "P2"))
        self.assertEqual(list(v.shared(h).values()), [["P1", "P2"]])
        self.assertFalse(v.shared(h[:1] * 2))

    def test_valid_spliced(self):
        # first 10 bases represent exon 1, the remainder is exon 2
        left, right = A[:10], A[10:]
        entries, h = run(table(f=left + " " + right), self.sy)
        self.assertEqual([e.sequence for e in entries], [A, rev(B)])
        self.assertFalse(h)
        hits, _ = v.match(entries, ["TP53\tt1\t" + left + right + "AAAA" + B])
        self.assertEqual(hits[A], [v.Site("TP53", "t1", 1, 20, "+")])
        self.assertEqual(hits[rev(B)], [v.Site("TP53", "t1", 25, 44, "-")])

    def test_aliases(self):
        for name, sym in [
            ("PD-L1", "CD274"),
            ("HER2", "ERBB2"),
            ("E-cadherin", "CDH1"),
            ("GAPD", "GAPDH"),
        ]:
            with self.subTest(name=name):
                es, h = run(table(label=name), self.sy, [(sym, A + "AAA" + B)])
                self.assertEqual([e.gene for e in es], [sym, sym])
                self.assertFalse(h)
        self.assertIn("RELA", self.sy.names["P65"])
        self.assertEqual(run(table(label="p65"), self.sy), ([], []))

    def test_guards(self):
        for label in [
            "Mouse",
            "rat",
            "zebrafish",
            "bacterial",
            "viral",
            "yeast",
            "Human ChIP",
            "Human promoter",
            "Human genomic DNA",
            "Human methylation",
            "Human bisulfite",
            "Human cloning",
            "Human CRISPR",
            "Human intron",
            "",
        ]:
            with self.subTest(label=label):
                self.assertEqual(
                    run(table(f=C, context=label + " RT-qPCR primers"), self.sy),
                    ([], []),
                )

    def test_non_targeting(self):
        es, h = run(f"<p>Human non-targeting siRNA: 5′-{Z}-3′.</p>", self.sy)
        self.assertEqual(es[0].gene, "control")
        self.assertFalse(h)

    def test_alternate_sites(self):
        for g, s in [
            ("TP53", rev(C)[:-1] + "C"),
            ("TP53", C),
            ("?unknown", C),
            ("ACTB", C),
        ]:
            self.assertFalse(run(table(f=C, r=""), self.sy, [(g, s)])[1])
        self.assertFalse(
            run(table(f=A, r=B), self.sy, [("TP53", A + "AAAA" + rev(B))])[1]
        )

    def test_orientation(self):
        for direction in ["3′→5′", ""]:
            self.assertFalse(run(table(f=B, r=B, direction=direction), self.sy)[1])
        self.assertFalse(run(f"<p>Human KRAS shRNA: 3′-{D}-5′.</p>", self.sy)[0])

    def test_boundary(self):
        self.assertEqual(run(table(f="GAATTC-" + C, r=""), self.sy)[0][0].sequence, C)
        self.assertFalse(run(table(f=C + C, r=""), self.sy)[0])
        self.assertFalse(run(table(f=C[:18], r=""), self.sy)[1])

    def test_nested_and_mixed(self):
        self.assertEqual(
            len(run("<p>Human qPCR primers " + table() + "</p>", self.sy)[0]), 2
        )
        self.assertFalse(
            run(f"<p>Human nontargeting siRNA ({Z}) and p53 siRNA ({E}).</p>", self.sy)[
                1
            ]
        )
        self.assertFalse(
            run(
                f"<p>Human RT-qPCR primers TP53 forward 5′-{A}-3′ and reverse 5′-{rev(B)}-3′ and β-actin forward 5′-{E}-3′.</p>",
                self.sy,
            )[1]
        )
