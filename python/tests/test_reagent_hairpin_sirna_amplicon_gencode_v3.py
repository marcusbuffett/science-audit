"""End-to-end JATS fixtures. All loci and uniqueness checks use the local v47 release."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pytest

from tools.scanners import oligo_blast_scanner
from tools.scanners import reagent_hairpin_sirna_amplicon_gencode_v3_scanner as s


def fixtures():
    targets = {
        "TP53",
        "ERBB2",
        "CD274",
        "EP300",
        "EGFR",
        "MMP9",
        "STAT3",
        "BAX",
        "AKT1",
        "BCL2",
        "PCNA",
        "FOXO3",
    }
    refs = {}
    with s.v2.INDEX.open() as f:
        for line in f:
            g, _tid, seq = line.rstrip().split("\t")
            if g in targets and len(seq) > 800:
                refs[g] = seq
                targets.remove(g)
            if not targets:
                break

    def word(g):
        return refs[g][325:346]

    def pair(g, label="FOXO3", prose=False):
        f, r = refs[g][201:221], s.rc(refs[g][331:351])
        if prose:
            return f"<p>qPCR primers for {label}: forward 5′-{f}-3′ and reverse 5′-{r}-3′.</p>"
        return f"""<table-wrap><caption>qPCR primers</caption><table>
        <thead><tr><th>Gene</th><th>Forward</th><th>Reverse</th></tr></thead>
        <tbody><tr><td>{label}</td><td>{f}</td><td>{r}</td></tr></tbody></table></table-wrap>"""

    def rna(label, seq):
        return f"<p>{label}: 5′-{seq}-3′.</p>"

    def hair(g, prefix, loop):
        return prefix + word(g) + loop + s.rc(word(g)) + "TTTTTG"

    def duplex(g):
        return word(g).replace("T", "U") + "dTdT"

    positives = [
        ("R1", g, pair(g, prose=i % 2))
        for i, g in enumerate(["TP53", "ERBB2", "EP300", "MMP9"])
    ] + [
        ("R2", "EGFR", rna("shFOXO3-1", hair("EGFR", "CCGG", "CTCGAG"))),
        ("R2", "STAT3", rna("shFOXO3-2", hair("STAT3", "GATCC", "TTCAAGAGA"))),
        ("R2", "AKT1", rna("shFOXO3-3", hair("AKT1", "TCGAG", "TCAAGAG"))),
        ("R2", "EP300", rna("siFOXO3-4", duplex("EP300"))),
        ("R3", "BAX", rna("siNC", duplex("BAX"))),
        ("R3", "EGFR", rna("shCtrl", hair("EGFR", "CCGG", "CTCGAG"))),
        ("R3", "BCL2", rna("siScramble", word("BCL2")[:19] + "UU")),
        ("R3", "STAT3", rna("shScr", hair("STAT3", "GATCC", "TTCAAGAGA"))),
    ]

    def mutated(w):
        return w[:5] + w[5:7].translate(str.maketrans("ACGT", "CGTA")) + w[7:]

    negatives = [
        pair("TP53", "p53"),
        pair("ERBB2", "HER2"),
        pair("CD274", "PD-L1"),
        pair("TP53"),
        rna("siFOXO3", duplex("EP300")),
        rna("shGFP", hair("TP53", "CCGG", "CTCGAG")),
        rna("siLuciferase", duplex("EP300")),
        rna("shLacZ", hair("STAT3", "GATCC", "TTCAAGAGA")),
        rna("siNC", "TTCTCCGAACGTGTCACGT"),
        rna("siScramble", "CCTAAGGTTAAGTCGCCCTCG"),
        rna("FOXO3 forward primer", word("EGFR")),
        rna("siFOXO3", word("EP300")[:17]),
        pair("EP300").replace(refs["EP300"][201:221], word("FOXO3")),
        pair("EP300").replace(refs["EP300"][201:221], mutated(word("FOXO3"))),
        pair("EP300").replace(s.rc(refs["EP300"][331:351]), refs["EP300"][331:351]),
        pair("EP300").replace(
            s.rc(refs["EP300"][331:351]), s.rc(refs["EP300"][782:802])
        ),
        rna(
            "shFOXO3",
            hair("STAT3", "GATCC", "TTCAAGAGA").replace(
                word("STAT3"), mutated(word("STAT3"))
            ),
        ),
        rna("siFOXO3", duplex("FOXO3")),
    ]
    for i, (rule, g, text) in enumerate(positives):
        yield f"P{i}", rule, g, text, "Human cells"
    assert len(negatives) == 18
    for i, text in enumerate(negatives):
        yield (
            f"N{i}",
            None,
            None,
            text,
            {3: "Mouse cells", 4: "Rat tissue"}.get(i, "Human cells"),
        )


def benchmark():
    start = perf_counter()
    reg = s.v2.Registry()
    claims = []
    expected = {}
    for pid, rule, g, text, species in fixtures():
        root = s.corpus.parse(
            f"<article><body><sec><title>Methods</title><p>{species} were studied.</p>{text}</sec></body></article>".encode()
        )
        claims.extend(s.extract(pid, root, reg))
        if rule:
            expected[pid] = (rule, g)
    hist = s.corpus.DATA / "papers/PMC5682687/PMC5682687.xml"
    if hist.exists():
        claims.extend(s.extract("PMC5682687", s.corpus.parse(hist.read_bytes()), reg))
    hits = s.audit(claims, reg)
    observed = {
        h["claim"]["paper"]: (h["rule"], h["actual"])
        for h in hits
        if not h["claim"]["paper"].startswith("PMC")
    }
    history = [h for h in hits if h["claim"]["paper"] == "PMC5682687"]
    assert observed == expected, (observed, expected)
    assert len(expected) == 12
    assert Counter(
        h["rule"]
        for h in hits
        if h["claim"]["paper"].startswith("P")
        and not h["claim"]["paper"].startswith("PMC")
    ) == {"R1": 4, "R2": 4, "R3": 4}
    assert all(
        any(p["bp"] == 150 for p in h["proof"]) for h in hits if h["rule"] == "R1"
    )
    if hist.exists():
        assert any(
            h["claim"]["label"] == "siFOXO3-2" and h["actual"] == "EP300"
            for h in history
        )
    return {
        "positive": 12,
        "negative": 18,
        "false_positive": 0,
        "history": history,
        "seconds": perf_counter() - start,
        "detected": observed,
    }


@pytest.mark.corpus("python/data/reference/human_v47.tsv")
def test_end_to_end():
    benchmark()


@pytest.fixture(scope="module")
def symbols():
    hgnc = Path(__file__).parent / "fixtures/hgnc_subset.tsv"
    with patch.object(oligo_blast_scanner, "HGNC", hgnc), patch.object(s.v2, "HGNC", hgnc):
        return s.v2.Registry()


@pytest.mark.parametrize("strand", ["+", "-"])
def test_two_substitution_veto(strand, symbols):
    w = "AACCTATGGACTCTCTCAC"
    r = symbols
    c = s.Claim("X", "row", "siFOXO3", "FOXO3", "siRNA", (w,), (w,), "human", "")
    site = s.v2.Site("EP300", "test", 1, len(w), "+")
    near = "TT" + w[2:]
    assert not list(
        s.classify(
            [c], {w: [site]}, {"FOXO3": [near if strand == "+" else s.rc(near)]}, r
        )
    )
    assert not list(
        s.classify(
            [c],
            {w: [site, s.v2.Site("TP53", "other", 1, len(w), strand)]},
            {"FOXO3": ["A" * 40]},
            r,
        )
    )


if __name__ == "__main__":
    s.save("synthetic.json", benchmark())


@pytest.mark.parametrize(
    ("length", "flag"), [(49, False), (50, True), (600, True), (601, False)]
)
def test_product_bounds(length, flag, symbols):
    reg = symbols
    f, r = "ACGTTGCACTTGCAACGT", "TAGGGACTGATAGCTTCC"
    c = s.Claim("X", "row", "FOXO3", "FOXO3", "pair", (f, r), (f, r), "human", "")
    exact = {
        f: [s.v2.Site("TP53", "T", 1, 18, "+")],
        r: [s.v2.Site("TP53", "T", length - 17, length, "-")],
    }
    assert bool(list(s.classify([c], exact, {"FOXO3": ["A" * 700]}, reg))) == flag
