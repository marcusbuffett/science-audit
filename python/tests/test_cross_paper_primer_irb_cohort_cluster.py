"""Independent JATS pairs. All tokens and results are synthetic."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tools.scanners import cross_paper_primer_irb_cohort_cluster_scanner as s
from tools.scanners import oligo_blast_scanner

HGNC = Path(__file__).parent / "fixtures/hgnc_subset.tsv"  # real rows, only the genes used here

SEQ = "ACGTTAGCATGTCAGGTA"
RC = "TACCTGACATGCTAACGT"


@pytest.fixture(scope="module")
def registry():
    with patch.object(oligo_blast_scanner, "HGNC", HGNC), patch.object(s.human, "HGNC", HGNC):
        return s.human.Registry()


def paper(registry, i, body, title=None, author=None, hospital=None, abstract=""):
    site = hospital or ("Atlas" if i == 1 else "Boreal")
    title = title or ("Lung cancer study" if i == 1 else "Breast cancer treatment")
    xml = f"""<article><front><article-meta><title-group><article-title>{title}</article-title></title-group>
    <contrib-group><contrib contrib-type="author"><name><surname>{author or site}</surname></name></contrib></contrib-group>
    <aff>{site} Hospital</aff><abstract><p>{abstract}</p></abstract></article-meta></front>
    <body>{body}</body></article>"""
    return s.extract(
        {"id": f"PMC{i}", "doi": str(i), "kind": "research-article"},
        s.parse(xml.encode()),
        registry,
    )


def oligo(gene, seq=SEQ, extra=""):
    return f"<table-wrap><caption>qPCR primers</caption><table><thead><tr><th>Gene</th><th>Forward</th></tr></thead><tbody><tr><td>{gene}</td><td>{seq}</td></tr>{extra}</tbody></table></table-wrap>"


def ethics(code, scope="human patients"):
    return f"<p>The ethics committee approved work involving {scope} (approval number {code}).</p>"


def results(kind, n=0):
    ci = kind.startswith("ci")
    rows = []
    for i in range(n or (3 if ci else 6)):
        pair = f"{i + 1}.38 ± 0.{i + 23}"
        if ci:
            sep = "</td><td>" if kind == "ci_sep" else " "
            pair = f"{i + 1}.38{sep}({i}.83–{i + 2}.15)"
        rows.append(f"<tr><td>Outcome {i}</td><td>{pair}</td></tr>")
    header = "Adjusted HR 95% CI" if ci else "Mean ± SD"
    return f"<table-wrap><caption>{header}</caption><table><tbody>{''.join(rows)}</tbody></table></table-wrap>"


POSITIVES = [
    ("P1", oligo("GAPDH"), oligo("ACTB"), {}),
    ("P1", oligo("p53"), oligo("ERBB2", RC), {}),
    ("P1", oligo("MALAT1"), oligo("miR-21-5p", SEQ.replace("T", "U")), {}),
    ("P1", f"<p>The siRNA targeting BAX was 5′-{SEQ}-3′.</p>", oligo("EGFR"), {}),
    ("P2", ethics("IRB-82744"), ethics("IRB82744"), {}),
    ("P2", ethics("XYZ-2021-59"), ethics("XYZ/2021/59"), {}),
    (
        "P2",
        ethics("E-83456"),
        ethics("E-83456", "mice"),
        {"title": "Lung cancer model"},
    ),
    ("P2", ethics("AE-45454"), ethics("AE-45454", "rats"), {"title": "Stroke study"}),
    ("P3", results("ci"), results("ci"), {}),
    ("P3", results("ci_sep"), results("ci"), {}),
    ("P3", results("sd"), results("sd"), {}),
    (
        "P3",
        results("sd"),
        results("sd"),
        {"title": "Lung cancer outcomes", "abstract": "We enrolled 785 patients."},
    ),
]
NEGATIVES = [
    (oligo("p53"), oligo("TP53"), {}),
    (oligo("ERBB2"), oligo("HER2"), {}),
    (oligo("ACTB"), oligo("β-actin"), {}),
    (oligo("GAPDH"), oligo("GAPDH"), {}),
    (oligo("ACTB", SEQ[:-1]), oligo("TP53", SEQ[:-1]), {}),
    (oligo("ACTB"), oligo("TP53", SEQ[:-1] + "C"), {}),
    (ethics("2013"), ethics("2013"), {}),
    (ethics("123456"), ethics("123456"), {}),
    (ethics("IA-98765"), ethics("IA-98765"), {"author": "Atlas"}),
    (
        ethics("ABC-98765"),
        ethics("ABC-98765"),
        {"hospital": "Atlas", "author": "Other"},
    ),
    ("<p>Ethics grant no. AB-98765.</p>",) * 2 + ({},),
    ("<p>Declaration of Helsinki 2013.</p>",) * 2 + ({},),
    (results("ci"), results("ci"), {"title": "Meta-analysis of breast cancer"}),
    (results("sd"), results("sd"), {"abstract": "TCGA data"}),
    (results("ci", 2), results("ci", 2), {}),
    (results("sd", 5), results("sd", 5), {}),
    (results("ci"), results("ci"), {"abstract": "NCT12345678"}),
    (
        results("sd"),
        results("sd"),
        {"title": "Lung cancer follow-up", "author": "Atlas", "hospital": "Atlas"},
    ),
]


@pytest.mark.parametrize(("kind", "left", "right", "opts"), POSITIVES)
def test_positive(registry, kind, left, right, opts):
    rows = [
        paper(registry, 1, left, abstract="We enrolled 134 patients."),
        paper(registry, 2, right, **opts),
    ]
    hits = s.screen(rows)[1]
    assert [h["kind"] for h in hits] == [kind]
    assert s.screen(reversed(rows))[1] == hits


@pytest.mark.parametrize(("left", "right", "opts"), NEGATIVES)
def test_negative(registry, left, right, opts):
    rows = [
        paper(registry, 1, left, abstract="NCT12345678"),
        paper(registry, 2, right, **opts),
    ]
    assert not s.screen(rows)[1]


def test_within(registry):
    body = oligo("TP53", extra=f"<tr><td>EGFR</td><td>{SEQ}</td></tr>")
    hits = s.screen([paper(registry, 1, body)])[1]
    assert len(hits) == 1 and hits[0]["papers"] == ["PMC1", "PMC1"]
    proof = s.resolve(hits, [f"EGFR\tt1\t{RC}\n", "TP53\tt2\tCCCC\n"])
    assert hits[0]["support"] == ["absent", "exact"]
    assert proof[SEQ]["loci"]["EGFR"]["strand"] == "-"


def test_prior(registry):
    rows = [paper(registry, i, results("ci")) for i in (1, 2)]
    assert not s.screen(rows, {("PMC1", "PMC2")})[1]
