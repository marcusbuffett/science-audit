import csv

import openpyxl
import pytest

from tools.scanners import cross_paper_sourcedata_numeric_index_scanner as scanner

X = [1.14159, 4.1637, 2.5876, 5.8093, 1.9829, 3.42417, 4.7159, 2.9087, 7.8641]


def put(p, x, label="Signal", orientation="C"):
    table = [[label]]
    if orientation == "B":
        table += list(zip(x[::2], x[1::2]))
    elif orientation == "C":
        table += [[v] for v in x]
    else:
        table += [x]
    if p.suffix == ".xlsx":
        w = openpyxl.Workbook()
        for row in table:
            w.active.append(row)
        w.save(p)
    else:
        with p.open("w", newline="") as f:
            csv.writer(f, delimiter="\t" if p.suffix == ".tsv" else ",").writerows(
                table
            )
    return p


def postings(p):
    dst = p.with_suffix(".bin")
    scanner.extract(p, 0, dst)
    return {(r[0], r[6].decode()) for r in scanner.RECORD.iter_unpack(dst.read_bytes())}


@pytest.mark.corpus("python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp")
@pytest.mark.parametrize(
    "x,y,o1,o2,ext,kind",
    [
        (X, X, "C", "C", "xlsx", "1"),
        (X, [8.126] + X[:7], "C", "C", "xlsx", "1"),
        (X, X[2:8], "C", "R", "csv", "1"),
        (X, X[::-1], "C", "C", "xlsx", "2"),
        (X, X[::2] + X[1::2], "R", "C", "tsv", "2"),
        (X, [v * 7 + 21 for v in X], "C", "C", "xlsx", "3"),
        (X, [v * 0.3 - 5 for v in X], "R", "R", "csv", "3"),
        (X, [-v * 3 + 5 for v in X], "C", "R", "xlsx", "3"),
        (X[:8], X[:8], "B", "B", "xlsx", "B"),
        (X[:8], X[:8][::-1], "B", "B", "csv", "B"),
        (X, X, "C", "C", "csv", "1"),
        (X, [round(v, 5) for v in X], "R", "R", "tsv", "1"),
    ],
)
def test_positive(tmp_path, x, y, o1, o2, ext, kind):
    a = postings(put(tmp_path / "PMC1.xlsx", x, orientation=o1))
    b = postings(put(tmp_path / f"PMC2.{ext}", y, orientation=o2))
    assert kind in {k for h, k in a & b}


@pytest.mark.corpus("python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp")
@pytest.mark.parametrize(
    "x,label",
    [
        (list(range(10)), "index"),
        ([1, 5, 4, 8, 10, 7], "counts"),
        ([1.25] * 8, "signal"),
        ([0.1234, 0.2435] * 4, "signal"),
        ([1.24, 2.78, 3.91] * 3, "signal"),
        (X[:5], "signal"),
        ([0.1, 0.4, 0.3, 0.9, 0.1, 0.5, 0.7], "signal"),
        ([2**-i for i in range(8)], "serial dilution"),
        ([1.123**i for i in range(12)], "calibration"),
        (sorted(X), "signal"),
        (X, "Wavelength (nm)"),
        (X, "time (h)"),
        (X, "m/z"),
        (X, "Molecular weight"),
        (X, "gene length"),
        (X, "KEGG pathway size"),
    ],
)
def test_negative(tmp_path, x, label):
    assert not postings(put(tmp_path / "PMC1.xlsx", x, label)) & postings(
        put(tmp_path / "PMC2.csv", x, label)
    )


@pytest.mark.corpus("python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp")
@pytest.mark.parametrize("public", [True, False])
def test_acknowledged(tmp_path, public):
    assert postings(put(tmp_path / "PMC1.xlsx", X)) & postings(
        put(tmp_path / "PMC2.csv", X)
    )

    def paper(i):
        body = (
            "TCGA-BRCA GSE12345"
            if public
            else "We reanalyzed previously published data."
        )
        cite = "<ref><pub-id>10.10/1</pub-id></ref>" if i == 2 and not public else ""
        return scanner.metadata(
            f'<article><article-meta><article-id pub-id-type="doi">10.10/{i}</article-id></article-meta><body>{body}</body><back>{cite}</back></article>'
        )

    a, b = paper(1), paper(2)
    assert scanner.provenance(a, b, ["gene: X", "gene: X"])["suppressed"]
    assert not scanner.provenance(a, b, ["gene: X", "gene: Y"])["suppressed"]


@pytest.mark.corpus(
    "python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp",
    "python/data/sweeps/cross_paper_sourcedata_index_w28/reduce.cpp",
)
def test_replay_and_identity(tmp_path):
    books = []
    for i, p in enumerate(["PMC1", "PMC1", "PMC2"]):
        file = put(tmp_path / f"{i}.xlsx", X)
        books.append({"pmcid": p, "book": i, "path": str(file), "sha": str(i)})

    def run(name, n):
        d = tmp_path / name
        scanner.index(books, d, n)
        matches = scanner.reduce_index(books, d, n)
        assert [m["pair"] for m in matches] == [(0, 2), (1, 2)]
        return (d / "pairs.json").read_bytes()

    assert run("serial", 1) == run("parallel", 2)


def test_metadata_precision():
    props = {
        "creator": "Lab",
        "created": "2024-02-01T08:07:06.450Z",
        "modified": "2024-02-01T08:07:06Z",
    }
    a = {"authors": ["A"]}
    result = scanner.provenance(a, a, ["", ""], [props, props])
    assert result["relation"] == "shared-author"
    assert result["millisecond"] == ["created"]
    assert (
        scanner.provenance(a, {"authors": ["B"]}, ["", ""])["relation"]
        == "no-author-overlap"
    )


@pytest.mark.corpus("python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp")
def test_log_counts_and_collapsed_z(tmp_path):
    from math import log

    assert not postings(
        put(tmp_path / "log.csv", [log(i) for i in [2, 4, 3, 5, 7, 9, 4, 8]])
    )
    assert "3" not in {k for h, k in postings(put(tmp_path / "outlier.csv", X + [1e7]))}


@pytest.mark.corpus("python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp")
def test_duplicate_worksheet_names_and_offsets(tmp_path):
    path = tmp_path / "two.xlsx"
    w = openpyxl.Workbook()
    w.active.title = "time"
    for v in X:
        w.active.append([v])
    ws = w.create_sheet("Experiment")
    for r, x in enumerate(X, 11):
        ws.cell(r, 6, x)
    w.save(path)
    report = scanner.extract(path, 9, tmp_path / "demo.bin")
    assert report["cells"] == 2 * len(X)
    assert report["series"] == 1
    assert any(
        (r[1], r[3], r[4], r[5]) == (11, 6, 1, 9)
        for r in scanner.RECORD.iter_unpack((tmp_path / "demo.bin").read_bytes())
    )


@pytest.mark.corpus(
    "python/data/sweeps/cross_paper_sourcedata_index_w28/engine.cpp",
    "python/data/sweeps/cross_paper_sourcedata_index_w28/matrix.cpp",
)
def test_compressed_delimited_matrix(tmp_path):
    import zipfile

    path = tmp_path / "matrix.csv"
    data = "gene,c1,c2\n" + "".join(
        f'"a{i}",{v},{X[-1 - i]}\n' for i, v in enumerate(X)
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("signal.csv", data)
        crc = z.infolist()[0].CRC
    book = {
        "path": str(path),
        "book": 0,
        "matrix": {"rows": len(X), "columns": 2, "size": len(data), "crc": crc},
    }
    a = scanner.dense_matrix(book, tmp_path / "native.bin", 2)
    b = scanner.extract(path, 0, tmp_path / "normal.bin")
    assert a["cells"] == b["cells"] == 2 * len(X)

    def records(name):
        return sorted(scanner.RECORD.iter_unpack((tmp_path / name).read_bytes()))

    assert records("native.bin") == records("normal.bin")


def test_historical_template_overlap(tmp_path):
    # The later article plots a separate table. Historical hit 109 is a retrieval
    # control only. Finding matching numbers cannot establish a plotted conflict.
    import json

    catalog = scanner.OUT / "books.json"
    if not catalog.exists():
        pytest.skip("historical cache unavailable")
    books = json.loads(catalog.read_text())
    paths = [
        next(
            b["path"]
            for b in books
            if b["pmcid"] == pmc and "MOESM4_ESM.xlsx" in b["path"]
        )
        for pmc in ["PMC9065124", "PMC10838327"]
    ]
    from pathlib import Path

    if not all(Path(p).exists() for p in paths):
        pytest.skip("historical source unavailable")
    for i, p in enumerate(paths):
        scanner.extract(Path(p), i, tmp_path / f"{i}.bin")

    def keys(i):
        return {
            r[0]
            for r in scanner.RECORD.iter_unpack((tmp_path / f"{i}.bin").read_bytes())
            if r[6] == b"2" and r[2] == 601
        }

    assert keys(0) & keys(1)
