import io
import zipfile
from xml.etree import ElementTree as stdlib

import pytest
from defusedxml import ElementTree as defused
from defusedxml.common import DefusedXmlException
from openpyxl import Workbook, load_workbook

from batch_scanner import safe_etree

JATS = (
    b'\n<!DOCTYPE article\n  PUBLIC "-//NLM//DTD JATS (Z39.96) v1.4//EN" "JATS-archivearticle1-4.dtd">\n'
    b'<article xmlns:x="urn:x" id="a"><!-- c --><p>A <b>b</b>\xc2\xb1 &amp; &#945;</p><x:t x:k="v"/></article>'
)
BOMB = b'<!DOCTYPE a [<!ENTITY x "xx"><!ENTITY y "&x;&x;">]><a>&y;</a>'
FAST = [
    JATS,
    b"<a/>",
    b'\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n<a>t</a>',
    b'<?xml version="1.0"?><!-- <!DOCTYPE a [ --><?pi x?><a/>',
    b"<!DOCTYPE a SYSTEM 'x[<b'><a/>",
]
REFUSED = [
    BOMB,
    b'<?xml version="1.0"?><!-- c -->\n' + BOMB,
    BOMB.replace(b"a [", b'a SYSTEM "x><b" [', 1),
    BOMB.replace(b"a [", b"a PUBLIC 'p' \"--><b>\" [", 1),
    BOMB.decode().encode("utf-16"),
    b"<!--" + b"c" * 20000 + b"-->" + BOMB,
]
MALFORMED = [b"", b"<a><b></a>", b"<a>&nbsp;</a>", b"not xml", JATS[:-4], JATS.replace(b"&amp;", b"&nbsp;")]


def readers(module, body):
    return (
        lambda: module.fromstring(body),
        lambda: module.parse(io.BytesIO(body)).getroot(),
        lambda: [e for _, e in module.iterparse(io.BytesIO(body))][-1],
    )


@pytest.mark.parametrize("body", FAST)
def test_ordinary_documents_use_the_c_parser_and_build_the_same_tree(body, monkeypatch):
    want = [stdlib.canonicalize(defused.tostring(f())) for f in readers(defused, body)]

    def slow(*_args, **_kwargs):
        raise AssertionError("fell back to the pure-Python parser")

    for name in ("fromstring", "parse", "iterparse"):
        monkeypatch.setattr(defused, name, slow)
    assert [stdlib.canonicalize(stdlib.tostring(f())) for f in readers(safe_etree, body)] == want


@pytest.mark.parametrize("body", REFUSED)
def test_entity_declarations_are_still_refused(body):
    for read in readers(safe_etree, body):
        with pytest.raises(DefusedXmlException):
            read()


@pytest.mark.parametrize("body", MALFORMED)
def test_malformed_documents_raise_the_same_error(body):
    for read, reference in zip(readers(safe_etree, body), readers(defused, body)):
        with pytest.raises(Exception) as want:
            reference()
        with pytest.raises(want.type):
            read()


def test_str_input_matches_defusedxml():
    text = '<?xml version="1.0" encoding="utf-8"?><a>\u00b1</a>'
    assert safe_etree.fromstring(text).text == defused.fromstring(text).text == "\u00b1"
    with pytest.raises(DefusedXmlException):
        safe_etree.fromstring(BOMB.decode())


def test_events_before_a_syntax_error_are_kept():
    body = b"<a>" + b"<b>1</b>" * 9000 + b"</c>"

    def count(module):
        seen = 0
        with pytest.raises(safe_etree.ParseError):
            for _ in module.iterparse(io.BytesIO(body)):
                seen += 1
        return seen

    assert count(safe_etree) == count(defused) > 0


def test_openpyxl_refuses_entities_in_worksheets(tmp_path):
    import batch_scanner.detectors  # noqa: F401

    book = Workbook()
    book.active["A1"] = "text"
    clean, bomb = tmp_path / "clean.xlsx", tmp_path / "bomb.xlsx"
    book.save(clean)
    with zipfile.ZipFile(clean) as source, zipfile.ZipFile(bomb, "w") as out:
        for item in source.infolist():
            body = source.read(item)
            if item.filename.endswith("sheet1.xml"):
                body = b'<!DOCTYPE worksheet [<!ENTITY x "y">]>' + body[body.index(b"<worksheet"):]
            out.writestr(item.filename, body)
    assert list(load_workbook(clean, read_only=True).active.values) == [("text",)]
    with pytest.raises(ValueError):
        list(load_workbook(bomb, read_only=True).active.values)
