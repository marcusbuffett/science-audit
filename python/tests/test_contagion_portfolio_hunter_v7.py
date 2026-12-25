"""Offline boundary, geometric, clinical and replay checks."""

import sqlite3

import cv2 as cv
import pymupdf
import pytest

from tests import test_facs_scatter_constellation_forensics as flow
from tests import test_pdf_vector_roc_km_scatter_closure as plots
from tools.scanners import contagion_portfolio_hunter_v7 as hunt


def test_verdict():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        create table findings(id integer,paper_id text);
        create table reviews(id integer,finding_id integer,verdict text,final_severity text);
        insert into findings values(1,'a'),(2,'b'),(3,'c'),(4,'d');
        insert into reviews values(1,1,'confirmed','high'),(2,1,'rejected','high'),
          (3,2,'confirmed','critical'),(4,3,'confirmed','medium'),(5,4,'confirmed','high');
        """)
        assert hunt.engine.confirmed(db) == {"b": [2], "d": [4]}


def test_orcid_conflict_beats_affiliation():
    author = {
        "family": "Tu",
        "given": "Gang",
        "name": "gang|tu",
        "orcid": "a",
        "last": True,
        "corresponding": True,
        "full": True,
        "aff": [{"raw": "Chongqing Medical University Breast Surgery"}],
    }
    a = {"authors": [author]}
    b = {"authors": [dict(author, orcid="b")]}
    assert not hunt.identity("PMC3978564", a, b)


@pytest.mark.parametrize(
    "cross,seed,change", [(True, 1, {"color": (213, 10, 0)}), (False, 0, {"gate": 193})]
)
def test_constellation_scope_and_replay(tmp_path, cross, seed, change):
    rows = []
    for i, img in enumerate([flow.draw(seed), flow.draw(seed, **change)]):
        path = tmp_path / f"{i}.png"
        assert cv.imwrite(str(path), img)
        rows.append({"path": str(path), "paper": str(i if cross else 0)})
    data = hunt.constellation(rows)
    assert data == hunt.constellation(rows)
    assert any(
        r["scope"] == ("cross" if cross else "within") and r["raster"]["passed"]
        for r in data["hits"]
    )


def test_unrelated_cloud(tmp_path):
    rows = []
    for i in (10, 90):
        path = tmp_path / f"{i}.png"
        assert cv.imwrite(str(path), flow.draw(i))
        rows.append({"path": str(path), "paper": str(i)})
    assert not hunt.constellation(rows)["hits"]


def test_vector_triage_replay(tmp_path, monkeypatch):
    path = tmp_path / "paper.xml"
    path.write_text("<article><front><article-meta/></front><body/></article>")
    with pymupdf.open() as doc:
        plots.km(doc)
        plots.km(doc, label="Cohort beta", percent=True)
        doc.save(path.with_suffix(".pdf"))
    monkeypatch.setattr(hunt.engine, "ROOT", tmp_path)
    monkeypatch.setattr(hunt.base, "ROOT", tmp_path)
    monkeypatch.setattr(hunt.v, "xml", lambda *_: path)
    hunt.engine.numeric(("seed", "sibling"))
    result = tmp_path / "numeric/sibling.json"
    row = hunt.read(result)
    assert {x["type"] for x in row["curves"]["hits"]} == {"km_duplicate"}
    row["effects"] = [1, 2]
    assert hunt.base.triage(row)["curves"] == 1
    assert hunt.base.triage(row)["effects"] == 2
    assert hunt.base.vector_recheck(("seed", "sibling"))
    row["curves"]["pages"] += 1
    hunt.save(result, row)
    assert not hunt.base.vector_recheck(("seed", "sibling"))


@pytest.mark.corpus(
    "data/sweeps/contagion_portfolio_v7_w30/verification/{p}/evidence.json",
)
@pytest.mark.parametrize("p", sorted(hunt.DECISIONS))
def test_dual_format_recheck(p):
    saved = hunt.read(hunt.ROOT / "verification" / p / "evidence.json")
    assert saved == hunt.verify(p)
    if saved["detector"] == "retracted_evidence":
        assert saved["weights_pct"][saved["matched_row"] - 1] == 8.44
        assert saved["row_ncc"] > max(saved["shift_controls"]) + 0.25
        return
    assert saved["panel_sha"] and saved["pdf_text"] and saved["xml_rows"]
    if saved["detector"] == "source_denominator":
        a = saved["arithmetic"]
        assert (a["unique"], a["samples"], a["ever_positive"]) == (49, 51, 22)
        assert round(a["percent"], 1) == 44.9
