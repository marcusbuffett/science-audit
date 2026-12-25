"""Offline controls for wave 34. All synthetic sources are seeded."""

import sqlite3

import cv2 as cv
import numpy as np
import pytest

from tests import test_border_overlap_single_channel_fluorescence as edges
from tests import test_colony_plate_xenograft_tumor_forensics as plates
from tests import test_facs_scatter_constellation_forensics as flow
from tests import test_intrapaper_multimodal_forensics_v2 as fields
from tests import test_pdf_vector_roc_km_scatter_closure as vector
from tests import test_within_panel_clonestamp_blot_splice_scanner as clone
from tests import test_within_paper_blot_rotation_flip_speckle_v4 as blot
from tests.test_contagion_portfolio_hunter_v8 import assert_close
from tools.scanners import contagion_portfolio_hunter_v9 as hunt
from tools.scanners import reagent_hairpin_sirna_amplicon_gencode_v3_scanner as reagent


def test_only_actual_articles(tmp_path):
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        create table papers(id text, pmcid text);
        create table scanner_hits(paper_id text, evidence_json text);
        insert into papers values('PMC1','1'),('local','PMC2'),('PMC3',null);
        insert into scanner_hits values('PMC2','PMC99'),('PMC4','PMC98'),('doi:PMC88','PMC97');
        """)
        for name, body in [
            ("papers/PMC5/PMC5.2.xml", "<article/>"),
            ("papers/PMC6/PMC6.xml", ""),
            ("papers/PMC7/PMC7.pdf", "pdf"),
            ("sweeps/foo/xml/PMC8.xml", "<article/>"),
            ("papers/PMC9/results.json", '["PMC12"]'),
            ("sweeps/pmc-search/ids.json", '["PMC999"]'),
        ]:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body)
        assert hunt.already_seen_pmcids(db, tmp_path) == {
            f"PMC{i}" for i in range(1, 6)
        }


@pytest.mark.corpus("data/sweeps/contagion_portfolio_v9_w34/pool.json")
def test_author_witness():
    s = "PMC4742173"
    a = hunt.cohort()[s]["article"]
    x = hunt.seniors(a)[0]
    b = {"authors": [dict(x, aff=[], orcid="")]}
    assert not hunt.links(s, a, b)
    b["authors"][0]["aff"] = [{"raw": "Department of Oncology, Quanzhou"}]
    assert hunt.links(s, a, b)
    b["authors"][0]["orcid"] = "B"
    assert not hunt.links(s, {"authors": [dict(x, orcid="A")]}, b, contact=True)


def test_microscopy():
    a = fields.bright(4)
    assert fields.compare(a, fields.rot(a, 27))[0]["detector"] == "V1"
    assert not fields.compare(a, fields.bright(5))


def test_polar():
    a = plates.well(211)
    assert plates.compare(a, plates.rotate(a, 211, False), "cross")[0]["zncc"] > 0.85
    assert not plates.compare(a, plates.well(212), "cross")


def test_split_channel():
    a = edges.merge(1, 3, 4)
    assert list(edges.scan.compare(edges.pair(a, edges.merge(1, 5, 6))))
    assert not list(edges.scan.compare(edges.pair(a, edges.merge(7, 5, 6))))


def test_cloud():
    a = flow.draw(12)
    assert flow.match(a, flow.draw(12, gate=170), cross=True)
    assert not flow.match(a, flow.draw(24), cross=True)


def test_blot():
    a = blot.synthetic(100)
    assert blot.run(a, cv.flip(a, -1))
    assert not blot.run(a, blot.synthetic(101))


def test_patch():
    assert clone.s.scan(clone.photo("cell", "horizontal"))["hits"]
    assert not clone.s.scan(np.full((160, 320), 245, np.uint8))["hits"]


@pytest.mark.parametrize("auc,flag", [("0.94", True), ("0.825", False)])
def test_roc(tmp_path, auc, flag):
    result = vector.make(tmp_path, lambda doc: vector.roc(doc, "AUC = " + auc))
    assert bool(result["hits"]) == flag


def test_hairpin():
    word = "AACCTATGGACTCTCTCAC"
    stem = word + "TTCAAGAGA" + reagent.rc(word)
    assert reagent.hairpin(stem) == word
    assert reagent.hairpin(stem[:-1] + "G") is None


def test_source():
    x = np.random.default_rng(4).normal(size=(48, 2))
    assert not hunt.engine.book_series(x, [0, 1])
    x[12:31, 1] = x[:19, 0]
    assert hunt.engine.book_series(x, [0, 1])


def test_closure():
    assert hunt.odds(1.381, 4.182)["disjoint"]
    assert not hunt.odds(-0.331, 0.718)["disjoint"]
    assert 10 < hunt.sd_ceiling(38, 30, 50) < 11.15
    assert hunt.sd_ceiling(38, 29.5, 51) < 11.15 < hunt.sd_ceiling(38, 25, 55)
    rows = [["a", "1.6 (0.8-3.2)", "0.002"]]
    assert hunt.old.table_closure(["", "OR (95% CI)", "P"], rows)
    assert not hunt.old.table_closure(["", "OR (95% CI)", "P for trend"], rows)


@pytest.mark.corpus("data/sweeps/contagion_portfolio_v9_w34/manifest.json")
def test_replay(monkeypatch):
    for mod in [
        hunt.old,
        hunt.suite,
        hunt.base,
        hunt.engine,
        hunt.h,
        hunt.h.engine,
        hunt.v,
    ]:
        monkeypatch.setattr(mod, "ROOT", hunt.ROOT)
    for p in hunt.TABLES:
        assert hunt.proof(p) == hunt.read(
            hunt.ROOT / "verification" / p / "evidence.json"
        )


def test_model_boundary():
    assert not hunt.same_model("Univariate HR (95% CI)", "Multivariate P value")
    assert hunt.same_model("Adjusted HR (95% CI)", "Adjusted P")
    assert hunt.same_model("HR (95% CI)", "P value")


@pytest.mark.corpus("data/sweeps/contagion_portfolio_v9_w34/manifest.json")
def test_expanded_proofs(monkeypatch):
    for mod in [
        hunt.old,
        hunt.suite,
        hunt.base,
        hunt.engine,
        hunt.h,
        hunt.h.engine,
        hunt.v,
    ]:
        monkeypatch.setattr(mod, "ROOT", hunt.ROOT)
    assert hunt.sequence_proof() == hunt.read(
        hunt.ROOT / "verification" / hunt.MOLECULE / "evidence.json"
    )
    r = hunt.blot_proof()
    assert_close(r, hunt.read(hunt.ROOT / "verification" / hunt.BLOT / "evidence.json"))
    for matrix in r["scores"].values():
        for i, row in enumerate(matrix):
            assert row[i]["double_centered"] > 0.9
            assert abs(row[1 - i]["double_centered"]) < 0.1
