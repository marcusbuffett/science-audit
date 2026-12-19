"""Queue integration is opt-in. Only temporary shadow tables receive writes."""

import os
import zipfile

import pytest

from batch_scanner import worker
from batch_scanner.fetch import FetchError, Package


def test_archive_traversal(tmp_path):
    with zipfile.ZipFile(tmp_path / "files.zip", "w") as z:
        z.writestr("../../bad.csv", "test")
        z.writestr("folder/not.an.asset", "ignored")
    Package(tmp_path).unpack("files.zip")
    assert [p.name for p in tmp_path.iterdir()] == ["files-0-bad.csv"]


def test_fallback(tmp_path, monkeypatch):
    pkg = Package(tmp_path)

    def fails(paper):
        (tmp_path / "partial.pdf").touch()
        raise ValueError("sensitive exception text")

    def success(paper):
        assert not list(tmp_path.iterdir())
        (tmp_path / "t.xml").write_text("<article/>")

    monkeypatch.setattr(pkg, "s3", fails)
    monkeypatch.setattr(pkg, "ftp", fails)
    monkeypatch.setattr(pkg, "europe", success)
    assert pkg.fetch({"pmcid": "PMC123456"}) == "success"
    monkeypatch.setattr(pkg, "europe", fails)
    with pytest.raises(FetchError) as info:
        pkg.fetch({"pmcid": "PMC123456"})
    assert "sensitive" not in str(info.value)


def test_valid_identifier_and_v10_routing(monkeypatch):
    assert worker.valid_identifier("PMC1234567")
    assert worker.valid_identifier("PMID38123456")
    assert worker.valid_identifier("DOI_10.1038_s41929-021-00606-0")
    assert not worker.valid_identifier("../etc/passwd")
    assert not worker.valid_identifier("DOI_10.1038_.._bad")
    assert not worker.valid_identifier("DOI_10.1038/bad")
    assert not worker.valid_identifier("")

    for rule in worker.V10_RULES:
        assert worker.scanner_name({"rule": rule, "module": "source_data_v10"}) == f"batch_v10/{rule}"
    monkeypatch.setenv("BATCH_SCAN_MODE", "v10_rescan")
    assert worker.rescan_mode() and worker.v10_rescan_mode()
    for name in ("springer_nature", "datacite_repo", "non_pmc", "blast_radius", "blast_radius_pmc", "A_only"):
        assert name in worker.FILTERS
    for name, expr in worker.FILTERS.items():
        assert "%" not in expr, f"Filter {name!r} has unescaped % for psycopg"


def test_workbook_only_dir_skips_rust(tmp_path, monkeypatch):
    # Non-PMC publisher_direct downloads only spreadsheets (or empty dir); rust() must not run.
    called = []
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: called.append(1) or [])
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    assert worker.scan(tmp_path) == []
    assert called == []


def test_asset_update_payload_records_workbooks_and_respects_xml_only():
    has_wb, patch = worker._asset_update_payload(
        {"xml": 1, "pdf": 1, "figures": 6, "workbooks": 2}, xml_only=False
    )
    assert has_wb is True
    assert patch == {"assets": {"xml": 1, "pdf": 1, "figures": 6, "workbooks": 2}}

    has_wb_no, patch_no = worker._asset_update_payload(
        {"xml": 1, "pdf": 1, "figures": 4, "workbooks": 0}, xml_only=False
    )
    assert has_wb_no is False
    assert patch_no["assets"]["figures"] == 4

    # xml_only rescan must not overwrite existing figures/workbooks with zeros
    assert worker._asset_update_payload({"xml": 1, "pdf": 0, "figures": 0, "workbooks": 0}, xml_only=True) == (False, {})
    assert worker._asset_update_payload(None) == (False, {})


@pytest.mark.skipif(
    not os.getenv("BATCH_TEST_SQL"),
    reason="set BATCH_TEST_SQL=1 to exercise Postgres temp tables",
)
def test_roundtrip():
    with worker.connect() as db:
        for table in ("grade_s_candidates", "scanner_hits"):
            db.execute(
                f"CREATE TEMPORARY TABLE {table} (LIKE public.{table} INCLUDING ALL)"
            )
        db.execute("SET search_path TO pg_temp")
        db.execute("""INSERT INTO grade_s_candidates(pmcid,priority_score,corpus_source,predicted_grade)
           VALUES ('PMC1',20,'pmc_oa','A'),('PMC2',10,'pmc_oa','S'),('PMC3',30,'nih_author_manuscript','S')""")
        (paper,) = worker.claim(db, "test", 1, "S_only")
        assert paper["pmcid"] == "PMC3"
        assert not worker.claim(db, "test", 1, "nih_author_manuscript")
        hit = {"rule": "fixture", "asset": "f", "score": 0.97}
        assert worker.finish(db, paper, [hit], None) == ("flagged", [1])
        with pytest.raises(RuntimeError, match="lost claim"):
            worker.finish(db, paper, [hit], None)
        x, y = worker.claim(db, "test", 10, "all")
        assert worker.finish(db, x, [], None) == ("scanned_clean", [])
        assert worker.finish(db, y, [], "invalid") == ("failed", [])
        assert db.execute(
            "select id,status,scanner_name,score::float from scanner_hits"
        ).fetchall() == [
            {
                "id": 1,
                "status": "new",
                "scanner_name": "batch_v3/fixture",
                "score": pytest.approx(0.97),
            }
        ]
        db.execute(
            "update grade_s_candidates set scan_status='pending' where pmcid='PMC3'"
        )
        (retry,) = worker.claim(db, "test", 1, "all")
        assert worker.finish(db, retry, [hit], None) == ("flagged", [])


def test_context_prevents_table_and_layout_hits():
    from batch_scanner.review import captions, leads

    xml = b'<article><fig><caption>Western blot</caption><graphic href="f1.jpg"/></fig></article>'
    labels = captions([xml])
    clone = {"rule": "sub_band_clone", "a": ["0-f1.jpg"], "b": ["0-f1.jpg"]}
    assert not list(leads([clone], {}))
    assert list(leads([clone], labels)) == [clone]
    assert not list(leads([dict(clone, rule="facs_constellation")], labels))
    e = {"cells": ["95.8% (158/165)"], "detail": {"column": 1}}
    hit = {"rule": "effect_outside_ci", "evidence": e}
    assert not list(leads([hit], {}))
    e["cells"] = ["0.72 (1.2-1.8)"]
    assert list(leads([hit], {})) == [hit]
    vector = {
        "rule": "trace_clone",
        "module": "pdf",
        "evidence": {
            "bounds": [[20, 20, 120, 120], [180, 20, 280, 120]],
            "pages": [1, 1],
            "n": 45,
            "max_residual": 0.00001,
        },
    }
    assert not list(leads([vector] * 1000, {}))
    (only,) = leads([vector] * 3, {})
    assert only["match_count"] == 3
