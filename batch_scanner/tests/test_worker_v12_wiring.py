"""Unit tests for Track 4C: visual_forensics_v12 wiring in worker.py."""
import contextlib
import os

import numpy as np
import pytest

from batch_scanner import worker
from batch_scanner.detectors import visual_forensics_v12


# ---------------------------------------------------------------------------
# 1. scanner_name routing for all 4 batch_v12/* rules
# ---------------------------------------------------------------------------


def test_scanner_name_v12_all_four_rules():
    """All 4 V12 rules route to batch_v12/<rule>."""
    for rule in visual_forensics_v12.V12_RULES:
        hit = {"rule": rule, "module": "visual_v12", "scanner_name": f"batch_v12/{rule}"}
        result = worker.scanner_name(hit)
        assert result == f"batch_v12/{rule}", f"{rule}: got {result}"


def test_scanner_name_v12_via_module_field():
    """batch_v12 routing works when only module=visual_v12 is present."""
    for rule in visual_forensics_v12.V12_RULES:
        hit = {"rule": rule, "module": "visual_v12"}
        assert worker.scanner_name(hit) == f"batch_v12/{rule}"


def test_scanner_name_v12_via_scanner_name_prefix():
    """batch_v12 routing works when scanner_name starts with batch_v12/."""
    hit = {"rule": "dapi_channel_mismatch", "scanner_name": "batch_v12/dapi_channel_mismatch"}
    assert worker.scanner_name(hit) == "batch_v12/dapi_channel_mismatch"


def test_scanner_name_v12_does_not_shadow_v10():
    """V10 rules still route to batch_v10 regardless of v12 addition."""
    for rule in list(worker.V10_RULES)[:5]:
        hit = {"rule": rule}
        name = worker.scanner_name(hit)
        assert name.startswith("batch_v10/"), f"{rule}: got {name}"


def test_scanner_name_v12_does_not_shadow_v9():
    """V9 rules are unaffected by the v12 routing addition."""
    from batch_scanner.detectors import source_data_forensics_v9
    for rule in list(source_data_forensics_v9.V9_RULES)[:3]:
        hit = {"rule": rule}
        name = worker.scanner_name(hit)
        assert name.startswith("batch_v9/"), f"{rule}: got {name}"


def test_v12_rescan_mode_flag(monkeypatch):
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")
    assert worker.v12_rescan_mode()
    assert worker.rescan_mode()


def test_v12_rescan_does_not_activate_fast_mode(monkeypatch):
    """v12_rescan needs images, so fast_mode() must return False."""
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")
    assert not worker.fast_mode()


def test_other_rescan_modes_still_activate_fast_mode(monkeypatch):
    for mode in ("v9_rescan", "v10_rescan", "v10b_rescan"):
        monkeypatch.setenv("BATCH_SCAN_MODE", mode)
        assert worker.fast_mode(), f"{mode} should still trigger fast_mode"


# ---------------------------------------------------------------------------
# 2. Full-scan mode calls scan_figure_v12 and forwards hits without crashing
# ---------------------------------------------------------------------------


def _write_tiny_jpg(tmp_path):
    """Write a valid 20×20 JPEG figure into tmp_path and return the path."""
    import cv2 as cv
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    p = tmp_path / "fig1.jpg"
    cv.imwrite(str(p), img)
    return p


def _noop_engines(monkeypatch):
    """Patch all three legacy visual engines to no-ops."""
    for attr in ("blot_splice_forensics", "visual_sift_forensics", "facs_colony_forensics"):
        monkeypatch.setattr(worker, attr, type("_M", (), {"scan": staticmethod(lambda imgs: [])})())


def test_full_scan_calls_scan_figure_v12_once_per_figure(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setenv("BATCH_SKIP_HIGH_FP", "0")
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    _noop_engines(monkeypatch)
    monkeypatch.setattr(worker.visual_forensics_v13, "scan_paper_v13", lambda *a, **kw: [])

    calls = []

    def fake_v12(images_by_name, captions_by_name=None, existing_sift_hits=None, **kw):
        calls.extend(images_by_name.keys())
        return []

    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", fake_v12)
    worker.scan(tmp_path)
    assert len(calls) == 1


def test_full_scan_v12_hits_appear_in_result(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    _noop_engines(monkeypatch)
    monkeypatch.setattr(worker.visual_forensics_v13, "scan_paper_v13", lambda *a, **kw: [])

    fake_hit = {
        "rule": "dapi_channel_mismatch",
        "module": "visual_v12",
        "scanner_name": "batch_v12/dapi_channel_mismatch",
        "score": 0.90,
        "summary": "DAPI test",
        "evidence_json": {},
    }
    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", lambda *a, **kw: [fake_hit])
    result = worker.scan(tmp_path)
    assert any(h["rule"] == "dapi_channel_mismatch" for h in result)


def test_full_scan_v12_exception_does_not_crash_paper(tmp_path, monkeypatch):
    """An exception inside scan_paper_v12 must not propagate and crash the scan."""
    _write_tiny_jpg(tmp_path)
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    _noop_engines(monkeypatch)
    monkeypatch.setattr(worker.visual_forensics_v13, "scan_paper_v13", lambda *a, **kw: [])

    def boom(*a, **kw):
        raise RuntimeError("simulated v12 failure")

    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", boom)
    result = worker.scan(tmp_path)  # must not raise
    assert result == []


def test_full_scan_sift_hits_passed_as_existing(tmp_path, monkeypatch):
    """SIFT hits matching the figure are forwarded as existing_sift_hits."""
    _write_tiny_jpg(tmp_path)
    monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: [])
    monkeypatch.setattr(worker, "blot_splice_forensics",
                        type("_M", (), {"scan": staticmethod(lambda imgs: [])})())
    monkeypatch.setattr(worker, "facs_colony_forensics",
                        type("_M", (), {"scan": staticmethod(lambda imgs: [])})())
    monkeypatch.setattr(worker.visual_forensics_v13, "scan_paper_v13", lambda *a, **kw: [])

    sift_hit = {
        "rule": "sift_overlap",
        "a": ["fig1.jpg", [0, 0, 10, 10]],
        "b": ["fig1.jpg", [10, 0, 10, 10]],
        "score": 0.95,
        "evidence_json": {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
    }
    monkeypatch.setattr(worker, "visual_sift_forensics",
                        type("_M", (), {"scan": staticmethod(lambda imgs: [sift_hit])})())

    received = []

    def spy_v12(images_by_name, captions_by_name=None, existing_sift_hits=None, **kw):
        received.append(existing_sift_hits)
        return []

    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", spy_v12)
    worker.scan(tmp_path)
    assert received, "scan_paper_v12 must have been called"
    # The sift_hit references fig1.jpg; it should appear exactly once (deduplicated).
    assert received[0] is not None and len(received[0]) == 1


# ---------------------------------------------------------------------------
# 3. BATCH_SCAN_MODE=v12_rescan runs only v12 image scanning
# ---------------------------------------------------------------------------


def test_v12_rescan_skips_rust(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")

    rust_calls = []
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: rust_calls.append(1) or [])
    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", lambda *a, **kw: [])

    worker.scan(tmp_path)
    assert rust_calls == [], "rust() must not run in v12_rescan"


def test_v12_rescan_skips_workbook_scanner(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    (tmp_path / "supp.xlsx").write_bytes(b"PK")
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")

    import batch_scanner.detectors.source_data_forensics_v10 as sdv10
    book_calls = []
    monkeypatch.setattr(sdv10, "scan_paper", lambda *a, **kw: book_calls.append(1) or [])
    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", lambda *a, **kw: [])

    worker.scan(tmp_path)
    assert book_calls == [], "workbook scanner must not run in v12_rescan"


def test_v12_rescan_skips_legacy_visual_engines(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")

    engine_calls = []
    for attr in ("blot_splice_forensics", "visual_sift_forensics", "facs_colony_forensics"):
        monkeypatch.setattr(worker, attr,
                            type("_M", (), {"scan": staticmethod(lambda imgs: engine_calls.append(1) or [])})())
    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", lambda *a, **kw: [])

    worker.scan(tmp_path)
    assert engine_calls == [], "legacy visual engines must not run in v12_rescan"


def test_v12_rescan_calls_scan_figure_v12(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")

    v12_calls = []
    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12",
                        lambda imgs, *a, **kw: v12_calls.extend(imgs.keys()) or [])

    worker.scan(tmp_path)
    assert len(v12_calls) == 1, "scan_paper_v12 must receive the figure in v12_rescan"


def test_v12_rescan_skips_xml_clinical(tmp_path, monkeypatch):
    _write_tiny_jpg(tmp_path)
    (tmp_path / "article.xml").write_text("<article/>")
    monkeypatch.setenv("BATCH_SCAN_MODE", "v12_rescan")

    import batch_scanner.detectors.clinical_diag_forensics as cdf
    clin_calls = []
    monkeypatch.setattr(cdf, "scan", lambda *a, **kw: clin_calls.append(1) or [])
    monkeypatch.setattr(visual_forensics_v12, "scan_paper_v12", lambda *a, **kw: [])

    worker.scan(tmp_path)
    assert clin_calls == [], "clinical scanner must not run in v12_rescan"


# ---------------------------------------------------------------------------
# 4. Existing-finding asset dedup
# ---------------------------------------------------------------------------


class _FakeCursor:
    def __init__(self, rows=None, rowcount=1):
        self._rows = list(rows) if rows is not None else []
        self.rowcount = rowcount

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _TrackingDB:
    """Minimal DB mock that records INSERT calls and simulates confirmed findings."""

    def __init__(self, confirmed=()):
        # Accept either scanner_name strings (empty asset) or (scanner_name, asset_name) tuples.
        self._confirmed = [
            (item, "") if isinstance(item, str) else item for item in confirmed
        ]
        self.inserts = []  # list of params tuples from INSERT INTO scanner_hits

    def execute(self, sql, params=None):
        s = sql.strip().lower()
        if "update grade_s_candidates" in s:
            return _FakeCursor(rowcount=1)
        if "pg_advisory_xact_lock" in s:
            return _FakeCursor()
        if "coalesce(max(id)" in s:
            return _FakeCursor([{"id": 1}])
        if "select id from scanner_hits" in s:
            return _FakeCursor()  # no pre-existing scanner_hits rows
        if "from findings f" in s and "effective_verdict = 'confirmed'" in s:
            return _FakeCursor(
                [{"scanner_name": sn, "asset_name": asset} for sn, asset in self._confirmed]
            )
        if "insert into scanner_hits" in s:
            self.inserts.append(params)
            return _FakeCursor()
        return _FakeCursor()

    def transaction(self):
        return contextlib.nullcontext()


def _paper():
    return {
        "pmcid": "PMC123456",
        "batch_job_id": "job1",
        "claimed_at": "2024-01-01 00:00:00",
        "predicted_grade": "S",
    }


def test_dedup_suppresses_confirmed_v10_hit():
    """A batch_v10 hit whose scanner_name is confirmed in findings is not re-inserted."""
    confirmed = "batch_v10/any_position_midpoint_and_sd_mean"
    db = _TrackingDB(confirmed={confirmed})
    hit = {"rule": "any_position_midpoint_and_sd_mean", "module": "source_data_v10", "score": 0.95}
    worker.finish(db, _paper(), [hit], None)
    assert db.inserts == [], "confirmed hit must be skipped"


def test_dedup_suppresses_confirmed_v12_hit():
    """A batch_v12 hit whose scanner_name is confirmed in findings is not re-inserted."""
    confirmed = "batch_v12/dapi_channel_mismatch"
    db = _TrackingDB(confirmed={confirmed})
    hit = {
        "rule": "dapi_channel_mismatch",
        "module": "visual_v12",
        "scanner_name": "batch_v12/dapi_channel_mismatch",
        "score": 0.92,
    }
    worker.finish(db, _paper(), [hit], None)
    assert db.inserts == [], "confirmed v12 hit must be skipped"


def test_dedup_keeps_unconfirmed_v10_hit():
    """A batch_v10 hit NOT in findings confirmed set is still written normally."""
    db = _TrackingDB(confirmed={"batch_v10/other_rule"})
    hit = {"rule": "any_position_midpoint_and_sd_mean", "module": "source_data_v10", "score": 0.95}
    worker.finish(db, _paper(), [hit], None)
    assert len(db.inserts) == 1, "unconfirmed hit must be inserted"


def test_dedup_does_not_suppress_non_v10_v12_hits():
    """Non-v10/v12 hits are never filtered by the confirmed-findings dedup."""
    db = _TrackingDB(confirmed={"batch_v3/fixture"})
    hit = {"rule": "fixture", "score": 0.97}
    worker.finish(db, _paper(), [hit], None)
    assert len(db.inserts) == 1


def test_dedup_mixed_paper_some_suppressed_some_kept():
    """For a paper with both confirmed and unconfirmed v10 hits, only unconfirmed are written."""
    db = _TrackingDB(confirmed={"batch_v10/any_position_midpoint_and_sd_mean"})
    hits = [
        {"rule": "any_position_midpoint_and_sd_mean", "module": "source_data_v10", "score": 0.95},
        {"rule": "midpoint_sd_mean_in_key_column", "module": "source_data_v10", "score": 0.90},
    ]
    worker.finish(db, _paper(), hits, None)
    assert len(db.inserts) == 1, "only the unconfirmed hit should be inserted"


def test_dedup_no_findings_query_when_no_v10_v12_hits():
    """The findings query is not issued when there are no batch_v10/v12 hits."""
    findings_queries = []

    class SpyDB(_TrackingDB):
        def execute(self, sql, params=None):
            if "from findings f" in sql.strip().lower():
                findings_queries.append(sql)
            return super().execute(sql, params)

    db = SpyDB()
    hit = {"rule": "fixture", "score": 0.97}  # batch_v3 hit
    worker.finish(db, _paper(), [hit], None)
    assert findings_queries == [], "findings query must not fire for non-v10/v12 hits"


def test_dedup_keeps_untouched_asset_on_same_confirmed_paper():
    """A confirmed hit on SourceData_Fig1.xlsx suppresses Fig1 but keeps SourceData_Fig5.xlsx."""
    confirmed = {("batch_v10/any_position_midpoint_and_sd_mean", "SourceData_Fig1.xlsx")}
    db = _TrackingDB(confirmed=confirmed)
    hits = [
        {
            "rule": "any_position_midpoint_and_sd_mean",
            "module": "source_data_v10",
            "book": "SourceData_Fig1.xlsx",
            "score": 0.95,
        },
        {
            "rule": "any_position_midpoint_and_sd_mean",
            "module": "source_data_v10",
            "book": "SourceData_Fig5.xlsx",
            "score": 0.94,
        },
    ]
    worker.finish(db, _paper(), hits, None)
    assert len(db.inserts) == 1
    payload = db.inserts[0][-1]
    obj = payload.obj if hasattr(payload, "obj") else payload
    assert obj["book"] == "SourceData_Fig5.xlsx"


def test_dedup_v12_all_four_rules_suppressed():
    """All four batch_v12 rules are suppressed when confirmed."""
    for rule in visual_forensics_v12.V12_RULES:
        confirmed = f"batch_v12/{rule}"
        db = _TrackingDB(confirmed={confirmed})
        hit = {"rule": rule, "module": "visual_v12", "scanner_name": confirmed, "score": 0.90}
        worker.finish(db, _paper(), [hit], None)
        assert db.inserts == [], f"batch_v12/{rule} confirmed hit must be skipped"
