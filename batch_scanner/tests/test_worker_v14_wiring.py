"""Unit tests for batch_v14 (and audited batch_v11) wiring in worker.py."""

import contextlib
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from batch_scanner import worker
from batch_scanner.detectors import (
    _pdf_safe,
    clinical_omics_registry,
    container_hidden_history,
    cross_modal_closure,
    figure_vs_sourcedata,
    microdata_psychometrics_forensics,
    microscopy_blot_raw_forensics,
    omics_deg_forensics,
    preprint_registry_text_forensics,
    reagent_bio_forensics,
    spectroscopy_forensics,
    vector_plot_forensics,
)


# ---------------------------------------------------------------------------
# 1. scanner_name routing for all batch_v14 and batch_v11 rules
# ---------------------------------------------------------------------------


def test_scanner_name_v14_all_rules():
    assert len(worker.V14_RULES) == 31
    for rule in worker.V14_RULES:
        assert worker.scanner_name({"rule": rule}) == f"batch_v14/{rule}"


def test_scanner_name_v14_via_module_field():
    for mod in worker.V14_MODULES:
        hit = {"rule": "custom_test_rule", "module": mod}
        assert worker.scanner_name(hit) == "batch_v14/custom_test_rule"


def test_scanner_name_v11_all_wired_rules():
    for rule in worker.V11_RULES:
        assert worker.scanner_name({"rule": rule}) == f"batch_v11/{rule}"


def test_scanner_name_v14_does_not_shadow_legacy_versions():
    assert worker.scanner_name({"rule": "dapi_channel_mismatch"}) == "batch_v12/dapi_channel_mismatch"
    assert worker.scanner_name({"rule": "any_position_midpoint_and_sd_mean"}) == "batch_v10/any_position_midpoint_and_sd_mean"
    assert worker.scanner_name({"rule": "fixture"}) == "batch_v3/fixture"


# ---------------------------------------------------------------------------
# 2. v14_rescan mode flags & isolation
# ---------------------------------------------------------------------------


def test_v14_rescan_mode_flags(monkeypatch):
    monkeypatch.setenv("BATCH_SCAN_MODE", "v14_rescan")
    assert worker.v14_rescan_mode()
    assert worker.rescan_mode()
    assert not worker.fast_mode()


def test_v14_rescan_skips_legacy_and_runs_v14(tmp_path: Path, monkeypatch):
    (tmp_path / "article.xml").write_text(
        "<article><body><p>Hello world.</p></body></article>"
    )
    monkeypatch.setenv("BATCH_SCAN_MODE", "v14_rescan")

    legacy_calls = []
    monkeypatch.setattr(worker, "rust", lambda *a, **kw: legacy_calls.append("rust") or [])
    monkeypatch.setattr(
        worker.xml_forensics_v4, "scan_xml", lambda *a, **kw: legacy_calls.append("v4") or []
    )
    monkeypatch.setattr(
        worker.visual_forensics_v12,
        "scan_figure_v12",
        lambda *a, **kw: legacy_calls.append("v12") or [],
    )

    v14_calls = []
    monkeypatch.setattr(
        preprint_registry_text_forensics,
        "scan_paper",
        lambda *a, **kw: v14_calls.append("text") or [
            {
                "rule": "llm_prompt_leakage",
                "module": "text_preprint_v14",
                "tier": "high",
                "score": 0.98,
                "file": "article.xml",
                "evidence": {"phrase": "regenerate response"},
            }
        ],
    )
    monkeypatch.setattr(
        reagent_bio_forensics,
        "scan_paper",
        lambda *a, **kw: v14_calls.append("reagent") or [],
    )
    monkeypatch.setattr(
        microdata_psychometrics_forensics,
        "scan_paper",
        lambda *a, **kw: v14_calls.append("microdata") or [],
    )
    monkeypatch.setattr(
        omics_deg_forensics,
        "scan_paper",
        lambda *a, **kw: v14_calls.append("omics") or [],
    )
    monkeypatch.setattr(
        clinical_omics_registry,
        "scan_xml",
        lambda *a, **kw: v14_calls.append(("carlisle", kw.get("enable_ctgov"), kw.get("enable_geo"))) or [],
    )

    hits = worker.scan(tmp_path)
    assert legacy_calls == []
    assert "text" in v14_calls
    assert "reagent" in v14_calls
    assert "microdata" in v14_calls
    assert "omics" in v14_calls
    # Clinical registry must only run offline Carlisle in worker.py
    assert ("carlisle", False, False) in v14_calls
    assert [h["rule"] for h in hits] == ["llm_prompt_leakage"]


def test_v14_exception_does_not_crash_scan(tmp_path: Path, monkeypatch):
    (tmp_path / "article.xml").write_text("<article/>")
    monkeypatch.setenv("BATCH_SCAN_MODE", "v14_rescan")

    def boom(*a, **kw):
        raise RuntimeError("simulated detector failure")

    monkeypatch.setattr(preprint_registry_text_forensics, "scan_paper", boom)
    monkeypatch.setattr(reagent_bio_forensics, "scan_paper", boom)
    monkeypatch.setattr(microdata_psychometrics_forensics, "scan_paper", boom)
    monkeypatch.setattr(omics_deg_forensics, "scan_paper", boom)
    monkeypatch.setattr(clinical_omics_registry, "scan_xml", boom)
    assert worker.scan(tmp_path) == []


def test_cross_modal_called_with_consort_disabled(tmp_path: Path, monkeypatch):
    doc = pymupdf.open()
    doc.new_page()
    pdf_path = tmp_path / "paper.pdf"
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setenv("BATCH_SCAN_MODE", "v14_rescan")
    monkeypatch.setattr(container_hidden_history, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(spectroscopy_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(microscopy_blot_raw_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(vector_plot_forensics, "scan_paper", lambda *a, **kw: [])
    monkeypatch.setattr(figure_vs_sourcedata, "scan_paper", lambda *a, **kw: [])

    seen_kwargs = []

    def spy_cm(**kw):
        seen_kwargs.append(kw)
        return []

    monkeypatch.setattr(cross_modal_closure, "scan_paper", spy_cm)
    worker.scan(tmp_path)
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["enable_consort"] is False


def test_sha256_dedup_prevents_duplicate_mirror_scanning(tmp_path: Path):
    p1 = tmp_path / "a.xlsx"
    p2 = tmp_path / "b.xlsx"
    p3 = tmp_path / "c.xlsx"
    p1.write_bytes(b"same-payload")
    p2.write_bytes(b"same-payload")
    p3.write_bytes(b"different-payload")
    deduped = worker._dedup_by_sha256([p1, p2, p3])
    assert [p.name for p in deduped] == ["a.xlsx", "c.xlsx"]


# ---------------------------------------------------------------------------
# 3. Confirmed-finding dedup covers batch_v11/ and batch_v14/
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
    def __init__(self, confirmed=()):
        self._confirmed = [
            (item, "") if isinstance(item, str) else item for item in confirmed
        ]
        self.inserts = []

    def execute(self, sql, params=None):
        s = sql.strip().lower()
        if "update grade_s_candidates" in s:
            return _FakeCursor(rowcount=1)
        if "pg_advisory_xact_lock" in s:
            return _FakeCursor()
        if "coalesce(max(id)" in s:
            return _FakeCursor([{"id": 1}])
        if "select id from scanner_hits" in s:
            return _FakeCursor()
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
        "pmcid": "PMC999999",
        "batch_job_id": "job14",
        "claimed_at": "2026-01-01 00:00:00",
        "predicted_grade": "S",
    }


def test_dedup_suppresses_confirmed_v14_and_v11_hits():
    db = _TrackingDB(
        confirmed={
            ("batch_v14/spec_noise_floor_clone", "fig4.xlsx"),
            ("batch_v11/cross_modal_km_closure", "paper.pdf"),
        }
    )
    hits = [
        {"rule": "spec_noise_floor_clone", "module": "spectroscopy_v14", "file": "fig4.xlsx", "score": 0.95},
        {"rule": "cross_modal_km_closure", "module": "cross_modal_v11", "file": "paper.pdf", "score": 0.92},
        {"rule": "spec_noise_floor_clone", "module": "spectroscopy_v14", "file": "fig5.xlsx", "score": 0.95},
    ]
    worker.finish(db, _paper(), hits, None)
    assert len(db.inserts) == 1
    assert db.inserts[0][2] == "batch_v14/spec_noise_floor_clone"


# ---------------------------------------------------------------------------
# 4. _pdf_safe helpers
# ---------------------------------------------------------------------------


def test_pdf_safe_helpers(tmp_path: Path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello PDF")
    _pdf_safe.disable_struct_tree(doc)
    assert _pdf_safe.page_stream_safe(page)
    assert not _pdf_safe.page_stream_safe(page, max_bytes=1)
    doc.close()
    _pdf_safe.shrink_store()
