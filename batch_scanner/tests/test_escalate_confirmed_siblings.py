"""Unit tests for Positive-Hit Sibling Escalation (scripts/escalate_confirmed_siblings.py)."""

from __future__ import annotations

import zipfile
from pathlib import Path

from scripts import audit_queue_cli as qcli
from scripts import escalate_confirmed_siblings as esc


def _write_xlsx_with_core(path: Path, creator: str, last_modified_by: str, modified: str) -> None:
    core_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/">
  <dc:creator>{creator}</dc:creator>
  <cp:lastModifiedBy>{last_modified_by}</cp:lastModifiedBy>
  <dcterms:modified>{modified}</dcterms:modified>
</cp:coreProperties>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("docProps/core.xml", core_xml)


def test_already_covered_vs_untouched_sibling():
    findings = [
        {
            "id": 10459,
            "title": "Exact shifted copy in MOESM3 Sheet1 for Fig. 2",
            "summary": "In 41565_2021_986_MOESM3_ESM.xlsx (Sheet1), Block 4 duplicates Block 1.",
            "effective_severity": "critical",
            "effective_verdict": "confirmed",
            "evidence_json": {"sheet": "Sheet1", "asset": "41565_2021_986_MOESM3_ESM.xlsx"},
        }
    ]
    cov = esc.extract_existing_coverage(findings)

    # Same workbook + same sheet -> already covered
    same = {"asset": "pub0-41565_2021_986_MOESM3_ESM.xlsx", "a": ["Sheet1", 1, 10]}
    assert esc.is_hit_already_covered(same, cov) is True

    # Same workbook + untouched sheet -> NOT covered (keep!)
    new_sheet = {"asset": "pub0-41565_2021_986_MOESM3_ESM.xlsx", "a": ["Fig 2d", 1, 10]}
    assert esc.is_hit_already_covered(new_sheet, cov) is False

    # Completely untouched sibling workbook -> NOT covered (keep!)
    new_book = {"asset": "pub1-41565_2021_986_MOESM7_ESM.xlsx", "a": ["Sheet1", 1, 10]}
    assert esc.is_hit_already_covered(new_book, cov) is False


def test_ooxml_provenance_confirmed_editor_and_outlier(tmp_path: Path):
    f1 = tmp_path / "pub0-41586_2024_MOESM3_ESM.xlsx"
    f2 = tmp_path / "pub1-41586_2024_MOESM4_ESM.xlsx"
    f3 = tmp_path / "pub2-41586_2024_MOESM5_ESM.xlsx"
    f4 = tmp_path / "pub3-41586_2024_MOESM6_ESM.xlsx"
    f5 = tmp_path / "pub4-41586_2024_MOESM7_ESM.xlsx"

    _write_xlsx_with_core(f1, "Alice", "Alice", "2024-01-10T10:00:00Z")
    _write_xlsx_with_core(f2, "Bob", "Bob", "2024-01-10T11:00:00Z")
    _write_xlsx_with_core(f3, "Bob", "Bob", "2024-01-10T12:00:00Z")
    _write_xlsx_with_core(f4, "Bob", "Bob", "2024-01-10T13:00:00Z")
    _write_xlsx_with_core(f5, "Alice", "Alice", "2024-01-11T09:00:00Z")

    cov = esc.extract_existing_coverage(
        [{"id": 999, "title": "MOESM3 anomaly", "summary": "", "evidence_json": {}}]
    )
    prov = esc.inspect_ooxml_provenance([f1, f2, f3, f4, f5], cov)

    assert prov[f5.name]["matches_confirmed_editor"] is True
    assert prov[f5.name]["is_editor_outlier"] is True
    assert prov[f2.name]["matches_confirmed_editor"] is False
    assert prov[f2.name]["is_editor_outlier"] is False


def test_jargon_lint_blocks_sibling_escalation():
    errs = qcli.lint_copy({"summary": "Detected via sibling_escalation sweep."})
    assert any("jargon" in e.lower() for e in errs)
