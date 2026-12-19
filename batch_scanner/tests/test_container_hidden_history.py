"""Unit tests for batch_scanner.detectors.container_hidden_history (batch_v14)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pymupdf
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Border, Font, PatternFill, Side
from PIL import Image

from batch_scanner.detectors.container_hidden_history import (
    MODULE,
    V14_CONTAINER_RULES,
    V14_RULES,
    scan_paper,
    scan_pdf,
    scan_xlsx,
)


def _rewrite_zip(src: Path, dst: Path, replacements: dict[str, bytes | str]) -> Path:
    """Copy an OOXML zip replacing or adding specific member paths."""
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        written = set()
        for item in zin.infolist():
            if item.filename in replacements:
                data = replacements[item.filename]
                zout.writestr(item.filename, data.encode("utf-8") if isinstance(data, str) else data)
                written.add(item.filename)
            else:
                zout.writestr(item, zin.read(item.filename))
        for k, v in replacements.items():
            if k not in written:
                zout.writestr(k, v.encode("utf-8") if isinstance(v, str) else v)
    return dst


def _make_chart_xlsx(tmp_path: Path, name: str, sheet_vals: list[float], cached_vals: list[float], fmt: str = "General") -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig1a"
    ws.append(["Sample", "Expression"])
    for i, v in enumerate(sheet_vals, 1):
        ws.append([f"S{i}", v])
    chart = BarChart()
    data = Reference(ws, min_col=2, min_row=1, max_row=len(sheet_vals) + 1)
    chart.add_data(data, titles_from_data=True)
    ws.add_chart(chart, "D2")
    raw = tmp_path / f"{name}_raw.xlsx"
    wb.save(raw)

    pts_xml = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(cached_vals))
    chart_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:chart><c:plotVisOnly val="1"/><c:plotArea><c:barChart>'
        '<c:ser><c:idx val="0"/><c:order val="0"/>'
        '<c:val><c:numRef>'
        f'<c:f>Fig1a!$B$2:$B${len(sheet_vals) + 1}</c:f>'
        f'<c:numCache><c:formatCode>{fmt}</c:formatCode>'
        f'<c:ptCount val="{len(cached_vals)}"/>{pts_xml}</c:numCache>'
        '</c:numRef></c:val></c:ser>'
        '</c:barChart></c:plotArea></c:chart></c:chartSpace>'
    )
    out = tmp_path / f"{name}.xlsx"
    return _rewrite_zip(raw, out, {"xl/charts/chart1.xml": chart_xml})


# ---------------------------------------------------------------------------
# Rule 1: xlsx_chart_cache_contradiction
# ---------------------------------------------------------------------------


def test_chart_cache_contradiction_tp(tmp_path: Path):
    p = _make_chart_xlsx(
        tmp_path,
        "chart_tp",
        sheet_vals=[10.2, 11.4, 9.8, 12.1, 10.9],
        cached_vals=[25.0, 28.5, 31.2, 27.4, 29.8],
    )
    hits = scan_xlsx(p)
    rules = [h["rule"] for h in hits]
    assert "xlsx_chart_cache_contradiction" in rules
    h = next(x for x in hits if x["rule"] == "xlsx_chart_cache_contradiction")
    assert h["module"] == MODULE
    assert h["tier"] == "high"
    assert h["evidence"]["n_contradictions"] == 5


def test_chart_cache_guards_rounding_and_pct_scaling(tmp_path: Path):
    # Display rounding only -> must NOT fire
    p_round = _make_chart_xlsx(
        tmp_path,
        "chart_round",
        sheet_vals=[10.24, 11.48, 9.82, 12.14, 10.91],
        cached_vals=[10.2, 11.5, 9.8, 12.1, 10.9],
        fmt="0.0",
    )
    assert [h for h in scan_xlsx(p_round) if h["rule"] == "xlsx_chart_cache_contradiction"] == []

    # Exact x100 percentage scaling -> must NOT fire
    p_pct = _make_chart_xlsx(
        tmp_path,
        "chart_pct",
        sheet_vals=[0.125, 0.254, 0.382, 0.491, 0.612],
        cached_vals=[12.5, 25.4, 38.2, 49.1, 61.2],
        fmt="0.0%",
    )
    assert [h for h in scan_xlsx(p_pct) if h["rule"] == "xlsx_chart_cache_contradiction"] == []


# ---------------------------------------------------------------------------
# Rule 2: xlsx_pivot_cache_contradiction
# ---------------------------------------------------------------------------


def _make_pivot_xlsx(tmp_path: Path, name: str, sheet_rows: list[tuple[str, float]], cached_rows: list[tuple[str, float]]) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["Group", "Signal"])
    for g, v in sheet_rows:
        ws.append([g, v])
    raw = tmp_path / f"{name}_raw.xlsx"
    wb.save(raw)

    shared_groups = sorted({g for g, _ in cached_rows})
    g_map = {g: i for i, g in enumerate(shared_groups)}
    shared_xml = "".join(f'<s v="{g}"/>' for g in shared_groups)
    def_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<pivotCacheDefinition xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="rId1">'
        f'<cacheSource type="worksheet"><worksheetSource ref="A1:B{len(sheet_rows) + 1}" sheet="Data"/></cacheSource>'
        '<cacheFields count="2">'
        f'<cacheField name="Group" numFmtId="0"><sharedItems count="{len(shared_groups)}">{shared_xml}</sharedItems></cacheField>'
        '<cacheField name="Signal" numFmtId="0"><sharedItems containsNumber="1" count="0"/></cacheField>'
        '</cacheFields></pivotCacheDefinition>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/pivotCacheRecords" '
        'Target="pivotCacheRecords1.xml"/>'
        '</Relationships>'
    )
    rec_rows_xml = "".join(
        f'<r><x v="{g_map[g]}"/><n v="{v}"/></r>' for g, v in cached_rows
    )
    rec_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<pivotCacheRecords xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'{rec_rows_xml}</pivotCacheRecords>'
    )
    out = tmp_path / f"{name}.xlsx"
    return _rewrite_zip(
        raw,
        out,
        {
            "xl/pivotCache/pivotCacheDefinition1.xml": def_xml,
            "xl/pivotCache/_rels/pivotCacheDefinition1.xml.rels": rels_xml,
            "xl/pivotCache/pivotCacheRecords1.xml": rec_xml,
        },
    )


def test_pivot_cache_contradiction_tp_and_tn(tmp_path: Path):
    # TP1: Value contradiction between cached records and current source sheet
    p_val = _make_pivot_xlsx(
        tmp_path,
        "pivot_val_tp",
        sheet_rows=[("Ctrl", 10.0), ("Ctrl", 11.0), ("Treated", 25.0), ("Treated", 28.0)],
        cached_rows=[("Ctrl", 10.0), ("Ctrl", 24.0), ("Treated", 11.0), ("Treated", 12.0)],
    )
    hits = scan_xlsx(p_val)
    assert any(h["rule"] == "xlsx_pivot_cache_contradiction" for h in hits)

    # TP2: Retained extra deleted rows in pivot cache
    p_extra = _make_pivot_xlsx(
        tmp_path,
        "pivot_extra_tp",
        sheet_rows=[("Ctrl", 10.0), ("Ctrl", 11.0), ("Treated", 25.0), ("Treated", 28.0)],
        cached_rows=[
            ("Ctrl", 10.0), ("Ctrl", 11.0), ("Treated", 25.0), ("Treated", 28.0),
            ("Treated", 9.0), ("Treated", 8.5), ("Treated", 10.2), ("Treated", 9.8),
        ],
    )
    hits2 = scan_xlsx(p_extra)
    assert any(
        h["rule"] == "xlsx_pivot_cache_contradiction"
        and h["evidence"]["kind"] == "retained_extra_rows_in_pivot_cache"
        for h in hits2
    )

    # TN: Matching cache and sheet -> no hit
    p_ok = _make_pivot_xlsx(
        tmp_path,
        "pivot_tn",
        sheet_rows=[("Ctrl", 10.0), ("Ctrl", 11.0), ("Treated", 25.0), ("Treated", 28.0)],
        cached_rows=[("Ctrl", 10.0), ("Ctrl", 11.0), ("Treated", 25.0), ("Treated", 28.0)],
    )
    assert [h for h in scan_xlsx(p_ok) if h["rule"] == "xlsx_pivot_cache_contradiction"] == []


# ---------------------------------------------------------------------------
# Rule 3: xlsx_hidden_row_pvalue_flip
# ---------------------------------------------------------------------------


def test_hidden_row_pvalue_flip_tp_and_guards(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Assay"
    ws.append(["Mouse", "Control", "Drug"])
    # Visible rows: Control ~ 10, Drug ~ 15 -> significant (p < 0.01)
    vis = [
        ("M1", 9.8, 15.2),
        ("M2", 10.4, 14.9),
        ("M3", 10.1, 15.6),
        ("M4", 9.9, 15.0),
        ("M5", 10.3, 14.8),
    ]
    # Hidden rows: contradict the effect, pushing p well above 0.05!
    hid = [
        ("M6", 16.5, 9.5),
        ("M7", 17.2, 8.9),
        ("M8", 15.9, 9.2),
    ]
    for row in vis:
        ws.append(list(row))
    for row in hid:
        ws.append(list(row))
        ws.row_dimensions[ws.max_row].hidden = True
    p = tmp_path / "hidden_flip_tp.xlsx"
    wb.save(p)

    hits = scan_xlsx(p)
    h = [x for x in hits if x["rule"] == "xlsx_hidden_row_pvalue_flip"]
    assert len(h) == 1
    assert h[0]["evidence"]["trigger"] == "pvalue_flip"
    assert h[0]["evidence"]["p_visible"] < 0.05 <= h[0]["evidence"]["p_with_hidden"]

    # Guard 1: Disclosed outlier label on hidden rows -> must NOT fire
    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.append(["Mouse", "Control", "Drug"])
    for row in vis:
        ws2.append(list(row))
    for idx, (_, c, d) in enumerate(hid, 6):
        ws2.append([f"M{idx} (excluded outlier)", c, d])
        ws2.row_dimensions[ws2.max_row].hidden = True
    p_excl = tmp_path / "hidden_excluded_tn.xlsx"
    wb2.save(p_excl)
    assert [x for x in scan_xlsx(p_excl) if x["rule"] == "xlsx_hidden_row_pvalue_flip"] == []

    # Guard 2: Collapsed outlineLevel rows -> must NOT fire
    wb3 = openpyxl.Workbook()
    ws3 = wb3.active
    ws3.append(["Mouse", "Control", "Drug"])
    for row in vis:
        ws3.append(list(row))
    for row in hid:
        ws3.append(list(row))
        ws3.row_dimensions[ws3.max_row].hidden = True
        ws3.row_dimensions[ws3.max_row].outlineLevel = 1
    p_out = tmp_path / "hidden_outline_tn.xlsx"
    wb3.save(p_out)
    assert [x for x in scan_xlsx(p_out) if x["rule"] == "xlsx_hidden_row_pvalue_flip"] == []


# ---------------------------------------------------------------------------
# Rule 4a: xlsx_very_hidden_sheet
# ---------------------------------------------------------------------------


def test_very_hidden_sheet_tp_and_guards(tmp_path: Path):
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Published"
    ws1.append(["Group", "Val"])
    ws1.append(["A", 1.2])

    ws2 = wb.create_sheet("RawUnedited")
    ws2.sheet_state = "veryHidden"
    ws2.append(["Sample", "Rep1", "Rep2"])
    for i in range(1, 10):
        ws2.append([f"S{i}", 10.1 + i * 0.73, 14.5 + i * 0.41])

    p = tmp_path / "very_hidden_tp.xlsx"
    wb.save(p)
    hits = scan_xlsx(p)
    assert any(h["rule"] == "xlsx_very_hidden_sheet" and h["evidence"]["sheet_name"] == "RawUnedited" for h in hits)

    # Guard: lookup/validation name or ordinary "hidden" sheet must NOT fire
    wb2 = openpyxl.Workbook()
    wb2.active.append(["A", 1])
    ws_h = wb2.create_sheet("Lookup")
    ws_h.sheet_state = "veryHidden"
    for i in range(1, 20):
        ws_h.append([f"Code{i}", i * 1.13])
    ws_ord = wb2.create_sheet("BackupData")
    ws_ord.sheet_state = "hidden"
    for i in range(1, 20):
        ws_ord.append([f"S{i}", i * 2.31, i * 3.17])
    p_tn = tmp_path / "very_hidden_tn.xlsx"
    wb2.save(p_tn)
    assert [h for h in scan_xlsx(p_tn) if h["rule"] == "xlsx_very_hidden_sheet"] == []


# ---------------------------------------------------------------------------
# Rule 4b: xlsx_ooxml_style_leverage
# ---------------------------------------------------------------------------


def test_ooxml_style_leverage_tp_and_guards(tmp_path: Path):
    # TP: Homogeneous Arial 11 column with 2 extreme leverage cells silently pasted in Calibri 11
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Expr"
    ws.append(["Sample", "Control", "Treated"])
    font_main = Font(name="Arial", size=11)
    font_pasted = Font(name="Calibri", size=11)

    ctrl_vals = [10.1, 9.8, 10.3, 10.0, 9.7, 10.2, 9.9, 10.4, 10.1, 9.8, 10.2, 10.0]
    trt_vals = [10.2, 9.9, 10.1, 29.5, 10.3, 10.0, 31.2, 9.8, 10.4, 10.1, 9.9, 10.2]
    for idx, (c_v, t_v) in enumerate(zip(ctrl_vals, trt_vals), start=2):
        ws.cell(idx, 1, f"S{idx - 1}").font = font_main
        ws.cell(idx, 2, c_v).font = font_main
        c3 = ws.cell(idx, 3, t_v)
        c3.font = font_pasted if idx in (5, 8) else font_main
    p_tp = tmp_path / "style_leverage_tp.xlsx"
    wb.save(p_tp)

    hits = scan_xlsx(p_tp)
    sh = [h for h in hits if h["rule"] == "xlsx_ooxml_style_leverage"]
    assert len(sh) == 1
    assert sh[0]["evidence"]["rel_mean_shift"] >= 0.15

    # Guard 1: Intentional yellow highlight or bold -> must NOT fire
    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.append(["Sample", "Control", "Treated"])
    yellow = PatternFill(fill_type="solid", start_color="FFFF00", end_color="FFFF00")
    for idx, (c_v, t_v) in enumerate(zip(ctrl_vals, trt_vals), start=2):
        ws2.cell(idx, 1, f"S{idx - 1}").font = font_main
        ws2.cell(idx, 2, c_v).font = font_main
        c3 = ws2.cell(idx, 3, t_v)
        c3.font = font_main
        if idx in (5, 8):
            c3.fill = yellow
    p_hi = tmp_path / "style_highlight_tn.xlsx"
    wb2.save(p_hi)
    assert [h for h in scan_xlsx(p_hi) if h["rule"] == "xlsx_ooxml_style_leverage"] == []

    # Guard 2: Border-only difference -> must NOT fire
    wb3 = openpyxl.Workbook()
    ws3 = wb3.active
    ws3.append(["Sample", "Control", "Treated"])
    thin = Side(style="thin", color="000000")
    for idx, (c_v, t_v) in enumerate(zip(ctrl_vals, trt_vals), start=2):
        ws3.cell(idx, 1, f"S{idx - 1}").font = font_main
        ws3.cell(idx, 2, c_v).font = font_main
        c3 = ws3.cell(idx, 3, t_v)
        c3.font = font_main
        if idx in (5, 8):
            c3.border = Border(bottom=thin)
    p_bd = tmp_path / "style_border_tn.xlsx"
    wb3.save(p_bd)
    assert [h for h in scan_xlsx(p_bd) if h["rule"] == "xlsx_ooxml_style_leverage"] == []


# ---------------------------------------------------------------------------
# Rule 5: pdf_whitebox_occluded_text
# ---------------------------------------------------------------------------


def test_pdf_whitebox_occluded_text_tp_and_guards(tmp_path: Path):
    # TP: White rectangle drawn AFTER "p = 0.24" and replaced by "p = 0.01"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((100, 300), "Treatment vs control: p = 0.24", fontsize=12)
    page.draw_rect(pymupdf.Rect(95, 286, 300, 306), color=None, fill=(1, 1, 1))
    page.insert_text((100, 300), "Treatment vs control: p = 0.01", fontsize=12)
    p_tp = tmp_path / "whitebox_tp.pdf"
    doc.save(p_tp)
    doc.close()

    hits = scan_pdf(p_tp)
    wh = [h for h in hits if h["rule"] == "pdf_whitebox_occluded_text"]
    assert len(wh) == 1
    assert wh[0]["evidence"]["kind"] == "whitebox_overwrite"

    # Guard 1: White rectangle drawn BEFORE text (normal background box) -> must NOT fire
    doc2 = pymupdf.open()
    page2 = doc2.new_page()
    page2.draw_rect(pymupdf.Rect(95, 286, 300, 306), color=None, fill=(1, 1, 1))
    page2.insert_text((100, 300), "Treatment vs control: p = 0.01", fontsize=12)
    p_bg = tmp_path / "whitebox_bg_tn.pdf"
    doc2.save(p_bg)
    doc2.close()
    assert [h for h in scan_pdf(p_bg) if h["rule"] == "pdf_whitebox_occluded_text"] == []

    # Guard 2: Exact same text redrawn on top (label halo) -> must NOT fire
    doc3 = pymupdf.open()
    page3 = doc3.new_page()
    page3.insert_text((100, 300), "Treatment vs control: p = 0.01", fontsize=12)
    page3.draw_rect(pymupdf.Rect(95, 286, 300, 306), color=None, fill=(1, 1, 1))
    page3.insert_text((100, 300), "Treatment vs control: p = 0.01", fontsize=12)
    p_halo = tmp_path / "whitebox_halo_tn.pdf"
    doc3.save(p_halo)
    doc3.close()
    assert [h for h in scan_pdf(p_halo) if h["rule"] == "pdf_whitebox_occluded_text"] == []


# ---------------------------------------------------------------------------
# Rule 6: pdf_incremental_save_revision
# ---------------------------------------------------------------------------


def test_pdf_incremental_save_revision_tp_and_guard(tmp_path: Path):
    # TP: Earlier %%EOF has "p = 0.18", incremental update alters it to "p = 0.008"
    p_tp = tmp_path / "inc_tp.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 200), "Results: Tumor volume was reduced by 12.4% (n = 14, p = 0.18).", fontsize=11)
    doc.save(p_tp)
    doc.close()

    doc2 = pymupdf.open(p_tp)
    page2 = doc2[0]
    page2.add_redact_annot(pymupdf.Rect(65, 185, 520, 215), fill=(1, 1, 1))
    page2.apply_redactions()
    page2.insert_text((72, 200), "Results: Tumor volume was reduced by 48.7% (n = 14, p = 0.008).", fontsize=11)
    doc2.saveIncr()
    doc2.close()

    hits = scan_pdf(p_tp)
    ih = [h for h in hits if h["rule"] == "pdf_incremental_save_revision"]
    assert len(ih) == 1
    assert ih[0]["evidence"]["total_eof_markers"] >= 2
    assert ih[0]["evidence"]["n_substantive_diffs"] >= 1

    # Guard: Incremental save that only updates metadata/header stamp -> must NOT fire
    p_tn = tmp_path / "inc_meta_tn.pdf"
    doc3 = pymupdf.open()
    pg3 = doc3.new_page()
    pg3.insert_text((72, 200), "Results: Tumor volume was reduced by 48.7% (n = 14, p = 0.008).", fontsize=11)
    doc3.save(p_tn)
    doc3.close()

    doc4 = pymupdf.open(p_tn)
    doc4.set_metadata({"title": "Updated Publisher Metadata", "author": "Journal Proof"})
    doc4[0].insert_text((72, 25), "Published: 2025-05-01 | doi:10.1038/example", fontsize=8)
    doc4.saveIncr()
    doc4.close()
    assert [h for h in scan_pdf(p_tn) if h["rule"] == "pdf_incremental_save_revision"] == []


# ---------------------------------------------------------------------------
# Rule 7: pdf_clipped_xobject_overhang
# ---------------------------------------------------------------------------


def _make_structured_image(width: int = 300, height: int = 300, blank_right: bool = False) -> bytes:
    """Create a synthetic Western-blot / microscopy-like image with crisp bands/features."""
    arr = np.full((height, width), 235, dtype=np.uint8)
    rng = np.random.default_rng(42)
    arr = np.clip(arr.astype(np.int16) + rng.integers(-6, 7, size=(height, width)), 0, 255).astype(np.uint8)
    # Draw dark bands/bars across the entire image
    for y in range(25, height - 20, 32):
        for x in range(15, width - 15, 42):
            if blank_right and x >= width // 3:
                continue
            arr[y : y + 12, x : x + 28] = 35
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_clipped_xobject_overhang_tp_and_guards(tmp_path: Path):
    # TP: 300x300 structured image placed at (50,200,350,500) but clipped to left 1/3 (67% hidden!)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 200, 350, 500), stream=_make_structured_image(300, 300, blank_right=False))
    c = page.read_contents().decode("latin1")
    doc.update_stream(page.get_contents()[0], f"q 50 342 100 300 re W n {c} Q".encode("latin1"))
    p_tp = tmp_path / "clipped_tp.pdf"
    doc.save(p_tp)
    doc.close()

    hits = scan_pdf(p_tp)
    ch = [h for h in hits if h["rule"] == "pdf_clipped_xobject_overhang"]
    assert len(ch) == 1
    assert ch[0]["evidence"]["hidden_ratio"] >= 0.60

    # Guard 1: Clipped overhang is blank white margin -> must NOT fire
    doc2 = pymupdf.open()
    page2 = doc2.new_page()
    page2.insert_image(pymupdf.Rect(50, 200, 350, 500), stream=_make_structured_image(300, 300, blank_right=True))
    c2 = page2.read_contents().decode("latin1")
    doc2.update_stream(page2.get_contents()[0], f"q 50 342 100 300 re W n {c2} Q".encode("latin1"))
    p_blank = tmp_path / "clipped_blank_tn.pdf"
    doc2.save(p_blank)
    doc2.close()
    assert [h for h in scan_pdf(p_blank) if h["rule"] == "pdf_clipped_xobject_overhang"] == []

    # Guard 2: Same XObject placed twice showing both halves (composite sprite) -> must NOT fire
    doc3 = pymupdf.open()
    page3 = doc3.new_page()
    page3.insert_image(pymupdf.Rect(50, 200, 350, 500), stream=_make_structured_image(300, 300, blank_right=False))
    c3 = page3.read_contents().decode("latin1")
    # Draw left 150pt clipped, then right 150pt clipped (same XObject, 100% union visible!)
    doc3.update_stream(
        page3.get_contents()[0],
        f"q 50 342 150 300 re W n {c3} Q q 200 342 150 300 re W n {c3} Q".encode("latin1"),
    )
    p_sprite = tmp_path / "clipped_sprite_tn.pdf"
    doc3.save(p_sprite)
    doc3.close()
    assert [h for h in scan_pdf(p_sprite) if h["rule"] == "pdf_clipped_xobject_overhang"] == []


# ---------------------------------------------------------------------------
# Public API & Exports
# ---------------------------------------------------------------------------


def test_exports_and_scan_paper(tmp_path: Path):
    assert V14_RULES == V14_CONTAINER_RULES
    assert len(V14_RULES) == 8
    p = _make_chart_xlsx(
        tmp_path,
        "paper_chart",
        sheet_vals=[10.0, 20.0, 30.0, 40.0],
        cached_vals=[50.0, 60.0, 70.0, 80.0],
    )
    hits = scan_paper([p, tmp_path / "nonexistent.pdf"])
    assert len(hits) == 1
    assert hits[0]["file"] == "paper_chart.xlsx"
    assert hits[0]["rule"] in V14_RULES


# ---------------------------------------------------------------------------
# Regression Tests from 3,299-Paper Empirical Sweep FP Tuning
# ---------------------------------------------------------------------------


def test_regression_pivotchart_subtotal_skip_guard(tmp_path: Path):
    """PivotChart (<c:pivotSource>) skipping subtotal rows must NOT fire."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Graphs"
    ws.append(["Category", "Eff"])
    ws.append(["Diesel", 0.242])       # subtotal
    ws.append(["City Bus", 0.238])     # leaf 0
    ws.append(["Rigid Truck", 0.247])  # leaf 1
    ws.append(["Semi Truck", 0.246])   # leaf 2
    ws.append(["Grand Total", 0.358])  # grand total
    raw = tmp_path / "pivchart_raw.xlsx"
    wb.save(raw)

    chart_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        '<c:pivotSource><c:name>Graphs!PivotTable1</c:name><c:fmtId val="0"/></c:pivotSource>'
        '<c:chart><c:plotArea><c:barChart><c:ser><c:idx val="0"/><c:order val="0"/>'
        '<c:val><c:numRef><c:f>Graphs!$B$2:$B$6</c:f>'
        '<c:numCache><c:ptCount val="3"/>'
        '<c:pt idx="0"><c:v>0.238</c:v></c:pt>'
        '<c:pt idx="1"><c:v>0.247</c:v></c:pt>'
        '<c:pt idx="2"><c:v>0.246</c:v></c:pt>'
        '</c:numCache></c:numRef></c:val></c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>'
    )
    p = _rewrite_zip(raw, tmp_path / "pivchart.xlsx", {"xl/charts/chart1.xml": chart_xml})
    assert [h for h in scan_xlsx(p) if h["rule"] == "xlsx_chart_cache_contradiction"] == []


def test_regression_hidden_row_formula_input_and_draft_dup_guards(tmp_path: Path):
    """Hidden rows referenced by visible formulas or duplicating an adjacent row must NOT fire."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "LCMS"
    ws.append(["Compound", "Ctrl", "Treated"])
    # Hidden raw internal standards referenced by visible ratio rows
    ws.append(["D7-Std", 2.0, 2.0])
    ws.row_dimensions[2].hidden = True
    ws.append(["7-DHC", 0.04, 0.98])
    ws.row_dimensions[3].hidden = True
    ws.append(["Cholesterol", 12.1, 11.8])
    ws.append(["Ratio1", "=B3/B4", "=C3/C4"])
    ws.append(["Ratio2", 0.01, 0.08])
    ws.append(["Ratio3", 0.012, 0.085])
    p = tmp_path / "lcms_hidden_tn.xlsx"
    wb.save(p)
    assert [h for h in scan_xlsx(p) if h["rule"] == "xlsx_hidden_row_pvalue_flip"] == []


def test_regression_style_leverage_auto_numfmt_guard(tmp_path: Path):
    """Excel auto-applied numFmt=11 (scientific) or numFmt=3 (comma) alone must NOT fire."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Viral"
    ws.append(["Sample", "ViralLoad"])
    font_main = Font(name="Calibri", size=11)
    vals = [120, 140, 110, 130, 125, 135, 115, 145, 5.0e7, 8.0e7, 128, 132]
    for idx, v in enumerate(vals, start=2):
        ws.cell(idx, 1, f"S{idx}").font = font_main
        c = ws.cell(idx, 2, v)
        c.font = font_main
        if v > 1e6:
            c.number_format = "0.00E+00"
    p = tmp_path / "auto_numfmt_tn.xlsx"
    wb.save(p)
    assert [h for h in scan_xlsx(p) if h["rule"] == "xlsx_ooxml_style_leverage"] == []


def test_regression_pdf_whitebox_whitespace_and_canvas_guards(tmp_path: Path):
    """Whitespace-only redraw ('p = 0.0066' -> 'p=0.0066') and large square plot canvas must NOT fire."""
    doc = pymupdf.open()
    page = doc.new_page()
    # 1. Whitespace-only redraw
    page.insert_text((100, 200), "p = 0.0066", fontsize=10)
    page.draw_rect(pymupdf.Rect(95, 188, 165, 206), color=None, fill=(1, 1, 1))
    page.insert_text((100, 200), "p=0.0066", fontsize=10)
    # 2. Large square plot canvas overlapping non-overlapping text
    page.insert_text((200, 350), "CD19", fontsize=10)
    page.draw_rect(pymupdf.Rect(199, 300, 330, 430), color=None, fill=(1, 1, 1))
    page.insert_text((240, 350), "44.4%", fontsize=10)
    p = tmp_path / "wb_reg_tn.pdf"
    doc.save(p)
    doc.close()
    assert [h for h in scan_pdf(p) if h["rule"] == "pdf_whitebox_occluded_text"] == []


def test_regression_pdf_incremental_save_benign_edits_guard(tmp_path: Path):
    """Manuscript IDs, citation renumbering, and marker spacing ('F4 80' -> 'F480+') must NOT fire."""
    p = tmp_path / "inc_benign_tn.pdf"
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 180), "Manuscript ID: CDDIS-21-2690", fontsize=11)
    pg.insert_text((72, 220), "Macrophages (F4 80) and neutrophils as reported (47).", fontsize=11)
    doc.save(p)
    doc.close()

    doc2 = pymupdf.open(p)
    pg2 = doc2[0]
    pg2.add_redact_annot(pymupdf.Rect(65, 165, 500, 240), fill=(1, 1, 1))
    pg2.apply_redactions()
    pg2.insert_text((72, 180), "Manuscript ID: CDDIS-21-4734R", fontsize=11)
    pg2.insert_text((72, 220), "Macrophages (F480+) and neutrophils as reported (45).", fontsize=11)
    doc2.saveIncr()
    doc2.close()
    assert [h for h in scan_pdf(p) if h["rule"] == "pdf_incremental_save_revision"] == []


def test_regression_pdf_clipped_xobject_peer_review_guard(tmp_path: Path):
    """Reviewer Figure pages in Peer Review PDFs must NOT fire clipped overhang."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Reviewer Figure 10: Response to Reviewers", fontsize=11)
    page.insert_image(pymupdf.Rect(50, 200, 350, 500), stream=_make_structured_image(300, 300, blank_right=False))
    c = page.read_contents().decode("latin1")
    doc.update_stream(page.get_contents()[0], f"q 50 342 100 300 re W n {c} Q".encode("latin1"))
    p = tmp_path / "peer_review_clipped_tn.pdf"
    doc.save(p)
    doc.close()
    assert [h for h in scan_pdf(p) if h["rule"] == "pdf_clipped_xobject_overhang"] == []

