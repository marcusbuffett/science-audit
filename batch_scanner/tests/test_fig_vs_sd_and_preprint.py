"""Unit tests for:
1. figure_vs_sourcedata.py surgical FP fixes:
   - Fix #1: Vertically stacked multi-panel Excel Source Data splitting
   - Fix #2: Significance-bracket vertical leg rejection during error-bar pairing
2. scripts/run_v14_preprint_sweep.py scaling & verification upgrades:
   - Year/quarter/month date-window sharding + local JSONL shard caching
   - Optional Europe PMC full-text preprint XML Methods/Results N & p-value diff confirmation
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import openpyxl
import pymupdf
import pytest

from batch_scanner.detectors import figure_vs_sourcedata as fvs
from scripts import run_v14_preprint_sweep as sweep


# ---------------------------------------------------------------------------
# Helpers for synthetic PDFs & JATS XMLs
# ---------------------------------------------------------------------------


def _build_bar_pdf_with_custom_brackets(
    pdf_path: Path,
    *,
    fig_caption: str = "Fig. 6 | Synthetic bracket-leg repro.",
    panel_letter: str = "e",
    ticks: list[float] = (0, 25, 50, 75, 100, 125),
    log_scale: bool = False,
    group_labels: list[str] = ("PBS", "C-dots-PS", "C-dots-NaBH4-HNO3", "C-dots"),
    bar_heights: list[float] = (50.0, 42.0, 24.0, 18.0),
    error_bars: list[float | None] | None = None,
    scatter_dots: list[list[tuple[float, float]]] | None = None,
    # Each bracket: (ia, ib, label, bridge_y_data, leg_a_bottom_y_data, leg_b_bottom_y_data)
    custom_brackets: list[tuple[int, int, str, float, float, float]] | None = None,
    # Split half-bridge bracket: (ia, ib, label, bridge_y_data, leg_a_bottom_y_data, leg_b_bottom_y_data)
    split_brackets: list[tuple[int, int, str, float, float, float]] | None = None,
) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    shape = page.new_shape()

    spine_x = 120.0
    x_end = 420.0
    y_top = 120.0
    y_bot = 320.0

    t_vals = list(ticks)
    if log_scale:
        f_min = math.log10(min(t_vals))
        f_max = math.log10(max(t_vals))

        def val_to_y(v: float) -> float:
            return y_bot - (math.log10(v) - f_min) / (f_max - f_min) * (y_bot - y_top)
    else:
        v_min = min(t_vals)
        v_max = max(t_vals)

        def val_to_y(v: float) -> float:
            return y_bot - (v - v_min) / (v_max - v_min) * (y_bot - y_top)

    y_zero = val_to_y(0.0) if (not log_scale and min(t_vals) <= 0 <= max(t_vals)) else y_bot

    page.insert_text((spine_x - 38.0, y_top - 22.0), panel_letter, fontsize=11.0, fontname="hebo")
    shape.draw_line((spine_x, y_top), (spine_x, y_bot))
    shape.finish(color=(0, 0, 0), width=1.0, closePath=False)
    shape.draw_line((spine_x, y_zero), (x_end, y_zero))
    shape.finish(color=(0, 0, 0), width=1.0, closePath=False)

    for tv in t_vals:
        yt = val_to_y(tv)
        shape.draw_line((spine_x - 4.0, yt), (spine_x, yt))
        shape.finish(color=(0, 0, 0), width=0.8, closePath=False)
        lbl = f"{int(tv)}" if tv == int(tv) else f"{tv:g}"
        w_est = len(lbl) * 4.2
        page.insert_text((spine_x - 8.0 - w_est, yt + 2.5), lbl, fontsize=7.5, fontname="helv")

    n_g = len(group_labels)
    spacing = (x_end - spine_x - 30.0) / max(n_g, 1)
    bar_w = min(28.0, 0.52 * spacing)
    centers = [spine_x + 25.0 + (i + 0.5) * spacing for i in range(n_g)]

    for i, (cx, bh, glbl) in enumerate(zip(centers, bar_heights, group_labels)):
        yb = val_to_y(bh)
        rect = pymupdf.Rect(cx - bar_w / 2.0, min(yb, y_zero), cx + bar_w / 2.0, max(yb, y_zero))
        shape.draw_rect(rect)
        shape.finish(color=(0, 0, 0), fill=(0.45, 0.65, 0.85), width=0.8)

        lw = len(glbl) * 3.8
        page.insert_text((cx - lw / 2.0, y_zero + 14.0), glbl, fontsize=7.0, fontname="helv")

        if error_bars is not None and i < len(error_bars) and error_bars[i] is not None and error_bars[i] > 0:
            eb = float(error_bars[i])
            y_hi = val_to_y(bh + eb)
            y_lo = val_to_y(bh - eb) if not log_scale else yb
            shape.draw_line((cx, y_hi), (cx, y_lo))
            shape.finish(color=(0, 0, 0), width=0.9, closePath=False)
            shape.draw_line((cx - 4.0, y_hi), (cx + 4.0, y_hi))
            shape.finish(color=(0, 0, 0), width=0.9, closePath=False)
            if not log_scale:
                shape.draw_line((cx - 4.0, y_lo), (cx + 4.0, y_lo))
                shape.finish(color=(0, 0, 0), width=0.9, closePath=False)

        if scatter_dots is not None and i < len(scatter_dots):
            for dx, dv in scatter_dots[i]:
                yd = val_to_y(dv)
                shape.draw_circle((cx + dx, yd), 2.0)
                shape.finish(fill=(0.1, 0.1, 0.1), color=None)

    if custom_brackets:
        for ia, ib, text, bridge_val, leg_a_bot_val, leg_b_bot_val in custom_brackets:
            by = val_to_y(bridge_val)
            xa, xb = centers[ia], centers[ib]
            ya_bot = val_to_y(leg_a_bot_val)
            yb_bot = val_to_y(leg_b_bot_val)
            # Draw downward legs & horizontal bridge
            shape.draw_line((xa, ya_bot), (xa, by))
            shape.draw_line((xa, by), (xb, by))
            shape.draw_line((xb, by), (xb, yb_bot))
            shape.finish(color=(0, 0, 0), width=0.8, closePath=False)
            tw = len(text) * 3.8
            page.insert_text((0.5 * (xa + xb) - tw / 2.0, by - 3.5), text, fontsize=7.5, fontname="helv")

    if split_brackets:
        for ia, ib, text, bridge_val, leg_a_bot_val, leg_b_bot_val in split_brackets:
            by = val_to_y(bridge_val)
            xa, xb = centers[ia], centers[ib]
            xm = 0.5 * (xa + xb)
            ya_bot = val_to_y(leg_a_bot_val)
            yb_bot = val_to_y(leg_b_bot_val)
            # Split bridge with a gap in the middle for text
            shape.draw_line((xa, ya_bot), (xa, by))
            shape.draw_line((xa, by), (xm - 14.0, by))
            shape.finish(color=(0, 0, 0), width=0.8, closePath=False)
            shape.draw_line((xm + 14.0, by), (xb, by))
            shape.draw_line((xb, by), (xb, yb_bot))
            shape.finish(color=(0, 0, 0), width=0.8, closePath=False)
            tw = len(text) * 3.8
            page.insert_text((xm - tw / 2.0, by + 2.5), text, fontsize=7.5, fontname="helv")

    shape.commit()
    page.insert_text((72.0, y_bot + 60.0), fig_caption, fontsize=8.5, fontname="helv")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _make_mock_resp(status_code: int = 200, json_data: Any = None, content: bytes = b"") -> MagicMock:
    r = MagicMock()
    r.status_code = status_code
    r.content = content
    if json_data is not None:
        r.json.return_value = json_data
    else:
        r.json.side_effect = ValueError("No JSON")
    if status_code >= 400:
        import requests as _req

        r.raise_for_status.side_effect = _req.HTTPError(f"HTTP {status_code}", response=r)
    else:
        r.raise_for_status.return_value = None
    return r


# ---------------------------------------------------------------------------
# FIX #1 TESTS: Stacked multi-panel Excel Source Data splitting
# ---------------------------------------------------------------------------


def test_stacked_sheet_explicit_panel_headers_split(tmp_path: Path):
    """Sheet stacking Fig. 2a and Fig. 2b vertically splits into two clean SDPanelTables."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 2"
    ws.append(["Fig. 2a"])
    ws.append(["Ctrl", "Drug"])
    for a, b in [(10.0, 40.0), (12.0, 42.0), (11.0, 41.0), (13.0, 43.0)]:
        ws.append([a, b])
    ws.append([])
    ws.append(["Fig. 2b", "Second panel description"])
    ws.append(["Ctrl", "Drug"])
    for a, b in [(70.0, 90.0), (72.0, 92.0), (71.0, 91.0)]:
        ws.append([a, b])
    xlsx = tmp_path / "fig2_stacked.xlsx"
    wb.save(str(xlsx))

    tables = fvs.parse_source_data_workbook(xlsx)
    col_tables = [t for t in tables if t.orientation == "col"]
    assert len(col_tables) == 2
    assert col_tables[0].panel_id == ("fig", 2, "a")
    assert [g.n for g in col_tables[0].groups] == [4, 4]
    assert col_tables[0].groups[0].cell_range == "A3:A6"

    assert col_tables[1].panel_id == ("fig", 2, "b")
    assert [g.n for g in col_tables[1].groups] == [3, 3]
    assert col_tables[1].groups[0].cell_range == "A10:A12"


def test_stacked_sheet_embedded_subheader_and_blank_rows_pmc8417260_repro(tmp_path: Path):
    """Reproduces PMC8417260 Fig. 1d: NP and AF stacked vertically in the same columns."""
    np_veh = [18.0, 20.0, 22.0, 24.0, 26.0, 28.0]  # mean=23.0, n=6
    np_dq = [48.0, 50.0, 52.0, 54.0, 56.0, 58.0]  # mean=53.0, n=6
    af_veh = [60.0, 62.0, 64.0, 66.0, 68.0, 70.0, 72.0]  # n=7
    af_dq = [75.0, 78.0, 80.0, 82.0, 84.0, 86.0, 88.0]  # n=7

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 1d"
    ws.append(["NP"])
    ws.append(["Veh", "D+Q"])
    for a, b in zip(np_veh, np_dq):
        ws.append([a, b])
    ws.append([])
    ws.append(["AF"])
    ws.append(["Veh", "D+Q"])
    for a, b in zip(af_veh, af_dq):
        ws.append([a, b])
    xlsx = tmp_path / "pmc8417260_repro.xlsx"
    wb.save(str(xlsx))

    tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "col"]
    assert len(tables) == 2
    assert [g.n for g in tables[0].groups] == [6, 6]
    assert [g.n for g in tables[1].groups] == [7, 7]

    # Build matching NP PDF (6 scatter dots per bar) — previously fired FP "6 dots vs n=13"!
    dots = [
        [((j - 2.5) * 2.2, v) for j, v in enumerate(np_veh)],
        [((j - 2.5) * 2.2, v) for j, v in enumerate(np_dq)],
    ]
    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "pmc8417260.pdf",
        fig_caption="Fig. 1 | Stacked subpanel sheet repro.",
        panel_letter="d",
        ticks=[0, 20, 40, 60, 80, 100],
        group_labels=["Veh", "D+Q"],
        bar_heights=[float(np.mean(np_veh)), float(np.mean(np_dq))],
        error_bars=[float(np.std(np_veh, ddof=1)), float(np.std(np_dq, ddof=1))],
        scatter_dots=dots,
    )
    hits = fvs.scan_paper([pdf], [xlsx])
    assert hits == []


def test_stacked_sheet_four_subpanels_no_blank_rows_pmc10439183_repro(tmp_path: Path):
    """Reproduces PMC10439183 Suppl Fig. 2d: 4 stacked sub-panels (CD63/CD81/Tim23/Mito) with 0 blank rows."""
    subpanels = [
        ("CD63", [12, 14, 16, 18, 20], [32, 34, 36, 38, 40]),
        ("CD81", [25, 27, 29, 31], [55, 57, 59, 61]),
        ("Tim23", [40, 42, 44, 46], [70, 72, 74, 76]),
        ("Mito-Dendra2", [15, 17, 19, 21], [45, 47, 49, 51]),
    ]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Suppl Fig. 2d"
    for name, sal, cq in subpanels:
        ws.append([name])
        ws.append(["Sal", "CQ"])
        for a, b in zip(sal, cq):
            ws.append([a, b])
    xlsx = tmp_path / "pmc10439183_repro.xlsx"
    wb.save(str(xlsx))

    tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "col"]
    assert len(tables) == 4
    assert [[g.n for g in t.groups] for t in tables] == [[5, 5], [4, 4], [4, 4], [4, 4]]

    # Verify matching CD81 PDF (n=4 dots per group) produces 0 FPs (previously 4 vs 17!)
    cd81_sal, cd81_cq = subpanels[1][1], subpanels[1][2]
    dots = [
        [((j - 1.5) * 2.5, float(v)) for j, v in enumerate(cd81_sal)],
        [((j - 1.5) * 2.5, float(v)) for j, v in enumerate(cd81_cq)],
    ]
    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "pmc10439183.pdf",
        fig_caption="Supplementary Fig. 2 | Stacked protein markers.",
        panel_letter="d",
        ticks=[0, 20, 40, 60, 80, 100],
        group_labels=["Sal", "CQ"],
        bar_heights=[float(np.mean(cd81_sal)), float(np.mean(cd81_cq))],
        error_bars=[float(np.std(cd81_sal, ddof=1)), float(np.std(cd81_cq, ddof=1))],
        scatter_dots=dots,
    )
    assert fvs.scan_paper([pdf], [xlsx]) == []


def test_stacked_sheet_different_scales_pmc10226439_repro(tmp_path: Path):
    """Reproduces PMC10226439 Fig. 5: Temperature (~39 C) and Viral Load (~1e5) stacked vertically."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Figure 5-Source Data"
    # Block 1: Body temperature (~39 C)
    ws.append(["Temperature"])
    ws.append(["Pig 1", "Pig 2", "Pig 3", "Pig 4"])
    for _ in range(10):
        ws.append([39.1, 39.2, 39.0, 39.3])
    ws.append([])
    ws.append([])
    # Block 2: Viral load (10^2 .. 10^6)
    ws.append(["Viral load"])
    ws.append(["Pig 1", "Pig 2", "Pig 3", "Pig 4"])
    vl_data = [
        [100.0, 1000.0, 10000.0, 100000.0],
        [110.0, 1100.0, 11000.0, 110000.0],
        [90.0, 900.0, 9000.0, 90000.0],
        [100.0, 1000.0, 10000.0, 100000.0],
    ]
    for row in vl_data:
        ws.append(row)
    xlsx = tmp_path / "pmc10226439_repro.xlsx"
    wb.save(str(xlsx))

    tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "col"]
    assert len(tables) == 2
    assert [g.n for g in tables[0].groups] == [10, 10, 10, 10]
    assert [g.n for g in tables[1].groups] == [4, 4, 4, 4]
    assert pytest.approx(tables[1].groups[3].mean, rel=1e-3) == 100000.0

    # Log10 viral load PDF matches Block 2 cleanly with 0 FPs!
    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "pmc10226439.pdf",
        fig_caption="Fig. 5 | Viral load vs temperature.",
        panel_letter="c",
        ticks=[10, 100, 1000, 10000, 100000, 1000000],
        log_scale=True,
        group_labels=["Pig 1", "Pig 2", "Pig 3", "Pig 4"],
        bar_heights=[100.0, 1000.0, 10000.0, 100000.0],
        scatter_dots=[
            [(-3.0, 100.0), (-1.0, 110.0), (1.0, 90.0), (3.0, 100.0)],
            [(-3.0, 1000.0), (-1.0, 1100.0), (1.0, 900.0), (3.0, 1000.0)],
            [(-3.0, 10000.0), (-1.0, 11000.0), (1.0, 9000.0), (3.0, 10000.0)],
            [(-3.0, 100000.0), (-1.0, 110000.0), (1.0, 90000.0), (3.0, 100000.0)],
        ],
    )
    assert fvs.scan_paper([pdf], [xlsx]) == []


def test_stacked_sheet_row_oriented_two_tables_pmc9242994_repro(tmp_path: Path):
    """Reproduces PMC9242994 FigS1g: two stacked row-oriented tables (HCT116 and 293T)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "FigS1g"
    # Table 1: HCT116
    ws.append(["HCT116", "rep1", "rep2", "rep3"])
    ws.append(["MOCK", 1.0, 1.0, 1.0])
    ws.append(["EMCV", 15.0, 16.0, 14.0])
    ws.append(["CSFV", 10.0, 12.0, 11.0])
    ws.append(["Hsp70", 20.0, 21.0, 19.0])
    ws.append([])
    ws.append([])
    # Table 2: 293T
    ws.append(["293T", "rep1", "rep2", "rep3"])
    ws.append(["MOCK", 1.0, 1.0, 1.0])
    ws.append(["EMCV", 60.0, 62.0, 58.0])
    ws.append(["CSFV", 85.0, 88.0, 82.0])
    ws.append(["Hsp70", 20.0, 21.0, 19.0])
    xlsx = tmp_path / "pmc9242994_repro.xlsx"
    wb.save(str(xlsx))

    row_tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "row"]
    assert len(row_tables) == 2
    assert len(row_tables[0].groups) == 4
    assert len(row_tables[1].groups) == 4

    # 293T PDF bar chart matches Table 2 cleanly -> 0 selective_bar_mismatch FPs!
    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "pmc9242994.pdf",
        fig_caption="Supplementary Fig. 1 | 293T vs HCT116.",
        panel_letter="g",
        ticks=[0, 25, 50, 75, 100],
        group_labels=["MOCK", "EMCV", "CSFV", "Hsp70"],
        bar_heights=[1.0, 60.0, 85.0, 20.0],
    )
    assert fvs.scan_paper([pdf], [xlsx]) == []


def test_stacked_sheet_blank_row_only_inherits_headers_with_exact_cell_ranges(tmp_path: Path):
    """Two stacked blocks separated only by a blank row (no repeated header) still split cleanly."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig. 3a"
    ws.append(["Ctrl", "Treat"])
    ws.append([10.0, 20.0])  # row 2
    ws.append([12.0, 22.0])  # row 3
    ws.append([14.0, 24.0])  # row 4
    ws.append([])  # row 5 blank separator
    ws.append([50.0, 80.0])  # row 6
    ws.append([52.0, 82.0])  # row 7
    ws.append([54.0, 84.0])  # row 8
    xlsx = tmp_path / "blank_only_stacked.xlsx"
    wb.save(str(xlsx))

    col_tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "col"]
    assert len(col_tables) == 2
    assert [g.n for g in col_tables[0].groups] == [3, 3]
    assert col_tables[0].groups[0].cell_range == "A2:A4"
    assert [g.n for g in col_tables[1].groups] == [3, 3]
    assert col_tables[1].groups[0].cell_range == "A6:A8"
    assert pytest.approx(col_tables[1].groups[1].mean, rel=1e-6) == 82.0


def test_stacked_sheet_side_by_side_embedded_midcolumn_header_split(tmp_path: Path):
    """Hybrid sheet where cols A-B stack with embedded headers while col D has continuous numbers."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig. 4a"
    ws.append(["Ctrl", "Treat", None, "SidePanel"])
    ws.append([10.0, 20.0, None, 1.0])
    ws.append([11.0, 21.0, None, 2.0])
    ws.append([12.0, 22.0, None, 3.0])
    ws.append(["Ctrl", "Treat", None, 4.0])  # embedded header in A-B while col D still numeric!
    ws.append([60.0, 80.0, None, 5.0])
    ws.append([61.0, 81.0, None, 6.0])
    ws.append([62.0, 82.0, None, 7.0])
    xlsx = tmp_path / "hybrid_side_by_side.xlsx"
    wb.save(str(xlsx))

    col_tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "col"]
    assert len(col_tables) >= 2
    # First table's Ctrl & Treat must each have n=3 (NOT concatenated n=6!)
    first_ctrl = next(g for g in col_tables[0].groups if g.label == "Ctrl")
    first_treat = next(g for g in col_tables[0].groups if g.label == "Treat")
    assert first_ctrl.n == 3
    assert first_treat.n == 3
    # Second sub-table extracts the lower Ctrl & Treat (mean=61, 81)
    second_ctrl = next(g for g in col_tables[1].groups if g.label == "Ctrl")
    assert second_ctrl.n == 3
    assert pytest.approx(second_ctrl.mean, rel=1e-6) == 61.0


def test_single_panel_missing_markers_and_summary_rows_not_falsely_split(tmp_path: Path):
    """'NA' missing cells and bottom 'Mean'/'SD' rows must NOT break a single-panel table."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig. 1a"
    ws.append(["Ctrl", "Drug"])
    ws.append([10.0, 30.0])
    ws.append(["NA", 32.0])
    ws.append([12.0, "N/A"])
    ws.append([14.0, 34.0])
    ws.append([16.0, 36.0])
    ws.append(["Mean", 13.0, 33.0])
    ws.append(["SD", 2.58, 2.58])
    xlsx = tmp_path / "single_with_na.xlsx"
    wb.save(str(xlsx))

    col_tables = [t for t in fvs.parse_source_data_workbook(xlsx) if t.orientation == "col"]
    assert len(col_tables) == 1
    assert [g.n for g in col_tables[0].groups] == [4, 4]


# ---------------------------------------------------------------------------
# FIX #2 TESTS: Significance-bracket vertical leg rejection (PMC9834297 FP)
# ---------------------------------------------------------------------------


def test_significance_bracket_leg_over_errorbar_pmc9834297_repro(tmp_path: Path):
    """Reproduces PMC9834297 Fig. 6e: downward bracket leg right above PBS error bar must NOT fuse."""
    groups = {
        "PBS": [36.0, 50.0, 64.0],  # mean=50.0, sd=14.0
        "C-dots-PS": [35.5, 42.0, 48.5],  # mean=42.0, sd=6.5
        "C-dots-NH": [21.0, 24.0, 27.0],  # mean=24.0, sd=3.0
        "C-dots": [15.5, 18.0, 20.5],  # mean=18.0, sd=2.5
    }
    means = [float(np.mean(v)) for v in groups.values()]
    sds = [float(np.std(v, ddof=1)) for v in groups.values()]

    # Bar 0 (PBS) top of error bar is at 50 + 14 = 64.0.
    # Place a significance bracket bridge at y=100.0 connecting bar 0 to bar 3,
    # with its left vertical leg dropping down to 64.5 (just ~0.8 pt above the error-bar T-cap,
    # inside _merge_vertical_segments' 1.6 pt y_gap!).
    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "pmc9834297_repro.pdf",
        fig_caption="Fig. 6 | Bracket leg directly above PBS error bar.",
        panel_letter="e",
        ticks=[0, 25, 50, 75, 100, 125],
        group_labels=list(groups.keys()),
        bar_heights=means,
        error_bars=sds,
        custom_brackets=[(0, 3, "***", 100.0, 64.5, 92.0)],
    )
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig.6e"
    ws.append(list(groups.keys()))
    for r in range(3):
        ws.append([groups[k][r] for k in groups])
    xlsx = tmp_path / "pmc9834297_sd.xlsx"
    wb.save(str(xlsx))

    panels = fvs.extract_pdf_panels(pdf)
    assert len(panels) == 1
    p = panels[0]
    # PBS error bar must measure ~14.0 (true SD), NOT ~50.0 (fused with bracket bridge at 100)!
    assert p.groups[0].err_half is not None
    assert abs(p.groups[0].err_half - sds[0]) / sds[0] < 0.03
    # Significance bracket annotation must STILL be extracted!
    assert len(p.annotations) == 1
    assert p.annotations[0].group_a == 0 and p.annotations[0].group_b == 3

    # Full scan must emit ZERO selective_errorbar_mismatch FPs!
    hits = fvs.scan_paper([pdf], [xlsx])
    assert hits == []


def test_significance_bracket_leg_touching_bar_top_without_errorbar_rejected(tmp_path: Path):
    """Downward bracket leg reaching near a bar top without an error bar must NOT become a fake error bar."""
    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "bracket_no_eb.pdf",
        fig_caption="Fig. 2 | Bracket leg over bare bar.",
        panel_letter="a",
        ticks=[0, 25, 50, 75, 100],
        group_labels=["Ctrl", "TreatA", "TreatB"],
        bar_heights=[40.0, 60.0, 25.0],
        error_bars=[None, 8.0, 5.0],  # Bar 0 has NO error bar
        # Bracket leg drops right down to 40.5 (within 1 pt of bar 0 top!)
        custom_brackets=[(0, 1, "**", 85.0, 40.5, 76.0)],
    )
    panels = fvs.extract_pdf_panels(pdf)
    assert len(panels) == 1
    assert panels[0].groups[0].err_half is None
    assert panels[0].groups[1].err_half is not None
    assert abs(panels[0].groups[1].err_half - 8.0) < 0.4


def test_significance_bracket_split_half_bridge_l_corner_rejected(tmp_path: Path):
    """Broken/split horizontal bracket half-bridge with L-corner leg above error bar is rejected."""
    groups = {
        "G1": [36.0, 50.0, 64.0],  # mean=50, sd=14
        "G2": [35.0, 40.0, 45.0],  # mean=40, sd=5
        "G3": [25.0, 30.0, 35.0],  # mean=30, sd=5
        "G4": [15.0, 20.0, 25.0],  # mean=20, sd=5
    }
    means = [float(np.mean(v)) for v in groups.values()]
    sds = [float(np.std(v, ddof=1)) for v in groups.values()]

    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "split_bracket.pdf",
        fig_caption="Fig. 2 | Split horizontal bracket.",
        panel_letter="b",
        ticks=[0, 25, 50, 75, 100, 125],
        group_labels=list(groups.keys()),
        bar_heights=means,
        error_bars=sds,
        split_brackets=[(0, 3, "p=0.01", 102.0, 64.4, 90.0)],
    )
    panels = fvs.extract_pdf_panels(pdf)
    assert len(panels) == 1
    assert panels[0].groups[0].err_half is not None
    assert abs(panels[0].groups[0].err_half - sds[0]) / sds[0] < 0.03


def test_genuine_selective_errorbar_mismatch_still_fires_with_brackets(tmp_path: Path):
    """Positive control: true selective error-bar distortion STILL fires even with significance brackets."""
    groups = {
        "G1": [15, 25, 30, 35, 45],  # mean=30, sd=11.18
        "G2": [25, 35, 40, 45, 55],  # mean=40, sd=11.18
        "G3": [35, 45, 50, 55, 65],  # mean=50, sd=11.18
        "G4": [45, 55, 60, 65, 75],  # mean=60, sd=11.18 -> plotted 2.8!
    }
    means = [float(np.mean(v)) for v in groups.values()]
    sds = [float(np.std(v, ddof=1)) for v in groups.values()]
    plotted_ebs = [sds[0], sds[1], sds[2], 2.8]

    pdf = _build_bar_pdf_with_custom_brackets(
        tmp_path / "true_eb_mismatch.pdf",
        fig_caption="Fig. 1 | True EB mismatch with brackets.",
        panel_letter="b",
        ticks=[0, 25, 50, 75, 100, 125],
        group_labels=list(groups.keys()),
        bar_heights=means,
        error_bars=plotted_ebs,
        custom_brackets=[(0, 3, "***", 105.0, 95.0, 95.0)],
    )
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig. 1b"
    ws.append(list(groups.keys()))
    for r in range(5):
        ws.append([groups[k][r] for k in groups])
    xlsx = tmp_path / "true_eb_sd.xlsx"
    wb.save(str(xlsx))

    hits = fvs.scan_paper([pdf], [xlsx])
    eb_hits = [h for h in hits if h["rule"] == "fig_vs_sd_sd_sem_or_bar_mismatch"]
    assert len(eb_hits) == 1
    assert eb_hits[0]["subtype"] == "selective_errorbar_mismatch"
    assert eb_hits[0]["measured_vs_computed"]["diverging_error_bars"][0]["group"] == "G4"


# ---------------------------------------------------------------------------
# TASK 2 TESTS: run_v14_preprint_sweep.py sharding, caching & EPMC full-text diff
# ---------------------------------------------------------------------------


def test_iter_date_windows_quarter_year_month_and_leap_year():
    """Date-window sharding produces contiguous, non-overlapping inclusive ranges."""
    # Full 2020-2026 quarter sweep = 7 * 4 = 28 quarters (including 2020 & 2024 leap Febs)
    q_all = sweep.iter_date_windows("2020-01-01", "2026-12-31", shard="quarter")
    assert len(q_all) == 28
    assert q_all[0] == ("2020-01-01", "2020-03-31")
    assert q_all[-1] == ("2026-10-01", "2026-12-31")

    # Partial range clamping across quarters
    q_part = sweep.iter_date_windows("2024-02-15", "2024-07-10", shard="quarter")
    assert q_part == [
        ("2024-02-15", "2024-03-31"),
        ("2024-04-01", "2024-06-30"),
        ("2024-07-01", "2024-07-10"),
    ]

    # Year sharding
    y_wins = sweep.iter_date_windows("2023-06-10", "2025-02-05", shard="year")
    assert y_wins == [
        ("2023-06-10", "2023-12-31"),
        ("2024-01-01", "2024-12-31"),
        ("2025-01-01", "2025-02-05"),
    ]

    # Month sharding across leap Feb 2024
    m_wins = sweep.iter_date_windows("2024-01-20", "2024-03-05", shard="month")
    assert m_wins == [
        ("2024-01-20", "2024-01-31"),
        ("2024-02-01", "2024-02-29"),
        ("2024-03-01", "2024-03-05"),
    ]

    # Unsharded & invalid bounds
    assert sweep.iter_date_windows("2024-01-01", "2024-01-01", shard="none") == [
        ("2024-01-01", "2024-01-01")
    ]
    with pytest.raises(ValueError):
        sweep.iter_date_windows("2024-05-01", "2024-01-01", shard="quarter")


def test_sharded_fetch_pagination_dedup_and_jsonl_cache_reuse(tmp_path: Path):
    """Sharded fetch paginates, retries 503, deduplicates boundaries, and caches completed shards."""
    q1_page0 = [
        {"preprint_doi": f"10.1101/q1.{i}", "published_doi": f"10.1038/pub.q1.{i}"}
        for i in range(100)
    ]
    q1_page1 = [
        {"preprint_doi": f"10.1101/q1.{i}", "published_doi": f"10.1038/pub.q1.{i}"}
        for i in range(100, 125)
    ]
    # Include 1 boundary duplicate from Q1 in Q2
    q2_page0 = [
        {"preprint_doi": "10.1101/q1.124", "published_doi": "10.1038/pub.q1.124"},
        {"preprint_doi": "10.1101/q2.0", "published_doi": "10.1038/pub.q2.0"},
        {"preprint_doi": "10.1101/q2.1", "published_doi": "10.1038/pub.q2.1"},
    ]

    calls: list[str] = []
    q1_fail_once = {"failed": False}

    def fake_get(url: str, timeout: Any = None):
        calls.append(url)
        if "/2024-01-01/2024-03-31/0" in url:
            if not q1_fail_once["failed"]:
                q1_fail_once["failed"] = True
                return _make_mock_resp(503)
            return _make_mock_resp(200, {"collection": q1_page0})
        if "/2024-01-01/2024-03-31/100" in url:
            return _make_mock_resp(200, {"collection": q1_page1})
        if "/2024-04-01/2024-06-30/0" in url:
            return _make_mock_resp(200, {"collection": q2_page0})
        raise AssertionError(f"Unexpected URL: {url}")

    sess = MagicMock()
    sess.headers = {}
    sess.get.side_effect = fake_get
    cache_dir = tmp_path / "preprint_cache"

    # First run: fetches both shards, retries 503, writes 2 JSONL shard cache files
    recs1, stats1 = sweep.fetch_biorxiv_published_sharded(
        "biorxiv",
        "2024-01-01",
        "2024-06-30",
        max_records=None,
        shard="quarter",
        cache_dir=cache_dir,
        session=sess,
    )
    assert len(recs1) == 127  # 125 + 3 - 1 boundary duplicate
    assert stats1["shards_total"] == 2
    assert stats1["cache_hits"] == 0
    assert stats1["cache_misses"] == 2
    assert (cache_dir / "biorxiv_2024-01-01_2024-03-31.jsonl").is_file()
    assert (cache_dir / "biorxiv_2024-04-01_2024-06-30.jsonl").is_file()

    # Second run: instant cache hit, ZERO HTTP calls!
    calls.clear()
    recs2, stats2 = sweep.fetch_biorxiv_published_sharded(
        "biorxiv",
        "2024-01-01",
        "2024-06-30",
        max_records=None,
        shard="quarter",
        cache_dir=cache_dir,
        session=sess,
    )
    assert calls == []
    assert stats2["cache_hits"] == 2
    assert stats2["cache_misses"] == 0
    assert recs2 == recs1

    # Truncated run (max_records=50) on a fresh cache_dir must NOT write partial shard cache
    trunc_cache = tmp_path / "trunc_cache"
    q1_fail_once["failed"] = True  # skip retry delay
    recs_trunc, _ = sweep.fetch_biorxiv_published_sharded(
        "biorxiv",
        "2024-01-01",
        "2024-03-31",
        max_records=50,
        shard="quarter",
        cache_dir=trunc_cache,
        session=sess,
    )
    assert len(recs_trunc) == 50
    assert not (trunc_cache / "biorxiv_2024-01-01_2024-03-31.jsonl").exists()


def test_epmc_fulltext_verification_confirms_n_drop_and_p_flip():
    """Europe PMC preprint full-text XML diff confirms Methods N drop and Results p-value flip."""
    preprint_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <article>
      <front>
        <article-meta>
          <title-group><article-title>Biomarker study in heart failure</article-title></title-group>
          <contrib-group>
            <contrib contrib-type="author"><name><surname>Smith</surname><given-names>Alice</given-names></name></contrib>
            <contrib contrib-type="author"><name><surname>Jones</surname><given-names>Bob</given-names></name></contrib>
          </contrib-group>
        </article-meta>
      </front>
      <body>
        <sec sec-type="methods">
          <title>Methods</title>
          <p>We prospectively enrolled 240 patients with acute decompensated heart failure at two academic hospitals.</p>
        </sec>
        <sec sec-type="results">
          <title>Results</title>
          <p>Plasma biomarker X did not significantly differ between treatment and placebo groups (p = 0.14).</p>
        </sec>
      </body>
    </article>"""

    published_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <article>
      <front>
        <article-meta>
          <title-group><article-title>Biomarker study in heart failure</article-title></title-group>
          <contrib-group>
            <contrib contrib-type="author"><name><surname>Smith</surname><given-names>Alice</given-names></name></contrib>
            <contrib contrib-type="author"><name><surname>Jones</surname><given-names>Bob</given-names></name></contrib>
          </contrib-group>
        </article-meta>
      </front>
      <body>
        <sec sec-type="methods">
          <title>Methods</title>
          <p>We prospectively enrolled 160 patients with acute decompensated heart failure at two academic hospitals.</p>
        </sec>
        <sec sec-type="results">
          <title>Results</title>
          <p>Plasma biomarker X significantly differed between treatment and placebo groups (p = 0.012).</p>
        </sec>
      </body>
    </article>"""

    hit = {
        "rule": "preprint_silent_n_or_p_flip",
        "score": 0.96,
        "evidence": {
            "preprint_doi": "10.1101/2024.01.10.575001",
            "published_doi": "10.1038/s41467-024-99999-1",
            "findings": [
                {"subtype": "silent_sample_size_drop", "preprint_n": 240, "published_n": 160},
                {"subtype": "p_value_significance_flip", "preprint_p": 0.14, "published_p": 0.012},
            ],
        },
    }

    def fake_get(url: str, params: Any = None, timeout: Any = None):
        if "rest/search" in url:
            assert 'DOI:"10.1101/2024.01.10.575001"' in params["query"]
            return _make_mock_resp(
                200,
                {
                    "resultList": {
                        "result": [
                            {"id": "PPR812345", "source": "PPR", "isOpenAccess": "Y", "inEPMC": "Y"}
                        ]
                    }
                },
            )
        if "/PPR812345/fullTextXML" in url:
            return _make_mock_resp(200, content=preprint_xml)
        raise AssertionError(f"Unexpected URL: {url}")

    sess = MagicMock()
    sess.headers = {}
    sess.get.side_effect = fake_get

    enriched = sweep.enrich_hit_with_epmc_fulltext(hit, published_xml, session=sess)
    assert enriched["fulltext_verified"] is True
    ft = enriched["evidence"]["fulltext_verification"]
    assert ft["ppr_id"] == "PPR812345"
    assert ft["status"] == "confirmed"
    assert ft["abstract_finding_confirmed"] is True
    assert ft["explanation_in_published_methods"] is False
    assert len(ft["fulltext_n_diffs"]) == 1
    assert ft["fulltext_n_diffs"][0]["preprint_n"] == 240
    assert ft["fulltext_n_diffs"][0]["published_n"] == 160
    assert len(ft["fulltext_p_flips"]) == 1
    assert ft["fulltext_p_flips"][0]["preprint_p"] == 0.14
    assert ft["fulltext_p_flips"][0]["published_p"] == 0.012


def test_epmc_fulltext_verification_handles_unavailable_gracefully():
    """HTTP 500 or missing PPR record from Europe PMC records status without failing the sweep."""
    hit = {
        "rule": "preprint_authorship_swap",
        "score": 0.95,
        "evidence": {"preprint_doi": "10.1101/2024.01.11.575002"},
    }

    def fake_get_500(url: str, params: Any = None, timeout: Any = None):
        if "rest/search" in url:
            return _make_mock_resp(
                200,
                {"resultList": {"result": [{"id": "PPR900001", "source": "PPR", "isOpenAccess": "N"}]}},
            )
        return _make_mock_resp(500, content=b'{"status":500}')

    sess = MagicMock()
    sess.headers = {}
    sess.get.side_effect = fake_get_500

    enriched = sweep.enrich_hit_with_epmc_fulltext(hit, b"<article/>", session=sess)
    assert enriched["fulltext_verified"] is False
    ft = enriched["evidence"]["fulltext_verification"]
    assert ft["status"] == "xml_unavailable"
    assert ft["ppr_id"] == "PPR900001"
    assert ft["http_status"] == 500
