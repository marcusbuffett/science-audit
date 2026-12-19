"""Unit tests for Signifier-Mining v15 detectors, xl/media bypass, and worker wiring."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from batch_scanner import worker
from batch_scanner.detectors import source_data_forensics as sdf
from batch_scanner.detectors import source_data_forensics_v15 as v15


def make_book(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def by_rule(hits: list[dict], rule: str) -> list[dict]:
    return [h for h in hits if h["rule"] == rule]


# ---------------------------------------------------------------------------
# 1. xl/media/* bypass in source_data_forensics.sheets()
# ---------------------------------------------------------------------------


def test_sheets_bypasses_large_xl_media_entries(tmp_path):
    """Image-bloated .xlsx files (>256 MB uncompressed xl/media/*) must still load cleanly."""
    p = make_book(tmp_path / "bloated.xlsx", {"Data": [["A", "B"], [1.23456, 2.34567]]})
    # Append a tiny compressed fake media entry whose reported uncompressed size wouldn't trip XML cap
    # Simulate by stuffing a highly compressible 10 MB zero file into xl/media/img1.bmp
    with zipfile.ZipFile(p, "a", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/media/blot_raw.bin", b"\x00" * (10 << 20))
    loaded = list(sdf.sheets(p))
    assert len(loaded) == 1
    assert loaded[0][0] == "Data"


# ---------------------------------------------------------------------------
# 2. All 11 Signifier-Mining v15 rules (positive + guardrail tests)
# ---------------------------------------------------------------------------


def test_v15_piecewise_linear_spectral_patch(tmp_path):
    rng = np.random.default_rng(10290)
    n = 120
    # Mode A: noisy XRD trace with 35-pt exact straight-line excision patch
    y_noisy = np.round(50.0 + 10.0 * np.sin(np.linspace(0, 12, n)) + rng.normal(0, 0.4, n), 7)
    y_patched = y_noisy.copy()
    y_patched[40:76] = np.linspace(y_patched[40], y_patched[75], 36)
    # Mode B: whole straight-line spectrum beside noisy sibling
    y_straight = np.concatenate([
        np.linspace(1.0, 2.0, 60),
        np.linspace(2.2, 4.0, 60),
    ])
    rows = [["Noisy_Ref", "Patched_XRD", "Straight_NIR"]] + [
        [float(y_noisy[i]), float(y_patched[i]), float(y_straight[i])] for i in range(n)
    ]
    hits = by_rule(v15.scan(make_book(tmp_path / "spec.xlsx", {"XRD": rows})), "piecewise_linear_spectral_patch")
    modes = {h["mode"] for h in hits}
    assert "partial_excision_patch" in modes
    assert "whole_piecewise_linear_spectrum" in modes


def test_v15_y_clone_x_rescaled_parametric_curve(tmp_path):
    rng = np.random.default_rng(9113)
    n = 80
    v = np.round(3.0 + 0.8 * np.sin(np.linspace(0, 4.5, n)) + rng.normal(0, 0.02, n), 6)
    cap1 = np.round(np.linspace(12.0, 195.0, n) + rng.normal(0, 0.3, n), 6)
    cap2 = np.round(cap1 * 0.982624, 6)
    rows = [["Cap_5578", "Volt_5578", "Cap_10007", "Volt_10007"]] + [
        [float(cap1[i]), float(v[i]), float(cap2[i]), float(v[i])] for i in range(n)
    ]
    hits = by_rule(v15.scan(make_book(tmp_path / "cyc.xlsx", {"Fig5b": rows})), "y_clone_x_rescaled_parametric_curve")
    assert len(hits) == 1
    assert abs(hits[0]["x_scale_factor"] - 0.982624) < 1e-4

    # Unit conversion (k = 1000) must NOT fire.
    rows_unit = [["Cap_mAh", "Volt_1", "Cap_uAh", "Volt_2"]] + [
        [float(cap1[i]), float(v[i]), float(cap1[i] * 1000.0), float(v[i])] for i in range(n)
    ]
    assert not by_rule(v15.scan(make_book(tmp_path / "unit.xlsx", {"Fig5b": rows_unit})), "y_clone_x_rescaled_parametric_curve")


def test_v15_blank_referencing_formula_replicate(tmp_path):
    # Create workbook with cached values equal to L and live formulas =AVERAGE(K:L) where K is blank
    p = tmp_path / "ffar1.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Fig5F"
    ws.append(["Blank", "Rep1", "Rep2", "Rep3"])
    vals = [1.23456, 2.34567, 3.45678, 4.56789, 5.67891]
    for i, v in enumerate(vals, start=2):
        ws.cell(i, 2, v)
        ws.cell(i, 3, v + 0.41)
        ws.cell(i, 4, f"=AVERAGE(A{i}:B{i})")
    wb.save(p)
    # Inject cached values via Sheet directly (openpyxl save doesn't compute cached values)
    from batch_scanner.detectors.source_data_forensics_v10 import Sheet
    V = np.full((6, 4), np.nan)
    formulas = {}
    text = {(1, 2): "Rep1", (1, 3): "Rep2", (1, 4): "Rep3"}
    for i, v in enumerate(vals, start=2):
        V[i - 1, 1] = v
        V[i - 1, 2] = v + 0.41
        V[i - 1, 3] = v
        formulas[(i, 4)] = f"=AVERAGE(A{i}:B{i})"
    sheet = Sheet("ffar1.xlsx", "Fig5F", V, text, formulas)
    emitted = []
    v15.blank_referencing_formula_replicate(sheet, lambda rule, seg, **kw: emitted.append(dict(rule=rule, **kw)))
    assert len(emitted) == 1
    assert emitted[0]["n"] == 5


def test_v15_row_stratified_keyboard_mashing(tmp_path):
    # Mode A: real top rows, then lower rows collapse to {1,2,3,4,5} hand-typed tails
    rows = [
        ["C1", "C2", "C3", "C4", "C5"],
        [-4.774909, 18.890712, 91.786504, 62.908731, 47.698023],
        [-4.367301, 19.678902, 88.907612, 64.789102, 48.976081],
        [0.24231, 0.42321, 0.24325, 0.32423, 0.53432],
        [24.34231, 25.45251, 2.43323, 26.42321, 25.23431],
        [1.12432, 3.23421, 4.32145, 5.14321, 2.34125],
    ]
    hits = by_rule(v15.scan(make_book(tmp_path / "kb.xlsx", {"ED1k": rows})), "row_stratified_keyboard_mashing")
    assert any(h["mode"] == "row_stratified_padding" for h in hits)


def test_v15_lag_shifted_scaled_cycle_clone(tmp_path):
    rng = np.random.default_rng(10397)
    t1 = np.linspace(0.0, 10.0, 160)
    # Multi-harmonic noisy cyclic waveform
    base = (
        1.4 * np.sin(2.3 * t1)
        + 0.7 * np.cos(5.7 * t1)
        + 0.35 * np.sin(11.1 * t1)
        + rng.normal(0, 0.12, 160)
    )
    lag = 25
    t2 = t1[lag:] + 91.0
    y2 = 0.97068531 * base[lag:] - 0.0012
    # Pad shorter curve into separate sheet
    s1 = [["Cycle1", "Res1"]] + [[float(a), float(b)] for a, b in zip(t1, base)]
    s2 = [["Cycle2", "Res2"]] + [[float(a), float(b)] for a, b in zip(t2, y2)]
    hits = by_rule(
        v15.scan(make_book(tmp_path / "dur.xlsx", {"First8": s1, "Last8": s2})),
        "lag_shifted_scaled_cycle_clone",
    )
    assert len(hits) == 1
    assert hits[0]["lag"] == lag
    assert abs(hits[0]["x_shift"] - 91.0) < 1e-4


def test_v15_cross_sheet_affine_spectral_clone_graph(tmp_path):
    rng = np.random.default_rng(10396)
    base = np.round(500.0 * np.exp(-((np.linspace(-2, 2, 140)) ** 2)) + rng.normal(0, 8.0, 140), 5)
    c1 = base
    c2 = np.round(1.35 * base + 12.4, 5)
    c3 = np.round(0.72 * base - 4.8, 5)
    c4 = np.round(2.15 * base + 3.1, 5)
    hits = by_rule(
        v15.scan(
            make_book(
                tmp_path / "pl.xlsx",
                {
                    "SI31": [["Sample_A", "Sample_B"]] + [[float(a), float(b)] for a, b in zip(c1, c2)],
                    "SI32": [["Sample_C", "Sample_D"]] + [[float(a), float(b)] for a, b in zip(c3, c4)],
                },
            )
        ),
        "cross_sheet_affine_spectral_clone_graph",
    )
    assert len(hits) == 1
    assert hits[0]["cluster_size"] == 4
    assert hits[0]["sheets_spanned"] == 2


def test_v15_row_window_duplicate(tmp_path):
    rng = np.random.default_rng(10287)
    pcs = np.round(rng.uniform(-40.0, 40.0, (6, 12)), 6)
    pcs[4] = pcs[1]  # AH12_2 copies AH9_2 across all 12 PCs
    rows = [["Sample"] + [f"PC{k}" for k in range(1, 13)]]
    for i in range(6):
        rows.append([f"AH{i+8}_2"] + [float(v) for v in pcs[i]])
    hits = by_rule(v15.scan(make_book(tmp_path / "pca.xlsx", {"EDFig2": rows})), "row_window_duplicate")
    assert len(hits) == 1
    assert hits[0]["total_equal_cells"] == 12


def test_v15_digit_edit_replicate_clone(tmp_path):
    rows = [
        ["NC_1", "NC_2", "NC_3", "NC_4"],
        [0.8872053, 1.009729, 0.9744318, 0.9845527],
        [0.9748564, 1.108557, 1.529987, 1.912654],
        [0.8472053, 1.109729, 0.9944318, 0.9045527],  # 1-digit edits of row 1
        [0.9248564, 1.148557, 1.29987, 1.4912654],     # 1-digit sub/del/ins of row 2
    ]
    hits = by_rule(v15.scan(make_book(tmp_path / "edit.xlsx", {"Fig3a": rows})), "digit_edit_replicate_clone")
    assert len(hits) == 1
    assert hits[0]["n_pairs"] >= 4


def test_v15_cross_column_tail_family(tmp_path):
    rows = [
        ["UCP1_WT", "COXIV_WT"],
        [0.9296377, 1.9296377],
        [1.0703623, 2.0703623],
        [1.4752051, 5.4752051],
        [1.2709134, 4.2709134],
        [2.7262558, 5.7262558],
        [1.5451462, 2.5451462],
    ]
    hits = by_rule(v15.scan(make_book(tmp_path / "prot.xlsx", {"Fig6b": rows})), "cross_column_tail_family")
    assert len(hits) == 1
    assert hits[0]["n_shared_tails"] >= 5


def test_v15_grim_lattice_fracture(tmp_path):
    rng = np.random.default_rng(9813)
    # 30 values strictly on k/3 lattice (2 decimals), followed by 8 off-lattice values (.65/.35/.68/.32)
    on_vals = [round(int(k) / 3.0, 2) for k in rng.integers(300, 9000, 30)]
    off_vals = [3245.65, 2941.65, 2725.35, 2982.32, 2277.68, 2511.65, 2890.35, 2410.68]
    rows = [["HDL_Mean"]] + [[v] for v in (on_vals + off_vals)]
    hits = by_rule(v15.scan(make_book(tmp_path / "hdl.xlsx", {"Fig2e": rows})), "grim_lattice_fracture")
    assert len(hits) == 1
    assert hits[0]["lattice_denom"] == 3
    assert hits[0]["off_run_len"] == 8


def test_v15_small_block_cross_sheet_label_conflict(tmp_path):
    triplet = [4.130196, 4.035628, 3.980392]
    s1 = [["Condition", "R1", "R2", "R3"], ["MOI 0.01 0h", *triplet]]
    s2 = [["Condition", "R1", "R2", "R3"], ["MOI 0.1 0h", *triplet]]
    hits = by_rule(
        v15.scan(make_book(tmp_path / "moi.xlsx", {"S9a": s1, "S9b": s2})),
        "small_block_cross_sheet_label_conflict",
    )
    assert len(hits) == 1
    assert "moi:" in hits[0]["conflict"]

    # Identical labels (legitimate control reuse) must NOT trigger.
    s3 = [["Condition", "R1", "R2", "R3"], ["MOI 0.01 0h", *triplet]]
    assert not by_rule(
        v15.scan(make_book(tmp_path / "moi_ok.xlsx", {"S9a": s1, "S9b": s3})),
        "small_block_cross_sheet_label_conflict",
    )


def test_worker_v15_wiring_and_rescan_mode(tmp_path, monkeypatch):
    assert len(worker.V15_RULES) == 11
    for r in worker.V15_RULES:
        assert worker.scanner_name({"rule": r, "module": "source_data_v15"}) == f"batch_v15/{r}"

    rng = np.random.default_rng(10287)
    pcs = np.round(rng.uniform(-40.0, 40.0, (5, 10)), 6)
    pcs[3] = pcs[1]
    rows = [["Sample"] + [f"PC{k}" for k in range(1, 11)]] + [
        [f"S{i}"] + [float(v) for v in pcs[i]] for i in range(5)
    ]
    make_book(tmp_path / "pca.xlsx", {"EDFig2": rows})
    monkeypatch.setenv("BATCH_SCAN_MODE", "v15_rescan")
    assert worker.rescan_mode() and worker.v15_rescan_mode()
    hits = worker.scan(tmp_path)
    assert any(h["rule"] == "row_window_duplicate" for h in hits)
    assert all(worker.scanner_name(h).startswith("batch_v15/") for h in hits)
