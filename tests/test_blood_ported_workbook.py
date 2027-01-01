from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import openpyxl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOOD_DIR = REPO_ROOT / "blood_scanner"


def _ensure_blood_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_bin = os.environ.get("BLOOD_SCANNER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    existing = BLOOD_DIR / "blood_scanner"
    if existing.is_file():
        return existing
    blood_cli = (
        shutil.which("blood")
        or str(Path.home() / ".blood" / "toolchains" / "v0.0.26" / "blood")
    )
    if not Path(blood_cli).is_file():
        pytest.skip("blood compiler not installed")
    out_dir = tmp_path_factory.mktemp("blood_bin")
    out_bin = out_dir / "blood_scanner"
    subprocess.run(
        [blood_cli, "build", "--release", "-o", str(out_bin)],
        cwd=str(BLOOD_DIR),
        check=True,
        capture_output=True,
        text=True,
    )
    return out_bin


@pytest.fixture(scope="module")
def blood_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _ensure_blood_binary(tmp_path_factory)


def _scan_files(blood_bin: Path, *paths: Path) -> list[dict]:
    proc = subprocess.run(
        [str(blood_bin), "scan-workbooks", *(str(p) for p in paths)],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    hits = payload.get("hits", [])
    for h in hits:
        assert isinstance(json.loads(h["detail_json"]), dict)
    return hits


def _rules(hits: list[dict]) -> set[str]:
    return {h["rule"] for h in hits}


def _modes(hits: list[dict], rule: str) -> set[str]:
    out: set[str] = set()
    for h in hits:
        if h["rule"] == rule:
            detail = json.loads(h["detail_json"])
            if "mode" in detail:
                out.add(detail["mode"])
    return out


def _col_letter(idx_1based: int) -> str:
    n = idx_1based
    out = ""
    while n > 0:
        n -= 1
        out = chr(65 + (n % 26)) + out
        n //= 26
    return out


def _write_xlsx_raw(
    path: Path,
    sheets: list[tuple[str, list[list[object]]]],
) -> Path:
    """Write minimal OOXML workbook supporting literal cells and (formula, cached_value) tuples."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        wb_sheets = []
        rels = []
        for idx, (name, rows) in enumerate(sheets, start=1):
            wb_sheets.append(
                f'<sheet name="{escape(name)}" sheetId="{idx}" r:id="rId{idx}"/>'
            )
            rels.append(
                f'<Relationship Id="rId{idx}" Target="worksheets/sheet{idx}.xml"/>'
            )
            xml_rows = ["<worksheet><sheetData>"]
            for r_idx, row in enumerate(rows, start=1):
                cells = []
                for c_idx, cell in enumerate(row, start=1):
                    if cell is None:
                        continue
                    ref = f"{_col_letter(c_idx)}{r_idx}"
                    if isinstance(cell, tuple):
                        formula, cached = cell
                        f_body = formula[1:] if formula.startswith("=") else formula
                        cells.append(
                            f'<c r="{ref}"><f>{escape(f_body)}</f><v>{cached}</v></c>'
                        )
                    elif isinstance(cell, (int, float)):
                        cells.append(f'<c r="{ref}"><v>{cell}</v></c>')
                    else:
                        cells.append(
                            f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(cell))}</t></is></c>'
                        )
                xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            xml_rows.append("</sheetData></worksheet>")
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", "".join(xml_rows))
        zf.writestr(
            "xl/workbook.xml",
            f'<workbook><sheets>{"".join(wb_sheets)}</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships>{"".join(rels)}</Relationships>',
        )
    return path


def _write_xlsx_openpyxl(
    path: Path,
    sheets: list[tuple[str, list[list[object]]]],
) -> Path:
    wb = openpyxl.Workbook()
    first = True
    for name, rows in sheets:
        ws = wb.active if first else wb.create_sheet(title=name)
        if first:
            ws.title = name
            first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def _noisy(n: int, seed_mul: int = 17, mod: int = 29, bias: float = 10.13456) -> list[float]:
    state = (seed_mul * 1103515245 + mod * 12345 + 997) & 0x7FFFFFFF
    out: list[float] = []
    for _ in range(n):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        frac = (state % 999983) / 999983.0
        out.append(round(bias + frac * 37.0, 5))
    return out


# ---------------------------------------------------------------------------
# 1. any_position_midpoint_and_sd_mean
# ---------------------------------------------------------------------------


def test_any_position_midpoint_and_sd_mean_tp(blood_bin: Path, tmp_path: Path) -> None:
    a = _noisy(12, 17, 29, 10.1234)
    b = _noisy(12, 31, 41, 14.5678)

    # TP 1A: any_position_midpoint (midpoint placed in col 0, not last col)
    rows_ap: list[list[object]] = [["Sample A", "Sample B", "Sample C"]]
    for i in range(12):
        mid = round(0.5 * (a[i] + b[i]), 5)
        rows_ap.append([mid, a[i], b[i]])
    wb_ap = _write_xlsx_openpyxl(tmp_path / "mp_anypos_tp.xlsx", [("Fig 2a", rows_ap)])
    hits_ap = _scan_files(blood_bin, wb_ap)
    assert "any_position_midpoint_and_sd_mean" in _rules(hits_ap)
    assert "any_position_midpoint" in _modes(hits_ap, "any_position_midpoint_and_sd_mean")

    # TP 1B: non-adjacent column midpoint (separated by unrelated spacer columns)
    c_noise = _noisy(12, 53, 67, 50.1111)
    d_noise = _noisy(12, 71, 83, 80.2222)
    rows_na: list[list[object]] = [["Alpha", "Notes_A", "Beta", "Notes_B", "Gamma"]]
    for i in range(12):
        mid = round(0.5 * (a[i] + b[i]), 5)
        rows_na.append([a[i], c_noise[i], b[i], d_noise[i], mid])
    wb_na = _write_xlsx_openpyxl(tmp_path / "mp_nonadj_tp.xlsx", [("Fig 2b", rows_na)])
    hits_na = _scan_files(blood_bin, wb_na)
    assert "any_position_midpoint_and_sd_mean" in _rules(hits_na)
    assert "non_adjacent_midpoint" in _modes(hits_na, "any_position_midpoint_and_sd_mean")

    # TP 1C: stdev_includes_own_mean (STDEV formula range includes AVERAGE cell)
    rows_sd: list[list[object]] = [["R1", "R2", "R3", "Mean", "SD"]]
    c_rep = _noisy(12, 19, 37, 12.4444)
    for i in range(8):
        r = i + 2
        avg_v = (a[i] + b[i] + c_rep[i]) / 3.0
        sd_v = math.sqrt(
            ((a[i] - avg_v) ** 2 + (b[i] - avg_v) ** 2 + (c_rep[i] - avg_v) ** 2) / 3.0
        )
        rows_sd.append([
            a[i],
            b[i],
            c_rep[i],
            (f"=AVERAGE(A{r}:C{r})", round(avg_v, 5)),
            (f"=STDEV(A{r}:D{r})", round(sd_v, 5)),
        ])
    wb_sd = _write_xlsx_raw(tmp_path / "mp_stdev_own_mean_tp.xlsx", [("Fig 3", rows_sd)])
    hits_sd = _scan_files(blood_bin, wb_sd)
    assert "any_position_midpoint_and_sd_mean" in _rules(hits_sd)
    assert "stdev_includes_own_mean" in _modes(hits_sd, "any_position_midpoint_and_sd_mean")


def test_any_position_midpoint_and_sd_mean_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    a = _noisy(12, 17, 29, 10.1234)
    b = _noisy(12, 31, 41, 14.5678)

    # FP 1A: explicitly labeled Mean/Average/Avg/SD/SEM/Median/Summary/OR-CI columns
    fp_sheets: list[tuple[str, list[list[object]]]] = []
    for idx, hdr in enumerate(["Mean", "Average", "Avg", "SD", "SEM", "Median", "Summary", "OR_95CI_lower"]):
        rows: list[list[object]] = [["Rep1", "Rep2", hdr]]
        for i in range(12):
            rows.append([a[i], b[i], round(0.5 * (a[i] + b[i]), 5)])
        fp_sheets.append((f"S{idx}", rows))

    # FP 1B: axis / uniform step grid
    axis_rows: list[list[object]] = [["GridA", "GridB", "GridC"]]
    for i in range(12):
        axis_rows.append([1.001 + i * 0.25, 1.501 + i * 0.25, 2.001 + i * 0.25])
    fp_sheets.append(("AxisGrid", axis_rows))

    # FP 1C: live Excel formulas supplying the midpoint (even with non-summary header)
    formula_rows: list[list[object]] = [["ColA", "ColB", "ColC"]]
    for i in range(12):
        r = i + 2
        mid = round(0.5 * (a[i] + b[i]), 5)
        formula_rows.append([a[i], b[i], (f"=AVERAGE(A{r}:B{r})", mid)])
    fp_sheets.append(("LiveFormula", formula_rows))

    wb_fp = _write_xlsx_raw(tmp_path / "mp_fp.xlsx", fp_sheets)
    assert "any_position_midpoint_and_sd_mean" not in _rules(_scan_files(blood_bin, wb_fp))


# ---------------------------------------------------------------------------
# 2. cross_panel_sd_scaling
# ---------------------------------------------------------------------------


def test_cross_panel_sd_scaling_tp(blood_bin: Path, tmp_path: Path) -> None:
    m1 = _noisy(14, 13, 29, 15.1234)
    m2 = _noisy(14, 37, 53, 22.8765)
    sd1 = _noisy(14, 19, 31, 1.2345)

    # TP 2A: fixed_fraction_sd (SD = 0.08 * Mean)
    rows_ff: list[list[object]] = [["Mean", "SD"]]
    for mv in m1:
        rows_ff.append([mv, round(0.08 * mv, 6)])
    wb_ff = _write_xlsx_openpyxl(tmp_path / "sd_ff_tp.xlsx", [("Fig 1a", rows_ff)])
    hits_ff = _scan_files(blood_bin, wb_ff)
    assert "cross_panel_sd_scaling" in _rules(hits_ff)
    assert "fixed_fraction_sd" in _modes(hits_ff, "cross_panel_sd_scaling")

    # TP 2B: constant_sd_ratio across two sheets with different means
    s1: list[list[object]] = [["DrugA Mean", "DrugA SD"]]
    s2: list[list[object]] = [["DrugB Mean", "DrugB SD"]]
    for i in range(14):
        s1.append([m1[i], sd1[i]])
        s2.append([m2[i], round(sd1[i] * 1.37, 6)])
    wb_cr = _write_xlsx_openpyxl(tmp_path / "sd_ratio_tp.xlsx", [("Fig 2a", s1), ("Fig 2b", s2)])
    hits_cr = _scan_files(blood_bin, wb_cr)
    assert "cross_panel_sd_scaling" in _rules(hits_cr)
    assert "constant_sd_ratio" in _modes(hits_cr, "cross_panel_sd_scaling")

    # TP 2C: nonzero_sd_at_zero_mean
    s3: list[list[object]] = [["ExpA Mean", "ExpA SD"]]
    s4: list[list[object]] = [["ExpB Mean", "ExpB SD"]]
    sd_diff = _noisy(14, 43, 61, 2.3456)
    for i in range(14):
        s3.append([m1[i], sd1[i]])
        if i < 4:
            s4.append([0.0, round(sd1[i] * 1.25, 6)])
        else:
            s4.append([m2[i], sd_diff[i]])
    wb_zm = _write_xlsx_openpyxl(tmp_path / "sd_zero_mean_tp.xlsx", [("Fig 3a", s3), ("Fig 3b", s4)])
    hits_zm = _scan_files(blood_bin, wb_zm)
    assert "cross_panel_sd_scaling" in _rules(hits_zm)
    assert "nonzero_sd_at_zero_mean" in _modes(hits_zm, "cross_panel_sd_scaling")


def test_cross_panel_sd_scaling_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    m1 = _noisy(14, 13, 29, 15.1234)
    m2 = _noisy(14, 37, 53, 22.8765)
    sd1 = _noisy(14, 19, 31, 1.2345)

    # FP 2A: monotonic SD / axis column
    mono_rows: list[list[object]] = [["Mean", "SD"]]
    for i in range(14):
        mv = 10.0 + i * 2.13
        mono_rows.append([mv, round(0.08 * mv, 6)])

    # FP 2B: shared control across two sheets
    ctrl1: list[list[object]] = [["Control Mean", "Control SD"]]
    ctrl2: list[list[object]] = [["Control Mean", "Control SD"]]
    for i in range(14):
        ctrl1.append([m1[i], sd1[i]])
        ctrl2.append([m2[i], round(sd1[i] * 1.37, 6)])

    # FP 2C: live Excel formulas in SD column
    form_rows: list[list[object]] = [["Mean", "SD"]]
    for i, mv in enumerate(m1):
        r = i + 2
        form_rows.append([mv, (f"=0.08*A{r}", round(0.08 * mv, 6))])

    # FP 2D: chemical element Selenium ("Se") next to As, Fe, Zn
    chem_rows: list[list[object]] = [["As", "Se", "Fe", "Zn"]]
    for i in range(14):
        chem_rows.append([m1[i], round(0.08 * m1[i], 6), m2[i], sd1[i]])

    # FP 2E: proportional unit/normalization scaling (both Mean and SD scale by 1.37)
    prop1: list[list[object]] = [["Raw Mean", "Raw SD"]]
    prop2: list[list[object]] = [["UnitB Mean", "UnitB SD"]]
    for i in range(14):
        prop1.append([m1[i], sd1[i]])
        prop2.append([round(m1[i] * 1.37, 6), round(sd1[i] * 1.37, 6)])

    for name, sheets in [
        ("sd_fp_mono.xlsx", [("Mono", mono_rows)]),
        ("sd_fp_ctrl.xlsx", [("PanelA", ctrl1), ("PanelB", ctrl2)]),
        ("sd_fp_formula.xlsx", [("FormulaSD", form_rows)]),
        ("sd_fp_chem.xlsx", [("Elements", chem_rows)]),
        ("sd_fp_prop.xlsx", [("PropA", prop1), ("PropB", prop2)]),
    ]:
        wb_fp = _write_xlsx_raw(tmp_path / name, sheets)
        assert "cross_panel_sd_scaling" not in _rules(_scan_files(blood_bin, wb_fp)), name


# ---------------------------------------------------------------------------
# 3. row_window_duplicate
# ---------------------------------------------------------------------------


def test_row_window_duplicate_tp_and_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    # TP 3A: PCA / assay sheet with 2 distinct rows sharing an identical 8-col high-precision window
    dup_win = [12.3456, 18.9123, 11.4829, 23.7164, 15.2938, 19.8471, 14.6295, 21.3847]
    other_win = [19.1122, 14.3344, 22.5566, 13.7788, 25.9911, 16.2233, 21.4455, 12.6677]
    tp_rows: list[list[object]] = [
        ["Sample", "PC1", "PC2", "PC3", "PC4", "PC5", "PC6", "PC7", "PC8"],
        ["Subject_A", *dup_win],
        ["Subject_B", *other_win],
        ["Subject_C", *dup_win],
    ]
    wb_tp = _write_xlsx_openpyxl(tmp_path / "rw_tp.xlsx", [("PCA", tp_rows)])
    hits_tp = _scan_files(blood_bin, wb_tp)
    assert "row_window_duplicate" in _rules(hits_tp)

    # FP 3A: low-entropy / binary / 0-100 sparse rows
    sparse_win = [0.0, 100.0, 0.0, 12.3456, 18.9123, 1.0, 14.6295, 21.3847]
    fp_sparse = [
        ["Sample", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
        ["S1", *sparse_win],
        ["S2", *sparse_win],
    ]
    # FP 3B: strictly monotonic rows
    mono_win = [11.1234, 12.2345, 13.3456, 14.4567, 15.5678, 16.6789, 17.7891, 18.8912]
    fp_mono = [
        ["Sample", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
        ["S1", *mono_win],
        ["S2", *mono_win],
    ]
    # FP 3C: shared-control columns
    fp_ctrl = [
        ["Sample", "Ctrl 1", "Ctrl 2", "Ctrl 3", "Ctrl 4", "Ctrl 5", "Ctrl 6", "Ctrl 7", "Ctrl 8"],
        ["S1", *dup_win],
        ["S2", *dup_win],
    ]
    # FP 3D: bioinformatics / miRNA / RNA-seq / annotation table
    fp_bio = [
        ["miRNA_ID", "Sample1_TPM", "Sample2_TPM", "Sample3_TPM", "Sample4_TPM", "Sample5_TPM", "Sample6_TPM", "Sample7_TPM", "Sample8_TPM"],
        ["hsa-miR-21", *dup_win],
        ["hsa-miR-22", *dup_win],
    ]
    # FP 3E: repeated lookup/annotation rows (6+ identical copies)
    fp_lookup: list[list[object]] = [["Row", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]]
    for i in range(7):
        fp_lookup.append([f"Site_{i}", *dup_win])
    # FP 3F: live formula cells in window
    fp_formula: list[list[object]] = [
        ["Sample", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
        ["S1", *dup_win],
        ["S2", (f"=B2", dup_win[0]), *dup_win[1:]],
    ]

    wb_fp = _write_xlsx_raw(
        tmp_path / "rw_fp.xlsx",
        [
            ("Sparse", fp_sparse),
            ("Mono", fp_mono),
            ("SharedCtrl", fp_ctrl),
            ("miRNA_Expr", fp_bio),
            ("LookupJoin", fp_lookup),
            ("FormulaRow", fp_formula),
        ],
    )
    assert "row_window_duplicate" not in _rules(_scan_files(blood_bin, wb_fp))


# ---------------------------------------------------------------------------
# 4. replicate_equals_mean
# ---------------------------------------------------------------------------


def test_replicate_equals_mean_tp(blood_bin: Path, tmp_path: Path) -> None:
    r1 = _noisy(10, 17, 29, 10.1234)
    r2 = _noisy(10, 31, 43, 14.5678)

    # TP 4A: labeled column replicates with 4-decimal precision (q <= 0.001)
    rows_col: list[list[object]] = [["Rep 1", "Rep 2", "Rep 3"]]
    for i in range(10):
        rows_col.append([r1[i], r2[i], round(0.5 * (r1[i] + r2[i]), 5)])
    wb_col = _write_xlsx_openpyxl(tmp_path / "rem_col_tp.xlsx", [("Fig 4a", rows_col)])
    assert "replicate_equals_mean" in _rules(_scan_files(blood_bin, wb_col))

    # TP 4B: unlabeled columns grouped by downstream =AVERAGE(A:C) formula
    rows_ds: list[list[object]] = [["Alpha", "Beta", "Gamma", "GroupMean"]]
    for i in range(10):
        r = i + 2
        m = round(0.5 * (r1[i] + r2[i]), 5)
        rows_ds.append([r1[i], r2[i], m, (f"=AVERAGE(A{r}:C{r})", m)])
    wb_ds = _write_xlsx_raw(tmp_path / "rem_ds_tp.xlsx", [("Fig 4b", rows_ds)])
    assert "replicate_equals_mean" in _rules(_scan_files(blood_bin, wb_ds))

    # TP 4C: row orientation grouped by vertical =AVERAGE(B2:B4) formula
    row_a = [round(v, 4) for v in r1]
    row_b = [round(v, 4) for v in r2]
    row_c = [round(0.5 * (row_a[i] + row_b[i]), 4) for i in range(10)]
    row_avg = [(f"=AVERAGE({_col_letter(i + 2)}2:{_col_letter(i + 2)}4)", row_c[i]) for i in range(10)]
    rows_row: list[list[object]] = [
        ["Replicate", *[f"Gene{i}" for i in range(10)]],
        ["R1", *row_a],
        ["R2", *row_b],
        ["R3", *row_c],
        ["Avg", *row_avg],
    ]
    wb_row = _write_xlsx_raw(tmp_path / "rem_row_tp.xlsx", [("Fig 4c", rows_row)])
    assert "replicate_equals_mean" in _rules(_scan_files(blood_bin, wb_row))


def test_replicate_equals_mean_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    r1 = _noisy(10, 17, 29, 10.1234)
    r2 = _noisy(10, 31, 43, 14.5678)

    # FP 4A: coarse integer / 1-decimal / 2-decimal grids (q > 0.001)
    int_rows: list[list[object]] = [["Rep 1", "Rep 2", "Rep 3"]]
    dec2_rows: list[list[object]] = [["Rep 1", "Rep 2", "Rep 3"]]
    for i in range(10):
        a_i = int(round(r1[i])) * 2
        b_i = int(round(r2[i])) * 2
        int_rows.append([a_i, b_i, (a_i + b_i) // 2])
        a2 = round(r1[i], 2)
        b2 = round(r2[i], 2)
        dec2_rows.append([a2, b2, round(0.5 * (a2 + b2), 2)])

    # FP 4B: explicitly labeled summary/mean header ("Average", "R1 media")
    sum_rows: list[list[object]] = [["Rep 1", "Rep 2", "Average"]]
    it_rows: list[list[object]] = [["Rep 1", "Rep 2", "R1 media"]]
    for i in range(10):
        m = round(0.5 * (r1[i] + r2[i]), 5)
        sum_rows.append([r1[i], r2[i], m])
        it_rows.append([r1[i], r2[i], m])

    # FP 4C: live formula in target column
    form_rows: list[list[object]] = [["Rep 1", "Rep 2", "Rep 3"]]
    for i in range(10):
        r = i + 2
        m = round(0.5 * (r1[i] + r2[i]), 5)
        form_rows.append([r1[i], r2[i], (f"=AVERAGE(A{r}:B{r})", m)])

    # FP 4D: float32-quantized values
    f32_rows: list[list[object]] = [["Rep 1", "Rep 2", "Rep 3"]]
    for i in range(10):
        f1 = round(struct.unpack("<f", struct.pack("<f", 17583.957 + i * 2137.0))[0], 5)
        f2 = round(struct.unpack("<f", struct.pack("<f", 22411.113 + ((i * 7) % 10) * 1841.0))[0], 5)
        fm = round(struct.unpack("<f", struct.pack("<f", 0.5 * (f1 + f2)))[0], 5)
        f32_rows.append([f1, f2, fm])

    wb_fp = _write_xlsx_raw(
        tmp_path / "rem_fp.xlsx",
        [
            ("IntGrid", int_rows),
            ("Dec2Grid", dec2_rows),
            ("AvgHdr", sum_rows),
            ("ItalianMean", it_rows),
            ("LiveFormula", form_rows),
            ("Float32", f32_rows),
        ],
    )
    assert "replicate_equals_mean" not in _rules(_scan_files(blood_bin, wb_fp))


# ---------------------------------------------------------------------------
# 5. rank1_synthetic_replicates
# ---------------------------------------------------------------------------


def test_rank1_synthetic_replicates_tp(blood_bin: Path, tmp_path: Path) -> None:
    m = _noisy(16, 19, 37, 15.1234)

    # TP 5A: rank1_affine_replicates (4 independent-looking replicate columns)
    rows: list[list[object]] = [["Sample A", "Sample B", "Sample C", "Sample D"]]
    for mv in m:
        rows.append([
            round(0.83 * mv + 1.45, 7),
            round(1.16 * mv - 0.92, 7),
            round(0.91 * mv + 0.37, 7),
            round(1.10 * mv - 0.90, 7),
        ])
    wb_tp = _write_xlsx_openpyxl(tmp_path / "rank1_tp.xlsx", [("Fig 5a", rows)])
    hits_tp = _scan_files(blood_bin, wb_tp)
    assert "rank1_synthetic_replicates" in _rules(hits_tp)
    assert "rank1_affine_replicates" in _modes(hits_tp, "rank1_synthetic_replicates")

    # TP 5B: rank1_negative_physical (non-negative physical header with impossible negative rows)
    m_low = [1.2, 1.5] + _noisy(14, 23, 41, 18.2345)
    rows_neg: list[list[object]] = [["Peak Area 1", "Peak Area 2", "Peak Area 3", "Peak Area 4"]]
    for mv in m_low:
        rows_neg.append([
            round(0.85 * mv + 2.50, 7),
            round(1.25 * mv - 3.00, 7),
            round(0.90 * mv + 0.40, 7),
            round(1.00 * mv + 0.10, 7),
        ])
    wb_neg = _write_xlsx_openpyxl(tmp_path / "rank1_neg_tp.xlsx", [("LC-MS", rows_neg)])
    hits_neg = _scan_files(blood_bin, wb_neg)
    assert "rank1_synthetic_replicates" in _rules(hits_neg)
    assert "rank1_negative_physical" in _modes(hits_neg, "rank1_synthetic_replicates")


def test_rank1_synthetic_replicates_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    m = _noisy(16, 19, 37, 15.1234)

    # FP 5A: constant column in block
    const_rows: list[list[object]] = [["Sample A", "Sample B", "Sample C", "Sample D"]]
    for mv in m:
        const_rows.append([round(0.83 * mv + 1.45, 7), round(1.16 * mv - 0.92, 7), 1.0, round(1.01 * mv - 0.53, 7)])

    # FP 5B: derived / normalized / summary / axis headers
    derived_rows: list[list[object]] = [["Normalized A", "Normalized B", "Normalized C", "Normalized D"]]
    sum_rows: list[list[object]] = [["Mean A", "Mean B", "Mean C", "Mean D"]]
    axis_rows: list[list[object]] = [["Time A", "Time B", "Time C", "Time D"]]
    for mv in m:
        vals = [round(0.83 * mv + 1.45, 7), round(1.16 * mv - 0.92, 7), round(0.91 * mv + 0.37, 7), round(1.10 * mv - 0.90, 7)]
        derived_rows.append(vals)
        sum_rows.append(vals)
        axis_rows.append(vals)

    # FP 5C: simple integer scale ratios (1:2:3, zero intercept)
    scale_rows: list[list[object]] = [["ColA", "ColB", "ColC"]]
    for mv in m:
        scale_rows.append([round(mv, 7), round(2.0 * mv, 7), round(3.0 * mv, 7)])

    # FP 5D: live Excel formulas in block
    form_rows: list[list[object]] = [["Sample A", "Sample B", "Sample C", "Sample D"]]
    for i, mv in enumerate(m):
        r = i + 2
        c1 = round(0.83 * mv + 1.45, 7)
        c2 = round(1.16 * mv - 0.92, 7)
        c3 = round(0.91 * mv + 0.37, 7)
        c4 = round(1.10 * mv - 0.90, 7)
        form_rows.append([c1, (f"=A{r}*1.3976-2.9465", c2), c3, c4])

    # FP 5E: duplicate columns (only 2 distinct columns)
    dup_rows: list[list[object]] = [["Sample A", "Sample B", "Sample C"]]
    for mv in m:
        c1 = round(0.83 * mv + 1.45, 7)
        c2 = round(1.34 * mv - 2.90, 7)
        dup_rows.append([c1, c1, c2])

    wb_fp = _write_xlsx_raw(
        tmp_path / "rank1_fp.xlsx",
        [
            ("ConstCol", const_rows),
            ("DerivedHdr", derived_rows),
            ("SummaryHdr", sum_rows),
            ("AxisHdr", axis_rows),
            ("SimpleScale", scale_rows),
            ("LiveFormula", form_rows),
            ("DupCols", dup_rows),
        ],
    )
    assert "rank1_synthetic_replicates" not in _rules(_scan_files(blood_bin, wb_fp))


# ---------------------------------------------------------------------------
# 6. paired_curve_xshift_or_isotherm_grid
# ---------------------------------------------------------------------------


def test_paired_curve_xshift_or_isotherm_grid_tp(blood_bin: Path, tmp_path: Path) -> None:
    # TP 6A: paired_curve_xshift_yaffine
    rows_xs: list[list[object]] = [["Theta_A", "Intensity_A", "Theta_B", "Intensity_B"]]
    for i in range(30):
        x1 = 10.0 + i * 0.5
        x2 = x1 + 12.5
        t = (i - 14.0) / 4.0
        y1 = round(5.0 + 42.0 * math.exp(-0.5 * t * t) + 3.0 * math.sin(i * 0.65), 6)
        y2 = round(1.45 * y1 + 3.2, 6)
        rows_xs.append([x1, y1, x2, y2])
    wb_xs = _write_xlsx_openpyxl(tmp_path / "curve_xshift_tp.xlsx", [("Fig 6a", rows_xs)])
    hits_xs = _scan_files(blood_bin, wb_xs)
    assert "paired_curve_xshift_or_isotherm_grid" in _rules(hits_xs)
    assert "paired_curve_xshift_yaffine" in _modes(hits_xs, "paired_curve_xshift_or_isotherm_grid")

    # TP 6B: isotherm_shared_nonuniform_x_integer_y_offset (adsorption + desorption loop)
    x_ads = [0.00123]
    for i in range(1, 16):
        step = 0.01173 + ((i * 19) % 13) * 0.00891 + (i ** 1.35) * 0.00217
        x_ads.append(round(x_ads[-1] + step, 5))
    x_des = [round(v - 0.00431, 5) for v in reversed(x_ads[:-1])]
    xs_iso = x_ads + x_des
    rows_iso: list[list[object]] = [["P_P0_A", "Uptake_A", "P_P0_B", "Uptake_B"]]
    for idx, xv in enumerate(xs_iso):
        hyst = 4.25 if idx >= len(x_ads) else 0.0
        y1 = round(12.34 + 65.0 * (xv / (0.18 + xv)) + hyst + 0.17 * math.sin(idx * 1.1), 4)
        shift = 15.0 if idx < 18 else 22.0
        y2 = round(y1 + shift, 4)
        rows_iso.append([xv, y1, xv, y2])
    wb_iso = _write_xlsx_openpyxl(tmp_path / "curve_iso_tp.xlsx", [("BET", rows_iso)])
    hits_iso = _scan_files(blood_bin, wb_iso)
    assert "paired_curve_xshift_or_isotherm_grid" in _rules(hits_iso)
    assert "isotherm_shared_nonuniform_x_integer_y_offset" in _modes(
        hits_iso, "paired_curve_xshift_or_isotherm_grid"
    )


def test_paired_curve_xshift_or_isotherm_grid_fp_guards(blood_bin: Path, tmp_path: Path) -> None:
    # FP 6A: monotonic / linear Y curves
    mono_rows: list[list[object]] = [["X1", "SignalA", "X2", "SignalB"]]
    for i in range(30):
        x1 = 10.0 + i * 0.5
        y1 = round(2.0 + 3.0 * x1 + 0.02 * x1 * x1, 6)
        mono_rows.append([x1, y1, x1 + 12.5, round(1.45 * y1 + 3.2, 6)])

    # FP 6B: shared control across two sheets
    c1_rows: list[list[object]] = [["Theta", "Control"]]
    c2_rows: list[list[object]] = [["Theta", "Control"]]
    # FP 6C: live Excel formulas
    f_rows: list[list[object]] = [["Theta1", "SignalA", "Theta2", "SignalB"]]
    # FP 6D: raw vs normalized pair + axis-labeled Y
    rn_rows: list[list[object]] = [["Theta1", "Signal", "Theta2", "Normalized Signal"]]
    ax_rows: list[list[object]] = [["Theta1", "Wavelength", "Theta2", "Wavelength"]]
    for i in range(30):
        r = i + 2
        x1 = 10.0 + i * 0.5
        x2 = x1 + 12.5
        t = (i - 14.0) / 4.0
        y1 = round(5.0 + 42.0 * math.exp(-0.5 * t * t) + 3.0 * math.sin(i * 0.65), 6)
        y2 = round(1.45 * y1 + 3.2, 6)
        c1_rows.append([x1, y1])
        c2_rows.append([x2, y2])
        f_rows.append([x1, y1, (f"=A{r}+12.5", x2), (f"=B{r}*1.45+3.2", y2)])
        rn_rows.append([x1, y1, x2, y2])
        ax_rows.append([x1, y1, x2, y2])

    # FP 6E: stacked/offset-labeled isotherm
    x_ads = [0.00123]
    for i in range(1, 16):
        step = 0.01173 + ((i * 19) % 13) * 0.00891 + (i ** 1.35) * 0.00217
        x_ads.append(round(x_ads[-1] + step, 5))
    xs_iso = x_ads + [round(v - 0.00431, 5) for v in reversed(x_ads[:-1])]
    stack_rows: list[list[object]] = [["P_P0_A", "Uptake_A", "P_P0_B", "Shifted Uptake_B"]]
    for idx, xv in enumerate(xs_iso):
        hyst = 4.25 if idx >= len(x_ads) else 0.0
        y1 = round(12.34 + 65.0 * (xv / (0.18 + xv)) + hyst + 0.17 * math.sin(idx * 1.1), 4)
        stack_rows.append([xv, y1, xv, round(y1 + 15.0, 4)])

    for name, sheets in [
        ("curve_fp_mono.xlsx", [("MonoCurve", mono_rows)]),
        ("curve_fp_ctrl.xlsx", [("Sheet1", c1_rows), ("Sheet2", c2_rows)]),
        ("curve_fp_formula.xlsx", [("LiveForm", f_rows)]),
        ("curve_fp_rawnorm.xlsx", [("RawVsNorm", rn_rows)]),
        ("curve_fp_axisy.xlsx", [("AxisY", ax_rows)]),
        ("curve_fp_stacked.xlsx", [("StackedIso", stack_rows)]),
    ]:
        wb_fp = _write_xlsx_raw(tmp_path / name, sheets)
        assert "paired_curve_xshift_or_isotherm_grid" not in _rules(_scan_files(blood_bin, wb_fp)), name
