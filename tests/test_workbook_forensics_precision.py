from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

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
    blood_cli = shutil.which("blood") or str(Path.home() / ".blood" / "bin" / "blood")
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
    return payload.get("hits", [])


def _rules(hits: list[dict]) -> set[str]:
    return {h["rule"] for h in hits}


def _col_letter(idx_1based: int) -> str:
    n = idx_1based
    out = ""
    while n > 0:
        n -= 1
        out = chr(65 + (n % 26)) + out
        n //= 26
    return out


def _write_xlsx(
    path: Path,
    sheets: list[tuple[str, list[list[object]], str | None]],
) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        wb_sheets = []
        rels = []
        for idx, (name, rows, state) in enumerate(sheets, start=1):
            state_attr = f' state="{escape(state)}"' if state else ""
            wb_sheets.append(
                f'<sheet name="{escape(name)}" sheetId="{idx}"{state_attr} r:id="rId{idx}"/>'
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


def _noisy(n: int, seed_mul: int = 17, mod: int = 29, bias: float = 2.13456) -> list[float]:
    state = (seed_mul * 1103515245 + mod * 12345 + 997) & 0x7FFFFFFF
    out: list[float] = []
    for _ in range(n):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        frac = (state % 999983) / 999983.0
        out.append(round(bias + frac * 37.0, 5))
    return out


def test_missing_token_preserves_header_and_blocks_summary_midpoint_fp(
    blood_bin: Path, tmp_path: Path
) -> None:
    a = _noisy(16, 17, 29, 2.134)
    b = _noisy(16, 7, 31, 1.327)
    rows: list[list[object]] = [["WT-1", "WT-2", "WT-avg", "baseMean", "SIL_MeanRecovery_pct"]]
    for i in range(16):
        if i == 2:
            rows.append(["NaN", "NA", "NaN", "-", "N/A"])
            continue
        mid = (a[i] + b[i]) * 0.5
        rows.append([a[i], b[i], mid, mid, mid])
    fp_book = _write_xlsx(tmp_path / "summary_midpoints.xlsx", [("Table S2", rows, None)])
    hits = _scan_files(blood_bin, fp_book)
    assert "exact_midpoint" not in _rules(hits)
    assert "constant_offset_midpoint" not in _rules(hits)

    tp_rows: list[list[object]] = [["Sample A", "Sample B", "Sample C"]]
    for i in range(14):
        tp_rows.append([a[i], b[i], (a[i] + b[i]) * 0.5])
    tp_book = _write_xlsx(tmp_path / "tp_midpoint.xlsx", [("Fig 2a", tp_rows, None)])
    assert "exact_midpoint" in _rules(_scan_files(blood_bin, tp_book))


def test_disclosed_normalization_unit_zscore_and_baseline_fp_vs_tp(
    blood_bin: Path, tmp_path: Path
) -> None:
    x = _noisy(26, 17, 29, 5.134)
    total_x = sum(x)
    mean_x = total_x / len(x)
    sd_x = (sum((v - mean_x) ** 2 for v in x) / len(x)) ** 0.5
    lo_x, hi_x = min(x), max(x)

    fp_rows: list[list[object]] = [[
        "RawIntensity",
        "Normalized_pct",
        "Z_score_raw",
        "|log2FC|",
        "sample-blank",
        "UnitConv_400",
        "SumProp",
        "MinMax01",
    ]]
    for i, v in enumerate(x):
        fp_rows.append([
            v,
            v * 1.732 if i < 22 else None,
            (v - mean_x) / sd_x,
            v * 1.732 + 2.1,
            v - 4.5 if i < 22 else None,
            v / 400.0 if i < 22 else None,
            v / total_x if i < 22 else None,
            (v - lo_x) / (hi_x - lo_x),
        ])
    fp_book = _write_xlsx(tmp_path / "norm_fp.xlsx", [("Data", fp_rows, None)])
    fp_rules = _rules(_scan_files(blood_bin, fp_book))
    assert "partial_column_scale" not in fp_rules
    assert "partial_column_shift" not in fp_rules
    assert "partial_column_affine" not in fp_rules

    tp_rows: list[list[object]] = [["Alpha", "Gamma", "Delta", "Epsilon"]]
    for i, v in enumerate(x):
        tp_rows.append([
            v,
            v * 1.732 if i < 22 else None,
            v * 1.732 + 2.1,
            v + 4.5 if i < 22 else None,
        ])
    tp_book = _write_xlsx(tmp_path / "norm_tp.xlsx", [("Data", tp_rows, None)])
    tp_rules = _rules(_scan_files(blood_bin, tp_book))
    assert "partial_column_scale" in tp_rules
    assert "partial_column_shift" in tp_rules
    assert "partial_column_affine" in tp_rules


def test_formula_override_matches_literal_and_dilution_seed_vs_true_tamper(
    blood_bin: Path, tmp_path: Path
) -> None:
    x = _noisy(16, 17, 29, 2.134)
    fp_rows: list[list[object]] = [["Input", "Doubled", "Dilution", "BonfP"]]
    for i, v in enumerate(x):
        r = i + 2
        a_val = 4999.5 if i == 6 else v
        doubled: object = 9999.0 if i == 6 else (f"=A{r}*2", a_val * 2.0)
        dilution: object = 50000.0 if i == 15 else (f"=C{r+1}/3", 50000.0 / (3 ** (15 - i)))
        bonf: object = 1.0 if i == 6 else (f"=A{r}*0.01", a_val * 0.01)
        fp_rows.append([a_val, doubled, dilution, bonf])
    fp_book = _write_xlsx(tmp_path / "override_fp.xlsx", [("Sheet1", fp_rows, None)])
    assert "workbook_formula_override" not in _rules(_scan_files(blood_bin, fp_book))

    tp_rows: list[list[object]] = [["Input", "Doubled"]]
    for i, v in enumerate(x):
        r = i + 2
        doubled = 9999.0 if i == 6 else (f"=A{r}*2", v * 2.0)
        tp_rows.append([v, doubled])
    tp_book = _write_xlsx(tmp_path / "override_tp.xlsx", [("Sheet1", tp_rows, None)])
    assert "workbook_formula_override" in _rules(_scan_files(blood_bin, tp_book))


def test_axis_genomic_inset_shared_control_and_sawtooth_fp_vs_tp(
    blood_bin: Path, tmp_path: Path
) -> None:
    vals = _noisy(24, 17, 29, 3.412)
    dates = [44100 + ((i * 7) % 29) * 3 for i in range(24)]
    sawtooth = [float(i % 12) * 0.25 + 1.0 for i in range(48)]
    s1_rows: list[list[object]] = [[
        "Probe.Start",
        "Probe.End",
        "Forward read count",
        "Reverse read count",
        "pentavalent2_dt",
        "Control",
        "Electric field",
    ]]
    for i in range(24):
        s1_rows.append([vals[i], vals[i], int(vals[i] * 100), int(vals[i] * 100), dates[i], vals[i], vals[i]])
    s2_rows: list[list[object]] = [["Control", "Electric field"]]
    for i in range(24):
        s2_rows.append([vals[i], vals[i]])
    s3_rows: list[list[object]] = [["WaveletGrid"]] + [[v] for v in sawtooth]

    fp_book = _write_xlsx(
        tmp_path / "axis_shared_ctrl_fp.xlsx",
        [
            ("Fig. 1b", s1_rows, None),
            ("Inset of Fig. 1b", s2_rows, None),
            ("Fig 2b", s2_rows, None),
            ("EXAFS", s3_rows, None),
        ],
    )
    fp_rules = _rules(_scan_files(blood_bin, fp_book))
    assert "duplicate_column" not in fp_rules
    assert "offset_clone_splice" not in fp_rules

    tp_book = _write_xlsx(
        tmp_path / "dup_tp.xlsx",
        [
            ("Fig 1", [["DrugA"]] + [[v] for v in vals], None),
            ("Fig 2", [["DrugB"]] + [[v] for v in vals], None),
        ],
    )
    tp_rules = _rules(_scan_files(blood_bin, tp_book))
    assert "duplicate_column" in tp_rules
    assert "offset_clone_splice" in tp_rules


def test_float32_quantization_zero_offset_and_zero_tp_rules_hardened(
    blood_bin: Path, tmp_path: Path
) -> None:
    f32_vals = [
        round(struct.unpack("<f", struct.pack("<f", 17583.957 + i * 2137.0))[0], 5)
        for i in range(16)
    ]
    f32_book = _write_xlsx(
        tmp_path / "f32_fp.xlsx",
        [("Proteomics", [["Intensity"]] + [[v] for v in f32_vals], None)],
    )
    assert "within_column_shifted_tails" not in _rules(_scan_files(blood_bin, f32_book))

    tails = [10.48371, 14.91823, 18.73924, 11.29418, 15.61847, 13.84293]
    xft_fp = _write_xlsx(
        tmp_path / "xft_zero_offset_fp.xlsx",
        [
            ("Sheet1", [["SampleA"]] + [[v] for v in tails], None),
            ("Sheet2", [["SampleB"]] + [[v + 1e-15] for v in tails], None),
        ],
    )
    assert "cross_sheet_fractional_tail" not in _rules(_scan_files(blood_bin, xft_fp))

    offsets = [2.0, 3.0, -3.0, 5.0, 4.0, -2.0]
    xft_tp = _write_xlsx(
        tmp_path / "xft_tp.xlsx",
        [
            ("Sheet1", [["SampleA"]] + [[v] for v in tails], None),
            ("Sheet2", [["SampleB"]] + [[v + d] for v, d in zip(tails, offsets)], None),
        ],
    )
    assert "cross_sheet_fractional_tail" in _rules(_scan_files(blood_bin, xft_tp))

    hidden_book = _write_xlsx(
        tmp_path / "hidden_fp_tp.xlsx",
        [
            ("Visible", [["Val"]] + [[float(i)] for i in range(1, 25)], None),
            ("WorkingCopy", [["Val"]] + [[float(i)] for i in range(1, 25)], "hidden"),
            ("Hidden", [["Val"]] + [[float(i)] for i in range(1, 25)], "veryHidden"),
        ],
    )
    assert "xlsx_very_hidden_sheet" not in _rules(_scan_files(blood_bin, hidden_book))

    vh_tp_book = _write_xlsx(
        tmp_path / "very_hidden_tp.xlsx",
        [
            ("Visible", [["Val"]] + [[float(i)] for i in range(1, 25)], None),
            ("UnpublishedRaw", [["Val"]] + [[float(i)] for i in range(1, 25)], "veryHidden"),
        ],
    )
    assert "xlsx_very_hidden_sheet" in _rules(_scan_files(blood_bin, vh_tp_book))


def test_replicate_and_affine_formula_fp_vs_tp(blood_bin: Path, tmp_path: Path) -> None:
    x = _noisy(15, 19, 31, 50.123)
    fp_rows: list[list[object]] = [
        ["Raw", "Ratio T2.16/WT", "Adj R2 by DE status", "Net Affy Expression Value", "V vs SHE (V)", "DeltaAIC"],
        ["Val", "R1", "Val", "Val", "Val", "Val"],
    ]
    for i, v in enumerate(x):
        r = i + 3
        fp_rows.append([
            v,
            (f"=A{r}/$A$3", v / x[0]),
            (f"=MEDIAN(A3:A17)", x[7]),
            (f"=A{r}-47.63", v - 47.63),
            (f"=A{r}+0.242", v + 0.242),
            (f"=A{r}-461.97", v - 461.97),
        ])
    fp_book = _write_xlsx(tmp_path / "rep_formula_fp.xlsx", [("Data", fp_rows, None)])
    fp_rules = _rules(_scan_files(blood_bin, fp_book))
    assert "raw_replicate_formula" not in fp_rules
    assert "affine_replicate_formula" not in fp_rules

    tp_rows: list[list[object]] = [["Alpha", "Rep 1", "Blended LED Spectrum (B)"]]
    for i, v in enumerate(x):
        r = i + 2
        tp_rows.append([v, (f"=A{r}+54", v + 54.0), (f"=A{r}+2500", v + 2500.0)])
    tp_book = _write_xlsx(tmp_path / "rep_formula_tp.xlsx", [("Fig 1", tp_rows, None)])
    tp_rules = _rules(_scan_files(blood_bin, tp_book))
    assert "raw_replicate_formula" in tp_rules
    assert "affine_replicate_formula" in tp_rules


def test_zero_tp_and_tail_rules_fp_vs_tp(blood_bin: Path, tmp_path: Path) -> None:
    tiny_p = [1e-16 * ((i * 7) % 13 + 1) for i in range(18)]
    tiny_q = [1e-14 * ((i * 11) % 17 + 1) for i in range(18)]
    zeros_then_fine = [0.0] * 12 + _noisy(12, 23, 37, 1.23456)
    time_axis = [round(0.0002 + i * 0.1, 6) for i in range(36)]
    vals = _noisy(20, 29, 41, 10.12345)
    vals2 = _noisy(20, 31, 43, 12.67891)
    vals3 = _noisy(20, 37, 47, 15.23456)
    vals_perm = vals[7:] + vals[:7]
    idv_fp = _write_xlsx(
        tmp_path / "zero_tp_fp.xlsx",
        [
            (
                "Main",
                [["TinyA", "TinyB", "RPM", "Time (s)", "AveExpr", "WT", "Ctrl", "Vehicle"]]
                + [
                    [
                        tiny_p[i] if i < 18 else None,
                        tiny_q[i] if i < 18 else None,
                        zeros_then_fine[i] if i < 24 else None,
                        time_axis[i],
                        vals[i] if i < 20 else None,
                        vals[i] if i < 20 else None,
                        vals2[i] if i < 20 else None,
                        vals3[i] if i < 20 else None,
                    ]
                    for i in range(36)
                ],
                None,
            ),
            (
                "PCA",
                [["AveExpr", "WT", "Ctrl", "Vehicle"]]
                + [
                    [vals_perm[i], vals[i], vals2[i], vals3[i]]
                    for i in range(20)
                ],
                None,
            ),
        ],
    )
    fp_rules = _rules(_scan_files(blood_bin, idv_fp))
    assert "identical_difference_vectors" not in fp_rules
    assert "precision_cliff_splice" not in fp_rules
    assert "fractional_tail_clone" not in fp_rules
    assert "duplicate_replicate_block" not in fp_rules
    assert "multiset_permutation_clone" not in fp_rules

    tp_vals = [
        0.613253, 0.223411, 0.843628, 0.325697, 0.893621, 0.683417, 0.962158, 0.724628,
        0.983642, 0.734821, 0.138472, 0.378124, 0.812734, 0.731423, 0.128431, 0.918413,
        0.263181, 0.738102, 0.909832, 0.284763,
    ]
    tp_rows: list[list[object]] = [["CondA", "CondB", "CondC", "CondD", "CondE"]]
    for i, v in enumerate(tp_vals):
        cliff = v if i < 10 else round(v, 1)
        tp_rows.append([v, v + (i + 1), tp_vals[(i * 7) % 20], cliff, v * 2.5 + 8.0])
    tp_book = _write_xlsx(tmp_path / "zero_tp_tp.xlsx", [("Data", tp_rows, None)])
    tp_rules = _rules(_scan_files(blood_bin, tp_book))
    assert "identical_difference_vectors" in tp_rules
    assert "precision_cliff_splice" in tp_rules
    assert "fractional_tail_clone" in tp_rules
    assert "multiset_permutation_clone" in tp_rules

