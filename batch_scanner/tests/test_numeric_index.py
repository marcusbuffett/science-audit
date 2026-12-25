"""Unit and synthetic end-to-end tests for Cross-Paper Numerical & Curve Index ('Shazam for Source Data')."""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import openpyxl
import pytest
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from batch_scanner import numeric_index as ni
from batch_scanner.detectors import source_data_forensics_v10 as v10
from scripts import cross_paper_numeric_index as cpni


# ---------------------------------------------------------------------------
# Helpers to build synthetic XLSX workbooks & staged paper directories
# ---------------------------------------------------------------------------


def _write_xlsx(
    path: Path,
    sheets: dict[str, dict[str, Sequence[float]]],
    *,
    creator: str = "",
    last_modified_by: str = "",
    created_iso: str = "",
    workbook_uid: str = "",
    custom_styles_comment: str = "",
    calc_chain_xml: str = "",
) -> Path:
    """Create a realistic OOXML .xlsx workbook with optional forensic metadata."""
    wb = openpyxl.Workbook()
    first = True
    for sname, cols in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=sname)
        ws.title = sname
        first = False
        for c_idx, (header, vals) in enumerate(cols.items(), start=1):
            ws.cell(row=1, column=c_idx, value=header)
            for r_idx, v in enumerate(vals, start=2):
                ws.cell(row=r_idx, column=c_idx, value=float(v))
    if creator:
        wb.properties.creator = creator
    if last_modified_by:
        wb.properties.lastModifiedBy = last_modified_by
    if created_iso:
        wb.properties.created = datetime.fromisoformat(
            created_iso.replace("Z", "+00:00")
        ).astimezone(timezone.utc).replace(tzinfo=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)

    # Optionally patch OOXML ZIP parts for Track 4 genealogy tests (xr:uid, styles, calcChain)
    if workbook_uid or custom_styles_comment or calc_chain_xml:
        tmp_path = path.with_suffix(".patched.xlsx")
        with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(
            tmp_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            has_calc_chain = False
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "xl/workbook.xml" and workbook_uid:
                    txt = data.decode("utf-8")
                    txt = txt.replace(
                        "<workbook ",
                        '<workbook xmlns:xr="http://schemas.microsoft.com/office/spreadsheetml/2014/revision" '
                        f'xr:uid="{workbook_uid}" ',
                        1,
                    )
                    data = txt.encode("utf-8")
                elif item.filename == "xl/styles.xml" and custom_styles_comment:
                    txt = data.decode("utf-8")
                    # Inject custom style element so normalized styles_sha256 reflects a unique template
                    txt = txt.replace(
                        "</styleSheet>",
                        f'<extLst><ext uri="{{{custom_styles_comment}}}"/></extLst></styleSheet>',
                        1,
                    )
                    data = txt.encode("utf-8")
                elif item.filename == "xl/calcChain.xml":
                    has_calc_chain = True
                zout.writestr(item, data)
            if calc_chain_xml and not has_calc_chain:
                zout.writestr("xl/calcChain.xml", calc_chain_xml.encode("utf-8"))
        tmp_path.replace(path)
    return path


def _make_staged_paper(
    staged_root: Path,
    paper_id: str,
    *,
    doi: str,
    title: str,
    authors: list[str],
    books: dict[str, dict[str, dict[str, Sequence[float]]]],
    book_kwargs: dict[str, dict] | None = None,
    article_type: str = "research-article",
    year: int = 2023,
    journal: str = "Test Journal",
) -> Path:
    pdir = staged_root / paper_id
    pdir.mkdir(parents=True, exist_ok=True)
    bk_kw = book_kwargs or {}
    for fname, sheets in books.items():
        _write_xlsx(pdir / fname, sheets, **bk_kw.get(fname, {}))
    manifest = {
        "pmcid": paper_id,
        "doi": doi,
        "title": title,
        "authors": authors,
        "year": year,
        "journal": journal,
        "article_type": article_type,
        "staged_files": len(books),
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return pdir


def _make_measurement_series(seed: int, n: int = 40) -> np.ndarray:
    """High-entropy non-axis experimental measurement column with >=4 decimal precision."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0, n)
    y = 12.5 + 3.4 * np.sin(1.9 * t + seed) + 1.8 * np.cos(3.3 * t) + rng.normal(0.0, 1.15, n)
    return np.round(y, 5)


def _make_smooth_spectrum(seed: int, n: int = 200) -> np.ndarray:
    """Realistic multi-peak spectrum with correlated instrument texture for resampling tests."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, n)
    wiggle = gaussian_filter1d(rng.normal(0.0, 0.09, n), sigma=1.3)
    y = (
        1.6 * np.exp(-((t - 2.2) / 0.55) ** 2)
        + 2.3 * np.exp(-((t - 5.7) / 0.78) ** 2)
        + 1.0 * np.exp(-((t - 8.2) / 0.42) ** 2)
        + 0.35 * np.sin(3.9 * t + seed) * np.exp(-0.12 * t)
        + wiggle
    )
    return np.round(y, 6)


def _run_full_pipeline(staged_dir: Path, work_dir: Path, *, max_df: int = 15) -> tuple[dict, dict, list[dict]]:
    shards_dir = work_dir / "shards"
    ext = cpni.extract_staged_corpus(staged_dir, shards_dir, workers=1)
    idx = cpni.compact_and_index(work_dir, shards_dir=shards_dir, max_df=max_df, force_numpy=True)
    qv = cpni.query_and_verify(
        work_dir,
        staged_dir=staged_dir,
        max_df=max_df,
        enrich_db=False,
        enrich_crossref=False,
        write_db=True,
        dry_run=True,
    )
    hits_path = Path(qv["out"])
    hits = [
        json.loads(line)
        for line in hits_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return ext, idx, hits


# ---------------------------------------------------------------------------
# Stage-1 Unit Tests: FP Defenses, Benchmarks, Emitter, Loaded-Sheets Reuse
# ---------------------------------------------------------------------------


def test_stage1_negative_filters_axes_monotonic_low_denom_dates(tmp_path: Path):
    """Negative benchmarks: x-axes, smooth monotonic rank curves, Excel dates, low-denom grids."""
    n = 40
    wb_path = _write_xlsx(
        tmp_path / "negatives.xlsx",
        {
            "Sheet1": {
                "Time (min)": np.arange(0, n * 5, 5, dtype=float),
                "Wavelength (nm)": np.linspace(350.0, 750.0, n),
                "MonotonicRank": np.linspace(0.0, 1.0, n) ** 2.3,  # smooth monotonic, std(d2 z) < 0.015
                "LogSpacing": np.geomspace(1.0, 1000.0, n),
                "ExcelDates": np.arange(44100.0, 44100.0 + n, 1.0),
                "LowDenomGrid": np.array([(i % 12) / 4.0 + (i // 12) for i in range(n)], dtype=float),
                "Mean_Expression": _make_measurement_series(11, n),  # SUMMARY_COLUMN
                "ShortSeries": _make_measurement_series(12, 8),  # L < 10
                "ValidFluorescence": _make_measurement_series(13, n),
            }
        },
    )
    meta = {"paper_id": "PMC10001", "doi": "10.1000/neg1", "title": "Negative filter test"}
    rec = ni.extract_paper_numeric_records(meta, [wb_path])

    indexed_headers = [c.header for c in rec.cols if c.window_tag == "full"]
    assert indexed_headers == ["ValidFluorescence"]
    assert rec.rejected_columns.get("axis_header", 0) >= 2
    assert rec.rejected_columns.get("smooth_monotonic", 0) >= 1
    assert rec.rejected_columns.get("excel_dates", 0) >= 1
    assert rec.rejected_columns.get("low_denom_grid", 0) >= 1
    assert rec.rejected_columns.get("summary_header", 0) >= 1
    assert rec.rejected_columns.get("too_short", 0) >= 1


def test_stage1_emitter_roundtrip_and_loaded_sheets_reuse(tmp_path: Path):
    """Verify NumericIndexEmitter auto-flush, zstd Parquet provenance, and loaded_sheets reuse."""
    wb1 = _write_xlsx(
        tmp_path / "b1.xlsx",
        {"Data": {"Absorbance_A": _make_measurement_series(21, 120)}},
        workbook_uid="{11111111-2222-3333-4444-555555555555}",
        creator="Alice Researcher",
    )
    wb2 = _write_xlsx(
        tmp_path / "b2.xlsx",
        {"Data": {"Absorbance_B": _make_measurement_series(22, 30)}},
        workbook_uid="{00000000-000D-0000-FFFF-FFFF00000000}",  # sentinel must be stripped!
    )

    # Pre-load sheets via v10 to verify zero-reparse reuse
    budget = [v10.PAPER_CELLS]
    preloaded = list(v10.load(wb1, wb1.name, budget))

    out_dir = tmp_path / "shards"
    with ni.NumericIndexEmitter(out_dir, flush_every_papers=1, worker_id="testw") as em:
        c1 = em.add_paper(
            {"paper_id": "PMC1", "doi": "10.1/a", "title": "Alpha Study"},
            [wb1],
            loaded_sheets=preloaded,
        )
        c2 = em.add_paper(
            {"paper_id": "PMC2", "doi": "10.1/b", "title": "Beta Study"},
            [wb2],
        )

    # L=120 >= 100 emits 1 full + 3 overlapping half-windows = 4 cols rows
    assert c1["cols"] == 4
    assert c2["cols"] == 1
    assert len(em.written_shards["meta"]) == 2

    meta_tbl = ni.read_numeric_shards(out_dir, "meta")
    cols_tbl = ni.read_numeric_shards(out_dir, "cols")
    sh_tbl = ni.read_numeric_shards(out_dir, "shingles")
    assert meta_tbl.num_rows == 2
    assert cols_tbl.num_rows == 5
    assert sh_tbl.num_rows > 0

    meta_rows = {r["paper_id"]: r for r in meta_tbl.to_pylist()}
    assert meta_rows["PMC1"]["workbook_uid"] == "{11111111-2222-3333-4444-555555555555}"
    assert meta_rows["PMC2"]["workbook_uid"] == ""  # Excel sentinel UID stripped!

    with pytest.raises(ValueError, match="Extractor version mismatch"):
        ni.read_numeric_shards(out_dir, "meta", expected_extractor_version="wrong_v0")


# ---------------------------------------------------------------------------
# End-to-End Positive Benchmarks (All 4 Stage-3 Gates)
# ---------------------------------------------------------------------------


def test_e2e_positive_exact_and_affine_and_cropped_and_drift(tmp_path: Path):
    """Positive benchmarks: exact copy, affine 1.37*x - 4.2, cropped shift, and linear drift."""
    staged = tmp_path / "staged"
    x_exact = _make_measurement_series(101, 35)
    x_affine = _make_measurement_series(102, 42)
    x_drift = _make_measurement_series(103, 36)

    # Paper A: originals
    _make_staged_paper(
        staged,
        "PMC20001",
        doi="10.1000/paper.a",
        title="Mitochondrial calcium dynamics in hepatic carcinoma",
        authors=["Alice Smith", "Bob Chen"],
        books={
            "source_a.xlsx": {
                "Fig1": {
                    "Signal_Exact": x_exact,
                    "Signal_Affine": x_affine,
                    "Signal_Drift": x_drift,
                }
            }
        },
    )
    # Paper B: exact copy, affine 1.37*x - 4.2 (cropped rows 5..39!), and linear drift 0.85*x + 0.12*i + 3.0
    _make_staged_paper(
        staged,
        "PMC20002",
        doi="10.1000/paper.b",
        title="Neuroprotective signaling in zebrafish retina",
        authors=["Carlos Diaz", "Diana Patel"],
        books={
            "source_b.xlsx": {
                "Fig2": {
                    "Reused_Exact": x_exact,
                    "Reused_Affine_Cropped": np.round(1.37 * x_affine[5:39] - 4.2, 5),
                    "Reused_Drift": np.round(
                        0.85 * x_drift + 0.12 * np.arange(len(x_drift)) + 3.0, 5
                    ),
                }
            }
        },
    )

    _, idx, hits = _run_full_pipeline(staged, tmp_path / "work")
    assert idx["n_shingle_partitions"] >= 1
    assert len(hits) >= 3

    by_header_b = {h["evidence_json"]["header_b"]: h for h in hits}
    assert "Reused Exact" in by_header_b
    assert "Reused Affine Cropped" in by_header_b
    assert "Reused Drift" in by_header_b

    for hdr, expected_mode in (
        ("Reused Exact", "exact_copy"),
        ("Reused Affine Cropped", "affine"),
        ("Reused Drift", "linear_drift_affine"),
    ):
        hit = by_header_b[hdr]
        assert hit["scanner_name"] == cpni.RULE_COLUMN_AFFINE
        ev = hit["evidence_json"]
        assert ev["author_relation"] == "unrelated_authors"
        assert ev["priority"] == 1
        ver = ev["verification"]
        assert ver["mode"] == expected_mode
        assert ver["corr_d2"] >= cpni.VERIFY_MIN_CORR_D2
        assert ver["hp_ncc"] >= cpni.VERIFY_MIN_HP_NCC
        assert ver["p_value"] <= cpni.VERIFY_MAX_P_VALUE


def test_e2e_positive_resampled_curve_200_to_320(tmp_path: Path):
    """Positive benchmark: 200-pt spectrum resampled to 320 pts + affine transformed."""
    staged = tmp_path / "staged"
    y200 = _make_smooth_spectrum(201, n=200)
    t200 = np.linspace(0.0, 1.0, 200)
    t320 = np.linspace(0.0, 1.0, 320)
    y320 = np.round(-1.45 * np.interp(t320, t200, y200) + 5.8, 6)  # also sign-flipped!

    # Add an unrelated smooth spectrum to ensure no false positives
    y_other = _make_smooth_spectrum(202, n=240)

    _make_staged_paper(
        staged,
        "PMC30001",
        doi="10.1000/curve.a",
        title="Raman spectroscopy of graphene oxide nanosheets",
        authors=["Elena Novak"],
        books={"spec_a.xlsx": {"Raman": {"Intensity_GO": y200}}},
    )
    _make_staged_paper(
        staged,
        "PMC30002",
        doi="10.1000/curve.b",
        title="Photoluminescence of perovskite quantum dots",
        authors=["Frank Miller"],
        books={
            "spec_b.xlsx": {
                "PL": {
                    "Intensity_Perovskite": y320,
                    "Intensity_Control": y_other,
                }
            }
        },
    )

    _, idx, hits = _run_full_pipeline(staged, tmp_path / "work")
    assert idx["n_curve_indexed"] >= 3
    curve_hits = [h for h in hits if h["scanner_name"] == cpni.RULE_CURVE_REUSE]
    assert len(curve_hits) == 1
    ev = curve_hits[0]["evidence_json"]
    assert ev["header_a"] == "Intensity GO"
    assert ev["header_b"] == "Intensity Perovskite"
    assert ev["verification"]["corr_d2"] >= cpni.VERIFY_MIN_CORR_D2
    assert ev["verification"]["hp_ncc"] >= cpni.VERIFY_MIN_HP_NCC
    assert ev["verification"]["p_value"] <= cpni.VERIFY_MAX_P_VALUE
    assert ev["verification"]["sign"] == -1  # sign flip recovered!


def test_e2e_positive_row_shuffled_clinical_column(tmp_path: Path):
    """Positive benchmark: row-shuffled clinical biomarker column matched via MinHash LSH."""
    staged = tmp_path / "staged"
    rng = np.random.default_rng(301)
    vals = np.round(rng.uniform(12.0, 98.0, 28), 3)
    shuffled = rng.permutation(vals)

    _make_staged_paper(
        staged,
        "PMC40001",
        doi="10.1000/clin.a",
        title="Serum IL-6 biomarker cohort in sepsis patients",
        authors=["Grace Lee"],
        books={"cohort_a.xlsx": {"Patients": {"Serum_IL6": vals}}},
    )
    _make_staged_paper(
        staged,
        "PMC40002",
        doi="10.1000/clin.b",
        title="Plasma CRP levels in postoperative recovery",
        authors=["Henry Wang"],
        books={"cohort_b.xlsx": {"Cohort": {"Plasma_CRP": shuffled}}},
    )

    _, _, hits = _run_full_pipeline(staged, tmp_path / "work")
    shuf_hits = [
        h
        for h in hits
        if h["scanner_name"] == cpni.RULE_COLUMN_AFFINE
        and h["evidence_json"]["verification"]["mode"] == "row_shuffled_multiset"
    ]
    assert len(shuf_hits) == 1
    ver = shuf_hits[0]["evidence_json"]["verification"]
    assert ver["n_shared_unique"] == 28
    assert ver["p_value"] <= cpni.VERIFY_MAX_P_VALUE


def test_e2e_positive_integer_edited_fractional_tail(tmp_path: Path):
    """Positive benchmark: integer-edited x mod 1 column caught by Track 3 tail gate."""
    staged = tmp_path / "staged"
    rng = np.random.default_rng(401)
    base = np.round(rng.uniform(10.0, 50.0, 25), 4)
    # Perturb every integer part by distinct nonzero integers while keeping exact fractional tails!
    int_shifts = rng.choice([-9, -6, -3, 4, 7, 11, 14], size=25)
    edited = np.round(base + int_shifts, 4)

    _make_staged_paper(
        staged,
        "PMC50001",
        doi="10.1000/tail.a",
        title="Enzyme kinetics under acidic stress",
        authors=["Irene Kim"],
        books={"kin_a.xlsx": {"Assay": {"Activity_WT": base}}},
    )
    _make_staged_paper(
        staged,
        "PMC50002",
        doi="10.1000/tail.b",
        title="Metabolic flux in drought-tolerant maize",
        authors=["Jack Brown"],
        books={"kin_b.xlsx": {"Flux": {"Flux_Mutant": edited}}},
    )

    _, _, hits = _run_full_pipeline(staged, tmp_path / "work")
    tail_hits = [h for h in hits if h["scanner_name"] == cpni.RULE_TAIL_DX_REUSE]
    assert len(tail_hits) == 1
    ver = tail_hits[0]["evidence_json"]["verification"]
    assert ver["mode"] == "integer_edited_fractional_tail"
    assert ver["n_tail_matches"] == 25
    assert ver["n_integer_part_edits"] == 25
    assert ver["p_value"] <= cpni.VERIFY_MAX_P_VALUE


def test_e2e_positive_ooxml_workbook_genealogy_cloned_styles_and_uid(tmp_path: Path):
    """Positive benchmark: cloned styles.xml + xr:uid across completely different numerical data."""
    staged = tmp_path / "staged"
    shared_uid = "{A1B2C3D4-E5F6-4789-ABCD-0123456789AB}"
    shared_style = "CUSTOM-LAB-TEMPLATE-STYLE-UUID-998877"

    _make_staged_paper(
        staged,
        "PMC60001",
        doi="10.1000/gen.a",
        title="Antitumor efficacy of compound alpha in lung xenografts",
        authors=["Laura Adams"],
        books={"s1.xlsx": {"TumorVol": {"GroupA": _make_measurement_series(601, 25)}}},
        book_kwargs={
            "s1.xlsx": {
                "workbook_uid": shared_uid,
                "custom_styles_comment": shared_style,
                "creator": "FactoryTemplateAuthor",
                "created_iso": "2022-05-14T09:12:33Z",
            }
        },
    )
    _make_staged_paper(
        staged,
        "PMC60002",
        doi="10.1000/gen.b",
        title="Cardioprotective properties of extract beta in rats",
        authors=["Martin Clark"],
        books={"s2.xlsx": {"HeartRate": {"GroupB": _make_measurement_series(602, 25)}}},
        book_kwargs={
            "s2.xlsx": {
                "workbook_uid": shared_uid,
                "custom_styles_comment": shared_style,
                "creator": "FactoryTemplateAuthor",
                "created_iso": "2022-05-14T09:12:33Z",
            }
        },
    )

    _, _, hits = _run_full_pipeline(staged, tmp_path / "work")
    gen_hits = [h for h in hits if h["scanner_name"] == cpni.RULE_WORKBOOK_GENEALOGY]
    assert len(gen_hits) == 1
    ev = gen_hits[0]["evidence_json"]
    ver = ev["verification"]
    assert ver["mode"] == "cloned_workbook_uid"
    assert "workbook_uid" in ver["matched_signals"]
    assert "styles_sha256" in ver["matched_signals"]
    assert "created_ts_and_creator" in ver["matched_signals"]
    assert ev["author_relation"] == "unrelated_authors"


# ---------------------------------------------------------------------------
# End-to-End Negative Benchmarks (Public Benchmarks, Preprints, Hub Stoplist)
# ---------------------------------------------------------------------------


def test_e2e_negative_tcga_public_benchmark_and_preprint_and_hub_stoplist(tmp_path: Path):
    """Negative benchmarks: TCGA shared dataset, identical-title preprint, and hub DF > 15."""
    staged = tmp_path / "staged"

    # 1. TCGA shared benchmark (identical column across two unrelated papers)
    x_tcga = _make_measurement_series(701, 30)
    _make_staged_paper(
        staged,
        "PMC70001",
        doi="10.1000/tcga.a",
        title="Prognostic signature derived from TCGA-BRCA transcriptomes",
        authors=["Nina Evans"],
        books={"tcga_a.xlsx": {"TCGA_BRCA": {"TP53_FPKM": x_tcga}}},
    )
    _make_staged_paper(
        staged,
        "PMC70002",
        doi="10.1000/tcga.b",
        title="Immune infiltration analysis in breast cancer cohort",
        authors=["Oscar Young"],
        books={"tcga_b.xlsx": {"BRCA": {"TP53_FPKM": x_tcga}}},
    )

    # 2. Preprint vs published version (identical/near-identical title >= 0.88)
    x_pre = _make_measurement_series(702, 30)
    _make_staged_paper(
        staged,
        "PMC70003",
        doi="10.1101/2023.01.01.123456",
        title="Single-cell chromatin accessibility landscapes during zebrafish gastrulation",
        authors=["Paula Hill", "Quinn Green"],
        books={"pre.xlsx": {"ATAC": {"Peak_Score": x_pre}}},
    )
    _make_staged_paper(
        staged,
        "PMC70004",
        doi="10.1038/s41586-023-99999-1",
        title="Single-cell chromatin accessibility landscapes during zebrafish gastrulation",
        authors=["Paula Hill", "Quinn Green"],
        books={"pub.xlsx": {"ATAC": {"Peak_Score": x_pre}}},
    )

    # 3. Hub boilerplate column appearing in 18 distinct papers (exceeds max_df=15 -> stoplisted!)
    x_hub = _make_measurement_series(703, 25)
    for i in range(18):
        _make_staged_paper(
            staged,
            f"PMC71{i:03d}",
            doi=f"10.1000/hub.{i}",
            title=f"Distinct study number {i} investigating unrelated molecule {i * 17}",
            authors=[f"Author{i} Surname{i}"],
            books={f"hub_{i}.xlsx": {"Std": {"Standard_Ref": x_hub}}},
        )

    _, idx, hits = _run_full_pipeline(staged, tmp_path / "work", max_df=15)
    assert idx["hub_shingles_stoplisted"] > 0
    assert idx["n_curve_hub_cols"] >= 18
    # Zero false positive alerts across TCGA, preprint dedup, AND hub boilerplate!
    assert hits == []


def test_author_overlap_stratification_shared_vs_unrelated(tmp_path: Path):
    """Verify shared_author receives priority=2 and unrelated_authors receives priority=1."""
    staged = tmp_path / "staged"
    x = _make_measurement_series(801, 25)
    _make_staged_paper(
        staged,
        "PMC80001",
        doi="10.1000/auth.a",
        title="First study on hepatic fibrosis pathways",
        authors=[{"family": "Nakamura", "orcid": "0000-0001-2345-6789"}],
        books={"a.xlsx": {"S": {"Val": x}}},
    )
    _make_staged_paper(
        staged,
        "PMC80002",
        doi="10.1000/auth.b",
        title="Second study on renal inflammation markers",
        authors=[{"family": "Nakamura", "orcid": "0000-0001-2345-6789"}],
        books={"b.xlsx": {"S2": {"ValB": x, "ExtraCol": _make_measurement_series(802, 25)}}},
    )
    _, _, hits = _run_full_pipeline(staged, tmp_path / "work")
    col_hits = [h for h in hits if h["scanner_name"] == cpni.RULE_COLUMN_AFFINE]
    assert len(col_hits) == 1
    ev = col_hits[0]["evidence_json"]
    assert ev["author_relation"] == "shared_author"
    assert ev["priority"] == 2
    assert "0000-0001-2345-6789" in ev["shared_orcids"]
    assert "nakamura" in ev["shared_surnames"]


def test_negative_unrelated_smooth_curves_rejected_by_highpass_gate(tmp_path: Path):
    """Unrelated smooth peaks, analytic 1/k hyperbolas, single-jump linear axes, and dense % grids must NOT fire."""
    rng1 = np.random.default_rng(901)
    rng2 = np.random.default_rng(902)
    t = np.linspace(0.0, 10.0, 120)
    base = 2.0 * np.exp(-((t - 5.0) / 1.2) ** 2)
    y_a = base + gaussian_filter1d(rng1.normal(0.0, 0.06, 120), sigma=1.1)
    y_b = base + gaussian_filter1d(rng2.normal(0.0, 0.06, 120), sigma=1.1)
    assert cpni.verify_curve_reuse_gate(y_a, y_b) is None
    assert cpni.verify_column_affine_gate(y_a, y_b) is None

    # Analytic 1/k hyperbola curves across unrelated papers (0 sign changes in d2)
    k = np.arange(1, 25, dtype=float)
    assert cpni.verify_column_affine_gate(50.0 + 100.0 / k, 20.0 / k) is None
    assert cpni.verify_curve_reuse_gate(50.0 + 100.0 / k, 20.0 / k) is None

    # Single-jump linear axis (spike-dominated d2)
    lin_jump_a = np.concatenate([[0.0], np.linspace(760.0, 1280.0, 40)])
    lin_jump_b = np.concatenate([[-34.0], np.linspace(-32.5, -30.0, 40)])
    assert cpni.verify_column_affine_gate(lin_jump_a, lin_jump_b) is None

    # Dense percentage coverage in [98.0, 100.0] (not a rare shuffled clinical column)
    pct_a = np.round(np.linspace(98.0, 100.0, 60), 2)
    pct_b = rng1.permutation(pct_a)
    assert cpni.verify_column_affine_gate(pct_a, pct_b, allow_shuffled=True) is None


def test_cli_subcommands_end_to_end_with_dry_run_db(tmp_path: Path, capsys):
    """Verify CLI subcommands extract-staged -> compact-and-index -> query-and-verify --write-db --dry-run."""
    staged = tmp_path / "staged"
    work = tmp_path / "work"
    x = _make_measurement_series(950, 32)
    _make_staged_paper(
        staged,
        "PMC95001",
        doi="10.1000/cli.a",
        title="CLI test paper alpha on hepatic autophagy",
        authors=["Victor Ross"],
        books={"a.xlsx": {"Fig1": {"MeasureA": x}}},
    )
    _make_staged_paper(
        staged,
        "PMC95002",
        doi="10.1000/cli.b",
        title="CLI test paper beta on cardiac hypertrophy",
        authors=["Wendy Xu"],
        books={"b.xlsx": {"Fig2": {"MeasureB": np.round(1.37 * x - 4.2, 5)}}},
    )

    rc1 = cpni.main(
        ["extract-staged", "--input-dir", str(staged), "--output-dir", str(work / "shards"), "--workers", "2"]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["papers_processed"] == 2

    rc2 = cpni.main(["compact-and-index", "--work-dir", str(work), "--force-numpy"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["n_shingle_candidate_pairs"] >= 1

    rc3 = cpni.main(
        [
            "query-and-verify",
            "--work-dir",
            str(work),
            "--staged-dir",
            str(staged),
            "--no-db-enrich",
            "--write-db",
            "--dry-run",
        ]
    )
    assert rc3 == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["verified_hits"] >= 1
    assert out3["db_write"]["dry_run"] is True
    assert out3["db_write"]["would_insert"] == out3["verified_hits"]
    assert out3["db_write"]["inserted"] == 0
