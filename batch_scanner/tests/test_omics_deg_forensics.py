"""Comprehensive unit tests for batch_scanner.detectors.omics_deg_forensics (batch_v14)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook
from scipy import stats

from batch_scanner.detectors import omics_deg_forensics as mod


def _write_csv(path: Path, rows: list[list]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(rows)
    return path


def _write_xlsx(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name)
        ws.title = name
        first = False
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


# ---------------------------------------------------------------------------
# Rule 1: deg_bh_padj_inconsistency
# ---------------------------------------------------------------------------

def test_deg_1a_padj_less_than_pvalue_flags(tmp_path: Path) -> None:
    rows = [["Gene", "log2FoldChange", "pvalue", "padj"]]
    for i in range(40):
        p = 0.001 * (i + 1)
        # Deliberately swap/corrupt padj < pvalue on 10 genes
        padj = p * 0.25 if i < 10 else min(1.0, p * 5.0)
        rows.append([f"GENE{i}", 1.5, p, padj])
    fp = _write_csv(tmp_path / "deg_swapped.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "deg_bh_padj_inconsistency"
    assert hits[0]["module"] == "omics_v14"
    assert hits[0]["evidence"]["subrule"] == "padj_less_than_pvalue"
    assert hits[0]["evidence"]["n_violations"] == 10


def test_deg_1a_storey_qvalue_upper_tail_not_flagged(tmp_path: Path) -> None:
    """Legitimate Storey q-value with pi0=0.6 can be < pvalue for large p > 0.2."""
    rng = np.random.default_rng(42)
    m = 100
    p = np.sort(np.concatenate([rng.uniform(1e-5, 0.02, 40), rng.uniform(0.15, 0.99, 60)]))
    # Standard BH then multiply by pi0=0.6 (Storey q-value)
    bh = np.minimum.accumulate((p * m / np.arange(1, m + 1))[::-1])[::-1]
    bh = np.minimum(1.0, bh)
    q = 0.6 * bh  # For large p near 0.9, q ~ 0.54 < p!
    rows = [["Gene", "log2FoldChange", "pvalue", "qvalue"]]
    for i in range(m):
        rows.append([f"GENE{i}", float(rng.normal(0, 1.5)), float(p[i]), float(q[i])])
    fp = _write_csv(tmp_path / "storey_q.csv", rows)
    hits = mod.scan_paper([fp])
    assert hits == []


def test_deg_1a_rounding_precision_not_flagged(tmp_path: Path) -> None:
    """Coarsely rounded p='0.001' vs finely rounded padj='0.0009' is within half-ULP."""
    rows = [["Gene", "log2FoldChange", "pvalue", "padj"]]
    for i in range(30):
        if i < 10:
            rows.append([f"GENE{i}", 1.2, "0.001", "0.0009"])
        else:
            rows.append([f"GENE{i}", 0.5, f"{0.05 + 0.01 * i:.3f}", f"{min(1.0, 0.1 + 0.01 * i):.3f}"])
    fp = _write_csv(tmp_path / "rounded.csv", rows)
    hits = mod.scan_paper([fp])
    assert hits == []


def test_deg_1b_bh_monotonicity_inversion_flags(tmp_path: Path) -> None:
    rows = [["Gene", "log2FoldChange", "pvalue", "padj"]]
    # First 15 genes have smaller p-values but MUCH larger padj than next 15 genes
    for i in range(15):
        rows.append([f"GENE_A{i}", 2.0, 1e-5 * (i + 1), 0.25 + 0.01 * i])
    for i in range(15):
        rows.append([f"GENE_B{i}", 1.2, 0.01 + 0.002 * i, 0.04 + 0.002 * i])
    fp = _write_csv(tmp_path / "inverted.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "deg_bh_padj_inconsistency"
    assert hits[0]["evidence"]["subrule"] == "bh_monotonicity_inversion"
    assert hits[0]["evidence"]["n_inverted_pairs"] >= 10


def test_deg_1b_multi_cluster_table_stratified_no_fp(tmp_path: Path) -> None:
    """Concatenated multi-cluster DEG table with different gene counts per cluster is valid."""
    rows = [["Gene", "cluster", "log2FoldChange", "pvalue", "padj"]]
    # Cluster 1 tested 20,000 genes (multiplier ~ 2000)
    for i in range(25):
        p = 1e-6 * (i + 1)
        rows.append([f"GENE{i}", "Cluster_1", 1.8, p, min(1.0, p * 2000)])
    # Cluster 2 tested only 200 genes (multiplier ~ 20)
    for i in range(25):
        p = 1e-4 * (i + 1)
        rows.append([f"GENE{i}", "Cluster_2", 1.4, p, min(1.0, p * 20)])
    fp = _write_csv(tmp_path / "multicluster.csv", rows)
    hits = mod.scan_paper([fp])
    assert hits == []


def test_deg_1c_wald_stat_contradiction_flags(tmp_path: Path) -> None:
    rows = [["Gene", "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]]
    for i in range(40):
        lfc = 2.0 if i % 2 == 0 else -2.0
        se = 0.5
        stat_v = lfc / se  # +/-4.0 -> normal p = 6.33e-5
        if i < 15:
            # Contradictory p-value (> 5 orders of magnitude too small!)
            p = 1e-12
        else:
            p = float(2.0 * stats.norm.sf(abs(stat_v)))
        rows.append([f"GENE{i}", 500.0, lfc, se, stat_v, p, min(1.0, p * 10)])
    fp = _write_csv(tmp_path / "wald_bad.csv", rows)
    hits = mod.scan_paper([fp])
    assert any(
        h["rule"] == "deg_bh_padj_inconsistency"
        and h["evidence"]["subrule"] == "wald_stat_pvalue_contradiction"
        for h in hits
    )


def test_deg_1c_limma_moderated_t_not_flagged(tmp_path: Path) -> None:
    """limma moderated t-statistics with df=4 have much heavier tails than normal."""
    rng = np.random.default_rng(7)
    rows = [["Gene", "logFC", "t", "P.Value", "adj.P.Val"]]
    ts = rng.uniform(-12, 12, size=60)
    ps = 2.0 * stats.t.sf(np.abs(ts), df=4)
    # BH adjust
    order = np.argsort(ps)
    bh = np.empty_like(ps)
    bh_sorted = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
    bh[order] = np.minimum(1.0, bh_sorted)
    for i in range(60):
        rows.append([f"GENE{i}", float(ts[i] * 0.3), float(ts[i]), float(ps[i]), float(bh[i])])
    fp = _write_csv(tmp_path / "limma.csv", rows)
    hits = mod.scan_paper([fp])
    assert hits == []


def test_deg_1c_deseq2_lfcshrink_without_stat_not_flagged(tmp_path: Path) -> None:
    """DESeq2 lfcShrink (apeglm/ashr) drops stat and shrinks log2FC/lfcSE while keeping Wald p."""
    rng = np.random.default_rng(9)
    rows = [["Gene", "baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj"]]
    ps = np.sort(rng.uniform(1e-8, 0.5, 50))
    bh = np.minimum(1.0, np.minimum.accumulate((ps * 50 / np.arange(1, 51))[::-1])[::-1])
    for i in range(50):
        # Shrunken LFC near 0 even for small p
        rows.append([f"GENE{i}", 100.0, 0.05, 0.5, float(ps[i]), float(bh[i])])
    fp = _write_csv(tmp_path / "lfcshrink.csv", rows)
    hits = mod.scan_paper([fp])
    assert hits == []


# ---------------------------------------------------------------------------
# Rule 2: gsea_enrichment_impossible
# ---------------------------------------------------------------------------

def test_gsea_2a_impossible_set_arithmetic_flags(tmp_path: Path) -> None:
    rows = [
        ["ID", "Description", "GeneRatio", "BgRatio", "pvalue", "p.adjust"],
        ["GO:0001", "Cell cycle", "25/100", "15/10000", 1e-5, 1e-4],  # k=25 > M=15!
        ["GO:0002", "Apoptosis", "120/100", "200/10000", 1e-4, 1e-3],  # k=120 > n=100!
        ["GO:0003", "DNA repair", "10/100", "120/10000", 1e-3, 1e-2],
        ["GO:0004", "Metabolism", "8/100", "150/10000", 1e-2, 5e-2],
    ]
    fp = _write_csv(tmp_path / "go_impossible.csv", rows)
    hits = mod.scan_paper([fp])
    assert any(
        h["rule"] == "gsea_enrichment_impossible"
        and h["evidence"]["subrule"] == "impossible_set_size_arithmetic"
        for h in hits
    )


def test_gsea_2b_pathway_padj_less_than_p_flags(tmp_path: Path) -> None:
    rows = [
        ["ID", "Description", "pvalue", "p.adjust"],
        ["GO:0001", "Cell cycle", 0.005, 0.001],
        ["GO:0002", "Apoptosis", 0.010, 0.002],
        ["GO:0003", "DNA repair", 0.020, 0.004],
        ["GO:0004", "Mitosis", 0.040, 0.008],
    ]
    fp = _write_csv(tmp_path / "go_padj_bad.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "gsea_enrichment_impossible"
    assert hits[0]["evidence"]["subrule"] == "pathway_padj_less_than_pvalue"


def test_gsea_2c_hypergeom_recomputation_flags_and_valid_passes(tmp_path: Path) -> None:
    # Valid clusterProfiler table
    valid_rows = [["ID", "Description", "GeneRatio", "BgRatio", "pvalue", "p.adjust"]]
    params = [(15, 100, 120, 10000), (12, 100, 150, 10000), (10, 100, 200, 10000),
              (8, 100, 180, 10000), (7, 100, 160, 10000), (6, 100, 140, 10000)]
    for i, (k, n, M, N) in enumerate(params):
        p = float(stats.hypergeom.sf(k - 1, N, M, n))
        valid_rows.append([f"GO:000{i}", f"Pathway {i}", f"{k}/{n}", f"{M}/{N}", p, min(1.0, p * 6)])
    fp_ok = _write_csv(tmp_path / "go_valid.csv", valid_rows)
    assert mod.scan_paper([fp_ok]) == []

    # Fabricated p-values contradicting hypergeom by > 5 orders of magnitude
    bad_rows = [["ID", "Description", "GeneRatio", "BgRatio", "pvalue", "p.adjust"]]
    for i, (k, n, M, N) in enumerate(params):
        # True p is ~1e-12..1e-4, put fake p=0.5 or 1e-25!
        p_true = float(stats.hypergeom.sf(k - 1, N, M, n))
        p_fake = max(1e-30, p_true * 1e-6)
        bad_rows.append([f"GO:000{i}", f"Pathway {i}", f"{k}/{n}", f"{M}/{N}", p_fake, min(1.0, p_fake * 6)])
    fp_bad = _write_csv(tmp_path / "go_bad_hypergeom.csv", bad_rows)
    hits = mod.scan_paper([fp_bad])
    assert len(hits) == 1
    assert hits[0]["rule"] == "gsea_enrichment_impossible"
    assert hits[0]["evidence"]["subrule"] == "hypergeometric_pvalue_contradiction"


def test_gsea_david_ease_score_not_flagged(tmp_path: Path) -> None:
    """DAVID uses EASE score (k - 1 hits -> hypergeom.sf(k - 2, N, M, n))."""
    rows = [["Term", "Count", "List Total", "Pop Hits", "Pop Total", "PValue", "Benjamini"]]
    params = [(4, 50, 40, 15000), (5, 50, 60, 15000), (3, 50, 30, 15000),
              (6, 50, 80, 15000), (4, 50, 50, 15000), (5, 50, 70, 15000)]
    for i, (k, n, M, N) in enumerate(params):
        p_ease = float(stats.hypergeom.sf(k - 2, N, M, n))
        rows.append([f"GO:00{i}~Path{i}", k, n, M, N, p_ease, min(1.0, p_ease * 6)])
    fp = _write_csv(tmp_path / "david_valid.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_gsea_jats_xml_table_flagged(tmp_path: Path) -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
    <article>
      <body>
        <table-wrap id="T1">
          <label>Table 1</label>
          <caption><p>GO enrichment analysis</p></caption>
          <table>
            <thead><tr><th>Term</th><th>GeneRatio</th><th>BgRatio</th><th>pvalue</th><th>padj</th></tr></thead>
            <tbody>
              <tr><td>Cell cycle</td><td>30/50</td><td>20/10000</td><td>0.001</td><td>0.0002</td></tr>
              <tr><td>Mitosis</td><td>60/50</td><td>80/10000</td><td>0.002</td><td>0.0005</td></tr>
              <tr><td>Apoptosis</td><td>10/50</td><td>90/10000</td><td>0.005</td><td>0.0010</td></tr>
            </tbody>
          </table>
        </table-wrap>
      </body>
    </article>"""
    xp = tmp_path / "paper.xml"
    xp.write_text(xml_text, encoding="utf-8")
    hits = mod.scan_paper([], xml=xp)
    subrules = {h["evidence"]["subrule"] for h in hits if h["rule"] == "gsea_enrichment_impossible"}
    assert "impossible_set_size_arithmetic" in subrules
    assert "pathway_padj_less_than_pvalue" in subrules


# ---------------------------------------------------------------------------
# Rule 3: omics_sex_gene_contradiction
# ---------------------------------------------------------------------------

def test_sex_gene_contradiction_flags_swapped_samples(tmp_path: Path) -> None:
    headers = ["Gene", "Male_1", "Male_2", "Male_3", "Female_1", "Female_2", "Female_3"]
    # Male_1, Male_2 labeled Male but have high XIST and zero Y; Female_1, Female_2 swapped too!
    rows = [
        headers,
        ["XIST",   250.0, 210.0, 0.2,   0.1,   0.3,   240.0],
        ["RPS4Y1", 0.1,   0.0,   120.0, 140.0, 115.0, 0.2],
        ["DDX3Y",  0.0,   0.2,   95.0,  110.0, 102.0, 0.1],
        ["UTY",    0.1,   0.1,   80.0,  85.0,  75.0,  0.0],
        ["ACTB",   1500,  1400,  1600,  1550,  1480,  1520],
    ]
    fp = _write_csv(tmp_path / "expr_swapped.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "omics_sex_gene_contradiction"
    assert hits[0]["evidence"]["n_contradicted"] == 4


def test_sex_gene_consistent_samples_no_fp(tmp_path: Path) -> None:
    headers = ["Gene", "Male_1", "Male_2", "Male_3", "Female_1", "Female_2", "Female_3"]
    rows = [
        headers,
        ["XIST",   0.1,   0.2,   0.0,   240.0, 210.0, 260.0],
        ["RPS4Y1", 120.0, 140.0, 115.0, 0.1,   0.0,   0.2],
        ["DDX3Y",  95.0,  110.0, 102.0, 0.0,   0.2,   0.1],
        ["UTY",    80.0,  85.0,  75.0,  0.1,   0.1,   0.0],
    ]
    fp = _write_csv(tmp_path / "expr_ok.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_sex_gene_macrophage_m1_m2_guard_no_fp(tmp_path: Path) -> None:
    """Macrophage M1/M2 headers must NEVER be misread as Male sex labels."""
    headers = ["Gene", "M1_1", "M1_2", "M2_1", "F1_1", "F1_2", "F2_1"]
    rows = [
        headers,
        ["XIST",   250.0, 210.0, 0.2,   0.1,   0.3,   240.0],
        ["RPS4Y1", 0.1,   0.0,   120.0, 140.0, 115.0, 0.2],
        ["DDX3Y",  0.0,   0.2,   95.0,  110.0, 102.0, 0.1],
    ]
    fp = _write_xlsx(tmp_path / "macrophage.xlsx", {"Macrophage_M1_M2": rows})
    assert mod.scan_paper([fp]) == []


# ---------------------------------------------------------------------------
# Rule 4: omics_cloned_expression_samples
# ---------------------------------------------------------------------------

def test_cloned_expression_samples_flags_affine_clone(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_genes = 120
    g1 = rng.lognormal(mean=4.0, sigma=1.5, size=n_genes)
    g2 = rng.lognormal(mean=4.0, sigma=1.5, size=n_genes)
    g3 = rng.lognormal(mean=4.0, sigma=1.5, size=n_genes)
    # Treated_1 is an affine clone of Control_1!
    g4 = 1.15 * g1 + 2.5
    rows = [["Gene", "Control_1", "Control_2", "Control_3", "Treated_1"]]
    markers = ["ACTB", "GAPDH", "TP53", "MYC", "EGFR"]
    for i in range(n_genes):
        gname = markers[i] if i < len(markers) else f"ENSG{10000000000 + i}"
        rows.append([gname, round(float(g1[i]), 4), round(float(g2[i]), 4), round(float(g3[i]), 4), round(float(g4[i]), 4)])
    fp = _write_csv(tmp_path / "expr_cloned.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "omics_cloned_expression_samples"
    pair = hits[0]["evidence"]["pairs"][0]
    assert {pair["col_a"], pair["col_b"]} == {"Control_1", "Treated_1"}
    assert pair["pearson_r"] > 0.99999


def test_cloned_expression_same_sample_counts_vs_cpm_no_fp(tmp_path: Path) -> None:
    """Same biological sample in Counts vs CPM is exactly proportional -> must NOT flag."""
    rng = np.random.default_rng(5)
    n_genes = 100
    c1 = rng.lognormal(4.0, 1.5, size=n_genes)
    c2 = rng.lognormal(4.0, 1.5, size=n_genes)
    cpm1 = c1 * 1e6 / np.sum(c1)
    cpm2 = c2 * 1e6 / np.sum(c2)
    rows = [["Gene", "WT_1_counts", "WT_1_CPM", "WT_2_counts", "WT_2_CPM"]]
    for i in range(n_genes):
        rows.append([f"ENSG{10000000000 + i}", float(c1[i]), float(cpm1[i]), float(c2[i]), float(cpm2[i])])
    fp = _write_csv(tmp_path / "same_sample_norm.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_cloned_expression_single_outlier_gene_no_fp(tmp_path: Path) -> None:
    """Two independent samples sharing 1 huge MALAT1 outlier must NOT trigger cloned samples."""
    rng = np.random.default_rng(11)
    n_genes = 100
    a = rng.uniform(10, 500, size=n_genes)
    b = rng.uniform(10, 500, size=n_genes)
    c = rng.uniform(10, 500, size=n_genes)
    d = rng.uniform(10, 500, size=n_genes)
    # Single huge outlier makes raw Pearson r > 0.999999 even though 99 genes are independent!
    a[0] = 1e8
    b[0] = 1e8
    rows = [["Gene", "Sample_1", "Sample_2", "Sample_3", "Sample_4"]]
    for i in range(n_genes):
        rows.append([f"ENSG{10000000000 + i}", float(a[i]), float(b[i]), float(c[i]), float(d[i])])
    fp = _write_csv(tmp_path / "outlier_gene.csv", rows)
    assert mod.scan_paper([fp]) == []


# ---------------------------------------------------------------------------
# Rule 5: xenograft_volume_formula_violation
# ---------------------------------------------------------------------------

def test_xenograft_universal_violation_flags(tmp_path: Path) -> None:
    rows = [["Mouse_ID", "Group", "Tumor Length (mm)", "Tumor Width (mm)", "Tumor Volume (mm3)"]]
    # 12 rows where reported volumes are wildly disconnected from L and W
    data = [
        ("M1", "Control", 10.0, 8.0, 50.0),    # 0.5*L*W^2 = 320
        ("M2", "Control", 12.0, 6.0, 900.0),   # 216
        ("M3", "Control", 9.0, 7.0, 45.0),     # 220.5
        ("M4", "Control", 11.0, 9.0, 120.0),   # 445.5
        ("M5", "Control", 8.0, 8.0, 950.0),    # 256
        ("M6", "Control", 10.0, 5.0, 400.0),   # 125
        ("M7", "Treated", 7.0, 6.0, 12.0),     # 126
        ("M8", "Treated", 8.0, 5.0, 350.0),    # 100
        ("M9", "Treated", 6.0, 5.0, 290.0),    # 75
        ("M10", "Treated", 9.0, 4.0, 15.0),    # 72
        ("M11", "Treated", 10.0, 6.0, 600.0),  # 180
        ("M12", "Treated", 7.0, 7.0, 30.0),    # 171.5
    ]
    rows.extend(data)
    fp = _write_csv(tmp_path / "xenograft_bad.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "xenograft_volume_formula_violation"
    assert hits[0]["evidence"]["subrule"] == "universal_formula_violation"


def test_xenograft_mid_column_formula_switch_flags(tmp_path: Path) -> None:
    """Control uses L*W^2 (inflated 2x) while Treated uses 0.5*L*W^2 (deflated 2x)."""
    rows = [["Mouse_ID", "Group", "Length (mm)", "Width (mm)", "Tumor Volume (mm3)"]]
    # Control: V = L * W^2 (2x larger!)
    for i, (L, W) in enumerate([(10, 8), (11, 7), (12, 8), (9, 7), (10.5, 7.5), (11.5, 8.5)]):
        rows.append([f"C{i}", "Control", L, W, round(L * W * W, 2)])
    # Treated: V = 0.5 * L * W^2
    for i, (L, W) in enumerate([(9, 6), (8, 6), (10, 7), (8.5, 5.5), (9.5, 6.5), (7.5, 5.0)]):
        rows.append([f"T{i}", "Treated", L, W, round(0.5 * L * W * W, 2)])
    fp = _write_csv(tmp_path / "xenograft_switch.csv", rows)
    hits = mod.scan_paper([fp])
    assert len(hits) == 1
    assert hits[0]["rule"] == "xenograft_volume_formula_violation"
    assert hits[0]["evidence"]["subrule"] == "mid_column_formula_switch"


def test_xenograft_valid_standard_formulas_no_fp(tmp_path: Path) -> None:
    """Standard pi/6 * L * W^2 (including cm3 conversion) must pass cleanly."""
    rows = [["Mouse", "Group", "Length (mm)", "Width (mm)", "Tumor Volume (cm3)"]]
    for i, (L, W) in enumerate([(10, 8), (12, 9), (8, 6), (11, 7), (9, 7), (13, 10),
                                (7, 5), (6, 5), (10, 6), (14, 9), (8.5, 6.5), (9.5, 7.5)]):
        vol_cm3 = (math.pi / 6.0) * L * (W ** 2) * 1e-3
        rows.append([f"M{i}", "Control" if i < 6 else "Drug", L, W, round(vol_cm3, 4)])
    fp = _write_csv(tmp_path / "xenograft_valid_cm3.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_non_tumor_prism_volume_no_fp(tmp_path: Path) -> None:
    """Non-tumor materials/crystal sheets without oncology context must NOT trigger."""
    rows = [["Sample", "Length", "Width", "Volume"]]
    for i in range(15):
        L, W, H = 10.0 + i, 5.0 + 0.5 * i, 2.0 + (i % 4) * 3.0
        rows.append([f"Crystal_{i}", L, W, L * W * H])
    fp = _write_csv(tmp_path / "crystal_geometry.csv", rows)
    assert mod.scan_paper([fp]) == []


# ---------------------------------------------------------------------------
# Empirical FP-guard regression tests (from 2,600-paper validation sweep)
# ---------------------------------------------------------------------------

def test_regression_side_by_side_gsea_panels_no_cross_panel_fp(tmp_path: Path) -> None:
    """Side-by-side DAVID KEGG + GO panels separated by a blank column must not cross-pair."""
    rows = [
        [
            "Category", "Term", "Count", "PValue", "List Total", "Pop Hits", "Pop Total",
            None,
            "Category", "Term", "Count", "PValue", "List Total", "Pop Hits", "Pop Total",
        ]
    ]
    kegg_params = [(28, 615, 57, 6879), (45, 615, 150, 6879), (26, 615, 54, 6879),
                   (29, 615, 71, 6879), (36, 615, 122, 6879), (18, 615, 33, 6879)]
    go_params = [(36, 1308, 71, 16792), (50, 1308, 165, 16792), (12, 1308, 25, 16792),
                 (18, 1308, 40, 16792), (22, 1308, 60, 16792), (14, 1308, 30, 16792)]
    for i, ((k1, n1, m1, N1), (k2, n2, m2, N2)) in enumerate(zip(kegg_params, go_params)):
        p1 = float(stats.hypergeom.sf(k1 - 2, N1, m1, n1))
        p2 = float(stats.hypergeom.sf(k2 - 2, N2, m2, n2))
        rows.append([
            "KEGG_PATHWAY", f"hsa000{i}", k1, p1, n1, m1, N1,
            None,
            "GOTERM_BP_DIRECT", f"GO:000{i}", k2, p2, n2, m2, N2,
        ])
    fp = _write_xlsx(tmp_path / "david_side_by_side.xlsx", {"Pathways": rows})
    assert mod.scan_paper([fp]) == []


def test_regression_broad_gsea_fdr_below_nom_pval_no_fp(tmp_path: Path) -> None:
    """Broad GSEA pools null NES across gene sets so FDR q-val < NOM p-val is legitimate."""
    rows = [
        ["NAME", "SIZE", "ES", "NES", "NOM p-val", "FDR q-val"],
        ["HALLMARK_WNT", 42, 0.55, 1.85, 0.00192, 0.00068],
        ["HALLMARK_MYC", 180, 0.48, 1.72, 0.00194, 0.00075],
        ["HALLMARK_E2F", 195, 0.45, 1.65, 0.00385, 0.00120],
        ["HALLMARK_G2M", 190, 0.41, 1.54, 0.00577, 0.00210],
    ]
    fp = _write_csv(tmp_path / "broad_gsea.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_regression_clusterprofiler_qvalue_small_set_no_fp(tmp_path: Path) -> None:
    """clusterProfiler qvalue (Storey pi0 on hit-only pathways) can legitimately be < pvalue."""
    rows = [
        ["Ontology", "Description", "GeneRatio", "pvalue", "qvalue"],
        ["BP", "kinase regulation", "1/2", 0.045, 0.0024],
        ["BP", "gland development", "1/2", 0.046, 0.0010],
        ["BP", "adrenal development", "1/2", 0.003, 0.00057],
        ["BP", "cell adhesion", "1/2", 0.012, 0.0041],
    ]
    fp = _write_csv(tmp_path / "cp_qval.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_regression_deseq2_na_filled_as_one_no_fp(tmp_path: Path) -> None:
    """DESeq2 pipelines often replace independent-filtering padj=NA with 1.0."""
    rows = [["Gene", "log2FoldChange", "pvalue", "padj"]]
    for i in range(10):
        # Low-count filtered genes filled with padj=1
        rows.append([f"LOW{i}", 1.5, 1e-5 * (i + 1), 1])
    for i in range(30):
        p = 1e-4 * (i + 1)
        rows.append([f"HIGH{i}", 1.2, p, min(0.99, p * 50)])
    fp = _write_xlsx(tmp_path / "deseq_na1.xlsx", {"DEGs": rows})
    assert mod.scan_paper([fp]) == []


def test_regression_stacked_vertical_contrasts_no_fp(tmp_path: Path) -> None:
    """Vertically stacked DEG contrasts separated by single-cell banner rows must stratify."""
    rows = [["Gene", "log2FoldChange", "pvalue", "padj"], ["Contrast_A_vs_B"]]
    for i in range(25):
        p = 1e-6 * (i + 1)
        rows.append([f"G_A{i}", 1.5, p, min(0.99, p * 5000)])
    rows.append(["Contrast_C_vs_D"])
    for i in range(25):
        p = 1e-4 * (i + 1)
        rows.append([f"G_B{i}", 1.2, p, min(0.99, p * 20)])
    fp = _write_xlsx(tmp_path / "stacked_deg.xlsx", {"TableS1": rows})
    assert mod.scan_paper([fp]) == []


def test_regression_dep_fdrtool_proteomics_no_fp(tmp_path: Path) -> None:
    """Bioconductor DEP/fdrtool mixes limma moderated-t pvalue with Gaussian-null qval."""
    rows = [["Gene", "log2foldchange", "pvalue", "p.adj"]]
    # Top 3 extreme |t| tail crossings where Gaussian sf < t sf
    rows.append(["Prss59", -14.4, 3.03e-8, 2.84e-13])
    rows.append(["Atp5f1a", -7.85, 7.06e-8, 2.02e-11])
    rows.append(["SAV_STRAV", -9.25, 2.15e-7, 3.93e-8])
    # Middle monotonic rows with padj > pvalue
    for i in range(40):
        p = 1e-5 * (1.25 ** i)
        rows.append([f"PROT{i}", 1.0, p, min(0.90, p * 20)])
    # Upper tail eta0=0.92 plateau
    for i in range(20):
        p = 0.94 + 0.002 * i
        rows.append([f"TAIL{i}", 0.01, p, 0.92])
    fp = _write_csv(tmp_path / "dep_proteomics.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_regression_multi_contrast_superheader_no_mispaired_padj(tmp_path: Path) -> None:
    """Unmatched earlier P value must never steal a later contrast's adjusted P value."""
    rows = [
        [None, "TIS screen", None, "DESeq2", None, None],
        ["Gene", "FoldChange", "P value", "log2FoldChange", "P value", "adjusted P value"],
    ]
    for i in range(30):
        p_tis = 0.05 + 0.01 * i
        p_de = 1e-6 * (i + 1)
        rows.append([f"ENSG{10000000000 + i}", 0.8, min(1.0, p_tis), -2.0, p_de, min(1.0, p_de * 10)])
    fp = _write_xlsx(tmp_path / "multi_block_deg.xlsx", {"Screens": rows})
    assert mod.scan_paper([fp]) == []


def test_regression_cloned_negative_complement_and_camelcase_guards(tmp_path: Path) -> None:
    """Negative y=1-x complements, camelCase coords/RAWcounts, and corr matrices must not FP."""
    rng = np.random.default_rng(77)
    n = 80
    p_low = rng.uniform(0.01, 0.99, size=n)
    p_high = 1.0 - p_low
    starts = np.arange(10000, 10000 + n * 5000, 5000, dtype=float)
    ends = starts + 1200.0
    counts = rng.lognormal(4.0, 1.5, size=n)
    raw_counts = counts * 8.5
    cna = rng.lognormal(3.0, 1.2, size=n)
    rows = [["Gene", "p.low_veh", "p.high_veh", "chromStart", "chromEnd", "mrnaCounts", "RAWmrnaCounts", "LumACNA", "LumAProportion"]]
    for i in range(n):
        rows.append([
            f"ENSG{10000000000 + i}",
            float(p_low[i]), float(p_high[i]),
            float(starts[i]), float(ends[i]),
            float(counts[i]), float(raw_counts[i]),
            float(cna[i]), float(cna[i] * 0.002),
        ])
    fp = _write_csv(tmp_path / "clone_guards.csv", rows)
    assert mod.scan_paper([fp]) == []


def test_regression_xenograft_weekly_side_by_side_blocks_no_fp(tmp_path: Path) -> None:
    """Adjacent weekly Length/Width/Volume blocks must pair each Volume with its own left L and W."""
    rows = [
        ["Mouse", "Length (mm)", "Width (mm)", "Volume (L*W*W/2) (mm3)",
         "Length (mm)", "Width (mm)", "Volume (L*W*W/2) (mm3)"]
    ]
    rng = np.random.default_rng(19)
    for i in range(15):
        l1, w1 = round(float(rng.uniform(3, 6)), 2), round(float(rng.uniform(2, 5)), 2)
        l2, w2 = round(float(rng.uniform(7, 12)), 2), round(float(rng.uniform(5, 9)), 2)
        rows.append([f"Tumor_M{i}", l1, w1, round(0.5 * l1 * w1 * w1, 3), l2, w2, round(0.5 * l2 * w2 * w2, 3)])
    fp = _write_xlsx(tmp_path / "weekly_xeno.xlsx", {"Tumor_volume": rows})
    assert mod.scan_paper([fp]) == []

