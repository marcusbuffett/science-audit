"""Comprehensive unit tests for:
1. ``km_step_lattice`` (``km_vector_step_quantization_and_risk_lattice``)
2. ``genetics_pk_forensics`` (``genetics_hwe_and_pk_nca_table_closure``)

Covers all synthetic true positives AND false-positive guardrails.
"""

from __future__ import annotations

import math
from pathlib import Path

import openpyxl
import pymupdf
import pytest

from batch_scanner.detectors import genetics_pk_forensics as gpk
from batch_scanner.detectors import km_step_lattice as kml


# =============================================================================
# HELPERS: SYNTHETIC VECTOR KM PDF GENERATOR
# =============================================================================


def _build_km_pdf(
    pdf_path: Path,
    *,
    curves: list[dict],
    y_ticks: list[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    x_ticks: list[float] = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0),
    caption: str = "Figure 1. Kaplan-Meier overall survival curve.",
    risk_rows: list[tuple[str, list[int]]] | None = None,
    censor_ticks_separate: list[tuple[float, float, tuple[float, float, float]]] | None = None,
    embedded_censor_times: dict[int, list[float]] | None = None,
) -> Path:
    """Render a calibrated vector KM plot PDF using PyMuPDF.

    Each curve dict has:
      - ``steps``: list of ``(t, S)`` right-continuous jump points starting at ``(0, 1.0)``
        and ending with ``(t_end, S_end)``.
      - ``color``: RGB tuple e.g. ``(0.1, 0.2, 0.8)``
      - ``label``: optional legend string e.g. ``"Treatment (n = 20)"``
    """
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    px0, py0, px1, py1 = 100.0, 100.0, 460.0, 340.0
    y_min, y_max = min(y_ticks), max(y_ticks)
    x_min, x_max = min(x_ticks), max(x_ticks)

    def to_x(t: float) -> float:
        return px0 + (t - x_min) / (x_max - x_min) * (px1 - px0)

    def to_y(s: float) -> float:
        return py1 - (s - y_min) / (y_max - y_min) * (py1 - py0)

    # Draw L-shaped axes
    shape = page.new_shape()
    shape.draw_line(pymupdf.Point(px0, py0), pymupdf.Point(px0, py1))
    shape.draw_line(pymupdf.Point(px0, py1), pymupdf.Point(px1, py1))
    shape.finish(color=(0.0, 0.0, 0.0), width=1.0)
    shape.commit()

    # Draw y-axis tick labels (vertically centered on tick y)
    for yv in y_ticks:
        yp = to_y(yv)
        lbl = f"{yv:.1f}" if y_max <= 1.5 else f"{int(round(yv))}"
        # Approximate baseline offset so word yc aligns tightly to yp
        page.insert_text(pymupdf.Point(px0 - 26.0, yp + 3.0), lbl, fontsize=9)

    # Draw x-axis tick labels
    for xv in x_ticks:
        xp = to_x(xv)
        lbl = f"{int(round(xv))}"
        page.insert_text(pymupdf.Point(xp - 5.0, py1 + 14.0), lbl, fontsize=9)

    # Draw step curves
    for c_idx, c in enumerate(curves):
        pts = c["steps"]
        col = c.get("color", (0.1, 0.2, 0.8))
        embed_ts = sorted((embedded_censor_times or {}).get(c_idx, []))
        sh = page.new_shape()
        cur_t, cur_s = pts[0]
        cur_pt = pymupdf.Point(to_x(cur_t), to_y(cur_s))
        for nxt_t, nxt_s in pts[1:]:
            # Insert any embedded '+' censoring ticks along horizontal segment [cur_t, nxt_t]
            seg_censors = [tc for tc in embed_ts if cur_t + 1e-6 < tc < nxt_t - 1e-6]
            for tc in seg_censors:
                xc = to_x(tc)
                yc = to_y(cur_s)
                sh.draw_line(cur_pt, pymupdf.Point(xc, yc))
                # Embedded vertical tick excursion returning to (xc, yc)
                sh.draw_line(pymupdf.Point(xc, yc), pymupdf.Point(xc, yc - 3.0))
                sh.draw_line(pymupdf.Point(xc, yc - 3.0), pymupdf.Point(xc, yc + 3.0))
                sh.draw_line(pymupdf.Point(xc, yc + 3.0), pymupdf.Point(xc, yc))
                cur_pt = pymupdf.Point(xc, yc)
            # Horizontal run to nxt_t at cur_s
            horiz_end = pymupdf.Point(to_x(nxt_t), to_y(cur_s))
            sh.draw_line(cur_pt, horiz_end)
            # Vertical drop to nxt_s
            if abs(nxt_s - cur_s) > 1e-9:
                drop_end = pymupdf.Point(to_x(nxt_t), to_y(nxt_s))
                sh.draw_line(horiz_end, drop_end)
                cur_pt = drop_end
            else:
                cur_pt = horiz_end
            cur_t, cur_s = nxt_t, nxt_s
        sh.finish(color=col, width=1.4)
        sh.commit()

        # Draw legend swatch + text inside upper-right of plot
        if c.get("label"):
            ly = py0 + 18.0 + c_idx * 14.0
            lsh = page.new_shape()
            lsh.draw_line(pymupdf.Point(px1 - 125.0, ly), pymupdf.Point(px1 - 107.0, ly))
            lsh.finish(color=col, width=1.6)
            lsh.commit()
            page.insert_text(pymupdf.Point(px1 - 102.0, ly + 3.0), c["label"], fontsize=8.5)

    # Separate '+' censoring ticks (like ggplot2 / survminer / matplotlib)
    for tc, sc, col in censor_ticks_separate or []:
        xc, yc = to_x(tc), to_y(sc)
        tsh = page.new_shape()
        tsh.draw_line(pymupdf.Point(xc, yc - 3.0), pymupdf.Point(xc, yc + 3.0))
        tsh.finish(color=col, width=0.9)
        tsh.commit()
        hsh = page.new_shape()
        hsh.draw_line(pymupdf.Point(xc - 2.5, yc), pymupdf.Point(xc + 2.5, yc))
        hsh.finish(color=col, width=0.9)
        hsh.commit()

    # Optional Number-at-Risk table
    cap_y = py1 + 42.0
    if risk_rows:
        page.insert_text(pymupdf.Point(px0 - 65.0, py1 + 36.0), "Number at risk", fontsize=8.5)
        for r_idx, (arm_lbl, counts) in enumerate(risk_rows):
            ry = py1 + 50.0 + r_idx * 13.0
            page.insert_text(pymupdf.Point(px0 - 65.0, ry), arm_lbl, fontsize=8.5)
            for xv, cnt in zip(x_ticks, counts):
                page.insert_text(pymupdf.Point(to_x(xv) - 5.0, ry), str(cnt), fontsize=8.5)
        cap_y = py1 + 65.0 + len(risk_rows) * 14.0

    # Caption
    page.insert_text(pymupdf.Point(60.0, cap_y + 20.0), caption, fontsize=9)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _exact_km_from_ipd(ipd: list[tuple[float, int]], t_end: float) -> list[tuple[float, float]]:
    """Compute exact right-continuous KM step coordinates from ``(time, event)`` IPD."""
    n_at_risk = len(ipd)
    s = 1.0
    pts: list[tuple[float, float]] = [(0.0, 1.0)]
    for t in sorted({ti for ti, _ in ipd}):
        d = sum(1 for ti, ev in ipd if ti == t and ev == 1)
        c = sum(1 for ti, ev in ipd if ti == t and ev == 0)
        if d > 0 and n_at_risk > 0:
            s *= (1.0 - d / n_at_risk)
            pts.append((t, s))
        n_at_risk -= (d + c)
    if pts[-1][0] < t_end:
        pts.append((t_end, pts[-1][1]))
    return pts


def _make_xlsx(path: Path, sheets: dict[str, list[list]]) -> Path:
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


# =============================================================================
# PART 1: KM VECTOR STEP QUANTIZATION & RISK-SET LATTICE TESTS
# =============================================================================


def test_km_tp_sub_quantum_without_risk_table(tmp_path: Path):
    """TP: Sub-quantum drops (0.025 < 1/15 = 0.0667) flagged WITHOUT a risk table via legend n=15."""
    # N0 = 15 => minimum possible step q_j = 1/15 = 0.0667.
    # Here we draw drops of relative height q = 0.025 (impossible for N0=15!).
    s = 1.0
    steps = [(0.0, 1.0)]
    for t in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        s *= (1.0 - 0.025)
        steps.append((t, s))
    steps.append((50.0, s))

    pdf = _build_km_pdf(
        tmp_path / "km_sub_quantum.pdf",
        curves=[{"steps": steps, "color": (0.8, 0.1, 0.1), "label": "Drug A (n = 15)"}],
        caption="Figure 2. Kaplan-Meier overall survival for Drug A (n = 15).",
    )
    hits = kml.scan_paper([pdf])
    assert hits, "Expected sub-quantum impossibility hit"
    assert all(h["rule"] == kml.RULE for h in hits)
    subrules = {h["subrule"] for h in hits}
    assert "km_sub_quantum_step_impossibility" in subrules
    sq_hit = next(h for h in hits if h["subrule"] == "km_sub_quantum_step_impossibility")
    assert sq_hit["evidence"]["n0"] == 15
    assert sq_hit["evidence"]["n_sub_quantum_drops"] >= 2


def test_km_tp_dp_risk_set_lattice_infeasible(tmp_path: Path):
    """TP: Every single drop >= 1/N0 (so NOT sub-quantum), yet NO monotone integer
    (d_j, r_j) risk-set trajectory exists across >= 5 drops!"""
    # Construct N0 = 12 with 6 drops whose exact q_j require r_j = 11 or 12 at EVERY step
    # (q_j = 1/11 = 0.09091 for 6 consecutive drops).
    # For N0 = 12:
    #   Drop 1: feasible pairs for q=1/11 (±0.005) are (1,11) -> avail=10, or (1,12)=0.0833 (outside 0.0909±0.005!).
    #   Wait: let's check delta_q: H_axis=240 => delta_S=0.0025 => delta_q <= 0.005..0.008.
    #   Pick q_j = 0.14286 (= 1/7) then 0.11111 (= 1/9) then 0.125 (= 1/8) etc.!
    #   Even cleaner: pick 6 drops with q_j = [1/7, 1/11, 1/11, 1/11, 1/11, 1/11] for N0 = 12!
    #   Check:
    #     - Drop 1: q = 1/7 = 0.1429 (delta_q ≈ 0.0046). With r <= 12, feasible (d,r) has r=7, d=1 => max avail = 6!
    #     - Drop 2: q = 1/11 = 0.0909 (delta_q ≈ 0.0054). Requires r >= 10 (1/9=0.1111 > 0.0963, 1/6=0.1667!).
    #       Zero feasible pairs with r <= 6!
    #     - Meanwhile every drop has q >= 1/11 > 1/12 = 0.0833, so sub-quantum does NOT fire!
    qs = [1.0 / 7.0, 1.0 / 11.0, 1.0 / 11.0, 1.0 / 11.0, 1.0 / 11.0, 1.0 / 11.0]
    s = 1.0
    steps = [(0.0, 1.0)]
    for t, q in zip((6.0, 12.0, 18.0, 24.0, 30.0, 36.0), qs):
        s *= (1.0 - q)
        steps.append((t, s))
    steps.append((50.0, s))

    pdf = _build_km_pdf(
        tmp_path / "km_dp_infeasible.pdf",
        curves=[{"steps": steps, "color": (0.1, 0.4, 0.7), "label": "Cohort X (n = 12)"}],
        caption="Figure 3. Kaplan-Meier survival curve (n = 12).",
    )
    hits = kml.scan_paper([pdf])
    subrules = {h["subrule"] for h in hits}
    assert "km_risk_set_dp_infeasible" in subrules
    assert "km_sub_quantum_step_impossibility" not in subrules


def test_km_tp_interval_step_count_conservation(tmp_path: Path):
    """TP: Risk table reports n(10)=20 -> n(20)=19 (drop of 1), yet curve has 4 distinct drops in (10, 20]."""
    # Build drops strictly inside (10, 20]: at t = 12, 14, 16, 18 (each plateau >= 2*7.2 = 14.4 pt >> 1.5 pt)
    steps = [
        (0.0, 1.0),
        (12.0, 0.95),
        (14.0, 0.90),
        (16.0, 0.85),
        (18.0, 0.80),
        (50.0, 0.80),
    ]
    pdf = _build_km_pdf(
        tmp_path / "km_interval_count.pdf",
        curves=[{"steps": steps, "color": (0.1, 0.5, 0.2), "label": "Control"}],
        risk_rows=[("Control", [20, 20, 19, 18, 16, 15])],
        caption="Figure 4. Kaplan-Meier progression-free survival.",
    )
    hits = kml.scan_paper([pdf])
    subrules = {h["subrule"] for h in hits}
    assert "km_interval_step_count_conservation" in subrules
    hit = next(h for h in hits if h["subrule"] == "km_interval_step_count_conservation")
    assert hit["evidence"]["distinct_step_drops"] == 4
    assert hit["evidence"]["risk_drop"] == 1


def test_km_fp_legitimate_censored_curve_with_plus_ticks(tmp_path: Path):
    """FP guard: Authentic censored KM curve (N0=20) with BOTH separate '+' ticks AND embedded
    vertical tick strokes returning to same y must produce 0 hits."""
    # Authentic IPD for N0 = 20: mix of events (1) and censorings (0)
    ipd = [
        (3.0, 1), (5.0, 0), (7.0, 1), (9.0, 0), (11.0, 0),
        (13.0, 1), (15.0, 0), (18.0, 1), (21.0, 0), (23.0, 1),
        (26.0, 0), (28.0, 1), (31.0, 0), (34.0, 1), (37.0, 0),
        (41.0, 1), (44.0, 0), (46.0, 0), (48.0, 0), (50.0, 0),
    ]
    steps = _exact_km_from_ipd(ipd, t_end=50.0)
    x_ticks = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
    n_risk = [sum(1 for t, _ in ipd if t >= xt) for xt in x_ticks]

    # Evaluate S at each censoring time for separate '+' ticks
    def eval_s(t_q: float) -> float:
        val = 1.0
        for ts, ss in steps:
            if ts <= t_q:
                val = ss
        return val

    col = (0.15, 0.35, 0.75)
    sep_ticks = [(t, eval_s(t), col) for t, ev in ipd if ev == 0 and t < 45.0]
    embed_ticks = {0: [5.0, 15.0, 26.0, 37.0]}

    # Test WITH risk table
    pdf_with_rt = _build_km_pdf(
        tmp_path / "km_legit_rt.pdf",
        curves=[{"steps": steps, "color": col, "label": "Standard (n = 20)"}],
        x_ticks=x_ticks,
        risk_rows=[("Standard", n_risk)],
        censor_ticks_separate=sep_ticks,
        embedded_censor_times=embed_ticks,
        caption="Figure 1. Kaplan-Meier overall survival (n = 20).",
    )
    assert kml.scan_paper([pdf_with_rt]) == []

    # Test WITHOUT risk table (legend n=20 only)
    pdf_no_rt = _build_km_pdf(
        tmp_path / "km_legit_nort.pdf",
        curves=[{"steps": steps, "color": col, "label": "Standard (n = 20)"}],
        x_ticks=x_ticks,
        censor_ticks_separate=sep_ticks,
        embedded_censor_times=embed_ticks,
        caption="Figure 1. Kaplan-Meier overall survival (n = 20).",
    )
    assert kml.scan_paper([pdf_no_rt]) == []


def test_km_fp_iptw_weighted_caption_excluded(tmp_path: Path):
    """FP guard: IPTW / propensity-weighted / Cox / adjusted KM captions must NEVER be flagged."""
    s = 1.0
    steps = [(0.0, 1.0)]
    for t in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        s *= (1.0 - 0.02)
        steps.append((t, s))
    steps.append((50.0, s))

    for idx, cap in enumerate(
        [
            "Figure 2. IPTW-weighted Kaplan-Meier overall survival curve (n = 15).",
            "Figure 2. Propensity-score adjusted Kaplan-Meier curve (n = 15).",
            "Figure 2. Model-predicted Cox standardized survival curve (n = 15).",
        ]
    ):
        pdf = _build_km_pdf(
            tmp_path / f"km_weighted_{idx}.pdf",
            curves=[{"steps": steps, "color": (0.8, 0.1, 0.1), "label": "Treated (n = 15)"}],
            caption=cap,
        )
        assert kml.scan_paper([pdf]) == [], f"Expected exclusion for caption: {cap}"


def test_km_fp_truncated_y_axis_excluded(tmp_path: Path):
    """FP guard: Truncated y-axis (y_min = 0.5 != 0) must be excluded."""
    s = 1.0
    steps = [(0.0, 1.0)]
    for t in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0):
        s *= (1.0 - 0.02)
        steps.append((t, s))
    steps.append((50.0, s))

    pdf = _build_km_pdf(
        tmp_path / "km_trunc_y.pdf",
        curves=[{"steps": steps, "color": (0.8, 0.1, 0.1), "label": "Drug A (n = 15)"}],
        y_ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        caption="Figure 2. Kaplan-Meier survival (n = 15).",
    )
    assert kml.scan_paper([pdf]) == []


# =============================================================================
# PART 2A: GENETICS HWE & ALLELE-COUNT CONSERVATION TESTS
# =============================================================================


def test_exact_haldane_hwe_reference_values():
    """Verify exact Haldane HWE p-value against direct integer combinatorics."""
    # Exact HWE equilibrium (25, 50, 25) -> p == 1.0
    assert abs(gpk.exact_hwe_pvalue(25, 50, 25) - 1.0) < 1e-12
    # Exact combinatorial cross-check on (81, 14, 5) -> exact two-sided p = 0.00430981118...
    p_obs = gpk.exact_hwe_pvalue(81, 14, 5)
    n, n_rare, n_common = 100, 24, 176
    probs = [
        (math.comb(n, (n_common - k) // 2) * math.comb(n - (n_common - k) // 2, k) * (2**k))
        / math.comb(2 * n, n_rare)
        for k in range(0, n_rare + 1, 2)
    ]
    p_14 = probs[14 // 2]
    p_comb = sum(pr for pr in probs if pr <= p_14 * (1.0 + 1e-12))
    assert abs(p_obs - p_comb) < 1e-12
    assert abs(p_obs - 0.0043098111809925) < 1e-10
    # Extreme homozygote excess (45, 10, 45) -> p < 1e-14
    p_ext = gpk.exact_hwe_pvalue(45, 10, 45)
    assert p_ext < 1e-14
    p_chi2, p_yates = gpk.chi2_hwe_pvalues(45, 10, 45)
    assert p_chi2 < 1e-14
    assert p_yates < 1e-13


def test_hwe_tp_fabricated_control_table_jats_xml(tmp_path: Path):
    """TP: Fabricated HWE control table claiming p_HWE = 0.42 when true exact/chi2/Yates p < 1e-13."""
    xml = tmp_path / "hwe_fab.xml"
    xml.write_text(
        """<article>
          <front><article-meta><title-group><article-title>Case-control SNP study</article-title></title-group></article-meta></front>
          <body>
            <table-wrap id="T1">
              <label>Table 1</label>
              <caption><p>Genotype distribution and Hardy-Weinberg equilibrium in controls.</p></caption>
              <table>
                <thead>
                  <tr>
                    <th rowspan="2">SNP</th>
                    <th rowspan="2">Chr</th>
                    <th colspan="4">Controls (n=100)</th>
                  </tr>
                  <tr>
                    <th>AA</th><th>Aa</th><th>aa</th><th>HWE P</th>
                  </tr>
                </thead>
                <tbody>
                  <tr><td>rs1800795</td><td>7</td><td>45</td><td>10</td><td>45</td><td>0.42</td></tr>
                  <tr><td>rs1800629</td><td>6</td><td>49</td><td>42</td><td>9</td><td>1.00</td></tr>
                </tbody>
              </table>
            </table-wrap>
          </body>
        </article>""",
        encoding="utf-8",
    )
    hits = gpk.scan_paper([], xml=xml)
    assert len(hits) == 1
    assert hits[0]["rule"] == gpk.RULE
    assert hits[0]["subrule"] == "hwe_pvalue_contradiction"
    assert hits[0]["evidence"]["row_label"] == "rs1800795"
    assert hits[0]["evidence"]["exact_haldane_p"] < 1e-14


def test_hwe_tp_broken_allele_count_and_freq_xml_and_csv(tmp_path: Path):
    """TP: Broken genotype-to-allele sum & frequency in both JATS XML (vertical) and CSV (horizontal)."""
    # 1. Horizontal CSV: AA=40, Aa=30, aa=30 => N_A = 110, N_a = 90, p_A = 0.55, MAF = 0.45.
    #    Printed A=125 (wrong!) and MAF=0.35 (wrong!).
    csv_path = tmp_path / "snps.csv"
    csv_path.write_text(
        "SNP,Chr,CC,CT,TT,C,T,MAF,P_HWE\n"
        "rs1042522,17,40,30,30,125,75,0.35,0.0001\n"
        "rs2228570,12,36,48,16,120,80,0.40,1.00\n",
        encoding="utf-8",
    )
    hits_csv = gpk.scan_paper([csv_path])
    allele_hits = [h for h in hits_csv if h["subrule"] == "hwe_allele_count_closure"]
    assert len(allele_hits) == 1
    assert allele_hits[0]["evidence"]["row_label"] == "rs1042522"
    kinds = {iss["kind"] for iss in allele_hits[0]["evidence"]["issues"]}
    assert "allele_count_mismatch" in kinds
    assert "allele_frequency_mismatch" in kinds

    # 2. Vertical block JATS XML table
    xml_path = tmp_path / "vert_snp.xml"
    xml_path.write_text(
        """<article><body>
          <table-wrap>
            <label>Table 2</label>
            <caption><p>Genotype and allele frequencies of rs123456.</p></caption>
            <table>
              <thead><tr><th>Genotype / Allele</th><th>Cases n (%)</th><th>Controls n (%)</th></tr></thead>
              <tbody>
                <tr><td>rs123456</td><td></td><td></td></tr>
                <tr><td>GG</td><td>50 (50.0)</td><td>36 (36.0)</td></tr>
                <tr><td>GA</td><td>20 (20.0)</td><td>48 (48.0)</td></tr>
                <tr><td>AA</td><td>30 (30.0)</td><td>16 (16.0)</td></tr>
                <tr><td>G allele</td><td>100 (50.0)</td><td>120 (60.0)</td></tr>
                <tr><td>A allele</td><td>100 (50.0)</td><td>80 (40.0)</td></tr>
                <tr><td>HWE P</td><td>0.51</td><td>1.00</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </body></article>""",
        encoding="utf-8",
    )
    # In Cases: GG=50, GA=20, AA=30 => N_G = 120 (60%), N_A = 80 (40%), NOT 100/100!
    # Also exact HWE p for (50, 20, 30) is ~1e-9 vs printed 0.51!
    hits_xml = gpk.scan_paper([], xml=xml_path)
    subrules = {h["subrule"] for h in hits_xml}
    assert "hwe_allele_count_closure" in subrules
    assert "hwe_pvalue_contradiction" in subrules
    # Controls (36, 48, 16) are exact HWE with exact alleles 120/80 -> must NOT be flagged!
    assert all(h["evidence"]["group"] != "Controls n (%)" for h in hits_xml)


def test_hwe_fp_x_linked_snp_excluded(tmp_path: Path):
    """FP guard: X-linked / chrX SNPs must NEVER be flagged for HWE or autosomal allele closure."""
    xml = tmp_path / "chrx_snp.xml"
    xml.write_text(
        """<article><body>
          <table-wrap>
            <label>Table 1</label>
            <caption><p>Genotype frequencies of candidate SNPs.</p></caption>
            <table>
              <thead><tr><th>SNP</th><th>Chr</th><th>AA</th><th>Aa</th><th>aa</th><th>P_HWE</th></tr></thead>
              <tbody>
                <tr><td>rs1050828 (G6PD)</td><td>X</td><td>45</td><td>5</td><td>50</td><td>0.65</td></tr>
                <tr><td>chrX:154536002</td><td>chrX</td><td>60</td><td>2</td><td>38</td><td>0.48</td></tr>
                <tr><td>rs999999 X-linked</td><td>Xq28</td><td>55</td><td>4</td><td>41</td><td>0.72</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </body></article>""",
        encoding="utf-8",
    )
    assert gpk.scan_paper([], xml=xml) == []


def test_hwe_fp_gnomad_ref_maf_and_ulp_rounding(tmp_path: Path):
    """FP guard: External gnomAD/1000G MAF columns and +/-0.5 ULP rounding must produce 0 hits."""
    csv_path = tmp_path / "legit_snps.csv"
    # 33/44/23 => N=100, N_A=110 (0.55), N_a=90 (0.45); exact p ≈ 0.312, chi2 p ≈ 0.273
    # 41/41/18 => N=100, N_A=123 (0.615 -> rounds to 0.62 at 2 decimals, within 0.5 ULP!)
    csv_path.write_text(
        "SNP,Chr,AA,Aa,aa,A,a,MAF,gnomAD MAF,HWE P\n"
        "rs11111,1,33,44,23,110,90,0.45,0.12,0.31\n"
        "rs22222,2,41,41,18,123,77,0.39,0.08,0.19\n",
        encoding="utf-8",
    )
    assert gpk.scan_paper([csv_path]) == []


# =============================================================================
# PART 2B: PHARMACOKINETICS (PK) NCA TABLE CONSERVATION TESTS
# =============================================================================


def test_pk_tp_auc_exceeds_cmax_tlast_and_auc_inf_lt_auc_t(tmp_path: Path):
    """TP: Violated AUC_{0-t} > 1.05 * Cmax * t_last (even on arithmetic mean ± SD!)
    and violated AUC_{0-inf} < AUC_{0-t} - ULP."""
    xml = tmp_path / "pk_bounds.xml"
    xml.write_text(
        """<article><body>
          <table-wrap>
            <label>Table 3</label>
            <caption><p>Pharmacokinetic parameters (arithmetic mean ± SD, n = 12).</p></caption>
            <table>
              <thead>
                <tr><th>Parameter</th><th>Unit</th><th>100 mg Single Dose</th></tr>
              </thead>
              <tbody>
                <tr><td>Cmax</td><td>ng/mL</td><td>100 ± 15</td></tr>
                <tr><td>AUC0-24</td><td>ng·h/mL</td><td>3200 ± 400</td></tr>
                <tr><td>AUC0-inf</td><td>ng·h/mL</td><td>2900 ± 380</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </body></article>""",
        encoding="utf-8",
    )
    # Max possible AUC0-24 is 100 * 24 = 2400 (1.05 * 2400 = 2520 < 3200!)
    # And AUC0-inf (2900) < AUC0-24 (3200)!
    hits = gpk.scan_paper([], xml=xml)
    subrules = {h["subrule"] for h in hits}
    assert "pk_auc_exceeds_cmax_tlast" in subrules
    assert "pk_auc_inf_less_than_auc_t" in subrules


def test_pk_tp_broken_cl_ke_vz_in_xlsx_source_data(tmp_path: Path):
    """TP: Broken CL/F = Dose/AUC_inf, ke = ln(2)/t1/2, and Vz/F = CL/ke on individual & arithmetic rows."""
    xlsx = _make_xlsx(
        tmp_path / "pk_source.xlsx",
        {
            "PK_Indiv": [
                ["Subject", "Dose (mg)", "Cmax (ng/mL)", "t1/2 (h)", "ke (1/h)", "AUC0-24 (ng*h/mL)", "AUC0-inf (ng*h/mL)", "CL/F (L/h)", "Vz/F (L)"],
                # Subject 1: Dose=100mg=1e8 ng, AUC_inf=5000 ng*h/mL => CL/F = 20,000 mL/h = 20 L/h.
                # Printed CL/F = 35 L/h (+75% > 15%!).
                # t1/2=4h => ke = 0.1733/h, printed ke = 0.35/h (> 15%!).
                # CL/ke = 35 / 0.35 = 100 L, printed Vz/F = 250 L (> 15%!).
                ["Subject 1", 100, 450, 4.0, 0.35, 4500, 5000, 35.0, 250.0],
                # Subject 2: completely consistent!
                # CL/F = 100mg / 5000 ng*h/mL = 20.0 L/h; ke = ln(2)/4 = 0.1733/h; Vz/F = 20/0.1733 = 115.4 L
                ["Subject 2", 100, 450, 4.0, 0.1733, 4500, 5000, 20.0, 115.4],
            ],
            "PK_Arith": [
                ["Group", "Dose (mg)", "AUC0-inf (ng*h/mL)", "CL/F (L/h)"],
                # Arithmetic mean with 5x error (> 2.5x threshold!) -> MUST flag
                ["Cohort A (mean ± SD)", "100", "5000 ± 800", "100.0 ± 15.0"],
            ],
        },
    )
    hits = gpk.scan_paper([xlsx])
    indiv_hits = [h for h in hits if h["evidence"]["table"] == "PK_Indiv"]
    arith_hits = [h for h in hits if h["evidence"]["table"] == "PK_Arith"]

    assert {h["subrule"] for h in indiv_hits} == {
        "pk_ke_thalf_closure",
        "pk_clearance_dose_auc_closure",
        "pk_vz_cl_ke_closure",
    }
    assert all(h["evidence"]["entity"] == "Subject 1" for h in indiv_hits)
    assert len(arith_hits) == 1
    assert arith_hits[0]["subrule"] == "pk_clearance_dose_auc_closure"


def test_pk_fp_arithmetic_mean_jensen_inequality_gap(tmp_path: Path):
    """FP guard: Arithmetic mean with heavy CV where E[CL/F] = 1.65 * Dose/E[AUC]
    and E[ke] = 1.50 * ln(2)/E[t1/2] (Jensen's inequality gap < 2.5x) must produce 0 hits."""
    xml = tmp_path / "pk_jensen.xml"
    xml.write_text(
        """<article><body>
          <table-wrap>
            <label>Table 2</label>
            <caption><p>Summary PK parameters (arithmetic mean ± SD, high inter-subject variability).</p></caption>
            <table>
              <thead>
                <tr><th>Parameter</th><th>100 mg Oral (Mean ± SD)</th></tr>
              </thead>
              <tbody>
                <tr><td>Cmax (ng/mL)</td><td>400 ± 210</td></tr>
                <tr><td>t1/2 (h)</td><td>6.0 ± 3.5</td></tr>
                <tr><td>ke (h-1)</td><td>0.173 ± 0.095</td></tr>
                <tr><td>AUC0-24 (ng·h/mL)</td><td>4200 ± 2200</td></tr>
                <tr><td>AUC0-inf (ng·h/mL)</td><td>5000 ± 2800</td></tr>
                <tr><td>CL/F (L/h)</td><td>33.0 ± 18.0</td></tr>
                <tr><td>Vz/F (L)</td><td>260 ± 120</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </body></article>""",
        encoding="utf-8",
    )
    # Expected naive ratios:
    #   ln(2)/6 = 0.1155 vs 0.173 (1.50x < 2.5x)
    #   Dose/AUC = 20 L/h vs 33 L/h (1.65x < 2.5x)
    #   CL/ke = 33/0.173 = 190.8 L vs 260 L (1.36x < 2.5x)
    #   AUC0-24 = 4200 <= 1.05 * 400 * 24 = 10080
    assert gpk.scan_paper([], xml=xml) == []


def test_pk_fp_min_vs_h_and_ug_per_l_unit_conversions(tmp_path: Path):
    """FP guard: Mixed time (min vs h), conc (ng/mL vs ug/L), AUC (ng*min/mL vs ug*h/L),
    and body-weight normalized units (mg/kg, mL/min/kg, L/kg) that are exact after conversion -> 0 hits."""
    csv_path = tmp_path / "pk_units.csv"
    # Subject 1 exact math:
    #   Dose = 10 mg/kg = 1e7 ng/kg
    #   Cmax = 500 ng/mL (= 500 ug/L)
    #   t_last = 360 min (= 6 h) => max rect = 500 * 6 = 3000 ng*h/mL = 180,000 ng*min/mL
    #   AUC0-t = 144,000 ng*min/mL (= 2400 ng*h/mL = 2400 ug*h/L <= 3000)
    #   AUC0-inf = 2.5 ug*h/mL (= 2500 ng*h/mL >= 2400)
    #   CL/F = 1e7 ng/kg / (2500 ng*h/mL) = 4000 mL/h/kg = 66.67 mL/min/kg
    #   t1/2 = 120 min (= 2 h) => ke = ln(2)/2 h^-1 = 0.34657 h^-1 = 0.005776 min^-1
    #   Vz/F = (4000 mL/h/kg) / (0.34657 h^-1) = 11541.6 mL/kg = 11.54 L/kg
    csv_path.write_text(
        "Subject,Dose (mg/kg),Cmax (ug/L),t_last (min),AUC0-t (ng*min/mL),AUC0-inf (ug*h/mL),t1/2 (min),ke (min-1),CL/F (mL/min/kg),Vz/F (L/kg)\n"
        "Subject 1,10,500,360,144000,2.5,120,0.005776,66.67,11.54\n",
        encoding="utf-8",
    )
    assert gpk.scan_paper([csv_path]) == []


def test_pk_fp_steady_state_auc_tau_without_explicit_tau_and_vss_and_dim_mismatch(tmp_path: Path):
    """FP guard:
    1. Steady-state AUC_tau without explicit tau must be skipped.
    2. V_ss (steady-state volume of distribution) must NOT be checked against CL/ke.
    3. Unnormalized Dose (mg) vs weight-normalized CL/F (L/h/kg) must be skipped."""
    xml = tmp_path / "pk_guards.xml"
    xml.write_text(
        """<article><body>
          <table-wrap>
            <label>Table 4</label>
            <caption><p>Steady-state geometric mean PK parameters.</p></caption>
            <table>
              <thead>
                <tr><th>Subject</th><th>Dose (mg)</th><th>Cmax (ng/mL)</th><th>AUC_tau (ng·h/mL)</th><th>ke (1/h)</th><th>CL/F (L/h/kg)</th><th>Vss (L/kg)</th></tr>
              </thead>
              <tbody>
                <tr><td>Subject 1</td><td>100</td><td>50</td><td>5000</td><td>0.10</td><td>0.30</td><td>0.80</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </body></article>""",
        encoding="utf-8",
    )
    assert gpk.scan_paper([], xml=xml) == []


def test_hwe_packed_triplet_inequality_and_pk_explicit_tau_and_json_strict(tmp_path: Path):
    """Additional TPs: packed genotype triplet with '> 0.10' HWE p-value, steady-state
    AUC_tau WITH explicit tau=24h violation, KM risk-table DP (N0=70 <= 80), and strict JSON."""
    import json

    # 1. Packed HWE triplet with inequality "> 0.10" vs true exact p < 1e-14
    csv_hwe = tmp_path / "packed_hwe.csv"
    csv_hwe.write_text(
        "SNP,Chr,Genotypes (AA/Aa/aa),HWE P\n"
        "rs777777,3,45/10/45,> 0.10\n",
        encoding="utf-8",
    )
    h1 = gpk.scan_paper([csv_hwe])
    assert any(h["subrule"] == "hwe_pvalue_contradiction" for h in h1)

    # 2. Steady-state AUC_tau WITH explicit tau = 24 h violating AUC_tau > 1.05 * Cmax * tau
    xml_tau = tmp_path / "pk_explicit_tau.xml"
    xml_tau.write_text(
        """<article><body>
          <table-wrap>
            <label>Table 5</label>
            <caption><p>Steady-state PK parameters (tau = 24 h, geometric mean).</p></caption>
            <table>
              <thead>
                <tr><th>Subject</th><th>Dose (mg)</th><th>Cmax (ng/mL)</th><th>AUC_tau (ng·h/mL)</th><th>CL/F (L/h)</th></tr>
              </thead>
              <tbody>
                <tr><td>Subject 1</td><td>100</td><td>100</td><td>4000</td><td>10.0</td></tr>
              </tbody>
            </table>
          </table-wrap>
        </body></article>""",
        encoding="utf-8",
    )
    h2 = gpk.scan_paper([], xml=xml_tau)
    assert {h["subrule"] for h in h2} >= {
        "pk_auc_exceeds_cmax_tlast",
        "pk_clearance_dose_auc_closure",
    }

    # 3. KM risk-table DP with N0=70 (<= 80) dropping to n(10)=10 where drops inside (10, 20] require r>10
    qs = [1.0 / 15.0, 1.0 / 15.0, 1.0 / 15.0, 1.0 / 15.0, 1.0 / 15.0]
    s = 1.0
    steps = [(0.0, 1.0)]
    for t, q in zip((12.0, 14.0, 16.0, 18.0, 22.0), qs):
        s *= (1.0 - q)
        steps.append((t, s))
    steps.append((50.0, s))
    pdf = _build_km_pdf(
        tmp_path / "km_rt_dp70.pdf",
        curves=[{"steps": steps, "color": (0.2, 0.2, 0.7), "label": "Arm A"}],
        risk_rows=[("Arm A", [70, 10, 5, 4, 3, 2])],
        caption="Figure 5. Kaplan-Meier survival curve.",
    )
    h3 = kml.scan_paper([pdf])
    assert any(h["subrule"] == "km_risk_set_dp_infeasible" for h in h3)

    # All hits must strictly serialize with allow_nan=False (worker.py requirement)
    dumped = json.dumps(h1 + h2 + h3, allow_nan=False)
    assert len(dumped) > 100

