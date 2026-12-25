"""Materials, Spectroscopy & Electrochemistry Physics Forensics.

Deterministic, zero-false-positive physical forensics across PDF vector
spectra (PyMuPDF), tabular Source Data (.xlsx, .csv, .tsv), and JATS XML
tables (.xml, .nxml):

1. ``spec_bezier_handdrawn_spectrum``:
   - Within-panel operator-grammar fracture on vector PDF spectra:
     a) Same spectral panel frame contains a real discrete instrument polyline
        (f_l >= 0.90, N_l >= 150, CV(dx) < 0.10, high-frequency shot noise
        sigma_HF > 0.0008 * R_y) alongside a sibling sparse cubic Bezier spline
        (f_c >= 0.70, N_c <= 45, CV(dx) > 0.35, zero discrete shot noise),
        validated by Fisher's exact test on c vs l counts (p < 1e-10).
     b) Mid-curve operator fracture where a single experimental polyline
        (>= 100 uniform l steps with shot noise) switches to a contiguous
        sparse cubic Bezier patch (>= 3 c ops spanning >= 8% of x-axis width).
   - Strict exclusions for fits/envelopes/baselines/simulations/schematics/TOC
     and global export guard when all traces on the page/PDF use uniformly
     spaced Bezier simplification (CV(dx) < 0.20).

2. ``xps_spin_orbit_splitting_and_xrd_bragg_physics``:
   - XPS spin-orbit doublets against the 28-element NIST Delta-E_SO +/- tau_Z
     reference table (both fitted Source Data curves and XPS summary tables):
     a) Binding-energy ordering inversion E_B(j_>) > E_B(j_<) + 0.15 eV.
     b) Spin-orbit splitting contradiction |Delta-E_obs - Delta-E_NIST| >
        max(2.5 * tau_Z, 1.0 eV).
     c) Coster-Kronig FWHM inversion FWHM_{j_<} < 0.72 * FWHM_{j_>} on clean
        non-3d-TM non-overlapping doublets.
   - XRD Bragg & cubic crystallography physics:
     a) Multi-anode Bragg closure d = lambda / (2 sin theta) across Cu, Co,
        Mo, Cr, Fe, Ag K-alpha (checking theta vs 2theta ambiguity; skipping
        synchrotron/neutron; flagging > 3% error across all anodes).
     b) Wavelength-independent cubic scaling sin^2(theta_i)/sin^2(theta_1) vs
        (h_i^2+k_i^2+l_i^2)/(h_1^2+k_1^2+l_1^2) (> 4% on >= 2 peaks for
        explicitly cubic single-phase tables).
     c) Systematic extinctions (F_hkl = 0) for explicitly stated FCC (Fm-3m),
        BCC (Im-3m), and Diamond (Fd-3m), excluding superlattice/ordered/
        secondary-phase/impurity mentions.

3. ``electrochem_faradaic_thermodynamic_and_bet_physics``:
   - Electrocatalysis charge conservation: sum_i FE_i(E) > 108% across >= 2
     potentials (or single product > 103%), guarding against paired/dual-
     electrode electrolysis and cumulative/aggregate double-counting.
   - Battery Second-Law & Faraday capacity ceiling: Energy Efficiency
     eta_E > CE + 2.5 pp across >= 3 cycles (or sustained eta_E > 101.5%);
     pure single-phase post-formation gravimetric capacity > 1.15 * Q_th for
     LiFePO4 (170), LiCoO2 (274), LiMn2O4 (148), Li4Ti5O12 (175), S8/Li-S
     (1675), strictly excluding composites/Si/alloy/conversion/capacitive/
     1st-cycle SEI.
   - BET / N2 physisorption thermodynamics & porosity conservation:
     Kelvin hysteresis inversion V_des < V_ads - max(3*sigma, 0.05*V_max)
     across Delta(P/P0) >= 0.15 and >= 8 points on P/P0 in [0.42, 0.95]
     (V_max >= 15 cm^3/g, excluding swelling/flexible MOF/gate-opening/
     chemisorption); plus V_micro > 1.05 * V_total, S_micro > 1.05 * S_BET,
     and Gurvich d_avg = 4*V_total/S_BET off by > 3x after unit check.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pymupdf
from defusedxml import ElementTree as ET
from scipy.stats import fisher_exact, spearmanr

from ._pdf_safe import disable_struct_tree, shrink_store
from . import spectroscopy_forensics as sf

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

LOG = logging.getLogger(__name__)

MODULE = "materials_physics_v16"
MATERIALS_PHYSICS_RULES = {
    "spec_bezier_handdrawn_spectrum",
    "xps_spin_orbit_splitting_and_xrd_bragg_physics",
    "electrochem_faradaic_thermodynamic_and_bet_physics",
}
RULES = MATERIALS_PHYSICS_RULES
V16_RULES = MATERIALS_PHYSICS_RULES

MAX_PDF_BYTES = sf.MAX_PDF_BYTES
MAX_PDF_PAGES = sf.MAX_PDF_PAGES
MAX_PAGE_CONTENT_BYTES = sf.MAX_PAGE_CONTENT_BYTES
MAX_PAGE_DRAWINGS = sf.MAX_PAGE_DRAWINGS
MAX_HITS_PER_PAPER = 24
TABULAR_EXTS = sf.TABULAR_EXTS
XML_EXTS = sf.XML_EXTS
PDF_EXTS = sf.PDF_EXTS


def _make_hit(rule: str, file_name: str, score: float, evidence: dict, tier: str = "high") -> dict:
    return {
        "rule": rule,
        "module": MODULE,
        "tier": tier,
        "score": sf._finite_round(max(0.0, min(1.0, score)), 4),
        "file": file_name,
        "evidence": evidence,
    }


def _xml_text(elem) -> str:
    return sf._clean_text("".join(elem.itertext()))


# ---------------------------------------------------------------------------
# Generic row-oriented table extractor for .xlsx / .csv grids (supports small
# summary tables with >= 2 data rows, complementing sf._extract_columns_from_grid)
# ---------------------------------------------------------------------------


@dataclass
class RowTable:
    file: str
    location: str  # sheet name or XML table label
    caption: str
    headers: list[str]
    rows: list[list[str]]
    source_kind: str = "tabular"  # "tabular" | "jats_xml"


def _cell_str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        if v.is_integer() and abs(v) < 1e12:
            return str(int(v))
        return f"{v:.10g}"
    return sf._clean_text(str(v))


def _row_numeric_fraction(vals: list) -> tuple[int, int]:
    """Return (n_numeric, n_nonempty)."""
    n_num = 0
    n_non = 0
    for v in vals:
        s = _cell_str(v)
        if not s:
            continue
        n_non += 1
        if sf._safe_float(v) is not None:
            n_num += 1
    return n_num, n_non


def _extract_row_tables_from_grid(file_name: str, sheet_name: str, grid: list[list]) -> list[RowTable]:
    """Extract structured row-oriented tables (2+ data rows) from a 2D sheet grid.

    Handles both multi-table sheets separated by blank rows and side-by-side
    blocks separated by empty columns. Caps data rows per table at 400 to keep
    scanning fast on large raw-spectrum sheets (which are handled by column
    extraction).
    """
    if not grid:
        return []
    n_rows = min(len(grid), 450)
    max_c = max((len(grid[r]) for r in range(n_rows)), default=0)
    if max_c < 2:
        return []

    # Identify completely empty columns (within first 450 rows) to split side-by-side tables.
    nonempty_cols = [False] * max_c
    for r in range(n_rows):
        row = grid[r]
        for c in range(min(len(row), max_c)):
            if _cell_str(row[c]):
                nonempty_cols[c] = True

    col_spans: list[tuple[int, int]] = []
    start = None
    for c, ok in enumerate(nonempty_cols):
        if ok and start is None:
            start = c
        elif not ok and start is not None:
            if c - start >= 2:
                col_spans.append((start, c))
            start = None
    if start is not None and max_c - start >= 2:
        col_spans.append((start, max_c))

    # Capture top-sheet title context from rows 0..2
    sheet_title_parts: list[str] = []
    for r in range(min(3, n_rows)):
        row_non = [_cell_str(v) for v in grid[r] if _cell_str(v)]
        if len(row_non) == 1 and sf._safe_float(row_non[0]) is None:
            sheet_title_parts.append(row_non[0])
    sheet_title = " | ".join(sheet_title_parts)

    tables: list[RowTable] = []
    for c0, c1 in col_spans:
        width = c1 - c0
        # Split vertically into non-empty row segments
        segments: list[list[list]] = []
        cur_seg: list[list] = []
        for r in range(n_rows):
            raw_row = grid[r]
            slice_row = [raw_row[c] if c < len(raw_row) else None for c in range(c0, c1)]
            if any(_cell_str(v) for v in slice_row):
                cur_seg.append(slice_row)
            else:
                if len(cur_seg) >= 3:
                    segments.append(cur_seg)
                cur_seg = []
        if len(cur_seg) >= 3:
            segments.append(cur_seg)

        for seg_idx, seg in enumerate(segments):
            # Find header row(s): leading rows with mostly text before first data row
            title_lines: list[str] = [sheet_title] if sheet_title else []
            hdr_rows: list[list[str]] = []
            data_start = None
            for idx, row in enumerate(seg[:10]):
                n_num, n_non = _row_numeric_fraction(row)
                if n_non == 0:
                    continue
                # Single-cell banner line above headers -> title
                if n_non == 1 and n_num == 0 and not hdr_rows:
                    txt = next(_cell_str(v) for v in row if _cell_str(v))
                    title_lines.append(txt)
                    continue
                # A row with >= 1 numeric cell and at least half of non-first cells numeric is a data row
                n_num_tail, n_non_tail = _row_numeric_fraction(row[1:])
                is_data = (n_num >= 1 and n_non >= 2 and (n_num_tail >= max(1, math.ceil(0.5 * n_non_tail))))
                if is_data and hdr_rows:
                    data_start = idx
                    break
                if n_num == 0 or not hdr_rows:
                    hdr_rows.append([_cell_str(v) for v in row])
                else:
                    data_start = idx
                    break

            if not hdr_rows or data_start is None:
                continue

            # Merge multi-row headers column-wise
            headers: list[str] = []
            for j in range(width):
                parts = []
                for hr in hdr_rows:
                    if j < len(hr) and hr[j]:
                        if not parts or hr[j] != parts[-1]:
                            parts.append(hr[j])
                headers.append(" ".join(parts).strip())

            body: list[list[str]] = []
            for row in seg[data_start:]:
                srow = [_cell_str(v) for v in row]
                if any(srow):
                    body.append(srow)
            if len(body) >= 2 and sum(1 for h in headers if h) >= 2:
                loc = f"{sheet_name}" if len(col_spans) == 1 and seg_idx == 0 else f"{sheet_name}#t{c0}_{seg_idx}"
                tables.append(
                    RowTable(
                        file=file_name,
                        location=loc,
                        caption=" | ".join(dict.fromkeys([sheet_name] + [t for t in title_lines if t])),
                        headers=headers,
                        rows=body,
                        source_kind="tabular",
                    )
                )
    return tables


def _extract_jats_tables(path: Path) -> tuple[list[RowTable], str]:
    """Parse JATS XML tables and return (tables, full_paper_text)."""
    tables: list[RowTable] = []
    full_text = ""
    try:
        raw = path.read_bytes()
        full_text = raw.decode("utf-8", errors="ignore")
        root = ET.fromstring(raw)
    except Exception:
        return tables, full_text

    for tw_idx, tw in enumerate(root.iter()):
        if not (tw.tag == "table-wrap" or tw.tag.endswith("}table-wrap")):
            continue
        label = ""
        cap = ""
        for ch in tw:
            if ch.tag == "label" or ch.tag.endswith("}label"):
                label = _xml_text(ch)
            elif ch.tag == "caption" or ch.tag.endswith("}caption"):
                cap += " " + _xml_text(ch)
            elif ch.tag == "table-wrap-foot" or ch.tag.endswith("}table-wrap-foot"):
                cap += " " + _xml_text(ch)
        cap = sf._clean_text(f"{label} {cap}")

        table_el = None
        for ch in tw.iter():
            if ch.tag == "table" or ch.tag.endswith("}table"):
                table_el = ch
                break
        if table_el is None:
            continue

        headers: list[str] = []
        body_rows: list[list[str]] = []
        for tr in table_el.iter():
            if not (tr.tag == "tr" or tr.tag.endswith("}tr")):
                continue
            cells: list[str] = []
            is_hdr = False
            for td in tr:
                if td.tag.endswith(("th", "td")):
                    if td.tag.endswith("th"):
                        is_hdr = True
                    txt = _xml_text(td)
                    colspan_raw = td.get("colspan") or "1"
                    try:
                        cs = max(1, min(12, int(colspan_raw)))
                    except ValueError:
                        cs = 1
                    cells.extend([txt] * cs)
            if not cells:
                continue
            if is_hdr and not body_rows:
                if not headers:
                    headers = cells
                else:
                    n = max(len(headers), len(cells))
                    h_pad = headers + [""] * (n - len(headers))
                    c_pad = cells + [""] * (n - len(cells))
                    headers = [f"{a} {b}".strip() if b != a else a for a, b in zip(h_pad, c_pad)]
            else:
                body_rows.append(cells)

        if headers and len(body_rows) >= 2:
            tables.append(
                RowTable(
                    file=path.name,
                    location=label or f"table#{tw_idx + 1}",
                    caption=cap,
                    headers=headers,
                    rows=body_rows,
                    source_kind="jats_xml",
                )
            )
    return tables, full_text


# ===========================================================================
# RULE 1: spec_bezier_handdrawn_spectrum
# ===========================================================================

_BEZIER_EXCLUDE_RX = re.compile(
    r"(?:(?<![a-z])(?:fit(?:ted|ting)?|envelope|sum|baseline|base\s*line|shirley|tougaard|"
    r"dft|simulat\w*|calculat\w*|model(?:ed|led|ling|ing)?|smooth(?:ed|ing)?|savitzky|"
    r"schematic|illustration|toc|dos|band\s*structure|density\s+of\s+states|"
    r"potential\s+energy|reaction\s+coordinate)(?![a-z]))",
    re.IGNORECASE,
)

_BEZIER_SPECTRAL_PANEL_RX = re.compile(
    r"(?:(?<![a-z])(?:xrd|pxrd|ftir|ft-ir|raman|xps|nmr|uv[- ]?vis|photoluminescence|"
    r"fluorescence|absorption|absorbance|transmittance|reflectance|exafs|xanes|xas|"
    r"saxs|waxs|gixrd|gisaxs|tga|dsc|eels|edx|eds|epr|esr|maldi|hplc|gc[- ]?ms|lc[- ]?ms|"
    r"spectrum|spectra|intensity|cps|counts)(?![a-z])|"
    r"2\s*[-]?\s*theta|2θ|wavenumber|raman\s*shift|binding\s*energy|wavelength|"
    r"cm\s*[-−^]\s*1|cm⁻¹|chemical\s*shift)",
    re.IGNORECASE,
)


@dataclass
class _PdfVectorPath:
    page: int
    d_idx: int
    sp_idx: int
    ops: list[str]  # "l" or "c"
    segments: list[tuple]  # ("l", p1, p2) or ("c", p1, p2, p3, p4) with inverted y
    anchors_x: np.ndarray
    anchors_y: np.ndarray  # inverted PDF y (upward positive)
    bbox_pt: tuple[float, float, float, float]  # (x0, y0_pt, x1, y1_pt) in PDF coords
    stroke: tuple[float, ...] | None
    n_l: int
    n_c: int
    f_l: float
    f_c: float
    cv_dx: float
    sigma_hf: float
    r_y: float
    sigma_hf_dense: float
    local_ctx: str
    tight_ctx: str


def _eval_cubic_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = 1.0 - ts
    b0 = u * u * u
    b1 = 3.0 * u * u * ts
    b2 = 3.0 * u * ts * ts
    b3 = ts * ts * ts
    xs = b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0]
    ys = b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]
    return xs, ys


def _dense_sample_path(segments: list[tuple], target_points: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Sample a path densely (especially cubic Bezier segments) for smoothness & overlap checks."""
    if not segments:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    n_seg = len(segments)
    pts_per_seg = max(2, min(40, int(math.ceil(target_points / max(1, n_seg)))))
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    for idx, seg in enumerate(segments):
        op = seg[0]
        ts = np.linspace(0.0, 1.0, pts_per_seg, endpoint=(idx == n_seg - 1))
        if op == "l":
            p1, p2 = seg[1], seg[2]
            xs_list.append(p1[0] + ts * (p2[0] - p1[0]))
            ys_list.append(p1[1] + ts * (p2[1] - p1[1]))
        else:
            _, p1, p2, p3, p4 = seg
            bx, by = _eval_cubic_bezier(p1, p2, p3, p4, ts)
            xs_list.append(bx)
            ys_list.append(by)
    return np.concatenate(xs_list), np.concatenate(ys_list)


def _compute_hf_noise(ys: np.ndarray) -> float:
    if len(ys) < 6:
        return 0.0
    d2 = np.diff(ys, n=2)
    return float(sf._mad(d2) / math.sqrt(6.0))


def _compute_dx_cv(xs: np.ndarray) -> float:
    if len(xs) < 3:
        return 0.0
    dx = np.abs(np.diff(xs))
    nz = dx[dx > 1e-6]
    if len(nz) < 2:
        return 0.0
    mean_dx = float(np.mean(nz))
    if mean_dx <= 1e-12:
        return 0.0
    return float(np.std(nz) / mean_dx)


def _extract_pdf_bezier_candidates(path: Path) -> tuple[list[_PdfVectorPath], dict[int, list[_PdfVectorPath]]]:
    """Extract stroked open paths with full l/c operator grammar from a PDF."""
    if not path.is_file() or path.stat().st_size > MAX_PDF_BYTES:
        return [], {}
    all_paths: list[_PdfVectorPath] = []
    by_page: dict[int, list[_PdfVectorPath]] = defaultdict(list)
    doc = None
    try:
        doc = pymupdf.open(path)
        disable_struct_tree(doc)
        n_pages = min(len(doc), MAX_PDF_PAGES)
        for pno in range(n_pages):
            page = doc[pno]
            try:
                if len(page.read_contents()) > MAX_PAGE_CONTENT_BYTES:
                    continue
                text_blocks: list[tuple[float, float, float, float, str]] = []
                for blk in page.get_text("blocks"):
                    if len(blk) >= 5 and isinstance(blk[4], str):
                        t = sf._clean_text(blk[4])
                        if t:
                            text_blocks.append((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), t))
                page_text_all = " ".join(tb[4] for tb in text_blocks)
                if not _BEZIER_SPECTRAL_PANEL_RX.search(page_text_all):
                    continue
                drawings = page.get_drawings()
            except Exception:
                continue
            if not drawings or len(drawings) > MAX_PAGE_DRAWINGS:
                continue

            page_count = 0
            for d_idx, d in enumerate(drawings):
                if page_count >= 120:
                    break
                items = d.get("items")
                if not items or len(items) < 4:
                    continue
                stroke = d.get("color")
                fill = d.get("fill")
                if stroke is None or fill is not None:
                    continue
                if isinstance(stroke, (tuple, list)) and all(float(c) >= 0.97 for c in stroke):
                    continue

                # Split into connected subpaths of l/c segments
                subpaths: list[list[tuple]] = []
                cur_segs: list[tuple] = []
                last_pt: tuple[float, float] | None = None

                for it in items:
                    op = it[0]
                    if op == "l":
                        p1 = (float(it[1].x), -float(it[1].y))
                        p2 = (float(it[2].x), -float(it[2].y))
                        if last_pt is None or (abs(p1[0] - last_pt[0]) <= 0.75 and abs(p1[1] - last_pt[1]) <= 0.75):
                            cur_segs.append(("l", p1, p2))
                        else:
                            if len(cur_segs) >= 4:
                                subpaths.append(cur_segs)
                            cur_segs = [("l", p1, p2)]
                        last_pt = p2
                    elif op == "c":
                        p1 = (float(it[1].x), -float(it[1].y))
                        p2 = (float(it[2].x), -float(it[2].y))
                        p3 = (float(it[3].x), -float(it[3].y))
                        p4 = (float(it[4].x), -float(it[4].y))
                        if last_pt is None or (abs(p1[0] - last_pt[0]) <= 0.75 and abs(p1[1] - last_pt[1]) <= 0.75):
                            cur_segs.append(("c", p1, p2, p3, p4))
                        else:
                            if len(cur_segs) >= 4:
                                subpaths.append(cur_segs)
                            cur_segs = [("c", p1, p2, p3, p4)]
                        last_pt = p4
                    else:
                        if len(cur_segs) >= 4:
                            subpaths.append(cur_segs)
                        cur_segs = []
                        last_pt = None
                if len(cur_segs) >= 4:
                    subpaths.append(cur_segs)

                for sp_idx, segs in enumerate(subpaths):
                    ops = [s[0] for s in segs]
                    n_l = sum(1 for o in ops if o == "l")
                    n_c = sum(1 for o in ops if o == "c")
                    n_tot = n_l + n_c
                    if n_tot < 4:
                        continue
                    # Ignore simple boxes/axes with only a few straight lines
                    if n_c == 0 and n_l < 15:
                        continue

                    anchors: list[tuple[float, float]] = [segs[0][1]]
                    for s in segs:
                        end_pt = s[2] if s[0] == "l" else s[4]
                        anchors.append(end_pt)
                    arr = np.asarray(anchors, dtype=np.float64)
                    xs = arr[:, 0]
                    ys = arr[:, 1]

                    # Also evaluate dense samples so Bezier-only curves have accurate bbox & height
                    d_xs, d_ys = _dense_sample_path(segs, target_points=240)
                    x_min = float(min(xs.min(), d_xs.min()))
                    x_max = float(max(xs.max(), d_xs.max()))
                    y_min_inv = float(min(ys.min(), d_ys.min()))
                    y_max_inv = float(max(ys.max(), d_ys.max()))
                    y_min_pt = -y_max_inv
                    y_max_pt = -y_min_inv
                    w = x_max - x_min
                    h = y_max_pt - y_min_pt
                    if w < 45.0 or h < 5.0:
                        continue

                    # Exclude closed shapes / loops
                    diag = math.hypot(w, h)
                    end_dist = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
                    if end_dist < 0.18 * diag:
                        continue

                    # Predominantly monotonic X travel (open 1D spectrum, not CV / hysteresis)
                    dx = np.diff(xs)
                    pos_t = float(np.sum(dx[dx > 0]))
                    neg_t = float(np.sum(-dx[dx < 0]))
                    major_t = max(pos_t, neg_t)
                    minor_t = min(pos_t, neg_t)
                    if major_t < 0.70 * w or minor_t > 0.25 * major_t:
                        continue

                    # Local panel text (margin 70pt) and tight label text (margin 22pt)
                    margin = 70.0
                    local_texts = [
                        t
                        for bx0, by0, bx1, by1, t in text_blocks
                        if bx1 >= x_min - margin
                        and bx0 <= x_max + margin
                        and by1 >= y_min_pt - margin
                        and by0 <= y_max_pt + margin
                    ]
                    tight_texts = [
                        t
                        for bx0, by0, bx1, by1, t in text_blocks
                        if bx1 >= x_min - 25.0
                        and bx0 <= x_max + 25.0
                        and by1 >= y_min_pt - 18.0
                        and by0 <= y_max_pt + 18.0
                    ]

                    r_y = float(max(np.ptp(ys), np.ptp(d_ys)))
                    cv_dx = _compute_dx_cv(xs)
                    sigma_hf = _compute_hf_noise(ys)
                    # For dense smooth Bezier curves, evaluate noise on densely sampled curve
                    sigma_hf_dense = _compute_hf_noise(d_ys)

                    vp = _PdfVectorPath(
                        page=pno + 1,
                        d_idx=d_idx,
                        sp_idx=sp_idx,
                        ops=ops,
                        segments=segs,
                        anchors_x=xs,
                        anchors_y=ys,
                        bbox_pt=(x_min, y_min_pt, x_max, y_max_pt),
                        stroke=tuple(round(float(c), 3) for c in stroke) if isinstance(stroke, (tuple, list)) else None,
                        n_l=n_l,
                        n_c=n_c,
                        f_l=n_l / n_tot,
                        f_c=n_c / n_tot,
                        cv_dx=cv_dx,
                        sigma_hf=sigma_hf,
                        r_y=r_y,
                        sigma_hf_dense=sigma_hf_dense,
                        local_ctx=" ".join(local_texts[:30]),
                        tight_ctx=" ".join(tight_texts[:15]),
                    )
                    all_paths.append(vp)
                    by_page[pno + 1].append(vp)
                    page_count += 1
    except Exception:
        return [], {}
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
        shrink_store()
    return all_paths, by_page


def _is_unlabeled_smooth_overlay_of(trace_b: _PdfVectorPath, trace_a: _PdfVectorPath) -> bool:
    """Return True if Bezier trace_b sits directly on top of polyline trace_a as a smooth fit/envelope."""
    bx, by = _dense_sample_path(trace_b.segments, target_points=240)
    if len(bx) < 20 or len(trace_a.anchors_x) < 20:
        return False
    # Sort ascending in x for interpolation
    order_b = np.argsort(bx)
    bx_s, by_s = bx[order_b], by[order_b]
    ax, ay = trace_a.anchors_x, trace_a.anchors_y
    lo = max(float(bx_s[0]), float(ax.min()))
    hi = min(float(bx_s[-1]), float(ax.max()))
    if hi - lo < 0.6 * (float(ax.max()) - float(ax.min())):
        return False
    mask = (ax >= lo) & (ax <= hi)
    if int(np.sum(mask)) < 25:
        return False
    ax_m = ax[mask]
    ay_m = ay[mask]
    by_interp = np.interp(ax_m, bx_s, by_s)
    r_y_a = float(np.ptp(ay_m))
    if r_y_a <= 1e-6:
        return False
    rmse_raw = float(np.sqrt(np.mean((ay_m - by_interp) ** 2)))
    if np.std(ay_m) <= 1e-9 or np.std(by_interp) <= 1e-9:
        return False
    corr = float(np.corrcoef(ay_m, by_interp)[0, 1])
    return corr > 0.94 and rmse_raw < 0.10 * r_y_a


def _same_panel_frame(a: _PdfVectorPath, b: _PdfVectorPath) -> bool:
    """Return True if two traces share the same spectral panel frame on a page."""
    ax0, ay0, ax1, ay1 = a.bbox_pt
    bx0, by0, bx1, by1 = b.bbox_pt
    wa = ax1 - ax0
    wb = bx1 - bx0
    if wa <= 0 or wb <= 0:
        return False
    x_ov = min(ax1, bx1) - max(ax0, bx0)
    if x_ov < 0.70 * min(wa, wb):
        return False
    max_w = max(wa, wb)
    if abs(ax0 - bx0) > 0.22 * max_w or abs(ax1 - bx1) > 0.22 * max_w:
        return False
    # Vertical proximity: stacked traces inside one panel lie within ~2.2x panel width
    y_gap = max(0.0, max(ay0, by0) - min(ay1, by1))
    if y_gap > max(180.0, 1.8 * max_w):
        return False
    return True


def _detect_bezier_handdrawn_pdf(path: Path) -> list[dict]:
    """Rule 1: spec_bezier_handdrawn_spectrum on one PDF."""
    all_paths, by_page = _extract_pdf_bezier_candidates(path)
    if not all_paths:
        return []

    # Global PDF export guard: if ALL traces in the PDF use uniformly spaced
    # Bezier simplification (f_c >= 0.50 and CV(dx) < 0.20), suppress completely.
    if all(p.f_c >= 0.50 and p.cv_dx < 0.20 for p in all_paths):
        return []

    hits: list[dict] = []
    seen_targets: set[tuple[int, int, int]] = set()

    for pno, p_paths in by_page.items():
        if not p_paths:
            continue
        # Page-level global export guard
        if all(p.f_c >= 0.50 and p.cv_dx < 0.20 for p in p_paths):
            continue

        # Identify real discrete instrument polylines on this page
        real_polylines = [
            p
            for p in p_paths
            if p.f_l >= 0.90
            and p.n_l >= 150
            and p.cv_dx < 0.10
            and p.r_y > 1e-6
            and p.sigma_hf > 0.0008 * p.r_y
            and _BEZIER_SPECTRAL_PANEL_RX.search(p.local_ctx)
            and not _BEZIER_EXCLUDE_RX.search(p.local_ctx)
            and not sf._NON_MONOTONIC_PLOT_RX.search(p.local_ctx)
        ]

        # Mode 1A: Sibling within-panel operator-grammar fracture
        sparse_beziers = [
            p
            for p in p_paths
            if p.f_c >= 0.70
            and 4 <= p.n_c <= 45
            and p.cv_dx > 0.35
            and p.r_y > 1e-6
            and p.sigma_hf_dense < 0.0003 * p.r_y
            and not _BEZIER_EXCLUDE_RX.search(p.tight_ctx)
            and not _BEZIER_EXCLUDE_RX.search(p.local_ctx)
            and not sf._NON_MONOTONIC_PLOT_RX.search(p.local_ctx)
        ]

        for tb in sparse_beziers:
            key = (tb.page, tb.d_idx, tb.sp_idx)
            if key in seen_targets:
                continue
            # Find best matching real discrete polyline in the SAME panel frame
            best_pair = None
            for ta in real_polylines:
                if ta.d_idx == tb.d_idx and ta.sp_idx == tb.sp_idx:
                    continue
                if not _same_panel_frame(ta, tb):
                    continue
                # Guard against an unlabeled smooth fit/envelope drawn directly over ta
                if _is_unlabeled_smooth_overlay_of(tb, ta):
                    continue
                # Fisher exact test on c vs l counts: [[N_c_B, N_l_B], [N_c_A, N_l_A]]
                table = [[tb.n_c, tb.n_l], [ta.n_c, ta.n_l]]
                _, p_val = fisher_exact(table, alternative="greater")
                if p_val < 1e-10:
                    if best_pair is None or p_val < best_pair[0]:
                        best_pair = (float(p_val), ta)
            if best_pair is not None:
                p_val, ta = best_pair
                seen_targets.add(key)
                hits.append(
                    _make_hit(
                        "spec_bezier_handdrawn_spectrum",
                        path.name,
                        0.96 if p_val < 1e-20 else 0.93,
                        {
                            "subtype": "sibling_bezier_operator_fracture",
                            "page": pno,
                            "polyline_trace": {
                                "location": f"p{ta.page}#path{ta.d_idx}.{ta.sp_idx}",
                                "n_l": ta.n_l,
                                "n_c": ta.n_c,
                                "f_l": sf._finite_round(ta.f_l, 4),
                                "cv_dx": sf._finite_round(ta.cv_dx, 4),
                                "sigma_hf_rel": sf._finite_round(ta.sigma_hf / ta.r_y, 5),
                                "bbox_pt": [round(v, 1) for v in ta.bbox_pt],
                            },
                            "bezier_trace": {
                                "location": f"p{tb.page}#path{tb.d_idx}.{tb.sp_idx}",
                                "n_l": tb.n_l,
                                "n_c": tb.n_c,
                                "f_c": sf._finite_round(tb.f_c, 4),
                                "cv_dx": sf._finite_round(tb.cv_dx, 4),
                                "sigma_hf_dense_rel": sf._finite_round(tb.sigma_hf_dense / tb.r_y, 6),
                                "bbox_pt": [round(v, 1) for v in tb.bbox_pt],
                            },
                            "fisher_exact_p": float(f"{p_val:.3e}"),
                            "panel_context": tb.local_ctx[:200],
                        },
                    )
                )

        # Mode 1B: Single experimental trace switching mid-curve from dense uniform l
        # polyline (>= 100 steps) to a contiguous sparse c Bezier patch (>= 3 c ops
        # spanning >= 8% of x-axis width).
        for tp in p_paths:
            key = (tp.page, tp.d_idx, tp.sp_idx)
            if key in seen_targets:
                continue
            if tp.n_l < 100 or tp.n_c < 3 or tp.r_y <= 1e-6:
                continue
            if not _BEZIER_SPECTRAL_PANEL_RX.search(tp.local_ctx):
                continue
            if _BEZIER_EXCLUDE_RX.search(tp.local_ctx) or sf._NON_MONOTONIC_PLOT_RX.search(tp.local_ctx):
                continue

            # Extract l-segment steps & noise
            l_dx = np.asarray([abs(s[2][0] - s[1][0]) for s in tp.segments if s[0] == "l"], dtype=np.float64)
            l_dx_nz = l_dx[l_dx > 1e-6]
            if len(l_dx_nz) < 90:
                continue
            l_cv = float(np.std(l_dx_nz) / (float(np.mean(l_dx_nz)) + 1e-12))
            if l_cv >= 0.15:
                continue
            med_l_dx = float(np.median(l_dx_nz))

            # Check HF shot noise on contiguous l runs
            l_noises: list[float] = []
            run_ys: list[float] = []
            for s in tp.segments:
                if s[0] == "l":
                    if not run_ys:
                        run_ys.append(s[1][1])
                    run_ys.append(s[2][1])
                else:
                    if len(run_ys) >= 15:
                        l_noises.append(_compute_hf_noise(np.asarray(run_ys, dtype=np.float64)))
                    run_ys = []
            if len(run_ys) >= 15:
                l_noises.append(_compute_hf_noise(np.asarray(run_ys, dtype=np.float64)))
            max_l_noise = max(l_noises, default=0.0)
            if max_l_noise <= 0.0008 * tp.r_y:
                continue

            # Find contiguous c-op patches
            total_w = tp.bbox_pt[2] - tp.bbox_pt[0]
            best_patch = None
            i = 0
            n_ops = len(tp.segments)
            while i < n_ops:
                if tp.segments[i][0] == "c":
                    j = i
                    while j < n_ops and tp.segments[j][0] == "c":
                        j += 1
                    patch_len = j - i
                    if 3 <= patch_len <= 45:
                        patch_segs = tp.segments[i:j]
                        px0 = min(min(s[1][0], s[4][0]) for s in patch_segs)
                        px1 = max(max(s[1][0], s[4][0]) for s in patch_segs)
                        span_frac = (px1 - px0) / max(1e-6, total_w)
                        c_dx = [abs(s[4][0] - s[1][0]) for s in patch_segs]
                        mean_c_dx = float(np.mean(c_dx))
                        # Sparse patch: spans >= 8% of x-axis width and much coarser than l steps
                        if span_frac >= 0.08 and mean_c_dx >= max(2.5 * med_l_dx, 2.0):
                            # Check zero shot noise inside the Bezier patch
                            _, p_ys = _dense_sample_path(patch_segs, target_points=120)
                            patch_noise = _compute_hf_noise(p_ys)
                            if patch_noise < 0.0003 * tp.r_y:
                                cand = (span_frac, patch_len, i, j, mean_c_dx, patch_noise)
                                if best_patch is None or cand[0] > best_patch[0]:
                                    best_patch = cand
                    i = j
                else:
                    i += 1

            if best_patch is not None:
                span_frac, patch_len, p_start, p_end, mean_c_dx, patch_noise = best_patch
                seen_targets.add(key)
                hits.append(
                    _make_hit(
                        "spec_bezier_handdrawn_spectrum",
                        path.name,
                        0.95 if span_frac >= 0.15 else 0.92,
                        {
                            "subtype": "mid_curve_bezier_patch",
                            "page": pno,
                            "location": f"p{tp.page}#path{tp.d_idx}.{tp.sp_idx}",
                            "n_l": tp.n_l,
                            "n_c": tp.n_c,
                            "l_step_cv": sf._finite_round(l_cv, 4),
                            "l_step_median_pt": sf._finite_round(med_l_dx, 4),
                            "l_sigma_hf_rel": sf._finite_round(max_l_noise / tp.r_y, 5),
                            "patch_c_ops": int(patch_len),
                            "patch_seg_range": [int(p_start), int(p_end)],
                            "patch_x_span_fraction": sf._finite_round(span_frac, 4),
                            "patch_mean_c_step_pt": sf._finite_round(mean_c_dx, 3),
                            "patch_sigma_hf_dense_rel": sf._finite_round(patch_noise / tp.r_y, 6),
                            "panel_context": tp.local_ctx[:200],
                        },
                    )
                )

    return hits


# ===========================================================================
# RULE 2: xps_spin_orbit_splitting_and_xrd_bragg_physics
# ===========================================================================

# 28-element NIST Delta-E_SO +/- tau_Z table:
# (element, shell) -> (delta_e_nist_ev, tau_z_ev, nominal_be_j_hi_ev, is_3d_tm_2p)
NIST_XPS_SPIN_ORBIT: dict[tuple[str, str], tuple[float, float, float, bool]] = {
    ("s", "2p"): (1.18, 0.25, 164.0, False),
    ("p", "2p"): (0.87, 0.25, 133.0, False),
    ("si", "2p"): (0.61, 0.20, 101.0, False),
    ("cl", "2p"): (1.60, 0.25, 199.0, False),
    ("ti", "2p"): (5.72, 0.70, 458.0, True),
    ("v", "2p"): (7.35, 0.70, 516.0, True),
    ("cr", "2p"): (9.30, 0.90, 576.0, True),
    ("mn", "2p"): (11.20, 1.00, 641.0, True),
    ("fe", "2p"): (13.10, 1.20, 710.0, True),
    ("co", "2p"): (15.00, 1.20, 780.0, True),
    ("ni", "2p"): (17.30, 1.20, 855.0, True),
    ("cu", "2p"): (19.80, 0.80, 933.0, True),
    ("zn", "2p"): (23.10, 0.80, 1022.0, False),
    ("zr", "3d"): (2.43, 0.30, 182.0, False),
    ("nb", "3d"): (2.72, 0.30, 205.0, False),
    ("mo", "3d"): (3.15, 0.35, 230.0, False),
    ("pd", "3d"): (5.26, 0.35, 336.0, False),
    ("ag", "3d"): (6.00, 0.35, 368.0, False),
    ("cd", "3d"): (6.74, 0.35, 405.0, False),
    ("in", "3d"): (7.54, 0.40, 444.0, False),
    ("sn", "3d"): (8.41, 0.40, 486.0, False),
    ("te", "3d"): (10.39, 0.45, 574.0, False),
    ("w", "4f"): (2.18, 0.30, 34.0, False),
    ("ir", "4f"): (2.98, 0.35, 62.0, False),
    ("pt", "4f"): (3.33, 0.35, 72.0, False),
    ("au", "4f"): (3.67, 0.35, 85.0, False),
    ("pb", "4f"): (4.86, 0.40, 138.0, False),
    ("bi", "4f"): (5.31, 0.40, 159.0, False),
}

_XPS_DOUBLET_TOKEN_RX = re.compile(
    r"(?:(?<![a-z])(?P<elem>si|cl|ti|cr|mn|fe|co|ni|cu|zn|zr|nb|mo|pd|ag|cd|in|sn|te|ir|pt|au|pb|bi|ru|sb|s|p|v|w)"
    r"(?:\s*(?:\(?\s*(?:[0-9]\s*[+−-]|(?:i{1,3}|iv|v|vi|0))\s*\)?|\d\+|\d\-|0))?\s*)?"
    r"(?P<shell>2p|3d|4f)\s*[_(-]?\s*(?P<j>(?:1|3|5|7)\s*/\s*2)\s*\)?",
    re.IGNORECASE,
)

_XPS_CONTEXT_ELEM_SHELL_RX = re.compile(
    r"(?<![a-z])(?P<elem>si|cl|ti|cr|mn|fe|co|ni|cu|zn|zr|nb|mo|pd|ag|cd|in|sn|te|ir|pt|au|pb|bi|ru|sb|s|p|v|w)"
    r"\s*(?:\(?\s*(?:[0-9]\s*[+−-]|(?:i{1,3}|iv|v|vi|0))\s*\)?|\d\+)?\s*(?P<shell>2p|3d|4f)(?![a-z0-9])",
    re.IGNORECASE,
)

_XPS_SAT_RX = re.compile(r"\b(?:sat(?:ellite)?s?|shake[- ]?(?:up|off)|plasmon|loss|auger|multiplet)\b", re.IGNORECASE)
_XPS_KE_RX = re.compile(r"(?:kinetic\s*energy|(?<![a-z])k\.?\s*e\.?(?![a-z]))", re.IGNORECASE)
_XPS_FWHM_COL_RX = re.compile(r"(?:\bfwhm\b|full\s*width|peak\s*width|\bwidth\s*\(\s*ev\s*\))", re.IGNORECASE)
_XPS_BE_HDR_RX = re.compile(
    r"(?:binding\s*energy|(?<![a-z])b\.?\s*e\.?(?![a-z])|peak\s*position|position\s*\(\s*ev\s*\)|center\s*\(\s*ev\s*\))",
    re.IGNORECASE,
)


def _has_xps_overlap(elem: str, shell: str, context: str) -> bool:
    """Return True if the doublet suffers from a known severe spectral overlap."""
    el = elem.lower()
    sh = shell.lower()
    ctx = context.lower()
    if (el, sh) in {("ru", "3d"), ("sb", "3d")}:
        return True
    if (el, sh) == ("mo", "3d") and re.search(r"(?<![a-z])s\s*2s(?![a-z0-9])", ctx):
        return True
    if (el, sh) == ("bi", "4f") and re.search(r"(?<![a-z])s\s*2p(?![a-z0-9])", ctx):
        return True
    if re.search(r"(?<![a-z])(?:ru\s*3d|sb\s*3d)(?![a-z0-9])", ctx):
        if (el, sh) in {("ru", "3d"), ("sb", "3d")}:
            return True
    return False


def _parse_xps_doublet_label(label: str, context: str = "") -> tuple[str, str, str, str] | None:
    """Return (element, shell, j_str, species_key) or None."""
    m = _XPS_DOUBLET_TOKEN_RX.search(label)
    if not m:
        return None
    shell = m.group("shell").lower()
    j_str = re.sub(r"\s+", "", m.group("j"))
    elem = (m.group("elem") or "").lower()

    # Validate j belongs to shell
    exp = sf._expected_doublet_ratio(shell)
    if exp is None or j_str not in (exp[0], exp[1]):
        return None

    # If element wasn't directly attached to the shell token, infer uniquely from label or context
    if not elem:
        cands = {
            cm.group("elem").lower()
            for cm in _XPS_CONTEXT_ELEM_SHELL_RX.finditer(label)
            if cm.group("shell").lower() == shell
        }
        if not cands and context:
            cands = {
                cm.group("elem").lower()
                for cm in _XPS_CONTEXT_ELEM_SHELL_RX.finditer(context)
                if cm.group("shell").lower() == shell
            }
        if len(cands) == 1:
            elem = next(iter(cands))
        else:
            return None

    # Build species key preserving oxidation state / chemical environment, stripping only the j fraction
    # Replace the matched shell+j with just elem+shell so "Mo4+ 3d5/2" and "Mo4+ 3d3/2" share key "mo4+ 3d"
    j_start, j_end = m.span("j")
    stripped = (label[:j_start] + " " + label[j_end:]).lower()
    stripped = stripped.replace("−", "-").replace("–", "-")
    stripped = re.sub(r"[()_\[\]]+", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return elem, shell, j_str, stripped


def _net_peak_profile(x: np.ndarray, y: np.ndarray, bg: np.ndarray | None) -> tuple[float, float, float, bool, bool]:
    """Return (area, peak_be, fwhm, is_unimodal, well_contained)."""
    if len(x) < 10:
        return 0.0, 0.0, 0.0, False, False
    if x[-1] < x[0]:
        x = x[::-1]
        y = y[::-1]
        if bg is not None:
            bg = bg[::-1]

    y_net = y.copy()
    used_bg = False
    if bg is not None and len(bg) == len(y):
        peak_span = float(np.max(y) - np.min(y))
        if peak_span > 1e-12:
            edge_bg_diff = max(abs(float(y[0] - bg[0])), abs(float(y[-1] - bg[-1])))
            edge_zero_diff = max(abs(float(y[0])), abs(float(y[-1])))
            if edge_bg_diff < edge_zero_diff and edge_bg_diff < 0.15 * peak_span:
                y_net = y - bg
                used_bg = True
    if not used_bg:
        base = np.linspace(float(y_net[0]), float(y_net[-1]), len(y_net))
        y_net = y_net - base

    y_net = np.maximum(0.0, y_net)
    peak_max = float(np.max(y_net))
    if peak_max <= 1e-12:
        return 0.0, 0.0, 0.0, False, False

    peak_idx = int(np.argmax(y_net))
    peak_be = float(x[peak_idx])
    # Parabolic sub-step refinement when interior peak
    if 0 < peak_idx < len(x) - 1:
        y0, y1, y2 = float(y_net[peak_idx - 1]), float(y_net[peak_idx]), float(y_net[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12 and y1 >= y0 and y1 >= y2:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                step = 0.5 * (float(x[peak_idx + 1]) - float(x[peak_idx - 1]))
                peak_be = float(x[peak_idx]) + delta * step

    dist_left = peak_be - float(x[0])
    dist_right = float(x[-1]) - peak_be
    tail_frac = max(float(y_net[0]), float(y_net[-1])) / peak_max
    well_contained = dist_left >= 0.6 and dist_right >= 0.6 and tail_frac <= 0.20

    # Linearly interpolated FWHM around peak_idx
    half = 0.5 * peak_max
    x_left = None
    for i in range(peak_idx, 0, -1):
        if y_net[i - 1] <= half <= y_net[i]:
            dy = float(y_net[i] - y_net[i - 1])
            frac = (half - float(y_net[i - 1])) / dy if dy > 1e-12 else 0.5
            x_left = float(x[i - 1]) + frac * float(x[i] - x[i - 1])
            break
    x_right = None
    for i in range(peak_idx, len(x) - 1):
        if y_net[i] >= half >= y_net[i + 1]:
            dy = float(y_net[i] - y_net[i + 1])
            frac = (float(y_net[i]) - half) / dy if dy > 1e-12 else 0.5
            x_right = float(x[i]) + frac * float(x[i + 1] - x[i])
            break

    fwhm = (x_right - x_left) if (x_left is not None and x_right is not None and x_right > x_left) else 0.0

    # Check unimodality: no secondary local maximum > 0.35 * peak_max separated by > 0.5 eV
    is_unimodal = True
    for i in range(1, len(y_net) - 1):
        if y_net[i] > 0.35 * peak_max and y_net[i] >= y_net[i - 1] and y_net[i] >= y_net[i + 1]:
            if abs(float(x[i]) - peak_be) > max(0.5, 1.2 * fwhm):
                # Ensure there is an actual valley (< 0.80 * secondary peak) between them
                lo_i, hi_i = sorted((i, peak_idx))
                if float(np.min(y_net[lo_i : hi_i + 1])) < 0.80 * float(y_net[i]):
                    is_unimodal = False
                    break

    area = float(abs(np.trapezoid(y_net, x)))
    return area, peak_be, fwhm, is_unimodal, well_contained


def _evaluate_xps_doublet_pair(
    *,
    file_name: str,
    location: str,
    elem: str,
    shell: str,
    species: str,
    label_hi: str,
    label_lo: str,
    be_hi: float,
    be_lo: float,
    fwhm_hi: float | None,
    fwhm_lo: float | None,
    context: str,
    source_kind: str,
) -> list[dict]:
    """Evaluate a single matched (j_>, j_<) XPS doublet against NIST splitting & Coster-Kronig physics."""
    hits: list[dict] = []
    entry = NIST_XPS_SPIN_ORBIT.get((elem.lower(), shell.lower()))
    if entry is None:
        return hits
    if _has_xps_overlap(elem, shell, context):
        return hits
    delta_nist, tau_z, nom_be, is_3d_tm = entry

    # Plausible binding energy sanity window (+/- 35 eV around nominal NIST BE)
    if not (nom_be - 35.0 <= be_hi <= nom_be + 55.0 and nom_be - 35.0 <= be_lo <= nom_be + 55.0):
        return hits

    delta_obs = be_lo - be_hi

    # (a) Ordering inversion: E_B(j_>) > E_B(j_<) + 0.15 eV
    if be_hi > be_lo + 0.15:
        hits.append(
            _make_hit(
                "xps_spin_orbit_splitting_and_xrd_bragg_physics",
                file_name,
                0.96,
                {
                    "subtype": "xps_spin_orbit_ordering_inversion",
                    "source_kind": source_kind,
                    "location": location,
                    "element": elem.capitalize(),
                    "shell": shell,
                    "species": species,
                    "label_j_gt": label_hi[:80],
                    "label_j_lt": label_lo[:80],
                    "be_j_gt_ev": sf._finite_round(be_hi, 3),
                    "be_j_lt_ev": sf._finite_round(be_lo, 3),
                    "delta_e_obs_ev": sf._finite_round(delta_obs, 3),
                    "delta_e_nist_ev": delta_nist,
                    "tau_z_ev": tau_z,
                },
            )
        )
        return hits

    # (b) Delta-E_SO contradiction: |Delta_obs - Delta_NIST| > max(2.5 * tau_Z, 1.0 eV)
    tol = max(2.5 * tau_z, 1.0)
    dev = abs(delta_obs - delta_nist)
    if dev > tol:
        hits.append(
            _make_hit(
                "xps_spin_orbit_splitting_and_xrd_bragg_physics",
                file_name,
                0.95 if dev > 1.5 * tol else 0.92,
                {
                    "subtype": "xps_spin_orbit_splitting_contradiction",
                    "source_kind": source_kind,
                    "location": location,
                    "element": elem.capitalize(),
                    "shell": shell,
                    "species": species,
                    "label_j_gt": label_hi[:80],
                    "label_j_lt": label_lo[:80],
                    "be_j_gt_ev": sf._finite_round(be_hi, 3),
                    "be_j_lt_ev": sf._finite_round(be_lo, 3),
                    "delta_e_obs_ev": sf._finite_round(delta_obs, 3),
                    "delta_e_nist_ev": delta_nist,
                    "tau_z_ev": tau_z,
                    "allowed_tolerance_ev": sf._finite_round(tol, 3),
                    "abs_deviation_ev": sf._finite_round(dev, 3),
                },
            )
        )
        return hits

    # (c) Coster-Kronig FWHM inversion: FWHM_{j_<} < 0.72 * FWHM_{j_>}
    # Strictly clean non-3d-TM non-overlapping doublets only!
    if (
        not is_3d_tm
        and fwhm_hi is not None
        and fwhm_lo is not None
        and 0.25 <= fwhm_hi <= 8.0
        and 0.25 <= fwhm_lo <= 8.0
        and fwhm_lo < 0.72 * fwhm_hi
    ):
        ratio = fwhm_lo / fwhm_hi
        hits.append(
            _make_hit(
                "xps_spin_orbit_splitting_and_xrd_bragg_physics",
                file_name,
                0.93 if ratio < 0.60 else 0.90,
                {
                    "subtype": "xps_coster_kronig_fwhm_inversion",
                    "source_kind": source_kind,
                    "location": location,
                    "element": elem.capitalize(),
                    "shell": shell,
                    "species": species,
                    "label_j_gt": label_hi[:80],
                    "label_j_lt": label_lo[:80],
                    "be_j_gt_ev": sf._finite_round(be_hi, 3),
                    "be_j_lt_ev": sf._finite_round(be_lo, 3),
                    "fwhm_j_gt_ev": sf._finite_round(fwhm_hi, 3),
                    "fwhm_j_lt_ev": sf._finite_round(fwhm_lo, 3),
                    "fwhm_ratio_lt_over_gt": sf._finite_round(ratio, 4),
                },
            )
        )

    return hits


def _check_xps_curve_block(cols: list[sf.TabularColumn], sheet_name: str, file_name: str) -> list[dict]:
    """Check XPS fitted spectral curve blocks in .xlsx/.csv for NIST splitting & FWHM physics."""
    hits: list[dict] = []
    block_text = " ".join([sheet_name] + [c.full_label for c in cols])
    if not sf._XPS_CONTEXT_RX.search(block_text):
        return hits
    if _XPS_KE_RX.search(block_text):
        return hits

    # Partition into single-BE subgroups
    subgroups: list[tuple[sf.TabularColumn, list[sf.TabularColumn]]] = []
    cur_x: sf.TabularColumn | None = None
    cur_ys: list[sf.TabularColumn] = []
    for col in cols:
        lbl = col.full_label
        mono, _ = sf._is_monotonic(col.values, min_frac=0.95)
        is_be_range = (
            len(col.values) >= 20
            and mono
            and -5.0 <= float(col.values.min()) <= 1500.0
            and 3.0 <= float(col.values.max() - col.values.min()) <= 1500.0
        )
        if (col.is_x or sf._XPS_BE_COL_RX.search(lbl)) and is_be_range:
            if cur_x is not None and cur_ys:
                subgroups.append((cur_x, cur_ys))
            cur_x = col
            cur_ys = []
        elif cur_x is not None:
            cur_ys.append(col)
    if cur_x is not None and cur_ys:
        subgroups.append((cur_x, cur_ys))

    for x_col, y_cols in subgroups:
        if len(y_cols) < 2 or _XPS_KE_RX.search(x_col.full_label):
            continue
        # Require explicit Binding Energy indication in x_col or block
        if not (sf._XPS_BE_COL_RX.search(x_col.full_label) or _XPS_BE_HDR_RX.search(block_text)):
            continue

        bg_cols: list[sf.TabularColumn] = []
        comp_cols: list[sf.TabularColumn] = []
        for c in y_cols:
            lbl = c.full_label
            if sf._XPS_RESID_RX.search(lbl) or sf._XPS_ENV_RX.search(lbl) or sf._XPS_RAW_RX.search(lbl):
                continue
            if sf._XPS_BG_RX.search(lbl):
                bg_cols.append(c)
            else:
                comp_cols.append(c)

        def align(c: sf.TabularColumn) -> tuple[np.ndarray, np.ndarray] | None:
            if len(c.rows) == len(x_col.rows) and np.array_equal(c.rows, x_col.rows):
                return x_col.values, c.values
            common, ix, iy = np.intersect1d(x_col.rows, c.rows, return_indices=True)
            if len(common) < 20:
                return None
            return x_col.values[ix], c.values[iy]

        bg_al = align(bg_cols[0]) if len(bg_cols) == 1 else None
        groups: dict[tuple[str, str, str], dict[str, sf.TabularColumn]] = defaultdict(dict)
        for cc in comp_cols:
            if _XPS_SAT_RX.search(cc.full_label):
                continue
            parsed = _parse_xps_doublet_label(cc.full_label, block_text)
            if parsed is None:
                continue
            elem, shell, j_str, species = parsed
            groups[(elem, shell, species)][j_str] = cc

        for (elem, shell, species), j_map in groups.items():
            exp = sf._expected_doublet_ratio(shell)
            if exp is None:
                continue
            j_hi, j_lo, _ = exp
            if j_hi not in j_map or j_lo not in j_map:
                continue
            col_hi, col_lo = j_map[j_hi], j_map[j_lo]
            al_hi = align(col_hi)
            al_lo = align(col_lo)
            if al_hi is None or al_lo is None:
                continue
            x_hi, y_hi = al_hi
            x_lo, y_lo = al_lo
            bg_hi = bg_al[1] if (bg_al is not None and len(bg_al[1]) == len(y_hi)) else None
            bg_lo = bg_al[1] if (bg_al is not None and len(bg_al[1]) == len(y_lo)) else None
            area_hi, be_hi, fwhm_hi, uni_hi, ok_hi = _net_peak_profile(x_hi, y_hi, bg_hi)
            area_lo, be_lo, fwhm_lo, uni_lo, ok_lo = _net_peak_profile(x_lo, y_lo, bg_lo)
            if not (ok_hi and ok_lo and uni_hi and uni_lo) or area_hi <= 1e-9 or area_lo <= 1e-9:
                continue
            hits.extend(
                _evaluate_xps_doublet_pair(
                    file_name=file_name,
                    location=f"{sheet_name}!{col_hi.col_letter},{col_lo.col_letter}",
                    elem=elem,
                    shell=shell,
                    species=species,
                    label_hi=f"{col_hi.col_letter} ({col_hi.full_label})",
                    label_lo=f"{col_lo.col_letter} ({col_lo.full_label})",
                    be_hi=be_hi,
                    be_lo=be_lo,
                    fwhm_hi=fwhm_hi if fwhm_hi > 0 else None,
                    fwhm_lo=fwhm_lo if fwhm_lo > 0 else None,
                    context=block_text,
                    source_kind="tabular_spectrum",
                )
            )
    return hits


def _check_xps_summary_table(table: RowTable) -> list[dict]:
    """Check structured XPS peak summary table (from .xlsx/.csv or JATS XML)."""
    hits: list[dict] = []
    ctx = f"{table.caption} {' '.join(table.headers)}"
    if not sf._XPS_CONTEXT_RX.search(ctx):
        return hits
    if _XPS_KE_RX.search(ctx):
        return hits

    # Find BE column(s) and optional FWHM column(s)
    be_cols: list[int] = []
    fwhm_cols: list[int] = []
    for idx, h in enumerate(table.headers):
        if _XPS_KE_RX.search(h):
            continue
        if _XPS_FWHM_COL_RX.search(h):
            fwhm_cols.append(idx)
        elif _XPS_BE_HDR_RX.search(h) and not re.search(r"shift|delta|Δ|diff|splitting", h, re.IGNORECASE):
            be_cols.append(idx)

    if not be_cols:
        return hits

    # Case 1: Wide table where columns themselves name j_> and j_< (e.g. "Au 4f7/2 BE (eV)", "Au 4f5/2 BE (eV)")
    wide_be_groups: dict[tuple[str, str, str], dict[str, int]] = defaultdict(dict)
    wide_fwhm_groups: dict[tuple[str, str, str], dict[str, int]] = defaultdict(dict)
    for idx in be_cols:
        parsed = _parse_xps_doublet_label(table.headers[idx], ctx)
        if parsed and not _XPS_SAT_RX.search(table.headers[idx]):
            e, sh, j, sp = parsed
            sp_clean = re.sub(r"\b(?:binding|energy|be|ev|position|center)\b", "", sp).strip()
            wide_be_groups[(e, sh, sp_clean)][j] = idx
    for idx in fwhm_cols:
        parsed = _parse_xps_doublet_label(table.headers[idx], ctx)
        if parsed and not _XPS_SAT_RX.search(table.headers[idx]):
            e, sh, j, sp = parsed
            sp_clean = re.sub(r"\b(?:fwhm|full|width|ev)\b", "", sp).strip()
            wide_fwhm_groups[(e, sh, sp_clean)][j] = idx

    if wide_be_groups:
        for (elem, shell, sp), j_map in wide_be_groups.items():
            exp = sf._expected_doublet_ratio(shell)
            if not exp or exp[0] not in j_map or exp[1] not in j_map:
                continue
            ci_hi, ci_lo = j_map[exp[0]], j_map[exp[1]]
            fw_map = wide_fwhm_groups.get((elem, shell, sp), {})
            fi_hi = fw_map.get(exp[0])
            fi_lo = fw_map.get(exp[1])
            for r_idx, r in enumerate(table.rows):
                if max(ci_hi, ci_lo) >= len(r):
                    continue
                be_hi = sf._safe_float(r[ci_hi])
                be_lo = sf._safe_float(r[ci_lo])
                if be_hi is None or be_lo is None:
                    continue
                fw_hi = sf._safe_float(r[fi_hi]) if (fi_hi is not None and fi_hi < len(r)) else None
                fw_lo = sf._safe_float(r[fi_lo]) if (fi_lo is not None and fi_lo < len(r)) else None
                row_lbl = r[0] if r else f"row{r_idx + 1}"
                hits.extend(
                    _evaluate_xps_doublet_pair(
                        file_name=table.file,
                        location=f"{table.location} row {r_idx + 1} ({row_lbl[:30]})",
                        elem=elem,
                        shell=shell,
                        species=f"{row_lbl[:30]} {sp}".strip(),
                        label_hi=table.headers[ci_hi],
                        label_lo=table.headers[ci_lo],
                        be_hi=be_hi,
                        be_lo=be_lo,
                        fwhm_hi=fw_hi,
                        fwhm_lo=fw_lo,
                        context=f"{ctx} {row_lbl}",
                        source_kind=f"{table.source_kind}_table",
                    )
                )
        return hits

    # Case 2: Row-oriented summary table (rows name orbitals/peaks, columns are BE and optional FWHM)
    be_i = be_cols[0]
    fwhm_i = fwhm_cols[0] if fwhm_cols else None
    if be_i == 0:
        return hits

    # Track optional leading Sample column (when col 0 is sample and col 1 is peak/orbital)
    sample_col_present = be_i >= 2 and any(
        re.search(r"sample|catalyst|material|electrode|specimen|name", table.headers[0], re.IGNORECASE)
        for _ in (0,)
    )
    current_sample = ""
    groups: dict[tuple[str, str, str, str], dict[str, tuple[str, float, float | None]]] = defaultdict(dict)

    for r in table.rows:
        if be_i >= len(r):
            continue
        if sample_col_present:
            if r[0].strip():
                current_sample = r[0].strip()
            lbl = " ".join(r[1:be_i]).strip()
        else:
            lbl = " ".join(r[:be_i]).strip()
        if not lbl or _XPS_SAT_RX.search(lbl):
            continue
        be_val = sf._safe_float(r[be_i])
        if be_val is None:
            continue
        fw_val = sf._safe_float(r[fwhm_i]) if (fwhm_i is not None and fwhm_i < len(r)) else None
        parsed = _parse_xps_doublet_label(lbl, ctx)
        if parsed is None:
            continue
        elem, shell, j_str, species = parsed
        groups[(current_sample, elem, shell, species)][j_str] = (lbl, be_val, fw_val)

    for (sample, elem, shell, species), j_map in groups.items():
        exp = sf._expected_doublet_ratio(shell)
        if exp is None:
            continue
        j_hi, j_lo, _ = exp
        if j_hi in j_map and j_lo in j_map:
            lbl_hi, be_hi, fw_hi = j_map[j_hi]
            lbl_lo, be_lo, fw_lo = j_map[j_lo]
            hits.extend(
                _evaluate_xps_doublet_pair(
                    file_name=table.file,
                    location=f"{table.location}" + (f" ({sample[:30]})" if sample else ""),
                    elem=elem,
                    shell=shell,
                    species=f"{sample} {species}".strip(),
                    label_hi=lbl_hi,
                    label_lo=lbl_lo,
                    be_hi=be_hi,
                    be_lo=be_lo,
                    fwhm_hi=fw_hi,
                    fwhm_lo=fw_lo,
                    context=ctx,
                    source_kind=f"{table.source_kind}_table",
                )
            )
    return hits


# ---------------------------------------------------------------------------
# XRD Bragg & Cubic Physics
# ---------------------------------------------------------------------------

XRD_ANODE_WAVELENGTHS: dict[str, float] = {
    "Cu_Ka1": 1.54060,
    "Cu_Ka_avg": 1.54184,
    "Co_Ka1": 1.78897,
    "Co_Ka_avg": 1.79026,
    "Mo_Ka1": 0.70930,
    "Mo_Ka_avg": 0.71073,
    "Cr_Ka1": 2.28970,
    "Cr_Ka_avg": 2.29100,
    "Fe_Ka1": 1.93604,
    "Fe_Ka_avg": 1.93735,
    "Ag_Ka1": 0.55941,
    "Ag_Ka_avg": 0.56087,
}

_XRD_CONTEXT_RX = re.compile(
    r"(?:(?<![a-z])(?:xrd|pxrd|gixrd|bragg|diffraction|miller|hkl|lattice|interplanar|"
    r"d[- ]?spacing|2\s*[-]?\s*theta|2θ|crystallographic|jcpds|icdd|pdf\s*#)(?![a-z]))",
    re.IGNORECASE,
)
_XRD_SYNCHROTRON_OR_NEUTRON_RX = re.compile(
    r"(?:synchrotron|neutron|beamline|(?<![a-z])(?:aps|esrf|spring[- ]?8|ssrl|nsls|desy|petra|sls|saed|tem)(?![a-z])|"
    r"electron\s*diffraction)",
    re.IGNORECASE,
)
_XRD_ANGLE_COL_RX = re.compile(
    r"(?:2\s*[-]?\s*theta|2θ|two\s*theta|bragg\s*angle|diffraction\s*angle|"
    r"(?:^|[\s_(])theta(?:\s*\(|$|[\s_)])|(?:^|[\s_(])θ(?:\s*\(|$|[\s_)]))",
    re.IGNORECASE,
)
_XRD_D_COL_RX = re.compile(
    r"(?:d[- ]?spacing|interplanar|(?<![a-z])d\s*(?:_?\s*hkl)?\s*(?:\(\s*(?:a|å|angstrom|nm|pm)\s*\)|/\s*(?:a|å|nm|pm)|$))",
    re.IGNORECASE,
)
_XRD_D_EXCLUDE_RX = re.compile(
    r"(?:1\s*/\s*d|diameter|pore|particle|grain|crystallite|domain|size|thickness|distance|density|depth|dose|day|delta|Δ|diff)",
    re.IGNORECASE,
)
_XRD_HKL_COL_RX = re.compile(
    r"(?:(?<![a-z])(?:h\s*k\s*l|miller|plane|planes|reflection|reflections|index|indices)(?![a-z])|\(\s*h\s*k\s*l\s*\))",
    re.IGNORECASE,
)
_XRD_CUBIC_EXPLICIT_RX = re.compile(
    r"(?:(?<![a-z])(?:cubic|fcc|bcc|face[- ]?centered\s*cubic|body[- ]?centered\s*cubic|"
    r"simple\s*cubic|diamond\s*cubic|fm\s*[-−¯]?\s*3\s*m|im\s*[-−¯]?\s*3\s*m|fd\s*[-−¯]?\s*3\s*m|"
    r"pm\s*[-−¯]?\s*3\s*m|pn\s*[-−¯]?\s*3\s*m|ia\s*[-−¯]?\s*3\s*d|f\s*[-−¯]?\s*4\s*3\s*m|"
    r"rocksalt|fluorite|zinc\s*blende)(?![a-z]))",
    re.IGNORECASE,
)
_XRD_NON_SINGLE_CUBIC_RX = re.compile(
    r"(?:tetragonal|hexagonal|orthorhombic|monoclinic|triclinic|rhombohedral|trigonal|wurtzite|"
    r"multi[- ]?phase|two[- ]?phase|biphasic|mixed[- ]?phase|mixture|secondary\s*phase|second\s*phase|"
    r"minor\s*phase|impurity|impurities|composite|heterostructure|core[- ]?shell|polymorph|precipitate)",
    re.IGNORECASE,
)
_XRD_EXTINCTION_EXCLUDE_RX = re.compile(
    r"(?:superlattice|superstructure|ordered|ordering|(?<![a-z])(?:l1_?0|l1_?2|b2|d0_?3)(?![a-z0-9])|"
    r"secondary\s*phase|second\s*phase|impurity|impurities|minor\s*phase|multi[- ]?phase|two[- ]?phase|"
    r"biphasic|mixture|composite|heterostructure|core[- ]?shell|polymorph|precipitate|intermetallic|"
    r"double\s*diffraction|multiple\s*diffraction|umweganregung|forbidden\s*reflection|"
    r"synchrotron|neutron|saed|electron\s*diffraction)",
    re.IGNORECASE,
)
_XRD_FCC_RX = re.compile(r"(?:(?<![a-z])(?:fcc|face[- ]?centered\s*cubic|fm\s*[-−¯]?\s*3\s*m)(?![a-z]))", re.IGNORECASE)
_XRD_BCC_RX = re.compile(r"(?:(?<![a-z])(?:bcc|body[- ]?centered\s*cubic|im\s*[-−¯]?\s*3\s*m)(?![a-z]))", re.IGNORECASE)
_XRD_DIAMOND_RX = re.compile(r"(?:(?<![a-z])(?:diamond(?:\s*cubic)?|fd\s*[-−¯]?\s*3\s*m)(?![a-z]))", re.IGNORECASE)
_XRD_SPINEL_RX = re.compile(r"(?:spinel|pyrochlore|o\s*4\b|o\s*7\b|fe3o4|co3o4|mn3o4|limn2o4|mgal2o4)", re.IGNORECASE)
_XRD_LAMBDA_RX = re.compile(r"(?:λ|lambda|wavelength)\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)\s*(å|a\b|angstrom|nm)", re.IGNORECASE)

_HKL_TRIPLE_PAREN_RX = re.compile(r"^\s*\(?\s*([-−]?\d)\s*[,\s]\s*([-−]?\d)\s*[,\s]\s*([-−]?\d)\s*\)?\s*$")
_HKL_COMPACT_RX = re.compile(r"^\s*\(?\s*([-−]?\d)([-−]?\d)([-−]?\d)\s*\)?\s*$")
_HKIL_4_RX = re.compile(r"\(?\s*[-−]?\d\s*[-−]?\d\s*[-−]?\d\s*[-−]?\d\s*\)?")


def _parse_hkl(raw: str) -> tuple[int, int, int] | None:
    """Parse a single unambiguous cubic Miller index triple (h, k, l)."""
    s = (raw or "").strip()
    if not s or "/" in s or "+" in s or "&" in s or "and" in s.lower():
        return None
    # Strip trailing phase markers only if unambiguous; reject multi-peak annotations
    m = _HKL_TRIPLE_PAREN_RX.match(s)
    if not m:
        # Reject 4-index hexagonal (hkil)
        compact = re.sub(r"[\s()]+", "", s).replace("−", "-")
        if re.fullmatch(r"(?:-?\d){4}", compact):
            return None
        m = _HKL_COMPACT_RX.match(s)
    if not m:
        return None
    try:
        h = int(m.group(1).replace("−", "-"))
        k = int(m.group(2).replace("−", "-"))
        l = int(m.group(3).replace("−", "-"))
    except ValueError:
        return None
    if h == 0 and k == 0 and l == 0:
        return None
    return (h, k, l)


def _check_xrd_table(table: RowTable, paper_text: str = "") -> list[dict]:
    """Run XRD Bragg closure, cubic sin^2(theta) scaling, and systematic extinction checks."""
    hits: list[dict] = []
    ctx = f"{table.caption} {' '.join(table.headers)}"
    if not _XRD_CONTEXT_RX.search(ctx):
        return hits

    full_ctx = f"{ctx} {paper_text[:15000]}"

    angle_i = None
    d_i = None
    hkl_i = None
    h_i = k_i = l_i = None

    for idx, h in enumerate(table.headers):
        hl = h.strip().lower()
        if angle_i is None and _XRD_ANGLE_COL_RX.search(h) and not re.search(r"fwhm|width|shift|delta|Δ|diff|error", h, re.IGNORECASE):
            angle_i = idx
        elif d_i is None and _XRD_D_COL_RX.search(h) and not _XRD_D_EXCLUDE_RX.search(h):
            d_i = idx
        elif hkl_i is None and _XRD_HKL_COL_RX.search(h):
            hkl_i = idx
        elif hl == "h":
            h_i = idx
        elif hl == "k":
            k_i = idx
        elif hl == "l":
            l_i = idx

    # ------------------------------------------------------------------
    # 2B-1: Multi-anode Bragg closure d = lambda / (2 sin theta)
    # ------------------------------------------------------------------
    if (
        angle_i is not None
        and d_i is not None
        and not _XRD_SYNCHROTRON_OR_NEUTRON_RX.search(full_ctx)
    ):
        d_hdr = table.headers[d_i].lower()
        explicit_nm = bool(re.search(r"\(\s*nm\s*\)|/\s*nm\b|\bnm\b", d_hdr))
        explicit_pm = bool(re.search(r"\(\s*pm\s*\)|/\s*pm\b|\bpm\b", d_hdr))
        explicit_ang = bool(re.search(r"(?:å|angstrom|\(\s*a\s*\)|/\s*a\b)", d_hdr))

        pairs: list[tuple[float, float]] = []
        for r in table.rows:
            if max(angle_i, d_i) >= len(r):
                continue
            ang = sf._safe_float(r[angle_i])
            dval = sf._safe_float(r[d_i])
            if ang is None or dval is None:
                continue
            if not (2.0 <= ang <= 170.0 and 0.02 <= dval <= 100.0):
                continue
            pairs.append((ang, dval))

        if len(pairs) >= 3:
            angs = np.asarray([p[0] for p in pairs], dtype=np.float64)
            ds_raw = np.asarray([p[1] for p in pairs], dtype=np.float64)
            # Sanity: d-spacing must trend inversely with diffraction angle
            if np.std(angs) > 1e-6 and np.std(ds_raw) > 1e-6:
                sp_r, _ = spearmanr(angs, ds_raw)
            else:
                sp_r = 0.0
            if math.isfinite(sp_r) and sp_r <= -0.5:
                # Candidate wavelengths: all 6 standard anodes + any custom lambda mentioned in text
                wls: dict[str, float] = dict(XRD_ANODE_WAVELENGTHS)
                for lm in _XRD_LAMBDA_RX.finditer(full_ctx):
                    lv = sf._safe_float(lm.group(1))
                    if lv is not None and 0.05 <= lv <= 5.0:
                        if lm.group(2).lower() == "nm":
                            lv *= 10.0
                        if 0.1 <= lv <= 5.0:
                            wls[f"explicit_{lv:.4f}A"] = lv

                # Candidate d-unit scales
                if explicit_nm:
                    d_scales = [("nm->A", 10.0)]
                elif explicit_pm:
                    d_scales = [("pm->A", 0.01)]
                elif explicit_ang:
                    d_scales = [("A", 1.0)]
                else:
                    d_scales = [("A", 1.0), ("nm->A", 10.0)]

                best = None
                for an_name, lam in wls.items():
                    for mode_name, div in (("2theta", 2.0), ("theta", 1.0)):
                        thetas = np.radians(angs / div)
                        if np.any(thetas >= math.pi / 2.0 - 1e-4):
                            continue
                        sin_t = np.sin(thetas)
                        if np.any(sin_t <= 1e-6):
                            continue
                        d_pred = lam / (2.0 * sin_t)
                        for u_name, sc in d_scales:
                            d_obs = ds_raw * sc
                            rel_errs = np.abs(d_obs - d_pred) / d_pred
                            n_bad = int(np.sum(rel_errs > 0.03))
                            med_err = float(np.median(rel_errs))
                            max_err = float(np.max(rel_errs))
                            cand = (n_bad, med_err, max_err, an_name, mode_name, u_name, d_pred, d_obs, rel_errs)
                            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                                best = cand

                if best is not None and best[0] >= 2:
                    n_bad, med_err, max_err, an_name, mode_name, u_name, d_pred, d_obs, rel_errs = best
                    hits.append(
                        _make_hit(
                            "xps_spin_orbit_splitting_and_xrd_bragg_physics",
                            table.file,
                            0.95 if max_err > 0.08 else 0.91,
                            {
                                "subtype": "xrd_bragg_closure_violation",
                                "source_kind": table.source_kind,
                                "location": table.location,
                                "table_caption": table.caption[:180],
                                "n_peaks": int(len(pairs)),
                                "n_peaks_gt_3pct_best_anode": int(n_bad),
                                "best_anode": an_name,
                                "best_angle_mode": mode_name,
                                "best_d_unit": u_name,
                                "best_median_rel_error": sf._finite_round(med_err, 4),
                                "best_max_rel_error": sf._finite_round(max_err, 4),
                                "examples": [
                                    {
                                        "angle_deg": sf._finite_round(float(angs[i]), 3),
                                        "d_obs_A": sf._finite_round(float(d_obs[i]), 4),
                                        "d_pred_A": sf._finite_round(float(d_pred[i]), 4),
                                        "rel_error": sf._finite_round(float(rel_errs[i]), 4),
                                    }
                                    for i in range(len(pairs))
                                    if rel_errs[i] > 0.03
                                ][:5],
                            },
                        )
                    )

    # Extract parsed (h, k, l) rows for cubic scaling & systematic extinctions
    hkl_rows: list[tuple[int, tuple[int, int, int], float | None, str]] = []
    has_4index_hex = False
    for r_idx, r in enumerate(table.rows):
        hkl = None
        raw_hkl = ""
        if hkl_i is not None and hkl_i < len(r):
            raw_hkl = r[hkl_i]
            compact = re.sub(r"[\s()]+", "", raw_hkl).replace("−", "-")
            if re.fullmatch(r"(?:-?\d){4}", compact):
                has_4index_hex = True
            hkl = _parse_hkl(raw_hkl)
        elif h_i is not None and k_i is not None and l_i is not None and max(h_i, k_i, l_i) < len(r):
            hv, kv, lv = sf._safe_float(r[h_i]), sf._safe_float(r[k_i]), sf._safe_float(r[l_i])
            if hv is not None and kv is not None and lv is not None and hv.is_integer() and kv.is_integer() and lv.is_integer():
                hi, ki, li = int(hv), int(kv), int(lv)
                if not (hi == 0 and ki == 0 and li == 0):
                    hkl = (hi, ki, li)
                    raw_hkl = f"({hi} {ki} {li})"
        if hkl is None:
            continue
        ang = sf._safe_float(r[angle_i]) if (angle_i is not None and angle_i < len(r)) else None
        hkl_rows.append((r_idx, hkl, ang, raw_hkl))

    if has_4index_hex or not hkl_rows:
        return hits

    # ------------------------------------------------------------------
    # 2B-2: Wavelength-independent cubic sin^2(theta_i)/sin^2(theta_1) == N_i/N_1
    # ------------------------------------------------------------------
    cubic_peaks = [
        (hkl, ang, raw_hkl, hkl[0] ** 2 + hkl[1] ** 2 + hkl[2] ** 2)
        for _, hkl, ang, raw_hkl in hkl_rows
        if ang is not None and 2.0 <= ang <= 170.0
    ]
    if (
        len(cubic_peaks) >= 3
        and _XRD_CUBIC_EXPLICIT_RX.search(ctx)
        and not _XRD_NON_SINGLE_CUBIC_RX.search(ctx)
    ):
        # Sort by ascending angle so peak 1 is the lowest-angle reflection
        cubic_peaks.sort(key=lambda t: t[1])
        ns = np.asarray([p[3] for p in cubic_peaks], dtype=np.float64)
        angs = np.asarray([p[1] for p in cubic_peaks], dtype=np.float64)
        if len(set(ns.tolist())) >= 3:
            best_cubic = None
            for mode_name, div in (("2theta", 2.0), ("theta", 1.0)):
                thetas = np.radians(angs / div)
                if np.any(thetas >= math.pi / 2.0 - 1e-4):
                    continue
                s2 = np.sin(thetas) ** 2
                if s2[0] <= 1e-12:
                    continue
                ratio_obs = s2 / s2[0]
                ratio_exp = ns / ns[0]
                rel_errs = np.abs(ratio_obs - ratio_exp) / ratio_exp
                # Peak 0 has error 0 by definition; count i >= 1 with rel_err > 0.04
                n_bad = int(np.sum(rel_errs[1:] > 0.04))
                max_err = float(np.max(rel_errs[1:]))
                # Guard against a single peak-1 typo in >= 4 peak tables where peaks 2..n agree tightly
                k_vals = s2 / ns
                if len(k_vals) >= 4:
                    k_rest = k_vals[1:]
                    rest_med = float(np.median(k_rest))
                    rest_max_dev = float(np.max(np.abs(k_rest - rest_med) / max(1e-12, rest_med)))
                    if rest_max_dev <= 0.02:
                        n_bad = 0  # Only peak 1 is a single-cell typo, not >= 2 peaks!
                cand = (n_bad, max_err, mode_name, ratio_obs, ratio_exp, rel_errs)
                if best_cubic is None or (cand[0], cand[1]) < (best_cubic[0], best_cubic[1]):
                    best_cubic = cand

            if best_cubic is not None and best_cubic[0] >= 2:
                n_bad, max_err, mode_name, ratio_obs, ratio_exp, rel_errs = best_cubic
                hits.append(
                    _make_hit(
                        "xps_spin_orbit_splitting_and_xrd_bragg_physics",
                        table.file,
                        0.95 if max_err > 0.10 else 0.92,
                        {
                            "subtype": "xrd_cubic_sin2theta_ratio_violation",
                            "source_kind": table.source_kind,
                            "location": table.location,
                            "table_caption": table.caption[:180],
                            "angle_mode": mode_name,
                            "reference_peak": {
                                "hkl": cubic_peaks[0][3] and list(cubic_peaks[0][0]),
                                "angle_deg": sf._finite_round(float(angs[0]), 3),
                                "N": int(ns[0]),
                            },
                            "n_peaks": int(len(cubic_peaks)),
                            "n_violating_peaks_gt_4pct": int(n_bad),
                            "max_rel_error": sf._finite_round(max_err, 4),
                            "examples": [
                                {
                                    "hkl": list(cubic_peaks[i][0]),
                                    "angle_deg": sf._finite_round(float(angs[i]), 3),
                                    "observed_sin2_ratio": sf._finite_round(float(ratio_obs[i]), 4),
                                    "expected_N_ratio": sf._finite_round(float(ratio_exp[i]), 4),
                                    "rel_error": sf._finite_round(float(rel_errs[i]), 4),
                                }
                                for i in range(1, len(cubic_peaks))
                                if rel_errs[i] > 0.04
                            ][:5],
                        },
                    )
                )

    # ------------------------------------------------------------------
    # 2B-3: Systematic extinctions (F_hkl = 0) for FCC / BCC / Diamond
    # ------------------------------------------------------------------
    if not _XRD_EXTINCTION_EXCLUDE_RX.search(full_ctx):
        is_fcc = bool(_XRD_FCC_RX.search(ctx))
        is_bcc = bool(_XRD_BCC_RX.search(ctx))
        is_dia = bool(_XRD_DIAMOND_RX.search(ctx))
        # Require unambiguous single lattice claim (never both FCC and BCC in same table)
        if sum([is_fcc, is_bcc, is_dia]) == 1 and len(hkl_rows) >= 2:
            is_spinel = bool(_XRD_SPINEL_RX.search(full_ctx))
            lattice = "FCC (Fm-3m)" if is_fcc else ("BCC (Im-3m)" if is_bcc else ("Fd-3m (spinel)" if is_spinel else "Diamond (Fd-3m)"))
            forbidden: list[dict] = []
            for _, (h, k, l), ang, raw_hkl in hkl_rows:
                ah, ak, al = abs(h), abs(k), abs(l)
                parities = {ah % 2, ak % 2, al % 2}
                hkl_sum = ah + ak + al
                reason = None
                if is_fcc:
                    if len(parities) > 1:
                        reason = "mixed parity forbidden in FCC (Fm-3m)"
                elif is_bcc:
                    if hkl_sum % 2 != 0:
                        reason = "odd h+k+l forbidden in BCC (Im-3m)"
                elif is_dia:
                    if len(parities) > 1:
                        reason = "mixed parity forbidden in F-centered Fd-3m"
                    elif not is_spinel and parities == {0} and (hkl_sum % 4 != 0):
                        reason = "all-even with h+k+l != 4n forbidden in Diamond (Fd-3m)"
                    elif is_spinel:
                        # Strict Fd-3m d-glide extinctions even in spinel: h00 with h!=4n, hk0 with h+k!=4n
                        zeros = sum(1 for v in (ah, ak, al) if v == 0)
                        if zeros == 2 and hkl_sum % 4 != 0:
                            reason = "h00 with h != 4n forbidden by d-glide in Fd-3m"
                        elif zeros == 1 and hkl_sum % 4 != 0:
                            reason = "hk0 with h+k != 4n forbidden by d-glide in Fd-3m"
                if reason is not None:
                    forbidden.append(
                        {
                            "hkl": [h, k, l],
                            "raw": raw_hkl,
                            "angle_deg": sf._finite_round(ang, 3) if ang is not None else None,
                            "reason": reason,
                        }
                    )

            if forbidden:
                hits.append(
                    _make_hit(
                        "xps_spin_orbit_splitting_and_xrd_bragg_physics",
                        table.file,
                        0.95 if len(forbidden) >= 2 else 0.92,
                        {
                            "subtype": "xrd_systematic_extinction_violation",
                            "source_kind": table.source_kind,
                            "location": table.location,
                            "table_caption": table.caption[:180],
                            "stated_lattice": lattice,
                            "n_indexed_peaks": int(len(hkl_rows)),
                            "n_forbidden_peaks": int(len(forbidden)),
                            "forbidden_reflections": forbidden[:6],
                        },
                    )
                )

    return hits


# ===========================================================================
# RULE 3: electrochem_faradaic_thermodynamic_and_bet_physics
# ===========================================================================

# --- 3A: Electrocatalysis Charge Conservation ---

_ECAT_CONTEXT_RX = re.compile(
    r"(?:faradaic\s*eff(?:iciency|iciencies)?|faraday\s*eff(?:iciency)?|"
    r"(?<![a-z])(?:co2rr|corr|nrr|no3rr|her|oer|orr|fe\s*\(\s*%\s*\)|"
    r"fe[_\s-](?:h2|co|ch4|c2h4|c2h5oh|hcooh|hcoo|formate|ethanol|methanol|nh3|ammonia|h2o2|o2|c2\+|total))(?![a-z])|"
    r"vs\.?\s*rhe|applied\s*potential|cathode\s*potential|product\s*distribution)",
    re.IGNORECASE,
)
_PAIRED_ELECTROLYSIS_RX = re.compile(
    r"(?:paired\s*electrolys\w*|dual[- ]?electrode|both\s*anode\s*and\s*cathode|"
    r"anode\s*and\s*cathode|cathodic\s*and\s*anodic|200\s*%|paired\s*electrocataly\w*|"
    r"coupled\s*electrolys\w*|concurrent\s*anodic|bifunctional\s*paired)",
    re.IGNORECASE,
)
_FE_COL_RX = re.compile(
    r"(?:faradaic\s*eff(?:iciency)?|faraday\s*eff(?:iciency)?|"
    r"(?:^|[\s_\-(/])fe(?:[_\s\-/(]+(?:h2|co|ch4|c2h4|c2h5oh|hcooh|hcoo|formate|ethanol|methanol|"
    r"ch3oh|propanol|c3h7oh|acetate|ch3cooh|nh3|ammonia|n2h4|h2o2|o2|c2h6|c3h6|urea|oxalate|"
    r"ethylene|methane|total|sum|c1|c2|c2\+|liquid|gas|%)|\s*\(\s*%\s*\)|\s*%|$))",
    re.IGNORECASE,
)
_FE_EXCLUDE_COL_RX = re.compile(
    r"(?:(?<![a-z])(?:sd|std|sem|stdev|err(?:or)?|uncertainty|iron|fe\s*2p|fe\s*3d|fe\s*k|"
    r"fe2o3|fe3o4|fe-n-c|wt\s*%|at\s*%|loading|potential|voltage|current|density|ma\s*/?\s*cm|"
    r"overpotential|tafel|partial\s*current|j_?[a-z0-9]+|yield|rate|turnover|tof|retention|"
    r"coulombic|energy\s*eff|cumulative|stacked|free\s*energy|fermi|finite\s*element)(?![a-z])|"
    r"±|\+/-)",
    re.IGNORECASE,
)
_FE_AGGREGATE_RX = re.compile(
    r"(?:(?<![a-z])(?:total|sum|overall|all\s*products?|c1(?:\s*products?)?|c2\+?|c3\+?|c2\s*products?|"
    r"liquid(?:\s*products?)?|gas(?:eous)?(?:\s*products?)?|carbon(?:\s*products?)?|"
    r"hydrocarbon|oxygenate|alcohol|organic|multi[- ]?carbon)(?![a-z]))",
    re.IGNORECASE,
)
_POTENTIAL_COL_RX = re.compile(
    r"(?:potential|voltage|(?<![a-z])e\s*\(\s*v|vs\.?\s*(?:rhe|ag|sce|nhe|she)|applied\s*v|current\s*density|(?<![a-z])j\s*\(\s*ma)",
    re.IGNORECASE,
)

_ECAT_PRODUCT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("H2", re.compile(r"(?<![a-z0-9])(?:h2|h₂|hydrogen)(?![a-z0-9])", re.IGNORECASE)),
    ("CO", re.compile(r"(?<![a-z0-9])(?:co|carbon\s*monoxide)(?![a-z0-9])", re.IGNORECASE)),
    ("CH4", re.compile(r"(?<![a-z0-9])(?:ch4|ch₄|methane)(?![a-z0-9])", re.IGNORECASE)),
    ("C2H4", re.compile(r"(?<![a-z0-9])(?:c2h4|c₂h₄|ethylene|ethene)(?![a-z0-9])", re.IGNORECASE)),
    ("C2H5OH", re.compile(r"(?<![a-z0-9])(?:c2h5oh|c₂h₅oh|etoh|ethanol)(?![a-z0-9])", re.IGNORECASE)),
    ("HCOOH", re.compile(r"(?<![a-z0-9])(?:hcooh|hcoo-?|formate|formic\s*acid)(?![a-z0-9])", re.IGNORECASE)),
    ("CH3COOH", re.compile(r"(?<![a-z0-9])(?:ch3cooh|ch3coo-?|acetate|acetic\s*acid)(?![a-z0-9])", re.IGNORECASE)),
    ("C3H7OH", re.compile(r"(?<![a-z0-9])(?:c3h7oh|n-?propanol|propanol|pr?oh)(?![a-z0-9])", re.IGNORECASE)),
    ("CH3OH", re.compile(r"(?<![a-z0-9])(?:ch3oh|meoh|methanol)(?![a-z0-9])", re.IGNORECASE)),
    ("NH3", re.compile(r"(?<![a-z0-9])(?:nh3|nh₃|nh4\+?|ammonia)(?![a-z0-9])", re.IGNORECASE)),
    ("N2H4", re.compile(r"(?<![a-z0-9])(?:n2h4|hydrazine)(?![a-z0-9])", re.IGNORECASE)),
    ("H2O2", re.compile(r"(?<![a-z0-9])(?:h2o2|h₂o₂|peroxide)(?![a-z0-9])", re.IGNORECASE)),
    ("O2", re.compile(r"(?<![a-z0-9])(?:o2|o₂|oxygen)(?![a-z0-9])", re.IGNORECASE)),
    ("C2H6", re.compile(r"(?<![a-z0-9])(?:c2h6|ethane)(?![a-z0-9])", re.IGNORECASE)),
    ("C3H6", re.compile(r"(?<![a-z0-9])(?:c3h6|propylene|propene)(?![a-z0-9])", re.IGNORECASE)),
    ("urea", re.compile(r"(?<![a-z0-9])urea(?![a-z0-9])", re.IGNORECASE)),
]


def _extract_ecat_product(label: str) -> str | None:
    for pname, rx in _ECAT_PRODUCT_PATTERNS:
        if rx.search(label):
            return pname
    return None


def _normalize_ecat_catalyst_prefix(label: str) -> str:
    s = label.lower()
    s = re.sub(r"faradaic\s*eff(?:iciency)?|faraday\s*eff(?:iciency)?|\bfe\b|%", " ", s)
    for _, rx in _ECAT_PRODUCT_PATTERNS:
        s = rx.sub(" ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _check_electrocatalysis_fe_table(table: RowTable, paper_text: str = "") -> list[dict]:
    """Check electrocatalysis Faradaic Efficiency charge conservation on a table."""
    hits: list[dict] = []
    ctx = f"{table.caption} {' '.join(table.headers)}"
    if not _ECAT_CONTEXT_RX.search(ctx):
        return hits
    if _PAIRED_ELECTROLYSIS_RX.search(ctx) or _PAIRED_ELECTROLYSIS_RX.search(paper_text):
        return hits

    # Identify FE columns and optional potential column
    fe_cols: list[tuple[int, str, str | None, bool]] = []  # (idx, header, product, is_agg)
    pot_i = None
    for idx, h in enumerate(table.headers):
        if pot_i is None and _POTENTIAL_COL_RX.search(h) and not _FE_COL_RX.search(h):
            pot_i = idx
            continue
        if _FE_EXCLUDE_COL_RX.search(h):
            continue
        prod = _extract_ecat_product(h)
        is_fe = bool(_FE_COL_RX.search(h)) or (
            prod is not None and bool(re.search(r"faradaic\s*eff|fe\s*\(\s*%\s*\)", ctx, re.IGNORECASE))
            and not re.search(r"ma|cm-?2|mmol|umol|µmol|ppm|voltage|potential|rate|yield", h, re.IGNORECASE)
        )
        if is_fe:
            is_agg = bool(_FE_AGGREGATE_RX.search(h))
            fe_cols.append((idx, h, prod, is_agg))

    if not fe_cols:
        return hits

    # Parse numeric values for each FE column; determine % vs fractional scale at the TABLE level
    # so minor product columns (e.g. CH4 = 0.33%..1.15%) are NEVER falsely scaled by 100x!
    raw_col_vals: dict[int, list[float | None]] = {}
    any_pct_header = ("%" in ctx) or any("%" in h for _, h, _, _ in fe_cols)
    global_vmax = 0.0
    for idx, h, _, _ in fe_cols:
        vals = [sf._safe_float(r[idx]) if idx < len(r) else None for r in table.rows]
        nums = [v for v in vals if v is not None]
        if len(nums) < 2:
            continue
        vmax = max(nums)
        vmin = min(nums)
        if vmin < -2.0 or vmax > 220.0:
            continue
        raw_col_vals[idx] = vals
        if vmax > global_vmax:
            global_vmax = vmax

    # Only treat table as fractional [0, 1] if NO % symbol appears and ALL FE columns stay <= 1.25
    table_scale = 100.0 if (not any_pct_header and 0.0 < global_vmax <= 1.25) else 1.0
    col_vals: dict[int, list[float | None]] = {
        idx: [v * table_scale if v is not None else None for v in vals]
        for idx, vals in raw_col_vals.items()
    }

    active_fe = [(idx, h, prod, is_agg) for idx, h, prod, is_agg in fe_cols if idx in col_vals]
    if not active_fe:
        return hits

    # 1) Single-product > 103% check (strictly requiring explicit FE/Faradaic % context)
    single_flagged: set[int] = set()
    for idx, h, prod, is_agg in active_fe:
        if is_agg:
            continue
        vals = col_vals[idx]
        bad_rows = [
            (r_i, v, table.rows[r_i][pot_i] if (pot_i is not None and pot_i < len(table.rows[r_i])) else f"row {r_i + 1}")
            for r_i, v in enumerate(vals)
            if v is not None and 103.0 < v <= 200.0
        ]
        # Require explicit % sign or Faradaic Efficiency label on the column itself (or table)
        if bad_rows and (
            "%" in h
            or re.search(r"faradaic|faraday|\bfe\b", h, re.IGNORECASE)
            or re.search(r"faradaic\s*eff\w*\s*\(\s*%\s*\)", ctx, re.IGNORECASE)
        ):
            # Guard: skip if column is clearly not a single FE% (e.g. >103 at only 1 row due to 103.1 rounding noise? No, spec explicitly says single product > 103%!)
            single_flagged.add(idx)
            hits.append(
                _make_hit(
                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                    table.file,
                    0.94 if max(b[1] for b in bad_rows) > 106.0 else 0.91,
                    {
                        "subtype": "electrocatalysis_single_product_fe_gt_103",
                        "source_kind": table.source_kind,
                        "location": table.location,
                        "table_caption": table.caption[:180],
                        "column": h,
                        "product": prod,
                        "n_violating_potentials": len(bad_rows),
                        "max_fe_pct": sf._finite_round(max(b[1] for b in bad_rows), 3),
                        "examples": [
                            {"potential_or_row": str(b[2])[:30], "fe_pct": sf._finite_round(b[1], 3)}
                            for b in bad_rows[:5]
                        ],
                    },
                )
            )

    # 2) Multi-product sum > 108% across >= 2 potentials
    # Group non-aggregate columns by catalyst prefix and require DISTINCT products within a group!
    groups: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for idx, h, prod, is_agg in active_fe:
        if is_agg or prod is None:
            continue
        pref = _normalize_ecat_catalyst_prefix(h)
        groups[pref].append((idx, h, prod))

    for pref, gcols in groups.items():
        if len(gcols) < 2:
            continue
        # Ensure all products in this group are distinct (no multi-catalyst mixing!)
        prods = [p for _, _, p in gcols]
        if len(set(prods)) != len(prods):
            continue

        n_rows_t = len(table.rows)
        # Guard against stacked/cumulative bar export where columns monotonically increase to ~100%
        is_cumulative_export = True
        cum_checked = 0
        for r_i in range(n_rows_t):
            row_vs = [col_vals[idx][r_i] for idx, _, _ in gcols]
            if any(v is None for v in row_vs):
                continue
            cum_checked += 1
            if not (all(row_vs[k] <= row_vs[k + 1] for k in range(len(row_vs) - 1)) and 96.0 <= row_vs[-1] <= 102.0):
                is_cumulative_export = False
                break
        if cum_checked >= 2 and is_cumulative_export:
            continue

        viol_rows: list[tuple[int, float, str, dict[str, float]]] = []
        distinct_viol_pots: set[str] = set()
        for r_i in range(n_rows_t):
            row_map = {}
            total = 0.0
            n_present = 0
            for idx, _, prod in gcols:
                v = col_vals[idx][r_i]
                if v is not None and v >= 0.0:
                    row_map[prod] = sf._finite_round(v, 2)
                    total += v
                    n_present += 1
            if n_present >= 2 and 108.0 < total <= 350.0:
                pot_lbl = table.rows[r_i][pot_i] if (pot_i is not None and pot_i < len(table.rows[r_i])) else f"row {r_i + 1}"
                pot_key = str(pot_lbl).strip() or f"row {r_i + 1}"
                distinct_viol_pots.add(pot_key)
                viol_rows.append((r_i, total, pot_key[:30], row_map))

        if len(distinct_viol_pots) >= 2:
            hits.append(
                _make_hit(
                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                    table.file,
                    0.95 if max(v[1] for v in viol_rows) > 115.0 else 0.92,
                    {
                        "subtype": "electrocatalysis_fe_sum_gt_108",
                        "source_kind": table.source_kind,
                        "location": table.location,
                        "table_caption": table.caption[:180],
                        "catalyst_group": pref or "default",
                        "products_summed": prods,
                        "n_violating_potentials": len(distinct_viol_pots),
                        "n_violating_rows": len(viol_rows),
                        "max_fe_sum_pct": sf._finite_round(max(v[1] for v in viol_rows), 3),
                        "examples": [
                            {"potential_or_row": v[2], "fe_sum_pct": sf._finite_round(v[1], 3), "breakdown": v[3]}
                            for v in viol_rows[:5]
                        ],
                    },
                )
            )
    return hits


# --- 3B: Battery Second-Law (Energy Efficiency vs CE) & Faraday Capacity Ceiling ---

_EE_COL_RX = re.compile(
    r"(?:energy\s*eff(?:iciency)?|round[- ]?trip\s*(?:energy\s*)?eff(?:iciency)?|"
    r"(?:^|[\s_\-(/])(?:ee|rte)(?:\s*\(\s*%\s*\)|\s*%|\s*/\s*%|$|[\s_\-)]))",
    re.IGNORECASE,
)
_EE_EXCLUDE_RX = re.compile(
    r"(?:coulombic|voltage\s*eff|faradaic|pce|power\s*conversion|eqe|iqe|quantum|capacity|"
    r"retention|mah|wh|voltage|potential|current|resistance|impedance|cycle\s*(?:num|no|#)|"
    r"enantiomeric\s*excess|optical|thermal|catalytic)",
    re.IGNORECASE,
)
_PHOTO_OR_PRELITH_RX = re.compile(
    r"(?:photo[- ]?(?:charg|assist|recharge|battery)|solar[- ]?(?:charg|battery)|light[- ]?assist|"
    r"thermo[- ]?charg|pre[- ]?lithiat|pre[- ]?sodiat|pre[- ]?potassiat|polysulfide\s*shuttle)",
    re.IGNORECASE,
)

# Pure single-phase Faraday theoretical specific capacity (mAh/g)
_FARADAY_PURE_MATERIALS: list[tuple[str, float, re.Pattern]] = [
    ("LiFePO4", 170.0, re.compile(r"(?<![a-z0-9])(?:lifepo\s*4|li\s*fe\s*po\s*4|lfp)(?![a-z0-9])", re.IGNORECASE)),
    ("LiCoO2", 274.0, re.compile(r"(?<![a-z0-9])(?:licoo\s*2|li\s*co\s*o\s*2|lco)(?![a-z0-9])", re.IGNORECASE)),
    ("LiMn2O4", 148.0, re.compile(r"(?<![a-z0-9])(?:limn\s*2\s*o\s*4|li\s*mn\s*2\s*o\s*4|spinel\s+lmo)(?![a-z0-9])", re.IGNORECASE)),
    ("Li4Ti5O12", 175.0, re.compile(r"(?<![a-z0-9])(?:li\s*4\s*ti\s*5\s*o\s*12|lto)(?![a-z0-9])", re.IGNORECASE)),
    (
        "S8/Li-S",
        1675.0,
        re.compile(
            r"(?<![a-z0-9])(?:li\s*[-–]\s*s(?:\s*(?:batter\w*|cell|cathode))?|lithium\s*[-–]\s*sulfur|"
            r"s\s*8\s*(?:cathode|electrode|positive))(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
]

_FARADAY_COMPOSITE_EXCLUDE_RX = re.compile(
    r"(?:composite|hybrid|blend|mixture|core[- ]?shell|alloy|conversion|capacit(?:ive|or)|"
    r"supercapacit|pseudocapacit|silicon|(?<![a-z])si(?:o[x2]?)?(?![a-z])|(?<![a-z])sn(?:o2?)?(?![a-z])|"
    r"li[- ]?rich|over[- ]?lithiat|anionic\s*redox|oxygen\s*redox|pre[- ]?lithiat|pre[- ]?sodiat|"
    r"graphene|cnt|carbon\s*nanotube|mxene|fe2o3|fe3o4|co3o4|mno2|v2o5|ncm|nmc|nca|lmfp|limnfepo4|"
    r"lacoo3|lamno3|li2mno3|graphite|hard\s*carbon|li\s*metal\s*anode|1st[- ]?cycle|first[- ]?cycle|"
    r"initial\s*(?:dis)?charge|formation\s*cycle|sei\s*formation|doped|substituted|0\.0[1-5]\s*v|"
    r"(?:lifepo\s*4|lfp|licoo\s*2|lco|limn\s*2\s*o\s*4|lmo|li\s*4\s*ti\s*5\s*o\s*12|lto|s\s*8)\s*[@/+]\s*[a-z0-9]|"
    r"[a-z0-9]\s*[@+]\s*(?:lifepo\s*4|lfp|licoo\s*2|lco|limn\s*2\s*o\s*4|lmo|li\s*4\s*ti\s*5\s*o\s*12|lto))",
    re.IGNORECASE,
)

_GRAV_CAP_UNIT_RX = re.compile(
    r"(?:mah\s*[/·]\s*g|mah\s*g\s*[-−^]\s*1|mah\s*g⁻¹|ma\s*h\s*g\s*[-−^]\s*1|ma\s*h\s*/\s*g)",
    re.IGNORECASE,
)
_NON_GRAV_UNIT_RX = re.compile(
    r"(?:mah\s*[/·]?\s*cm|mah\s*[/·]?\s*ml|mah\s*[/·]?\s*l\b|wh\s*[/·]?\s*kg|wh\s*kg|"
    r"wh\s*[/·]?\s*l\b|energy\s*density|power\s*density|specific\s*energy|areal|volumetric)",
    re.IGNORECASE,
)


def _norm_battery_prefix(label: str) -> str:
    s = label.lower()
    s = re.sub(
        r"(?:energy\s*eff(?:iciency)?|round[- ]?trip\s*(?:energy\s*)?eff(?:iciency)?|"
        r"coulombic\s*eff(?:iciency)?|coulomb\s*eff(?:iciency)?|\bee\b|\brte\b|\bce\b|%|cycle(?:s|\s*no\.?)?)",
        " ",
        s,
    )
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _check_battery_ee_and_faraday_block(
    cols: list[sf.TabularColumn], sheet_name: str, file_name: str, paper_text: str = ""
) -> list[dict]:
    """Check battery Second-Law Energy Efficiency & Faraday Q_th ceiling on tabular blocks."""
    hits: list[dict] = []
    block_text = " ".join([sheet_name] + [c.full_label for c in cols])
    if not sf._BATTERY_CONTEXT_RX.search(block_text):
        return hits
    full_ctx = f"{block_text} {paper_text[:15000]}"

    cycle_cols: list[sf.TabularColumn] = []
    ce_cols: list[sf.TabularColumn] = []
    ee_cols: list[sf.TabularColumn] = []
    cap_cols: list[sf.TabularColumn] = []

    for c in cols:
        lbl = c.full_label
        if sf._CYCLE_COL_RX.search(lbl):
            cycle_cols.append(c)
        elif _EE_COL_RX.search(lbl) and not _EE_EXCLUDE_RX.search(lbl):
            ee_cols.append(c)
        elif sf._CE_COL_RX.search(lbl) and not sf._CE_EXCLUDE_RX.search(lbl):
            ce_cols.append(c)
        elif (
            (sf._DIS_CAP_RX.search(lbl) or sf._CHG_CAP_RX.search(lbl) or re.search(r"specific\s*cap|cap(?:acity)?", lbl, re.IGNORECASE))
            and not re.search(r"retention|efficiency|voltage|potential|energy|power|rate", lbl, re.IGNORECASE)
        ):
            cap_cols.append(c)

    def get_cycles(col: sf.TabularColumn) -> np.ndarray | None:
        if not cycle_cols:
            return None
        best_c = None
        for cc in cycle_cols:
            if cc.col_idx < col.col_idx:
                best_c = cc
        if best_c is None:
            best_c = cycle_cols[0]
        if len(best_c.rows) == len(col.rows) and np.array_equal(best_c.rows, col.rows):
            return best_c.values
        common, ic, iy = np.intersect1d(best_c.rows, col.rows, return_indices=True)
        if len(common) >= 5:
            out = np.full(len(col.rows), np.nan, dtype=np.float64)
            out[iy] = best_c.values[ic]
            return out
        return None

    # ------------------------------------------------------------------
    # 3B-1: Second-Law Energy Efficiency (eta_E > CE + 2.5 pp or sustained > 101.5%)
    # ------------------------------------------------------------------
    if ee_cols and not _PHOTO_OR_PRELITH_RX.search(full_ctx):
        for ee_col in ee_cols:
            ev = ee_col.values
            if len(ev) < 5:
                continue
            med_ee = float(np.median(ev))
            if 10.0 <= med_ee <= 150.0 and float(np.percentile(ev, 95)) <= 180.0:
                ee_scale = 100.0
            elif 0.10 <= med_ee <= 1.50 and float(np.percentile(ev, 95)) <= 1.80:
                ee_scale = 1.0
            else:
                continue
            ee_pct = ev * (100.0 / ee_scale)

            # Match to sibling CE column for the SAME cell
            ee_pref = _norm_battery_prefix(ee_col.full_label)
            matched_ce = None
            if ce_cols:
                exact = [c for c in ce_cols if _norm_battery_prefix(c.full_label) == ee_pref and ee_pref]
                if len(exact) == 1:
                    matched_ce = exact[0]
                elif len(exact) > 1:
                    matched_ce = min(exact, key=lambda c: abs(c.col_idx - ee_col.col_idx))
                elif len(ee_cols) == 1 and len(ce_cols) == 1:
                    matched_ce = ce_cols[0]
                else:
                    near = [c for c in ce_cols if abs(c.col_idx - ee_col.col_idx) <= 2]
                    if len(near) == 1:
                        matched_ce = near[0]

            flagged_vs_ce = False
            if matched_ce is not None:
                cv = matched_ce.values
                med_ce = float(np.median(cv))
                ce_scale = 100.0 if (10.0 <= med_ce <= 150.0) else (1.0 if 0.10 <= med_ce <= 1.50 else None)
                if ce_scale is not None:
                    common, ie, ic = np.intersect1d(ee_col.rows, matched_ce.rows, return_indices=True)
                    if len(common) >= 5:
                        ee_a = ee_pct[ie]
                        ce_a = cv[ic] * (100.0 / ce_scale)
                        diff = ee_a - ce_a
                        valid = (ee_a > 5.0) & (ee_a <= 180.0) & (ce_a > 5.0) & (ce_a <= 150.0)
                        bad = valid & (diff > 2.5)
                        n_bad = int(np.sum(bad))
                        if n_bad >= 3:
                            flagged_vs_ce = True
                            hits.append(
                                _make_hit(
                                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                                    file_name,
                                    0.96 if float(np.max(diff[bad])) > 5.0 else 0.93,
                                    {
                                        "subtype": "battery_ee_exceeds_ce_second_law",
                                        "sheet": sheet_name,
                                        "ee_col": f"{ee_col.col_letter} ({ee_col.full_label})",
                                        "ce_col": f"{matched_ce.col_letter} ({matched_ce.full_label})",
                                        "n_cycles_checked": int(np.sum(valid)),
                                        "n_cycles_ee_gt_ce_plus_2_5pp": n_bad,
                                        "max_ee_minus_ce_pp": sf._finite_round(float(np.max(diff[bad])), 3),
                                        "mean_ee_pct": sf._finite_round(float(np.mean(ee_a[valid])), 3),
                                        "mean_ce_pct": sf._finite_round(float(np.mean(ce_a[valid])), 3),
                                    },
                                )
                            )

            if not flagged_vs_ce:
                # Sustained eta_E > 101.5% across >= 3 post-formation cycles
                cyc = get_cycles(ee_col)
                if cyc is not None and np.any(np.isfinite(cyc)):
                    post_ee = ee_pct[np.isfinite(cyc) & (cyc >= 3.0)]
                else:
                    post_ee = ee_pct[2:] if len(ee_pct) >= 6 else ee_pct
                n_gt = int(np.sum((post_ee > 101.5) & (post_ee <= 180.0)))
                if len(post_ee) >= 4 and n_gt >= 3:
                    hits.append(
                        _make_hit(
                            "electrochem_faradaic_thermodynamic_and_bet_physics",
                            file_name,
                            0.95 if float(np.max(post_ee)) > 104.0 else 0.92,
                            {
                                "subtype": "battery_sustained_ee_gt_101_5",
                                "sheet": sheet_name,
                                "ee_col": f"{ee_col.col_letter} ({ee_col.full_label})",
                                "n_post_formation_cycles": int(len(post_ee)),
                                "n_cycles_gt_101_5": n_gt,
                                "max_ee_pct": sf._finite_round(float(np.max(post_ee)), 3),
                                "median_ee_pct": sf._finite_round(float(np.median(post_ee)), 3),
                            },
                        )
                    )

    # ------------------------------------------------------------------
    # 3B-2: Pure single-phase Faraday capacity ceiling (> 1.15 * Q_th)
    # ------------------------------------------------------------------
    if cap_cols and not _PHOTO_OR_PRELITH_RX.search(full_ctx):
        for cap_col in cap_cols:
            lbl = cap_col.full_label
            col_and_sheet = f"{sheet_name} {lbl}"
            # Must explicitly have gravimetric mAh/g unit and NOT areal/volumetric/Wh/kg
            if _NON_GRAV_UNIT_RX.search(col_and_sheet):
                continue
            if not (_GRAV_CAP_UNIT_RX.search(lbl) or _GRAV_CAP_UNIT_RX.search(block_text)):
                continue
            # Strictly exclude composites / Si / alloy / conversion / capacitive / 1st-cycle SEI
            if _FARADAY_COMPOSITE_EXCLUDE_RX.search(lbl) or _FARADAY_COMPOSITE_EXCLUDE_RX.search(sheet_name):
                continue

            # Identify material from column label first; fallback to sheet/block only if single-material
            matched_mat = None
            col_matches = [(name, qth) for name, qth, rx in _FARADAY_PURE_MATERIALS if rx.search(lbl)]
            if len(col_matches) == 1:
                matched_mat = col_matches[0]
            elif not col_matches and not _FARADAY_COMPOSITE_EXCLUDE_RX.search(block_text):
                blk_matches = [(name, qth) for name, qth, rx in _FARADAY_PURE_MATERIALS if rx.search(block_text)]
                if len(blk_matches) == 1:
                    matched_mat = blk_matches[0]
            if matched_mat is None:
                continue

            mat_name, q_th = matched_mat
            # Check paper-level composite mention if material only came from sheet/block
            if len(col_matches) == 0 and _FARADAY_COMPOSITE_EXCLUDE_RX.search(paper_text[:8000]):
                continue

            cyc = get_cycles(cap_col)
            vals = cap_col.values
            if cyc is not None and np.any(np.isfinite(cyc)):
                post_mask = np.isfinite(cyc) & (cyc >= 3.0)
                post_vals = vals[post_mask]
            else:
                if len(vals) < 6:
                    continue
                post_vals = vals[3:]
            if len(post_vals) < 3:
                continue

            ceiling = 1.15 * q_th
            # Upper sanity cap (< 4 * Q_th) avoids mistaking mAh total cell capacity or Wh/kg
            exceed = post_vals[(post_vals > ceiling) & (post_vals < 4.0 * q_th)]
            if len(exceed) >= 3:
                hits.append(
                    _make_hit(
                        "electrochem_faradaic_thermodynamic_and_bet_physics",
                        file_name,
                        0.94 if float(np.median(exceed)) > 1.25 * q_th else 0.91,
                        {
                            "subtype": "battery_faraday_capacity_ceiling_violation",
                            "sheet": sheet_name,
                            "material": mat_name,
                            "q_theoretical_mah_g": q_th,
                            "ceiling_1_15x_mah_g": sf._finite_round(ceiling, 2),
                            "capacity_col": f"{cap_col.col_letter} ({lbl})",
                            "n_post_formation_cycles": int(len(post_vals)),
                            "n_cycles_exceeding_ceiling": int(len(exceed)),
                            "max_post_formation_mah_g": sf._finite_round(float(np.max(exceed)), 2),
                            "median_post_formation_mah_g": sf._finite_round(float(np.median(post_vals)), 2),
                        },
                    )
                )

    return hits


def _check_battery_summary_table(table: RowTable, paper_text: str = "") -> list[dict]:
    """Check battery Second-Law EE vs CE & Faraday capacity ceiling on JATS/summary tables."""
    hits: list[dict] = []
    ctx = f"{table.caption} {' '.join(table.headers)}"
    if not sf._BATTERY_CONTEXT_RX.search(ctx):
        return hits
    full_ctx = f"{ctx} {paper_text[:15000]}"
    if _PHOTO_OR_PRELITH_RX.search(full_ctx):
        return hits

    ee_i = ce_i = cap_i = None
    for idx, h in enumerate(table.headers):
        if ee_i is None and _EE_COL_RX.search(h) and not _EE_EXCLUDE_RX.search(h):
            ee_i = idx
        elif ce_i is None and sf._CE_COL_RX.search(h) and not sf._CE_EXCLUDE_RX.search(h):
            ce_i = idx
        elif (
            cap_i is None
            and (sf._DIS_CAP_RX.search(h) or re.search(r"specific\s*cap|reversible\s*cap|cap(?:acity)?", h, re.IGNORECASE))
            and _GRAV_CAP_UNIT_RX.search(h)
            and not _NON_GRAV_UNIT_RX.search(h)
            and not re.search(r"initial|first|1st|formation|theoretical|retention|efficiency", h, re.IGNORECASE)
        ):
            cap_i = idx

    # EE > CE + 2.5 pp across >= 3 rows or EE > 101.5% across >= 3 rows
    if ee_i is not None:
        ee_bad_ce = []
        ee_bad_abs = []
        for r_idx, r in enumerate(table.rows):
            if ee_i >= len(r):
                continue
            ev = sf._safe_float(r[ee_i])
            if ev is None:
                continue
            if 0.10 <= ev <= 1.50 and "%" not in table.headers[ee_i]:
                ev *= 100.0
            if not (5.0 <= ev <= 180.0):
                continue
            if ev > 101.5:
                ee_bad_abs.append((r[0][:30], ev))
            if ce_i is not None and ce_i < len(r):
                cv = sf._safe_float(r[ce_i])
                if cv is not None:
                    if 0.10 <= cv <= 1.50 and "%" not in table.headers[ce_i]:
                        cv *= 100.0
                    if 5.0 <= cv <= 150.0 and ev > cv + 2.5:
                        ee_bad_ce.append((r[0][:30], ev, cv, ev - cv))
        if len(ee_bad_ce) >= 3:
            hits.append(
                _make_hit(
                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                    table.file,
                    0.94,
                    {
                        "subtype": "battery_table_ee_exceeds_ce_second_law",
                        "source_kind": table.source_kind,
                        "location": table.location,
                        "table_caption": table.caption[:180],
                        "n_violating_rows": len(ee_bad_ce),
                        "examples": [
                            {"row": b[0], "ee_pct": sf._finite_round(b[1], 2), "ce_pct": sf._finite_round(b[2], 2)}
                            for b in ee_bad_ce[:5]
                        ],
                    },
                )
            )
        elif len(ee_bad_abs) >= 3:
            hits.append(
                _make_hit(
                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                    table.file,
                    0.93,
                    {
                        "subtype": "battery_table_sustained_ee_gt_101_5",
                        "source_kind": table.source_kind,
                        "location": table.location,
                        "table_caption": table.caption[:180],
                        "n_violating_rows": len(ee_bad_abs),
                        "examples": [{"row": b[0], "ee_pct": sf._finite_round(b[1], 2)} for b in ee_bad_abs[:5]],
                    },
                )
            )

    # Faraday capacity ceiling on summary table rows
    if cap_i is not None and not _NON_GRAV_UNIT_RX.search(table.headers[cap_i]):
        for r_idx, r in enumerate(table.rows):
            if cap_i >= len(r):
                continue
            q_val = sf._safe_float(r[cap_i])
            if q_val is None or q_val <= 0:
                continue
            row_txt = " ".join(r[:cap_i])
            if _FARADAY_COMPOSITE_EXCLUDE_RX.search(row_txt):
                continue
            if re.search(r"initial|first|1st|formation|theoretical", row_txt, re.IGNORECASE):
                continue
            matches = [(name, qth) for name, qth, rx in _FARADAY_PURE_MATERIALS if rx.search(row_txt)]
            if len(matches) != 1:
                continue
            mat_name, q_th = matches[0]
            ceiling = 1.15 * q_th
            if ceiling < q_val < 4.0 * q_th:
                hits.append(
                    _make_hit(
                        "electrochem_faradaic_thermodynamic_and_bet_physics",
                        table.file,
                        0.92,
                        {
                            "subtype": "battery_table_faraday_capacity_ceiling_violation",
                            "source_kind": table.source_kind,
                            "location": table.location,
                            "table_caption": table.caption[:180],
                            "row": row_txt[:60],
                            "material": mat_name,
                            "q_theoretical_mah_g": q_th,
                            "ceiling_1_15x_mah_g": sf._finite_round(ceiling, 2),
                            "reported_capacity_mah_g": sf._finite_round(q_val, 2),
                        },
                    )
                )
    return hits


# --- 3C: BET / N2 Physisorption Thermodynamics & Porosity Conservation ---

_BET_CONTEXT_RX = re.compile(
    r"(?:(?<![a-z])(?:bet|physisorption|isotherm|pore\s*(?:volume|size|diameter|width|distribution)|"
    r"surface\s*area|s_?bet|v_?total|v_?micro|s_?micro|micropore|mesopore)(?![a-z])|"
    r"p\s*/\s*p\s*[0o₀]|relative\s*pressure|quantity\s*adsorbed|volume\s*adsorbed)",
    re.IGNORECASE,
)
_BET_SWELLING_EXCLUDE_RX = re.compile(
    r"(?:swell\w*|flexible\s*mof|breathing\s*mof|gate[- ]?open\w*|framework\s*flexib\w*|"
    r"structural\s*flexib\w*|chemisorption|chemically\s*adsorb|soft\s*porous|non[- ]?rigid|"
    r"low[- ]?pressure\s*hysteresis|water\s*(?:vapor|adsorption|sorption|isotherm)|"
    r"h2o\s*(?:adsorption|sorption|isotherm)|co2\s*(?:adsorption|sorption|isotherm)|"
    r"ch4\s*(?:adsorption|sorption|isotherm)|h2\s*(?:adsorption|sorption|isotherm)|"
    r"vapor\s*sorption|organic\s*vapor)",
    re.IGNORECASE,
)
_PP0_COL_RX = re.compile(r"(?:p\s*/\s*p\s*[0o₀]|relative\s*pressure)", re.IGNORECASE)
_ADS_BRANCH_RX = re.compile(r"(?:adsorp|ads\b|uptake)", re.IGNORECASE)
_DES_BRANCH_RX = re.compile(r"(?:desorp|des\b)", re.IGNORECASE)
_BET_VOL_UNIT_MMOL_RX = re.compile(r"mmol\s*[/·]?\s*g", re.IGNORECASE)

# Porosity summary table header regexes
_SBET_HDR_RX = re.compile(
    r"(?:(?<![a-z])s[_\s-]*bet(?![a-z])|bet\s*(?:specific\s*)?surface\s*area|specific\s*surface\s*area|surface\s*area)",
    re.IGNORECASE,
)
_SMICRO_HDR_RX = re.compile(
    r"(?:(?<![a-z])s[_\s-]*micro(?![a-z])|micropor(?:e|ous)\s*(?:surface\s*)?area|t[- ]?plot\s*micropore\s*area)",
    re.IGNORECASE,
)
_VTOT_HDR_RX = re.compile(
    r"(?:(?<![a-z])v[_\s-]*(?:total|tot|t)(?![a-z])|total\s*pore\s*volume|pore\s*volume)",
    re.IGNORECASE,
)
_VMICRO_HDR_RX = re.compile(
    r"(?:(?<![a-z])v[_\s-]*micro(?![a-z])|micropor(?:e|ous)\s*(?:pore\s*)?volume|t[- ]?plot\s*micropore\s*volume)",
    re.IGNORECASE,
)
_DAVG_HDR_RX = re.compile(
    r"(?:(?:average|mean)\s*pore\s*(?:diameter|size|width)|(?<![a-z])d[_\s-]*(?:avg|ave|mean)(?![a-z])|4\s*v\s*/\s*[sa])",
    re.IGNORECASE,
)
_DAVG_EXCLUDE_RX = re.compile(
    r"(?:bjh|nldft|qsdft|\bdft\b|\bhk\b|horvath|mode|modal|peak|median|dominant|main|max|radius|"
    r"mesopore\s*diam|micropore\s*diam|macropore)",
    re.IGNORECASE,
)


def _eval_kelvin_inversion(
    p_ads: np.ndarray,
    v_ads: np.ndarray,
    p_des: np.ndarray,
    v_des: np.ndarray,
    *,
    is_mmol: bool,
    file_name: str,
    location: str,
    label: str,
) -> list[dict]:
    """Check Kelvin hysteresis inversion V_des < V_ads - max(3*sigma, 0.05*V_max) on P/P0 in [0.42, 0.95]."""
    # Filter finite points in physical P/P0 range [0, 1.05]
    ma = np.isfinite(p_ads) & np.isfinite(v_ads) & (p_ads >= 0.0) & (p_ads <= 1.05) & (v_ads >= -5.0)
    md = np.isfinite(p_des) & np.isfinite(v_des) & (p_des >= 0.0) & (p_des <= 1.05) & (v_des >= -5.0)
    p_ads, v_ads = p_ads[ma], v_ads[ma]
    p_des, v_des = p_des[md], v_des[md]
    if len(p_ads) < 8 or len(p_des) < 8:
        return []

    v_max = float(max(np.max(v_ads), np.max(v_des)))
    v_min_guard = 0.67 if is_mmol else 15.0  # 15 cm^3/g STP == 0.67 mmol/g
    if v_max < v_min_guard:
        return []

    # Sort ascending by P/P0 and verify both branches are physical isotherms (increasing V with P/P0)
    oa = np.argsort(p_ads)
    od = np.argsort(p_des)
    p_ads, v_ads = p_ads[oa], v_ads[oa]
    p_des, v_des = p_des[od], v_des[od]

    # Deduplicate identical P/P0 values by averaging
    def dedup(ps: np.ndarray, vs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        up, inv = np.unique(np.round(ps, 6), return_inverse=True)
        if len(up) == len(ps):
            return ps, vs
        sums = np.bincount(inv, weights=vs)
        cnts = np.bincount(inv)
        return up, sums / cnts

    p_ads, v_ads = dedup(p_ads, v_ads)
    p_des, v_des = dedup(p_des, v_des)
    if len(p_ads) < 8 or len(p_des) < 8:
        return []

    ra, _ = spearmanr(p_ads, v_ads)
    rd, _ = spearmanr(p_des, v_des)
    if not (math.isfinite(ra) and math.isfinite(rd) and ra >= 0.85 and rd >= 0.85):
        return []

    # Noise estimate sigma from second differences of both branches
    sig_a = _compute_hf_noise(v_ads)
    sig_d = _compute_hf_noise(v_des)
    sigma = max(sig_a, sig_d)
    margin = max(3.0 * sigma, 0.05 * v_max)

    # Restrict to P/P0 in [0.42, 0.95] strictly bracketed by adsorption points (no extrapolation)
    lo_p = max(0.42, float(p_ads[0]))
    hi_p = min(0.95, float(p_ads[-1]))
    if hi_p - lo_p < 0.15:
        return []

    win_mask = (p_des >= lo_p) & (p_des <= hi_p)
    p_w = p_des[win_mask]
    v_des_w = v_des[win_mask]
    if len(p_w) < 8:
        return []

    v_ads_interp = np.interp(p_w, p_ads, v_ads)
    deficit = v_ads_interp - v_des_w  # Positive means V_des < V_ads (unphysical inversion!)
    inv_mask = deficit > margin
    n_inv = int(np.sum(inv_mask))
    if n_inv < 8:
        return []

    p_inv = p_w[inv_mask]
    span = float(p_inv.max() - p_inv.min())
    if span < 0.15:
        return []

    max_def = float(np.max(deficit[inv_mask]))
    med_def = float(np.median(deficit[inv_mask]))
    return [
        _make_hit(
            "electrochem_faradaic_thermodynamic_and_bet_physics",
            file_name,
            0.96 if max_def > 0.12 * v_max else 0.92,
            {
                "subtype": "bet_kelvin_hysteresis_inversion",
                "location": location,
                "label": label[:120],
                "v_max": sf._finite_round(v_max, 3),
                "unit_is_mmol_g": is_mmol,
                "sigma_noise": sf._finite_round(sigma, 4),
                "threshold_margin": sf._finite_round(margin, 4),
                "n_inverted_points": n_inv,
                "inverted_pp0_range": [sf._finite_round(float(p_inv.min()), 4), sf._finite_round(float(p_inv.max()), 4)],
                "inverted_pp0_span": sf._finite_round(span, 4),
                "max_deficit_v_ads_minus_v_des": sf._finite_round(max_def, 3),
                "median_deficit_v_ads_minus_v_des": sf._finite_round(med_def, 3),
                "max_deficit_frac_vmax": sf._finite_round(max_def / v_max, 4),
            },
        )
    ]


def _norm_bet_sample_prefix(label: str) -> str:
    s = label.lower()
    s = re.sub(
        r"(?:adsorption|desorption|\bads\b|\bdes\b|p\s*/\s*p\s*[0o₀]|relative\s*pressure|"
        r"quantity\s*adsorbed|volume\s*adsorbed|cm3|cm³|ml|mmol|stp|g-?1|g⁻¹|isotherm|bet|n2)",
        " ",
        s,
    )
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _check_bet_isotherm_block(
    cols: list[sf.TabularColumn], sheet_name: str, file_name: str, paper_text: str = ""
) -> list[dict]:
    """Check N2 physisorption isotherms in .xlsx/.csv blocks for Kelvin hysteresis inversion."""
    hits: list[dict] = []
    block_text = " ".join([sheet_name] + [c.full_label for c in cols])
    if not _BET_CONTEXT_RX.search(block_text):
        return hits
    full_ctx = f"{block_text} {paper_text[:15000]}"
    if _BET_SWELLING_EXCLUDE_RX.search(full_ctx):
        return hits

    is_mmol = bool(_BET_VOL_UNIT_MMOL_RX.search(block_text))

    # Pair each P/P0 column with its immediately following Y column(s)
    pp0_cols: list[tuple[int, sf.TabularColumn]] = []
    for i, c in enumerate(cols):
        vals = c.values
        if len(vals) < 10:
            continue
        is_pp0_range = -0.02 <= float(vals.min()) <= 0.35 and 0.80 <= float(vals.max()) <= 1.05
        if is_pp0_range and (_PP0_COL_RX.search(c.full_label) or (i == 0 and _BET_CONTEXT_RX.search(sheet_name))):
            pp0_cols.append((i, c))

    if not pp0_cols:
        return hits

    # Collect explicit separate (ads, des) branches AND check single-column round-trip loops
    ads_branches: list[tuple[str, sf.TabularColumn, np.ndarray, np.ndarray]] = []
    des_branches: list[tuple[str, sf.TabularColumn, np.ndarray, np.ndarray]] = []

    for pos_idx, (ci, pcol) in enumerate(pp0_cols):
        next_ci = pp0_cols[pos_idx + 1][0] if pos_idx + 1 < len(pp0_cols) else len(cols)
        y_cands = cols[ci + 1 : next_ci]
        for ycol in y_cands:
            common, ip, iy = np.intersect1d(pcol.rows, ycol.rows, return_indices=True)
            if len(common) < 10:
                continue
            pv = pcol.values[ip]
            vv = ycol.values[iy]

            # Format A: Single loop (P/P0 rises to peak >= 0.85 then descends back to <= 0.50)
            peak_i = int(np.argmax(pv))
            if (
                peak_i >= 8
                and (len(pv) - 1 - peak_i) >= 8
                and float(pv[peak_i]) >= 0.85
                and float(pv[-1]) <= 0.55
            ):
                p_up, v_up = pv[: peak_i + 1], vv[: peak_i + 1]
                p_dn, v_dn = pv[peak_i:], vv[peak_i:]
                up_mono, up_dir = sf._is_monotonic(p_up, min_frac=0.90)
                dn_mono, dn_dir = sf._is_monotonic(p_dn, min_frac=0.90)
                if up_mono and up_dir == 1 and dn_mono and dn_dir == -1:
                    hits.extend(
                        _eval_kelvin_inversion(
                            p_up,
                            v_up,
                            p_dn,
                            v_dn,
                            is_mmol=is_mmol or bool(_BET_VOL_UNIT_MMOL_RX.search(ycol.full_label)),
                            file_name=file_name,
                            location=f"{sheet_name}!{pcol.col_letter}:{ycol.col_letter}",
                            label=ycol.full_label,
                        )
                    )
                    continue

            # Format B: Separate adsorption / desorption branch columns
            pair_lbl = f"{pcol.full_label} {ycol.full_label}"
            pref = _norm_bet_sample_prefix(pair_lbl)
            is_des = bool(_DES_BRANCH_RX.search(pair_lbl)) and not bool(_ADS_BRANCH_RX.search(pair_lbl))
            is_ads = bool(_ADS_BRANCH_RX.search(pair_lbl)) and not bool(_DES_BRANCH_RX.search(pair_lbl))
            # If both words appear (e.g. "Adsorption/Desorption" sheet title inherited into header), check sub_header
            if not is_ads and not is_des:
                sub = f"{pcol.sub_header} {ycol.sub_header}"
                is_des = bool(_DES_BRANCH_RX.search(sub)) and not bool(_ADS_BRANCH_RX.search(sub))
                is_ads = bool(_ADS_BRANCH_RX.search(sub)) and not bool(_DES_BRANCH_RX.search(sub))
            if is_ads:
                ads_branches.append((pref, ycol, pv, vv))
            elif is_des:
                des_branches.append((pref, ycol, pv, vv))

    # Pair separate adsorption & desorption branches belonging to the SAME sample
    used_des: set[int] = set()
    for pref_a, y_a, p_a, v_a in ads_branches:
        match_idx = None
        # Exact sample prefix match first
        exact = [j for j, (pref_d, _, _, _) in enumerate(des_branches) if j not in used_des and pref_d == pref_a and pref_a]
        if len(exact) == 1:
            match_idx = exact[0]
        elif len(exact) > 1:
            match_idx = min(exact, key=lambda j: abs(des_branches[j][1].col_idx - y_a.col_idx))
        elif len(ads_branches) == 1 and len(des_branches) == 1 and 0 not in used_des:
            match_idx = 0
        else:
            near = [
                j
                for j, (_, y_d, _, _) in enumerate(des_branches)
                if j not in used_des and 0 < y_d.col_idx - y_a.col_idx <= 3
            ]
            if len(near) == 1:
                match_idx = near[0]

        if match_idx is not None:
            used_des.add(match_idx)
            _, y_d, p_d, v_d = des_branches[match_idx]
            hits.extend(
                _eval_kelvin_inversion(
                    p_a,
                    v_a,
                    p_d,
                    v_d,
                    is_mmol=is_mmol or bool(_BET_VOL_UNIT_MMOL_RX.search(y_a.full_label + " " + y_d.full_label)),
                    file_name=file_name,
                    location=f"{sheet_name}!{y_a.col_letter},{y_d.col_letter}",
                    label=f"{y_a.full_label} vs {y_d.full_label}",
                )
            )
    return hits


def _vol_unit_to_cm3_g(header: str) -> float | None:
    """Return multiplier converting column pore-volume unit to cm^3/g, or None if ambiguous/%."""
    h = header.lower()
    if "%" in h or "fraction" in h or "ratio" in h:
        return None
    if re.search(r"mm\s*[3³]\s*[/·]?\s*g|mm3\s*g", h):
        return 1e-3
    if re.search(r"(?:cm\s*[3³]|cc|ml)\s*[/·]?\s*g|(?:cm3|cm³|cc|ml)\s*g", h):
        return 1.0
    if re.search(r"m\s*[3³]\s*[/·]?\s*g", h):
        return 1e6
    return None


def _area_unit_to_m2_g(header: str) -> float | None:
    h = header.lower()
    if "%" in h or "fraction" in h or "ratio" in h:
        return None
    if re.search(r"m\s*[2²]\s*[/·]?\s*g|m2\s*g", h):
        return 1.0
    if re.search(r"cm\s*[2²]\s*[/·]?\s*g|cm2\s*g", h):
        return 1e-4
    return None


def _diam_unit_to_nm(header: str) -> float | None:
    h = header.lower()
    if re.search(r"(?:^|[\s(/])nm(?:$|[\s/)])", h):
        return 1.0
    if re.search(r"(?:å|angstrom|(?:^|[\s(/])a(?:$|[\s/)]))", h):
        return 0.1
    if re.search(r"(?:µm|μm|um)\b", h):
        return 1000.0
    if re.search(r"\bpm\b", h):
        return 1e-3
    return None


def _check_bet_porosity_table(table: RowTable) -> list[dict]:
    """Check porosity summary table conservation: V_micro <= V_total, S_micro <= S_BET, Gurvich 4V/S."""
    hits: list[dict] = []
    ctx = f"{table.caption} {' '.join(table.headers)}"
    if not _BET_CONTEXT_RX.search(ctx):
        return hits

    s_bet_i = s_micro_i = v_tot_i = v_micro_i = d_avg_i = None
    for idx, h in enumerate(table.headers):
        if "%" in h or re.search(r"ratio|fraction|percentage|langmuir|dubinin|\bdr\b", h, re.IGNORECASE):
            continue
        if s_micro_i is None and _SMICRO_HDR_RX.search(h):
            s_micro_i = idx
        elif s_bet_i is None and _SBET_HDR_RX.search(h) and not re.search(r"micro|meso|macro|external|ext|bjh", h, re.IGNORECASE):
            s_bet_i = idx
        elif v_micro_i is None and _VMICRO_HDR_RX.search(h):
            v_micro_i = idx
        elif v_tot_i is None and _VTOT_HDR_RX.search(h) and not re.search(r"micro|meso|macro|bjh|hk|dft", h, re.IGNORECASE):
            v_tot_i = idx
        elif d_avg_i is None and _DAVG_HDR_RX.search(h) and not _DAVG_EXCLUDE_RX.search(h):
            d_avg_i = idx

    # 1) V_micro > 1.05 * V_total
    if v_micro_i is not None and v_tot_i is not None:
        um = _vol_unit_to_cm3_g(table.headers[v_micro_i]) or 1.0
        ut = _vol_unit_to_cm3_g(table.headers[v_tot_i]) or 1.0
        bad_v = []
        for r_idx, r in enumerate(table.rows):
            if max(v_micro_i, v_tot_i) >= len(r):
                continue
            vm = sf._safe_float(r[v_micro_i])
            vt = sf._safe_float(r[v_tot_i])
            if vm is None or vt is None or vm <= 0 or vt <= 0:
                continue
            vm_c = vm * um
            vt_c = vt * ut
            if vt_c >= 0.01 and vm_c > 1.05 * vt_c:
                bad_v.append((r[0][:40], vm_c, vt_c, vm_c / vt_c))
        if bad_v:
            hits.append(
                _make_hit(
                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                    table.file,
                    0.95 if max(b[3] for b in bad_v) > 1.15 else 0.92,
                    {
                        "subtype": "bet_v_micro_exceeds_v_total",
                        "source_kind": table.source_kind,
                        "location": table.location,
                        "table_caption": table.caption[:180],
                        "v_micro_col": table.headers[v_micro_i],
                        "v_total_col": table.headers[v_tot_i],
                        "n_violating_rows": len(bad_v),
                        "examples": [
                            {
                                "row": b[0],
                                "v_micro_cm3_g": sf._finite_round(b[1], 4),
                                "v_total_cm3_g": sf._finite_round(b[2], 4),
                                "ratio_vmicro_over_vtotal": sf._finite_round(b[3], 4),
                            }
                            for b in bad_v[:5]
                        ],
                    },
                )
            )

    # 2) S_micro > 1.05 * S_BET
    if s_micro_i is not None and s_bet_i is not None:
        um = _area_unit_to_m2_g(table.headers[s_micro_i]) or 1.0
        ub = _area_unit_to_m2_g(table.headers[s_bet_i]) or 1.0
        bad_s = []
        for r_idx, r in enumerate(table.rows):
            if max(s_micro_i, s_bet_i) >= len(r):
                continue
            sm = sf._safe_float(r[s_micro_i])
            sb = sf._safe_float(r[s_bet_i])
            if sm is None or sb is None or sm <= 0 or sb <= 0:
                continue
            sm_m = sm * um
            sb_m = sb * ub
            if sb_m >= 5.0 and sm_m > 1.05 * sb_m:
                bad_s.append((r[0][:40], sm_m, sb_m, sm_m / sb_m))
        if bad_s:
            hits.append(
                _make_hit(
                    "electrochem_faradaic_thermodynamic_and_bet_physics",
                    table.file,
                    0.95 if max(b[3] for b in bad_s) > 1.15 else 0.92,
                    {
                        "subtype": "bet_s_micro_exceeds_s_bet",
                        "source_kind": table.source_kind,
                        "location": table.location,
                        "table_caption": table.caption[:180],
                        "s_micro_col": table.headers[s_micro_i],
                        "s_bet_col": table.headers[s_bet_i],
                        "n_violating_rows": len(bad_s),
                        "examples": [
                            {
                                "row": b[0],
                                "s_micro_m2_g": sf._finite_round(b[1], 2),
                                "s_bet_m2_g": sf._finite_round(b[2], 2),
                                "ratio_smicro_over_sbet": sf._finite_round(b[3], 4),
                            }
                            for b in bad_s[:5]
                        ],
                    },
                )
            )

    # 3) Gurvich average pore diameter d_avg = 4 * V_total / S_BET off by > 3x after unit check
    if d_avg_i is not None and v_tot_i is not None and s_bet_i is not None:
        uv = _vol_unit_to_cm3_g(table.headers[v_tot_i])
        us = _area_unit_to_m2_g(table.headers[s_bet_i])
        ud = _diam_unit_to_nm(table.headers[d_avg_i])
        # Require explicit unambiguous units on all 3 columns so missing units never cause false 10x flags
        if uv is not None and us is not None and ud is not None:
            bad_d = []
            for r_idx, r in enumerate(table.rows):
                if max(d_avg_i, v_tot_i, s_bet_i) >= len(r):
                    continue
                dv = sf._safe_float(r[d_avg_i])
                vt = sf._safe_float(r[v_tot_i])
                sb = sf._safe_float(r[s_bet_i])
                if dv is None or vt is None or sb is None or dv <= 0 or vt <= 0 or sb <= 0:
                    continue
                vt_cm3 = vt * uv
                sb_m2 = sb * us
                d_obs_nm = dv * ud
                if vt_cm3 < 0.01 or sb_m2 < 1.0:
                    continue
                d_gurvich_nm = 4000.0 * vt_cm3 / sb_m2
                factor = max(d_obs_nm / d_gurvich_nm, d_gurvich_nm / d_obs_nm)
                if factor > 3.0:
                    bad_d.append((r[0][:40], d_obs_nm, d_gurvich_nm, factor, vt_cm3, sb_m2))
            if bad_d:
                hits.append(
                    _make_hit(
                        "electrochem_faradaic_thermodynamic_and_bet_physics",
                        table.file,
                        0.94 if max(b[3] for b in bad_d) > 5.0 else 0.90,
                        {
                            "subtype": "bet_gurvich_pore_diameter_contradiction",
                            "source_kind": table.source_kind,
                            "location": table.location,
                            "table_caption": table.caption[:180],
                            "d_avg_col": table.headers[d_avg_i],
                            "v_total_col": table.headers[v_tot_i],
                            "s_bet_col": table.headers[s_bet_i],
                            "n_violating_rows": len(bad_d),
                            "examples": [
                                {
                                    "row": b[0],
                                    "d_obs_nm": sf._finite_round(b[1], 3),
                                    "d_gurvich_4v_over_s_nm": sf._finite_round(b[2], 3),
                                    "discrepancy_factor": sf._finite_round(b[3], 3),
                                    "v_total_cm3_g": sf._finite_round(b[4], 4),
                                    "s_bet_m2_g": sf._finite_round(b[5], 2),
                                }
                                for b in bad_d[:5]
                            ],
                        },
                    )
                )
    return hits


# ===========================================================================
# Public API
# ===========================================================================


def scan_paper(
    files: Iterable[Path | str], *, xml: Iterable[Path | str] | Path | str | None = None
) -> list[dict]:
    """Scan all PDF, tabular Source Data (.xlsx/.csv/.tsv), and JATS XML files for one paper."""
    file_paths = [Path(f) for f in files if f is not None]
    xml_paths: list[Path] = []
    if xml is not None:
        if isinstance(xml, (str, Path)):
            xml_paths.append(Path(xml))
        else:
            xml_paths.extend(Path(x) for x in xml if x is not None)
    for p in file_paths:
        if p.suffix.lower() in XML_EXTS and p not in xml_paths:
            xml_paths.append(p)

    hits: list[dict] = []
    paper_texts: list[str] = []

    # 1) JATS XML scan (tables + paper-level disclosure context)
    jats_tables: list[RowTable] = []
    for xp in xml_paths:
        if xp.is_file():
            tables, txt = _extract_jats_tables(xp)
            jats_tables.extend(tables)
            if txt:
                paper_texts.append(txt[:80_000])
    paper_text = "\n".join(paper_texts)

    for tbl in jats_tables:
        if len(hits) >= MAX_HITS_PER_PAPER:
            break
        hits.extend(_check_xps_summary_table(tbl))
        hits.extend(_check_xrd_table(tbl, paper_text))
        hits.extend(_check_electrocatalysis_fe_table(tbl, paper_text))
        hits.extend(_check_battery_summary_table(tbl, paper_text))
        hits.extend(_check_bet_porosity_table(tbl))

    # 2) Tabular Source Data (.xlsx, .csv, .tsv)
    for p in file_paths:
        if len(hits) >= MAX_HITS_PER_PAPER:
            break
        ext = p.suffix.lower()
        if ext not in TABULAR_EXTS or not p.is_file():
            continue
        sheets = sf._load_sheet_grid_xlsx(p) if ext == ".xlsx" else sf._load_sheet_grid_csv(p)
        for sheet_name, grid in sheets:
            if len(hits) >= MAX_HITS_PER_PAPER:
                break
            # 2a) Column-based checks (XPS fitted curves, Battery cycling EE/Q_th, BET isotherms)
            cols = sf._extract_columns_from_grid(p.name, sheet_name, grid)
            if cols:
                by_block: dict[int, list[sf.TabularColumn]] = defaultdict(list)
                for c in cols:
                    by_block[c.block_idx].append(c)
                for bcols in by_block.values():
                    hits.extend(_check_xps_curve_block(bcols, sheet_name, p.name))
                    hits.extend(_check_battery_ee_and_faraday_block(bcols, sheet_name, p.name, paper_text))
                    hits.extend(_check_bet_isotherm_block(bcols, sheet_name, p.name, paper_text))

            # 2b) Row-oriented table checks (XPS summary tables, XRD peak tables, FE tables,
            #     Battery summary tables, BET porosity tables — works even for 2-5 row tables!)
            row_tables = _extract_row_tables_from_grid(p.name, sheet_name, grid)
            for tbl in row_tables:
                if len(hits) >= MAX_HITS_PER_PAPER:
                    break
                hits.extend(_check_xps_summary_table(tbl))
                hits.extend(_check_xrd_table(tbl, paper_text))
                hits.extend(_check_electrocatalysis_fe_table(tbl, paper_text))
                # Only run battery summary table check if block-level cycling didn't already cover it
                if not cols or len(tbl.rows) < 10:
                    hits.extend(_check_battery_summary_table(tbl, paper_text))
                hits.extend(_check_bet_porosity_table(tbl))

    # 3) PDF vector spectra (Rule 1: spec_bezier_handdrawn_spectrum)
    for p in file_paths:
        if len(hits) >= MAX_HITS_PER_PAPER:
            break
        if p.suffix.lower() in PDF_EXTS and p.is_file():
            hits.extend(_detect_bezier_handdrawn_pdf(p))

    return hits[:MAX_HITS_PER_PAPER]
