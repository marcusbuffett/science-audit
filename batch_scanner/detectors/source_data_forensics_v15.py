"""Signifier-Mining v15 Source-Data Forensics (11 empirically grounded detectors).

Derived from positive-corpus forensic mining of 20 flagship confirmed-critical
Nature-portfolio papers (SIGNIFIER-MINE-A + SIGNIFIER-MINE-B, 14/20 hit rate).
Reuses v10's bounded sheet/column loader so every workbook streams cleanly
(with xl/media/* bypassed in source_data_forensics.sheets).
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from openpyxl.utils import column_index_from_string, range_boundaries
from scipy.stats import binom, chi2

from . import source_data_forensics_v8 as v8
from . import source_data_forensics_v10 as v10

LOG = logging.getLogger(__name__)
MODULE = "source_data_v15"

V15_RULES = {
    "piecewise_linear_spectral_patch",
    "y_clone_x_rescaled_parametric_curve",
    "blank_referencing_formula_replicate",
    "row_stratified_keyboard_mashing",
    "lag_shifted_scaled_cycle_clone",
    "cross_sheet_affine_spectral_clone_graph",
    "row_window_duplicate",
    "digit_edit_replicate_clone",
    "cross_column_tail_family",
    "grim_lattice_fracture",
    "small_block_cross_sheet_label_conflict",
}

EMIT_CAP = 16

_AXIS_OR_MODEL_HDR = re.compile(
    r"(?:^|[^a-z0-9])(?:wavelength|wavenumber|2\s*-?\s*theta|2θ|time|sec|min|hour|hr|day|"
    r"temp|temperature|voltage|potential|freq|frequency|energy|mass|m/z|ppm|index|cycle|"
    r"fit|fitted|model|simulat\w*|theor\w*|calibrat\w*|linear|baseline|background|ref|axis|x|y)(?=$|[^a-z0-9])",
    re.IGNORECASE,
)
_UNIT_FACTORS = (
    1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1,
    10.0, 100.0, 1000.0, 1e4, 1e5, 1e6,
    60.0, 1 / 60.0, 3600.0, 1 / 3600.0,
    2.54, 1 / 2.54, 0.5, 2.0, 4.0, 0.25,
)
_BLANK_AGG_RX = re.compile(
    r"^=(?:AVERAGE|MEDIAN|MIN|MAX|SUM)\(([A-Z]{1,3}\d+:[A-Z]{1,3}\d+)\)$",
    re.IGNORECASE,
)
_REPEATING_RATIONAL_TAILS = ("3333", "6666", "6667", "1428", "2857", "4285", "5714", "7142", "8571", "0000", "9999")
_KB_CLUSTERS = (
    set("12345"),
    set("23456"),
    set("01234"),
    set("123456"),
)
_CONFLICT_MOI_RX = re.compile(r"\bmoi\s*[=:]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_CONFLICT_TIME_RX = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours|d|day|days|min|wk|week)\b", re.IGNORECASE)
_CONFLICT_CELL_RX = re.compile(
    r"\b(hepg2|huh-?7|hek293t?|hela|a549|mcf-?7|vero|caco-?2|calu-?3|u2os|hct116|jurkat|thp-?1|raw264|nih3t3|c2c12|sh-?sy5y)\b",
    re.IGNORECASE,
)


def _sig_digits_str(v: float) -> str:
    """Compact significant-digit string without sign, decimal point, or trailing zeros."""
    if not math.isfinite(v) or v == 0.0:
        return ""
    s = f"{abs(v):.12g}"
    if "e" in s or "E" in s:
        s = s.split("e")[0].split("E")[0]
    s = s.replace(".", "").lstrip("0")
    return s


def _frac_digits(v: float) -> str:
    if not math.isfinite(v):
        return ""
    s = f"{abs(v):.10f}".rstrip("0")
    if "." not in s:
        return ""
    return s.split(".", 1)[1]


def _is_repeating_99(v: float) -> bool:
    """True when value sits on k/99 (e.g. .151515, .020202) — low-entropy rational."""
    return abs(v * 99.0 - round(v * 99.0)) <= 1e-4


# ---------------------------------------------------------------------------
# Rule 1: piecewise_linear_spectral_patch (#10290 XRD, #4869 NIR)
# ---------------------------------------------------------------------------


def piecewise_linear_spectral_patch(sheets, columns, emit):
    by_sheet = defaultdict(list)
    for c in columns:
        by_sheet[c.sheet].append(c)

    for sheet, cols in by_sheet.items():
        noisy_cols = set()
        for c in cols:
            if len(c.x) >= 40 and not v10.is_axis(c.x) and not _AXIS_OR_MODEL_HDR.search(c.label):
                ptp = float(np.ptp(c.x))
                if ptp > 0 and float(np.median(np.abs(np.diff(c.x, n=2)))) > 1e-6 * ptp:
                    noisy_cols.add(c.index)

        for c in cols:
            x = c.x
            if len(x) < 40 or c.formula_rows.any() or v10.is_axis(x) or v10.is_low_denom_grid(x):
                continue
            if _AXIS_OR_MODEL_HDR.search(c.label) or v10.is_summary_or_axis_header(c.label):
                continue
            med_dec = int(np.median(c.dec))
            if med_dec < 5:
                continue
            std = float(np.std(x))
            ptp = float(np.ptp(x))
            if std <= 1e-12 or ptp <= 1e-12:
                continue
            quantum = 10.0 ** (-min(med_dec, 9))
            d1 = np.diff(x)
            d2 = np.diff(x, n=2)
            collinear = (np.abs(d2) <= 1e-9 * max(1.0, std)) & (np.abs(d1[:-1]) > max(1e-8, 25.0 * quantum))

            # Mode A: partial straight-line excision inside an otherwise noisy curve
            med_d2 = float(np.median(np.abs(d2)))
            if med_d2 > 1e-6 * ptp:
                best = None
                for l, r in v10.runs(collinear):
                    length = int(r - l)
                    if length >= 25 and (best is None or length > best[0]):
                        best = (length, int(l), int(r))
                if best is not None:
                    length, l, r = best
                    emit(
                        "piecewise_linear_spectral_patch",
                        c,
                        mode="partial_excision_patch",
                        n=len(x),
                        patch_len=length + 2,
                        step=float(np.median(d1[l:r])),
                        max_d2=float(np.max(np.abs(d2[l:r]))),
                        rows=[int(c.start + l), int(c.start + r + 1)],
                    )
                    continue

            # Mode B: whole-spectrum piecewise straight line beside noisy experimental sibling traces
            if len(noisy_cols - {c.index}) >= 1 and float(collinear.mean()) >= 0.90:
                slopes = np.unique(np.round(d1[:-1][collinear], 8))
                if 1 <= len(slopes) <= 5:
                    emit(
                        "piecewise_linear_spectral_patch",
                        c,
                        mode="whole_piecewise_linear_spectrum",
                        n=len(x),
                        collinear_points=int(collinear.sum()),
                        unique_slopes=len(slopes),
                        slopes=[float(s) for s in slopes[:5]],
                        noisy_sibling_count=len(noisy_cols - {c.index}),
                    )


# ---------------------------------------------------------------------------
# Rule 2: y_clone_x_rescaled_parametric_curve (#9113 Nature Fig. 5b)
# ---------------------------------------------------------------------------


def y_clone_x_rescaled_parametric_curve(sheets, emit):
    pairs = []
    for sheet in sheets:
        V = sheet.values
        H, W = V.shape
        if H < 50 or W < 2:
            continue
        for c0 in range(0, W - 1):
            bx = V[:, c0]
            by = V[:, c0 + 1]
            fin = np.isfinite(bx) & np.isfinite(by)
            for l, r in v10.runs(fin):
                if r - l < 50:
                    continue
                x, y = bx[l:r], by[l:r]
                if len(np.unique(np.round(y, 8))) < 30 or v10.is_axis(y) or v10.is_low_denom_grid(y):
                    continue
                if float(np.ptp(x)) <= 1e-12 or float(np.ptp(y)) <= 1e-12:
                    continue
                lo = int(l) + 1
                hx = " | ".join(sheet.header_lines(lo, c0 + 1))
                hy = " | ".join(sheet.header_lines(lo, c0 + 2))
                if any((rr, c0 + 1) in sheet.formulas or (rr, c0 + 2) in sheet.formulas for rr in range(lo, int(r) + 1)):
                    continue
                pairs.append((sheet, c0 + 1, lo, int(r), x, y, hx, hy))

    for i in range(len(pairs)):
        s1, c1, lo1, hi1, x1, y1, hx1, hy1 = pairs[i]
        ptp_y1 = float(np.ptp(y1))
        for j in range(i + 1, len(pairs)):
            s2, c2, lo2, hi2, x2, y2, hx2, hy2 = pairs[j]
            if s1 is s2 and abs(c1 - c2) < 2:
                continue
            if abs(len(x1) - len(x2)) > 2:
                continue
            m = min(len(x1), len(x2))
            if float(np.max(np.abs(y1[:m] - y2[:m]))) > 1e-6 * ptp_y1:
                continue
            # Check multiplicative rescaling of X
            ptp_x1 = float(np.ptp(x1[:m]))
            mask = np.abs(x1[:m]) > 0.05 * ptp_x1
            if mask.sum() < 30:
                continue
            ratios = x2[:m][mask] / x1[:m][mask]
            k = float(np.median(ratios))
            if not math.isfinite(k) or abs(k) <= 1e-9 or abs(k - 1.0) < 0.003:
                continue
            if float(np.std(ratios) / abs(k)) > 5e-4:
                continue
            if any(abs(abs(k) - uf) <= 1e-3 * uf for uf in _UNIT_FACTORS):
                continue
            # Exclude raw-vs-normalized pairs (max == 1 or 100)
            mx1, mx2 = float(np.max(np.abs(x1[:m]))), float(np.max(np.abs(x2[:m])))
            if (any(abs(mx2 - t) <= 1e-4 for t in (1.0, 100.0)) and not any(abs(mx1 - t) <= 1e-4 for t in (1.0, 100.0))):
                continue
            if (any(abs(mx1 - t) <= 1e-4 for t in (1.0, 100.0)) and not any(abs(mx2 - t) <= 1e-4 for t in (1.0, 100.0))):
                continue
            emit(
                "y_clone_x_rescaled_parametric_curve",
                None,
                a=[s1.name, "xy_pair", c1, lo1, hi1, f"{hx1} / {hy1}"],
                b=[s2.name, "xy_pair", c2, lo2, hi2, f"{hx2} / {hy2}"],
                b_asset=s2.asset,
                n=m,
                max_y_diff=float(np.max(np.abs(y1[:m] - y2[:m]))),
                x_scale_factor=round(k, 8),
                x_ratio_rel_std=float(np.std(ratios) / abs(k)),
                asset_override=s1.asset,
            )


# ---------------------------------------------------------------------------
# Rule 3: blank_referencing_formula_replicate (#10285 Fig. 5f =AVERAGE(K118:L118))
# ---------------------------------------------------------------------------


def blank_referencing_formula_replicate(sheet, emit):
    if not sheet.formulas:
        return
    V = sheet.values
    H, W = V.shape
    by_col = defaultdict(list)

    for (r, c), expr in sheet.formulas.items():
        norm = v10.normalize_formula(expr)
        m = _BLANK_AGG_RX.match(norm)
        if not m:
            continue
        try:
            c0, r0, c1, r1 = range_boundaries(m.group(1))
        except Exception:
            continue
        if r0 < 1 or c0 < 1 or r1 > H or c1 > W:
            continue
        if (r1 - r0 + 1) * (c1 - c0 + 1) > 16:
            continue
        n_pop = 0
        n_blank = 0
        single_val = None
        for rr in range(r0, r1 + 1):
            for cc in range(c0, c1 + 1):
                val = V[rr - 1, cc - 1]
                if math.isfinite(val):
                    n_pop += 1
                    single_val = float(val)
                elif (rr, cc) not in sheet.text:
                    n_blank += 1
        if n_blank >= 1 and n_pop == 1 and single_val is not None:
            cached = V[r - 1, c - 1]
            if math.isfinite(cached) and abs(float(cached) - single_val) <= 1e-9 * max(1.0, abs(single_val)):
                by_col[c].append((r, expr, single_val))

    for col_idx, items in by_col.items():
        if len(items) < 3:
            continue
        items.sort()
        first_r = items[0][0]
        hdr = " | ".join(sheet.header_lines(first_r, col_idx))
        if v10.SUMMARY_COLUMN.search(hdr) or v10.SD_LABEL.search(hdr):
            continue
        # Require >= 3 consecutive rows
        rows = [t[0] for t in items]
        best_run = []
        cur_run = [items[0]]
        for item in items[1:]:
            if item[0] == cur_run[-1][0] + 1:
                cur_run.append(item)
            else:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = [item]
        if len(cur_run) > len(best_run):
            best_run = cur_run
        if len(best_run) >= 3:
            emit(
                "blank_referencing_formula_replicate",
                None,
                a=[sheet.name, "column", col_idx, best_run[0][0], best_run[-1][0], hdr],
                n=len(best_run),
                formula_example=best_run[0][1],
                rows=[t[0] for t in best_run[:12]],
                asset_override=sheet.asset,
            )


# ---------------------------------------------------------------------------
# Rule 4: row_stratified_keyboard_mashing (#9786 & #10285)
# ---------------------------------------------------------------------------


def _is_cluster_confined(frac: str) -> bool:
    if len(frac) < 4:
        return False
    if any(p in frac for p in _REPEATING_RATIONAL_TAILS):
        return False
    if frac.startswith("000"):
        return False
    dset = set(frac)
    if len(dset) < 2:
        return False
    return any(dset <= cl for cl in _KB_CLUSTERS[:3])


def row_stratified_keyboard_mashing(sheets, emit):
    # Mode A: row-stratified replicate padding in small H = 3..12 blocks
    for sheet in sheets:
        V = sheet.values
        H, W = V.shape
        if H < 3 or W < 3:
            continue
        row_has = np.isfinite(V).sum(axis=1) >= 3
        for l, r in v10.runs(row_has):
            h = int(r - l)
            if not (3 <= h <= 12):
                continue
            B = V[l:r]
            lower = B[2:]
            distinct_vals = set()
            confined = 0
            total = 0
            examples = []
            for rr in range(lower.shape[0]):
                for cc in range(lower.shape[1]):
                    v = float(lower[rr, cc])
                    if not math.isfinite(v) or v == 0.0:
                        continue
                    key = round(v, 8)
                    if key in distinct_vals or _is_repeating_99(v):
                        continue
                    frac = _frac_digits(v)
                    if len(frac) < 4:
                        continue
                    distinct_vals.add(key)
                    total += 1
                    if _is_cluster_confined(frac):
                        confined += 1
                        if len(examples) < 8:
                            examples.append(v)
            if total >= 8 and confined >= 6 and (confined / total) >= 0.40:
                # Under uniform digits, prob of 4-digit fraction lying in one of three 5-digit clusters <= 3*(0.5^4) = 0.1875 (much tighter for len>=5)
                p = float(binom.sf(confined - 1, total, 0.18))
                if p < 1e-4:
                    emit(
                        "row_stratified_keyboard_mashing",
                        None,
                        a=[sheet.name, "block", 1, int(l) + 1, int(r), sheet.name],
                        mode="row_stratified_padding",
                        height=h,
                        lower_distinct_cells=total,
                        cluster_confined=confined,
                        p_value=p,
                        examples=examples,
                        asset_override=sheet.asset,
                    )

    # Mode B: paper-wide cross-sheet depleted digits & recurring 4-gram motor-memory
    sheet_profiles = []
    for sheet in sheets:
        V = sheet.values
        fin = V[np.isfinite(V)]
        if len(fin) < 20:
            continue
        uniq = np.unique(np.round(fin, 8))
        digits = []
        fourgrams = Counter()
        for v in uniq:
            if v == 0.0 or _is_repeating_99(float(v)):
                continue
            frac = _frac_digits(float(v))
            if len(frac) < 5 or frac.startswith("000") or any(p in frac for p in _REPEATING_RATIONAL_TAILS):
                continue
            digits.extend(frac)
            for k in range(len(frac) - 3):
                g = frac[k : k + 4]
                if len(set(g)) >= 3 and g not in _REPEATING_RATIONAL_TAILS:
                    fourgrams[g] += 1
        if len(digits) < 120:
            continue
        counts = np.array([digits.count(str(d)) for d in range(10)], dtype=float)
        expected = len(digits) / 10.0
        stat = float(np.sum((counts - expected) ** 2 / expected))
        p_chi2 = float(chi2.sf(stat, 9))
        if p_chi2 < 1e-4:
            depleted = {str(d) for d in range(10) if counts[d] / len(digits) < 0.035}
            top4 = {g for g, cnt in fourgrams.items() if cnt >= 3}
            sheet_profiles.append((sheet, p_chi2, depleted, top4, len(digits)))

    if len(sheet_profiles) >= 2:
        # Find pairs of distinct sheets sharing >=2 depleted digits OR >=2 recurring 4-grams
        for i in range(len(sheet_profiles)):
            s1, p1, dep1, g1, n1 = sheet_profiles[i]
            for j in range(i + 1, len(sheet_profiles)):
                s2, p2, dep2, g2, n2 = sheet_profiles[j]
                if s1.name == s2.name and s1.asset == s2.asset:
                    continue
                shared_dep = sorted(dep1 & dep2)
                shared_4g = sorted(g1 & g2)
                if len(shared_dep) >= 2 or len(shared_4g) >= 2:
                    emit(
                        "row_stratified_keyboard_mashing",
                        None,
                        a=[s1.name, "sheet", 1, 1, s1.values.shape[0], s1.name],
                        b=[s2.name, "sheet", 1, 1, s2.values.shape[0], s2.name],
                        b_asset=s2.asset,
                        mode="cross_sheet_motor_memory",
                        shared_depleted_digits=shared_dep,
                        shared_4grams=shared_4g[:10],
                        p_chi2_a=p1,
                        p_chi2_b=p2,
                        digits_a=n1,
                        digits_b=n2,
                        asset_override=s1.asset,
                    )
                    return


# ---------------------------------------------------------------------------
# Rule 5: lag_shifted_scaled_cycle_clone (#10397 Fig. 5j lag=+198)
# ---------------------------------------------------------------------------


def lag_shifted_scaled_cycle_clone(sheets, emit):
    curves = []
    for sheet in sheets:
        V = sheet.values
        H, W = V.shape
        if H < 100 or W < 2:
            continue
        for c0 in range(0, W - 1):
            bx, by = V[:, c0], V[:, c0 + 1]
            fin = np.isfinite(bx) & np.isfinite(by)
            for l, r in v10.runs(fin):
                if r - l < 100:
                    continue
                x, y = bx[l:r], by[l:r]
                dx = np.diff(x)
                dy = np.diff(y)
                if not (np.all(dx >= -1e-12) or np.all(dx <= 1e-12)):
                    continue
                if np.all(dy >= -1e-12) or np.all(dy <= 1e-12):
                    continue  # skip monotonic curves
                if float(np.std(dy)) <= 1e-12 or float(np.ptp(y)) <= 1e-12:
                    continue
                lo = int(l) + 1
                if any((rr, c0 + 2) in sheet.formulas for rr in range(lo, int(r) + 1)):
                    continue
                hy = " | ".join(sheet.header_lines(lo, c0 + 2))
                curves.append((sheet, c0 + 1, lo, int(r), x, y, hy))
                if len(curves) >= 80:
                    break
            if len(curves) >= 80:
                break

    for i in range(len(curves)):
        s1, c1, lo1, hi1, x1, y1, h1 = curves[i]
        d1 = np.diff(y1)
        z1 = (d1 - d1.mean()) / (d1.std() + 1e-15)
        for j in range(i + 1, len(curves)):
            s2, c2, lo2, hi2, x2, y2, h2 = curves[j]
            if s1 is s2 and abs(c1 - c2) < 2:
                continue
            d2 = np.diff(y2)
            z2 = (d2 - d2.mean()) / (d2.std() + 1e-15)
            n = len(z1) + len(z2) - 1
            fsize = 1 << (n - 1).bit_length()
            cc = np.fft.irfft(np.fft.rfft(z1, fsize) * np.conj(np.fft.rfft(z2, fsize)), fsize)
            max_lag = min(len(y1), len(y2)) // 2
            best_lag = 0
            best_score = -1.0
            for lag in range(-max_lag, max_lag + 1):
                if lag == 0:
                    continue
                idx = lag % fsize
                ov = min(len(d1) - max(lag, 0), len(d2) - max(-lag, 0))
                if ov < 80:
                    continue
                sc = float(cc[idx]) / ov
                if sc > best_score:
                    best_score = sc
                    best_lag = lag
            if best_score < 0.85 or best_lag == 0:
                continue
            if best_lag > 0:
                ov = min(len(y1) - best_lag, len(y2))
                a1, b1 = x1[best_lag : best_lag + ov], y1[best_lag : best_lag + ov]
                a2, b2 = x2[:ov], y2[:ov]
            else:
                k = -best_lag
                ov = min(len(y1), len(y2) - k)
                a1, b1 = x1[:ov], y1[:ov]
                a2, b2 = x2[k : k + ov], y2[k : k + ov]
            if ov < 80 or float(np.ptp(b2)) <= 1e-12:
                continue
            # Reject pure single-frequency sinusoids
            spec = np.abs(np.fft.rfft(b1 - b1.mean()))
            if len(spec) > 5 and (spec.max() ** 2) / (float(np.sum(spec ** 2)) + 1e-15) > 0.98:
                continue
            slope, intercept = np.polyfit(b1, b2, 1)
            resid = np.max(np.abs(b2 - (slope * b1 + intercept)))
            rel_resid = float(resid / float(np.ptp(b2)))
            r_val = float(np.corrcoef(b1, b2)[0, 1])
            r_diff = float(np.corrcoef(np.diff(b1), np.diff(b2))[0, 1])
            dx_off = a2 - a1
            dx_std = float(np.std(dx_off))
            dx_mean = float(np.mean(dx_off))
            if (
                r_val >= 0.99995
                and r_diff >= 0.9999
                and rel_resid <= 1e-4
                and abs(dx_mean) > 1e-9
                and dx_std <= 1e-4 * max(1.0, float(np.ptp(a1)))
            ):
                emit(
                    "lag_shifted_scaled_cycle_clone",
                    None,
                    a=[s1.name, "xy_pair", c1, lo1, hi1, h1],
                    b=[s2.name, "xy_pair", c2, lo2, hi2, h2],
                    b_asset=s2.asset,
                    lag=best_lag,
                    overlap_points=ov,
                    x_shift=round(dx_mean, 8),
                    slope=round(float(slope), 8),
                    intercept=round(float(intercept), 8),
                    r_val=r_val,
                    r_diff=r_diff,
                    rel_resid=rel_resid,
                    asset_override=s1.asset,
                )


# ---------------------------------------------------------------------------
# Rule 6: cross_sheet_affine_spectral_clone_graph (#10396 24/42 PL spectra)
# ---------------------------------------------------------------------------


def cross_sheet_affine_spectral_clone_graph(columns, emit):
    cands = [
        c
        for c in columns
        if c.eligible
        and len(c.x) >= 100
        and not c.formula_rows.any()
        and not _AXIS_OR_MODEL_HDR.search(c.label)
        and not (np.all(np.diff(c.x) >= -1e-12) or np.all(np.diff(c.x) <= 1e-12))
    ]
    if len(cands) < 3:
        return
    # Bucket by length (±2) to keep runtime linear
    buckets = defaultdict(list)
    for idx, c in enumerate(cands):
        buckets[len(c.x)].append(idx)

    parent = list(range(len(cands)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    edges = []
    for length, idxs in buckets.items():
        if len(idxs) < 2 or len(idxs) > 120:
            continue
        diffs = {i: np.diff(cands[i].x) for i in idxs}
        for p in range(len(idxs)):
            i = idxs[p]
            ci = cands[i]
            di = diffs[i]
            for q in range(p + 1, len(idxs)):
                j = idxs[q]
                cj = cands[j]
                if ci.sheet is cj.sheet and ci.index == cj.index:
                    continue
                if ci.label and cj.label and ci.label.strip().lower() == cj.label.strip().lower():
                    continue
                dj = diffs[j]
                if float(np.std(di)) <= 1e-12 or float(np.std(dj)) <= 1e-12:
                    continue
                r_diff = float(np.corrcoef(di, dj)[0, 1])
                if r_diff < 0.99999:
                    continue
                slope, intercept = np.polyfit(ci.x, cj.x, 1)
                if abs(slope) <= 1e-9:
                    continue
                rel_resid = float(np.max(np.abs(cj.x - (slope * ci.x + intercept))) / max(float(np.ptp(cj.x)), 1e-12))
                if rel_resid > 1e-5:
                    continue
                # Skip raw-vs-normalized pairs (max in {1, 100})
                mi, mj = float(np.max(np.abs(ci.x))), float(np.max(np.abs(cj.x)))
                if any(abs(mj - t) <= 1e-4 for t in (1.0, 100.0)) and not any(abs(mi - t) <= 1e-4 for t in (1.0, 100.0)):
                    continue
                union(i, j)
                edges.append((i, j, float(slope), rel_resid))

    clusters = defaultdict(list)
    for i in range(len(cands)):
        clusters[find(i)].append(i)

    for root_id, members in sorted(clusters.items(), key=lambda kv: -len(kv[1])):
        sheets_spanned = {(cands[i].sheet.asset, cands[i].sheet.name) for i in members}
        if len(members) >= 3:
            lead = cands[members[0]]
            emit(
                "cross_sheet_affine_spectral_clone_graph",
                lead,
                cluster_size=len(members),
                sheets_spanned=len(sheets_spanned),
                length=len(lead.x),
                members=[cands[i].ref for i in members[:12]],
            )


# ---------------------------------------------------------------------------
# Rule 7: row_window_duplicate (#10287 36/36 PCA clone, 1 TP / 0 FP)
# ---------------------------------------------------------------------------


def row_window_duplicate(sheet, emit):
    V = sheet.values
    H, W = V.shape
    K = 8
    if H < 2 or W < K:
        return
    # Extract row sample IDs from first 2 text columns
    row_ids = {}
    for r in range(1, H + 1):
        parts = [sheet.text.get((r, cc), "").strip() for cc in (1, 2, 3) if sheet.text.get((r, cc), "").strip()]
        row_ids[r] = " | ".join(parts)

    seen: dict[tuple, tuple[int, int]] = {}
    flagged_pairs = set()
    for r in range(H):
        row = V[r]
        fin = np.isfinite(row)
        if int(fin.sum()) < K:
            continue
        r1 = r + 1
        rid = row_ids.get(r1, "")
        if not rid:
            continue
        for c0 in range(0, W - K + 1):
            win = row[c0 : c0 + K]
            if not np.isfinite(win).all():
                continue
            if any((r1, c0 + j + 1) in sheet.formulas for j in range(K)):
                continue
            sigs = [_sig_digits_str(float(v)) for v in win]
            if any(len(s) < 5 for s in sigs) or sum(len(s) for s in sigs) < 40:
                continue
            if len(set(np.round(win, 9).tolist())) < 7:
                continue
            if v10.is_axis(win) or v10.is_low_denom_grid(win):
                continue
            key = tuple(np.round(win, 9).tolist())
            if key in seen:
                prev_r1, prev_c0 = seen[key]
                if prev_r1 == r1 or prev_c0 != c0:
                    continue
                prev_id = row_ids.get(prev_r1, "")
                if not prev_id or prev_id.lower() == rid.lower():
                    continue
                pair_key = (min(prev_r1, r1), max(prev_r1, r1))
                if pair_key in flagged_pairs:
                    continue
                flagged_pairs.add(pair_key)
                # Count full row match length
                both = np.isfinite(V[prev_r1 - 1]) & np.isfinite(V[r])
                n_eq = int(np.sum(both & (np.abs(V[prev_r1 - 1] - V[r]) <= 1e-9 * np.maximum(1.0, np.abs(V[r])))))
                emit(
                    "row_window_duplicate",
                    None,
                    a=[sheet.name, "row", prev_r1, c0 + 1, c0 + K, prev_id],
                    b=[sheet.name, "row", r1, c0 + 1, c0 + K, rid],
                    window_k=K,
                    total_equal_cells=n_eq,
                    total_finite_cells=int(both.sum()),
                    asset_override=sheet.asset,
                )
            else:
                seen[key] = (r1, c0)


# ---------------------------------------------------------------------------
# Rule 8: digit_edit_replicate_clone (#10288 Figs. 3a, 2h, 6b, 2e)
# ---------------------------------------------------------------------------


def _edit_dist_1_same_ends(a: str, b: str) -> bool:
    if a == b or a[0] != b[0] or a[-1] != b[-1]:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = sum(1 for x, y in zip(a, b) if x != y)
        return diffs == 1
    # Insertion / deletion
    short, long = (a, b) if la < lb else (b, a)
    i = j = edits = 0
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        else:
            edits += 1
            if edits > 1:
                return False
            j += 1
    return True


def digit_edit_replicate_clone(sheet, emit):
    V = sheet.values
    fin_coords = np.argwhere(np.isfinite(V))
    if not (6 <= len(fin_coords) <= 400):
        return
    # Skip sheets dominated by grids / axes
    vals_all = V[np.isfinite(V)]
    if v10.is_low_denom_grid(vals_all):
        return

    axis_cols = set()
    for c in range(V.shape[1]):
        col = V[np.isfinite(V[:, c]), c]
        if len(col) >= 5 and (v10.is_axis(col) or v10.is_low_denom_grid(col)):
            axis_cols.add(c)

    items = []
    for r, c in fin_coords:
        if c in axis_cols or (int(r) + 1, int(c) + 1) in sheet.formulas:
            continue
        v = float(V[r, c])
        if v == 0.0 or _is_repeating_99(v):
            continue
        s = _sig_digits_str(v)
        if len(s) < 7 or any(p in s for p in _REPEATING_RATIONAL_TAILS):
            continue
        items.append((int(r) + 1, int(c) + 1, v, s))

    if len(items) < 2:
        return

    # Bucket by (first_digit, last_digit) for fast O(1) filtering
    buckets = defaultdict(list)
    for idx, it in enumerate(items):
        buckets[(it[3][0], it[3][-1])].append(idx)

    pairs = []
    seen_strings = set()
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for p in range(len(idxs)):
            r1, c1, v1, s1 = items[idxs[p]]
            for q in range(p + 1, len(idxs)):
                r2, c2, v2, s2 = items[idxs[q]]
                if (r1, c1) == (r2, c2) or s1 == s2:
                    continue
                if _edit_dist_1_same_ends(s1, s2):
                    sk = (min(s1, s2), max(s1, s2))
                    if sk not in seen_strings:
                        seen_strings.add(sk)
                        pairs.append((r1, c1, v1, r2, c2, v2, len(s1)))

    if len(pairs) >= 2:
        emit(
            "digit_edit_replicate_clone",
            None,
            a=[sheet.name, "sheet", 1, 1, V.shape[0], sheet.name],
            n_pairs=len(pairs),
            n_cells=len(fin_coords),
            examples=[[r1, c1, v1, r2, c2, v2] for r1, c1, v1, r2, c2, v2, _ in pairs[:8]],
            asset_override=sheet.asset,
        )


# ---------------------------------------------------------------------------
# Rule 9: cross_column_tail_family (#10288 Fig. 6b UCP1 vs COXIV, Fig. 2e vs 2c)
# ---------------------------------------------------------------------------


def cross_column_tail_family(columns, emit):
    cands = [
        c
        for c in columns
        if c.eligible
        and 4 <= len(c.x) <= 200
        and not c.formula_rows.any()
        and not _AXIS_OR_MODEL_HDR.search(c.label)
    ]
    if len(cands) < 2:
        return

    # Map >=5-digit fractional tails (after 1st decimal) -> list of (col_idx, row_offset, value)
    tail_map = defaultdict(list)
    for ci, col in enumerate(cands):
        for off, v in enumerate(col.x):
            fv = float(v)
            if fv == 0.0 or _is_repeating_99(fv):
                continue
            frac = _frac_digits(fv)
            if len(frac) < 6 or any(p in frac for p in _REPEATING_RATIONAL_TAILS):
                continue
            tail = frac[1:]  # digits after the tenths place (>=5 digits -> survives integer & 0.1 shifts)
            if len(tail) >= 5 and len(set(tail)) >= 3:
                tail_map[tail].append((ci, off, fv))

    pair_matches = defaultdict(list)
    for tail, occs in tail_map.items():
        if len(occs) > 10:
            continue
        for p in range(len(occs)):
            ci, oi, vi = occs[p]
            for q in range(p + 1, len(occs)):
                cj, oj, vj = occs[q]
                if ci == cj:
                    continue
                d = vj - vi
                if abs(d) < 0.099 or abs(d * 10.0 - round(d * 10.0)) > 1e-6:
                    continue
                key = (min(ci, cj), max(ci, cj))
                pair_matches[key].append((tail, vi, vj, round(d, 4)))

    for (ci, cj), matches in pair_matches.items():
        uniq_tails = {m[0] for m in matches}
        if len(uniq_tails) < 3:
            continue
        a, b = cands[ci], cands[cj]
        if a.label and b.label and a.label.strip().lower() == b.label.strip().lower():
            continue
        emit(
            "cross_column_tail_family",
            a,
            b=b.ref,
            b_asset=b.sheet.asset,
            n_shared_tails=len(uniq_tails),
            examples=[[vi, vj, d] for _, vi, vj, d in matches[:8]],
        )


# ---------------------------------------------------------------------------
# Rule 10: grim_lattice_fracture (#9813 Fig. 2e col F, p ~ 8e-25)
# ---------------------------------------------------------------------------


def grim_lattice_fracture(columns, emit):
    for c in columns:
        x = c.x
        n = len(x)
        if n < 16 or c.formula_rows.any() or v10.is_axis(x) or _AXIS_OR_MODEL_HDR.search(c.label):
            continue
        max_dp = int(np.max(c.dec))
        if max_dp < 1 or max_dp > 3:
            continue
        q = v8._precision(x)
        if q > 0.35:
            continue
        tol = 0.5 * (10.0 ** (-max_dp)) + 1e-6
        non_int = np.abs(x - np.rint(x)) > tol
        if int(non_int.sum()) < 10:
            continue

        best_d = None
        best_share = 0.0
        best_on = None
        for d in (3, 4, 5, 6, 7, 8, 9, 10, 12):
            on = np.abs(x * d - np.rint(x * d)) <= tol * d
            # Require at least 8 genuinely fractional on-lattice hits
            if int((on & non_int).sum()) < 8:
                continue
            share = float(on.mean())
            if share > best_share:
                best_share = share
                best_d = d
                best_on = on

        if best_d is None or best_share < 0.60 or best_share >= 0.99:
            continue
        off = ~best_on
        # Find longest contiguous off-lattice run
        best_run = None
        for l, r in v10.runs(off):
            length = int(r - l)
            if length >= 4 and (best_run is None or length > best_run[0]):
                best_run = (length, int(l), int(r))
        if best_run is None:
            continue
        run_len, rl, rr = best_run
        # Probability of observing a contiguous off-lattice block of length run_len given overall off-lattice rate
        # Compare prefix/rest on-lattice rate against off-lattice block
        other_mask = np.ones(n, dtype=bool)
        other_mask[rl:rr] = False
        other_off_rate = float(off[other_mask].mean())
        if other_off_rate >= 0.15:
            continue
        # Chance a random value lands on k/d is ~2*tol*d; compute binomial p of prefix being on-lattice AND run off-lattice
        p_grid = min(0.95, 2.0 * tol * best_d)
        on_other = int(best_on[other_mask].sum())
        p_on = float(binom.sf(on_other - 1, int(other_mask.sum()), p_grid))
        p_off = float((1.0 - max(0.01, 1.0 - other_off_rate)) ** run_len) if other_off_rate > 0 else float(0.05 ** run_len)
        if p_on < 1e-6 and p_off < 1e-4:
            emit(
                "grim_lattice_fracture",
                c,
                lattice_denom=best_d,
                on_lattice_share=round(best_share, 4),
                off_run_len=run_len,
                off_run_rows=[int(c.start + rl), int(c.start + rr - 1)],
                off_examples=[float(v) for v in x[rl : min(rr, rl + 6)]],
                p_on_lattice=p_on,
            )


# ---------------------------------------------------------------------------
# Rule 11: small_block_cross_sheet_label_conflict (#10289 S9a/S9b, S9h/5h)
# ---------------------------------------------------------------------------


def _extract_label_tags(text: str) -> dict[str, set[str]]:
    t = text or ""
    return {
        "moi": {m.group(1) for m in _CONFLICT_MOI_RX.finditer(t)},
        "time": {f"{m.group(1)}{m.group(0)[-1].lower()}" for m in _CONFLICT_TIME_RX.finditer(t)},
        "cell": {m.group(1).lower().replace("-", "") for m in _CONFLICT_CELL_RX.finditer(t)},
        "sign": ({"minus"} if re.search(r"(?:^|[\s(])(?:-|−|mock|uninfected|ctrl|control|dmso)\b", t, re.I) else set())
        | ({"plus"} if re.search(r"(?:^|[\s(])(?:\+|infected|treated|sars|cov|stim)\b", t, re.I) else set()),
    }


def _labels_conflict(lbl_a: str, lbl_b: str) -> str | None:
    ta, tb = _extract_label_tags(lbl_a), _extract_label_tags(lbl_b)
    for field in ("moi", "cell", "time"):
        if ta[field] and tb[field] and ta[field].isdisjoint(tb[field]):
            return f"{field}:{sorted(ta[field])} vs {sorted(tb[field])}"
    if ta["sign"] and tb["sign"] and ta["sign"] != tb["sign"] and len(ta["sign"]) == 1 and len(tb["sign"]) == 1:
        return f"polarity:{sorted(ta['sign'])} vs {sorted(tb['sign'])}"
    return None


def small_block_cross_sheet_label_conflict(sheets, emit):
    K = 3
    if len(sheets) < 2:
        return
    win_index: dict[tuple, list[tuple]] = defaultdict(list)

    for si, sheet in enumerate(sheets):
        V = sheet.values
        H, W = V.shape
        if H * W > 40_000:
            continue
        # Scan row windows of length K=3
        for r in range(H):
            r1 = r + 1
            row_lbl = " ".join(sheet.text.get((r1, cc), "") for cc in (1, 2) if sheet.text.get((r1, cc), ""))
            for c0 in range(0, W - K + 1):
                win = V[r, c0 : c0 + K]
                if not np.isfinite(win).all():
                    continue
                if any((r1, c0 + j + 1) in sheet.formulas for j in range(K)):
                    continue
                sigs = [_sig_digits_str(float(v)) for v in win]
                if any(len(s) < 5 for s in sigs) or sum(len(s) for s in sigs) < 20:
                    continue
                if len(set(np.round(win, 9).tolist())) < 3:
                    continue
                if v10.is_low_denom_grid(win):
                    continue
                col_lbl = " | ".join(sheet.header_lines(r1, c0 + 1))
                ctx = f"{sheet.name} | {col_lbl} | {row_lbl}"
                key = tuple(np.round(win, 7).tolist())
                if len(win_index[key]) < 6:
                    win_index[key].append((si, r1, c0 + 1, ctx, [float(v) for v in win]))

    emitted_sheet_pairs = set()
    for key, occs in win_index.items():
        if len(occs) < 2:
            continue
        for p in range(len(occs)):
            si, ri, ci, ctx_i, vals_i = occs[p]
            for q in range(p + 1, len(occs)):
                sj, rj, cj, ctx_j, _ = occs[q]
                if si == sj:
                    continue
                sp = (min(si, sj), max(si, sj))
                if sp in emitted_sheet_pairs:
                    continue
                conflict = _labels_conflict(ctx_i, ctx_j)
                if conflict:
                    emitted_sheet_pairs.add(sp)
                    s_a, s_b = sheets[si], sheets[sj]
                    emit(
                        "small_block_cross_sheet_label_conflict",
                        None,
                        a=[s_a.name, "row_window", ri, ci, ci + K - 1, ctx_i[:120]],
                        b=[s_b.name, "row_window", rj, cj, cj + K - 1, ctx_j[:120]],
                        b_asset=s_b.asset,
                        conflict=conflict,
                        values=vals_i,
                        asset_override=s_a.asset,
                    )


# ---------------------------------------------------------------------------
# Paper orchestrator
# ---------------------------------------------------------------------------


class Paper:
    def __init__(self):
        self.sheets = []
        self.columns = []
        self.hits = defaultdict(list)
        self.keys = set()
        self.budget = [v10.PAPER_CELLS]
        self.current = ""

    def add(self, path: Path, asset: str):
        for sheet in v10.load(path, asset, self.budget):
            if v8.Paper.disclosed(sheet.name):
                continue
            self.sheets.append(sheet)
            cols = v10.columns_of(sheet)
            room = v10.MAX_COLUMNS - len(self.columns)
            if len(cols) > room:
                cols = cols[: max(room, 0)]
            self.columns.extend(cols)

    def emit(self, rule, segment, **evidence):
        asset_override = evidence.pop("asset_override", None)
        ref = evidence.pop("a", None) or (segment.ref if segment is not None else None)
        score = evidence.pop("score", 0.98)
        asset = asset_override or (segment.sheet.asset if segment is not None else self.current)
        key = (rule, asset, v10.json_key(ref), v10.json_key(evidence.get("b")))
        if key in self.keys:
            return
        self.keys.add(key)
        if len(self.hits[rule]) >= EMIT_CAP:
            return
        self.hits[rule].append(dict(rule=rule, module=MODULE, asset=asset, score=score, a=ref, **evidence))

    def run(self):
        emit = self.emit
        for sheet in self.sheets:
            self.current = sheet.asset
            blank_referencing_formula_replicate(sheet, emit)
            row_window_duplicate(sheet, emit)
            digit_edit_replicate_clone(sheet, emit)
        self.current = ""
        piecewise_linear_spectral_patch(self.sheets, self.columns, emit)
        y_clone_x_rescaled_parametric_curve(self.sheets, emit)
        row_stratified_keyboard_mashing(self.sheets, emit)
        lag_shifted_scaled_cycle_clone(self.sheets, emit)
        cross_sheet_affine_spectral_clone_graph(self.columns, emit)
        cross_column_tail_family(self.columns, emit)
        grim_lattice_fracture(self.columns, emit)
        small_block_cross_sheet_label_conflict(self.sheets, emit)
        return [v10.jsonable(h) for group in self.hits.values() for h in group]


def scan_paper(paths, *, disclosed=(), xml=()):
    paths = [Path(p) for p in paths]
    paper = Paper()
    seen = set()
    for path in paths:
        if path.name in disclosed:
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).digest()
        except OSError:
            continue
        if digest in seen:
            continue
        seen.add(digest)
        try:
            paper.add(path, path.name)
        except Exception as exc:
            LOG.warning("v15 skipped %s: %s", path.name, exc)
    return paper.run()


def scan(path):
    return scan_paper([path])
