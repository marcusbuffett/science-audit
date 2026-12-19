"""batch_v11 Cross-Modal Closure Forensics.

Two high-precision cross-modal consistency auditors targeting clinical trials,
oncology papers, and biomedical studies:

1. ``cross_modal_km_closure`` (Kaplan-Meier Vector Curve + Number-at-Risk +
   Reported HR / Events / Log-Rank Closure):
   - Extracts calibrated Kaplan-Meier step polylines (R^2 >= 0.999 on both
     axes) and embedded "Number at risk" / "No. at risk" tables directly from
     PDF pages via PyMuPDF vector drawings and positioned text blocks.
   - Runs four airtight mathematical closure checks:
     (a) Risk-set monotonicity violation: n(t_{k+1}) > n(t_k) without delayed
         entry / landmarking / left-truncation documented in caption/text.
     (b) KM step vs. number-at-risk / stated events / Table 1 N impossibility:
         - Interval drop implies strictly more events than n(t_k) - n(t_{k+1})
           (since S(t_{k+1})/S(t_k) >= n(t_{k+1})/n(t_k) holds under *all*
           censoring patterns).
         - Curve minimum implied total events exceeds stated total deaths/events.
         - n_at_risk(t=0) exceeds Table 1 / stated arm N by > 5% (and >= 3).
     (c) KM curve direction vs. reported Hazard Ratio inversion:
         Curve A stays strictly above Curve B (higher survival, median A > B
         by > 15%), yet explicit HR(A vs B) contradicts both curve ordering and
         Guyot-reconstructed HR direction.
     (d) Guyot (2012) reconstructed log-rank p-value extreme contradiction:
         Printed p < 0.01 vs reconstructed p >= 0.20, or printed p > 0.20 vs
         reconstructed p < 0.001 (verified under curve-arm permutations).

2. ``cross_modal_consort_table_closure`` (CONSORT Flow / Abstract-Methods
   Cohort N vs. Downstream Tables):
   - Extracts randomized/enrolled/analyzed cohort sizes from JATS XML
     (Abstract + Methods + Tables) and PDF CONSORT flow-diagram boxes.
   - Flags only stark, unexplained cohort-count contradictions:
     (a) Baseline Table 1 arm n exceeds stated randomized/enrolled N.
     (b) Downstream efficacy Table 2/3 arm n exceeds Table 1 baseline n
         without documented crossover/extension/expansion.
     (c) CONSORT flow-diagram box arithmetic failure (Assessed - Excluded !=
         Randomized, Randomized != sum(Allocated), Analyzed > Allocated, or
         Allocated - ExcludedFromAnalysis != Analyzed by >= 3 patients,
         respecting multi-stage screening and ITT analysis).
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from defusedxml import ElementTree as ET
from scipy import stats as scipy_stats

from ._pdf_safe import MAX_PDF_PAGES, disable_struct_tree, page_stream_safe, shrink_store

V11_RULES = {
    "cross_modal_km_closure",
    "cross_modal_consort_table_closure",
}

SCANNER_KM = "batch_v11/cross_modal_km_closure"
SCANNER_CONSORT = "batch_v11/cross_modal_consort_table_closure"

DASHES = str.maketrans({c: "-" for c in "\u2212\u2013\u2014\u2010\u2011"})
MIDDOT_DEC = re.compile(r"(?<=\d)\u00b7(?=\d)")
GROUPED_INT = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")
NUM_TOKEN = r"(?:\d+(?:\.\d+)?|\.\d+)"
# Matches standard US/UK comma-grouped ("21,977"), Lancet/SI space-grouped >=10,000 ("21 977", "14 964"), or plain digits
INT_TOKEN = r"\d{1,3}(?:,\d{3})+|\d{2,3} \d{3}(?: \d{3})*|\d+"

# Guard regexes to suppress benign / non-comparable contexts
DELAYED_ENTRY_RX = re.compile(
    r"\b(?:delayed\s+entry|left[- ]truncat\w*|landmark\w*|time[- ]dependent|"
    r"time[- ]varying|dynamic\s+risk|immortal\s+time|switch(?:ed|ing)|"
    r"cross(?:ed)?[- ]?over|multi[- ]?state|entering\s+(?:the\s+)?risk\s+set|"
    r"late\s+entry|staggered\s+entry)\b",
    re.IGNORECASE,
)

NON_UNSTRATIFIED_P_RX = re.compile(
    r"\b(?:stratif\w*|weighted|fleming[- ]harrington|tarone[- ]ware|peto|"
    r"gehan|breslow|wilcoxon|rmst|restricted\s+mean|landmark|adjusted|"
    r"multivari\w*|cox\s+regression|interaction|trend|non[- ]inferiority|"
    r"one[- ]sided|equivalence|fine[- ]gray|gray'?s?\s+test|competing\s+risk)\b",
    re.IGNORECASE,
)

CUMULATIVE_INCIDENCE_RX = re.compile(
    r"\b(?:cumulative\s+(?:incidence|mortality|risk|event|failure|death|relapse|hazard)|"
    r"incidence\s*\(%\)|1\s*-\s*(?:survival|km)|event\s+rate|probability\s+of\s+(?:death|event|relapse|progression))\b",
    re.IGNORECASE,
)

SUBGROUP_KM_RX = re.compile(
    r"\b(?:subgroup|sub[- ]?cohort|landmark|per[- ]protocol|biomarker|"
    r"evaluab\w+|responders?|post[- ]hoc|exploratory|sensitivity\s+analys|"
    r"validation\s+cohort|external\s+cohort|discovery\s+cohort|pooled|meta[- ]?analy|"
    r"eyes?|lesions?|tumou?rs?|knees?|teeth|joints?|vessels?|stents?|grafts?|"
    r"ears?|limbs?|fractures?|biops(?:y|ies)|specimens?|samples?)\b",
    re.IGNORECASE,
)

RISK_HEADER_RX = re.compile(
    r"(?:no\.?|number|patients?|subjects?|participants?)\s+at\s+risk\b|^at\s+risk\b",
    re.IGNORECASE,
)

NON_RISK_ROW_RX = re.compile(
    r"\b(?:censor\w*|events?|deaths?|cumulative|failed|failures?|relaps\w*|"
    r"progress\w*|p[- ]?value|hazard|ratio|median|%|percent|ci|95%|"
    r"survival|rate|se|sd|iqr|time|months?|years?|days?|weeks?)\b",
    re.IGNORECASE,
)

CROSSOVER_EXPANSION_RX = re.compile(
    r"\b(?:cross(?:ed)?[- ]?over|switch(?:ed|ing)|open[- ]label\s+extension|"
    r"extension\s+(?:phase|period|study|cohort)|expansion\s+cohort|"
    r"dose[- ]expansion|pooled|combined\s+analys|meta[- ]?analy|"
    r"historical\s+control|external\s+control|healthy\s+control|"
    r"additional\s+(?:patients|cohort|participants|subjects)|"
    r"safety\s+(?:population|set|cohort|analys)|as[- ]treated|"
    r"multi[- ]?center\s+registry|re[- ]?randomi[sz]\w*|second\s+randomi[sz]\w*|"
    r"events?|episodes?|cycles?|visits?|admissions?|hospitali[sz]ations?|"
    r"lesions?|eyes?|tumou?rs?|specimens?|samples?|biops(?:y|ies)|"
    r"assessments?|measurements?|person[- ]?years?|pregnanc(?:y|ies)|births?)\b",
    re.IGNORECASE,
)

MULTI_REASON_RX = re.compile(
    r"\b(?:more\s+than\s+one\s+reason|multiple\s+reasons?|not\s+mutually\s+exclusive|"
    r"could\s+(?:have|meet)\s+more\s+than\s+one|may\s+have\s+more\s+than\s+one|"
    r"overlapping\s+reasons?|categories\s+are\s+not\s+mutually\s+exclusive)\b",
    re.IGNORECASE,
)

ITT_LABEL_RX = re.compile(
    r"\b(?:itt|intention[- ]to[- ]treat|intent[- ]to[- ]treat|full\s+analysis\s+set|fas)\b",
    re.IGNORECASE,
)

NON_TRIAL_RX = re.compile(
    r"\b(?:meta[- ]?analy\w*|systematic\s+review|pooled\s+analys\w*|"
    r"umbrella\s+review|network\s+meta)\b",
    re.IGNORECASE,
)

PEOPLE_NOUN = (
    r"(?:patients?|participants?|subjects?|individuals?|adults?|children|"
    r"women|men|cases|infants?|neonates?|elderly|persons?|people|volunteers?)"
)


def _norm_text(text: str) -> str:
    if not text:
        return ""
    s = MIDDOT_DEC.sub(".", text.translate(DASHES))
    s = s.replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    return " ".join(s.split())


def _parse_int_token(tok: str) -> int | None:
    s = _norm_text(tok).strip("()[]*,;: ")
    if not s:
        return None
    s = s.replace(",", "").replace(" ", "")
    if re.fullmatch(r"\d+", s):
        return int(s)
    return None


def _parse_float_token(tok: str) -> float | None:
    s = _norm_text(tok).strip("()[]*,;:% ")
    if not s:
        return None
    s = s.replace(",", "")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return float(s)
    return None


def _norm_arm_name(name: str) -> str:
    s = _norm_text(name).lower()
    s = re.sub(r"\(\s*n\s*=\s*[\d,]+\s*\)", "", s)
    s = re.sub(r"\bn\s*=\s*[\d,]+\b", "", s)
    s = re.sub(r"\b(?:group|arm|cohort|patients?|participants?|subjects?)\b", "", s)
    s = re.sub(r"[^a-z0-9+/\- ]+", " ", s)
    return " ".join(s.split())


def _arm_similarity(a: str, b: str) -> float:
    na, nb = _norm_arm_name(a), _norm_arm_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter = min(len(na), len(nb))
        longer = max(len(na), len(nb))
        if shorter >= 4 and shorter / longer >= 0.45:
            return 0.85
    ta = {t for t in na.split() if len(t) >= 2}
    tb = {t for t in nb.split() if len(t) >= 2}
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def _fingerprint(payload: dict[str, Any]) -> str:
    import json

    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# PART 1: GUYOT (2012) IPD RECONSTRUCTION & EXACT LOG-RANK TEST
# =============================================================================


def evaluate_step_curve(
    points: list[tuple[float, float]], t: float
) -> float:
    """Right-continuous evaluation of a KM step curve at time t."""
    if not points:
        return 1.0
    if t < points[0][0]:
        return points[0][1]
    val = points[0][1]
    for pt_t, pt_s in points:
        if pt_t <= t + 1e-9:
            val = pt_s
        else:
            break
    return val


def median_survival(points: list[tuple[float, float]]) -> float | None:
    """Return median survival time (first t where S(t) <= 0.5), or None."""
    if not points:
        return None
    for t, s in points:
        if s <= 0.5 + 1e-6:
            return float(t)
    return None


def rmst(points: list[tuple[float, float]], tau: float) -> float:
    """Restricted mean survival time (area under step curve on [0, tau])."""
    if not points or tau <= 0:
        return 0.0
    # Build sorted step changes on [0, tau]
    pts = [(0.0, points[0][1])]
    for t, s in points:
        if 0.0 <= t <= tau:
            pts.append((t, s))
    pts.append((tau, evaluate_step_curve(points, tau)))
    area = 0.0
    for i in range(len(pts) - 1):
        dt = pts[i + 1][0] - pts[i][0]
        if dt > 0:
            area += dt * pts[i][1]
    return float(area)


def reconstruct_ipd_guyot(
    curve_points: list[tuple[float, float]],
    risk_times: list[float],
    n_risk: list[int],
    tot_events: int | None = None,
) -> dict[str, Any]:
    """Reconstruct approximate IPD via Guyot et al. (2012) BMC Med Res Methodol.

    Parameters
    ----------
    curve_points : list of (t, S) step-curve coordinates, sorted by t with S in [0, 1].
    risk_times : sorted timepoints from the Number-at-Risk table.
    n_risk : integer numbers at risk corresponding to risk_times.
    tot_events : optional known total events in the arm.

    Returns
    -------
    dict with keys:
      - ipd: list of (time, event) tuples (event=1 event, 0 censored)
      - total_events: int
      - total_censored: int
      - mae: float (mean absolute error between reconstructed KM and digitized curve)
      - recon_curve: list of (t, S_hat)
    """
    if len(risk_times) < 2 or len(risk_times) != len(n_risk) or n_risk[0] <= 0:
        return {"ipd": [], "total_events": 0, "total_censored": 0, "mae": 1.0, "recon_curve": []}

    # Build a clean monotonic grid containing all risk_times plus distinct drop times
    grid_t_set: set[float] = set()
    for rt in risk_times:
        grid_t_set.add(round(float(rt), 6))
    t_max = max(float(risk_times[-1]), max(t for t, _ in curve_points))
    for t, _ in curve_points:
        if t >= risk_times[0] - 1e-6:
            grid_t_set.add(round(float(t), 6))
    grid_t = sorted(grid_t_set)
    # Enforce monotonically non-increasing survival on the grid
    raw_s = [min(1.0, max(0.0, evaluate_step_curve(curve_points, t))) for t in grid_t]
    grid_s: list[float] = []
    cur_s = 1.0
    for s in raw_s:
        cur_s = min(cur_s, s)
        grid_s.append(cur_s)
    if grid_t[0] <= 1e-6 and grid_s[0] > 0.98:
        grid_s[0] = 1.0

    # Map each risk_time to its index in grid_t
    risk_idx: list[int] = []
    for rt in risk_times:
        rt_r = round(float(rt), 6)
        idx = min(range(len(grid_t)), key=lambda i: abs(grid_t[i] - rt_r))
        risk_idx.append(idx)

    n_grid = len(grid_t)
    d_arr = [0] * n_grid
    c_arr = [0] * n_grid
    s_hat = [1.0] * n_grid
    s_hat[0] = grid_s[0]
    n_hat_end = int(n_risk[0])

    n_intervals = len(risk_times) - 1
    interval_censor_rates: list[float] = []

    for k in range(n_intervals):
        lo = risk_idx[k]
        hi = risk_idx[k + 1]
        if hi <= lo:
            continue
        n_start = int(n_risk[k])
        n_target = int(n_risk[k + 1])
        s_start = max(s_hat[lo], 1e-9)
        s_end = grid_s[hi]

        # Guyot initial estimate of censorings in interval [lo, hi)
        n_cens = round(n_start * (s_end / s_start) - n_target)
        n_cens = max(0, min(n_start - n_target, n_cens))

        # Sub-interval durations for proportional censoring placement
        span = max(grid_t[hi] - grid_t[lo], 1e-9)
        sub_indices = list(range(lo, hi))
        sub_weights = [max(grid_t[j + 1] - grid_t[j], 1e-9) / span for j in sub_indices]

        best_state = None
        best_err = 10**9

        for _ in range(30):
            # Distribute n_cens censorings across sub-intervals proportionally to dt
            c_sub = [0] * len(sub_indices)
            if n_cens > 0 and sub_indices:
                cum_w = np.cumsum(sub_weights)
                for m in range(1, n_cens + 1):
                    u = m / (n_cens + 1.0)
                    pos = int(np.searchsorted(cum_w, u, side="left"))
                    pos = min(pos, len(sub_indices) - 1)
                    c_sub[pos] += 1

            n_cur = n_start
            s_cur = s_hat[lo]
            d_sub = [0] * len(sub_indices)
            s_sub = [s_cur] * (len(sub_indices) + 1)

            for idx_pos, j in enumerate(sub_indices):
                # Events at j+1
                target_s = grid_s[j + 1]
                if n_cur > 0 and s_cur > 1e-9 and target_s < s_cur:
                    d_j = int(round(n_cur * (1.0 - target_s / s_cur)))
                    d_j = max(0, min(n_cur, d_j))
                else:
                    d_j = 0
                d_sub[idx_pos] = d_j
                if n_cur > 0:
                    s_cur = s_cur * (1.0 - d_j / n_cur)
                s_sub[idx_pos + 1] = s_cur
                c_j = min(c_sub[idx_pos], max(0, n_cur - d_j))
                c_sub[idx_pos] = c_j
                n_cur = max(0, n_cur - d_j - c_j)

            err = n_cur - n_target
            if abs(err) < best_err:
                best_err = abs(err)
                best_state = (list(d_sub), list(c_sub), list(s_sub), n_cur)
            if err == 0:
                break
            next_cens = max(0, min(n_start, n_cens + err))
            if next_cens == n_cens:
                break
            n_cens = next_cens

        if best_state is not None:
            d_sub, c_sub, s_sub, n_cur = best_state
            for idx_pos, j in enumerate(sub_indices):
                d_arr[j + 1] = d_sub[idx_pos]
                c_arr[j + 1] = c_sub[idx_pos]
                s_hat[j + 1] = s_sub[idx_pos + 1]
            n_hat_end = n_cur
            if n_start > 0 and span > 0:
                interval_censor_rates.append(sum(c_sub) / (n_start * span))

    # Tail past last risk timepoint (if curve extends beyond risk_times[-1])
    last_lo = risk_idx[-1]
    n_cur = int(n_risk[-1])
    s_cur = s_hat[last_lo]
    if last_lo < n_grid - 1 and n_cur > 0:
        avg_rate = float(np.median(interval_censor_rates)) if interval_censor_rates else 0.0
        for j in range(last_lo, n_grid - 1):
            dt = max(grid_t[j + 1] - grid_t[j], 0.0)
            target_s = grid_s[j + 1]
            if n_cur > 0 and s_cur > 1e-9 and target_s < s_cur:
                d_j = int(round(n_cur * (1.0 - target_s / s_cur)))
                d_j = max(0, min(n_cur, d_j))
            else:
                d_j = 0
            d_arr[j + 1] = d_j
            if n_cur > 0:
                s_cur = s_cur * (1.0 - d_j / n_cur)
            s_hat[j + 1] = s_cur
            est_c = int(round(max(0, n_cur - d_j) * min(0.5, avg_rate * dt)))
            c_j = min(est_c, max(0, n_cur - d_j))
            c_arr[j + 1] = c_j
            n_cur = max(0, n_cur - d_j - c_j)

    # All remaining individuals at risk at end of follow-up are right-censored at t_max
    if n_cur > 0:
        c_arr[-1] += n_cur

    ipd: list[tuple[float, int]] = []
    for j in range(n_grid):
        t_j = grid_t[j]
        for _ in range(d_arr[j]):
            ipd.append((t_j, 1))
        # Place interval censorings slightly before t_j (midpoint of interval)
        t_c = 0.5 * (grid_t[j - 1] + t_j) if j > 0 and j < n_grid - 1 else t_j
        for _ in range(c_arr[j]):
            ipd.append((t_c, 0))

    # Recompute exact KM from reconstructed IPD to measure reconstruction fidelity
    mae = float(np.mean([abs(a - b) for a, b in zip(s_hat, grid_s)])) if grid_s else 1.0
    recon_curve = list(zip(grid_t, s_hat))
    return {
        "ipd": ipd,
        "total_events": int(sum(d_arr)),
        "total_censored": int(sum(c_arr)),
        "mae": round(mae, 5),
        "recon_curve": recon_curve,
    }


def logrank_test(
    ipd_a: list[tuple[float, int]], ipd_b: list[tuple[float, int]]
) -> dict[str, float]:
    """Exact Mantel-Haenszel two-sided log-rank test between two IPD arms.

    Returns chi2, p_value, o_a, e_a, o_b, e_b, variance, hr_a_vs_b (O/E ratio),
    and peto_hr_a_vs_b = exp((O_a - E_a) / V).
    """
    if not ipd_a or not ipd_b:
        return {
            "chi2": 0.0,
            "p_value": 1.0,
            "o_a": 0.0,
            "e_a": 0.0,
            "o_b": 0.0,
            "e_b": 0.0,
            "variance": 0.0,
            "hr_a_vs_b": 1.0,
            "peto_hr_a_vs_b": 1.0,
        }

    times_a = np.array([t for t, _ in ipd_a], dtype=float)
    events_a = np.array([e for _, e in ipd_a], dtype=int)
    times_b = np.array([t for t, _ in ipd_b], dtype=float)
    events_b = np.array([e for _, e in ipd_b], dtype=int)

    event_times = np.unique(
        np.concatenate([times_a[events_a == 1], times_b[events_b == 1]])
    )

    o_a = 0.0
    e_a = 0.0
    o_b = 0.0
    e_b = 0.0
    var = 0.0

    for t in event_times:
        n_a = int(np.sum(times_a >= t - 1e-12))
        n_b = int(np.sum(times_b >= t - 1e-12))
        n_tot = n_a + n_b
        if n_tot <= 1:
            continue
        d_a = int(np.sum((np.abs(times_a - t) <= 1e-12) & (events_a == 1)))
        d_b = int(np.sum((np.abs(times_b - t) <= 1e-12) & (events_b == 1)))
        d_tot = d_a + d_b
        if d_tot <= 0:
            continue
        exp_a = d_tot * (n_a / n_tot)
        v_t = (n_a * n_b * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1))
        o_a += d_a
        e_a += exp_a
        o_b += d_b
        e_b += d_tot - exp_a
        var += v_t

    if var <= 1e-12:
        return {
            "chi2": 0.0,
            "p_value": 1.0,
            "o_a": o_a,
            "e_a": e_a,
            "o_b": o_b,
            "e_b": e_b,
            "variance": 0.0,
            "hr_a_vs_b": 1.0,
            "peto_hr_a_vs_b": 1.0,
        }

    chi2 = float(((o_a - e_a) ** 2) / var)
    p_val = float(scipy_stats.chi2.sf(chi2, df=1))
    if e_a > 0 and e_b > 0 and o_b > 0:
        hr_oe = float((o_a / e_a) / (o_b / e_b))
    else:
        hr_oe = float("nan")
    peto_hr = float(math.exp(max(-10.0, min(10.0, (o_a - e_a) / var))))
    return {
        "chi2": round(chi2, 4),
        "p_value": p_val,
        "o_a": round(o_a, 2),
        "e_a": round(e_a, 2),
        "o_b": round(o_b, 2),
        "e_b": round(e_b, 2),
        "variance": round(var, 4),
        "hr_a_vs_b": round(hr_oe, 4) if math.isfinite(hr_oe) else None,
        "peto_hr_a_vs_b": round(peto_hr, 4),
    }


# =============================================================================
# PART 2: PDF KAPLAN-MEIER VECTOR CURVE + NUMBER-AT-RISK EXTRACTOR
# =============================================================================


@dataclass
class AxisCalibration:
    slope: float
    intercept: float
    r2: float
    ticks: list[tuple[float, float]]  # (pdf_coord, data_val)
    scale_max: float = 1.0  # 1.0 or 100.0 for y-axis

    def to_data(self, coord: float) -> float:
        return self.slope * coord + self.intercept


@dataclass
class ExtractedCurve:
    color: tuple[float, float, float]
    dashed: bool
    points: list[tuple[float, float]]  # (time, S in [0, 1])
    raw_n_segments: int
    n_drops: int
    label: str = ""
    is_ascending: bool = False


@dataclass
class RiskRow:
    arm_label: str
    counts: list[int]  # aligned to panel risk_times
    times: list[float]
    y_pdf: float
    raw_line: str


@dataclass
class KMPanel:
    page_num: int
    plot_rect: tuple[float, float, float, float]  # x0, y0, x1, y1
    x_cal: AxisCalibration
    y_cal: AxisCalibration
    curves: list[ExtractedCurve] = field(default_factory=list)
    risk_rows: list[RiskRow] = field(default_factory=list)
    panel_text: str = ""
    caption_text: str = ""
    is_cumulative_incidence: bool = False


def _fit_linear_r2(xs: list[float], ys: list[float]) -> tuple[float, float, float] | None:
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if np.std(x) < 1e-6 or np.std(y) < 1e-9:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope), float(intercept), float(r2)


def _color_key(col: Any) -> tuple[float, float, float]:
    if not col:
        return (0.0, 0.0, 0.0)
    if isinstance(col, (int, float)):
        v = round(float(col), 2)
        return (v, v, v)
    vals = [round(float(c), 2) for c in col]
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    if len(vals) >= 3:
        return (vals[0], vals[1], vals[2])
    return (0.0, 0.0, 0.0)


def _is_dashed(d: dict[str, Any]) -> bool:
    dashes = d.get("dashes")
    if not dashes:
        return False
    s = str(dashes).strip()
    return bool(s and s not in ("[] 0", "[] 0.0", "None"))


def _get_page_spans(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Extract positioned text tokens/spans from a PDF page."""
    spans: list[dict[str, Any]] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text = _norm_text("".join(s.get("text", "") for s in line.get("spans", [])))
            if not line_text:
                continue
            bbox = line["bbox"]
            spans.append(
                {
                    "text": line_text,
                    "x0": float(bbox[0]),
                    "y0": float(bbox[1]),
                    "x1": float(bbox[2]),
                    "y1": float(bbox[3]),
                    "xc": 0.5 * (bbox[0] + bbox[2]),
                    "yc": 0.5 * (bbox[1] + bbox[3]),
                    "kind": "line",
                }
            )
    return spans


def _get_page_words(page: pymupdf.Page) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for x0, y0, x1, y1, text, block_no, line_no, word_no in page.get_text("words"):
        t = _norm_text(text)
        if not t:
            continue
        words.append(
            {
                "text": t,
                "x0": float(x0),
                "y0": float(y0),
                "x1": float(x1),
                "y1": float(y1),
                "xc": 0.5 * (x0 + x1),
                "yc": 0.5 * (y0 + y1),
                "block": block_no,
                "line": line_no,
            }
        )
    return words


def _extract_orthogonal_segments(
    drawings: list[dict[str, Any]],
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Return (vertical_segments, horizontal_segments) as (x0, y0, x1, y1)."""
    verts: list[tuple[float, float, float, float]] = []
    horzs: list[tuple[float, float, float, float]] = []
    for d in drawings:
        if d.get("color") is None and d.get("fill") is None:
            continue
        for item in d.get("items", []):
            op = item[0]
            if op == "l":
                p1, p2 = item[1], item[2]
                dx = abs(p2.x - p1.x)
                dy = abs(p2.y - p1.y)
                if dx <= 1.2 and dy >= 45.0:
                    verts.append((0.5 * (p1.x + p2.x), min(p1.y, p2.y), 0.5 * (p1.x + p2.x), max(p1.y, p2.y)))
                elif dy <= 1.2 and dx >= 60.0:
                    horzs.append((min(p1.x, p2.x), 0.5 * (p1.y + p2.y), max(p1.x, p2.x), 0.5 * (p1.y + p2.y)))
            elif op == "re":
                r = item[1]
                # Thin rule drawn as filled rectangle, or full plot box
                if r.width <= 2.0 and r.height >= 45.0:
                    xc = 0.5 * (r.x0 + r.x1)
                    verts.append((xc, r.y0, xc, r.y1))
                elif r.height <= 2.0 and r.width >= 60.0:
                    yc = 0.5 * (r.y0 + r.y1)
                    horzs.append((r.x0, yc, r.x1, yc))
                elif d.get("color") is not None and r.width >= 60.0 and r.height >= 45.0:
                    # Framed plot box: left and bottom edges act as axes
                    verts.append((r.x0, r.y0, r.x0, r.y1))
                    horzs.append((r.x0, r.y1, r.x1, r.y1))
    return verts, horzs


def _find_axis_boxes(
    drawings: list[dict[str, Any]],
) -> list[tuple[float, float, float, float]]:
    """Find candidate L-shaped (y-axis, x-axis) plot bounding boxes."""
    verts, horzs = _extract_orthogonal_segments(drawings)
    candidates: list[tuple[float, float, float, float]] = []
    for vx, vy0, _, vy1 in verts:
        for hx0, hy, hx1, _ in horzs:
            # Corner meeting: left end of x-axis near bottom of y-axis
            if abs(vx - hx0) <= 10.0 and abs(vy1 - hy) <= 10.0:
                if (hx1 - vx) >= 60.0 and (hy - vy0) >= 45.0:
                    candidates.append((min(vx, hx0), vy0, hx1, max(vy1, hy)))
    # Deduplicate only near-identical boxes (IoU > 0.80), never letting an outer
    # figure border box swallow the true inner KM axes!
    candidates.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    unique: list[tuple[float, float, float, float]] = []
    for c in candidates:
        dup = False
        for u in unique:
            ix0 = max(c[0], u[0])
            iy0 = max(c[1], u[1])
            ix1 = min(c[2], u[2])
            iy1 = min(c[3], u[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                area_c = (c[2] - c[0]) * (c[3] - c[1])
                area_u = (u[2] - u[0]) * (u[3] - u[1])
                iou = inter / (area_c + area_u - inter)
                if iou > 0.80:
                    dup = True
                    break
        if not dup:
            unique.append(c)
    return unique


def _calibrate_y_axis(
    words: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    min_r2: float = 0.999,
) -> AxisCalibration | None:
    x0, y0, x1, y1 = plot_rect
    # Look for numeric tick labels immediately left of x0 within vertical span
    cand: list[tuple[float, float, float]] = []  # (yc, val, x1_dist)
    for w in words:
        if x0 - 45.0 <= w["x1"] <= x0 + 4.0 and y0 - 12.0 <= w["yc"] <= y1 + 12.0:
            v = _parse_float_token(w["text"])
            if v is not None and 0.0 <= v <= 100.0 + 1e-6:
                cand.append((w["yc"], v, abs(x0 - w["x1"])))

    if len(cand) < 3:
        return None

    # Group by similar right-edge alignment (tick labels align right near the y-axis)
    # Pick the largest monotonic subset with increasing val as yc decreases
    cand.sort(key=lambda t: t[0])  # top to bottom (yc increasing => val decreasing)
    # Filter duplicates at same y (prefer closest to x0)
    by_y: list[tuple[float, float, float]] = []
    for yc, v, dist in cand:
        if by_y and abs(yc - by_y[-1][0]) < 4.5:
            if dist < by_y[-1][2]:
                by_y[-1] = (yc, v, dist)
        else:
            by_y.append((yc, v, dist))

    # Try keeping only the right-aligned tick column if extra stray numbers exist
    if len(by_y) >= 3:
        dists = sorted(d for _, _, d in by_y)
        med_d = dists[len(dists) // 2]
        aligned = [(yc, v) for yc, v, d in by_y if abs(d - med_d) <= 12.0]
        if len(aligned) >= 3:
            pts = aligned
        else:
            pts = [(yc, v) for yc, v, _ in by_y]
    else:
        return None

    # Find longest strictly decreasing sequence in value (as yc increases downward)
    best_seq: list[tuple[float, float]] = []
    n = len(pts)
    dp: list[list[tuple[float, float]]] = [[pts[i]] for i in range(n)]
    for i in range(n):
        for j in range(i):
            if pts[j][1] > pts[i][1] + 1e-6 and len(dp[j]) + 1 > len(dp[i]):
                dp[i] = dp[j] + [pts[i]]
        if len(dp[i]) > len(best_seq):
            best_seq = dp[i]

    if len(best_seq) < 3:
        return None

    max_v = max(v for _, v in best_seq)
    min_v = min(v for _, v in best_seq)
    # Must look like a probability [0, 1] or percentage [0, 100] survival axis
    if max_v <= 1.05 and max_v >= 0.4 and min_v >= -0.05:
        scale_max = 1.0
    elif max_v <= 105.0 and max_v >= 40.0 and min_v >= -1.0:
        scale_max = 100.0
    else:
        return None

    ys_pdf = [yc for yc, _ in best_seq]
    vals_norm = [v / scale_max for _, v in best_seq]
    fit = _fit_linear_r2(ys_pdf, vals_norm)
    if fit is None:
        return None
    slope, intercept, r2 = fit
    if slope >= 0 or r2 < min_r2:
        return None
    return AxisCalibration(
        slope=slope,
        intercept=intercept,
        r2=r2,
        ticks=[(yc, v / scale_max) for yc, v in best_seq],
        scale_max=scale_max,
    )


def _calibrate_x_axis(
    words: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    min_r2: float = 0.999,
) -> AxisCalibration | None:
    x0, y0, x1, y1 = plot_rect
    # Look for numeric tick labels immediately below y1
    cand: list[dict[str, Any]] = []
    for w in words:
        if x0 - 14.0 <= w["xc"] <= x1 + 16.0 and y1 - 2.0 <= w["y0"] <= y1 + 26.0:
            v = _parse_float_token(w["text"])
            if v is not None and v >= 0.0:
                cand.append({"xc": w["xc"], "yc": w["yc"], "val": v})

    if len(cand) < 3:
        return None

    # Cluster by y-baseline (pick the row closest to y1 with >= 3 strictly increasing ticks)
    cand.sort(key=lambda c: c["yc"])
    rows: list[list[dict[str, Any]]] = []
    for c in cand:
        if rows and abs(c["yc"] - rows[-1][0]["yc"]) <= 4.5:
            rows[-1].append(c)
        else:
            rows.append([c])

    best_cal: AxisCalibration | None = None
    for row in rows:
        row.sort(key=lambda c: c["xc"])
        # Require strictly increasing values left-to-right
        seq: list[tuple[float, float]] = []
        for c in row:
            if not seq or (c["xc"] > seq[-1][0] + 4.0 and c["val"] > seq[-1][1] + 1e-6):
                seq.append((c["xc"], c["val"]))
        if len(seq) < 3:
            continue
        xs_pdf = [xc for xc, _ in seq]
        vals = [v for _, v in seq]
        fit = _fit_linear_r2(xs_pdf, vals)
        if fit is None:
            continue
        slope, intercept, r2 = fit
        if slope > 0 and r2 >= min_r2:
            # Prefer row closest to y1 (first valid row)
            best_cal = AxisCalibration(
                slope=slope, intercept=intercept, r2=r2, ticks=seq, scale_max=1.0
            )
            break

    return best_cal


def _extract_step_curves_in_panel(
    drawings: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    x_cal: AxisCalibration,
    y_cal: AxisCalibration,
) -> list[ExtractedCurve]:
    """Extract vector KM step polylines inside a calibrated plot rectangle."""
    px0, py0, px1, py1 = plot_rect
    pad = 6.0

    # Collect multi-segment stroked paths AND single-segment fragments (for stitching)
    raw_polylines: list[tuple[tuple[float, float, float], bool, list[tuple[float, float]], int]] = []
    fragments_by_style: dict[
        tuple[tuple[float, float, float], bool], list[tuple[tuple[float, float], tuple[float, float]]]
    ] = {}

    for d in drawings:
        # Ignore filled-only shapes (CI ribbons, legend squares, bars)
        if d.get("color") is None:
            continue
        if d.get("fill") is not None:
            continue
        r = d["rect"]
        # Must lie predominantly inside the plot area
        if r.x1 < px0 - pad or r.x0 > px1 + pad or r.y1 < py0 - pad or r.y0 > py1 + pad:
            continue
        # Exclude axes themselves (lines sitting right on x0 or y1)
        if r.width <= 1.5 and abs(r.x0 - px0) <= 2.5:
            continue
        if r.height <= 1.5 and abs(r.y0 - py1) <= 2.5:
            continue

        line_items = [it for it in d.get("items", []) if it[0] == "l"]
        if not line_items:
            continue
        col = _color_key(d.get("color"))
        dashed = _is_dashed(d)

        if len(line_items) >= 4:
            # Strip a trailing closePath diagonal returning from end back to start
            if len(line_items) >= 5:
                first_p = line_items[0][1]
                last_p1, last_p2 = line_items[-1][1], line_items[-1][2]
                if (
                    math.hypot(last_p2.x - first_p.x, last_p2.y - first_p.y) <= 1.5
                    and abs(last_p2.x - last_p1.x) > 5.0
                    and abs(last_p2.y - last_p1.y) > 5.0
                ):
                    line_items = line_items[:-1]
            # Reconstruct ordered vertex sequence from connected segments
            pts: list[tuple[float, float]] = [
                (float(line_items[0][1].x), float(line_items[0][1].y)),
                (float(line_items[0][2].x), float(line_items[0][2].y)),
            ]
            ortho_count = 0
            for _, p1, p2 in line_items:
                if abs(p2.x - p1.x) <= 1.0 or abs(p2.y - p1.y) <= 1.0:
                    ortho_count += 1
            if ortho_count / len(line_items) < 0.75:
                continue
            for _, p1, p2 in line_items[1:]:
                p1t = (float(p1.x), float(p1.y))
                p2t = (float(p2.x), float(p2.y))
                if math.hypot(p1t[0] - pts[-1][0], p1t[1] - pts[-1][1]) > 1.5:
                    pts.append(p1t)
                pts.append(p2t)
            raw_polylines.append((col, dashed, pts, len(line_items)))
        else:
            # Potential fragmented step segments (skip tiny vertical censor ticks)
            for _, p1, p2 in line_items:
                dx = abs(p2.x - p1.x)
                dy = abs(p2.y - p1.y)
                if dx > 1.0 and dy > 1.0:
                    continue
                # Skip tiny isolated censor tick marks or axis ticks
                if dx <= 0.8 and dy <= 5.5:
                    continue
                if dy <= 0.8 and dx <= 1.5:
                    continue
                if px0 - 3 <= min(p1.x, p2.x) and max(p1.x, p2.x) <= px1 + 3:
                    if py0 - 3 <= min(p1.y, p2.y) and max(p1.y, p2.y) <= py1 + 3:
                        fragments_by_style.setdefault((col, dashed), []).append(
                            ((float(p1.x), float(p1.y)), (float(p2.x), float(p2.y)))
                        )

    # Stitch fragmented segments of matching style into polylines
    for (col, dashed), segs in fragments_by_style.items():
        if len(segs) < 5:
            continue
        # Order segments left-to-right and chain connected endpoints
        used = [False] * len(segs)
        # Orient each segment so p1.x <= p2.x (and if vertical, keep both orientations checkable)
        for start_idx in sorted(range(len(segs)), key=lambda i: min(segs[i][0][0], segs[i][1][0])):
            if used[start_idx]:
                continue
            a, b = segs[start_idx]
            if a[0] > b[0]:
                a, b = b, a
            chain = [a, b]
            used[start_idx] = True
            n_seg = 1
            while True:
                tail = chain[-1]
                best_j = None
                best_next = None
                best_dist = 1.6
                for j, (u, v) in enumerate(segs):
                    if used[j]:
                        continue
                    du = math.hypot(u[0] - tail[0], u[1] - tail[1])
                    dv = math.hypot(v[0] - tail[0], v[1] - tail[1])
                    if du < best_dist and v[0] >= tail[0] - 0.8:
                        best_dist = du
                        best_j = j
                        best_next = v
                    if dv < best_dist and u[0] >= tail[0] - 0.8:
                        best_dist = dv
                        best_j = j
                        best_next = u
                if best_j is None or best_next is None:
                    break
                used[best_j] = True
                chain.append(best_next)
                n_seg += 1
            if n_seg >= 5:
                raw_polylines.append((col, dashed, chain, n_seg))

    curves: list[ExtractedCurve] = []
    for col, dashed, pts, n_seg in raw_polylines:
        # Ensure left-to-right order (some PDFs draw right-to-left)
        if pts[0][0] > pts[-1][0] + 5.0:
            pts = list(reversed(pts))

        # Check x-span covers meaningful fraction of the plot (>= 20% of width)
        x_span = pts[-1][0] - pts[0][0]
        if x_span < 0.20 * (px1 - px0):
            continue

        # Convert to data space (t, S)
        data_pts = [(x_cal.to_data(x), y_cal.to_data(y)) for x, y in pts]

        # Check x-monotonicity (allow tiny numerical jitter)
        x_backtracks = sum(
            1 for i in range(len(data_pts) - 1) if data_pts[i + 1][0] < data_pts[i][0] - 0.02 * max(1.0, abs(x_cal.to_data(px1) - x_cal.to_data(px0)))
        )
        if x_backtracks > max(1, int(0.05 * len(data_pts))):
            continue

        # Count downward vs upward vertical jumps in S
        down_drops = 0
        up_jumps = 0
        for i in range(len(data_pts) - 1):
            ds = data_pts[i + 1][1] - data_pts[i][1]
            if ds < -0.003:
                down_drops += 1
            elif ds > 0.003:
                up_jumps += 1

        # Survival curve: starts high (>= 0.80) and is monotonically non-increasing
        s0 = data_pts[0][1]
        is_survival = (
            s0 >= 0.80
            and s0 <= 1.05
            and down_drops >= 2
            and up_jumps <= max(1, int(0.05 * (down_drops + up_jumps)))
        )
        # Cumulative incidence curve: starts near 0 (<= 0.15) and monotonically non-decreasing
        is_cuminc = (
            s0 <= 0.15
            and s0 >= -0.05
            and up_jumps >= 2
            and down_drops <= max(1, int(0.05 * (down_drops + up_jumps)))
        )
        if not (is_survival or is_cuminc):
            continue

        # Clean into right-continuous step function sorted by t
        cleaned: list[tuple[float, float]] = []
        for t, s in data_pts:
            t_c = max(0.0, float(t))
            s_c = min(1.0, max(0.0, float(s)))
            if cleaned and abs(t_c - cleaned[-1][0]) < 1e-4:
                # At a vertical step at the same time t, keep post-step value
                cleaned[-1] = (t_c, min(cleaned[-1][1], s_c) if is_survival else max(cleaned[-1][1], s_c))
            elif not cleaned or t_c >= cleaned[-1][0]:
                cleaned.append((t_c, s_c))

        if len(cleaned) < 3:
            continue

        curves.append(
            ExtractedCurve(
                color=col,
                dashed=dashed,
                points=cleaned,
                raw_n_segments=n_seg,
                n_drops=down_drops if is_survival else up_jumps,
                is_ascending=is_cuminc,
            )
        )

    # Filter out dashed 95% CI envelopes flanking a solid curve of the exact same color
    solid_colors = {c.color for c in curves if not c.dashed}
    filtered: list[ExtractedCurve] = []
    for c in curves:
        if c.dashed and c.color in solid_colors:
            # Check if there are >= 2 dashed curves of this same color (CI upper/lower bounds)
            same_dashed = [x for x in curves if x.dashed and x.color == c.color]
            if len(same_dashed) >= 2:
                continue
        filtered.append(c)

    return filtered


def _match_legend_labels(
    drawings: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    curves: list[ExtractedCurve],
) -> None:
    """Bind curve colors/dashes to legend arm labels located near or inside the panel."""
    px0, py0, px1, py1 = plot_rect
    # Search inside plot box and slightly above/right for small colored swatches/lines
    swatches: list[tuple[tuple[float, float, float], bool, tuple[float, float, float, float]]] = []
    for d in drawings:
        col = d.get("color") or d.get("fill")
        if col is None:
            continue
        r = d["rect"]
        if not (px0 - 20 <= r.x0 <= px1 + 140 and py0 - 35 <= r.y0 <= py1 + 10):
            continue
        if 4.0 <= r.width <= 32.0 and r.height <= 8.0:
            swatches.append((_color_key(col), _is_dashed(d), (r.x0, r.y0, r.x1, r.y1)))

    if not swatches:
        return

    for curve in curves:
        best_label = ""
        best_dist = 1e9
        for scol, sdash, (sx0, sy0, sx1, sy1) in swatches:
            # Color distance
            cdist = math.sqrt(sum((a - b) ** 2 for a, b in zip(curve.color, scol)))
            if cdist > 0.12:
                continue
            if curve.dashed != sdash and any(
                c2 is not curve and math.sqrt(sum((a - b) ** 2 for a, b in zip(c2.color, scol))) <= 0.12
                for c2 in curves
            ):
                continue
            syc = 0.5 * (sy0 + sy1)
            for sp in spans:
                if abs(sp["yc"] - syc) <= 6.5 and sx1 - 1.0 <= sp["x0"] <= sx1 + 28.0:
                    txt = sp["text"].strip()
                    if not txt or _parse_float_token(txt) is not None:
                        continue
                    dist = abs(sp["x0"] - sx1) + abs(sp["yc"] - syc)
                    if dist < best_dist:
                        best_dist = dist
                        best_label = txt
        if best_label:
            curve.label = best_label


def _extract_risk_table_for_panel(
    words: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    plot_rect: tuple[float, float, float, float],
    x_cal: AxisCalibration,
    all_plot_rects: list[tuple[float, float, float, float]],
) -> list[RiskRow]:
    """Extract Number-at-Risk table rows aligned to x_cal directly below plot_rect."""
    px0, py0, px1, py1 = plot_rect
    # Horizontal column bounds to prevent bleeding into side-by-side panels
    left_bound = px0 - 150.0
    right_bound = px1 + 22.0
    for other in all_plot_rects:
        if other == plot_rect:
            continue
        # Side-by-side panel at similar vertical level
        if abs(other[1] - py0) < 120.0:
            if other[2] < px0:
                left_bound = max(left_bound, other[2] + 5.0)
            if other[0] > px1:
                right_bound = min(right_bound, other[0] - 5.0)

    # Vertical search limit: stop before any panel directly underneath
    bottom_bound = py1 + 200.0
    for other in all_plot_rects:
        if other == plot_rect:
            continue
        if other[1] > py1 + 10.0 and not (other[2] < px0 or other[0] > px1):
            bottom_bound = min(bottom_bound, other[1] - 12.0)

    # Find "Number at risk" / "No. at risk" header below y1
    header_y: float | None = None
    for sp in spans:
        if (
            py1 + 4.0 <= sp["y0"] <= bottom_bound
            and left_bound <= sp["x0"] <= px0 + 80.0
            and RISK_HEADER_RX.search(sp["text"])
        ):
            header_y = sp["yc"]
            break

    if header_y is None:
        return []

    ticks = x_cal.ticks
    if len(ticks) < 3:
        return []
    tick_xs = [tx for tx, _ in ticks]
    tick_ts = [tv for _, tv in ticks]
    spacings = [tick_xs[i + 1] - tick_xs[i] for i in range(len(tick_xs) - 1) if tick_xs[i + 1] > tick_xs[i]]
    if not spacings:
        return []
    min_spacing = min(spacings)
    align_tol = min(14.0, 0.38 * min_spacing)

    # Collect words below header_y (or on same line as header_y if single-arm inline)
    table_words = [
        w
        for w in words
        if header_y - 3.0 <= w["yc"] <= min(bottom_bound, header_y + 130.0)
        and left_bound <= w["x0"]
        and w["x1"] <= right_bound
    ]
    if not table_words:
        return []

    # Group words into visual lines by y-center
    table_words.sort(key=lambda w: (w["yc"], w["x0"]))
    visual_rows: list[list[dict[str, Any]]] = []
    for w in table_words:
        if visual_rows and abs(w["yc"] - visual_rows[-1][0]["yc"]) <= 4.5:
            visual_rows[-1].append(w)
        else:
            visual_rows.append([w])

    risk_rows: list[RiskRow] = []
    prev_row_y = header_y
    for row_words in visual_rows:
        row_words.sort(key=lambda w: w["x0"])
        row_y = float(np.mean([w["yc"] for w in row_words]))
        # Stop at large vertical gap (e.g., caption starts below risk table)
        if row_y - prev_row_y > 24.0 and risk_rows:
            break
        raw_line = " ".join(w["text"] for w in row_words)
        # Skip the header line itself unless it also contains >= 3 aligned numbers
        is_header_line = bool(RISK_HEADER_RX.search(raw_line)) and abs(row_y - header_y) <= 5.0

        # Stop if this looks like a figure caption ("Figure 2.", "Fig. 3")
        if re.match(r"^(?:fig(?:ure)?\.?\s*\d+|abbreviations?:|note:|data\s+are)", raw_line, re.IGNORECASE):
            if risk_rows:
                break
            continue

        # Match numeric tokens aligned to x-ticks (ignore parenthetical "(events)" tokens!)
        matched: dict[int, tuple[int, float]] = {}  # tick_idx -> (count, dx)
        label_words: list[str] = []
        first_tick_x = tick_xs[0]

        for w in row_words:
            txt = w["text"].strip()
            # Ignore parenthetical numbers like "(12)" in Lancet "100 (0) 85 (12)" tables
            if txt.startswith("(") and txt.endswith(")"):
                continue
            # Check if token sits left of first tick (arm label region)
            if w["x1"] < first_tick_x - align_tol:
                label_words.append(txt)
                continue
            # Try parsing leading integer (even if attached to "(0)" like "100(0)")
            lead_m = re.match(r"^(\d{1,3}(?:,\d{3})+|\d+)(?:\(\d+\))?$", txt)
            if not lead_m:
                if w["xc"] < first_tick_x:
                    label_words.append(txt)
                continue
            val = int(lead_m.group(1).replace(",", ""))
            # Find nearest x-tick
            best_idx = min(range(len(tick_xs)), key=lambda i: abs(w["xc"] - tick_xs[i]))
            dx = abs(w["xc"] - tick_xs[best_idx])
            if dx <= align_tol:
                if best_idx not in matched or dx < matched[best_idx][1]:
                    matched[best_idx] = (val, dx)

        if len(matched) < 3:
            if not is_header_line and risk_rows and len(raw_line) > 55:
                break
            continue

        arm_label = " ".join(label_words).strip(" :")
        if is_header_line:
            arm_label = RISK_HEADER_RX.sub("", arm_label).strip(" :")
        # Skip non-risk rows (e.g., "Events", "Censored", "Cumulative deaths")
        if arm_label and NON_RISK_ROW_RX.search(arm_label):
            prev_row_y = row_y
            continue

        ordered_idx = sorted(matched.keys())
        times = [float(tick_ts[i]) for i in ordered_idx]
        counts = [int(matched[i][0]) for i in ordered_idx]

        # Skip rows that look like cumulative events/censored (starting at 0 and rising)
        if counts[0] == 0 and counts[-1] > 0:
            prev_row_y = row_y
            continue

        risk_rows.append(
            RiskRow(
                arm_label=arm_label or f"Arm {len(risk_rows) + 1}",
                counts=counts,
                times=times,
                y_pdf=row_y,
                raw_line=raw_line,
            )
        )
        prev_row_y = row_y

    return risk_rows


def _extract_km_panels_from_page(
    page: pymupdf.Page, page_num: int, xml_fig_captions: list[str]
) -> list[KMPanel]:
    page_text = _norm_text(page.get_text())
    if not (
        RISK_HEADER_RX.search(page_text)
        or re.search(r"\b(?:kaplan[- ]meier|overall\s+survival|progression[- ]free\s+survival)\b", page_text, re.IGNORECASE)
    ):
        return []

    drawings = page.get_drawings()
    if len(drawings) < 4:
        return []

    axis_boxes = _find_axis_boxes(drawings)
    if not axis_boxes:
        return []

    words = _get_page_words(page)
    spans = _get_page_spans(page)

    # Extract figure caption on the page (if present)
    caption_lines = [
        sp["text"]
        for sp in spans
        if re.match(r"^(?:fig(?:ure)?\.?\s*\d+|extended\s+data\s+fig)", sp["text"], re.IGNORECASE)
    ]
    page_caption = " ".join(caption_lines)
    # Grab full text below last risk table as broader caption context
    full_caption = page_caption + " " + " ".join(xml_fig_captions)

    calibrated: list[tuple[tuple[float, float, float, float], AxisCalibration, AxisCalibration]] = []
    for box in axis_boxes:
        y_cal = _calibrate_y_axis(words, box, min_r2=0.999)
        x_cal = _calibrate_x_axis(words, box, min_r2=0.999)
        if y_cal is None or x_cal is None:
            continue
        calibrated.append((box, x_cal, y_cal))

    cal_rects = [b for b, _, _ in calibrated]
    panels: list[KMPanel] = []
    for box, x_cal, y_cal in calibrated:
        curves = _extract_step_curves_in_panel(drawings, box, x_cal, y_cal)
        if curves:
            _match_legend_labels(drawings, spans, box, curves)

        risk_rows = _extract_risk_table_for_panel(words, spans, box, x_cal, cal_rects)

        # Panel text (text inside or immediately adjacent to this panel, excluding other panels)
        px0, py0, px1, py1 = box
        p_spans = [
            sp["text"]
            for sp in spans
            if px0 - 65.0 <= sp["xc"] <= px1 + 40.0 and py0 - 30.0 <= sp["yc"] <= py1 + 45.0
        ]
        panel_text = " ".join(p_spans)

        # Detect whether this panel is cumulative incidence (ascending)
        y_axis_region_text = " ".join(
            sp["text"]
            for sp in spans
            if px0 - 80.0 <= sp["x1"] <= px0 + 10.0 and py0 - 20.0 <= sp["yc"] <= py1 + 20.0
        )
        is_cuminc = bool(
            CUMULATIVE_INCIDENCE_RX.search(y_axis_region_text)
            or (curves and all(c.is_ascending for c in curves))
        )

        # Keep only panels with either a valid risk table or >= 1 survival step curve
        if not risk_rows and not curves:
            continue

        panels.append(
            KMPanel(
                page_num=page_num,
                plot_rect=box,
                x_cal=x_cal,
                y_cal=y_cal,
                curves=curves,
                risk_rows=risk_rows,
                panel_text=panel_text,
                caption_text=full_caption.strip(),
                is_cumulative_incidence=is_cuminc,
            )
        )

    return panels


# =============================================================================
# PART 3: KM CLOSURE CHECKS (a, b, c, d)
# =============================================================================

HR_DIRECTED_RX = re.compile(
    r"\b(?:hazard\s+ratio|hr)\b\s*(?:for\s+death\s*|for\s+progression\s*)?"
    r"(?:\(\s*([^(),;:]{2,45}?)\s+(?:vs\.?|versus|compared\s+with)\s+([^(),;:]{2,45}?)\s*\)|"
    r"[,:]?\s*([^(),;:]{2,45}?)\s+(?:vs\.?|versus|compared\s+with)\s+([^(),;:]{2,45}?))"
    r"\s*[,:=]?\s*(" + NUM_TOKEN + r")"
    r"(?:\s*[(\[]\s*(?:95%\s*CI\s*[,:=]?\s*)?(" + NUM_TOKEN + r")\s*(?:-|to|,)\s*(" + NUM_TOKEN + r")\s*[)\]])?",
    re.IGNORECASE,
)

HR_PREFIX_RX = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9 +/\-]{1,35}?)\s+(?:vs\.?|versus)\s+([A-Za-z0-9][A-Za-z0-9 +/\-]{1,35}?)"
    r"[,;:\s]+(?:hazard\s+ratio|hr)\s*[,:=]?\s*(" + NUM_TOKEN + r")"
    r"(?:\s*[(\[]\s*(?:95%\s*CI\s*[,:=]?\s*)?(" + NUM_TOKEN + r")\s*(?:-|to|,)\s*(" + NUM_TOKEN + r")\s*[)\]])?",
    re.IGNORECASE,
)

PVAL_RX = re.compile(
    r"(?:log[- ]?rank\s+)?\bp\s*([=<>≤≥])\s*(0?\.\d+(?:[eE][+-]?\d+)?|1\.0+|\d+(?:\.\d+)?\s*[×x]\s*10\s*[\^−-]?\s*\d+)",
    re.IGNORECASE,
)

STATED_EVENTS_RX = re.compile(
    rf"\b({INT_TOKEN})\s+(?:total\s+)?(?:deaths?|events?)\s+(?:occurred|were\s+observed|were\s+recorded|in\s+total)\b|"
    rf"\btotal\s+of\s+({INT_TOKEN})\s+(?:deaths?|events?)\b|"
    rf"\b(?:deaths?|events?)\s*[:=]\s*({INT_TOKEN})\b",
    re.IGNORECASE,
)


def _parse_pvalue(op: str, raw_val: str) -> tuple[str, float] | None:
    s = _norm_text(raw_val).replace(" ", "")
    sci = re.fullmatch(r"(\d+(?:\.\d+)?)[×x]10\^?(-?\d+)", s, re.IGNORECASE)
    try:
        if sci:
            exp = int(sci.group(2))
            if exp > 0:
                exp = -exp
            val = float(sci.group(1)) * (10.0**exp)
        else:
            val = float(s)
    except ValueError:
        return None
    if not (0.0 <= val <= 1.0):
        return None
    norm_op = "<" if op in ("<", "≤") else ">" if op in (">", "≥") else "="
    return norm_op, val


def _extract_panel_pvalues(text: str) -> list[tuple[str, float, str]]:
    out: list[tuple[str, float, str]] = []
    for m in PVAL_RX.finditer(text):
        parsed = _parse_pvalue(m.group(1), m.group(2))
        if parsed is None:
            continue
        start = max(0, m.start() - 55)
        end = min(len(text), m.end() + 45)
        ctx = text[start:end]
        out.append((parsed[0], parsed[1], ctx))
    return out


def _extract_directed_hrs(text: str) -> list[dict[str, Any]]:
    hrs: list[dict[str, Any]] = []
    for m in HR_DIRECTED_RX.finditer(text):
        arm_a = (m.group(1) or m.group(3) or "").strip()
        arm_b = (m.group(2) or m.group(4) or "").strip()
        hr_val = float(m.group(5))
        lo = float(m.group(6)) if m.group(6) else None
        hi = float(m.group(7)) if m.group(7) else None
        if 0.01 <= hr_val <= 100.0 and arm_a and arm_b:
            hrs.append(
                {
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "hr": hr_val,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "match": m.group(0),
                }
            )
    for m in HR_PREFIX_RX.finditer(text):
        arm_a = m.group(1).strip()
        arm_b = m.group(2).strip()
        hr_val = float(m.group(3))
        lo = float(m.group(4)) if m.group(4) else None
        hi = float(m.group(5)) if m.group(5) else None
        if 0.01 <= hr_val <= 100.0 and arm_a and arm_b:
            hrs.append(
                {
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "hr": hr_val,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "match": m.group(0),
                }
            )
    return hrs


def _check_km_interval_impossibility(
    curve: ExtractedCurve, risk_row: RiskRow
) -> dict[str, Any] | None:
    """Check if any risk interval violates the exact bound S(t_{k+1})/S(t_k) >= n_{k+1}/n_k.

    Under *any* censoring ordering inside (t_k, t_{k+1}], the survival ratio satisfies
    S_end / S_start >= n_{k+1} / n_k. Equivalently:
        (1 - S_end / S_start) * n_k <= n_k - n_{k+1}
    We add a conservative tolerance for vector coordinate rounding / line stroke width
    and require an excess of >= 2.0 events (and >= 3% of n_k).
    """
    if curve.is_ascending:
        return None
    # Curve must cover the risk table range
    c_t_max = curve.points[-1][0]
    worst = None
    for k in range(len(risk_row.times) - 1):
        t0, t1 = risk_row.times[k], risk_row.times[k + 1]
        n0, n1 = risk_row.counts[k], risk_row.counts[k + 1]
        if t1 > c_t_max + 1e-3 or n0 < 10 or n1 < 0 or n1 > n0:
            continue
        s0 = evaluate_step_curve(curve.points, t0)
        s1 = evaluate_step_curve(curve.points, t1)
        if s0 <= 0.05:
            continue
        # Conservative rounding/pixel tolerance (~0.015 in survival space)
        s0_tol = min(1.0, s0 + 0.015)
        s1_tol = min(1.0, s1 + 0.015)
        # Even using generous upper-bound s1_tol and lower-bound s0_eff = max(0.05, s0 - 0.015)
        s0_eff = max(0.05, s0 - 0.015)
        if s1_tol >= s0_eff:
            continue
        # Minimum events required by S_end / S_start >= n_{k+1} / n_k:
        # Since (1 - s1/s0) * n0 <= n0 - n1 always holds, violation means:
        implied_min_exits = (1.0 - s1_tol / s0_eff) * n0
        actual_drop = n0 - n1
        excess = implied_min_exits - actual_drop
        # Also check raw delta_S * n0 directly
        raw_implied = (s0 - s1) * n0
        if excess >= max(2.0, 0.03 * n0) and raw_implied >= actual_drop + 2.0:
            cand = {
                "interval": [t0, t1],
                "n_start": n0,
                "n_end": n1,
                "risk_drop": actual_drop,
                "s_start": round(s0, 4),
                "s_end": round(s1, 4),
                "implied_min_events": round(implied_min_exits, 2),
                "raw_delta_s_times_n": round(raw_implied, 2),
                "excess_events": round(excess, 2),
                "arm_label": risk_row.arm_label,
            }
            if worst is None or cand["excess_events"] > worst["excess_events"]:
                worst = cand
    return worst


def _curve_min_total_events(curve: ExtractedCurve, risk_row: RiskRow) -> int:
    """Airtight mathematical lower bound on total events in [t_0, t_last].

    In interval [t_k, t_{k+1}], even if all censorings occur instantaneously at
    t_k^+ (reducing the risk set immediately to n_{k+1} + d), d events satisfy:
        S_end / S_start >= n_{k+1} / (n_{k+1} + d)
        => d >= n_{k+1} * (S_start / S_end - 1).
    We sum this lower bound (with 0.015 survival tolerance) across intervals.
    """
    if curve.is_ascending:
        return 0
    total_lb = 0
    c_t_max = curve.points[-1][0]
    for k in range(len(risk_row.times) - 1):
        t0, t1 = risk_row.times[k], risk_row.times[k + 1]
        n0, n1 = risk_row.counts[k], risk_row.counts[k + 1]
        if t1 > c_t_max + 1e-3 or n0 <= 0 or n1 < 0:
            continue
        s0 = max(0.0, evaluate_step_curve(curve.points, t0) - 0.015)
        s1 = min(1.0, evaluate_step_curve(curve.points, t1) + 0.015)
        if s0 > s1 and s1 > 0.02 and n1 > 0:
            lb_k = math.floor(n1 * (s0 / s1 - 1.0))
            total_lb += max(0, lb_k)
        elif s0 > s1 and n1 == 0 and n0 > 0:
            total_lb += 1
    return total_lb


def _match_curves_to_risk_rows(
    curves: list[ExtractedCurve], risk_rows: list[RiskRow]
) -> list[tuple[ExtractedCurve, RiskRow]] | None:
    """Deterministically pair curves with risk rows if unambiguous."""
    surv_curves = [c for c in curves if not c.is_ascending]
    if len(surv_curves) == 1 and len(risk_rows) == 1:
        return [(surv_curves[0], risk_rows[0])]
    if len(surv_curves) != len(risk_rows) or len(surv_curves) == 0:
        return None
    # Match by legend label <-> risk row arm label
    pairs: list[tuple[ExtractedCurve, RiskRow]] = []
    used_rows: set[int] = set()
    for c in surv_curves:
        if not c.label:
            return None
        best_i = None
        best_sim = 0.0
        for i, rr in enumerate(risk_rows):
            if i in used_rows:
                continue
            sim = _arm_similarity(c.label, rr.arm_label)
            if sim > best_sim:
                best_sim = sim
                best_i = i
        if best_i is None or best_sim < 0.55:
            return None
        used_rows.add(best_i)
        pairs.append((c, risk_rows[best_i]))
    return pairs


def audit_km_panels(
    panels: list[KMPanel],
    table1_arms: dict[str, int],
    table1_total: int | None,
    paper_context: str = "",
) -> list[dict[str, Any]]:
    """Run checks (a)-(d) on extracted KM panels."""
    hits: list[dict[str, Any]] = []

    for panel_idx, panel in enumerate(panels):
        ctx_all = f"{panel.panel_text} {panel.caption_text}"
        has_delayed_entry = bool(DELAYED_ENTRY_RX.search(ctx_all))
        is_subgroup_plot = bool(SUBGROUP_KM_RX.search(ctx_all))

        # ------------------------------------------------------------------
        # Check (a): Risk-Set Monotonicity Violation (n(t_{k+1}) > n(t_k))
        # Require >= 1 calibrated KM step curve in the panel so cross-sectional
        # annual prevalence / bar plots with "No. at risk" denominators are never flagged!
        # ------------------------------------------------------------------
        if not has_delayed_entry and len(panel.curves) >= 1:
            for rr in panel.risk_rows:
                if len(rr.counts) < 3 or rr.counts[0] < 10:
                    continue
                # Must overall look like a declining risk set (or at least start high)
                increases = []
                for k in range(len(rr.counts) - 1):
                    if rr.counts[k + 1] > rr.counts[k]:
                        increases.append(
                            {
                                "t_from": rr.times[k],
                                "t_to": rr.times[k + 1],
                                "n_from": rr.counts[k],
                                "n_to": rr.counts[k + 1],
                                "delta": rr.counts[k + 1] - rr.counts[k],
                            }
                        )
                if not increases:
                    continue
                # Require overall risk-set character (at least one decrease elsewhere OR
                # non-zero start followed by a clear jump >= 1) and not a pure rising series
                n_decreases = sum(
                    1 for k in range(len(rr.counts) - 1) if rr.counts[k + 1] < rr.counts[k]
                )
                if n_decreases == 0:
                    # Purely non-decreasing sequence is almost certainly a misparsed cumulative count/event row
                    continue
                max_inc = max(inc["delta"] for inc in increases)
                # Guard against 1-patient OCR/rounding glitch unless unambiguous
                if max_inc >= 2 or (max_inc == 1 and rr.counts[0] >= 20 and len(rr.counts) >= 4):
                    ev = {
                        "check": "km_risk_set_monotonicity",
                        "page": panel.page_num,
                        "panel_index": panel_idx,
                        "arm_label": rr.arm_label,
                        "risk_times": rr.times,
                        "n_at_risk": rr.counts,
                        "increases": increases,
                        "x_r2": round(panel.x_cal.r2, 6),
                        "y_r2": round(panel.y_cal.r2, 6),
                        "raw_row": rr.raw_line,
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_km_closure",
                            "subrule": "km_risk_set_monotonicity",
                            "score": 0.97 if max_inc >= 3 else 0.93,
                            "summary": (
                                f"KM risk-set monotonicity violation on p.{panel.page_num} "
                                f"({rr.arm_label}): n(t) increases {increases[0]['n_from']} -> "
                                f"{increases[0]['n_to']} between t={increases[0]['t_from']} and t={increases[0]['t_to']}"
                            ),
                            "evidence": ev,
                        }
                    )

        # ------------------------------------------------------------------
        # Check (b1): KM Step Drop vs Number-at-Risk Impossibility
        # ------------------------------------------------------------------
        surv_curves = [c for c in panel.curves if not c.is_ascending]
        if surv_curves and panel.risk_rows and not panel.is_cumulative_incidence and not has_delayed_entry:
            matched_pairs = _match_curves_to_risk_rows(surv_curves, panel.risk_rows)
            if matched_pairs:
                for curve, rr in matched_pairs:
                    viol = _check_km_interval_impossibility(curve, rr)
                    if viol is not None:
                        ev = {
                            "check": "km_step_exceeds_risk_drop",
                            "page": panel.page_num,
                            "panel_index": panel_idx,
                            "violation": viol,
                            "risk_times": rr.times,
                            "n_at_risk": rr.counts,
                            "curve_label": curve.label,
                            "x_r2": round(panel.x_cal.r2, 6),
                            "y_r2": round(panel.y_cal.r2, 6),
                        }
                        hits.append(
                            {
                                "module": "cross_modal_v11",
                                "rule": "cross_modal_km_closure",
                                "subrule": "km_step_exceeds_risk_drop",
                                "score": 0.96,
                                "summary": (
                                    f"KM step drop impossible on p.{panel.page_num} ({rr.arm_label}): "
                                    f"S drops {viol['s_start']:.3f}->{viol['s_end']:.3f} implying "
                                    f">={viol['implied_min_events']:.1f} events vs only "
                                    f"{viol['risk_drop']} risk-set decrease ({viol['n_start']}->{viol['n_end']})"
                                ),
                                "evidence": ev,
                            }
                        )
            elif len(surv_curves) == len(panel.risk_rows) == 2:
                # Permutation-invariant check: only flag if BOTH curve->arm assignments violate!
                v_direct_0 = _check_km_interval_impossibility(surv_curves[0], panel.risk_rows[0])
                v_direct_1 = _check_km_interval_impossibility(surv_curves[1], panel.risk_rows[1])
                v_swap_0 = _check_km_interval_impossibility(surv_curves[0], panel.risk_rows[1])
                v_swap_1 = _check_km_interval_impossibility(surv_curves[1], panel.risk_rows[0])
                if (v_direct_0 or v_direct_1) and (v_swap_0 or v_swap_1):
                    rep = v_direct_0 or v_direct_1
                    ev = {
                        "check": "km_step_exceeds_risk_drop_permutation_invariant",
                        "page": panel.page_num,
                        "panel_index": panel_idx,
                        "violation_direct": v_direct_0 or v_direct_1,
                        "violation_swapped": v_swap_0 or v_swap_1,
                        "x_r2": round(panel.x_cal.r2, 6),
                        "y_r2": round(panel.y_cal.r2, 6),
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_km_closure",
                            "subrule": "km_step_exceeds_risk_drop",
                            "score": 0.95,
                            "summary": (
                                f"KM step drop impossible under all arm pairings on p.{panel.page_num}: "
                                f"S drops {rep['s_start']:.3f}->{rep['s_end']:.3f} vs risk drop {rep['risk_drop']}"
                            ),
                            "evidence": ev,
                        }
                    )

        # ------------------------------------------------------------------
        # Check (b2): Curve minimum implied total events vs stated deaths/events
        # ------------------------------------------------------------------
        if surv_curves and panel.risk_rows and not panel.is_cumulative_incidence:
            stated_counts = []
            for m in STATED_EVENTS_RX.finditer(panel.panel_text):
                tok = m.group(1) or m.group(2) or m.group(3)
                val = _parse_int_token(tok)
                if val is not None and val >= 1:
                    stated_counts.append((val, m.group(0)))
            if len(stated_counts) == 1 and len(surv_curves) == len(panel.risk_rows):
                stated_total, stated_quote = stated_counts[0]
                matched_pairs = _match_curves_to_risk_rows(surv_curves, panel.risk_rows)
                # Compute minimum possible total events across ALL pairings
                if matched_pairs:
                    min_events_sum = sum(_curve_min_total_events(c, rr) for c, rr in matched_pairs)
                elif len(surv_curves) == 2:
                    s_dir = _curve_min_total_events(surv_curves[0], panel.risk_rows[0]) + _curve_min_total_events(surv_curves[1], panel.risk_rows[1])
                    s_swp = _curve_min_total_events(surv_curves[0], panel.risk_rows[1]) + _curve_min_total_events(surv_curves[1], panel.risk_rows[0])
                    min_events_sum = min(s_dir, s_swp)
                else:
                    min_events_sum = 0
                if min_events_sum >= stated_total + max(3, int(0.10 * stated_total)):
                    ev = {
                        "check": "km_implied_events_exceed_stated",
                        "page": panel.page_num,
                        "panel_index": panel_idx,
                        "min_implied_total_events": min_events_sum,
                        "stated_total_events": stated_total,
                        "stated_quote": stated_quote,
                        "risk_table": [
                            {"arm": rr.arm_label, "times": rr.times, "counts": rr.counts}
                            for rr in panel.risk_rows
                        ],
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_km_closure",
                            "subrule": "km_implied_events_exceed_stated",
                            "score": 0.94,
                            "summary": (
                                f"KM curves on p.{panel.page_num} imply >={min_events_sum} events, "
                                f"exceeding stated '{stated_quote}'"
                            ),
                            "evidence": ev,
                        }
                    )

        # ------------------------------------------------------------------
        # Check (b3): n_at_risk(t=0) contradicts Table 1 arm N by > 5%
        # ------------------------------------------------------------------
        if (
            panel.risk_rows
            and (table1_arms or table1_total)
            and not is_subgroup_plot
            and not has_delayed_entry
            and not NON_TRIAL_RX.search(paper_context)
        ):
            # Only compare risk rows starting at t=0
            t0_rows = [rr for rr in panel.risk_rows if rr.times and abs(rr.times[0]) <= 1e-6 and rr.counts[0] >= 10]
            if t0_rows:
                # 1) Total n_at_risk(t=0) exceeds Table 1 total N by > 5% and >= 3
                sum_t0 = sum(rr.counts[0] for rr in t0_rows)
                if (
                    table1_total
                    and table1_total >= 20
                    and len(t0_rows) >= 2
                    and sum_t0 > table1_total * 1.05
                    and (sum_t0 - table1_total) >= 3
                    # Exclude case where an "Overall/Total" row was included alongside arm rows
                    and not any(re.search(r"\b(?:total|overall|all\s+patients)\b", rr.arm_label, re.IGNORECASE) for rr in t0_rows)
                ):
                    ev = {
                        "check": "km_t0_exceeds_table1_total",
                        "page": panel.page_num,
                        "panel_index": panel_idx,
                        "km_t0_sum": sum_t0,
                        "table1_total": table1_total,
                        "pct_diff": round(100.0 * (sum_t0 - table1_total) / table1_total, 2),
                        "risk_arms": [{"arm": rr.arm_label, "n_t0": rr.counts[0]} for rr in t0_rows],
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_km_closure",
                            "subrule": "km_t0_contradicts_table1",
                            "score": 0.94,
                            "summary": (
                                f"KM total n_at_risk(t=0)={sum_t0} on p.{panel.page_num} exceeds "
                                f"Table 1 total N={table1_total} by +{ev['pct_diff']:.1f}%"
                            ),
                            "evidence": ev,
                        }
                    )
                # 2) Direct matched arm n_at_risk(t=0) exceeds Table 1 arm N by > 5% and >= 3
                elif table1_arms:
                    for rr in t0_rows:
                        best_t1_arm = None
                        best_sim = 0.0
                        for t1_name in table1_arms:
                            sim = _arm_similarity(rr.arm_label, t1_name)
                            if sim > best_sim:
                                best_sim = sim
                                best_t1_arm = t1_name
                        if best_t1_arm is not None and best_sim >= 0.70:
                            t1_n = table1_arms[best_t1_arm]
                            if t1_n >= 15 and rr.counts[0] > t1_n * 1.05 and (rr.counts[0] - t1_n) >= 3:
                                pct_diff = 100.0 * (rr.counts[0] - t1_n) / t1_n
                                ev = {
                                    "check": "km_t0_exceeds_table1_arm",
                                    "page": panel.page_num,
                                    "panel_index": panel_idx,
                                    "km_arm": rr.arm_label,
                                    "km_n_t0": rr.counts[0],
                                    "table1_arm": best_t1_arm,
                                    "table1_n": t1_n,
                                    "pct_diff": round(pct_diff, 2),
                                }
                                hits.append(
                                    {
                                        "module": "cross_modal_v11",
                                        "rule": "cross_modal_km_closure",
                                        "subrule": "km_t0_contradicts_table1",
                                        "score": 0.94,
                                        "summary": (
                                            f"KM arm '{rr.arm_label}' n_at_risk(t=0)={rr.counts[0]} on "
                                            f"p.{panel.page_num} exceeds Table 1 '{best_t1_arm}' n={t1_n} "
                                            f"by +{pct_diff:.1f}%"
                                        ),
                                        "evidence": ev,
                                    }
                                )

        # ------------------------------------------------------------------
        # Check (c): KM Curve Direction vs Reported Hazard Ratio Inversion
        # ------------------------------------------------------------------
        if (
            len(surv_curves) == 2
            and not panel.is_cumulative_incidence
            and all(c.label for c in surv_curves)
        ):
            hrs = _extract_directed_hrs(panel.panel_text)
            if not hrs and len(panels) == 1:
                hrs = _extract_directed_hrs(panel.caption_text)
            c0, c1 = surv_curves[0], surv_curves[1]
            for hr_info in hrs:
                hr_val = hr_info["hr"]
                ci_lo = hr_info["ci_lo"]
                ci_hi = hr_info["ci_hi"]
                # Require clear directional HR away from 1.0 (and CI not crossing 1.0 if given)
                if 0.85 <= hr_val <= 1.18:
                    continue
                if ci_lo is not None and ci_hi is not None and ci_lo <= 1.0 <= ci_hi:
                    continue
                # Match HR arm_a and arm_b unambiguously to c0 and c1
                sim_0a = _arm_similarity(c0.label, hr_info["arm_a"])
                sim_1b = _arm_similarity(c1.label, hr_info["arm_b"])
                sim_0b = _arm_similarity(c0.label, hr_info["arm_b"])
                sim_1a = _arm_similarity(c1.label, hr_info["arm_a"])

                if min(sim_0a, sim_1b) >= 0.60 and (sim_0a + sim_1b) > (sim_0b + sim_1a) + 0.3:
                    curve_a, curve_b = c0, c1
                elif min(sim_0b, sim_1a) >= 0.60 and (sim_0b + sim_1a) > (sim_0a + sim_1b) + 0.3:
                    curve_a, curve_b = c1, c0
                else:
                    continue

                # Evaluate curve ordering across shared follow-up [0, tau]
                tau = min(curve_a.points[-1][0], curve_b.points[-1][0])
                if tau <= 0:
                    continue
                grid = np.linspace(0.0, tau, 100)
                sa_vals = [evaluate_step_curve(curve_a.points, float(t)) for t in grid]
                sb_vals = [evaluate_step_curve(curve_b.points, float(t)) for t in grid]
                frac_a_above = sum(1 for a, b in zip(sa_vals, sb_vals) if a >= b - 0.01) / len(grid)
                frac_b_above = sum(1 for a, b in zip(sa_vals, sb_vals) if b >= a - 0.01) / len(grid)
                rmst_a = rmst(curve_a.points, tau)
                rmst_b = rmst(curve_b.points, tau)
                med_a = median_survival(curve_a.points)
                med_b = median_survival(curve_b.points)

                # Confirm via Guyot-reconstructed HR when risk rows are matched
                guyot_hr = None
                matched_pairs = _match_curves_to_risk_rows(surv_curves, panel.risk_rows)
                if matched_pairs:
                    pair_map = {id(c): rr for c, rr in matched_pairs}
                    rr_a = pair_map.get(id(curve_a))
                    rr_b = pair_map.get(id(curve_b))
                    if rr_a and rr_b and len(rr_a.counts) >= 3 and len(rr_b.counts) >= 3:
                        rec_a = reconstruct_ipd_guyot(curve_a.points, rr_a.times, rr_a.counts)
                        rec_b = reconstruct_ipd_guyot(curve_b.points, rr_b.times, rr_b.counts)
                        lr = logrank_test(rec_a["ipd"], rec_b["ipd"])
                        guyot_hr = lr.get("hr_a_vs_b") or lr.get("peto_hr_a_vs_b")

                # Strict dominance check:
                # If A strictly above B (higher survival => lower hazard), HR(A vs B) MUST be < 1.0
                a_strictly_better = (
                    frac_a_above >= 0.85
                    and rmst_a > rmst_b * 1.10
                    and (med_a is None or med_b is None or med_a > med_b * 1.15)
                )
                b_strictly_better = (
                    frac_b_above >= 0.85
                    and rmst_b > rmst_a * 1.10
                    and (med_a is None or med_b is None or med_b > med_a * 1.15)
                )

                inverted = False
                if a_strictly_better and hr_val > 1.18:
                    if guyot_hr is None or guyot_hr < 0.90:
                        inverted = True
                elif b_strictly_better and hr_val < 0.85:
                    if guyot_hr is None or guyot_hr > 1.12:
                        inverted = True

                if inverted:
                    ev = {
                        "check": "km_hr_direction_inversion",
                        "page": panel.page_num,
                        "panel_index": panel_idx,
                        "arm_a": curve_a.label,
                        "arm_b": curve_b.label,
                        "reported_hr": hr_val,
                        "reported_ci": [ci_lo, ci_hi],
                        "reported_quote": hr_info["match"],
                        "rmst_a": round(rmst_a, 3),
                        "rmst_b": round(rmst_b, 3),
                        "median_a": round(med_a, 3) if med_a is not None else None,
                        "median_b": round(med_b, 3) if med_b is not None else None,
                        "frac_a_above_b": round(frac_a_above, 3),
                        "guyot_reconstructed_hr_a_vs_b": guyot_hr,
                        "x_r2": round(panel.x_cal.r2, 6),
                        "y_r2": round(panel.y_cal.r2, 6),
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_km_closure",
                            "subrule": "km_hr_direction_inversion",
                            "score": 0.97,
                            "summary": (
                                f"KM curve vs HR direction inversion on p.{panel.page_num}: "
                                f"'{curve_a.label}' vs '{curve_b.label}' printed HR={hr_val:.2f} "
                                f"contradicts survival curves (RMST {rmst_a:.2f} vs {rmst_b:.2f})"
                            ),
                            "evidence": ev,
                        }
                    )
                    break

        # ------------------------------------------------------------------
        # Check (d): Guyot-Reconstructed Log-Rank P-Value Contradiction
        # ------------------------------------------------------------------
        if (
            len(surv_curves) == 2
            and len(panel.risk_rows) == 2
            and not panel.is_cumulative_incidence
            and not has_delayed_entry
            and panel.x_cal.r2 >= 0.999
            and panel.y_cal.r2 >= 0.999
            and len(panel.risk_rows[0].counts) >= 4
            and len(panel.risk_rows[1].counts) >= 4
            and panel.risk_rows[0].counts[0] >= 20
            and panel.risk_rows[1].counts[0] >= 20
        ):
            pvals = _extract_panel_pvalues(panel.panel_text)
            # Only consider unambiguous unstratified/unweighted log-rank p-values on the panel
            valid_pvals = [
                (op, pv, ctx)
                for op, pv, ctx in pvals
                if not NON_UNSTRATIFIED_P_RX.search(ctx)
            ]
            if len(valid_pvals) == 1 and not NON_UNSTRATIFIED_P_RX.search(panel.panel_text):
                p_op, p_printed, p_ctx = valid_pvals[0]

                # Test BOTH curve->risk pairings so an accidental label swap cannot create a FP!
                c0, c1 = surv_curves[0], surv_curves[1]
                r0, r1 = panel.risk_rows[0], panel.risk_rows[1]
                rec_00 = reconstruct_ipd_guyot(c0.points, r0.times, r0.counts)
                rec_11 = reconstruct_ipd_guyot(c1.points, r1.times, r1.counts)
                lr_direct = logrank_test(rec_00["ipd"], rec_11["ipd"])

                rec_01 = reconstruct_ipd_guyot(c0.points, r1.times, r1.counts)
                rec_10 = reconstruct_ipd_guyot(c1.points, r0.times, r0.counts)
                lr_swap = logrank_test(rec_01["ipd"], rec_10["ipd"])

                # Require tight curve reconstruction fidelity (MAE <= 0.025)
                fid_direct = max(rec_00["mae"], rec_11["mae"]) <= 0.025
                fid_swap = max(rec_01["mae"], rec_10["mae"]) <= 0.025

                matched_pairs = _match_curves_to_risk_rows(surv_curves, panel.risk_rows)
                if matched_pairs:
                    # Use deterministic pairing if labels matched, else require BOTH pairings to agree
                    if matched_pairs[0][1] is r0:
                        primary_lr = lr_direct
                        primary_fid = fid_direct
                        alt_lr = lr_swap
                    else:
                        primary_lr = lr_swap
                        primary_fid = fid_swap
                        alt_lr = lr_direct
                    both_agree_sig = True
                else:
                    primary_lr = lr_direct
                    primary_fid = fid_direct and fid_swap
                    alt_lr = lr_swap
                    both_agree_sig = False

                if primary_fid:
                    p_rec = primary_lr["p_value"]
                    p_alt = alt_lr["p_value"]

                    # Extreme contradiction type 1: printed p < 0.01 vs Guyot p >= 0.20
                    contra_sig_to_ns = (
                        p_op in ("=", "<")
                        and p_printed < 0.01
                        and p_rec >= 0.20
                        and (both_agree_sig or p_alt >= 0.20)
                    )
                    # Extreme contradiction type 2: printed p > 0.20 vs Guyot p < 0.001
                    contra_ns_to_sig = (
                        p_op in ("=", ">")
                        and p_printed > 0.20
                        and p_rec < 0.001
                        and (both_agree_sig or p_alt < 0.001)
                    )
                    if contra_sig_to_ns or contra_ns_to_sig:
                        ev = {
                            "check": "km_guyot_logrank_contradiction",
                            "page": panel.page_num,
                            "panel_index": panel_idx,
                            "printed_p": f"{p_op} {p_printed}",
                            "printed_p_context": p_ctx,
                            "guyot_logrank": primary_lr,
                            "guyot_logrank_alt_pairing": alt_lr,
                            "guyot_mae": [rec_00["mae"], rec_11["mae"]],
                            "risk_table": [
                                {"arm": r0.arm_label, "times": r0.times, "counts": r0.counts},
                                {"arm": r1.arm_label, "times": r1.times, "counts": r1.counts},
                            ],
                            "x_r2": round(panel.x_cal.r2, 6),
                            "y_r2": round(panel.y_cal.r2, 6),
                        }
                        hits.append(
                            {
                                "module": "cross_modal_v11",
                                "rule": "cross_modal_km_closure",
                                "subrule": "km_guyot_logrank_contradiction",
                                "score": 0.98,
                                "summary": (
                                    f"Guyot log-rank contradiction on p.{panel.page_num}: "
                                    f"printed p {p_op} {p_printed:g} vs reconstructed log-rank "
                                    f"p = {p_rec:.4g} (chi2={primary_lr['chi2']:.2f})"
                                ),
                                "evidence": ev,
                            }
                        )

    return hits


# =============================================================================
# PART 4: CONSORT FLOW-DIAGRAM + JATS TABLE COHORT CLOSURE
# =============================================================================


@dataclass
class ConsortBox:
    page_num: int
    rect: tuple[float, float, float, float]
    text: str
    stage: str  # assessed, eligible, excluded, randomized, allocated, attrition, analyzed, unknown
    count: int
    arm_hint: str = ""
    explicit_excluded_from_analysis: bool = False
    is_itt: bool = False
    multi_reason: bool = False


@dataclass
class ParsedTable:
    label: str
    caption: str
    footnotes: str
    role: str  # baseline, efficacy, skip
    arm_counts: dict[str, int]
    total_n: int | None
    raw_headers: list[str]


def _extract_consort_box_count(text: str, stage: str) -> int | None:
    """Extract the primary top-level count from a CONSORT flowchart box."""
    norm = _norm_text(text)
    if not norm:
        return None

    # Split into lines so we prioritize the header line and never grab sub-bullets
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header = _norm_text(" ".join(lines[:2])) if lines else norm

    # 1) Explicit "(n = X)" or "n = X" or "N = X" in header (first match)
    m = re.search(rf"\b[nN]\s*[=:]\s*({INT_TOKEN})\b", header)
    if m:
        return _parse_int_token(m.group(1))

    # 2) Leading "<COUNT> <patient/stage phrase>" on first line (Lancet/NEJM style:
    #    "1161 medical ICU patients screened", "35 963 individuals screened", "714 patients excluded")
    first_line = _norm_text(lines[0]) if lines else norm
    m2 = re.match(
        rf"^({INT_TOKEN})\s+(?:[A-Za-z0-9/\-]+\s+){{0,4}}?"
        r"(?:patients?|participants?|subjects?|individuals?|adults?|children|women|men|"
        r"cases|people|infants?|screened|assessed|eligible|excluded|ineligible|"
        r"enrolled|randomi[sz]ed|assigned|allocated|analys[ei]d|analyzed|"
        r"discontinued|withdrew|lost|completed|included|received)\b",
        first_line,
        re.IGNORECASE,
    )
    if m2:
        val = _parse_int_token(m2.group(1))
        # Reject stray year-like numbers only if accompanied by month names
        if val is not None and not (1980 <= val <= 2035 and re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", first_line, re.IGNORECASE)):
            return val

    # 3) Explicit "(X)" right after stage keyword on first line (e.g., "Randomized (200)")
    m3 = re.search(
        r"\b(?:assessed|screened|eligible|excluded|randomi[sz]ed|enrolled|allocated|assigned|analys[ei]d|analyzed)\b"
        rf"[^()]{{0,30}}\(\s*(?:[nN]\s*[=:]\s*)?({INT_TOKEN})\s*\)",
        header,
        re.IGNORECASE,
    )
    if m3:
        return _parse_int_token(m3.group(1))

    return None


def _classify_consort_box(text: str) -> tuple[str, bool, bool]:
    """Return (stage, explicit_excluded_from_analysis, is_itt)."""
    norm = _norm_text(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first_line = _norm_text(lines[0]).lower() if lines else norm.lower()
    first_two = _norm_text(" ".join(lines[:2])).lower() if lines else norm.lower()
    full_low = norm.lower()
    is_itt = bool(ITT_LABEL_RX.search(full_low))

    # Check attrition / non-treatment FIRST on line 1 so sub-bullets like
    # "Did not receive study treatment (n=3)\nRandomly assigned in error (n=2)"
    # are never misclassified as a top-level "randomized" box!
    if re.search(r"\b(?:excluded\s+from\s+(?:the\s+)?(?:primary\s+|final\s+)?analys\w*|not\s+(?:included\s+in|analys[ei]d|analyzed))\b", first_line):
        return "attrition", True, is_itt
    if re.search(r"\b(?:did\s+not\s+receive|not\s+treated|lost\s+to\s+follow[- ]?up|discontinued|withdrew|dropped\s+out|withdrawn|randomi[sz]ed\s+in\s+error|randomly\s+assigned\s+in\s+error)\b", first_line):
        excl_anal = bool(re.search(r"\b(?:excluded\s+from\s+analys\w*|not\s+analys[ei]d|not\s+analyzed)\b", full_low))
        return "attrition", excl_anal, is_itt
    if re.search(r"\b(?:assessed\s+for\s+eligibility|screened|evaluated\s+for\s+eligibility|patients?\s+screened)\b", first_two):
        return "assessed", False, is_itt
    if re.search(r"\b(?:eligible\s+for\s+(?:enrol|randomi|inclusion)|met\s+eligibility)\b", first_two):
        return "eligible", False, is_itt
    if re.search(r"\b(?:excluded\s+from\s+(?:the\s+)?(?:primary\s+|final\s+)?analys\w*)\b", first_two):
        return "attrition", True, is_itt
    if re.search(r"\b(?:excluded|did\s+not\s+meet|ineligible|declined\s+to\s+participate|not\s+randomi[sz]ed|not\s+randomly\s+assigned|not\s+enrolled)\b", first_line):
        return "excluded", False, is_itt
    if re.search(r"\b(?:allocated\s+to|assigned\s+to|randomi[sz]ed\s+to|randomly\s+assigned\s+to)\b", first_line):
        return "allocated", False, is_itt
    if re.search(r"\b(?:randomi[sz]ed|randomly\s+assigned|enrolled\s+and\s+randomi[sz]ed|underwent\s+randomi[sz]ation)\b", first_line) and not re.search(r"\bin\s+error\b", first_line):
        return "randomized", False, is_itt
    if re.search(r"\b(?:lost\s+to\s+follow[- ]?up|discontinued|withdrew|dropped\s+out|withdrawn)\b", first_two):
        excl_anal = bool(re.search(r"\b(?:excluded\s+from\s+analys\w*|not\s+analys[ei]d|not\s+analyzed)\b", full_low))
        return "attrition", excl_anal, is_itt
    if re.search(r"\b(?:analys[ei]d|analyzed|included\s+in\s+(?:the\s+)?(?:primary\s+|final\s+|itt\s+)?analys\w*)\b", first_line):
        return "analyzed", False, is_itt
    return "unknown", False, is_itt


def _is_closed_box_drawing(d: dict[str, Any]) -> bool:
    """Return True if a PyMuPDF drawing represents a true rectangular flowchart box (not a connector arrow)."""
    items = d.get("items", [])
    if not items:
        return False
    ops = [it[0] for it in items]
    if "re" in ops:
        return True
    # Filled rectangular path or 4-segment closed orthogonal loop
    if d.get("fill") is not None and len(items) >= 3:
        return True
    line_items = [it for it in items if it[0] == "l"]
    if len(line_items) >= 4:
        r = d["rect"]
        # Verify lines actually trace top, bottom, left, AND right edges of the rect
        tol = 3.0
        has_top = any(abs(p1.y - r.y0) <= tol and abs(p2.y - r.y0) <= tol and abs(p2.x - p1.x) >= 0.6 * r.width for _, p1, p2 in line_items)
        has_bot = any(abs(p1.y - r.y1) <= tol and abs(p2.y - r.y1) <= tol and abs(p2.x - p1.x) >= 0.6 * r.width for _, p1, p2 in line_items)
        has_left = any(abs(p1.x - r.x0) <= tol and abs(p2.x - r.x0) <= tol and abs(p2.y - p1.y) >= 0.6 * r.height for _, p1, p2 in line_items)
        has_right = any(abs(p1.x - r.x1) <= tol and abs(p2.x - r.x1) <= tol and abs(p2.y - p1.y) >= 0.6 * r.height for _, p1, p2 in line_items)
        return has_top and has_bot and has_left and has_right
    # Rounded rectangle (lines + curves covering all 4 sides)
    if len(items) >= 6 and d.get("closePath"):
        return True
    return False


def extract_consort_boxes_from_page(page: pymupdf.Page, page_num: int) -> list[ConsortBox]:
    """Extract classified CONSORT flowchart boxes from a single PDF page."""
    txt = _norm_text(page.get_text())
    # Quick filter: page must mention at least two CONSORT flow concepts
    kw_hits = sum(
        bool(re.search(pat, txt, re.IGNORECASE))
        for pat in (
            r"\b(?:assessed\s+for\s+eligibility|screened)\b",
            r"\bexcluded\b",
            r"\b(?:randomi[sz]ed|randomly\s+assigned)\b",
            r"\b(?:allocated\s+to|assigned\s+to)\b",
            r"\b(?:analys[ei]d|analyzed)\b",
        )
    )
    if kw_hits < 3:
        return []

    pw, ph = page.rect.width, page.rect.height
    raw_rects: list[tuple[float, float, float, float]] = []
    for d in page.get_drawings():
        if not _is_closed_box_drawing(d):
            continue
        r = d["rect"]
        if r.width < 35.0 or r.height < 11.0:
            continue
        if r.width > 0.85 * pw or r.height > 0.55 * ph:
            continue
        raw_rects.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))

    # Deduplicate stroke+fill duplicate rects (IoU > 0.80)
    unique_rects: list[tuple[float, float, float, float]] = []
    for r in raw_rects:
        dup = False
        for u in unique_rects:
            ix0, iy0 = max(r[0], u[0]), max(r[1], u[1])
            ix1, iy1 = min(r[2], u[2]), min(r[3], u[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                ar = (r[2] - r[0]) * (r[3] - r[1])
                au = (u[2] - u[0]) * (u[3] - u[1])
                iou = inter / (ar + au - inter)
                if iou > 0.80:
                    dup = True
                    break
        if not dup:
            unique_rects.append(r)

    # Remove giant container boxes that enclose >= 2 other boxes
    leaf_rects: list[tuple[float, float, float, float]] = []
    for i, r in enumerate(unique_rects):
        enclosed = 0
        for j, o in enumerate(unique_rects):
            if i == j:
                continue
            if o[0] >= r[0] - 2 and o[1] >= r[1] - 2 and o[2] <= r[2] + 2 and o[3] <= r[3] + 2:
                enclosed += 1
        if enclosed < 2:
            leaf_rects.append(r)

    boxes: list[ConsortBox] = []
    for r in leaf_rects:
        clip = pymupdf.Rect(r[0] - 1.5, r[1] - 1.5, r[2] + 1.5, r[3] + 1.5)
        btxt = page.get_text("text", clip=clip).strip()
        if not btxt:
            continue
        stage, excl_anal, is_itt = _classify_consort_box(btxt)
        if stage == "unknown":
            continue
        cnt = _extract_consort_box_count(btxt, stage)
        if cnt is None or cnt < 0:
            continue
        first_line = _norm_text(btxt.splitlines()[0]) if btxt.splitlines() else _norm_text(btxt)
        arm_hint = re.sub(r"\b(?:allocated|assigned|randomi[sz]ed)\s+to\b", "", first_line, flags=re.IGNORECASE)
        arm_hint = _norm_arm_name(arm_hint)
        boxes.append(
            ConsortBox(
                page_num=page_num,
                rect=r,
                text=_norm_text(btxt),
                stage=stage,
                count=cnt,
                arm_hint=arm_hint,
                explicit_excluded_from_analysis=excl_anal,
                is_itt=is_itt,
                multi_reason=bool(MULTI_REASON_RX.search(btxt)),
            )
        )

    boxes.sort(key=lambda b: (b.rect[1], b.rect[0]))
    return boxes


def audit_consort_flow_boxes(
    boxes: list[ConsortBox],
    page_text: str = "",
    page: pymupdf.Page | None = None,
) -> list[dict[str, Any]]:
    """Run check (c): CONSORT flow-diagram box arithmetic closure."""
    if len(boxes) < 3:
        return []
    hits: list[dict[str, Any]] = []
    page_num = boxes[0].page_num
    page_multi_reason = bool(MULTI_REASON_RX.search(page_text))

    # Helper to check for unclassified/unboxed count annotations vertically between two y-bands
    def _has_intervening_unclassified_counts(
        y_lo: float, y_hi: float, x_lo: float, x_hi: float, known_boxes: list[ConsortBox]
    ) -> bool:
        if page is None:
            return False
        for b in page.get_text("blocks"):
            if b[6] != 0:
                continue
            bx0, by0, bx1, by1, btxt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), _norm_text(b[4])
            if not btxt:
                continue
            byc = 0.5 * (by0 + by1)
            bxc = 0.5 * (bx0 + bx1)
            if not (y_lo + 2.0 <= byc <= y_hi - 2.0 and x_lo <= bxc <= x_hi):
                continue
            # Skip blocks already inside a known classified box
            inside_known = any(
                kb.rect[0] - 4 <= bxc <= kb.rect[2] + 4 and kb.rect[1] - 4 <= byc <= kb.rect[3] + 4
                for kb in known_boxes
            )
            if inside_known:
                continue
            # Check if this stray block contains a patient/exclusion count
            if re.search(rf"\b[nN]\s*[=:]\s*({INT_TOKEN})\b", btxt) or re.search(
                rf"\b({INT_TOKEN})\s+(?:patients?|participants?|subjects?|people|individuals?|excluded|declined|ineligible|withdrew|not\s+consent|not\s+randomi[sz]ed|did\s+not)\b",
                btxt,
                re.IGNORECASE,
            ):
                return True
        return False

    # ------------------------------------------------------------------
    # (c1) Screening chain: Assessed -> [Excluded -> Eligible]* -> Randomized
    # ------------------------------------------------------------------
    alloc_boxes_all = [b for b in boxes if b.stage == "allocated"]
    min_alloc_y = min((b.rect[1] for b in alloc_boxes_all), default=1e9)
    spine_stages = [
        b
        for b in boxes
        if b.stage in ("assessed", "eligible", "randomized") and b.rect[1] <= min_alloc_y + 5.0
    ]
    spine_stages.sort(key=lambda b: b.rect[1])
    excluded_boxes = [b for b in boxes if b.stage == "excluded"]

    for idx in range(len(spine_stages) - 1):
        top = spine_stages[idx]
        bot = spine_stages[idx + 1]
        if bot.rect[1] <= top.rect[1] + 5.0:
            continue
        # Find excluded boxes situated vertically between top and bot
        mid_excl = [
            e
            for e in excluded_boxes
            if top.rect[1] - 5.0 <= e.rect[1] <= bot.rect[3] + 5.0
            and e.rect[3] >= top.rect[1]
            and e.rect[1] <= bot.rect[1] + 15.0
        ]
        # Require exactly one top-level total exclusion box (not a partial reason like bare "Ineligible"
        # when another exclusion box or unboxed "Declined" block may sit beside it!)
        if len(mid_excl) == 1 and not mid_excl[0].multi_reason and not page_multi_reason:
            excl = mid_excl[0]
            excl_first = excl.text.lower()
            is_total_excl = bool(
                re.search(r"\b(?:excluded|not\s+randomi[sz]ed|not\s+enrolled|did\s+not\s+meet\s+eligibility)\b", excl_first)
            )
            if not is_total_excl:
                continue
            if _has_intervening_unclassified_counts(
                top.rect[3], bot.rect[1], 0.0, 1e9, [top, bot, excl]
            ):
                continue
            expected_next = top.count - excl.count
            diff = abs(expected_next - bot.count)
            # Only flag if discrepancy >= 3 AND bot is strictly different from expected
            if diff >= 3 and top.count >= 10:
                ev = {
                    "check": "consort_screening_arithmetic",
                    "page": page_num,
                    "top_stage": top.stage,
                    "top_count": top.count,
                    "top_text": top.text[:160],
                    "excluded_count": excl.count,
                    "excluded_text": excl.text[:160],
                    "next_stage": bot.stage,
                    "next_count": bot.count,
                    "next_text": bot.text[:160],
                    "expected_next": expected_next,
                    "discrepancy": bot.count - expected_next,
                }
                hits.append(
                    {
                        "module": "cross_modal_v11",
                        "rule": "cross_modal_consort_table_closure",
                        "subrule": "consort_flow_arithmetic",
                        "score": 0.96,
                        "summary": (
                            f"CONSORT flow arithmetic mismatch on p.{page_num}: "
                            f"{top.stage} ({top.count}) - excluded ({excl.count}) = {expected_next} "
                            f"!= {bot.stage} ({bot.count})"
                        ),
                        "evidence": ev,
                    }
                )

    # ------------------------------------------------------------------
    # (c2) Randomized != sum(Allocated to arms)
    # ------------------------------------------------------------------
    rand_boxes = [b for b in boxes if b.stage == "randomized" and b.rect[1] <= min_alloc_y + 5.0]
    alloc_boxes = [b for b in boxes if b.stage == "allocated"]
    if len(rand_boxes) == 1 and len(alloc_boxes) >= 2:
        rand = rand_boxes[0]
        # Group allocated boxes directly below rand in the same horizontal tier
        below_alloc = [a for a in alloc_boxes if a.rect[1] >= rand.rect[3] - 5.0]
        if below_alloc:
            min_y = min(a.rect[1] for a in below_alloc)
            tier_alloc = [a for a in below_alloc if abs(a.rect[1] - min_y) <= 35.0]
            # Verify no excluded/withdrew/attrition box or unboxed count sits between rand and tier_alloc
            attr_boxes_all = [b for b in boxes if b.stage == "attrition"]
            intervening_excl = [
                e
                for e in (excluded_boxes + attr_boxes_all)
                if rand.rect[3] - 3.0 <= e.rect[1] <= min_y + 3.0
            ]
            has_unboxed_between = _has_intervening_unclassified_counts(
                rand.rect[3], min_y, 0.0, 1e9, [rand, *tier_alloc]
            )
            if len(tier_alloc) >= 2 and not intervening_excl and not has_unboxed_between:
                alloc_sum = sum(a.count for a in tier_alloc)
                diff = abs(rand.count - alloc_sum)
                if diff >= 3 and rand.count >= 10:
                    ev = {
                        "check": "consort_randomized_vs_allocated_sum",
                        "page": page_num,
                        "randomized_count": rand.count,
                        "randomized_text": rand.text[:160],
                        "allocated_arms": [
                            {"count": a.count, "text": a.text[:140]} for a in tier_alloc
                        ],
                        "allocated_sum": alloc_sum,
                        "discrepancy": alloc_sum - rand.count,
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_consort_table_closure",
                            "subrule": "consort_flow_arithmetic",
                            "score": 0.97,
                            "summary": (
                                f"CONSORT allocation sum mismatch on p.{page_num}: "
                                f"randomized ({rand.count}) != sum(allocated arms) ({alloc_sum})"
                            ),
                            "evidence": ev,
                        }
                    )

    # ------------------------------------------------------------------
    # (c3) Within-arm closure: Analyzed > Allocated, OR
    #      Allocated - sum(Exclusions in arm column) != Analyzed (respecting ITT!)
    # ------------------------------------------------------------------
    anal_boxes = [b for b in boxes if b.stage == "analyzed"]
    attr_boxes = [b for b in boxes if b.stage == "attrition"]
    rollin_rx = re.compile(
        r"\b(?:included\s+from|added\s+from|rolled\s+in|roll[- ]?in|phase\s*1[ab]?|"
        r"cross(?:ed)?[- ]?over|switched\s+from|pooled|expanded|extension|safety)\b",
        re.IGNORECASE,
    )

    def _nearest_alloc(target: ConsortBox) -> ConsortBox | None:
        txc = 0.5 * (target.rect[0] + target.rect[2])
        best = None
        best_dx = 1e9
        for a in alloc_boxes:
            if a.rect[3] > target.rect[1] + 5.0:
                continue
            axc = 0.5 * (a.rect[0] + a.rect[2])
            dx = abs(txc - axc)
            if dx < best_dx:
                best_dx = dx
                best = a
        if best is None:
            return None
        w_min = min(best.rect[2] - best.rect[0], target.rect[2] - target.rect[0])
        overlap = max(0.0, min(best.rect[2], target.rect[2]) - max(best.rect[0], target.rect[0]))
        if overlap < 0.35 * w_min and best_dx > 45.0:
            return None
        return best

    # Assign every exclusion box below alloc_boxes to AT MOST ONE arm column:
    # either the arm whose center is nearest (if aligned) or the arm whose center stem
    # sits immediately to the left of a right-hanging side-branch box.
    alloc_sorted_x = sorted(alloc_boxes, key=lambda a: a.rect[0])

    def _owner_alloc_for_excl(b: ConsortBox) -> ConsortBox | None:
        bx0, bx1 = b.rect[0], b.rect[2]
        bxc = 0.5 * (bx0 + bx1)
        # 1) If box is directly centered under an arm (overlap >= 60% of box width), bind to that arm
        best_direct = None
        best_ov = 0.0
        bw = max(1.0, bx1 - bx0)
        for a in alloc_sorted_x:
            if a.rect[3] > b.rect[1] + 5.0:
                continue
            ov = max(0.0, min(a.rect[2], bx1) - max(a.rect[0], bx0)) / bw
            if ov > best_ov:
                best_ov = ov
                best_direct = a
        if best_direct is not None and best_ov >= 0.65:
            return best_direct
        # 2) Right-hanging side-branch box: find the rightmost arm whose center stem is <= b.x0 + 15
        right_stem_owner = None
        for a in alloc_sorted_x:
            if a.rect[3] > b.rect[1] + 5.0:
                continue
            axc = 0.5 * (a.rect[0] + a.rect[2])
            if axc <= bx0 + 18.0:
                right_stem_owner = a
        if right_stem_owner is not None:
            return right_stem_owner
        return _nearest_alloc(b)

    for alloc in alloc_boxes:
        ax0, ay0, ax1, ay1 = alloc.rect
        # Find analyzed boxes strictly belonging to THIS arm column (nearest-column binding)
        col_anal = [an for an in anal_boxes if _nearest_alloc(an) is alloc]
        if not col_anal:
            continue
        col_anal.sort(key=lambda b: b.rect[1])
        anal = col_anal[0]

        # Skip if the analyzed box explicitly notes roll-in / Phase 1b / crossover additions
        if rollin_rx.search(anal.text):
            continue

        # Impossible: Analyzed > Allocated by >= 3
        if anal.count > alloc.count + 2:
            ev = {
                "check": "consort_analyzed_exceeds_allocated",
                "page": page_num,
                "allocated_count": alloc.count,
                "allocated_text": alloc.text[:160],
                "analyzed_count": anal.count,
                "analyzed_text": anal.text[:160],
                "discrepancy": anal.count - alloc.count,
            }
            hits.append(
                {
                    "module": "cross_modal_v11",
                    "rule": "cross_modal_consort_table_closure",
                    "subrule": "consort_flow_arithmetic",
                    "score": 0.98,
                    "summary": (
                        f"CONSORT impossible arm count on p.{page_num}: "
                        f"analyzed ({anal.count}) exceeds allocated ({alloc.count})"
                    ),
                    "evidence": ev,
                }
            )
            continue

        # Check explicit exclusions in this arm column between alloc and anal
        # (Skip ITT where Analyzed == Allocated despite discontinued/lost to follow-up!)
        if anal.count == alloc.count or anal.is_itt or page_multi_reason:
            continue

        # Collect ALL exclusion boxes owned exclusively by this arm between alloc and anal
        col_excls = [
            b
            for b in (attr_boxes + excluded_boxes)
            if ay1 - 3.0 <= b.rect[1] <= anal.rect[1] + 3.0
            and (b.stage == "excluded" or b.explicit_excluded_from_analysis)
            and not b.multi_reason
            and _owner_alloc_for_excl(b) is alloc
        ]
        # Require at least one explicit "excluded from analysis" box to ensure this is a complete accounting
        if any(b.explicit_excluded_from_analysis for b in col_excls):
            # Also skip if there are other attrition boxes (e.g. "did not receive") in the same arm column
            other_attr = [
                at
                for at in attr_boxes
                if at not in col_excls
                and ay1 - 3.0 <= at.rect[1] <= anal.rect[1] + 3.0
                and _nearest_alloc(at) is alloc
            ]
            if other_attr:
                continue
            total_excl = sum(b.count for b in col_excls)
            expected_anal = alloc.count - total_excl
            if abs(expected_anal - anal.count) >= 3:
                ev = {
                    "check": "consort_allocated_minus_excluded_vs_analyzed",
                    "page": page_num,
                    "allocated_count": alloc.count,
                    "allocated_text": alloc.text[:160],
                    "excluded_boxes": [{"count": b.count, "text": b.text[:140]} for b in col_excls],
                    "excluded_total": total_excl,
                    "analyzed_count": anal.count,
                    "analyzed_text": anal.text[:160],
                    "expected_analyzed": expected_anal,
                    "discrepancy": anal.count - expected_anal,
                }
                hits.append(
                    {
                        "module": "cross_modal_v11",
                        "rule": "cross_modal_consort_table_closure",
                        "subrule": "consort_flow_arithmetic",
                        "score": 0.95,
                        "summary": (
                            f"CONSORT arm arithmetic mismatch on p.{page_num}: "
                            f"allocated ({alloc.count}) - excluded ({total_excl}) = "
                            f"{expected_anal} != analyzed ({anal.count})"
                        ),
                        "evidence": ev,
                    }
                )

    return hits


# =============================================================================
# PART 5: JATS XML COHORT & TABLE PARSER
# =============================================================================


def _cell_text(elem: Any) -> str:
    """Extract cell text while stripping footnote superscripts that corrupt numbers."""
    parts: list[str] = []

    def walk(node: Any) -> None:
        tag = node.tag.split("}")[-1] if isinstance(node.tag, str) else ""
        if tag in ("sup", "xref"):
            # Keep tail, skip footnote marker inside <sup>/<xref>
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
        if node.tail:
            parts.append(node.tail)

    walk(elem)
    return _norm_text(" ".join(parts))


def _expand_table_rows(rows_elems: list[Any]) -> list[list[str]]:
    """Expand colspan/rowspan in a JATS table section into a rectangular grid."""
    grid: list[list[str | None]] = []
    for r_idx, tr in enumerate(rows_elems):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in tr:
            tag = cell.tag.split("}")[-1] if isinstance(cell.tag, str) else ""
            if tag not in ("th", "td"):
                continue
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            try:
                cs = max(1, int(cell.attrib.get("colspan", "1")))
            except ValueError:
                cs = 1
            try:
                rs = max(1, int(cell.attrib.get("rowspan", "1")))
            except ValueError:
                rs = 1
            txt = _cell_text(cell)
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                row = grid[r_idx + dr]
                while len(row) < c_idx + cs:
                    row.append(None)
                for dc in range(cs):
                    row[c_idx + dc] = txt
            c_idx += cs
    max_cols = max((len(r) for r in grid), default=0)
    return [[c or "" for c in r] + [""] * (max_cols - len(r)) for r in grid]


HEADER_N_RX = re.compile(
    rf"(?:\(\s*[nN]\s*[=:]\s*({INT_TOKEN})\s*\)|\b[nN]\s*[=:]\s*({INT_TOKEN})\b)"
)

TOTAL_COL_RX = re.compile(
    r"^(?:total|overall|all\s+patients?|all\s+participants?|all\s+subjects?|entire\s+cohort|combined)\b",
    re.IGNORECASE,
)

STAT_COL_RX = re.compile(
    r"^(?:p[- ]?value|p|hr|or|rr|difference|95%\s*ci|ci|smd|characteristic|variable|parameter|outcome|endpoint|subgroups?)\b",
    re.IGNORECASE,
)


def parse_jats_tables(root: Any) -> list[ParsedTable]:
    """Parse all JATS XML <table-wrap> elements and extract arm header counts."""
    tables: list[ParsedTable] = []
    for wrap in root.findall(".//{*}table-wrap"):
        label = _norm_text(" ".join(wrap.findtext("{*}label") or "" for _ in [0]))
        cap_el = wrap.find("{*}caption")
        caption = _norm_text(" ".join(cap_el.itertext())) if cap_el is not None else ""
        foot_el = wrap.find("{*}table-wrap-foot")
        footnotes = _norm_text(" ".join(foot_el.itertext())) if foot_el is not None else ""

        ctx = f"{label} {caption} {footnotes}"
        tbl = wrap.find(".//{*}table")
        if tbl is None:
            continue

        thead = tbl.find("{*}thead")
        tbody = tbl.find("{*}tbody")
        head_rows = list(thead.findall("{*}tr")) if thead is not None else []
        body_rows = list(tbody.findall("{*}tr")) if tbody is not None else list(tbl.findall("{*}tr"))
        if not head_rows and body_rows:
            head_rows = body_rows[:1]
            body_rows = body_rows[1:]
        if not head_rows:
            continue

        hgrid = _expand_table_rows(head_rows)
        if not hgrid:
            continue
        ncols = len(hgrid[0])

        # Build composite column headers across header rows
        col_headers: list[str] = []
        for c in range(ncols):
            parts = []
            for r in range(len(hgrid)):
                val = hgrid[r][c].strip()
                if val and (not parts or val != parts[-1]):
                    parts.append(val)
            col_headers.append(" ".join(parts))

        arm_counts: dict[str, int] = {}
        total_n: int | None = None

        for col_idx, hdr in enumerate(col_headers):
            if col_idx == 0 and not HEADER_N_RX.search(hdr):
                continue
            if STAT_COL_RX.search(hdr):
                continue
            m = HEADER_N_RX.search(hdr)
            if not m:
                continue
            n_val = _parse_int_token(m.group(1) or m.group(2))
            if n_val is None or n_val <= 0:
                continue
            name_clean = HEADER_N_RX.sub("", hdr).strip(" ,:;()-")
            if TOTAL_COL_RX.search(name_clean):
                total_n = n_val
            elif name_clean:
                # Avoid duplicate column header overriding cleanly
                if name_clean not in arm_counts:
                    arm_counts[name_clean] = n_val

        # Classify role of table
        low_ctx = ctx.lower()
        if CROSSOVER_EXPANSION_RX.search(low_ctx) or re.search(
            r"\b(?:subgroup|sensitivity\s+analys|per[- ]protocol|supplement|appendix|meta[- ]?analy|pooled)\b",
            low_ctx,
        ):
            role = "skip"
        elif re.search(r"\btable\s*1\b", label.lower()) or re.search(
            r"\b(?:baseline|demographic|patient\s+characteristics|clinical\s+characteristics|characteristics\s+of\s+(?:the\s+)?(?:patients|participants))\b",
            caption.lower(),
        ):
            role = "baseline"
        elif re.search(r"\btable\s*[2-9]\b", label.lower()) and arm_counts:
            role = "efficacy"
        else:
            role = "skip"

        if arm_counts or total_n is not None:
            tables.append(
                ParsedTable(
                    label=label or "Table",
                    caption=caption,
                    footnotes=footnotes,
                    role=role,
                    arm_counts=arm_counts,
                    total_n=total_n,
                    raw_headers=col_headers,
                )
            )
    return tables


RANDOMIZED_TOTAL_RX = re.compile(
    rf"\b(?:a\s+total\s+of\s+)?({INT_TOKEN})\s+{PEOPLE_NOUN}\s+"
    r"(?:were\s+(?:randomi[sz]ed|randomly\s+assigned|enrolled\s+and\s+randomi[sz]ed)|underwent\s+randomi[sz]ation)\b|"
    rf"\b(?:we\s+)?(?:randomi[sz]ed|randomly\s+assigned)\s+(?:a\s+total\s+of\s+)?({INT_TOKEN})\s+{PEOPLE_NOUN}\b",
    re.IGNORECASE,
)

# e.g., "(210 to Drug A and 205 to placebo)" or "Drug A (n = 210) or placebo (n = 205)"
ASSIGNED_PAIR_RX = re.compile(
    r"(?:randomly\s+assigned|randomi[sz]ed|allocated)[^.]{0,120}?"
    rf"([A-Za-z][A-Za-z0-9 +/\-]{{1,40}}?)\s*\(\s*[nN]\s*=\s*({INT_TOKEN})\s*\)"
    r"\s*(?:,|and|or|vs\.?|versus)\s*"
    rf"([A-Za-z][A-Za-z0-9 +/\-]{{1,40}}?)\s*\(\s*[nN]\s*=\s*({INT_TOKEN})\s*\)",
    re.IGNORECASE,
)

ASSIGNED_TO_PAIR_RX = re.compile(
    rf"\(\s*({INT_TOKEN})\s+(?:patients?\s+)?(?:to|in)\s+([A-Za-z][A-Za-z0-9 +/\-]{{1,40}}?)"
    r"\s*(?:,|and|;)\s*"
    rf"({INT_TOKEN})\s+(?:patients?\s+)?(?:to|in)\s+([A-Za-z][A-Za-z0-9 +/\-]{{1,40}}?)\s*\)",
    re.IGNORECASE,
)


def parse_jats_stated_cohorts(root: Any) -> dict[str, Any]:
    """Extract stated randomized total N and per-arm N from JATS Abstract + Methods + Results."""
    abstract_txt = _norm_text(
        " ".join(" ".join(el.itertext()) for el in root.findall(".//{*}abstract"))
    )
    methods_txt = ""
    results_txt = ""
    for sec in root.findall(".//{*}body/{*}sec"):
        title = _norm_text(sec.findtext("{*}title") or "").lower()
        stxt = _norm_text(" ".join(sec.itertext()))
        if any(k in title for k in ("method", "patient", "design", "study", "trial", "cohort")):
            methods_txt += " " + stxt
        elif any(k in title for k in ("result", "participant", "patient", "enrollment", "flow")):
            results_txt += " " + stxt

    # Primary text for randomized total: Abstract first, then Methods/Results
    search_txt = f"{abstract_txt} {methods_txt[:4000]} {results_txt[:3000]}"
    title_txt = _norm_text(
        " ".join(" ".join(el.itertext()) for el in root.findall(".//{*}article-title"))
    )
    is_non_trial = bool(NON_TRIAL_RX.search(f"{title_txt} {abstract_txt[:600]}"))

    total_candidates: list[int] = []
    for m in RANDOMIZED_TOTAL_RX.finditer(search_txt):
        tok = m.group(1) or m.group(2)
        val = _parse_int_token(tok)
        if val is not None and val >= 10:
            # Exclude sample-size calculation sentences ("needed to enroll 500 patients", "power")
            ctx = search_txt[max(0, m.start() - 60) : min(len(search_txt), m.end() + 40)]
            if re.search(r"\b(?:power|sample\s+size|planned|target|estimated|detect|hypothes|alpha|beta|calculat)\b", ctx, re.IGNORECASE):
                continue
            total_candidates.append(val)

    # Require unique unambiguous stated randomized total (or unanimous across mentions)
    stated_total = total_candidates[0] if len(set(total_candidates)) == 1 else None

    stated_arms: dict[str, int] = {}
    for m in ASSIGNED_PAIR_RX.finditer(search_txt):
        a1 = m.group(1).strip()
        n1 = _parse_int_token(m.group(2)) or 0
        a2 = m.group(3).strip()
        n2 = _parse_int_token(m.group(4)) or 0
        if n1 >= 5 and n2 >= 5:
            if stated_total is None or abs((n1 + n2) - stated_total) <= 2:
                stated_arms[a1] = n1
                stated_arms[a2] = n2
                if stated_total is None:
                    stated_total = n1 + n2
                break
    if not stated_arms:
        for m in ASSIGNED_TO_PAIR_RX.finditer(search_txt):
            n1 = _parse_int_token(m.group(1)) or 0
            a1 = m.group(2).strip()
            n2 = _parse_int_token(m.group(3)) or 0
            a2 = m.group(4).strip()
            if n1 >= 5 and n2 >= 5:
                if stated_total is None or abs((n1 + n2) - stated_total) <= 2:
                    stated_arms[a1] = n1
                    stated_arms[a2] = n2
                    if stated_total is None:
                        stated_total = n1 + n2
                    break

    fig_captions = [
        _norm_text(" ".join(cap.itertext()))
        for cap in root.findall(".//{*}fig/{*}caption")
    ]

    return {
        "title": title_txt,
        "abstract": abstract_txt,
        "stated_total": stated_total,
        "stated_arms": stated_arms,
        "fig_captions": fig_captions,
        "is_non_trial": is_non_trial,
    }


def audit_consort_vs_tables(
    stated_total: int | None,
    stated_arms: dict[str, int],
    consort_boxes: list[ConsortBox],
    tables: list[ParsedTable],
    paper_context: str = "",
) -> list[dict[str, Any]]:
    """Run CONSORT / Abstract-Methods vs Downstream Table checks (a) and (b)."""
    if NON_TRIAL_RX.search(paper_context):
        return []
    hits: list[dict[str, Any]] = []

    # Supplement stated randomized total/arms with unambiguous CONSORT boxes
    eff_total = stated_total
    eff_arms = dict(stated_arms)
    rand_boxes = [b for b in consort_boxes if b.stage == "randomized"]
    alloc_boxes = [b for b in consort_boxes if b.stage == "allocated"]
    if eff_total is None and len(rand_boxes) == 1:
        eff_total = rand_boxes[0].count
    if not eff_arms and len(alloc_boxes) >= 2:
        for ab in alloc_boxes:
            if ab.arm_hint:
                eff_arms[ab.arm_hint] = ab.count

    baseline_tables = [t for t in tables if t.role == "baseline"]
    efficacy_tables = [t for t in tables if t.role == "efficacy"]

    # ------------------------------------------------------------------
    # Check (a): Table 1 (baseline) arm n exceeds stated randomized N
    # ------------------------------------------------------------------
    for t1 in baseline_tables:
        if CROSSOVER_EXPANSION_RX.search(f"{t1.caption} {t1.footnotes}"):
            continue
        # Compare individual matched arms
        matched_exceed = []
        if eff_arms and t1.arm_counts:
            for t1_arm, t1_n in t1.arm_counts.items():
                best_ref = None
                best_sim = 0.0
                for ref_arm in eff_arms:
                    sim = _arm_similarity(t1_arm, ref_arm)
                    if sim > best_sim:
                        best_sim = sim
                        best_ref = ref_arm
                if best_ref is not None and best_sim >= 0.65:
                    ref_n = eff_arms[best_ref]
                    if t1_n > ref_n + 2 and t1_n > ref_n * 1.01:
                        matched_exceed.append(
                            {
                                "table1_arm": t1_arm,
                                "table1_n": t1_n,
                                "stated_arm": best_ref,
                                "stated_n": ref_n,
                                "excess": t1_n - ref_n,
                            }
                        )
        if matched_exceed:
            ev = {
                "check": "consort_table1_arm_exceeds_randomized",
                "table_label": t1.label,
                "table_caption": t1.caption[:200],
                "stated_total": eff_total,
                "stated_arms": eff_arms,
                "table1_arms": t1.arm_counts,
                "exceeding_arms": matched_exceed,
            }
            m0 = matched_exceed[0]
            hits.append(
                {
                    "module": "cross_modal_v11",
                    "rule": "cross_modal_consort_table_closure",
                    "subrule": "consort_table1_exceeds_randomized",
                    "score": 0.96,
                    "summary": (
                        f"{t1.label} arm '{m0['table1_arm']}' n={m0['table1_n']} exceeds "
                        f"stated randomized '{m0['stated_arm']}' N={m0['stated_n']} (+{m0['excess']})"
                    ),
                    "evidence": ev,
                }
            )
            continue

        # Compare Table 1 total or sum of mutually exclusive arms against stated total randomized N
        if eff_total is not None and eff_total >= 20:
            t1_sum = t1.total_n if t1.total_n is not None else (sum(t1.arm_counts.values()) if len(t1.arm_counts) >= 2 else None)
            # Guard against Table 1 containing an extra healthy-control/reference group or multi-cohort columns
            has_extra_ref = any(
                re.search(r"\b(?:healthy|normal|reference|non[- ]?random|screen\s+fail|unrandom|external|historical)\b", k, re.IGNORECASE)
                for k in t1.arm_counts
            )
            # Guard against nested subgroup + full-population columns in the same Table 1
            # (e.g., CheckMate 649: "PD-L1 CPS>=5 Arm A (473), Arm B (482)" + "All Randomly Assigned Arm A (789), Arm B (792)" where 789+792 == 1581!)
            has_nested_cohort_cols = False
            if t1.total_n is None and len(t1.arm_counts) >= 4:
                vals = list(t1.arm_counts.values())
                # Check if any contiguous 2- or 3-column block already sums to eff_total (within 2)
                for width in (2, 3):
                    for s_i in range(0, len(vals) - width + 1):
                        if abs(sum(vals[s_i : s_i + width]) - eff_total) <= 2:
                            has_nested_cohort_cols = True
                            break
                    if has_nested_cohort_cols:
                        break
            if (
                t1_sum is not None
                and not has_extra_ref
                and not has_nested_cohort_cols
                and t1_sum > eff_total + 2
                and t1_sum > eff_total * 1.01
                # Guard: if we have stated_arms, ensure Table 1 doesn't have more columns (e.g. stratified subcolumns)
                and (not eff_arms or len(t1.arm_counts) <= len(eff_arms))
            ):
                ev = {
                    "check": "consort_table1_total_exceeds_randomized",
                    "table_label": t1.label,
                    "table_caption": t1.caption[:200],
                    "stated_randomized_total": eff_total,
                    "table1_total_or_arm_sum": t1_sum,
                    "table1_arms": t1.arm_counts,
                    "excess": t1_sum - eff_total,
                }
                hits.append(
                    {
                        "module": "cross_modal_v11",
                        "rule": "cross_modal_consort_table_closure",
                        "subrule": "consort_table1_exceeds_randomized",
                        "score": 0.95,
                        "summary": (
                            f"{t1.label} baseline N={t1_sum} exceeds stated randomized "
                            f"total N={eff_total} (+{t1_sum - eff_total})"
                        ),
                        "evidence": ev,
                    }
                )

    # ------------------------------------------------------------------
    # Check (b): Downstream Table 2/3 efficacy arm n exceeds Table 1 baseline n
    # ------------------------------------------------------------------
    if baseline_tables and efficacy_tables:
        t1 = baseline_tables[0]
        if len(t1.arm_counts) >= 2 and not CROSSOVER_EXPANSION_RX.search(f"{t1.caption} {t1.footnotes}"):
            t1_sum = sum(t1.arm_counts.values())
            for tk in efficacy_tables:
                if len(tk.arm_counts) != len(t1.arm_counts):
                    continue
                if CROSSOVER_EXPANSION_RX.search(f"{tk.caption} {tk.footnotes}"):
                    continue
                # Match every arm in tk to a distinct arm in t1
                matched_pairs: list[tuple[str, int, str, int]] = []
                used_t1: set[str] = set()
                all_matched = True
                for k_arm, k_n in tk.arm_counts.items():
                    best_t1 = None
                    best_sim = 0.0
                    for b_arm in t1.arm_counts:
                        if b_arm in used_t1:
                            continue
                        sim = _arm_similarity(k_arm, b_arm)
                        if sim > best_sim:
                            best_sim = sim
                            best_t1 = b_arm
                    if best_t1 is None or best_sim < 0.70:
                        all_matched = False
                        break
                    used_t1.add(best_t1)
                    matched_pairs.append((k_arm, k_n, best_t1, t1.arm_counts[best_t1]))
                if not all_matched:
                    continue

                tk_sum = sum(k_n for _, k_n, _, _ in matched_pairs)
                exceeding = [
                    {
                        "downstream_arm": k_arm,
                        "downstream_n": k_n,
                        "table1_arm": b_arm,
                        "table1_n": b_n,
                        "excess": k_n - b_n,
                    }
                    for k_arm, k_n, b_arm, b_n in matched_pairs
                    if k_n > b_n + 2 and k_n > b_n * 1.01
                ]
                # Guard against pure as-treated swap (where one arm gains k and the other loses k, so sum == t1_sum)
                # Require either total sum ALSO increases by >= 3 OR an arm jumps without an equal opposite drop!
                if exceeding and (
                    tk_sum > t1_sum + 2
                    or (
                        abs(tk_sum - t1_sum) > 1
                        and not re.search(r"\b(?:safety|as[- ]treated|received)\b", f"{tk.caption} {tk.footnotes}", re.IGNORECASE)
                    )
                ):
                    e0 = exceeding[0]
                    ev = {
                        "check": "consort_efficacy_exceeds_baseline",
                        "baseline_table": t1.label,
                        "downstream_table": tk.label,
                        "downstream_caption": tk.caption[:200],
                        "table1_arms": t1.arm_counts,
                        "downstream_arms": tk.arm_counts,
                        "table1_sum": t1_sum,
                        "downstream_sum": tk_sum,
                        "exceeding_arms": exceeding,
                    }
                    hits.append(
                        {
                            "module": "cross_modal_v11",
                            "rule": "cross_modal_consort_table_closure",
                            "subrule": "consort_efficacy_exceeds_baseline",
                            "score": 0.96,
                            "summary": (
                                f"{tk.label} arm '{e0['downstream_arm']}' n={e0['downstream_n']} exceeds "
                                f"{t1.label} baseline '{e0['table1_arm']}' n={e0['table1_n']} (+{e0['excess']})"
                            ),
                            "evidence": ev,
                        }
                    )

    return hits


# =============================================================================
# TOP-LEVEL ENTRY POINTS
# =============================================================================


def scan_paper(
    *,
    pdf_path: Path | str | None = None,
    xml_path: Path | str | None = None,
    enable_consort: bool = True,
) -> list[dict[str, Any]]:
    """Run all Pillar 5 cross-modal closure checks on a paper's PDF and/or JATS XML.

    Returns a list of structured hit dicts with keys:
      module, rule, subrule, scanner_name, score, summary, evidence, fingerprint.
    """
    hits: list[dict[str, Any]] = []
    tables: list[ParsedTable] = []
    stated: dict[str, Any] = {
        "title": "",
        "abstract": "",
        "stated_total": None,
        "stated_arms": {},
        "fig_captions": [],
        "is_non_trial": False,
    }

    if xml_path is not None:
        xp = Path(xml_path)
        if xp.is_file():
            try:
                root = ET.parse(xp).getroot()
                tables = parse_jats_tables(root)
                stated = parse_jats_stated_cohorts(root)
            except Exception:
                pass

    paper_ctx = f"{stated['title']} {stated['abstract']}"
    table1 = next((t for t in tables if t.role == "baseline"), None)
    table1_arms = table1.arm_counts if table1 else {}
    table1_total = (
        table1.total_n
        if table1 and table1.total_n is not None
        else (sum(table1_arms.values()) if len(table1_arms) >= 2 else None)
    )

    all_km_panels: list[KMPanel] = []
    all_consort_boxes: list[ConsortBox] = []

    if pdf_path is not None:
        pp = Path(pdf_path)
        if pp.is_file():
            try:
                with pymupdf.open(pp) as doc:
                    disable_struct_tree(doc)
                    for idx in range(min(len(doc), MAX_PDF_PAGES)):
                        page = doc[idx]
                        if not page_stream_safe(page):
                            continue
                        pnum = idx + 1
                        km_panels = _extract_km_panels_from_page(
                            page, pnum, stated["fig_captions"]
                        )
                        all_km_panels.extend(km_panels)

                        if enable_consort:
                            cboxes = extract_consort_boxes_from_page(page, pnum)
                            if cboxes:
                                all_consort_boxes.extend(cboxes)
                                hits.extend(
                                    audit_consort_flow_boxes(
                                        cboxes, _norm_text(page.get_text()), page=page
                                    )
                                )
            finally:
                shrink_store()

    if all_km_panels:
        hits.extend(
            audit_km_panels(
                all_km_panels,
                table1_arms=table1_arms,
                table1_total=table1_total,
                paper_context=paper_ctx,
            )
        )

    if enable_consort and (tables or all_consort_boxes):
        hits.extend(
            audit_consort_vs_tables(
                stated_total=stated["stated_total"],
                stated_arms=stated["stated_arms"],
                consort_boxes=all_consort_boxes,
                tables=tables,
                paper_context=paper_ctx,
            )
        )

    # Deduplicate and stamp canonical scanner_name + deterministic fingerprint
    deduped: list[dict[str, Any]] = []
    seen_fp: set[str] = set()
    for h in hits:
        rule = h["rule"]
        h["scanner_name"] = f"batch_v11/{rule}"
        fp = _fingerprint({"rule": rule, "subrule": h.get("subrule"), "evidence": h.get("evidence")})
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        h["fingerprint"] = fp
        deduped.append(h)

    return deduped
