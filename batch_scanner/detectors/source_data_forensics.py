"""Screen labeled workbook columns. Stream each sheet twice for formula and cached values."""

import csv
import hashlib
import math
import random
import re
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from itertools import islice
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula
from scipy.special import ndtri

SUMMARY = re.compile(
    r"\b(mean\d*|avg\d*|ave\d*|av|average[a-z]?|sd|sem|stdev|se|median|sum|total|ratio|"
    r"normalized|fold|time|index|id|date|dose|concentration|composite|score|all\d+)\b|"
    r"(?:^|[\s_-])(?:ave|avg|mean|av)(?:$|[\s_\d-])",
    re.IGNORECASE,
)
SD_HEADER = re.compile(r"\b(?:sd|sem|stdev|se|std\.?\s*dev\.?|error)\b", re.IGNORECASE)
INTERVAL = re.compile(
    r"\b(ci|lci|uci|lower|upper|lo|hi|min|max|iqr|est|estimate|diff|margin|bound|confidence interval)\b",
    re.IGNORECASE,
)
CONTROL_HEADER = re.compile(
    r"\b(control|ctrl|wt|wild[\s_-]?type|dmso|vehicle|veh|mock|untreated|unstimulated|uninfected|"
    r"baseline|blank|pbs|saline|sham|buffer|media|medium|standard|ref(?:erence)?|normal|healthy|"
    r"empty|vector|ev|scramble[d]?|scr|shctrl|sictrl|sinc|shnc|nc|nt|non[\s_-]?targeting|naive|"
    r"input|igg|isotype|gapdh|actin|tubulin|dapi|neg(?:ative)?|pos(?:itive)?)\b",
    re.IGNORECASE,
)
DUP_STAT_AXIS_HEADER = re.compile(
    r"\b(conc(?:entration)?|dose|time|sec(?:onds?)?|min(?:utes?)?|hrs?|hours?|days?|years?|age|"
    r"nm|um|mm|cm|ml|ul|mg|ug|ng|pg|mol|mmolar|umolar|kda|bp|kb|mb|temp(?:erature)?|deg|celsius|"
    r"kelvin|fahrenheit|wavelength|mass|mz|index|rank|order|bin|position|coord(?:inate)?|x|y|z|"
    r"axis|standard|calibration|p[\s._-]?(?:val(?:ue)?|adj(?:usted)?|format)|padj|pval|pvalue|"
    r"adj[\s._-]?p|q[\s._-]?val(?:ue)?|qval|qvalue|fdr|bonferroni|bh|z[\s._-]?score|"
    r"r[\s._-]?squared?|r2|adj(?:usted)?[\s._-]?r|expected|prob(?:ability|abilities)?)\b",
    re.IGNORECASE,
)
PVAL_HEADER = re.compile(
    r"\b(p[\s._-]?(?:val(?:ue)?|adj(?:usted)?|format)|padj|pval|pvalue|adj[\s._-]?p|"
    r"q[\s._-]?val(?:ue)?|qval|qvalue|fdr|bonferroni|bh)\b",
    re.IGNORECASE,
)


def _benign_duplicate_header_pair(la, lb, same_sheet):
    na = normalized(la or "")
    nb = normalized(lb or "")
    if same_sheet and (not na or not nb or na == nb):
        return True
    if not same_sheet and na and na == nb and CONTROL_HEADER.search(na):
        return True
    ra = (la or "").strip().lower()
    rb = (lb or "").strip().lower()
    if (ra.startswith("neg|") and rb.startswith("pos|") and ra[4:] == rb[4:]) or (
        ra.startswith("pos|") and rb.startswith("neg|") and ra[4:] == rb[4:]
    ):
        return True
    if {ra, rb} == {"avgp", "topoavgp"}:
        return True
    if len(ra) > 2 and len(ra) == len(rb) and ra[:-2] == rb[:-2]:
        if {ra[-2:], rb[-2:]} in ({".x", ".y"}, {"_x", "_y"}):
            return True
    if na and nb and PVAL_HEADER.search(na) and PVAL_HEADER.search(nb):
        return True
    return False
REP = re.compile(r"\b(?:raw|rep(?:licate)?|sample|r)\s*[-#]?\s*\d+\b", re.IGNORECASE)
CELL_REF = re.compile(r"\$?([A-Z]{1,3})\$?(\d+)")
AVG_FORMULA = re.compile(r"^=\s*AVERAGE\s*\(", re.IGNORECASE)
SHIFTED_SIBLING_RX = re.compile(
    r"^=\(?COL\((-?\d+)\)\)?([+-])(\d+(?:\.\d+)?)$", re.IGNORECASE
)
SHIFTED_MIDPOINT_RX = re.compile(
    r"^=(?:\(?\(COL\((-?\d+)\)\+COL\((-?\d+)\)\)/2\)?|AVERAGE\(COL\((-?\d+)\)[:,]COL\((-?\d+)\)\))([+-])(\d+(?:\.\d+)?)$",
    re.IGNORECASE,
)
PLAIN_MIDPOINT_RX = re.compile(
    r"^=(?:\(COL\((-?\d+)\)\+COL\((-?\d+)\)\)/2|AVERAGE\(COL\((-?\d+)\)[:,]COL\((-?\d+)\)\))$",
    re.IGNORECASE,
)


def _col_index(letters):
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - 64)
    return idx


def _relative_formula(expr, col_j, row_r):
    cleaned = re.sub(r"\s+", "", expr).upper()

    def repl(m):
        if int(m.group(2)) != row_r:
            return m.group(0)
        return f"COL({_col_index(m.group(1)) - col_j})"

    return CELL_REF.sub(repl, cleaned)


# v6.2: formulas that rescale or convert a column (=B2/B$1, =100*B2, =B2*1000,
# =B2/60, =1-B2) document the transformation, so linear copies are expected.
NORMALIZING_FORMULA = re.compile(
    r"/\$?[A-Z]{1,3}\$\d+"
    r"|^=\(?-?\d+(?:\.\d+)?\*"
    r"|[*/]-?\d+(?:\.\d+)?\)?$"
    r"|^=\(?1-",
)
REF_COLUMN = re.compile(r"(?<![A-Z0-9_!.'$])\$?([A-Z]{1,3})\$?\d+(?![A-Z0-9_(])")


def _formula_profile(exprs):
    """Same-sheet columns a column's formulas reference, and whether any formula rescales."""
    refs, normalizing = set(), False
    for _, expr in exprs:
        e = re.sub(r"\s+", "", str(expr)).upper()
        refs.update(REF_COLUMN.findall(e))
        normalizing = normalizing or bool(NORMALIZING_FORMULA.search(e))
    return refs, normalizing


def _synthetic_formula_kind(rel_expr, is_rep):
    if m := SHIFTED_SIBLING_RX.fullmatch(rel_expr):
        d = int(m.group(1))
        if 1 <= abs(d) <= 4 and float(m.group(3)) > 0:
            return "shifted_sibling", rel_expr
    if m := SHIFTED_MIDPOINT_RX.fullmatch(rel_expr):
        d1 = int(m.group(1) or m.group(3))
        d2 = int(m.group(2) or m.group(4))
        if d1 != d2 and 1 <= abs(d1) <= 4 and 1 <= abs(d2) <= 4 and float(m.group(6)) > 0:
            return "shifted_midpoint", rel_expr
    if is_rep and (m := PLAIN_MIDPOINT_RX.fullmatch(rel_expr)):
        d1 = int(m.group(1) or m.group(3))
        d2 = int(m.group(2) or m.group(4))
        if d1 != d2 and 1 <= abs(d1) <= 4 and 1 <= abs(d2) <= 4:
            return "replicate_midpoint", rel_expr
    return None


def _is_non_numeric_text(v):
    if not isinstance(v, str):
        return False
    s = v.strip()
    if not s or s.startswith("="):
        return False
    try:
        float(s)
        return False
    except ValueError:
        return True


def _half_ulp(num, raw_val):
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if re.fullmatch(r"[+-]?\d+\.\d+", s):
            decimals = len(s.partition(".")[2])
            return 0.500001 * (10.0**-decimals)
    scale = max(abs(num), 1.0)
    for d in range(0, 9):
        if abs(num - round(num, d)) <= 1e-11 * scale:
            return 0.500001 * (10.0**-d)
    return 1e-12 * max(abs(num), 1e-300)


def _is_ma_plot(seg_data, j_a, j_b, j_c, idx):
    for k, col in seg_data.items():
        if k in (j_a, j_b, j_c) or abs(k - j_c) > 4:
            continue
        if not all(i in col for i in idx):
            continue
        if all(
            abs(abs(col[i]) - abs(seg_data[j_b][i] - seg_data[j_a][i]))
            <= max(
                1e-9 * max(abs(seg_data[j_a][i]), abs(seg_data[j_b][i]), 1e-30),
                1e-3 * abs(seg_data[j_b][i] - seg_data[j_a][i]),
            )
            for i in idx
        ):
            return True
    return False


ID_HEADER = re.compile(
    r"(?i)^(?:(?:sample|tumou?r|patient|subject|gene|specimen|participant|case)\s*(?:id|identifier|name)?|id)$"
)
NUMBERED = re.compile(r"#\s*\d+")
MASTER = re.compile(r"(?i)\b(?:summary|master)\b")
STRONG = {
    "exact_midpoint",
    "raw_replicate_formula",
    "affine_replicate_formula",
    "constant_offset_midpoint",
    "seeded_stream",
    "duplicate_column",
    "duplicate_replicate_row",
}
V5_RULES = {
    "affine_replicate_formula",
    "constant_offset_midpoint",
}
V6_RULES = {
    "seeded_stream_affine",
    "partial_column_scale",
    "partial_column_shift",
    "partial_column_affine",
}
V7_RULES = {
    "workbook_formula_override",
    "cross_sheet_column_scale",
}
STRONG = STRONG | V6_RULES if "STRONG" in globals() else {
    "exact_midpoint",
    "raw_replicate_formula",
    "affine_replicate_formula",
    "constant_offset_midpoint",
    "seeded_stream",
    "seeded_stream_affine",
    "partial_column_scale",
    "partial_column_shift",
    "partial_column_affine",
    "duplicate_column",
    "duplicate_replicate_row",
}
TRANSFORM_HEADER = re.compile(
    r"\b(norm(?:alized|alised)?|rel(?:ative)?|fold|ratio|pct|percent|percentage|scaled|"
    r"corrected|calibrated|log\d*|ln|exp|conc(?:entration)?|dose|time|sec(?:onds?)?|"
    r"min(?:utes?)?|hrs?|hours?|days?|years?|age|nm|um|mm|cm|ml|ul|mg|ug|ng|pg|mol|mmolar|umolar|"
    r"kda|bp|kb|mb|temp(?:erature)?|deg|celsius|kelvin|fahrenheit|wavelength|mass|mz|"
    r"index|rank|order|bin|position|coord(?:inate)?|x|y|z|axis|standard|calibration|"
    r"p[\s._-]?(?:val(?:ue)?|adj(?:usted)?|format)|q[\s._-]?val(?:ue)?|fdr|bonferroni|"
    r"z[\s._-]?score|ppv|npv|sens(?:itivity)?|spec(?:ificity)?|precision|recall|"
    # v6.2: complementary or derived model-fit and probability columns.
    r"cfi|tli|fpr|fnr|tpr|tnr|miss(?:[\s._-]?rate)?|r[\s._-]?squared?|r2|"
    r"adj(?:usted)?[\s._-]?r|expected|prob(?:ability|abilities)?|fractions?|frac)\b|%",
    re.IGNORECASE,
)
UNIT_FACTORS = (
    1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 2.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6,
    60.0, 1.0 / 60.0, 3600.0, 1.0 / 3600.0, 24.0, 1.0 / 24.0, 1024.0, 1.0 / 1024.0,
    365.0, 1.0 / 365.0, 365.25, 1.0 / 365.25, 7.0, 1.0 / 7.0, 12.0, 1.0 / 12.0,
    math.pi, 180.0 / math.pi, math.pi / 180.0, 1.8, 5.0 / 9.0, 2.54, 1.0 / 2.54,
)
PRNG_WINDOW = 16
PRNG_SEEDS = tuple(
    sorted(
        set(range(1001))
        | set(range(1990, 2031))
        | {
            1024, 1234, 1337, 2048, 3141, 4096, 4242, 5000, 5489, 8080, 9999,
            10000, 12345, 31415, 42069, 65535, 99999, 100000, 123456, 314159,
            999999, 1234567, 12345678, 123456789,
        }
    )
)


def normalized(value):
    return re.sub(r"[\W_]+", " ", str(value).casefold()).strip()


def same_samples(left, right):
    # Compare IDs aligned to the actual numeric observations, including gaps.
    matches = {a for a, b in zip(left, right) if a and a == b}
    return len(matches) >= 0.7 * len(left)


def precise_series(x, label):
    # Numbered replicates often use significant figures. Values above ten
    # may have just one decimal place in an otherwise precise series.
    precise = np.count_nonzero(abs(x - x.round(1)) > 1e-8)
    return precise >= 8 or (
        NUMBERED.fullmatch(label)
        and len(x) >= 10
        and precise >= 4
        and np.count_nonzero(abs(x - x.round()) > 1e-8) >= 8
    )


def r_draws(seed, n=8):
    # R MT initialization and INVERSION, as in the existing prng_v2 scanner.
    for _ in range(51):
        seed = (69069 * seed + 1) & 0xFFFFFFFF
    key = []
    for _ in range(624):
        seed = (69069 * seed + 1) & 0xFFFFFFFF
        key.append(seed)
    mt = np.random.RandomState(0)
    mt.set_state(("MT19937", np.array(key, "u4"), 624, 0, 0.0))
    u = mt.randint(0, 2**32, 2 * n, dtype="u4") * 2.0**-32
    u[u == 0] = 0.5 / (2**32 - 1)
    return u[:n], ndtri((np.floor(2**27 * u[::2]) + u[1::2]) / 2**27)


@cache
def ziggurat():
    x = np.zeros(257)
    x[255:] = 3.654152885361009, 3.91075795952492
    for i in range(254, 0, -1):
        a = x[i + 1]
        x[i] = math.sqrt(-2 * math.log(0.004928673233974655 / a + math.exp(-a * a / 2)))
    return x, np.exp(-x * x / 2)


def matlab_normal(seed, n=8):
    # Twister state zero in MATLAB maps to the MT reference seed.
    mt = np.random.RandomState(seed or 5489)
    x, density = ziggurat()
    words = iter(mt.randint(0, 2**32, max(128, 8 * n), dtype="u4").tolist())

    def uniform():
        return ((next(words) >> 5) * 2**26 + (next(words) >> 6)) * 2.0**-53

    out = []
    while len(out) < n:
        a, b = next(words), next(words)
        i = (b >> 24) + 1
        v = (((a >> 3) * 2**24 + (b & 0xFFFFFF)) * 2.0**-52 - 1) * x[i]
        if abs(v) >= x[i - 1]:
            if i == 256:
                while True:
                    t = -math.log(uniform()) / x[255]
                    if -2 * math.log(uniform()) >= t * t:
                        v = math.copysign(x[255] + t, v)
                        break
            elif density[i] + uniform() * (density[i - 1] - density[i]) >= math.exp(
                -0.5 * v * v
            ):
                continue
        out.append(v)
    return np.array(out)


def _prng_stream(method, seed, n):
    if method == "numpy RandomState normal":
        return np.random.RandomState(seed).standard_normal(n)
    if method == "numpy Generator normal":
        return np.random.default_rng(seed).standard_normal(n)
    if method == "numpy/MATLAB uniform":
        return np.random.RandomState(seed).random(n)
    if method == "numpy Generator uniform":
        return np.random.default_rng(seed).random(n)
    if method == "Python random.gauss":
        rng = random.Random(seed)
        return np.array([rng.gauss(0.0, 1.0) for _ in range(n)], dtype=np.float64)
    if method == "Python random.uniform":
        rng = random.Random(seed)
        return np.array([rng.random() for _ in range(n)], dtype=np.float64)
    if method == "R uniform":
        return r_draws(seed, n)[0]
    if method == "R normal":
        return r_draws(seed, n)[1]
    if method == "MATLAB normal":
        return matlab_normal(seed, n)
    raise ValueError(method)


def _unit_vec(v):
    c = v - v.mean()
    n = float(np.linalg.norm(c))
    return c / n if n > 1e-12 else None


PRNG_METHODS = (
    "numpy RandomState normal", "numpy Generator normal",
    "numpy/MATLAB uniform", "numpy Generator uniform",
    "Python random.gauss", "Python random.uniform",
    "R uniform", "R normal", "MATLAB normal",
)
EXACT_SEEDS = range(5001)
PREFIX_LENGTH = 256


@cache
def prefix_bank():
    """Stream-major float32 prefilter. Regenerate candidates in double precision."""
    meta = [(method, seed) for seed in PRNG_SEEDS for method in PRNG_METHODS]
    bank = np.empty((len(meta), PREFIX_LENGTH), dtype=np.float32)
    for i, (method, seed) in enumerate(meta):
        bank[i] = _prng_stream(method, seed, PREFIX_LENGTH)
    return meta, bank


@cache
def affine_prng_bank():
    meta, prefixes = prefix_bank()
    bank = prefixes[:, :PRNG_WINDOW].copy()
    bank -= bank.mean(axis=1, keepdims=True)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    return meta, bank


def _transforms(x):
    yield "identity", x
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if x.min() > 0:
            yield "log", np.log(x)
            if x.max() < 1:
                yield "logit", np.log(x) - np.log1p(-x)
        if x.min() >= 0:
            yield "sqrt", np.sqrt(x)
        if x.min() >= 0 or x.max() <= 0:
            yield "square", np.square(x)
        if x.min() > 0 or x.max() < 0:
            yield "reciprocal", np.reciprocal(x)


def _is_monotonic(x):
    if len(x) < 3:
        return True
    d = np.diff(x)
    return bool(np.all(d >= -1e-12) or np.all(d <= 1e-12))


def _quant_step(x):
    """Estimate the coarsest decimal quantization step (e.g. 1.0 for integers, 1e-3 for 3dp)."""
    for d in (0, 1, 2, 3, 4, 5, 6):
        if np.mean(np.abs(x - np.round(x, d)) <= 1e-9 * np.maximum(np.abs(x), 1.0)) >= 0.95:
            return 10.0**-d
    return 1e-9


def _is_unit_factor(k):
    ak = abs(k)
    return any(abs(ak - f) <= 1e-5 * f for f in UNIT_FACTORS)


def _rank_codes(x):
    # Pack the permutation of ten values in 40 bits.
    return np.argsort(x[:, :10], axis=1) @ (16 ** np.arange(10))


@cache
def _prefix_ranks():
    _, bank = affine_prng_bank()
    return np.unique(np.r_[_rank_codes(bank), _rank_codes(-bank)])


def _detect_affine_prng(x, row_nums, *, transformed=False):
    """Sliding-window affine-invariant PRNG detector (catches normal(mu, sd), rounded & appended runs)."""
    L = PRNG_WINDOW
    n = len(x)
    if n < L or len(np.unique(x)) < 12 or _is_monotonic(x):
        return None
    meta, bank = affine_prng_bank()
    # Select candidate window offsets (all offsets if <= 4000, else start/end + precision transitions).
    max_off = n - L + 1
    if max_off <= 4000:
        offsets = np.arange(max_off, dtype=np.int64)
    else:
        cand = set(range(2000)) | set(range(max_off - 2000, max_off))
        is_int = np.abs(x - np.round(x)) < 1e-9
        transitions = np.where(is_int[1:] != is_int[:-1])[0] + 1
        for t in transitions[:200]:
            for o in range(max(0, t - 2), min(max_off, t + 40)):
                cand.add(int(o))
        offsets = np.array(sorted(cand), dtype=np.int64)

    windows = np.lib.stride_tricks.sliding_window_view(x, L)[offsets]
    if transformed:
        # Strictly monotone warps preserve or reverse the order of a prefix.
        # Always retain the first window, including ties from rounding.
        ranks = _prefix_ranks()
        codes = _rank_codes(windows)
        index = np.minimum(np.searchsorted(ranks, codes), len(ranks) - 1)
        candidates = (offsets == 0) | (ranks[index] == codes)
        offsets, windows = offsets[candidates], windows[candidates]
    # Skip monotonic or near-constant windows
    diffs = np.diff(windows, axis=1)
    non_mono = np.any(diffs > 1e-12, axis=1) & np.any(diffs < -1e-12, axis=1)
    if not np.any(non_mono):
        return None
    offsets = offsets[non_mono]
    windows = windows[non_mono].astype(np.float64)
    W = windows - windows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    valid = norms[:, 0] > 0
    if not np.any(valid):
        return None
    offsets = offsets[valid]
    Wn = (W[valid] / norms[valid]).astype(np.float32)

    # Batched BLAS matmul to keep peak memory small
    best_hit = None
    best_rank = (-1.0, -1)
    chunk = 96
    for start in range(0, len(Wn), chunk):
        corrs = Wn[start : start + chunk] @ bank.T  # (B, M)
        np.abs(corrs, out=corrs)
        wi, mi = np.divmod(np.flatnonzero(corrs >= 0.945), len(bank))
        for w_local, m_idx in zip(wi.tolist(), mi.tolist()):
            off = int(offsets[start + w_local])
            method, seed = meta[m_idx]
            tail_max = min(n - off, 1000)
            z_full = _prng_stream(method, seed, tail_max)
            seg_init = x[off : off + L]
            z_init = z_full[:L]
            if np.std(z_init) < 1e-12:
                continue
            r_init = float(np.corrcoef(seg_init, z_init)[0, 1])
            if not math.isfinite(r_init) or abs(r_init) < 0.945:
                continue
            slope_init, loc_init = np.polyfit(z_init, seg_init, 1)
            if slope_init == 0:
                continue

            # Mode A: Exact / rounded contiguous run from off
            step = _quant_step(seg_init)
            tol = max(0.55 * step, 1e-4 * abs(slope_init))
            # Extend run while matching within tol (allow up to 1% single-point glitches after 30 pts)
            run_len = L
            mismatches = 0
            for k in range(L, tail_max):
                if abs(x[off + k] - (loc_init + slope_init * z_full[k])) <= tol * 1.4:
                    run_len = k + 1
                else:
                    mismatches += 1
                    if mismatches > max(1, int(0.02 * (k + 1))):
                        break
            seg_a = x[off : off + run_len]
            z_a = z_full[:run_len]
            slope_a, loc_a = np.polyfit(z_a, seg_a, 1)
            r_a = float(np.corrcoef(seg_a, z_a)[0, 1])
            resid_a = np.abs(seg_a - (loc_a + slope_a * z_a))
            step_a = _quant_step(seg_a)
            tol_a = max(0.55 * step_a, 1e-4 * abs(slope_a))
            within_frac = float(np.mean(resid_a <= tol_a))
            max_resid = float(np.max(resid_a))
            mode_a_ok = (
                slope_a != 0
                and run_len >= L
                and within_frac >= 0.95
                and (
                    (run_len >= 24 and abs(r_a) >= 0.9985)
                    or (run_len >= L and abs(r_a) >= 0.9995 and max_resid <= max(0.65 * step_a, 5e-4 * abs(slope_a)))
                )
            )
            if mode_a_ok:
                rank = (abs(r_a), run_len)
                if rank > best_rank:
                    best_rank = rank
                    best_hit = dict(
                        method=method,
                        seed=seed,
                        match_mode="exact_or_rounded",
                        offset=off,
                        n=run_len,
                        loc=float(loc_a),
                        scale=float(slope_a),
                        r=round(r_a, 8),
                        max_residual=round(max_resid, 6),
                        within_quantum_frac=round(within_frac, 4),
                        rows=row_nums[off : off + min(run_len, 10)],
                    )
                continue

            # Mode B: Long noisy / jittered PRNG run (e.g., n >= 40, r >= 0.88, t >= 16 => p < 10^-25)
            if tail_max >= 40:
                best_m = 0
                best_rb = 0.0
                best_tb = 0.0
                for cand_m in (40, 60, 100, 150, 200, tail_max):
                    if cand_m > tail_max:
                        break
                    seg_b = x[off : off + cand_m]
                    if _is_monotonic(seg_b):
                        continue
                    z_b = z_full[:cand_m]
                    rb = float(np.corrcoef(seg_b, z_b)[0, 1])
                    if not math.isfinite(rb) or not 0.88 <= abs(rb) < 1.0:
                        continue
                    tb = abs(rb) * math.sqrt((cand_m - 2) / max(1.0 - rb * rb, 1e-15))
                    if tb >= 16.0 and tb > best_tb:
                        best_m, best_rb, best_tb = cand_m, rb, tb
                if best_m >= 40:
                    seg_b = x[off : off + best_m]
                    z_b = z_full[:best_m]
                    slope_b, loc_b = np.polyfit(z_b, seg_b, 1)
                    if slope_b != 0:
                        rank = (abs(best_rb), best_m)
                        if rank > best_rank:
                            best_rank = rank
                            best_hit = dict(
                                method=method,
                                seed=seed,
                                match_mode="jittered_stream",
                                offset=off,
                                n=best_m,
                                loc=float(loc_b),
                                scale=float(slope_b),
                                r=round(best_rb, 8),
                                t_stat=round(best_tb, 2),
                                rows=row_nums[off : off + min(best_m, 10)],
                            )
    return best_hit


def _detect_partial_linear_pairs(
    cols_in_seg, seg_raw, seg_labels, seg_summaries, id_column, sheet, seg, seg_formula_exprs=None
):
    """Detect exact multiplicative, additive, or affine column copies across unequal-length columns."""
    out = []
    profiles = {
        j: _formula_profile((seg_formula_exprs or {}).get((j, seg), ())) for j in cols_in_seg
    }
    usable = []
    for j, col in sorted(cols_in_seg.items()):
        lbl = seg_labels.get((j, seg), "")
        if (
            j == id_column
            or (j, seg) in seg_summaries
            or SUMMARY.search(lbl)
            or TRANSFORM_HEADER.search(lbl)
            or len(col) < 12
        ):
            continue
        vals = np.array(list(col.values()), dtype=np.float64)
        if len(np.unique(vals)) < 10 or _is_monotonic(vals) or np.std(np.diff(vals)) <= 1e-7:
            continue
        usable.append((j, lbl, col))

    # Bound quadratic comparisons on very wide sheets (e.g. expression matrices)
    if len(usable) > 40:
        usable = usable[:40]

    precision = {}
    for i_idx in range(len(usable)):
        ja, la, ca = usable[i_idx]
        for j_idx in range(i_idx + 1, len(usable)):
            jb, lb, cb = usable[j_idx]
            # v6.2: a live formula linking the pair, or rescaling either column,
            # documents the relationship.
            (refs_a, norm_a), (refs_b, norm_b) = profiles[ja], profiles[jb]
            if norm_a or norm_b or get_column_letter(jb) in refs_a or get_column_letter(ja) in refs_b:
                continue
            # Equal-length columns with identical row sets are already handled by exact equal-length checks;
            # still check if they differ in length OR row alignment, or if general affine transform applies.
            same_rows = (len(ca) == len(cb) and ca.keys() == cb.keys())
            common = sorted(ca.keys() & cb.keys())
            min_len = min(len(ca), len(cb))
            if len(common) < 12 or len(common) < 0.8 * min_len:
                continue
            a = np.array([ca[r] for r in common], dtype=np.float64)
            b = np.array([cb[r] for r in common], dtype=np.float64)
            if (
                len(np.unique(a)) < 10
                or len(np.unique(b)) < 10
                or _is_monotonic(a)
                or _is_monotonic(b)
                or np.std(np.diff(a)) <= 1e-7
            ):
                continue
            # Require precision (avoid integer-only small count coincidences unless >= 25 distinct rows)
            dec_a = np.mean(np.abs(a - np.round(a)) > 1e-8)
            dec_b = np.mean(np.abs(b - np.round(b)) > 1e-8)
            if max(dec_a, dec_b) < 0.5 and len(common) < 25:
                continue

            # Decimal precision is a property of the cell, shared by every pair.
            if jb not in precision:
                precision[jb] = {
                    r: 1.5 * _half_ulp(float(value), seg_raw[(jb, seg)].get(r))
                    for r, value in cb.items()
                }
            tols = np.maximum(
                np.maximum(np.maximum(abs(a), abs(b)), 1.0) * 1e-8,
                [precision[jb][r] for r in common],
            )
            req_frac = 1.0 if len(common) < 25 else 0.98

            # 1) Constant multiplicative factor (unequal-length or subset overlap): b_i = k * a_i
            nz = np.abs(a) > 1e-12
            if not same_rows and int(np.count_nonzero(nz)) >= 12:
                ratios = b[nz] / a[nz]
                k = float(np.median(ratios))
                if (
                    math.isfinite(k)
                    and abs(k) > 1e-6
                    and abs(k - 1.0) > 1e-4
                    and abs(k + 1.0) > 1e-4
                    and not _is_unit_factor(k)
                ):
                    errs = np.abs(b - k * a)
                    frac = float(np.mean(errs <= tols))
                    if frac >= req_frac:
                        out.append(
                            dict(
                                rule="partial_column_scale",
                                a=[sheet, get_column_letter(ja), la],
                                b=[sheet, get_column_letter(jb), lb],
                                len_a=len(ca),
                                len_b=len(cb),
                                n=len(common),
                                factor=round(k, 8),
                                match_frac=round(frac, 4),
                                max_residual=round(float(np.max(errs)), 10),
                                rows=common[:10],
                            )
                        )
                        continue

            # 2) Constant additive shift (unequal-length or subset overlap): b_i = a_i + d
            if not same_rows:
                diffs = b - a
                d = float(np.median(diffs))
                a_scale = max(float(np.median(np.abs(a))), 1e-12)
                if (
                    math.isfinite(d)
                    and abs(d) > 1e-5 * a_scale
                    and abs(abs(d) - 273.15) > 0.05
                ):
                    errs = np.abs(b - (a + d))
                    frac = float(np.mean(errs <= tols))
                    if frac >= req_frac:
                        out.append(
                            dict(
                                rule="partial_column_shift",
                                a=[sheet, get_column_letter(ja), la],
                                b=[sheet, get_column_letter(jb), lb],
                                len_a=len(ca),
                                len_b=len(cb),
                                n=len(common),
                                delta=round(d, 8),
                                match_frac=round(frac, 4),
                                max_residual=round(float(np.max(errs)), 10),
                                rows=common[:10],
                            )
                        )
                        continue

            # 3) General affine transform (any length >= 20): b_i = k * a_i + d (k != 0, 1; d != 0)
            if len(common) >= 20 and max(dec_a, dec_b) >= 0.7:
                k, d = np.polyfit(a, b, 1)
                a_scale = max(float(np.median(np.abs(a))), 1e-12)
                b_scale = max(float(np.median(np.abs(b))), 1e-12)
                if (
                    math.isfinite(k)
                    and math.isfinite(d)
                    and abs(k) > 1e-5
                    and abs(k - 1.0) > 1e-3
                    and abs(k + 1.0) > 1e-3
                    and abs(d) > 1e-3 * b_scale
                    and not _is_unit_factor(k)
                    and not (abs(k - 1.8) < 1e-3 and abs(d - 32.0) < 0.1)
                ):
                    r = float(np.corrcoef(a, b)[0, 1])
                    errs = np.abs(b - (k * a + d))
                    frac = float(np.mean(errs <= tols))
                    if r * r >= 0.9999999 and frac >= 0.98 and float(np.max(errs)) <= 1e-4 * b_scale:
                        out.append(
                            dict(
                                rule="partial_column_affine",
                                a=[sheet, get_column_letter(ja), la],
                                b=[sheet, get_column_letter(jb), lb],
                                len_a=len(ca),
                                len_b=len(cb),
                                n=len(common),
                                factor=round(float(k), 8),
                                delta=round(float(d), 8),
                                match_frac=round(frac, 4),
                                max_residual=round(float(np.max(errs)), 10),
                                rows=common[:10],
                            )
                        )
    return out


@cache
def seeds():
    # Same uniform stream for MATLAB rand and numpy RandomState except seed zero.
    index = defaultdict(list)
    for seed in EXACT_SEEDS:
        old = np.random.RandomState(seed)
        new = np.random.default_rng(seed)
        streams = {
            "numpy/MATLAB uniform" if seed else "numpy uniform": old.random(8),
            "numpy Generator uniform": new.random(8),
            "MATLAB normal": matlab_normal(seed),
        }
        old.seed(seed)
        streams["numpy normal"] = old.standard_normal(8)
        streams["numpy Generator normal"] = np.random.default_rng(seed).standard_normal(
            8
        )
        streams["R uniform"], streams["R normal"] = r_draws(seed)
        if not seed:
            streams["MATLAB uniform"] = np.random.RandomState(5489).rand(8)
        for method, x in streams.items():
            index[round(float(x[0]), 8)].append((method, seed, x))
    return index


# ---------------------------------------------------------------------------
# batch_v7 workbook detectors
# ---------------------------------------------------------------------------

R1C1_REF = re.compile(r"(?<![A-Z0-9_.'$])(\$?)([A-Z]{1,3})(\$?)(\d+)(?![A-Z0-9_(])")
SAME_ROW_COLS = re.compile(r"R\[0\]C\[(-?\d+)\](?::R\[0\]C\[(-?\d+)\])?")
TRIVIAL_FACTORS = (1.0, 0.001, 0.01, 0.1, 10.0, 100.0, 1000.0, 365.25)
XSHEET_PER_SHEET = 40
XSHEET_TOTAL = 400


def _formula_template(expr, col, row):
    """Relative (R1C1-style) template, so =SUM(B2:F2) and =SUM(B3:F3) compare equal."""

    def repl(m):
        c = f"C{m.group(2)}" if m.group(1) else f"C[{_col_index(m.group(2)) - col}]"
        r = f"R{m.group(4)}" if m.group(3) else f"R[{int(m.group(4)) - row}]"
        return r + c

    return R1C1_REF.sub(repl, re.sub(r"\s+", "", str(expr)).upper())


def _formula_overrides(j, exprs, data):
    """Isolated numeric literals inside a run of >= 6 cells sharing one formula template.

    The literal needs the same template directly above and below, cached
    neighbour values (non-zero), inputs present on its own row, and a value
    clearly outside the neighbours' range. Returns [(row, literal, neighbours, template, run)].
    """
    if len(exprs) < 6:
        return []
    col = data.get(j, {})
    templates = {r: _formula_template(e, j, r) for r, e in exprs}
    out = []
    for r, lit in col.items():
        t = templates.get(r - 1)
        if r in templates or t is None or templates.get(r + 1) != t:
            continue
        if re.search(r"R\[-\d+\]C\[0\]", t):
            continue  # a recursive chain (=A2/2 dilutions): the literal restarts it
        up, down = r - 1, r + 1
        while templates.get(up - 1) == t:
            up -= 1
        while templates.get(down + 1) == t:
            down += 1
        run = (r - up) + (down - r)
        if run < 6:
            continue
        neighbours = [
            col[k] for k in (*range(r - 3, r), *range(r + 1, r + 4)) if templates.get(k) == t and k in col
        ]
        if len(neighbours) < 4:
            continue
        med = float(np.median(neighbours))
        lo, hi = min(neighbours), max(neighbours)
        if abs(med) < 1e-12:
            continue
        span = max(hi - lo, 0.1 * abs(med))
        if lo - 0.5 * span <= lit <= hi + 0.5 * span:
            continue
        inputs = set()
        for a, b in SAME_ROW_COLS.findall(t):
            a = int(a)
            b = int(b) if b else a
            inputs.update(range(j + min(a, b), j + max(a, b) + 1))
        inputs.discard(j)
        row_inputs = [data[k][r] for k in inputs if r in data.get(k, {})]
        if inputs and not row_inputs:
            continue  # an empty input row: the formula would be blank too
        if row_inputs and all(v <= 0 for v in row_inputs):
            continue  # zero inputs (=LOG10(0) is #NUM!): a conventional placeholder
        out.append((r, lit, neighbours, t, run))
    return out


def _rank_key(x):
    head = x[:8]
    order = np.argsort(head, kind="stable")
    gaps = np.diff(head[order])
    # b = k*a within 1e-4 of max|b| keeps the order unless two values nearly tie.
    if len(head) < 8 or np.min(gaps) <= 3e-4 * max(float(np.max(np.abs(head))), 1e-12):
        return None
    return tuple(order.tolist())


def _cross_sheet_scale(columns, denominators, flagged):
    """Exact constant-factor copies of a column in another sheet, bucketed by rank order of the first 8 values."""
    buckets = defaultdict(list)
    found = []
    for c in columns:
        x = c["values"]
        key = _rank_key(x)
        if key is None:
            continue
        neg_key = _rank_key(-x)
        for k in {key, neg_key} - {None}:
            for other in buckets.get(k, ()):
                if other["sheet"] == c["sheet"] or (tuple(other["ref"][:2]), tuple(c["ref"][:2])) in flagged:
                    continue
                if hit := _verify_scale(other, c, denominators):
                    found.append(hit)
        buckets[key].append(c)
    # Different factors between one sheet pair mean per-column renormalisation
    # (e.g. each gene to its own control); one shared factor is the lead.
    factors = defaultdict(set)
    for hit in found:
        factors[hit["a"][0], hit["b"][0]].add(round(abs(hit["factor"]), 4))
    return [h for h in found if len(factors[h["a"][0], h["b"][0]]) == 1]


def _verify_scale(ca, cb, denominators):
    n = min(len(ca["values"]), len(cb["values"]))
    if n < 20:
        return None
    a, b = ca["values"][:n], cb["values"][:n]
    nz = np.abs(a) > 1e-12
    if np.count_nonzero(nz) < 20:
        return None
    k = float(np.median(b[nz] / a[nz]))
    if (
        not math.isfinite(k)
        or abs(k) < 1e-6
        or any(abs(abs(k) - f) <= 1e-4 * f for f in TRIVIAL_FACTORS)
        or _is_unit_factor(k)
    ):
        return None
    errs = np.abs(b - k * a)
    max_rel = float(np.max(errs) / max(float(np.max(np.abs(b))), 1e-300))
    if max_rel > 1e-4:
        return None
    # Normalisation to a reference: k (or 1/k, 100/k) equals a column mean or
    # median, or one series holds an exact 1 or 100 where the other does not.
    for d in denominators[ca["sheet"]] | denominators[cb["sheet"]]:
        if any(abs(v - d) <= 1e-3 * abs(d) for v in (k, 1 / k, 100 / k, k / 100)):
            return None
    for x, y in ((a, b), (b, a)):
        if np.any((np.abs(x - 1.0) < 1e-9) | (np.abs(x - 100.0) < 1e-9)) and not np.any(
            (np.abs(y - 1.0) < 1e-9) | (np.abs(y - 100.0) < 1e-9)
        ):
            return None
    return dict(
        a=ca["ref"],
        b=cb["ref"],
        len_a=len(ca["values"]),
        len_b=len(cb["values"]),
        n=n,
        factor=round(k, 8),
        max_rel_err=float(f"{max_rel:.3g}"),
        rows_a=ca["rows"][:10],
        rows_b=cb["rows"][:10],
    )


def _xsheet_candidate(col, label, exprs):
    """A cross-sheet comparison candidate: precise, non-monotonic, not a regular grid, not formula-derived."""
    if len(col) < 20 or SUMMARY.search(label) or TRANSFORM_HEADER.search(label):
        return None
    if any("!" in str(e) for _, e in exprs) or _formula_profile(exprs)[1]:
        return None
    x = np.array(list(col.values()), dtype=np.float64)
    if (
        len(np.unique(x)) < 10
        or _is_monotonic(x)
        or np.std(np.diff(x)) <= 1e-7
        or np.mean(np.abs(x - np.round(x)) > 1e-8) < 0.5
    ):
        return None
    return x


SHARED_XML_BYTES = 128 << 20
_SHARED = ContextVar("shared_workbooks", default=None)


class _Rows:
    def __init__(self, source):
        self.source = source
        self.seen = []
        self.error = None

    def __iter__(self):
        i = 0
        while True:
            if i == len(self.seen):
                if self.error is not None:
                    raise self.error
                try:
                    row = next(self.source)
                except StopIteration:
                    return
                except Exception as exc:
                    self.error = exc
                    raise
                self.seen.append(row)
            yield self.seen[i]
            i += 1


class _SharedBooks:
    def __init__(self):
        self.books = {}
        self.handles = []
        self.budget = SHARED_XML_BYTES

    def get(self, path):
        key = str(path)
        if key not in self.books:
            with zipfile.ZipFile(path) as z:
                size = sum(
                    i.file_size
                    for i in z.infolist()
                    if i.filename.startswith(("xl/worksheets/", "xl/sharedStrings"))
                )
            if size > self.budget:
                return None
            books = _open_books(path)
            self.handles += books
            self.budget -= size
            self.books[key] = [
                (raw.title, _Rows(raw.values), _Rows(values.values))
                for raw, values in zip(*books)
            ]
        return self.books[key]


@contextmanager
def shared_workbooks():
    shared = _SharedBooks()
    token = _SHARED.set(shared)
    try:
        yield
    finally:
        _SHARED.reset(token)
        for book in shared.handles:
            book.close()


def _open_books(path):
    return [
        load_workbook(path, read_only=True, data_only=b, keep_links=False)
        for b in (False, True)
    ]


def _xlsx_sheets(path):
    shared = _SHARED.get()
    if shared is not None and (cached := shared.get(path)) is not None:
        for title, rows, values in cached:
            yield title, iter(rows), iter(values)
        return
    books = _open_books(path)
    try:
        for raw, values in zip(*books):
            yield raw.title, raw.values, values.values
    finally:
        for b in books:
            b.close()


def _is_formula(v):
    return isinstance(v, (ArrayFormula, DataTableFormula)) or (
        isinstance(v, str) and v.startswith("=")
    )


def _cached_rows(rows, values):
    last, saved = 0, ()
    for r, row in enumerate(rows, 1):
        if any(map(_is_formula, row)):
            saved = next(islice(values, r - last - 1, None), ())
            last = r
            row = tuple(
                (saved[c] if c < len(saved) else None) if _is_formula(v) else v
                for c, v in enumerate(row)
            )
        yield row


def value_sheets(path):
    for title, rows, values in _xlsx_sheets(path):
        yield title, _cached_rows(rows, values)


def sheets(path):
    if path.suffix.lower() in (".csv", ".tsv"):
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            yield path.name, csv.reader(f, delimiter=delim), None
        return
    with zipfile.ZipFile(path) as z:
        # Ignore embedded media/OLE blobs (xl/media/*, xl/embeddings/*) when checking XML size
        # so image-bloated Nature/Cell Source Data workbooks (>256 MB total) still stream cleanly.
        xml_bytes = sum(
            i.file_size
            for i in z.infolist()
            if not i.filename.startswith(("xl/media/", "xl/embeddings/"))
        )
        if xml_bytes > 256 << 20:
            raise ValueError("oversize workbook")
        # openpyxl loads these non-streaming parts twice, even in read-only mode.
        if sum(i.file_size for i in z.infolist() if i.filename in
               {"xl/sharedStrings.xml", "xl/styles.xml"}) > 24 << 20:
            raise ValueError("oversize workbook metadata")
    yield from _xlsx_sheets(path)


def scan(path):
    return scan_paper([path])


def scan_paper(paths, *, disclosed=()):
    """Share only bounded v8 evidence across the workbooks of one paper."""
    from .source_data_forensics_v8 import Paper

    paper = Paper()
    hits = []
    seen_hashes = set()
    for path in paths:
        p = Path(path)
        is_disclosed = p.name in disclosed
        try:
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            digest = None
        if digest is not None:
            key = (digest, is_disclosed)
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
        hits.extend(_scan_book(path, paper, is_disclosed))
    hits.extend(paper.finish())
    return hits


def _scan_book(path, paper, disclosed):
    hits = []
    seen = defaultdict(list)
    replicate_rows = {}
    xsheet_columns = []
    denominators = {}

    def add(rule, **details):
        hits.append(
            dict(
                rule=rule,
                asset=path.name,
                module=(
                    "source_data_v7"
                    if rule in V7_RULES
                    else "source_data_v6"
                    if rule in V6_RULES
                    else ("source_data_v5" if rule in V5_RULES else "source_data")
                ),
                score=(
                    0.98
                    if rule in V5_RULES | V6_RULES | V7_RULES
                    else (0.97 if rule in STRONG else 0.95)
                ),
                **details,
            )
        )

    # Bound the four per-cell dictionaries, including sparse rows/columns.
    remaining = 120_000
    text_budget = 8 << 20
    for sheet, rows, cached in islice(sheets(path), 64):
        if remaining <= 0:
            break
        simulation = disclosed or paper.disclosed(sheet) or paper.disclosed(path.stem)
        labels = {}
        summaries = set()
        id_column = None
        ids = {}
        master = bool(MASTER.search(normalized(sheet)))
        formulas = defaultdict(list)
        formula_exprs = defaultdict(list)
        avg_formula_cols = set()
        data = defaultdict(dict)
        raw_values = defaultdict(dict)
        col_seg = defaultdict(int)
        seg_labels = {}
        seg_summaries = set()
        seg_data = defaultdict(dict)
        seg_raw = defaultdict(dict)
        seg_avg_cols = set()
        seg_formula_exprs = defaultdict(list)
        last_cached = 0
        previous = ()
        block = None
        for r, raw in enumerate(islice(rows, 8192), 1):
            if remaining <= 0:
                break
            raw = raw[:256]
            if r <= 5 and not simulation:
                texts = [v for v in raw if isinstance(v, str) and v.strip()]
                if len(texts) == 1 and paper.disclosed(texts[0]):
                    simulation = True
            numbered = []
            if r <= 10 and raw and isinstance(raw[0], str):
                master |= bool(MASTER.search(normalized(raw[0])))
            if id_column is None and r <= 20:
                id_column = next(
                    (
                        j
                        for j, v in enumerate(raw, 1)
                        if isinstance(v, str) and ID_HEADER.fullmatch(normalized(v))
                    ),
                    None,
                )
            # Detect embedded sub-table header rows (2+ non-numeric text labels appearing
            # in columns that already contain numeric data) to prevent header bleed.
            header_reset_cols = [
                j
                for j, v in enumerate(raw, 1)
                if _is_non_numeric_text(v) and seg_data.get((j, col_seg[j]))
            ]
            if len(header_reset_cols) >= 2:
                for j in header_reset_cols:
                    col_seg[j] += 1

            for j, v in enumerate(raw, 1):
                if v is None:
                    continue
                if cached is not None and isinstance(v, ArrayFormula):
                    v = v.text or ""
                if isinstance(v, str) and NUMBERED.fullmatch(v.strip()):
                    numbered.append(j)
                if remaining <= 0:
                    break
                remaining -= 1
                if isinstance(v, str):
                    text_budget -= len(v)
                    if text_budget < 0:
                        remaining = 0
                        break
                seg = col_seg[j]
                value = v
                if isinstance(v, str) and v.startswith("="):
                    formulas[j].append(r)
                    formula_exprs[j].append((r, v))
                    seg_formula_exprs[(j, seg)].append((r, v))
                    if AVG_FORMULA.match(v):
                        avg_formula_cols.add(j)
                        seg_avg_cols.add((j, seg))
                    # Cached and raw rows differ only where Excel stored a
                    # formula. Consume the cached iterator up to that row.
                    if cached is None:
                        continue
                    if r != last_cached:
                        saved = next(islice(cached, r - last_cached - 1, None))
                        last_cached = r
                    value = saved[j - 1]
                if (
                    j == (id_column or 1)
                    and value is not None
                    and (id_column or isinstance(value, (str, int)))
                ):
                    ids[r] = str(value).strip().casefold()
                try:
                    num = float(value)
                except (TypeError, ValueError):
                    if isinstance(v, str) and not v.startswith("=") and v.strip():
                        clean_lbl = v.strip()[:100].replace("_", " ")
                        if not data[j]:
                            labels[j] = clean_lbl
                            if SUMMARY.search(clean_lbl) or INTERVAL.search(clean_lbl):
                                summaries.add(j)
                        if not seg_data[(j, seg)]:
                            seg_labels[(j, seg)] = clean_lbl
                            if SUMMARY.search(clean_lbl) or INTERVAL.search(clean_lbl):
                                seg_summaries.add((j, seg))
                    continue
                if math.isfinite(num) and abs(num) <= 1e100:
                    data[j][r] = num
                    raw_values[j][r] = value
                    seg_data[(j, seg)][r] = num
                    seg_raw[(j, seg)][r] = value

            # A gene above the row label and #1, #2, ... across columns
            # identify a horizontal block. Keep missing positions in the key.
            if len(numbered) >= 8 and 1 < numbered[0] <= len(previous) + 1:
                gene = previous[numbered[0] - 2]
                block = (
                    (gene.strip(), numbered)
                    if isinstance(gene, str) and gene.strip()
                    else None
                )
            elif block:
                gene, columns = block
                points = tuple((j, data[j][r]) for j in columns if r in data[j])
                if not points:
                    block = None
                elif (
                    len({v for _, v in points}) >= 8
                    and sum(abs(v - round(v, 1)) > 1e-8 for _, v in points) >= 8
                ):
                    label = raw[columns[0] - 2]
                    ref_row = [sheet, r, gene[:100], str(label or "")[:100]]
                    other = replicate_rows.setdefault(points, ref_row)
                    if normalized(other[2]) != normalized(ref_row[2]):
                        add(
                            "duplicate_replicate_row",
                            a=other,
                            b=ref_row,
                            n=len(points),
                            columns=[get_column_letter(j) for j, _ in points],
                        )
            previous = raw

        def ref(j, sheet=sheet, labels=labels):
            return [sheet, get_column_letter(j), labels.get(j, "")]

        for j, idx in formulas.items():
            if REP.search(labels.get(j, "")) and not SUMMARY.search(labels[j]):
                add(
                    "raw_replicate_formula",
                    column=ref(j),
                    rows=idx[:10],
                    count=len(idx),
                )
        # v7: hardcoded literal overriding a run of identical formulas.
        for j, exprs in sorted(formula_exprs.items()):
            found = _formula_overrides(j, exprs, data)
            if 0 < len(found) <= max(3, len(exprs) // 20):
                add(
                    "workbook_formula_override",
                    column=ref(j),
                    template=found[0][3],
                    run=found[0][4],
                    overrides=[
                        dict(row=r, literal=lit, neighbours=[round(v, 8) for v in nb])
                        for r, lit, nb, _, _ in found
                    ],
                    formula_count=len(exprs),
                )

        seeded = set()
        for j, col in sorted(data.items()):
            label = labels.get(j, "")
            x = np.array(list(col.values()))
            if len(x) < 8 or len(np.unique(x)) < 8:
                continue
            if not simulation and not paper.disclosed(label):
                for method, seed, draws in seeds().get(round(float(x[0]), 8), []):
                    if np.allclose(x[:8], draws, rtol=0, atol=1e-12):
                        seeded.add(j)
                        add(
                            "seeded_stream",
                            column=ref(j),
                            method=method,
                            seed=seed,
                            rows=list(col)[:8],
                        )
                if j not in seeded and len(x) >= PRNG_WINDOW and not _is_monotonic(x):
                    best = None
                    for transform, values in _transforms(x):
                        if not np.isfinite(values).all() or np.max(abs(values)) > 1e100:
                            continue
                        aff = _detect_affine_prng(values, list(col), transformed=transform != "identity")
                        if aff and (best is None or aff["match_mode"] == "exact_or_rounded"
                                    or abs(aff["r"]) > abs(best["r"])):
                            best = dict(aff, transform=transform)
                            if aff["match_mode"] == "exact_or_rounded":
                                break
                    if best:
                        seeded.add(j)
                        add("seeded_stream_affine", column=ref(j), **best)
            if j != id_column and not SUMMARY.search(label):
                # Index by the shape of eight spaced measurements, then verify
                # the complete series. Exclude linear ramps, monotonic axes, and integer axes.
                if precise_series(x, label) and not _is_monotonic(x) and np.std(np.diff(x)) > 1e-7:
                    z = x[np.linspace(0, len(x) - 1, 8, dtype=int)] - x[0]
                    key = (len(x), tuple(np.round(z / (abs(z).max() or 1), 7)))
                    samples = tuple(ids.get(row) for row in col)
                    # A repeated template can otherwise create millions of pairs.
                    if len(seen[key]) >= XSHEET_PER_SHEET:
                        continue
                    for other, y, other_samples, other_master in seen[key]:
                        if other[0] == sheet and (
                            not label or not other[2] or label == other[2]
                        ):
                            continue
                        delta = x[0] - y[0]
                        factor = x[np.argmax(abs(y))] / y[np.argmax(abs(y))]
                        if np.allclose(x, y + delta, atol=1e-10, rtol=1e-12):
                            rule = (
                                "duplicate_column"
                                if abs(delta) < 1e-10
                                else "additive_offset"
                            )
                            if rule == "duplicate_column" and (
                                INTERVAL.search(label)
                                or INTERVAL.search(other[2] or "")
                                or DUP_STAT_AXIS_HEADER.search(label)
                                or DUP_STAT_AXIS_HEADER.search(other[2] or "")
                                or _benign_duplicate_header_pair(other[2], label, other[0] == sheet)
                            ):
                                continue
                            if (
                                rule == "duplicate_column"
                                and other[0] != sheet
                                and (
                                    master
                                    or other_master
                                    or (
                                        label
                                        and normalized(label) == normalized(other[2])
                                    )
                                )
                                and same_samples(samples, other_samples)
                            ):
                                continue
                            add(rule, a=other, b=ref(j), n=len(x), delta=delta)
                        elif np.allclose(x, y * factor, rtol=1e-12, atol=1e-10):
                            add(
                                "multiplicative_offset",
                                a=other,
                                b=ref(j),
                                n=len(x),
                                factor=factor,
                            )
                    seen[key].append((ref(j), x, samples, master))

        if not simulation:
            paper.sheet(
                path.name, sheet, seg_data, seg_labels, seg_formula_exprs,
                ids=ids, master=master, seeded=seeded, xlsx=cached is not None,
            )

        # Segment-local replicate forensics (v5):
        # 1) Adjacent SD/SE columns identify the preceding column as a summary mean.
        by_seg = defaultdict(dict)
        for (j, seg), col in seg_data.items():
            by_seg[seg][j] = col
        for (j, seg) in seg_formula_exprs:
            by_seg[seg].setdefault(j, {})
        for seg, cols_in_seg in by_seg.items():
            for j in list(cols_in_seg):
                next_lbl = seg_labels.get((j + 1, seg), "")
                cur_lbl = seg_labels.get((j, seg), "")
                if SD_HEADER.search(next_lbl) and not REP.search(cur_lbl):
                    seg_summaries.add((j, seg))

            # 2) Formula-derived synthetic replicate detection (v5):
            # catches =K4+54, =N4-13, =(P4+Q4)/2+54, =(D4+E4)/2+50 even without "Rep" headers.
            for j, col in sorted(cols_in_seg.items()):
                cur_lbl = seg_labels.get((j, seg), "")
                if j == id_column or (j, seg) in seg_summaries or SUMMARY.search(cur_lbl):
                    continue
                exprs = seg_formula_exprs.get((j, seg), [])
                if len(exprs) < 10:
                    continue
                is_rep = bool(REP.search(cur_lbl))
                grouped = defaultdict(list)
                for r_idx, expr in exprs:
                    rel = _relative_formula(expr, j, r_idx)
                    match = _synthetic_formula_kind(rel, is_rep)
                    if match:
                        grouped[match].append(r_idx)
                for (kind, pattern), matched_rows in grouped.items():
                    vals = [col[r_idx] for r_idx in matched_rows if r_idx in col]
                    if len(matched_rows) >= 10 and (not vals or len(set(vals)) >= 8):
                        add(
                            "affine_replicate_formula",
                            column=[sheet, get_column_letter(j), cur_lbl],
                            kind=kind,
                            pattern=pattern,
                            rows=matched_rows[:10],
                            count=len(matched_rows),
                        )

            # 2b) Unequal-length / subset-overlap scale, shift, and affine copies (v6)
            for pair_hit in _detect_partial_linear_pairs(
                cols_in_seg, seg_raw, seg_labels, seg_summaries, id_column, sheet, seg, seg_formula_exprs
            ):
                rule_name = pair_hit.pop("rule")
                add(rule_name, **pair_hit)

            # 3) Scale-aware exact_midpoint (with MA-plot & =AVERAGE suppression)
            #    + constant_offset_midpoint (v5) for hardcoded (A+B)/2 + c traces.
            emitted_triples = set()
            for j, col in sorted(cols_in_seg.items()):
                if j < 3:
                    continue
                if any((k, seg) in seg_summaries for k in (j - 2, j - 1, j)):
                    continue
                if any(
                    SUMMARY.search(seg_labels.get((k, seg), ""))
                    for k in (j - 2, j - 1, j)
                ):
                    continue
                if (j - 2) not in cols_in_seg or (j - 1) not in cols_in_seg:
                    continue
                a_col, b_col = cols_in_seg[j - 2], cols_in_seg[j - 1]
                idx = sorted(col.keys() & a_col.keys() & b_col.keys())
                if len(idx) < 6:
                    continue
                lbls = [seg_labels.get((k, seg), "") for k in (j - 2, j - 1, j)]
                all_rep = all(REP.search(lbl) for lbl in lbls)
                # Suppress documented =AVERAGE(...) columns unless explicitly REP-labeled.
                if (j, seg) in seg_avg_cols and not all_rep:
                    continue
                if _is_ma_plot(cols_in_seg, j - 2, j - 1, j, idx):
                    continue

                # Check all 3 column permutations for exact_midpoint (default c=j first)
                for ja, jb, jc in (
                    (j - 2, j - 1, j),
                    (j - 2, j, j - 1),
                    (j - 1, j, j - 2),
                ):
                    if (jc, seg) in seg_avg_cols and not all_rep:
                        continue
                    A, B, C = cols_in_seg[ja], cols_in_seg[jb], cols_in_seg[jc]
                    if not (
                        all_rep
                        or (any(A[i] < B[i] for i in idx) and any(A[i] > B[i] for i in idx))
                    ):
                        continue
                    if len({A[i] - B[i] for i in idx}) < 4:
                        continue
                    # v6.2: A and B must differ relative to their scale, and the
                    # exact-match floor is scale-relative (no absolute epsilon),
                    # capped like the rounding term by a fraction of |A - B|.
                    if all(
                        abs(A[i] - B[i]) > 1e-5 * max(abs(A[i]), abs(B[i]), 1e-9)
                        and abs(C[i] - (A[i] + B[i]) / 2)
                        <= max(
                            min(
                                1e-6 * max(abs(A[i]), abs(B[i]), 1e-9),
                                (1e-2 if all_rep else 1e-3) * abs(A[i] - B[i]),
                            ),
                            min(
                                max(_half_ulp(C[i], seg_raw[(jc, seg)].get(i)), 1e-4 if all_rep else 0.0),
                                (1e-2 if all_rep else 1e-3) * abs(A[i] - B[i]),
                            ),
                        )
                        for i in idx
                    ):
                        triple_key = (seg, j - 2, j - 1, j)
                        if triple_key not in emitted_triples:
                            emitted_triples.add(triple_key)
                            add(
                                "exact_midpoint",
                                column=[sheet, get_column_letter(jc), seg_labels.get((jc, seg), "")],
                                rows=idx[:10],
                                n=len(idx),
                            )
                        break

                # Constant-offset midpoint (v5): hardcoded C = (A + B)/2 + offset (offset != 0)
                if len(idx) >= 10 and (seg, j - 2, j - 1, j) not in emitted_triples:
                    if not (
                        all_rep
                        or (any(a_col[i] < b_col[i] for i in idx) and any(a_col[i] > b_col[i] for i in idx))
                    ):
                        continue
                    if len({a_col[i] - b_col[i] for i in idx}) < 8:
                        continue
                    res = np.array([col[i] - (a_col[i] + b_col[i]) / 2 for i in idx])
                    offset = float(np.median(res))
                    c_scale = max(float(np.median(np.abs([col[i] for i in idx]))), 1e-12)
                    if (
                        abs(offset) > 1e-5 * c_scale
                        and np.std([col[i] - a_col[i] for i in idx]) > 1e-5 * c_scale
                        and np.std([col[i] - b_col[i] for i in idx]) > 1e-5 * c_scale
                        and all(
                            abs(a_col[i] - b_col[i])
                            > 1e-12 * max(abs(a_col[i]), abs(b_col[i]), abs(col[i]), 1e-300)
                            and abs((col[i] - (a_col[i] + b_col[i]) / 2) - offset)
                            <= max(
                                1e-10 * max(abs(col[i]), abs(offset), 1.0),
                                min(
                                    2.05 * _half_ulp(col[i], seg_raw[(j, seg)].get(i)),
                                    1e-3 * abs(a_col[i] - b_col[i]),
                                ),
                            )
                            for i in idx
                        )
                    ):
                        add(
                            "constant_offset_midpoint",
                            column=[sheet, get_column_letter(j), seg_labels.get((j, seg), "")],
                            offset=round(offset, 8),
                            rows=idx[:10],
                            n=len(idx),
                        )

        # v7: collect cross-sheet scale candidates (capped per sheet and per workbook).
        denominators[sheet] = {
            float(v)
            for col in seg_data.values()
            if len(col) >= 2
            for v in (np.mean(list(col.values())), np.median(list(col.values())))
            if abs(v) > 1e-12
        }
        picked = 0
        for (j, seg), col in sorted(seg_data.items(), key=lambda kv: kv[0][0]):
            if picked >= XSHEET_PER_SHEET or len(xsheet_columns) >= XSHEET_TOTAL:
                break
            if j == id_column or (j, seg) in seg_summaries:
                continue
            label = seg_labels.get((j, seg), "")
            x = _xsheet_candidate(col, label, seg_formula_exprs.get((j, seg), ()))
            if x is not None:
                picked += 1
                xsheet_columns.append(
                    dict(sheet=sheet, ref=[sheet, get_column_letter(j), label], values=x, rows=list(col))
                )

    # Pairs already reported as exact equal-length copies.
    flagged = {
        pair
        for h in hits
        if h["rule"] in ("multiplicative_offset", "duplicate_column")
        for a, b in [(tuple(h["a"][:2]), tuple(h["b"][:2]))]
        for pair in ((a, b), (b, a))
    }
    for hit in _cross_sheet_scale(xsheet_columns, denominators, flagged):
        add("cross_sheet_column_scale", **hit)
    return hits
