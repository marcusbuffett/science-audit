"""Stage-1 Cross-Paper Numerical & Curve Feature Extractor ("Shazam for Source Data").

Extracts multi-track forensic fingerprints from supplementary spreadsheets and
source-data workbooks, emitting zstd-compressed Parquet shards (``meta``,
``cols``, ``shingles``, ``raw_vals`` tables) to local disk or ``gs://`` prefixes:

- **Track 1 (Shazam Affine/Shift/Crop/Shuffle Shingles):**
  - Local curvature anchors (``|d2 x|`` local maxima, separation >= 4) + index 0;
    6 consecutive canonicalized 1st-diff angles ``atan2(dx_{k+1}, dx_k) mod pi``
    quantized on 2 staggered 64-bin grids -> ``uint64`` hash (invariant to
    positive/negative affine ``a*x + b`` and row cropping/shifting).
  - 2nd-difference angle shingles ``atan2(d2_{k+1}, d2_k) mod pi`` for ``L >= 16``
    (invariant to linear drift ``a*x + c*i + b``).
  - Exact 4-sig-fig winnowed 6-grams.
  - 16-perm MinHash (4 LSH bands of 4 perms) for row-shuffled clinical columns.
- **Track 2 (64-D Resampled Curve Vector, ``int8[64]``):**
  - For ``L >= 16``, resample to ``N=128``, sign-canonicalized z-score,
    concat ``[0.55 * 32D_DCT, 0.30 * 16D_diff_DCT, 0.15 * 16D_savgol_hp_envelope]``,
    L2-quantized to ``int8[64]``.
  - For ``L >= 100``, also emit 3 overlapping half-windows (0-50%, 25-75%, 50-100%).
- **Track 3 (Fractional-Tail ``x mod 1`` & First-Diff ``dx`` Shingles):**
  - Strict guards: ``med_dec >= 3``, non-low-denom, non-stepping-tail,
    >= 80% unique fractional tails -> winnowed 4-tuples + 4 MinHash LSH bands.
  - Winnowed 4-grams on non-constant, non-low-denom first differences ``dx``.
- **Track 4 (OOXML Workbook Genealogy):**
  - Fast ZIP-only extraction of ``file_sha256``, ``workbook_uid``
    (``xl/workbook.xml`` ``xr:uid`` / ``xr2:uid``, excluding Excel sentinels),
    ``calc_chain_sha256``, normalized ``styles_sha256``, ``theme_sha256``,
    ``created_ts_sec``, ``dc_creator_norm``, ``last_modified_by_norm``, and
    ``sheet_names_sig``.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from lxml import etree as LET
from scipy.fft import dct as scipy_dct
from scipy.signal import savgol_filter

from .detectors import source_data_forensics_v10 as v10

LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Version & Dimension Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "numeric_index_v1"
EXTRACTOR_VERSION = "num_shazam_v1"

MAX_BOOK_BYTES = 25 * 1024 * 1024  # 25 MiB guard per workbook
MAX_XML_MEMBER_BYTES = 10 * 1024 * 1024
MAX_JATS_SCAN_BYTES = 256 * 1024

CURVE_VEC_DIM = 64
CURVE_RESAMPLE_N = 128
CURVE_MIN_LEN = 16
CURVE_HALFWIN_MIN_LEN = 100

MIN_COL_LEN = 10
MIN_UNIQUE_VALS = 8
ANGLE_BINS = 64
ANGLE_TUPLE_LEN = 6
ANCHOR_MIN_SEP = 4
WINNOW_WINDOW = 6

# Strict per-column shingle caps so storage stays compact (<= ~15-25/col) and
# long 4,000-row omics/spectra columns never flood the inverted index.
MAX_AFFINE_ANCHORS = 5     # index 0 + top-4 strongest |d2| peaks (<= 10 shingles across 2 grids)
MAX_D2_ANCHORS = 4         # index 0 + top-3 strongest |d3| peaks (<= 8 shingles across 2 grids)
MAX_EXACT_SHINGLES = 4     # bottom-4 winnowed exact 4-sig 6-grams
MAX_TAIL_SHINGLES = 4      # bottom-4 winnowed fractional-tail 4-tuples
MAX_DX_SHINGLES = 4        # bottom-4 winnowed first-diff 4-grams

MINHASH_NUM_PERMS = 16
MINHASH_NUM_BANDS = 4
MINHASH_ROWS_PER_BAND = MINHASH_NUM_PERMS // MINHASH_NUM_BANDS

# Shingle kind codes (uint8)
SHINGLE_AFFINE_ANGLE_G0 = 1
SHINGLE_AFFINE_ANGLE_G1 = 2
SHINGLE_D2_ANGLE_G0 = 3
SHINGLE_D2_ANGLE_G1 = 4
SHINGLE_EXACT_4SIG = 5
SHINGLE_MINHASH_BAND = 6
SHINGLE_TAIL_TUPLE = 7
SHINGLE_TAIL_MINHASH = 8
SHINGLE_DX_4GRAM = 9

SHINGLE_KIND_NAMES: dict[int, str] = {
    SHINGLE_AFFINE_ANGLE_G0: "affine_angle_g0",
    SHINGLE_AFFINE_ANGLE_G1: "affine_angle_g1",
    SHINGLE_D2_ANGLE_G0: "d2_angle_g0",
    SHINGLE_D2_ANGLE_G1: "d2_angle_g1",
    SHINGLE_EXACT_4SIG: "exact_4sig",
    SHINGLE_MINHASH_BAND: "minhash_band",
    SHINGLE_TAIL_TUPLE: "tail_tuple",
    SHINGLE_TAIL_MINHASH: "tail_minhash",
    SHINGLE_DX_4GRAM: "dx_4gram",
}

BOOK_EXTENSIONS = frozenset({".xlsx", ".xlsm", ".xls", ".csv", ".tsv"})
OOXML_EXTENSIONS = frozenset({".xlsx", ".xlsm"})

# Deterministic 64-bit odd multipliers & addends for 16-perm universal MinHash.
_MH_A = np.array(
    [
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
        0xA0761D6478BD642F,
        0xE7037ED1A0B428DB,
        0x8EBC6AF09C88C6E3,
        0x589965CC75374CC3,
        0x1D8E4E27C47D124F,
        0xEB44ACCAB455D165,
        0xC6A4A7935BD1E995,
        0x2545F4914F6CDD1D,
        0xF1357AEA2E62A9C5,
        0x632BE59BD9B4E019,
        0xB492B66FBE98F273,
        0x4F1BBCDCBA748435,
    ],
    dtype=np.uint64,
)
_MH_B = np.array(
    [
        0x517CC1B727220A95,
        0x27D4EB2F165667C5,
        0x94D049BB133111E9,
        0xC2B2AE3D27D4EB4F,
        0x165667B19E3779F9,
        0x85EBCA77C2B2AE63,
        0x2F6E2B159E3779B1,
        0xA5A3564E27F8862D,
        0x6C62272E07BB0142,
        0x3C79AC492BA7B653,
        0x1C69B3F74AC4AE35,
        0xD1B54A32D192ED03,
        0x9FB21C651E98DF25,
        0x4BE98134A5976FD3,
        0x7F4A7C159E3779B9,
        0xE9846AF9B1A615D1,
    ],
    dtype=np.uint64,
)

# ---------------------------------------------------------------------------
# Stage-1 FP Defense Regexes
# ---------------------------------------------------------------------------

_TITLE_PUNCT_RX = re.compile(r"[^a-z0-9]+")

# Standard x-axis / coordinate / index / metadata column headers.
AXIS_HEADER_RX = re.compile(
    r"(?:^|[^a-z0-9])(?:"
    r"time|times|timepoint|time\s*point|timestamp|sec|secs|second|seconds|ms|msec|"
    r"min|mins|minute|minutes|hr|hrs|hour|hours|day|days|week|weeks|wk|wks|"
    r"month|months|year|years|yr|yrs|date|age|ages|"
    r"wavelength|wavenumber|cm-?1|nm|um|mm|hz|khz|mhz|ghz|freq|frequency|"
    r"mass|m/z|mz|2\s*-?\s*theta|2θ|theta|angle|deg|degree|degrees|rad|radian|ppm|"
    r"temp|temperature|kelvin|celsius|voltage|potential|mv|kv|ev|kev|mev|"
    r"position|pos|distance|dist|depth|height|length|radius|coord|coordinates?|"
    r"pixel|pixels|px|frame|frames|slice|slices|bin|bins|bucket|"
    r"index|idx|row|rows|rank|ranks|order|serial|number|no\.?|id|ids|"
    r"sample\s*id|subject\s*id|patient\s*id|gene\s*id|probe\s*id|"
    r"x|x-?axis|x_?val\w*|dose|doses|conc|conc\.|concentration|molar|log\s*conc|"
    r"retention\s*time|rt|scan|scans|cycle|cycles|epoch|epochs|step|steps|iteration"
    r")(?=$|[^a-z0-9])",
    re.IGNORECASE,
)

# Public benchmark / open-repository dataset identifiers.
PUBLIC_BENCHMARK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TCGA", re.compile(r"(?:^|[^a-z0-9])tcga(?:[-_\s][a-z0-9]+)?(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("GSE", re.compile(r"(?:^|[^a-z0-9])gse\d{3,}(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("GTEx", re.compile(r"(?:^|[^a-z0-9])gtex(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("NHANES", re.compile(r"(?:^|[^a-z0-9])nhanes(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("SEER", re.compile(r"(?:^|[^a-z0-9])seer(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("MIMIC", re.compile(r"(?:^|[^a-z0-9])mimic(?:[-_\s]?(?:ii|iii|iv|2|3|4))?(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("ImageNet", re.compile(r"(?:^|[^a-z0-9])imagenet(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("MNIST", re.compile(r"(?:^|[^a-z0-9])(?:fashion[-_\s]?)?mnist(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("NIST", re.compile(r"(?:^|[^a-z0-9])nist(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("ERA5", re.compile(r"(?:^|[^a-z0-9])era5(?=$|[^a-z0-9])", re.IGNORECASE)),
    ("CMIP", re.compile(r"(?:^|[^a-z0-9])cmip[356]?(?=$|[^a-z0-9])", re.IGNORECASE)),
)

# Excel default sentinel UIDs that appear identically across unrelated workbooks.
_SENTINEL_UID_RX = re.compile(
    r"^\{?(?:00000000-[0-9a-f]{4}-[0-9a-f]{4}-(?:0000|ffff)-(?:0000|ffff)00000000"
    r"|00000000-0000-0000-0000-000000000000)\}?$",
    re.IGNORECASE,
)
_GUID_RX = re.compile(
    r"^\{?[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\}?$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Self-contained Metadata & Quantization Helpers (no cv2/PIL dependency)
# ---------------------------------------------------------------------------


def normalize_title(title: str | None) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for title dedup."""
    if not title:
        return ""
    return _TITLE_PUNCT_RX.sub(" ", str(title).lower()).strip()


def normalize_doi(doi: str | None) -> str:
    """Canonical lowercase DOI without URL prefixes."""
    if not doi:
        return ""
    s = str(doi).strip().lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def serialize_authors_json(authors: Any) -> str:
    """Normalize author inputs into a compact JSON string."""
    if authors is None:
        return "[]"
    if isinstance(authors, str):
        stripped = authors.strip()
        if not stripped:
            return "[]"
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            parts = [p.strip() for p in re.split(r"[;|]", stripped) if p.strip()]
            return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    if isinstance(authors, (list, tuple)):
        return json.dumps(list(authors), ensure_ascii=False, separators=(",", ":"))
    return json.dumps([str(authors)], ensure_ascii=False, separators=(",", ":"))


def quantize_l2_int8(vec: np.ndarray) -> np.ndarray:
    """L2-normalize float vector(s) and apply scale-invariant max-abs SQ8 quantization."""
    arr = np.asarray(vec, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = arr / safe_norms
    max_abs = np.max(np.abs(unit), axis=1, keepdims=True)
    scale = np.where(max_abs > 1e-12, 127.0 / max_abs, 0.0)
    q = np.clip(np.rint(unit * scale), -127, 127).astype(np.int8)
    return q[0] if is_1d else q


def _blake2b_u64(payload: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def make_book_id(paper_id: str, asset: str) -> str:
    raw = f"{paper_id}|{asset}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def make_col_id(
    paper_id: str,
    asset: str,
    sheet: str,
    col_idx: int,
    start_row: int,
    end_row: int,
    window_tag: str = "full",
) -> str:
    raw = f"{paper_id}|{asset}|{sheet}|{col_idx}|{start_row}|{end_row}|{window_tag}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def detect_public_benchmark_tags(*texts: str | None) -> str:
    """Return sorted comma-separated benchmark tags matched across any provided texts."""
    joined = " ".join(t for t in texts if t)
    if not joined:
        return ""
    found: list[str] = []
    for tag, rx in PUBLIC_BENCHMARK_PATTERNS:
        if rx.search(joined):
            found.append(tag)
    return ",".join(found)


def _canonical_4sig(v: float) -> str:
    """Format finite float to canonical 4-sig-fig string (normalizing -0.0 -> '0')."""
    if not math.isfinite(v) or abs(v) < 1e-300:
        return "0"
    # Round to 4 sig figs via float round-trip so 1.230 -> 1.23 and -0.0 -> 0.
    s = f"{v:.4g}"
    fv = float(s)
    if fv == 0.0:
        return "0"
    return f"{fv:.4g}"


def _winnow_hashes(hashes: Sequence[int], window: int = WINNOW_WINDOW) -> list[tuple[int, int]]:
    """Schleimer et al. (2003) winnowing returning unique ``(hash_u64, offset)`` pairs."""
    n = len(hashes)
    if n == 0:
        return []
    w = max(1, min(int(window), n))
    selected: list[tuple[int, int]] = []
    last_pos = -1
    for i in range(0, n - w + 1):
        # Rightmost minimum breaks ties consistently across shifted crops.
        best_val = hashes[i]
        best_pos = i
        for j in range(i + 1, i + w):
            val = hashes[j]
            if val <= best_val:
                best_val = val
                best_pos = j
        if best_pos != last_pos:
            selected.append((int(best_val), int(best_pos)))
            last_pos = best_pos
    return selected


def _minhash_bands(tokens: Iterable[bytes], kind: int) -> list[tuple[int, int]]:
    """Compute 16-perm MinHash grouped into 4 LSH bands -> ``[(band_hash, band_idx)]``."""
    uniq_vals = sorted({_blake2b_u64(t) for t in tokens})
    if len(uniq_vals) < 4:
        return []
    arr = np.asarray(uniq_vals, dtype=np.uint64)
    with np.errstate(over="ignore"):
        # Shape: (16, M)
        permed = _MH_A[:, None] * arr[None, :] + _MH_B[:, None]
    sig = permed.min(axis=1)  # shape (16,) uint64
    out: list[tuple[int, int]] = []
    for b in range(MINHASH_NUM_BANDS):
        part = sig[b * MINHASH_ROWS_PER_BAND : (b + 1) * MINHASH_ROWS_PER_BAND]
        payload = bytes([kind, b]) + part.tobytes()
        out.append((_blake2b_u64(payload), b))
    return out


# ---------------------------------------------------------------------------
# Stage-1 FP Defenses (Column Eligibility)
# ---------------------------------------------------------------------------


def column_roughness(x: np.ndarray) -> float:
    """Normalized 2nd-difference roughness ``std(d2(z)) / std(z)``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < 4:
        return 0.0
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return 0.0
    z = (arr - float(np.mean(arr))) / sd
    d2 = np.diff(z, 2)
    return float(np.std(d2))


def _is_log_linear_in_index(x: np.ndarray, min_r2: float = 0.995) -> bool:
    """True when ``log(|x|)`` is nearly linear in row index (log-spaced axis)."""
    if len(x) < 4:
        return False
    if np.all(x > 0):
        lx = np.log(x)
    elif np.all(x < 0):
        lx = np.log(-x)
    else:
        return False
    return bool(v10.is_linear_in_index(lx, min_r2=min_r2))


def is_standard_axis_column(x: np.ndarray, header: str = "") -> tuple[bool, str]:
    """Return ``(is_rejected, reason)`` for standard x-axis / monotonic smooth columns."""
    if header and AXIS_HEADER_RX.search(header):
        return True, "axis_header"
    if v10.date_serials(x):
        return True, "excel_dates"
    if v10.is_axis(x):
        return True, "v10_axis"
    if v10.is_linear_in_index(x, min_r2=0.995):
        return True, "linear_in_index"
    if _is_log_linear_in_index(x, min_r2=0.995):
        return True, "log_linear_in_index"
    dx = np.diff(x)
    is_mono = bool(np.all(dx >= -1e-12) or np.all(dx <= 1e-12))
    rough = column_roughness(x)
    if is_mono and rough < 0.015:
        return True, "smooth_monotonic"
    # Piecewise-linear / cyclic sawtooth sweeps (e.g. CV voltage ramps, raster x-axes):
    # >= 85% of 2nd differences are effectively zero.
    if len(x) >= 10:
        d2 = np.diff(x, 2)
        sd = max(1e-12, float(np.std(x)))
        if float(np.mean(np.abs(d2) <= 1e-6 * sd)) >= 0.85:
            return True, "piecewise_linear_axis"
    return False, ""


def is_indexable_column(col: v10.Column) -> tuple[bool, str, float]:
    """Evaluate all Stage-1 FP defenses on a ``v10.Column``.

    Returns ``(keep, reject_reason, roughness)``.
    """
    x = np.asarray(col.x, dtype=np.float64)
    n = int(x.size)
    if n < MIN_COL_LEN:
        return False, "too_short", 0.0
    if not np.all(np.isfinite(x)):
        return False, "non_finite", 0.0
    if float(np.ptp(x)) <= 1e-12 or float(np.std(x)) <= 1e-12:
        return False, "constant", 0.0
    if int(np.unique(x).size) < MIN_UNIQUE_VALS:
        return False, "low_unique", 0.0
    # Reject sparse / zero- or plateau-dominated columns (>50% identical mode value)
    _, mode_counts = np.unique(np.round(x, 9), return_counts=True)
    if float(np.max(mode_counts)) / float(n) > 0.50:
        return False, "mode_dominated", 0.0
    if col.label and v10.SUMMARY_COLUMN.search(col.label):
        return False, "summary_header", 0.0
    if float(col.formula_rows.mean()) > 0.5:
        return False, "formula_column", 0.0
    rough = column_roughness(x)
    axis_bad, axis_reason = is_standard_axis_column(x, col.label)
    if axis_bad:
        return False, axis_reason, rough
    if v10.is_low_denom_grid(x):
        return False, "low_denom_grid", rough
    return True, "", rough


# ---------------------------------------------------------------------------
# Track 1: Shazam Affine / Shift / Crop / Shuffle Shingles
# ---------------------------------------------------------------------------


def _select_curvature_anchors(
    curv: np.ndarray,
    max_start: int,
    *,
    min_sep: int = ANCHOR_MIN_SEP,
    max_anchors: int = MAX_AFFINE_ANCHORS,
) -> list[int]:
    """Shift-invariant local-window peak picking on ``|d2|`` (or ``|d3|``) + index 0.

    Keeps index ``0`` plus up to ``max_anchors - 1`` strongest local curvature
    peaks separated by ``>= min_sep``. Because ``|d2(a*x+b)| = |a|*|d2(x)|``,
    ranking local peaks by curvature magnitude is strictly affine-invariant and
    caps per-column shingle cardinality cleanly for 4,000-row columns.
    """
    if max_start < 0:
        return []
    n = int(curv.size)
    radius = max(1, int(min_sep) - 1)
    if n == 0:
        return [0]

    # Local-window NMS is strictly local so cropping boundaries never shifts interior anchors.
    candidates: list[tuple[float, int]] = []
    for i in range(1, min(n, max_start + 1)):
        val = float(curv[i])
        if val <= 0.0:
            continue
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        win = curv[lo:hi]
        win_max = float(np.max(win))
        if val >= win_max - 1e-15:
            first_max = lo + int(np.argmax(win >= win_max - 1e-15))
            if first_max == i:
                candidates.append((val, i))

    # Rank peaks by descending curvature magnitude and greedily enforce min_sep.
    candidates.sort(key=lambda t: (-t[0], t[1]))
    chosen: list[int] = [0]
    for _, idx in candidates:
        if len(chosen) >= max_anchors:
            break
        if all(abs(idx - prev) >= min_sep for prev in chosen):
            chosen.append(idx)
    chosen.sort()
    return chosen


def _angle_shingles_from_diffs(
    diffs: np.ndarray,
    curv: np.ndarray,
    *,
    kind_g0: int,
    kind_g1: int,
    tuple_len: int = ANGLE_TUPLE_LEN,
    bins: int = ANGLE_BINS,
    min_sep: int = ANCHOR_MIN_SEP,
    max_anchors: int = MAX_AFFINE_ANCHORS,
) -> list[tuple[int, int, int]]:
    """Compute staggered-grid quantized angle shingles ``(hash_u64, kind, offset)``."""
    if diffs.size < tuple_len + 1:
        return []
    # theta_k = atan2(d_{k+1}, d_k) mod pi in [0, pi) -> invariant to ANY nonzero scale a!
    theta = np.mod(np.arctan2(diffs[1:], diffs[:-1]), math.pi)
    n_angles = int(theta.size)
    max_start = n_angles - tuple_len
    if max_start < 0:
        return []

    scaled = (theta / math.pi) * float(bins)
    q0 = np.floor(scaled).astype(np.int64) % bins
    q1 = np.floor(scaled + 0.5).astype(np.int64) % bins

    anchors = _select_curvature_anchors(
        curv, max_start, min_sep=min_sep, max_anchors=max_anchors
    )
    out: list[tuple[int, int, int]] = []
    for a in anchors:
        if a + tuple_len > n_angles:
            continue
        s0 = q0[a : a + tuple_len]
        s1 = q1[a : a + tuple_len]
        # Require >= 4 distinct angle bins out of 6 and genuine angular dispersion
        # to eliminate staircase/plateau/alternating-sign hubs.
        if int(np.unique(s0).size) < 4 and int(np.unique(s1).size) < 4:
            continue
        h0 = _blake2b_u64(bytes([kind_g0]) + s0.astype(np.uint8).tobytes())
        h1 = _blake2b_u64(bytes([kind_g1]) + s1.astype(np.uint8).tobytes())
        out.append((h0, kind_g0, int(a)))
        out.append((h1, kind_g1, int(a)))
    return out


def _bottom_k_winnow(
    hashes: Sequence[int],
    positions: Sequence[int],
    *,
    window: int = WINNOW_WINDOW,
    max_keep: int = MAX_EXACT_SHINGLES,
) -> list[tuple[int, int]]:
    """Winnow hashes then retain the ``max_keep`` smallest unique hashes (crop-stable bottom-k)."""
    win = _winnow_hashes(hashes, window=window)
    if not win:
        return []
    # Map winnowed index back to original row offset, deduplicating by hash.
    by_hash: dict[int, int] = {}
    for h, idx_in_valid in win:
        pos = int(positions[idx_in_valid])
        if h not in by_hash or pos < by_hash[h]:
            by_hash[h] = pos
    ordered = sorted(by_hash.items(), key=lambda kv: kv[0])[:max_keep]
    return [(int(h), int(pos)) for h, pos in ordered]


def extract_track1_shingles(x: np.ndarray) -> list[tuple[int, int, int]]:
    """Extract Track 1 Shazam shingles: ``[(shingle_hash, kind, offset), ...]``."""
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < MIN_COL_LEN:
        return []

    out: list[tuple[int, int, int]] = []

    # 1a. 1st-difference angle shingles (affine & crop/shift invariant, capped to MAX_AFFINE_ANCHORS)
    d1 = np.diff(arr)
    d2 = np.diff(d1)
    out.extend(
        _angle_shingles_from_diffs(
            d1,
            np.abs(d2),
            kind_g0=SHINGLE_AFFINE_ANGLE_G0,
            kind_g1=SHINGLE_AFFINE_ANGLE_G1,
            max_anchors=MAX_AFFINE_ANCHORS,
        )
    )

    # 1b. 2nd-difference angle shingles (linear-drift a*x + c*i + b invariant, L >= 16)
    if n >= 16:
        d3 = np.diff(d2)
        out.extend(
            _angle_shingles_from_diffs(
                d2,
                np.abs(d3),
                kind_g0=SHINGLE_D2_ANGLE_G0,
                kind_g1=SHINGLE_D2_ANGLE_G1,
                max_anchors=MAX_D2_ANCHORS,
            )
        )

    # 1c. Exact 4-sig-fig bottom-k winnowed 6-grams (require >= 4 distinct values per 6-gram)
    tokens = [_canonical_4sig(float(v)) for v in arr]
    if len(tokens) >= 6:
        valid_pos: list[int] = []
        gram_hashes: list[int] = []
        for i in range(len(tokens) - 5):
            gram = tokens[i : i + 6]
            if len(set(gram)) < 4:
                continue
            valid_pos.append(i)
            gram_hashes.append(_blake2b_u64((f"e4|{'|'.join(gram)}").encode("ascii")))
        for h, pos in _bottom_k_winnow(
            gram_hashes, valid_pos, window=WINNOW_WINDOW, max_keep=MAX_EXACT_SHINGLES
        ):
            out.append((h, SHINGLE_EXACT_4SIG, pos))

    # 1d. 16-perm MinHash (4 LSH bands) for row-shuffled clinical columns
    mh_tokens = [f"v4|{t}".encode("ascii") for t in tokens]
    for h, band in _minhash_bands(mh_tokens, SHINGLE_MINHASH_BAND):
        out.append((h, SHINGLE_MINHASH_BAND, band))

    return out


# ---------------------------------------------------------------------------
# Track 2: 64-D Resampled Curve Vector (int8[64])
# ---------------------------------------------------------------------------


def compute_curve_vector_i8(x: np.ndarray) -> np.ndarray | None:
    """Compute 64-D sign-canonicalized resampled curve descriptor ``int8[64]``.

    Concatenates ``[0.55 * 32D_DCT, 0.30 * 16D_diff_DCT, 0.15 * 16D_savgol_hp_envelope]``
    and L2-quantizes to ``int8[64]``. Returns ``None`` if ``len(x) < 16`` or constant.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    if n < CURVE_MIN_LEN:
        return None
    if float(np.std(arr)) <= 1e-12:
        return None

    grid_src = np.linspace(0.0, 1.0, n)
    grid_dst = np.linspace(0.0, 1.0, CURVE_RESAMPLE_N)
    resampled = np.interp(grid_dst, grid_src, arr)
    sd = float(np.std(resampled))
    if sd <= 1e-12:
        return None
    z = (resampled - float(np.mean(resampled))) / sd

    # Reject degenerate single-spike / outlier-dominated curves (e.g. a leaked header
    # year `1850` above near-zero values -> z is a delta spike that collides at cos=1.0).
    z_sq = np.sort(z * z)
    top_k_out = max(2, CURVE_RESAMPLE_N // 32)  # top 4 of 128 points
    if float(z_sq[-top_k_out:].sum()) / max(float(z_sq.sum()), 1e-12) > 0.85:
        return None

    # Sign canonicalization via dominant low-frequency AC DCT coefficient (indices 1..8)
    # so negated curves (-a*x + b) hash to the exact same orientation.
    full_dct = scipy_dct(z, type=2, norm="ortho")
    low_ac = full_dct[1:9]
    dom_idx = int(np.argmax(np.abs(low_ac)))
    if low_ac[dom_idx] < 0.0:
        z = -z
        full_dct = -full_dct

    # Block 1 (32-D): low-frequency AC DCT coefficients of z
    b1 = full_dct[1:33].astype(np.float32)
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm > 1e-8:
        b1 = b1 / b1_norm

    # Block 2 (16-D): first-difference DCT (captures slope & peak shape)
    dz = np.diff(z)
    dz_dct = scipy_dct(dz, type=2, norm="ortho")[1:17].astype(np.float32)
    b2_norm = float(np.linalg.norm(dz_dct))
    b2 = dz_dct / b2_norm if b2_norm > 1e-8 else dz_dct

    # Block 3 (16-D): Savitzky-Golay high-pass RMS energy envelope (16 bins of 8 pts)
    smooth = savgol_filter(z, window_length=15, polyorder=3)
    hp = z - smooth
    env = np.sqrt(np.mean(hp.reshape(16, CURVE_RESAMPLE_N // 16) ** 2, axis=1)).astype(np.float32)
    env = env - float(np.mean(env))
    b3_norm = float(np.linalg.norm(env))
    b3 = env / b3_norm if b3_norm > 1e-8 else env

    combined = np.concatenate([0.55 * b1, 0.30 * b2, 0.15 * b3]).astype(np.float32)
    if combined.shape != (CURVE_VEC_DIM,):
        raise RuntimeError(f"Expected {CURVE_VEC_DIM}-D curve vector, got {combined.shape}")
    return quantize_l2_int8(combined)


# ---------------------------------------------------------------------------
# Track 3: Fractional-Tail (x mod 1) & First-Diff (dx) Shingles
# ---------------------------------------------------------------------------


def is_tail_eligible(x: np.ndarray, dec: np.ndarray) -> tuple[bool, int]:
    """Strict Track-3 fractional-tail guard: ``med_dec >= 3``, non-low-denom,
    non-stepping-tail, >= 80% unique tails."""
    n = int(x.size)
    if n < MIN_COL_LEN:
        return False, 0
    med_dec = int(np.median(dec))
    if med_dec < 3:
        return False, med_dec
    if v10.is_low_denom_grid(x):
        return False, med_dec
    tails = np.mod(x, 1.0)
    mask = (dec >= 3) & (tails > 1e-6) & (tails < 1.0 - 1e-6)
    if float(mask.mean()) < 0.70:
        return False, med_dec
    if v10.has_stepping_tail(tails, mask):
        return False, med_dec
    uniq_tails = int(np.unique(np.round(tails, 6)).size)
    if uniq_tails < int(math.ceil(0.80 * n)):
        return False, med_dec
    # Reject near-zero tiny numbers (e.g. 0.0001..0.002) whose tails cluster near 0
    # instead of spanning [0, 1) like genuine high-precision measurements.
    if float(np.ptp(tails)) < 0.25 or float(np.std(tails)) < 0.08 or float(np.mean(tails < 0.01)) >= 0.30:
        return False, med_dec
    return True, med_dec


def extract_track3_shingles(
    x: np.ndarray,
    dec: np.ndarray,
) -> tuple[list[tuple[int, int, int]], bool, int]:
    """Extract Track 3 fractional-tail & first-diff shingles.

    Returns ``(shingles, tail_ok, med_dec)``.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = int(arr.size)
    med_dec = int(np.median(dec)) if dec.size else 0
    out: list[tuple[int, int, int]] = []

    tail_ok, med_dec = is_tail_eligible(arr, dec)
    if tail_ok:
        # 4-decimal quantized fractional tail in [0, 9999]
        tails = np.mod(arr, 1.0)
        t_q = np.rint(tails * 10000.0).astype(np.int64) % 10000
        if n >= 4:
            valid_pos: list[int] = []
            tuple_hashes: list[int] = []
            for i in range(n - 3):
                g = (int(t_q[i]), int(t_q[i + 1]), int(t_q[i + 2]), int(t_q[i + 3]))
                if 0 in g or len(set(g)) < 3:
                    continue
                valid_pos.append(i)
                tuple_hashes.append(
                    _blake2b_u64(f"t4|{g[0]}|{g[1]}|{g[2]}|{g[3]}".encode("ascii"))
                )
            for h, pos in _bottom_k_winnow(
                tuple_hashes, valid_pos, window=WINNOW_WINDOW, max_keep=MAX_TAIL_SHINGLES
            ):
                out.append((h, SHINGLE_TAIL_TUPLE, pos))

        mh_tokens = [f"tm|{int(v)}".encode("ascii") for v in t_q]
        for h, band in _minhash_bands(mh_tokens, SHINGLE_TAIL_MINHASH):
            out.append((h, SHINGLE_TAIL_MINHASH, band))

    # First-diff dx bottom-k winnowed 4-grams (non-constant, non-low-denom)
    if n >= 5:
        dx = np.diff(arr)
        sd_x = max(1.0, float(np.std(arr)))
        if (
            float(np.std(dx)) > 1e-9 * sd_x
            and int(np.unique(np.round(dx, 6)).size) >= max(5, int(0.5 * dx.size))
            and not v10.is_low_denom_grid(dx)
        ):
            dx_tokens = [_canonical_4sig(float(v)) for v in dx]
            valid_dx_pos: list[int] = []
            dx_hashes: list[int] = []
            for i in range(len(dx_tokens) - 3):
                gram = dx_tokens[i : i + 4]
                if "0" in gram or len(set(gram)) < 3:
                    continue
                valid_dx_pos.append(i)
                dx_hashes.append(_blake2b_u64(f"dx4|{'|'.join(gram)}".encode("ascii")))
            for h, pos in _bottom_k_winnow(
                dx_hashes, valid_dx_pos, window=WINNOW_WINDOW, max_keep=MAX_DX_SHINGLES
            ):
                out.append((h, SHINGLE_DX_4GRAM, pos))

    return out, tail_ok, med_dec


# ---------------------------------------------------------------------------
# Track 4: Fast ZIP-Only OOXML Workbook Genealogy
# ---------------------------------------------------------------------------


def _safe_xml_parser() -> LET.XMLParser:
    return LET.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=False)


def _normalize_uid(raw: str | None) -> str:
    if not raw:
        return ""
    s = raw.strip().upper()
    if not _GUID_RX.match(s):
        return ""
    if _SENTINEL_UID_RX.match(s):
        return ""
    inner = s.strip("{}")
    # Also reject any all-zero leading segment Excel synthetic UID.
    if inner.startswith("00000000-"):
        return ""
    return "{" + inner + "}"


def _normalize_xml_bytes_sha256(raw: bytes, *, strip_uid_attrs: bool = False) -> str:
    """Canonicalize XML whitespace (and optional revision UID attrs) and return SHA-256."""
    if not raw:
        return ""
    try:
        root = LET.fromstring(raw, parser=_safe_xml_parser())
        if root is None:
            return hashlib.sha256(raw).hexdigest()
        for el in root.iter():
            if el.text is not None:
                el.text = el.text.strip() or None
            if el.tail is not None:
                el.tail = el.tail.strip() or None
            if strip_uid_attrs and el.attrib:
                for k in list(el.attrib):
                    if k.endswith("}uid") or k == "uid":
                        del el.attrib[k]
        canon = LET.tostring(root, encoding="utf-8", xml_declaration=False)
        return hashlib.sha256(canon).hexdigest()
    except Exception:
        collapsed = re.sub(rb"\s+", b" ", raw).strip()
        return hashlib.sha256(collapsed).hexdigest()


def _parse_iso_ts_sec(text: str | None) -> int:
    if not text:
        return 0
    s = text.strip()
    if not s:
        return 0
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = int(dt.timestamp())
        # Guard against bogus pre-1990 or far-future dates
        if ts < 631152000 or ts > 2524608000:
            return 0
        return ts
    except ValueError:
        return 0


def _norm_person(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())[:120]


def _file_sha256_bounded(path: Path, max_bytes: int = MAX_BOOK_BYTES) -> tuple[str, int]:
    size = path.stat().st_size
    if size > max_bytes:
        return "", int(size)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest(), int(size)


def extract_ooxml_genealogy(path: Path, *, max_bytes: int = MAX_BOOK_BYTES) -> dict[str, Any]:
    """Fast ZIP-only extraction of OOXML genealogy fingerprints for one workbook."""
    out: dict[str, Any] = {
        "file_size": 0,
        "file_sha256": "",
        "workbook_uid": "",
        "calc_chain_sha256": "",
        "styles_sha256": "",
        "theme_sha256": "",
        "created_ts_sec": 0,
        "dc_creator_norm": "",
        "last_modified_by_norm": "",
        "sheet_names_sig": "",
        "n_sheets": 0,
    }
    try:
        sha, size = _file_sha256_bounded(path, max_bytes=max_bytes)
    except OSError:
        return out
    out["file_size"] = size
    out["file_sha256"] = sha
    if size <= 0 or size > max_bytes:
        return out

    if path.suffix.lower() not in OOXML_EXTENSIONS:
        if path.suffix.lower() in (".csv", ".tsv"):
            out["sheet_names_sig"] = re.sub(r"\s+", " ", path.stem.strip().lower())[:512]
            out["n_sheets"] = 1
        return out

    try:
        with zipfile.ZipFile(path) as zf:
            infos = {info.filename: info for info in zf.infolist()}

            def _read_member(name: str, limit: int = MAX_XML_MEMBER_BYTES) -> bytes | None:
                info = infos.get(name)
                if info is None or info.file_size <= 0 or info.file_size > limit:
                    return None
                return zf.read(info)

            # 1. xl/workbook.xml -> workbook_uid (xr:uid / xr2:uid) + sheet_names_sig
            wb_bytes = _read_member("xl/workbook.xml")
            if wb_bytes:
                try:
                    wb_root = LET.fromstring(wb_bytes, parser=_safe_xml_parser())
                    if wb_root is not None:
                        uid = ""
                        # Prefer <workbook ... xr*:uid> then <workbookView ... xr*:uid>
                        for k, v in wb_root.attrib.items():
                            if k.endswith("}uid") or k == "uid":
                                cand = _normalize_uid(v)
                                if cand:
                                    uid = cand
                                    break
                        if not uid:
                            for el in wb_root.iter():
                                local = LET.QName(el).localname if isinstance(el.tag, str) else ""
                                if local == "workbookView":
                                    for k, v in el.attrib.items():
                                        if k.endswith("}uid") or k == "uid":
                                            cand = _normalize_uid(v)
                                            if cand:
                                                uid = cand
                                                break
                                    if uid:
                                        break
                        out["workbook_uid"] = uid

                        sheet_names: list[str] = []
                        for el in wb_root.iter():
                            local = LET.QName(el).localname if isinstance(el.tag, str) else ""
                            if local == "sheet":
                                name = el.attrib.get("name")
                                if name is not None:
                                    sheet_names.append(re.sub(r"\s+", " ", name.strip().lower()))
                        out["n_sheets"] = len(sheet_names)
                        out["sheet_names_sig"] = "|".join(sheet_names)[:512]
                except Exception:
                    pass

            # 2. xl/calcChain.xml
            cc_bytes = _read_member("xl/calcChain.xml")
            if cc_bytes:
                out["calc_chain_sha256"] = _normalize_xml_bytes_sha256(cc_bytes)

            # 3. xl/styles.xml (normalized, stripping volatile revision UID attrs)
            st_bytes = _read_member("xl/styles.xml")
            if st_bytes:
                out["styles_sha256"] = _normalize_xml_bytes_sha256(st_bytes, strip_uid_attrs=True)

            # 4. xl/theme/theme1.xml
            th_bytes = _read_member("xl/theme/theme1.xml", limit=5 * 1024 * 1024)
            if th_bytes:
                out["theme_sha256"] = _normalize_xml_bytes_sha256(th_bytes)

            # 5. docProps/core.xml
            core_bytes = _read_member("docProps/core.xml", limit=1024 * 1024)
            if core_bytes:
                try:
                    core_root = LET.fromstring(core_bytes, parser=_safe_xml_parser())
                    if core_root is not None:
                        for el in core_root.iter():
                            local = LET.QName(el).localname if isinstance(el.tag, str) else ""
                            if local == "created" and el.text:
                                out["created_ts_sec"] = _parse_iso_ts_sec(el.text)
                            elif local == "creator" and el.text:
                                out["dc_creator_norm"] = _norm_person(el.text)
                            elif local == "lastModifiedBy" and el.text:
                                out["last_modified_by_norm"] = _norm_person(el.text)
                except Exception:
                    pass
    except (zipfile.BadZipFile, OSError, KeyError):
        pass

    return out


# ---------------------------------------------------------------------------
# Record Dataclasses & Paper-Level Extraction Entrypoint
# ---------------------------------------------------------------------------


@dataclass
class WorkbookMetaRecord:
    book_id: str
    paper_id: str
    doi: str
    year: int
    journal: str
    title_norm: str
    authors_json: str
    article_type: str
    asset: str
    source_path: str
    file_size: int
    file_sha256: str
    workbook_uid: str
    calc_chain_sha256: str
    styles_sha256: str
    theme_sha256: str
    created_ts_sec: int
    dc_creator_norm: str
    last_modified_by_norm: str
    sheet_names_sig: str
    n_sheets: int
    n_cols_indexed: int
    public_benchmark_tag: str
    extractor_version: str = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "paper_id": self.paper_id,
            "doi": self.doi,
            "year": int(self.year),
            "journal": self.journal,
            "title_norm": self.title_norm,
            "authors_json": self.authors_json,
            "article_type": self.article_type,
            "asset": self.asset,
            "source_path": self.source_path,
            "file_size": int(self.file_size),
            "file_sha256": self.file_sha256,
            "workbook_uid": self.workbook_uid,
            "calc_chain_sha256": self.calc_chain_sha256,
            "styles_sha256": self.styles_sha256,
            "theme_sha256": self.theme_sha256,
            "created_ts_sec": int(self.created_ts_sec),
            "dc_creator_norm": self.dc_creator_norm,
            "last_modified_by_norm": self.last_modified_by_norm,
            "sheet_names_sig": self.sheet_names_sig,
            "n_sheets": int(self.n_sheets),
            "n_cols_indexed": int(self.n_cols_indexed),
            "public_benchmark_tag": self.public_benchmark_tag,
            "extractor_version": self.extractor_version,
        }


@dataclass
class ColumnRecord:
    col_id: str
    book_id: str
    paper_id: str
    doi: str
    year: int
    journal: str
    title_norm: str
    authors_json: str
    article_type: str
    asset: str
    source_path: str
    sheet: str
    col_idx: int
    start_row: int
    end_row: int
    window_tag: str
    header: str
    length: int
    n_unique: int
    med_dec: int
    val_min: float
    val_max: float
    val_mean: float
    val_std: float
    roughness: float
    tail_eligible: bool
    public_benchmark_tag: str
    curve_vec_i8: np.ndarray | None
    extractor_version: str = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "col_id": self.col_id,
            "book_id": self.book_id,
            "paper_id": self.paper_id,
            "doi": self.doi,
            "year": int(self.year),
            "journal": self.journal,
            "title_norm": self.title_norm,
            "authors_json": self.authors_json,
            "article_type": self.article_type,
            "asset": self.asset,
            "source_path": self.source_path,
            "sheet": self.sheet,
            "col_idx": int(self.col_idx),
            "start_row": int(self.start_row),
            "end_row": int(self.end_row),
            "window_tag": self.window_tag,
            "header": self.header,
            "length": int(self.length),
            "n_unique": int(self.n_unique),
            "med_dec": int(self.med_dec),
            "val_min": float(self.val_min),
            "val_max": float(self.val_max),
            "val_mean": float(self.val_mean),
            "val_std": float(self.val_std),
            "roughness": float(self.roughness),
            "tail_eligible": bool(self.tail_eligible),
            "public_benchmark_tag": self.public_benchmark_tag,
            "curve_vec_i8": (
                self.curve_vec_i8.astype(np.int8).tolist()
                if self.curve_vec_i8 is not None
                else None
            ),
            "extractor_version": self.extractor_version,
        }


@dataclass
class ShingleRecord:
    shingle_hash: int
    kind: int
    col_id: str
    paper_id: str
    offset: int
    extractor_version: str = EXTRACTOR_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "shingle_hash": int(self.shingle_hash),
            "kind": int(self.kind),
            "col_id": self.col_id,
            "paper_id": self.paper_id,
            "offset": int(self.offset),
            "extractor_version": self.extractor_version,
        }


@dataclass
class RawValuesRecord:
    col_id: str
    paper_id: str
    vals: np.ndarray


@dataclass
class ExtractedPaperNumericRecords:
    meta: list[WorkbookMetaRecord] = field(default_factory=list)
    cols: list[ColumnRecord] = field(default_factory=list)
    shingles: list[ShingleRecord] = field(default_factory=list)
    raw_vals: list[RawValuesRecord] = field(default_factory=list)
    rejected_columns: dict[str, int] = field(default_factory=dict)


def _scan_xml_benchmark_text(xml_paths: Sequence[str | Path] | None) -> str:
    if not xml_paths:
        return ""
    chunks: list[str] = []
    for xp in xml_paths:
        p = Path(xp)
        try:
            if p.is_file():
                with p.open("rb") as fh:
                    raw = fh.read(MAX_JATS_SCAN_BYTES)
                chunks.append(raw.decode("utf-8", errors="ignore"))
        except OSError:
            continue
    return " ".join(chunks)


def _normalize_books_arg(
    books: Sequence[str | Path] | Mapping[str, str | Path],
) -> list[tuple[str, Path]]:
    if isinstance(books, Mapping):
        return [(str(asset), Path(p)) for asset, p in sorted(books.items())]
    out: list[tuple[str, Path]] = []
    for b in books:
        p = Path(b)
        out.append((p.name, p))
    return out


def extract_paper_numeric_records(
    paper_meta: dict[str, Any],
    books: Sequence[str | Path] | Mapping[str, str | Path],
    *,
    loaded_sheets: Sequence[v10.Sheet] | None = None,
    xml_paths: Sequence[str | Path] | None = None,
    max_book_bytes: int = MAX_BOOK_BYTES,
) -> ExtractedPaperNumericRecords:
    """Extract Track 1-4 numerical, curve, tail/dx, and OOXML genealogy records for a paper.

    Reuses ``source_data_forensics_v10`` bounded workbook loader (or pre-loaded
    ``loaded_sheets`` from ``worker.py`` so workbooks are never parsed twice).
    """
    paper_id = str(paper_meta.get("paper_id") or paper_meta.get("pmcid") or "")
    if not paper_id:
        raise ValueError("paper_meta must contain 'paper_id' or 'pmcid'")
    doi = normalize_doi(paper_meta.get("doi"))
    try:
        year = int(paper_meta.get("year") or 0)
    except (TypeError, ValueError):
        year = 0
    journal = str(paper_meta.get("journal") or "")
    title_raw = str(paper_meta.get("title") or paper_meta.get("title_norm") or "")
    title_norm = normalize_title(title_raw)
    authors_json = serialize_authors_json(
        paper_meta.get("authors_json")
        if "authors_json" in paper_meta
        else paper_meta.get("authors")
    )
    article_type = str(paper_meta.get("article_type") or "research-article").strip().lower()

    xml_text = _scan_xml_benchmark_text(xml_paths)
    paper_bench_tag = detect_public_benchmark_tags(title_raw, journal, xml_text)

    book_items = _normalize_books_arg(books)
    path_by_asset: dict[str, Path] = {asset: path for asset, path in book_items}

    # Pre-group caller-supplied loaded_sheets by asset name if provided.
    sheets_by_asset: dict[str, list[v10.Sheet]] = {}
    if loaded_sheets is not None:
        for sh in loaded_sheets:
            sheets_by_asset.setdefault(str(sh.asset), []).append(sh)

    result = ExtractedPaperNumericRecords()
    budget = [v10.PAPER_CELLS]
    seen_file_sha: set[str] = set()

    # Ensure every asset in loaded_sheets is visited even if books list was partial.
    ordered_assets: list[tuple[str, Path | None]] = [(a, p) for a, p in book_items]
    known_assets = {a for a, _ in ordered_assets}
    for asset_name in sorted(sheets_by_asset):
        if asset_name not in known_assets:
            ordered_assets.append((asset_name, path_by_asset.get(asset_name)))

    for asset, path in ordered_assets:
        source_path = str(path) if path is not None else ""
        if path is not None:
            try:
                file_size = path.stat().st_size
            except OSError:
                continue
            if file_size <= 0 or file_size > max_book_bytes:
                continue
            genealogy = extract_ooxml_genealogy(path, max_bytes=max_book_bytes)
        else:
            genealogy = {
                "file_size": 0,
                "file_sha256": "",
                "workbook_uid": "",
                "calc_chain_sha256": "",
                "styles_sha256": "",
                "theme_sha256": "",
                "created_ts_sec": 0,
                "dc_creator_norm": "",
                "last_modified_by_norm": "",
                "sheet_names_sig": "",
                "n_sheets": 0,
            }

        fsha = genealogy["file_sha256"]
        if fsha and fsha in seen_file_sha:
            continue
        if fsha:
            seen_file_sha.add(fsha)

        book_id = make_book_id(paper_id, asset)
        book_bench_tag = detect_public_benchmark_tags(
            paper_bench_tag, asset, genealogy["sheet_names_sig"]
        )

        # Load sheets (reuse caller-provided loaded_sheets when available).
        if loaded_sheets is not None:
            book_sheets = sheets_by_asset.get(asset, [])
        elif path is not None and path.suffix.lower() in (".xlsx", ".xlsm", ".csv", ".tsv"):
            book_sheets = []
            try:
                for sh in v10.load(path, asset, budget):
                    book_sheets.append(sh)
            except Exception as exc:
                LOG.debug("numeric_index skipped %s: %s", asset, exc)
                book_sheets = []
        else:
            book_sheets = []

        if not genealogy["sheet_names_sig"] and book_sheets:
            genealogy["sheet_names_sig"] = "|".join(
                re.sub(r"\s+", " ", str(s.name).strip().lower()) for s in book_sheets
            )[:512]
            genealogy["n_sheets"] = len(book_sheets)

        n_cols_book = 0
        for sh in book_sheets:
            sheet_bench_tag = detect_public_benchmark_tags(book_bench_tag, sh.name)
            try:
                cols = v10.columns_of(sh)
            except Exception:
                continue
            for col in cols:
                if n_cols_book >= v10.MAX_COLUMNS:
                    break
                keep, reject_reason, rough = is_indexable_column(col)
                if not keep:
                    result.rejected_columns[reject_reason] = (
                        result.rejected_columns.get(reject_reason, 0) + 1
                    )
                    continue

                x = np.asarray(col.x, dtype=np.float64)
                n_len = int(x.size)
                n_uniq = int(np.unique(x).size)
                dec = col.dec
                col_bench_tag = detect_public_benchmark_tags(sheet_bench_tag, col.label)

                # Track 1 shingles
                t1_shingles = extract_track1_shingles(x)
                # Track 3 shingles (tail + dx)
                t3_shingles, tail_ok, med_dec = extract_track3_shingles(x, dec)
                # Track 2 64-D resampled curve vector
                curve_vec = compute_curve_vector_i8(x)

                col_id = make_col_id(
                    paper_id, asset, sh.name, col.index, col.start, col.end, "full"
                )
                result.cols.append(
                    ColumnRecord(
                        col_id=col_id,
                        book_id=book_id,
                        paper_id=paper_id,
                        doi=doi,
                        year=year,
                        journal=journal,
                        title_norm=title_norm,
                        authors_json=authors_json,
                        article_type=article_type,
                        asset=asset,
                        source_path=source_path,
                        sheet=str(sh.name),
                        col_idx=int(col.index),
                        start_row=int(col.start),
                        end_row=int(col.end),
                        window_tag="full",
                        header=str(col.label)[:200],
                        length=n_len,
                        n_unique=n_uniq,
                        med_dec=int(med_dec),
                        val_min=float(np.min(x)),
                        val_max=float(np.max(x)),
                        val_mean=float(np.mean(x)),
                        val_std=float(np.std(x)),
                        roughness=float(rough),
                        tail_eligible=bool(tail_ok),
                        public_benchmark_tag=col_bench_tag,
                        curve_vec_i8=curve_vec,
                    )
                )
                result.raw_vals.append(RawValuesRecord(col_id=col_id, paper_id=paper_id, vals=x))
                n_cols_book += 1

                # Deduplicate by (kind, shingle_hash) per column (keeping earliest offset)
                # to prevent O(m^2) Cartesian join explosions on repeated motifs.
                seen_sh: set[tuple[int, int]] = set()
                for sh_hash, kind, offset in (*t1_shingles, *t3_shingles):
                    key = (kind, sh_hash)
                    if key in seen_sh:
                        continue
                    seen_sh.add(key)
                    result.shingles.append(
                        ShingleRecord(
                            shingle_hash=int(sh_hash),
                            kind=int(kind),
                            col_id=col_id,
                            paper_id=paper_id,
                            offset=int(offset),
                        )
                    )

                # Track 2 half-window curve vectors for long columns (L >= 100)
                if n_len >= CURVE_HALFWIN_MIN_LEN:
                    hw = n_len // 2
                    half_slices = (
                        ("win0", 0, hw),
                        ("win1", n_len // 4, n_len // 4 + hw),
                        ("win2", n_len - hw, n_len),
                    )
                    for wtag, ws, we in half_slices:
                        sub_x = x[ws:we]
                        if (
                            v10.is_low_denom_grid(sub_x)
                            or is_standard_axis_column(sub_x, col.label)[0]
                        ):
                            continue
                        sub_vec = compute_curve_vector_i8(sub_x)
                        if sub_vec is None:
                            continue
                        w_start = int(col.start) + ws
                        w_end = int(col.start) + we - 1
                        w_col_id = make_col_id(
                            paper_id, asset, sh.name, col.index, w_start, w_end, wtag
                        )
                        result.cols.append(
                            ColumnRecord(
                                col_id=w_col_id,
                                book_id=book_id,
                                paper_id=paper_id,
                                doi=doi,
                                year=year,
                                journal=journal,
                                title_norm=title_norm,
                                authors_json=authors_json,
                                article_type=article_type,
                                asset=asset,
                                source_path=source_path,
                                sheet=str(sh.name),
                                col_idx=int(col.index),
                                start_row=w_start,
                                end_row=w_end,
                                window_tag=wtag,
                                header=str(col.label)[:200],
                                length=int(sub_x.size),
                                n_unique=int(np.unique(sub_x).size),
                                med_dec=int(med_dec),
                                val_min=float(np.min(sub_x)),
                                val_max=float(np.max(sub_x)),
                                val_mean=float(np.mean(sub_x)),
                                val_std=float(np.std(sub_x)),
                                roughness=float(column_roughness(sub_x)),
                                tail_eligible=False,
                                public_benchmark_tag=col_bench_tag,
                                curve_vec_i8=sub_vec,
                            )
                        )

        result.meta.append(
            WorkbookMetaRecord(
                book_id=book_id,
                paper_id=paper_id,
                doi=doi,
                year=year,
                journal=journal,
                title_norm=title_norm,
                authors_json=authors_json,
                article_type=article_type,
                asset=asset,
                source_path=source_path,
                file_size=int(genealogy["file_size"]),
                file_sha256=genealogy["file_sha256"],
                workbook_uid=genealogy["workbook_uid"],
                calc_chain_sha256=genealogy["calc_chain_sha256"],
                styles_sha256=genealogy["styles_sha256"],
                theme_sha256=genealogy["theme_sha256"],
                created_ts_sec=int(genealogy["created_ts_sec"]),
                dc_creator_norm=genealogy["dc_creator_norm"],
                last_modified_by_norm=genealogy["last_modified_by_norm"],
                sheet_names_sig=genealogy["sheet_names_sig"],
                n_sheets=int(genealogy["n_sheets"]),
                n_cols_indexed=int(n_cols_book),
                public_benchmark_tag=book_bench_tag,
            )
        )

    return result


# ---------------------------------------------------------------------------
# PyArrow Schemas, Parquet Shard Emitter & Reader
# ---------------------------------------------------------------------------


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for numeric index Parquet shard I/O."
        ) from exc
    return pa, pq


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    bucket, _, prefix = uri[5:].partition("/")
    return bucket, prefix.strip("/")


def get_meta_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("book_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("doi", pa.string()),
            pa.field("year", pa.int32()),
            pa.field("journal", pa.string()),
            pa.field("title_norm", pa.string()),
            pa.field("authors_json", pa.string()),
            pa.field("article_type", pa.string()),
            pa.field("asset", pa.string()),
            pa.field("source_path", pa.string()),
            pa.field("file_size", pa.int64()),
            pa.field("file_sha256", pa.string()),
            pa.field("workbook_uid", pa.string()),
            pa.field("calc_chain_sha256", pa.string()),
            pa.field("styles_sha256", pa.string()),
            pa.field("theme_sha256", pa.string()),
            pa.field("created_ts_sec", pa.int64()),
            pa.field("dc_creator_norm", pa.string()),
            pa.field("last_modified_by_norm", pa.string()),
            pa.field("sheet_names_sig", pa.string()),
            pa.field("n_sheets", pa.int32()),
            pa.field("n_cols_indexed", pa.int32()),
            pa.field("public_benchmark_tag", pa.string()),
            pa.field("extractor_version", pa.string()),
        ]
    )


def get_cols_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("col_id", pa.string()),
            pa.field("book_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("doi", pa.string()),
            pa.field("year", pa.int32()),
            pa.field("journal", pa.string()),
            pa.field("title_norm", pa.string()),
            pa.field("authors_json", pa.string()),
            pa.field("article_type", pa.string()),
            pa.field("asset", pa.string()),
            pa.field("source_path", pa.string()),
            pa.field("sheet", pa.string()),
            pa.field("col_idx", pa.int32()),
            pa.field("start_row", pa.int32()),
            pa.field("end_row", pa.int32()),
            pa.field("window_tag", pa.string()),
            pa.field("header", pa.string()),
            pa.field("length", pa.int32()),
            pa.field("n_unique", pa.int32()),
            pa.field("med_dec", pa.int16()),
            pa.field("val_min", pa.float64()),
            pa.field("val_max", pa.float64()),
            pa.field("val_mean", pa.float64()),
            pa.field("val_std", pa.float64()),
            pa.field("roughness", pa.float32()),
            pa.field("tail_eligible", pa.bool_()),
            pa.field("public_benchmark_tag", pa.string()),
            pa.field("curve_vec_i8", pa.list_(pa.int8(), CURVE_VEC_DIM), nullable=True),
            pa.field("extractor_version", pa.string()),
        ]
    )


def get_shingles_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("shingle_hash", pa.uint64()),
            pa.field("kind", pa.uint8()),
            pa.field("col_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("offset", pa.int32()),
            pa.field("extractor_version", pa.string()),
        ]
    )


def get_raw_vals_arrow_schema():
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("col_id", pa.string()),
            pa.field("paper_id", pa.string()),
            pa.field("vals_f64", pa.list_(pa.float64())),
        ]
    )


_SCHEMA_GETTERS = {
    "raw_vals": get_raw_vals_arrow_schema,
    "meta": get_meta_arrow_schema,
    "cols": get_cols_arrow_schema,
    "shingles": get_shingles_arrow_schema,
}

_PARQUET_WRITE_OPTIONS: dict[str, dict[str, Any]] = {
    "raw_vals": {
        "use_dictionary": ["paper_id"],
        "compression_level": 9,
        "row_group_size": 4096,
    },
}


class NumericIndexEmitter:
    """Batched zstd-Parquet shard writer for ``meta``, ``cols``, ``shingles``, and ``raw_vals`` tables.

    Mirrors ``PanelIndexEmitter`` for seamless worker integration::

        with NumericIndexEmitter(output_uri_or_dir) as emitter:
            emitter.add_paper(paper_meta, books, loaded_sheets=sheets, xml_paths=xmls)
    """

    def __init__(
        self,
        output_uri_or_dir: str | Path,
        *,
        flush_every_papers: int = 40,
        flush_interval_sec: float = 300.0,
        worker_id: str | None = None,
        max_book_bytes: int = MAX_BOOK_BYTES,
    ):
        self.output = str(output_uri_or_dir)
        self.is_gcs = self.output.startswith("gs://")
        self.flush_every_papers = max(1, int(flush_every_papers))
        self.flush_interval_sec = float(flush_interval_sec)
        self.worker_id = worker_id or uuid.uuid4().hex[:8]
        self.max_book_bytes = int(max_book_bytes)

        self._meta_buf: list[WorkbookMetaRecord] = []
        self._cols_buf: list[ColumnRecord] = []
        self._shingles_buf: list[ShingleRecord] = []
        self._raw_vals_buf: list[RawValuesRecord] = []
        self._papers_in_buffer: int = 0
        self._shard_seq: int = 0
        self._last_flush_at: float = time.monotonic()

        self.total_papers: int = 0
        self.total_books: int = 0
        self.total_cols: int = 0
        self.total_shingles: int = 0
        self.written_shards: dict[str, list[str]] = {name: [] for name in _SCHEMA_GETTERS}
        self._gcs_bucket = None

    def _get_gcs_bucket(self):
        if self._gcs_bucket is None:
            from google.cloud import storage

            bucket_name, _ = _parse_gcs_uri(self.output)
            self._gcs_bucket = storage.Client().bucket(bucket_name)
        return self._gcs_bucket

    def __enter__(self) -> NumericIndexEmitter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def has_pending(self) -> bool:
        return self._papers_in_buffer > 0

    def should_flush(self) -> bool:
        return self.has_pending() and (
            self._papers_in_buffer >= self.flush_every_papers
            or time.monotonic() - self._last_flush_at >= self.flush_interval_sec
        )

    def add_records(self, extracted: ExtractedPaperNumericRecords) -> dict[str, int]:
        """Buffer already-extracted paper records and auto-flush on paper count or age."""
        self._meta_buf.extend(extracted.meta)
        self._cols_buf.extend(extracted.cols)
        self._shingles_buf.extend(extracted.shingles)
        self._raw_vals_buf.extend(extracted.raw_vals)
        self._papers_in_buffer += 1
        self.total_papers += 1
        self.total_books += len(extracted.meta)
        self.total_cols += len(extracted.cols)
        self.total_shingles += len(extracted.shingles)

        counts = {
            "books": len(extracted.meta),
            "cols": len(extracted.cols),
            "shingles": len(extracted.shingles),
        }
        if self.should_flush():
            self.flush()
        return counts

    def add_paper(
        self,
        paper_meta: dict[str, Any],
        books: Sequence[str | Path] | Mapping[str, str | Path],
        *,
        loaded_sheets: Sequence[v10.Sheet] | None = None,
        xml_paths: Sequence[str | Path] | None = None,
    ) -> dict[str, int]:
        """Extract Track 1-4 features for one paper, buffer, and auto-flush."""
        extracted = extract_paper_numeric_records(
            paper_meta,
            books,
            loaded_sheets=loaded_sheets,
            xml_paths=xml_paths,
            max_book_bytes=self.max_book_bytes,
        )
        return self.add_records(extracted)

    def _write_table(self, table_name: str, records: Sequence[Any], seq: int) -> str | None:
        if not records:
            return None
        pa, pq = _require_pyarrow()
        base_schema = _SCHEMA_GETTERS[table_name]()
        schema = base_schema.with_metadata(
            {
                b"schema_version": SCHEMA_VERSION.encode("utf-8"),
                b"extractor_version": EXTRACTOR_VERSION.encode("utf-8"),
            }
        )
        if table_name == "raw_vals":
            ends = np.cumsum([r.vals.size for r in records], dtype=np.int32)
            table = pa.Table.from_arrays(
                [
                    pa.array([r.col_id for r in records], type=pa.string()),
                    pa.array([r.paper_id for r in records], type=pa.string()),
                    pa.ListArray.from_arrays(
                        pa.array(np.concatenate([[0], ends]).astype(np.int32)),
                        pa.array(np.concatenate([r.vals for r in records]), type=pa.float64()),
                    ),
                ],
                schema=schema,
            )
        else:
            table = pa.Table.from_pylist([r.to_dict() for r in records], schema=schema)
        write_options = {"compression": "zstd", **_PARQUET_WRITE_OPTIONS.get(table_name, {})}
        shard_name = f"{table_name}_{self.worker_id}_{seq:05d}.parquet"

        if self.is_gcs:
            bucket = self._get_gcs_bucket()
            _, prefix = _parse_gcs_uri(self.output)
            blob_path = (
                f"{prefix}/{table_name}/{shard_name}"
                if prefix
                else f"{table_name}/{shard_name}"
            )
            buf = io.BytesIO()
            pq.write_table(table, buf, **write_options)
            bucket.blob(blob_path).upload_from_string(
                buf.getvalue(), content_type="application/octet-stream"
            )
            dest = f"gs://{bucket.name}/{blob_path}"
        else:
            out_dir = Path(self.output) / table_name
            out_dir.mkdir(parents=True, exist_ok=True)
            dest_path = out_dir / shard_name
            with tempfile.NamedTemporaryFile(
                dir=out_dir, suffix=".parquet.tmp", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
            try:
                pq.write_table(table, str(tmp_path), **write_options)
                os.replace(tmp_path, dest_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            dest = str(dest_path)

        return dest

    def flush(self) -> dict[str, str | None]:
        """Write buffered ``raw_vals``, ``meta``, ``cols``, and ``shingles`` shards."""
        buffers: dict[str, list[Any]] = {
            "raw_vals": self._raw_vals_buf,
            "meta": self._meta_buf,
            "cols": self._cols_buf,
            "shingles": self._shingles_buf,
        }
        written = {
            name: self._write_table(name, records, self._shard_seq)
            for name, records in buffers.items()
        }
        for name, dest in written.items():
            if dest is not None:
                self.written_shards[name].append(dest)
        if any(buffers.values()):
            self._shard_seq += 1
        for records in buffers.values():
            records.clear()
        self._papers_in_buffer = 0
        self._last_flush_at = time.monotonic()
        return written

    def close(self) -> dict[str, list[str]]:
        """Flush any remaining buffered rows and return written shard paths/URIs."""
        self.flush()
        return {k: list(v) for k, v in self.written_shards.items()}


def read_numeric_shards(
    uri_or_dir: str | Path | Sequence[str | Path],
    table_name: str,
    *,
    expected_extractor_version: str | None = EXTRACTOR_VERSION,
):
    """Read one ``meta``, ``cols``, ``shingles``, or ``raw_vals`` Parquet shard set with version validation."""
    if table_name not in _SCHEMA_GETTERS:
        raise ValueError(f"Unknown table_name {table_name!r}; expected one of {sorted(_SCHEMA_GETTERS)}")
    pa, pq = _require_pyarrow()
    tables = []
    seen_versions: set[str] = set()

    def _collect(table) -> None:
        meta = table.schema.metadata or {}
        if b"extractor_version" in meta:
            seen_versions.add(meta[b"extractor_version"].decode("utf-8"))
        if "extractor_version" in table.column_names and table.num_rows > 0:
            seen_versions.update(
                str(v) for v in table.column("extractor_version").to_pylist() if v is not None
            )
        tables.append(table)

    sources: Iterable[str | Path] = (
        [uri_or_dir] if isinstance(uri_or_dir, (str, Path)) else uri_or_dir
    )
    for src in sources:
        s = str(src)
        if s.startswith("gs://"):
            from google.cloud import storage

            bucket_name, prefix = _parse_gcs_uri(s)
            client = storage.Client()
            bucket = client.bucket(bucket_name)
            if prefix.endswith(".parquet"):
                blobs = [bucket.blob(prefix)]
            else:
                sub_prefix = f"{prefix}/{table_name}/" if prefix else f"{table_name}/"
                blobs = sorted(
                    (
                        b
                        for b in client.list_blobs(bucket_name, prefix=sub_prefix)
                        if b.name.endswith(".parquet")
                    ),
                    key=lambda b: b.name,
                )
            for blob in blobs:
                _collect(pq.read_table(pa.BufferReader(blob.download_as_bytes())))
        else:
            p = Path(s)
            if p.is_file():
                _collect(pq.read_table(str(p)))
            elif p.is_dir():
                sub = p / table_name
                if not sub.is_dir() and any((p / name).is_dir() for name in _SCHEMA_GETTERS):
                    continue
                search_dir = sub if sub.is_dir() else p
                for shard in sorted(search_dir.rglob("*.parquet")):
                    _collect(pq.read_table(str(shard)))
            else:
                raise FileNotFoundError(f"Numeric shard path not found: {p}")

    if len(seen_versions) > 1:
        raise ValueError(
            f"Mixed extractor_version across {table_name} shards: {sorted(seen_versions)}"
        )
    if expected_extractor_version is not None and seen_versions:
        actual = next(iter(seen_versions))
        if actual != expected_extractor_version:
            raise ValueError(
                f"Extractor version mismatch in {table_name}: expected {expected_extractor_version!r}, "
                f"found {actual!r}"
            )

    if not tables:
        schema = _SCHEMA_GETTERS[table_name]()
        return pa.Table.from_pylist([], schema=schema)
    return pa.concat_tables(tables, promote_options="default")
