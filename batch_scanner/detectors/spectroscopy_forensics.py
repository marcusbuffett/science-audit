"""Spectroscopy, Analytical Chemistry & Materials Forensics (batch_v14).

Deterministic forensic checks on both tabular Source Data (.xlsx, .csv, .tsv),
JATS XML tables (.xml, .nxml), and PDF vector spectra (.pdf):

1. ``spec_vector_peak_excision``:
   - Perfectly flat or exact linear bridge embedded inside an otherwise noisy
     spectral trace (ruling out zero-clipped/baseline-thresholded detectors,
     saturation ceilings, integer-quantized low-count floors, and shared axis
     breaks across sibling panels).
   - Abrupt non-monotonic X-axis reversals / backtracking inside a single
     supposedly monotonic spectral trace (strictly excluding cyclic
     voltammetry, hysteresis loops, Nyquist plots, closed outlines, isotherms,
     and double-stroked outlines).

2. ``spec_noise_floor_clone``:
   - Strips smooth peaks/baselines via Savitzky-Golay high-pass filtering,
     masks out flat/zero-clipped/saturated and sharp-peak ringing regions, and
     computes exact sliding masked FFT normalized cross-correlation (NCC)
     across distinct traces in the same paper. Flags broadband, high-entropy
     noise matches (NCC >= 0.90, Spearman >= 0.85 over >= 120 non-flat points)
     while excluding identical/affine copies of the same curve and shared
     instrument blank/background columns.

3. ``spec_xps_envelope_or_doublet_violation``:
   - On XPS source-data blocks (binding-energy x-axis + experimental/raw +
     fitted components/envelope):
     a) Fitted component sum + background materially contradicting the
        plotted fitted envelope across all standard export conventions
        (zero-based components, background-inclusive components, and
        background-subtracted sheets).
     b) Explicitly labeled non-overlapping spin-orbit doublet area ratios
        (2p3/2:2p1/2 vs 2:1, 3d5/2:3d3/2 vs 3:2, 4f7/2:4f5/2 vs 4:3)
        violating quantum-mechanical multiplicity by > 35% relative error
        (also checked on structured XPS summary tables).

4. ``spec_electrochem_faraday_or_ce_violation``:
   - On battery / electrochemistry cycling Source Data and JATS tables:
     a) Arithmetic closure contradiction where tabulated Coulombic efficiency
        (CE) contradicts both standard full-cell (Q_dis/Q_chg) and half-cell
        (Q_chg/Q_dis) definitions (including ±1 cycle indexing lag).
     b) Sustained physically impossible CE (> 101.5% across >= 5 consecutive
        post-formation cycles, or post-formation mean > 102% with median >
        101.5%) without disclosed pre-lithiation/pre-sodiation/shuttle
        explanation.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pymupdf

from ._pdf_safe import disable_struct_tree, shrink_store
from defusedxml import ElementTree as ET
from lxml import etree as LET
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from scipy.signal import savgol_filter
from scipy.stats import spearmanr

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

LOG = logging.getLogger(__name__)

MODULE = "spectroscopy_v14"
V14_SPEC_RULES = {
    "spec_vector_peak_excision",
    "spec_noise_floor_clone",
    "spec_xps_envelope_or_doublet_violation",
    "spec_electrochem_faraday_or_ce_violation",
}
V14_RULES = V14_SPEC_RULES

# Resource caps so large workbooks / PDFs stay fast and bounded in batch workers.
MAX_BOOK_BYTES = 25 << 20
MAX_PDF_BYTES = 30 << 20
MAX_SHEETS = 48
MAX_ROWS = 4_000
MAX_COLS = 96
MAX_SHEET_XML_BYTES = 20 << 20
MAX_SHARED_STRINGS = 100_000
MAX_PDF_PAGES = 60
MAX_PAGE_CONTENT_BYTES = 1_000_000
MAX_PAGE_DRAWINGS = 30_000
MAX_TRACES_FOR_NOISE = 120
MAX_HITS_PER_PAPER = 24

TABULAR_EXTS = {".xlsx", ".csv", ".tsv"}
XML_EXTS = {".xml", ".nxml"}
PDF_EXTS = {".pdf"}

# ---------------------------------------------------------------------------
# Domain regexes
# ---------------------------------------------------------------------------

_SPECTRAL_X_RX = re.compile(
    r"(?:2\s*[-]?\s*theta|2θ|two\s*theta|diffraction\s*angle|bragg\s*angle|"
    r"wavenumber|wave\s*number|raman\s*shift|cm\s*[-−^]\s*1|cm⁻¹|"
    r"binding\s*energy|(?:^|[^a-z])b\.?\s*e\.?(?:$|[^a-z])|kinetic\s*energy|photon\s*energy|"
    r"chemical\s*shift|(?:^|[^a-z])ppm(?:$|[^a-z])|wavelength|(?:^|[^a-z])nm(?:$|[^a-z])|"
    r"(?:^|[^a-z])ev(?:$|[^a-z])|(?:^|[^a-z])kev(?:$|[^a-z])|"
    r"energy\s*\(\s*e?v\s*\)|angle\s*\(\s*deg|(?:^|[^a-z])deg(?:ree)?s?(?:$|[^a-z])|°|"
    r"q\s*\(\s*[aå]\s*[-−^]\s*1|scattering\s*vector|(?:^|[^a-z])2q(?:$|[^a-z])|"
    r"retention\s*time|elution\s*(?:time|volume)|m/z|mass[- ]to[- ]charge)",
    re.IGNORECASE,
)

_SPECTRAL_CONTEXT_RX = re.compile(
    r"(?:(?:^|[^a-z])(?:xrd|pxrd|ftir|ft-ir|raman|xps|nmr|uv[- ]?vis|photoluminescence|"
    r"fluorescence|absorption|absorbance|transmittance|reflectance|exafs|xanes|xas|"
    r"saxs|waxs|gixrd|gisaxs|tga|dsc|eels|edx|eds|epr|esr|maldi|hplc|gc[- ]?ms|lc[- ]?ms|"
    r"spectrum|spectra|intensity|cps|counts)(?:$|[^a-z])|"
    r"2\s*[-]?\s*theta|2θ|wavenumber|raman\s*shift|binding\s*energy|wavelength|"
    r"cm\s*[-−^]\s*1|cm⁻¹)",
    re.IGNORECASE,
)

_NON_SPECTRAL_TABULAR_RX = re.compile(
    r"(?:limma|silac|proteom|rmsd|hbond|log2?fold|aveexpr|p[._-]?val|adj[._-]?p|"
    r"susceptib|power\s*factor|(?:^|[^a-z])zt(?:$|[^a-z])|discharge|charge\s*cap|"
    r"specific\s*cap|mah\s*[/·]?\s*g|cycle\s*(?:num|no|life)|current\s*density|"
    r"voltag|volatg|potential\s*\(|overpotential|time\s*\(\s*[smh]\s*\)|time\s*/\s*[smh]|"
    r"device\s*\d|digit\s*\d|trajectory|molecular\s*dynamics|density\s*of\s*state|"
    r"mobility|collision\s*cross|(?:^|[^a-z])ccs(?:$|[^a-z])|omega[cd])",
    re.IGNORECASE,
)

_TRANSIENT_ABS_RX = re.compile(
    r"(?:fs[- ]?ta|ns[- ]?ta|transient\s*absorp|(?:^|[^a-z])(?:tas|dads|eads|sads|lcp|rcp)(?:$|[^a-z])|"
    r"circular\s*dichroism|time\s*\(\s*(?:fs|ps|ns|µs|us)\s*\)|"
    r"[Δ△]\s*(?:a|od)\b|delta\s*(?:a|od)\b|\b\d+(?:\.\d+)?\s*(?:fs|ps|ns|µs|us)\b|"
    r"aexpt\s*[-−]\s*amodel|obs\s*[-−]\s*calc)",
    re.IGNORECASE,
)

_NON_MONOTONIC_PLOT_RX = re.compile(
    r"(?:cyclic\s*voltammetr|(?:^|[^a-z])cv(?:$|[^a-z])|hysteresis|m[-–]h|b[-–]h|"
    r"p[-–]e|magnetization|coerciv|ferroelectric|polarization\s*loop|"
    r"nyquist|(?:^|[^a-z])eis(?:$|[^a-z])|impedance|z['′]|z_?re|z_?im|imaginary|"
    r"adsorption|desorption|isotherm|bet\s*surface|p\s*/\s*p\s*0|"
    r"galvanostatic|charge[-/ ]discharge|(?:^|[^a-z])gcd(?:$|[^a-z])|voltage\s*profile|"
    r"stress[-– ]strain|tensile|load[-– ]displacement|nanoindentation|"
    r"phase\s*diagram|contour|trajectory|orbit|band\s*structure|brillouin|"
    r"dispersion|tomograph|schematic|inset|illustration|workflow|mechanism|"
    r"mv\s*s\s*[-−^]\s*1|scan\s*rate|current\s*density|specific\s*capacity|"
    r"mah\s*g|voltage\s*\(\s*v\s*\)|potential\s*\(\s*v\s*\)|vs\.?\s*li|vs\.?\s*rhe|"
    r"vs\.?\s*ag|vs\.?\s*sce|overpotential|tafel|lsv|polarization\s*curve)",
    re.IGNORECASE,
)

_SIMULATED_OR_SUMMARY_RX = re.compile(
    r"(?:(?:^|[^a-z])(?:dft|simulat\w*|calculat\w*|theoret\w*|model\w*|fit(?:ted|ting)?|"
    r"smooth\w*|filter\w*|interpolat\w*|ideal|standard|jcpds|icsd|pattern|reference|"
    r"baseline|background|backgnd|bkgd?|bg|blank|dark|substrate|residual\w*|"
    r"diff(?:erenc\w*)?|error|std|sd|sem|mean|average|avg|median|deriv(?:ative)?|"
    r"envelope|shirley|tougaard)(?:$|[^a-z])|pdf\s*#|d[iy]/d|sum\s*fit|total\s*fit)",
    re.IGNORECASE,
)

_NOISE_EXCLUDE_COL_RX = re.compile(
    r"(?:(?:^|[^a-z])(?:blank|background|backgnd|bkgd?|bg|baseline|dark|substrate|"
    r"shirley|tougaard|fit(?:ted|ting)?|envelope|sum|total|smooth\w*|model\w*|"
    r"calc(?:ulated)?|sim(?:ulated)?|theor\w*|residual\w*|diff(?:erenc\w*)?|error|"
    r"sd|sem|std|mean|average|avg|median|prompt|irf|decay|deconv\w*|lorentz\w*|"
    r"gauss\w*|voigt\w*)(?:$|[^a-z])|(?:^|[^a-z])(?:peak|comp(?:onent)?)\s*\d+|"
    r"obs\s*[-−]\s*calc|y_?obs\s*[-−]\s*y_?calc)",
    re.IGNORECASE,
)

_XPS_CONTEXT_RX = re.compile(
    r"(?:\bxps\b|x-?ray\s*photoelectron|binding\s*energy|\bb\.?\s*e\.?\s*\(\s*ev\s*\)|"
    r"\b(?:c|o|n|f|b|li|na|k)\s*1s\b|"
    r"\b(?:s|p|si|cl|al|ti|v|cr|mn|fe|co|ni|cu|zn|ga|mg|ca)\s*2p(?:\s*[13]/2)?\b|"
    r"\b(?:mo|ru|rh|pd|ag|cd|in|sn|sb|te|ce|la|zr|nb|y|sr|ba|cs|i|br|se|as)\s*3d(?:\s*[35]/2)?\b|"
    r"\b(?:pt|au|w|ir|bi|pb|ta|hf|re|os|hg|tl)\s*4f(?:\s*[57]/2)?\b|"
    r"2p\s*3/2|2p\s*1/2|3d\s*5/2|3d\s*3/2|4f\s*7/2|4f\s*5/2)",
    re.IGNORECASE,
)

_XPS_BE_COL_RX = re.compile(
    r"(?:binding\s*energy|\bb\.?\s*e\.?\b|\benergy\s*\(\s*ev\s*\)|\bev\b)",
    re.IGNORECASE,
)

_XPS_RAW_RX = re.compile(
    r"(?:^|[\s_\-(])(?:raw|exp(?:erimental)?|data|orig(?:inal)?|meas(?:ured)?|"
    r"spectrum|intensity|counts|cps)(?:$|[\s_\-)])",
    re.IGNORECASE,
)

_XPS_BG_RX = re.compile(
    r"(?:^|[^a-z])(?:bg|back\s*ground|background|backgnd|bkgd?|baseline|base\s*line|"
    r"shirley|tougaard|linear\s*bg)(?:$|[^a-z])",
    re.IGNORECASE,
)

_XPS_ENV_RX = re.compile(
    r"(?:^|[\s_\-(])(?:envelope|sum|sum\s*fit|total|total\s*fit|fit(?:ted)?|"
    r"overall|cumulative|fit\s*sum|fitted\s*curve|fit\s*curve|fitted\s*spectrum|"
    r"fitting|simulated\s*sum|model\s*sum)(?:$|[\s_\-)])",
    re.IGNORECASE,
)

_XPS_RESID_RX = re.compile(
    r"(?:^|[\s_\-(])(?:res(?:idual)?s?|diff(?:erence)?|error|err|std|sd|"
    r"chi\s*2|r\s*2|fwhm|area|atomic|at\.?\s*%|ratio|position|center)(?:$|[\s_\-)])",
    re.IGNORECASE,
)

# Spin-orbit doublet label parser
_DOUBLET_RX = re.compile(
    r"(?P<shell>2p|3p|4p|5p|3d|4d|5d|4f|5f)\s*[_-]?\s*(?P<j>(?:3|1|5|7)\s*/\s*2)",
    re.IGNORECASE,
)

# Elements with well-known severe spectral overlaps in XPS doublets:
# Ru 3d3/2 overlaps C 1s (~284.8 eV); Sb 3d5/2 overlaps O 1s (~530.5 eV);
# Mo 3d can overlap S 2s (~226 eV); Mn 2p / Fe 2p / Co 2p / Ni 2p / Cu 2p / Cr 2p / V 2p
# have strong multiplet splitting & Coster-Kronig satellites where single-component ratios
# often deviate unless tightly constrained.
_XPS_OVERLAP_ELEMENTS_RX = re.compile(
    r"(?:^|[^a-z])(?:ru\s*3d|sb\s*3d|bi\s*4f.*s\s*2p|s\s*2p.*bi\s*4f|"
    r"mo\s*3d.*s\s*2s|s\s*2s.*mo\s*3d|co\s*2p.*fe|ni\s*2p.*f\s*kll|"
    r"au\s*4f.*mg|pt\s*4f.*al)(?:$|[^a-z])",
    re.IGNORECASE,
)
_XPS_3D_TM_2P_RX = re.compile(
    r"(?:^|[^a-z])(?:fe|co|ni|mn|cu|cr|v)\s*(?:\(?(?:\d\+|ii|iii|iv|0)\)?)?\s*2p",
    re.IGNORECASE,
)

# Electrochemistry / battery cycling regexes
_BATTERY_CONTEXT_RX = re.compile(
    r"(?:coulombic\s*efficiency|\bce\s*\(\s*%\s*\)|\bce\s*%|"
    r"(?:charge|discharge|specific|areal|gravimetric|volumetric)\s*capacity|"
    r"mah\s*[/·]?\s*g|mah\s*g\s*[-−^]\s*1|mah\s*cm|cycling\s*(?:performance|stability|life)|"
    r"cycle\s*(?:number|life|no\.?)|lithium|sodium|potassium|zinc[- ]ion|cathode|anode|battery)",
    re.IGNORECASE,
)

_CE_COL_RX = re.compile(
    r"(?:coulombic\s*eff(?:iciency)?|coulomb\s*eff(?:iciency)?|"
    r"(?:^|[\s_\-(/])ce(?:\s*\(\s*100\s*%\s*\)|\s*\(\s*%\s*\)|\s*%|\s*/\s*%|$|[\s_\-)]))",
    re.IGNORECASE,
)

_CE_EXCLUDE_RX = re.compile(
    r"(?:retention|pce|power\s*conversion|faradaic|faraday|\bfe\b|quantum|eqe|iqe|"
    r"energy\s*eff|voltage\s*eff|round[- ]trip|thermal|optical|luminous|"
    r"catalytic|conversion|selectivity|yield|pcr|amplification|transfection|"
    r"capacity|mah|voltage|potential|current|resistance|impedance|cycle\s*(?:num|no|#)|"
    r"\bce\s*3d\b|\bce\s*4|\bceo2\b|cerium|counter\s*electrode|capillary\s*electrophoresis)",
    re.IGNORECASE,
)

_CHG_CAP_RX = re.compile(
    r"(?:(?:specific\s*|areal\s*|gravimetric\s*|volumetric\s*)?charg(?:e|ing)\s*(?:specific\s*)?cap(?:acity)?|"
    r"(?:^|[^a-z])(?:q|c)[_\s-]*ch(?:g|arge)?(?:$|[^a-z])|"
    r"(?:^|[^a-z])ch(?:g|arge)(?:\s*cap|\s*\(?\s*mah|\s*/\s*mah))",
    re.IGNORECASE,
)

_DIS_CAP_RX = re.compile(
    r"(?:(?:specific\s*|areal\s*|gravimetric\s*|volumetric\s*)?discharg(?:e|ing)\s*(?:specific\s*)?cap(?:acity)?|"
    r"(?:^|[^a-z])(?:q|c)[_\s-]*d(?:is)?ch(?:g|arge)?(?:$|[^a-z])|"
    r"(?:^|[^a-z])d(?:is)?ch(?:g|arge)(?:\s*cap|\s*\(?\s*mah|\s*/\s*mah))",
    re.IGNORECASE,
)

_CYCLE_COL_RX = re.compile(
    r"(?:^|[\s_\-(])(?:cycle(?:\s*(?:number|num|no\.?|#|index))?|cycles)(?:$|[\s_\-)])",
    re.IGNORECASE,
)

_CE_DISCLOSURE_RX = re.compile(
    r"(?:pre[- ]?lithiat|pre[- ]?sodiat|pre[- ]?potassiat|pre[- ]?zinc|"
    r"polysulfide\s*shuttle|shuttle\s*effect|"
    r"coulombic\s*efficienc(?:y|ies)\s*(?:exceed\w*|over|above|greater\s*than|higher\s*than|>)\s*100|"
    r"(?:^|[^a-z])ce\s*(?:>|exceed\w*|above|over)\s*100\s*%?|"
    r"(?:exceed\w*|above|over|>)\s*100\s*%\s*(?:coulombic\s*efficiency|ce(?:$|[^a-z])))",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TabularColumn:
    file: str
    sheet: str
    block_idx: int
    col_idx: int  # 1-based
    col_letter: str
    header: str
    sub_header: str
    rows: np.ndarray  # int64 1-based row indices
    values: np.ndarray  # float64
    is_x: bool = False

    @property
    def full_label(self) -> str:
        parts = [p for p in (self.header.strip(), self.sub_header.strip()) if p]
        return " | ".join(parts) if parts else f"Col {self.col_letter}"


@dataclass
class SpectralTrace:
    source_kind: str  # "tabular" | "pdf_vector"
    file: str
    location: str  # sheet+col or page+path_idx
    label: str
    context: str
    x: np.ndarray  # float64
    y: np.ndarray  # float64
    block_id: str  # groups sibling traces in the same figure/sheet block
    is_monotonic_x: bool = True
    x_step_median: float = 0.0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_float(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        s = v.strip()
        if not s or s.startswith("="):
            return None
        s = s.replace("−", "-").replace("–", "-").replace(",", "")
        if s.endswith("%"):
            s = s[:-1].strip()
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _is_text_cell(v) -> bool:
    if not isinstance(v, str):
        return False
    s = v.strip()
    if not s or s.startswith("="):
        return False
    return _safe_float(s) is None


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _is_monotonic(arr: np.ndarray, tol: float = 1e-12, min_frac: float = 0.98) -> tuple[bool, int]:
    """Return (is_monotonic, direction: +1 inc / -1 dec / 0 none)."""
    if len(arr) < 4:
        return False, 0
    d = np.diff(arr)
    nonzero = d[np.abs(d) > tol]
    if len(nonzero) < max(3, int(0.5 * len(d))):
        return False, 0
    pos = float(np.mean(nonzero > 0))
    neg = float(np.mean(nonzero < 0))
    if pos >= min_frac:
        return True, 1
    if neg >= min_frac:
        return True, -1
    return False, 0


def _mad(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    med = float(np.median(arr))
    return float(1.4826 * np.median(np.abs(arr - med)))


def _finite_round(val: float, digits: int = 5) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), digits)


def _make_hit(rule: str, file_name: str, score: float, evidence: dict, tier: str = "high") -> dict:
    return {
        "rule": rule,
        "module": MODULE,
        "tier": tier,
        "score": _finite_round(max(0.0, min(1.0, score)), 4),
        "file": file_name,
        "evidence": evidence,
    }


# ---------------------------------------------------------------------------
# Tabular loading (.xlsx, .csv, .tsv)
# ---------------------------------------------------------------------------


_CELL_COL_RX = re.compile(r"^([A-Z]{1,3})(\d+)$")


def _col_letters_to_zero_idx(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def _load_sheet_grid_xlsx_fast(path: Path) -> list[tuple[str, list[list]]] | None:
    """Fast C-accelerated lxml streaming .xlsx reader (20-30x faster than openpyxl, releases GIL)."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" not in names:
                return None

            # 1) Shared strings table (bounded to skip huge proteomics/genomics string tables)
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in names:
                if zf.getinfo("xl/sharedStrings.xml").file_size <= MAX_SHEET_XML_BYTES:
                    with zf.open("xl/sharedStrings.xml") as f:
                        for _, elem in LET.iterparse(f, events=("end",), tag="{*}si"):
                            shared_strings.append("".join(elem.itertext()))
                            elem.clear()
                            if len(shared_strings) >= MAX_SHARED_STRINGS:
                                break

            # 2) Workbook -> rels mapping
            rels: dict[str, str] = {}
            if "xl/_rels/workbook.xml.rels" in names:
                with zf.open("xl/_rels/workbook.xml.rels") as f:
                    rel_root = LET.parse(f).getroot()
                    for rel in rel_root:
                        rid = rel.get("Id")
                        tgt = rel.get("Target")
                        if rid and tgt:
                            tgt = tgt.lstrip("/")
                            if not tgt.startswith("xl/"):
                                tgt = "xl/" + tgt
                            rels[rid] = tgt

            sheet_targets: list[tuple[str, str]] = []
            with zf.open("xl/workbook.xml") as f:
                wb_root = LET.parse(f).getroot()
                for sh in wb_root.iter():
                    if not sh.tag.endswith("}sheet") and sh.tag != "sheet":
                        continue
                    sname = sh.get("name") or f"Sheet{len(sheet_targets) + 1}"
                    rid = None
                    for k, v in sh.attrib.items():
                        if k.endswith("}id") or k == "id":
                            rid = v
                            break
                    tgt = rels.get(rid or "")
                    if tgt and tgt in names:
                        sheet_targets.append((sname, tgt))
                    if len(sheet_targets) >= MAX_SHEETS:
                        break

            if not sheet_targets:
                return None

            # 3) Stream each worksheet XML up to MAX_ROWS x MAX_COLS
            sheets: list[tuple[str, list[list]]] = []
            for sname, tgt in sheet_targets:
                if zf.getinfo(tgt).file_size > MAX_SHEET_XML_BYTES:
                    continue
                rows: list[list] = []
                with zf.open(tgt) as f:
                    cur_r_num = 0
                    for _, row_el in LET.iterparse(f, events=("end",), tag="{*}row"):
                        r_attr = row_el.get("r")
                        if r_attr and r_attr.isdigit():
                            r_num = int(r_attr)
                        else:
                            r_num = cur_r_num + 1
                        cur_r_num = r_num
                        if r_num > MAX_ROWS:
                            row_el.clear()
                            break
                        # Pad skipped empty rows to preserve exact 1-based row indices
                        while len(rows) < r_num - 1:
                            rows.append([])

                        row_vals: list = []
                        fallback_c = 0
                        for c_el in row_el:
                            if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                                continue
                            ref = c_el.get("r")
                            if ref:
                                m = _CELL_COL_RX.match(ref)
                                if m:
                                    c_idx = _col_letters_to_zero_idx(m.group(1))
                                else:
                                    c_idx = fallback_c
                            else:
                                c_idx = fallback_c
                            fallback_c = c_idx + 1
                            if c_idx >= MAX_COLS:
                                continue

                            ctype = c_el.get("t")
                            val = None
                            if ctype == "inlineStr":
                                val = "".join(c_el.itertext())
                            else:
                                v_text = None
                                for ch in c_el:
                                    if ch.tag.endswith("}v") or ch.tag == "v":
                                        v_text = ch.text
                                        break
                                if v_text is not None:
                                    if ctype == "s":
                                        try:
                                            si = int(v_text)
                                            val = shared_strings[si] if 0 <= si < len(shared_strings) else None
                                        except ValueError:
                                            val = None
                                    elif ctype in ("str", "e"):
                                        val = v_text
                                    elif ctype == "b":
                                        val = v_text == "1"
                                    else:
                                        try:
                                            val = float(v_text)
                                        except ValueError:
                                            val = v_text
                            if val is not None:
                                if c_idx >= len(row_vals):
                                    row_vals.extend([None] * (c_idx + 1 - len(row_vals)))
                                row_vals[c_idx] = val
                        rows.append(row_vals)
                        row_el.clear()
                if rows:
                    sheets.append((sname, rows))
            return sheets
    except Exception:
        return None


def _load_sheet_grid_xlsx(path: Path) -> list[tuple[str, list[list]]]:
    if not path.is_file() or path.stat().st_size > MAX_BOOK_BYTES:
        return []
    fast = _load_sheet_grid_xlsx_fast(path)
    if fast is not None:
        return fast
    sheets: list[tuple[str, list[list]]] = []
    wb = None
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        for sheet_name in wb.sheetnames[:MAX_SHEETS]:
            ws = wb[sheet_name]
            rows: list[list] = []
            try:
                for r_idx, row in enumerate(ws.iter_rows(max_row=MAX_ROWS, max_col=MAX_COLS, values_only=True)):
                    if r_idx >= MAX_ROWS:
                        break
                    # Trim trailing None cells for compactness
                    r_list = list(row)
                    while r_list and r_list[-1] is None:
                        r_list.pop()
                    rows.append(r_list)
            except Exception:
                continue
            if rows:
                sheets.append((str(sheet_name), rows))
    except Exception:
        return []
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass
    return sheets


def _load_sheet_grid_csv(path: Path) -> list[tuple[str, list[list]]]:
    if not path.is_file() or path.stat().st_size > MAX_BOOK_BYTES:
        return []
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig", errors="replace")
        # Sniff delimiter if csv actually uses semicolon or tab
        if delim == ",":
            sample = text[:4096]
            if sample.count("\t") > sample.count(",") * 2:
                delim = "\t"
            elif sample.count(";") > sample.count(",") * 2:
                delim = ";"
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        rows: list[list] = []
        for idx, row in enumerate(reader):
            if idx >= MAX_ROWS:
                break
            rows.append(row[:MAX_COLS])
        return [(path.stem, rows)] if rows else []
    except Exception:
        return []


def _extract_columns_from_grid(file_name: str, sheet_name: str, rows: list[list]) -> list[TabularColumn]:
    """Parse a 2D sheet grid into contiguous column blocks with multi-row headers."""
    if not rows:
        return []
    max_c = max((len(r) for r in rows), default=0)
    if max_c == 0:
        return []
    n_rows = len(rows)

    # First pass: inspect each column to find its primary numeric run and header cells above it.
    raw_cols: dict[int, TabularColumn] = {}
    # Capture top-row block titles (often merged cells in row 0 or row 1, e.g., "Fig. 2a XPS Fe 2p")
    title_rows: dict[int, list[tuple[int, str]]] = {}
    for r in range(min(5, n_rows)):
        row = rows[r]
        items = []
        for c, val in enumerate(row):
            if _is_text_cell(val):
                items.append((c, _clean_text(str(val))))
        if items:
            title_rows[r] = items

    for c in range(max_c):
        num_rows: list[int] = []
        num_vals: list[float] = []
        first_num_r: int | None = None
        for r in range(n_rows):
            row = rows[r]
            if c >= len(row):
                continue
            f = _safe_float(row[c])
            if f is not None:
                if first_num_r is None:
                    first_num_r = r
                num_rows.append(r + 1)
                num_vals.append(f)
        if len(num_vals) < 6 or first_num_r is None:
            continue

        # Collect header text from up to 5 rows immediately above first_num_r
        hdr_parts: list[str] = []
        sub_parts: list[str] = []
        for hr in range(max(0, first_num_r - 5), first_num_r):
            row = rows[hr]
            if c < len(row) and _is_text_cell(row[c]):
                txt = _clean_text(str(row[c]))
                if txt:
                    if hr == first_num_r - 1:
                        sub_parts.append(txt)
                    else:
                        hdr_parts.append(txt)

        # If no direct header in top title rows, inherit nearest left merged-cell title
        # ONLY from rows strictly above the column's own header row (within 6 columns).
        if not hdr_parts and first_num_r >= 2:
            for tr in range(min(2, first_num_r - 1)):
                candidates = [
                    (tc, txt) for tc, txt in title_rows.get(tr, []) if 0 <= c - tc <= 8
                ]
                if candidates:
                    # Only if there is no intervening non-empty cell in the row below separating blocks
                    tc, txt = candidates[-1]
                    if tc < c and txt not in hdr_parts:
                        hdr_parts.append(txt)
                        break

        header = " | ".join(dict.fromkeys(hdr_parts))
        sub_header = " | ".join(dict.fromkeys(sub_parts))
        col_letter = get_column_letter(c + 1)
        arr = np.asarray(num_vals, dtype=np.float64)
        row_arr = np.asarray(num_rows, dtype=np.int64)
        raw_cols[c] = TabularColumn(
            file=file_name,
            sheet=sheet_name,
            block_idx=0,
            col_idx=c + 1,
            col_letter=col_letter,
            header=header,
            sub_header=sub_header,
            rows=row_arr,
            values=arr,
        )

    if not raw_cols:
        return []

    # Group contiguous columns (separated by >= 1 completely empty / non-numeric column) into blocks.
    sorted_c = sorted(raw_cols.keys())
    block_idx = 0
    prev_c = sorted_c[0]
    cols: list[TabularColumn] = []
    for c in sorted_c:
        if c - prev_c > 1:
            block_idx += 1
        col = raw_cols[c]
        col.block_idx = block_idx
        cols.append(col)
        prev_c = c

    # Tag x-axis columns within each block.
    by_block: dict[int, list[TabularColumn]] = defaultdict(list)
    for col in cols:
        by_block[col.block_idx].append(col)

    for bcols in by_block.values():
        for i, col in enumerate(bcols):
            lbl = col.full_label
            mono, _ = _is_monotonic(col.values, min_frac=0.97)
            if _SPECTRAL_X_RX.search(lbl) or _CYCLE_COL_RX.search(lbl) or _XPS_BE_COL_RX.search(lbl):
                if mono or len(col.values) >= 20:
                    col.is_x = True
            elif i == 0 and mono:
                # First column of a block that is strictly/uniformly monotonic is typically X
                diffs = np.diff(col.values)
                nz = diffs[np.abs(diffs) > 1e-12]
                if len(nz) >= 5:
                    step_cv = float(np.std(nz) / (abs(float(np.mean(nz))) + 1e-12))
                    if step_cv < 0.25:
                        col.is_x = True

    return cols


def _pair_tabular_traces(cols: list[TabularColumn], sheet_name: str) -> list[SpectralTrace]:
    """Pair X and Y columns within each block into SpectralTrace objects."""
    by_block: dict[int, list[TabularColumn]] = defaultdict(list)
    for col in cols:
        by_block[col.block_idx].append(col)

    traces: list[SpectralTrace] = []
    for b_idx, bcols in by_block.items():
        block_context = " ".join([sheet_name] + [c.full_label for c in bcols[:10]])
        active_x: TabularColumn | None = None
        for col in bcols:
            if col.is_x:
                active_x = col
                continue
            if active_x is None:
                # If no explicit X column, synthesize index x if sheet is clearly spectral
                if not _SPECTRAL_CONTEXT_RX.search(block_context):
                    continue
                x_vals = np.arange(len(col.values), dtype=np.float64)
                y_vals = col.values
                x_lbl = "index"
            else:
                # Align by row index!
                if len(active_x.rows) == len(col.rows) and np.array_equal(active_x.rows, col.rows):
                    x_vals = active_x.values
                    y_vals = col.values
                else:
                    common, ix, iy = np.intersect1d(active_x.rows, col.rows, return_indices=True)
                    if len(common) < 20:
                        continue
                    x_vals = active_x.values[ix]
                    y_vals = col.values[iy]
                x_lbl = active_x.full_label

            if len(y_vals) < 40:
                continue
            mono, _ = _is_monotonic(x_vals, min_frac=0.95)
            dx = np.abs(np.diff(x_vals))
            med_dx = float(np.median(dx[dx > 0])) if np.any(dx > 0) else 0.0
            traces.append(
                SpectralTrace(
                    source_kind="tabular",
                    file=col.file,
                    location=f"{sheet_name}!{col.col_letter}",
                    label=col.full_label,
                    context=f"{block_context} | X={x_lbl}",
                    x=x_vals,
                    y=y_vals,
                    block_id=f"{col.file}::{sheet_name}::b{b_idx}",
                    is_monotonic_x=mono,
                    x_step_median=med_dx,
                    extra={
                        "sheet": sheet_name,
                        "col": col.col_letter,
                        "x_col": active_x.col_letter if active_x else None,
                        "x_label": x_lbl,
                        "row_start": int(col.rows[0]),
                        "row_end": int(col.rows[-1]),
                    },
                )
            )
    return traces


# ---------------------------------------------------------------------------
# PDF vector spectra extraction (PyMuPDF)
# ---------------------------------------------------------------------------


def _extract_pdf_vector_traces(path: Path) -> list[SpectralTrace]:
    """Extract candidate spectral polylines (>= 40 vertices) with nearby axis text."""
    if not path.is_file() or path.stat().st_size > MAX_PDF_BYTES:
        return []
    traces: list[SpectralTrace] = []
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
                # Extract text blocks first (~1 ms): skip pages with zero spectral context
                # before invoking expensive C-level page.get_drawings().
                text_blocks: list[tuple[float, float, float, float, str]] = []
                for blk in page.get_text("blocks"):
                    if len(blk) >= 5 and isinstance(blk[4], str):
                        t = _clean_text(blk[4])
                        if t:
                            text_blocks.append((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), t))
                page_text_all = " ".join(tb[4] for tb in text_blocks)
                if not _SPECTRAL_CONTEXT_RX.search(page_text_all):
                    continue
                drawings = page.get_drawings()
            except Exception:
                continue
            if not drawings or len(drawings) > MAX_PAGE_DRAWINGS:
                continue

            page_traces_count = 0
            for d_idx, d in enumerate(drawings):
                if page_traces_count >= 40:
                    break
                items = d.get("items")
                if not items or len(items) < 35:
                    continue
                # Must be stroked (not pure fill, not invisible white stroke)
                stroke = d.get("color")
                fill = d.get("fill")
                if stroke is None:
                    continue
                if isinstance(stroke, (tuple, list)) and all(c >= 0.97 for c in stroke):
                    continue
                # Skip filled polygons (usually shaded areas, glyphs, boxes, double-stroke outlines)
                if fill is not None:
                    continue

                # Split drawing items into connected polylines
                subpaths: list[list[tuple[float, float]]] = []
                cur: list[tuple[float, float]] = []
                for it in items:
                    op = it[0]
                    if op == "l":
                        p1, p2 = it[1], it[2]
                        x1, y1 = float(p1.x), float(p1.y)
                        x2, y2 = float(p2.x), float(p2.y)
                        if not cur:
                            cur = [(x1, y1), (x2, y2)]
                        else:
                            lx, ly = cur[-1]
                            if abs(x1 - lx) <= 0.75 and abs(y1 - ly) <= 0.75:
                                cur.append((x2, y2))
                            else:
                                if len(cur) >= 40:
                                    subpaths.append(cur)
                                cur = [(x1, y1), (x2, y2)]
                    elif op == "c":
                        # Cubic Bezier: if part of a dense curve, record start & end
                        p1, p4 = it[1], it[4]
                        x1, y1 = float(p1.x), float(p1.y)
                        x4, y4 = float(p4.x), float(p4.y)
                        if not cur:
                            cur = [(x1, y1), (x4, y4)]
                        else:
                            lx, ly = cur[-1]
                            if abs(x1 - lx) <= 0.75 and abs(y1 - ly) <= 0.75:
                                cur.append((x4, y4))
                            else:
                                if len(cur) >= 40:
                                    subpaths.append(cur)
                                cur = [(x1, y1), (x4, y4)]
                    else:
                        if len(cur) >= 40:
                            subpaths.append(cur)
                        cur = []
                if len(cur) >= 40:
                    subpaths.append(cur)

                for sp_idx, pts in enumerate(subpaths):
                    arr = np.asarray(pts, dtype=np.float64)
                    # Remove exact consecutive duplicate vertices
                    if len(arr) >= 2:
                        keep = np.ones(len(arr), dtype=bool)
                        keep[1:] = (np.abs(np.diff(arr[:, 0])) > 1e-6) | (np.abs(np.diff(arr[:, 1])) > 1e-6)
                        arr = arr[keep]
                    if len(arr) < 40:
                        continue
                    xs = arr[:, 0]
                    # Invert PDF y so higher y means larger intensity upward
                    ys = -arr[:, 1]
                    x_min, x_max = float(xs.min()), float(xs.max())
                    y_min_pt, y_max_pt = float(arr[:, 1].min()), float(arr[:, 1].max())
                    w = x_max - x_min
                    h = y_max_pt - y_min_pt
                    if w < 45.0 or h < 8.0:
                        continue

                    # Exclude closed shapes / loops (start near end)
                    diag = math.hypot(w, h)
                    end_dist = math.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
                    if end_dist < 0.18 * diag:
                        continue

                    # Exclude hysteresis / CV / outline strokes that travel extensively in both X directions
                    dx = np.diff(xs)
                    pos_travel = float(np.sum(dx[dx > 0]))
                    neg_travel = float(np.sum(-dx[dx < 0]))
                    major_travel = max(pos_travel, neg_travel)
                    minor_travel = min(pos_travel, neg_travel)
                    if major_travel < 0.7 * w:
                        continue
                    # If backward travel exceeds 25% of forward travel, it's a loop/CV/Nyquist/schematic
                    if minor_travel > 0.25 * major_travel:
                        continue

                    # Gather local text around this polyline (margin 65 pt)
                    margin = 65.0
                    local_texts = [
                        t
                        for bx0, by0, bx1, by1, t in text_blocks
                        if bx1 >= x_min - margin
                        and bx0 <= x_max + margin
                        and by1 >= y_min_pt - margin
                        and by0 <= y_max_pt + margin
                    ]
                    local_ctx = " ".join(local_texts[:25])

                    mono, _ = _is_monotonic(xs, tol=1e-4, min_frac=0.98)
                    adx = np.abs(dx)
                    med_dx = float(np.median(adx[adx > 1e-5])) if np.any(adx > 1e-5) else 0.0

                    # Group sibling traces in the same figure frame by quantized x-interval
                    x_bucket = f"p{pno + 1}_x{int(round(x_min / 20.0))}_{int(round(x_max / 20.0))}"
                    traces.append(
                        SpectralTrace(
                            source_kind="pdf_vector",
                            file=path.name,
                            location=f"p{pno + 1}#path{d_idx}.{sp_idx}",
                            label=f"page {pno + 1} polyline #{d_idx}",
                            context=local_ctx,
                            x=xs,
                            y=ys,
                            block_id=f"{path.name}::{x_bucket}",
                            is_monotonic_x=mono,
                            x_step_median=med_dx,
                            extra={
                                "page": pno + 1,
                                "bbox": [round(x_min, 1), round(y_min_pt, 1), round(x_max, 1), round(y_max_pt, 1)],
                                "n_vertices": int(len(xs)),
                                "width_pt": round(w, 1),
                                "height_pt": round(h, 1),
                                "stroke": [round(float(c), 3) for c in stroke] if isinstance(stroke, (tuple, list)) else None,
                            },
                        )
                    )
                    page_traces_count += 1
    except Exception:
        return []
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
        shrink_store()
    return traces


# ---------------------------------------------------------------------------
# Rule 1: spec_vector_peak_excision
# ---------------------------------------------------------------------------


def _flank_noise_metrics(y: np.ndarray, start: int, end: int, win: int = 24) -> tuple[float, float, float, float]:
    """Return (left_noise, right_noise, min_nonzero_dy, flank_flat_frac)."""
    left = y[max(0, start - win) : start]
    right = y[end : min(len(y), end + win)]
    if len(left) < 8 or len(right) < 8:
        return 0.0, 0.0, 0.0, 1.0
    # Second difference cancels constant slopes & smooth peaks, isolating point-to-point noise
    d2_l = np.diff(left, n=2)
    d2_r = np.diff(right, n=2)
    noise_l = _mad(d2_l) / math.sqrt(6.0)
    noise_r = _mad(d2_r) / math.sqrt(6.0)
    # Quantization floor check: smallest nonzero first difference in flanks
    d1 = np.abs(np.concatenate([np.diff(left), np.diff(right)]))
    nz = d1[d1 > 1e-12]
    min_step = float(np.percentile(nz, 10)) if len(nz) >= 4 else 0.0
    flat_frac = float(np.mean(d1 <= 1e-12)) if len(d1) else 1.0
    return noise_l, noise_r, min_step, flat_frac


def _find_shared_gap_intervals(traces: list[SpectralTrace]) -> dict[str, list[tuple[float, float]]]:
    """Identify x-intervals where >= 2 sibling traces in the same block both have a huge dx jump
    (e.g., an intentional axis break or omitted CO2 band across all stacked spectra)."""
    by_block: dict[str, list[SpectralTrace]] = defaultdict(list)
    for t in traces:
        by_block[t.block_id].append(t)

    shared: dict[str, list[tuple[float, float]]] = {}
    for bid, group in by_block.items():
        if len(group) < 2:
            continue
        gaps_per_trace: list[list[tuple[float, float]]] = []
        for t in group:
            x_span = float(t.x.max() - t.x.min())
            if x_span <= 0 or t.x_step_median <= 0:
                continue
            dx = np.abs(np.diff(t.x))
            thresh = max(0.03 * x_span, 12.0 * t.x_step_median)
            idxs = np.where(dx >= thresh)[0]
            if len(idxs):
                gaps_per_trace.append([(float(min(t.x[i], t.x[i + 1])), float(max(t.x[i], t.x[i + 1]))) for i in idxs])
        if len(gaps_per_trace) < 2:
            continue
        # Any gap interval appearing in >= 2 traces (within 2% of x_span) is a shared panel break
        common_gaps: list[tuple[float, float]] = []
        all_gaps = [g for gl in gaps_per_trace for g in gl]
        for ga, gb in all_gaps:
            w = max(gb - ga, 1e-6)
            matches = sum(
                1
                for gl in gaps_per_trace
                if any(abs(a - ga) <= 0.15 * w and abs(b - gb) <= 0.15 * w for a, b in gl)
            )
            if matches >= 2:
                common_gaps.append((ga, gb))
        if common_gaps:
            shared[bid] = common_gaps
    return shared


def _detect_peak_excision_in_trace(
    trace: SpectralTrace, shared_gaps: list[tuple[float, float]]
) -> list[dict]:
    hits: list[dict] = []
    # Skip simulated / fitted / summary curves and non-monotonic / non-spectral plot types
    if _SIMULATED_OR_SUMMARY_RX.search(trace.label):
        return hits
    if _NON_MONOTONIC_PLOT_RX.search(trace.context) and not _SPECTRAL_CONTEXT_RX.search(trace.label):
        return hits
    if trace.source_kind == "tabular" and (
        _NON_SPECTRAL_TABULAR_RX.search(trace.label)
        or _NON_SPECTRAL_TABULAR_RX.search(trace.extra.get("x_label") or "")
    ):
        return hits

    x = trace.x
    y = trace.y
    n = len(x)
    if n < 40:
        return hits

    x_min, x_max = float(x.min()), float(x.max())
    x_span = x_max - x_min
    y_min, y_max = float(y.min()), float(y.max())
    y_range = y_max - y_min
    if x_span <= 0 or y_range <= 1e-12:
        return hits

    # Strictly require explicit spectral context for BOTH PDF vector and tabular traces
    # (prevents proteomics limma tables, battery cycling, and generic time-series from triggering)
    has_spectral_ctx = bool(
        _SPECTRAL_CONTEXT_RX.search(trace.context)
        or _SPECTRAL_CONTEXT_RX.search(trace.label)
        or _SPECTRAL_X_RX.search(trace.extra.get("x_label") or "")
    )
    if not has_spectral_ctx:
        return hits

    # ------------------------------------------------------------------
    # Mode 1A-i: Embedded flat or exact-linear bridge across >= 8 points
    # ------------------------------------------------------------------
    if trace.is_monotonic_x and n >= 50:
        # Reject heavily quantized / stepped / low-precision series where flat runs occur naturally
        unique_ratio = len(np.unique(y)) / float(n)
        if unique_ratio < 0.50:
            pass
        else:
            # Orient x ascending for clean indexing
            if x[-1] < x[0]:
                x_ord = x[::-1]
                y_ord = y[::-1]
            else:
                x_ord = x
                y_ord = y

            # Detect consecutive runs of near-zero second difference (covers BOTH flat y=c AND linear y=mx+b!)
            yn = (y_ord - y_min) / y_range
            d1 = np.abs(np.diff(yn))
            dx_ord = np.diff(x_ord)
            valid_dx = dx_ord > 1e-12 * x_span
            slopes = np.zeros_like(dx_ord)
            slopes[valid_dx] = np.diff(yn)[valid_dx] / (dx_ord[valid_dx] / x_span)
            d_slope = np.abs(np.diff(slopes))

            is_flat_step = d1 < 1e-6
            is_lin_step = np.zeros(len(d1), dtype=bool)
            if len(d_slope) > 0:
                collinear = d_slope < 1e-5
                is_lin_step[:-1] |= collinear
                is_lin_step[1:] |= collinear

            best_bridge = None
            for kind, mask in (("flat_bridge", is_flat_step), ("linear_bridge", is_lin_step)):
                i = 0
                while i < len(mask):
                    if not mask[i]:
                        i += 1
                        continue
                    j = i
                    while j < len(mask) and mask[j]:
                        j += 1
                    run_pts = j - i + 1
                    seg_x_span = float(x_ord[j] - x_ord[i])
                    seg_x_frac = seg_x_span / x_span
                    if run_pts >= 8:
                        if i >= 12 and (n - 1 - j) >= 12 and seg_x_frac <= 0.45:
                            seg_x = x_ord[i : j + 1]
                            seg_y = y_ord[i : j + 1]
                            if kind == "flat_bridge":
                                resid_std = float(np.std(seg_y))
                            else:
                                sx = seg_x - seg_x[0]
                                denom = float(np.dot(sx, sx))
                                if denom <= 0:
                                    i = j
                                    continue
                                slope = float(np.dot(sx, seg_y - seg_y[0]) / denom)
                                pred = seg_y[0] + slope * sx
                                resid_std = float(np.std(seg_y - pred))
                                if abs(seg_y[-1] - seg_y[0]) > 0.35 * y_range:
                                    i = j
                                    continue

                            if resid_std < 1e-6 * y_range:
                                seg_y_mid = float(np.median(seg_y))
                                left_win = y_ord[max(0, i - 24) : i]
                                right_win = y_ord[j + 1 : min(n, j + 25)]
                                at_global_floor = (
                                    seg_y_mid <= y_min + 0.01 * y_range
                                    or (abs(seg_y_mid) <= 1e-9 and y_min >= -1e-9)
                                )
                                at_global_ceil = seg_y_mid >= y_max - 0.01 * y_range
                                flanks_go_below = (
                                    float(np.min(left_win)) < float(np.min(seg_y)) - 1e-6 * y_range
                                    and float(np.min(right_win)) < float(np.min(seg_y)) - 1e-6 * y_range
                                )
                                flanks_go_above = (
                                    float(np.max(left_win)) > float(np.max(seg_y)) + 1e-6 * y_range
                                    and float(np.max(right_win)) > float(np.max(seg_y)) + 1e-6 * y_range
                                )
                                if (at_global_floor and not flanks_go_below) or (at_global_ceil and not flanks_go_above):
                                    i = j
                                    continue

                                noise_l, noise_r, min_step, flank_flat_frac = _flank_noise_metrics(y_ord, i, j + 1)
                                min_flank_noise = min(noise_l, noise_r)
                                noise_thresh = max(0.003 * y_range, 2.0 * min_step)
                                if trace.source_kind == "pdf_vector":
                                    noise_thresh = max(noise_thresh, 0.25)
                                if min_flank_noise >= noise_thresh and flank_flat_frac < 0.25:
                                    overall_flat_frac = float(np.mean(d1 < 1e-6))
                                    if overall_flat_frac < 0.35:
                                        if not any(
                                            abs(ga - float(seg_x[0])) <= 0.02 * x_span
                                            and abs(gb - float(seg_x[-1])) <= 0.02 * x_span
                                            for ga, gb in shared_gaps
                                        ):
                                            cand = (
                                                run_pts,
                                                kind,
                                                i,
                                                j,
                                                seg_x_frac,
                                                resid_std,
                                                noise_l,
                                                noise_r,
                                                float(seg_x[0]),
                                                float(seg_x[-1]),
                                                seg_y_mid,
                                            )
                                            if best_bridge is None or cand[0] > best_bridge[0]:
                                                best_bridge = cand
                    i = j
                if best_bridge is not None:
                    break

            if best_bridge is not None:
                run_pts, kind, i0, j0, seg_x_frac, resid_std, noise_l, noise_r, xa, xb, ymid = best_bridge
                hits.append(
                    _make_hit(
                        "spec_vector_peak_excision",
                        trace.file,
                        0.95 if run_pts >= 15 or seg_x_frac >= 0.04 else 0.91,
                        {
                            "subtype": kind,
                            "source_kind": trace.source_kind,
                            "location": trace.location,
                            "label": trace.label,
                            "n_points_total": int(n),
                            "unique_value_ratio": _finite_round(unique_ratio, 3),
                            "bridge_points": int(run_pts),
                            "bridge_x_start": _finite_round(xa, 4),
                            "bridge_x_end": _finite_round(xb, 4),
                            "bridge_x_fraction": _finite_round(seg_x_frac, 4),
                            "bridge_y_median": _finite_round(ymid, 4),
                            "bridge_resid_over_yrange": _finite_round(resid_std / y_range, 8),
                            "flank_noise_left_over_yrange": _finite_round(noise_l / y_range, 5),
                            "flank_noise_right_over_yrange": _finite_round(noise_r / y_range, 5),
                            "noise_to_bridge_ratio": _finite_round(
                                min(noise_l, noise_r) / max(resid_std, 1e-12 * y_range), 1
                            ),
                        },
                    )
                )
                return hits

    # ------------------------------------------------------------------
    # Mode 1A-ii: Single-segment wide straight bridge in dense PDF vector spectrum
    # (Adobe Illustrator vertex deletion leaves 1 giant straight dx segment!)
    # ------------------------------------------------------------------
    if (
        trace.source_kind == "pdf_vector"
        and trace.is_monotonic_x
        and n >= 100
        and trace.x_step_median > 0
        and float(trace.extra.get("width_pt", 0.0)) >= 80.0
    ):
        if x[-1] < x[0]:
            x_ord, y_ord = x[::-1], y[::-1]
        else:
            x_ord, y_ord = x, y
        dx = np.diff(x_ord)
        p90_dx = float(np.percentile(dx, 90))
        if p90_dx <= 3.5 * trace.x_step_median:
            gap_thresh = max(8.0, 0.04 * x_span, 20.0 * trace.x_step_median)
            gap_idxs = np.where((dx >= gap_thresh) & (dx <= 0.40 * x_span))[0]
            for gi in gap_idxs:
                if gi < 15 or gi > n - 17:
                    continue
                ga, gb = float(x_ord[gi]), float(x_ord[gi + 1])
                if any(abs(sa - ga) <= 0.02 * x_span and abs(sb - gb) <= 0.02 * x_span for sa, sb in shared_gaps):
                    continue
                ya, yb = float(y_ord[gi]), float(y_ord[gi + 1])
                if (min(ya, yb) <= y_min + 0.01 * y_range) or (max(ya, yb) >= y_max - 0.01 * y_range):
                    continue
                noise_l, noise_r, _, flat_frac = _flank_noise_metrics(y_ord, gi + 1, gi + 1, win=20)
                if min(noise_l, noise_r) >= max(0.004 * y_range, 0.30) and flat_frac < 0.25:
                    hits.append(
                        _make_hit(
                            "spec_vector_peak_excision",
                            trace.file,
                            0.92,
                            {
                                "subtype": "vector_deleted_vertices_bridge",
                                "source_kind": "pdf_vector",
                                "location": trace.location,
                                "page": trace.extra.get("page"),
                                "n_vertices": int(n),
                                "gap_dx_pt": _finite_round(float(dx[gi]), 2),
                                "median_dx_pt": _finite_round(trace.x_step_median, 3),
                                "gap_x_fraction": _finite_round(float(dx[gi]) / x_span, 4),
                                "flank_noise_left_pt": _finite_round(noise_l, 3),
                                "flank_noise_right_pt": _finite_round(noise_r, 3),
                                "context_excerpt": trace.context[:180],
                            },
                        )
                    )
                    return hits

    # ------------------------------------------------------------------
    # Mode 1B: Abrupt non-monotonic X-axis reversals / backtracking
    # ------------------------------------------------------------------
    dx = np.diff(x)
    pos_travel = float(np.sum(dx[dx > 0]))
    neg_travel = float(np.sum(-dx[dx < 0]))
    if max(pos_travel, neg_travel) <= 0:
        return hits
    dom_dir = 1.0 if pos_travel >= neg_travel else -1.0
    signed_dx = dx * dom_dir
    dom_step_frac = float(np.mean(signed_dx >= -1e-9))
    minor_travel_frac = min(pos_travel, neg_travel) / max(pos_travel, neg_travel)
    if dom_step_frac < 0.90 or minor_travel_frac > 0.18:
        return hits
    if _NON_MONOTONIC_PLOT_RX.search(trace.context):
        return hits
    if trace.source_kind == "pdf_vector" and float(trace.extra.get("width_pt", 0.0)) < 80.0:
        return hits

    # Find contiguous backward runs in signed_dx < 0
    # Require >= 3 consecutive backward steps for tabular data (single-step jumps back
    # to a lower X followed by a clean uniform scan are standard stitched Raman grating
    # windows or multi-bank synchrotron XRD detector exports).
    min_rev_steps = 3 if trace.source_kind == "tabular" else 2
    edge_margin = max(15, int(0.08 * n))
    rev_thresh = max(0.03 * x_span, 6.0) if trace.source_kind == "pdf_vector" else max(0.015 * x_span, 5.0 * trace.x_step_median)
    best_rev = None
    i = 0
    while i < len(signed_dx):
        if signed_dx[i] >= -1e-9:
            i += 1
            continue
        j = i
        while j < len(signed_dx) and signed_dx[j] < -1e-9:
            j += 1
        n_back_steps = j - i
        back_dist = float(-np.sum(signed_dx[i:j]))
        if (
            n_back_steps >= min_rev_steps
            and back_dist >= rev_thresh
            and back_dist <= 0.35 * x_span
            and i >= edge_margin
            and j <= len(signed_dx) - edge_margin
        ):
            after_fwd = float(np.sum(signed_dx[j : min(len(signed_dx), j + 15)]))
            before_fwd = float(np.sum(signed_dx[max(0, i - 15) : i]))
            if after_fwd > 0.5 * rev_thresh and before_fwd > 0.5 * rev_thresh:
                cand = (back_dist, i, j, float(x[i]), float(x[j]), n_back_steps)
                if best_rev is None or cand[0] > best_rev[0]:
                    best_rev = cand
        i = j

    if best_rev is not None:
        back_dist, i0, j0, x_start, x_end, n_steps = best_rev
        hits.append(
            _make_hit(
                "spec_vector_peak_excision",
                trace.file,
                0.93,
                {
                    "subtype": "non_monotonic_x_backtrack",
                    "source_kind": trace.source_kind,
                    "location": trace.location,
                    "label": trace.label,
                    "n_points_total": int(n),
                    "n_backtrack_steps": int(n_steps),
                    "backtrack_span": _finite_round(back_dist, 4),
                    "backtrack_x_fraction": _finite_round(back_dist / x_span, 4),
                    "reversal_index": int(i0),
                    "reversal_x_start": _finite_round(x_start, 4),
                    "reversal_x_end": _finite_round(x_end, 4),
                    "dominant_monotonic_step_frac": _finite_round(dom_step_frac, 4),
                    "context_excerpt": trace.context[:180],
                },
            )
        )

    return hits


# ---------------------------------------------------------------------------
# Rule 2: spec_noise_floor_clone
# ---------------------------------------------------------------------------


MAX_NOISE_LEN = 3000


@dataclass
class _NoiseSignature:
    trace: SpectralTrace
    x_ord: np.ndarray  # ascending physical x coordinates matching y_norm
    y_raw: np.ndarray  # raw y values matching y_norm
    y_norm: np.ndarray  # raw curve normalized to [0, 1]
    resid: np.ndarray  # masked high-pass residual (0 outside valid mask)
    mask: np.ndarray  # float64 1.0 where valid noise floor, 0.0 elsewhere
    n_valid: int
    noise_level: float  # MAD(diff(yn, 2)) high-frequency noise amplitude
    entropy: float
    max_psd_share: float
    # Precomputed FFT spectra at shared n_fft (filled lazily per batch)
    f_r: np.ndarray | None = None
    f_m: np.ndarray | None = None
    f_r2: np.ndarray | None = None
    n_fft: int = 0


def _spectral_entropy(r: np.ndarray) -> tuple[float, float]:
    """Normalized power spectral entropy in [0, 1] and max single-bin power share."""
    n = len(r)
    if n < 32:
        return 0.0, 1.0
    centered = r - float(np.mean(r))
    if float(np.std(centered)) <= 1e-12:
        return 0.0, 1.0
    spec = np.abs(np.fft.rfft(centered)) ** 2
    # Ignore DC bin
    spec = spec[1:]
    total = float(np.sum(spec))
    if total <= 0:
        return 0.0, 1.0
    p = spec / total
    max_share = float(np.max(p))
    nz = p[p > 0]
    ent = float(-np.sum(nz * np.log(nz)) / math.log(len(p))) if len(p) > 1 else 0.0
    return ent, max_share


def _extract_noise_signature(trace: SpectralTrace) -> _NoiseSignature | None:
    if len(trace.y) < 150 or not trace.is_monotonic_x:
        return None
    if _NOISE_EXCLUDE_COL_RX.search(trace.label) or _NOISE_EXCLUDE_COL_RX.search(
        trace.extra.get("x_label") or ""
    ):
        return None
    if _TRANSIENT_ABS_RX.search(trace.label) or _TRANSIENT_ABS_RX.search(trace.context):
        return None
    # Strictly require spectral context for BOTH tabular and PDF vector traces
    if trace.source_kind == "pdf_vector":
        if not _SPECTRAL_CONTEXT_RX.search(trace.context):
            return None
        if _NON_MONOTONIC_PLOT_RX.search(trace.context):
            return None
    else:
        if _NON_SPECTRAL_TABULAR_RX.search(trace.label) or _NON_SPECTRAL_TABULAR_RX.search(
            trace.extra.get("x_label") or ""
        ):
            return None
        if not (
            _SPECTRAL_CONTEXT_RX.search(trace.context)
            or _SPECTRAL_CONTEXT_RX.search(trace.label)
            or _SPECTRAL_X_RX.search(trace.extra.get("x_label") or "")
        ):
            return None

    x = trace.x
    y = trace.y
    if x[-1] < x[0]:
        x = x[::-1]
        y = y[::-1]

    y_min, y_max = float(y.min()), float(y.max())
    y_range = y_max - y_min
    if y_range <= 1e-12:
        return None
    yn = (y - y_min) / y_range

    # Cap length for speed while preserving full spectral resolution over 3000 points
    if len(yn) > MAX_NOISE_LEN:
        x = x[:MAX_NOISE_LEN]
        yn = yn[:MAX_NOISE_LEN]
        y = y[:MAX_NOISE_LEN]

    # Require genuine experimental high-frequency shot/thermal noise (rules out smooth
    # simulated curves and XPS deconvolved components sitting on an integrated Shirley BG)
    noise_level = _mad(np.diff(yn, n=2)) / math.sqrt(6.0)
    if noise_level < 0.0006:
        return None

    # Savitzky-Golay high-pass residual (window 11, polyorder 3) strips smooth peaks & baseline
    try:
        smooth = savgol_filter(yn, window_length=11, polyorder=3, mode="interp")
    except Exception:
        return None
    resid = yn - smooth

    # Build valid noise-floor mask:
    # 1) Exclude flat / zero-clipped / saturated regions via local rolling std over 7-point window
    k = 7
    csum = np.cumsum(np.insert(yn, 0, 0.0))
    csum2 = np.cumsum(np.insert(yn * yn, 0, 0.0))
    mean_w = (csum[k:] - csum[:-k]) / k
    var_w = np.maximum(0.0, (csum2[k:] - csum2[:-k]) / k - mean_w * mean_w)
    local_std = np.pad(np.sqrt(var_w), (k // 2, k - 1 - k // 2), mode="edge")

    not_flat = local_std > 1e-5
    not_clipped = (yn > 1e-6) & (yn < 1.0 - 1e-6) & (np.abs(y) > 1e-12)
    base_mask = not_flat & not_clipped
    if int(np.sum(base_mask)) < 120:
        return None

    # 2) Exclude sharp peak ringing (|resid| > 3.5 * MAD) and dilate by ±3 points around large peaks
    mad_r = _mad(resid[base_mask])
    if mad_r < 1e-5:
        return None
    spike = np.abs(resid) > 3.5 * mad_r
    if np.any(spike):
        kernel = np.ones(7, dtype=np.int32)
        spike_dilated = np.convolve(spike.astype(np.int32), kernel, mode="same") > 0
    else:
        spike_dilated = spike

    valid_mask = base_mask & (~spike_dilated)
    n_valid = int(np.sum(valid_mask))
    if n_valid < 120:
        return None

    valid_r = resid[valid_mask]
    if len(np.unique(np.round(valid_r, 7))) < 25:
        return None

    ent, max_share = _spectral_entropy(valid_r)
    if ent < 0.70 or max_share > 0.12:
        return None

    r_masked = np.where(valid_mask, resid - float(np.mean(valid_r)), 0.0)
    return _NoiseSignature(
        trace=trace,
        x_ord=x,
        y_raw=y,
        y_norm=yn,
        resid=r_masked,
        mask=valid_mask.astype(np.float64),
        n_valid=n_valid,
        noise_level=noise_level,
        entropy=ent,
        max_psd_share=max_share,
    )


def _ensure_fft(sig: _NoiseSignature, n_fft: int) -> None:
    if sig.n_fft == n_fft and sig.f_r is not None:
        return
    sig.f_r = np.fft.rfft(sig.resid, n_fft)
    sig.f_m = np.fft.rfft(sig.mask, n_fft)
    sig.f_r2 = np.fft.rfft(sig.resid * sig.resid, n_fft)
    sig.n_fft = n_fft


def _fft_masked_best_ncc(
    a: _NoiseSignature, b: _NoiseSignature, n_fft: int, min_overlap: int = 120
) -> tuple[float, int, int] | None:
    """Exact sliding masked Pearson NCC via precomputed FFTs.
    Returns (best_ncc, lag, overlap_count) where b[j] aligns with a[j + lag].
    """
    na, nb = len(a.resid), len(b.resid)
    _ensure_fft(a, n_fft)
    _ensure_fft(b, n_fft)
    fa, fma, fa2 = a.f_r, a.f_m, a.f_r2
    fb, fmb, fb2 = b.f_r, b.f_m, b.f_r2

    overlap = np.fft.irfft(fma * np.conj(fmb), n_fft)
    valid_lags = overlap >= (min_overlap - 0.5)
    if not np.any(valid_lags):
        return None

    sum_ab = np.fft.irfft(fa * np.conj(fb), n_fft)
    sum_a = np.fft.irfft(fa * np.conj(fmb), n_fft)
    sum_b = np.fft.irfft(fma * np.conj(fb), n_fft)
    sum_a2 = np.fft.irfft(fa2 * np.conj(fmb), n_fft)
    sum_b2 = np.fft.irfft(fma * np.conj(fb2), n_fft)

    ov = np.where(valid_lags, overlap, 1.0)
    num = sum_ab - (sum_a * sum_b) / ov
    var_a = sum_a2 - (sum_a * sum_a) / ov
    var_b = sum_b2 - (sum_b * sum_b) / ov
    denom = np.sqrt(np.maximum(0.0, var_a * var_b))

    ncc = np.where(valid_lags & (denom > 1e-12), num / np.where(denom > 1e-12, denom, 1.0), -2.0)
    best_idx = int(np.argmax(ncc))
    best_val = float(ncc[best_idx])
    if best_val < 0.88:
        return None

    lag = best_idx if best_idx < na else best_idx - n_fft
    return best_val, int(lag), int(round(float(overlap[best_idx])))


def _detect_noise_floor_clones(traces: list[SpectralTrace]) -> list[dict]:
    sigs: list[_NoiseSignature] = []
    for t in traces:
        if len(sigs) >= MAX_TRACES_FOR_NOISE:
            break
        sig = _extract_noise_signature(t)
        if sig is None:
            continue
        # Deduplicate exact/affine-identical copies of an already-added curve
        # (e.g., raw vs normalized or offset copies of the same column) so they
        # neither match each other nor emit redundant pairs against a third curve.
        is_dup = False
        for prev in sigs:
            if prev.trace.source_kind == sig.trace.source_kind and len(prev.y_norm) == len(sig.y_norm):
                r_raw = float(np.corrcoef(prev.y_norm, sig.y_norm)[0, 1])
                if math.isfinite(r_raw) and r_raw >= 0.998:
                    is_dup = True
                    break
        if not is_dup:
            sigs.append(sig)

    if len(sigs) < 2:
        return []

    max_len = max(len(s.resid) for s in sigs)
    shared_n_fft = 1 << (2 * max_len - 1).bit_length()

    hits: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            if len(hits) >= 8:
                return hits
            sa, sb = sigs[i], sigs[j]
            # Compare within same source_kind (tabular-tabular or pdf-pdf)
            if sa.trace.source_kind != sb.trace.source_kind:
                continue
            # Skip if traces have the exact same normalized sample label across panels
            # (re-plotting the same control/pristine spectrum in two figures, possibly with
            # baseline subtraction, is standard). Strip leading modality prefixes like "XRD |".
            def _norm_sample(s: str) -> str:
                s2 = re.sub(
                    r"\b(?:xrd|pxrd|raman|ftir|ft-ir|xps|nmr|uv-?vis|intensity|a\.?u\.?|arb\.?\s*units?|counts|cps|y-?axis)\b",
                    " ",
                    s.lower(),
                )
                return re.sub(r"[^a-z0-9]+", "", s2)

            lbl_a = _norm_sample(sa.trace.label)
            lbl_b = _norm_sample(sb.trace.label)
            if sa.trace.source_kind == "tabular" and lbl_a and lbl_a == lbl_b and sa.trace.block_id != sb.trace.block_id:
                continue

            res = _fft_masked_best_ncc(sa, sb, shared_n_fft, min_overlap=120)
            if res is None:
                continue
            _, lag, _ = res

            # Recompute exact time-domain correlation on aligned slices!
            na, nb = len(sa.resid), len(sb.resid)
            a_start = max(0, lag)
            b_start = max(0, -lag)
            ov_len = min(na - a_start, nb - b_start)
            if ov_len < 120:
                continue

            ma = sa.mask[a_start : a_start + ov_len] > 0.5
            mb = sb.mask[b_start : b_start + ov_len] > 0.5
            both = ma & mb
            n_both = int(np.sum(both))
            if n_both < 120:
                continue

            ua = sa.resid[a_start : a_start + ov_len][both]
            ub = sb.resid[b_start : b_start + ov_len][both]
            std_a = float(np.std(ua))
            std_b = float(np.std(ub))
            if std_a <= 1e-7 or std_b <= 1e-7:
                continue

            exact_r = float(np.corrcoef(ua, ub)[0, 1])
            if not math.isfinite(exact_r) or exact_r < 0.90:
                continue

            # Robust rank correlation guard: rejects spike-driven Pearson correlations
            sp = spearmanr(ua, ub)
            sp_r = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
            if not math.isfinite(sp_r) or sp_r < 0.85:
                continue

            # Verify broadband high spectral entropy on the overlapping residual itself
            ov_ent, ov_max_psd = _spectral_entropy(ua)
            if ov_ent < 0.72 or ov_max_psd > 0.12:
                continue
            # Also reject strongly autocorrelated smooth leakage (lag-1 autocorr > 0.65)
            if len(ua) > 10:
                ac1 = float(np.corrcoef(ua[:-1], ua[1:])[0, 1])
                if math.isfinite(ac1) and abs(ac1) > 0.65:
                    continue

            # Check whether full raw curves are ALREADY identical/affine copies OR differ only
            # by a smooth baseline subtraction (e.g., raw vs baseline-corrected / zoomed subrange)!
            ya_ov = sa.y_norm[a_start : a_start + ov_len]
            yb_ov = sb.y_norm[b_start : b_start + ov_len]
            ya_raw = sa.y_raw[a_start : a_start + ov_len]
            yb_raw = sb.y_raw[b_start : b_start + ov_len]

            # Physical X shift check (tabular data: requires BOTH index shift abs(lag) >= 5
            # AND physical X coordinate shift > 3*dx — rules out lag==0 CCD pixel-array matches
            # with slightly different grating calibrations AND cropped sub-windows on the same X!)
            phys_x_shifted = False
            phys_x_shift_val = 0.0
            if sa.trace.source_kind == "tabular":
                xa_ov = sa.x_ord[a_start : a_start + ov_len]
                xb_ov = sb.x_ord[b_start : b_start + ov_len]
                med_dx = max(sa.trace.x_step_median, sb.trace.x_step_median, 1e-9)
                if (
                    abs(lag) >= 5
                    and sa.trace.extra.get("x_label") != "index"
                    and sb.trace.extra.get("x_label") != "index"
                ):
                    phys_x_shift_val = float(np.median(np.abs(xa_ov - xb_ov)))
                    if phys_x_shift_val > 3.0 * med_dx and phys_x_shift_val < 0.6 * max(
                        float(xa_ov.max() - xa_ov.min()), float(xb_ov.max() - xb_ov.min()), 1e-9
                    ):
                        phys_x_shifted = True
            else:
                phys_x_shifted = abs(lag) >= 5

            # Guard 1: Exclude XPS deconvolved components sitting on the same Shirley background
            # (same block + same BE x-column at lag 0, OR identical tail values across >= 15% of points).
            if _XPS_CONTEXT_RX.search(sa.trace.context) and _XPS_CONTEXT_RX.search(sb.trace.context):
                if (
                    sa.trace.source_kind == "tabular"
                    and sa.trace.block_id == sb.trace.block_id
                    and sa.trace.extra.get("x_col") == sb.trace.extra.get("x_col")
                    and abs(lag) < 5
                ):
                    continue
                scale_raw = max(float(ya_raw.max() - ya_raw.min()), float(yb_raw.max() - yb_raw.min()), 1e-12)
                if float(np.mean(np.abs(ya_raw - yb_raw) < 1e-3 * scale_raw)) >= 0.15:
                    continue

            # Guard 2: Exclude unlabeled fit-residual / Rietveld difference curves paired with
            # a strictly non-negative spectrum (residual oscillates around 0 or stays <= 0).
            if sa.trace.source_kind == "tabular":
                a_pos = float(ya_raw.min()) >= -1e-9
                b_pos = float(yb_raw.min()) >= -1e-9
                a_range = max(float(ya_raw.max() - ya_raw.min()), 1e-12)
                b_range = max(float(yb_raw.max() - yb_raw.min()), 1e-12)
                a_resid_like = float(ya_raw.max()) <= 0 or (
                    float(ya_raw.min()) < -0.20 * a_range and abs(float(np.median(ya_raw))) < 0.08 * a_range
                )
                b_resid_like = float(yb_raw.max()) <= 0 or (
                    float(yb_raw.min()) < -0.20 * b_range and abs(float(np.median(yb_raw))) < 0.08 * b_range
                )
                if (a_pos and b_resid_like) or (b_pos and a_resid_like):
                    continue

            raw_r = float(np.corrcoef(ya_ov, yb_ov)[0, 1]) if (np.std(ya_ov) > 1e-9 and np.std(yb_ov) > 1e-9) else 1.0
            a_var = float(np.var(ya_ov))
            if a_var > 1e-12:
                alpha = float(np.cov(ya_ov, yb_ov, ddof=0)[0, 1] / a_var)
                beta = float(np.mean(yb_ov) - alpha * np.mean(ya_ov))
                affine_rmse = float(np.sqrt(np.mean((yb_ov - (alpha * ya_ov + beta)) ** 2)))
            else:
                affine_rmse = 0.0

            # Guard 3: Exclude cropped/zoomed/normalized exact copies of the same full spectrum!
            # (Unless genuinely shifted to a DIFFERENT physical X coordinate in tabular data!)
            if (raw_r >= 0.992 and affine_rmse < 0.025) and not (
                sa.trace.source_kind == "tabular" and phys_x_shifted
            ):
                continue

            # Guard 4: Exclude baseline-subtracted / linearly-tilted copies of the same spectrum!
            # Scale yb to match ya's noise amplitude; if (ya - scale*yb) is well-described by a
            # smooth degree-3 polynomial baseline, no peak was added/removed/edited.
            var_ub = float(np.var(ub))
            if var_ub > 1e-12:
                noise_scale = float(np.cov(ua, ub, ddof=0)[0, 1] / var_ub)
                diff_curve = ya_ov - noise_scale * yb_ov
                t_grid = np.linspace(-1.0, 1.0, ov_len)
                try:
                    poly_fit = np.polyval(np.polyfit(t_grid, diff_curve, 3), t_grid)
                    poly_resid_rmse = float(np.sqrt(np.mean((diff_curve - poly_fit) ** 2)))
                    ref_std = max(float(np.std(ya_ov)), float(np.std(yb_ov)), 1e-6)
                    poly_norm_rmse = poly_resid_rmse / ref_std
                except Exception:
                    poly_norm_rmse = 1.0
                if poly_norm_rmse < 0.08 and not (sa.trace.source_kind == "tabular" and phys_x_shifted):
                    continue
            else:
                poly_norm_rmse = 1.0

            # Two-regime precision threshold:
            # - Unshifted (same physical X / lag ~ 0): require near-exact point-to-point
            #   noise-floor cloning (NCC >= 0.99, Spearman >= 0.985, >= 150 non-flat points)
            #   to reject shared CCD fixed-pattern noise and averaged tissue Raman similarity.
            # - Physically shifted in X: NCC >= 0.90, Spearman >= 0.85 over >= 120 points.
            if not phys_x_shifted:
                if exact_r < 0.99 or sp_r < 0.985 or n_both < 150:
                    continue

            if abs(lag) >= 5 and na == nb:
                lag0_r = float(np.corrcoef(sa.y_norm, sb.y_norm)[0, 1]) if (np.std(sa.y_norm) > 1e-9 and np.std(sb.y_norm) > 1e-9) else 1.0
                if lag0_r >= 0.995:
                    continue

            pair_key = (sa.trace.location, sb.trace.location)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            hits.append(
                _make_hit(
                    "spec_noise_floor_clone",
                    sa.trace.file,
                    0.97 if exact_r >= 0.97 else 0.93,
                    {
                        "source_kind": sa.trace.source_kind,
                        "trace_a": {"file": sa.trace.file, "location": sa.trace.location, "label": sa.trace.label},
                        "trace_b": {"file": sb.trace.file, "location": sb.trace.location, "label": sb.trace.label},
                        "noise_pearson_ncc": _finite_round(exact_r, 5),
                        "noise_spearman_r": _finite_round(sp_r, 5),
                        "overlap_nonflat_points": int(n_both),
                        "lag_points": int(lag),
                        "phys_x_shifted": bool(phys_x_shifted),
                        "phys_x_shift": _finite_round(phys_x_shift_val, 4),
                        "raw_pearson_r_at_lag": _finite_round(raw_r, 5),
                        "raw_affine_rmse": _finite_round(affine_rmse, 5),
                        "poly3_diff_norm_rmse": _finite_round(poly_norm_rmse, 4),
                        "spectral_entropy": _finite_round(ov_ent, 4),
                        "max_psd_share": _finite_round(ov_max_psd, 4),
                    },
                )
            )
    return hits


# ---------------------------------------------------------------------------
# Rule 3: spec_xps_envelope_or_doublet_violation
# ---------------------------------------------------------------------------


def _expected_doublet_ratio(shell: str) -> tuple[str, str, float] | None:
    s = shell.lower()
    if s.endswith("p"):
        return "3/2", "1/2", 2.0
    if s.endswith("d"):
        return "5/2", "3/2", 1.5
    if s.endswith("f"):
        return "7/2", "5/2", 4.0 / 3.0
    return None


def _normalize_doublet_species(label: str) -> tuple[str, str, str] | None:
    """Parse an XPS component label into (species_key, shell, j_str) if it names a spin-orbit doublet."""
    m = _DOUBLET_RX.search(label)
    if not m:
        return None
    shell = m.group("shell").lower()
    j_str = re.sub(r"\s+", "", m.group("j"))
    # Strip the shell+j token to get the species/oxidation-state identifier
    species = (label[: m.start()] + " " + label[m.end() :]).lower()
    species = re.sub(r"[^a-z0-9+−-]+", " ", species).strip()
    species = species.replace("−", "-")
    return species, shell, j_str


def _net_peak_area(x: np.ndarray, y: np.ndarray, bg: np.ndarray | None) -> tuple[float, float, bool]:
    """Compute baseline-subtracted trapezoidal peak area, peak BE position, and whether well-contained."""
    if len(x) < 10:
        return 0.0, 0.0, False
    # Sort ascending in x for clean integration
    if x[-1] < x[0]:
        x = x[::-1]
        y = y[::-1]
        if bg is not None:
            bg = bg[::-1]

    y_net = y.copy()
    used_bg = False
    if bg is not None and len(bg) == len(y):
        # Check if component sits on top of background (endpoints track bg)
        peak_span = float(np.max(y) - np.min(y))
        if peak_span > 1e-12:
            edge_bg_diff = max(abs(float(y[0] - bg[0])), abs(float(y[-1] - bg[-1])))
            edge_zero_diff = max(abs(float(y[0])), abs(float(y[-1])))
            if edge_bg_diff < edge_zero_diff and edge_bg_diff < 0.15 * peak_span:
                y_net = y - bg
                used_bg = True

    if not used_bg:
        # Subtract linear baseline between endpoints (handles constant vertical shift or linear baseline)
        base = np.linspace(float(y_net[0]), float(y_net[-1]), len(y_net))
        y_net = y_net - base

    y_net = np.maximum(0.0, y_net)
    peak_max = float(np.max(y_net))
    if peak_max <= 1e-12:
        return 0.0, 0.0, False

    peak_idx = int(np.argmax(y_net))
    peak_be = float(x[peak_idx])
    # Well-contained check: peak not truncated at scan boundary
    dist_left = peak_be - float(x[0])
    dist_right = float(x[-1]) - peak_be
    tail_frac = max(float(y_net[0]), float(y_net[-1])) / peak_max
    well_contained = (dist_left >= 0.8 and dist_right >= 0.8 and tail_frac <= 0.20)

    area = float(abs(np.trapezoid(y_net, x)))
    return area, peak_be, well_contained


def _check_xps_block(cols: list[TabularColumn], sheet_name: str, file_name: str) -> list[dict]:
    hits: list[dict] = []
    block_text = " ".join([sheet_name] + [c.full_label for c in cols])
    if not _XPS_CONTEXT_RX.search(block_text):
        return hits

    # Partition block into sub-spectra whenever a new BE x-axis column appears
    subgroups: list[tuple[TabularColumn, list[TabularColumn]]] = []
    cur_x: TabularColumn | None = None
    cur_ys: list[TabularColumn] = []
    for col in cols:
        lbl = col.full_label
        mono, _ = _is_monotonic(col.values, min_frac=0.95)
        is_be_range = (
            len(col.values) >= 20
            and mono
            and -5.0 <= float(col.values.min()) <= 1500.0
            and 3.0 <= float(col.values.max() - col.values.min()) <= 1500.0
        )
        if (col.is_x or _XPS_BE_COL_RX.search(lbl)) and is_be_range:
            if cur_x is not None and cur_ys:
                subgroups.append((cur_x, cur_ys))
            cur_x = col
            cur_ys = []
        else:
            if cur_x is not None:
                cur_ys.append(col)
    if cur_x is not None and cur_ys:
        subgroups.append((cur_x, cur_ys))

    for x_col, y_cols in subgroups:
        if len(y_cols) < 2:
            continue

        # Classify columns within this single-X subgroup
        raw_cols: list[TabularColumn] = []
        bg_cols: list[TabularColumn] = []
        env_cols: list[TabularColumn] = []
        comp_cols: list[TabularColumn] = []

        for c in y_cols:
            lbl = c.full_label
            if _XPS_RESID_RX.search(lbl):
                continue
            if _XPS_BG_RX.search(lbl):
                bg_cols.append(c)
            elif _XPS_ENV_RX.search(lbl):
                env_cols.append(c)
            elif _XPS_RAW_RX.search(lbl):
                raw_cols.append(c)
            else:
                comp_cols.append(c)

        # Helper to align a column with x_col
        def align_with_x(c: TabularColumn) -> tuple[np.ndarray, np.ndarray] | None:
            if len(c.rows) == len(x_col.rows) and np.array_equal(c.rows, x_col.rows):
                return x_col.values, c.values
            common, ix, iy = np.intersect1d(x_col.rows, c.rows, return_indices=True)
            if len(common) < 20:
                return None
            return x_col.values[ix], c.values[iy]

        # ------------------------------------------------------------------
        # Sub-mode 3A: Fitted component sum + background vs fitted envelope
        # Only run when there is UNAMBIGUOUSLY one spectrum (1 envelope, <=1 bg,
        # <=1 raw, >=2 components) to avoid multi-sample-in-one-block FPs.
        # ------------------------------------------------------------------
        if len(env_cols) == 1 and len(bg_cols) <= 1 and len(raw_cols) <= 1 and len(comp_cols) >= 2:
            env_col = env_cols[0]
            bg_col = bg_cols[0] if bg_cols else None
            # Find common row indices across x, env, bg (if any), and all components
            common_rows = np.intersect1d(x_col.rows, env_col.rows)
            if bg_col is not None:
                common_rows = np.intersect1d(common_rows, bg_col.rows)
            for cc in comp_cols:
                common_rows = np.intersect1d(common_rows, cc.rows)

            if len(common_rows) >= 25:
                def slice_rows(c: TabularColumn) -> np.ndarray:
                    _, idx, _ = np.intersect1d(c.rows, common_rows, return_indices=True)
                    return c.values[idx]

                env_y_all = slice_rows(env_col)
                comp_ys_all = [slice_rows(cc) for cc in comp_cols]
                bg_y_all = slice_rows(bg_col) if bg_col is not None else None

                # Restrict strictly to the active fitting window (Thermo Avantage / CasaXPS
                # exports write 0.0 in Background & component columns outside the fit window
                # while keeping raw counts in Envelope).
                comp_abs_sum = np.sum([np.abs(cy) for cy in comp_ys_all], axis=0)
                active_mask = comp_abs_sum > 1e-9
                if bg_y_all is not None and np.any(np.abs(bg_y_all) > 1e-9):
                    active_mask &= np.abs(bg_y_all) > 1e-9

                if int(np.sum(active_mask)) >= 25:
                    env_y = env_y_all[active_mask]
                    comp_ys = [cy[active_mask] for cy in comp_ys_all]
                    bg_y = bg_y_all[active_mask] if bg_y_all is not None else None
                    env_range = float(env_y.max() - env_y.min())
                else:
                    env_range = 0.0

                if env_range > 1e-9:
                    sum_comps = np.sum(comp_ys, axis=0)
                    # Candidate reconstructions covering all CasaXPS / XPSPEAK / Origin / Avantage conventions:
                    preds: list[tuple[str, np.ndarray]] = [("sum_only", sum_comps)]
                    if bg_y is not None:
                        preds.append(("bg_plus_sum", bg_y + sum_comps))
                        preds.append(("bg_inclusive_sum", sum_comps - (len(comp_ys) - 1) * bg_y))
                    else:
                        # Inferred Shirley background when components sit on an unexported shared BG
                        bg_inf = np.minimum.reduce(comp_ys)
                        preds.append(("inferred_bg_inclusive_sum", sum_comps - (len(comp_ys) - 1) * bg_inf))
                    net_sum = np.sum(
                        [cy - np.linspace(float(cy[0]), float(cy[-1]), len(cy)) for cy in comp_ys],
                        axis=0,
                    )
                    if bg_y is not None:
                        preds.append(("bg_plus_net_sum", bg_y + net_sum))
                    preds.append(("net_sum_plus_env_base", net_sum + np.linspace(float(env_y[0]), float(env_y[-1]), len(env_y))))

                    best_rel_rmse = float("inf")
                    best_r2 = -1.0
                    best_name = ""
                    best_max_err = float("inf")
                    for pname, pvec in preds:
                        if float(np.std(pvec)) <= 1e-12:
                            continue
                        shift = float(np.median(env_y - pvec))
                        diff = env_y - (pvec + shift)
                        rel_rmse = float(np.sqrt(np.mean(diff * diff))) / env_range
                        max_err = float(np.max(np.abs(diff))) / env_range
                        r = float(np.corrcoef(env_y, pvec)[0, 1])
                        r2 = r * r if math.isfinite(r) else 0.0
                        if rel_rmse < best_rel_rmse:
                            best_rel_rmse = rel_rmse
                            best_max_err = max_err
                            best_name = pname
                        if r2 > best_r2:
                            best_r2 = r2

                    # Guard: Header-column permutation check (some Source Data exports misalign
                    # Excel column headers across [Peak Sum, Background, Peak 1..k], while the
                    # underlying fit is mathematically exact). If ANY column among {env, bg, comps}
                    # equals the Shirley-inclusive or zero-based sum of the rest to < 2% RMSE, skip!
                    is_permuted_valid = False
                    if best_rel_rmse > 0.08:
                        pool = [env_y] + ([bg_y] if bg_y is not None else []) + comp_ys
                        if 3 <= len(pool) <= 10:
                            for ei in range(len(pool)):
                                cand_env = pool[ei]
                                cr = float(cand_env.max() - cand_env.min())
                                if cr <= 1e-9:
                                    continue
                                others = [pool[k] for k in range(len(pool)) if k != ei]
                                s_oth = np.sum(others, axis=0)
                                # Zero-based sum
                                if float(np.sqrt(np.mean((cand_env - s_oth) ** 2))) / cr < 0.02:
                                    is_permuted_valid = True
                                    break
                                # Shirley-inclusive with one of `others` acting as BG
                                for bi in range(len(others)):
                                    b_cand = others[bi]
                                    p_cand = [others[k] for k in range(len(others)) if k != bi]
                                    if not p_cand:
                                        continue
                                    rec1 = np.sum(p_cand, axis=0) - (len(p_cand) - 1) * b_cand
                                    rec2 = np.sum(p_cand, axis=0) + b_cand
                                    if (
                                        float(np.sqrt(np.mean((cand_env - rec1) ** 2))) / cr < 0.02
                                        or float(np.sqrt(np.mean((cand_env - rec2) ** 2))) / cr < 0.02
                                    ):
                                        is_permuted_valid = True
                                        break
                                if is_permuted_valid:
                                    break

                    comp_roughness = []
                    for cy in comp_ys:
                        cr = float(cy.max() - cy.min())
                        if cr > 1e-12:
                            comp_roughness.append(_mad(np.diff(cy, n=2)) / cr)
                    all_smooth = bool(comp_roughness) and max(comp_roughness) < 0.015

                    if (
                        not is_permuted_valid
                        and all_smooth
                        and best_rel_rmse > 0.08
                        and best_r2 < 0.94
                        and best_max_err > 0.20
                    ):
                        hits.append(
                            _make_hit(
                                "spec_xps_envelope_or_doublet_violation",
                                file_name,
                                0.94,
                                {
                                    "subtype": "xps_envelope_sum_contradiction",
                                    "sheet": sheet_name,
                                    "x_col": x_col.col_letter,
                                    "envelope_col": f"{env_col.col_letter} ({env_col.full_label})",
                                    "background_col": f"{bg_col.col_letter} ({bg_col.full_label})" if bg_col else None,
                                    "component_cols": [f"{cc.col_letter} ({cc.full_label})" for cc in comp_cols],
                                    "n_points": int(np.sum(active_mask)),
                                    "best_convention": best_name,
                                    "best_rel_rmse": _finite_round(best_rel_rmse, 4),
                                    "best_max_rel_error": _finite_round(best_max_err, 4),
                                    "best_affine_r2": _finite_round(best_r2, 4),
                                },
                            )
                        )

        # ------------------------------------------------------------------
        # Sub-mode 3B: Spin-orbit doublet area ratio violation
        # ------------------------------------------------------------------
        if _XPS_OVERLAP_ELEMENTS_RX.search(block_text):
            continue

        bg_aligned = align_with_x(bg_cols[0]) if len(bg_cols) == 1 else None
        # Group explicitly labeled doublet components by (species_key, shell)
        doublet_groups: dict[tuple[str, str], dict[str, TabularColumn]] = defaultdict(dict)
        for cc in comp_cols:
            parsed = _normalize_doublet_species(cc.full_label)
            if parsed is None:
                continue
            species, shell, j_str = parsed
            # Skip satellite / shake-up / plasmon peaks (not primary spin-orbit doublets)
            if re.search(r"\b(?:sat|satellite|shake|plasmon|loss|auger)\b", cc.full_label, re.IGNORECASE):
                continue
            # Skip overlapping elements (Ru 3d, Sb 3d)
            if _XPS_OVERLAP_ELEMENTS_RX.search(cc.full_label):
                continue
            doublet_groups[(species, shell)][j_str] = cc

        for (species, shell), j_map in doublet_groups.items():
            exp = _expected_doublet_ratio(shell)
            if exp is None:
                continue
            j_hi, j_lo, exp_ratio = exp
            if j_hi not in j_map or j_lo not in j_map:
                continue
            col_hi, col_lo = j_map[j_hi], j_map[j_lo]
            al_hi = align_with_x(col_hi)
            al_lo = align_with_x(col_lo)
            if al_hi is None or al_lo is None:
                continue

            x_hi, y_hi = al_hi
            x_lo, y_lo = al_lo
            bg_hi = bg_aligned[1] if (bg_aligned is not None and len(bg_aligned[1]) == len(y_hi)) else None
            bg_lo = bg_aligned[1] if (bg_aligned is not None and len(bg_aligned[1]) == len(y_lo)) else None

            area_hi, be_hi, ok_hi = _net_peak_area(x_hi, y_hi, bg_hi)
            area_lo, be_lo, ok_lo = _net_peak_area(x_lo, y_lo, bg_lo)
            if not (ok_hi and ok_lo) or area_hi <= 1e-9 or area_lo <= 1e-9:
                continue

            # Physical binding-energy check: higher j (e.g., 2p3/2) has LOWER binding energy than 2p1/2
            delta_be = be_lo - be_hi
            if not (0.35 <= delta_be <= 30.0):
                continue

            obs_ratio = area_hi / area_lo
            rel_dev = abs(obs_ratio - exp_ratio) / exp_ratio

            # Stricter threshold (0.45) for 3d transition-metal 2p (multiplet/Coster-Kronig effects)
            is_3d_tm = bool(
                shell == "2p"
                and (_XPS_3D_TM_2P_RX.search(col_hi.full_label) or _XPS_3D_TM_2P_RX.search(block_text))
            )
            thresh = 0.45 if is_3d_tm else 0.35
            if rel_dev > thresh:
                hits.append(
                    _make_hit(
                        "spec_xps_envelope_or_doublet_violation",
                        file_name,
                        0.95 if rel_dev > 0.50 else 0.91,
                        {
                            "subtype": "xps_spin_orbit_doublet_ratio_violation",
                            "sheet": sheet_name,
                            "shell": shell,
                            "species": species or sheet_name,
                            "col_high_j": f"{col_hi.col_letter} ({col_hi.full_label})",
                            "col_low_j": f"{col_lo.col_letter} ({col_lo.full_label})",
                            "be_high_j_ev": _finite_round(be_hi, 2),
                            "be_low_j_ev": _finite_round(be_lo, 2),
                            "spin_orbit_splitting_ev": _finite_round(delta_be, 2),
                            "area_high_j": _finite_round(area_hi, 4),
                            "area_low_j": _finite_round(area_lo, 4),
                            "observed_ratio": _finite_round(obs_ratio, 4),
                            "expected_qm_ratio": _finite_round(exp_ratio, 4),
                            "relative_deviation": _finite_round(rel_dev, 4),
                            "is_3d_transition_metal_2p": is_3d_tm,
                        },
                    )
                )

    return hits


# ---------------------------------------------------------------------------
# Rule 4: spec_electrochem_faraday_or_ce_violation
# ---------------------------------------------------------------------------


def _normalize_sample_prefix(label: str) -> str:
    """Strip charge/discharge/CE/capacity/unit tokens to match columns belonging to the same cell."""
    s = label.lower()
    s = re.sub(
        r"(?:coulombic\s*eff(?:iciency)?|coulomb\s*eff(?:iciency)?|"
        r"(?:specific|areal|gravimetric|volumetric)?\s*(?:dis)?charg(?:e|ing)\s*(?:specific\s*)?cap(?:acity)?|"
        r"\bq[_\s-]*(?:dis)?ch(?:g|arge)?\b|\bce\b|mah\s*[/·]?\s*g[-−^1]*|mah\s*cm[-−^2]*|mah|%|"
        r"\bcycle(?:s|\s*number|\s*no\.?)?\b|\bcap(?:acity)?\b)",
        " ",
        s,
    )
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _check_electrochem_block(
    cols: list[TabularColumn], sheet_name: str, file_name: str, paper_disclosed_ce: bool
) -> list[dict]:
    hits: list[dict] = []
    block_text = " ".join([sheet_name] + [c.full_label for c in cols])
    if not _BATTERY_CONTEXT_RX.search(block_text):
        return hits

    local_disclosed = paper_disclosed_ce or bool(_CE_DISCLOSURE_RX.search(block_text))

    cycle_cols: list[TabularColumn] = []
    ce_cols: list[TabularColumn] = []
    chg_cols: list[TabularColumn] = []
    dis_cols: list[TabularColumn] = []

    for c in cols:
        lbl = c.full_label
        if _CYCLE_COL_RX.search(lbl):
            cycle_cols.append(c)
            continue
        if _CE_COL_RX.search(lbl) and not _CE_EXCLUDE_RX.search(lbl):
            ce_cols.append(c)
            continue
        if _DIS_CAP_RX.search(lbl) and not re.search(r"retention|efficiency|voltage|potential|energy", lbl, re.IGNORECASE):
            dis_cols.append(c)
            continue
        if _CHG_CAP_RX.search(lbl) and not re.search(r"retention|efficiency|voltage|potential|energy", lbl, re.IGNORECASE):
            chg_cols.append(c)
            continue

    if not ce_cols:
        return hits

    # Helper to find cycle numbers aligned with a column
    def get_cycle_numbers(col: TabularColumn) -> np.ndarray | None:
        if not cycle_cols:
            return None
        # Pick nearest preceding cycle column in the block
        best_cyc = None
        for cc in cycle_cols:
            if cc.col_idx < col.col_idx:
                best_cyc = cc
        if best_cyc is None:
            best_cyc = cycle_cols[0]
        if len(best_cyc.rows) == len(col.rows) and np.array_equal(best_cyc.rows, col.rows):
            return best_cyc.values
        common, ic, iy = np.intersect1d(best_cyc.rows, col.rows, return_indices=True)
        if len(common) >= 8:
            # Map back to col.rows positions
            out = np.full(len(col.rows), np.nan, dtype=np.float64)
            out[iy] = best_cyc.values[ic]
            return out
        return None

    # ------------------------------------------------------------------
    # Sub-mode 4A: Arithmetic closure contradiction (CE vs Q_dis / Q_chg)
    # Match each CE column to Q_chg and Q_dis belonging to the SAME cell.
    # ------------------------------------------------------------------
    matched_ce_ids: set[int] = set()
    for ce_col in ce_cols:
        ce_vals = ce_col.values
        if len(ce_vals) < 10:
            continue
        # Validate CE scale: either percent (~[10, 160]) or fractional (~[0.1, 1.6])
        med_ce = float(np.median(ce_vals))
        if 10.0 <= med_ce <= 160.0 and float(np.percentile(ce_vals, 95)) <= 200.0:
            ce_scale = 100.0
        elif 0.10 <= med_ce <= 1.60 and float(np.percentile(ce_vals, 95)) <= 2.0:
            ce_scale = 1.0
        else:
            continue

        ce_pref = _normalize_sample_prefix(ce_col.full_label)

        def find_matching(cands: list[TabularColumn]) -> TabularColumn | None:
            if not cands:
                return None
            # Prefer exact normalized sample prefix match; if only 1 candidate in block and
            # CE prefix is empty or shared, match within distance <= 4 columns
            exact = [c for c in cands if _normalize_sample_prefix(c.full_label) == ce_pref and ce_pref]
            if len(exact) == 1:
                return exact[0]
            if len(exact) > 1:
                return min(exact, key=lambda c: abs(c.col_idx - ce_col.col_idx))
            # If only one CE, one charge, one discharge in block, match unambiguously
            if len(ce_cols) == 1 and len(cands) == 1:
                return cands[0]
            # Otherwise require close proximity (within 3 columns) and empty prefix on one side
            near = [c for c in cands if abs(c.col_idx - ce_col.col_idx) <= 3]
            if len(near) == 1:
                return near[0]
            return None

        q_chg = find_matching(chg_cols)
        q_dis = find_matching(dis_cols)

        if q_chg is not None and q_dis is not None:
            common = np.intersect1d(np.intersect1d(ce_col.rows, q_chg.rows), q_dis.rows)
            if len(common) >= 10:
                _, i_ce, _ = np.intersect1d(ce_col.rows, common, return_indices=True)
                _, i_c, _ = np.intersect1d(q_chg.rows, common, return_indices=True)
                _, i_d, _ = np.intersect1d(q_dis.rows, common, return_indices=True)
                ce_a = ce_col.values[i_ce] * (100.0 / ce_scale)  # normalize to %
                qc_a = q_chg.values[i_c]
                qd_a = q_dis.values[i_d]
                valid = (qc_a > 1e-6) & (qd_a > 1e-6) & (ce_a > 0.0) & (ce_a <= 200.0)
                if int(np.sum(valid)) >= 10:
                    ce_v = ce_a[valid]
                    qc_v = qc_a[valid]
                    qd_v = qd_a[valid]
                    # Skip first 2 formation cycles when testing closure
                    if len(ce_v) >= 12:
                        ce_v, qc_v, qd_v = ce_v[2:], qc_v[2:], qd_v[2:]

                    # Test all 6 legitimate conventions:
                    # dis/chg (lag 0, -1, +1) and chg/dis (lag 0, -1, +1)
                    candidates_err = []
                    formulas = [
                        ("dis/chg", 100.0 * qd_v / qc_v, ce_v),
                        ("chg/dis", 100.0 * qc_v / qd_v, ce_v),
                        ("dis[i]/chg[i-1]", 100.0 * qd_v[1:] / qc_v[:-1], ce_v[1:]),
                        ("dis[i]/chg[i+1]", 100.0 * qd_v[:-1] / qc_v[1:], ce_v[:-1]),
                        ("chg[i]/dis[i-1]", 100.0 * qc_v[1:] / qd_v[:-1], ce_v[1:]),
                        ("chg[i]/dis[i+1]", 100.0 * qc_v[:-1] / qd_v[1:], ce_v[:-1]),
                    ]
                    best_f = None
                    for fname, pred, obs in formulas:
                        errs = np.abs(obs - pred)
                        med_err = float(np.median(errs))
                        n_gt3 = int(np.sum(errs > 3.0))
                        n_gt2 = int(np.sum(errs > 2.0))
                        cand = (med_err, n_gt3, n_gt2, fname, float(np.mean(obs)), float(np.mean(pred)), float(np.max(errs)), len(obs))
                        candidates_err.append(cand)
                        if best_f is None or cand[0] < best_f[0]:
                            best_f = cand

                    if best_f is not None:
                        med_err, n_gt3, n_gt2, fname, mean_obs, mean_pred, max_err, n_cyc = best_f
                        # Flag strong closure contradiction across >= 5 cycles (>3 pp) with median error > 2 pp
                        if (n_gt3 >= 5 and med_err > 2.0) or (n_gt2 >= 10 and med_err > 2.0):
                            matched_ce_ids.add(ce_col.col_idx)
                            hits.append(
                                _make_hit(
                                    "spec_electrochem_faraday_or_ce_violation",
                                    file_name,
                                    0.96 if med_err >= 5.0 else 0.92,
                                    {
                                        "subtype": "ce_arithmetic_closure_contradiction",
                                        "sheet": sheet_name,
                                        "ce_col": f"{ce_col.col_letter} ({ce_col.full_label})",
                                        "charge_col": f"{q_chg.col_letter} ({q_chg.full_label})",
                                        "discharge_col": f"{q_dis.col_letter} ({q_dis.full_label})",
                                        "n_cycles_checked": int(n_cyc),
                                        "best_formula_tested": fname,
                                        "median_abs_error_pp": _finite_round(med_err, 3),
                                        "max_abs_error_pp": _finite_round(max_err, 3),
                                        "cycles_error_gt_3pp": int(n_gt3),
                                        "mean_reported_ce_pct": _finite_round(mean_obs, 3),
                                        "mean_computed_ce_pct": _finite_round(mean_pred, 3),
                                    },
                                )
                            )

        # ------------------------------------------------------------------
        # Sub-mode 4B: Sustained physically impossible CE (> 101.5%)
        # ------------------------------------------------------------------
        if ce_col.col_idx in matched_ce_ids or local_disclosed:
            continue
        ce_pct = ce_vals * (100.0 / ce_scale)
        # Strict range sanity check: must look like CE (%) rather than capacity or retention
        if not (70.0 <= float(np.median(ce_pct)) <= 135.0 and float(np.max(ce_pct)) <= 160.0):
            continue

        # Exclude initial formation cycles (cycles <= 5, or first 5 rows if no cycle column)
        cyc = get_cycle_numbers(ce_col)
        if cyc is not None and np.any(np.isfinite(cyc)):
            post_mask = np.isfinite(cyc) & (cyc > 5.0)
            post_ce = ce_pct[post_mask]
            post_cyc = cyc[post_mask]
        else:
            if len(ce_pct) <= 10:
                continue
            post_ce = ce_pct[5:]
            post_cyc = np.arange(6, len(ce_pct) + 1, dtype=np.float64)

        if len(post_ce) < 8:
            continue

        # Longest consecutive run of CE > 101.5%
        gt = post_ce > 101.5
        max_run = 0
        cur_run = 0
        run_end_idx = 0
        for idx_r, flag in enumerate(gt):
            if flag:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
                    run_end_idx = idx_r
            else:
                cur_run = 0

        post_mean = float(np.mean(post_ce))
        post_med = float(np.median(post_ce))

        if max_run >= 5 or (len(post_ce) >= 10 and post_mean > 102.0 and post_med > 101.5):
            # Guard: if Q_chg & Q_dis exist and are consistent with 100*Q_chg/Q_dis < 100%
            # (meaning the author accidentally tabulated the INVERSE ratio 100/CE on a 95% cell!),
            # note that explicitly — that's still a real CE reporting error!
            run_start_idx = max(0, run_end_idx - max_run + 1)
            hits.append(
                _make_hit(
                    "spec_electrochem_faraday_or_ce_violation",
                    file_name,
                    0.94 if (max_run >= 10 or post_mean > 103.0) else 0.90,
                    {
                        "subtype": "sustained_impossible_ce_gt_101_5",
                        "sheet": sheet_name,
                        "ce_col": f"{ce_col.col_letter} ({ce_col.full_label})",
                        "n_post_formation_cycles": int(len(post_ce)),
                        "max_consecutive_gt_101_5": int(max_run),
                        "run_cycle_range": [
                            _finite_round(float(post_cyc[run_start_idx]), 1),
                            _finite_round(float(post_cyc[run_end_idx]), 1),
                        ]
                        if max_run > 0
                        else None,
                        "post_formation_mean_ce_pct": _finite_round(post_mean, 3),
                        "post_formation_median_ce_pct": _finite_round(post_med, 3),
                        "post_formation_max_ce_pct": _finite_round(float(np.max(post_ce)), 3),
                    },
                )
            )

    return hits


# ---------------------------------------------------------------------------
# JATS XML table checks (Electrochem CE + XPS doublet area tables)
# ---------------------------------------------------------------------------


def _xml_text(elem) -> str:
    return _clean_text("".join(elem.itertext()))


def _scan_jats_xml(path: Path) -> tuple[list[dict], bool]:
    """Scan JATS XML for battery CE / XPS doublet table violations and disclosure flags."""
    hits: list[dict] = []
    disclosed_ce = False
    try:
        raw = path.read_bytes()
        text_all = raw.decode("utf-8", errors="ignore")
        disclosed_ce = bool(_CE_DISCLOSURE_RX.search(text_all))
        root = ET.fromstring(raw)
    except Exception:
        return hits, disclosed_ce

    for tw in root.iter():
        if not (tw.tag == "table-wrap" or tw.tag.endswith("}table-wrap")):
            continue
        cap = ""
        for ch in tw:
            if ch.tag == "caption" or ch.tag.endswith("}caption") or ch.tag == "label" or ch.tag.endswith("}label"):
                cap += " " + _xml_text(ch)
        cap = _clean_text(cap)
        table_el = None
        for ch in tw.iter():
            if ch.tag == "table" or ch.tag.endswith("}table"):
                table_el = ch
                break
        if table_el is None:
            continue

        # Parse table headers and body rows
        headers: list[str] = []
        body_rows: list[list[str]] = []
        for tr in table_el.iter():
            if not (tr.tag == "tr" or tr.tag.endswith("}tr")):
                continue
            cells = [_xml_text(td) for td in tr if td.tag.endswith(("th", "td"))]
            if not cells:
                continue
            is_hdr = any(td.tag.endswith("th") for td in tr)
            if is_hdr and not body_rows:
                if not headers:
                    headers = cells
                else:
                    headers = [f"{a} {b}".strip() for a, b in zip(headers, cells)] + cells[len(headers) :]
            else:
                body_rows.append(cells)

        if not headers or len(body_rows) < 2:
            continue
        table_ctx = cap + " " + " ".join(headers)

        # 1) Check JATS battery table for CE arithmetic closure contradiction
        if _BATTERY_CONTEXT_RX.search(table_ctx):
            ce_i = chg_i = dis_i = None
            for idx, h in enumerate(headers):
                if ce_i is None and _CE_COL_RX.search(h) and not _CE_EXCLUDE_RX.search(h):
                    ce_i = idx
                elif dis_i is None and _DIS_CAP_RX.search(h):
                    dis_i = idx
                elif chg_i is None and _CHG_CAP_RX.search(h):
                    chg_i = idx
            if ce_i is not None and chg_i is not None and dis_i is not None:
                mismatches = []
                for r in body_rows:
                    if max(ce_i, chg_i, dis_i) >= len(r):
                        continue
                    ce_v = _safe_float(r[ce_i])
                    qc_v = _safe_float(r[chg_i])
                    qd_v = _safe_float(r[dis_i])
                    if ce_v is None or qc_v is None or qd_v is None or qc_v <= 0 or qd_v <= 0:
                        continue
                    if not (10.0 <= ce_v <= 150.0):
                        continue
                    e1 = abs(ce_v - 100.0 * qd_v / qc_v)
                    e2 = abs(ce_v - 100.0 * qc_v / qd_v)
                    best_e = min(e1, e2)
                    if best_e > 3.0:
                        mismatches.append((r[0][:40], ce_v, qc_v, qd_v, best_e))
                if len(mismatches) >= 3:
                    hits.append(
                        _make_hit(
                            "spec_electrochem_faraday_or_ce_violation",
                            path.name,
                            0.93,
                            {
                                "subtype": "jats_table_ce_closure_contradiction",
                                "table_caption": cap[:180],
                                "n_mismatched_rows": len(mismatches),
                                "examples": [
                                    {
                                        "row": m[0],
                                        "reported_ce_pct": _finite_round(m[1], 2),
                                        "q_chg": _finite_round(m[2], 2),
                                        "q_dis": _finite_round(m[3], 2),
                                        "min_error_pp": _finite_round(m[4], 2),
                                    }
                                    for m in mismatches[:5]
                                ],
                            },
                        )
                    )

        # 2) Check JATS XPS summary table for explicit spin-orbit doublet area ratio violation
        if _XPS_CONTEXT_RX.search(table_ctx) and not _XPS_OVERLAP_ELEMENTS_RX.search(table_ctx):
            area_i = None
            for idx, h in enumerate(headers):
                if re.search(r"\b(?:area|integrated\s*area|peak\s*area|at\.?\s*%|atomic\s*%|rel\.?\s*area|percentage)\b", h, re.IGNORECASE):
                    area_i = idx
                    break
            if area_i is not None and area_i > 0:
                groups: dict[tuple[str, str], dict[str, tuple[str, float]]] = defaultdict(dict)
                for r in body_rows:
                    if area_i >= len(r):
                        continue
                    lbl = " ".join(r[:area_i])
                    if re.search(r"\b(?:sat|satellite|shake|plasmon)\b", lbl, re.IGNORECASE):
                        continue
                    if _XPS_OVERLAP_ELEMENTS_RX.search(lbl):
                        continue
                    parsed = _normalize_doublet_species(lbl)
                    val = _safe_float(r[area_i])
                    if parsed is None or val is None or val <= 0:
                        continue
                    species, shell, j_str = parsed
                    groups[(species, shell)][j_str] = (lbl, val)
                for (species, shell), j_map in groups.items():
                    exp = _expected_doublet_ratio(shell)
                    if exp is None:
                        continue
                    j_hi, j_lo, exp_ratio = exp
                    if j_hi in j_map and j_lo in j_map:
                        lbl_hi, v_hi = j_map[j_hi]
                        lbl_lo, v_lo = j_map[j_lo]
                        obs_ratio = v_hi / v_lo
                        rel_dev = abs(obs_ratio - exp_ratio) / exp_ratio
                        is_3d_tm = bool(shell == "2p" and _XPS_3D_TM_2P_RX.search(lbl_hi + " " + table_ctx))
                        thresh = 0.45 if is_3d_tm else 0.35
                        if rel_dev > thresh:
                            hits.append(
                                _make_hit(
                                    "spec_xps_envelope_or_doublet_violation",
                                    path.name,
                                    0.92,
                                    {
                                        "subtype": "jats_table_xps_doublet_ratio_violation",
                                        "table_caption": cap[:180],
                                        "shell": shell,
                                        "label_high_j": lbl_hi[:80],
                                        "label_low_j": lbl_lo[:80],
                                        "value_high_j": _finite_round(v_hi, 4),
                                        "value_low_j": _finite_round(v_lo, 4),
                                        "observed_ratio": _finite_round(obs_ratio, 4),
                                        "expected_qm_ratio": _finite_round(exp_ratio, 4),
                                        "relative_deviation": _finite_round(rel_dev, 4),
                                    },
                                )
                            )

    return hits, disclosed_ce


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def scan_paper(files: Iterable[Path | str], *, xml: Iterable[Path | str] | Path | str | None = None) -> list[dict]:
    """Scan all tabular Source Data, PDF, and JATS XML files for one paper."""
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
    paper_disclosed_ce = False

    # 1) JATS XML scan (gives disclosure context for battery CE + XML table checks)
    for xp in xml_paths:
        if xp.is_file():
            xhits, disc = _scan_jats_xml(xp)
            paper_disclosed_ce = paper_disclosed_ce or disc
            hits.extend(xhits)

    # 2) Tabular Source Data (.xlsx, .csv, .tsv)
    all_traces: list[SpectralTrace] = []
    for p in file_paths:
        ext = p.suffix.lower()
        if ext not in TABULAR_EXTS or not p.is_file():
            continue
        sheets = _load_sheet_grid_xlsx(p) if ext == ".xlsx" else _load_sheet_grid_csv(p)
        for sheet_name, grid in sheets:
            cols = _extract_columns_from_grid(p.name, sheet_name, grid)
            if not cols:
                continue
            # Group by block for XPS & Electrochem checks
            by_block: dict[int, list[TabularColumn]] = defaultdict(list)
            for c in cols:
                by_block[c.block_idx].append(c)
            for bcols in by_block.values():
                hits.extend(_check_xps_block(bcols, sheet_name, p.name))
                hits.extend(_check_electrochem_block(bcols, sheet_name, p.name, paper_disclosed_ce))
            # Collect traces for peak excision & noise-floor cloning
            all_traces.extend(_pair_tabular_traces(cols, sheet_name))

    # 3) PDF vector spectra
    for p in file_paths:
        if p.suffix.lower() in PDF_EXTS and p.is_file():
            all_traces.extend(_extract_pdf_vector_traces(p))

    # 4) Run peak excision across all tabular + PDF vector traces
    if all_traces:
        shared_gaps = _find_shared_gap_intervals(all_traces)
        for t in all_traces:
            if len(hits) >= MAX_HITS_PER_PAPER:
                break
            hits.extend(_detect_peak_excision_in_trace(t, shared_gaps.get(t.block_id, [])))

        # 5) Run noise-floor clone across all traces in the paper
        if len(hits) < MAX_HITS_PER_PAPER:
            hits.extend(_detect_noise_floor_clones(all_traces))

    return hits[:MAX_HITS_PER_PAPER]
