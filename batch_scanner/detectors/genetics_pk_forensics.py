"""High-precision Genetics HWE & Pharmacokinetics NCA Table Closure Forensics.

Rule: ``genetics_hwe_and_pk_nca_table_closure``

Runs on JATS XML tables (``.xml`` / ``.nxml``) and Source Data spreadsheets
(``.xlsx`` / ``.csv`` / ``.tsv``).

Part A — Hardy-Weinberg Equilibrium (HWE) & Genotype-to-Allele Conservation:
  - Detects biallelic diploid SNP genotype rows (horizontal OR vertical block
    layouts) with integer counts ``(n_AA, n_Aa, n_aa)``, ``N = n_AA + n_Aa + n_aa``
    (strictly excluding X-linked / Y-linked / ``chrX`` / mitochondrial SNPs).
  - Allele-count & allele-frequency closure: checks ``N_A = 2*n_AA + n_Aa``,
    ``N_a = 2*n_aa + n_Aa``, ``p_A = N_A / (2*N)`` beyond ``+/- 0.5 ULP``.
  - Exact Haldane two-sided HWE p-value closure: computes exact Haldane
    two-sided ``p_HWE`` AND Pearson ``chi2_1`` p-values (with and without
    Yates continuity correction); flags when printed ``p_HWE`` contradicts
    ALL THREE by ``> 2`` orders of magnitude AND crosses ``0.05``.

Part B — Pharmacokinetics (PK) Non-Compartmental Analysis (NCA) Conservation:
  - Parses PK units dimensionally (time ``h``/``min``/``d``/``s``, concentration
    ``ng/mL``/``ug/L``/``nM``/etc., AUC ``ng*h/mL``/``ng*min/mL``/etc.,
    dose ``mg``/``mg/kg``, clearance ``L/h``/``mL/min/kg``, volume ``L``/``L/kg``,
    rate constant ``1/h``/``1/min``) and ONLY checks when dimensions cleanly match.
  - Model-free integral bounds (hold unconditionally even for arithmetic means):
      * ``AUC_{0-inf} < AUC_{0-t} - ULP``
      * ``AUC_{0-t} > 1.05 * C_max * t_last``
  - Elimination & clearance closure:
      * ``k_e = ln(2) / t_{1/2}``
      * ``CL/F = Dose / AUC_{0-inf}`` (skipping steady-state ``AUC_tau`` unless
        ``tau`` is explicit)
      * ``V_z/F = CL / k_e`` (excluding ``V_ss`` / central ``V_c``)
      Flags ``> 15%`` discrepancy on individual/geometric-mean rows, or
      ``> 2.5x`` discrepancy on arithmetic-mean rows (respecting Jensen's
      inequality ``E[1/X] > 1/E[X]``).
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as ET
from openpyxl import load_workbook
from scipy import stats as scipy_stats

from .cross_modal_closure import _fingerprint, _norm_text

MODULE = "genetics_pk_forensics"
RULE = "genetics_hwe_and_pk_nca_table_closure"
RULES = {RULE}

XML_EXTS = {".xml", ".nxml"}
TABULAR_EXTS = {".xlsx", ".csv", ".tsv"}

MAX_FILE_BYTES = 25 << 20
MAX_SHEET_ROWS = 5_000
MAX_SHEET_COLS = 60

_DASH_TRANS = str.maketrans(
    {
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u00b7": "*",
        "\u22c5": "*",
        "\u2022": "*",
        "\u00d7": "x",
        "\u00b5": "u",
        "\u03bc": "u",
        "\u221e": "inf",
        "\u03c4": "tau",
        "\u03bb": "lambda",
        "\u03b2": "beta",
        "\u03b1": "alpha",
        "\u00bd": "1/2",
        "\u00b2": "2",
        "\u207b": "-",
        "\u00b9": "1",
    }
)


def _clean(val: Any) -> str:
    if val is None or isinstance(val, (bool, datetime.datetime, datetime.date)):
        return ""
    s = str(val).replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    s = re.sub(r"(?<=\d)\u00b7(?=\d)", ".", s)
    return " ".join(s.split()).strip()


def _norm_sci(text: str) -> str:
    """Normalize unicode dashes, micro, infinity, superscripts for parsing."""
    s = _clean(text)
    s = re.sub(r"(?<=\d)\u00b7(?=\d)", ".", s)
    s = s.translate(_DASH_TRANS)
    return " ".join(s.split()).strip()


# =============================================================================
# SHARED NUMERIC & TABLE EXTRACTION
# =============================================================================


@dataclass
class ParsedTable:
    file_name: str
    table_name: str
    caption: str
    footnotes: str
    headers: list[str]
    rows: list[list[str]]
    is_xml: bool = False


def _parse_float_ulp_from_str(raw: str) -> tuple[float | None, float]:
    """Parse a scalar decimal/scientific number string into ``(value, half_ulp)``."""
    s = _norm_sci(raw).strip()
    if not s:
        return None, 0.0
    # Strip thousands commas like 12,345.67
    s_nocomma = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Scientific notation: 1.23 x 10^-4 or 1.23e-4
    sci_m = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:[xX]\s*10\s*\^?\s*([+-]?\d+)|[eE]([+-]?\d+))",
        s_nocomma,
    )
    if sci_m:
        mant = sci_m.group(1)
        exp = int(sci_m.group(2) if sci_m.group(2) is not None else sci_m.group(3))
        try:
            val = float(mant) * (10.0**exp)
        except (ValueError, OverflowError):
            return None, 0.0
        if not math.isfinite(val):
            return None, 0.0
        dec_part = mant.partition(".")[2]
        ulp = 0.500001 * (10.0 ** (-len(dec_part) + exp))
        return val, ulp

    plain_m = re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s_nocomma)
    if plain_m:
        try:
            val = float(s_nocomma)
        except ValueError:
            return None, 0.0
        if not math.isfinite(val):
            return None, 0.0
        dec_part = s_nocomma.partition(".")[2]
        ulp = 0.500001 * (10.0 ** (-len(dec_part)))
        return val, ulp

    return None, 0.0


def _parse_cell_number(
    cell: str,
) -> tuple[float | None, float, dict[str, Any]]:
    """Parse a table cell into ``(value, half_ulp, meta)``.

    Handles:
    - ``250 ± 40``, ``250 +/- 40`` (sets ``has_pm=True``)
    - ``250 (40)``, ``250 (18.5%)``, ``45 (30.0%)`` (records ``paren_val``, ``paren_pct``)
    - ``250 [180-340]``, ``2.0 (1.0-4.0)`` (records ``range_hi``)
    - Bare scalars ``250.5``, ``1.23e-4``
    Rejects bare ranges like ``120-240`` with no leading point estimate.
    """
    meta: dict[str, Any] = {
        "has_pm": False,
        "has_pct": False,
        "paren_num": None,
        "paren_ulp": 0.0,
        "paren_is_pct": False,
        "range_hi": None,
        "unit_suffix": "",
    }
    raw = _clean(cell)
    if not raw or raw.lower() in {"na", "n/a", "nd", "nr", "nc", "-", "--", "—", "none", "."}:
        return None, 0.0, meta

    s = _norm_sci(raw)
    # Reject bare interval/range like "10-20" or "1.0 - 4.0" (no point estimate)
    if re.fullmatch(r"\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?", s):
        return None, 0.0, meta

    # Handle "val ± sd" or "val +/- sd"
    pm_m = re.match(
        r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+|\s*[xX]\s*10\^?[+-]?\d+)?)\s*(?:\u00b1|\+/-)\s*(.+)$",
        s,
    )
    if pm_m:
        meta["has_pm"] = True
        val, ulp = _parse_float_ulp_from_str(pm_m.group(1))
        return val, ulp, meta

    # Handle "val (paren)" or "val [bracket]"
    par_m = re.match(
        r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+|\s*[xX]\s*10\^?[+-]?\d+)?)\s*(%?)\s*[\(\[]([^\)\]]+)[\)\]]\s*(.*)$",
        s,
    )
    if par_m:
        val, ulp = _parse_float_ulp_from_str(par_m.group(1))
        if par_m.group(2) == "%":
            meta["has_pct"] = True
        inside = par_m.group(3).strip()
        rng_m = re.fullmatch(
            r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:-|to|,)\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*%?",
            inside,
            re.IGNORECASE,
        )
        if rng_m:
            hi, _ = _parse_float_ulp_from_str(rng_m.group(2))
            meta["range_hi"] = hi
        else:
            p_is_pct = "%" in inside
            p_clean = inside.rstrip("% ").strip()
            pv, pulp = _parse_float_ulp_from_str(p_clean)
            if pv is not None:
                meta["paren_num"] = pv
                meta["paren_ulp"] = pulp
                meta["paren_is_pct"] = p_is_pct
        meta["unit_suffix"] = par_m.group(4).strip()
        return val, ulp, meta

    # Handle "val%"
    if s.endswith("%"):
        meta["has_pct"] = True
        val, ulp = _parse_float_ulp_from_str(s[:-1].strip())
        return val, ulp, meta

    # Handle "val unit_suffix" (e.g. "100 mg", "12.5 h")
    unit_m = re.match(
        r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+|\s*[xX]\s*10\^?[+-]?\d+)?)\s+([A-Za-z][A-Za-z0-9*/^.-]{0,18})$",
        s,
    )
    if unit_m:
        val, ulp = _parse_float_ulp_from_str(unit_m.group(1))
        meta["unit_suffix"] = unit_m.group(2).strip()
        return val, ulp, meta

    val, ulp = _parse_float_ulp_from_str(s)
    return val, ulp, meta


def _parse_pvalue_cell(cell: str) -> tuple[str, float, float] | None:
    """Parse a p-value cell into ``(op, value, half_ulp)`` where op in {'=','<','>'}."""
    raw = _norm_sci(cell).strip(" *†‡§")
    if not raw:
        return None
    # Strip optional leading "p =" or "P ="
    raw = re.sub(r"^[pP]\s*(?:[-_]?hwe)?\s*", "", raw).strip()
    op = "="
    if raw.startswith(("<=", "≤")):
        op = "<"
        raw = raw[2:].strip() if raw.startswith("<=") else raw[1:].strip()
    elif raw.startswith((">=", "≥")):
        op = ">"
        raw = raw[2:].strip() if raw.startswith(">=") else raw[1:].strip()
    elif raw.startswith("<"):
        op = "<"
        raw = raw[1:].strip()
    elif raw.startswith(">"):
        op = ">"
        raw = raw[1:].strip()
    elif raw.startswith("="):
        op = "="
        raw = raw[1:].strip()

    # Remove trailing footnote markers like "0.42a" or "0.42*"
    raw = re.sub(r"[\*†‡§#]+$", "", raw).strip()
    val, ulp = _parse_float_ulp_from_str(raw)
    if val is None or not (0.0 <= val <= 1.0):
        return None
    return op, val, ulp


def _expand_jats_table_grid(table_el: Any) -> tuple[list[list[str]], int]:
    """Expand a JATS ``<table>`` with ``rowspan``/``colspan`` into a rectangular grid.

    Returns ``(grid, n_header_rows)``.
    """
    thead_trs: list[Any] = []
    body_trs: list[Any] = []
    for child in table_el:
        tag = child.tag.split("}")[-1]
        if tag == "thead":
            thead_trs.extend(child.findall(".//{*}tr"))
        elif tag in ("tbody", "tfoot"):
            body_trs.extend(child.findall(".//{*}tr"))
        elif tag == "tr":
            body_trs.append(child)

    all_trs = thead_trs + body_trs
    if not all_trs:
        return [], 0

    grid: list[list[str]] = []
    occupied: dict[tuple[int, int], str] = {}

    for r_idx, tr in enumerate(all_trs):
        row_cells: list[str] = []
        c_idx = 0
        cells = [c for c in tr if c.tag.split("}")[-1] in ("td", "th")]
        for cell in cells:
            while (r_idx, c_idx) in occupied:
                row_cells.append(occupied[(r_idx, c_idx)])
                c_idx += 1
            txt = _clean("".join(cell.itertext()))
            try:
                colspan = max(1, min(30, int(cell.attrib.get("colspan", "1"))))
            except ValueError:
                colspan = 1
            try:
                rowspan = max(1, min(30, int(cell.attrib.get("rowspan", "1"))))
            except ValueError:
                rowspan = 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr == 0:
                        row_cells.append(txt)
                    else:
                        occupied[(r_idx + dr, c_idx + dc)] = txt
            c_idx += colspan
        while (r_idx, c_idx) in occupied:
            row_cells.append(occupied[(r_idx, c_idx)])
            c_idx += 1
        grid.append(row_cells)

    max_cols = max((len(r) for r in grid), default=0)
    for r in grid:
        if len(r) < max_cols:
            r.extend([""] * (max_cols - len(r)))

    n_head = len(thead_trs) if thead_trs else 1
    return grid, n_head


def _collapse_multi_headers(header_rows: list[list[str]]) -> list[str]:
    """Collapse 1+ header rows into hierarchical ``Super | Sub`` column headers."""
    if not header_rows:
        return []
    n_cols = max(len(r) for r in header_rows)
    out: list[str] = []
    for c in range(n_cols):
        parts: list[str] = []
        for r in header_rows:
            val = _clean(r[c]) if c < len(r) else ""
            if val and (not parts or parts[-1].lower() != val.lower()):
                parts.append(val)
        out.append(" | ".join(parts))
    return out


def extract_jats_tables(xml_path: Path) -> tuple[list[ParsedTable], str]:
    """Extract all tables and document title/abstract context from a JATS XML file."""
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return [], ""

    ctx_parts: list[str] = []
    for tag in ("article-title", "abstract"):
        for el in root.findall(f".//{{*}}{tag}"):
            t = _clean("".join(el.itertext()))
            if t:
                ctx_parts.append(t)
    doc_ctx = " ".join(ctx_parts)

    tables: list[ParsedTable] = []
    seen_tables: set[int] = set()

    for idx, wrap in enumerate(root.findall(".//{*}table-wrap"), start=1):
        label_el = wrap.find("{*}label")
        label = _clean("".join(label_el.itertext())) if label_el is not None else f"Table {idx}"
        cap_parts = [
            _clean("".join(c.itertext()))
            for c in wrap
            if c.tag.split("}")[-1] == "caption"
        ]
        foot_parts = [
            _clean("".join(c.itertext()))
            for c in wrap
            if c.tag.split("}")[-1] == "table-wrap-foot"
        ]
        caption = " ".join(p for p in cap_parts if p)
        footnotes = " ".join(p for p in foot_parts if p)

        for tbl in wrap.findall(".//{*}table"):
            seen_tables.add(id(tbl))
            grid, n_head = _expand_jats_table_grid(tbl)
            if len(grid) < 2:
                continue
            headers = _collapse_multi_headers(grid[:n_head])
            body = grid[n_head:]
            tables.append(
                ParsedTable(
                    file_name=xml_path.name,
                    table_name=label,
                    caption=caption,
                    footnotes=footnotes,
                    headers=headers,
                    rows=body,
                    is_xml=True,
                )
            )

    for idx, tbl in enumerate(root.findall(".//{*}table"), start=1):
        if id(tbl) in seen_tables:
            continue
        grid, n_head = _expand_jats_table_grid(tbl)
        if len(grid) < 2:
            continue
        headers = _collapse_multi_headers(grid[:n_head])
        tables.append(
            ParsedTable(
                file_name=xml_path.name,
                table_name=f"Table {idx}",
                caption="",
                footnotes="",
                headers=headers,
                rows=grid[n_head:],
                is_xml=True,
            )
        )

    return tables, doc_ctx


def _detect_header_row_idx(raw_rows: list[list[str]]) -> int:
    """Choose the first informative header row in a spreadsheet/CSV."""
    limit = min(len(raw_rows), 15)
    for i in range(limit):
        non_empty = [c for c in raw_rows[i] if c]
        if len(non_empty) >= 3:
            # Prefer a row with mostly non-numeric header labels
            non_num = sum(1 for c in non_empty if _parse_float_ulp_from_str(c)[0] is None)
            if non_num >= max(2, int(0.6 * len(non_empty))):
                return i
    return 0


def extract_tabular_tables(path: Path) -> list[ParsedTable]:
    """Extract tables from ``.xlsx``, ``.csv``, or ``.tsv`` Source Data files."""
    if not path.is_file():
        return []
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return []
    except OSError:
        return []

    ext = path.suffix.lower()
    tables: list[ParsedTable] = []

    if ext == ".xlsx":
        try:
            wb = load_workbook(path, read_only=True, data_only=True)
        except Exception:
            return []
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                raw_rows: list[list[str]] = []
                for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if r_idx >= MAX_SHEET_ROWS:
                        break
                    cells = [_clean(v) for v in row[:MAX_SHEET_COLS]]
                    if any(cells):
                        raw_rows.append(cells)
                if len(raw_rows) < 2:
                    continue
                h_idx = _detect_header_row_idx(raw_rows)
                pre_title = " ".join(c for r in raw_rows[:h_idx] for c in r if c)
                max_c = max(len(r) for r in raw_rows[h_idx:])
                padded = [r + [""] * (max_c - len(r)) for r in raw_rows[h_idx:]]
                tables.append(
                    ParsedTable(
                        file_name=path.name,
                        table_name=sheet_name,
                        caption=pre_title,
                        footnotes="",
                        headers=padded[0],
                        rows=padded[1:],
                        is_xml=False,
                    )
                )
        finally:
            wb.close()
    elif ext in (".csv", ".tsv"):
        try:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return []
        delim = "\t" if ext == ".tsv" else ","
        if ext == ".csv" and "\t" in raw_text[:2000] and raw_text[:2000].count("\t") > raw_text[:2000].count(","):
            delim = "\t"
        reader = csv.reader(io.StringIO(raw_text), delimiter=delim)
        raw_rows = []
        for r_idx, row in enumerate(reader):
            if r_idx >= MAX_SHEET_ROWS:
                break
            cells = [_clean(v) for v in row[:MAX_SHEET_COLS]]
            if any(cells):
                raw_rows.append(cells)
        if len(raw_rows) >= 2:
            h_idx = _detect_header_row_idx(raw_rows)
            pre_title = " ".join(c for r in raw_rows[:h_idx] for c in r if c)
            max_c = max(len(r) for r in raw_rows[h_idx:])
            padded = [r + [""] * (max_c - len(r)) for r in raw_rows[h_idx:]]
            tables.append(
                ParsedTable(
                    file_name=path.name,
                    table_name=path.stem,
                    caption=pre_title,
                    footnotes="",
                    headers=padded[0],
                    rows=padded[1:],
                    is_xml=False,
                )
            )
    return tables


# =============================================================================
# PART A: HARDY-WEINBERG EQUILIBRIUM (HWE) & ALLELE-COUNT CONSERVATION
# =============================================================================

X_LINKED_RX = re.compile(
    r"(?:"
    r"\bchr\s*[xy]\b|\bchromosome\s*[xy]\b|\bx[- ]?linked\b|\by[- ]?linked\b|"
    r"\bsex[- ]?linked\b|\bhemizyg\w*\b|\bx[- ]?chromosom\w*\b|"
    r"\b(?:xq|xp|yq|yp)\d+(?:\.\d+)?\b|\bmtDNA\b|\bmitochondri\w*\b|"
    r"\bchrM\b|\bchrMT\b"
    r")",
    re.IGNORECASE,
)

HWE_COL_RX = re.compile(
    r"(?:^|[\s|/(_-])(?:p[\s._-]*hwe|hwe[\s._-]*p(?:[\s._-]*val(?:ue)?)?|phwe|"
    r"p\s*\(\s*hwe\s*\)|hwe(?:\s+test)?(?:\s+p(?:[\s._-]*val(?:ue)?)?)?|"
    r"hardy[- ]?weinberg(?:\s+equilibrium)?(?:\s+p(?:[\s._-]*val(?:ue)?)?)?)(?:$|[\s|/)\-_])",
    re.IGNORECASE,
)

NON_HWE_P_RX = re.compile(
    r"\b(?:chi2|chisq|x2|stat|statistic|f[\s_-]*is|fis|inbreed|log10|z[- ]?score|deviat)\b",
    re.IGNORECASE,
)

REF_MAF_EXCLUDE_RX = re.compile(
    r"\b(?:1000g|1kg|gnomad|exac|dbsnp|hapmap|esp|topmed|global|ref(?:erence)?|"
    r"pop(?:ulation)?|eur|eas|afr|amr|sas|carrier|dominant|recessive)\b",
    re.IGNORECASE,
)

GENETICS_CONTEXT_RX = re.compile(
    r"\b(?:snp|snps|rs\d{3,}|genotype|genotypes|allele|alleles|hwe|"
    r"hardy[- ]?weinberg|polymorphism|variant|locus|loci|maf|homozyg|heterozyg)\b",
    re.IGNORECASE,
)

RSID_RX = re.compile(r"\brs\d{3,}\b", re.IGNORECASE)


def exact_hwe_pvalue(n_hom1: int, n_het: int, n_hom2: int) -> float:
    """Exact two-sided Haldane (1954) / Wigginton et al. (2005) HWE p-value.

    Computed in log-space via ``math.lgamma`` for full numerical stability at
    any sample size without overflow/underflow.
    """
    if n_hom1 < 0 or n_het < 0 or n_hom2 < 0:
        raise ValueError("Genotype counts must be non-negative integers")
    n = n_hom1 + n_het + n_hom2
    if n == 0:
        return 1.0

    n_a1 = 2 * n_hom1 + n_het
    n_a2 = 2 * n_hom2 + n_het
    n_rare = min(n_a1, n_a2)
    n_common = max(n_a1, n_a2)
    if n_rare <= 1:
        return 1.0

    # Constant log factor: lgamma(N+1) + lgamma(n_rare+1) + lgamma(n_common+1) - lgamma(2N+1)
    log_const = (
        math.lgamma(n + 1)
        + math.lgamma(n_rare + 1)
        + math.lgamma(n_common + 1)
        - math.lgamma(2 * n + 1)
    )
    ln2 = math.log(2.0)

    def _log_prob(k_het: int) -> float:
        aa_rare = (n_rare - k_het) // 2
        aa_common = (n_common - k_het) // 2
        return (
            log_const
            + k_het * ln2
            - math.lgamma(aa_rare + 1)
            - math.lgamma(k_het + 1)
            - math.lgamma(aa_common + 1)
        )

    log_obs = _log_prob(n_het)
    start_k = n_rare % 2

    # For huge N (n_rare > 40_000), only iterate within support where exp(log_p) contributes
    log_probs: list[float] = []
    max_lp = -math.inf
    for k in range(start_k, n_rare + 1, 2):
        lp = _log_prob(k)
        log_probs.append(lp)
        if lp > max_lp:
            max_lp = lp

    # Log-sum-exp normalization
    sum_all = sum(math.exp(lp - max_lp) for lp in log_probs)
    log_total = max_lp + math.log(sum_all)

    tail_lps = [lp for lp in log_probs if lp <= log_obs + 1e-12]
    if not tail_lps:
        return 0.0
    max_tail = max(tail_lps)
    sum_tail = sum(math.exp(lp - max_tail) for lp in tail_lps)
    log_tail = max_tail + math.log(sum_tail)

    p_val = math.exp(log_tail - log_total)
    return min(1.0, max(0.0, float(p_val)))


def chi2_hwe_pvalues(n_hom1: int, n_het: int, n_hom2: int) -> tuple[float, float]:
    """Return ``(p_pearson_chi2, p_yates_chi2)`` with df=1."""
    n = n_hom1 + n_het + n_hom2
    if n == 0:
        return 1.0, 1.0
    p = (2 * n_hom1 + n_het) / (2.0 * n)
    q = 1.0 - p
    if p <= 0.0 or q <= 0.0:
        return 1.0, 1.0

    obs = (float(n_hom1), float(n_het), float(n_hom2))
    exp = (n * p * p, 2.0 * n * p * q, n * q * q)

    chi2_raw = sum(((o - e) ** 2) / e for o, e in zip(obs, exp) if e > 0.0)
    chi2_yates = sum(
        (max(0.0, abs(o - e) - 0.5) ** 2) / e for o, e in zip(obs, exp) if e > 0.0
    )
    p_raw = float(scipy_stats.chi2.sf(chi2_raw, df=1))
    p_yates = float(scipy_stats.chi2.sf(chi2_yates, df=1))
    return min(1.0, max(0.0, p_raw)), min(1.0, max(0.0, p_yates))


def _check_hwe_pvalue_contradiction(
    n_hom1: int,
    n_het: int,
    n_hom2: int,
    printed_op: str,
    printed_p: float,
    printed_ulp: float,
) -> dict[str, Any] | None:
    """Flag when printed ``p_HWE`` contradicts exact, Pearson chi2, AND Yates chi2
    by > 2 orders of magnitude AND crosses 0.05."""
    p_exact = exact_hwe_pvalue(n_hom1, n_het, n_hom2)
    p_chi2, p_yates = chi2_hwe_pvalues(n_hom1, n_het, n_hom2)
    trues = [p_exact, p_chi2, p_yates]

    floor = 1e-300
    lo_rep = max(0.0, printed_p - printed_ulp)
    hi_rep = min(1.0, printed_p + printed_ulp)

    contradicted = False
    direction = ""
    min_fold_ratio = 0.0

    if printed_op in ("=", ">"):
        # Printed says HWE holds (e.g. > 0.05), true says HWE strongly violated (< 0.05)
        rep_bound = printed_p if printed_op == ">" else lo_rep
        if rep_bound >= 0.05 and all(pt < 0.05 for pt in trues):
            ratios = [rep_bound / max(pt, floor) for pt in trues]
            if min(ratios) > 100.0:
                contradicted = True
                direction = "printed_nonsignificant_vs_true_significant"
                min_fold_ratio = min(ratios)

    if not contradicted and printed_op in ("=", "<"):
        # Printed says HWE strongly violated (< 0.05), true says HWE holds (> 0.05)
        rep_bound = printed_p if printed_op == "<" else hi_rep
        if rep_bound < 0.05 and all(pt > 0.05 for pt in trues):
            ratios = [pt / max(rep_bound, floor) for pt in trues]
            if min(ratios) > 100.0:
                contradicted = True
                direction = "printed_significant_vs_true_nonsignificant"
                min_fold_ratio = min(ratios)

    if not contradicted:
        return None

    return {
        "subrule": "hwe_pvalue_contradiction",
        "direction": direction,
        "genotypes": [n_hom1, n_het, n_hom2],
        "n_total": n_hom1 + n_het + n_hom2,
        "printed_op": printed_op,
        "printed_p_hwe": printed_p,
        "exact_haldane_p": p_exact,
        "pearson_chi2_p": p_chi2,
        "yates_chi2_p": p_yates,
        "min_order_of_magnitude_gap": round(math.log10(max(min_fold_ratio, 1.0)), 2),
    }


def _parse_int_count_and_pct(cell: str) -> tuple[int | None, float | None, float]:
    """Parse a genotype or allele count cell like ``'45'`` or ``'45 (30.0%)'``.

    Returns ``(int_count, pct_or_none, pct_ulp)``. Rejects pure decimals/percentages.
    """
    raw = _clean(cell)
    if not raw:
        return None, None, 0.0
    val, ulp, meta = _parse_cell_number(raw)
    if val is None:
        return None, None, 0.0
    if meta["has_pct"] or meta["has_pm"] or meta["range_hi"] is not None:
        return None, None, 0.0
    # Must be an exact non-negative integer (no decimal point in leading token)
    lead_tok = re.split(r"[\s(\[]", _norm_sci(raw), maxsplit=1)[0]
    lead_tok = re.sub(r"(?<=\d),(?=\d{3}\b)", "", lead_tok)
    if not re.fullmatch(r"\d+", lead_tok):
        return None, None, 0.0
    cnt = int(lead_tok)
    pct_val = None
    pct_ulp = 0.0
    if meta["paren_num"] is not None:
        pv = meta["paren_num"]
        if 0.0 <= pv <= 100.0:
            pct_val = pv
            pct_ulp = meta["paren_ulp"]
    return cnt, pct_val, pct_ulp


def _canonical_genotype_token(label: str) -> tuple[str, str, str] | None:
    """Classify a column/row label as a biallelic genotype: ``(kind, a1, a2)``.

    ``kind`` is ``'hom'`` or ``'het'``; ``a1, a2`` are canonical allele tokens.
    """
    s = _clean(label)
    if not s:
        return None
    # Strip trailing qualifiers like "(n)", "n (%)", "(%)", "genotype", "count"
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\b(?:genotypes?|counts?|cases?|controls?|n|%)\b", "", s, flags=re.IGNORECASE)
    s = s.strip(" :,-_[]")
    if not s:
        return None

    # Symbolic homozygous/heterozygous labels
    low = s.lower()
    if low in ("wt", "wild-type", "wildtype", "wild type", "hom major", "major homozygote", "homozygous major", "ref", "hom ref", "0/0", "11", "+/+"):
        return ("hom", "MAJOR", "MAJOR")
    if low in ("het", "heterozygote", "heterozygous", "0/1", "1/0", "12", "21", "+/-", "-/+"):
        return ("het", "MAJOR", "MINOR")
    if low in ("hom", "hom minor", "minor homozygote", "homozygous minor", "mut", "mutant", "variant", "alt", "hom alt", "1/1", "22", "-/-"):
        return ("hom", "MINOR", "MINOR")

    # 2-letter / slash-separated allele pairs: CC, CT, TT, AA, Aa, aa, C/C, C/T, T/T, I/I, I/D, D/D
    m = re.fullmatch(r"([ACGTIDMNWacgtidmnw])[/|]?([ACGTIDMNWacgtidmnw])", s)
    if m:
        x, y = m.group(1), m.group(2)
        if x == y:
            return ("hom", x, y)
        return ("het", x, y)
    # Standard generic AA / Aa / aa
    if s == "AA":
        return ("hom", "A", "A")
    if s in ("Aa", "aA"):
        return ("het", "A", "a")
    if s == "aa":
        return ("hom", "a", "a")
    return None


def _is_valid_genotype_triplet(
    g0: tuple[str, str, str],
    g1: tuple[str, str, str],
    g2: tuple[str, str, str],
) -> tuple[str, str] | None:
    """Verify ``(g0, g1, g2)`` is ``(hom(A,A), het(A,a), hom(a,a))`` and return ``(A, a)``."""
    if g0[0] != "hom" or g1[0] != "het" or g2[0] != "hom":
        return None
    a_maj = g0[1]
    a_min = g2[1]
    if a_maj == a_min:
        return None
    if {g1[1], g1[2]} != {a_maj, a_min}:
        return None
    return a_maj, a_min


def _parse_packed_triplet(cell: str) -> tuple[int, int, int] | None:
    """Parse packed genotype count cell like ``'45/30/25'`` or ``'45, 30, 25'``."""
    s = _clean(cell)
    m = re.fullmatch(r"(\d+)\s*[/,:;]\s*(\d+)\s*[/,:;]\s*(\d+)", s)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _check_allele_closure(
    n_hom1: int,
    n_het: int,
    n_hom2: int,
    allele_a_label: str,
    allele_b_label: str,
    printed_counts: dict[str, int],
    printed_freqs: list[tuple[str, float, float, bool]],
) -> list[dict[str, Any]]:
    """Check printed allele counts and frequencies against ``(n_hom1, n_het, n_hom2)``."""
    n = n_hom1 + n_het + n_hom2
    if n < 10:
        return []
    exp_a = 2 * n_hom1 + n_het
    exp_b = 2 * n_hom2 + n_het
    p_a = exp_a / (2.0 * n)
    p_b = exp_b / (2.0 * n)
    maf = min(p_a, p_b)

    issues: list[dict[str, Any]] = []

    # 1. Printed integer allele counts
    if printed_counts:
        for lbl, obs_c in printed_counts.items():
            if lbl == allele_a_label:
                if abs(obs_c - exp_a) > 0.5:
                    issues.append(
                        {
                            "kind": "allele_count_mismatch",
                            "allele": lbl,
                            "printed_count": obs_c,
                            "expected_count": exp_a,
                            "expected_other_count": exp_b,
                            "genotypes": [n_hom1, n_het, n_hom2],
                            "n_total": n,
                        }
                    )
            elif lbl == allele_b_label:
                if abs(obs_c - exp_b) > 0.5:
                    issues.append(
                        {
                            "kind": "allele_count_mismatch",
                            "allele": lbl,
                            "printed_count": obs_c,
                            "expected_count": exp_b,
                            "expected_other_count": exp_a,
                            "genotypes": [n_hom1, n_het, n_hom2],
                            "n_total": n,
                        }
                    )
            else:
                if min(abs(obs_c - exp_a), abs(obs_c - exp_b)) > 0.5:
                    issues.append(
                        {
                            "kind": "allele_count_mismatch",
                            "allele": lbl,
                            "printed_count": obs_c,
                            "expected_counts": [exp_a, exp_b],
                            "genotypes": [n_hom1, n_het, n_hom2],
                            "n_total": n,
                        }
                    )

    # 2. Printed allele frequencies / MAF
    for lbl, f_val, f_ulp, is_pct in printed_freqs:
        scale = 100.0 if is_pct else 1.0
        obs_p = f_val / scale
        tol = (f_ulp / scale) + 1e-9
        if not (0.0 <= obs_p <= 1.0 + 1e-6):
            continue
        if lbl == allele_a_label:
            exp_p = p_a
            err = abs(obs_p - exp_p)
        elif lbl == allele_b_label:
            exp_p = p_b
            err = abs(obs_p - exp_p)
        elif lbl == "MAF":
            exp_p = maf
            err = abs(obs_p - exp_p)
        else:
            exp_p = p_a if abs(obs_p - p_a) <= abs(obs_p - p_b) else p_b
            err = abs(obs_p - exp_p)
        if err > tol:
            issues.append(
                {
                    "kind": "allele_frequency_mismatch",
                    "allele": lbl,
                    "printed_freq": round(obs_p, 6),
                    "expected_freq": round(exp_p, 6),
                    "half_ulp": round(tol, 6),
                    "discrepancy": round(err, 6),
                    "genotypes": [n_hom1, n_het, n_hom2],
                    "n_total": n,
                }
            )

    return issues


def _row_is_x_linked(row_cells: list[str], chr_cols: list[int], row_label: str) -> bool:
    for ci in chr_cols:
        if ci < len(row_cells):
            cv = _clean(row_cells[ci]).upper().replace("CHR", "").strip()
            if cv in ("X", "Y", "XY", "MT", "M", "23", "24"):
                return True
    if X_LINKED_RX.search(row_label):
        return True
    for c in row_cells[:3]:
        if X_LINKED_RX.search(c):
            return True
    return False


def _audit_horizontal_hwe_table(
    table: ParsedTable,
    doc_ctx: str,
) -> list[dict[str, Any]]:
    """Detect horizontal SNP tables (1 row per SNP or SNP×Group)."""
    table_ctx = f"{table.table_name} {table.caption} {table.footnotes}"
    if X_LINKED_RX.search(table_ctx):
        return []

    headers = table.headers
    if len(headers) < 3:
        return []

    # Identify chromosome column(s) and SNP/label column
    chr_cols = [
        i
        for i, h in enumerate(headers)
        if re.search(r"(?:^|[\s|/])chr(?:om(?:osome)?)?(?:$|[\s|/])", h, re.IGNORECASE)
    ]

    # Split headers into (group_prefix, leaf_header)
    parsed_hdrs: list[tuple[str, str]] = []
    for h in headers:
        if " | " in h:
            grp, leaf = h.rsplit(" | ", 1)
            parsed_hdrs.append((grp.strip(), leaf.strip()))
        else:
            parsed_hdrs.append(("", h.strip()))

    # Group columns by group_prefix
    groups: dict[str, list[int]] = {}
    for idx, (grp, _) in enumerate(parsed_hdrs):
        groups.setdefault(grp, []).append(idx)

    # Also detect ungrouped adjacent genotype triplets (e.g. Cases AA, Aa, aa | Controls AA, Aa, aa)
    group_specs: list[dict[str, Any]] = []

    for grp, col_indices in groups.items():
        # Find genotype triplet columns (consecutive or within group)
        geno_tagged: list[tuple[int, tuple[str, str, str]]] = []
        for ci in col_indices:
            gt = _canonical_genotype_token(parsed_hdrs[ci][1])
            if gt is not None:
                geno_tagged.append((ci, gt))

        # Match contiguous triples of (hom1, het, hom2)
        used_cols: set[int] = set()
        for pos in range(len(geno_tagged) - 2):
            c0, g0 = geno_tagged[pos]
            c1, g1 = geno_tagged[pos + 1]
            c2, g2 = geno_tagged[pos + 2]
            if c0 in used_cols or c1 in used_cols or c2 in used_cols:
                continue
            pair = _is_valid_genotype_triplet(g0, g1, g2)
            if pair is not None:
                used_cols.update((c0, c1, c2))
                group_specs.append(
                    {
                        "group": grp or f"cols_{c0}_{c2}",
                        "mode": "split",
                        "geno_cols": (c0, c1, c2),
                        "alleles": pair,
                        "all_cols": col_indices,
                    }
                )

        # Also check packed genotype triplet columns (e.g. "Genotypes (AA/Aa/aa)")
        for ci in col_indices:
            if ci in used_cols:
                continue
            leaf = parsed_hdrs[ci][1]
            if re.search(
                r"\b(?:genotypes?|aa\s*/\s*aa\s*/\s*aa|hom\s*/\s*het\s*/\s*hom|11\s*/\s*12\s*/\s*22)\b",
                leaf,
                re.IGNORECASE,
            ):
                # Check if >= 1 row actually has a packed a/b/c integer triplet
                if any(_parse_packed_triplet(r[ci]) is not None for r in table.rows[:20] if ci < len(r)):
                    group_specs.append(
                        {
                            "group": grp or leaf,
                            "mode": "packed",
                            "packed_col": ci,
                            "alleles": ("MAJOR", "MINOR"),
                            "all_cols": col_indices,
                        }
                    )

    if not group_specs:
        return []

    # Require genetics context (either header/caption/rows mention SNP/rsID/genotype/HWE/allele)
    sample_text = f"{table_ctx} {' '.join(headers)} {' '.join(r[0] for r in table.rows[:20] if r)}"
    if not GENETICS_CONTEXT_RX.search(sample_text):
        return []

    # Associate allele count/freq and HWE p-value columns with each group_spec
    for spec in group_specs:
        a_maj, a_min = spec["alleles"]
        search_cols = spec["all_cols"]
        # If there is only 1 group_spec across the whole table, also allow columns from "" group
        if len(group_specs) == 1:
            search_cols = list(range(len(headers)))

        hwe_cols: list[int] = []
        allele_cols: list[tuple[int, str, str]] = []  # (col_idx, allele_label, kind: count|freq|auto)
        geno_set = set(spec["geno_cols"]) if spec["mode"] == "split" else {spec["packed_col"]}

        for ci in search_cols:
            if ci in geno_set:
                continue
            leaf = parsed_hdrs[ci][1]
            low = leaf.lower()
            if HWE_COL_RX.search(leaf) and not NON_HWE_P_RX.search(leaf):
                hwe_cols.append(ci)
                continue
            if REF_MAF_EXCLUDE_RX.search(leaf):
                continue

            # Check MAF / minor allele frequency
            if re.search(r"\b(?:maf|minor\s+allele\s+freq\w*|allele\s+freq\w*)\b", low):
                lbl = "MAF" if "maf" in low or "minor" in low else "ALLELE"
                allele_cols.append((ci, lbl, "freq"))
                continue

            # Check explicit single-allele columns matching a_maj or a_min
            clean_leaf = re.sub(r"\([^)]*\)", "", leaf)
            clean_leaf = re.sub(r"\b(?:allele|count|counts|freq|frequency|n|%)\b", "", clean_leaf, flags=re.IGNORECASE).strip(" :,-_[]")
            is_freq_hdr = bool(re.search(r"\b(?:freq|frequency|rate|prop)\b|%", low))
            is_cnt_hdr = bool(re.search(r"\b(?:count|counts|n)\b", low)) and not is_freq_hdr

            if a_maj not in ("MAJOR", "MINOR") and clean_leaf == a_maj:
                allele_cols.append((ci, a_maj, "freq" if is_freq_hdr else ("count" if is_cnt_hdr else "auto")))
            elif a_min not in ("MAJOR", "MINOR") and clean_leaf == a_min:
                allele_cols.append((ci, a_min, "freq" if is_freq_hdr else ("count" if is_cnt_hdr else "auto")))
            elif re.search(r"\bmajor\s+allele\b", low):
                allele_cols.append((ci, a_maj, "freq" if is_freq_hdr else ("count" if is_cnt_hdr else "auto")))
            elif re.search(r"\bminor\s+allele\b", low):
                allele_cols.append((ci, a_min, "freq" if is_freq_hdr else ("count" if is_cnt_hdr else "auto")))

        spec["hwe_cols"] = hwe_cols
        spec["allele_cols"] = allele_cols

    hits: list[dict[str, Any]] = []
    for r_idx, row in enumerate(table.rows):
        row_label = row[0] if row else f"row_{r_idx + 1}"
        if _row_is_x_linked(row, chr_cols, row_label):
            continue

        for spec in group_specs:
            if spec["mode"] == "split":
                c0, c1, c2 = spec["geno_cols"]
                if max(c0, c1, c2) >= len(row):
                    continue
                n0, _, _ = _parse_int_count_and_pct(row[c0])
                n1, _, _ = _parse_int_count_and_pct(row[c1])
                n2, _, _ = _parse_int_count_and_pct(row[c2])
                if n0 is None or n1 is None or n2 is None:
                    continue
            else:
                pc = spec["packed_col"]
                if pc >= len(row):
                    continue
                trip = _parse_packed_triplet(row[pc])
                if trip is None:
                    continue
                n0, n1, n2 = trip

            n_tot = n0 + n1 + n2
            if n_tot < 10:
                continue

            a_maj, a_min = spec["alleles"]

            # 1. Allele-count / frequency closure
            printed_counts: dict[str, int] = {}
            printed_freqs: list[tuple[str, float, float, bool]] = []
            for ci, albl, akind in spec["allele_cols"]:
                if ci >= len(row) or not row[ci]:
                    continue
                cell = row[ci]
                if akind == "freq":
                    val, ulp, meta = _parse_cell_number(cell)
                    if val is not None and not meta["has_pm"] and meta["range_hi"] is None:
                        is_pct = meta["has_pct"] or ("%" in headers[ci]) or (val > 1.0 + 1e-6)
                        printed_freqs.append((albl, val, ulp, is_pct))
                else:
                    cnt, pct_val, pct_ulp = _parse_int_count_and_pct(cell)
                    if cnt is not None:
                        printed_counts[albl] = cnt
                        if pct_val is not None:
                            printed_freqs.append((albl, pct_val, pct_ulp, True))
                    elif akind == "auto":
                        val, ulp, meta = _parse_cell_number(cell)
                        if val is not None and not meta["has_pm"] and meta["range_hi"] is None:
                            is_pct = meta["has_pct"] or ("%" in headers[ci]) or (val > 1.0 + 1e-6)
                            printed_freqs.append((albl, val, ulp, is_pct))

            allele_issues = _check_allele_closure(
                n0, n1, n2, a_maj, a_min, printed_counts, printed_freqs
            )
            if allele_issues:
                ev = {
                    "check": "hwe_allele_count_closure",
                    "table": table.table_name,
                    "group": spec["group"],
                    "row_index": r_idx + 1,
                    "row_label": row_label,
                    "issues": allele_issues,
                }
                i0 = allele_issues[0]
                if i0["kind"] == "allele_count_mismatch":
                    summary = (
                        f"Genotype-to-allele count mismatch in {table.table_name} "
                        f"({row_label}, {spec['group']}): genotypes {n0}/{n1}/{n2} imply "
                        f"allele count {i0.get('expected_count', i0.get('expected_counts'))}, "
                        f"printed {i0['printed_count']}"
                    )
                else:
                    summary = (
                        f"Genotype-to-allele frequency mismatch in {table.table_name} "
                        f"({row_label}, {spec['group']}): genotypes {n0}/{n1}/{n2} imply "
                        f"p={i0['expected_freq']:.4f}, printed {i0['printed_freq']:.4f}"
                    )
                hits.append(_make_hit(table.file_name, "hwe_allele_count_closure", 0.96, summary, ev))

            # 2. Exact Haldane HWE p-value closure
            for hci in spec["hwe_cols"]:
                if hci >= len(row) or not row[hci]:
                    continue
                parsed_p = _parse_pvalue_cell(row[hci])
                if parsed_p is None:
                    continue
                op, pval, pulp = parsed_p
                hwe_viol = _check_hwe_pvalue_contradiction(n0, n1, n2, op, pval, pulp)
                if hwe_viol is not None:
                    ev = {
                        "check": "hwe_pvalue_contradiction",
                        "table": table.table_name,
                        "group": spec["group"],
                        "row_index": r_idx + 1,
                        "row_label": row_label,
                        "raw_hwe_cell": row[hci],
                        **{k: v for k, v in hwe_viol.items() if k != "subrule"},
                    }
                    summary = (
                        f"HWE p-value contradiction in {table.table_name} ({row_label}, {spec['group']}): "
                        f"genotypes {n0}/{n1}/{n2} give exact Haldane p={hwe_viol['exact_haldane_p']:.2e} "
                        f"(chi2={hwe_viol['pearson_chi2_p']:.2e}, Yates={hwe_viol['yates_chi2_p']:.2e}) "
                        f"vs printed {row[hci]}"
                    )
                    hits.append(_make_hit(table.file_name, "hwe_pvalue_contradiction", 0.97, summary, ev))

    return hits


def _audit_vertical_hwe_table(table: ParsedTable) -> list[dict[str, Any]]:
    """Detect vertical block SNP tables (3 consecutive genotype rows + allele/HWE rows)."""
    table_ctx = f"{table.table_name} {table.caption} {table.footnotes}"
    if X_LINKED_RX.search(table_ctx):
        return []
    if len(table.headers) < 2 or len(table.rows) < 4:
        return []

    sample_text = f"{table_ctx} {' '.join(table.headers)} {' '.join(r[0] for r in table.rows[:30] if r)}"
    if not GENETICS_CONTEXT_RX.search(sample_text):
        return []

    # Cohort columns: columns 1..k that contain counts (exclude OR / p-value / CI columns)
    cohort_cols: list[int] = []
    for ci in range(1, len(table.headers)):
        h = table.headers[ci].lower()
        if re.search(r"\b(?:or|odds|ci|p[- ]?value|adj|hwe|chr)\b", h):
            continue
        cohort_cols.append(ci)
    if not cohort_cols:
        return []

    hits: list[dict[str, Any]] = []
    current_snp = table.table_name
    current_x_linked = False

    n_rows = len(table.rows)
    i = 0
    while i < n_rows:
        r0 = table.rows[i]
        lbl0 = r0[0] if r0 else ""
        if RSID_RX.search(lbl0) or re.search(r"\b(?:snp|chr\w*|polymorphism)\b", lbl0, re.IGNORECASE):
            current_snp = lbl0
            current_x_linked = bool(X_LINKED_RX.search(lbl0))

        # Check if rows i, i+1, i+2 form a valid genotype triplet
        if i + 2 < n_rows and not current_x_linked:
            g0 = _canonical_genotype_token(table.rows[i][0])
            g1 = _canonical_genotype_token(table.rows[i + 1][0])
            g2 = _canonical_genotype_token(table.rows[i + 2][0])
            pair = _is_valid_genotype_triplet(g0, g1, g2) if (g0 and g1 and g2) else None
            if pair is not None:
                a_maj, a_min = pair
                # Look ahead up to 4 rows for allele rows and HWE row
                allele_rows: list[tuple[str, list[str]]] = []
                hwe_row: list[str] | None = None
                j = i + 3
                while j < min(n_rows, i + 8):
                    lj = table.rows[j][0]
                    if _canonical_genotype_token(lj) is not None or RSID_RX.search(lj):
                        break
                    if HWE_COL_RX.search(lj) and not NON_HWE_P_RX.search(lj):
                        hwe_row = table.rows[j]
                        j += 1
                        continue
                    cl = re.sub(r"\b(?:allele|count|counts|freq|frequency|n|%)\b", "", lj, flags=re.IGNORECASE).strip(" :,-_()[]")
                    if cl in (a_maj, a_min):
                        allele_rows.append((cl, table.rows[j]))
                    elif re.search(r"\bmaf\b", lj, re.IGNORECASE) and not REF_MAF_EXCLUDE_RX.search(lj):
                        allele_rows.append(("MAF", table.rows[j]))
                    j += 1

                for ci in cohort_cols:
                    if ci >= len(table.rows[i]) or ci >= len(table.rows[i + 1]) or ci >= len(table.rows[i + 2]):
                        continue
                    n0, _, _ = _parse_int_count_and_pct(table.rows[i][ci])
                    n1, _, _ = _parse_int_count_and_pct(table.rows[i + 1][ci])
                    n2, _, _ = _parse_int_count_and_pct(table.rows[i + 2][ci])
                    if n0 is None or n1 is None or n2 is None or (n0 + n1 + n2) < 10:
                        continue
                    grp = table.headers[ci] or f"col_{ci}"

                    printed_counts: dict[str, int] = {}
                    printed_freqs: list[tuple[str, float, float, bool]] = []
                    for albl, arow in allele_rows:
                        if ci >= len(arow) or not arow[ci]:
                            continue
                        if albl == "MAF":
                            val, ulp, meta = _parse_cell_number(arow[ci])
                            if val is not None and not meta["has_pm"]:
                                printed_freqs.append(("MAF", val, ulp, meta["has_pct"] or val > 1.0 + 1e-6))
                        else:
                            cnt, pv, pulp = _parse_int_count_and_pct(arow[ci])
                            if cnt is not None:
                                printed_counts[albl] = cnt
                                if pv is not None:
                                    printed_freqs.append((albl, pv, pulp, True))
                            else:
                                val, ulp, meta = _parse_cell_number(arow[ci])
                                if val is not None and not meta["has_pm"]:
                                    printed_freqs.append((albl, val, ulp, meta["has_pct"] or val > 1.0 + 1e-6))

                    allele_issues = _check_allele_closure(
                        n0, n1, n2, a_maj, a_min, printed_counts, printed_freqs
                    )
                    if allele_issues:
                        ev = {
                            "check": "hwe_allele_count_closure",
                            "table": table.table_name,
                            "group": grp,
                            "row_label": current_snp,
                            "issues": allele_issues,
                        }
                        summary = (
                            f"Genotype-to-allele conservation failure in {table.table_name} "
                            f"({current_snp}, {grp}): genotypes {n0}/{n1}/{n2}"
                        )
                        hits.append(_make_hit(table.file_name, "hwe_allele_count_closure", 0.96, summary, ev))

                    if hwe_row is not None and ci < len(hwe_row) and hwe_row[ci]:
                        parsed_p = _parse_pvalue_cell(hwe_row[ci])
                        if parsed_p is not None:
                            op, pval, pulp = parsed_p
                            hwe_viol = _check_hwe_pvalue_contradiction(n0, n1, n2, op, pval, pulp)
                            if hwe_viol is not None:
                                ev = {
                                    "check": "hwe_pvalue_contradiction",
                                    "table": table.table_name,
                                    "group": grp,
                                    "row_label": current_snp,
                                    "raw_hwe_cell": hwe_row[ci],
                                    **{k: v for k, v in hwe_viol.items() if k != "subrule"},
                                }
                                summary = (
                                    f"HWE p-value contradiction in {table.table_name} ({current_snp}, {grp}): "
                                    f"genotypes {n0}/{n1}/{n2} give exact Haldane p={hwe_viol['exact_haldane_p']:.2e} "
                                    f"vs printed {hwe_row[ci]}"
                                )
                                hits.append(_make_hit(table.file_name, "hwe_pvalue_contradiction", 0.97, summary, ev))

                i = j
                continue
        i += 1

    return hits


def check_hwe_table(table: ParsedTable, doc_ctx: str = "") -> list[dict[str, Any]]:
    """Run both horizontal and vertical HWE & genotype-to-allele checks on one table."""
    hits = _audit_horizontal_hwe_table(table, doc_ctx)
    if not hits:
        hits.extend(_audit_vertical_hwe_table(table))
    return hits


# =============================================================================
# PART B: PHARMACOKINETICS (PK) NCA TABLE CONSERVATION
# =============================================================================


@dataclass(frozen=True)
class PKUnit:
    kind: str  # time, inv_time, conc, auc, dose, cl, vol
    domain: str  # "", "mass", "mol", "iu"
    scale: float  # multiplier to canonical unit (h, 1/h, ng/mL, ng*h/mL, ng, mL/h, mL)
    norm: str  # "", "/kg", "/m2"
    time_unit_hint: str = "h"  # original time unit for AUC labels without unit
    raw: str = ""


_TIME_TO_H: dict[str, float] = {
    "s": 1.0 / 3600.0,
    "sec": 1.0 / 3600.0,
    "secs": 1.0 / 3600.0,
    "second": 1.0 / 3600.0,
    "seconds": 1.0 / 3600.0,
    "min": 1.0 / 60.0,
    "mins": 1.0 / 60.0,
    "minute": 1.0 / 60.0,
    "minutes": 1.0 / 60.0,
    "h": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "hour": 1.0,
    "hours": 1.0,
    "d": 24.0,
    "day": 24.0,
    "days": 24.0,
}

_MASS_TO_NG: dict[str, float] = {
    "fg": 1e-6,
    "pg": 1e-3,
    "ng": 1.0,
    "ug": 1e3,
    "mcg": 1e3,
    "mg": 1e6,
    "g": 1e9,
    "kg": 1e12,
}

_MOL_TO_NMOL: dict[str, float] = {
    "fmol": 1e-6,
    "pmol": 1e-3,
    "nmol": 1.0,
    "umol": 1e3,
    "mmol": 1e6,
    "mol": 1e9,
}

_VOL_TO_ML: dict[str, float] = {
    "ul": 1e-3,
    "mcl": 1e-3,
    "ml": 1.0,
    "cc": 1.0,
    "dl": 100.0,
    "l": 1000.0,
}

_MOLAR_CONC_TO_NMOL_PER_ML: dict[str, float] = {
    "fm": 1e-9,
    "pm": 1e-6,
    "nm": 1e-3,
    "um": 1.0,
    "mm": 1e3,
    "m": 1e6,
}


def _strip_body_norm(unit_str: str) -> tuple[str, str]:
    """Strip trailing ``/kg`` or ``/m2`` body-size normalization."""
    s = unit_str.strip()
    if re.search(r"(?:/\s*kg|[\*\s]kg\^?-1)$", s, re.IGNORECASE):
        base = re.sub(r"(?:/\s*kg|[\*\s]kg\^?-1)$", "", s, flags=re.IGNORECASE).strip(" *")
        return base, "/kg"
    if re.search(r"(?:/\s*m\^?2|[\*\s]m\^?-2)$", s, re.IGNORECASE):
        base = re.sub(r"(?:/\s*m\^?2|[\*\s]m\^?-2)$", "", s, flags=re.IGNORECASE).strip(" *")
        return base, "/m2"
    return s, ""


def _parse_amount(tok: str) -> tuple[str, float] | None:
    low = tok.lower()
    if low in _MASS_TO_NG:
        return "mass", _MASS_TO_NG[low]
    if low in _MOL_TO_NMOL:
        return "mol", _MOL_TO_NMOL[low]
    return None


def parse_pk_unit(raw_unit: str, expected_kind: str) -> PKUnit | None:
    """Dimensionally parse a PK unit string into canonical scale for ``expected_kind``."""
    s = _norm_sci(raw_unit).strip(" ()[],;:")
    if not s:
        return None
    # Reject dose-normalized compound units like "(ng*h/mL)/mg"
    if re.search(r"/\s*(?:mg|ug|g|dose)\b", s, re.IGNORECASE) and expected_kind in ("conc", "auc"):
        return None

    # Normalize separators: "ng h/mL" -> "ng*h/mL", "mL-1" -> "/mL", "h-1" -> "/h"
    s_clean = re.sub(r"\s+", " ", s)

    if expected_kind == "time":
        tok = s_clean.lower()
        if tok in _TIME_TO_H:
            return PKUnit("time", "", _TIME_TO_H[tok], "", tok, raw_unit)
        return None

    if expected_kind == "inv_time":
        # 1/h, /h, h-1, h^-1, hr-1, 1/min, min-1
        m = re.fullmatch(r"(?:1\s*/\s*|/\s*)([A-Za-z]+)", s_clean)
        if not m:
            m = re.fullmatch(r"([A-Za-z]+)\s*\^?\s*-1", s_clean)
        if m:
            t_tok = m.group(1).lower()
            if t_tok in _TIME_TO_H:
                return PKUnit("inv_time", "", 1.0 / _TIME_TO_H[t_tok], "", t_tok, raw_unit)
        return None

    base, norm = _strip_body_norm(s_clean)

    if expected_kind == "dose":
        amt = _parse_amount(base)
        if amt is not None:
            return PKUnit("dose", amt[0], amt[1], norm, "h", raw_unit)
        return None

    if expected_kind == "vol":
        low = base.lower()
        if low in _VOL_TO_ML:
            return PKUnit("vol", "", _VOL_TO_ML[low], norm, "h", raw_unit)
        return None

    if expected_kind == "cl":
        # L/h, mL/min, L*h-1, mL*min^-1
        m = re.fullmatch(r"([A-Za-z]+)\s*/\s*([A-Za-z]+)", base)
        if not m:
            m = re.fullmatch(r"([A-Za-z]+)\s*[\*\s]\s*([A-Za-z]+)\s*\^?\s*-1", base)
        if m:
            v_tok, t_tok = m.group(1).lower(), m.group(2).lower()
            if v_tok in _VOL_TO_ML and t_tok in _TIME_TO_H:
                return PKUnit("cl", "", _VOL_TO_ML[v_tok] / _TIME_TO_H[t_tok], norm, t_tok, raw_unit)
        return None

    if expected_kind == "conc":
        # Molar shorthand: nM, uM, mM, pM (case-sensitive 'M' vs 'm'!)
        if base in ("fM", "pM", "nM", "uM", "mM", "M"):
            return PKUnit("conc", "mol", _MOLAR_CONC_TO_NMOL_PER_ML[base.lower()], norm, "h", raw_unit)
        m = re.fullmatch(r"([A-Za-z]+)\s*/\s*([A-Za-z]+)", base)
        if not m:
            m = re.fullmatch(r"([A-Za-z]+)\s*[\*\s]\s*([A-Za-z]+)\s*\^?\s*-1", base)
        if m:
            amt = _parse_amount(m.group(1))
            v_tok = m.group(2).lower()
            if amt is not None and v_tok in _VOL_TO_ML:
                return PKUnit("conc", amt[0], amt[1] / _VOL_TO_ML[v_tok], norm, "h", raw_unit)
        return None

    if expected_kind == "auc":
        # Molar shorthand: nM*h, uM*h, h*nM, nM*min
        m_mol = re.fullmatch(r"([A-Za-z]+)\s*[\*\.\s]\s*([A-Za-z]+)", base)
        if m_mol:
            p1, p2 = m_mol.group(1), m_mol.group(2)
            if p1 in ("fM", "pM", "nM", "uM", "mM", "M") and p2.lower() in _TIME_TO_H:
                return PKUnit(
                    "auc", "mol", _MOLAR_CONC_TO_NMOL_PER_ML[p1.lower()] * _TIME_TO_H[p2.lower()],
                    norm, p2.lower(), raw_unit,
                )
            if p2 in ("fM", "pM", "nM", "uM", "mM", "M") and p1.lower() in _TIME_TO_H:
                return PKUnit(
                    "auc", "mol", _MOLAR_CONC_TO_NMOL_PER_ML[p2.lower()] * _TIME_TO_H[p1.lower()],
                    norm, p1.lower(), raw_unit,
                )
        # Standard: ng*h/mL, h*ng/mL, ng*h*mL-1, ug*min/L, ng h/mL, ug/mL*h
        m_slash = re.fullmatch(
            r"([A-Za-z]+)\s*[\*\.\s]\s*([A-Za-z]+)\s*/\s*([A-Za-z]+)", base
        )
        if not m_slash:
            m_slash = re.fullmatch(
                r"([A-Za-z]+)\s*[\*\.\s]\s*([A-Za-z]+)\s*[\*\.\s]\s*([A-Za-z]+)\s*\^?\s*-1",
                base,
            )
        if m_slash:
            a1, a2, v_raw = m_slash.group(1), m_slash.group(2), m_slash.group(3)
            v_tok = v_raw.lower()
            if v_tok in _VOL_TO_ML:
                amt1 = _parse_amount(a1)
                amt2 = _parse_amount(a2)
                if amt1 is not None and a2.lower() in _TIME_TO_H:
                    return PKUnit(
                        "auc", amt1[0], amt1[1] * _TIME_TO_H[a2.lower()] / _VOL_TO_ML[v_tok],
                        norm, a2.lower(), raw_unit,
                    )
                if amt2 is not None and a1.lower() in _TIME_TO_H:
                    return PKUnit(
                        "auc", amt2[0], amt2[1] * _TIME_TO_H[a1.lower()] / _VOL_TO_ML[v_tok],
                        norm, a1.lower(), raw_unit,
                    )
        # Conc * time form: ng/mL*h, ug/L*h
        m_ct = re.fullmatch(r"([A-Za-z]+)\s*/\s*([A-Za-z]+)\s*[\*\.\s]\s*([A-Za-z]+)", base)
        if m_ct:
            amt = _parse_amount(m_ct.group(1))
            v_tok = m_ct.group(2).lower()
            t_tok = m_ct.group(3).lower()
            if amt is not None and v_tok in _VOL_TO_ML and t_tok in _TIME_TO_H:
                return PKUnit(
                    "auc", amt[0], amt[1] * _TIME_TO_H[t_tok] / _VOL_TO_ML[v_tok],
                    norm, t_tok, raw_unit,
                )
        return None

    return None


def _extract_unit_from_label(label: str, expected_kind: str) -> PKUnit | None:
    """Extract a PKUnit embedded in parentheses/brackets/comma of a header label."""
    s = _norm_sci(label)
    # Try parenthetical / bracketed groups from right to left
    for m in reversed(list(re.finditer(r"[\(\[]([^\)\]]+)[\)\]]", s))):
        cand = m.group(1).strip()
        u = parse_pk_unit(cand, expected_kind)
        if u is not None:
            return u
    # Try after last comma: "CL/F, L/h"
    if "," in s:
        tail = s.rsplit(",", 1)[1].strip()
        u = parse_pk_unit(tail, expected_kind)
        if u is not None:
            return u
    return None


@dataclass
class PKValue:
    val: float
    ulp: float
    unit: PKUnit
    raw: str
    has_pm: bool = False
    range_hi: float | None = None
    horizon_val: float | None = None
    horizon_unit: str = ""
    has_slash_f: bool = False
    label: str = ""


@dataclass
class PKParamMeta:
    kind: str  # dose, cmax, t_last, t_half, ke, auc_inf, auc_t, auc_tau, cl, vz
    unit_kind: str  # dose, conc, time, inv_time, auc, cl, vol
    unit: PKUnit | None = None
    horizon_val: float | None = None
    horizon_unit: str = ""
    has_slash_f: bool = False
    is_steady_state: bool = False


_PK_EXCLUDE_PARAM_RX = re.compile(
    r"(?:/\s*d(?:ose)?\b|dose[- ]?normal|\b(?:ratio|gmr|rac|r_ac|accumul|cv|rsd|"
    r"bioavail|unbound|free|\bfu\b|aucu|cmax,?u|clu|renal|cl_?r|clr|fe\b|"
    r"metabolite|parent|v_?ss|vss|v_?c|vc\b|v1\b|v2\b|vp\b|c_?min|cmin|c_?trough|"
    r"ctrough|c_?avg|cavg|c_?last|clast|c0\b|t_?max|tmax|mrt|aumc|extrap|%\s*auc|"
    r"t1/2\s*(?:alpha|a\b|dist|abs|eff)|absorption\s+half|distribution\s+half))",
    re.IGNORECASE,
)


def classify_pk_param(label: str, explicit_unit: str = "") -> PKParamMeta | None:
    """Classify a PK parameter header/row label and parse its unit."""
    s = _norm_sci(label)
    if not s:
        return None
    # Strip trailing unit parenthetical before parameter matching
    base = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", s)
    base = base.split(",", 1)[0].strip()
    low = base.lower()
    if _PK_EXCLUDE_PARAM_RX.search(s):
        return None

    def _u(ukind: str) -> PKUnit | None:
        if explicit_unit:
            u = parse_pk_unit(explicit_unit, ukind)
            if u is not None:
                return u
        return _extract_unit_from_label(label, ukind)

    # Dose
    if re.fullmatch(r"(?:dose|dosage|oral\s+dose|iv\s+dose|single\s+dose)", low):
        return PKParamMeta("dose", "dose", _u("dose"))

    # Cmax
    if re.fullmatch(r"(?:c[\s_-]*max(?:,?\s*ss)?|peak\s+conc(?:entration)?)", low):
        return PKParamMeta("cmax", "conc", _u("conc"), is_steady_state="ss" in low)

    # t_last
    if re.fullmatch(r"(?:t[\s_-]*last|tlast|last\s+time(?:\s+point)?)", low):
        return PKParamMeta("t_last", "time", _u("time"))

    # t1/2 (terminal)
    if re.fullmatch(
        r"(?:t[\s_-]*1/2(?:,?\s*(?:z|el|beta|term|lambda))?|terminal\s+half[- ]?life|half[- ]?life|elimination\s+half[- ]?life)",
        low,
    ):
        return PKParamMeta("t_half", "time", _u("time"))

    # ke / lambda_z
    if re.fullmatch(
        r"(?:k[\s_-]*(?:e|el|10)|lambda[\s_-]*z|lz|elimination\s+rate(?:\s+constant)?)",
        low,
    ):
        return PKParamMeta("ke", "inv_time", _u("inv_time"))

    # AUC variants
    if "auc" in low:
        is_ss = bool(re.search(r"(?:tau|ss\b|steady)", low))
        if re.search(r"(?:0\s*[-–]\s*inf|inf\b|infinity)", low):
            return PKParamMeta("auc_inf", "auc", _u("auc"), is_steady_state=is_ss)
        if re.search(r"tau", low):
            # Check if explicit numeric tau is in label e.g. AUC0-24,ss
            return PKParamMeta("auc_tau", "auc", _u("auc"), is_steady_state=True)
        # Numeric horizon: AUC0-24, AUC0-24h, AUC(0-12h), AUC0-360min
        m_hor = re.search(
            r"auc[\s_(-]*0\s*-\s*(\d+(?:\.\d+)?)\s*(s|sec|min|h|hr|hrs|d|day)?\b",
            low,
        )
        if m_hor:
            h_val = float(m_hor.group(1))
            h_unit = (m_hor.group(2) or "").lower()
            kind = "auc_tau" if is_ss else "auc_t"
            return PKParamMeta(
                kind, "auc", _u("auc"),
                horizon_val=h_val, horizon_unit=h_unit, is_steady_state=is_ss,
            )
        if re.search(r"(?:0\s*-\s*t\b|0\s*-\s*last|last\b|_t\b|\bt$)", low):
            return PKParamMeta("auc_t", "auc", _u("auc"), is_steady_state=is_ss)
        return None

    # CL / F or CL
    if re.fullmatch(
        r"(?:cl(?:[\s_-]*ss)?\s*/\s*f(?:[\s_-]*ss)?|cl[\s_-]*f|apparent\s+(?:oral\s+)?clearance|cl(?:[\s_-]*tot|[\s_-]*total|[\s_-]*iv)?|clearance)",
        low,
    ):
        has_f = bool("/f" in low.replace(" ", "") or "cl_f" in low or "clf" in low or "apparent" in low)
        return PKParamMeta("cl", "cl", _u("cl"), has_slash_f=has_f, is_steady_state="ss" in low)

    # Vz / F or Vd / F
    if re.fullmatch(
        r"(?:v[\s_-]*(?:z|d|beta|area|lambda)\s*/\s*f|v[\s_-]*(?:z|d|beta|area|lambda)|apparent\s+volume\s+of\s+distribution|volume\s+of\s+distribution)",
        low,
    ):
        has_f = bool("/f" in low.replace(" ", "") or "apparent" in low)
        return PKParamMeta("vz", "vol", _u("vol"), has_slash_f=has_f)

    return None


@dataclass
class PKRecord:
    entity: str
    is_individual_or_gm: bool
    is_steady_state: bool = False
    tau_hours: float | None = None
    dose: PKValue | None = None
    cmax: PKValue | None = None
    t_last: PKValue | None = None
    t_half: PKValue | None = None
    ke: PKValue | None = None
    auc_inf: PKValue | None = None
    auc_t_list: list[PKValue] = field(default_factory=list)
    auc_tau_list: list[PKValue] = field(default_factory=list)
    cl: PKValue | None = None
    vz: PKValue | None = None
    context_text: str = ""


_INDIV_OR_GM_RX = re.compile(
    r"\b(?:geometric\s+mean|geomean|geo\.?\s*mean|\bgm\b|individual|"
    r"subject\s*#?\s*\d+|patient\s*#?\s*\d+|animal\s*#?\s*\d+|rat\s*#?\s*\d+|"
    r"dog\s*#?\s*\d+|monkey\s*#?\s*\d+|volunteer\s*#?\s*\d+|^s\d+$|^id\s*\d+$)\b",
    re.IGNORECASE,
)

_ARITH_MEAN_RX = re.compile(
    r"(?:\b(?:arithmetic\s+mean|mean\s*\(\s*sd\s*\)|mean\s*\(\s*sem\s*\)|"
    r"mean\s*\(\s*cv\s*%?\s*\)|mean\s*\u00b1|mean\s*\+/-)\b|\u00b1|\+/-)",
    re.IGNORECASE,
)

_EXPLICIT_TAU_RX = re.compile(
    r"(?:\btau\s*=\s*(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|min|d|day|days)\b|"
    r"\bq(\d+(?:\.\d+)?)(h|hr|d)\b|"
    r"\bdosing\s+interval\s*(?:of\s*)?(?:tau\s*=\s*)?(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|min|d|day|days)\b)",
    re.IGNORECASE,
)

_DOSE_INLINE_RX = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mg/kg|ug/kg|mcg/kg|mg/m2|mg|ug|mcg|ng|g|mmol|umol)\b",
    re.IGNORECASE,
)

_DIFF_N_AUC_INF_RX = re.compile(
    r"\bn\s*=\s*\d+\s+for\s+auc|\bauc[^.;]{0,30}\bn\s*=\s*\d+|\bcould\s+not\s+be\s+(?:estimated|calculated|determined)\b",
    re.IGNORECASE,
)

_NON_IV_ROUTE_RX = re.compile(
    r"\b(?:oral|p\.?o\.?|tablet|capsule|subcutaneous|s\.?c\.?|intramuscular|i\.?m\.?|bioavailability)\b",
    re.IGNORECASE,
)


def _extract_explicit_tau_hours(text: str) -> float | None:
    s = _norm_sci(text)
    m = _EXPLICIT_TAU_RX.search(s)
    if not m:
        return None
    if m.group(1) is not None:
        val, u = float(m.group(1)), m.group(2).lower()
    elif m.group(3) is not None:
        val, u = float(m.group(3)), m.group(4).lower()
    else:
        val, u = float(m.group(5)), m.group(6).lower()
    if u in _TIME_TO_H and val > 0:
        return val * _TIME_TO_H[u]
    return None


def _extract_inline_dose(text: str) -> PKValue | None:
    s = _norm_sci(text)
    matches = list(_DOSE_INLINE_RX.finditer(s))
    if len(matches) != 1:
        return None
    m = matches[0]
    val, ulp = _parse_float_ulp_from_str(m.group(1))
    u = parse_pk_unit(m.group(2), "dose")
    if val is None or val <= 0 or u is None:
        return None
    return PKValue(val=val, ulp=ulp, unit=u, raw=m.group(0), label="inline_dose")


def _extract_pk_records(table: ParsedTable, doc_ctx: str) -> list[PKRecord]:
    """Normalize either parameters-as-columns OR parameters-as-rows PK tables into PKRecords."""
    table_ctx = f"{table.table_name} {table.caption} {table.footnotes}"
    full_ctx = f"{table_ctx} {doc_ctx}"
    table_tau = _extract_explicit_tau_hours(table_ctx)
    table_dose = _extract_inline_dose(f"{table.table_name} {table.caption}")

    # Orientation 1: Parameters in columns
    col_metas: dict[int, PKParamMeta] = {}
    for ci, h in enumerate(table.headers):
        pm = classify_pk_param(h)
        if pm is not None:
            col_metas[ci] = pm

    records: list[PKRecord] = []

    if len(col_metas) >= 2:
        # Parameters are in columns; each row is a subject/group
        for r_idx, row in enumerate(table.rows):
            entity = row[0] if row else f"row_{r_idx + 1}"
            row_text = f"{entity} {' '.join(table.headers)} {table_ctx}"
            row_has_pm = any("±" in c or "+/-" in c for c in row)
            is_gm_or_indiv = bool(
                not row_has_pm
                and (
                    _INDIV_OR_GM_RX.search(entity)
                    or (
                        _INDIV_OR_GM_RX.search(table_ctx)
                        and not _ARITH_MEAN_RX.search(table_ctx)
                    )
                )
            )
            rec = PKRecord(
                entity=entity,
                is_individual_or_gm=is_gm_or_indiv,
                is_steady_state=bool(re.search(r"\b(?:steady[- ]?state|multiple[- ]?dose|day\s*(?:7|14|28))\b", row_text, re.IGNORECASE)),
                tau_hours=_extract_explicit_tau_hours(entity) or table_tau,
                context_text=row_text,
            )
            for ci, pm in col_metas.items():
                if ci >= len(row) or not row[ci]:
                    continue
                val, ulp, meta = _parse_cell_number(row[ci])
                if val is None or val <= 0:
                    continue
                unit = pm.unit
                if unit is None and meta["unit_suffix"]:
                    unit = parse_pk_unit(meta["unit_suffix"], pm.unit_kind)
                if unit is None:
                    continue
                if meta["has_pm"]:
                    rec.is_individual_or_gm = False
                pkv = PKValue(
                    val=val, ulp=ulp, unit=unit, raw=row[ci],
                    has_pm=meta["has_pm"], range_hi=meta["range_hi"],
                    horizon_val=pm.horizon_val, horizon_unit=pm.horizon_unit,
                    has_slash_f=pm.has_slash_f, label=table.headers[ci],
                )
                _assign_pk_field(rec, pm.kind, pkv)
                if pm.is_steady_state:
                    rec.is_steady_state = True
            if rec.dose is None:
                rec.dose = _extract_inline_dose(entity) or table_dose
            records.append(rec)
        return records

    # Orientation 2: Parameters in first column, cohorts/subjects in columns 1..k
    if len(table.headers) < 2 or len(table.rows) < 2:
        return []

    # Detect optional dedicated "Unit" / "Units" column
    unit_col: int | None = None
    for ci, h in enumerate(table.headers):
        if ci > 0 and re.fullmatch(r"units?", h.strip(), re.IGNORECASE):
            unit_col = ci
            break

    row_metas: dict[int, PKParamMeta] = {}
    for ri, row in enumerate(table.rows):
        if not row or not row[0]:
            continue
        exp_u = row[unit_col] if (unit_col is not None and unit_col < len(row)) else ""
        pm = classify_pk_param(row[0], explicit_unit=exp_u)
        if pm is not None:
            row_metas[ri] = pm

    if len(row_metas) < 2:
        return []

    data_cols = [ci for ci in range(1, len(table.headers)) if ci != unit_col]
    for ci in data_cols:
        col_hdr = table.headers[ci] or f"col_{ci}"
        col_ctx = f"{col_hdr} {table_ctx}"
        col_has_pm = any(
            ci < len(table.rows[ri]) and ("±" in table.rows[ri][ci] or "+/-" in table.rows[ri][ci])
            for ri in row_metas
        )
        is_gm_or_indiv = bool(
            not col_has_pm
            and (
                _INDIV_OR_GM_RX.search(col_hdr)
                or (
                    _INDIV_OR_GM_RX.search(table_ctx)
                    and not _ARITH_MEAN_RX.search(table_ctx)
                )
            )
        )
        rec = PKRecord(
            entity=col_hdr,
            is_individual_or_gm=is_gm_or_indiv,
            is_steady_state=bool(re.search(r"\b(?:steady[- ]?state|multiple[- ]?dose)\b", col_ctx, re.IGNORECASE)),
            tau_hours=_extract_explicit_tau_hours(col_hdr) or table_tau,
            context_text=f"{col_ctx} {full_ctx[:500]}",
        )
        for ri, pm in row_metas.items():
            row = table.rows[ri]
            if ci >= len(row) or not row[ci]:
                continue
            val, ulp, meta = _parse_cell_number(row[ci])
            if val is None or val <= 0:
                continue
            unit = pm.unit
            if unit is None and meta["unit_suffix"]:
                unit = parse_pk_unit(meta["unit_suffix"], pm.unit_kind)
            if unit is None:
                continue
            if meta["has_pm"]:
                rec.is_individual_or_gm = False
            pkv = PKValue(
                val=val, ulp=ulp, unit=unit, raw=row[ci],
                has_pm=meta["has_pm"], range_hi=meta["range_hi"],
                horizon_val=pm.horizon_val, horizon_unit=pm.horizon_unit,
                has_slash_f=pm.has_slash_f, label=row[0],
            )
            _assign_pk_field(rec, pm.kind, pkv)
            if pm.is_steady_state:
                rec.is_steady_state = True
        if rec.dose is None:
            rec.dose = _extract_inline_dose(col_hdr) or table_dose
        records.append(rec)

    return records


def _assign_pk_field(rec: PKRecord, kind: str, pkv: PKValue) -> None:
    if kind == "dose" and rec.dose is None:
        rec.dose = pkv
    elif kind == "cmax" and rec.cmax is None:
        rec.cmax = pkv
    elif kind == "t_last" and rec.t_last is None:
        rec.t_last = pkv
    elif kind == "t_half" and rec.t_half is None:
        rec.t_half = pkv
    elif kind == "ke" and rec.ke is None:
        rec.ke = pkv
    elif kind == "auc_inf" and rec.auc_inf is None:
        rec.auc_inf = pkv
    elif kind == "auc_t":
        rec.auc_t_list.append(pkv)
    elif kind == "auc_tau":
        rec.auc_tau_list.append(pkv)
    elif kind == "cl" and rec.cl is None:
        rec.cl = pkv
    elif kind == "vz" and rec.vz is None:
        rec.vz = pkv


def _discrepancy_exceeds(
    obs_lo: float,
    obs_hi: float,
    exp_lo: float,
    exp_hi: float,
    *,
    is_individual_or_gm: bool,
) -> tuple[bool, float, float]:
    """Check if ``[obs_lo, obs_hi]`` contradicts ``[exp_lo, exp_hi]``.

    Returns ``(violated, rel_err, fold_ratio)``.
    """
    if obs_lo <= exp_hi and exp_lo <= obs_hi:
        return False, 0.0, 1.0
    if obs_lo > exp_hi:
        fold = obs_lo / max(exp_hi, 1e-300)
        rel = (obs_lo - exp_hi) / max(exp_hi, 1e-300)
    else:
        fold = exp_lo / max(obs_hi, 1e-300)
        rel = (exp_lo - obs_hi) / max(exp_lo, 1e-300)

    if is_individual_or_gm:
        return rel > 0.15, rel, fold
    return fold > 2.5, rel, fold


def check_pk_table(table: ParsedTable, doc_ctx: str = "") -> list[dict[str, Any]]:
    """Run all PK NCA conservation checks on a single table."""
    table_ctx = f"{table.table_name} {table.caption} {table.footnotes}"
    records = _extract_pk_records(table, doc_ctx)
    if not records:
        return []

    has_diff_n_note = bool(_DIFF_N_AUC_INF_RX.search(table_ctx))
    hits: list[dict[str, Any]] = []

    for rec in records:
        # ------------------------------------------------------------------
        # 1. Model-free integral bound: AUC_{0-inf} < AUC_{0-t} - ULP
        # ------------------------------------------------------------------
        if rec.auc_inf is not None and rec.auc_t_list and not has_diff_n_note:
            ai = rec.auc_inf
            for at in rec.auc_t_list:
                if ai.unit.domain != at.unit.domain or ai.unit.norm != at.unit.norm:
                    continue
                ai_hi = (ai.val + ai.ulp) * ai.unit.scale
                at_lo = (at.val - at.ulp) * at.unit.scale
                if ai_hi < at_lo - 1e-9 * max(1.0, at_lo):
                    ev = {
                        "check": "pk_auc_inf_less_than_auc_t",
                        "table": table.table_name,
                        "entity": rec.entity,
                        "auc_inf_raw": ai.raw,
                        "auc_inf_unit": ai.unit.raw,
                        "auc_inf_canonical": round(ai.val * ai.unit.scale, 6),
                        "auc_t_label": at.label,
                        "auc_t_raw": at.raw,
                        "auc_t_unit": at.unit.raw,
                        "auc_t_canonical": round(at.val * at.unit.scale, 6),
                    }
                    summary = (
                        f"PK integral bound violated in {table.table_name} ({rec.entity}): "
                        f"AUC_0-inf ({ai.val} {ai.unit.raw}) < {at.label} ({at.val} {at.unit.raw})"
                    )
                    hits.append(_make_hit(table.file_name, "pk_auc_inf_less_than_auc_t", 0.97, summary, ev))

        # ------------------------------------------------------------------
        # 2. Model-free integral bound: AUC_{0-t} > 1.05 * C_max * t_last
        #    (Holds unconditionally even for arithmetic means!)
        # ------------------------------------------------------------------
        if rec.cmax is not None:
            cm = rec.cmax
            cand_aucs: list[tuple[PKValue, float, float]] = []  # (auc, t_last_h, t_last_ulp_h)
            for at in rec.auc_t_list:
                if at.horizon_val is not None and at.horizon_val > 0:
                    tu = at.horizon_unit or at.unit.time_unit_hint or "h"
                    if tu in _TIME_TO_H:
                        cand_aucs.append((at, at.horizon_val * _TIME_TO_H[tu], 0.0))
                elif rec.t_last is not None:
                    tl = rec.t_last
                    t_eff = tl.range_hi if tl.range_hi is not None else tl.val
                    cand_aucs.append((at, t_eff * tl.unit.scale, tl.ulp * tl.unit.scale))

            # Also check steady-state AUC_tau ONLY when tau is explicit
            for atau in rec.auc_tau_list:
                if atau.horizon_val is not None and atau.horizon_val > 0:
                    tu = atau.horizon_unit or atau.unit.time_unit_hint or "h"
                    if tu in _TIME_TO_H:
                        cand_aucs.append((atau, atau.horizon_val * _TIME_TO_H[tu], 0.0))
                elif rec.tau_hours is not None and rec.tau_hours > 0:
                    cand_aucs.append((atau, rec.tau_hours, 0.0))

            for at, t_last_h, t_last_ulp_h in cand_aucs:
                if at.unit.domain != cm.unit.domain or at.unit.norm != cm.unit.norm:
                    continue
                auc_lo = (at.val - at.ulp) * at.unit.scale
                cm_hi = (cm.val + cm.ulp) * cm.unit.scale
                bound_hi = 1.05 * cm_hi * (t_last_h + t_last_ulp_h)
                if auc_lo > bound_hi:
                    ratio_to_rect = (at.val * at.unit.scale) / max(cm.val * cm.unit.scale * t_last_h, 1e-300)
                    ev = {
                        "check": "pk_auc_exceeds_cmax_tlast",
                        "table": table.table_name,
                        "entity": rec.entity,
                        "auc_label": at.label,
                        "auc_raw": at.raw,
                        "auc_unit": at.unit.raw,
                        "auc_canonical": round(at.val * at.unit.scale, 6),
                        "cmax_raw": cm.raw,
                        "cmax_unit": cm.unit.raw,
                        "cmax_canonical": round(cm.val * cm.unit.scale, 6),
                        "t_last_hours": round(t_last_h, 6),
                        "max_possible_auc_canonical": round(cm.val * cm.unit.scale * t_last_h, 6),
                        "auc_to_cmax_tlast_ratio": round(ratio_to_rect, 4),
                    }
                    summary = (
                        f"PK rectangle bound violated in {table.table_name} ({rec.entity}): "
                        f"{at.label} ({at.val} {at.unit.raw}) exceeds 1.05 * Cmax ({cm.val} {cm.unit.raw}) * "
                        f"t_last ({t_last_h:g} h) by {ratio_to_rect:.2f}x"
                    )
                    hits.append(_make_hit(table.file_name, "pk_auc_exceeds_cmax_tlast", 0.97, summary, ev))

        # ------------------------------------------------------------------
        # 3a. Elimination rate closure: k_e = ln(2) / t_{1/2}
        # ------------------------------------------------------------------
        if rec.ke is not None and rec.t_half is not None:
            ke = rec.ke
            th = rec.t_half
            ke_lo = max(1e-300, (ke.val - ke.ulp) * ke.unit.scale)
            ke_hi = (ke.val + ke.ulp) * ke.unit.scale
            th_lo = max(1e-300, (th.val - th.ulp) * th.unit.scale)
            th_hi = (th.val + th.ulp) * th.unit.scale
            exp_ke_lo = math.log(2.0) / th_hi
            exp_ke_hi = math.log(2.0) / th_lo
            violated, rel, fold = _discrepancy_exceeds(
                ke_lo, ke_hi, exp_ke_lo, exp_ke_hi,
                is_individual_or_gm=rec.is_individual_or_gm,
            )
            if violated:
                exp_ke = math.log(2.0) / (th.val * th.unit.scale)
                obs_ke = ke.val * ke.unit.scale
                ev = {
                    "check": "pk_ke_thalf_closure",
                    "table": table.table_name,
                    "entity": rec.entity,
                    "summary_type": "individual_or_gm" if rec.is_individual_or_gm else "arithmetic_mean",
                    "ke_raw": ke.raw,
                    "ke_unit": ke.unit.raw,
                    "ke_per_h": round(obs_ke, 6),
                    "t_half_raw": th.raw,
                    "t_half_unit": th.unit.raw,
                    "t_half_h": round(th.val * th.unit.scale, 6),
                    "expected_ke_per_h": round(exp_ke, 6),
                    "relative_discrepancy": round(rel, 4),
                    "fold_ratio": round(fold, 4),
                }
                summary = (
                    f"PK elimination closure failed in {table.table_name} ({rec.entity}): "
                    f"ke={obs_ke:.4g}/h vs ln(2)/t1/2={exp_ke:.4g}/h ({fold:.2f}x)"
                )
                hits.append(_make_hit(table.file_name, "pk_ke_thalf_closure", 0.95, summary, ev))

        # ------------------------------------------------------------------
        # 3b. Clearance closure: CL/F = Dose / AUC_{0-inf}
        #     (Skip steady-state AUC_tau unless tau is explicit!)
        # ------------------------------------------------------------------
        if rec.cl is not None and rec.dose is not None:
            cl = rec.cl
            dose = rec.dose
            auc_for_cl: PKValue | None = None
            if rec.auc_inf is not None:
                auc_for_cl = rec.auc_inf
            elif rec.auc_tau_list:
                # Only use AUC_tau if tau is explicitly specified
                for atau in rec.auc_tau_list:
                    if atau.horizon_val is not None or rec.tau_hours is not None:
                        auc_for_cl = atau
                        break

            if (
                auc_for_cl is not None
                and dose.unit.domain == auc_for_cl.unit.domain
                and dose.unit.norm == cl.unit.norm
                and auc_for_cl.unit.norm == ""
            ):
                cl_lo = max(1e-300, (cl.val - cl.ulp) * cl.unit.scale)
                cl_hi = (cl.val + cl.ulp) * cl.unit.scale
                d_lo = max(1e-300, (dose.val - dose.ulp) * dose.unit.scale)
                d_hi = (dose.val + dose.ulp) * dose.unit.scale
                a_lo = max(1e-300, (auc_for_cl.val - auc_for_cl.ulp) * auc_for_cl.unit.scale)
                a_hi = (auc_for_cl.val + auc_for_cl.ulp) * auc_for_cl.unit.scale
                exp_cl_lo = d_lo / a_hi
                exp_cl_hi = d_hi / a_lo

                # Guard: if plain CL (not CL/F) in an oral/SC/IM study is smaller than Dose/AUC,
                # bioavailability F < 1 legitimately yields CL = F * Dose / AUC < Dose / AUC.
                skip_bioavail = (
                    not cl.has_slash_f
                    and cl_hi < exp_cl_lo
                    and bool(_NON_IV_ROUTE_RX.search(rec.context_text))
                )
                if not skip_bioavail:
                    violated, rel, fold = _discrepancy_exceeds(
                        cl_lo, cl_hi, exp_cl_lo, exp_cl_hi,
                        is_individual_or_gm=rec.is_individual_or_gm,
                    )
                    if violated:
                        obs_cl = cl.val * cl.unit.scale
                        exp_cl = (dose.val * dose.unit.scale) / (auc_for_cl.val * auc_for_cl.unit.scale)
                        ev = {
                            "check": "pk_clearance_dose_auc_closure",
                            "table": table.table_name,
                            "entity": rec.entity,
                            "summary_type": "individual_or_gm" if rec.is_individual_or_gm else "arithmetic_mean",
                            "dose_raw": dose.raw,
                            "dose_unit": dose.unit.raw,
                            "auc_label": auc_for_cl.label,
                            "auc_raw": auc_for_cl.raw,
                            "auc_unit": auc_for_cl.unit.raw,
                            "cl_raw": cl.raw,
                            "cl_unit": cl.unit.raw,
                            "cl_mL_per_h": round(obs_cl, 4),
                            "expected_cl_mL_per_h": round(exp_cl, 4),
                            "relative_discrepancy": round(rel, 4),
                            "fold_ratio": round(fold, 4),
                        }
                        summary = (
                            f"PK clearance closure failed in {table.table_name} ({rec.entity}): "
                            f"CL={cl.val} {cl.unit.raw} ({obs_cl:.2f} mL/h) vs "
                            f"Dose/AUC={exp_cl:.2f} mL/h ({fold:.2f}x)"
                        )
                        hits.append(_make_hit(table.file_name, "pk_clearance_dose_auc_closure", 0.96, summary, ev))

        # ------------------------------------------------------------------
        # 3c. Terminal volume closure: V_z/F = CL / k_e = CL * t_{1/2} / ln(2)
        # ------------------------------------------------------------------
        if rec.vz is not None and rec.cl is not None and (rec.ke is not None or rec.t_half is not None):
            vz = rec.vz
            cl = rec.cl
            if vz.unit.norm == cl.unit.norm and (vz.has_slash_f == cl.has_slash_f):
                vz_lo = max(1e-300, (vz.val - vz.ulp) * vz.unit.scale)
                vz_hi = (vz.val + vz.ulp) * vz.unit.scale
                cl_lo = max(1e-300, (cl.val - cl.ulp) * cl.unit.scale)
                cl_hi = (cl.val + cl.ulp) * cl.unit.scale

                if rec.ke is not None:
                    ke = rec.ke
                    ke_lo = max(1e-300, (ke.val - ke.ulp) * ke.unit.scale)
                    ke_hi = (ke.val + ke.ulp) * ke.unit.scale
                    exp_vz_lo = cl_lo / ke_hi
                    exp_vz_hi = cl_hi / ke_lo
                    exp_vz = (cl.val * cl.unit.scale) / (ke.val * ke.unit.scale)
                    elim_desc = f"ke={ke.val} {ke.unit.raw}"
                else:
                    th = rec.t_half
                    assert th is not None
                    th_lo = max(1e-300, (th.val - th.ulp) * th.unit.scale)
                    th_hi = (th.val + th.ulp) * th.unit.scale
                    exp_vz_lo = cl_lo * th_lo / math.log(2.0)
                    exp_vz_hi = cl_hi * th_hi / math.log(2.0)
                    exp_vz = (cl.val * cl.unit.scale) * (th.val * th.unit.scale) / math.log(2.0)
                    elim_desc = f"t1/2={th.val} {th.unit.raw}"

                violated, rel, fold = _discrepancy_exceeds(
                    vz_lo, vz_hi, exp_vz_lo, exp_vz_hi,
                    is_individual_or_gm=rec.is_individual_or_gm,
                )
                if violated:
                    obs_vz = vz.val * vz.unit.scale
                    ev = {
                        "check": "pk_vz_cl_ke_closure",
                        "table": table.table_name,
                        "entity": rec.entity,
                        "summary_type": "individual_or_gm" if rec.is_individual_or_gm else "arithmetic_mean",
                        "vz_raw": vz.raw,
                        "vz_unit": vz.unit.raw,
                        "vz_mL": round(obs_vz, 4),
                        "cl_raw": cl.raw,
                        "cl_unit": cl.unit.raw,
                        "elim_param": elim_desc,
                        "expected_vz_mL": round(exp_vz, 4),
                        "relative_discrepancy": round(rel, 4),
                        "fold_ratio": round(fold, 4),
                    }
                    summary = (
                        f"PK volume-of-distribution closure failed in {table.table_name} ({rec.entity}): "
                        f"Vz={vz.val} {vz.unit.raw} ({obs_vz:.2f} mL) vs "
                        f"CL/ke={exp_vz:.2f} mL ({fold:.2f}x)"
                    )
                    hits.append(_make_hit(table.file_name, "pk_vz_cl_ke_closure", 0.95, summary, ev))

    return hits


# =============================================================================
# HIT BUILDER & PUBLIC ENTRY POINT
# =============================================================================


def _make_hit(
    file_name: str,
    subrule: str,
    score: float,
    summary: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    fp = _fingerprint({"rule": RULE, "subrule": subrule, "file": file_name, "evidence": evidence})
    return {
        "module": MODULE,
        "rule": RULE,
        "subrule": subrule,
        "tier": "high",
        "score": round(float(score), 4),
        "file": file_name,
        "summary": summary,
        "evidence": evidence,
        "fingerprint": fp,
    }


def scan_paper(
    files: Iterable[Path | str] | Path | str,
    *,
    xml: Path | str | Iterable[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Scan JATS XML tables and ``.xlsx``/``.csv``/``.tsv`` Source Data for HWE & PK NCA closure."""
    if isinstance(files, (str, Path)):
        file_paths = [Path(files)]
    else:
        file_paths = [Path(f) for f in files]

    xml_paths: list[Path] = []
    if xml is not None:
        if isinstance(xml, (str, Path)):
            xml_paths.append(Path(xml))
        else:
            xml_paths.extend(Path(x) for x in xml)
    for fp in file_paths:
        if fp.suffix.lower() in XML_EXTS and fp not in xml_paths:
            xml_paths.append(fp)

    all_tables: list[ParsedTable] = []
    doc_ctx_parts: list[str] = []

    for xp in xml_paths:
        if xp.is_file():
            tbls, ctx = extract_jats_tables(xp)
            all_tables.extend(tbls)
            if ctx:
                doc_ctx_parts.append(ctx)

    for fp in file_paths:
        if fp.suffix.lower() in TABULAR_EXTS and fp.is_file():
            all_tables.extend(extract_tabular_tables(fp))

    doc_ctx = " ".join(doc_ctx_parts)
    hits: list[dict[str, Any]] = []
    seen_fp: set[str] = set()

    for tbl in all_tables:
        for h in check_hwe_table(tbl, doc_ctx):
            if h["fingerprint"] not in seen_fp:
                seen_fp.add(h["fingerprint"])
                hits.append(h)
        for h in check_pk_table(tbl, doc_ctx):
            if h["fingerprint"] not in seen_fp:
                seen_fp.add(h["fingerprint"])
                hits.append(h)

    return hits
