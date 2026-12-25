"""Biomedical Domain-Physics Forensics: qPCR Algebra/Jensen & Pharmacology 4PL/Synergy.

Deterministic forensic detectors on tabular Source Data (`.xlsx`, `.csv`, `.tsv`)
and JATS XML tables (`.xml`, `.nxml`):

1. ``qpcr_ddct_algebra_and_jensen_violation``:
   - **Livak/Pfaffl Exact Algebraic Closure:** On tables containing target Ct,
     reference/housekeeping Ct (GAPDH/ACTB/18S/U6/RPLP0/B2M/HPRT/TBP/36B4),
     and derived dCt, ddCt, or linear fold change (FC):
     * Checks ``dCt = Ct_tar - Ct_ref`` (allowing reversed sign ``Ct_ref - Ct_tar``)
       and ``log2(FC) = -log2(E) * dCt + c0`` across Livak (``E = 2``),
       single-efficiency Pfaffl (``E in [1.70, 2.20]``), and two-efficiency
       Pfaffl (``E_tar, E_ref in [1.70, 2.20]``).
     * Flags **sign inversion** (``beta_hat > +0.5``, ``R^2 > 0.85`` on
       ``log2(FC)`` vs ``dCt`` when ``dCt = Ct_tar - Ct_ref`` is verified,
       proving ``2^(+ddCt)`` inversion).
     * Flags **algebraic breach** when ``>= 25%`` of rows (and ``>= 4`` replicates)
       deviate from the best-fit Livak/Pfaffl curve by ``> max(20% rel, 3 ULP)``
       with residual F-test ``p < 1e-6``.
   - **Jensen's Inequality Control Normalization Law:** For control linear
     fold-change replicates ``{y_1, ..., y_n}`` (``n >= 3``, ``s(y) > 0``,
     strictly excluding ``log2``/``ln``/negative columns and checking scale
     ``S in {1, 100}``), flags when NEITHER arithmetic mean, NOR geometric mean,
     NOR median lies within ``8%`` of ``S`` (skipping ratio-paired multi-batch
     tables and sibling-calibrator layouts).
   - **Range / Sign Impossibilities:** Flags raw ``Ct/Cq not in [4, 45]``
     (strictly excluding ``dCt``/``ddCt``/CT-control/radiology) and negative
     values in explicitly linear ``Fold Change`` / ``2^-ddCt`` columns.

2. ``pharma_hill_ic50_and_synergy_violation``:
   - **4PL Hill-Curve & Monotonicity Bracketing:** On dose-response curves with
     ``>= 4`` positive doses and monotone viability/inhibition replicates
     (``Spearman |rho| >= 0.80``, excluding biphasic/hook curves):
     * Fits 4PL under all 4 conventions (fixed ``[0, 100]`` variable slope,
       fixed ``[0, 100]`` standard slope ``h=1``, free-asymptote relative EC50
       at ``(E_min + E_max)/2``, free-asymptote absolute IC50 at ``y = 50%``)
       with deterministic bootstrap 99.9% CIs.
     * **Hard bracket impossibility:** if max inhibition ``(y_bar + 2*SE) < 35%``
       across all doses, a reported absolute ``IC50 <= c_max`` is impossible
       (excluding explicit ``EC50`` / partial-agonist / relative-IC50 labels).
     * **Bootstrap CI contradiction:** flags if published ``IC50``/``EC50`` falls
       outside the union of all 4 99.9% bootstrap CIs by ``> 3x``
       (``|Delta log10 IC50| > 0.48``) AFTER checking exact ``10^(+-3), 10^(+-6)``
       unit scalings.
   - **Chou-Talalay CI & Bliss Independence Algebra:**
     * Flags impossible synergy claims (``CI < 0.85``) when combination
       inhibition is strictly below single-agent inhibition at the same or lower
       dose (``E_AB + 2.5*SE_AB < max(E_A, E_B) - 2.5*SE``).
     * Exact ``+-0.5 ULP`` Bliss Independence closure
       (``E_Bliss = E_A + E_B - E_A * E_B`` or viability ``V_A * V_B`` and
       Excess-over-Bliss ``EOB = E_AB - E_Bliss``) whenever tabulated.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from lxml import etree as LET
from openpyxl import load_workbook
from scipy import optimize, stats

MODULE = "qpcr_pharma_v16"

QPCR_RULE = "qpcr_ddct_algebra_and_jensen_violation"
PHARMA_RULE = "pharma_hill_ic50_and_synergy_violation"

QPCR_PHARMA_RULES: set[str] = {QPCR_RULE, PHARMA_RULE}
V16_RULES: set[str] = QPCR_PHARMA_RULES
RULES: set[str] = QPCR_PHARMA_RULES

TABULAR_EXTS = {".xlsx", ".csv", ".tsv"}
XML_EXTS = {".xml", ".nxml"}

MAX_BOOK_BYTES = 25 << 20
MAX_SHEET_XML_BYTES = 20 << 20
MAX_SHARED_STRINGS = 100_000
MAX_SHEETS = 48
MAX_ROWS = 6_000
MAX_COLS = 120
MAX_HITS_PER_PAPER = 24

_DASH_TRANS = str.maketrans({
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2010": "-",
    "\u2011": "-",
    "\u00b5": "u",
    "\u03bc": "u",
})

_NUM_SCI_RX = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_DEC_RX = re.compile(r"^[+-]?\d*\.(\d+)$")
_INT_RX = re.compile(r"^[+-]?\d+$")
_INEQ_RX = re.compile(r"^\s*[<>≤≥]=?\s*")
_CELL_COL_RX = re.compile(r"^([A-Z]{1,3})(\d+)$")

# ---------------------------------------------------------------------------
# Generic parsing, JSON safety & hit builder
# ---------------------------------------------------------------------------


def _clean_str(val: Any) -> str:
    if val is None or isinstance(val, (datetime.datetime, datetime.date)):
        return ""
    s = str(val).translate(_DASH_TRANS).replace("\u00a0", " ").replace("\u2009", " ")
    return " ".join(s.split()).strip()


def _norm_header(val: Any) -> str:
    return _clean_str(val).lower()


def _infer_float_half_ulp(f: float) -> float:
    """Infer half-ULP for binary floats that represent rounded decimals (<= 4 decimals)."""
    if not math.isfinite(f):
        return 0.0
    s = f"{f:.10g}"
    if "e" in s or "E" in s:
        return 0.0
    if "." not in s:
        return 0.0
    frac = s.split(".", 1)[1]
    if len(frac) <= 4:
        return 0.5 * (10.0 ** (-len(frac)))
    return 0.0


def _parse_float_and_ulp(val: Any, *, allow_percent: bool = True) -> tuple[float | None, float]:
    """Return (float_value, half_ulp) for a cell value.

    half_ulp reflects decimal display rounding if the cell is a decimal string
    (e.g. '0.73' -> 0.005, '42' -> 0.5). Returns (None, 0.0) for non-numeric,
    NaN, Inf, dates, formulas, or inequality strings ('>100').
    """
    if val is None or isinstance(val, (bool, datetime.datetime, datetime.date)):
        return None, 0.0
    if isinstance(val, (int, np.integer)):
        return float(val), 0.5
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return None, 0.0
        return f, _infer_float_half_ulp(f)
    s = _clean_str(val)
    if not s or s.startswith("="):
        return None, 0.0
    if _INEQ_RX.match(s):
        return None, 0.0
    if allow_percent and s.endswith("%"):
        s = s[:-1].strip()
    if "," in s:
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            s = s.replace(",", "")
        else:
            return None, 0.0
    if not _NUM_SCI_RX.fullmatch(s):
        return None, 0.0
    try:
        f = float(s)
    except ValueError:
        return None, 0.0
    if not math.isfinite(f):
        return None, 0.0
    m = _DEC_RX.fullmatch(s)
    if m:
        return f, 0.5 * (10.0 ** (-len(m.group(1))))
    if _INT_RX.fullmatch(s):
        return f, 0.5
    if "e" in s.lower():
        mant, _, exp = s.lower().partition("e")
        try:
            exp_i = int(exp)
        except ValueError:
            return f, 0.0
        if "." in mant:
            dec_digits = len(mant.partition(".")[2])
            return f, 0.5 * (10.0 ** (exp_i - dec_digits))
        return f, 0.5 * (10.0 ** exp_i)
    return f, 0.0


def _parse_mean_pm_se(val: Any) -> tuple[float | None, float | None, float]:
    """Parse '45.2 ± 3.1' or '45.2 +/- 3.1' -> (mean, err, half_ulp)."""
    f, u = _parse_float_and_ulp(val)
    if f is not None:
        return f, None, u
    s = _clean_str(val)
    if not s:
        return None, None, 0.0
    m = re.match(
        r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*%?\s*(?:±|\+/-|\+-)\s*"
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*%?$",
        s,
    )
    if not m:
        return None, None, 0.0
    v1, u1 = _parse_float_and_ulp(m.group(1))
    v2, _ = _parse_float_and_ulp(m.group(2))
    if v1 is None or v2 is None or v2 < 0:
        return None, None, 0.0
    return v1, v2, u1


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else round(f, 6)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _make_hit(
    *,
    rule: str,
    file_name: str,
    score: float,
    summary: str,
    evidence: dict[str, Any],
    tier: str = "high",
) -> dict[str, Any]:
    s = max(0.0, min(1.0, float(score))) if math.isfinite(score) else 0.5
    return {
        "rule": rule,
        "module": MODULE,
        "tier": tier,
        "score": round(s, 4),
        "summary": summary,
        "file": file_name,
        "asset": file_name,
        "evidence": _json_safe(evidence),
    }


# ---------------------------------------------------------------------------
# Fast bounded loaders (.xlsx, .csv, .tsv, JATS XML)
# ---------------------------------------------------------------------------


def _col_letters_to_zero_idx(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def _load_xlsx_fast(path: Path) -> list[tuple[str, list[list[Any]]]] | None:
    """Fast C-accelerated lxml streaming .xlsx reader with sharedStrings + top-row pre-screen."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "xl/workbook.xml" not in names:
                return None

            # 0) Ultra-fast workbook-level pre-screen on sheet names + sharedStrings
            sheet_targets: list[tuple[str, str]] = []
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

            with zf.open("xl/workbook.xml") as f:
                wb_root = LET.parse(f).getroot()
                for sh in wb_root.iter():
                    if not (sh.tag.endswith("}sheet") or sh.tag == "sheet"):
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

            any_sheet_name_hit = any(_PRESCREEN_RX.search(sn) for sn, _ in sheet_targets)

            shared_strings: list[str] = []
            has_shared_strings = "xl/sharedStrings.xml" in names
            if has_shared_strings:
                ss_info = zf.getinfo("xl/sharedStrings.xml")
                if ss_info.file_size <= MAX_SHEET_XML_BYTES:
                    raw_ss = zf.read("xl/sharedStrings.xml")
                    if not any_sheet_name_hit and not _PRESCREEN_RX.search(raw_ss.decode("utf-8", "ignore")):
                        # Workbook has sharedStrings and neither sheet names nor any shared string matches keywords
                        return []
                    for _, elem in LET.iterparse(io.BytesIO(raw_ss), events=("end",), tag="{*}si"):
                        shared_strings.append("".join(elem.itertext()))
                        elem.clear()
                        if len(shared_strings) >= MAX_SHARED_STRINGS:
                            break

            sheets: list[tuple[str, list[list[Any]]]] = []
            for sname, tgt in sheet_targets:
                if zf.getinfo(tgt).file_size > MAX_SHEET_XML_BYTES:
                    continue
                rows: list[list[Any]] = []
                screened = _PRESCREEN_RX.search(sname) is not None
                with zf.open(tgt) as f:
                    cur_r_num = 0
                    for _, row_el in LET.iterparse(f, events=("end",), tag="{*}row"):
                        r_attr = row_el.get("r")
                        r_num = int(r_attr) if (r_attr and r_attr.isdigit()) else (cur_r_num + 1)
                        cur_r_num = r_num
                        if r_num > MAX_ROWS:
                            row_el.clear()
                            break
                        while len(rows) < r_num - 1:
                            rows.append([])

                        row_vals: list[Any] = []
                        fallback_c = 0
                        for c_el in row_el:
                            if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                                continue
                            ref = c_el.get("r")
                            if ref:
                                m = _CELL_COL_RX.match(ref)
                                c_idx = _col_letters_to_zero_idx(m.group(1)) if m else fallback_c
                            else:
                                c_idx = fallback_c
                            fallback_c = c_idx + 1
                            if c_idx >= MAX_COLS:
                                continue

                            ctype = c_el.get("t")
                            val: Any = None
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
                                        # Keep raw numeric string when cleanly formatted so exact ULP is preserved!
                                        val = v_text
                            if val is not None:
                                if c_idx >= len(row_vals):
                                    row_vals.extend([None] * (c_idx + 1 - len(row_vals)))
                                row_vals[c_idx] = val
                        rows.append(row_vals)
                        row_el.clear()
                        # Early-exit irrelevant sheets after scanning top 35 rows
                        if not screened and len(rows) >= 35:
                            if not _grid_needs_scan(sname, rows):
                                rows = []
                                break
                            screened = True
                if rows:
                    sheets.append((sname, rows))
            return sheets
    except Exception:
        return None


def _load_xlsx(path: Path) -> list[tuple[str, list[list[Any]]]]:
    if not path.is_file() or path.stat().st_size > MAX_BOOK_BYTES:
        return []
    fast = _load_xlsx_fast(path)
    if fast is not None:
        return fast
    sheets: list[tuple[str, list[list[Any]]]] = []
    wb = None
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        for sheet_name in wb.sheetnames[:MAX_SHEETS]:
            ws = wb[sheet_name]
            rows: list[list[Any]] = []
            try:
                for r_idx, row in enumerate(ws.iter_rows(max_row=MAX_ROWS, max_col=MAX_COLS, values_only=True)):
                    if r_idx >= MAX_ROWS:
                        break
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


def _load_delimited(path: Path) -> list[tuple[str, list[list[Any]]]]:
    if not path.is_file() or path.stat().st_size > MAX_BOOK_BYTES:
        return []
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig", errors="replace")
        if delim == ",":
            sample = text[:4096]
            if sample.count("\t") > sample.count(",") * 2:
                delim = "\t"
            elif sample.count(";") > sample.count(",") * 2 and sample.count(",") == 0:
                delim = ";"
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        rows: list[list[Any]] = []
        for idx, row in enumerate(reader):
            if idx >= MAX_ROWS:
                break
            rows.append(row[:MAX_COLS])
        return [(path.stem, rows)] if rows else []
    except Exception:
        return []


def _extract_jats_tables_and_context(xml_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Extract JATS XML <table-wrap> tables (handling colspan/rowspan) and document context."""
    try:
        if not xml_path.is_file() or xml_path.stat().st_size > MAX_BOOK_BYTES:
            return [], ""
        xml_bytes = xml_path.read_bytes()
        if not xml_bytes:
            return [], ""
        parser = LET.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=False)
        root = LET.fromstring(xml_bytes, parser=parser)
        if root is None:
            return [], ""
    except Exception:
        return [], ""

    ctx_parts: list[str] = []
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        local = LET.QName(el).localname
        if local in ("article-title", "abstract"):
            txt = _clean_str("".join(el.itertext()))
            if txt:
                ctx_parts.append(txt[:2000])
            if len(ctx_parts) >= 4:
                break
    doc_ctx = " ".join(ctx_parts)

    tables: list[dict[str, Any]] = []
    for idx, tw in enumerate(root.iter()):
        if not isinstance(tw.tag, str) or LET.QName(tw).localname != "table-wrap":
            continue
        label = ""
        caption = ""
        for ch in tw:
            if not isinstance(ch.tag, str):
                continue
            cl = LET.QName(ch).localname
            if cl == "label":
                label = _clean_str("".join(ch.itertext()))
            elif cl == "caption":
                caption = _clean_str("".join(ch.itertext()))[:600]
        for tbl in tw.iter():
            if not isinstance(tbl.tag, str) or LET.QName(tbl).localname != "table":
                continue
            grid: list[list[str]] = []
            spans: dict[tuple[int, int], str] = {}
            r_idx = 0
            for tr in tbl.iter():
                if not isinstance(tr.tag, str) or LET.QName(tr).localname != "tr":
                    continue
                row_cells: list[str] = []
                c_idx = 0
                for cell in tr:
                    if not isinstance(cell.tag, str):
                        continue
                    cl = LET.QName(cell).localname
                    if cl not in ("td", "th"):
                        continue
                    while (r_idx, c_idx) in spans:
                        row_cells.append(spans.pop((r_idx, c_idx)))
                        c_idx += 1
                    txt = _clean_str("".join(cell.itertext()))
                    try:
                        colspan = max(1, min(20, int(cell.get("colspan", "1"))))
                    except ValueError:
                        colspan = 1
                    try:
                        rowspan = max(1, min(20, int(cell.get("rowspan", "1"))))
                    except ValueError:
                        rowspan = 1
                    for dc in range(colspan):
                        row_cells.append(txt)
                        for dr in range(1, rowspan):
                            spans[(r_idx + dr, c_idx + dc)] = txt
                    c_idx += colspan
                while (r_idx, c_idx) in spans:
                    row_cells.append(spans.pop((r_idx, c_idx)))
                    c_idx += 1
                if any(row_cells):
                    grid.append(row_cells)
                    r_idx += 1
            if len(grid) >= 2:
                max_c = max(len(r) for r in grid)
                for r in grid:
                    if len(r) < max_c:
                        r.extend([""] * (max_c - len(r)))
                tables.append({
                    "name": label or f"Table_{idx + 1}",
                    "caption": caption,
                    "doc_context": doc_ctx,
                    "rows": grid,
                })
    return tables, doc_ctx


# ---------------------------------------------------------------------------
# Sub-table block segmentation
# ---------------------------------------------------------------------------


@dataclass
class TableBlock:
    file_name: str
    sheet_name: str
    block_id: str
    context: str
    headers: list[str]
    super_headers: list[str]
    rows: list[list[Any]]
    row_offset: int  # 1-based Excel row index of first data row
    col_offset: int  # 0-based Excel col index


def _row_nonempty_count(row: list[Any]) -> int:
    return sum(1 for c in row if _clean_str(c) != "")


def _row_stats(row: list[Any]) -> tuple[int, int]:
    """Return (text_count, numeric_count)."""
    n_txt = 0
    n_num = 0
    for c in row:
        if c is None:
            continue
        f, _ = _parse_float_and_ulp(c)
        if f is not None:
            n_num += 1
        elif _clean_str(c):
            n_txt += 1
    return n_txt, n_num


def _split_sheet_into_blocks(
    file_name: str,
    sheet_name: str,
    grid: list[list[Any]],
    extra_context: str = "",
) -> list[TableBlock]:
    """Split a 2D sheet grid into rectangular table blocks (vertical + horizontal)."""
    if not grid:
        return []
    n_rows = len(grid)
    max_c = max((len(r) for r in grid), default=0)
    if max_c == 0:
        return []

    # Pad rows uniformly up to max_c (bounded by MAX_COLS)
    max_c = min(max_c, MAX_COLS)
    padded: list[list[Any]] = []
    for r in grid:
        if len(r) >= max_c:
            padded.append(r[:max_c])
        else:
            padded.append(r + [None] * (max_c - len(r)))

    # 1) Vertical segments separated by >= 2 completely empty rows (or 1 empty row before a title/header)
    v_segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    empty_run = 0
    for r_idx in range(n_rows):
        if _row_nonempty_count(padded[r_idx]) == 0:
            empty_run += 1
            if in_seg and empty_run >= 1:
                v_segments.append((seg_start, r_idx - empty_run + 1))
                in_seg = False
        else:
            empty_run = 0
            if not in_seg:
                seg_start = r_idx
                in_seg = True
    if in_seg:
        v_segments.append((seg_start, n_rows))

    # Merge tiny banner-only segments (1-2 text rows) into the following segment as its title!
    merged_v: list[tuple[int, int, list[str]]] = []
    pending_titles: list[str] = []
    for s, e in v_segments:
        seg_rows = padded[s:e]
        total_num = sum(_row_stats(r)[1] for r in seg_rows)
        if e - s <= 2 and total_num == 0:
            for r in seg_rows:
                txt = " ".join(_clean_str(c) for c in r if _clean_str(c))
                if txt:
                    pending_titles.append(txt[:200])
            continue
        merged_v.append((s, e, list(pending_titles)))
        pending_titles = []

    blocks: list[TableBlock] = []
    block_counter = 0

    for s, e, banner_titles in merged_v:
        seg = padded[s:e]
        # 2) Horizontal splits on completely empty columns inside this vertical segment
        nonempty_cols = [
            c for c in range(max_c)
            if any(_clean_str(seg[r][c]) != "" for r in range(len(seg)))
        ]
        if not nonempty_cols:
            continue

        h_ranges: list[tuple[int, int]] = []
        h_start = nonempty_cols[0]
        prev_c = nonempty_cols[0]
        for c in nonempty_cols[1:]:
            if c - prev_c > 1:
                h_ranges.append((h_start, prev_c + 1))
                h_start = c
            prev_c = c
        h_ranges.append((h_start, prev_c + 1))

        for c0, c1 in h_ranges:
            sub = [r[c0:c1] for r in seg]
            if len(sub) < 2 or (c1 - c0) < 2:
                continue

            # Find header row within top 8 rows of sub-block
            hdr_idx = _detect_block_header_row(sub)
            if hdr_idx is None:
                continue

            # Collect title/context lines above hdr_idx
            local_titles = list(banner_titles)
            super_headers = [""] * (c1 - c0)
            if hdr_idx > 0:
                # Immediately preceding row may be super-headers (merged group names like cmpd-1)
                sh_row = sub[hdr_idx - 1]
                cur_sh = ""
                nonempty_sh = [i for i, v in enumerate(sh_row) if _clean_str(v)]
                if len(nonempty_sh) == 1 and nonempty_sh[0] == 0:
                    # Single banner title row
                    local_titles.append(_clean_str(sh_row[0])[:200])
                else:
                    for ci, v in enumerate(sh_row):
                        txt = _clean_str(v)
                        if txt:
                            cur_sh = txt
                        super_headers[ci] = cur_sh
                for tr in range(max(0, hdr_idx - 1)):
                    txt = " ".join(_clean_str(c) for c in sub[tr] if _clean_str(c))
                    if txt:
                        local_titles.append(txt[:200])

            headers = [_clean_str(c) for c in sub[hdr_idx]]
            data_rows = sub[hdr_idx + 1 :]
            if not data_rows:
                continue

            block_counter += 1
            ctx = " | ".join(
                p for p in [sheet_name, *local_titles, extra_context[:400]] if p
            )
            blocks.append(
                TableBlock(
                    file_name=file_name,
                    sheet_name=sheet_name,
                    block_id=f"{sheet_name}#b{block_counter}",
                    context=ctx,
                    headers=headers,
                    super_headers=super_headers,
                    rows=data_rows,
                    row_offset=s + hdr_idx + 2,
                    col_offset=c0,
                )
            )
    return blocks


def _detect_block_header_row(sub: list[list[Any]]) -> int | None:
    """Find the primary header row in the top lines of a sub-block."""
    limit = min(len(sub) - 1, 8)
    best_i: int | None = None
    best_score = -1.0
    for i in range(limit):
        row = sub[i]
        n_txt, n_num = _row_stats(row)
        if n_txt < 1:
            continue
        # Header rows should be predominantly text (except horizontal dose headers!)
        nxt_txt, nxt_num = _row_stats(sub[i + 1])
        # Check if next row has numbers
        if nxt_num == 0 and i + 2 < len(sub):
            _, nxt2_num = _row_stats(sub[i + 2])
        else:
            nxt2_num = 0
        # Avoid picking a single-cell title banner as header when row below has >= 2 headers
        if n_txt == 1 and n_num == 0 and nxt_txt >= 2 and nxt_num == 0:
            continue
        if n_num > n_txt and not _looks_like_horizontal_dose_header(row):
            continue
        score = n_txt * 2.0 - n_num * 0.5 + (4.0 if nxt_num >= 1 else 0.0) + (1.5 if nxt2_num >= 1 else 0.0) - 0.15 * i
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def _looks_like_horizontal_dose_header(row: list[Any]) -> bool:
    """True when a row has a label in col 0 and >= 4 numeric/unit doses across remaining cols."""
    if len(row) < 5:
        return False
    first = _norm_header(row[0])
    if not first:
        return False
    doses = []
    for c in row[1:]:
        val, _ = _parse_conc_value(c)
        if val is not None and val >= 0:
            doses.append(val)
    return len(doses) >= 4


# ---------------------------------------------------------------------------
# Shared domain regexes — Detector 1 (qPCR)
# ---------------------------------------------------------------------------

_QPCR_CONTEXT_RX = re.compile(
    r"(?:\b(?:rt[- ]?q?pcr|qpcr|taqman|sybr|ddct|dct|cq|housekeeping|endogenous\s*control|"
    r"reference\s*gene|internal\s*control|mrna|transcript|relative\s*mrna|"
    r"relative\s*(?:gene\s*)?expression|fold\s*change|fold\s*induction|"
    r"gapdh|actb|beta[- ]?actin|18s|u6|rplp0|b2m|hprt1?|tbp|36b4|rpl13a|ppia|ywhaz|hmbs)\b|"
    r"2\s*\^\s*\(?\s*-\s*(?:dd|ΔΔ|∆∆|d|Δ|∆)\s*c[tq]\s*\)?|"
    r"(?:ΔΔ|∆∆|Δ|∆)\s*c[tq]|cycle\s*threshold|quantification\s*cycle)",
    re.IGNORECASE,
)

_QPCR_STRONG_CONTEXT_RX = re.compile(
    r"(?:\b(?:rt[- ]?q?pcr|qpcr|taqman|sybr|ddct|dct|cq|housekeeping|"
    r"cycle\s*threshold|quantification\s*cycle|relative\s*mrna|"
    r"mrna\s*(?:level|expression|fold|abundance)|"
    r"gapdh|actb|18s\s*rrna|rplp0|hprt1?|36b4|rpl13a)\b|"
    r"2\s*\^\s*\(?\s*-\s*(?:dd|ΔΔ|∆∆|d|Δ|∆)\s*c[tq]\s*\)?|"
    r"(?:ΔΔ|∆∆|Δ|∆)\s*c[tq])",
    re.IGNORECASE,
)

_NON_QPCR_EXCLUDE_RX = re.compile(
    r"\b(?:hounsfield|computed\s*tomography|micro[- ]?ct|ct\s*scan|ct\s*number|ct\s*value\s*\(\s*hu\s*\)|"
    r"cortical\s*thickness|circadian\s*time|clinical\s*trial|chlamydia|"
    r"tpm|fpkm|rpkm|cpm|deseq2?|edger|limma|vst|rlog|rnaseq|rna-seq|scrna|proteom|tmt|silac|"
    r"western\s*blot|immunoblot|densitometr|elisa|facs|flow\s*cytometr|mfi|od450|od600|"
    r"absorbance|luminescence|fluorescence\s*intensity|tumor\s*volume|body\s*weight|cell\s*viability|"
    r"cell\s*count|colony|migration|invasion)\b",
    re.IGNORECASE,
)

_HOUSEKEEPING_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:"
    r"gapdh|actb|b[- ]?actin|beta[- ]?actin|β[- ]?actin|18s(?:\s*rrna)?|u6(?:\s*snrna)?|"
    r"rplp0|b2m|hprt1?|tbp|36b4|rpl13a|ppia|hmbs|ywhaz|ubc|gusb|sdha|pgk1|"
    r"ref(?:erence)?(?:\s*gene|\s*c[tq])?|housekeeping(?:\s*gene|\s*c[tq])?|"
    r"internal\s*control|endogenous\s*control|hk\s*c[tq]|hk"
    r")(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_CT_MODIFIER_EXCLUDE_RX = re.compile(
    r"(?:delta|Δ|∆|\bdct\b|\bddct\b|\bdcq\b|\bddcq\b|2\s*\^|2-|fold|\bfc\b|\brq\b|"
    r"\blog\d*\b|\bln\b|\bsd\b|\bsem\b|\bstd\b|\bse\b|\bcv\b|\bvar\b|err(?:or)?|"
    r"conf(?:idence)?|status|flag|quality|score|amp(?:lification)?|baseline|"
    r"slope|eff(?:iciency)?|\br2\b|r\^2|intercept|tm\b|melt|temp|conc|copy|copies|"
    r"\bng\b|\bpg\b|\bug\b|count|norm(?:alized)?|rel(?:ative)?|diff|change|ratio|p[- ]?val|padj|fdr)",
    re.IGNORECASE,
)

_SUMMARY_ROW_RX = re.compile(
    r"^(?:mean|average|avg|median|sd|std|sem|se|stdev|var|variance|cv|min|max|sum|total|count|n|p[- ]?val(?:ue)?|padj|fdr)$",
    re.IGNORECASE,
)

_RAW_CT_EXPLICIT_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:"
    r"c[tq]\s*(?:value|mean|avg|average|target|ref|reference|gene|sample|1|2|3)?|"
    r"(?:mean|avg|average|raw|target|gene|ref|reference|housekeeping|hk)\s*c[tq]|"
    r"cycle\s*threshold|quantification\s*cycle|cp\s*value"
    r")(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_RAW_CT_UNAMBIGUOUS_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:"
    r"cq|c[tq]\s*(?:value|mean|avg|average|target|ref|reference|housekeeping|hk|gapdh|actb|18s|u6|rplp0|b2m|hprt1?|tbp|36b4)|"
    r"(?:mean|avg|average|raw|target|ref|reference|housekeeping|hk|gapdh|actb|18s|u6|rplp0|b2m|hprt1?|tbp|36b4)\s*c[tq]|"
    r"cycle\s*threshold|quantification\s*cycle"
    r")(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_DCT_RX = re.compile(
    r"(?:(?:^|[\s_\-(/:])(?:d\s*c[tq]|delta\s*c[tq]|(?:Δ|∆)\s*c[tq])(?:$|[\s_\-)/:])|"
    r"c[tq]\s*(?:\([^)]+\))?\s*-\s*c[tq])",
    re.IGNORECASE,
)

_DDCT_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:dd\s*c[tq]|delta\s*delta\s*c[tq]|(?:ΔΔ|∆∆)\s*c[tq])(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_TWO_NEG_DDCT_RX = re.compile(
    r"2\s*\^\s*\(?\s*-\s*(?:dd|ΔΔ|∆∆|delta\s*delta)\s*c[tq]\s*\)?|"
    r"2\s*-\s*(?:dd|ΔΔ|∆∆)\s*c[tq]|"
    r"2\^\(-(?:dd|ΔΔ|∆∆)c[tq]\)",
    re.IGNORECASE,
)

_TWO_NEG_DCT_RX = re.compile(
    r"2\s*\^\s*\(?\s*-\s*(?:d|Δ|∆|delta)\s*c[tq]\s*\)?|"
    r"2\s*-\s*(?:d|Δ|∆)\s*c[tq]",
    re.IGNORECASE,
)

_LOG_EXCLUDE_RX = re.compile(
    r"(?:log\s*2|log\s*10|log\s*\(|\bln\b|\blfc\b|\blogfc\b|\blog2fc\b|signed|z[- ]?score|"
    r"%\s*change|change\s*\(\s*%\s*\)|percent\s*change|residual|bias|slope|t[- ]?stat|p[- ]?val|padj|fdr|\bsd\b|\bsem\b|\bstd\b)",
    re.IGNORECASE,
)

_LINEAR_FC_RX = re.compile(
    r"(?:2\s*\^\s*\(?\s*-\s*(?:dd|ΔΔ|∆∆|d|Δ|∆)\s*c[tq]\s*\)?|"
    r"2\s*-\s*(?:dd|ΔΔ|∆∆|d|Δ|∆)\s*c[tq]|"
    r"(?:^|[\s_\-(/:])(?:fold\s*change|foldchange|fold\s*induction|relative\s*fold|"
    r"relative\s*(?:mrna\s*)?expression|relative\s*(?:mrna\s*)?(?:level|abundance|quantity|quantification)|"
    r"normalized\s*(?:mrna\s*)?expression|mrna\s*fold|fc|rq)(?:$|[\s_\-)/:]))",
    re.IGNORECASE,
)

_CONTROL_LABEL_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:"
    r"control|ctrl|ctl|con|vehicle|veh|dmso|mock|sham|untreated|untx|ut|"
    r"wt|wild[- ]?type|scramble[d]?|scr|shnc|sinc|si[- ]?nc|sh[- ]?nc|"
    r"shctrl|sictrl|sh[- ]?ctrl|si[- ]?ctrl|sh[- ]?con|si[- ]?con|"
    r"nc|empty\s*vector|vector|ev|pbs|saline|baseline|0\s*h|0\s*hr|day\s*0|d0|t0|"
    r"uninfected|healthy|normal"
    r")(?:$|[\s_\-)/:]|\d)",
    re.IGNORECASE,
)

_GROUP_COL_NAME_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:group|condition|treatment|treat|sample|arm|genotype|status|strain|timepoint|time)(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_STRATA_COL_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:gene|target|assay|primer|transcript|mirna|lncrna|batch|experiment|exp|plate|run|donor|patient|pair|cell\s*line|tissue|organ)(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_PAIR_BATCH_COL_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:batch|pair|donor|patient|subject|experiment|exp|replicate\s*pair|block|plate|run|litter)(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

_TREATMENT_SIBLING_RX = re.compile(
    r"(?:^|[\s_\-(/:])(?:treat(?:ed)?|drug|ko|kd|oe|mut(?:ant)?|sh\w+|si\w+|model|stim|tg|infected|tumor|cancer|case|high|low|dose|mg|um|nm)(?:$|[\s_\-)/:])",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Detector 1 helpers: qPCR algebraic closure, sign inversion, Jensen, bounds
# ---------------------------------------------------------------------------


def _is_raw_ct_header(h: str, super_h: str, block_ctx: str, sibling_headers: list[str]) -> tuple[bool, bool]:
    """Return (is_raw_ct, is_housekeeping_ref) for a column header."""
    full = f"{super_h} {h}".strip() if super_h else h
    if not h:
        return False, False
    if _NON_QPCR_EXCLUDE_RX.search(full) or _NON_QPCR_EXCLUDE_RX.search(block_ctx):
        return False, False
    if _CT_MODIFIER_EXCLUDE_RX.search(full):
        return False, False
    if _DCT_RX.search(full) or _DDCT_RX.search(full) or _TWO_NEG_DDCT_RX.search(full) or _TWO_NEG_DCT_RX.search(full):
        return False, False

    is_hk = bool(_HOUSEKEEPING_RX.search(full))
    if _RAW_CT_UNAMBIGUOUS_RX.search(h) or (_RAW_CT_UNAMBIGUOUS_RX.search(full) and not _LINEAR_FC_RX.search(h)):
        return True, is_hk

    # Bare "CT" or "Ct" — guard carefully against "CT = Control"
    if re.fullmatch(r"c[tq](?:\s*[_\-#]?\s*\d+)?", h.strip(), re.IGNORECASE):
        if not _QPCR_STRONG_CONTEXT_RX.search(block_ctx + " " + " ".join(sibling_headers)):
            return False, False
        # If sibling headers look like experimental groups (KO, OE, Treat) rather than Ct/dCt/FC columns, skip!
        has_qpcr_sibling = any(
            _DCT_RX.search(sh) or _DDCT_RX.search(sh) or _RAW_CT_UNAMBIGUOUS_RX.search(sh) or _HOUSEKEEPING_RX.search(sh)
            for sh in sibling_headers
            if sh != h
        )
        has_group_sibling = any(_TREATMENT_SIBLING_RX.search(sh) for sh in sibling_headers if sh != h)
        if has_group_sibling and not has_qpcr_sibling:
            return False, False
        return True, is_hk

    # Housekeeping gene name alone (e.g. "GAPDH") ONLY counts as ref Ct if another column is explicitly Ct/dCt!
    if is_hk and any(
        _RAW_CT_EXPLICIT_RX.search(sh) or _DCT_RX.search(sh) or _DDCT_RX.search(sh)
        for sh in sibling_headers
        if sh != h
    ):
        if not _LINEAR_FC_RX.search(h) and not _CT_MODIFIER_EXCLUDE_RX.search(h):
            return True, True

    return False, False


def _is_dct_header(h: str) -> bool:
    if not h:
        return False
    if _DDCT_RX.search(h) or _TWO_NEG_DDCT_RX.search(h) or _TWO_NEG_DCT_RX.search(h):
        return False
    if re.search(r"\b(?:sd|sem|std|se|cv|p[- ]?val|padj|fdr)\b", h, re.IGNORECASE):
        return False
    return bool(_DCT_RX.search(h))


def _is_ddct_header(h: str) -> bool:
    if not h:
        return False
    if _TWO_NEG_DDCT_RX.search(h) or _TWO_NEG_DCT_RX.search(h):
        return False
    if re.search(r"\b(?:sd|sem|std|se|cv|p[- ]?val|padj|fdr)\b", h, re.IGNORECASE):
        return False
    return bool(_DDCT_RX.search(h))


def _is_linear_fc_header(h: str, super_h: str = "") -> tuple[bool, bool]:
    """Return (is_linear_fc, is_explicit_2_neg_ddct)."""
    full = f"{super_h} {h}".strip() if super_h else h
    if not h:
        return False, False
    if _LOG_EXCLUDE_RX.search(full):
        return False, False
    if _TWO_NEG_DDCT_RX.search(h) or _TWO_NEG_DCT_RX.search(h):
        return True, True
    if _DCT_RX.search(h) or _DDCT_RX.search(h):
        return False, False
    if _LINEAR_FC_RX.search(h):
        return True, False
    return False, False


def _extract_col_floats(rows: list[list[Any]], col_idx: int, *, skip_summary_rows: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row_indices, values, half_ulps) for finite numeric cells in col_idx."""
    idxs: list[int] = []
    vals: list[float] = []
    ulps: list[float] = []
    for r_i, row in enumerate(rows):
        if col_idx >= len(row):
            continue
        if skip_summary_rows and col_idx > 0 and row:
            row_lbl = _clean_str(row[0])
            if row_lbl and _SUMMARY_ROW_RX.fullmatch(row_lbl):
                continue
        f, u = _parse_float_and_ulp(row[col_idx], allow_percent=False)
        if f is not None:
            idxs.append(r_i)
            vals.append(f)
            ulps.append(u)
    return (
        np.asarray(idxs, dtype=np.int64),
        np.asarray(vals, dtype=np.float64),
        np.asarray(ulps, dtype=np.float64),
    )


def _fit_best_livak_pfaffl(
    x_dct: np.ndarray,
    z_log2fc: np.ndarray,
    fc_obs: np.ndarray,
    ulp_x: np.ndarray,
    ulp_fc: np.ndarray,
    *,
    ct_tar: np.ndarray | None = None,
    ct_ref: np.ndarray | None = None,
    allow_reversed_sign: bool = False,
) -> dict[str, Any]:
    """Evaluate Livak (E=2), single-E Pfaffl [1.70, 2.20], and 2-E Pfaffl [1.70, 2.20].

    Returns the best-fitting valid model (minimizing violation count, tie-break RSS).
    """
    n = len(z_log2fc)
    b_lo = math.log2(1.70)  # ~0.76553
    b_hi = math.log2(2.20)  # ~1.13750

    candidates: list[dict[str, Any]] = []

    def _eval_pred(name: str, z_hat: np.ndarray, n_params: int, params: dict[str, float]) -> dict[str, Any]:
        resid = z_log2fc - z_hat
        rss = float(np.sum(resid * resid))
        fc_hat = np.power(2.0, np.clip(z_hat, -100.0, 100.0))
        # Row-level violation: > max(20% relative, 3 ULP propagated)
        full_ulp_fc = 2.0 * ulp_fc
        full_ulp_x = 2.0 * ulp_x
        ulp_tol = 3.0 * (full_ulp_fc + np.abs(fc_hat) * math.log(2.0) * full_ulp_x)
        rel_tol = 0.20 * np.maximum(np.abs(fc_obs), np.abs(fc_hat))
        diff = np.abs(fc_obs - fc_hat)
        viol_mask = diff > np.maximum(rel_tol, ulp_tol)
        n_viol = int(np.sum(viol_mask))
        return {
            "model": name,
            "n_params": n_params,
            "params": params,
            "z_hat": z_hat,
            "fc_hat": fc_hat,
            "resid": resid,
            "rss": rss,
            "n_viol": n_viol,
            "viol_mask": viol_mask,
        }

    signs = (-1.0, 1.0) if allow_reversed_sign else (-1.0,)

    for sgn in signs:
        # 1) Exact Livak (E = 2.0, slope = sgn * 1.0)
        for mode, c0 in (
            ("ols", float(np.mean(z_log2fc - sgn * x_dct))),
            ("median", float(np.median(z_log2fc - sgn * x_dct))),
        ):
            z_hat = sgn * x_dct + c0
            candidates.append(
                _eval_pred(
                    f"livak_E2_{'rev_' if sgn > 0 else ''}{mode}",
                    z_hat,
                    1,
                    {"E": 2.0, "sign": sgn, "c0": c0},
                )
            )

        # 2) Single-efficiency Pfaffl: E in [1.70, 2.20]
        # OLS bounded slope
        xm = float(np.mean(x_dct))
        zm = float(np.mean(z_log2fc))
        dx = x_dct - xm
        var_x = float(np.dot(dx, dx))
        if var_x > 1e-12:
            raw_slope = float(np.dot(dx, z_log2fc - zm) / var_x)
        else:
            raw_slope = sgn * 1.0
        lo_s, hi_s = (b_lo, b_hi) if sgn > 0 else (-b_hi, -b_lo)
        slope_clamped = float(np.clip(raw_slope, lo_s, hi_s))
        c0_ols = zm - slope_clamped * xm
        candidates.append(
            _eval_pred(
                f"pfaffl_1E_{'rev_' if sgn > 0 else ''}ols",
                slope_clamped * x_dct + c0_ols,
                2,
                {"E": float(2.0 ** abs(slope_clamped)), "slope": slope_clamped, "c0": c0_ols},
            )
        )
        # Robust grid search over E in [1.70, 2.20] with median intercept (immune to outlier rows)
        best_rob = None
        for e_cand in np.linspace(1.70, 2.20, 21):
            sl = sgn * math.log2(float(e_cand))
            c0_med = float(np.median(z_log2fc - sl * x_dct))
            ev = _eval_pred(
                f"pfaffl_1E_{'rev_' if sgn > 0 else ''}robust",
                sl * x_dct + c0_med,
                2,
                {"E": float(e_cand), "slope": sl, "c0": c0_med},
            )
            if best_rob is None or (ev["n_viol"], ev["rss"]) < (best_rob["n_viol"], best_rob["rss"]):
                best_rob = ev
        if best_rob is not None:
            candidates.append(best_rob)

    # 3) Two-efficiency Pfaffl when raw target & ref Ct are available:
    #    log2(FC) = -log2(E_tar) * Ct_tar + log2(E_ref) * Ct_ref + c0
    if ct_tar is not None and ct_ref is not None and n >= 4:
        A = np.column_stack([ct_tar, ct_ref, np.ones(n, dtype=np.float64)])
        lb = np.array([-b_hi, b_lo, -np.inf], dtype=np.float64)
        ub = np.array([-b_lo, b_hi, np.inf], dtype=np.float64)
        try:
            res = optimize.lsq_linear(A, z_log2fc, bounds=(lb, ub))
            if res.success and np.all(np.isfinite(res.x)):
                z_hat = A @ res.x
                candidates.append(
                    _eval_pred(
                        "pfaffl_2E_ols",
                        z_hat,
                        3,
                        {
                            "E_tar": float(2.0 ** (-res.x[0])),
                            "E_ref": float(2.0 ** res.x[1]),
                            "c0": float(res.x[2]),
                        },
                    )
                )
        except Exception:
            pass

    candidates.sort(key=lambda d: (d["n_viol"], d["rss"]))
    return candidates[0]


def _compute_qpcr_f_test(
    resid: np.ndarray,
    n_params: int,
    ulp_x: np.ndarray,
    ulp_fc: np.ndarray,
    fc_obs: np.ndarray,
) -> tuple[float, float]:
    """Residual F-test comparing observed RSS against generous rounding/tolerance null variance."""
    n = len(resid)
    df1 = max(1, n - n_params)
    df2 = max(n, 20)
    # Null std in log2(FC) space: 0.05-cycle baseline (~3.5% CV) + propagated display ULP
    sigma_x_sq = ((2.0 * ulp_x) ** 2) / 12.0
    sigma_fc_sq = ((2.0 * ulp_fc) / (np.maximum(np.abs(fc_obs), 1e-12) * math.log(2.0))) ** 2 / 12.0
    sigma0_sq = float(np.mean(0.05**2 + sigma_x_sq + sigma_fc_sq))
    mse = float(np.sum(resid * resid)) / df1
    f_stat = mse / max(sigma0_sq, 1e-12)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return f_stat, p_val


def _check_qpcr_block(block: TableBlock) -> list[dict[str, Any]]:
    """Run all qPCR checks on a single TableBlock."""
    hits: list[dict[str, Any]] = []
    headers = block.headers
    super_headers = block.super_headers
    rows = block.rows
    if len(rows) < 2 or len(headers) < 2:
        return hits

    block_ctx = f"{block.context} | {' '.join(headers)} | {' '.join(super_headers)}"
    if _NON_QPCR_EXCLUDE_RX.search(block.context):
        return hits

    # Classify columns
    target_ct_cols: list[int] = []
    ref_ct_cols: list[int] = []
    dct_cols: list[int] = []
    ddct_cols: list[int] = []
    fc_cols: list[tuple[int, bool]] = []  # (col_idx, is_explicit_2_neg_ddct)
    strata_cols: list[int] = []
    group_cols: list[int] = []
    pair_batch_cols: list[int] = []

    has_pval_col = any(
        re.search(r"\b(?:p[-_.]?val(?:ue)?|padj|fdr|q[-_.]?val)\b", h, re.IGNORECASE)
        for h in headers
    )

    for ci, h in enumerate(headers):
        sh = super_headers[ci] if ci < len(super_headers) else ""
        is_ct, is_hk = _is_raw_ct_header(h, sh, block_ctx, headers)
        if is_ct:
            if is_hk:
                ref_ct_cols.append(ci)
            else:
                target_ct_cols.append(ci)
            continue
        if _is_ddct_header(h):
            ddct_cols.append(ci)
            continue
        if _is_dct_header(h):
            dct_cols.append(ci)
            continue
        is_fc, is_explicit_2ddct = _is_linear_fc_header(h, sh)
        if is_fc:
            fc_cols.append((ci, is_explicit_2ddct))
            continue
        if _PAIR_BATCH_COL_RX.search(h):
            pair_batch_cols.append(ci)
        if _STRATA_COL_RX.search(h):
            strata_cols.append(ci)
        if _GROUP_COL_NAME_RX.search(h):
            group_cols.append(ci)

    # ------------------------------------------------------------------
    # Sub-check 1C-i: Physically impossible raw Ct not in [4, 45]
    # ------------------------------------------------------------------
    for ci in target_ct_cols + ref_ct_cols:
        r_idxs, vals, _ = _extract_col_floats(rows, ci)
        if len(vals) < 2:
            continue
        # Guard against misclassified non-Ct columns: if bare "CT" and all values < 4 (like fold changes around 1)
        h_clean = headers[ci].strip()
        if re.fullmatch(r"c[tq](?:\s*[_\-#]?\s*\d+)?", h_clean, re.IGNORECASE):
            # If values look like fold changes around 0.5..3 and no values are in normal Ct range [10, 42], skip!
            if not np.any((vals >= 10.0) & (vals <= 45.0)) and np.all((vals > 0.0) & (vals < 10.0)):
                continue
        # Exact 0.0 can be an "Undetermined" placeholder in some qPCR machine exports when other values are 15..40;
        # flag strictly negative (<0), (0, 4), or > 45 unconditionally!
        bad_mask = (vals < 0.0) | ((vals > 0.0) & (vals < 4.0)) | (vals > 45.0)
        # Also flag exact 0.0 if there are no high-Ct (>32) values suggesting dropout
        zero_mask = vals == 0.0
        if np.any(zero_mask) and not np.any(vals >= 32.0):
            bad_mask = bad_mask | zero_mask
        if np.any(bad_mask):
            bad_vals = [float(v) for v in vals[bad_mask][:8]]
            bad_rows = [int(block.row_offset + r_idxs[k]) for k in np.where(bad_mask)[0][:8]]
            hits.append(
                _make_hit(
                    rule=QPCR_RULE,
                    file_name=block.file_name,
                    score=0.94,
                    summary=(
                        f"Impossible raw Ct/Cq value(s) outside [4, 45] in {block.sheet_name} "
                        f"column '{headers[ci]}': {bad_vals[:4]}"
                    ),
                    evidence={
                        "subtype": "impossible_raw_ct_range",
                        "sheet": block.sheet_name,
                        "block": block.block_id,
                        "column": headers[ci],
                        "n_total": int(len(vals)),
                        "n_impossible": int(np.sum(bad_mask)),
                        "impossible_values": bad_vals,
                        "impossible_rows": bad_rows,
                        "valid_range": [4.0, 45.0],
                    },
                )
            )

    # ------------------------------------------------------------------
    # Sub-check 1C-ii: Negative values in explicitly linear Fold Change / 2^-ddCt
    # ------------------------------------------------------------------
    has_qpcr_ctx = bool(
        _QPCR_STRONG_CONTEXT_RX.search(block_ctx)
        or target_ct_cols
        or ref_ct_cols
        or dct_cols
        or ddct_cols
    )
    for ci, is_explicit_2ddct in fc_cols:
        r_idxs, vals, _ = _extract_col_floats(rows, ci)
        if len(vals) < 2:
            continue
        neg_mask = vals < -1e-9
        if not np.any(neg_mask):
            continue
        if not is_explicit_2ddct:
            # Must be in qPCR context (not an RNA-seq DEG table where 'Fold Change' is mislabeled log2FC or IPA signed FC)
            if not has_qpcr_ctx:
                continue
            if has_pval_col and len(vals) >= 20:
                continue
            # Exclude IPA signed linear fold change (values strictly <= -1 or >= +1, empty (-1, 1) gap)
            in_unit_gap = int(np.sum((vals > -0.999) & (vals < 0.999)))
            if in_unit_gap == 0 and np.all(np.abs(vals) >= 0.999):
                continue
        bad_vals = [float(v) for v in vals[neg_mask][:8]]
        bad_rows = [int(block.row_offset + r_idxs[k]) for k in np.where(neg_mask)[0][:8]]
        hits.append(
            _make_hit(
                rule=QPCR_RULE,
                file_name=block.file_name,
                score=0.95 if is_explicit_2ddct else 0.91,
                summary=(
                    f"Negative value(s) in linear qPCR fold-change column '{headers[ci]}' "
                    f"({block.sheet_name}): {bad_vals[:4]}"
                ),
                evidence={
                    "subtype": "negative_linear_fold_change",
                    "sheet": block.sheet_name,
                    "block": block.block_id,
                    "column": headers[ci],
                    "explicit_2_neg_ddct": is_explicit_2ddct,
                    "n_total": int(len(vals)),
                    "n_negative": int(np.sum(neg_mask)),
                    "negative_values": bad_vals,
                    "negative_rows": bad_rows,
                },
            )
        )

    # ------------------------------------------------------------------
    # Sub-check 1A: Livak / Pfaffl Exact Algebraic Closure & Sign Inversion
    # ------------------------------------------------------------------
    # Build row strata (by gene/target/batch column if present so multi-gene tables don't mix calibrators)
    row_strata: dict[str, list[int]] = defaultdict(list)
    strat_col = strata_cols[0] if strata_cols else None
    if strat_col is not None:
        for r_i, row in enumerate(rows):
            lbl = _clean_str(row[strat_col]) if strat_col < len(row) else ""
            row_strata[lbl or "_default"].append(r_i)
        # If every row has a unique label (e.g. Sample_1..Sample_12), do NOT stratify!
        if len(row_strata) > max(1, len(rows) // 3):
            row_strata = {"_all": list(range(len(rows)))}
    else:
        row_strata = {"_all": list(range(len(rows)))}

    def _subset_aligned(col_indices: list[int], allowed_rows: list[int]) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
        kept_rows: list[int] = []
        col_vals: list[list[float]] = [[] for _ in col_indices]
        col_ulps: list[list[float]] = [[] for _ in col_indices]
        for r_i in allowed_rows:
            row = rows[r_i]
            parsed = []
            ok = True
            for ci in col_indices:
                if ci >= len(row):
                    ok = False
                    break
                f, u = _parse_float_and_ulp(row[ci], allow_percent=False)
                if f is None:
                    ok = False
                    break
                parsed.append((f, u))
            if ok:
                kept_rows.append(r_i)
                for k, (f, u) in enumerate(parsed):
                    col_vals[k].append(f)
                    col_ulps[k].append(u)
        return (
            kept_rows,
            [np.asarray(v, dtype=np.float64) for v in col_vals],
            [np.asarray(u, dtype=np.float64) for u in col_ulps],
        )

    # 1A-i: Direct dCt subtraction check (Target Ct, Ref Ct, dCt)
    if target_ct_cols and ref_ct_cols and dct_cols:
        tar_ci = target_ct_cols[0]
        ref_ci = ref_ct_cols[0]
        dct_ci = dct_cols[0]
        kept, arrays, ulps = _subset_aligned([tar_ci, ref_ci, dct_ci], list(range(len(rows))))
        if len(kept) >= 4:
            ct_t, ct_r, dct_obs = arrays
            u_t, u_r, u_d = ulps
            diff_pos = ct_t - ct_r
            diff_neg = ct_r - ct_t
            best_orient = None
            for label_o, pred in (("Ct_tar - Ct_ref", diff_pos), ("Ct_ref - Ct_tar", diff_neg)):
                err = np.abs(dct_obs - pred)
                ulp_tol = 3.0 * (2.0 * (u_t + u_r + u_d))
                tol = np.maximum(np.maximum(0.20 * np.abs(pred), 0.30), ulp_tol)
                viol = err > tol
                rss = float(np.sum((dct_obs - pred) ** 2))
                cand = (int(np.sum(viol)), rss, label_o, pred, viol)
                if best_orient is None or (cand[0], cand[1]) < (best_orient[0], best_orient[1]):
                    best_orient = cand
            assert best_orient is not None
            n_viol, rss, label_o, pred, viol = best_orient
            n_tot = len(kept)
            if n_viol >= 4 and (n_viol / n_tot) >= 0.25:
                sigma0_sq = float(np.mean(0.05**2 + ((2.0 * (u_t + u_r + u_d)) ** 2) / 12.0))
                df1 = max(1, n_tot)
                df2 = max(n_tot, 20)
                f_stat = (rss / df1) / max(sigma0_sq, 1e-12)
                p_val = float(stats.f.sf(f_stat, df1, df2))
                if p_val < 1e-6:
                    hits.append(
                        _make_hit(
                            rule=QPCR_RULE,
                            file_name=block.file_name,
                            score=0.95,
                            summary=(
                                f"qPCR dCt subtraction breach in {block.sheet_name}: "
                                f"{n_viol}/{n_tot} rows deviate from {label_o} (F={f_stat:.1f}, p={p_val:.2e})"
                            ),
                            evidence={
                                "subtype": "dct_subtraction_breach",
                                "sheet": block.sheet_name,
                                "block": block.block_id,
                                "target_ct_col": headers[tar_ci],
                                "ref_ct_col": headers[ref_ci],
                                "dct_col": headers[dct_ci],
                                "best_orientation": label_o,
                                "n_rows": n_tot,
                                "n_violations": n_viol,
                                "violation_fraction": n_viol / n_tot,
                                "f_stat": f_stat,
                                "p_value": p_val,
                                "max_abs_error": float(np.max(np.abs(dct_obs - pred))),
                            },
                        )
                    )

    # 1A-ii: Livak / Pfaffl FC closure & Sign Inversion
    if fc_cols and (dct_cols or ddct_cols or (target_ct_cols and ref_ct_cols)):
        fc_ci, _ = fc_cols[0]
        # Prefer checking directly from raw Target Ct & Ref Ct when both exist, else dCt, else ddCt
        for stratum_name, stratum_rows in row_strata.items():
            if len(stratum_rows) < 4:
                continue

            ct_tar_arr: np.ndarray | None = None
            ct_ref_arr: np.ndarray | None = None
            orientation_verified = False
            x_label = ""

            if target_ct_cols and ref_ct_cols:
                tar_ci = target_ct_cols[0]
                ref_ci = ref_ct_cols[0]
                kept, arrays, ulps = _subset_aligned([tar_ci, ref_ci, fc_ci], stratum_rows)
                if len(kept) < 4:
                    continue
                ct_t, ct_r, fc_raw = arrays
                u_t, u_r, u_fc = ulps
                pos_mask = fc_raw > 0.0
                if int(np.sum(pos_mask)) < 4:
                    continue
                ct_tar_arr = ct_t[pos_mask]
                ct_ref_arr = ct_r[pos_mask]
                x_dct = ct_tar_arr - ct_ref_arr
                u_x = u_t[pos_mask] + u_r[pos_mask]
                fc_obs = fc_raw[pos_mask]
                u_fc_obs = u_fc[pos_mask]
                orientation_verified = True
                x_label = f"{headers[tar_ci]} - {headers[ref_ci]}"
            elif dct_cols:
                dct_ci = dct_cols[0]
                kept, arrays, ulps = _subset_aligned([dct_ci, fc_ci], stratum_rows)
                if len(kept) < 4:
                    continue
                x_raw, fc_raw = arrays
                u_x_raw, u_fc = ulps
                pos_mask = fc_raw > 0.0
                if int(np.sum(pos_mask)) < 4:
                    continue
                x_dct = x_raw[pos_mask]
                u_x = u_x_raw[pos_mask]
                fc_obs = fc_raw[pos_mask]
                u_fc_obs = u_fc[pos_mask]
                # Check if header explicitly declares Ct_target - Ct_ref orientation
                orientation_verified = bool(
                    re.search(r"c[tq].*(?:tar|gene|goi).*-.*c[tq].*(?:ref|hk|gapdh|actb|18s)", headers[dct_ci], re.IGNORECASE)
                )
                x_label = headers[dct_ci]
            else:
                ddct_ci = ddct_cols[0]
                kept, arrays, ulps = _subset_aligned([ddct_ci, fc_ci], stratum_rows)
                if len(kept) < 4:
                    continue
                x_raw, fc_raw = arrays
                u_x_raw, u_fc = ulps
                pos_mask = fc_raw > 0.0
                if int(np.sum(pos_mask)) < 4:
                    continue
                x_dct = x_raw[pos_mask]
                u_x = u_x_raw[pos_mask]
                fc_obs = fc_raw[pos_mask]
                u_fc_obs = u_fc[pos_mask]
                orientation_verified = False
                x_label = headers[ddct_ci]

            n_pts = len(fc_obs)
            z_log2fc = np.log2(fc_obs)

            # Check Sign Inversion first (beta_hat > +0.5 and R^2 > 0.85 when dCt = Ct_tar - Ct_ref)
            if orientation_verified and float(np.std(x_dct)) > 0.05 and float(np.ptp(z_log2fc)) >= 0.25:
                xm = float(np.mean(x_dct))
                zm = float(np.mean(z_log2fc))
                dx = x_dct - xm
                dz = z_log2fc - zm
                var_x = float(np.dot(dx, dx))
                var_z = float(np.dot(dz, dz))
                if var_x > 1e-12 and var_z > 1e-12:
                    beta_hat = float(np.dot(dx, dz) / var_x)
                    r_val = float(np.dot(dx, dz) / math.sqrt(var_x * var_z))
                    r2 = r_val * r_val
                    if beta_hat > 0.5 and r2 > 0.85:
                        hits.append(
                            _make_hit(
                                rule=QPCR_RULE,
                                file_name=block.file_name,
                                score=0.97,
                                summary=(
                                    f"qPCR 2^(+ddCt) sign inversion in {block.sheet_name} "
                                    f"({stratum_name}): slope(log2FC vs dCt) = +{beta_hat:.3f} (R^2 = {r2:.4f})"
                                ),
                                evidence={
                                    "subtype": "ddct_sign_inversion",
                                    "sheet": block.sheet_name,
                                    "block": block.block_id,
                                    "stratum": stratum_name,
                                    "x_source": x_label,
                                    "fc_col": headers[fc_ci],
                                    "n_rows": n_pts,
                                    "slope_beta_hat": beta_hat,
                                    "r_squared": r2,
                                    "expected_slope_range": [-1.1375, -0.7655],
                                },
                            )
                        )
                        continue

            # Check Livak / Pfaffl Algebraic Breach
            best = _fit_best_livak_pfaffl(
                x_dct,
                z_log2fc,
                fc_obs,
                u_x,
                u_fc_obs,
                ct_tar=ct_tar_arr,
                ct_ref=ct_ref_arr,
                allow_reversed_sign=not orientation_verified,
            )
            n_viol = best["n_viol"]
            if n_viol >= 4 and (n_viol / n_pts) >= 0.25:
                f_stat, p_val = _compute_qpcr_f_test(
                    best["resid"], best["n_params"], u_x, u_fc_obs, fc_obs
                )
                if p_val < 1e-6:
                    rel_errs = np.abs(fc_obs - best["fc_hat"]) / np.maximum(np.abs(best["fc_hat"]), 1e-12)
                    hits.append(
                        _make_hit(
                            rule=QPCR_RULE,
                            file_name=block.file_name,
                            score=min(0.98, 0.86 + 0.12 * (n_viol / n_pts)),
                            summary=(
                                f"qPCR Livak/Pfaffl algebraic breach in {block.sheet_name} ({stratum_name}): "
                                f"{n_viol}/{n_pts} replicates deviate >20% from best-fit {best['model']} "
                                f"(F={f_stat:.1f}, p={p_val:.2e})"
                            ),
                            evidence={
                                "subtype": "livak_pfaffl_algebraic_breach",
                                "sheet": block.sheet_name,
                                "block": block.block_id,
                                "stratum": stratum_name,
                                "x_source": x_label,
                                "fc_col": headers[fc_ci],
                                "best_model": best["model"],
                                "best_params": best["params"],
                                "n_rows": n_pts,
                                "n_violations": n_viol,
                                "violation_fraction": n_viol / n_pts,
                                "max_relative_error": float(np.max(rel_errs)),
                                "median_relative_error": float(np.median(rel_errs)),
                                "f_stat": f_stat,
                                "p_value": p_val,
                            },
                        )
                    )

    # ------------------------------------------------------------------
    # Sub-check 1B: Jensen's Inequality Control Normalization Law
    # ------------------------------------------------------------------
    hits.extend(_check_jensen_control_normalization(block, fc_cols, group_cols, pair_batch_cols, has_qpcr_ctx))
    return hits


def _eval_jensen_replicates(
    vals: np.ndarray,
    ulps: np.ndarray,
    *,
    is_pct_hint: bool,
) -> dict[str, Any] | None:
    """Evaluate Jensen's inequality control normalization on positive replicates (n>=3, s>0).

    Returns violation dict if neither mean, nor GM, nor median is within max(8%, 2*ulp/S) of S in {1, 100}.
    Returns None if compliant or outside plausible normalization neighborhoods.
    """
    if len(vals) < 3:
        return None
    if np.any(vals <= 0.0):
        return None
    y_mean = float(np.mean(vals))
    y_std = float(np.std(vals, ddof=1))
    if y_std <= 1e-9 * max(abs(y_mean), 1.0):
        return None
    y_gm = float(np.exp(np.mean(np.log(vals))))
    y_med = float(np.median(vals))

    # Determine plausible normalization scale S in {1, 100}.
    # Only test S = 100 when the table/header explicitly indicates percentage/100-scale!
    cand_scales: list[float] = []
    if 0.20 <= y_med <= 4.0 and not is_pct_hint:
        cand_scales.append(1.0)
    if is_pct_hint and 20.0 <= y_med <= 400.0:
        cand_scales.append(100.0)
    if not cand_scales:
        return None

    max_u = float(np.max(ulps)) if len(ulps) else 0.0
    best_s = cand_scales[0]
    best_min_dev = float("inf")
    best_devs: tuple[float, float, float] = (0.0, 0.0, 0.0)

    for S in cand_scales:
        d_mean = abs(y_mean - S) / S
        d_gm = abs(y_gm - S) / S
        d_med = abs(y_med - S) / S
        mdev = min(d_mean, d_gm, d_med)
        eps = max(0.08, 2.0 * max_u / S)
        if mdev <= eps:
            return None  # Compliant with at least one valid normalization!
        if mdev < best_min_dev:
            best_min_dev = mdev
            best_s = S
            best_devs = (d_mean, d_gm, d_med)

    return {
        "scale": best_s,
        "n": int(len(vals)),
        "mean": y_mean,
        "geometric_mean": y_gm,
        "median": y_med,
        "sd": y_std,
        "dev_mean": best_devs[0],
        "dev_gm": best_devs[1],
        "dev_median": best_devs[2],
        "min_deviation": best_min_dev,
        "values_sample": [float(v) for v in vals[:10]],
    }


def _group_is_compliant_with_scale(vals: np.ndarray, S: float) -> bool:
    if len(vals) < 2 or np.any(vals <= 0.0):
        return False
    y_mean = float(np.mean(vals))
    y_gm = float(np.exp(np.mean(np.log(vals))))
    y_med = float(np.median(vals))
    return min(abs(y_mean - S), abs(y_gm - S), abs(y_med - S)) / S <= 0.08


def _check_jensen_control_normalization(
    block: TableBlock,
    fc_cols: list[tuple[int, bool]],
    group_cols: list[int],
    pair_batch_cols: list[int],
    has_qpcr_ctx: bool,
) -> list[dict[str, Any]]:
    """Check Jensen's Inequality Control Normalization Law on qPCR fold-change blocks."""
    hits: list[dict[str, Any]] = []
    block_ctx = f"{block.context} | {' '.join(block.headers)} | {' '.join(block.super_headers)}"

    # Strict context gate: MUST be qPCR linear fold change (never 2^-dCt uncalibrated, never log2/ln, never proteomics/ELISA)
    if _NON_QPCR_EXCLUDE_RX.search(block_ctx) or _LOG_EXCLUDE_RX.search(block.context):
        return hits
    if _TWO_NEG_DCT_RX.search(block_ctx) and not _TWO_NEG_DDCT_RX.search(block_ctx):
        # 2^-dCt is normalized to housekeeping only, NOT to control = 1
        return hits
    has_fc_cue = bool(
        _LINEAR_FC_RX.search(block_ctx) or fc_cols
    )
    if not (has_qpcr_ctx and has_fc_cue):
        return hits

    # Case 1: Long-format table with Group column + linear FC column (e.g., Group | Fold Change)
    if group_cols and fc_cols:
        g_ci = group_cols[0]
        fc_ci, _ = fc_cols[0]
        fc_hdr = f"{block.super_headers[fc_ci] if fc_ci < len(block.super_headers) else ''} {block.headers[fc_ci]}"
        if _LOG_EXCLUDE_RX.search(fc_hdr) or (_TWO_NEG_DCT_RX.search(fc_hdr) and not _TWO_NEG_DDCT_RX.search(fc_hdr)):
            return hits
        is_pct = bool(re.search(r"%|percent", fc_hdr + " " + block.context, re.IGNORECASE))

        by_group: dict[str, tuple[list[float], list[float], list[int]]] = defaultdict(lambda: ([], [], []))
        for r_i, row in enumerate(block.rows):
            if g_ci >= len(row) or fc_ci >= len(row):
                continue
            g_lbl = _clean_str(row[g_ci])
            if not g_lbl:
                continue
            f, u = _parse_float_and_ulp(row[fc_ci], allow_percent=True)
            if f is not None:
                by_group[g_lbl][0].append(f)
                by_group[g_lbl][1].append(u)
                by_group[g_lbl][2].append(r_i)

        # Skip if any non-positive values exist in the FC column (could be log-transformed)
        all_fc = [v for vs, _, _ in by_group.values() for v in vs]
        if any(v <= 0.0 for v in all_fc):
            return hits

        ctrl_groups = [g for g in by_group if _CONTROL_LABEL_RX.search(g)]
        for cg in ctrl_groups:
            vals_list, ulps_list, r_idxs = by_group[cg]
            vals = np.asarray(vals_list, dtype=np.float64)
            ulps = np.asarray(ulps_list, dtype=np.float64)

            # Skip ratio-paired multi-batch tables where each batch normalizes its own control to S
            if pair_batch_cols:
                pb_ci = pair_batch_cols[0]
                batch_map: dict[str, list[float]] = defaultdict(list)
                for r_i, v in zip(r_idxs, vals_list):
                    b_lbl = _clean_str(block.rows[r_i][pb_ci]) if pb_ci < len(block.rows[r_i]) else ""
                    batch_map[b_lbl].append(v)
                if len(batch_map) >= 2:
                    if all(
                        any(abs(float(np.mean(bv)) - s) / s <= 0.08 for s in (1.0, 100.0))
                        for bv in batch_map.values()
                        if bv
                    ):
                        continue

            viol = _eval_jensen_replicates(vals, ulps, is_pct_hint=is_pct)
            if viol is None:
                continue
            # Sibling calibrator guard: if ANY other group in this block is normalized to the same scale S, skip!
            S = viol["scale"]
            if any(
                og != cg and _group_is_compliant_with_scale(np.asarray(by_group[og][0], dtype=np.float64), S)
                for og in by_group
            ):
                continue
            # Single-replicate exact-S normalization guard (e.g. Rep1 = 1.0 exactly used as calibrator)
            if int(np.sum(np.abs(vals - S) <= 1e-9)) == 1 and len(vals) <= 6:
                continue
            hits.append(
                _make_hit(
                    rule=QPCR_RULE,
                    file_name=block.file_name,
                    score=min(0.95, 0.84 + 0.5 * min(0.22, viol["min_deviation"])),
                    summary=(
                        f"Jensen control normalization violation in {block.sheet_name} group '{cg}' "
                        f"(scale={S:g}): mean={viol['mean']:.3f}, GM={viol['geometric_mean']:.3f}, "
                        f"median={viol['median']:.3f} (all >8% from {S:g})"
                    ),
                    evidence={
                        "subtype": "jensen_control_normalization_violation",
                        "sheet": block.sheet_name,
                        "block": block.block_id,
                        "control_label": cg,
                        "fc_column": block.headers[fc_ci],
                        **viol,
                    },
                )
            )
        return hits

    # Case 2: Wide-format qPCR Prism-style sheet (columns are groups: e.g. Control | Drug A | Drug B)
    # Require that the block title/context explicitly states fold change / relative expression / 2^-ddCt
    if not _LINEAR_FC_RX.search(block.context):
        return hits
    is_pct = bool(re.search(r"%|percent", block.context, re.IGNORECASE))
    # Skip if first column looks like Batch/Donor/Patient and controls are ratio-paired
    has_batch_row_col = bool(pair_batch_cols)

    col_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ci, h in enumerate(block.headers):
        sh = block.super_headers[ci] if ci < len(block.super_headers) else ""
        full_h = f"{sh} {h}".strip() if sh else h
        if _LOG_EXCLUDE_RX.search(full_h) or _CT_MODIFIER_EXCLUDE_RX.search(h) or _RAW_CT_UNAMBIGUOUS_RX.search(h):
            continue
        _, vals, ulps = _extract_col_floats(block.rows, ci)
        if len(vals) >= 3 and not np.any(vals <= 0.0):
            col_data[ci] = (vals, ulps)

    if len(col_data) < 2:
        return hits

    ctrl_cols = [
        ci for ci in col_data
        if _CONTROL_LABEL_RX.search(block.headers[ci])
        and not _TREATMENT_SIBLING_RX.search(block.headers[ci])
    ]
    for ci in ctrl_cols:
        vals, ulps = col_data[ci]
        if has_batch_row_col and np.all(np.abs(vals - 1.0) <= 0.08):
            continue
        viol = _eval_jensen_replicates(vals, ulps, is_pct_hint=is_pct)
        if viol is None:
            continue
        S = viol["scale"]
        # Sibling calibrator guard: if ANY sibling in the same block (or super-header sub-group)
        # is normalized to S (or to 1.0 when this column sits far away), that sibling is the calibrator!
        if any(
            oci != ci and (_group_is_compliant_with_scale(col_data[oci][0], S) or _group_is_compliant_with_scale(col_data[oci][0], 1.0))
            for oci in col_data
        ):
            continue
        if int(np.sum(np.abs(vals - S) <= 1e-9)) == 1 and len(vals) <= 6:
            continue
        hits.append(
            _make_hit(
                rule=QPCR_RULE,
                file_name=block.file_name,
                score=min(0.95, 0.84 + 0.5 * min(0.22, viol["min_deviation"])),
                summary=(
                    f"Jensen control normalization violation in {block.sheet_name} column '{block.headers[ci]}' "
                    f"(scale={S:g}): mean={viol['mean']:.3f}, GM={viol['geometric_mean']:.3f}, "
                    f"median={viol['median']:.3f} (all >8% from {S:g})"
                ),
                evidence={
                    "subtype": "jensen_control_normalization_violation",
                    "sheet": block.sheet_name,
                    "block": block.block_id,
                    "control_label": block.headers[ci],
                    **viol,
                },
            )
        )
    return hits


# ---------------------------------------------------------------------------
# Shared domain regexes & unit conversion — Detector 2 (Pharmacology)
# ---------------------------------------------------------------------------

_UNIT_MOLAR: dict[str, float] = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
    "fm": 1e-15,
}
_UNIT_MASS_VOL: dict[str, float] = {
    "g/ml": 1.0,
    "mg/ml": 1e-3,
    "ug/ml": 1e-6,
    "ng/ml": 1e-9,
    "pg/ml": 1e-12,
    "g/l": 1e-3,
    "mg/l": 1e-6,
    "ug/l": 1e-9,
    "ng/l": 1e-12,
}

_UNIT_EXTRACT_RX = re.compile(
    r"(?:^|[\s(\[/,])(m|mm|um|nm|pm|fm|g/ml|mg/ml|ug/ml|ng/ml|pg/ml|g/l|mg/l|ug/l|ng/l)(?:$|[\s)\]/,;:])",
    re.IGNORECASE,
)

_DOSE_HEADER_RX = re.compile(
    r"(?:conc(?:entration)?|dose|dosage|dilution|\[[^\]]+\]|"
    r"\b(?:log\s*10?\s*(?:conc|dose|drug|inhibitor|compound|agonist|antagonist))\b|"
    r"\(\s*(?:m|mm|um|nm|pm|fm|mg/ml|ug/ml|ng/ml|pg/ml)\s*\))",
    re.IGNORECASE,
)

_LOG_CONC_RX = re.compile(r"\b(?:log\s*10?|lg)\b|log\s*[\[(]", re.IGNORECASE)

_VIABILITY_RX = re.compile(
    r"(?:viab(?:ility|le)|survival|live\s*cells?|cell\s*(?:growth|prolif|number|count|titer)|"
    r"%\s*(?:control|vehicle|dmso|viab|surv)|relative\s*viab|mtt|cck[- ]?8|mts|alamar|"
    r"remaining\s*activity|residual\s*activity|relative\s*activity)",
    re.IGNORECASE,
)

_INHIBITION_RX = re.compile(
    r"(?:inhibit(?:ion|ory)|%\s*inhib|cytotoxic|cell\s*death|killing|mortality|"
    r"growth\s*inhibit|suppression|fraction\s*affected|\bfa\b|effect\s*\(?\s*%?\s*\)?)",
    re.IGNORECASE,
)

_NON_PHARMA_CURVE_RX = re.compile(
    r"(?:peak\s*current|patch\s*clamp|electrophys|voltage|current\s*\(\s*[pn]?a\s*\)|"
    r"\bpa\b|\bmv\b|capacitance|impedance|absorbance\s*spectrum|wavelength|wavenumber|"
    r"2\s*-?\s*theta|binding\s*energy|retention\s*time|m/z|temperature|pressure|"
    r"standard\s*curve|calibration\s*curve|elisa\s*standard|bca\s*assay|bradford)",
    re.IGNORECASE,
)

_IC50_LABEL_RX = re.compile(
    r"\b(?:abs(?:olute)?\s*)?(?:ic\s*50|gi\s*50|lc\s*50|ed\s*50|ec\s*50|cc\s*50|ac\s*50)\b",
    re.IGNORECASE,
)

_EC50_OR_PARTIAL_RX = re.compile(
    r"(?:\b(?:ec\s*50|ed\s*50|ac\s*50)\b|partial\s*agonist|agonist|rel(?:ative)?\s*ic\s*50|activation|potentiation)",
    re.IGNORECASE,
)

_PIC50_OR_LOG_IC50_RX = re.compile(r"\b(?:p\s*ic\s*50|p\s*ec\s*50|log\s*10?\s*(?:ic|ec|gi)\s*50)\b", re.IGNORECASE)

_CI_COL_RX = re.compile(
    r"(?:combination\s*index|chou[- ]?talalay|comb\.?\s*index|\bci\b(?:\s*\(?chou|\s*value)?)",
    re.IGNORECASE,
)
_CI_EXCLUDE_RX = re.compile(
    r"(?:confidence\s*interval|95\s*%\s*ci|90\s*%\s*ci|99\s*%\s*ci|ci\s*95|"
    r"ci\s*(?:low|lo|lower|up|hi|upper|min|max)|lower\s*ci|upper\s*ci|"
    r"cardiac\s*index|concordance|c[- ]?index|cell\s*index|"
    r"bliss|loewe|hsa|\bzip\b|excess\s*over|synergy\s*score)",
    re.IGNORECASE,
)

_BLISS_EXP_COL_RX = re.compile(
    r"(?:bliss\s*(?:expected|pred(?:icted)?|indep(?:endence)?|model|additive|theoretical|value|inh(?:ibition)?|viab(?:ility)?)|"
    r"expected\s*(?:by\s*)?bliss|e[_\s-]*bliss|v[_\s-]*bliss|\bbliss\b(?!\s*(?:score|excess|synergy|diff|delta)))",
    re.IGNORECASE,
)

_EOB_COL_RX = re.compile(
    r"(?:excess\s*(?:over\s*)?bliss|\beob\b|bliss\s*(?:excess|score|synergy|diff(?:erence)?|delta)|(?:Δ|∆|delta)\s*bliss)",
    re.IGNORECASE,
)


def _extract_unit(text: str) -> str | None:
    s = _clean_str(text).lower()
    m = _UNIT_EXTRACT_RX.search(s)
    return m.group(1).lower() if m else None


def _convert_unit_factor(from_unit: str | None, to_unit: str | None) -> float | None:
    """Return multiplicative factor to convert a value from `from_unit` into `to_unit`, or None if incompatible."""
    if not from_unit or not to_unit:
        return None
    fu = from_unit.lower()
    tu = to_unit.lower()
    if fu == tu:
        return 1.0
    if fu in _UNIT_MOLAR and tu in _UNIT_MOLAR:
        return _UNIT_MOLAR[fu] / _UNIT_MOLAR[tu]
    if fu in _UNIT_MASS_VOL and tu in _UNIT_MASS_VOL:
        return _UNIT_MASS_VOL[fu] / _UNIT_MASS_VOL[tu]
    return None


def _parse_conc_value(val: Any) -> tuple[float | None, str | None]:
    """Parse concentration cell like '10', '10 uM', '0.5 nM' -> (value, unit_or_None)."""
    f, _ = _parse_float_and_ulp(val, allow_percent=False)
    if f is not None:
        return f, None
    s = _clean_str(val)
    if not s or _INEQ_RX.match(s):
        return None, None
    m = re.match(
        r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*"
        r"(m|mm|um|nm|pm|fm|g/ml|mg/ml|ug/ml|ng/ml|pg/ml|g/l|mg/l|ug/l|ng/l)?$",
        s,
        re.IGNORECASE,
    )
    if not m:
        return None, None
    try:
        v = float(m.group(1))
    except ValueError:
        return None, None
    if not math.isfinite(v):
        return None, None
    unit = m.group(2).lower() if m.group(2) else None
    return v, unit


# ---------------------------------------------------------------------------
# Detector 2A: 4PL Hill-Curve fitting + 4 conventions + bootstrap 99.9% CI
# ---------------------------------------------------------------------------


def _hill_eval(x: np.ndarray, e_min: float, e_max: float, mu: float, h: float) -> np.ndarray:
    """4PL inhibition curve in log10-dose space: E_min + (E_max - E_min) / (1 + 10^(h*(mu - x)))."""
    arg = np.clip(h * (mu - x), -40.0, 40.0)
    return e_min + (e_max - e_min) / (1.0 + np.power(10.0, arg))


def _fit_4pl_conventions(x: np.ndarray, y: np.ndarray) -> dict[str, dict[str, float]]:
    """Fit all 4 Hill conventions on (x = log10(c), y = % inhibition).

    Conventions:
      1. ``fixed_0_100_var_slope``: E_min=0, E_max=100, free (mu, h in [0.2, 8.0])
      2. ``fixed_0_100_hill1``: E_min=0, E_max=100, h=1.0, free mu
      3. ``free_4pl_relative_ec50``: free (E_min, E_max, mu, h) -> mu (midpoint (E_min+E_max)/2)
      4. ``free_4pl_absolute_ic50``: free (E_min, E_max, mu, h) -> x where f(x)=50 (if E_min < 50 < E_max)
    """
    x_min, x_max = float(np.min(x)), float(np.max(x))
    x_span = max(0.5, x_max - x_min)
    mu_lo, mu_hi = x_min - 2.5 * x_span, x_max + 2.5 * x_span
    # Initial guess for mu near midpoint crossing
    y_min_obs, y_max_obs = float(np.min(y)), float(np.max(y))
    y_mid = 0.5 * (y_min_obs + y_max_obs)
    mid_idx = int(np.argmin(np.abs(y - y_mid)))
    mu0 = float(np.clip(x[mid_idx], x_min, x_max))

    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    out: dict[str, dict[str, float]] = {}

    def _r2(resid: np.ndarray) -> float:
        if ss_tot <= 1e-12:
            return 0.0
        return 1.0 - float(np.sum(resid * resid)) / ss_tot

    # 1) Fixed [0, 100], variable slope h
    try:
        res1 = optimize.least_squares(
            lambda p: _hill_eval(x, 0.0, 100.0, p[0], p[1]) - y,
            x0=np.array([mu0, 1.0], dtype=np.float64),
            bounds=([mu_lo, 0.2], [mu_hi, 8.0]),
            max_nfev=150,
        )
        if res1.success and np.all(np.isfinite(res1.x)):
            out["fixed_0_100_var_slope"] = {
                "log10_val": float(res1.x[0]),
                "hill": float(res1.x[1]),
                "e_min": 0.0,
                "e_max": 100.0,
                "r2": _r2(res1.fun),
            }
    except Exception:
        pass

    # 2) Fixed [0, 100], standard Hill slope h = 1.0
    try:
        res2 = optimize.least_squares(
            lambda p: _hill_eval(x, 0.0, 100.0, p[0], 1.0) - y,
            x0=np.array([mu0], dtype=np.float64),
            bounds=([mu_lo], [mu_hi]),
            max_nfev=100,
        )
        if res2.success and np.all(np.isfinite(res2.x)):
            out["fixed_0_100_hill1"] = {
                "log10_val": float(res2.x[0]),
                "hill": 1.0,
                "e_min": 0.0,
                "e_max": 100.0,
                "r2": _r2(res2.fun),
            }
    except Exception:
        pass

    # 3 & 4) Free-asymptote 4PL (multi-start for robustness)
    e_min_lo = min(-25.0, y_min_obs - 15.0)
    e_min_hi = max(55.0, min(90.0, y_min_obs + 25.0))
    e_max_lo = max(10.0, y_min_obs + 5.0)
    e_max_hi = max(130.0, y_max_obs + 20.0)
    best_res4 = None
    for init_emin, init_emax, init_h in (
        (float(np.clip(y_min_obs, e_min_lo + 1.0, e_min_hi - 1.0)), float(np.clip(y_max_obs, e_max_lo + 1.0, e_max_hi - 1.0)), 1.0),
        (0.0, float(np.clip(max(y_max_obs, 50.0), e_max_lo + 1.0, e_max_hi - 1.0)), 1.5),
    ):
        if init_emax <= init_emin + 3.0:
            init_emax = min(e_max_hi - 0.5, init_emin + 10.0)
        try:
            res4 = optimize.least_squares(
                lambda p: _hill_eval(x, p[0], p[1], p[2], p[3]) - y,
                x0=np.array([init_emin, init_emax, mu0, init_h], dtype=np.float64),
                bounds=([e_min_lo, e_max_lo, mu_lo, 0.2], [e_min_hi, e_max_hi, mu_hi, 8.0]),
                max_nfev=250,
            )
            if res4.success and np.all(np.isfinite(res4.x)) and res4.x[1] > res4.x[0] + 5.0:
                if best_res4 is None or res4.cost < best_res4.cost:
                    best_res4 = res4
        except Exception:
            continue

    if best_res4 is not None:
        emin, emax, mu, h = [float(v) for v in best_res4.x]
        r2_4 = _r2(best_res4.fun)
        out["free_4pl_relative_ec50"] = {
            "log10_val": mu,
            "hill": h,
            "e_min": emin,
            "e_max": emax,
            "r2": r2_4,
        }
        if emin < 50.0 < emax:
            ratio = (emax - 50.0) / (50.0 - emin)
            x_abs = mu - math.log10(ratio) / h
            if mu_lo <= x_abs <= mu_hi:
                out["free_4pl_absolute_ic50"] = {
                    "log10_val": float(x_abs),
                    "hill": h,
                    "e_min": emin,
                    "e_max": emax,
                    "r2": r2_4,
                }
    return out


def _bootstrap_4pl_union_ci(
    dose_x: np.ndarray,
    dose_reps: list[np.ndarray],
    point_fits: dict[str, dict[str, float]],
    n_boot: int = 200,
) -> tuple[float, float, dict[str, list[float]]] | None:
    """Compute 99.9% bootstrap CI for each of the 4 conventions and return their union [lo, hi]."""
    rng = np.random.default_rng(20260401)
    has_replicates = any(len(r) >= 2 for r in dose_reps)

    # Flat arrays for residual bootstrap fallback when each dose has only 1 value
    x_all = np.concatenate([np.full(len(r), dose_x[k]) for k, r in enumerate(dose_reps)])
    y_all = np.concatenate(dose_reps)
    # Best model prediction for residual bootstrap
    if "free_4pl_relative_ec50" in point_fits:
        pf = point_fits["free_4pl_relative_ec50"]
        y_pred_all = _hill_eval(x_all, pf["e_min"], pf["e_max"], pf["log10_val"], pf["hill"])
    elif "fixed_0_100_var_slope" in point_fits:
        pf = point_fits["fixed_0_100_var_slope"]
        y_pred_all = _hill_eval(x_all, 0.0, 100.0, pf["log10_val"], pf["hill"])
    else:
        return None
    resids = y_all - y_pred_all

    samples: dict[str, list[float]] = defaultdict(list)
    x_min, x_max = float(np.min(dose_x)), float(np.max(dose_x))
    bound_lo, bound_hi = x_min - 3.0, x_max + 3.0

    for _ in range(n_boot):
        if has_replicates:
            bx_list = []
            by_list = []
            for k, reps in enumerate(dose_reps):
                m = len(reps)
                if m >= 2:
                    idx = rng.integers(0, m, size=m)
                    by_list.append(reps[idx])
                else:
                    by_list.append(reps)
                bx_list.append(np.full(m, dose_x[k]))
            bx = np.concatenate(bx_list)
            by = np.concatenate(by_list)
        else:
            # Wild / residual bootstrap for single-replicate curves
            idx = rng.integers(0, len(resids), size=len(resids))
            bx = x_all
            by = y_pred_all + resids[idx]

        bfits = _fit_4pl_conventions(bx, by)
        for name, info in bfits.items():
            v = info["log10_val"]
            if bound_lo <= v <= bound_hi:
                samples[name].append(v)

    # Build 99.9% CI for each convention (z_0.9995 = 3.2905, combined with empirical extremes)
    z_999 = 3.2905
    cis: dict[str, list[float]] = {}
    all_lo: list[float] = []
    all_hi: list[float] = []
    for name, pt_info in point_fits.items():
        pt = pt_info["log10_val"]
        if not (bound_lo <= pt <= bound_hi):
            continue
        arr = np.asarray(samples.get(name, []), dtype=np.float64)
        if len(arr) >= 20:
            se = float(np.std(arr, ddof=1))
            q_lo = float(np.quantile(arr, 0.0005))
            q_hi = float(np.quantile(arr, 0.9995))
            lo = min(q_lo, pt - z_999 * se)
            hi = max(q_hi, pt + z_999 * se)
        else:
            lo = pt - 0.15
            hi = pt + 0.15
        cis[name] = [lo, hi]
        all_lo.append(lo)
        all_hi.append(hi)

    if not all_lo:
        return None
    return float(min(all_lo)), float(max(all_hi)), cis


def _extract_reported_ic50_from_text(text: str) -> list[dict[str, Any]]:
    """Extract explicit reported IC50/EC50/GI50 values (ignoring inequalities like >100 uM)."""
    found: list[dict[str, Any]] = []
    s = _clean_str(text)
    if not s or not _IC50_LABEL_RX.search(s):
        return found
    if _PIC50_OR_LOG_IC50_RX.search(s):
        return found
    # Match e.g. "IC50 = 1.25 uM", "EC50: 45 nM", "IC50 (uM) = 0.5", "IC50 = 2.3 ± 0.4 uM"
    pat = re.compile(
        r"(?P<kind>(?:abs(?:olute)?\s*|rel(?:ative)?\s*)?(?:ic|ec|gi|lc|ed|cc|ac)\s*50)"
        r"(?:\s*\(\s*(?P<u1>m|mm|um|nm|pm|fm|g/ml|mg/ml|ug/ml|ng/ml|pg/ml|g/l|mg/l|ug/l|ng/l)\s*\))?"
        r"\s*(?:=|:|\bof\b|\bis\b|\bwas\b)\s*"
        r"(?P<ineq>[<>≤≥]=?\s*)?"
        r"(?P<val>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
        r"(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)?"
        r"(?:\s*(?P<u2>m|mm|um|nm|pm|fm|g/ml|mg/ml|ug/ml|ng/ml|pg/ml|g/l|mg/l|ug/l|ng/l))?",
        re.IGNORECASE,
    )
    for m in pat.finditer(s):
        if m.group("ineq"):
            continue  # Ignore "> 100 uM" or "< 0.01 uM"
        try:
            v = float(m.group("val"))
        except ValueError:
            continue
        if not math.isfinite(v) or v <= 0.0:
            continue
        kind = m.group("kind").strip()
        unit = (m.group("u2") or m.group("u1") or "").lower() or None
        found.append({
            "kind": kind,
            "value": v,
            "unit": unit,
            "is_ec50_or_rel": bool(_EC50_OR_PARTIAL_RX.search(kind)),
        })
    return found


def _evaluate_dose_response_curve(
    *,
    file_name: str,
    sheet_name: str,
    block_id: str,
    series_name: str,
    dose_c: np.ndarray,
    dose_reps: list[np.ndarray],
    dose_unit: str | None,
    reported_val: float,
    reported_unit: str | None,
    reported_kind: str,
    is_ec50_or_partial: bool,
) -> list[dict[str, Any]]:
    """Run monotonicity check, hard bracket check, and 4PL 4-convention bootstrap CI check."""
    hits: list[dict[str, Any]] = []
    if len(dose_c) < 4 or reported_val <= 0.0:
        return hits

    # Sort ascending by dose
    order = np.argsort(dose_c)
    dose_c = dose_c[order]
    dose_reps = [dose_reps[i] for i in order]
    dose_x = np.log10(dose_c)

    means = np.array([float(np.mean(r)) for r in dose_reps], dtype=np.float64)
    ses = np.array(
        [float(np.std(r, ddof=1) / math.sqrt(len(r))) if len(r) >= 2 else 0.0 for r in dose_reps],
        dtype=np.float64,
    )

    # 1) Monotonicity check: Spearman |rho| >= 0.80 (and reject biphasic / hook curves)
    rho_m, _ = stats.spearmanr(dose_x, means)
    if not math.isfinite(rho_m) or abs(float(rho_m)) < 0.80:
        return hits

    # Ensure direction is increasing inhibition (rho_m > 0); if decreasing, flip only if viability wasn't flipped yet
    if rho_m < 0:
        return hits

    # Biphasic / hook-effect guard: reject if response peaks at an interior dose and drops > 30% of range afterward
    y_range = float(np.max(means) - np.min(means))
    peak_i = int(np.argmax(means))
    if y_range > 10.0 and peak_i < len(means) - 1:
        post_min = float(np.min(means[peak_i + 1 :]))
        if (float(means[peak_i]) - post_min) > 0.30 * y_range:
            return hits

    # Unit conversion if both dose_unit and reported_unit are explicitly known and compatible
    conv = _convert_unit_factor(reported_unit, dose_unit)
    rep_in_dose_unit = reported_val * conv if conv is not None else reported_val
    c_max = float(dose_c[-1])

    # 2) Hard Bracket Impossibility (absolute IC50 <= c_max when max inhibition + 2*SE < 35%)
    max_inh_upper = float(np.max(means + 2.0 * ses))
    if (not is_ec50_or_partial) and max_inh_upper < 35.0:
        # Check whether reported IC50 <= c_max in dose unit (if units are explicit, use converted; if both unlabeled, use direct)
        if rep_in_dose_unit <= c_max * (1.0 + 1e-9):
            hits.append(
                _make_hit(
                    rule=PHARMA_RULE,
                    file_name=file_name,
                    score=0.96,
                    summary=(
                        f"Impossible absolute {reported_kind} ({reported_val:g}{' ' + reported_unit if reported_unit else ''}) "
                        f"<= c_max ({c_max:g}{' ' + dose_unit if dose_unit else ''}) in {sheet_name} ({series_name}): "
                        f"max inhibition + 2*SE is only {max_inh_upper:.1f}% (<35%)"
                    ),
                    evidence={
                        "subtype": "ic50_hard_bracket_impossible",
                        "sheet": sheet_name,
                        "block": block_id,
                        "series": series_name,
                        "reported_kind": reported_kind,
                        "reported_value": reported_val,
                        "reported_unit": reported_unit,
                        "reported_in_dose_unit": rep_in_dose_unit,
                        "dose_unit": dose_unit,
                        "c_min": float(dose_c[0]),
                        "c_max": c_max,
                        "n_doses": int(len(dose_c)),
                        "spearman_rho": float(rho_m),
                        "max_mean_inhibition_pct": float(np.max(means)),
                        "max_inhibition_plus_2se_pct": max_inh_upper,
                    },
                )
            )
            return hits

    # 3) 4PL Fit under all 4 conventions + 99.9% Bootstrap CI Union check
    x_all = np.concatenate([np.full(len(r), dose_x[k]) for k, r in enumerate(dose_reps)])
    y_all = np.concatenate(dose_reps)
    point_fits = _fit_4pl_conventions(x_all, y_all)
    if not point_fits:
        return hits

    # Require reasonable 4PL curve quality (at least one convention achieves R^2 >= 0.70 and range >= 15%)
    best_r2 = max(info["r2"] for info in point_fits.values())
    if best_r2 < 0.70 or y_range < 15.0:
        return hits

    # Fast point-estimate pre-screen across all 4 conventions and all 10^{+-3, +-6} unit scalings
    log_rep_base = math.log10(rep_in_dose_unit)
    scales_log = (0.0,) if conv is not None else (-6.0, -3.0, 0.0, 3.0, 6.0)
    # Even when units were parsed, ALSO allow exact 10^{+-3, +-6} scalings per specification!
    all_scales_log = (-6.0, -3.0, 0.0, 3.0, 6.0)

    pt_vals = [info["log10_val"] for info in point_fits.values()]
    pt_lo, pt_hi = min(pt_vals), max(pt_vals)
    min_pt_dist = min(
        max(0.0, pt_lo - (log_rep_base + k), (log_rep_base + k) - pt_hi)
        for k in all_scales_log
    )
    if min_pt_dist <= 0.30:
        return hits  # Already within 2x of a valid convention's point estimate!

    # Run deterministic bootstrap (B=200) for exact 99.9% CI union
    boot = _bootstrap_4pl_union_ci(dose_x, dose_reps, point_fits, n_boot=200)
    if boot is None:
        return hits
    union_lo, union_hi, per_conv_cis = boot

    # Check exact 10^{+-3, +-6} unit scalings against the 99.9% bootstrap union
    best_scale_k = 0.0
    min_union_dist = float("inf")
    for k in all_scales_log:
        val_k = log_rep_base + k
        d_k = max(0.0, union_lo - val_k, val_k - union_hi)
        if d_k < min_union_dist:
            min_union_dist = d_k
            best_scale_k = k

    if min_union_dist > 0.48:  # > 3x outside union of all 4 99.9% bootstrap CIs
        fold_discrepancy = 10.0 ** min_union_dist
        hits.append(
            _make_hit(
                rule=PHARMA_RULE,
                file_name=file_name,
                score=min(0.98, 0.88 + 0.05 * min(2.0, min_union_dist)),
                summary=(
                    f"Reported {reported_kind} ({reported_val:g}{' ' + reported_unit if reported_unit else ''}) "
                    f"in {sheet_name} ({series_name}) falls {fold_discrepancy:.1f}x outside the union of all 4 "
                    f"99.9% 4PL bootstrap CIs [{10**union_lo:.3g}, {10**union_hi:.3g}]"
                ),
                evidence={
                    "subtype": "ic50_outside_4pl_bootstrap_union",
                    "sheet": sheet_name,
                    "block": block_id,
                    "series": series_name,
                    "reported_kind": reported_kind,
                    "reported_value": reported_val,
                    "reported_unit": reported_unit,
                    "reported_in_dose_unit": rep_in_dose_unit,
                    "dose_unit": dose_unit,
                    "spearman_rho": float(rho_m),
                    "best_4pl_r2": best_r2,
                    "union_ci_999_log10": [union_lo, union_hi],
                    "union_ci_999_linear": [10.0**union_lo, 10.0**union_hi],
                    "delta_log10_outside_union": min_union_dist,
                    "fold_outside_union": fold_discrepancy,
                    "closest_unit_scale_log10": best_scale_k,
                    "point_fits": {
                        k: {
                            "value_linear": 10.0 ** v["log10_val"],
                            "log10_val": v["log10_val"],
                            "e_min": v["e_min"],
                            "e_max": v["e_max"],
                            "hill": v["hill"],
                            "r2": v["r2"],
                        }
                        for k, v in point_fits.items()
                    },
                    "bootstrap_999_cis_log10": per_conv_cis,
                },
            )
        )
    return hits


def _convert_response_to_inhibition_pct(
    dose_c: np.ndarray,
    dose_reps: list[np.ndarray],
    *,
    vehicle_reps: np.ndarray | None,
    context_text: str,
) -> list[np.ndarray] | None:
    """Convert viability or fractional inhibition replicates into % inhibition [0..100].

    Returns None if the data does not look like viability/inhibition (e.g. negative currents).
    """
    all_y = np.concatenate(dose_reps)
    if len(all_y) < 4:
        return None
    # Reject strongly negative raw electrophysiology currents
    if float(np.median(all_y)) < -20.0:
        return None

    means = np.array([float(np.mean(r)) for r in dose_reps], dtype=np.float64)
    order = np.argsort(dose_c)
    rho, _ = stats.spearmanr(np.log10(dose_c[order]), means[order])
    if not math.isfinite(rho):
        return None

    is_viab_hint = bool(_VIABILITY_RX.search(context_text))
    is_inh_hint = bool(_INHIBITION_RX.search(context_text))
    if not (is_viab_hint or is_inh_hint or _IC50_LABEL_RX.search(context_text)):
        return None

    y_max = float(np.max(all_y))
    y_min = float(np.min(all_y))
    # Fractional [0..1] scale vs Percentage [0..100] scale vs raw vehicle-normalizable
    is_frac = (y_max <= 1.50 and y_min >= -0.35 and not re.search(r"%|percent", context_text, re.IGNORECASE))
    is_pct = (y_max <= 160.0 and y_min >= -35.0 and not is_frac)

    if is_viab_hint and not is_inh_hint:
        if is_frac:
            return [100.0 * (1.0 - r) for r in dose_reps]
        if is_pct:
            return [100.0 - r for r in dose_reps]
        if vehicle_reps is not None and len(vehicle_reps) > 0 and float(np.mean(vehicle_reps)) > 0:
            v0 = float(np.mean(vehicle_reps))
            return [100.0 * (1.0 - r / v0) for r in dose_reps]
        return None

    if is_inh_hint and not is_viab_hint:
        if is_frac:
            return [100.0 * r for r in dose_reps]
        if is_pct:
            return [r.copy() for r in dose_reps]
        return None

    # Ambiguous (both or only IC50 label): use direction + scale
    if rho <= -0.60:
        # Decreasing with dose -> viability
        if is_frac:
            return [100.0 * (1.0 - r) for r in dose_reps]
        if is_pct:
            return [100.0 - r for r in dose_reps]
        if vehicle_reps is not None and len(vehicle_reps) > 0 and float(np.mean(vehicle_reps)) > 0:
            v0 = float(np.mean(vehicle_reps))
            return [100.0 * (1.0 - r / v0) for r in dose_reps]
        return None
    if rho >= 0.60:
        # Increasing with dose -> inhibition / agonist activation
        if is_frac:
            return [100.0 * r for r in dose_reps]
        if is_pct:
            return [r.copy() for r in dose_reps]
        return None
    return None


def _check_dose_response_block(
    block: TableBlock,
    extra_reported: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Detect vertical & horizontal dose-response curves and validate reported IC50/EC50."""
    hits: list[dict[str, Any]] = []
    full_ctx = f"{block.context} | {' '.join(block.headers)} | {' '.join(block.super_headers)}"
    if _NON_PHARMA_CURVE_RX.search(full_ctx):
        return hits

    # ------------------------------------------------------------------
    # Layout A: Vertical dose-response table (col 0 or dose_col has doses)
    # ------------------------------------------------------------------
    dose_ci: int | None = None
    for ci, h in enumerate(block.headers):
        sh = block.super_headers[ci] if ci < len(block.super_headers) else ""
        if _DOSE_HEADER_RX.search(f"{sh} {h}"):
            dose_ci = ci
            break

    if dose_ci is not None:
        dose_hdr = f"{block.super_headers[dose_ci] if dose_ci < len(block.super_headers) else ''} {block.headers[dose_ci]}"
        is_log_dose = bool(_LOG_CONC_RX.search(dose_hdr))
        dose_unit = _extract_unit(dose_hdr)

        # Scan rows: separate dose data rows from any trailing summary row ("IC50 | 1.2 | 5.4")
        dose_row_idxs: list[int] = []
        dose_vals: list[float] = []
        vehicle_row_idxs: list[int] = []
        summary_ic50_by_col: dict[int, dict[str, Any]] = {}
        inline_reported = _extract_reported_ic50_from_text(block.context)

        for r_i, row in enumerate(block.rows):
            if dose_ci >= len(row):
                continue
            cell = row[dose_ci]
            cell_s = _clean_str(cell)
            if _IC50_LABEL_RX.search(cell_s) and not _PIC50_OR_LOG_IC50_RX.search(cell_s):
                row_unit = _extract_unit(cell_s)
                is_ec = bool(_EC50_OR_PARTIAL_RX.search(cell_s))
                kind_m = _IC50_LABEL_RX.search(cell_s)
                kind_str = kind_m.group(0) if kind_m else "IC50"
                # Check if cell itself has "IC50 = 1.5 uM"
                in_cell = _extract_reported_ic50_from_text(cell_s)
                if in_cell:
                    inline_reported.extend(in_cell)
                for ci in range(len(row)):
                    if ci == dose_ci:
                        continue
                    v, u_cell = _parse_conc_value(row[ci])
                    if v is not None and v > 0:
                        summary_ic50_by_col[ci] = {
                            "kind": kind_str,
                            "value": v,
                            "unit": u_cell or row_unit,
                            "is_ec50_or_rel": is_ec,
                        }
                continue

            val, u_cell = _parse_conc_value(cell)
            if val is None:
                continue
            if u_cell and not dose_unit:
                dose_unit = u_cell
            if is_log_dose:
                c_val = 10.0 ** val
                if math.isfinite(c_val) and c_val > 0:
                    dose_row_idxs.append(r_i)
                    dose_vals.append(c_val)
            else:
                if val == 0.0:
                    vehicle_row_idxs.append(r_i)
                elif val > 0.0:
                    dose_row_idxs.append(r_i)
                    dose_vals.append(val)

        if len(set(dose_vals)) >= 4:
            # Group response columns into series (by super-header or shared stem, excluding SD/SEM/IC50 cols)
            series_cols: dict[str, list[int]] = defaultdict(list)
            ic50_col_idx: int | None = None
            for ci, h in enumerate(block.headers):
                if ci == dose_ci:
                    continue
                sh = block.super_headers[ci] if ci < len(block.super_headers) else ""
                full_h = f"{sh} {h}".strip()
                if re.search(r"\b(?:sd|sem|std|se|n|ci|bliss|eob)\b", h, re.IGNORECASE) and not _IC50_LABEL_RX.search(h):
                    continue
                if _IC50_LABEL_RX.search(h) and not _PIC50_OR_LOG_IC50_RX.search(h):
                    ic50_col_idx = ci
                    continue
                # Determine series key
                if sh and re.search(r"\b(?:rep(?:eat|licate)?|r\d+|n\d+|well|trial|exp)\b", h, re.IGNORECASE):
                    skey = sh
                elif sh and not _VIABILITY_RX.search(sh) and not _INHIBITION_RX.search(sh):
                    skey = sh
                else:
                    stem = re.sub(r"[\s_\-]*(?:rep(?:eat|licate)?|r|well|trial|exp)?\s*#?\s*\d+$", "", h, flags=re.IGNORECASE).strip()
                    skey = stem or h or f"col_{ci}"
                series_cols[skey].append(ci)

            # If there's an explicit IC50 column alongside the response columns (e.g. first row holds IC50)
            if ic50_col_idx is not None:
                ic_hdr = block.headers[ic50_col_idx]
                ic_unit = _extract_unit(ic_hdr)
                is_ec = bool(_EC50_OR_PARTIAL_RX.search(ic_hdr))
                for row in block.rows:
                    if ic50_col_idx < len(row):
                        v, u_c = _parse_conc_value(row[ic50_col_idx])
                        if v is not None and v > 0:
                            inline_reported.append({
                                "kind": _IC50_LABEL_RX.search(ic_hdr).group(0) if _IC50_LABEL_RX.search(ic_hdr) else "IC50",
                                "value": v,
                                "unit": u_c or ic_unit,
                                "is_ec50_or_rel": is_ec,
                            })
                            break

            # Aggregate duplicate dose rows into per-dose replicate arrays
            unique_doses = sorted(set(dose_vals))
            for sname, c_list in series_cols.items():
                # Find reported IC50 for this series
                rep_info = None
                for ci in c_list:
                    if ci in summary_ic50_by_col:
                        rep_info = summary_ic50_by_col[ci]
                        break
                if rep_info is None and sname.lower() in extra_reported:
                    rep_info = extra_reported[sname.lower()]
                if rep_info is None and len(series_cols) == 1 and inline_reported:
                    rep_info = inline_reported[0]
                if rep_info is None:
                    # Also check if series header itself embeds "IC50 = ..."
                    hdr_ic = _extract_reported_ic50_from_text(sname)
                    if hdr_ic:
                        rep_info = hdr_ic[0]
                if rep_info is None:
                    continue

                dose_map: dict[float, list[float]] = defaultdict(list)
                for r_i, dval in zip(dose_row_idxs, dose_vals):
                    row = block.rows[r_i]
                    for ci in c_list:
                        if ci < len(row):
                            v, _, _ = _parse_mean_pm_se(row[ci])
                            if v is not None:
                                dose_map[dval].append(v)

                valid_doses = [d for d in unique_doses if dose_map.get(d)]
                if len(valid_doses) < 4:
                    continue
                veh_vals = []
                for r_i in vehicle_row_idxs:
                    row = block.rows[r_i]
                    for ci in c_list:
                        if ci < len(row):
                            v, _, _ = _parse_mean_pm_se(row[ci])
                            if v is not None:
                                veh_vals.append(v)
                veh_arr = np.asarray(veh_vals, dtype=np.float64) if veh_vals else None

                raw_reps = [np.asarray(dose_map[d], dtype=np.float64) for d in valid_doses]
                c_arr = np.asarray(valid_doses, dtype=np.float64)
                series_ctx = f"{full_ctx} | {sname}"
                inh_reps = _convert_response_to_inhibition_pct(
                    c_arr, raw_reps, vehicle_reps=veh_arr, context_text=series_ctx
                )
                if inh_reps is None:
                    continue

                is_ec_or_partial = bool(
                    rep_info["is_ec50_or_rel"] or _EC50_OR_PARTIAL_RX.search(series_ctx)
                )
                hits.extend(
                    _evaluate_dose_response_curve(
                        file_name=block.file_name,
                        sheet_name=block.sheet_name,
                        block_id=block.block_id,
                        series_name=sname,
                        dose_c=c_arr,
                        dose_reps=inh_reps,
                        dose_unit=dose_unit,
                        reported_val=rep_info["value"],
                        reported_unit=rep_info["unit"],
                        reported_kind=rep_info["kind"],
                        is_ec50_or_partial=is_ec_or_partial,
                    )
                )
            return hits

    # ------------------------------------------------------------------
    # Layout B: Horizontal dose-response table (doses across column headers + IC50 column)
    # ------------------------------------------------------------------
    dose_cols: list[tuple[int, float]] = []
    horiz_unit: str | None = _extract_unit(block.context)
    ic50_ci: int | None = None
    for ci, h in enumerate(block.headers):
        if _IC50_LABEL_RX.search(h) and not _PIC50_OR_LOG_IC50_RX.search(h):
            ic50_ci = ci
            continue
        if ci == 0:
            continue
        v, u = _parse_conc_value(h)
        if v is not None and v >= 0:
            if u and not horiz_unit:
                horiz_unit = u
            dose_cols.append((ci, v))

    if len([d for _, d in dose_cols if d > 0]) >= 4 and ic50_ci is not None:
        ic_hdr = block.headers[ic50_ci]
        ic_unit = _extract_unit(ic_hdr)
        is_ec_hdr = bool(_EC50_OR_PARTIAL_RX.search(ic_hdr))
        kind_m = _IC50_LABEL_RX.search(ic_hdr)
        kind_str = kind_m.group(0) if kind_m else "IC50"
        is_log_hdr = bool(_LOG_CONC_RX.search(block.context + " " + block.headers[0]))

        # Group rows by compound name in col 0 (in case multiple replicate rows share a compound name)
        by_compound: dict[str, list[int]] = defaultdict(list)
        for r_i, row in enumerate(block.rows):
            lbl = _clean_str(row[0]) if row else ""
            if lbl:
                by_compound[lbl].append(r_i)

        for cname, r_idxs in by_compound.items():
            rep_val = None
            rep_u = ic_unit
            for r_i in r_idxs:
                if ic50_ci < len(block.rows[r_i]):
                    v, u = _parse_conc_value(block.rows[r_i][ic50_ci])
                    if v is not None and v > 0:
                        rep_val = v
                        if u:
                            rep_u = u
                        break
            if rep_val is None:
                continue

            dose_map: dict[float, list[float]] = defaultdict(list)
            veh_vals: list[float] = []
            for ci, d_raw in dose_cols:
                d_val = (10.0 ** d_raw) if is_log_hdr else d_raw
                for r_i in r_idxs:
                    if ci < len(block.rows[r_i]):
                        v, _, _ = _parse_mean_pm_se(block.rows[r_i][ci])
                        if v is not None:
                            if d_val == 0.0 and not is_log_hdr:
                                veh_vals.append(v)
                            elif d_val > 0.0:
                                dose_map[d_val].append(v)

            valid_doses = sorted(dose_map.keys())
            if len(valid_doses) < 4:
                continue
            c_arr = np.asarray(valid_doses, dtype=np.float64)
            raw_reps = [np.asarray(dose_map[d], dtype=np.float64) for d in valid_doses]
            veh_arr = np.asarray(veh_vals, dtype=np.float64) if veh_vals else None
            c_ctx = f"{full_ctx} | {cname}"
            inh_reps = _convert_response_to_inhibition_pct(
                c_arr, raw_reps, vehicle_reps=veh_arr, context_text=c_ctx
            )
            if inh_reps is None:
                continue
            hits.extend(
                _evaluate_dose_response_curve(
                    file_name=block.file_name,
                    sheet_name=block.sheet_name,
                    block_id=block.block_id,
                    series_name=cname,
                    dose_c=c_arr,
                    dose_reps=inh_reps,
                    dose_unit=horiz_unit,
                    reported_val=rep_val,
                    reported_unit=rep_u,
                    reported_kind=kind_str,
                    is_ec50_or_partial=bool(is_ec_hdr or _EC50_OR_PARTIAL_RX.search(c_ctx)),
                )
            )
    return hits


# ---------------------------------------------------------------------------
# Detector 2B: Chou-Talalay CI & Bliss Independence Algebra
# ---------------------------------------------------------------------------


def _classify_effect_col(h: str, sh: str = "") -> tuple[str | None, bool]:
    """Classify a single-agent / combination / SE effect column.

    Returns (role, is_se) where role in {'A', 'B', 'AB', 'generic'} or None.
    """
    full = f"{sh} {h}".strip() if sh else h
    hl = h.lower()
    if _CI_COL_RX.search(hl) or _BLISS_EXP_COL_RX.search(hl) or _EOB_COL_RX.search(hl):
        return None, False
    if re.search(r"\b(?:dose|conc|concentration|ratio|drug\s*name|compound|cell\s*line|p[- ]?val)\b", hl):
        return None, False

    is_se = bool(re.search(r"(?:^|[\s_\-(])(?:se|sem|sd|std)(?:$|[\s_\-)])", hl))
    is_ab = bool(
        re.search(
            r"(?:comb(?:ination)?|a\s*\+\s*b|\bab\b|obs(?:erved)?|co[- ]?treat|dual|both|drug\s*a\s*\+\s*b)",
            full,
            re.IGNORECASE,
        )
    )
    if is_ab:
        return "AB", is_se
    if re.search(r"(?:(?:^|[\s_\-(])(?:e[_\s-]?a|v[_\s-]?a|fa[_\s-]?a|drug\s*a|agent\s*a|mono\s*a|single\s*a|inhib(?:ition)?\s*a|viab(?:ility)?\s*a|effect\s*a)(?:$|[\s_\-)])|\(\s*a\s*\))", full, re.IGNORECASE):
        return "A", is_se
    if re.search(r"(?:(?:^|[\s_\-(])(?:e[_\s-]?b|v[_\s-]?b|fa[_\s-]?b|drug\s*b|agent\s*b|mono\s*b|single\s*b|inhib(?:ition)?\s*b|viab(?:ility)?\s*b|effect\s*b)(?:$|[\s_\-)])|\(\s*b\s*\))", full, re.IGNORECASE):
        return "B", is_se
    if _INHIBITION_RX.search(full) or _VIABILITY_RX.search(full):
        return "generic", is_se
    return None, False


def _check_synergy_and_bliss_block(block: TableBlock) -> list[dict[str, Any]]:
    """Check Chou-Talalay impossible synergy claims & exact +-0.5 ULP Bliss Independence."""
    hits: list[dict[str, Any]] = []
    headers = block.headers
    super_headers = block.super_headers
    rows = block.rows
    if len(rows) < 1 or len(headers) < 3:
        return hits

    block_ctx = f"{block.context} | {' '.join(headers)} | {' '.join(super_headers)}"

    # Identify CI, Bliss Expected, Excess-over-Bliss, Dose A/B, and Effect A/B/AB columns
    ci_col: int | None = None
    bliss_col: int | None = None
    eob_col: int | None = None
    dose_a_col: int | None = None
    dose_b_col: int | None = None

    eff_cols: dict[str, int] = {}
    se_cols: dict[str, int] = {}
    generic_eff_cols: list[int] = []
    generic_se_col: int | None = None

    for ci, h in enumerate(headers):
        sh = super_headers[ci] if ci < len(super_headers) else ""
        full = f"{sh} {h}".strip() if sh else h
        if _CI_COL_RX.search(h) and not _CI_EXCLUDE_RX.search(full):
            ci_col = ci
            continue
        if _EOB_COL_RX.search(h):
            eob_col = ci
            continue
        if _BLISS_EXP_COL_RX.search(h):
            bliss_col = ci
            continue
        if re.search(r"(?:dose|conc)[\s_\-]*(?:a|1)\b|\bd[_\s-]?a\b", h, re.IGNORECASE):
            dose_a_col = ci
            continue
        if re.search(r"(?:dose|conc)[\s_\-]*(?:b|2)\b|\bd[_\s-]?b\b", h, re.IGNORECASE):
            dose_b_col = ci
            continue

        role, is_se = _classify_effect_col(h, sh)
        if role in ("A", "B", "AB"):
            if is_se:
                se_cols.setdefault(role, ci)
            else:
                eff_cols.setdefault(role, ci)
        elif role == "generic":
            if is_se:
                if generic_se_col is None:
                    generic_se_col = ci
            else:
                generic_eff_cols.append(ci)

    is_viability_table = bool(
        _VIABILITY_RX.search(block_ctx) and not _INHIBITION_RX.search(" ".join(headers))
    )

    # ------------------------------------------------------------------
    # 2B-i: Chou-Talalay CI < 0.85 impossible synergy check
    # ------------------------------------------------------------------
    if ci_col is not None:
        # Format 1: Row-aligned E_A, E_B, E_AB, CI
        if "A" in eff_cols and "B" in eff_cols and "AB" in eff_cols:
            ea_c, eb_c, eab_c = eff_cols["A"], eff_cols["B"], eff_cols["AB"]
            # Check scale (fractional 0..1 vs percentage 0..100)
            sample_vals = []
            for row in rows:
                for col_i in (ea_c, eb_c, eab_c):
                    if col_i < len(row):
                        v, _, _ = _parse_mean_pm_se(row[col_i])
                        if v is not None:
                            sample_vals.append(v)
            scale = 100.0 if (sample_vals and max(sample_vals) > 1.5) else 1.0

            violations: list[dict[str, Any]] = []
            for r_i, row in enumerate(rows):
                if max(ci_col, ea_c, eb_c, eab_c) >= len(row):
                    continue
                ci_val, _ = _parse_float_and_ulp(row[ci_col], allow_percent=False)
                if ci_val is None or ci_val <= 0.0 or ci_val >= 0.85:
                    continue
                va, err_a, _ = _parse_mean_pm_se(row[ea_c])
                vb, err_b, _ = _parse_mean_pm_se(row[eb_c])
                vab, err_ab, _ = _parse_mean_pm_se(row[eab_c])
                if va is None or vb is None or vab is None:
                    continue
                if "A" in se_cols and se_cols["A"] < len(row):
                    sa, _ = _parse_float_and_ulp(row[se_cols["A"]])
                    if sa is not None:
                        err_a = sa
                if "B" in se_cols and se_cols["B"] < len(row):
                    sb, _ = _parse_float_and_ulp(row[se_cols["B"]])
                    if sb is not None:
                        err_b = sb
                if "AB" in se_cols and se_cols["AB"] < len(row):
                    sab, _ = _parse_float_and_ulp(row[se_cols["AB"]])
                    if sab is not None:
                        err_ab = sab

                ea = (1.0 - va / scale) if is_viability_table else (va / scale)
                eb = (1.0 - vb / scale) if is_viability_table else (vb / scale)
                eab = (1.0 - vab / scale) if is_viability_table else (vab / scale)
                sea = (err_a / scale) if err_a is not None else 0.0
                seb = (err_b / scale) if err_b is not None else 0.0
                seab = (err_ab / scale) if err_ab is not None else 0.0

                # Compare E_AB + 2.5*SE_AB < max(E_A - 2.5*SE_A, E_B - 2.5*SE_B)
                cand_a = ea - 2.5 * sea
                cand_b = eb - 2.5 * seb
                if cand_a >= cand_b:
                    best_single, best_se, best_lbl = ea, sea, "A"
                    best_lower = cand_a
                else:
                    best_single, best_se, best_lbl = eb, seb, "B"
                    best_lower = cand_b
                comb_upper = eab + 2.5 * seab

                min_gap = 0.05 if (seab == 0.0 and best_se == 0.0) else 0.0
                if comb_upper < best_lower - min_gap:
                    violations.append({
                        "row": int(block.row_offset + r_i),
                        "ci": ci_val,
                        "E_A": ea,
                        "SE_A": sea,
                        "E_B": eb,
                        "SE_B": seb,
                        "E_AB": eab,
                        "SE_AB": seab,
                        "best_single": best_lbl,
                        "gap_after_2_5se": best_lower - comb_upper,
                    })

            if violations:
                v0 = violations[0]
                hits.append(
                    _make_hit(
                        rule=PHARMA_RULE,
                        file_name=block.file_name,
                        score=0.96,
                        summary=(
                            f"Impossible Chou-Talalay synergy claim (CI={v0['ci']:.3f} < 0.85) in {block.sheet_name}: "
                            f"combination inhibition ({v0['E_AB']*100:.1f}%) is strictly below single-agent "
                            f"({max(v0['E_A'], v0['E_B'])*100:.1f}%) across {len(violations)} row(s)"
                        ),
                        evidence={
                            "subtype": "chou_talalay_impossible_synergy",
                            "sheet": block.sheet_name,
                            "block": block.block_id,
                            "layout": "row_aligned",
                            "n_violations": len(violations),
                            "examples": violations[:8],
                        },
                    )
                )

        # Format 2: Long-format Dose_A, Dose_B, Effect(s), CI
        elif dose_a_col is not None and dose_b_col is not None and generic_eff_cols:
            parsed_rows: list[dict[str, Any]] = []
            sample_vals = []
            for r_i, row in enumerate(rows):
                if max(dose_a_col, dose_b_col) >= len(row):
                    continue
                da, _ = _parse_conc_value(row[dose_a_col])
                db, _ = _parse_conc_value(row[dose_b_col])
                if da is None or db is None or da < 0 or db < 0:
                    continue
                vals = []
                se_inline = None
                for ec in generic_eff_cols:
                    if ec < len(row):
                        v, err, _ = _parse_mean_pm_se(row[ec])
                        if v is not None:
                            vals.append(v)
                            if err is not None:
                                se_inline = err
                if not vals:
                    continue
                sample_vals.extend(vals)
                mean_v = float(np.mean(vals))
                if len(vals) >= 2:
                    se_v = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                elif generic_se_col is not None and generic_se_col < len(row):
                    sv, _ = _parse_float_and_ulp(row[generic_se_col])
                    se_v = sv if sv is not None else 0.0
                else:
                    se_v = se_inline if se_inline is not None else 0.0
                ci_v, _ = _parse_float_and_ulp(row[ci_col], allow_percent=False) if ci_col < len(row) else (None, 0.0)
                parsed_rows.append({
                    "row": int(block.row_offset + r_i),
                    "da": da,
                    "db": db,
                    "val": mean_v,
                    "se": se_v,
                    "ci": ci_v,
                })

            scale = 100.0 if (sample_vals and max(sample_vals) > 1.5) else 1.0
            for pr in parsed_rows:
                pr["eff"] = (1.0 - pr["val"] / scale) if is_viability_table else (pr["val"] / scale)
                pr["se_f"] = pr["se"] / scale

            single_a = [pr for pr in parsed_rows if pr["da"] > 0 and pr["db"] == 0]
            single_b = [pr for pr in parsed_rows if pr["da"] == 0 and pr["db"] > 0]
            combos = [pr for pr in parsed_rows if pr["da"] > 0 and pr["db"] > 0 and pr["ci"] is not None and 0 < pr["ci"] < 0.85]

            violations = []
            for cb in combos:
                cand_singles = [
                    s for s in single_a if s["da"] <= cb["da"] * (1.0 + 1e-9)
                ] + [
                    s for s in single_b if s["db"] <= cb["db"] * (1.0 + 1e-9)
                ]
                if not cand_singles:
                    continue
                best_s = max(cand_singles, key=lambda s: s["eff"] - 2.5 * s["se_f"])
                best_lower = best_s["eff"] - 2.5 * best_s["se_f"]
                comb_upper = cb["eff"] + 2.5 * cb["se_f"]
                min_gap = 0.05 if (cb["se_f"] == 0.0 and best_s["se_f"] == 0.0) else 0.0
                if comb_upper < best_lower - min_gap:
                    violations.append({
                        "row": cb["row"],
                        "dose_a": cb["da"],
                        "dose_b": cb["db"],
                        "ci": cb["ci"],
                        "E_AB": cb["eff"],
                        "SE_AB": cb["se_f"],
                        "best_single_dose": (best_s["da"], best_s["db"]),
                        "E_single": best_s["eff"],
                        "SE_single": best_s["se_f"],
                        "gap_after_2_5se": best_lower - comb_upper,
                    })
            if violations:
                v0 = violations[0]
                hits.append(
                    _make_hit(
                        rule=PHARMA_RULE,
                        file_name=block.file_name,
                        score=0.96,
                        summary=(
                            f"Impossible Chou-Talalay synergy claim (CI={v0['ci']:.3f} < 0.85) in {block.sheet_name}: "
                            f"combination inhibition ({v0['E_AB']*100:.1f}%) is strictly below single-agent "
                            f"({v0['E_single']*100:.1f}%) at same/lower dose across {len(violations)} row(s)"
                        ),
                        evidence={
                            "subtype": "chou_talalay_impossible_synergy",
                            "sheet": block.sheet_name,
                            "block": block.block_id,
                            "layout": "long_dose_table",
                            "n_violations": len(violations),
                            "examples": violations[:8],
                        },
                    )
                )

    # ------------------------------------------------------------------
    # 2B-ii: Exact +-0.5 ULP Bliss Independence Algebra
    # ------------------------------------------------------------------
    if "A" in eff_cols and "B" in eff_cols and (bliss_col is not None or (eob_col is not None and "AB" in eff_cols)):
        ea_c, eb_c = eff_cols["A"], eff_cols["B"]

        # Helper to check exact Bliss closure for either E_Bliss or EOB across valid scale/mode conventions
        if bliss_col is not None:
            hits.extend(_check_bliss_expected_column(block, ea_c, eb_c, bliss_col, is_viability_table))
        if eob_col is not None and "AB" in eff_cols:
            hits.extend(_check_excess_over_bliss_column(block, ea_c, eb_c, eff_cols["AB"], eob_col, is_viability_table))

    return hits


def _check_bliss_expected_column(
    block: TableBlock,
    ea_c: int,
    eb_c: int,
    bliss_c: int,
    is_viability_table: bool,
) -> list[dict[str, Any]]:
    """Verify exact +-0.5 ULP closure: E_Bliss = E_A + E_B - E_A * E_B (or V_A * V_B)."""
    triples: list[tuple[int, float, float, float, float, float, float]] = []
    for r_i, row in enumerate(block.rows):
        if max(ea_c, eb_c, bliss_c) >= len(row):
            continue
        va, ua = _parse_float_and_ulp(row[ea_c])
        vb, ub = _parse_float_and_ulp(row[eb_c])
        vbl, ubl = _parse_float_and_ulp(row[bliss_c])
        if va is None or vb is None or vbl is None:
            continue
        triples.append((r_i, va, ua, vb, ub, vbl, ubl))

    if len(triples) < 2:
        return []

    # Infer input/output scale strictly from magnitudes & headers so fractional [0,1] data
    # is never misinterpreted as 0.3% (which shrinks the a*b product by 100x and masks additive errors!).
    in_max = max(max(abs(t[1]), abs(t[3])) for t in triples)
    out_max = max(abs(t[5]) for t in triples)
    in_hdr = f"{block.headers[ea_c]} {block.headers[eb_c]}"
    out_hdr = block.headers[bliss_c]
    in_has_pct = bool(re.search(r"%|percent", in_hdr, re.IGNORECASE))
    out_has_pct = bool(re.search(r"%|percent", out_hdr, re.IGNORECASE))

    s_in_cands = (100.0,) if (in_max > 1.5 or (in_has_pct and in_max > 1.0)) else (1.0,)
    s_out_cands = (100.0,) if (out_max > 1.5 or (out_has_pct and out_max > 1.0)) else (1.0,)

    modes = [("inhib", s_in, s_out) for s_in in s_in_cands for s_out in s_out_cands]
    if is_viability_table:
        modes.extend([("viab", s_in, s_out) for s_in in s_in_cands for s_out in s_out_cands])

    best_eval = None
    for kind, s_in, s_out in modes:
        viols: list[dict[str, Any]] = []
        tot_err = 0.0
        max_err = 0.0
        for r_i, va, ua, vb, ub, vbl, ubl in triples:
            a = va / s_in
            b = vb / s_in
            ua_f = ua / s_in
            ub_f = ub / s_in
            # Skip scale combos that produce out-of-domain inputs (e.g. s_in=1 on percentage data 50%)
            if not (-0.25 <= a <= 1.25 and -0.25 <= b <= 1.25):
                viols = [{"invalid": True}] * (len(triples) + 1)
                tot_err = float("inf")
                break
            if kind == "inhib":
                pred_f = a + b - a * b
                # Exact partial derivatives |dg/da| = |1 - b|, |dg/db| = |1 - a|
                prop_u_f = abs(1.0 - b) * ua_f + abs(1.0 - a) * ub_f
            else:
                pred_f = a * b
                prop_u_f = abs(b) * ua_f + abs(a) * ub_f

            pred_out = pred_f * s_out
            # Exact +-0.5 ULP propagated bound (ubl, ua, ub are already half-ULPs!)
            # Add tiny float epsilon (1e-4 fractional / 1e-2 pct when full-precision floats have u=0)
            base_eps = 1e-4 * s_out if (ubl == 0.0 and ua == 0.0 and ub == 0.0) else 1e-7 * s_out
            tau = ubl + prop_u_f * s_out + base_eps
            err = abs(vbl - pred_out)
            tot_err += err / s_out
            max_err = max(max_err, err / s_out)
            if err > tau:
                viols.append({
                    "row": int(block.row_offset + r_i),
                    "E_A": va,
                    "E_B": vb,
                    "reported_bliss": vbl,
                    "expected_bliss": pred_out,
                    "abs_error": err,
                    "ulp_tolerance": tau,
                })
        cand = (len(viols), tot_err, max_err, kind, s_in, s_out, viols)
        if best_eval is None or (cand[0], cand[1]) < (best_eval[0], best_eval[1]):
            best_eval = cand

    if best_eval is None:
        return []
    n_viol, _, max_err_frac, kind, s_in, s_out, viols = best_eval
    if n_viol == 0 or (viols and "invalid" in viols[0]):
        return []
    # Require >= 2 violating rows OR 1 row with substantial error (> 2% fractional)
    if n_viol < 2 and max_err_frac <= 0.02:
        return []

    return [
        _make_hit(
            rule=PHARMA_RULE,
            file_name=block.file_name,
            score=min(0.97, 0.88 + 0.09 * (n_viol / len(triples))),
            summary=(
                f"Bliss Independence algebra breach in {block.sheet_name}: {n_viol}/{len(triples)} rows "
                f"violate exact +-0.5 ULP closure ({'E_A + E_B - E_A*E_B' if kind == 'inhib' else 'V_A*V_B'})"
            ),
            evidence={
                "subtype": "bliss_independence_algebra_violation",
                "sheet": block.sheet_name,
                "block": block.block_id,
                "target_col": block.headers[bliss_c],
                "best_convention": kind,
                "input_scale": s_in,
                "output_scale": s_out,
                "n_rows": len(triples),
                "n_violations": n_viol,
                "max_fractional_error": max_err_frac,
                "examples": viols[:8],
            },
        )
    ]


def _check_excess_over_bliss_column(
    block: TableBlock,
    ea_c: int,
    eb_c: int,
    eab_c: int,
    eob_c: int,
    is_viability_table: bool,
) -> list[dict[str, Any]]:
    """Verify exact +-0.5 ULP closure for Excess-over-Bliss (EOB = E_AB - E_Bliss)."""
    quads: list[tuple[int, float, float, float, float, float, float, float, float]] = []
    for r_i, row in enumerate(block.rows):
        if max(ea_c, eb_c, eab_c, eob_c) >= len(row):
            continue
        va, ua = _parse_float_and_ulp(row[ea_c])
        vb, ub = _parse_float_and_ulp(row[eb_c])
        vab, uab = _parse_float_and_ulp(row[eab_c])
        veob, ueob = _parse_float_and_ulp(row[eob_c])
        if va is None or vb is None or vab is None or veob is None:
            continue
        quads.append((r_i, va, ua, vb, ub, vab, uab, veob, ueob))

    if len(quads) < 2:
        return []

    in_max = max(max(abs(q[1]), abs(q[3]), abs(q[5])) for q in quads)
    out_max = max(abs(q[7]) for q in quads)
    in_hdr = f"{block.headers[ea_c]} {block.headers[eb_c]} {block.headers[eab_c]}"
    out_hdr = block.headers[eob_c]
    in_has_pct = bool(re.search(r"%|percent", in_hdr, re.IGNORECASE))
    out_has_pct = bool(re.search(r"%|percent", out_hdr, re.IGNORECASE))

    s_in_cands = (100.0,) if (in_max > 1.5 or (in_has_pct and in_max > 1.0)) else (1.0,)
    s_out_cands = (100.0,) if (out_max > 1.5 or out_has_pct) else (1.0,)
    if not out_has_pct and out_max <= 1.5 and s_in_cands == (100.0,):
        s_out_cands = (1.0, 100.0)

    modes = [
        ("inhib", s_in, s_out, sgn)
        for s_in in s_in_cands
        for s_out in s_out_cands
        for sgn in (1.0,)
    ]
    if is_viability_table:
        modes.extend([
            ("viab", s_in, s_out, sgn)
            for s_in in s_in_cands
            for s_out in s_out_cands
            for sgn in (1.0, -1.0)
        ])

    best_eval = None
    for kind, s_in, s_out, sgn in modes:
        viols: list[dict[str, Any]] = []
        tot_err = 0.0
        max_err = 0.0
        for r_i, va, ua, vb, ub, vab, uab, veob, ueob in quads:
            a, b, ab = va / s_in, vb / s_in, vab / s_in
            ua_f, ub_f, uab_f = ua / s_in, ub / s_in, uab / s_in
            if not (-0.25 <= a <= 1.25 and -0.25 <= b <= 1.25 and -0.25 <= ab <= 1.25):
                viols = [{"invalid": True}] * (len(quads) + 1)
                tot_err = float("inf")
                break
            if kind == "inhib":
                bliss_f = a + b - a * b
                pred_f = ab - bliss_f
                prop_u_f = uab_f + abs(1.0 - b) * ua_f + abs(1.0 - a) * ub_f
            else:
                bliss_f = a * b
                pred_f = sgn * (bliss_f - ab)
                prop_u_f = uab_f + abs(b) * ua_f + abs(a) * ub_f

            pred_out = pred_f * s_out
            base_eps = 1e-4 * s_out if (ueob == 0.0 and ua == 0.0 and ub == 0.0 and uab == 0.0) else 1e-7 * s_out
            tau = ueob + prop_u_f * s_out + base_eps
            err = abs(veob - pred_out)
            tot_err += err / s_out
            max_err = max(max_err, err / s_out)
            if err > tau:
                viols.append({
                    "row": int(block.row_offset + r_i),
                    "E_A": va,
                    "E_B": vb,
                    "E_AB": vab,
                    "reported_eob": veob,
                    "expected_eob": pred_out,
                    "abs_error": err,
                    "ulp_tolerance": tau,
                })
        cand = (len(viols), tot_err, max_err, kind, s_in, s_out, viols)
        if best_eval is None or (cand[0], cand[1]) < (best_eval[0], best_eval[1]):
            best_eval = cand

    if best_eval is None:
        return []
    n_viol, _, max_err_frac, kind, s_in, s_out, viols = best_eval
    if n_viol == 0 or (viols and "invalid" in viols[0]):
        return []
    if n_viol < 2 and max_err_frac <= 0.02:
        return []

    return [
        _make_hit(
            rule=PHARMA_RULE,
            file_name=block.file_name,
            score=min(0.97, 0.88 + 0.09 * (n_viol / len(quads))),
            summary=(
                f"Excess-over-Bliss algebra breach in {block.sheet_name}: {n_viol}/{len(quads)} rows "
                f"violate exact +-0.5 ULP closure (E_AB - E_Bliss)"
            ),
            evidence={
                "subtype": "bliss_excess_algebra_violation",
                "sheet": block.sheet_name,
                "block": block.block_id,
                "target_col": block.headers[eob_c],
                "best_convention": kind,
                "input_scale": s_in,
                "output_scale": s_out,
                "n_rows": len(quads),
                "n_violations": n_viol,
                "max_fractional_error": max_err_frac,
                "examples": viols[:8],
            },
        )
    ]


# ---------------------------------------------------------------------------
# Cross-sheet reported IC50 lookup (within the same workbook / XML tables)
# ---------------------------------------------------------------------------


def _collect_reported_ic50_map(blocks: list[TableBlock]) -> dict[str, dict[str, Any]]:
    """Collect compound -> reported IC50/EC50 from summary tables in the same workbook/paper."""
    out: dict[str, dict[str, Any]] = {}
    for blk in blocks:
        ic_cols = [
            ci for ci, h in enumerate(blk.headers)
            if _IC50_LABEL_RX.search(h) and not _PIC50_OR_LOG_IC50_RX.search(h)
        ]
        if not ic_cols or len(blk.headers) > 12:
            continue
        # Only use compact summary tables (where col 0 is compound/drug name, not dose)
        if _DOSE_HEADER_RX.search(blk.headers[0]):
            continue
        ic_ci = ic_cols[0]
        ic_hdr = blk.headers[ic_ci]
        ic_unit = _extract_unit(ic_hdr)
        is_ec = bool(_EC50_OR_PARTIAL_RX.search(ic_hdr))
        kind_m = _IC50_LABEL_RX.search(ic_hdr)
        kind_str = kind_m.group(0) if kind_m else "IC50"
        for row in blk.rows:
            if len(row) <= ic_ci:
                continue
            cname = _clean_str(row[0])
            if not cname or len(cname) < 2 or len(cname) > 40:
                continue
            if _CONTROL_LABEL_RX.fullmatch(cname):
                continue
            v, u = _parse_conc_value(row[ic_ci])
            if v is not None and v > 0:
                out.setdefault(
                    cname.lower(),
                    {
                        "kind": kind_str,
                        "value": v,
                        "unit": u or ic_unit,
                        "is_ec50_or_rel": is_ec,
                    },
                )
    return out


# ---------------------------------------------------------------------------
# Sheet / table quick pre-screen for speed
# ---------------------------------------------------------------------------

_PRESCREEN_RX = re.compile(
    r"(?:\b(?:ct|cq|dct|ddct|gapdh|actb|18s|u6|rplp0|b2m|hprt1?|tbp|36b4|qpcr|rt[- ]?pcr|"
    r"fold\s*change|foldchange|relative\s*(?:mrna|expression)|"
    r"ic\s*50|ec\s*50|gi\s*50|viab|inhibit|cytotox|bliss|eob|chou|combination\s*index|\bci\b|synergy|conc|dose)\b|"
    r"2\s*\^\s*\(?-|(?:Δ|∆)\s*c[tq]|\[[^\]]+\])",
    re.IGNORECASE,
)


def _grid_needs_scan(sheet_name: str, grid: list[list[Any]]) -> bool:
    """Fast pre-screen on sheet name + first 30 rows to skip unrelated sheets in <0.1 ms."""
    if _PRESCREEN_RX.search(sheet_name):
        return True
    parts: list[str] = []
    for row in grid[:30]:
        for c in row[:40]:
            if isinstance(c, str) and c and len(c) <= 120:
                parts.append(c)
    if not parts:
        return False
    return bool(_PRESCREEN_RX.search(" | ".join(parts)))


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def scan_paper(
    files: Iterable[Path | str],
    *,
    xml: Path | str | Iterable[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Run qPCR (Livak/Pfaffl & Jensen) and Pharmacology (4PL IC50 & Synergy) detectors.

    Parameters
    ----------
    files:
        Iterable of ``Path`` (or ``str``) paths to supplemental tables
        (``.xlsx``, ``.csv``, ``.tsv``) and optionally JATS XML files.
    xml:
        Optional path (or iterable of paths) to JATS XML file(s) for table
        extraction and document context.
    """
    file_paths = [Path(f) for f in files if f is not None]
    xml_paths: list[Path] = []
    if xml is not None:
        if isinstance(xml, (str, Path)):
            xml_paths.append(Path(xml))
        else:
            xml_paths.extend(Path(x) for x in xml if x is not None)
    for fp in file_paths:
        if fp.suffix.lower() in XML_EXTS and fp not in xml_paths:
            xml_paths.append(fp)

    all_blocks: list[TableBlock] = []
    doc_contexts: list[str] = []

    # 1) JATS XML tables & document context
    for xp in xml_paths:
        tables, dctx = _extract_jats_tables_and_context(xp)
        if dctx:
            doc_contexts.append(dctx)
        for tbl in tables:
            tctx = f"{tbl.get('caption', '')} | {tbl.get('doc_context', '')[:400]}"
            if _grid_needs_scan(f"{tbl['name']} {tbl.get('caption', '')}", tbl["rows"]):
                all_blocks.extend(
                    _split_sheet_into_blocks(xp.name, tbl["name"], tbl["rows"], extra_context=tctx)
                )

    paper_ctx = " ".join(doc_contexts)[:600]

    # 2) Tabular Source Data (.xlsx, .csv, .tsv)
    for fp in file_paths:
        ext = fp.suffix.lower()
        if ext not in TABULAR_EXTS or not fp.is_file():
            continue
        sheets = _load_xlsx(fp) if ext == ".xlsx" else _load_delimited(fp)
        for sheet_name, grid in sheets:
            if not _grid_needs_scan(sheet_name, grid):
                continue
            all_blocks.extend(
                _split_sheet_into_blocks(fp.name, sheet_name, grid, extra_context=paper_ctx)
            )

    if not all_blocks:
        return []

    reported_ic50_map = _collect_reported_ic50_map(all_blocks)

    hits: list[dict[str, Any]] = []
    for blk in all_blocks:
        if len(hits) >= MAX_HITS_PER_PAPER:
            break
        hits.extend(_check_qpcr_block(blk))
        if len(hits) >= MAX_HITS_PER_PAPER:
            break
        hits.extend(_check_dose_response_block(blk, reported_ic50_map))
        if len(hits) >= MAX_HITS_PER_PAPER:
            break
        hits.extend(_check_synergy_and_bliss_block(blk))

    return hits[:MAX_HITS_PER_PAPER]
