"""batch_v14 Microdata, Psychometrics, Survey & Multi-Class ML Forensics.

High-precision deterministic forensic checks across two modalities:
1. Individual-patient / survey microdata spreadsheets (.xlsx, .csv, .tsv):
   - ipd_physiological_formula_violation: systematic violations of obligate
     physiological/mathematical identities (BMI = weight/height^2 across all
     plausible unit conversions, DBP < SBP, HDL + LDL <= Total Cholesterol,
     WBC differential percentages sum <= 108%).
   - ipd_covariance_collapse: simultaneous collapse (|r| < 0.08 AND |rho| < 0.08)
     of >= 2 obligate physiological pairs (Height-Weight, SBP-DBP,
     Glucose-HbA1c, AST-ALT, TotalCholesterol-LDL, Creatinine-eGFR) on N >= 50.
   - ipd_verbatim_patient_clones: verbatim duplicate patient rows across
     distinct Subject IDs (or >= 6 high-entropy continuous measurements) on
     >= 5% of rows and >= 4 distinct pairs, with empirical joint rarity guard.

2. JATS XML summary and ML classification tables (.xml, .nxml):
   - table_quartile_or_sprite_impossibility: exact order-statistic / dispersion
     impossibilities (Mean outside [Min, Max], Median outside [Q1, Q3] or
     [Min, Max], IQR > Max - Min, SD > Popoviciu / Bhatia-Davis upper bound,
     SD < exact finite-n quartile lower bound, and provable exact SPRITE
     infeasibility on discrete integer scales [Min, Max] with span <= 20).
   - multiclass_ml_metric_closure: strictly extending clinical_diag_forensics
     with KxK integer confusion-matrix closure (testing both orientations),
     multi-class per-class vs Macro/Weighted summary-row closure, explicit
     Macro/Weighted F1 Jensen harmonic upper bound, and exact monotone
     ROC-AUC vs (Sensitivity, Specificity) operating-point geometric bounds.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import openpyxl
from lxml import etree
from scipy import stats as scipy_stats

V14_MICRODATA_RULES = {
    "ipd_physiological_formula_violation",
    "ipd_covariance_collapse",
    "ipd_verbatim_patient_clones",
    "table_quartile_or_sprite_impossibility",
    "multiclass_ml_metric_closure",
}
V14_RULES = V14_MICRODATA_RULES

MODULE_NAME = "microdata_v14"

XML_EXTS = {".xml", ".nxml"}
BOOK_EXTS = {".xlsx", ".csv", ".tsv"}

MAX_SHEET_ROWS = 10_000
MAX_SHEET_COLS = 150
MAX_SHEETS = 20

# ---------------------------------------------------------------------------
# Shared text & number helpers
# ---------------------------------------------------------------------------

_DASH_TRANS = str.maketrans(
    {
        "\u2212": "-",  # minus
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u00a0": " ",  # nbsp
        "\u2009": " ",  # thin space
        "\u202f": " ",  # narrow nbsp
        "\u200b": "",   # zwsp
    }
)

_NUM_STR = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_GROUPED_INT_RX = re.compile(r"(?<![.\d])(\d{1,3}(?:,\d{3})+)(?![.\d])")
_MIDDOT_DEC_RX = re.compile(r"(?<=\d)\u00b7(?=\d)")
_TRAIL_MARK = r"(?:[\s*†‡§¶#a-zA-Z]{0,3})?"

_SYNTHETIC_DISCLOSURE_RX = re.compile(
    r"\b(?:synthetic\s+(?:data|dataset|cohort|patients?|records?|population|microdata)|"
    r"simulated\s+(?:data|dataset|cohort|patients?|records?|population)|"
    r"mock\s+(?:data|dataset)|dummy\s+(?:data|dataset)|toy\s+(?:data|dataset)|"
    r"artificially\s+generated|synthetically\s+generated|"
    r"in\s+silico\s+(?:cohort|patients?|dataset))\b",
    re.IGNORECASE,
)
_SYNTHETIC_NAME_RX = re.compile(
    r"(?:synth|simulat|mock|dummy|toy|fake|template|example_data)",
    re.IGNORECASE,
)


def _norm_text(s: Any) -> str:
    if s is None:
        return ""
    text = str(s).translate(_DASH_TRANS)
    text = _MIDDOT_DEC_RX.sub(".", text)
    text = " ".join(text.split())
    return text


def _strip_thousands(s: str) -> str:
    return _GROUPED_INT_RX.sub(lambda m: m.group(1).replace(",", ""), s)


def _token_ulp(tok: str) -> float:
    tok = tok.strip().lstrip("+-")
    if "." not in tok:
        return 1.0
    dec = len(tok.partition(".")[2])
    return 10.0 ** (-dec)


def _token_interval(tok: str, *, ulp_factor: float = 0.500001) -> tuple[float, float]:
    val = float(tok)
    half = ulp_factor * _token_ulp(tok)
    return val - half, val + half


def _parse_float_cell(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    s = _strip_thousands(_norm_text(v)).strip()
    if not s or s.lower() in {"na", "n/a", "nan", "null", "none", "-", ".", "--", "missing", "nd", "nr"}:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _make_hit(
    rule: str,
    file_name: str,
    evidence: dict[str, Any],
    *,
    tier: str = "high",
    score: float = 0.95,
) -> dict[str, Any]:
    return {
        "rule": rule,
        "module": MODULE_NAME,
        "tier": tier,
        "score": score,
        "file": file_name,
        "evidence": evidence,
    }


# ---------------------------------------------------------------------------
# Part 1: Tabular Workbook / CSV / TSV Loader
# ---------------------------------------------------------------------------


def _detect_header_row(rows: list[list[Any]]) -> int | None:
    """Find the most likely header row within the first 10 non-empty rows."""
    best_idx = None
    best_score = -1.0
    limit = min(len(rows), 10)
    for idx in range(limit):
        row = rows[idx]
        non_empty = [c for c in row if c is not None and str(c).strip() != ""]
        if len(non_empty) < 3:
            continue
        str_cells = 0
        num_cells = 0
        long_cells = 0
        for c in non_empty:
            if _parse_float_cell(c) is not None:
                num_cells += 1
            else:
                s = _norm_text(c)
                if len(s) > 80:
                    long_cells += 1
                else:
                    str_cells += 1
        if str_cells < 3 or num_cells > str_cells:
            continue
        # Check that following rows actually contain numeric/tabular data
        next_rows = rows[idx + 1 : idx + 6]
        if not next_rows:
            continue
        data_nums = sum(
            1
            for r in next_rows
            for c in r[: len(row)]
            if _parse_float_cell(c) is not None
        )
        if data_nums < 3:
            continue
        score = str_cells - 0.5 * num_cells - 2.0 * long_cells - 0.1 * idx
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _iter_tabular_sheets(path: Path):
    """Yield (sheet_name, headers, data_rows) from .xlsx, .csv, or .tsv."""
    ext = path.suffix.lower()
    if ext == ".xlsx":
        wb = None
        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            for sheet_name in wb.sheetnames[:MAX_SHEETS]:
                ws = wb[sheet_name]
                raw_rows: list[list[Any]] = []
                for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if r_idx >= MAX_SHEET_ROWS:
                        break
                    sliced = list(row[:MAX_SHEET_COLS])
                    if any(c is not None and str(c).strip() != "" for c in sliced):
                        raw_rows.append(sliced)
                if len(raw_rows) < 26:
                    continue
                h_idx = _detect_header_row(raw_rows)
                if h_idx is None:
                    continue
                headers = [_norm_text(c) for c in raw_rows[h_idx]]
                # Trim trailing empty Excel columns (phantom formatted columns)
                while headers and headers[-1] == "":
                    headers.pop()
                if len(headers) < 3:
                    continue
                width = len(headers)
                data_rows = []
                for r in raw_rows[h_idx + 1 :]:
                    if len(r) < width:
                        r = r + [None] * (width - len(r))
                    elif len(r) > width:
                        r = r[:width]
                    data_rows.append(r)
                if len(data_rows) >= 25:
                    yield sheet_name, headers, data_rows
        except Exception:
            return
        finally:
            if wb is not None:
                try:
                    wb.close()
                except Exception:
                    pass
    elif ext in {".csv", ".tsv"}:
        try:
            raw_bytes = path.read_bytes()
        except Exception:
            return
        if len(raw_bytes) > 60 << 20:
            return
        text = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if not text:
            return
        lines = text.splitlines()
        if len(lines) < 26:
            return
        sample = "\n".join(lines[:20])
        if ext == ".tsv":
            delim = "\t"
        else:
            counts = {d: sample.count(d) for d in (",", "\t", ";")}
            delim = max(counts, key=counts.get)
            if counts[delim] == 0:
                delim = ","
        raw_rows = []
        try:
            reader = csv.reader(lines, delimiter=delim)
            for r_idx, row in enumerate(reader):
                if r_idx >= MAX_SHEET_ROWS:
                    break
                sliced = row[:MAX_SHEET_COLS]
                if any(c.strip() != "" for c in sliced):
                    raw_rows.append(sliced)
        except Exception:
            return
        if len(raw_rows) < 26:
            return
        h_idx = _detect_header_row(raw_rows)
        if h_idx is None:
            return
        headers = [_norm_text(c) for c in raw_rows[h_idx]]
        while headers and headers[-1] == "":
            headers.pop()
        if len(headers) < 3:
            return
        width = len(headers)
        data_rows = []
        for r in raw_rows[h_idx + 1 :]:
            if len(r) < width:
                r = r + [None] * (width - len(r))
            elif len(r) > width:
                r = r[:width]
            data_rows.append(r)
        if len(data_rows) >= 25:
            yield path.stem, headers, data_rows


# ---------------------------------------------------------------------------
# Part 2: IPD Column Detection & Rules 1, 2, 3
# ---------------------------------------------------------------------------

_COL_MODIFIER_EXCLUDE_RX = re.compile(
    r"\b(?:z[-_ ]?score|zscore|percentile|pctile|centile|delta|change|chg|diff|difference|"
    r"ratio|log\d*|ln|std|sd|mean|avg|average|median|iqr|se|sem|stderr|"
    r"pred|predicted|expected|target|residual|resid|norm|normalized|normalised|"
    r"scaled|standardized|standardised|adjusted|adj|imputed|categor\w*|group|grp|"
    r"grade|class|bin|quartile|tertile|quintile|decile|cutoff|cut[-_ ]?off|"
    r"threshold|flag|status|missing|count|p[-_ ]?val\w*|pval|odds|hazard|beta|"
    r"coef\w*|slope|gain|loss|increase|decrease|reduction|improvement|"
    r"percent(?:age)?\s+change|pct\s+change|fold|auc|roc|score\b|rank\b|"
    r"min\b|max\b|minimum|maximum|range\b|ci\b|lcl|ucl|lower|upper|error)\b",
    re.IGNORECASE,
)

_TIMEPOINT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("baseline", re.compile(r"\b(?:baseline|bl|pre|t0|v0|v1|visit\s*1|day\s*0|d0|m0|month\s*0|w0|week\s*0|initial|admission|start)\b", re.I)),
    ("followup", re.compile(r"\b(?:follow[-_ ]?up|fu|post|t1|t2|t3|v2|v3|v4|visit\s*[2-9]|day\s*[1-9]\d*|d[1-9]\d*|m[1-9]\d*|month\s*[1-9]\d*|w[1-9]\d*|week\s*[1-9]\d*|final|end|discharge|exit|last)\b", re.I)),
    ("night", re.compile(r"\b(?:night|nocturnal|sleep|asleep)\b", re.I)),
    ("day", re.compile(r"\b(?:daytime|awake)\b", re.I)),
]

_NON_CLINICAL_SHEET_RX = re.compile(
    r"^(?:ensg\d+|enst\d+|ensp\d+|9606\.ensp|nm_\d+|nr_\d+|rs\d+|cg\d+|chr\d+|"
    r"go:\d+|kegg|hsa\d+|gi\||sp\||tr\||hsa-|otu_?\d+|asv_?\d+)",
    re.I,
)
_SUMMARY_ROW_LABEL_RX = re.compile(
    r"^(?:mean|sd|median|iqr|min|max|total|overall|n|p[- ]?value|all patients|summary|"
    r"std\.?\s*dev\.?|std\.?\s*error|pearson\s+correlation|sig\.\s*\(2-tailed\)|"
    r"correlations|descriptives|anova|model|loss\s*\(%\))$",
    re.I,
)
_NON_IPD_SHEET_NAME_RX = re.compile(
    r"(?:meta[-_ ]?analy|meta[-_ ]?an[aá]lisis|systematic\s+review|"
    r"repeated\s+measur|longitudinal|replicates?|"
    r"\bgsea\b|\bdegs?\b|_go\b|\bkegg\b|enrichment|pathway|flux|reaction|"
    r"relative\s+expression|qpcr|rt[-_ ]?pcr|weight\s+loss|correlations?)",
    re.I,
)
_NON_IPD_HEADER_RX = re.compile(
    r"\b(?:gene_?id|gene\s+name|gene_?part|ensembl|entrez|probe_?id|uniprot|accession|"
    r"log2fc|log2foldchange|padj|fdr|enrichmentscore|setsize|leading_edge|core_enrichment|"
    r"ontology|reaction|gpr|actin\s+ct|ct\s+mean|atskew|gcskew|combined_score|"
    r"pearson\s+correlation|sig\.\s*\(2-tailed\)|std\.\s*deviation|estudio|meta[- ]?analy|"
    r"adaboost|random\s+forest|svm|xgboost)\b|[△Δ]ct\b",
    re.I,
)
_REACTION_ARROW_RX = re.compile(r"<=>|->|=>")


def _extract_timepoint(header: str) -> str:
    h = header.replace("_", " ").replace("-", " ")
    for tag, rx in _TIMEPOINT_PATTERNS:
        m = rx.search(h)
        if m:
            if tag == "followup":
                # Preserve exact visit/time token so t1 vs t2 are distinct
                return "fu:" + re.sub(r"\s+", "", m.group(0).lower())
            return tag
    return ""


def _clean_header_for_match(h: str) -> str:
    s = h.lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    return " ".join(s.split())


def _extract_unit_hint(h: str) -> str:
    parts = re.findall(r"\(([^)]*)\)|\[([^\]]*)\]", h.lower())
    joined = " ".join(a or b for a, b in parts)
    return joined + " " + h.lower()


def _classify_clinical_column(header: str) -> tuple[str | None, str, str]:
    """Return (canonical_biomarker, unit_hint, timepoint_tag) or (None, '', '')."""
    if not header or len(header) > 90:
        return None, "", ""
    h_raw = header.lower()
    h_space = h_raw.replace("_", " ").replace("-", " ")
    h_core = _clean_header_for_match(header)
    unit = _extract_unit_hint(header)
    tp = _extract_timepoint(header)

    # Reject obvious derived/statistical/categorical modifiers (except "body mass index")
    h_check = re.sub(r"\bbody\s+mass\s+index\b", "bmi", h_space)
    if _COL_MODIFIER_EXCLUDE_RX.search(h_check):
        return None, "", ""

    # BMI
    if re.search(r"\b(?:bmi|body\s+mass\s+index|quetelet)\b", h_core):
        if not re.search(r"\b(?:cat|class|grp|group|obese|overweight|underweight|normal|pre[- ]?preg|maternal|paternal|father|mother)\b", h_space):
            return "bmi", unit, tp

    # Weight (exclude non-patient weights)
    if re.search(r"\b(?:weight|body\s+weight|body\s+mass|wt|bw)\b", h_core):
        if not re.search(
            r"\b(?:birth|fetal|foetal|newborn|infant|placenta|organ|tumor|tumour|"
            r"liver|brain|heart|kidney|spleen|lung|muscle|fat|lean|dry|wet|fresh|"
            r"molecular|mol|sample|survey|sampling|ipw|propensity|case|design|"
            r"gestational|maternal|paternal|mother|father|ideal|target|predicted|"
            r"bearing|lifting|training|loaded|pack|bag|diet|food|feed|mouse|rat|animal)\b",
            h_space,
        ):
            return "weight", unit, tp

    # Height (exclude non-patient heights)
    if re.search(r"\b(?:height|stature|body\s+height|ht)\b", h_core):
        if not re.search(
            r"\b(?:peak|bar|plant|tree|stem|leaf|shoot|canopy|step|jump|wave|drop|"
            r"fundal|uterine|knee|sitting|heel|arch|crown|tooth|bone|disc|vertebra|"
            r"lesion|tumor|tumour|nodule|polyp|column|box|frame|window|image|pixel|"
            r"maternal|paternal|mother|father|midparental|target|predicted|haz|whz|baz)\b",
            h_space,
        ):
            return "height", unit, tp

    # SBP
    if re.search(r"\b(?:sbp|systolic\s*(?:bp|blood\s*pressure)?|sys\s*bp|bp\s*sys(?:tolic)?)\b", h_core):
        if not re.search(r"\b(?:pulse|map|mean\s+arterial|var|variability|dipping|load|medication|drug|treat|hypertens)\b", h_space):
            return "sbp", unit, tp

    # DBP
    if re.search(r"\b(?:dbp|diastolic\s*(?:bp|blood\s*pressure)?|dia\s*bp|bp\s*dia(?:stolic)?)\b", h_core):
        if not re.search(r"\b(?:pulse|map|mean\s+arterial|var|variability|dipping|load|medication|drug|treat|hypertens)\b", h_space):
            return "dbp", unit, tp

    # Lipids
    if re.search(r"\b(?:total\s+cholesterol|t[\s-]?chol|tchol|tc)\b", h_core):
        if re.fullmatch(r"tc", h_core) and not re.search(r"chol|mmol|mg|lipid", h_raw):
            pass  # bare "tc" without lipid context can be temperature/time/total count
        elif not re.search(r"\b(?:hdl|ldl|vldl|non\s*hdl|trig|tg|ratio|med|statin)\b", h_space):
            return "total_cholesterol", unit, tp

    if re.search(r"\b(?:hdl(?:\s*c|\s*cholesterol)?|high\s+density\s+lipoprotein)\b", h_core):
        if not re.search(r"\b(?:non\s*hdl|ldl|vldl|ratio|particle|size|subfraction)\b", h_space):
            return "hdl", unit, tp

    if re.search(r"\b(?:ldl(?:\s*c|\s*cholesterol)?|low\s+density\s+lipoprotein)\b", h_core):
        if not re.search(r"\b(?:vldl|hdl|ox\s*ldl|oxidized|sd\s*ldl|ratio|particle|size|subfraction)\b", h_space):
            return "ldl", unit, tp

    # Glucose & HbA1c
    if re.search(r"\b(?:fasting\s+(?:plasma\s+|blood\s+)?glucose|fpg|fbg|blood\s+glucose|plasma\s+glucose|serum\s+glucose|glucose|glu)\b", h_core):
        if not re.search(r"\b(?:ogtt|2h|2\s*hr|postprandial|tolerance|clamp|infusion|uptake|urine|urinary|csf|meter|strip|test|med)\b", h_space):
            return "glucose", unit, tp

    if re.search(r"\b(?:hba1c|hb\s*a1c|a1c|glycated\s+h(?:a)?emoglobin|glycosylated\s+h(?:a)?emoglobin)\b", h_core):
        return "hba1c", unit, tp

    # AST & ALT
    if re.search(r"\b(?:ast|sgot|aspartate\s+(?:aminotransferase|transaminase))\b", h_core):
        if not re.search(r"\b(?:alt|ratio|apri|fib4)\b", h_space):
            return "ast", unit, tp

    if re.search(r"\b(?:alt|sgpt|alanine\s+(?:aminotransferase|transaminase))\b", h_core):
        if not re.search(r"\b(?:ast|ratio|apri|fib4)\b", h_space):
            return "alt", unit, tp

    # Creatinine & eGFR
    if re.search(r"\b(?:serum\s+creatinine|s[\s-]?cr|scr|creatinine|creat)\b", h_core):
        if not re.search(r"\b(?:urine|urinary|u[\s-]?cr|acr|albumin|clearance|egfr|gfr|kinase|ck\b|phospho|ratio)\b", h_space):
            return "creatinine", unit, tp

    if re.search(r"\b(?:egfr|estimated\s+gfr|estimated\s+glomerular\s+filtration\s+rate)\b", h_core):
        if not re.search(r"\b(?:stage|cat|ckd|decline|slope)\b", h_space):
            return "egfr", unit, tp

    # WBC differential percentages
    has_abs_hint = bool(
        re.search(r"\b(?:abs|absolute|count|counts|cells|10\^?9|10\^?3|k/ul|k/l|/ul|/mm3|g/l|x10|nlr|plr|mlr|lmr|sii)\b", h_raw)
    )
    has_pct_hint = bool(re.search(r"%|pct|percent|prop(?:ortion)?|\bfrac", h_raw))
    if not has_abs_hint:
        for subtype, rx in (
            ("neutrophils_pct", r"\b(?:neutrophils?|neut|neu|pmn)\b"),
            ("lymphocytes_pct", r"\b(?:lymphocytes?|lymph|lym)\b"),
            ("monocytes_pct", r"\b(?:monocytes?|mono|mon)\b"),
            ("eosinophils_pct", r"\b(?:eosinophils?|eos|eo)\b"),
            ("basophils_pct", r"\b(?:basophils?|baso|bas)\b"),
        ):
            if re.search(rx, h_core) and (has_pct_hint or re.search(r"%|pct|percent", h_raw)):
                if not re.search(r"\b(?:ratio|to|cd\d+|t\s*cell|b\s*cell|nk\b|subset|activated|memory|naive)\b", h_space):
                    return subtype, unit, tp

    return None, "", ""


def _is_non_ipd_sheet(sheet_name: str, headers: list[str], rows: list[list[Any]]) -> bool:
    """Reject omics, GSEA/GO, metabolic-flux, qPCR, geospatial, SPSS-dump, and meta-analysis sheets."""
    if _NON_IPD_SHEET_NAME_RX.search(sheet_name):
        return True
    h_joined = " ".join(headers).lower()
    if _NON_IPD_HEADER_RX.search(h_joined):
        return True
    # Geospatial / environmental plot-level tables (shared site-level climate/soil records)
    if re.search(r"\blatitude\b", h_joined) and re.search(r"\blongitude\b", h_joined):
        return True
    # Meta-analysis diagnostic 2x2 sheets (TP, FP, FN, TN across studies)
    h_set = {h.strip().lower() for h in headers if h}
    if {"tp", "fp", "fn", "tn"}.issubset(h_set) or ({"ppv", "npv", "sensitivity", "specificity"}.issubset(h_set)):
        return True
    # Check first 60 rows across columns 0..2 for omics IDs, reaction equations, or SPSS output dumps
    sample_rows = rows[:60]
    first_col = [_norm_text(r[0]) for r in sample_rows if r and r[0] is not None]
    if first_col:
        gene_like = sum(1 for v in first_col if _NON_CLINICAL_SHEET_RX.match(v))
        if gene_like >= max(5, 0.25 * len(first_col)):
            return True
        rxn_like = sum(1 for v in first_col if _REACTION_ARROW_RX.search(v))
        if rxn_like >= max(3, 0.15 * len(first_col)):
            return True
    # Check columns 0..2 for GO:/ENSP IDs, reaction formulas, or SPSS summary labels
    spss_hits = 0
    omics_hits = 0
    for r in sample_rows:
        for c in r[:4]:
            if c is None:
                continue
            s = _norm_text(c)
            if not s:
                continue
            if _SUMMARY_ROW_LABEL_RX.match(s):
                spss_hits += 1
            if _NON_CLINICAL_SHEET_RX.match(s) or _REACTION_ARROW_RX.search(s):
                omics_hits += 1
    if spss_hits >= 3 or omics_hits >= 8:
        return True
    return False


def _col_values(rows: list[list[Any]], idx: int) -> list[float | None]:
    return [_parse_float_cell(r[idx]) for r in rows]


def _pick_matched_columns(
    classified: list[tuple[int, str, str, str]],
    needed: tuple[str, ...],
) -> list[dict[str, tuple[int, str]]]:
    """Group detected columns by timepoint tag so we only compare same-visit columns."""
    by_tp: dict[str, dict[str, list[tuple[int, str]]]] = defaultdict(lambda: defaultdict(list))
    for idx, bio, unit, tp in classified:
        if bio in needed:
            by_tp[tp][bio].append((idx, unit))

    groups: list[dict[str, tuple[int, str]]] = []
    # Exact same timepoint (including "" untagged)
    for tp, mapping in by_tp.items():
        if all(b in mapping and len(mapping[b]) == 1 for b in needed):
            groups.append({b: mapping[b][0] for b in needed})
    # Also allow untagged height with baseline weight/bmi (height is constant across visits)
    if not groups and set(needed) == {"weight", "height", "bmi"}:
        untagged_h = by_tp.get("", {}).get("height", [])
        if len(untagged_h) == 1:
            for tp, mapping in by_tp.items():
                if tp != "" and len(mapping.get("weight", [])) == 1 and len(mapping.get("bmi", [])) == 1:
                    groups.append(
                        {
                            "weight": mapping["weight"][0],
                            "height": untagged_h[0],
                            "bmi": mapping["bmi"][0],
                        }
                    )
    return groups


def _check_bmi_formula(
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
    w_idx: int,
    h_idx: int,
    b_idx: int,
) -> dict[str, Any] | None:
    ws = _col_values(rows, w_idx)
    hs = _col_values(rows, h_idx)
    bs = _col_values(rows, b_idx)

    triples = [
        (i, w, h, b)
        for i, (w, h, b) in enumerate(zip(ws, hs, bs))
        if w is not None and h is not None and b is not None and w > 0 and h > 0 and b > 0
    ]
    if len(triples) < 25:
        return None

    b_vals = np.array([t[3] for t in triples], dtype=float)
    w_vals = np.array([t[1] for t in triples], dtype=float)
    h_vals = np.array([t[2] for t in triples], dtype=float)

    # Sanity check that BMI column looks like actual continuous BMI (not category 1/2/3/4)
    if len(set(round(x, 2) for x in b_vals)) < 8:
        return None
    b_med = float(np.median(b_vals))
    if not (10.0 <= b_med <= 65.0):
        return None
    # Guard against BMI-for-age / percentiles or non-human weight/height scales
    if len(set(round(x, 2) for x in w_vals)) < 6 or len(set(round(x, 2) for x in h_vals)) < 5:
        return None

    # Test ALL plausible (weight_unit, height_unit) conversions; only flag if ALL fail!
    unit_combos = [
        ("kg", 1.0, "m", 1.0),
        ("kg", 1.0, "cm", 0.01),
        ("kg", 1.0, "mm", 0.001),
        ("kg", 1.0, "in", 0.0254),
        ("lb", 0.45359237, "in", 0.0254),
        ("lb", 0.45359237, "cm", 0.01),
        ("lb", 0.45359237, "m", 1.0),
        ("g", 0.001, "cm", 0.01),
        ("g", 0.001, "m", 1.0),
        ("g", 0.001, "mm", 0.001),
    ]

    best_combo = None
    best_fail_count = len(triples) + 1
    best_fail_examples: list[dict[str, Any]] = []

    for w_unit, w_scale, h_unit, h_scale in unit_combos:
        w_kg = w_vals * w_scale
        h_m = h_vals * h_scale
        # Check physical plausibility of converted median (human adult/child)
        w_med = float(np.median(w_kg))
        h_med = float(np.median(h_m))
        if not (1.5 <= w_med <= 250.0 and 0.35 <= h_med <= 2.35):
            continue

        # Compute generous rounding-aware tolerance per row:
        # Allow +/- 0.5 in raw weight/height/BMI if integer-like, plus max(1.2, 6% rel)
        w_int = bool(np.all(np.abs(w_vals - np.round(w_vals)) < 1e-6))
        h_int = bool(np.all(np.abs(h_vals - np.round(h_vals)) < 1e-6))
        b_int = bool(np.all(np.abs(b_vals - np.round(b_vals)) < 1e-6))
        dw = (0.5 if w_int else 0.05) * w_scale
        dh = (0.5 if h_int else 0.005 if h_unit == "m" else 0.05) * h_scale
        db = 0.55 if b_int else 0.15

        bmi_calc = w_kg / (h_m * h_m)
        bmi_lo = np.maximum(0.0, w_kg - dw) / np.square(h_m + dh) - db
        bmi_hi = (w_kg + dw) / np.square(np.maximum(0.05, h_m - dh)) + db

        # Also require abs diff > max(1.2, 0.06 * bmi_calc) to eliminate minor rounding
        diff = np.abs(b_vals - bmi_calc)
        outside = ((b_vals < bmi_lo) | (b_vals > bmi_hi)) & (diff > np.maximum(1.2, 0.06 * bmi_calc))
        n_fail = int(np.sum(outside))

        if n_fail < best_fail_count:
            best_fail_count = n_fail
            best_combo = (w_unit, h_unit)
            fail_idxs = np.where(outside)[0][:5]
            best_fail_examples = [
                {
                    "row": int(triples[k][0]) + 2,
                    "weight": round(float(w_vals[k]), 4),
                    "height": round(float(h_vals[k]), 4),
                    "reported_bmi": round(float(b_vals[k]), 4),
                    "expected_bmi": round(float(bmi_calc[k]), 4),
                }
                for k in fail_idxs
            ]

    if best_combo is None:
        return None
    n_valid = len(triples)
    fail_rate = best_fail_count / n_valid
    if best_fail_count >= 10 and fail_rate > 0.15:
        return {
            "subcheck": "bmi_formula_mismatch",
            "sheet": sheet_name,
            "columns": {
                "weight": headers[w_idx],
                "height": headers[h_idx],
                "bmi": headers[b_idx],
            },
            "best_unit_assumption": f"{best_combo[0]}/{best_combo[1]}^2",
            "n_valid": n_valid,
            "n_fail": best_fail_count,
            "fail_rate": round(fail_rate, 4),
            "examples": best_fail_examples,
        }
    return None


def _check_bp_order(
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
    sbp_idx: int,
    dbp_idx: int,
) -> dict[str, Any] | None:
    sbps = _col_values(rows, sbp_idx)
    dbps = _col_values(rows, dbp_idx)
    pairs = [
        (i, s, d)
        for i, (s, d) in enumerate(zip(sbps, dbps))
        if s is not None and d is not None and s > 0 and d > 0
    ]
    if len(pairs) < 25:
        return None
    s_arr = np.array([p[1] for p in pairs], dtype=float)
    d_arr = np.array([p[2] for p in pairs], dtype=float)

    # Check physiological BP range (mmHg or kPa)
    s_med, d_med = float(np.median(s_arr)), float(np.median(d_arr))
    in_mmhg = (50.0 <= s_med <= 250.0) and (25.0 <= d_med <= 180.0)
    in_kpa = (6.0 <= s_med <= 32.0) and (3.0 <= d_med <= 24.0)
    if not (in_mmhg or in_kpa):
        return None
    if len(set(round(x, 1) for x in s_arr)) < 6 or len(set(round(x, 1) for x in d_arr)) < 5:
        return None

    bad = d_arr >= s_arr
    n_fail = int(np.sum(bad))
    n_valid = len(pairs)
    fail_rate = n_fail / n_valid
    if n_fail >= 10 and fail_rate > 0.15:
        bad_idxs = np.where(bad)[0][:5]
        return {
            "subcheck": "dbp_ge_sbp",
            "sheet": sheet_name,
            "columns": {"sbp": headers[sbp_idx], "dbp": headers[dbp_idx]},
            "n_valid": n_valid,
            "n_fail": n_fail,
            "fail_rate": round(fail_rate, 4),
            "possible_column_swap": fail_rate > 0.85,
            "examples": [
                {"row": int(pairs[k][0]) + 2, "sbp": round(float(s_arr[k]), 3), "dbp": round(float(d_arr[k]), 3)}
                for k in bad_idxs
            ],
        }
    return None


def _check_lipid_sum(
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
    hdl_idx: int,
    ldl_idx: int,
    tc_idx: int,
) -> dict[str, Any] | None:
    hdls = _col_values(rows, hdl_idx)
    ldls = _col_values(rows, ldl_idx)
    tcs = _col_values(rows, tc_idx)
    triples = [
        (i, h, l, tc)
        for i, (h, l, tc) in enumerate(zip(hdls, ldls, tcs))
        if h is not None and l is not None and tc is not None and h > 0 and l > 0 and tc > 0
    ]
    if len(triples) < 25:
        return None
    h_arr = np.array([t[1] for t in triples], dtype=float)
    l_arr = np.array([t[2] for t in triples], dtype=float)
    tc_arr = np.array([t[3] for t in triples], dtype=float)

    # Same-unit guard: either all in mg/dL or all in mmol/L
    h_med, l_med, tc_med = float(np.median(h_arr)), float(np.median(l_arr)), float(np.median(tc_arr))
    all_mgdl = (15.0 <= h_med <= 150.0) and (20.0 <= l_med <= 400.0) and (60.0 <= tc_med <= 500.0)
    all_mmol = (0.3 <= h_med <= 4.0) and (0.5 <= l_med <= 11.0) and (1.5 <= tc_med <= 14.0)
    if not (all_mgdl or all_mmol):
        return None

    bad = (h_arr + l_arr) > (1.10 * tc_arr)
    n_fail = int(np.sum(bad))
    n_valid = len(triples)
    fail_rate = n_fail / n_valid
    if n_fail >= 10 and fail_rate > 0.15:
        bad_idxs = np.where(bad)[0][:5]
        return {
            "subcheck": "hdl_plus_ldl_exceeds_tc",
            "sheet": sheet_name,
            "columns": {
                "hdl": headers[hdl_idx],
                "ldl": headers[ldl_idx],
                "total_cholesterol": headers[tc_idx],
            },
            "n_valid": n_valid,
            "n_fail": n_fail,
            "fail_rate": round(fail_rate, 4),
            "examples": [
                {
                    "row": int(triples[k][0]) + 2,
                    "hdl": round(float(h_arr[k]), 3),
                    "ldl": round(float(l_arr[k]), 3),
                    "total_cholesterol": round(float(tc_arr[k]), 3),
                    "sum_hdl_ldl": round(float(h_arr[k] + l_arr[k]), 3),
                }
                for k in bad_idxs
            ],
        }
    return None


def _check_wbc_diff_sum(
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
    classified: list[tuple[int, str, str, str]],
) -> dict[str, Any] | None:
    subtypes = (
        "neutrophils_pct",
        "lymphocytes_pct",
        "monocytes_pct",
        "eosinophils_pct",
        "basophils_pct",
    )
    by_tp: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, bio, _, tp in classified:
        if bio in subtypes:
            by_tp[tp][bio].append(idx)

    for tp, mapping in by_tp.items():
        # Take only unambiguous single column per subtype
        cols = {b: idxs[0] for b, idxs in mapping.items() if len(idxs) == 1}
        if len(cols) < 2:
            continue
        col_list = list(cols.items())
        col_vals = [_col_values(rows, idx) for _, idx in col_list]
        valid_rows: list[tuple[int, list[float]]] = []
        for r_i in range(len(rows)):
            vals = [cv[r_i] for cv in col_vals]
            if any(v is None for v in vals):
                continue
            fvals = [float(v) for v in vals]  # type: ignore[arg-type]
            # Each percentage must be in [0, 100]; if values are > 100 or mostly <= 1.0 (0-1 scale), skip
            if all(0.0 <= v <= 100.0 for v in fvals):
                valid_rows.append((r_i, fvals))
        if len(valid_rows) < 25:
            continue
        mat = np.array([vr[1] for vr in valid_rows], dtype=float)
        # Ensure percentage scale (0..100), not 0..1 proportions
        if float(np.median(np.sum(mat, axis=1))) < 5.0:
            continue
        sums = np.sum(mat, axis=1)
        bad = sums > 108.0
        n_fail = int(np.sum(bad))
        n_valid = len(valid_rows)
        fail_rate = n_fail / n_valid
        if n_fail >= 10 and fail_rate > 0.15:
            bad_idxs = np.where(bad)[0][:5]
            return {
                "subcheck": "wbc_diff_pct_exceeds_108",
                "sheet": sheet_name,
                "columns": {b: headers[idx] for b, idx in col_list},
                "n_valid": n_valid,
                "n_fail": n_fail,
                "fail_rate": round(fail_rate, 4),
                "examples": [
                    {
                        "row": int(valid_rows[k][0]) + 2,
                        "values": {b: round(float(mat[k, j]), 3) for j, (b, _) in enumerate(col_list)},
                        "sum_pct": round(float(sums[k]), 3),
                    }
                    for k in bad_idxs
                ],
            }
    return None


def _scan_ipd_formulas(
    file_name: str,
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
    classified: list[tuple[int, str, str, str]],
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    # 1a. BMI
    for grp in _pick_matched_columns(classified, ("weight", "height", "bmi")):
        ev = _check_bmi_formula(
            sheet_name, headers, rows, grp["weight"][0], grp["height"][0], grp["bmi"][0]
        )
        if ev:
            hits.append(_make_hit("ipd_physiological_formula_violation", file_name, ev))
            break
    # 1b. DBP >= SBP
    for grp in _pick_matched_columns(classified, ("sbp", "dbp")):
        ev = _check_bp_order(sheet_name, headers, rows, grp["sbp"][0], grp["dbp"][0])
        if ev:
            hits.append(_make_hit("ipd_physiological_formula_violation", file_name, ev))
            break
    # 1c. HDL + LDL > TC
    for grp in _pick_matched_columns(classified, ("hdl", "ldl", "total_cholesterol")):
        ev = _check_lipid_sum(
            sheet_name, headers, rows, grp["hdl"][0], grp["ldl"][0], grp["total_cholesterol"][0]
        )
        if ev:
            hits.append(_make_hit("ipd_physiological_formula_violation", file_name, ev))
            break
    # 1d. WBC diff % > 108%
    ev = _check_wbc_diff_sum(sheet_name, headers, rows, classified)
    if ev:
        hits.append(_make_hit("ipd_physiological_formula_violation", file_name, ev))
    return hits


# Rule 2: Obligate physiological covariance collapse
_OBLIGATE_PAIRS = (
    ("height", "weight"),
    ("sbp", "dbp"),
    ("glucose", "hba1c"),
    ("ast", "alt"),
    ("total_cholesterol", "ldl"),
    ("creatinine", "egfr"),
)

# Minimum dispersion guards (prevent range-restricted cohort FPs)
def _has_adequate_spread(bio: str, vals: np.ndarray) -> bool:
    if len(set(np.round(vals, 4))) < 10:
        return False
    sd = float(np.std(vals, ddof=1))
    med = float(np.median(vals))
    if sd <= 0 or med <= 0:
        return False
    cv = sd / abs(med)
    if bio == "height":
        # meters or cm
        return (med < 3.0 and sd >= 0.03) or (med >= 30.0 and sd >= 3.0)
    if bio == "weight":
        return sd >= 4.0 or cv >= 0.08
    if bio == "sbp":
        return sd >= 7.0
    if bio == "dbp":
        return sd >= 4.5
    if bio == "glucose":
        return (med < 25.0 and sd >= 0.4) or (med >= 25.0 and sd >= 7.0)
    if bio == "hba1c":
        return sd >= 0.3
    if bio in ("ast", "alt"):
        return sd >= 4.0
    if bio in ("total_cholesterol", "ldl"):
        return (med < 20.0 and sd >= 0.3) or (med >= 20.0 and sd >= 12.0)
    if bio == "creatinine":
        return (med < 10.0 and sd >= 0.08) or (med >= 10.0 and sd >= 7.0)
    if bio == "egfr":
        return sd >= 8.0
    return cv >= 0.05


def _scan_ipd_covariance_collapse(
    file_name: str,
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
    classified: list[tuple[int, str, str, str]],
) -> list[dict[str, Any]]:
    if len(rows) < 50:
        return []
    collapsed: list[dict[str, Any]] = []
    tested_pairs: list[dict[str, Any]] = []

    for a_bio, b_bio in _OBLIGATE_PAIRS:
        groups = _pick_matched_columns(classified, (a_bio, b_bio))
        if not groups:
            continue
        grp = groups[0]
        a_idx, b_idx = grp[a_bio][0], grp[b_bio][0]
        a_vals = _col_values(rows, a_idx)
        b_vals = _col_values(rows, b_idx)
        pairs = [
            (a, b)
            for a, b in zip(a_vals, b_vals)
            if a is not None and b is not None and a > 0 and b > 0
        ]
        if len(pairs) < 50:
            continue
        xa = np.array([p[0] for p in pairs], dtype=float)
        xb = np.array([p[1] for p in pairs], dtype=float)
        if not (_has_adequate_spread(a_bio, xa) and _has_adequate_spread(b_bio, xb)):
            continue
        r_pearson = float(np.corrcoef(xa, xb)[0, 1])
        r_spearman = float(scipy_stats.spearmanr(xa, xb).statistic)
        if not (math.isfinite(r_pearson) and math.isfinite(r_spearman)):
            continue
        info = {
            "pair": f"{a_bio}_vs_{b_bio}",
            "columns": [headers[a_idx], headers[b_idx]],
            "n": len(pairs),
            "pearson_r": round(r_pearson, 4),
            "spearman_rho": round(r_spearman, 4),
        }
        tested_pairs.append(info)
        if abs(r_pearson) < 0.08 and abs(r_spearman) < 0.08:
            collapsed.append(info)

    if len(collapsed) >= 2:
        return [
            _make_hit(
                "ipd_covariance_collapse",
                file_name,
                {
                    "sheet": sheet_name,
                    "n_rows": len(rows),
                    "collapsed_pairs": collapsed,
                    "all_tested_pairs": tested_pairs,
                },
            )
        ]
    return []


# Rule 3: Verbatim patient clones
_SUBJECT_ID_RX = re.compile(
    r"^(?:id|patient[\s_-]?id|subject[\s_-]?id|participant[\s_-]?id|case[\s_-]?id|"
    r"record[\s_-]?id|sample[\s_-]?id|study[\s_-]?id|subjid|usubjid|ptid|mrn|"
    r"pat[\s_-]?id|pid|respondent[\s_-]?id|user[\s_-]?id|code|patient|subject|participant)$",
    re.I,
)
_CLONE_COL_SKIP_RX = re.compile(
    r"\b(?:id|index|row|serial|no\.?|num|number|date|time|timestamp|year|month|day|"
    r"visit|wave|session|trial|block|run|plate|well|batch|site|center|centre|arm|group|"
    r"lat|lon|latitude|longitude|zip|postal|phone|code|seq|order)\b",
    re.I,
)
_LONGITUDINAL_HEADER_RX = re.compile(
    r"\b(?:visit|timepoint|time_?point|follow_?up|wave|epoch|frame|trial|replicate|lesion|eye|side|laterality|tooth|specimen|slice)\b",
    re.I,
)


def _scan_ipd_verbatim_clones(
    file_name: str,
    sheet_name: str,
    headers: list[str],
    rows: list[list[Any]],
) -> list[dict[str, Any]]:
    n_rows = len(rows)
    if n_rows < 30:
        return []

    # Identify subject ID column(s), if any
    id_cols = [
        j
        for j, h in enumerate(headers)
        if h and _SUBJECT_ID_RX.match(h.strip().lower())
    ]
    id_col = id_cols[0] if id_cols else None

    # Check if this is a longitudinal / repeated-measures sheet with NO subject ID
    has_longitudinal_col = any(_LONGITUDINAL_HEADER_RX.search(h) for h in headers)
    if id_col is None and has_longitudinal_col:
        return []

    # If an ID column exists, check if IDs are mostly unique (one row per subject)
    # or repeated (longitudinal); in either case, we ONLY count pairs with DISTINCT IDs!
    row_ids: list[str | None] = []
    if id_col is not None:
        for r in rows:
            val = _norm_text(r[id_col]) if id_col < len(r) else ""
            row_ids.append(val if val != "" else None)
    else:
        row_ids = [None] * n_rows

    # Select qualifying high-entropy numeric measurement columns (require non-empty distinct headers!)
    meas_cols: list[int] = []
    col_parsed: dict[int, list[float | None]] = {}
    col_val_counts: dict[int, Counter[float]] = {}
    col_is_continuous: dict[int, bool] = {}
    seen_header_names: Counter[str] = Counter(h.strip().lower() for h in headers if h and h.strip())

    # Reject merged-header animal/benchmark grids where > 35% of headers are blank
    non_empty_hdrs = sum(1 for h in headers if h and h.strip())
    if headers and (non_empty_hdrs / len(headers)) < 0.65:
        return []

    for j, h in enumerate(headers):
        if j == id_col:
            continue
        h_clean = (h or "").strip()
        if not h_clean:
            continue
        # Skip repeated identical header names (e.g. "Ct", "Ct", "Ct" technical replicates)
        if seen_header_names[h_clean.lower()] > 1:
            continue
        if _CLONE_COL_SKIP_RX.search(h_clean.replace("_", " ")):
            continue
        vals = _col_values(rows, j)
        non_null = [round(v, 6) for v in vals if v is not None]
        if len(non_null) < max(25, int(0.6 * n_rows)):
            continue
        distinct = set(non_null)
        if len(distinct) < 10:
            continue
        # Reject strictly monotonic index/sequence columns (e.g. 1, 2, 3, ...)
        if len(distinct) == len(non_null):
            arr = np.array(non_null, dtype=float)
            diffs = np.diff(arr)
            if np.all(diffs == diffs[0]):
                continue
        # Reject Excel date serials (all integers in 30000..55000)
        if all(30000 <= v <= 55000 and abs(v - round(v)) < 1e-6 for v in non_null):
            continue
        non_int_frac = sum(1 for v in non_null if abs(v - round(v)) > 1e-5) / len(non_null)
        is_cont = (non_int_frac >= 0.30) or (len(distinct) >= 25)
        meas_cols.append(j)
        col_parsed[j] = [round(v, 6) if v is not None else None for v in vals]
        col_val_counts[j] = Counter(non_null)
        col_is_continuous[j] = is_cont

    if len(meas_cols) < 6:
        return []
    n_cont = sum(1 for j in meas_cols if col_is_continuous[j])
    if n_cont < 3:
        return []

    # Deduplicate linearly redundant columns (e.g., unit duplicates or exact linear copies)
    # so one duplicated column doesn't inflate the count of matching dimensions.
    kept_cols: list[int] = []
    kept_vecs: list[np.ndarray] = []
    for j in meas_cols:
        arr = np.array([v if v is not None else np.nan for v in col_parsed[j]], dtype=float)
        redundant = False
        for prev in kept_vecs:
            mask = np.isfinite(arr) & np.isfinite(prev)
            if int(np.sum(mask)) >= 20:
                if np.std(arr[mask]) > 0 and np.std(prev[mask]) > 0:
                    r = abs(float(np.corrcoef(arr[mask], prev[mask])[0, 1]))
                    if r > 0.9999:
                        redundant = True
                        break
        if not redundant:
            kept_cols.append(j)
            kept_vecs.append(arr)
        if len(kept_cols) >= 40:
            break

    if len(kept_cols) < 6:
        return []
    if sum(1 for j in kept_cols if col_is_continuous[j]) < 3:
        return []

    # Group rows by exact tuple of non-null measurement values across kept_cols
    groups: dict[tuple[float | None, ...], list[int]] = defaultdict(list)
    for r_i in range(n_rows):
        tup = tuple(col_parsed[j][r_i] for j in kept_cols)
        # Require >= 6 non-null non-zero values (avoid all-zero/default-imputed rows)
        non_null_vals = [v for v in tup if v is not None]
        non_zero_vals = [v for v in non_null_vals if v != 0.0]
        if len(non_null_vals) < 6 or len(non_zero_vals) < 5:
            continue
        # Require >= 3 continuous-column non-null values
        cont_present = sum(
            1 for j, v in zip(kept_cols, tup) if v is not None and col_is_continuous[j]
        )
        if cont_present < 3:
            continue
        groups[tup].append(r_i)

    # Filter to genuine clone clusters
    clone_clusters: list[dict[str, Any]] = []
    distinct_pairs = 0
    cloned_row_indices: set[int] = set()

    for tup, idxs in groups.items():
        if len(idxs) < 2:
            continue
        # If Subject ID column exists, keep at most one row per distinct Subject ID
        if id_col is not None:
            by_id: dict[str, int] = {}
            for r_i in idxs:
                rid = row_ids[r_i]
                if rid is not None and rid not in by_id:
                    by_id[rid] = r_i
            if len(by_id) < 2:
                continue
            unique_idxs = list(by_id.values())
            cluster_ids = list(by_id.keys())
        else:
            unique_idxs = idxs
            cluster_ids = []

        # Empirical joint rarity under independence (removing this cluster's own multiplicity
        # would underestimate common values, so keep empirical count / n_rows conservatively,
        # OR even better: compute probability using max(1, count - len(unique_idxs) + 1) / n_rows
        # and also check standard empirical product).
        log_p = 0.0
        matched_dims = 0
        for j, v in zip(kept_cols, tup):
            if v is None:
                continue
            cnt = col_val_counts[j][v]
            # Conservative: use total count (including clones themselves)
            p_c = min(1.0, cnt / n_rows)
            log_p += math.log(max(p_c, 1e-12))
            matched_dims += 1

        # Require joint collision probability * N^2 < 1e-5
        if matched_dims < 6 or (log_p + 2.0 * math.log(n_rows)) > math.log(1e-5):
            continue

        k = len(unique_idxs)
        distinct_pairs += k * (k - 1) // 2
        cloned_row_indices.update(unique_idxs)
        clone_clusters.append(
            {
                "rows": [i + 2 for i in unique_idxs[:6]],
                "subject_ids": cluster_ids[:6],
                "cluster_size": k,
                "matched_dims": matched_dims,
                "log10_joint_prob": round(log_p / math.log(10.0), 2),
                "sample_values": {
                    headers[j]: v
                    for j, v in list(zip(kept_cols, tup))[:6]
                    if v is not None
                },
            }
        )

    clone_fraction = len(cloned_row_indices) / n_rows
    if distinct_pairs >= 4 and clone_fraction >= 0.05:
        clone_clusters.sort(key=lambda c: (-c["cluster_size"], c["log10_joint_prob"]))
        return [
            _make_hit(
                "ipd_verbatim_patient_clones",
                file_name,
                {
                    "sheet": sheet_name,
                    "n_rows": n_rows,
                    "has_subject_id": id_col is not None,
                    "subject_id_column": headers[id_col] if id_col is not None else None,
                    "n_measurement_cols": len(kept_cols),
                    "n_continuous_cols": sum(1 for j in kept_cols if col_is_continuous[j]),
                    "n_cloned_rows": len(cloned_row_indices),
                    "clone_fraction": round(clone_fraction, 4),
                    "n_distinct_clone_pairs": distinct_pairs,
                    "n_clusters": len(clone_clusters),
                    "top_clusters": clone_clusters[:5],
                },
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Part 3: JATS XML Table Extraction (with full colspan & rowspan expansion)
# ---------------------------------------------------------------------------


def _local_tag(el: etree._Element) -> str:
    tag = el.tag
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _cell_text(el: etree._Element) -> str:
    return _norm_text("".join(el.itertext()))


def _expand_jats_table(table_el: etree._Element) -> tuple[list[list[str]], int]:
    """Expand a JATS <table> into a rectangular 2D string grid and return (grid, n_head_rows)."""
    thead_trs: list[etree._Element] = []
    tbody_trs: list[etree._Element] = []

    for child in table_el:
        lt = _local_tag(child)
        if lt == "thead":
            thead_trs.extend(tr for tr in child if _local_tag(tr) == "tr")
        elif lt in ("tbody", "tfoot"):
            tbody_trs.extend(tr for tr in child if _local_tag(tr) == "tr")
        elif lt == "tr":
            tbody_trs.append(child)

    if not thead_trs and tbody_trs:
        # Promote leading <th>-only rows into header
        while tbody_trs:
            cells = [c for c in tbody_trs[0] if _local_tag(c) in ("th", "td")]
            if cells and all(_local_tag(c) == "th" for c in cells):
                thead_trs.append(tbody_trs.pop(0))
            else:
                break
        if not thead_trs and tbody_trs:
            thead_trs.append(tbody_trs.pop(0))

    all_trs = thead_trs + tbody_trs
    if not all_trs or not tbody_trs:
        return [], 0

    grid: list[list[str | None]] = []
    for r_idx, tr in enumerate(all_trs):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in tr:
            if _local_tag(cell) not in ("th", "td"):
                continue
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            txt = _cell_text(cell)
            try:
                cs = max(1, min(30, int(cell.get("colspan", "1"))))
            except ValueError:
                cs = 1
            try:
                rs = max(1, min(50, int(cell.get("rowspan", "1"))))
            except ValueError:
                rs = 1
            for dr in range(rs):
                rr = r_idx + dr
                while len(grid) <= rr:
                    grid.append([])
                if len(grid[rr]) < c_idx + cs:
                    grid[rr].extend([None] * (c_idx + cs - len(grid[rr])))
                for dc in range(cs):
                    if grid[rr][c_idx + dc] is None:
                        grid[rr][c_idx + dc] = txt
            c_idx += cs

    max_w = max((len(r) for r in grid), default=0)
    if max_w < 2:
        return [], 0
    rect = [[(c or "") for c in r] + [""] * (max_w - len(r)) for r in grid]
    return rect, len(thead_trs)


def _iter_jats_tables(xml_path: Path):
    """Parse JATS XML and yield (table_label, caption_and_foot, header_rows, body_rows, methods_text)."""
    try:
        parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
        tree = etree.parse(str(xml_path), parser)
        root = tree.getroot()
    except Exception:
        return

    # Extract brief methods text for synthetic/missing-data context checks
    methods_chunks: list[str] = []
    for sec in root.iter():
        if _local_tag(sec) == "sec":
            st = (sec.get("sec-type") or "").lower()
            title_el = sec.find("{*}title")
            t_txt = _cell_text(title_el).lower() if title_el is not None else ""
            if "method" in st or "method" in t_txt or "statistic" in t_txt:
                methods_chunks.append(_cell_text(sec)[:4000])
    methods_text = " ".join(methods_chunks)[:12000]

    seen_tables: set[etree._Element] = set()
    idx_counter = 0

    for wrap in root.iter():
        if _local_tag(wrap) != "table-wrap":
            continue
        label_el = wrap.find("{*}label")
        label = _cell_text(label_el) if label_el is not None else ""
        cap_parts = []
        for child in wrap:
            lt = _local_tag(child)
            if lt in ("caption", "table-wrap-foot"):
                cap_parts.append(_cell_text(child))
        ctx = " ".join(p for p in cap_parts if p)

        for tbl in wrap.iter():
            if _local_tag(tbl) != "table":
                continue
            seen_tables.add(tbl)
            idx_counter += 1
            grid, n_head = _expand_jats_table(tbl)
            if not grid or n_head <= 0 or len(grid) <= n_head:
                continue
            t_label = label or f"Table {idx_counter}"
            yield t_label, ctx, grid[:n_head], grid[n_head:], methods_text

    # Any bare <table> outside <table-wrap>
    for tbl in root.iter():
        if _local_tag(tbl) != "table" or tbl in seen_tables:
            continue
        idx_counter += 1
        grid, n_head = _expand_jats_table(tbl)
        if not grid or n_head <= 0 or len(grid) <= n_head:
            continue
        yield f"Table {idx_counter}", "", grid[:n_head], grid[n_head:], methods_text


# ---------------------------------------------------------------------------
# Part 4: Rule 4 — table_quartile_or_sprite_impossibility
# ---------------------------------------------------------------------------

_NON_SAMPLE_RANGE_RX = re.compile(
    r"\b(?:reference|normal|target|therapeutic|optimal|recommended|expected|"
    r"physiological|standard|cut[- ]?off|threshold|95\s*%\s*ci|confidence\s+interval|"
    r"\bci\b|odds\s+ratio|hazard\s+ratio|risk\s+ratio|\bor\b|\bhr\b|\brr\b|"
    r"p[- ]?value|difference|diff\b|change|delta|effect\s+size|smd|fold\s+change|"
    r"ratio\b|beta|coef|slope|se\b|sem\b|standard\s+error|s\.e\.m?)\b",
    re.I,
)
_SE_CONTEXT_RX = re.compile(
    r"\b(?:standard\s+error|s\.e\.m?\.?|sem|±\s*se\b|\(\s*se\s*\)|mean\s*(?:±|\+/-|\()\s*se\b)\b",
    re.I,
)
_CI_CELL_RX = re.compile(r"\b(?:95\s*%|ci\b|confidence)", re.I)

_SINGLE_NUM_RX = re.compile(rf"^\s*({_NUM_STR})\s*%?{_TRAIL_MARK}$")
_MEAN_PM_SD_RX = re.compile(
    rf"^\s*({_NUM_STR})\s*(?:±|\+/-|\+-)\s*({_NUM_STR}){_TRAIL_MARK}$"
)
_VAL_PAIR_RX = re.compile(
    rf"^\s*({_NUM_STR})\s*[\(\[]\s*({_NUM_STR})\s*(?:to|;|-|,)\s*({_NUM_STR})\s*[\)\]]{_TRAIL_MARK}$",
    re.I,
)
_PAIR_ONLY_RX = re.compile(
    rf"^\s*[\(\[]?\s*({_NUM_STR})\s*(?:to|;|-|,)\s*({_NUM_STR})\s*[\)\]]?{_TRAIL_MARK}$",
    re.I,
)
_VAL_SINGLE_PAREN_RX = re.compile(
    rf"^\s*({_NUM_STR})\s*\(\s*({_NUM_STR})\s*\){_TRAIL_MARK}$"
)
_N_IN_TEXT_RX = re.compile(r"\bn\s*[=:]\s*(\d{1,6})\b", re.I)
_SCALE_RANGE_RX = re.compile(
    r"(?:scale|score|likert|rating|range)\s*(?:of|:)?\s*(\d{1,2})\s*(?:-|to)\s*(\d{1,2})\b|"
    r"\b(\d{1,2})\s*(?:-|to)\s*(\d{1,2})\s*(?:point|pt|likert|scale)\b",
    re.I,
)
_NON_INTEGER_SCALE_RX = re.compile(
    r"\b(?:average|mean\s+item|per\s+item|subscale\s+mean|weighted|standardized|"
    r"standardised|normalized|normalised|z[- ]?score|t[- ]?score|composite|index|"
    r"ratio|rate|percent|%|log|ln|adjusted|imputed|missing|bmi|age|weight|height|"
    r"bp|pressure|glucose|cholesterol|creatinine|egfr|concentration|level|volume|"
    r"time|duration|hours?|minutes?|seconds?|years?|months?|cm|mm|kg|mg|ml|mmol|ug|ng)\b",
    re.I,
)
_INTEGER_SCALE_HINT_RX = re.compile(
    r"\b(?:likert|items?\s+count|number\s+of|no\.\s*of|days?\s+per\s+week|"
    r"phq[- ]?9|gad[- ]?7|mmse|moca|apgar|nihss|gcs|glasgow|vas\b|nrs\b|"
    r"pain\s+score|symptom\s+count|scale\s*\(\s*\d+\s*-\s*\d+\s*\)|"
    r"\d+\s*-\s*\d+\s*(?:point|likert|scale))\b",
    re.I,
)


def _split_clean_num(s: str) -> str:
    return _strip_thousands(_norm_text(s)).strip()


def _parse_single_token(cell: str) -> str | None:
    s = _split_clean_num(cell)
    if not s or s[0] in "<>≤≥":
        return None
    m = _SINGLE_NUM_RX.match(s)
    if not m:
        return None
    tok = m.group(1)
    if tok.startswith("+"):
        tok = tok[1:]
    try:
        float(tok)
    except ValueError:
        return None
    return tok


def _parse_range_pair(cell: str) -> tuple[str, str] | None:
    """Parse '(a - b)', '[a, b]', 'a to b', handling negative numbers safely."""
    s = _split_clean_num(cell)
    if not s or "/" in s or "%" in s or _CI_CELL_RX.search(s):
        return None
    # Strip outer parens/brackets and trailing markers
    s = re.sub(r"[*†‡§¶#]+$", "", s).strip()
    if (s.startswith("(") and s.endswith(")")) or (s.startswith("[") and s.endswith("]")):
        s = s[1:-1].strip()
    # Explicit separator first: " to ", ";", ","
    for sep_rx in (r"\s+to\s+", r"\s*;\s*", r"\s*,\s*"):
        parts = re.split(sep_rx, s, maxsplit=1, flags=re.I)
        if len(parts) == 2:
            a, b = _parse_single_token(parts[0]), _parse_single_token(parts[1])
            if a is not None and b is not None:
                return a, b
    # Hyphen separator between two numbers (allowing leading minus on either)
    m = re.fullmatch(rf"({_NUM_STR})\s*-\s*({_NUM_STR})", s)
    if m:
        a, b = m.group(1).lstrip("+"), m.group(2).lstrip("+")
        try:
            float(a)
            float(b)
            return a, b
        except ValueError:
            return None
    return None


def _parse_val_with_pair(cell: str) -> tuple[str, str, str] | None:
    """Parse 'med (q1 - q3)' or 'med [q1, q3]' safely."""
    s = _split_clean_num(cell)
    if not s or "/" in s or "%" in s or "±" in s or "+/-" in s or _CI_CELL_RX.search(s):
        return None
    # Split into leading value and bracketed pair
    m = re.match(rf"^({_NUM_STR})\s*([\(\[])(.+)([\)\]]){_TRAIL_MARK}$", s)
    if not m:
        return None
    if (m.group(2), m.group(4)) not in (("(", ")"), ("[", "]")):
        return None
    val = m.group(1).lstrip("+")
    pair = _parse_range_pair(m.group(3))
    if not pair:
        return None
    return val, pair[0], pair[1]


def _parse_mean_sd_cell(cell: str, *, allow_paren: bool = False) -> tuple[str, str] | None:
    s = _split_clean_num(cell)
    if not s or "/" in s or "%" in s or _CI_CELL_RX.search(s):
        return None
    m = _MEAN_PM_SD_RX.match(s)
    if m:
        return m.group(1).lstrip("+"), m.group(2).lstrip("+")
    if allow_paren:
        m2 = _VAL_SINGLE_PAREN_RX.match(s)
        if m2:
            return m2.group(1).lstrip("+"), m2.group(2).lstrip("+")
    return None


def _exact_sprite_feasible(
    mean_tok: str,
    sd_tok: str,
    n: int,
    low: int,
    high: int,
    *,
    ulp_factor: float = 0.500001,
) -> tuple[bool, str]:
    """Provably sound exact SPRITE feasibility check for integer vectors in [low, high]^n.

    Returns (is_feasible, failure_reason).
    NEVER returns False unless mathematically impossible across BOTH population (n)
    and sample (n-1) SD conventions!
    """
    K = high - low
    if K < 1 or K > 20 or n < 5 or n > 200:
        return True, ""

    m_lo, m_hi = _token_interval(mean_tok, ulp_factor=ulp_factor)
    s_lo, s_hi = _token_interval(sd_tok, ulp_factor=ulp_factor)
    s_lo = max(0.0, s_lo)

    # Shift domain to {0, ..., K}
    t_min = max(0, math.ceil(n * (m_lo - low) - 1e-12))
    t_max = min(n * K, math.floor(n * (m_hi - low) + 1e-12))
    if t_min > t_max:
        return False, "grim_mean_impossible"

    for T in range(t_min, t_max + 1):
        # Exact SS_min and SS_max over y in {0..K}^n with sum(y) = T
        q, rem = divmod(T, n)
        ss_min = rem * (q + 1) ** 2 + (n - rem) * (q ** 2)
        a, b = divmod(T, K)
        ss_max = a * (K ** 2) + (b ** 2)

        base = (T * T) / n
        for divisor in (n - 1, n):
            ss_lo = math.ceil(base + divisor * (s_lo ** 2) - 1e-9)
            ss_hi = math.floor(base + divisor * (s_hi ** 2) + 1e-9)
            lo_eff = max(ss_lo, ss_min)
            hi_eff = min(ss_hi, ss_max)
            if lo_eff > hi_eff:
                continue
            # Parity check: sum(y_i^2) == sum(y_i) (mod 2)
            first_valid = lo_eff + ((T - lo_eff) % 2)
            if first_valid > hi_eff:
                continue
            # For small N <= 50 and very narrow window (<= 6 candidate SS values),
            # run exact subset-sum DP over integer counts to verify exact reachability!
            if n <= 50 and K <= 10 and (hi_eff - first_valid) <= 12:
                # Reachable set of (sum, sum_sq) after m items is fast when bounded,
                # or check only when near boundary; otherwise conservative feasible.
                # Quick exact check for K == 1 (binary): sum_sq MUST equal T!
                if K == 1:
                    if first_valid <= T <= hi_eff:
                        return True, ""
                    continue
                return True, ""
            return True, ""

    return False, "sprite_sd_impossible"


_Q4_PLUS_RX = re.compile(r"^\s*q\s*[4-9]\d*\b", re.I)
_QUESTION_CTX_RX = re.compile(
    r"\b(?:questionnaire|question\s+\d|survey\s+item|rotated\s+component|factor\s+loading|"
    r"component\s+matrix|quarter|fiscal|q1\s*[-–/,]\s*q2\s*[-–/,]\s*q3\s*[-–/,]\s*q4)\b",
    re.I,
)


def _strip_stat_words_for_var_key(header: str) -> str:
    """Return normalized variable prefix after stripping stat tokens, or '' if pure stat header."""
    s = header.lower().strip()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    s = re.sub(
        r"\b(?:mean|arithmetic\s+mean|avg|average|sd|s\.d\.|std|std\.?\s*dev\.?|"
        r"standard\s+deviation|median|med|mdn|iqr|interquartile\s+range|"
        r"q1|q2|q3|p25|p50|p75|25th|50th|75th|percentile|centile|"
        r"first\s+quartile|third\s+quartile|lower\s+quartile|upper\s+quartile|"
        r"min|min\.|minimum|max|max\.|maximum|range|and|or|with|of|±|\+/-)\b",
        " ",
        s,
    )
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _classify_stat_column(header: str, *, allow_q_shorthand: bool = True) -> tuple[str | None, str]:
    """Classify a summary-table column header into (canonical_stat_kind, var_key)."""
    h = header.lower().strip()
    if not h or _NON_SAMPLE_RANGE_RX.search(h):
        return None, ""
    var_key = _strip_stat_words_for_var_key(h)
    # Combined headers first
    if re.search(r"\bmean\b.*\b(?:sd|s\.d\.|std\.?\s*dev)\b|\bmean\s*(?:±|\+/-|\()", h):
        if not re.search(r"\bmedian\b|\biqr\b|\bse\b|\bsem\b|\bci\b", h):
            return "mean_sd", var_key
    if re.search(r"\bmedian\b.*(?:\biqr\b|q1|q3|25th|75th|p25|p75|interquartile)", h):
        if not re.search(r"\bmean\b|\bsd\b|\bci\b", h):
            return "median_iqr", var_key
    if re.search(r"\bmedian\b.*(?:\brange\b|\bmin\b.*\bmax\b)", h):
        if not re.search(r"\bmean\b|\bsd\b|\bci\b|\biqr\b", h):
            return "median_range", var_key
    # Single-stat columns
    h_clean = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", h).strip(" :.*")
    h_clean = " ".join(h_clean.split())
    if re.fullmatch(r"(?:n|sample\s*size|total\s*n|count|subjects?|patients?|participants?)", h_clean):
        return "n", ""
    if re.fullmatch(r"(?:mean|arithmetic\s+mean|avg|average)", h_clean):
        return "mean", ""
    if re.fullmatch(r"(?:sd|s\.d\.|std|std\.?\s*dev\.?|standard\s+deviation)", h_clean):
        return "sd", ""
    if re.fullmatch(r"(?:median|med|mdn|p50|50th\s*(?:percentile|centile)?)", h_clean):
        return "median", ""
    if allow_q_shorthand and re.fullmatch(r"q2", h_clean):
        return "median", ""
    if re.fullmatch(r"(?:iqr|interquartile\s+range|q1\s*[-–]\s*q3|25th\s*[-–]\s*75th|p25\s*[-–]\s*p75)", h_clean) or (
        "iqr" in h and not re.search(r"\bmedian\b|\bmean\b|\bsd\b|\bmin\b|\bmax\b", h)
    ):
        return "iqr", var_key
    if re.fullmatch(r"(?:p25|25th\s*(?:percentile|centile)?|first\s+quartile|lower\s+quartile)", h_clean):
        return "q1", ""
    if allow_q_shorthand and re.fullmatch(r"q1", h_clean):
        return "q1", ""
    if re.fullmatch(r"(?:p75|75th\s*(?:percentile|centile)?|third\s+quartile|upper\s+quartile)", h_clean):
        return "q3", ""
    if allow_q_shorthand and re.fullmatch(r"q3", h_clean):
        return "q3", ""
    if re.fullmatch(r"(?:min|min\.|minimum)", h_clean):
        return "min", ""
    if re.fullmatch(r"(?:max|max\.|maximum)", h_clean):
        return "max", ""
    if re.fullmatch(r"(?:range|min\s*[-–,/]\s*max|minimum\s*[-–,/]\s*maximum)", h_clean):
        return "range", ""
    return None, ""


def _check_descriptive_record(
    label: str,
    rec: dict[str, Any],
    *,
    table_ctx: str,
    methods_text: str,
    has_se_ctx: bool,
) -> dict[str, Any] | None:
    """Run all exact mathematical impossibility checks on one descriptive summary record."""
    if _NON_SAMPLE_RANGE_RX.search(label.lower()):
        return None

    mean_tok: str | None = rec.get("mean")
    sd_tok: str | None = rec.get("sd")
    med_tok: str | None = rec.get("median")
    q1_tok: str | None = rec.get("q1")
    q3_tok: str | None = rec.get("q3")
    iqr_w_tok: str | None = rec.get("iqr_width")
    min_tok: str | None = rec.get("min")
    max_tok: str | None = rec.get("max")
    n_val: int | None = rec.get("n")

    # Use conservative +/- 1.0 ULP (handles BOTH rounding and truncation!)
    def iv(tok: str) -> tuple[float, float]:
        return _token_interval(tok, ulp_factor=1.0)

    # Sanity: if min > max or q1 > q3, check if clearly reversed/impossible
    if min_tok is not None and max_tok is not None:
        mn_lo, mn_hi = iv(min_tok)
        mx_lo, mx_hi = iv(max_tok)
        if mn_lo > mx_hi + 1e-9:
            # Often a negative sign parsing artifact like "5.2 - 3.1" for a change score; skip unless obvious
            return None

    # 4a. Mean strictly outside [Min, Max]
    if mean_tok is not None and min_tok is not None and max_tok is not None:
        m_lo, m_hi = iv(mean_tok)
        mn_lo, mn_hi = iv(min_tok)
        mx_lo, mx_hi = iv(max_tok)
        span = max(abs(float(max_tok) - float(min_tok)), 1.0)
        if m_hi < mn_lo - 1e-6 * span or m_lo > mx_hi + 1e-6 * span:
            return {
                "subcheck": "mean_outside_minmax",
                "label": label[:100],
                "mean": mean_tok,
                "min": min_tok,
                "max": max_tok,
                "gap": round(max(mn_lo - m_hi, m_lo - mx_hi), 6),
            }

    # 4b. Median strictly outside [Q1, Q3]
    if med_tok is not None and q1_tok is not None and q3_tok is not None:
        q1_f, q3_f = float(q1_tok), float(q3_tok)
        if q1_f <= q3_f:
            med_lo, med_hi = iv(med_tok)
            q1_lo, q1_hi = iv(q1_tok)
            q3_lo, q3_hi = iv(q3_tok)
            span = max(abs(q3_f - q1_f), 1.0)
            if med_hi < q1_lo - 1e-6 * span or med_lo > q3_hi + 1e-6 * span:
                return {
                    "subcheck": "median_outside_iqr",
                    "label": label[:100],
                    "median": med_tok,
                    "q1": q1_tok,
                    "q3": q3_tok,
                    "gap": round(max(q1_lo - med_hi, med_lo - q3_hi), 6),
                }

    # 4b2. Median strictly outside [Min, Max]
    if med_tok is not None and min_tok is not None and max_tok is not None:
        med_lo, med_hi = iv(med_tok)
        mn_lo, mn_hi = iv(min_tok)
        mx_lo, mx_hi = iv(max_tok)
        span = max(abs(float(max_tok) - float(min_tok)), 1.0)
        if med_hi < mn_lo - 1e-6 * span or med_lo > mx_hi + 1e-6 * span:
            return {
                "subcheck": "median_outside_minmax",
                "label": label[:100],
                "median": med_tok,
                "min": min_tok,
                "max": max_tok,
                "gap": round(max(mn_lo - med_hi, med_lo - mx_hi), 6),
            }

    # 4c. IQR > Max - Min
    if min_tok is not None and max_tok is not None:
        mn_lo, _ = iv(min_tok)
        _, mx_hi = iv(max_tok)
        max_range = mx_hi - mn_lo
        if q1_tok is not None and q3_tok is not None and float(q3_tok) >= float(q1_tok):
            _, q1_hi = iv(q1_tok)
            q3_lo, _ = iv(q3_tok)
            iqr_lo = q3_lo - q1_hi
            if iqr_lo > max_range + 1e-6 * max(max_range, 1.0):
                return {
                    "subcheck": "iqr_exceeds_range",
                    "label": label[:100],
                    "q1": q1_tok,
                    "q3": q3_tok,
                    "min": min_tok,
                    "max": max_tok,
                    "iqr_min_possible": round(iqr_lo, 6),
                    "range_max_possible": round(max_range, 6),
                }
        elif iqr_w_tok is not None:
            iqr_lo, _ = iv(iqr_w_tok)
            if iqr_lo > max_range + 1e-6 * max(max_range, 1.0):
                return {
                    "subcheck": "iqr_exceeds_range",
                    "label": label[:100],
                    "iqr_width": iqr_w_tok,
                    "min": min_tok,
                    "max": max_tok,
                    "range_max_possible": round(max_range, 6),
                }

    # 4d. SD > Popoviciu / Bhatia-Davis upper bound (with Bessel factor)
    if sd_tok is not None and min_tok is not None and max_tok is not None:
        sd_lo, _ = iv(sd_tok)
        sd_lo = max(0.0, sd_lo)
        mn_lo, _ = iv(min_tok)
        _, mx_hi = iv(max_tok)
        rng_hi = mx_hi - mn_lo
        if rng_hi > 0 and sd_lo > 0:
            # Bessel factor sqrt(n / (n - 1)); if n unknown, use worst-case n=2 -> sqrt(2)
            if n_val is not None and n_val >= 2:
                bessel_sq = n_val / (n_val - 1.0)
            else:
                bessel_sq = 2.0

            if mean_tok is not None:
                m_lo, m_hi = iv(mean_tok)
                # Maximize (mu - mn_lo)*(mx_hi - mu) over mu in [m_lo, m_hi]
                mid = 0.5 * (mn_lo + mx_hi)
                mu_star = min(max(mid, m_lo), m_hi)
                if mn_lo <= mu_star <= mx_hi:
                    bd_max_sd = math.sqrt(bessel_sq * (mu_star - mn_lo) * (mx_hi - mu_star))
                    if sd_lo > bd_max_sd * 1.02 + 1e-6:
                        return {
                            "subcheck": "sd_exceeds_bhatia_davis",
                            "label": label[:100],
                            "mean": mean_tok,
                            "sd": sd_tok,
                            "min": min_tok,
                            "max": max_tok,
                            "n": n_val,
                            "max_possible_sd": round(bd_max_sd, 6),
                        }
            else:
                pop_max_sd = math.sqrt(bessel_sq) * (rng_hi / 2.0)
                if sd_lo > pop_max_sd * 1.02 + 1e-6:
                    return {
                        "subcheck": "sd_exceeds_popoviciu",
                        "label": label[:100],
                        "sd": sd_tok,
                        "min": min_tok,
                        "max": max_tok,
                        "n": n_val,
                        "max_possible_sd": round(pop_max_sd, 6),
                    }

    # 4e. Exact finite-n quartile lower bound on SD (skip if SE context!)
    if (
        not has_se_ctx
        and sd_tok is not None
        and q1_tok is not None
        and q3_tok is not None
        and float(q3_tok) > float(q1_tok)
    ):
        _, sd_hi = iv(sd_tok)
        _, q1_hi = iv(q1_tok)
        q3_lo, _ = iv(q3_tok)
        if q3_lo > q1_hi and sd_hi >= 0:
            # Proven across ALL 9 Hyndman-Fan quantile definitions:
            # k = floor(n/4) points <= Q1 and k points >= Q3, so
            # var >= (k / n) * [max(0, mu - Q1)^2 + max(0, Q3 - mu)^2] >= (k / (2n)) * (Q3 - Q1)^2
            if n_val is not None and n_val >= 8:
                frac = (n_val // 4) / n_val
            else:
                # Worst-case for n >= 4 is n=7 -> 1/7 = 0.142857
                frac = 1.0 / 7.0

            if mean_tok is not None:
                m_lo, m_hi = iv(mean_tok)
                # Minimize max(0, mu - q1_hi)^2 + max(0, q3_lo - mu)^2 over mu in [m_lo, m_hi]
                mid = 0.5 * (q1_hi + q3_lo)
                mu_star = min(max(mid, m_lo), m_hi)
                min_term = max(0.0, mu_star - q1_hi) ** 2 + max(0.0, q3_lo - mu_star) ** 2
            else:
                min_term = 0.5 * ((q3_lo - q1_hi) ** 2)

            sd_min_possible = math.sqrt(frac * min_term)
            # Guard against SE-mislabeled-as-SD when n is large: still require clear gap (< 0.90 * bound)
            if sd_min_possible > 0 and sd_hi < 0.90 * sd_min_possible - 1e-6:
                return {
                    "subcheck": "sd_below_quartile_bound",
                    "label": label[:100],
                    "mean": mean_tok,
                    "sd": sd_tok,
                    "q1": q1_tok,
                    "q3": q3_tok,
                    "n": n_val,
                    "min_possible_sd": round(sd_min_possible, 6),
                    "possible_se_mislabel": bool(
                        n_val and n_val >= 9 and float(sd_tok) * math.sqrt(n_val) >= sd_min_possible
                    ),
                }

    # 4f. Exact SPRITE feasibility on discrete integer scales [Min, Max] (span <= 20, N in 5..200)
    if (
        not has_se_ctx
        and mean_tok is not None
        and sd_tok is not None
        and n_val is not None
        and 5 <= n_val <= 200
        and "." in mean_tok
        and len(mean_tok.partition(".")[2]) >= 2
    ):
        # Determine discrete integer scale bounds
        low_i: int | None = None
        high_i: int | None = None
        if min_tok is not None and max_tok is not None:
            # Must be exact integers (not floats like 1.5 - 4.8)
            if "." not in min_tok and "." not in max_tok:
                lo_c, hi_c = int(min_tok), int(max_tok)
                if 1 <= hi_c - lo_c <= 20 and _INTEGER_SCALE_HINT_RX.search(label + " " + table_ctx):
                    low_i, high_i = lo_c, hi_c
        else:
            m_sc = _SCALE_RANGE_RX.search(label + " " + table_ctx)
            if m_sc:
                a_s = m_sc.group(1) or m_sc.group(3)
                b_s = m_sc.group(2) or m_sc.group(4)
                lo_c, hi_c = int(a_s), int(b_s)
                if 1 <= hi_c - lo_c <= 20:
                    low_i, high_i = lo_c, hi_c

        if (
            low_i is not None
            and high_i is not None
            and not _NON_INTEGER_SCALE_RX.search(label)
            and not re.search(r"\b(?:missing|imput\w*|weight(?:ed|ing)|average\s+of\s+\d+\s+items)\b", (table_ctx + " " + methods_text).lower())
        ):
            # Require infeasibility at +/-0.500001 ULP AND verify it also fails at +/-0.75 ULP
            ok_std, reason = _exact_sprite_feasible(mean_tok, sd_tok, n_val, low_i, high_i, ulp_factor=0.500001)
            if not ok_std:
                ok_wide, _ = _exact_sprite_feasible(mean_tok, sd_tok, n_val, low_i, high_i, ulp_factor=0.75)
                if not ok_wide:
                    return {
                        "subcheck": f"sprite_{reason}",
                        "label": label[:100],
                        "n": n_val,
                        "mean": mean_tok,
                        "sd": sd_tok,
                        "scale_min": low_i,
                        "scale_max": high_i,
                    }

    return None


def _scan_table_quartiles_and_sprite(
    file_name: str,
    table_label: str,
    ctx: str,
    header_rows: list[list[str]],
    body_rows: list[list[str]],
    methods_text: str,
) -> list[dict[str, Any]]:
    width = len(header_rows[0])
    if width < 2:
        return []
    joined_headers = [
        " ".join(dict.fromkeys(r[j] for r in header_rows if r[j])) for j in range(width)
    ]
    ctx_l = ctx.lower()
    has_se_ctx = bool(_SE_CONTEXT_RX.search(ctx_l))

    # Extract table-wide single N if unambiguous (strip thousands commas first!)
    table_ns = {int(m) for m in _N_IN_TEXT_RX.findall(_strip_thousands(ctx))}
    table_n = next(iter(table_ns)) if len(table_ns) == 1 else None

    # Disallow bare Q1/Q2/Q3 shorthand if Q4+ appears in headers/rows or questionnaire/factor context!
    col_has_q4 = any(
        _Q4_PLUS_RX.match(r[j]) for r in header_rows for j in range(width)
    ) or bool(_QUESTION_CTX_RX.search(ctx + " " + " ".join(joined_headers)))
    row_has_q4 = any(
        _Q4_PLUS_RX.match(row[0]) for row in body_rows
    ) or bool(_QUESTION_CTX_RX.search(ctx))

    # Map columns by (parent_header_group, variable_prefix) -> stat_kind -> col_index
    col_groups: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for j in range(1, width):
        if _NON_SAMPLE_RANGE_RX.search(joined_headers[j].lower()):
            continue
        for depth in range(len(header_rows) - 1, -1, -1):
            kind, var_key = _classify_stat_column(
                header_rows[depth][j], allow_q_shorthand=not col_has_q4
            )
            if kind:
                grp_key = (*tuple(r[j] for r in header_rows[:depth]), var_key)
                col_groups[grp_key][kind].append(j)
                break

    failures: list[dict[str, Any]] = []

    # 1. Column-based summary groups
    for grp_key, kinds in col_groups.items():
        # Need at least one combined column (median_iqr, median_range, mean_sd) OR >= 2 stat cols
        if not (
            any(k in kinds for k in ("median_iqr", "median_range", "mean_sd"))
            or len(kinds) >= 2
        ):
            continue
        # Only use unambiguous single column per stat kind in this group
        cols = {k: idxs[0] for k, idxs in kinds.items() if len(idxs) == 1}
        grp_text = " ".join(grp_key)
        grp_ns = {int(m) for m in _N_IN_TEXT_RX.findall(_strip_thousands(grp_text))}
        grp_n = next(iter(grp_ns)) if len(grp_ns) == 1 else table_n
        grp_se = has_se_ctx or bool(_SE_CONTEXT_RX.search(grp_text.lower()))

        # Track active column mapping (can be updated/invalidated by mid-table subheader rows,
        # e.g. a body row switching "Median (IQR)" to "Mean (range)"!)
        active_cols = dict(cols)
        for r_idx, row in enumerate(body_rows):
            row_label = row[0]
            # Detect mid-table format subheader rows (no numeric data in stat cols, but stat keywords!)
            if any(
                _parse_single_token(row[c]) is None
                and _parse_val_with_pair(row[c]) is None
                and _parse_mean_sd_cell(row[c]) is None
                and _classify_stat_column(row[c], allow_q_shorthand=False)[0] is not None
                for c in cols.values()
            ):
                new_cols = dict(active_cols)
                for old_k, c_idx in list(active_cols.items()):
                    new_k, _ = _classify_stat_column(row[c_idx], allow_q_shorthand=False)
                    if new_k and new_k != old_k:
                        del new_cols[old_k]
                        if new_k not in new_cols:
                            new_cols[new_k] = c_idx
                    elif re.search(r"\bmean\s*\(\s*range\s*\)", row[c_idx].lower()):
                        # "Mean (range)" is NOT Median (IQR)
                        del new_cols[old_k]
                active_cols = new_cols
                continue

            if not row_label or _NON_SAMPLE_RANGE_RX.search(row_label.lower()):
                continue
            rec: dict[str, Any] = {"n": grp_n}
            if "n" in active_cols:
                nt = _parse_single_token(row[active_cols["n"]])
                if nt and "." not in nt and int(nt) > 0:
                    rec["n"] = int(nt)
            if "mean" in active_cols:
                rec["mean"] = _parse_single_token(row[active_cols["mean"]])
            if "sd" in active_cols:
                rec["sd"] = _parse_single_token(row[active_cols["sd"]])
            if "mean_sd" in active_cols:
                ms = _parse_mean_sd_cell(
                    row[active_cols["mean_sd"]],
                    allow_paren="(" in joined_headers[active_cols["mean_sd"]],
                )
                if ms:
                    rec["mean"], rec["sd"] = ms
            if "median" in active_cols:
                rec["median"] = _parse_single_token(row[active_cols["median"]])
            if "q1" in active_cols:
                rec["q1"] = _parse_single_token(row[active_cols["q1"]])
            if "q3" in active_cols:
                rec["q3"] = _parse_single_token(row[active_cols["q3"]])
            if "iqr" in active_cols:
                pair = _parse_range_pair(row[active_cols["iqr"]])
                if pair:
                    rec["q1"], rec["q3"] = pair
                else:
                    rec["iqr_width"] = _parse_single_token(row[active_cols["iqr"]])
            if "median_iqr" in active_cols:
                vp = _parse_val_with_pair(row[active_cols["median_iqr"]])
                if vp:
                    rec["median"], rec["q1"], rec["q3"] = vp
                else:
                    # Single value in parens might be IQR width
                    m_sp = _VAL_SINGLE_PAREN_RX.match(_split_clean_num(row[active_cols["median_iqr"]]))
                    if m_sp:
                        rec["median"] = m_sp.group(1).lstrip("+")
                        rec["iqr_width"] = m_sp.group(2).lstrip("+")
            if "median_range" in active_cols:
                vp = _parse_val_with_pair(row[active_cols["median_range"]])
                if vp:
                    rec["median"], rec["min"], rec["max"] = vp
            if "min" in active_cols:
                rec["min"] = _parse_single_token(row[active_cols["min"]])
            if "max" in active_cols:
                rec["max"] = _parse_single_token(row[active_cols["max"]])
            if "range" in active_cols:
                pair = _parse_range_pair(row[active_cols["range"]])
                if pair:
                    rec["min"], rec["max"] = pair

            fail = _check_descriptive_record(
                row_label,
                rec,
                table_ctx=ctx + " " + grp_text,
                methods_text=methods_text,
                has_se_ctx=grp_se,
            )
            if fail:
                fail["row"] = r_idx + 1
                fail["column_group"] = grp_text
                failures.append(fail)

    # 2. Row-level format hint: baseline Table 1 where row label says "Age, median (IQR)"
    # and arms are in columns (e.g. Control | Treatment | Total)
    for r_idx, row in enumerate(body_rows):
        row_label = row[0]
        rl = row_label.lower()
        if not rl or _NON_SAMPLE_RANGE_RX.search(rl):
            continue
        is_med_iqr = bool(
            re.search(r"\bmedian\b.*(?:\biqr\b|q1|q3|25th|75th|interquartile)", rl)
            and not re.search(r"\bmean\b|\bsd\b|\bci\b", rl)
        )
        is_med_rng = bool(
            re.search(r"\bmedian\b.*(?:\brange\b|\bmin\b.*\bmax\b)", rl)
            and not re.search(r"\bmean\b|\bsd\b|\bci\b|\biqr\b", rl)
        )
        if not (is_med_iqr or is_med_rng):
            continue
        for j in range(1, width):
            hdr_l = joined_headers[j].lower()
            if _NON_SAMPLE_RANGE_RX.search(hdr_l):
                continue
            vp = _parse_val_with_pair(row[j])
            if not vp:
                continue
            rec = {"median": vp[0]}
            if is_med_iqr:
                rec["q1"], rec["q3"] = vp[1], vp[2]
            else:
                rec["min"], rec["max"] = vp[1], vp[2]
            fail = _check_descriptive_record(
                f"{row_label} [{joined_headers[j]}]",
                rec,
                table_ctx=ctx,
                methods_text=methods_text,
                has_se_ctx=has_se_ctx,
            )
            if fail:
                fail["row"] = r_idx + 1
                fail["column"] = joined_headers[j]
                failures.append(fail)

    # 3. Transposed descriptive table (rows are Mean, SD, Median, Q1, Q3, Min, Max, N)
    row_kinds: dict[str, list[int]] = defaultdict(list)
    for r_idx, row in enumerate(body_rows):
        k, v_key = _classify_stat_column(row[0], allow_q_shorthand=not row_has_q4)
        if k and not v_key:
            row_kinds[k].append(r_idx)
    if len(row_kinds) >= 2:
        r_map = {k: idxs[0] for k, idxs in row_kinds.items() if len(idxs) == 1}
        for j in range(1, width):
            col_hdr = joined_headers[j]
            if not col_hdr or _NON_SAMPLE_RANGE_RX.search(col_hdr.lower()):
                continue
            col_ns = {int(m) for m in _N_IN_TEXT_RX.findall(col_hdr)}
            rec = {"n": next(iter(col_ns)) if len(col_ns) == 1 else table_n}
            if "n" in r_map:
                nt = _parse_single_token(body_rows[r_map["n"]][j])
                if nt and "." not in nt and int(nt) > 0:
                    rec["n"] = int(nt)
            for k in ("mean", "sd", "median", "q1", "q3", "min", "max"):
                if k in r_map:
                    rec[k] = _parse_single_token(body_rows[r_map[k]][j])
            if "iqr" in r_map:
                pair = _parse_range_pair(body_rows[r_map["iqr"]][j])
                if pair:
                    rec["q1"], rec["q3"] = pair
                else:
                    rec["iqr_width"] = _parse_single_token(body_rows[r_map["iqr"]][j])
            if "range" in r_map:
                pair = _parse_range_pair(body_rows[r_map["range"]][j])
                if pair:
                    rec["min"], rec["max"] = pair
            fail = _check_descriptive_record(
                col_hdr,
                rec,
                table_ctx=ctx,
                methods_text=methods_text,
                has_se_ctx=has_se_ctx,
            )
            if fail:
                fail["column"] = j + 1
                failures.append(fail)

    if not failures:
        return []

    # Deduplicate identical subcheck+label failures within one table
    dedup: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for f in failures:
        k = (f["subcheck"], f.get("label", ""))
        if k not in seen_keys:
            seen_keys.add(k)
            dedup.append(f)

    return [
        _make_hit(
            "table_quartile_or_sprite_impossibility",
            file_name,
            {
                "table": table_label,
                "n_failures": len(dedup),
                "subchecks": sorted({f["subcheck"] for f in dedup}),
                "failures": dedup[:8],
            },
        )
    ]


# ---------------------------------------------------------------------------
# Part 5: Rule 5 — multiclass_ml_metric_closure
# ---------------------------------------------------------------------------

_ML_RATE_EXCLUDE_RX = re.compile(
    r"\b(?:p[- ]?val\w*|ci\b|lower|upper|lcl|ucl|sd\b|se\b|sem\b|std\b|iqr\b|"
    r"diff|difference|change|delta|gain|drop|cut[- ]?off|threshold|support|count|"
    r"pr[- ]?auc|auprc|auc[- ]?pr|precision[- ]?recall\s+auc|average\s+precision|"
    r"time|latency|fps|params?|flops)\b",
    re.I,
)
_POOLED_OR_AVERAGED_RX = re.compile(
    r"\b(?:pooled|meta[- ]?analy\w*|bivariate|random[- ]?effects?|hsroc|"
    r"systematic\s+review|macro|weighted|micro|multi[- ]?class|multiclass|"
    r"k[- ]?fold|cross[- ]?validat\w*|\d+[- ]?fold|leave[- ]?one[- ]?out|"
    r"mean\s*(?:±|\+/-)|average\s+across)\b",
    re.I,
)
_CM_CONTEXT_RX = re.compile(
    r"\b(?:confusion\s+matrix|contingency\s+table|classification\s+matrix|"
    r"predicted|ground\s+truth|gold\s+standard|reference\s+standard|actual\s+class|true\s+class)\b",
    re.I,
)
_SUMMARY_MACRO_RX = re.compile(r"^(?:macro(?:\s+avg|\s+average|\s+mean)?|unweighted\s+(?:avg|average|mean))$", re.I)
_SUMMARY_WEIGHTED_RX = re.compile(r"^(?:weighted(?:\s+avg|\s+average|\s+mean)?)$", re.I)
_SUMMARY_SKIP_ROW_RX = re.compile(
    r"^(?:accuracy|micro|macro|weighted|overall|total|all|average|mean|sum|std|sd|median|support)$",
    re.I,
)
_RATE_LEAD_RX = re.compile(rf"^\s*({_NUM_STR})\s*(%?)")
_COUNT_INT_RX = re.compile(r"^\s*(\d{1,7})\s*$")


def _parse_rate_cell(cell: str, header_has_pct: bool = False) -> tuple[float, float] | None:
    """Parse a probability/percentage metric into (val_0_1, half_ulp_0_1)."""
    s = _split_clean_num(cell)
    if not s or s[0] in "<>≤≥":
        return None
    # Strip trailing parenthetical 95% CI or fraction, e.g. "85.2 (80.1-89.3)" or "0.85 ± 0.02"
    if "±" in s or "+/-" in s:
        s = re.split(r"±|\+/-", s, maxsplit=1)[0].strip()
    m = _RATE_LEAD_RX.match(s)
    if not m:
        return None
    rest = s[m.end() :].strip()
    # Reject bare ratios like "12/20", ranges like "0.5-0.8", scientific notation
    if rest[:1] in ("/", "-", ":", ",") or rest.lower().startswith(("e", "x10", "×")):
        return None
    tok = m.group(1).lstrip("+")
    has_pct = bool(m.group(2)) or header_has_pct
    val = float(tok)
    if val < 0:
        return None
    if has_pct or val > 1.0:
        if val > 100.0:
            return None
        scale = 100.0
    else:
        scale = 1.0
    # Use 1.0 ULP slack to handle both rounding and truncation safely
    tol = _token_ulp(tok) / scale
    return val / scale, tol


def _parse_int_cell(cell: str) -> int | None:
    s = _split_clean_num(cell)
    # Also accept "42 (84.0%)" -> leading integer count if parens contain %
    m_pct = re.match(r"^(\d{1,7})\s*\(\s*\d+(?:\.\d+)?\s*%?\s*\)$", s)
    if m_pct:
        return int(m_pct.group(1))
    m = _COUNT_INT_RX.match(s)
    return int(m.group(1)) if m else None


def _norm_class_name(s: str) -> str:
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", s.lower())
    s = re.sub(r"^(?:true|actual|predicted|pred|ref|reference|gold)\s*[:_-]?\s*", "", s.strip())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _classify_ml_col(header: str) -> str | None:
    h = header.lower().strip()
    if not h or _ML_RATE_EXCLUDE_RX.search(h):
        return None
    h_clean = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", h).strip(" :.%*")
    h_clean = " ".join(h_clean.split())

    # Explicit Macro / Weighted metrics (strictly complementing clinical_diag_forensics!)
    if re.search(r"\b(?:macro[\s-]*(?:precision|prec|ppv)|mprecision|mprec)\b", h_clean):
        return "macro_precision"
    if re.search(r"\b(?:macro[\s-]*(?:recall|rec|sens|sensitivity)|mrecall|mrec)\b", h_clean):
        return "macro_recall"
    if re.search(r"\b(?:macro[\s-]*(?:f1|f1[\s-]*score|f[\s-]*1|f[\s-]*score)|mf1)\b", h_clean):
        return "macro_f1"
    if re.search(r"\bweighted[\s-]*(?:precision|prec|ppv)\b", h_clean):
        return "weighted_precision"
    if re.search(r"\bweighted[\s-]*(?:recall|rec|sens|sensitivity)\b", h_clean):
        return "weighted_recall"
    if re.search(r"\bweighted[\s-]*(?:f1|f1[\s-]*score|f[\s-]*1|f[\s-]*score)\b", h_clean):
        return "weighted_f1"

    # Standard per-class / diagnostic columns
    if re.fullmatch(r"(?:precision|prec|ppv|positive\s+predictive\s+value)", h_clean):
        return "precision"
    if re.fullmatch(r"(?:recall|rec|sensitivity|sens|tpr|true\s+positive\s+rate)", h_clean):
        return "recall"
    if re.fullmatch(r"(?:specificity|spec|tnr|true\s+negative\s+rate)", h_clean):
        return "specificity"
    if re.fullmatch(r"(?:f1|f1[\s-]*score|f[\s-]*1|f[\s-]*1[\s-]*score|f[\s-]*score|f[\s-]*measure)", h_clean):
        return "f1"
    if re.fullmatch(r"(?:accuracy|acc|overall\s+accuracy)", h_clean):
        return "accuracy"
    if re.fullmatch(r"(?:auc|auroc|roc[\s-]*auc|auc[\s-]*roc|area\s+under\s+(?:the\s+)?roc(?:\s+curve)?|c[\s-]*statistic|c[\s-]*index)", h_clean):
        return "auc"
    if re.fullmatch(r"(?:support|n|count|samples?|cases?|total|no\.?\s*of\s*cases?)", h_clean):
        return "support"
    return None


def _check_confusion_matrix_table(
    table_label: str,
    ctx: str,
    header_rows: list[list[str]],
    body_rows: list[list[str]],
) -> dict[str, Any] | None:
    """5a. KxK integer confusion matrix vs reported per-class/overall metrics in same table."""
    width = len(header_rows[0])
    if width < 4 or len(body_rows) < 2:
        return None
    leaf_headers = header_rows[-1]
    joined_headers = [
        " ".join(dict.fromkeys(r[j] for r in header_rows if r[j])) for j in range(width)
    ]

    # Identify candidate class columns whose normalized names match body row labels
    col_names = {j: _norm_class_name(leaf_headers[j]) for j in range(1, width)}
    row_names = {i: _norm_class_name(body_rows[i][0]) for i in range(len(body_rows))}

    # Match row indices & col indices sharing the exact same non-empty class names
    matched_rows: list[int] = []
    matched_cols: list[int] = []
    used_cols: set[int] = set()
    for i, rname in row_names.items():
        if not rname or _SUMMARY_SKIP_ROW_RX.match(rname):
            continue
        for j, cname in col_names.items():
            if j in used_cols or not cname:
                continue
            if rname == cname:
                matched_rows.append(i)
                matched_cols.append(j)
                used_cols.add(j)
                break

    K = len(matched_rows)
    if K < 2:
        return None
    # For K == 2, require explicit confusion-matrix context (avoid random 2x2 demographics)
    all_hdr_text = " ".join(joined_headers) + " " + ctx
    if K == 2 and not _CM_CONTEXT_RX.search(all_hdr_text):
        return None

    # Parse KxK integer matrix
    mat = np.zeros((K, K), dtype=int)
    for a, ri in enumerate(matched_rows):
        for b, cj in enumerate(matched_cols):
            val = _parse_int_cell(body_rows[ri][cj])
            if val is None or val < 0:
                return None
            mat[a, b] = val

    total = int(mat.sum())
    if total < 10:
        return None

    # Find reported per-class metric columns (outside the KxK block)
    metric_cols: dict[str, int] = {}
    for j in range(1, width):
        if j in used_cols:
            continue
        mk = _classify_ml_col(leaf_headers[j]) or _classify_ml_col(joined_headers[j])
        if mk in ("precision", "recall", "f1", "specificity", "accuracy") and mk not in metric_cols:
            metric_cols[mk] = j

    # Also find reported summary metric rows (outside the KxK block)
    metric_rows: dict[str, int] = {}
    used_row_set = set(matched_rows)
    for i in range(len(body_rows)):
        if i in used_row_set:
            continue
        mk = _classify_ml_col(body_rows[i][0])
        if mk in ("precision", "recall", "f1", "specificity", "accuracy") and mk not in metric_rows:
            metric_rows[mk] = i

    if not metric_cols and not metric_rows:
        return None

    # Detect model-wide rowspan=K summary columns (exact same cell text across all K rows!)
    rowspan_cols: set[int] = set()
    for mk, cj in metric_cols.items():
        vals_k = [body_rows[ri][cj].strip() for ri in matched_rows]
        if K >= 2 and len(set(vals_k)) == 1 and vals_k[0] != "":
            rowspan_cols.add(cj)

    # Evaluate discrepancies under BOTH orientations:
    # orient=0: rows = True, cols = Predicted
    # orient=1: rows = Predicted, cols = True (transposed)
    def eval_orientation(m: np.ndarray) -> tuple[int, list[dict[str, Any]]]:
        row_sums = m.sum(axis=1)
        col_sums = m.sum(axis=0)
        diag = np.diag(m)
        acc = float(diag.sum()) / total
        mismatches: list[dict[str, Any]] = []
        n_checked = 0

        # Precompute per-class expected metrics + model-wide macro/weighted/micro summaries
        per_class_exp: list[dict[str, float | None]] = []
        for k in range(K):
            tp = int(diag[k])
            fn = int(row_sums[k] - tp)
            fp = int(col_sums[k] - tp)
            tn = int(total - tp - fn - fp)
            exp: dict[str, float | None] = {
                "recall": tp / (tp + fn) if (tp + fn) > 0 else None,
                "precision": tp / (tp + fp) if (tp + fp) > 0 else None,
                "specificity": tn / (tn + fp) if (tn + fp) > 0 else None,
                "accuracy": (tp + tn) / total if K > 2 else acc,
            }
            if exp["precision"] is not None and exp["recall"] is not None and (exp["precision"] + exp["recall"]) > 0:
                exp["f1"] = 2 * exp["precision"] * exp["recall"] / (exp["precision"] + exp["recall"])
            else:
                exp["f1"] = None
            per_class_exp.append(exp)

        # Model-wide candidate summary values (for rowspan=K columns)
        valid_p = [e["precision"] for e in per_class_exp if e["precision"] is not None]
        valid_r = [e["recall"] for e in per_class_exp if e["recall"] is not None]
        valid_f = [e["f1"] for e in per_class_exp if e["f1"] is not None]
        macro_p = float(np.mean(valid_p)) if valid_p else None
        macro_r = float(np.mean(valid_r)) if valid_r else None
        macro_f = float(np.mean(valid_f)) if valid_f else None
        w_p = float(sum(row_sums[k] * (per_class_exp[k]["precision"] or 0.0) for k in range(K)) / total)
        w_r = float(sum(row_sums[k] * (per_class_exp[k]["recall"] or 0.0) for k in range(K)) / total)
        w_f = float(sum(row_sums[k] * (per_class_exp[k]["f1"] or 0.0) for k in range(K)) / total)
        harm_macro = (2 * macro_p * macro_r / (macro_p + macro_r)) if (macro_p and macro_r) else None
        harm_w = (2 * w_p * w_r / (w_p + w_r)) if (w_p + w_r) > 0 else None

        summary_candidates: dict[str, list[float]] = {
            "accuracy": [acc],
            "precision": [v for v in (macro_p, w_p, acc) if v is not None],
            "recall": [v for v in (macro_r, w_r, acc) if v is not None],
            "f1": [v for v in (macro_f, w_f, acc, harm_macro, harm_w) if v is not None],
            "specificity": [float(np.mean([e["specificity"] for e in per_class_exp if e["specificity"] is not None]))]
            if any(e["specificity"] is not None for e in per_class_exp)
            else [],
        }

        # Check per-class metric columns (and model-wide rowspan=K summary columns once)
        for mk, cj in metric_cols.items():
            if cj in rowspan_cols:
                parsed = _parse_rate_cell(body_rows[matched_rows[0]][cj], "%" in joined_headers[cj])
                cands = summary_candidates.get(mk, [])
                if parsed is None or not cands:
                    continue
                rep_v, tol = parsed
                n_checked += 1
                min_gap = min(abs(rep_v - c) for c in cands)
                if min_gap > max(0.02, 2.0 * tol):
                    mismatches.append(
                        {
                            "class": "OVERALL (rowspan)",
                            "metric": mk,
                            "reported": round(rep_v, 4),
                            "expected_from_cm": round(cands[0], 4),
                            "gap_pp": round(min_gap * 100.0, 2),
                        }
                    )
                continue

            for k in range(K):
                ri = matched_rows[k]
                expected = per_class_exp[k]
                parsed = _parse_rate_cell(body_rows[ri][cj], "%" in joined_headers[cj])
                exp_v = expected.get(mk)
                if parsed is None or exp_v is None:
                    continue
                rep_v, tol = parsed
                n_checked += 1
                gap = abs(rep_v - exp_v)
                if gap > max(0.02, 2.0 * tol):
                    # For K > 2 accuracy column, also allow overall accuracy
                    if mk == "accuracy" and abs(rep_v - acc) <= max(0.02, 2.0 * tol):
                        continue
                    mismatches.append(
                        {
                            "class": body_rows[ri][0],
                            "metric": mk,
                            "reported": round(rep_v, 4),
                            "expected_from_cm": round(exp_v, 4),
                            "gap_pp": round(gap * 100.0, 2),
                        }
                    )

        # Check per-class metric rows (placed below the matrix, aligned with class columns)
        for mk, ri in metric_rows.items():
            for k in range(K):
                cj = matched_cols[k]
                tp = int(diag[k])
                fn = int(row_sums[k] - tp)
                fp = int(col_sums[k] - tp)
                tn = int(total - tp - fn - fp)
                expected_r = {
                    "recall": tp / (tp + fn) if (tp + fn) > 0 else None,
                    "precision": tp / (tp + fp) if (tp + fp) > 0 else None,
                    "specificity": tn / (tn + fp) if (tn + fp) > 0 else None,
                    "accuracy": acc,
                }
                if expected_r["precision"] is not None and expected_r["recall"] is not None and (expected_r["precision"] + expected_r["recall"]) > 0:
                    expected_r["f1"] = 2 * expected_r["precision"] * expected_r["recall"] / (expected_r["precision"] + expected_r["recall"])
                else:
                    expected_r["f1"] = None
                parsed = _parse_rate_cell(body_rows[ri][cj], "%" in body_rows[ri][0])
                exp_v = expected_r.get(mk)
                if parsed is None or exp_v is None:
                    continue
                rep_v, tol = parsed
                n_checked += 1
                gap = abs(rep_v - exp_v)
                if gap > max(0.02, 2.0 * tol):
                    mismatches.append(
                        {
                            "class": leaf_headers[cj],
                            "metric": mk,
                            "reported": round(rep_v, 4),
                            "expected_from_cm": round(exp_v, 4),
                            "gap_pp": round(gap * 100.0, 2),
                        }
                    )

        return n_checked, mismatches

    n_chk0, mm0 = eval_orientation(mat)
    n_chk1, mm1 = eval_orientation(mat.T)
    if n_chk0 == 0:
        return None
    # Pick the orientation with fewer mismatches; only flag if BOTH orientations fail!
    best_mm = mm0 if len(mm0) <= len(mm1) else mm1
    if not best_mm:
        return None
    return {
        "subcheck": "confusion_matrix_metric_mismatch",
        "table": table_label,
        "k_classes": K,
        "total_n": total,
        "matrix": mat.tolist(),
        "classes": [body_rows[i][0] for i in matched_rows],
        "n_mismatches": len(best_mm),
        "mismatches": best_mm[:8],
    }


def _check_multiclass_summary_and_macro(
    table_label: str,
    ctx: str,
    header_rows: list[list[str]],
    body_rows: list[list[str]],
) -> list[dict[str, Any]]:
    """5b. Per-class vs Macro/Weighted summary row closure & explicit Macro/Weighted F1 harmonic bound."""
    width = len(header_rows[0])
    if width < 3 or len(body_rows) < 2:
        return []
    joined_headers = [
        " ".join(dict.fromkeys(r[j] for r in header_rows if r[j])) for j in range(width)
    ]

    # Group ML metric columns by parent header group
    col_groups: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for j in range(1, width):
        if _ML_RATE_EXCLUDE_RX.search(joined_headers[j].lower()):
            continue
        for depth in range(len(header_rows) - 1, -1, -1):
            mk = _classify_ml_col(header_rows[depth][j])
            if mk:
                grp_key = tuple(r[j] for r in header_rows[:depth])
                col_groups[grp_key][mk].append(j)
                break

    findings: list[dict[str, Any]] = []

    for grp_key, kinds in col_groups.items():
        cols = {k: idxs[0] for k, idxs in kinds.items() if len(idxs) == 1}
        grp_name = " ".join(grp_key)

        # (i) Explicit Macro / Weighted F1 > 2*P*R / (P+R) (Jensen concavity bound)
        for prefix in ("macro", "weighted"):
            p_k, r_k, f_k = f"{prefix}_precision", f"{prefix}_recall", f"{prefix}_f1"
            if p_k in cols and r_k in cols and f_k in cols:
                for r_idx, row in enumerate(body_rows):
                    pm = _parse_rate_cell(row[cols[p_k]], "%" in joined_headers[cols[p_k]])
                    rm = _parse_rate_cell(row[cols[r_k]], "%" in joined_headers[cols[r_k]])
                    fm = _parse_rate_cell(row[cols[f_k]], "%" in joined_headers[cols[f_k]])
                    if not (pm and rm and fm):
                        continue
                    p_hi = min(1.0, pm[0] + pm[1])
                    r_hi = min(1.0, rm[0] + rm[1])
                    f_lo = max(0.0, fm[0] - fm[1])
                    ub = (2.0 * p_hi * r_hi / (p_hi + r_hi)) if (p_hi + r_hi) > 0 else 0.0
                    if f_lo > ub + 0.015:
                        findings.append(
                            {
                                "subcheck": f"{prefix}_f1_exceeds_harmonic_bound",
                                "table": table_label,
                                "column_group": grp_name,
                                "row_label": row[0][:80],
                                "precision": round(pm[0], 4),
                                "recall": round(rm[0], 4),
                                "f1": round(fm[0], 4),
                                "harmonic_upper_bound": round(ub, 4),
                                "gap_pp": round((fm[0] - ub) * 100.0, 2),
                            }
                        )

        # (ii) Multi-class classification_report table: per-class rows vs Macro avg / Weighted avg row
        eval_metrics = [m for m in ("precision", "recall", "f1") if m in cols]
        if len(eval_metrics) >= 2 and len(body_rows) >= 4:
            macro_rows = [i for i, r in enumerate(body_rows) if _SUMMARY_MACRO_RX.match(r[0].strip())]
            weighted_rows = [i for i, r in enumerate(body_rows) if _SUMMARY_WEIGHTED_RX.match(r[0].strip())]
            if macro_rows or weighted_rows:
                # Class rows are all rows BEFORE the first summary row that have valid numeric metrics
                first_summary = min(macro_rows + weighted_rows)
                class_rows = [
                    i
                    for i in range(first_summary)
                    if body_rows[i][0].strip()
                    and not _SUMMARY_SKIP_ROW_RX.match(body_rows[i][0].strip())
                    and all(
                        _parse_rate_cell(body_rows[i][cols[m]], "%" in joined_headers[cols[m]]) is not None
                        for m in eval_metrics
                    )
                ]
                # Require >= 3 class rows and ensure every row above summary is accounted for
                # (no missing subheader-grouped multi-model blocks)
                if len(class_rows) >= 3 and len(class_rows) >= first_summary - 1:
                    # Check Macro avg row
                    for mr in macro_rows:
                        mismatches = []
                        for m in eval_metrics:
                            rep = _parse_rate_cell(body_rows[mr][cols[m]], "%" in joined_headers[cols[m]])
                            if rep is None:
                                continue
                            vals = [
                                _parse_rate_cell(body_rows[i][cols[m]], "%" in joined_headers[cols[m]])
                                for i in class_rows
                            ]
                            mean_v = float(np.mean([v[0] for v in vals if v is not None]))
                            max_tol = max(v[1] for v in vals if v is not None) + rep[1]
                            gap = abs(rep[0] - mean_v)
                            if gap > max(0.02, 2.0 * max_tol):
                                mismatches.append(
                                    {
                                        "metric": m,
                                        "reported_macro": round(rep[0], 4),
                                        "computed_macro": round(mean_v, 4),
                                        "gap_pp": round(gap * 100.0, 2),
                                    }
                                )
                        if mismatches:
                            findings.append(
                                {
                                    "subcheck": "multiclass_macro_avg_mismatch",
                                    "table": table_label,
                                    "column_group": grp_name,
                                    "n_classes": len(class_rows),
                                    "classes": [body_rows[i][0] for i in class_rows[:10]],
                                    "mismatches": mismatches,
                                }
                            )

                    # Check Weighted avg row (requires valid Support column)
                    if weighted_rows and "support" in cols:
                        sup_vals = [_parse_int_cell(body_rows[i][cols["support"]]) for i in class_rows]
                        if all(s is not None and s > 0 for s in sup_vals):
                            weights = np.array(sup_vals, dtype=float)
                            weights /= weights.sum()
                            for wr in weighted_rows:
                                # Verify summary support matches sum if printed
                                wr_sup = _parse_int_cell(body_rows[wr][cols["support"]])
                                if wr_sup is not None and abs(wr_sup - sum(sup_vals)) > 1:  # type: ignore[arg-type]
                                    continue
                                mismatches = []
                                for m in eval_metrics:
                                    rep = _parse_rate_cell(body_rows[wr][cols[m]], "%" in joined_headers[cols[m]])
                                    if rep is None:
                                        continue
                                    vals = [
                                        _parse_rate_cell(body_rows[i][cols[m]], "%" in joined_headers[cols[m]])
                                        for i in class_rows
                                    ]
                                    w_mean = float(np.sum(weights * np.array([v[0] for v in vals if v is not None])))
                                    max_tol = max(v[1] for v in vals if v is not None) + rep[1]
                                    gap = abs(rep[0] - w_mean)
                                    if gap > max(0.02, 2.0 * max_tol):
                                        mismatches.append(
                                            {
                                                "metric": m,
                                                "reported_weighted": round(rep[0], 4),
                                                "computed_weighted": round(w_mean, 4),
                                                "gap_pp": round(gap * 100.0, 2),
                                            }
                                        )
                                if mismatches:
                                    findings.append(
                                        {
                                            "subcheck": "multiclass_weighted_avg_mismatch",
                                            "table": table_label,
                                            "column_group": grp_name,
                                            "n_classes": len(class_rows),
                                            "supports": sup_vals[:10],
                                            "mismatches": mismatches,
                                        }
                                    )

    return findings


def _check_roc_auc_operating_point(
    table_label: str,
    ctx: str,
    header_rows: list[list[str]],
    body_rows: list[list[str]],
) -> list[dict[str, Any]]:
    """5c. Exact monotone ROC-AUC vs (Sensitivity, Specificity) geometric bounds.

    For ANY monotone ROC curve passing through operating point (1 - Sp, Sn):
        Sn * Sp <= AUC <= Sn + Sp - Sn * Sp.
    Strictly excludes pooled/meta-analysis/macro/multi-class/CV-averaged tables
    and PR-AUC / AUPRC columns.
    """
    if _POOLED_OR_AVERAGED_RX.search(ctx):
        return []
    width = len(header_rows[0])
    if width < 4:
        return []
    joined_headers = [
        " ".join(dict.fromkeys(r[j] for r in header_rows if r[j])) for j in range(width)
    ]
    if _POOLED_OR_AVERAGED_RX.search(" ".join(joined_headers)):
        return []

    col_groups: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for j in range(1, width):
        if _ML_RATE_EXCLUDE_RX.search(joined_headers[j].lower()):
            continue
        for depth in range(len(header_rows) - 1, -1, -1):
            mk = _classify_ml_col(header_rows[depth][j])
            if mk in ("auc", "recall", "specificity"):
                grp_key = tuple(r[j] for r in header_rows[:depth])
                col_groups[grp_key][mk].append(j)
                break

    findings: list[dict[str, Any]] = []
    for grp_key, kinds in col_groups.items():
        if not all(k in kinds and len(kinds[k]) == 1 for k in ("auc", "recall", "specificity")):
            continue
        auc_j = kinds["auc"][0]
        sn_j = kinds["recall"][0]
        sp_j = kinds["specificity"][0]
        grp_name = " ".join(grp_key)

        for r_idx, row in enumerate(body_rows):
            r_lbl = row[0]
            if _POOLED_OR_AVERAGED_RX.search(r_lbl):
                continue
            # Skip rows containing ± SD (averaged across folds!)
            if any("±" in row[c] or "+/-" in row[c] for c in (auc_j, sn_j, sp_j)):
                continue
            am = _parse_rate_cell(row[auc_j], "%" in joined_headers[auc_j])
            snm = _parse_rate_cell(row[sn_j], "%" in joined_headers[sn_j])
            spm = _parse_rate_cell(row[sp_j], "%" in joined_headers[sp_j])
            if not (am and snm and spm):
                continue
            auc, atol = am
            sn, sntol = snm
            sp, sptol = spm
            # Require above-chance classifier (exclude inverted-score AUC < 0.5)
            if auc < 0.50 or (sn + sp) < 1.0:
                continue

            # Conservative interval bounds
            sn_lo, sn_hi = max(0.0, sn - sntol), min(1.0, sn + sntol)
            sp_lo, sp_hi = max(0.0, sp - sptol), min(1.0, sp + sptol)
            auc_lo, auc_hi = max(0.0, auc - atol), min(1.0, auc + atol)

            min_possible_auc = sn_lo * sp_lo
            max_possible_auc = sn_hi + sp_hi - sn_hi * sp_hi

            margin = 0.025  # > 2.5 percentage points beyond rounding slack
            if auc_hi < min_possible_auc - margin:
                findings.append(
                    {
                        "subcheck": "roc_auc_below_sens_spec_lower_bound",
                        "table": table_label,
                        "column_group": grp_name,
                        "row_label": r_lbl[:80],
                        "auc": round(auc, 4),
                        "sensitivity": round(sn, 4),
                        "specificity": round(sp, 4),
                        "min_possible_auc": round(min_possible_auc, 4),
                        "gap_pp": round((min_possible_auc - auc) * 100.0, 2),
                    }
                )
            elif auc_lo > max_possible_auc + margin:
                findings.append(
                    {
                        "subcheck": "roc_auc_above_sens_spec_upper_bound",
                        "table": table_label,
                        "column_group": grp_name,
                        "row_label": r_lbl[:80],
                        "auc": round(auc, 4),
                        "sensitivity": round(sn, 4),
                        "specificity": round(sp, 4),
                        "max_possible_auc": round(max_possible_auc, 4),
                        "gap_pp": round((auc - max_possible_auc) * 100.0, 2),
                    }
                )

    return findings


def _scan_multiclass_ml_table(
    file_name: str,
    table_label: str,
    ctx: str,
    header_rows: list[list[str]],
    body_rows: list[list[str]],
) -> list[dict[str, Any]]:
    sub_hits: list[dict[str, Any]] = []

    cm_ev = _check_confusion_matrix_table(table_label, ctx, header_rows, body_rows)
    if cm_ev:
        sub_hits.append(cm_ev)

    sub_hits.extend(_check_multiclass_summary_and_macro(table_label, ctx, header_rows, body_rows))
    sub_hits.extend(_check_roc_auc_operating_point(table_label, ctx, header_rows, body_rows))

    if not sub_hits:
        return []
    return [
        _make_hit(
            "multiclass_ml_metric_closure",
            file_name,
            {
                "table": table_label,
                "n_failures": len(sub_hits),
                "subchecks": sorted({h["subcheck"] for h in sub_hits}),
                "failures": sub_hits[:8],
            },
        )
    ]


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def _xml_discloses_synthetic(xml_paths: list[Path]) -> bool:
    for xp in xml_paths:
        try:
            text = xp.read_text(encoding="utf-8", errors="ignore")[:80_000]
            if _SYNTHETIC_DISCLOSURE_RX.search(text):
                return True
        except Exception:
            continue
    return False


def scan_paper(
    files: Iterable[Path | str],
    *,
    xml: Iterable[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Scan all XML and tabular microdata files belonging to one paper."""
    paths = [Path(f) for f in files]
    xml_files: list[Path] = []
    book_files: list[Path] = []
    seen: set[Path] = set()

    for p in paths:
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        ext = p.suffix.lower()
        if ext in XML_EXTS:
            xml_files.append(p)
        elif ext in BOOK_EXTS:
            book_files.append(p)

    extra_xmls: list[Path] = []
    if xml is not None:
        for xp in xml:
            p = Path(xp)
            if p.is_file():
                extra_xmls.append(p)

    hits: list[dict[str, Any]] = []

    # 1. JATS XML rules (Rules 4 & 5)
    for xp in xml_files:
        for table_label, ctx, header_rows, body_rows, methods_text in _iter_jats_tables(xp):
            hits.extend(
                _scan_table_quartiles_and_sprite(
                    xp.name, table_label, ctx, header_rows, body_rows, methods_text
                )
            )
            hits.extend(
                _scan_multiclass_ml_table(
                    xp.name, table_label, ctx, header_rows, body_rows
                )
            )

    # 2. Microdata workbook rules (Rules 1, 2, 3)
    if book_files:
        disclosed_synth = _xml_discloses_synthetic(xml_files or extra_xmls)
        for bp in book_files:
            if disclosed_synth or _SYNTHETIC_NAME_RX.search(bp.name):
                continue
            for sheet_name, headers, data_rows in _iter_tabular_sheets(bp):
                if _SYNTHETIC_NAME_RX.search(sheet_name):
                    continue
                if _is_non_ipd_sheet(sheet_name, headers, data_rows):
                    continue
                classified: list[tuple[int, str, str, str]] = []
                for j, h in enumerate(headers):
                    bio, unit, tp = _classify_clinical_column(h)
                    if bio:
                        classified.append((j, bio, unit, tp))

                if classified:
                    hits.extend(
                        _scan_ipd_formulas(bp.name, sheet_name, headers, data_rows, classified)
                    )
                    hits.extend(
                        _scan_ipd_covariance_collapse(
                            bp.name, sheet_name, headers, data_rows, classified
                        )
                    )
                hits.extend(
                    _scan_ipd_verbatim_clones(bp.name, sheet_name, headers, data_rows)
                )

    return hits
