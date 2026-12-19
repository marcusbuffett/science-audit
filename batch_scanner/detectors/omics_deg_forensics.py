"""Track E (batch_v14): Omics, DEG/GSEA Recomputation & Preclinical Xenograft Forensics.

High-precision, deterministic forensic detectors for supplemental omics tables
(`.xlsx`, `.csv`, `.tsv`), JATS XML tables, and preclinical xenograft Source Data:

1. ``deg_bh_padj_inconsistency``:
   - Rule 1a: Impossible ``padj < pvalue * 0.98`` across >= 5 genes (with decimal
     rounding-interval tolerance and Storey q-value ``pi0`` guard).
   - Rule 1b: Monotonicity / rank-order inversion across >= 10 gene pairs
     (``p_i * 2 <= p_j`` yet ``padj_i >= 2 * padj_j``) within the same test/contrast,
     strictly stratified by cluster/contrast/tissue/condition columns and guarded
     against unlabeled concatenated multi-contrast tables and IHW covariate weighting.
   - Rule 1c: Extreme Wald / test-statistic vs. p-value contradiction (> 3 orders of
     magnitude across >= 10 genes when an explicit ``stat`` column disagrees with
     ``pvalue``, guarded against ``lfcShrink``/``apeglm``/``ashr``, ``limma``
     moderated-t, chi-squared LRT, F-statistics, and p-value underflow flooring).

2. ``gsea_enrichment_impossible``:
   - Rule 2a: Impossible set-size arithmetic (``k > M``, ``k > n``, ``M > N``, ``n > N``)
     on GO/KEGG/Reactome enrichment tables (``.xlsx``/``.csv``/``.tsv`` or JATS XML).
   - Rule 2b: Impossible ``padj < pvalue * 0.98`` across >= 3 pathways (with Storey
     ``qvalue`` and rounding guards).
   - Rule 2c: Exact hypergeometric / Fisher's exact recomputation contradiction
     (> 3 orders of magnitude across >= 5 pathways, accounting for ``k`` vs ``k-1``,
     DAVID EASE ``k-2``, one- vs two-sided Fisher's exact, and disjoint background).

3. ``omics_sex_gene_contradiction``:
   - Cross-checks explicit sample sex labels (Male vs. Female) against ``XIST``/``Xist``
     and >= 2 Y-linked genes (``RPS4Y1``, ``DDX3Y``, ``UTY``, ``KDM5D``, ``EIF1AY``,
     ``ZFY``, ``USP9Y`` / mouse orthologs / Ensembl IDs), requiring clean bimodal
     separation (>= 4-fold / >= 2 log2 units) and >= 3 contradicted samples.

4. ``omics_cloned_expression_samples``:
   - Flags distinct biological sample columns in multi-gene expression matrices
     (>= 50 non-zero distinct genes, >= 4 sample columns) with exact or affine-identical
     vectors (``|r| > 0.99999``, trimmed ``|r| > 0.99999``, Spearman ``|rho| > 0.9999``),
     excluding summary/annotation/technical-replicate/same-sample-renormalized and
     formula-derived columns.

5. ``xenograft_volume_formula_violation``:
   - Checks tumor ``Length``, ``Width``, (optional ``Height``), and ``Volume`` columns
     (>= 10 valid numeric rows in oncology/preclinical context) against all standard
     tumor-volume formulas and mm/cm unit scalings (with rounding propagation), flagging
     either universal violation (>= 25% and >= 6 rows deviating > 25% from every formula)
     or sharp mid-column formula switching between Control and Treated arms.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from lxml import etree
from openpyxl import load_workbook
from scipy import stats

MODULE = "omics_v14"

V14_RULES: set[str] = {
    "deg_bh_padj_inconsistency",
    "gsea_enrichment_impossible",
    "omics_sex_gene_contradiction",
    "omics_cloned_expression_samples",
    "xenograft_volume_formula_violation",
}
V14_OMICS_RULES = V14_RULES

TABULAR_EXTS = {".xlsx", ".csv", ".tsv"}
XML_EXTS = {".xml", ".nxml"}

MAX_FILE_BYTES = 40 << 20
MAX_XLSX_BYTES = 12 << 20
MAX_SHARED_STRINGS_UNCOMPRESSED = 40 << 20
MAX_SHEET_ROWS = 25_000
MAX_SHEET_COLS = 200
HEADER_SCAN_ROWS = 30
MAX_EMPTY_ROW_RUN = 50

_DASH_TRANS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-"})

# ---------------------------------------------------------------------------
# Numeric & header normalization helpers
# ---------------------------------------------------------------------------

_NUM_SCI_RX = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
_DEC_RX = re.compile(r"^[+-]?\d*\.(\d+)$")
_INT_RX = re.compile(r"^[+-]?\d+$")
_FRAC_RX = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
_INEQ_RX = re.compile(r"^\s*[<>≤≥]=?\s*")


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (datetime.datetime, datetime.date)):
        return ""
    s = str(val).translate(_DASH_TRANS).replace("\u00a0", " ").replace("\u2009", " ")
    return " ".join(s.split()).strip()


def _parse_float_and_ulp(val: Any) -> tuple[float | None, float]:
    """Return (float_value, half_ulp) for a cell value.

    half_ulp reflects decimal display rounding if the cell is a decimal string
    (e.g. '0.001' -> 0.0005), or 0.0 for full-precision floats / scientific notation.
    Returns (None, 0.0) for non-numeric, NaN, Inf, dates, or inequality strings (<0.001).
    """
    if val is None or isinstance(val, (bool, datetime.datetime, datetime.date)):
        return None, 0.0
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return None, 0.0
        # Check if an integer float came from Excel formatting; assume exact
        return f, 0.0
    s = _clean_str(val)
    if not s or s.startswith("="):
        return None, 0.0
    if _INEQ_RX.match(s):
        return None, 0.0
    # Strip thousands commas like 1,234.56 (only valid comma grouping)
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
        ulp = 0.5 * (10.0 ** (-len(m.group(1))))
        return f, ulp
    if _INT_RX.fullmatch(s):
        return f, 0.5
    # Scientific notation like 1.2e-5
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


def _norm_header(h: Any) -> str:
    s = _clean_str(h).lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _header_tokens(h: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", h.lower()) if t]


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _make_hit(
    *,
    rule: str,
    file_name: str,
    score: float,
    tier: str = "high",
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "rule": rule,
        "module": MODULE,
        "tier": tier,
        "score": round(float(score), 4),
        "file": file_name,
        "evidence": _json_safe(evidence),
    }


# ---------------------------------------------------------------------------
# Column classification regexes
# ---------------------------------------------------------------------------

# NEGATIVE guards for p-value / padj columns
_NEG_PVAL_RX = re.compile(
    r"(?:neg[_\s.-]*log|-\s*log\d*|log10|log2|ln[_\s.-]*p|rank|cutoff|thresh|"
    r"percent|pct|prop|power|pos(?:ition)?|prior|posterior|pip|ppde|lfdr|lfsr|"
    r"s[_\s.-]?val(?:ue)?|b[_\s.-]?stat|lods|bayes|perm(?:utation)?s?|"
    r"bootstrap|sample|count|num|n[_\s.-]?genes?)",
    re.IGNORECASE,
)

# Adjusted p-value header patterns
_PADJ_EXACT_RX = re.compile(
    r"(?:^|[\s._:/|-])("
    r"p[\s._-]*adj(?:ust(?:ed)?)?|"
    r"p[\s._-]*val(?:ue)?s?[\s._-]*adj(?:ust(?:ed)?)?|"
    r"adj(?:ust(?:ed)?)?[\s._-]*p(?:[\s._-]*val(?:ue)?s?)?|"
    r"fdr(?:[\s._-]*(?:bh|adj|q|val(?:ue)?|p(?:val(?:ue)?)?))?|"
    r"q[\s._-]*va(?:l(?:ue)?s?|ue)|"
    r"bh[\s._-]*(?:p(?:val(?:ue)?|adj)?|fdr|corrected)?|"
    r"benjamini(?:[\s._-]*hochberg)?|"
    r"bonferroni(?:[\s._-]*p(?:val(?:ue)?)?)?|"
    r"p[\s._-]*bonf(?:erroni)?|"
    r"holm(?:[\s._-]*p(?:val(?:ue)?)?)?|"
    r"corrected[\s._-]*p(?:[\s._-]*val(?:ue)?)?"
    r")(?:$|[\s._:/|()-]|\d)",
    re.IGNORECASE,
)
_QVAL_ONLY_RX = re.compile(
    r"(?:^|[\s._:/|-])(q[\s._-]*va(?:l(?:ue)?s?|ue)|q)(?:$|[\s._:/|()-])",
    re.IGNORECASE,
)
_EXPLICIT_BH_BONF_RX = re.compile(
    r"(?:p[\s._-]*adj(?:ust(?:ed)?)?|p[\s._-]*val(?:ue)?s?[\s._-]*adj(?:ust(?:ed)?)?|adj(?:ust(?:ed)?)?[\s._-]*p|benjamini|bonferroni|holm|\bbh\b)",
    re.IGNORECASE,
)

# Raw p-value header patterns
_PVAL_EXACT_RX = re.compile(
    r"(?:^|[\s._:/-])("
    r"p[\s._-]*val(?:ue)?s?|"
    r"raw[\s._-]*p(?:[\s._-]*val(?:ue)?)?|"
    r"nom(?:inal)?[\s._-]*p(?:[\s._-]*val(?:ue)?)?|"
    r"unadj(?:usted)?[\s._-]*p(?:[\s._-]*val(?:ue)?)?|"
    r"pr\s*\(\s*>\s*\|?[ztf]\|?\s*\)"
    r")(?:$|[\s._:/()-]|\d)",
    re.IGNORECASE,
)
_PVAL_BARE_RX = re.compile(r"^p(?:\s*\(.*\))?$", re.IGNORECASE)

# LogFC / effect size patterns
_LOGFC_RX = re.compile(
    r"(?:^|[\s._:/-])("
    r"(?:avg[\s._-]*)?log2?[\s._-]*(?:fc|fold[\s._-]*change)|"
    r"lfc|log2fc|logfc|log2foldchange|"
    r"fold[\s._-]*change"
    r")(?:$|[\s._:/()-]|\d)",
    re.IGNORECASE,
)
_LOG2FC_STRICT_RX = re.compile(
    r"(?:log2[\s._-]*(?:fc|fold[\s._-]*change)|log2fc|log2foldchange|avg_log2fc|\blfc\b)",
    re.IGNORECASE,
)

# lfcSE & test statistic patterns
_LFCSE_RX = re.compile(
    r"(?:^|[\s._:/-])(lfc[\s._-]*se|log2?fc[\s._-]*se|se[\s._-]*lfc|std[\s._-]*err(?:or)?)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_STAT_RX = re.compile(
    r"(?:^|[\s._:/-])(stat|wald(?:[\s._-]*stat(?:istic)?)?|z[\s._-]*stat|z[\s._-]*score|t[\s._-]*stat|t[\s._-]*value|^t$|^z$)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_NON_SIGNED_STAT_RX = re.compile(
    r"(?:^|[\s._:/-])(lr|lrt|chi2|chisq|f[\s._-]*stat|f[\s._-]*val|anova|nes|enrichment[\s._-]*score)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)

# Gene identifier column patterns (strict: no bare 'id' or 'name' to avoid Subject_ID / Genome ID)
_GENE_HEADER_RX = re.compile(
    r"(?:^|[\s._:/-])("
    r"gene(?:[\s._-]*(?:id|name|names|symbol))?|"
    r"symbol|hgnc|mgi|ensembl|ensg|ensmusg|entrez|refseq|"
    r"transcript(?:[\s._-]*(?:id|name))?|"
    r"protein(?:[\s._-]*(?:id|name))?|uniprot|probe(?:[\s._-]*id)?|"
    r"feature(?:[\s._-]*(?:id|name))?|locus|orf|mirna|lncrna|circrna|"
    r"rowname|rownames"
    r")(?:$|[\s._:/()-])",
    re.IGNORECASE,
)

_PATHWAY_OR_MOTIF_ID_RX = re.compile(
    r"^(?:GO:\d+|R-[A-Z]{3}-\d+|WP\d+|hsa\d+|mmu\d+|KEGG_|HALLMARK_|REACTOME_|GOBP_|GOMF_|GOCC_|.+_HUMAN\..+|.+_MOUSE\..+)$",
    re.IGNORECASE,
)

# Grouping / stratification column patterns (for Rule 1b multi-contrast guard)
_GROUP_COL_RX = re.compile(
    r"(?:^|[\s._:/-])("
    r"cluster|subcluster|contrast|comparison|comp|group|tissue|cell[\s._-]*type|celltype|cell|"
    r"condition|treatment|treat|time[\s._-]*point|time|stage|sub[\s._-]*type|subtype|type|"
    r"cohort|dataset|data[\s._-]*set|batch|sample|model|panel|figure|assay|"
    r"method|chr|chrom(?:osome)?|category|class|module|pathway|term|ontology|"
    r"species|organ|region|sex|gender|age|genotype|strain|dose|sheet|table|"
    r"test|analysis|ident|direction|regulation|status|set|library|source|database|db|"
    r"phenotype|trait|modality|biotype|case[\s._-]*counts?|control[\s._-]*counts?|"
    r"lineage|population|pop|compartment|state|phase|cluster[\s._-]*id"
    r")(?:$|[\s._:/()-]|\d)",
    re.IGNORECASE,
)

_BASEMEAN_RX = re.compile(
    r"(?:^|[\s._:/-])(base[\s._-]*mean|ave[\s._-]*expr|mean[\s._-]*expr|logcpm|weight|ihw)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)

# Gene-symbol heuristic
_ENSEMBL_RX = re.compile(r"^ENS[A-Z]{0,4}[GPT]\d{9,12}(?:\.\d+)?$", re.IGNORECASE)
_GENE_SYMBOL_RX = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{1,22}$")
_COMMON_GENE_MARKERS = frozenset({
    "ACTB", "GAPDH", "TP53", "MYC", "EGFR", "BRCA1", "BRCA2", "KRAS", "PTEN",
    "VEGFA", "IL6", "TNF", "IFNG", "CD4", "CD8A", "CD3D", "MS4A1", "MALAT1",
    "XIST", "RPS4Y1", "DDX3Y", "B2M", "RPL13A", "TUBA1B", "HSP90AA1", "MKI67",
    "FOXP3", "STAT3", "MAPK1", "AKT1", "MTOR", "ESR1", "ERBB2", "CDK2",
    "APOE", "ALB", "INS", "FN1", "VIM", "CDH1", "SOX2", "NANOG", "POU5F1",
})


def _looks_like_gene_column(values: list[str], header: str) -> bool:
    non_empty = [v for v in values if v]
    if len(non_empty) < 10:
        return False
    # Must not be mostly numbers
    n_num = sum(1 for v in non_empty[:200] if _parse_float_and_ulp(v)[0] is not None)
    if n_num / min(len(non_empty), 200) > 0.35:
        return False
    sample = non_empty[:500]
    # Reject pathway/GO/Reactome/motif/genome-assembly ID columns
    n_path = sum(1 for v in sample if _PATHWAY_OR_MOTIF_ID_RX.match(v) or v.startswith(("GCA_", "GCF_")))
    if n_path / len(sample) >= 0.25:
        return False
    # Reject multi-word English sentences/pathway descriptions
    n_multiword = sum(1 for v in sample if len(v.split()) >= 3)
    if n_multiword / len(sample) >= 0.35:
        return False
    n_ens = sum(1 for v in sample if _ENSEMBL_RX.match(v))
    if n_ens >= max(5, int(0.2 * len(sample))):
        return True
    upper_set = {v.upper() for v in non_empty[:5000]}
    if len(upper_set & _COMMON_GENE_MARKERS) >= 3:
        return True
    if _GENE_HEADER_RX.search(header):
        n_sym = sum(1 for v in sample if _GENE_SYMBOL_RX.match(v) or _ENSEMBL_RX.match(v))
        if n_sym / len(sample) >= 0.50:
            return True
    return False


# ---------------------------------------------------------------------------
# Table loading: xlsx / csv / tsv / JATS XML
# ---------------------------------------------------------------------------

def _sniff_delimiter(sample_text: str, ext: str) -> str:
    if ext == ".tsv":
        return "\t"
    lines = [ln for ln in sample_text.splitlines() if ln.strip()][:15]
    if not lines:
        return ","
    tabs = sum(ln.count("\t") for ln in lines)
    commas = sum(ln.count(",") for ln in lines)
    semis = sum(ln.count(";") for ln in lines)
    if tabs > commas and tabs >= len(lines):
        return "\t"
    if semis > commas and commas == 0 and semis >= len(lines):
        return ";"
    return ","


def _stream_delimited_rows(path: Path) -> tuple[list[list[Any]], dict[str, bool]]:
    """Stream top rows first, pre-screen, then stream remaining rows up to MAX_SHEET_ROWS."""
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        return [], {}
    with path.open("rb") as raw_fh:
        sample = raw_fh.read(16384)
    enc = "utf-8-sig"
    for cand in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            sample_text = sample.decode(cand)
            enc = cand
            break
        except UnicodeDecodeError:
            continue
    else:
        return [], {}
    delim = _sniff_delimiter(sample_text, path.suffix.lower())

    top_rows: list[list[Any]] = []
    rows: list[list[Any]] = []
    with path.open("r", encoding=enc, errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=delim)
        for _ in range(HEADER_SCAN_ROWS + 5):
            try:
                row = next(reader)
            except StopIteration:
                break
            if len(row) > MAX_SHEET_COLS:
                row = row[:MAX_SHEET_COLS]
            top_rows.append(row)

        flags = _sheet_has_potential_signal(top_rows)
        if not any(flags.values()):
            return [], flags

        rows = top_rows
        for _ in range(MAX_SHEET_ROWS - len(top_rows)):
            try:
                row = next(reader)
            except StopIteration:
                break
            if len(row) > MAX_SHEET_COLS:
                row = row[:MAX_SHEET_COLS]
            rows.append(row)
    return rows, flags


def _extract_jats_tables(xml_path: Path | None = None, xml_bytes: bytes | None = None) -> list[dict[str, Any]]:
    """Extract JATS XML <table-wrap> tables as 2D string grids (handling colspan/rowspan)."""
    try:
        if xml_bytes is None and xml_path is not None:
            if not xml_path.is_file() or xml_path.stat().st_size > MAX_FILE_BYTES:
                return []
            xml_bytes = xml_path.read_bytes()
        if not xml_bytes:
            return []
        parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=False)
        root = etree.fromstring(xml_bytes, parser=parser)
        if root is None:
            return []
    except Exception:
        return []

    tables: list[dict[str, Any]] = []
    # Also grab article title/abstract context for xenograft context detection
    doc_context_parts: list[str] = []
    for tag in ("article-title", "abstract"):
        for el in root.iter():
            local = etree.QName(el).localname if isinstance(el.tag, str) else ""
            if local == tag:
                txt = _clean_str("".join(el.itertext()))
                if txt:
                    doc_context_parts.append(txt[:1500])
                if len(doc_context_parts) >= 3:
                    break
    doc_context = " ".join(doc_context_parts)

    for idx, tw in enumerate(root.iter()):
        local = etree.QName(tw).localname if isinstance(tw.tag, str) else ""
        if local != "table-wrap":
            continue
        label = ""
        caption = ""
        for ch in tw:
            clocal = etree.QName(ch).localname if isinstance(ch.tag, str) else ""
            if clocal == "label":
                label = _clean_str("".join(ch.itertext()))
            elif clocal == "caption":
                caption = _clean_str("".join(ch.itertext()))[:400]
        for tbl in tw.iter():
            tlocal = etree.QName(tbl).localname if isinstance(tbl.tag, str) else ""
            if tlocal != "table":
                continue
            grid: list[list[str]] = []
            spans: dict[tuple[int, int], str] = {}
            r_idx = 0
            for tr in tbl.iter():
                if not isinstance(tr.tag, str) or etree.QName(tr).localname != "tr":
                    continue
                row_cells: list[str] = []
                c_idx = 0
                for cell in tr:
                    if not isinstance(cell.tag, str):
                        continue
                    cl = etree.QName(cell).localname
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
            if len(grid) >= 4:
                max_c = max(len(r) for r in grid)
                for r in grid:
                    if len(r) < max_c:
                        r.extend([""] * (max_c - len(r)))
                tables.append({
                    "name": label or f"Table_{idx + 1}",
                    "caption": caption,
                    "doc_context": doc_context,
                    "rows": grid,
                })
    return tables


def _extract_xml_context(xml_path: Path | None) -> str:
    if xml_path is None or not xml_path.is_file():
        return ""
    try:
        raw = xml_path.read_bytes()[:200_000]
        parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)
        root = etree.fromstring(raw, parser=parser)
        if root is None:
            return ""
        parts = []
        for el in root.iter():
            if not isinstance(el.tag, str):
                continue
            local = etree.QName(el).localname
            if local in ("article-title", "abstract"):
                parts.append(_clean_str("".join(el.itertext()))[:1500])
                if len(parts) >= 3:
                    break
        return " ".join(parts)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Header row detection
# ---------------------------------------------------------------------------

def _is_header_candidate_row(row: list[Any]) -> tuple[int, int]:
    """Return (non_empty_string_count, numeric_count) for header scoring."""
    n_str = 0
    n_num = 0
    for cell in row:
        if cell is None:
            continue
        f, _ = _parse_float_and_ulp(cell)
        if f is not None:
            n_num += 1
        else:
            s = _clean_str(cell)
            if s:
                n_str += 1
    return n_str, n_num


def _find_header_row(rows: list[list[Any]], scan_limit: int = HEADER_SCAN_ROWS) -> int | None:
    """Locate the primary column header row in the top `scan_limit` rows."""
    best_idx: int | None = None
    best_score = -1.0
    limit = min(len(rows), scan_limit)
    for i in range(limit):
        row = rows[i]
        n_str, n_num = _is_header_candidate_row(row)
        if n_str < 2:
            continue
        # Header rows are predominantly text (not data rows)
        if n_num > n_str:
            continue
        # Check that at least one subsequent row has data
        if i + 1 >= len(rows):
            continue
        # Bonus for recognizing known omics/enrichment/xenograft column tokens
        kw_bonus = 0.0
        for cell in row:
            h = _norm_header(cell)
            if not h or len(h) > 80:
                continue
            if (
                _PVAL_EXACT_RX.search(h)
                or _PADJ_EXACT_RX.search(h)
                or _LOGFC_RX.search(h)
                or _GENE_HEADER_RX.search(h)
                or "generatio" in h.replace(" ", "")
                or "bgratio" in h.replace(" ", "")
                or "volume" in h
                or "length" in h
                or "width" in h
            ):
                kw_bonus += 3.0
        # Penalize single long title banner rows
        non_empty = [_clean_str(c) for c in row if _clean_str(c)]
        if len(non_empty) <= 2 and any(len(s) > 60 for s in non_empty):
            continue
        # Check next row has numeric values (headers sit immediately above data)
        next_str, next_num = _is_header_candidate_row(rows[i + 1])
        next_data_bonus = 4.0 if next_num >= 1 else 0.0
        score = n_str + kw_bonus + next_data_bonus - 0.1 * i
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def _sheet_has_potential_signal(top_rows: list[list[Any]]) -> dict[str, bool]:
    """Quick pre-screen on the first ~30 rows to skip irrelevant sheets fast."""
    flags = {
        "deg": False,
        "gsea": False,
        "sex": False,
        "clone": False,
        "xenograft": False,
    }
    if len(top_rows) < 4:
        return flags

    all_headers: list[str] = []
    max_num_cols = 0
    for row in top_rows[:HEADER_SCAN_ROWS]:
        n_num = 0
        for c in row:
            if c is None:
                continue
            f, _ = _parse_float_and_ulp(c)
            if f is not None:
                n_num += 1
            else:
                s = _norm_header(c)
                if s and len(s) <= 100:
                    all_headers.append(s)
        if n_num > max_num_cols:
            max_num_cols = n_num

    joined = " | ".join(all_headers)

    # DEG candidate
    has_p = any((_PVAL_EXACT_RX.search(h) or _PVAL_BARE_RX.fullmatch(h)) and not _NEG_PVAL_RX.search(h) for h in all_headers)
    has_padj = any(_PADJ_EXACT_RX.search(h) and not _NEG_PVAL_RX.search(h) for h in all_headers)
    if has_p and (has_padj or any(_STAT_RX.search(h) or _LFCSE_RX.search(h) for h in all_headers)):
        flags["deg"] = True

    # GSEA candidate
    if (
        "generatio" in joined.replace(" ", "")
        or "bgratio" in joined.replace(" ", "")
        or "pop hits" in joined
        or "list total" in joined
        or (
            has_p
            and has_padj
            and re.search(r"\b(?:pathway|term|description|go[\s_-]*id|kegg|reactome|ontology|gene[\s_-]*set|enrichment)\b", joined)
        )
    ):
        flags["gsea"] = True

    # Expression matrix candidates (Rule 3 & Rule 4)
    if max_num_cols >= 4:
        flags["sex"] = True
        flags["clone"] = True

    # Xenograft candidate
    if (
        re.search(r"\b(?:volume|vol|tv)\b", joined)
        and re.search(r"\b(?:length|len|long|major|l\s*\(|d1|diam)", joined)
        and re.search(r"\b(?:width|wid|short|minor|w\s*\(|d2|diam)", joined)
    ):
        flags["xenograft"] = True

    return flags


# ---------------------------------------------------------------------------
# Shared BH / Storey q-value guard
# ---------------------------------------------------------------------------

def _is_consistent_with_storey_qvalue(
    p_vals: np.ndarray,
    q_vals: np.ndarray,
    is_explicit_bh_or_bonf: bool,
) -> bool:
    """Return True if `q < p` cases are plausibly legitimate Storey q-values (pi0 < 1).

    Under Storey's q-value:
      q_(i) = pi0 * min_{j>=i} (m / j * p_(j))
    - For explicit BH/Bonferroni/Holm (`p.adjust`, `padj`, `Benjamini`, `Bonferroni`, `Holm`),
      Storey `pi0` is NOT used, EXCEPT some proteomics/Perseus pipelines mislabel Storey q-values
      as `p.adj` (producing `q ~ pi0 * p` ONLY at large p > 0.5 with `q/p >= 0.8` and monotonic).
      If ANY low-p genes (`p <= 0.05`) violate `padj < p`, explicit BH/padj ALWAYS flags!
    - For `qvalue` / `q_val` / `FDR` columns where Storey's `qvalue` (with `pi0` as low as 0.15)
      is standard, `q < p` can legitimately occur down to moderate p-values (`p ~ 0.005..0.05`)
      whenever `q / p >= 0.10` and `q` is monotonic with `p`. Only flag `qvalue` columns if
      violations are extreme (`q < p * 0.10` on >= 3 rows, OR `q < p * 0.50` at `p <= 1e-4` on
      >= 3 rows, OR `p` and `q` fail monotonicity).
    """
    viol_mask = q_vals < p_vals * 0.98
    if not np.any(viol_mask):
        return True
    viol_p = p_vals[viol_mask]
    viol_q = q_vals[viol_mask]

    if is_explicit_bh_or_bonf:
        # Check for Bioconductor DEP / fdrtool proteomics quirk (limma moderated-t pvalue +
        # fdrtool Gaussian-null qval labeled 'p.adj'): produces an eta0 plateau at p > 0.5
        # (q/p >= 0.75) and at most 1-4 extreme top-tail crossing rows where Gaussian sf < t sf,
        # while remaining near-perfectly monotonic (Spearman rho >= 0.99).
        n_low_p = int(np.sum(viol_p <= 0.05))
        upper_tail_only = (viol_p > 0.50) & ((viol_q / np.maximum(viol_p, 1e-300)) >= 0.75)
        n_non_tail = int(np.sum(~upper_tail_only))
        if n_non_tail < 5 and len(p_vals) >= 20:
            rho, _ = stats.spearmanr(p_vals, q_vals)
            if math.isfinite(rho) and rho >= 0.95:
                return True
        if n_low_p >= 5:
            return False
        if float(np.min(viol_p)) > 0.50 and float(np.min(viol_q / np.maximum(viol_p, 1e-300))) >= 0.75:
            if len(p_vals) >= 10:
                rho, _ = stats.spearmanr(p_vals, q_vals)
                if math.isfinite(rho) and rho >= 0.90:
                    return True
        return False

    # Non-explicit BH (qvalue / FDR): check whether violations can be explained by Storey pi0 in [0.1, 1)
    n_extreme_ratio = int(np.sum(viol_q < viol_p * 0.10))
    n_tiny_p_viol = int(np.sum((viol_p <= 1e-4) & (viol_q < viol_p * 0.50)))
    if n_extreme_ratio >= 3 or n_tiny_p_viol >= 3:
        return False
    if len(p_vals) >= 10:
        rho, _ = stats.spearmanr(p_vals, q_vals)
        if math.isfinite(rho) and rho >= 0.85:
            return True
    return False


# ---------------------------------------------------------------------------
# Rule 1: deg_bh_padj_inconsistency
# ---------------------------------------------------------------------------

def _strip_metric_stem(header: str) -> str:
    """Strip standard DEG metric keywords to extract the contrast stem (e.g., 'KO_vs_WT')."""
    s = _norm_header(header)
    patterns = [
        r"(?:avg[\s._-]*)?log2?[\s._-]*(?:fc|fold[\s._-]*change)",
        r"\blog2fc\b|\blogfc\b|\blfc\b|\bfold[\s._-]*change\b",
        r"lfc[\s._-]*se|log2?fc[\s._-]*se|std[\s._-]*err(?:or)?",
        r"p[\s._-]*val(?:ue)?[\s._-]*adj(?:ust(?:ed)?)?",
        r"adj(?:ust(?:ed)?)?[\s._-]*p(?:[\s._-]*val(?:ue)?)?",
        r"p[\s._-]*adj(?:ust(?:ed)?)?",
        r"fdr(?:[\s._-]*(?:bh|adj|q|val(?:ue)?|p(?:val(?:ue)?)?))?",
        r"q[\s._-]*val(?:ue)?s?",
        r"benjamini(?:[\s._-]*hochberg)?|bonferroni|holm|\bbh\b",
        r"(?:raw|nom(?:inal)?|unadj(?:usted)?)[\s._-]*p(?:[\s._-]*val(?:ue)?)?",
        r"p[\s._-]*val(?:ue)?s?",
        r"wald(?:[\s._-]*stat(?:istic)?)?|z[\s._-]*stat|t[\s._-]*stat|\bstat\b",
        r"base[\s._-]*mean|ave[\s._-]*expr",
    ]
    for pat in patterns:
        s = re.sub(pat, " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    # Remove trailing bare 'p' or 'q'
    s = re.sub(r"(?:^|_)[pq]$", "", s).strip("_")
    return s


def _classify_deg_columns(
    headers: list[str],
    super_headers: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Group DEG columns into per-contrast bundles with strict stem, adjacency & super-header guards."""
    pvals: list[tuple[int, str, str]] = []
    padjs: list[tuple[int, str, str]] = []
    logfcs: list[tuple[int, str, str]] = []
    lfcses: list[tuple[int, str, str]] = []
    stats_cols: list[tuple[int, str, str]] = []
    basemeans: list[tuple[int, str, str]] = []

    # Forward-fill super-header block labels (e.g., 'Gene expression' across cols 9..13)
    super_block: list[str] = [""] * len(headers)
    if super_headers:
        cur = ""
        for ci in range(len(headers)):
            sv = _norm_header(super_headers[ci]) if ci < len(super_headers) else ""
            if sv:
                cur = sv
            super_block[ci] = cur

    for idx, raw_h in enumerate(headers):
        h = _norm_header(raw_h)
        if not h:
            continue
        stem = _strip_metric_stem(h)
        if _BASEMEAN_RX.search(h):
            basemeans.append((idx, h, stem))
            continue
        if _LFCSE_RX.search(h):
            lfcses.append((idx, h, stem))
            continue
        if not _NEG_PVAL_RX.search(h):
            if _PADJ_EXACT_RX.search(h):
                padjs.append((idx, h, stem))
                continue
            if _PVAL_EXACT_RX.search(h) or _PVAL_BARE_RX.fullmatch(h):
                pvals.append((idx, h, stem))
                continue
        if _LOGFC_RX.search(h):
            logfcs.append((idx, h, stem))
            continue
        if _STAT_RX.search(h) and not _NON_SIGNED_STAT_RX.search(h):
            stats_cols.append((idx, h, stem))
            continue

    if not pvals:
        return []

    pval_idx_set = {x[0] for x in pvals}
    padj_idx_set = {x[0] for x in padjs}
    lfc_idx_set = {x[0] for x in logfcs}

    def _same_super_block(a: int, b: int) -> bool:
        sa, sb = super_block[a], super_block[b]
        if sa and sb and sa != sb:
            return False
        return True

    def _has_intervening_boundary(a: int, b: int, forbidden: set[int]) -> bool:
        lo, hi = (a, b) if a < b else (b, a)
        for k in range(lo + 1, hi):
            if k in forbidden:
                return True
        return False

    # Pair (pval, padj) globally by shortest valid distance first so adjacent pairs win
    # (prevents an unmatched earlier 'P value' from stealing a later contrast's 'adjusted P value'!)
    pair_candidates: list[tuple[int, int, int, str]] = []
    for p_idx, p_h, p_stem in pvals:
        for q_idx, q_h, q_stem in padjs:
            # Strict stem equality: never pair 'p-value' (stem='') with 'rna-seq padj' (stem='rna_seq')!
            if p_stem != q_stem:
                continue
            if not _same_super_block(p_idx, q_idx):
                continue
            dist = abs(q_idx - p_idx)
            # When stems are empty, require tight adjacency (<= 2 cols) with no intervening pval/logFC
            if not p_stem:
                if dist > 2:
                    continue
                if _has_intervening_boundary(p_idx, q_idx, pval_idx_set | lfc_idx_set):
                    continue
            else:
                if len(pvals) > 1 and dist > 6:
                    continue
            is_q = bool(_QVAL_ONLY_RX.search(q_h)) and not bool(_EXPLICIT_BH_BONF_RX.search(q_h))
            rank_dist = dist + (10 if is_q else 0)
            pair_candidates.append((rank_dist, p_idx, q_idx, q_h))

    pair_candidates.sort(key=lambda x: x[0])
    p_to_padj: dict[int, tuple[int, str]] = {}
    used_padjs: set[int] = set()
    for _, p_idx, q_idx, q_h in pair_candidates:
        if p_idx in p_to_padj or q_idx in used_padjs:
            continue
        p_to_padj[p_idx] = (q_idx, q_h)
        used_padjs.add(q_idx)

    bundles: list[dict[str, Any]] = []
    for p_idx, p_h, p_stem in pvals:
        bundle: dict[str, Any] = {
            "stem": p_stem,
            "pval": (p_idx, p_h),
            "padj": None,
            "padj_is_qval": False,
            "padj_is_explicit_bh": False,
            "log2fc": None,
            "lfcse": None,
            "stat": None,
            "basemean": None,
        }
        best_padj = p_to_padj.get(p_idx)
        if best_padj is not None:
            bundle["padj"] = best_padj
            bundle["padj_is_qval"] = bool(_QVAL_ONLY_RX.search(best_padj[1])) and not bool(
                _EXPLICIT_BH_BONF_RX.search(best_padj[1])
            )
            bundle["padj_is_explicit_bh"] = bool(_EXPLICIT_BH_BONF_RX.search(best_padj[1]))

        def _pick_nearest(cands: list[tuple[int, str, str]], max_d: int = 6, check_intervening: bool = True):
            best = None
            bd = 999
            for ci, ch, cs in cands:
                if p_stem != cs and (p_stem or cs):
                    continue
                if not _same_super_block(p_idx, ci):
                    continue
                if check_intervening and _has_intervening_boundary(p_idx, ci, pval_idx_set - {p_idx}):
                    continue
                if len(pvals) > 1 and abs(ci - p_idx) > max_d:
                    continue
                if abs(ci - p_idx) < bd:
                    bd = abs(ci - p_idx)
                    best = (ci, ch)
            return best

        bundle["log2fc"] = _pick_nearest([x for x in logfcs if _LOG2FC_STRICT_RX.search(x[1])] or logfcs)
        bundle["lfcse"] = _pick_nearest(lfcses)
        bundle["stat"] = _pick_nearest(stats_cols, max_d=4)
        bundle["basemean"] = _pick_nearest(basemeans, max_d=8)
        bundles.append(bundle)

    return bundles


def _count_monotonicity_inversions(
    p_vals: np.ndarray,
    p_ulps: np.ndarray,
    q_vals: np.ndarray,
    q_ulps: np.ndarray,
    row_indices: np.ndarray,
    gene_names: list[str],
    basemeans: np.ndarray | None = None,
) -> dict[str, Any]:
    """Count pairs (i, j) with p_i * 2 <= p_j AND q_i >= 2 * q_j (accounting for ULP).

    Also estimates the minimum number of discordant rows (vertex cover lower bound via
    greedy maximum matching of inverted pairs) so a single clerical typo row cannot trigger.
    """
    n = len(p_vals)
    if n < 20:
        return {"n_pairs": 0, "n_disjoint_pairs": 0}

    # Sort by p_vals ascending
    order = np.argsort(p_vals, kind="mergesort")
    p_s = p_vals[order]
    pu_s = p_ulps[order]
    q_s = q_vals[order]
    qu_s = q_ulps[order]
    r_s = row_indices[order]
    bm_s = basemeans[order] if basemeans is not None else None

    # Use effective worst-case rounded bounds:
    # We need (p_i + pu_i) * 2.0 <= (p_j - pu_j) AND (q_i - qu_i) >= (q_j + qu_j) * 2.0
    p_hi = p_s + pu_s
    p_lo = np.maximum(0.0, p_s - pu_s)
    q_lo = np.maximum(0.0, q_s - qu_s)
    q_hi = q_s + qu_s

    # Fast O(n log n) Fenwick/coordinate-compressed inversion count?
    # Even simpler and exact: since we need 2x separation in BOTH p and q,
    # for large n (> 4000) we can use a Fenwick tree on compressed q_hi values,
    # advancing left pointer `left` while p_hi[left] * 2.0 <= p_lo[j]!
    # And collect up to 50 sample pairs + greedy disjoint matching!
    all_q = np.concatenate([q_lo, q_hi * 2.0])
    uniq_q = np.unique(all_q)
    m = len(uniq_q)

    # Fenwick tree storing counts of inserted left elements by compressed q_lo rank
    bit = np.zeros(m + 2, dtype=np.int64)

    def _bit_add(idx: int) -> None:
        idx += 1
        while idx <= m:
            bit[idx] += 1
            idx += idx & -idx

    def _bit_sum(idx: int) -> int:
        idx += 1
        s = 0
        while idx > 0:
            s += int(bit[idx])
            idx -= idx & -idx
        return s

    q_lo_rank = np.searchsorted(uniq_q, q_lo)
    # We want count of inserted i where q_lo[i] >= 2.0 * q_hi[j]
    q_thresh_rank = np.searchsorted(uniq_q, q_hi * 2.0, side="left")

    total_pairs = 0
    inserted = 0
    left = 0
    # Track a pool of high-q_lo inserted elements to extract concrete examples & disjoint pairs
    # Keep top-K highest q_lo elements inserted so far
    top_left: list[tuple[float, int]] = []  # (q_lo, sorted_pos)
    sample_pairs: list[tuple[int, int]] = []
    used_in_matching: set[int] = set()
    disjoint_pairs = 0
    ihw_consistent = 0
    ihw_total = 0

    for j in range(n):
        pj_lo = p_lo[j]
        while left < j and p_hi[left] * 2.0 <= pj_lo and p_hi[left] > 0.0:
            # Guard: exclude DESeq2 NA->1.0 independent-filtering fill values (actual q >= 0.9999)
            if 0.0 < q_lo[left] and q_s[left] < 0.9999:
                _bit_add(int(q_lo_rank[left]))
                inserted += 1
                # Maintain top 64 highest q_lo items for example/matching extraction
                ql = float(q_lo[left])
                if len(top_left) < 64:
                    top_left.append((ql, left))
                    if len(top_left) == 64:
                        top_left.sort()
                elif ql > top_left[0][0]:
                    top_left[0] = (ql, left)
                    top_left.sort()
            left += 1

        if inserted == 0 or q_hi[j] <= 0.0:
            continue
        thr = int(q_thresh_rank[j])
        less_cnt = _bit_sum(thr - 1) if thr > 0 else 0
        inv_j = inserted - less_cnt
        if inv_j > 0:
            total_pairs += inv_j
            # Check top_left from largest q_lo downwards
            for ql, i_pos in reversed(top_left):
                if ql < 2.0 * q_hi[j]:
                    break
                if len(sample_pairs) < 10:
                    sample_pairs.append((i_pos, j))
                if bm_s is not None and math.isfinite(bm_s[i_pos]) and math.isfinite(bm_s[j]):
                    ihw_total += 1
                    # Under IHW, higher baseMean receives higher weight -> lower padj
                    if bm_s[j] > bm_s[i_pos] * 1.25:
                        ihw_consistent += 1
                if i_pos not in used_in_matching and j not in used_in_matching:
                    used_in_matching.add(i_pos)
                    used_in_matching.add(j)
                    disjoint_pairs += 1
                    break

    examples = []
    for i_pos, j_pos in sample_pairs[:5]:
        ri = int(r_s[i_pos])
        rj = int(r_s[j_pos])
        examples.append({
            "gene_i": gene_names[ri] if ri < len(gene_names) else f"row_{ri}",
            "p_i": float(p_s[i_pos]),
            "padj_i": float(q_s[i_pos]),
            "gene_j": gene_names[rj] if rj < len(gene_names) else f"row_{rj}",
            "p_j": float(p_s[j_pos]),
            "padj_j": float(q_s[j_pos]),
        })

    return {
        "n_pairs": int(total_pairs),
        "n_disjoint_pairs": int(disjoint_pairs),
        "ihw_consistent_frac": (ihw_consistent / ihw_total) if ihw_total >= 5 else 0.0,
        "examples": examples,
    }


def _check_deg_table(
    rows: list[list[Any]],
    header_idx: int,
    file_name: str,
    sheet_name: str,
) -> list[dict[str, Any]]:
    headers = [_clean_str(c) for c in rows[header_idx]]
    super_headers = [_clean_str(c) for c in rows[header_idx - 1]] if header_idx > 0 else None
    data_rows = rows[header_idx + 1 :]
    if len(data_rows) < 20:
        return []

    bundles = _classify_deg_columns(headers, super_headers=super_headers)
    if not bundles:
        return []

    # Identify gene column (prefer col 0 or explicit gene header)
    gene_col = 0
    for idx, h in enumerate(headers):
        if _GENE_HEADER_RX.search(_norm_header(h)):
            gene_col = idx
            break
    gene_vals = [
        _clean_str(r[gene_col]) if gene_col < len(r) else ""
        for r in data_rows
    ]
    has_gene_col = _looks_like_gene_column(gene_vals, _norm_header(headers[gene_col]) if gene_col < len(headers) else "")
    has_logfc = any(b["log2fc"] is not None for b in bundles)
    # Require genuine DEG table signature: logFC column AND gene-like identifiers (rejects GWAS/TPP/motif/pathway tables)
    if not (has_gene_col and has_logfc):
        return []

    # Assign vertical section IDs whenever a section-banner or repeated-header row splits stacked contrasts
    section_ids: list[int] = []
    cur_sec = 0
    for ri, r in enumerate(data_rows):
        non_empty_cells = [_clean_str(c) for c in r if _clean_str(c)]
        if len(non_empty_cells) == 1 and _parse_float_and_ulp(non_empty_cells[0])[0] is None:
            cur_sec += 1
        elif len(non_empty_cells) >= 2 and all(_parse_float_and_ulp(c)[0] is None for c in non_empty_cells):
            # Repeated column header row inside stacked table
            if any(_PVAL_EXACT_RX.search(_norm_header(c)) or _PADJ_EXACT_RX.search(_norm_header(c)) for c in non_empty_cells):
                cur_sec += 1
        section_ids.append(cur_sec)

    # Detect grouping / stratification columns (cluster, contrast, tissue, condition, etc.)
    group_cols: list[int] = []
    for idx, h in enumerate(headers):
        if idx == gene_col:
            continue
        nh = _norm_header(h)
        if _GROUP_COL_RX.search(nh):
            # Verify column is categorical with 2..200 distinct values
            sample_vals = [
                _clean_str(r[idx]) if idx < len(r) else ""
                for r in data_rows[:5000]
            ]
            non_empty = [v for v in sample_vals if v]
            if len(non_empty) >= 0.7 * min(len(data_rows), 5000):
                uniq = set(non_empty)
                if 2 <= len(uniq) <= 200:
                    group_cols.append(idx)

    # Also detect unlabeled multi-contrast concatenation via duplicate gene IDs
    non_empty_genes = [g for g in gene_vals if g]
    dup_gene_frac = 0.0
    if len(non_empty_genes) >= 20:
        dup_gene_frac = 1.0 - (len(set(non_empty_genes)) / len(non_empty_genes))

    # If duplicate genes > 5% and no explicit group column, look for any low-cardinality string column
    if dup_gene_frac > 0.05 and not group_cols:
        for idx, h in enumerate(headers):
            if idx == gene_col:
                continue
            sample_vals = [_clean_str(r[idx]) if idx < len(r) else "" for r in data_rows[:3000]]
            non_empty = [v for v in sample_vals if v and _parse_float_and_ulp(v)[0] is None]
            if len(non_empty) >= 0.8 * min(len(data_rows), 3000):
                uniq = set(non_empty)
                if 2 <= len(uniq) <= 100:
                    group_cols.append(idx)
                    break

    hits: list[dict[str, Any]] = []
    n_rows = len(data_rows)

    for bundle in bundles:
        p_col, p_hdr = bundle["pval"]
        padj_info = bundle["padj"]
        stat_info = bundle["stat"]
        lfc_info = bundle["log2fc"]
        lfcse_info = bundle["lfcse"]
        bm_info = bundle["basemean"]

        # Extract numeric arrays once per bundle
        p_list: list[float] = []
        pu_list: list[float] = []
        q_list: list[float] = []
        qu_list: list[float] = []
        ridx_list: list[int] = []
        bm_list: list[float] = []

        # Track whether p or padj columns contain values outside [0, 1] (e.g., -log10(p) or %)
        p_out_of_range = 0
        q_out_of_range = 0
        p_valid_total = 0
        q_valid_total = 0

        if padj_info is not None:
            q_col, q_hdr = padj_info
            bm_col = bm_info[0] if bm_info is not None else None
            for ri, row in enumerate(data_rows):
                if p_col >= len(row) or q_col >= len(row):
                    continue
                pv, pu = _parse_float_and_ulp(row[p_col])
                qv, qu = _parse_float_and_ulp(row[q_col])
                if pv is not None:
                    p_valid_total += 1
                    if pv < 0.0 or pv > 1.0001:
                        p_out_of_range += 1
                if qv is not None:
                    q_valid_total += 1
                    if qv < 0.0 or qv > 1.0001:
                        q_out_of_range += 1
                if pv is None or qv is None:
                    continue
                if 0.0 <= pv <= 1.0 and 0.0 <= qv <= 1.0:
                    p_list.append(pv)
                    pu_list.append(pu)
                    q_list.append(qv)
                    qu_list.append(qu)
                    ridx_list.append(ri)
                    if bm_col is not None and bm_col < len(row):
                        bmv, _ = _parse_float_and_ulp(row[bm_col])
                        bm_list.append(bmv if bmv is not None else float("nan"))

            # Skip if column is actually -log10(p) or percentages
            if p_valid_total >= 10 and p_out_of_range / p_valid_total > 0.02:
                continue
            if q_valid_total >= 10 and q_out_of_range / q_valid_total > 0.02:
                continue

            if len(p_list) >= 20:
                p_arr = np.asarray(p_list, dtype=np.float64)
                pu_arr = np.asarray(pu_list, dtype=np.float64)
                q_arr = np.asarray(q_list, dtype=np.float64)
                qu_arr = np.asarray(qu_list, dtype=np.float64)
                ridx_arr = np.asarray(ridx_list, dtype=np.int64)
                bm_arr = np.asarray(bm_list, dtype=np.float64) if bm_list else None

                # ---- Rule 1a: Impossible padj < pvalue * 0.98 ----
                # Respect decimal rounding intervals
                p_eff = np.maximum(0.0, p_arr - pu_arr)
                q_eff = q_arr + qu_arr
                viol_mask = (p_eff > 1e-15) & (q_eff < p_eff * 0.98) & ((p_eff - q_eff) > 1e-12)
                n_viol = int(np.sum(viol_mask))
                if n_viol >= 5:
                    if not _is_consistent_with_storey_qvalue(
                        p_arr, q_arr, is_explicit_bh_or_bonf=bundle["padj_is_explicit_bh"]
                    ):
                        v_idx = np.flatnonzero(viol_mask)
                        # Sort examples by largest relative discrepancy p/max(q,1e-300)
                        ratios = p_arr[v_idx] / np.maximum(q_arr[v_idx], 1e-300)
                        top_order = v_idx[np.argsort(-ratios)[:5]]
                        examples = [
                            {
                                "gene": gene_vals[int(ridx_arr[k])] if int(ridx_arr[k]) < len(gene_vals) else f"row_{int(ridx_arr[k])}",
                                "pvalue": float(p_arr[k]),
                                "padj": float(q_arr[k]),
                            }
                            for k in top_order
                        ]
                        hits.append(
                            _make_hit(
                                rule="deg_bh_padj_inconsistency",
                                file_name=file_name,
                                score=0.96,
                                tier="high",
                                evidence={
                                    "subrule": "padj_less_than_pvalue",
                                    "sheet": sheet_name,
                                    "pval_col": p_hdr,
                                    "padj_col": q_hdr,
                                    "n_valid_genes": len(p_arr),
                                    "n_violations": n_viol,
                                    "violation_frac": round(n_viol / len(p_arr), 4),
                                    "n_sig_p_violations": int(np.sum(p_arr[viol_mask] <= 0.05)),
                                    "examples": examples,
                                },
                            )
                        )
                        continue  # Avoid duplicate subrule hits on same contrast bundle

                # ---- Rule 1b: Monotonicity / BH rank-order inversion ----
                # Guard against unlabeled concatenated multi-contrast tables
                if dup_gene_frac <= 0.15 or group_cols or cur_sec > 0:
                    groups: dict[str, list[int]] = defaultdict(list)
                    for local_k, ri in enumerate(ridx_list):
                        sec_tag = f"sec{section_ids[ri]}" if cur_sec > 0 else ""
                        if group_cols:
                            g_tag = "|".join(
                                _clean_str(data_rows[ri][gc]) if gc < len(data_rows[ri]) else ""
                                for gc in group_cols[:4]
                            )
                            key = f"{sec_tag}:{g_tag}" if sec_tag else g_tag
                        else:
                            key = sec_tag or "all"
                        groups[key].append(local_k)

                    best_inv: dict[str, Any] | None = None
                    best_grp = ""
                    for grp_key, idxs in groups.items():
                        if len(idxs) < 20:
                            continue
                        ia = np.asarray(idxs, dtype=np.int64)
                        # Within this group, also guard against high duplicate gene fraction
                        if has_gene_col:
                            grp_genes = [gene_vals[int(ridx_arr[k])] for k in ia if gene_vals[int(ridx_arr[k])]]
                            if len(grp_genes) >= 20:
                                g_dup = 1.0 - (len(set(grp_genes)) / len(grp_genes))
                                if g_dup > 0.15:
                                    continue
                        res = _count_monotonicity_inversions(
                            p_arr[ia],
                            pu_arr[ia],
                            q_arr[ia],
                            qu_arr[ia],
                            ridx_arr[ia],
                            gene_vals,
                            bm_arr[ia] if bm_arr is not None else None,
                        )
                        if res["n_pairs"] >= 10 and res["n_disjoint_pairs"] >= 3:
                            # Guard against IHW covariate-weighted BH
                            if bm_arr is not None and res["ihw_consistent_frac"] >= 0.80:
                                continue
                            if best_inv is None or res["n_pairs"] > best_inv["n_pairs"]:
                                best_inv = res
                                best_grp = grp_key

                    if best_inv is not None:
                        hits.append(
                            _make_hit(
                                rule="deg_bh_padj_inconsistency",
                                file_name=file_name,
                                score=0.93,
                                tier="high",
                                evidence={
                                    "subrule": "bh_monotonicity_inversion",
                                    "sheet": sheet_name,
                                    "pval_col": p_hdr,
                                    "padj_col": q_hdr,
                                    "group": best_grp,
                                    "n_valid_genes": len(groups[best_grp]),
                                    "n_inverted_pairs": best_inv["n_pairs"],
                                    "n_disjoint_pairs": best_inv["n_disjoint_pairs"],
                                    "examples": best_inv["examples"],
                                },
                            )
                        )
                        continue

        # ---- Rule 1c: Wald stat vs. pvalue contradiction ----
        if stat_info is not None:
            s_col, s_hdr = stat_info
            # Require at least log2FC or lfcSE present so we know it's a DEG test table
            if lfc_info is None and lfcse_info is None:
                continue
            s_vals_l: list[float] = []
            sp_vals_l: list[float] = []
            spu_vals_l: list[float] = []
            slfc_vals_l: list[float] = []
            sse_vals_l: list[float] = []
            sridx_l: list[int] = []
            sp_oob = 0
            sp_tot = 0

            lfc_col = lfc_info[0] if lfc_info is not None else None
            lfcse_col = lfcse_info[0] if lfcse_info is not None else None

            for ri, row in enumerate(data_rows):
                if p_col >= len(row) or s_col >= len(row):
                    continue
                pv, pu = _parse_float_and_ulp(row[p_col])
                sv, _ = _parse_float_and_ulp(row[s_col])
                if pv is not None:
                    sp_tot += 1
                    if pv < 0.0 or pv > 1.0001:
                        sp_oob += 1
                if pv is None or sv is None or not (0.0 <= pv <= 1.0):
                    continue
                s_vals_l.append(sv)
                sp_vals_l.append(pv)
                spu_vals_l.append(pu)
                sridx_l.append(ri)
                if lfc_col is not None and lfc_col < len(row):
                    lv, _ = _parse_float_and_ulp(row[lfc_col])
                    slfc_vals_l.append(lv if lv is not None else float("nan"))
                if lfcse_col is not None and lfcse_col < len(row):
                    ev, _ = _parse_float_and_ulp(row[lfcse_col])
                    sse_vals_l.append(ev if ev is not None else float("nan"))

            if sp_tot >= 10 and sp_oob / sp_tot > 0.02:
                continue
            if len(s_vals_l) < 20:
                continue

            s_arr = np.asarray(s_vals_l, dtype=np.float64)
            sp_arr = np.asarray(sp_vals_l, dtype=np.float64)
            spu_arr = np.asarray(spu_vals_l, dtype=np.float64)
            sridx_arr = np.asarray(sridx_l, dtype=np.int64)

            # Guard: non-negative stat is likely chi2 LRT or F-stat, NOT signed Wald z / t!
            n_neg = int(np.sum(s_arr < -1e-9))
            n_pos = int(np.sum(s_arr > 1e-9))
            if n_neg < 3 or n_pos < 3:
                continue

            # Guard: verify stat actually aligns in sign with log2FC if log2FC present
            if slfc_vals_l:
                lfc_a = np.asarray(slfc_vals_l, dtype=np.float64)
                both_nz = np.isfinite(lfc_a) & (np.abs(lfc_a) > 1e-6) & (np.abs(s_arr) > 1e-6)
                if int(np.sum(both_nz)) >= 10:
                    same_sign = float(np.mean(np.sign(lfc_a[both_nz]) == np.sign(s_arr[both_nz])))
                    if same_sign < 0.70 and same_sign > 0.30:
                        # stat is not correlated with log2FC direction -> probably not Wald/t
                        continue

            # Check whether stat == log2FC / lfcSE (confirming exact DESeq2 Wald z-score)
            is_exact_wald = False
            if slfc_vals_l and sse_vals_l:
                lfc_a = np.asarray(slfc_vals_l, dtype=np.float64)
                se_a = np.asarray(sse_vals_l, dtype=np.float64)
                valid_w = np.isfinite(lfc_a) & np.isfinite(se_a) & (se_a > 1e-9) & (np.abs(s_arr) > 0.1)
                if int(np.sum(valid_w)) >= 10:
                    ratio_err = np.abs((lfc_a[valid_w] / se_a[valid_w]) - s_arr[valid_w]) / np.maximum(np.abs(s_arr[valid_w]), 1.0)
                    if float(np.median(ratio_err)) < 0.02:
                        is_exact_wald = True

            abs_s = np.abs(s_arr)
            p_norm = 2.0 * stats.norm.sf(abs_s)

            # Skip floored/underflowed extreme p-values (both <= 1e-15 or p_rep == 0 & p_norm < 1e-12)
            # Also handle rounding intervals [p_lo, p_hi]
            p_lo = np.maximum(0.0, sp_arr - spu_arr)
            p_hi = np.minimum(1.0, sp_arr + spu_arr)

            # Check best-fitting t-distribution df across the table (guards against limma moderated t!)
            # For any df >= 1, 2*t.sf(|s|, df) >= 2*norm.sf(|s|).
            df_grid = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 1000)
            best_contradictions: np.ndarray | None = None
            min_n_contra = len(s_arr) + 1
            best_df_label = "normal"

            candidates_to_test: list[tuple[str, np.ndarray]] = [("normal", p_norm)]
            if not is_exact_wald:
                for df_v in df_grid:
                    candidates_to_test.append((f"t(df={df_v})", 2.0 * stats.t.sf(abs_s, df_v)))

            for label, p_exp in candidates_to_test:
                # Ignore rows where both reported and expected are <= 1e-15 (machine-epsilon floor)
                not_floored = ~((sp_arr <= 1e-15) & (p_exp <= 1e-15))
                # Ignore rows where rounding interval contains p_exp
                outside_ulp = (p_exp < p_lo) | (p_exp > p_hi)
                # Compute log10 discrepancy using closest endpoint of rounding interval
                closest_rep = np.where(p_exp < p_lo, p_lo, np.where(p_exp > p_hi, p_hi, p_exp))
                log_diff = np.abs(
                    np.log10(np.maximum(closest_rep, 1e-300))
                    - np.log10(np.maximum(p_exp, 1e-300))
                )
                # Also allow 1-sided p-value (factor of 2 -> log10(2)=0.30, well below 3.0)
                contra = not_floored & outside_ulp & (log_diff > 3.0)
                n_c = int(np.sum(contra))
                if n_c < min_n_contra:
                    min_n_contra = n_c
                    best_contradictions = contra
                    best_df_label = label

            if best_contradictions is not None and min_n_contra >= 10:
                c_idx = np.flatnonzero(best_contradictions)
                # Rank examples by log10 error against normal
                errs = np.abs(
                    np.log10(np.maximum(sp_arr[c_idx], 1e-300))
                    - np.log10(np.maximum(p_norm[c_idx], 1e-300))
                )
                top_order = c_idx[np.argsort(-errs)[:5]]
                examples = [
                    {
                        "gene": gene_vals[int(sridx_arr[k])] if int(sridx_arr[k]) < len(gene_vals) else f"row_{int(sridx_arr[k])}",
                        "stat": float(s_arr[k]),
                        "reported_pvalue": float(sp_arr[k]),
                        "expected_norm_pvalue": float(p_norm[k]),
                    }
                    for k in top_order
                ]
                hits.append(
                    _make_hit(
                        rule="deg_bh_padj_inconsistency",
                        file_name=file_name,
                        score=0.94,
                        tier="high",
                        evidence={
                            "subrule": "wald_stat_pvalue_contradiction",
                            "sheet": sheet_name,
                            "stat_col": s_hdr,
                            "pval_col": p_hdr,
                            "exact_wald_confirmed": is_exact_wald,
                            "best_null_family": best_df_label,
                            "n_valid_genes": len(s_arr),
                            "n_contradictions": min_n_contra,
                            "examples": examples,
                        },
                    )
                )

    return hits


# ---------------------------------------------------------------------------
# Rule 2: gsea_enrichment_impossible
# ---------------------------------------------------------------------------

_ENRICH_CONTEXT_RX = re.compile(
    r"(?:go[\s._-]*id|go[\s._-]*term|pathway|kegg|reactome|wikipathway|hallmark|"
    r"ontology|gene[\s._-]*set|term|description|enrichment|gene[\s._-]*ratio|"
    r"bg[\s._-]*ratio|pop[\s._-]*hits|list[\s._-]*total|david|clusterprofiler|"
    r"biological[\s._-]*process|molecular[\s._-]*function|cellular[\s._-]*component)",
    re.IGNORECASE,
)
_GSEA_PRERANK_RX = re.compile(
    r"(?:^|[\s._:/-])(nes|normalized[\s._-]*enrichment|enrichment[\s._-]*score|leading[\s._-]*edge|core[\s._-]*enrichment)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)


def _parse_int_strict(val: Any) -> int | None:
    if val is None or isinstance(val, (bool, datetime.datetime, datetime.date)):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if math.isfinite(val) and abs(val - round(val)) < 1e-9:
            return int(round(val))
        return None
    s = _clean_str(val).replace(",", "")
    if re.fullmatch(r"\d+", s):
        return int(s)
    return None


def _parse_fraction_strict(val: Any) -> tuple[int, int] | None:
    """Parse 'k/n' string strictly, rejecting Excel dates and floats."""
    if val is None or isinstance(val, (bool, datetime.datetime, datetime.date, int, float)):
        return None
    s = _clean_str(val).replace(",", "")
    m = _FRAC_RX.fullmatch(s)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _min_hypergeom_log10_discrepancy(
    k: int, n: int, M: int, N: int, p_rep: float, p_ulp: float
) -> tuple[float, float]:
    """Return (min_log10_discrepancy, closest_expected_p) across standard enrichment tests.

    Tests:
    1. Standard over-representation: hypergeom.sf(k - 1, N, M, n)
    2. Off-by-one (k): hypergeom.sf(k, N, M, n)
    3. DAVID EASE score (k - 1 hits): hypergeom.sf(k - 2, N, M, n) if k >= 2
    4. Under-representation: hypergeom.cdf(k, N, M, n)
    5. Two-sided Fisher's exact (if fast approximations disagree)
    6. Disjoint background parameterization (N + n, M + k) and its EASE score
    """
    candidates: list[float] = []
    p_over = float(stats.hypergeom.sf(k - 1, N, M, n))
    candidates.append(p_over)
    candidates.append(float(stats.hypergeom.sf(k, N, M, n)))
    if k >= 2:
        candidates.append(float(stats.hypergeom.sf(k - 2, N, M, n)))
    else:
        candidates.append(1.0)
    p_under = float(stats.hypergeom.cdf(k, N, M, n))
    candidates.append(p_under)
    # Two-sided upper bound approximation
    candidates.append(min(1.0, 2.0 * min(p_over, p_under)))
    # Disjoint background (DAVID variant where Pop Hits excludes query hits)
    candidates.append(float(stats.hypergeom.sf(k - 1, N + n, M + k, n)))
    if k >= 2:
        candidates.append(float(stats.hypergeom.sf(k - 2, N + n, M + k, n)))

    p_lo = max(0.0, p_rep - p_ulp)
    p_hi = min(1.0, p_rep + p_ulp)

    def _disc(p_exp: float) -> float:
        if p_rep <= 1e-15 and p_exp <= 1e-15:
            return 0.0
        if p_lo <= p_exp <= p_hi:
            return 0.0
        closest_rep = p_lo if p_exp < p_lo else p_hi
        return abs(
            math.log10(max(closest_rep, 1e-300))
            - math.log10(max(p_exp, 1e-300))
        )

    best_d = 999.0
    best_p = p_over
    for c in candidates:
        d = _disc(c)
        if d < best_d:
            best_d = d
            best_p = c

    # If still > 2.5 orders off, check exact two-sided Fisher's exact test
    if best_d > 2.5 and N >= M and N >= n and M >= k and n >= k and (N - M - n + k) >= 0:
        try:
            _, p_f2 = stats.fisher_exact([[k, n - k], [M - k, N - M - n + k]], alternative="two-sided")
            d2 = _disc(float(p_f2))
            if d2 < best_d:
                best_d = d2
                best_p = float(p_f2)
        except Exception:
            pass

    return best_d, best_p


def _check_gsea_table(
    rows: list[list[Any]],
    header_idx: int,
    file_name: str,
    sheet_name: str,
) -> list[dict[str, Any]]:
    headers = [_clean_str(c) for c in rows[header_idx]]
    norm_headers = [_norm_header(h) for h in headers]
    data_rows = rows[header_idx + 1 :]
    if len(data_rows) < 3:
        return []

    joined_hdrs = " | ".join(norm_headers)
    # Identify GeneRatio, BgRatio, DAVID columns, p-value, padj, term column
    gene_ratio_col: int | None = None
    bg_ratio_col: int | None = None
    count_col: int | None = None
    list_total_col: int | None = None
    pop_hits_col: int | None = None
    pop_total_col: int | None = None
    pval_col: int | None = None
    padj_col: int | None = None
    padj_is_explicit_bh = False
    term_col: int = 0
    is_preranked_gsea = False

    for idx, nh in enumerate(norm_headers):
        compact = re.sub(r"[^a-z0-9]+", "", nh)
        if _GSEA_PRERANK_RX.search(nh) or re.search(r"\bnom(?:inal)?[\s._-]*p[\s._-]*val", nh):
            is_preranked_gsea = True
        if compact in ("generatio", "queryratio", "inputratio") or re.search(r"\bgene[\s._-]*ratio\b", nh):
            if gene_ratio_col is None:
                gene_ratio_col = idx
        elif compact in ("bgratio", "backgroundratio", "popratio") or re.search(r"\b(?:bg|background)[\s._-]*ratio\b", nh):
            if bg_ratio_col is None:
                bg_ratio_col = idx
        elif compact in ("count", "overlap", "hits", "k", "observed", "genecount") and count_col is None:
            count_col = idx
        elif compact in ("listtotal", "querytotal", "inputtotal", "queryn") and list_total_col is None:
            list_total_col = idx
        elif compact in ("pophits", "bghits", "backgroundhits", "pathwaysize", "setsize", "genesetsize") and pop_hits_col is None:
            pop_hits_col = idx
        elif compact in ("poptotal", "bgtotal", "backgroundtotal", "universe", "universesize") and pop_total_col is None:
            pop_total_col = idx
        elif re.search(r"\b(?:description|term|pathway|name|go[\s._-]*term|category|gene[\s._-]*set)\b", nh) and term_col == 0:
            term_col = idx

        if not _NEG_PVAL_RX.search(nh):
            if _PADJ_EXACT_RX.search(nh):
                is_ex = bool(_EXPLICIT_BH_BONF_RX.search(nh))
                if padj_col is None or (is_ex and not padj_is_explicit_bh):
                    padj_col = idx
                    padj_is_explicit_bh = is_ex
            elif (_PVAL_EXACT_RX.search(nh) or _PVAL_BARE_RX.fullmatch(nh)) and pval_col is None:
                pval_col = idx

    # Also recognize Broad GSEA / preranked GSEA from sheet/file naming
    if re.search(r"\b(?:gsea|fgsea|prerank(?:ed)?)\b", f"{file_name} {sheet_name}", re.IGNORECASE):
        is_preranked_gsea = True

    # Ensure pval_col and padj_col share the same metric stem (never pair 'score_pvalue' with 'wilcox_pvalue_fdr')
    if pval_col is not None and padj_col is not None:
        if _strip_metric_stem(norm_headers[pval_col]) != _strip_metric_stem(norm_headers[padj_col]):
            padj_col = None

    has_clusterprofiler = gene_ratio_col is not None and bg_ratio_col is not None
    has_david = (
        count_col is not None
        and list_total_col is not None
        and pop_hits_col is not None
        and pop_total_col is not None
    )
    has_enrich_context = has_clusterprofiler or has_david or bool(_ENRICH_CONTEXT_RX.search(joined_hdrs))
    if not has_enrich_context:
        return []

    hits: list[dict[str, Any]] = []

    # ---- Rule 2a & 2c: Set-size arithmetic & Hypergeometric recomputation ----
    if has_clusterprofiler or has_david:
        arith_violations: list[dict[str, Any]] = []
        valid_quads: list[tuple[int, int, int, int, int]] = []  # (row_idx, k, n, M, N)
        total_parsed = 0

        for ri, row in enumerate(data_rows):
            k = n = M = N = None
            if has_clusterprofiler and gene_ratio_col < len(row) and bg_ratio_col < len(row):
                gr = _parse_fraction_strict(row[gene_ratio_col])
                br = _parse_fraction_strict(row[bg_ratio_col])
                if gr is not None and br is not None:
                    k, n = gr
                    M, N = br
            elif has_david:
                if max(count_col, list_total_col, pop_hits_col, pop_total_col) < len(row):
                    k = _parse_int_strict(row[count_col])
                    n = _parse_int_strict(row[list_total_col])
                    M = _parse_int_strict(row[pop_hits_col])
                    N = _parse_int_strict(row[pop_total_col])

            if k is None or n is None or M is None or N is None:
                continue
            if n <= 0 or N <= 0 or M <= 0 or k < 0:
                continue
            total_parsed += 1
            term = _clean_str(row[term_col])[:80] if term_col < len(row) else f"row_{ri}"

            reasons: list[str] = []
            if k > M:
                reasons.append(f"k({k}) > M({M})")
            if k > n:
                reasons.append(f"k({k}) > n({n})")
            if M > N:
                reasons.append(f"M({M}) > N({N})")
            if n > N:
                reasons.append(f"n({n}) > N({N})")

            if reasons:
                arith_violations.append({
                    "term": term,
                    "k": k,
                    "n": n,
                    "M": M,
                    "N": N,
                    "reasons": reasons,
                })
            else:
                valid_quads.append((ri, k, n, M, N))

        if len(arith_violations) >= 2 and total_parsed >= 3:
            hits.append(
                _make_hit(
                    rule="gsea_enrichment_impossible",
                    file_name=file_name,
                    score=0.97,
                    tier="high",
                    evidence={
                        "subrule": "impossible_set_size_arithmetic",
                        "sheet": sheet_name,
                        "format": "clusterProfiler" if has_clusterprofiler else "DAVID",
                        "n_parsed_pathways": total_parsed,
                        "n_violations": len(arith_violations),
                        "examples": arith_violations[:6],
                    },
                )
            )

        # Rule 2c: Hypergeometric recomputation (skip if preranked GSEA!)
        if pval_col is not None and not is_preranked_gsea and len(valid_quads) >= 5:
            contra_rows: list[dict[str, Any]] = []
            tested_rows = 0
            p_oob = 0
            for ri, k, n, M, N in valid_quads:
                row = data_rows[ri]
                if pval_col >= len(row):
                    continue
                pv, pu = _parse_float_and_ulp(row[pval_col])
                if pv is None:
                    continue
                if pv < 0.0 or pv > 1.0001:
                    p_oob += 1
                    continue
                tested_rows += 1
                disc, p_exp = _min_hypergeom_log10_discrepancy(k, n, M, N, pv, pu)
                if disc > 3.0:
                    term = _clean_str(row[term_col])[:80] if term_col < len(row) else f"row_{ri}"
                    contra_rows.append({
                        "term": term,
                        "k": k,
                        "n": n,
                        "M": M,
                        "N": N,
                        "reported_pvalue": pv,
                        "closest_expected_pvalue": p_exp,
                        "log10_discrepancy": round(disc, 2),
                    })

            if tested_rows >= 5 and p_oob / max(1, tested_rows + p_oob) <= 0.02 and len(contra_rows) >= 5:
                contra_rows.sort(key=lambda x: -x["log10_discrepancy"])
                hits.append(
                    _make_hit(
                        rule="gsea_enrichment_impossible",
                        file_name=file_name,
                        score=0.95,
                        tier="high",
                        evidence={
                            "subrule": "hypergeometric_pvalue_contradiction",
                            "sheet": sheet_name,
                            "format": "clusterProfiler" if has_clusterprofiler else "DAVID",
                            "pval_col": headers[pval_col],
                            "n_tested_pathways": tested_rows,
                            "n_contradictions": len(contra_rows),
                            "examples": contra_rows[:6],
                        },
                    )
                )

    # ---- Rule 2b: Impossible padj < pvalue * 0.98 across >= 3 pathways ----
    # Skip Broad GSEA / preranked GSEA (FDR pools null NES across gene sets),
    # and skip Storey `qvalue`-only columns in ORA (clusterProfiler passes only hit pathways
    # into qvalue::qvalue(), which can legitimately estimate pi0 << 1 so qvalue < pvalue!).
    padj_is_qval_only = (
        padj_col is not None
        and bool(_QVAL_ONLY_RX.search(norm_headers[padj_col]))
        and not padj_is_explicit_bh
    )
    if not is_preranked_gsea and not padj_is_qval_only and pval_col is not None and padj_col is not None and pval_col != padj_col:
        p_vals: list[float] = []
        pu_vals: list[float] = []
        q_vals: list[float] = []
        qu_vals: list[float] = []
        terms: list[str] = []
        oob = 0
        tot = 0

        for ri, row in enumerate(data_rows):
            if pval_col >= len(row) or padj_col >= len(row):
                continue
            pv, pu = _parse_float_and_ulp(row[pval_col])
            qv, qu = _parse_float_and_ulp(row[padj_col])
            if pv is None or qv is None:
                continue
            tot += 1
            if pv < 0.0 or pv > 1.0001 or qv < 0.0 or qv > 1.0001:
                oob += 1
                continue
            p_vals.append(pv)
            pu_vals.append(pu)
            q_vals.append(qv)
            qu_vals.append(qu)
            terms.append(_clean_str(row[term_col])[:80] if term_col < len(row) else f"row_{ri}")

        if len(p_vals) >= 3 and (oob / max(1, tot)) <= 0.02:
            p_arr = np.asarray(p_vals, dtype=np.float64)
            pu_arr = np.asarray(pu_vals, dtype=np.float64)
            q_arr = np.asarray(q_vals, dtype=np.float64)
            qu_arr = np.asarray(qu_vals, dtype=np.float64)
            p_eff = np.maximum(0.0, p_arr - pu_arr)
            q_eff = q_arr + qu_arr
            viol = (p_eff > 1e-15) & (q_eff < p_eff * 0.98) & ((p_eff - q_eff) > 1e-12)
            n_viol = int(np.sum(viol))
            if n_viol >= 3:
                if not _is_consistent_with_storey_qvalue(
                    p_arr, q_arr, is_explicit_bh_or_bonf=padj_is_explicit_bh
                ):
                    v_idx = np.flatnonzero(viol)
                    ratios = p_arr[v_idx] / np.maximum(q_arr[v_idx], 1e-300)
                    top_order = v_idx[np.argsort(-ratios)[:5]]
                    hits.append(
                        _make_hit(
                            rule="gsea_enrichment_impossible",
                            file_name=file_name,
                            score=0.96,
                            tier="high",
                            evidence={
                                "subrule": "pathway_padj_less_than_pvalue",
                                "sheet": sheet_name,
                                "pval_col": headers[pval_col],
                                "padj_col": headers[padj_col],
                                "n_pathways": len(p_arr),
                                "n_violations": n_viol,
                                "examples": [
                                    {
                                        "term": terms[int(k)],
                                        "pvalue": float(p_arr[k]),
                                        "padj": float(q_arr[k]),
                                    }
                                    for k in top_order
                                ],
                            },
                        )
                    )

    return hits


# ---------------------------------------------------------------------------
# Rule 3: omics_sex_gene_contradiction
# ---------------------------------------------------------------------------

_XIST_NAMES = frozenset({"XIST", "ENSG00000229807", "ENSMUSG00000086503"})
_Y_GENE_NAMES = frozenset({
    # Human symbols
    "RPS4Y1", "DDX3Y", "UTY", "KDM5D", "EIF1AY", "ZFY", "USP9Y",
    # Mouse symbols (uppercased)
    "EIF2S3Y", "ZFY1", "ZFY2",
    # Human Ensembl IDs
    "ENSG00000129824", "ENSG00000067048", "ENSG00000183878",
    "ENSG00000012817", "ENSG00000198692", "ENSG00000067646", "ENSG00000114374",
    # Mouse Ensembl IDs
    "ENSMUSG00000069045", "ENSMUSG00000068457", "ENSMUSG00000056673",
    "ENSMUSG00000069049", "ENSMUSG00000069036", "ENSMUSG00000069044",
})

_NON_SAMPLE_COL_RX = re.compile(
    r"(?:^|[\s._:/-])("
    r"vs|versus|fc|fold[\s._-]*change|log2?fc|lfc|pval|p[\s._-]*val|padj|p[\s._-]*adj|"
    r"fdr|qval|q[\s._-]*val|stat|wald|mean|avg|ave|median|sum|total|sd|sem|se|std|"
    r"min|max|ratio|diff|delta|cor|corr|pearson|spearman|rank|pct|percent|prop|"
    r"chr|chrom|start|end|length|len|width|strand|base[\s._-]*mean|ave[\s._-]*expr|"
    r"z[\s._-]*score|score|weight|p[\s._-]*value"
    r")(?:$|[\s._:/()-])",
    re.IGNORECASE,
)

_EXPLICIT_FEMALE_RX = re.compile(r"(?:^|[^a-zA-Z])(females?)(?:$|[^a-zA-Z]|\d)", re.IGNORECASE)
_EXPLICIT_MALE_RX = re.compile(r"(?:^|[^a-zA-Z])(males?)(?:$|[^a-zA-Z]|\d)", re.IGNORECASE)
_MIXED_SEX_RX = re.compile(r"(?:male[\s._/-]*female|female[\s._/-]*male|\bmf\b|\bfm\b|\bm\+f\b|\bmixed\b|\bpooled\b)", re.IGNORECASE)

# Short code like Ctrl_M1, M1, M_2, F1, F_2, WT-F3
_SHORT_SEX_RX = re.compile(
    r"^(.*?)(?:^|[\s._-])([MF])(?:[\s._-]*)(\d+)(.*)$"
)
_NON_SEX_MF_CONTEXT_RX = re.compile(
    r"\b(?:macrophage|m1[\s._/-]*m2|m0|m1|m2|fraction|hybrid|generation|filial|"
    r"mutant|mock|model|month|min|medium|media|micro|molar|mouse|mice|"
    r"mcf|mda|hela|hek|fetal|fibroblast|flow|fold|fragment)\b",
    re.IGNORECASE,
)


def _norm_gene_id(raw: Any) -> str:
    s = _clean_str(raw).upper()
    if not s:
        return ""
    # Strip Ensembl version suffix (e.g. ENSG00000229807.12 -> ENSG00000229807)
    if s.startswith("ENS") and "." in s:
        s = s.split(".", 1)[0]
    return s


def _parse_sex_labels(
    headers: list[str],
    candidate_cols: list[int],
    sheet_name: str,
) -> dict[int, str]:
    """Map column index -> 'male' or 'female' ONLY when sex encoding is unambiguous."""
    explicit: dict[int, str] = {}
    for ci in candidate_cols:
        h = headers[ci]
        if _NON_SAMPLE_COL_RX.search(h) or _MIXED_SEX_RX.search(h):
            continue
        has_f = bool(_EXPLICIT_FEMALE_RX.search(h))
        has_m = bool(_EXPLICIT_MALE_RX.search(h))
        if has_f and not has_m:
            explicit[ci] = "female"
        elif has_m and not has_f:
            explicit[ci] = "male"

    if explicit:
        return explicit

    # Fall back to strict paired short codes (M1/M2 vs F1/F2) ONLY if both M and F
    # exist with identical structural prefix/suffix AND no non-sex M/F cue exists.
    if _NON_SEX_MF_CONTEXT_RX.search(sheet_name):
        return {}
    all_hdr_text = " ".join(headers[ci] for ci in candidate_cols)
    if _NON_SEX_MF_CONTEXT_RX.search(all_hdr_text):
        return {}

    short_by_pattern: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: {"M": [], "F": []})
    for ci in candidate_cols:
        h = headers[ci]
        if _NON_SAMPLE_COL_RX.search(h) or _MIXED_SEX_RX.search(h):
            continue
        m = _SHORT_SEX_RX.match(h)
        if m:
            prefix = m.group(1).strip(" _-").lower()
            code = m.group(2)
            suffix = m.group(4).strip(" _-").lower()
            short_by_pattern[(prefix, suffix)][code].append(ci)

    paired: dict[int, str] = {}
    for (_, _), grp in short_by_pattern.items():
        if len(grp["M"]) >= 2 and len(grp["F"]) >= 2:
            for ci in grp["M"]:
                paired[ci] = "male"
            for ci in grp["F"]:
                paired[ci] = "female"
    return paired


def _otsu_or_midpoint_clusters(vals: np.ndarray) -> tuple[float, float, float]:
    """Split a 1D array into low and high clusters via 2-means; return (low_med, high_med, threshold)."""
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax - vmin < 1e-9:
        return vmin, vmax, vmin
    c0, c1 = float(np.percentile(vals, 20)), float(np.percentile(vals, 80))
    if c1 - c0 < 1e-9:
        c0, c1 = vmin, vmax
    for _ in range(12):
        thr = 0.5 * (c0 + c1)
        lo = vals[vals <= thr]
        hi = vals[vals > thr]
        if len(lo) == 0 or len(hi) == 0:
            break
        nc0, nc1 = float(np.median(lo)), float(np.median(hi))
        if abs(nc0 - c0) < 1e-6 and abs(nc1 - c1) < 1e-6:
            break
        c0, c1 = nc0, nc1
    thr = 0.5 * (c0 + c1)
    lo = vals[vals <= thr]
    hi = vals[vals > thr]
    if len(lo) == 0 or len(hi) == 0:
        return vmin, vmax, 0.5 * (vmin + vmax)
    return float(np.median(lo)), float(np.median(hi)), thr


def _check_sex_gene_contradiction(
    rows: list[list[Any]],
    header_idx: int,
    file_name: str,
    sheet_name: str,
) -> list[dict[str, Any]]:
    headers = [_clean_str(c) for c in rows[header_idx]]
    data_rows = rows[header_idx + 1 :]
    if len(data_rows) < 4 or len(headers) < 5:
        return []

    # Orientation A (standard): genes in column 0 (or explicit gene col), samples in columns
    gene_col = 0
    for idx, h in enumerate(headers):
        if _GENE_HEADER_RX.search(_norm_header(h)):
            gene_col = idx
            break

    xist_row: list[Any] | None = None
    y_rows: dict[str, list[Any]] = {}

    for row in data_rows:
        if gene_col >= len(row):
            continue
        gid = _norm_gene_id(row[gene_col])
        if not gid:
            continue
        if gid in _XIST_NAMES and xist_row is None:
            xist_row = row
        elif gid in _Y_GENE_NAMES and gid not in y_rows:
            y_rows[gid] = row

    transposed = False
    sample_names: list[str] = []
    sex_labels: dict[int, str] = {}
    xist_raw: list[float] = []
    y_matrix: list[list[float]] = []
    y_gene_list: list[str] = []

    if xist_row is not None and len(y_rows) >= 2:
        cand_cols = [ci for ci in range(len(headers)) if ci != gene_col and headers[ci]]
        sex_labels = _parse_sex_labels(headers, cand_cols, sheet_name)
        if len(sex_labels) >= 4:
            # Verify both sexes appear in labels (or at least 3 labeled samples)
            ordered_cols = sorted(sex_labels.keys())
            y_gene_list = sorted(y_rows.keys())
            valid_cols: list[int] = []
            for ci in ordered_cols:
                xv, _ = _parse_float_and_ulp(xist_row[ci]) if ci < len(xist_row) else (None, 0.0)
                if xv is None:
                    continue
                yvs = []
                for yg in y_gene_list:
                    yr = y_rows[yg]
                    yv, _ = _parse_float_and_ulp(yr[ci]) if ci < len(yr) else (None, 0.0)
                    if yv is not None:
                        yvs.append(yv)
                if len(yvs) >= 2:
                    valid_cols.append(ci)
                    sample_names.append(headers[ci])
                    xist_raw.append(xv)
                    y_matrix.append(yvs)
            sex_labels = {i: sex_labels[ci] for i, ci in enumerate(valid_cols)}
    else:
        # Orientation B (transposed): genes in header row, samples in rows
        xist_col = None
        y_cols: dict[str, int] = {}
        for ci, h in enumerate(headers):
            gid = _norm_gene_id(h)
            if gid in _XIST_NAMES and xist_col is None:
                xist_col = ci
            elif gid in _Y_GENE_NAMES and gid not in y_cols:
                y_cols[gid] = ci
        if xist_col is not None and len(y_cols) >= 2 and len(data_rows) >= 4:
            transposed = True
            row_labels = [_clean_str(r[0]) if r else "" for r in data_rows]
            # Check if there is an explicit "Sex" / "Gender" metadata column!
            sex_meta_col = None
            for ci, h in enumerate(headers):
                if re.fullmatch(r"(?:sex|gender)", _norm_header(h)):
                    sex_meta_col = ci
                    break
            raw_sex: dict[int, str] = {}
            if sex_meta_col is not None:
                for ri, r in enumerate(data_rows):
                    if sex_meta_col < len(r):
                        sv = _norm_header(r[sex_meta_col])
                        if sv in ("m", "male", "males"):
                            raw_sex[ri] = "male"
                        elif sv in ("f", "female", "females"):
                            raw_sex[ri] = "female"
            else:
                raw_sex = _parse_sex_labels(row_labels, list(range(len(row_labels))), sheet_name)

            if len(raw_sex) >= 4:
                y_gene_list = sorted(y_cols.keys())
                valid_rows: list[int] = []
                for ri in sorted(raw_sex.keys()):
                    r = data_rows[ri]
                    xv, _ = _parse_float_and_ulp(r[xist_col]) if xist_col < len(r) else (None, 0.0)
                    if xv is None:
                        continue
                    yvs = []
                    for yg in y_gene_list:
                        yc = y_cols[yg]
                        yv, _ = _parse_float_and_ulp(r[yc]) if yc < len(r) else (None, 0.0)
                        if yv is not None:
                            yvs.append(yv)
                    if len(yvs) >= 2:
                        valid_rows.append(ri)
                        sample_names.append(row_labels[ri] or f"row_{ri}")
                        xist_raw.append(xv)
                        y_matrix.append(yvs)
                sex_labels = {i: raw_sex[ri] for i, ri in enumerate(valid_rows)}

    n_samples = len(sample_names)
    if n_samples < 4:
        return []
    label_counts = Counter(sex_labels.values())
    if label_counts["male"] < 1 or label_counts["female"] < 1:
        return []

    x_arr = np.asarray(xist_raw, dtype=np.float64)
    y_arr = np.asarray([float(np.median(row_y)) for row_y in y_matrix], dtype=np.float64)

    # Reject negative-valued matrices (likely log2FC or z-scored contrasts where scale is ambiguous)
    # unless cleanly non-negative expression (raw counts / TPM / FPKM / log2(TPM+1)).
    if np.min(x_arr) < -0.5 or np.min(y_arr) < -0.5:
        return []

    # Convert linear expression scale to log2(x + 1); keep log2 scale as-is
    is_linear = (float(np.max(x_arr)) > 35.0) or (float(np.max(y_arr)) > 35.0)
    x_log = np.log2(np.maximum(0.0, x_arr) + 1.0) if is_linear else x_arr
    y_log = np.log2(np.maximum(0.0, y_arr) + 1.0) if is_linear else y_arr

    # Require clear bimodal separation >= 2.0 log2 units (>= 4-fold) on BOTH XIST and Y-genes
    x_lo, x_hi, x_thr = _otsu_or_midpoint_clusters(x_log)
    y_lo, y_hi, y_thr = _otsu_or_midpoint_clusters(y_log)
    if (x_hi - x_lo) < 2.0 or (y_hi - y_lo) < 2.0:
        return []

    # Require strong biological anti-correlation between XIST and Y-genes across samples
    if float(np.std(x_log)) < 1e-6 or float(np.std(y_log)) < 1e-6:
        return []
    r_xy = float(np.corrcoef(x_log, y_log)[0, 1])
    if not math.isfinite(r_xy) or r_xy > -0.5:
        return []

    # Classify each sample's molecular sex with strict margin from opposite cluster (>= 2.0 log2 units)
    contradictions: list[dict[str, Any]] = []
    mol_counts = Counter()

    for i in range(n_samples):
        xv = float(x_log[i])
        yv = float(y_log[i])
        lbl = sex_labels[i]
        mol_sex = "ambiguous"
        if (xv >= x_thr and (xv - x_lo) >= 2.0) and (yv <= y_thr and (y_hi - yv) >= 2.0):
            mol_sex = "female"
        elif (xv <= x_thr and (x_hi - xv) >= 2.0) and (yv >= y_thr and (yv - y_lo) >= 2.0):
            mol_sex = "male"
        mol_counts[mol_sex] += 1

        if mol_sex != "ambiguous" and mol_sex != lbl:
            contradictions.append({
                "sample": sample_names[i],
                "labeled_sex": lbl,
                "molecular_sex": mol_sex,
                "xist_raw": float(x_arr[i]),
                "y_median_raw": float(y_arr[i]),
                "xist_log2": round(xv, 2),
                "y_median_log2": round(yv, 2),
            })

    # Require >= 3 clearly contradicted samples AND at least 1 molecular male & 1 molecular female
    if len(contradictions) >= 3 and mol_counts["male"] >= 1 and mol_counts["female"] >= 1:
        return [
            _make_hit(
                rule="omics_sex_gene_contradiction",
                file_name=file_name,
                score=0.96,
                tier="high",
                evidence={
                    "sheet": sheet_name,
                    "transposed": transposed,
                    "scale": "linear_to_log2" if is_linear else "log2",
                    "y_genes_used": y_gene_list,
                    "n_labeled_samples": n_samples,
                    "n_contradicted": len(contradictions),
                    "xist_y_correlation": round(r_xy, 4),
                    "xist_cluster_medians_log2": [round(x_lo, 2), round(x_hi, 2)],
                    "y_cluster_medians_log2": [round(y_lo, 2), round(y_hi, 2)],
                    "contradictions": contradictions[:10],
                },
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Rule 4: omics_cloned_expression_samples
# ---------------------------------------------------------------------------

def _split_camel(text: str) -> str:
    # Separate known uppercase prefixes glued to lowercase stems (e.g. RAWmrnaCounts -> RAW mrnaCounts)
    s = re.sub(r"\b(RAW|NORM|CPM|TPM|FPKM|RPKM|LOG2?|VST|RLOG)(?=[a-z]{2,})", r"\1 ", text)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return s.lower()


_CLONE_EXCLUDE_HEADER_RX = re.compile(
    r"(?:^|[\s._:/|#()-])("
    r"mean|avg|ave|average|median|sum|total|sd|sem|se|stdev|std|var|variance|"
    r"min|max|range|iqr|cv|fc|fold|log2?fc|lfc|ratio|diff|difference|delta|change|"
    r"p[\s._-]*val(?:ue)?s?|pvals?|pvalue|padj|p[\s._-]*adj|adjust(?:ed)?|fdr|"
    r"q[\s._-]*val(?:ue)?s?|qvals?|qvalue|e[\s._-]*value|evalue|stat|wald|"
    r"base[\s._-]*mean|ave[\s._-]*expr|z[\s._-]*score|z|rank|percentile|pct|percent|"
    r"prop|proportion|fraction|freq|frequency|distance(?:score)?|"
    r"start[a-z]{0,2}|stop[a-z]{0,2}|end|coord|pos|position|bp|kb|mb|easting|northing|"
    r"length|len|size|width|exon|intron|tss|tes|chr|chrom|locus|strand|gc|"
    r"id|index|row|num|order|score|weight|mass|mz|rt|retention|mh|da|kda|mw|theo|theoretical|"
    r"coverage|coveraged|depth|reads|bases|mapped|unmapped|paired|library|input|spike|picard|"
    r"tech(?:nical)?|lane|run|flowcell|pool|pooled|ref|reference|standard|"
    r"cluster|component|pc\d+|umap|tsne|dim\d+|loading|eigen|cor|corr|"
    r"lower|upper|lci|uci|ci95|ci|tmb|mutation|mutated|snv|snps?|indel|cna|af|vaf|maf|hiaf|"
    r"survival|os|months?|days?|minutes?|time|point|peptides?|sequest|bit|spots?|fmol|"
    r"coloc|varbeta|df\d*|census|estimates|coil|helix|neg|pos|t[\s._-]*test|student|log\s*\(|"
    r"normali[sz]ed|gi"
    r")(?:$|[\s._:/|()-]|\d)",
    re.IGNORECASE,
)

# Unit/normalization/technical-rep suffixes to strip when checking if two columns
# represent the SAME biological sample in two different normalizations or lanes.
_UNIT_TECH_STRIP_RX = re.compile(
    r"(?:^|[\s._/|()-])("
    r"raw|norm(?:ali[sz]ed)?|cpm|tpm|fpkm|rpkm|counts?|count|abundance|intensity|signal|level|"
    r"weighted|library|size|log2|log10|log|ln|rlog|vst|deseq2?|tmm|uq|quantile|quant|"
    r"zscore|scaled|centered|batch\d*|corr(?:ected)?|combat|updated|original|"
    r"tech(?:nical)?[\s._-]*\d*|lane[\s._-]*\d*|run[\s._-]*\d*|"
    r"read[\s._-]*\d*|r1|r2|unfiltered|filtered|trimmed|clean|"
    r"v\d+|ver\d+|copy|dup|freq"
    r")(?:$|[\s._/|()-])",
    re.IGNORECASE,
)


def _sample_identity_stem(header: str) -> str:
    s = _split_camel(_clean_str(header))
    prev = None
    while prev != s:
        prev = s
        s = _UNIT_TECH_STRIP_RX.sub(" ", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _xlsx_pair_uses_formula_link(
    xlsx_path: Path, sheet_name: str, header_idx: int, col_a: int, col_b: int
) -> bool:
    """Return True if either column in the candidate pair is computed via Excel formulas."""
    wb = None
    try:
        wb = load_workbook(xlsx_path, read_only=True, data_only=False)
        if sheet_name not in wb.sheetnames:
            return False
        ws = wb[sheet_name]
        n_checked = 0
        n_formula = 0
        max_col = max(col_a, col_b) + 1
        for r_idx, row in enumerate(ws.iter_rows(min_row=header_idx + 2, max_row=header_idx + 202, max_col=max_col, values_only=True)):
            if col_a >= len(row) or col_b >= len(row):
                continue
            va, vb = row[col_a], row[col_b]
            if va is None and vb is None:
                continue
            n_checked += 1
            if (isinstance(va, str) and va.strip().startswith("=")) or (
                isinstance(vb, str) and vb.strip().startswith("=")
            ):
                n_formula += 1
            if n_checked >= 80:
                break
        return n_checked >= 10 and (n_formula / n_checked) >= 0.40
    except Exception:
        return False
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass


def _check_cloned_expression_samples(
    rows: list[list[Any]],
    header_idx: int,
    file_name: str,
    sheet_name: str,
    xlsx_path: Path | None = None,
    formula_cols: set[int] | None = None,
) -> list[dict[str, Any]]:
    headers = [_clean_str(c) for c in rows[header_idx]]
    data_rows = rows[header_idx + 1 :]
    if len(data_rows) < 50 or len(headers) < 5:
        return []

    # Guard: skip correlation matrices (gene x gene or TF x TF)
    if re.search(r"\b(?:corr(?:elation)?|spearman|pearson|co-?efficien|similarity|distance)\b", sheet_name, re.IGNORECASE):
        return []
    top_title = " ".join(_clean_str(c) for r in rows[:header_idx] for c in r if _clean_str(c))
    if re.search(r"\b(?:correlat(?:e|ion)|spearman|pearson|co-?efficien)\b", top_title, re.IGNORECASE):
        return []

    # Verify col 0 (or gene column) looks like gene / protein / omics feature IDs
    gene_col = 0
    for idx, h in enumerate(headers):
        if _GENE_HEADER_RX.search(_norm_header(h)):
            gene_col = idx
            break
    gene_vals = [_clean_str(r[gene_col]) if gene_col < len(r) else "" for r in data_rows[:5000]]
    if not _looks_like_gene_column(gene_vals, _norm_header(headers[gene_col]) if gene_col < len(headers) else ""):
        return []

    # Guard: symmetric feature-by-feature matrix (column headers match row gene IDs)
    gene_set_upper = {g.upper() for g in gene_vals if g}
    hdr_upper = [h.upper() for ci, h in enumerate(headers) if ci != gene_col and h]
    if hdr_upper and sum(1 for h in hdr_upper if h in gene_set_upper) / len(hdr_upper) >= 0.25:
        return []

    # Select eligible sample columns (applying camelCase split before exclusion regex!)
    cand_cols: list[int] = []
    for ci, raw_h in enumerate(headers):
        if ci == gene_col:
            continue
        nh = _norm_header(raw_h)
        if not nh:
            continue
        if _CLONE_EXCLUDE_HEADER_RX.search(_split_camel(raw_h)):
            continue
        cand_cols.append(ci)

    if len(cand_cols) < 4:
        return []

    # Cap rows at 40,000 for speed while covering full human/mouse transcriptomes
    n_rows = min(len(data_rows), 40_000)
    n_cols = len(cand_cols)

    # Parse numeric matrix
    mat = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    for ri in range(n_rows):
        row = data_rows[ri]
        rlen = len(row)
        for j, ci in enumerate(cand_cols):
            if ci < rlen:
                v, _ = _parse_float_and_ulp(row[ci])
                if v is not None:
                    mat[ri, j] = v

    # Filter columns with >= 50 non-zero finite values and >= 30 distinct non-zero values
    keep_j: list[int] = []
    for j in range(n_cols):
        col = mat[:, j]
        # Guard against extreme overflow floats (> 1e100)
        finite = col[np.isfinite(col) & (np.abs(col) < 1e100)]
        if len(finite) < 50:
            continue
        nz = finite[np.abs(finite) > 1e-12]
        if len(nz) < 50:
            continue
        # Quick distinctness check
        if len(np.unique(np.round(nz, 6))) < 30:
            continue
        # Exclude constant or near-constant columns
        if np.std(finite) < 1e-9:
            continue
        # Exclude monotone arithmetic index/time axes (e.g., #Point 1,2,3... or X(Minutes))
        if len(finite) >= 50:
            diffs = np.diff(finite[:200])
            if np.all(diffs >= 0) or np.all(diffs <= 0):
                med_d = float(np.median(np.abs(diffs)))
                if med_d > 0 and float(np.std(diffs)) / med_d < 0.05:
                    continue
        keep_j.append(j)

    if len(keep_j) < 4:
        return []

    sub = mat[:, keep_j]
    sub = np.where(np.abs(sub) < 1e100, sub, np.nan)
    kept_cols = [cand_cols[j] for j in keep_j]
    kept_headers = [headers[ci] for ci in kept_cols]
    kept_stems = [_sample_identity_stem(h) for h in kept_headers]

    # Fast vectorized prefilter via standardized matrix (NaN -> column mean)
    col_means = np.nanmean(sub, axis=0)
    filled = np.where(np.isfinite(sub), sub, col_means)
    centered = filled - np.mean(filled, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    zmat = centered / norms
    corr = zmat.T @ zmat

    # Also compute log-compressed prefilter so outlier-dominated or affine-with-zeros pairs aren't missed
    signed_log = np.sign(filled) * np.log1p(np.abs(filled))
    lc = signed_log - np.mean(signed_log, axis=0, keepdims=True)
    lnorms = np.linalg.norm(lc, axis=0, keepdims=True)
    lnorms = np.where(lnorms < 1e-12, 1.0, lnorms)
    lcorr = (lc / lnorms).T @ (lc / lnorms)

    k_m = len(keep_j)
    # Candidate pairs: require POSITIVE correlation (r > +0.995) to rule out y = 1 - x complements
    tri_i, tri_j = np.triu_indices(k_m, k=1)
    cand_mask = (corr[tri_i, tri_j] > 0.995) | (lcorr[tri_i, tri_j] > 0.995)
    cand_pairs = list(zip(tri_i[cand_mask].tolist(), tri_j[cand_mask].tolist()))
    if not cand_pairs:
        return []

    verified_pairs: list[dict[str, Any]] = []
    for a_idx, b_idx in cand_pairs[:100]:
        ha = kept_headers[a_idx]
        hb = kept_headers[b_idx]
        # Skip identical column labels (repeated shared control across side-by-side panels)
        if _norm_header(ha) == _norm_header(hb):
            continue
        # Skip same biological sample in different normalizations or technical replicates
        if kept_stems[a_idx] and kept_stems[a_idx] == kept_stems[b_idx]:
            continue
        # Skip header alias where one header is an explicit prefix/suffix of the other (e.g. 'NK_CD56/NK_01 |freq' vs 'NK_CD56')
        nha, nhb = _norm_header(ha), _norm_header(hb)
        if (nha.startswith(nhb + "/") or nhb.startswith(nha + "/")):
            continue

        va = sub[:, a_idx]
        vb = sub[:, b_idx]
        # Restrict to genes finite and non-zero in BOTH columns
        nz_mask = np.isfinite(va) & np.isfinite(vb) & (np.abs(va) > 1e-12) & (np.abs(vb) > 1e-12)
        n_nz = int(np.sum(nz_mask))
        if n_nz < 50:
            continue

        xa = va[nz_mask]
        xb = vb[nz_mask]
        if len(np.unique(np.round(xa, 6))) < 30 or len(np.unique(np.round(xb, 6))) < 30:
            continue

        # Exact positive Pearson on non-zero shared genes
        sa = float(np.std(xa))
        sb = float(np.std(xb))
        if sa < 1e-12 or sb < 1e-12:
            continue
        r_raw = float(np.corrcoef(xa, xb)[0, 1])
        if not math.isfinite(r_raw) or r_raw <= 0.99999:
            continue

        # Trimmed positive Pearson check (removes top/bottom 2% outliers to defeat 1-gene MALAT1/MT-CO1 dominance!)
        trim_k = max(2, int(0.02 * n_nz))
        if n_nz - 2 * trim_k < 46:
            continue
        mag_order = np.argsort(np.abs(xa) + np.abs(xb))
        keep_mid = mag_order[trim_k : n_nz - trim_k]
        txa = xa[keep_mid]
        txb = xb[keep_mid]
        if float(np.std(txa)) < 1e-12 or float(np.std(txb)) < 1e-12:
            continue
        r_trim = float(np.corrcoef(txa, txb)[0, 1])
        if not math.isfinite(r_trim) or r_trim <= 0.99999:
            continue

        # Positive Spearman rank correlation check
        rho, _ = stats.spearmanr(xa, xb)
        if not math.isfinite(rho) or float(rho) <= 0.9999:
            continue

        # Fit affine transform xb = slope * xa + intercept
        slope = float(np.cov(xa, xb, ddof=0)[0, 1] / np.var(xa))
        intercept = float(np.mean(xb) - slope * np.mean(xa))
        pred = slope * xa + intercept
        rel_err = np.abs(xb - pred) / np.maximum(np.abs(xb), 1e-9)
        close_frac = float(np.mean((np.abs(xb - pred) <= 1e-4) | (rel_err <= 0.01)))
        if close_frac < 0.85:
            continue

        exact_dup = bool(
            abs(slope - 1.0) < 1e-5
            and abs(intercept) < 1e-4
            and float(np.mean(np.abs(xa - xb) <= 1e-5)) >= 0.95
        )

        # If from .xlsx, ensure neither column is computed by explicit Excel formulas
        if formula_cols is not None:
            if kept_cols[a_idx] in formula_cols or kept_cols[b_idx] in formula_cols:
                continue
        elif xlsx_path is not None and _xlsx_pair_uses_formula_link(
            xlsx_path, sheet_name, header_idx, kept_cols[a_idx], kept_cols[b_idx]
        ):
            continue

        verified_pairs.append({
            "col_a": ha,
            "col_b": hb,
            "n_nonzero_genes": n_nz,
            "pearson_r": round(r_raw, 8),
            "trimmed_pearson_r": round(r_trim, 8),
            "spearman_rho": round(float(rho), 8),
            "slope": round(slope, 6),
            "intercept": round(intercept, 6),
            "exact_duplicate": exact_dup,
            "within_1pct_frac": round(close_frac, 4),
        })
        if len(verified_pairs) >= 10:
            break

    if verified_pairs:
        return [
            _make_hit(
                rule="omics_cloned_expression_samples",
                file_name=file_name,
                score=0.97 if any(p["exact_duplicate"] for p in verified_pairs) else 0.94,
                tier="high",
                evidence={
                    "sheet": sheet_name,
                    "n_sample_cols": len(kept_cols),
                    "n_cloned_pairs": len(verified_pairs),
                    "pairs": verified_pairs[:6],
                },
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Rule 5: xenograft_volume_formula_violation
# ---------------------------------------------------------------------------

_XENO_CONTEXT_RX = re.compile(
    r"\b(?:tumou?r|xenograft|pdx|subcutaneous|orthotopic|caliper|mm3|mm\^3|mm³|"
    r"carcinoma|sarcoma|melanoma|glioma|glioblastoma|adenocarcinoma|leukemia|"
    r"lymphoma|myeloma|hepatoma|neuroblastoma|cancer|oncolog|neoplasm|metasta|"
    r"mouse|mice|murine|nude|nod[\s/-]*scid|nsg|balb/c|c57bl|syngeneic)\b",
    re.IGNORECASE,
)

_NON_TUMOR_VOL_RX = re.compile(
    r"\b(?:relative|rel|norm(?:alized)?|fold|change|delta|ratio|percent|%|"
    r"mean|avg|average|sd|sem|se|stdev|log|blood|injection|buffer|solution|"
    r"media|medium|elution|pore|tidal|stroke|cell[\s._-]*vol|nuclear[\s._-]*vol|"
    r"brain[\s._-]*vol|organ[\s._-]*vol|droplet|vesicle|vacuole|mitochondr|"
    r"grain|crystal|seed|leaf|fruit|egg|shell|chamber|tank|reactor|bottle|vial|"
    r"cumulative|total[\s._-]*vol|sum|v/v0|v0)\b",
    re.IGNORECASE,
)
_NON_TUMOR_LEN_RX = re.compile(
    r"\b(?:wave|read|gene|seq|sequence|telomere|fragment|exon|intron|tail|body|"
    r"stride|step|scale|bar|path|branch|axon|neurite|dendrit|root|stem|leaf|"
    r"wing|leg|focal|bond|chain|time|day|week|month|cycle|stay|follow|mean|avg|"
    r"sd|sem|se|ratio|rel|norm|fold|delta|change|percent|%)\b",
    re.IGNORECASE,
)
_NON_TUMOR_WID_RX = re.compile(
    r"\b(?:band|peak|line|pulse|bin|interval|ci|road|slit|gap|channel|stroke|"
    r"half|fwhm|mean|avg|sd|sem|se|ratio|rel|norm|fold|delta|change|percent|%)\b",
    re.IGNORECASE,
)

_LEN_HDR_RX = re.compile(
    r"(?:^|[\s._:/-])(?:tumou?r[\s._-]*)?(?:length|len|long(?:[\s._-]*axis|[\s._-]*diam(?:eter)?)?|major(?:[\s._-]*axis)?|l(?:\s*\((?:mm|cm)\))|d1|diam(?:eter)?[\s._-]*1)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_WID_HDR_RX = re.compile(
    r"(?:^|[\s._:/-])(?:tumou?r[\s._-]*)?(?:width|wid|short(?:[\s._-]*axis|[\s._-]*diam(?:eter)?)?|minor(?:[\s._-]*axis)?|w(?:\s*\((?:mm|cm)\))|d2|diam(?:eter)?[\s._-]*2)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_HGT_HDR_RX = re.compile(
    r"(?:^|[\s._:/-])(?:tumou?r[\s._-]*)?(?:height|depth|thickness|h(?:\s*\((?:mm|cm)\))|d3|diam(?:eter)?[\s._-]*3)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_VOL_HDR_RX = re.compile(
    r"(?:^|[\s._:/-])(?:tumou?r[\s._-]*)?(?:volume|vol|tv|v(?:\s*\((?:mm3|mm\^3|mm³|cm3|cm\^3|cm³)\)))(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_BARE_L_RX = re.compile(r"^l(?:\s*[\[(](?:mm|cm)[\])])?$", re.IGNORECASE)
_BARE_W_RX = re.compile(r"^w(?:\s*[\[(](?:mm|cm)[\])])?$", re.IGNORECASE)
_BARE_H_RX = re.compile(r"^h(?:\s*[\[(](?:mm|cm)[\])])?$", re.IGNORECASE)
_BARE_V_RX = re.compile(r"^v(?:\s*[\[(](?:mm3|mm\^3|mm³|cm3|cm\^3|cm³)[\])])?$", re.IGNORECASE)

_ARM_COL_RX = re.compile(
    r"(?:^|[\s._:/-])(?:group|arm|treatment|treat|condition|cohort|drug|compound|agent|shRNA|siRNA|genotype|sample)(?:$|[\s._:/()-])",
    re.IGNORECASE,
)
_SUMMARY_ROW_RX = re.compile(
    r"\b(?:mean|average|avg|median|sd|sem|stdev|total|sum|std)\b",
    re.IGNORECASE,
)


def _tumor_formula_preds(
    L: np.ndarray, W: np.ndarray, H: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Compute all standard preclinical tumor-volume formulas across mm/cm unit scales."""
    a = np.maximum(L, W)
    b = np.minimum(L, W)
    base: dict[str, np.ndarray] = {
        "0.5*L*W^2": 0.5 * L * (W ** 2),
        "0.5*a*b^2": 0.5 * a * (b ** 2),
        "(pi/6)*L*W^2": (math.pi / 6.0) * L * (W ** 2),
        "(pi/6)*a*b^2": (math.pi / 6.0) * a * (b ** 2),
        "L*W^2": L * (W ** 2),
        "a*b^2": a * (b ** 2),
        "0.5*L^2*W": 0.5 * (L ** 2) * W,
        "0.5*a^2*b": 0.5 * (a ** 2) * b,
        "(pi/6)*L^2*W": (math.pi / 6.0) * (L ** 2) * W,
        "(pi/6)*a^2*b": (math.pi / 6.0) * (a ** 2) * b,
        "(pi/6)*((L+W)/2)^3": (math.pi / 6.0) * (((L + W) / 2.0) ** 3),
        "(pi/6)*(L*W)^1.5": (math.pi / 6.0) * ((L * W) ** 1.5),
        "(4/3)*pi*(L/2)^3": (4.0 / 3.0) * math.pi * ((L / 2.0) ** 3),
        "(4/3)*pi*(W/2)^3": (4.0 / 3.0) * math.pi * ((W / 2.0) ** 3),
        "(4/3)*pi*((L+W)/2)^3": (4.0 / 3.0) * math.pi * (((L + W) / 2.0) ** 3),
    }
    if H is not None:
        base["(pi/6)*L*W*H"] = (math.pi / 6.0) * L * W * H
        base["0.5*L*W*H"] = 0.5 * L * W * H
        base["L*W*H"] = L * W * H
        base["(4/3)*pi*L*W*H"] = (4.0 / 3.0) * math.pi * L * W * H

    scaled: dict[str, np.ndarray] = {}
    for name, arr in base.items():
        scaled[name] = arr
        scaled[f"{name}*1e-3"] = arr * 1e-3
        scaled[f"{name}*1e3"] = arr * 1e3
    return scaled


def _row_deviates_from_formula(
    V: np.ndarray,
    Vu: np.ndarray,
    L: np.ndarray,
    Lu: np.ndarray,
    W: np.ndarray,
    Wu: np.ndarray,
    H: np.ndarray | None,
    Hu: np.ndarray | None,
    formula_name: str,
    tol: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (deviates_bool_mask, rel_err_array) accounting for L/W/V rounding bounds."""
    scale = 1.0
    base_name = formula_name
    if formula_name.endswith("*1e-3"):
        scale = 1e-3
        base_name = formula_name[:-5]
    elif formula_name.endswith("*1e3"):
        scale = 1e3
        base_name = formula_name[:-4]

    def _eval(l_v: np.ndarray, w_v: np.ndarray, h_v: np.ndarray | None) -> np.ndarray:
        a_v = np.maximum(l_v, w_v)
        b_v = np.minimum(l_v, w_v)
        if base_name == "0.5*L*W^2":
            return scale * 0.5 * l_v * (w_v ** 2)
        if base_name == "0.5*a*b^2":
            return scale * 0.5 * a_v * (b_v ** 2)
        if base_name == "(pi/6)*L*W^2":
            return scale * (math.pi / 6.0) * l_v * (w_v ** 2)
        if base_name == "(pi/6)*a*b^2":
            return scale * (math.pi / 6.0) * a_v * (b_v ** 2)
        if base_name == "L*W^2":
            return scale * l_v * (w_v ** 2)
        if base_name == "a*b^2":
            return scale * a_v * (b_v ** 2)
        if base_name == "0.5*L^2*W":
            return scale * 0.5 * (l_v ** 2) * w_v
        if base_name == "0.5*a^2*b":
            return scale * 0.5 * (a_v ** 2) * b_v
        if base_name == "(pi/6)*L^2*W":
            return scale * (math.pi / 6.0) * (l_v ** 2) * w_v
        if base_name == "(pi/6)*a^2*b":
            return scale * (math.pi / 6.0) * (a_v ** 2) * b_v
        if base_name == "(pi/6)*((L+W)/2)^3":
            return scale * (math.pi / 6.0) * (((l_v + w_v) / 2.0) ** 3)
        if base_name == "(pi/6)*(L*W)^1.5":
            return scale * (math.pi / 6.0) * ((l_v * w_v) ** 1.5)
        if base_name == "(4/3)*pi*(L/2)^3":
            return scale * (4.0 / 3.0) * math.pi * ((l_v / 2.0) ** 3)
        if base_name == "(4/3)*pi*(W/2)^3":
            return scale * (4.0 / 3.0) * math.pi * ((w_v / 2.0) ** 3)
        if base_name == "(4/3)*pi*((L+W)/2)^3":
            return scale * (4.0 / 3.0) * math.pi * (((l_v + w_v) / 2.0) ** 3)
        assert h_v is not None
        if base_name == "(pi/6)*L*W*H":
            return scale * (math.pi / 6.0) * l_v * w_v * h_v
        if base_name == "0.5*L*W*H":
            return scale * 0.5 * l_v * w_v * h_v
        if base_name == "L*W*H":
            return scale * l_v * w_v * h_v
        return scale * (4.0 / 3.0) * math.pi * l_v * w_v * h_v

    pred = _eval(L, W, H)
    # Propagate monotone rounding bounds
    L_lo = np.maximum(1e-9, L - Lu)
    L_hi = L + Lu
    W_lo = np.maximum(1e-9, W - Wu)
    W_hi = W + Wu
    H_lo = np.maximum(1e-9, H - Hu) if (H is not None and Hu is not None) else H
    H_hi = (H + Hu) if (H is not None and Hu is not None) else H

    pred_lo = _eval(L_lo, W_lo, H_lo)
    pred_hi = _eval(L_hi, W_hi, H_hi)
    V_lo = np.maximum(0.0, V - Vu)
    V_hi = V + Vu

    # Compatible with rounding + tol if [V_lo, V_hi] overlaps [(1 - tol)*pred_lo, (1 + tol)*pred_hi]
    compat = (V_hi >= (1.0 - tol) * pred_lo) & (V_lo <= (1.0 + tol) * pred_hi)
    rel_err = np.abs(V - pred) / np.maximum(pred, 1e-12)
    return ~compat, rel_err


def _find_lwv_triplets(headers: list[str]) -> list[tuple[int, int, int | None, int]]:
    """Find contiguous/paired (L_col, W_col, H_col_or_None, V_col) tuples in headers."""
    l_cols: list[int] = []
    w_cols: list[int] = []
    h_cols: list[int] = []
    v_cols: list[int] = []

    for ci, raw_h in enumerate(headers):
        nh = _norm_header(raw_h)
        if not nh:
            continue
        if (_VOL_HDR_RX.search(nh) or _BARE_V_RX.fullmatch(nh)) and not _NON_TUMOR_VOL_RX.search(nh):
            v_cols.append(ci)
        elif (_LEN_HDR_RX.search(nh) or _BARE_L_RX.fullmatch(nh)) and not _NON_TUMOR_LEN_RX.search(nh):
            l_cols.append(ci)
        elif (_WID_HDR_RX.search(nh) or _BARE_W_RX.fullmatch(nh)) and not _NON_TUMOR_WID_RX.search(nh):
            w_cols.append(ci)
        elif (_HGT_HDR_RX.search(nh) or _BARE_H_RX.fullmatch(nh)) and not _NON_TUMOR_LEN_RX.search(nh):
            h_cols.append(ci)

    if not (l_cols and w_cols and v_cols):
        return []

    triplets: list[tuple[int, int, int | None, int]] = []
    used_l: set[int] = set()
    used_w: set[int] = set()
    v_set = set(v_cols)

    def _no_other_v_between(a: int, b: int, own_v: int) -> bool:
        lo, hi = (a, b) if a < b else (b, a)
        return not any(k in v_set and k != own_v for k in range(lo, hi + 1))

    for vc in v_cols:
        # Require L and W to lie on the SAME SIDE of V (preferring left side: [L, W, V] or [W, L, V])
        # with no intervening Volume column (prevents pairing Week 1 Volume with Week 2 Length!)
        left_l = [lc for lc in l_cols if lc not in used_l and 0 < vc - lc <= 4 and _no_other_v_between(lc, vc, vc)]
        left_w = [wc for wc in w_cols if wc not in used_w and 0 < vc - wc <= 4 and _no_other_v_between(wc, vc, vc)]
        if left_l and left_w:
            lc = max(left_l)  # nearest on left
            wc = max(left_w)
            cand_h = [hc for hc in h_cols if 0 < vc - hc <= 4 and hc not in (lc, wc, vc) and _no_other_v_between(hc, vc, vc)]
            hc = max(cand_h) if cand_h else None
        else:
            right_l = [lc for lc in l_cols if lc not in used_l and 0 < lc - vc <= 4 and _no_other_v_between(vc, lc, vc)]
            right_w = [wc for wc in w_cols if wc not in used_w and 0 < wc - vc <= 4 and _no_other_v_between(vc, wc, vc)]
            if not (right_l and right_w):
                continue
            lc = min(right_l)  # nearest on right
            wc = min(right_w)
            cand_h = [hc for hc in h_cols if 0 < hc - vc <= 4 and hc not in (lc, wc, vc) and _no_other_v_between(vc, hc, vc)]
            hc = min(cand_h) if cand_h else None
        used_l.add(lc)
        used_w.add(wc)
        triplets.append((lc, wc, hc, vc))
    return triplets


def _check_xenograft_table(
    rows: list[list[Any]],
    header_idx: int,
    file_name: str,
    sheet_name: str,
    context_text: str,
) -> list[dict[str, Any]]:
    headers = [_clean_str(c) for c in rows[header_idx]]
    data_rows = rows[header_idx + 1 :]
    if len(data_rows) < 10:
        return []

    triplets = _find_lwv_triplets(headers)
    if not triplets:
        return []

    # Require oncology / preclinical tumor context (in title rows, sheet name, headers, filename, or XML)
    top_text = " ".join(
        _clean_str(c)
        for r in rows[: header_idx + 1]
        for c in r
        if _clean_str(c)
    )
    full_ctx = f"{file_name} {sheet_name} {top_text} {context_text}"
    if not _XENO_CONTEXT_RX.search(full_ctx):
        return []

    # Optional group/arm column
    arm_col: int | None = None
    for ci, raw_h in enumerate(headers):
        if _ARM_COL_RX.search(_norm_header(raw_h)):
            arm_col = ci
            break

    hits: list[dict[str, Any]] = []

    for lc, wc, hc, vc in triplets:
        L_l: list[float] = []
        Lu_l: list[float] = []
        W_l: list[float] = []
        Wu_l: list[float] = []
        H_l: list[float] = []
        Hu_l: list[float] = []
        V_l: list[float] = []
        Vu_l: list[float] = []
        arms_l: list[str] = []
        ridxs: list[int] = []

        for ri, row in enumerate(data_rows):
            if max(lc, wc, vc) >= len(row):
                continue
            # Skip summary rows (Mean / SD / Total)
            row_label = " ".join(_clean_str(row[k]) for k in range(min(3, len(row))))
            if _SUMMARY_ROW_RX.search(row_label):
                continue
            lv, lu = _parse_float_and_ulp(row[lc])
            wv, wu = _parse_float_and_ulp(row[wc])
            vv, vu = _parse_float_and_ulp(row[vc])
            if lv is None or wv is None or vv is None:
                continue
            if lv <= 0.0 or wv <= 0.0 or vv <= 0.0:
                continue
            hv = hu = None
            if hc is not None and hc < len(row):
                hv, hu = _parse_float_and_ulp(row[hc])
                if hv is not None and hv <= 0.0:
                    hv = None
            L_l.append(lv)
            Lu_l.append(lu)
            W_l.append(wv)
            Wu_l.append(wu)
            V_l.append(vv)
            Vu_l.append(vu)
            if hv is not None:
                H_l.append(hv)
                Hu_l.append(hu)
            ridxs.append(ri)
            arms_l.append(_clean_str(row[arm_col]) if (arm_col is not None and arm_col < len(row)) else "")

        n_valid = len(V_l)
        if n_valid < 10:
            continue

        L_a = np.asarray(L_l, dtype=np.float64)
        Lu_a = np.asarray(Lu_l, dtype=np.float64)
        W_a = np.asarray(W_l, dtype=np.float64)
        Wu_a = np.asarray(Wu_l, dtype=np.float64)
        V_a = np.asarray(V_l, dtype=np.float64)
        Vu_a = np.asarray(Vu_l, dtype=np.float64)
        H_a = np.asarray(H_l, dtype=np.float64) if len(H_l) == n_valid else None
        Hu_a = np.asarray(Hu_l, dtype=np.float64) if len(Hu_l) == n_valid else None

        preds_map = _tumor_formula_preds(L_a, W_a, H_a)
        formula_names = list(preds_map.keys())

        # ---- Check 5b (first, more specific): Mid-column formula switch between arms ----
        split_candidates: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        if arm_col is not None:
            by_arm: dict[str, list[int]] = defaultdict(list)
            for idx_k, a_name in enumerate(arms_l):
                if a_name:
                    by_arm[a_name].append(idx_k)
            valid_arms = [(k, np.asarray(v, dtype=np.int64)) for k, v in by_arm.items() if len(v) >= 4]
            for i in range(len(valid_arms)):
                for j in range(i + 1, len(valid_arms)):
                    split_candidates.append(
                        (valid_arms[i][0], valid_arms[j][0], valid_arms[i][1], valid_arms[j][1])
                    )
        else:
            for k in range(4, n_valid - 3):
                split_candidates.append(
                    (f"rows_1..{k}", f"rows_{k+1}..{n_valid}", np.arange(0, k), np.arange(k, n_valid))
                )

        tight_masks: dict[str, np.ndarray] = {}
        dev25_masks: dict[str, np.ndarray] = {}
        rel_errs_map: dict[str, np.ndarray] = {}
        for fname in formula_names:
            d5, _ = _row_deviates_from_formula(
                V_a, Vu_a, L_a, Lu_a, W_a, Wu_a, H_a, Hu_a, fname, tol=0.05
            )
            d25, rerr = _row_deviates_from_formula(
                V_a, Vu_a, L_a, Lu_a, W_a, Wu_a, H_a, Hu_a, fname, tol=0.25
            )
            tight_masks[fname] = ~d5
            dev25_masks[fname] = d25
            rel_errs_map[fname] = rerr

        found_switch = None
        for name_a, name_b, idx_a, idx_b in split_candidates:
            fit_a = [f for f in formula_names if float(np.mean(tight_masks[f][idx_a])) >= 0.85]
            if not fit_a:
                continue
            fit_b = [f for f in formula_names if float(np.mean(tight_masks[f][idx_b])) >= 0.85]
            if not fit_b:
                continue
            if any(
                float(np.mean(dev25_masks[f][idx_a])) < 0.20 and float(np.mean(dev25_masks[f][idx_b])) < 0.20
                for f in formula_names
            ):
                continue
            for fa in fit_a:
                if float(np.mean(dev25_masks[fa][idx_b])) < 0.80:
                    continue
                for fb in fit_b:
                    if float(np.mean(dev25_masks[fb][idx_a])) >= 0.80:
                        found_switch = {
                            "subrule": "mid_column_formula_switch",
                            "sheet": sheet_name,
                            "cols": {
                                "L": headers[lc],
                                "W": headers[wc],
                                "H": headers[hc] if hc is not None else None,
                                "V": headers[vc],
                            },
                            "arm_a": name_a,
                            "arm_a_rows": int(len(idx_a)),
                            "arm_a_formula": fa,
                            "arm_b": name_b,
                            "arm_b_rows": int(len(idx_b)),
                            "arm_b_formula": fb,
                            "arm_b_dev_from_a_frac": round(float(np.mean(dev25_masks[fa][idx_b])), 4),
                            "arm_a_dev_from_b_frac": round(float(np.mean(dev25_masks[fb][idx_a])), 4),
                        }
                        break
                if found_switch is not None:
                    break
            if found_switch is not None:
                break

        if found_switch is not None:
            hits.append(
                _make_hit(
                    rule="xenograft_volume_formula_violation",
                    file_name=file_name,
                    score=0.98,
                    tier="high",
                    evidence=found_switch,
                )
            )
            continue

        # ---- Check 5a: Universal formula violation ----
        best_formula = ""
        best_n_dev = n_valid + 1
        best_dev_mask = np.ones(n_valid, dtype=bool)
        best_rel_err = np.zeros(n_valid, dtype=np.float64)

        for fname in formula_names:
            dev_mask = dev25_masks[fname]
            rel_err = rel_errs_map[fname]
            n_dev = int(np.sum(dev_mask))
            if n_dev < best_n_dev or (
                n_dev == best_n_dev and float(np.median(rel_err)) < float(np.median(best_rel_err))
            ):
                best_n_dev = n_dev
                best_formula = fname
                best_dev_mask = dev_mask
                best_rel_err = rel_err

        if best_n_dev >= 6 and (best_n_dev / n_valid) >= 0.25:
            d_idx = np.flatnonzero(best_dev_mask)
            top_order = d_idx[np.argsort(-best_rel_err[d_idx])[:6]]
            best_pred = preds_map[best_formula]
            examples = [
                {
                    "row": int(ridxs[k]) + header_idx + 2,
                    "arm": arms_l[k],
                    "L": float(L_a[k]),
                    "W": float(W_a[k]),
                    "V_reported": float(V_a[k]),
                    "V_best_formula": round(float(best_pred[k]), 3),
                    "rel_err": round(float(best_rel_err[k]), 3),
                }
                for k in top_order
            ]
            hits.append(
                _make_hit(
                    rule="xenograft_volume_formula_violation",
                    file_name=file_name,
                    score=0.95,
                    tier="high",
                    evidence={
                        "subrule": "universal_formula_violation",
                        "sheet": sheet_name,
                        "cols": {
                            "L": headers[lc],
                            "W": headers[wc],
                            "H": headers[hc] if hc is not None else None,
                            "V": headers[vc],
                        },
                        "n_valid_rows": n_valid,
                        "best_standard_formula": best_formula,
                        "n_deviating_rows": best_n_dev,
                        "deviating_frac": round(best_n_dev / n_valid, 4),
                        "median_rel_err_best_formula": round(float(np.median(best_rel_err)), 4),
                        "examples": examples,
                    },
                )
            )

    return hits


# ---------------------------------------------------------------------------
# Sheet & file orchestrators
# ---------------------------------------------------------------------------

def _split_horizontal_blocks(
    rows: list[list[Any]],
    header_idx: int,
    formula_cols: set[int] | None = None,
) -> list[tuple[list[list[Any]], set[int] | None]]:
    """Split side-by-side panels separated by completely blank columns.

    A column is treated as a separator ONLY if its header cell is blank AND >= 95%
    of the first 60 data rows are blank in that column (so an unnamed col-0 gene
    rownames column is never detached).
    """
    hdr = rows[header_idx]
    max_c = max((len(r) for r in rows[: header_idx + 60]), default=len(hdr))
    if max_c <= 2:
        return [(rows, formula_cols)]

    data_sample = rows[header_idx + 1 : header_idx + 61]
    n_samp = max(1, len(data_sample))
    is_sep = [False] * max_c
    for c in range(max_c):
        h_val = _clean_str(hdr[c]) if c < len(hdr) else ""
        if h_val:
            continue
        non_blank = sum(1 for r in data_sample if c < len(r) and _clean_str(r[c]))
        if non_blank / n_samp <= 0.05:
            is_sep[c] = True

    # Identify contiguous non-separator column spans of width >= 2
    spans: list[tuple[int, int]] = []
    start = None
    for c in range(max_c):
        if not is_sep[c]:
            if start is None:
                start = c
        else:
            if start is not None:
                if c - start >= 2:
                    spans.append((start, c))
                start = None
    if start is not None and max_c - start >= 2:
        spans.append((start, max_c))

    if len(spans) <= 1:
        if len(spans) == 1 and spans[0] != (0, max_c):
            lo, hi = spans[0]
            sliced = [r[lo:hi] if len(r) > lo else [] for r in rows]
            fcols = {ci - lo for ci in formula_cols if lo <= ci < hi} if formula_cols is not None else None
            return [(sliced, fcols)]
        return [(rows, formula_cols)]

    blocks: list[tuple[list[list[Any]], set[int] | None]] = []
    for lo, hi in spans:
        sliced = [r[lo:hi] if len(r) > lo else [] for r in rows]
        fcols = {ci - lo for ci in formula_cols if lo <= ci < hi} if formula_cols is not None else None
        blocks.append((sliced, fcols))
    return blocks


def _scan_table_rows(
    rows: list[list[Any]],
    *,
    file_name: str,
    sheet_name: str,
    context_text: str = "",
    xlsx_path: Path | None = None,
    is_xml_table: bool = False,
) -> list[dict[str, Any]]:
    if len(rows) < 4:
        return []
    header_idx = _find_header_row(rows)
    if header_idx is None:
        return []

    hits: list[dict[str, Any]] = []
    for sub_rows, _ in _split_horizontal_blocks(rows, header_idx):
        hits.extend(_check_gsea_table(sub_rows, header_idx, file_name, sheet_name))
        if not is_xml_table:
            hits.extend(_check_deg_table(sub_rows, header_idx, file_name, sheet_name))
            hits.extend(_check_sex_gene_contradiction(sub_rows, header_idx, file_name, sheet_name))
            hits.extend(_check_cloned_expression_samples(sub_rows, header_idx, file_name, sheet_name, xlsx_path=xlsx_path))
        hits.extend(_check_xenograft_table(sub_rows, header_idx, file_name, sheet_name, context_text))
    return hits


_COL_REF_RX = re.compile(r"^([A-Z]{1,3})\d+$")


def _col_letters_to_idx(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - 64)
    return idx - 1


def _xlsx_sheet_map(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Return [(sheet_name, zip_member_path), ...] from xl/workbook.xml + rels."""
    names = set(zf.namelist())
    if "xl/workbook.xml" not in names or "xl/_rels/workbook.xml.rels" not in names:
        return []
    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)
    wb_root = etree.fromstring(zf.read("xl/workbook.xml"), parser=parser)
    rels_root = etree.fromstring(zf.read("xl/_rels/workbook.xml.rels"), parser=parser)
    rid_to_target: dict[str, str] = {}
    for rel in rels_root:
        rid = rel.get("Id")
        target = rel.get("Target")
        if rid and target:
            t = target.lstrip("/")
            if not t.startswith("xl/"):
                t = "xl/" + t.lstrip("./")
            rid_to_target[rid] = t

    sheets: list[tuple[str, str]] = []
    for el in wb_root.iter():
        if not isinstance(el.tag, str) or etree.QName(el).localname != "sheet":
            continue
        sname = el.get("name") or ""
        rid = None
        for k, v in el.attrib.items():
            if k.endswith("}id") or k == "id":
                rid = v
                break
        if sname and rid and rid in rid_to_target:
            member = rid_to_target[rid]
            if member in names:
                sheets.append((sname, member))
    return sheets


def _load_shared_strings_fast(zf: zipfile.ZipFile) -> list[str] | None:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    info = zf.getinfo("xl/sharedStrings.xml")
    if info.file_size > MAX_SHARED_STRINGS_UNCOMPRESSED:
        return None
    ss: list[str] = []
    with zf.open("xl/sharedStrings.xml") as fh:
        for _, el in etree.iterparse(
            fh, events=("end",), tag="{*}si", resolve_entities=False, no_network=True
        ):
            ss.append("".join(el.itertext()))
            el.clear()
            parent = el.getparent()
            if parent is not None:
                while el.getprevious() is not None:
                    del parent[0]
    return ss


def _parse_ooxml_row(
    row_el: Any,
    shared_strings: list[str],
    max_col: int,
    formula_counts: list[int] | None = None,
) -> list[Any]:
    cells: list[Any] = []
    col_cursor = 0
    for c in row_el:
        if not isinstance(c.tag, str) or (not c.tag.endswith("}c") and c.tag != "c"):
            continue
        ref = c.get("r")
        if ref:
            m = _COL_REF_RX.match(ref)
            if m:
                col_idx = _col_letters_to_idx(m.group(1))
            else:
                col_idx = col_cursor
        else:
            col_idx = col_cursor
        col_cursor = col_idx + 1
        if col_idx >= max_col:
            break

        ctype = c.get("t")
        val: Any = None
        has_formula = False
        if ctype == "s":
            for ch in c:
                if not isinstance(ch.tag, str):
                    continue
                if ch.tag.endswith("}v") or ch.tag == "v":
                    if ch.text is not None:
                        try:
                            idx = int(ch.text)
                            if 0 <= idx < len(shared_strings):
                                val = shared_strings[idx]
                        except ValueError:
                            pass
                elif ch.tag.endswith("}f") or ch.tag == "f":
                    has_formula = True
        elif ctype == "inlineStr":
            val = "".join(c.itertext())
        elif ctype == "str":
            for ch in c:
                if not isinstance(ch.tag, str):
                    continue
                if ch.tag.endswith("}v") or ch.tag == "v":
                    val = ch.text or ""
                elif ch.tag.endswith("}f") or ch.tag == "f":
                    has_formula = True
        elif ctype == "b":
            for ch in c:
                if isinstance(ch.tag, str) and (ch.tag.endswith("}v") or ch.tag == "v"):
                    val = ch.text == "1"
                    break
        elif ctype == "e":
            val = None
        else:
            for ch in c:
                if not isinstance(ch.tag, str):
                    continue
                if ch.tag.endswith("}v") or ch.tag == "v":
                    if ch.text is not None:
                        val = ch.text
                elif ch.tag.endswith("}f") or ch.tag == "f":
                    has_formula = True

        if has_formula and formula_counts is not None:
            formula_counts[col_idx] += 1
        if val is not None:
            if col_idx >= len(cells):
                cells.extend([None] * (col_idx + 1 - len(cells)))
            cells[col_idx] = val
    return cells


def _top_rows_need_full_scan(top_rows: list[list[Any]], flags: dict[str, bool], sheet_name: str) -> dict[str, bool]:
    """Refine pre-screen flags on top_rows before streaming 25,000 rows."""
    if not any(flags.values()):
        return flags
    hdr_idx = _find_header_row(top_rows)
    if hdr_idx is None:
        return {k: False for k in flags}
    headers = [_clean_str(c) for c in top_rows[hdr_idx]]
    data_top = top_rows[hdr_idx + 1 :]

    # Refine sex flag: only keep True if headers encode sex OR XIST/Y genes appear in header/top_rows OR a Sex/Gender col exists
    if flags.get("sex"):
        cand_cols = [ci for ci, h in enumerate(headers) if h]
        has_sex_hdrs = len(_parse_sex_labels(headers, cand_cols, sheet_name)) >= 4
        has_sex_meta = any(re.fullmatch(r"(?:sex|gender)", _norm_header(h)) for h in headers)
        has_xist_hdr = any(_norm_gene_id(h) in _XIST_NAMES for h in headers)
        if not (has_sex_hdrs or has_sex_meta or has_xist_hdr):
            flags["sex"] = False

    # Refine clone flag: require >= 10 non-numeric identifier strings in col 0 / gene col in top rows
    if flags.get("clone"):
        if len(data_top) < 10:
            flags["clone"] = False
        else:
            gene_col = 0
            for idx, h in enumerate(headers):
                if _GENE_HEADER_RX.search(_norm_header(h)):
                    gene_col = idx
                    break
            gvals = [_clean_str(r[gene_col]) if gene_col < len(r) else "" for r in data_top]
            non_empty = [v for v in gvals if v]
            n_num = sum(1 for v in non_empty if _parse_float_and_ulp(v)[0] is not None)
            if len(non_empty) < 8 or (n_num / len(non_empty)) > 0.35:
                flags["clone"] = False
            else:
                # Must have >= 4 eligible non-excluded sample column headers
                n_elig = sum(
                    1
                    for ci, h in enumerate(headers)
                    if ci != gene_col and _norm_header(h) and not _CLONE_EXCLUDE_HEADER_RX.search(_norm_header(h))
                )
                if n_elig < 4:
                    flags["clone"] = False

    return flags


def _scan_xlsx(path: Path, context_text: str) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size > MAX_XLSX_BYTES:
        return []
    hits: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(path) as zf:
            sheets = _xlsx_sheet_map(zf)
            if not sheets:
                return []
            shared_strings = _load_shared_strings_fast(zf)
            if shared_strings is None:
                return []

            for sheet_name, member in sheets:
                top_rows: list[list[Any]] = []
                rows: list[list[Any]] = []
                flags: dict[str, bool] = {}
                exhausted = False
                empty_run = 0
                formula_counts = [0] * MAX_SHEET_COLS

                with zf.open(member) as fh:
                    ctx = etree.iterparse(
                        fh,
                        events=("end",),
                        tag="{*}row",
                        resolve_entities=False,
                        no_network=True,
                    )
                    row_count = 0
                    for _, row_el in ctx:
                        r = _parse_ooxml_row(row_el, shared_strings, MAX_SHEET_COLS, formula_counts)
                        row_el.clear()
                        parent = row_el.getparent()
                        if parent is not None:
                            while row_el.getprevious() is not None:
                                del parent[0]
                        if not r:
                            empty_run += 1
                            if empty_run >= MAX_EMPTY_ROW_RUN:
                                exhausted = True
                                break
                            continue
                        empty_run = 0
                        row_count += 1
                        if row_count <= HEADER_SCAN_ROWS + 25:
                            top_rows.append(r)
                            if row_count == HEADER_SCAN_ROWS + 25:
                                flags = _top_rows_need_full_scan(
                                    top_rows, _sheet_has_potential_signal(top_rows), sheet_name
                                )
                                if not any(flags.values()):
                                    break
                                rows = top_rows
                        else:
                            rows.append(r)
                            if row_count >= MAX_SHEET_ROWS:
                                break
                    else:
                        exhausted = True

                if not rows and top_rows and exhausted:
                    flags = _top_rows_need_full_scan(
                        top_rows, _sheet_has_potential_signal(top_rows), sheet_name
                    )
                    if any(flags.values()):
                        rows = top_rows

                if not rows or len(rows) < 4 or not any(flags.values()):
                    continue

                header_idx = _find_header_row(rows)
                if header_idx is None:
                    continue
                n_data_rows = max(1, len(rows) - header_idx - 1)
                formula_cols = {
                    ci for ci, cnt in enumerate(formula_counts) if cnt >= max(10, int(0.30 * n_data_rows))
                }
                for sub_rows, sub_fcols in _split_horizontal_blocks(rows, header_idx, formula_cols):
                    if flags.get("deg"):
                        hits.extend(_check_deg_table(sub_rows, header_idx, path.name, sheet_name))
                    if flags.get("gsea"):
                        hits.extend(_check_gsea_table(sub_rows, header_idx, path.name, sheet_name))
                    if flags.get("sex"):
                        hits.extend(_check_sex_gene_contradiction(sub_rows, header_idx, path.name, sheet_name))
                    if flags.get("clone"):
                        hits.extend(
                            _check_cloned_expression_samples(
                                sub_rows, header_idx, path.name, sheet_name, xlsx_path=path, formula_cols=sub_fcols
                            )
                        )
                    if flags.get("xenograft"):
                        hits.extend(_check_xenograft_table(sub_rows, header_idx, path.name, sheet_name, context_text))
                del rows
    except Exception:
        return hits
    return hits


def _scan_delimited(path: Path, context_text: str) -> list[dict[str, Any]]:
    try:
        rows, flags = _stream_delimited_rows(path)
    except Exception:
        return []
    if len(rows) < 4 or not any(flags.values()):
        return []
    header_idx = _find_header_row(rows)
    if header_idx is None:
        return []
    hits: list[dict[str, Any]] = []
    for sub_rows, _ in _split_horizontal_blocks(rows, header_idx):
        if flags.get("deg"):
            hits.extend(_check_deg_table(sub_rows, header_idx, path.name, path.stem))
        if flags.get("gsea"):
            hits.extend(_check_gsea_table(sub_rows, header_idx, path.name, path.stem))
        if flags.get("sex"):
            hits.extend(_check_sex_gene_contradiction(sub_rows, header_idx, path.name, path.stem))
        if flags.get("clone"):
            hits.extend(_check_cloned_expression_samples(sub_rows, header_idx, path.name, path.stem, xlsx_path=None))
        if flags.get("xenograft"):
            hits.extend(_check_xenograft_table(sub_rows, header_idx, path.name, path.stem, context_text))
    return hits


def scan_paper(
    files: Iterable[Path | str],
    *,
    xml: Path | str | Iterable[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Run all five v14 omics/DEG/GSEA/xenograft detectors on a paper's files.

    Parameters
    ----------
    files:
        Iterable of ``Path`` (or ``str``) paths to supplemental tables (``.xlsx``,
        ``.csv``, ``.tsv``) and optionally JATS XML files.
    xml:
        Optional path (or iterable of paths) to JATS XML file(s) for table extraction
        and document context.
    """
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

    # Extract article title/abstract context from XML if available
    context_parts: list[str] = []
    for xp in xml_paths:
        ctx = _extract_xml_context(xp)
        if ctx:
            context_parts.append(ctx)
    context_text = " ".join(context_parts)

    hits: list[dict[str, Any]] = []

    for fp in file_paths:
        ext = fp.suffix.lower()
        if ext == ".xlsx":
            hits.extend(_scan_xlsx(fp, context_text))
        elif ext in (".csv", ".tsv"):
            hits.extend(_scan_delimited(fp, context_text))

    for xp in xml_paths:
        for tbl in _extract_jats_tables(xml_path=xp):
            tbl_ctx = f"{tbl.get('caption', '')} {tbl.get('doc_context', '')} {context_text}"
            hits.extend(
                _scan_table_rows(
                    tbl["rows"],
                    file_name=xp.name,
                    sheet_name=tbl["name"],
                    context_text=tbl_ctx,
                    is_xml_table=True,
                )
            )

    return hits
