"""batch_v14 biomedical reagent forensics for JATS XML articles.

Offline, deterministic forensic checks covering three major biomedical blind spots:

1. ``mouse_wrong_gene_primer_or_shrna``:
   Audits printed mouse PCR primer pairs and knockdown oligos (shRNA / siRNA /
   sgRNA) in JATS XML against an official GENCODE Mouse transcript FASTA
   (``GRCm39``, e.g., ``gencode.vM36.transcripts.fa.gz``) configured via the
   ``GENCODE_MOUSE`` environment variable (gracefully skipped when unset).
   Enforces strict species context, Title-Case & ``m``-prefixed mouse gene
   symbol parsing, pseudogene-aware unique off-target resolution, genomic/ChIP
   exclusions, MGI/HGNC alias guards, and optional human GENCODE (``GENCODE``)
   cross-checking so dual-species papers never false-positive.

2. ``misidentified_cell_line_claim``:
   Production-hardened Cellosaurus / ICLAC misidentified cell-line detector.
   Flags research articles that experimentally use a universally misidentified
   cell line (no known authentic stock — e.g., BGC-823, SGC-7901, SMMC-7721,
   BEL-7402, QGY-7701, L-02/HL-7702, Chang Liver, Intestine 407, HEp-2, KB,
   WISH, ECV-304, MDA-MB-435, NCI-ADR-RES) under its false tissue/cancer
   attribution without disclosing cross-contamination or true origin anywhere
   in the article.

3. ``antibody_species_or_rrid_conflict``:
   Offline deterministic checks over JATS XML antibody / Key Resources Tables
   and Methods:
   - Duplicate ``RRID:AB_...`` assigned to two distinct target proteins.
   - Duplicate ``(vendor, catalog_number)`` assigned to two distinct target
     proteins in the same paper's antibody table (excluding secondary
     antibodies, isotype controls, epitope tags, antibody kits/samplers,
     isoforms/cleaved/phospho forms, and protein synonyms).
   - Placeholder / invalid ``RRID:AB_...`` tokens left in published text.
"""

from __future__ import annotations

import bisect
import gzip
import logging
import os
import re
import sys
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from lxml import etree

LOG = logging.getLogger(__name__)

MODULE = "reagent_bio_v14"

V14_RULES = {
    "mouse_wrong_gene_primer_or_shrna",
    "misidentified_cell_line_claim",
    "antibody_species_or_rrid_conflict",
}

XML_SUFFIXES = {".xml", ".nxml"}

DASH_TRANS = str.maketrans("‐‑‒–—−﹣－", "--------")
RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")

# ---------------------------------------------------------------------------
# Shared JATS XML extraction helpers
# ---------------------------------------------------------------------------


def _local(tag) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _norm_ws(text: str) -> str:
    return " ".join((text or "").replace("\u00a0", " ").split())


def _parse_xml_bytes(raw: bytes) -> etree._Element | None:
    if not raw:
        return None
    if raw[:2] == b"\x1f\x8b":
        try:
            raw = gzip.decompress(raw)
        except Exception:
            return None
    try:
        parser = etree.XMLParser(
            resolve_entities=False,
            no_network=True,
            recover=True,
            huge_tree=False,
        )
        return etree.fromstring(raw, parser=parser)
    except Exception:
        return None


@dataclass
class ParsedTable:
    index: int
    label: str
    caption: str
    headers: list[str]
    rows: list[list[str]]
    section_title: str = ""


@dataclass
class ParsedParagraph:
    text: str
    section_title: str = ""
    section_kind: str = ""  # abstract, intro, methods, results, discussion, other


@dataclass
class ParsedArticle:
    article_type: str
    title: str
    abstract: str
    is_retraction_or_correction: bool
    paragraphs: list[ParsedParagraph] = field(default_factory=list)
    tables: list[ParsedTable] = field(default_factory=list)
    full_body_text: str = ""


_METHODS_SEC_RX = re.compile(
    r"\b(?:materials?\s+and\s+methods?|methods?|experimental|procedures?|"
    r"cell\s+culture|cell\s+lines?|reagents?|antibodies|star\s+methods|"
    r"key\s+resources?|quantitative\s+(?:real[- ]?time\s+)?(?:rt[- ]?)?pcr)\b",
    re.IGNORECASE,
)
_INTRO_SEC_RX = re.compile(r"\b(?:introduction|background)\b", re.IGNORECASE)
_RESULTS_SEC_RX = re.compile(r"\b(?:results?|findings?)\b", re.IGNORECASE)
_DISC_SEC_RX = re.compile(
    r"\b(?:discussion|conclusions?|limitations?)\b", re.IGNORECASE
)
_NON_RESEARCH_TITLE_RX = re.compile(
    r"\b(?:erratum|corrigendum|correction|retraction|retracted|expression of concern|"
    r"editorial|commentary|letter to the editor|systematic review|meta[- ]?analysis|"
    r"study protocol|bibliometric)\b",
    re.IGNORECASE,
)


def _classify_section(title: str, sec_type: str) -> str:
    combined = f"{sec_type} {title}".strip()
    if not combined:
        return "other"
    if _METHODS_SEC_RX.search(combined):
        return "methods"
    if _RESULTS_SEC_RX.search(combined):
        return "results"
    if _DISC_SEC_RX.search(combined):
        return "discussion"
    if _INTRO_SEC_RX.search(combined):
        return "intro"
    return "other"


def _ancestor_section_info(el: etree._Element) -> tuple[str, str]:
    titles: list[str] = []
    sec_types: list[str] = []
    for anc in el.iterancestors():
        lname = _local(anc.tag)
        if lname == "sec":
            st = anc.get("sec-type") or ""
            if st:
                sec_types.append(st)
            t_el = anc.find("{*}title")
            if t_el is not None:
                t_txt = _norm_ws("".join(t_el.itertext()))
                if t_txt:
                    titles.append(t_txt)
        elif lname == "abstract":
            return "Abstract", "abstract"
    full_title = " / ".join(reversed(titles))
    sec_type = " ".join(reversed(sec_types))
    return full_title, _classify_section(full_title, sec_type)


def _parse_jats(raw: bytes) -> ParsedArticle | None:
    root = _parse_xml_bytes(raw)
    if root is None:
        return None
    article_type = (root.get("article-type") or "").strip().lower()
    title_el = root.find(".//{*}article-title")
    title = _norm_ws("".join(title_el.itertext())) if title_el is not None else ""
    abs_els = root.findall(".//{*}abstract")
    abstract = _norm_ws(" ".join("".join(a.itertext()) for a in abs_els))

    is_corr = article_type in {
        "correction",
        "erratum",
        "retraction",
        "addendum",
        "expression-of-concern",
    } or bool(_NON_RESEARCH_TITLE_RX.search(title))
    if not is_corr:
        for rel in root.iter("{*}related-article"):
            rtype = (rel.get("related-article-type") or "").lower()
            if any(k in rtype for k in ("retract", "correct", "errat")):
                is_corr = True
                break

    paragraphs: list[ParsedParagraph] = []
    tables: list[ParsedTable] = []

    if abstract:
        paragraphs.append(ParsedParagraph(text=abstract, section_title="Abstract", section_kind="abstract"))

    body = root.find(".//{*}body")
    search_root = body if body is not None else root

    # Extract paragraphs using C-level lxml tag filtering (skipping ref-list and nested paragraphs)
    body_chunks: list[str] = []
    for el in search_root.iter("{*}p"):
        if any(_local(a.tag) in {"ref-list", "table", "table-wrap", "p"} for a in el.iterancestors()):
            continue
        txt = _norm_ws("".join(el.itertext()))
        if not txt:
            continue
        sec_title, sec_kind = _ancestor_section_info(el)
        paragraphs.append(ParsedParagraph(text=txt, section_title=sec_title, section_kind=sec_kind))
        body_chunks.append(txt)

    # Extract tables using C-level lxml tag filtering
    seen_tables: set[int] = set()
    t_idx = 0
    for tw in root.iter("{*}table-wrap", "{*}table"):
        lname = _local(tw.tag)
        if any(_local(a.tag) == "ref-list" for a in tw.iterancestors()):
            continue
        if lname == "table" and id(tw) in seen_tables:
            continue
        if lname == "table-wrap":
            tbl_els = list(tw.iter("{*}table"))
            if not tbl_els:
                continue
            lbl_el = tw.find("{*}label")
            cap_el = tw.find("{*}caption")
            label = _norm_ws("".join(lbl_el.itertext())) if lbl_el is not None else ""
            caption = _norm_ws("".join(cap_el.itertext())) if cap_el is not None else ""
            sec_title, _ = _ancestor_section_info(tw)
        else:
            tbl_els = [tw]
            label = ""
            caption = ""
            sec_title, _ = _ancestor_section_info(tw)

        for tbl in tbl_els:
            if id(tbl) in seen_tables:
                continue
            seen_tables.add(id(tbl))
            headers: list[str] = []
            rows: list[list[str]] = []
            for tr in tbl.iter("{*}tr"):
                cells: list[str] = []
                is_header_row = True
                has_cell = False
                for cell in tr:
                    cl = _local(cell.tag)
                    if cl not in {"td", "th"}:
                        continue
                    has_cell = True
                    if cl == "td":
                        is_header_row = False
                    cells.append(_norm_ws("".join(cell.itertext())))
                if not has_cell:
                    continue
                in_thead = _local(tr.getparent().tag) == "thead" if tr.getparent() is not None else False
                if (in_thead or is_header_row) and not rows:
                    if not headers:
                        headers = cells
                    else:
                        # Merge multi-row headers carefully
                        if len(cells) == len(headers):
                            headers = [
                                f"{a} {b}".strip() if b and b != a else a
                                for a, b in zip(headers, cells)
                            ]
                        else:
                            headers = cells
                else:
                    rows.append(cells)
            if rows or headers:
                t_idx += 1
                tables.append(
                    ParsedTable(
                        index=t_idx,
                        label=label,
                        caption=caption,
                        headers=headers,
                        rows=rows,
                        section_title=sec_title,
                    )
                )
                body_chunks.append(caption)
                for r in rows:
                    body_chunks.append(" ".join(r))

    return ParsedArticle(
        article_type=article_type,
        title=title,
        abstract=abstract,
        is_retraction_or_correction=is_corr,
        paragraphs=paragraphs,
        tables=tables,
        full_body_text=" ".join(body_chunks),
    )


# ===========================================================================
# RULE 1: mouse_wrong_gene_primer_or_shrna
# ===========================================================================

_NT_WORD_RX = re.compile(r"(?<![A-Za-z0-9])[ACGTU]{18,80}(?![A-Za-z0-9])", re.IGNORECASE)
_NT_RUN_RX = re.compile(r"\b[ACGTU]{4,}\b", re.IGNORECASE)
_MOUSE_PAPER_RX = re.compile(
    r"\b(?:mouse|mice|murine|Mus\s+musculus|C57BL/?6[JN]?|BALB/?c|FVB/?N?|"
    r"129S\d?|NOD/?SCID|NSG|db/db|ob/ob|Apo[Ee]-/-|RAW\s*264\.7|3T3[- ]?L1|"
    r"NIH/?3T3|B16[- ]?F10|4T1|MC38|CT26|BV[- ]?2|C2C12|Neuro[- ]?2a|MEFs?|"
    r"BMDMs?|splenocytes?|bone\s+marrow[- ]derived)\b",
    re.IGNORECASE,
)
_NON_MOUSE_ROW_RX = re.compile(
    r"\b(?:human|homo\s+sapiens|hsa[-_]|rat\b|rattus|rno[-_]|zebrafish|danio|"
    r"drosophila|bovine|porcine|pig\b|rabbit|canine|dog\b|monkey|macaque|"
    r"yeast|saccharomyces|e\.?\s*coli|bacterial|virus|viral|sars[- ]?cov|"
    r"hiv|hbv|hcv|ebv|cmv|hsv|influenza|plasmodium|candida|arabidopsis|"
    r"plant|rice|maize|wheat|chicken|gallus|xenopus|caenorhabditis|c\.?\s*elegans)\b",
    re.IGNORECASE,
)
_MOUSE_LOCAL_RX = re.compile(
    r"\b(?:mouse|mice|murine|mus\s+musculus|mmu[-_])\b", re.IGNORECASE
)
_CONTROL_RX = re.compile(
    r"\b(?:(?:si|sh|sg)(?:rna)?[- ]?)?(?:nc|ntc|ctrl|control|neg\.?\s*ctrl|"
    r"scrambl(?:e|ed)|negative\s+control|non[- ]?targeting|mock|empty\s+vector|"
    r"luciferase|gfp|egfp|lacz|cre|neo|rtTA|cas9)\b|\b(?:sh|si)(?:nt|nc|scr)\b",
    re.IGNORECASE,
)
_KNOCKDOWN_TAG_RX = re.compile(
    r"(?:\b(?:si|sh|sg)(?:rna)?[-_ ]|\b(?:si|sh|sg)[A-Z][a-zA-Z0-9])",
)
_GENOMIC_CTX_RX = re.compile(
    r"\b(?:promoter|chip(?:[-_ ]?q?pcr)?|chromatin\s+immunoprecipitation|"
    r"binding\s+site|enhancer|mutagenesis|site[- ]?directed|quik?k?change|"
    r"genotyp(?:e|ing)|knockout\s+verification|flox(?:ed)?|loxp|cre[- ]?lox|"
    r"cloning|restriction|subclon|overexpression\s+construct|plasmid|"
    r"bisulfite|methylation[- ]specific|\bmsp\b|sequencing\s+primer|"
    r"sanger|3['’′]?-?race|5['’′]?-?race|intron(?:ic)?|genomic\s+dna|\bgdna\b|"
    r"exon\s*\d+|ex\.\s*\d+|crispr\s+edit|indel|t7e1|surveyor|amplicon\s+seq|"
    r"southern|northern|rip[- ]?q?pcr|clip[- ]?seq|cut&run|cut&tag|atac)\b",
    re.IGNORECASE,
)
_LOOP_RX = re.compile(
    r"CTCGAG|TTCAAGAGA|TCAAGAG|AAGTTCTCT|TCTCTTGAA|CTTCCTGTCAGA"
)
_PRIMER_PROSE_KW_RX = re.compile(
    r"\b(?:primer|forward|fwd|reverse|rev|sense|antisense|upstream|downstream|q?rt[- ]?pcr|qpcr)\b",
    re.IGNORECASE,
)
_TAIL_DTDT_RX = re.compile(r"([ACGTU]{16,})\s*d[Tt]\s*d[Tt]", re.IGNORECASE)

# Mouse gene symbol regex: matches Title-Case (Gapdh, Trp53, Il1b, Col1a1, H2-Ab1, mt-Co1),
# m-prefixed (mGapdh, m-Il6, m_Tnf), sh/si/sg-prefixed (shTrp53, si-Nlrp3), and ALL-CAPS (GAPDH, IL6).
_MOUSE_SYM_RX = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"(?:(?:sh|si|sg|mu|ms|m)[-_]?)?"
    r"(?:mt-[A-Z][a-z0-9]{1,8}|H2-[A-Z][a-z0-9]{1,6}|"
    r"[A-Z][a-z][A-Za-z0-9]{0,12}(?:-[A-Za-z0-9]{1,6})?|"
    r"[A-Z][A-Z0-9]{1,12}(?:-[A-Z0-9]{1,6})?)"
    r"(?![A-Za-z0-9])"
)
# Explicit common protein/cytokine/alias patterns before regular symbol parsing
_EXPLICIT_ALIAS_RX = re.compile(
    r"(?<![A-Za-z0-9])("
    r"(?:IL|Il)[- ]?1[βb]|(?:IL|Il)[- ]?1[αa]|(?:IL|Il)[- ]?\d{1,2}[ab]?|"
    r"(?:TNF|Tnf)[- ]?[αa]|(?:IFN|Ifn)[- ]?[γgαaβb]|(?:TGF|Tgf)[- ]?[βb][123]?|"
    r"(?:COX|Cox)[- ]?[12]|(?:HO|Ho)[- ]?1|(?:MCP|Mcp)[- ]?1|(?:MIP|Mip)[- ]?1[αaβb]|"
    r"(?:PD|Pd)[- ]?L1|(?:PD|Pd)[- ]?1|(?:ZO|Zo)[- ]?1|(?:PGC|Pgc)[- ]?1[αaβb]|"
    r"(?:HIF|Hif)[- ]?1[αa]|(?:PPAR|Ppar)[- ]?[αaγgδd]|(?:MMP|Mmp)[- ]?\d{1,2}|"
    r"(?:TIMP|Timp)[- ]?[1234]|(?:SIRT|Sirt)[- ]?[1-7]|(?:UCP|Ucp)[- ]?[123]|"
    r"(?:iNOS|INOS|eNOS|ENOS|nNOS|NNOS)|(?:β|Beta|beta)[- ]?actin|"
    r"(?:α|Alpha|alpha)[- ]?SMA|E[- ]?cadherin|N[- ]?cadherin|"
    r"(?:F4/80|CD11b|CD11c|CD31|LC3B?|p62|p53|p21|p16|Nrf2|Oct4|Drp1|Glut4|"
    r"Srebp[- ]?1c?|Acc1|Atgl|Bmal1|Grp78|Bip|Chop)"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Normalized alias -> canonical mouse GENCODE uppercase symbol (or set of equivalents)
_MOUSE_SYNONYM_MAP: dict[str, str] = {
    "IL-1Β": "IL1B",
    "IL-1B": "IL1B",
    "IL1Β": "IL1B",
    "IL-1Α": "IL1A",
    "IL-1A": "IL1A",
    "IL-6": "IL6",
    "IL-10": "IL10",
    "IL-4": "IL4",
    "IL-2": "IL2",
    "IL-17A": "IL17A",
    "IL-17": "IL17A",
    "IL-18": "IL18",
    "IL-23A": "IL23A",
    "IL-12B": "IL12B",
    "IL-12A": "IL12A",
    "IL-33": "IL33",
    "TNF-Α": "TNF",
    "TNF-A": "TNF",
    "TNFA": "TNF",
    "TNFΑ": "TNF",
    "IFN-Γ": "IFNG",
    "IFN-G": "IFNG",
    "IFNG": "IFNG",
    "IFN-Β": "IFNB1",
    "IFN-B": "IFNB1",
    "TGF-Β1": "TGFB1",
    "TGF-B1": "TGFB1",
    "TGF-Β": "TGFB1",
    "TGF-B": "TGFB1",
    "TGFB": "TGFB1",
    "COX-2": "PTGS2",
    "COX2": "PTGS2",
    "COX-1": "PTGS1",
    "COX1": "PTGS1",
    "HO-1": "HMOX1",
    "HO1": "HMOX1",
    "MCP-1": "CCL2",
    "MCP1": "CCL2",
    "MIP-1Α": "CCL3",
    "MIP-1A": "CCL3",
    "MIP-1Β": "CCL4",
    "MIP-1B": "CCL4",
    "RANTES": "CCL5",
    "KC": "CXCL1",
    "PD-L1": "CD274",
    "PDL1": "CD274",
    "PD-1": "PDCD1",
    "PD1": "PDCD1",
    "ZO-1": "TJP1",
    "ZO1": "TJP1",
    "PGC-1Α": "PPARGC1A",
    "PGC-1A": "PPARGC1A",
    "PGC1A": "PPARGC1A",
    "PGC-1": "PPARGC1A",
    "PGC-1Β": "PPARGC1B",
    "PGC-1B": "PPARGC1B",
    "HIF-1Α": "HIF1A",
    "HIF-1A": "HIF1A",
    "PPAR-Γ": "PPARG",
    "PPAR-G": "PPARG",
    "PPAR-Α": "PPARA",
    "PPAR-A": "PPARA",
    "PPAR-Δ": "PPARD",
    "PPAR-D": "PPARD",
    "MMP-9": "MMP9",
    "MMP-2": "MMP2",
    "MMP-3": "MMP3",
    "MMP-13": "MMP13",
    "TIMP-1": "TIMP1",
    "TIMP-2": "TIMP2",
    "SIRT-1": "SIRT1",
    "UCP-1": "UCP1",
    "UCP-2": "UCP2",
    "UCP-3": "UCP3",
    "INOS": "NOS2",
    "ENOS": "NOS3",
    "NNOS": "NOS1",
    "Β-ACTIN": "ACTB",
    "BETA-ACTIN": "ACTB",
    "B-ACTIN": "ACTB",
    "Α-SMA": "ACTA2",
    "ALPHA-SMA": "ACTA2",
    "A-SMA": "ACTA2",
    "E-CADHERIN": "CDH1",
    "N-CADHERIN": "CDH2",
    "F4/80": "ADGRE1",
    "CD11B": "ITGAM",
    "CD11C": "ITGAX",
    "CD31": "PECAM1",
    "LC3B": "MAP1LC3B",
    "LC3": "MAP1LC3B",
    "P62": "SQSTM1",
    "P53": "TRP53",
    "TP53": "TRP53",
    "P21": "CDKN1A",
    "P16": "CDKN2A",
    "NRF2": "NFE2L2",
    "OCT4": "POU5F1",
    "DRP1": "DNM1L",
    "DRP-1": "DNM1L",
    "GLUT4": "SLC2A4",
    "GLUT1": "SLC2A1",
    "SREBP-1C": "SREBF1",
    "SREBP1C": "SREBF1",
    "SREBP-1": "SREBF1",
    "SREBP1": "SREBF1",
    "ACC1": "ACACA",
    "ATGL": "PNPLA2",
    "HSL": "LIPE",
    "BMAL1": "BMAL1",
    "ARNTL": "BMAL1",
    "GRP78": "HSPA5",
    "BIP": "HSPA5",
    "CHOP": "DDIT3",
    "HRS": "HGS",
}

# Bidirectional equivalent symbol pairs (MGI aliases, mouse/human ortholog differences,
# old/new nomenclature — never flag a swap between any pair in this set!)
_ALIAS_GROUPS: list[set[str]] = [
    {"TRP53", "TP53", "P53"},
    {"BMAL1", "ARNTL"},
    {"ACAT1", "SOAT1"},
    {"LAT2", "SLC7A8"},
    {"PGC", "PPARGC1A", "PGC1A"},
    {"SRA1", "MSR1"},
    {"FAS", "FASN"},
    {"NAT1", "EIF4G2"},
    {"M6PR", "IGF2R"},
    {"PKD1", "PRKD1"},
    {"P21", "CDKN1A"},
    {"P16", "CDKN2A"},
    {"P62", "SQSTM1"},
    {"NRF2", "NFE2L2"},
    {"OCT4", "POU5F1"},
    {"DRP1", "DNM1L"},
    {"HO1", "HMOX1"},
    {"COX2", "PTGS2"},
    {"COX1", "PTGS1"},
    {"INOS", "NOS2"},
    {"ENOS", "NOS3"},
    {"NNOS", "NOS1"},
    {"MCP1", "CCL2"},
    {"MIP1A", "CCL3"},
    {"MIP1B", "CCL4"},
    {"RANTES", "CCL5"},
    {"PDL1", "CD274"},
    {"PD1", "PDCD1"},
    {"ZO1", "TJP1"},
    {"CD31", "PECAM1"},
    {"CD11B", "ITGAM"},
    {"CD11C", "ITGAX"},
    {"F480", "ADGRE1", "EMR1"},
    {"GRP78", "HSPA5", "BIP"},
    {"CHOP", "DDIT3"},
    {"LC3B", "MAP1LC3B", "MAP1LC3A"},
    {"ACC1", "ACACA"},
    {"ATGL", "PNPLA2"},
    {"HSL", "LIPE"},
    {"GLUT4", "SLC2A4"},
    {"GLUT1", "SLC2A1"},
    {"GLUT2", "SLC2A2"},
    {"SREBP1", "SREBF1"},
    {"SREBP2", "SREBF2"},
    {"CPLA2", "PLA2G4A"},
    {"TLR2", "CD282"},
    {"TLR4", "CD284"},
    {"CD68", "MACROSIALIN"},
    {"CD206", "MRC1"},
    {"CD86", "B7-2"},
    {"CD80", "B7-1"},
    {"CD163", "M130"},
    {"CD45", "PTPRC"},
    {"CD34", "MUCOSIALIN"},
    {"CD133", "PROM1"},
    {"CD44", "PGP1"},
    {"CD90", "THY1"},
    {"CD105", "ENG"},
    {"CD73", "NT5E"},
    {"CD39", "ENTPD1"},
    {"CD144", "CDH5"},
    {"CD326", "EPCAM"},
    {"CK19", "KRT19"},
    {"CK18", "KRT18"},
    {"CK8", "KRT8"},
    {"SMA", "ACTA2"},
    {"ASMA", "ACTA2"},
    {"GFAP", "GFAP"},
    {"IBA1", "AIF1"},
    {"NEUN", "RBFOX3"},
    {"MAP2", "MTAP2"},
    {"TUJ1", "TUBB3"},
    {"KI67", "MKI67"},
    {"PCNA", "PCNA"},
    {"ERK1", "MAPK3"},
    {"ERK2", "MAPK1"},
    {"P38", "MAPK14"},
    {"JNK1", "MAPK8"},
    {"JNK2", "MAPK9"},
    {"P65", "RELA"},
    {"IKBA", "NFKBIA"},
    {"AMPK", "PRKAA1", "PRKAA2"},
    {"AMPKA1", "PRKAA1"},
    {"AMPKA2", "PRKAA2"},
    {"MTOR", "FRAP1"},
    {"P70S6K", "RPS6KB1"},
    {"S6K1", "RPS6KB1"},
    {"4EBP1", "EIF4EBP1"},
    {"GSK3B", "GSK3B"},
    {"CATENIN", "CTNNB1"},
    {"BCATENIN", "CTNNB1"},
    {"CYCLIND1", "CCND1"},
    {"CYCLINE1", "CCNE1"},
    {"CYCLINA2", "CCNA2"},
    {"CYCLINB1", "CCNB1"},
    {"RB", "RB1"},
    {"VEGF", "VEGFA"},
    {"FGF2", "BFGF"},
    {"EGF", "EGF"},
    {"PDGFB", "PDGFB"},
    {"CXCR4", "CD184"},
    {"CCR2", "CD192"},
    {"SDF1", "CXCL12"},
    {"IP10", "CXCL10"},
    {"MIG", "CXCL9"},
    {"IL8", "CXCL8"},
    {"MIP2", "CXCL2"},
    {"GCSF", "CSF3"},
    {"GMCSF", "CSF2"},
    {"MCSF", "CSF1"},
    {"RANKL", "TNFSF11"},
    {"OPG", "TNFRSF11B"},
    {"TRAIL", "TNFSF10"},
    {"FASL", "FASLG"},
    {"CD40L", "CD40LG"},
    {"BAFF", "TNFSF13B"},
    {"APRIL", "TNFSF13"},
    {"OX40", "TNFRSF4"},
    {"41BB", "TNFRSF9"},
    {"GITR", "TNFRSF18"},
    {"CTLA4", "CD152"},
    {"TIM3", "HAVCR2"},
    {"LAG3", "CD223"},
    {"TIGIT", "VSIG9"},
    {"B7H3", "CD276"},
    {"VISTA", "VSIR"},
    {"STING", "STING1", "TMEM173"},
    {"CGAS", "CGAS", "MB21D1"},
    {"MAVS", "IPS1", "VISA"},
    {"TBK1", "NAK"},
    {"ASC", "PYCARD"},
    {"NALP3", "NLRP3"},
    {"NLRP3", "CIAS1"},
    {"GSDMD", "DFNA5L"},
    {"GSDME", "DFNA5"},
    {"RIPK1", "RIP1"},
    {"RIPK3", "RIP3"},
    {"MLKL", "MLKL"},
    {"GPX4", "PHGPX"},
    {"XCT", "SLC7A11"},
    {"ACSL4", "FACL4"},
    {"TFR1", "TFRC"},
    {"FPN1", "SLC40A1"},
    {"DMT1", "SLC11A2"},
    {"HAMP", "HAMP1", "HAMP2"},
    {"HMGCR", "HMGCR"},
    {"SREBP", "SREBF1", "SREBF2"},
    {"ABCA1", "ABC1"},
    {"SCARB1", "SRB1"},
    {"LDLR", "LDLR"},
    {"PCSK9", "NARC1"},
    {"CYP7A1", "CYP7A1"},
    {"FXR", "NR1H4"},
    {"LXRA", "NR1H3"},
    {"LXRB", "NR1H2"},
    {"PXR", "NR1I2"},
    {"CAR", "NR1I3"},
    {"SHP", "NR0B2"},
    {"GR", "NR3C1"},
    {"MR", "NR3C2"},
    {"ERA", "ESR1"},
    {"ERB", "ESR2"},
    {"AR", "AR"},
    {"PR", "PGR"},
    {"VDR", "VDR"},
    {"AHR", "AHR"},
    {"HNF4A", "TCF14"},
    {"FOXO1", "FKHR"},
    {"FOXO3", "FOXO3A", "FKHRL1"},
    {"FOXA2", "HNF3B"},
    {"PDX1", "IPF1"},
    {"MAFA", "RIPE3B1"},
    {"INS1", "INS2", "INS"},
    {"GCG", "GLUCAGON"},
    {"GLP1R", "GLP1R"},
    {"ADIPONECTIN", "ADIPOQ"},
    {"LEPTIN", "LEP"},
    {"RESISTIN", "RETN"},
    {"PEPCK", "PCK1"},
    {"G6PASE", "G6PC", "G6PC1"},
    {"GCK", "HK4"},
    {"CPT1", "CPT1A", "CPT1B"},
    {"MCAD", "ACADM"},
    {"LCAD", "ACADL"},
    {"VLAD", "ACADVL"},
    {"AOX", "ACOX1"},
    {"SCD1", "SCD1", "SCD"},
    {"DGAT1", "DGAT1"},
    {"DGAT2", "DGAT2"},
    {"PLIN1", "PERILIPIN"},
    {"PLIN2", "ADRP", "ADFP"},
    {"FABP4", "AP2"},
    {"CD36", "FAT"},
    {"PRDM16", "MEL1"},
    {"CIDEA", "CIDEA"},
    {"DIO2", "D2"},
    {"ELOVL3", "CIG30"},
    {"COX7A1", "COX7A1"},
    {"COX8B", "COX8B"},
    {"CYTC", "CYCS"},
    {"TFAM", "MTTFA"},
    {"NRF1", "NRF1"},
    {"OPA1", "OPA1"},
    {"MFN1", "MFN1"},
    {"MFN2", "MFN2"},
    {"FIS1", "FIS1"},
    {"PINK1", "PINK1"},
    {"PARKIN", "PRKN", "PARK2"},
    {"BECLIN1", "BECN1"},
    {"ATG5", "APG5L"},
    {"ATG7", "APG7L"},
    {"ULK1", "ATG1"},
    {"LAMP1", "CD107A"},
    {"LAMP2", "CD107B"},
    {"TFEB", "TFEB"},
    {"COL1", "COL1A1", "COL1A2"},
    {"COL3", "COL3A1"},
    {"COL4", "COL4A1", "COL4A2"},
    {"FN", "FN1"},
    {"OPN", "SPP1"},
    {"BSP", "IBSP"},
    {"OCN", "BGLAP", "BGLAP2"},
    {"ALP", "ALPL"},
    {"RUNX2", "CBFA1"},
    {"OSX", "SP7"},
    {"SOX9", "SOX9"},
    {"ACAN", "AGC1"},
    {"COL2", "COL2A1"},
    {"COL10", "COL10A1"},
    {"MYOD", "MYOD1"},
    {"MYOG", "MYOG"},
    {"PAX7", "PAX7"},
    {"MYH1", "MYHC"},
    {"MYH2", "MYHC"},
    {"MYH4", "MYHC"},
    {"MYH7", "BMHC"},
    {"ANP", "NPPA"},
    {"BNP", "NPPB"},
    {"SERCA2A", "ATP2A2"},
    {"RYR2", "RYR2"},
    {"PLN", "PLB"},
    {"CX43", "GJA1"},
    {"TRPC6", "TRPC6"},
    {"PIEZO1", "FAM38A"},
    {"TRPV1", "VR1"},
    {"TRPV4", "VROAC"},
    {"BDNF", "BDNF"},
    {"NGF", "NGF"},
    {"GDNF", "GDNF"},
    {"SYP", "SYNAPTOPHYSIN"},
    {"PSD95", "DLG4"},
    {"SNAP25", "SNAP25"},
    {"TH", "TYH"},
    {"DAT", "SLC6A3"},
    {"SERT", "SLC6A4"},
    {"CHAT", "CHAT"},
    {"GAD67", "GAD1"},
    {"GAD65", "GAD2"},
    {"VGLUT1", "SLC17A7"},
    {"VGLUT2", "SLC17A6"},
    {"VGAT", "SLC32A1"},
    {"MBP", "MBP"},
    {"PLP1", "PLP"},
    {"MOG", "MOG"},
    {"OLIG2", "OLIG2"},
    {"SOX10", "SOX10"},
    {"NG2", "CSPG4"},
    {"PDGFRA", "CD140A"},
    {"PDGFRB", "CD140B"},
    {"AQP4", "AQP4"},
    {"TREM2", "TREM2"},
    {"TMEM119", "TMEM119"},
    {"P2RY12", "P2Y12"},
    {"CX3CR1", "CX3CR1"},
    {"SALL1", "SALL1"},
    {"HEX", "HEXB"},
    {"A20", "TNFAIP3"},
    {"SOCS1", "JAB"},
    {"SOCS3", "CIS3"},
    {"IRF3", "IRF3"},
    {"IRF7", "IRF7"},
    {"STAT1", "STAT1"},
    {"STAT3", "STAT3"},
    {"STAT6", "STAT6"},
    {"GATA3", "GATA3"},
    {"TBET", "TBX21"},
    {"RORGT", "RORC"},
    {"FOXP3", "SCURFIN"},
    {"BCL6", "BCL6"},
    {"BLIMP1", "PRDM1"},
    {"TCF1", "TCF7"},
    {"EOMES", "TBR2"},
    {"GRANZYMEB", "GZMB"},
    {"PERFORIN", "PRF1"},
    {"36B4", "RPLP0"},
    {"RPLP0", "36B4", "ARBP"},
    {"HPRT", "HPRT1"},
    {"B2M", "B2M"},
    {"PPIA", "CYPA", "CYCLOPHILINA"},
    {"PPIB", "CYPB", "CYCLOPHILINB"},
    {"TBP", "TBP"},
    {"TUBA1A", "TUBA1B", "TUBA1C"},
    {"TUBB", "TUBB5"},
    {"RPL13A", "RPL13A"},
    {"RPS18", "RPS18"},
    {"GAPDH", "GAPD"},
    {"ACTB", "BACTIN"},
    {"HGS", "HRS"},
    {"MT-CO1", "COX1", "CO1"},
    {"MT-CO2", "COX2", "CO2"},
    {"MT-CO3", "COX3", "CO3"},
    {"MT-CYTB", "CYTB"},
    {"MT-ND1", "ND1"},
    {"MT-ND2", "ND2"},
    {"MT-ND4", "ND4"},
    {"MT-ATP6", "ATP6"},
    {"MT-ATP8", "ATP8"},
    {"H2-AB1", "MHCII", "I-AB"},
    {"H2-AA", "MHCII"},
    {"H2-K1", "MHCI"},
    {"H2-D1", "MHCI"},
    {"CCL2", "MCP1", "JE"},
    {"CXCL1", "KC", "GROA"},
    {"CXCL2", "MIP2", "MIP2A"},
    {"CXCL15", "LUNGKINE"},
    {"LGALS3", "MAC2", "GAL3"},
    {"CHIL3", "YM1", "CHI3L3"},
    {"RETNLB", "FIZZ2"},
    {"RETNLG", "FIZZ1", "RETNLA"},
    {"RETNLA", "FIZZ1", "HIMF"},
    {"NOS2", "INOS"},
    {"ARG1", "ARGINASE1"},
    {"KLF4", "GKLF"},
    {"ZEB1", "TCF8"},
    {"ZEB2", "SIP1"},
    {"SNAI1", "SNAIL", "SNAIL1"},
    {"SNAI2", "SLUG", "SNAIL2"},
    {"TWIST1", "TWIST"},
    {"CDH1", "ECAD", "ECADHERIN"},
    {"CDH2", "NCAD", "NCADHERIN"},
    {"VIM", "VIMENTIN"},
    {"ITGB1", "CD29"},
    {"ITGAV", "CD51"},
    {"ITGA5", "CD49E"},
    {"ICAM1", "CD54"},
    {"VCAM1", "CD106"},
    {"SELE", "ESELECTIN", "CD62E"},
    {"SELP", "PSELECTIN", "CD62P"},
    {"SELL", "LSELECTIN", "CD62L"},
    {"VWF", "FACTORVIII"},
    {"F3", "TF", "TISSUEFACTOR"},
    {"SERPINE1", "PAI1"},
    {"PLAT", "TPA"},
    {"PLAU", "UPA"},
    {"PLAUR", "UPAR"},
    {"MMP1", "MMP1A", "MMP1B"},
    {"KRT5", "CK5"},
    {"KRT14", "CK14"},
    {"KRT1", "CK1"},
    {"KRT10", "CK10"},
    {"LOR", "LORICRIN"},
    {"FLG", "FILAGGRIN"},
    {"IVL", "INVOLUCRIN"},
    {"MUC2", "MUC2"},
    {"OCLN", "OCCLUDIN"},
    {"CLDN1", "CLAUDIN1"},
    {"CLDN4", "CLAUDIN4"},
    {"LGR5", "GPR49"},
    {"BMI1", "BMI1"},
    {"OLFM4", "OLFM4"},
    {"ASCL2", "ASCL2"},
    {"ATOH1", "MATH1"},
    {"HES1", "HES1"},
    {"DLL1", "DLL1"},
    {"DLL4", "DLL4"},
    {"JAG1", "JAG1"},
    {"NOTCH1", "NOTCH1"},
    {"SHH", "SHH"},
    {"PTCH1", "PTCH"},
    {"SMO", "SMO"},
    {"GLI1", "GLI1"},
    {"WNT3A", "WNT3A"},
    {"AXIN2", "CONDUCTIN"},
    {"LEF1", "LEF1"},
    {"TCF4", "TCF7L2"},
    {"YAP", "YAP1"},
    {"TAZ", "WWTR1"},
    {"CTGF", "CCN2"},
    {"CYR61", "CCN1"},
    {"ANKRD1", "CARP"},
    {"LATS1", "LATS1"},
    {"LATS2", "LATS2"},
    {"MST1", "STK4"},
    {"MST2", "STK3"},
    {"NCOA4", "ARA70"},
    {"FTH1", "FERRITIN"},
    {"FTL1", "FTL"},
    {"HMOX1", "HO1"},
    {"NQO1", "DTDIAPHORASE"},
    {"GCLC", "GLCLC"},
    {"GCLM", "GLCLM"},
    {"SOD1", "CUSOD"},
    {"SOD2", "MNSOD"},
    {"CAT", "CATALASE"},
    {"KEAP1", "INRF2"},
    {"XBP1", "XBP1S", "XBP1U"},
    {"ATF4", "CREB2"},
    {"ATF6", "ATF6A"},
    {"ERN1", "IRE1", "IRE1A"},
    {"EIF2AK3", "PERK"},
    {"PPP1R15A", "GADD34"},
    {"DNAJB9", "ERDJ4"},
    {"PDIA4", "ERP72"},
    {"CALR", "CALRETICULIN"},
    {"CANX", "CALNEXIN"},
    {"HSP90AA1", "HSP90"},
    {"HSPA1A", "HSPA1B", "HSP70"},
    {"HSPB1", "HSP27", "HSP25"},
    {"HSPD1", "HSP60"},
    {"SIRT1", "SIR2"},
    {"NAMPT", "VISFATIN", "PBEF"},
    {"CD38", "CD38"},
    {"PARP1", "PARP"},
    {"BRCA1", "BRCA1"},
    {"BRCA2", "BRCA2"},
    {"ATM", "ATM"},
    {"ATR", "ATR"},
    {"CHEK1", "CHK1"},
    {"CHEK2", "CHK2"},
    {"H2AX", "H2AFX"},
    {"RAD51", "RAD51"},
    {"BAX", "BAX"},
    {"BAK1", "BAK"},
    {"BCL2", "BCL2"},
    {"BCL2L1", "BCLXL", "BCL-XL"},
    {"MCL1", "MCL1"},
    {"BCL2L11", "BIM"},
    {"BBC3", "PUMA"},
    {"PMAIP1", "NOXA"},
    {"BID", "BID"},
    {"BAD", "BAD"},
    {"CASP3", "CASPASE3"},
    {"CASP8", "CASPASE8"},
    {"CASP9", "CASPASE9"},
    {"CASP1", "CASPASE1"},
    {"CASP11", "CASP4"},
    {"XIAP", "BIRC4"},
    {"BIRC5", "SURVIVIN"},
    {"CIAP1", "BIRC2"},
    {"CIAP2", "BIRC3"},
    {"SMAC", "DIABLO"},
    {"APAF1", "APAF1"},
    {"AIF", "AIFM1"},
]

_ALIAS_LOOKUP: dict[str, set[str]] = defaultdict(set)
for _grp in _ALIAS_GROUPS:
    for _g in _grp:
        _ALIAS_LOOKUP[_g].update(_grp)


def _are_aliases(a: str, b: str) -> bool:
    ua = a.upper().replace("-", "")
    ub = b.upper().replace("-", "")
    if ua == ub or a.upper() == b.upper():
        return True
    if b.upper() in _ALIAS_LOOKUP.get(a.upper(), ()):
        return True
    if ub in _ALIAS_LOOKUP.get(ua, ()):
        return True
    # Mouse-human orthologs: Trp53 <-> Tp53, H2-* etc.
    if {ua, ub} == {"TRP53", "TP53"}:
        return True
    return False


# Common English / lab / XML words that collide with 2-5 letter mouse gene symbols
_SYMBOL_STOPWORDS: set[str] = {
    "THE", "AND", "FOR", "NOT", "ARE", "WAS", "WERE", "WITH", "FROM", "THAT", "THIS",
    "HAVE", "HAS", "HAD", "CAN", "MAY", "ALL", "ONE", "TWO", "TEN", "SIX", "SET",
    "END", "TOP", "RUN", "AGE", "DAY", "SEX", "ARM", "USE", "PER", "VIA", "OUT",
    "OFF", "NEW", "OLD", "LOW", "HIGH", "MAX", "MIN", "MIX", "ADD", "CUT", "MAP",
    "BIT", "CAP", "TAG", "SEQ", "REF", "KIT", "CAT", "BAD", "GAS", "FAT", "YES",
    "NET", "RAW", "RED", "LOG", "LOT", "KEY", "LAB", "ROW", "BOX", "BAR", "FIT",
    "HIT", "HOT", "ICE", "ILL", "ION", "JAR", "JOB", "LED", "LEG", "LET", "LIP",
    "MAN", "MAT", "MEN", "MID", "ODD", "OPT", "OUR", "OWN", "PAD", "PAN", "PAR",
    "PAT", "PAY", "PEG", "PEN", "PET", "PIG", "PIN", "PIT", "POD", "POP", "POT",
    "PRE", "PRO", "PUB", "PUT", "RAN", "REP", "RIB", "RID", "RIG", "RIM", "ROD",
    "RUB", "SAD", "SAT", "SAW", "SAY", "SEA", "SEE", "SHE", "SHY", "SIN", "SIP",
    "SIT", "SKY", "SON", "SUM", "SUN", "TAB", "TAP", "TAX", "TEA", "TIE", "TIN",
    "TIP", "TOO", "TRY", "TUB", "VAN", "WAR", "WAY", "WEB", "WET", "WHO", "WHY",
    "WIN", "WIT", "WON", "YET", "YOU", "ACT", "AIM", "ART", "BIG", "BUT", "CAR",
    "DID", "DOC", "EAR", "EAT", "EGG", "FAR", "FEW", "FLY", "FUN", "GET", "GOT",
    "HAT", "HER", "HIM", "HIS", "HOW", "INK", "ITS", "KID", "LAP", "LAW", "LAY",
    "LID", "LIE", "NOW", "RNA", "DNA", "PCR", "QPCR", "RTPCR", "RT-PCR", "MRNA",
    "CDNA", "GDNA", "SIRNA", "SHRNA", "SGRNA", "GRNA", "MIRNA", "LNCRNA", "RRNA",
    "TRNA", "FWD", "REV", "FW", "RV", "FP", "RP", "NC", "NT", "NTC", "CTRL", "CTR",
    "WT", "KO", "KD", "OE", "KI", "HET", "HOM", "GFP", "EGFP", "YFP", "CFP", "RFP",
    "LUC", "CRE", "NEO", "LACZ", "DAPI", "PBS", "FBS", "BSA", "DMSO", "DMEM", "RPMI",
    "EDTA", "SDS", "PAGE", "PVDF", "TBST", "PBST", "SYBR", "TAQ", "CHIP", "QRT",
    "MOUSE", "MICE", "MURINE", "HUMAN", "RAT", "GENE", "GENES", "PRIMER", "PRIMERS",
    "FORWARD", "REVERSE", "SENSE", "ANTISENSE", "TARGET", "SEQUENCE", "SEQUENCES",
    "NAME", "NAMES", "SYMBOL", "TABLE", "SIZE", "LENGTH", "PRODUCT", "AMPLICON",
    "SPECIES", "TYPE", "GROUP", "CONTROL", "MOCK", "VECTOR", "EMPTY", "SCRAMBLE",
    "SCRAMBLED", "NEGATIVE", "POSITIVE", "TOTAL", "REAL", "TIME", "DATA", "CELL",
    "CELLS", "LINE", "LINES", "TISSUE", "LIVER", "BRAIN", "LUNG", "HEART", "KIDNEY",
    "SPLEEN", "COLON", "BLOOD", "BONE", "SKIN", "MUSCLE", "TUMOR", "CANCER", "NORMAL",
    "WILD", "MUTANT", "CLONE", "ASSAY", "CYCLE", "RATIO", "LEVEL", "FACTOR", "PROTEIN",
    "ALPHA", "BETA", "GAMMA", "DELTA", "KAPPA", "LAMBDA", "SIGMA", "OMEGA", "ID",
    "NO", "NUM", "GC", "TM", "BP", "KB", "MB", "NG", "UG", "MG", "ML", "UL", "MM",
    "UM", "NM", "PM", "HR", "HRS", "SEC", "WK", "MO", "YR", "SD", "SE", "SEM", "CI",
    "OR", "RR", "P", "F", "R", "S", "A", "B", "C", "D", "E", "G", "H", "I", "J", "K",
    "L", "M", "N", "O", "Q", "T", "U", "V", "W", "X", "Y", "Z", "U6", "18S", "28S",
    "5S", "5.8S", "M13", "T7", "SP6", "CMV", "SV40", "PGK", "EF1A", "CAG", "ROSA26",
    "PLKO", "PGL3", "PCDNA", "PRIMER3", "BLAST", "NCBI", "MGI", "ENSEMBL", "REFSEQ",
    "GENBANK", "ACCESSION", "NOTE", "NOTES", "SOURCE", "VENDOR", "CATALOG", "BRAND",
    "F1", "F2", "F3", "F4", "F5", "R1", "R2", "R3", "R4", "R5", "P1", "P2", "P3",
    "S1", "S2", "S3", "S4", "T1", "T2", "T3", "M1", "M2", "M3", "G1", "G2", "G3",
    "HP", "CP", "RPE", "AGA", "HC1", "HC4", "HC8",
    # Extra ambiguous short English/lab words that are also mouse genes
    "MET", "SRC", "RET", "YES", "JUN", "FOS", "MYC", "MAX", "BOK", "BID", "BIK",
    "BIM", "CAT", "SAT", "TAT", "MAT", "FAT", "GAS", "WAS", "HAS", "RAN", "MAN",
    "PAN", "FAN", "CAN", "VAN", "BAN", "TAN", "DAN", "GAN", "HAN", "JAN", "KAN",
    "LAN", "NAN", "SAN", "WAN", "YAN", "ZAN", "ACE", "AGE", "AID", "AIR", "ALE",
    "ALL", "AMP", "APE", "APT", "ARC", "ARE", "ARK", "ARM", "ART", "ASH", "ASK",
    "ATE", "AWE", "AXE", "AYE", "BAD", "BAG", "BAH", "BAM", "BAR", "BAT", "BAY",
    "BED", "BEE", "BEG", "BET", "BIB", "BIG", "BIN", "BIO", "BIT", "BOA", "BOB",
    "BOD", "BOG", "BOO", "BOP", "BOW", "BOX", "BOY", "BRA", "BUD", "BUG", "BUM",
    "BUN", "BUS", "BUT", "BUY", "BYE", "CAB", "CAD", "CAM", "CAP", "CAR", "CAW",
    "COB", "COD", "COG", "COL", "CON", "COO", "COP", "COT", "COW", "COX", "COY",
    "CRY", "CUB", "CUD", "CUE", "CUP", "CUR", "CUT", "DAB", "DAD", "DAG", "DAM",
    "DAP", "DAY", "DEB", "DEN", "DEW", "DIB", "DID", "DIE", "DIG", "DIM", "DIN",
    "DIP", "DOC", "DOE", "DOG", "DON", "DOT", "DRY", "DUB", "DUD", "DUE", "DUG",
    "DUN", "DUO", "DYE", "EAR", "EAT", "EBB", "ECU", "EEL", "EGG", "EGO", "EKE",
    "ELD", "ELF", "ELK", "ELM", "EMU", "END", "ENG", "ENS", "EON", "ERA", "ERE",
    "ERG", "ERR", "ETA", "EVE", "EWE", "EYE", "FAB", "FAD", "FAG", "FAR", "FAX",
    "FAY", "FED", "FEE", "FEH", "FEM", "FEN", "FER", "FES", "FET", "FEU", "FEW",
    "FEY", "FEZ", "FIB", "FID", "FIE", "FIG", "FIL", "FIN", "FIR", "FIT", "FIX",
    "FIZ", "FLU", "FLY", "FOB", "FOE", "FOG", "FOH", "FON", "FOP", "FOR", "FOU",
    "FOX", "FOY", "FRO", "FRY", "FUB", "FUD", "FUG", "FUN", "FUR", "GAB", "GAD",
    "GAE", "GAG", "GAL", "GAM", "GAP", "GAR", "GAT", "GAY", "GED", "GEE", "GEL",
    "GEM", "GEN", "GET", "GEY", "GHI", "GIB", "GID", "GIE", "GIG", "GIN", "GIP",
    "GIT", "GNU", "GOA", "GOB", "GOD", "GOO", "GOR", "GOS", "GOT", "GOX", "GOY",
    "GUL", "GUM", "GUN", "GUT", "GUV", "GUY", "GYM", "GYP", "HAD", "HAE", "HAG",
    "HAH", "HAJ", "HAM", "HAO", "HAP", "HAT", "HAW", "HAY", "HEH", "HEM", "HEN",
    "HEP", "HER", "HES", "HET", "HEW", "HEX", "HEY", "HIC", "HID", "HIE", "HIM",
    "HIN", "HIP", "HIS", "HIT", "HMM", "HOB", "HOD", "HOE", "HOG", "HON", "HOP",
    "HOT", "HOW", "HOY", "HUB", "HUE", "HUG", "HUH", "HUM", "HUN", "HUP", "HUT",
    "HYP", "ICE", "ICH", "ICK", "ICY", "IDS", "IFF", "IFS", "IGG", "ILK", "ILL",
    "IMP", "INK", "INN", "INS", "ION", "IRE", "IRK", "ISM", "ITS", "IVY", "JAB",
    "JAG", "JAM", "JAR", "JAW", "JAY", "JEE", "JET", "JEU", "JEW", "JIB", "JIG",
    "JIN", "JOB", "JOE", "JOG", "JOT", "JOW", "JOY", "JUG", "JUS", "JUT", "KAB",
    "KAE", "KAF", "KAS", "KAT", "KAY", "KEA", "KEF", "KEG", "KEN", "KEP", "KEX",
    "KEY", "KHI", "KID", "KIF", "KIN", "KIP", "KIR", "KIS", "KIT", "KOA", "KOB",
    "KOI", "KOP", "KOR", "KOS", "KUE", "KYE", "LAB", "LAC", "LAD", "LAG", "LAM",
    "LAP", "LAR", "LAS", "LAT", "LAV", "LAW", "LAX", "LAY", "LEA", "LED", "LEE",
    "LEG", "LEI", "LEK", "LET", "LEU", "LEV", "LEX", "LEY", "LEZ", "LIB", "LID",
    "LIE", "LIN", "LIP", "LIS", "LIT", "LOB", "LOG", "LOO", "LOP", "LOT", "LOW",
    "LOX", "LUG", "LUM", "LUV", "LUX", "LYE", "MAC", "MAD", "MAE", "MAG", "MAR",
    "MAS", "MAW", "MAY", "MED", "MEG", "MEL", "MEM", "MEN", "MEW", "MHO", "MIB",
    "MIC", "MID", "MIG", "MIL", "MIM", "MIR", "MIS", "MIX", "MOA", "MOB", "MOC",
    "MOD", "MOG", "MOL", "MOM", "MON", "MOO", "MOP", "MOR", "MOS", "MOT", "MOW",
    "MUD", "MUG", "MUM", "MUN", "MUS", "MUT", "MYC", "NAB", "NAE", "NAG", "NAH",
    "NAM", "NAP", "NAW", "NAY", "NEB", "NEE", "NET", "NEW", "NIB", "NIL", "NIM",
    "NIP", "NIT", "NIX", "NOB", "NOD", "NOG", "NOH", "NOM", "NOO", "NOR", "NOS",
    "NOT", "NOW", "NTH", "NUB", "NUN", "NUS", "NUT", "OAF", "OAK", "OAR", "OAT",
    "OBA", "OBE", "OBI", "OCA", "ODA", "ODD", "ODE", "ODS", "OES", "OFF", "OFT",
    "OHM", "OHO", "OHS", "OIL", "OKA", "OKE", "OLD", "OLE", "OMS", "ONE", "ONO",
    "ONS", "OOH", "OOT", "OPE", "OPS", "OPT", "ORA", "ORB", "ORC", "ORE", "ORS",
    "ORT", "OSE", "OUD", "OUR", "OUT", "OVA", "OWE", "OWL", "OWN", "OXO", "OXY",
    "PAC", "PAD", "PAH", "PAL", "PAM", "PAP", "PAR", "PAS", "PAT", "PAW", "PAX",
    "PAY", "PEA", "PEC", "PED", "PEE", "PEG", "PEH", "PEN", "PEP", "PER", "PES",
    "PET", "PEW", "PHI", "PHT", "PIA", "PIC", "PIE", "PIG", "PIN", "PIP", "PIS",
    "PIT", "PIU", "PIX", "PLY", "POD", "POH", "POI", "POL", "POM", "POO", "POP",
    "POT", "POW", "POX", "PRO", "PRY", "PSI", "PUB", "PUD", "PUG", "PUL", "PUN",
    "PUP", "PUR", "PUS", "PUT", "PYA", "PYE", "PYX", "QAT", "QIS", "QUA", "RAD",
    "RAG", "RAH", "RAI", "RAJ", "RAM", "RAP", "RAS", "RAT", "RAW", "RAX", "RAY",
    "REB", "REC", "RED", "REE", "REF", "REG", "REI", "REM", "REP", "RES", "REV",
    "REX", "RHO", "RIA", "RIB", "RID", "RIF", "RIG", "RIM", "RIN", "RIP", "ROB",
    "ROC", "ROD", "ROE", "ROM", "ROT", "ROW", "RUB", "RUE", "RUG", "RUM", "RUN",
    "RUT", "RYA", "RYE", "SAB", "SAC", "SAD", "SAE", "SAG", "SAL", "SAP", "SAU",
    "SAW", "SAX", "SAY", "SEA", "SEC", "SEE", "SEG", "SEI", "SEL", "SEN", "SER",
    "SET", "SEW", "SEX", "SHA", "SHE", "SHH", "SHY", "SIB", "SIC", "SIM", "SIN",
    "SIP", "SIR", "SIS", "SIT", "SIX", "SKA", "SKI", "SKY", "SLY", "SOB", "SOD",
    "SOL", "SOM", "SON", "SOP", "SOS", "SOT", "SOU", "SOW", "SOX", "SOY", "SPA",
    "SPY", "SRI", "STY", "SUB", "SUD", "SUE", "SUM", "SUN", "SUP", "SUQ", "SYN",
    "TAB", "TAD", "TAE", "TAG", "TAJ", "TAM", "TAO", "TAP", "TAR", "TAS", "TAU",
    "TAV", "TAW", "TAX", "TEA", "TED", "TEE", "TEG", "TEL", "TEN", "TET", "TEW",
    "THE", "THO", "THY", "TIC", "TIE", "TIL", "TIN", "TIP", "TIS", "TIT", "TOD",
    "TOE", "TOG", "TOM", "TON", "TOO", "TOP", "TOR", "TOT", "TOW", "TOY", "TRY",
    "TSK", "TUB", "TUG", "TUI", "TUN", "TUP", "TUT", "TUX", "TWA", "TWO", "TYE",
    "UDO", "UGH", "UKE", "ULU", "UMM", "UMP", "UNS", "UPO", "UPS", "URB", "URD",
    "URN", "URP", "USE", "UTA", "UTE", "UTS", "VAC", "VAR", "VAS", "VAT", "VAU",
    "VAV", "VAW", "VEE", "VEG", "VET", "VEX", "VIA", "VID", "VIE", "VIG", "VIM",
    "VIS", "VOE", "VOW", "VOX", "VUG", "VUM", "WAB", "WAD", "WAE", "WAG", "WAP",
    "WAR", "WAS", "WAT", "WAW", "WAX", "WAY", "WEB", "WED", "WEE", "WEN", "WET",
    "WHA", "WHO", "WHY", "WIG", "WIN", "WIS", "WIT", "WIZ", "WOE", "WOG", "WOK",
    "WON", "WOO", "WOP", "WOS", "WOT", "WOW", "WRY", "WUD", "WYE", "WYN", "XIS",
    "YAH", "YAK", "YAM", "YAP", "YAR", "YAW", "YAY", "YEA", "YEH", "YEN", "YEP",
    "YES", "YET", "YEW", "YID", "YIN", "YIP", "YOB", "YOD", "YOK", "YOM", "YON",
    "YOU", "YOW", "YUK", "YUM", "YUP", "ZAG", "ZAP", "ZAS", "ZAX", "ZED", "ZEE",
    "ZEK", "ZEP", "ZIG", "ZIN", "ZIP", "ZIT", "ZOA", "ZOO", "ZUZ", "ZZZ",
}

# Keep high-value real 3-letter mouse genes in table column-0 labels ONLY if explicitly in this allowlist
# (we still exclude common English words from prose!).
_TABLE_3LETTER_GENE_ALLOWLIST: set[str] = {
    "TNF", "BAX", "FAS", "FOS", "JUN", "MYC", "AKT", "SRC", "MET", "KIT", "RET",
    "ATM", "ATR", "ALB", "AFP", "TTR", "VIM", "FN1", "SHH", "LEP", "INS", "GCG",
    "BDNF", "NGF", "EGF", "IL2", "IL4", "IL6", "CAT", "BID", "BAD", "BIK", "BIM",
    "BOK", "MAX", "ERG", "FYN", "LCK", "LYN", "HCK", "SYK", "VAV", "REL", "MYB",
    "TBP", "B2M", "HGS", "SMO", "ENG", "AIF", "Apo", "CD4", "CD8", "PGR", "VDR",
    "AHR", "HSL", "MBP", "MOG", "PLP", "AQP", "THY", "KLF", "PAX", "SOX", "HOX",
    "TBX", "WNT", "BMP", "FGF", "IGF", "TGF", "IFN", "CCL", "CXC", "MMP", "TIM",
    "TLR", "NLR", "RIG", "IRF", "NFK", "MAP", "JAK", "CDK", "RB1", "P53", "P21",
    "P16", "P62", "LC3", "SOD", "GPX", "NOS", "COX", "LOX", "UCP", "CPT", "ACC",
    "SCD", "LPL", "LDR", "HDL", "SRE", "PPAR", "HIF", "NRF", "OCT", "NAN", "LGR",
    "HES", "DLL", "JAG", "YAP", "TAZ", "LATS", "MST", "ATG", "ULK", "SYP", "DAT",
    "GAD", "OPC", "ASC", "BIP", "GRP", "XBP", "ATF", "IRE", "PER", "CRY", "CLK",
    "ARN", "REV", "ROR", "DBP", "NR1", "NR2", "NR3", "NR4", "NR5", "ESR", "SHP",
    "FXR", "LXR", "PXR", "CAR", "HNF", "FOX", "PDX", "MAF", "GCK", "PCK", "G6P",
    "OPN", "BSP", "OCN", "ALP", "OSX", "MYH", "ANP", "BNP", "PLN", "RYR", "TRPC",
    "TRPV", "VWF", "TPA", "UPA", "PAI", "FLG", "IVL", "LOR", "MUC", "CLD", "OCL",
    "BMI", "GLI", "PTC", "CTGF", "CYR", "FTH", "FTL", "NQO", "GCL", "HSP", "SIR",
    "NAM", "BRCA", "CHK", "RAD", "BAK", "BCL", "MCL", "PUMA", "NOXA", "XIAP", "BIRC",
    "SMAC", "APAF", "ZEB", "SNAI", "TWIST", "ICAM", "VCAM", "SELE", "SELP", "SELL",
}


def _revcomp(seq: str) -> str:
    return seq.translate(RC_TRANS)[::-1]


def _glue_split_runs(s: str) -> str:
    """Rejoin a printed oligo split by a single accidental space (mirrors reagent_gencode.rs)."""
    out: list[str] = []
    copied = 0
    prev_end = 0
    prev_len = 0
    for m in _NT_RUN_RX.finditer(s):
        joinable = (
            prev_len > 0
            and m.start() == prev_end + 1
            and s[prev_end] == " "
            and (prev_len < 17 or (m.end() - m.start()) < 17)
            and prev_len + (m.end() - m.start()) <= 80
        )
        if joinable:
            out.append(s[copied:prev_end])
            copied = m.start()
            prev_len = 0
        else:
            prev_len = m.end() - m.start()
        prev_end = m.end()
    out.append(s[copied:])
    return "".join(out)


def _extract_hairpin_stem(seq: str) -> str | None:
    candidates: set[str] = set()
    for m in _LOOP_RX.finditer(seq):
        for n in range(19, 24):
            if m.start() < n or m.end() + n > len(seq):
                continue
            start = m.start() - n
            arm = seq[start : m.start()]
            tail = seq[m.end() + n :]
            prefix = seq[:start]
            if (
                prefix in {"", "CCGG", "GATCC", "GATCCCC", "TCGAG", "CACC", "ACCG", "TTTG"}
                and seq[m.end() : m.end() + n] == _revcomp(arm)
                and (tail == "" or (tail.startswith("TTT") and len(tail) <= 12))
            ):
                candidates.add(arm)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _is_misparsed_symbol(text: str, start: int, end: int) -> bool:
    raw = text[start:end]
    before = text[:start]
    after = text[end:]
    # Parenthetical oligo IDs like "(F3)" / "(R2)"
    if (
        len(raw) >= 2
        and raw[0] in ("F", "R")
        and raw[1:].isdigit()
        and before.endswith("(")
        and after.startswith(")")
    ):
        return True
    # "PTH receptor" -> PTH1R, not PTH
    rest = after.lstrip()
    if after[:1].isspace() and rest.lower().startswith("receptor"):
        nxt = rest[8:9]
        if not nxt.isalnum():
            return True
    # Numeric or Greek prefixed name: "12-LOX", "β1-AR", "5-LOX"
    if before.endswith("-"):
        prev_ch = before[-2:-1]
        if prev_ch and (prev_ch.isdigit() or (prev_ch.isalpha() and not prev_ch.isascii())):
            return True
    # "(TF)" after "transcription factor"
    if (
        raw.upper() == "TF"
        and before.rstrip().endswith("(")
        and after.startswith(")")
        and "transcription factor" in before.lower()
    ):
        return True
    # "SRY (sex determining region Y)-box 9"
    if raw.upper() == "SRY" and "sex determining region" in after.lower():
        return True
    # "E-CAD" / "N-CAD" / "P-CAD" / "VE-CAD"
    if raw.upper() == "CAD" and before.endswith("-"):
        prefix_tail = re.search(r"([A-Za-z]+)-$", before)
        if prefix_tail and prefix_tail.group(1).upper() in {"E", "N", "P", "VE"}:
            return True
    return False


def _canonical_mouse_symbol(raw: str) -> str:
    s = raw.strip().translate(DASH_TRANS)
    # Check explicit synonym table first
    su = s.upper().replace(" ", "")
    if su in _MOUSE_SYNONYM_MAP:
        return _MOUSE_SYNONYM_MAP[su]
    # Strip lowercase sh/si/sg knockdown prefix ONLY when followed by separator or uppercase
    # (never strip Title-Case gene roots like Shmt2, Shh, Shank1, Sirt1, Sgk1!).
    s = re.sub(r"^(?:sh|si|sg)(?:[-_]|(?=[A-Z]))", "", s)
    # Strip trailing -F / -R / -Fwd / -Rev
    s = re.sub(r"[-_](?:F|R|FWD|REV|S|AS)\d*$", "", s, flags=re.IGNORECASE)
    # Strip leading mouse species prefix: mGapdh, m-Gapdh, m_Il6, muGapdh, msGapdh
    m_pref = re.match(r"^(?:mu|ms|m)[-_]?([A-Z][A-Za-z0-9-]{1,14})$", s)
    if m_pref:
        s = m_pref.group(1)
    su = s.upper()
    if su in _MOUSE_SYNONYM_MAP:
        return _MOUSE_SYNONYM_MAP[su]
    return su


@dataclass
class MouseOligoClaim:
    kind: str  # "primer_pair" or "knockdown"
    label: str
    raw_label: str
    seqs: list[str]
    context: str
    source_kind: str  # "table" or "prose"
    article_mentions_chip: bool = False


def _extract_label_symbol(
    label_text: str,
    *,
    is_table_cell: bool,
    known_genes: set[str] | None = None,
) -> tuple[str | None, str]:
    """Return (canonical_upper_symbol, raw_token) or (None, '')."""
    cleaned = label_text.translate(DASH_TRANS)
    # First check explicit multi-token biomedical aliases (IL-1β, TNF-α, β-actin, E-cadherin, etc.)
    explicit_hits = list(_EXPLICIT_ALIAS_RX.finditer(cleaned))
    if explicit_hits:
        m = explicit_hits[-1]
        canon = _canonical_mouse_symbol(m.group(1))
        if known_genes is None or canon in known_genes:
            return canon, m.group(1)

    candidates: list[tuple[str, str]] = []
    for m in _MOUSE_SYM_RX.finditer(cleaned):
        raw = m.group(0)
        if _is_misparsed_symbol(cleaned, m.start(), m.end()):
            continue
        # Reject explicit human/rat prefixes like hGAPDH, h-IL6, rGapdh
        if re.match(r"^[hr][-_]?[A-Z][A-Za-z0-9]{1,}$", raw):
            continue
        canon = _canonical_mouse_symbol(raw)
        if len(canon) < 2 or canon.isdigit():
            continue
        if canon in _SYMBOL_STOPWORDS:
            # Allow well-known 3-letter mouse genes ONLY when they are the primary label in a table cell
            if not (
                is_table_cell
                and canon in _TABLE_3LETTER_GENE_ALLOWLIST
                and len(cleaned.split()) <= 4
            ):
                continue
        if known_genes is not None and canon not in known_genes:
            continue
        candidates.append((canon, raw))

    if not candidates:
        return None, ""
    return candidates[-1]


def _extract_mouse_claims(
    article: ParsedArticle,
    *,
    known_genes: set[str] | None = None,
) -> list[MouseOligoClaim]:
    """Extract mouse primer pairs and knockdown oligos from JATS tables & Methods."""
    if article.is_retraction_or_correction:
        return []
    if not _MOUSE_PAPER_RX.search(article.full_body_text) and not _MOUSE_PAPER_RX.search(
        article.title + " " + article.abstract
    ):
        return []

    article_chip = bool(
        re.search(r"\bChIP(?:[-_ ]?q?pcr)?\b|chromatin\s+immunoprecipitation", article.full_body_text, re.IGNORECASE)
    )
    claims: list[MouseOligoClaim] = []

    def _build_claim(
        label_part: str,
        full_row: str,
        seqs_raw: list[str],
        *,
        is_table: bool,
        table_ctx: str,
    ) -> MouseOligoClaim | None:
        if _NON_MOUSE_ROW_RX.search(full_row) and not _MOUSE_LOCAL_RX.search(full_row):
            return None
        if _CONTROL_RX.search(label_part):
            return None
        duplex = bool(_KNOCKDOWN_TAG_RX.search(label_part))
        if not duplex and _GENOMIC_CTX_RX.search(full_row):
            return None
        # Normalize RNA U -> T and strip dTdT
        seqs = [s.upper().replace("U", "T") for s in seqs_raw]
        if duplex:
            s0 = seqs[0]
            if len(s0) > 40:
                stem = _extract_hairpin_stem(s0)
                if not stem:
                    return None
                s0 = stem
            elif len(s0) == 21 and s0.endswith("TT") and "si" in label_part.lower():
                s0 = s0[:19]
            if not (18 <= len(s0) <= 30):
                return None
            # Reject low-complexity homopolymers/dinucleotide repeats
            if len(set(s0)) < 3 or max(s0.count(b) for b in "ACGT") > len(s0) * 0.65:
                return None
            sym, raw_tok = _extract_label_symbol(
                label_part, is_table_cell=is_table, known_genes=known_genes
            )
            if not sym:
                return None
            return MouseOligoClaim(
                kind="knockdown",
                label=sym,
                raw_label=raw_tok,
                seqs=[s0],
                context=f"{table_ctx} | {full_row[:220]}",
                source_kind="table" if is_table else "prose",
                article_mentions_chip=article_chip,
            )
        else:
            if len(seqs) != 2:
                return None
            f_seq, r_seq = seqs[0], seqs[1]
            if not (18 <= len(f_seq) <= 35 and 18 <= len(r_seq) <= 35):
                return None
            if f_seq == r_seq or f_seq == _revcomp(r_seq):
                return None
            for sq in (f_seq, r_seq):
                if len(set(sq)) < 3 or max(sq.count(b) for b in "ACGT") > len(sq) * 0.65:
                    return None
            if not is_table and not _PRIMER_PROSE_KW_RX.search(label_part):
                return None
            sym, raw_tok = _extract_label_symbol(
                label_part, is_table_cell=is_table, known_genes=known_genes
            )
            if not sym:
                return None
            return MouseOligoClaim(
                kind="primer_pair",
                label=sym,
                raw_label=raw_tok,
                seqs=[f_seq, r_seq],
                context=f"{table_ctx} | {full_row[:220]}",
                source_kind="table" if is_table else "prose",
                article_mentions_chip=article_chip,
            )

    # 1. Tables
    for tbl in article.tables:
        header_str = " ".join(tbl.headers)
        tbl_meta = f"{tbl.label} {tbl.caption} {header_str}".strip()
        if _GENOMIC_CTX_RX.search(tbl_meta):
            continue
        # Track active species subheader inside multi-species primer tables
        active_species = "unknown"
        if _NON_MOUSE_ROW_RX.search(tbl_meta) and not _MOUSE_LOCAL_RX.search(tbl_meta):
            active_species = "non_mouse"
        elif _MOUSE_LOCAL_RX.search(tbl_meta) and not _NON_MOUSE_ROW_RX.search(tbl_meta):
            active_species = "mouse"

        pending_fwd: tuple[str, str, str] | None = None  # (label_part, seq, row_text)
        tctx = f"Table {tbl.index} ({tbl.label or tbl.caption[:60]})"

        for row in tbl.rows:
            joined = _TAIL_DTDT_RX.sub(r"\1TT", _glue_split_runs(" ".join(row)))
            seq_matches = list(_NT_WORD_RX.finditer(joined))

            # Subheader row with no sequences may switch species section (e.g. "Human primers" vs "Mouse primers")
            if not seq_matches:
                pending_fwd = None
                if _MOUSE_LOCAL_RX.search(joined) and not _NON_MOUSE_ROW_RX.search(joined):
                    active_species = "mouse"
                elif _NON_MOUSE_ROW_RX.search(joined) and not _MOUSE_LOCAL_RX.search(joined):
                    active_species = "non_mouse"
                continue

            if active_species == "non_mouse" and not _MOUSE_LOCAL_RX.search(joined):
                pending_fwd = None
                continue

            if len(seq_matches) == 2:
                pending_fwd = None
                label_part = joined[: seq_matches[0].start()]
                c = _build_claim(
                    label_part,
                    joined,
                    [seq_matches[0].group(0), seq_matches[1].group(0)],
                    is_table=True,
                    table_ctx=tctx,
                )
                if c:
                    claims.append(c)
            elif len(seq_matches) == 1:
                label_part = joined[: seq_matches[0].start()]
                low = joined.lower()
                if _KNOCKDOWN_TAG_RX.search(label_part):
                    pending_fwd = None
                    c = _build_claim(
                        label_part,
                        joined,
                        [seq_matches[0].group(0)],
                        is_table=True,
                        table_ctx=tctx,
                    )
                    if c:
                        claims.append(c)
                elif re.search(r"\b(?:forward|fwd|sense)\b|[-_]f\b", low):
                    pending_fwd = (label_part, seq_matches[0].group(0), joined)
                elif pending_fwd is not None and re.search(
                    r"\b(?:reverse|rev|antisense)\b|[-_]r\b", low
                ):
                    f_label, f_seq, f_row = pending_fwd
                    pending_fwd = None
                    # Ensure reverse row didn't jump to a completely different gene label
                    rev_sym, _ = _extract_label_symbol(
                        label_part, is_table_cell=True, known_genes=known_genes
                    )
                    fwd_sym, _ = _extract_label_symbol(
                        f_label, is_table_cell=True, known_genes=known_genes
                    )
                    if rev_sym and fwd_sym and rev_sym != fwd_sym:
                        continue
                    c = _build_claim(
                        f_label,
                        f"{f_row} / {joined}",
                        [f_seq, seq_matches[0].group(0)],
                        is_table=True,
                        table_ctx=tctx,
                    )
                    if c:
                        claims.append(c)
                else:
                    pending_fwd = None
            else:
                pending_fwd = None

    # 2. Methods paragraphs (semicolon-delimited primer/shRNA lists)
    for para in article.paragraphs:
        if para.section_kind not in {"methods", "other"}:
            continue
        if not _NT_WORD_RX.search(para.text):
            continue
        if _GENOMIC_CTX_RX.search(para.section_title):
            continue
        for seg in para.text.split(";"):
            seg_clean = _TAIL_DTDT_RX.sub(r"\1TT", _glue_split_runs(seg))
            seq_matches = list(_NT_WORD_RX.finditer(seg_clean))
            if not seq_matches or len(seq_matches) > 2:
                continue
            raw_label = seg_clean[: seq_matches[0].start()]
            # Restrict to current sentence to prevent previous-sentence gene bleed
            label_part = raw_label.rsplit(". ", 1)[-1]
            if len(seq_matches) == 2:
                between = seg_clean[seq_matches[0].end() : seq_matches[1].start()]
                if ". " in between:
                    continue
                c = _build_claim(
                    label_part,
                    seg_clean,
                    [seq_matches[0].group(0), seq_matches[1].group(0)],
                    is_table=False,
                    table_ctx=f"Prose ({para.section_title[:40] or 'Methods'})",
                )
                if c:
                    claims.append(c)
            elif len(seq_matches) == 1 and _KNOCKDOWN_TAG_RX.search(label_part):
                c = _build_claim(
                    label_part,
                    seg_clean,
                    [seq_matches[0].group(0)],
                    is_table=False,
                    table_ctx=f"Prose ({para.section_title[:40] or 'Methods'})",
                )
                if c:
                    claims.append(c)

    return claims


# ---------------------------------------------------------------------------
# Streaming Zero-RAM GENCODE Mouse Transcriptome Matcher (12-mer strided bloom)
# ---------------------------------------------------------------------------

_KMER_K = 12
_KMER_STRIDE = 7  # Guaranteed exact recall for any oligo length >= 18 (18 - 12 + 1 = 7)
_STREAM_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MB chunk -> <90 MB peak RSS, 0 MB steady-state
_LUT = np.full(256, 255, dtype=np.uint8)
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3

_PSEUDO_OR_UNANNOT_GENE_RX = re.compile(
    r"^(?:GM\d+|ENSMUSG\d+|AC\d+\.\d+|AL\d+\.\d+|\d+[A-Z0-9]+RIK|.*-PS\d*)$"
)

_HUMAN_CROSSCHECK_CACHE: dict[tuple[str, str, tuple[str, ...]], bool] = {}


def _human_gencode_matches_batch(
    human_fasta: Path,
    candidates: list[tuple[str, list[str]]],
) -> dict[tuple[str, tuple[str, ...]], bool]:
    """Single-pass streaming human GENCODE check for candidate mouse mismatches."""
    resolved = str(human_fasta.resolve())
    results: dict[tuple[str, tuple[str, ...]], bool] = {}
    to_check: list[tuple[str, tuple[str, ...], set[str], list[bytes]]] = []

    for claimed_gene, seqs in candidates:
        seq_tup = tuple(seqs)
        ck = (resolved, claimed_gene, seq_tup)
        if ck in _HUMAN_CROSSCHECK_CACHE:
            results[(claimed_gene, seq_tup)] = _HUMAN_CROSSCHECK_CACHE[ck]
            continue
        acceptable = {claimed_gene.upper()}
        acceptable.update(_ALIAS_LOOKUP.get(claimed_gene.upper(), set()))
        acceptable.update(_ALIAS_LOOKUP.get(claimed_gene.upper().replace("-", ""), set()))
        if claimed_gene.upper() == "TRP53":
            acceptable.add("TP53")
        pats = [s.encode("ascii") for s in seqs] + [_revcomp(s).encode("ascii") for s in seqs]
        to_check.append((claimed_gene, seq_tup, acceptable, pats))
        results[(claimed_gene, seq_tup)] = False

    if not to_check:
        return results

    gene_to_idxs: dict[str, list[int]] = defaultdict(list)
    for idx_i, (_, _, acc, _) in enumerate(to_check):
        for g in acc:
            gene_to_idxs[g].append(idx_i)
    remaining = set(range(len(to_check)))

    raw_head = human_fasta.read_bytes()[:2]
    opener = gzip.open if raw_head == b"\x1f\x8b" else open

    cur_idxs: list[int] = []
    cur_chunks: list[bytes] = []

    def _flush() -> None:
        if not cur_idxs or not cur_chunks:
            return
        tx_seq = b"".join(cur_chunks).upper()
        for idx_i in cur_idxs:
            if idx_i not in remaining:
                continue
            cg, st, _, pats = to_check[idx_i]
            for pat in pats:
                if pat in tx_seq:
                    results[(cg, st)] = True
                    remaining.discard(idx_i)
                    break

    with opener(human_fasta, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                _flush()
                if not remaining:
                    break
                parts = line.strip().split(b"|")
                g = parts[5].decode("ascii", errors="ignore").upper() if len(parts) > 5 else ""
                cur_idxs = [i for i in gene_to_idxs.get(g, ()) if i in remaining]
                cur_chunks = []
            elif cur_idxs:
                cur_chunks.append(line.strip())
        if remaining:
            _flush()

    for cg, st, _, _ in to_check:
        _HUMAN_CROSSCHECK_CACHE[(resolved, cg, st)] = results[(cg, st)]
    return results


def _is_primary_annotated_mouse_gene(gene: str, biotype: str) -> bool:
    """True for real named non-pseudogene mouse genes (protein_coding / lncRNA / miRNA)."""
    bt_low = biotype.lower()
    if "pseudogene" in bt_low or bt_low == "tec":
        return False
    if _PSEUDO_OR_UNANNOT_GENE_RX.match(gene):
        return False
    return True


def _is_divergent_antisense(claimed: str, matched: str) -> bool:
    c = claimed.upper()
    m = matched.upper()
    if m in {f"{c}-AS1", f"{c}-AS2", f"{c}-DT", f"{c}OS", f"{c}OS1", f"{c}OS2"}:
        return True
    if c in {f"{m}-AS1", f"{m}-AS2", f"{m}-DT", f"{m}OS", f"{m}OS1", f"{m}OS2"}:
        return True
    return False


def audit_mouse_claims_streaming(
    claims_with_files: Sequence[tuple[str, MouseOligoClaim]],
    mouse_fasta: Path,
    *,
    human_fasta: Path | None = None,
) -> list[dict]:
    """Stream mouse GENCODE FASTA once (peak <90 MB RAM) to audit 1 or many papers' claims."""
    if not claims_with_files or not mouse_fasta.is_file():
        return []

    # Build deduplicated pattern list: pat_bytes -> list of (claim_idx, seq_slot, is_rev)
    pat_owners: dict[bytes, list[tuple[int, int, bool]]] = defaultdict(list)
    for ci, (_fname, claim) in enumerate(claims_with_files):
        for slot, seq in enumerate(claim.seqs):
            if len(seq) < 18 or any(ch not in "ACGT" for ch in seq):
                continue
            pb = seq.encode("ascii")
            rcb = _revcomp(seq).encode("ascii")
            pat_owners[pb].append((ci, slot, False))
            pat_owners[rcb].append((ci, slot, True))

    if not pat_owners:
        return []

    # Small FASTA fast path (e.g. unit-test fixtures < 512 KB) skips 16 MB seed_mask allocation
    fasta_size = mouse_fasta.stat().st_size
    use_bloom = fasta_size > 200_000
    seed_mask: np.ndarray | None = None
    seed_to_pats: dict[int, list[tuple[int, bytes]]] = defaultdict(list)
    if use_bloom:
        seed_mask = np.zeros(1 << (2 * _KMER_K), dtype=np.bool_)
        for pat in pat_owners:
            plen = len(pat)
            for off in range(_KMER_STRIDE):
                if off + _KMER_K > plen:
                    break
                code = 0
                for ch in pat[off : off + _KMER_K]:
                    code = (code << 2) | int(_LUT[ch])
                seed_mask[code] = True
                seed_to_pats[code].append((off, pat))

    n_claims = len(claims_with_files)
    claimed_hit = [False] * n_claims
    primary_matched: list[set[str]] = [set() for _ in range(n_claims)]
    all_matched: list[set[str]] = [set() for _ in range(n_claims)]
    amplicon_sample: list[dict[str, int]] = [{} for _ in range(n_claims)]
    known_genes: set[str] = set()

    buf = bytearray()
    tx_genes: list[str] = []
    tx_biotypes: list[str] = []
    tx_starts: list[int] = []

    def _record_matches(matches: list[tuple[int, bytes]]) -> None:
        # Group primer-pair hits by (claim_idx, tx_idx) within this chunk
        pair_sites: dict[tuple[int, int], tuple[list[tuple[int, int, bool]], list[tuple[int, int, bool]]]] = {}
        seen_at: set[tuple[int, bytes]] = set()
        for st, pat in matches:
            key_at = (st, pat)
            if key_at in seen_at:
                continue
            seen_at.add(key_at)
            tx = bisect.bisect_right(tx_starts, st) - 1
            if tx < 0:
                continue
            g = tx_genes[tx]
            bt = tx_biotypes[tx]
            rel_st = st - tx_starts[tx]
            rel_en = rel_st + len(pat)
            for ci, slot, is_rev in pat_owners[pat]:
                claim = claims_with_files[ci][1]
                if claimed_hit[ci]:
                    continue
                if _are_aliases(claim.label, g):
                    claimed_hit[ci] = True
                    continue
                if claim.kind == "primer_pair":
                    pk = (ci, tx)
                    pair = pair_sites.get(pk)
                    if pair is None:
                        pair = ([], [])
                        pair_sites[pk] = pair
                    pair[slot].append((rel_st, rel_en, is_rev))
                else:
                    all_matched[ci].add(g)
                    if _is_primary_annotated_mouse_gene(g, bt):
                        primary_matched[ci].add(g)

        for (ci, tx), (left_sites, right_sites) in pair_sites.items():
            if claimed_hit[ci] or not left_sites or not right_sites:
                continue
            g = tx_genes[tx]
            bt = tx_biotypes[tx]
            found_amp: int | None = None
            for fa_st, fa_en, fa_rev in left_sites:
                for rb_st, rb_en, rb_rev in right_sites:
                    if fa_rev == rb_rev:
                        continue
                    if not fa_rev:
                        l_st, l_en, r_st, r_en = fa_st, fa_en, rb_st, rb_en
                    else:
                        l_st, l_en, r_st, r_en = rb_st, rb_en, fa_st, fa_en
                    amp_len = r_en - l_st
                    if l_en <= r_st and 50 <= amp_len <= 600:
                        found_amp = amp_len
                        break
                if found_amp is not None:
                    break
            if found_amp is not None:
                all_matched[ci].add(g)
                if _is_primary_annotated_mouse_gene(g, bt):
                    primary_matched[ci].add(g)
                    amplicon_sample[ci].setdefault(g, found_amp)

    def _flush_chunk() -> None:
        n = len(buf)
        if n < 18:
            buf.clear()
            tx_genes.clear()
            tx_biotypes.clear()
            tx_starts.clear()
            return
        chunk_matches: list[tuple[int, bytes]] = []
        if not use_bloom or seed_mask is None:
            for pat in pat_owners:
                pos = buf.find(pat, 0)
                while pos != -1:
                    chunk_matches.append((pos, pat))
                    pos = buf.find(pat, pos + 1)
        else:
            arr = np.frombuffer(buf, dtype=np.uint8)
            n_pos = (n - _KMER_K) // _KMER_STRIDE + 1
            if n_pos > 0:
                end_b = n_pos * _KMER_STRIDE
                codes = np.zeros(n_pos, dtype=np.int32)
                valid = np.ones(n_pos, dtype=np.bool_)
                for j in range(_KMER_K):
                    b = _LUT[arr[j : end_b + j : _KMER_STRIDE]]
                    valid &= b < 4
                    codes = (codes << 2) | (b.astype(np.int32) & 3)
                del arr
                hit_idx = np.flatnonzero(valid & seed_mask[codes])
                for idx_k in hit_idx:
                    p_pos = int(idx_k) * _KMER_STRIDE
                    code = int(codes[idx_k])
                    for off, pat in seed_to_pats[code]:
                        st = p_pos - off
                        if st >= 0 and buf[st : st + len(pat)] == pat:
                            chunk_matches.append((st, pat))
            else:
                del arr
        if chunk_matches:
            _record_matches(chunk_matches)
        buf.clear()
        tx_genes.clear()
        tx_biotypes.clear()
        tx_starts.clear()

    raw_head = mouse_fasta.read_bytes()[:2]
    opener = gzip.open if raw_head == b"\x1f\x8b" else open
    with opener(mouse_fasta, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if len(buf) >= _STREAM_CHUNK_BYTES:
                    _flush_chunk()
                if buf:
                    buf.append(78)  # 'N' separator between transcripts
                parts = line.strip().split(b"|")
                if len(parts) < 6 or not parts[5]:
                    raise ValueError(f"Expected GENCODE pipe-delimited header in {mouse_fasta}")
                g = sys.intern(parts[5].decode("ascii", errors="ignore").upper())
                bt = (
                    sys.intern(parts[7].decode("ascii", errors="ignore"))
                    if len(parts) > 7
                    else ""
                )
                known_genes.add(g)
                tx_genes.append(g)
                tx_biotypes.append(bt)
                tx_starts.append(len(buf))
            else:
                buf.extend(line.strip().upper())
        _flush_chunk()

    if not known_genes:
        raise ValueError(f"Empty GENCODE reference: {mouse_fasta}")

    prelim_hits: list[tuple[str, MouseOligoClaim, str, dict[str, int], set[str]]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for ci, (fname, claim) in enumerate(claims_with_files):
        if claimed_hit[ci]:
            continue
        # Claimed symbol must be a recognized mouse GENCODE gene (or alias of one)
        if claim.label not in known_genes and not any(
            al in known_genes for al in _ALIAS_LOOKUP.get(claim.label, ())
        ):
            continue
        pm = primary_matched[ci]
        if len(pm) != 1:
            continue
        matched_gene = next(iter(pm))
        if _are_aliases(claim.label, matched_gene):
            continue
        if claim.raw_label and _are_aliases(claim.raw_label, matched_gene):
            continue
        if _is_divergent_antisense(claim.label, matched_gene):
            continue
        dedup_key = (fname, claim.label, matched_gene)
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)
        prelim_hits.append((fname, claim, matched_gene, amplicon_sample[ci], all_matched[ci]))

    if not prelim_hits:
        return []

    human_cleared: dict[tuple[str, tuple[str, ...]], bool] = {}
    if human_fasta is not None and human_fasta.is_file():
        human_cleared = _human_gencode_matches_batch(
            human_fasta,
            [(c.label, c.seqs) for _, c, _, _, _ in prelim_hits],
        )

    hits: list[dict] = []
    for fname, claim, matched_gene, amp_map, all_m in prelim_hits:
        if human_cleared.get((claim.label, tuple(claim.seqs)), False):
            continue
        ev: dict = {
            "kind": claim.kind,
            "claimed_gene": claim.label,
            "claimed_raw": claim.raw_label,
            "matched_gene": matched_gene,
            "sequences": claim.seqs,
            "reference": mouse_fasta.name,
            "human_crosschecked": human_fasta is not None and human_fasta.is_file(),
            "source_kind": claim.source_kind,
            "context": claim.context,
        }
        if matched_gene in amp_map:
            ev["amplicon_bp"] = amp_map[matched_gene]
        if len(all_m) > 1:
            ev["pseudogene_or_unannotated_also_hit"] = sorted(
                g for g in all_m if g != matched_gene
            )[:8]

        hits.append(
            {
                "rule": "mouse_wrong_gene_primer_or_shrna",
                "module": MODULE,
                "tier": "high",
                "score": 0.95,
                "file": fname,
                "evidence": ev,
            }
        )
    return hits


def _scan_mouse_reagents(
    article: ParsedArticle,
    filename: str,
    *,
    mouse_gencode: str | Path | None = None,
    human_gencode: str | Path | None = None,
) -> list[dict]:
    mouse_path = str(mouse_gencode or os.environ.get("GENCODE_MOUSE") or "").strip()
    if not mouse_path or not Path(mouse_path).is_file():
        return []

    if article.is_retraction_or_correction:
        return []
    if not _NT_WORD_RX.search(article.full_body_text):
        return []
    if not _MOUSE_PAPER_RX.search(article.full_body_text) and not _MOUSE_PAPER_RX.search(
        article.title + " " + article.abstract
    ):
        return []

    claims = _extract_mouse_claims(article, known_genes=None)
    if not claims:
        return []

    human_path_str = str(
        human_gencode or os.environ.get("GENCODE") or os.environ.get("GENCODE_HUMAN") or ""
    ).strip()
    human_path = Path(human_path_str) if human_path_str and Path(human_path_str).is_file() else None
    return audit_mouse_claims_streaming(
        [(filename, c) for c in claims],
        Path(mouse_path),
        human_fasta=human_path,
    )


# ===========================================================================
# RULE 2: misidentified_cell_line_claim
# ===========================================================================


@dataclass(frozen=True)
class MisidentifiedLineSpec:
    canonical: str
    cvcl: str
    true_origin: str
    false_tissue_label: str
    name_pattern: str
    tissue_pattern: str
    case_sensitive: bool = False
    require_adjacent_cell_noun: bool = False
    extra_exclude_rx: str | None = None
    extra_require_rx: str | None = None


_GASTRIC_RX = r"\b(?:gastric|stomach|GC\s+cell)\b"
_LIVER_RX = r"\b(?:hepatic|hepatocytes?|hepatocellular|hepatoma|liver|HCC)\b"

# Universally misidentified ICLAC / Cellosaurus cell lines (zero known authentic stocks).
# Eca-109 is intentionally excluded because Cellosaurus flags stock-dependent variability.
_CELL_LINE_SPECS: tuple[MisidentifiedLineSpec, ...] = (
    MisidentifiedLineSpec(
        canonical="BGC-823",
        cvcl="CVCL_3360",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="gastric cancer",
        name_pattern=r"BGC[- ]?823",
        tissue_pattern=_GASTRIC_RX,
    ),
    MisidentifiedLineSpec(
        canonical="SGC-7901",
        cvcl="CVCL_0520",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="gastric cancer",
        name_pattern=r"SGC[- ]?7901",
        tissue_pattern=_GASTRIC_RX,
    ),
    MisidentifiedLineSpec(
        canonical="MGC-803",
        cvcl="CVCL_5334",
        true_origin="HeLa hybrid (contaminated; no known authentic stock)",
        false_tissue_label="gastric cancer",
        name_pattern=r"MGC[- ]?803|MGC80-3",
        tissue_pattern=_GASTRIC_RX,
    ),
    MisidentifiedLineSpec(
        canonical="SMMC-7721",
        cvcl="CVCL_0534",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="hepatocellular carcinoma / liver",
        name_pattern=r"SMMC[- ]?7721",
        tissue_pattern=_LIVER_RX,
    ),
    MisidentifiedLineSpec(
        canonical="BEL-7402",
        cvcl="CVCL_5492",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="hepatocellular carcinoma / liver",
        name_pattern=r"BEL[- ]?7402",
        tissue_pattern=_LIVER_RX,
    ),
    MisidentifiedLineSpec(
        canonical="QGY-7701",
        cvcl="CVCL_6715",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="hepatocellular carcinoma / liver",
        name_pattern=r"QGY[- ]?7701",
        tissue_pattern=_LIVER_RX,
    ),
    MisidentifiedLineSpec(
        canonical="QGY-7703",
        cvcl="CVCL_6716",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="hepatocellular carcinoma / liver",
        name_pattern=r"QGY[- ]?7703",
        tissue_pattern=_LIVER_RX,
    ),
    MisidentifiedLineSpec(
        canonical="L-02",
        cvcl="CVCL_6926",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="normal human hepatocytes / liver",
        name_pattern=r"HL[- ]?7702|L[- ]?[O0]2",
        tissue_pattern=_LIVER_RX,
        require_adjacent_cell_noun=True,
    ),
    MisidentifiedLineSpec(
        canonical="Chang Liver",
        cvcl="CVCL_0238",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="normal human liver / hepatocytes",
        name_pattern=r"Chang[- ]?Liver",
        tissue_pattern=_LIVER_RX,
    ),
    MisidentifiedLineSpec(
        canonical="Intestine 407",
        cvcl="CVCL_1907",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="intestinal epithelial",
        name_pattern=r"(?:INT|Intestine)[- ]?407",
        tissue_pattern=r"\b(?:intestinal|intestine|jejunum|ileum|enterocyte)\b",
    ),
    MisidentifiedLineSpec(
        canonical="HEp-2",
        cvcl="CVCL_1906",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="laryngeal carcinoma",
        name_pattern=r"HEp[- ]?2",
        tissue_pattern=r"\b(?:laryngeal|larynx)\b",
        # Never flag ANA / autoimmune indirect immunofluorescence or RSV propagation
        extra_exclude_rx=r"\b(?:antinuclear|ANA|immunofluorescence\s+substrate|autoantibod|rsv|respiratory\s+syncytial)\b",
    ),
    MisidentifiedLineSpec(
        canonical="KB",
        cvcl="CVCL_0372",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="oral / nasopharyngeal epidermoid carcinoma",
        name_pattern=r"KB",
        tissue_pattern=r"\b(?:oral|mouth|epidermoid|nasopharyngeal|gingival)\b",
        case_sensitive=True,
        require_adjacent_cell_noun=True,
    ),
    MisidentifiedLineSpec(
        canonical="WISH",
        cvcl="CVCL_1909",
        true_origin="HeLa (cervical adenocarcinoma)",
        false_tissue_label="human amnion",
        name_pattern=r"WISH",
        tissue_pattern=r"\b(?:amnion|amniotic)\b",
        case_sensitive=True,
        require_adjacent_cell_noun=True,
    ),
    MisidentifiedLineSpec(
        canonical="ECV-304",
        cvcl="CVCL_2029",
        true_origin="T24 (urinary bladder carcinoma)",
        false_tissue_label="human umbilical vein endothelial (HUVEC)",
        name_pattern=r"ECV[- ]?304",
        tissue_pattern=r"\b(?:endothelial|HUVEC|umbilical\s+vein)\b",
    ),
    MisidentifiedLineSpec(
        canonical="MDA-MB-435",
        cvcl="CVCL_0417",
        true_origin="M14 (human melanoma)",
        false_tissue_label="breast / mammary carcinoma",
        name_pattern=r"MDA[ .-]?(?:MB[ .-]?)?435S?",
        tissue_pattern=r"\b(?:breast|mammary)\b",
    ),
    MisidentifiedLineSpec(
        canonical="NCI-ADR-RES",
        cvcl="CVCL_1452",
        true_origin="OVCAR-8 (ovarian adenocarcinoma)",
        false_tissue_label="breast / MCF-7 cancer",
        name_pattern=r"NCI[- /]ADR[- ]RES",
        tissue_pattern=r"\b(?:breast|mammary|MCF[- ]?7)\b",
    ),
    MisidentifiedLineSpec(
        canonical="U-87MG ATCC",
        cvcl="CVCL_0022",
        true_origin="Misidentified glioblastoma line (unknown male donor, NOT 1968 Uppsala female line)",
        false_tissue_label="original 1968 Uppsala U-87MG provenance",
        name_pattern=r"U[- ]?87(?:[- ]?MG)?",
        tissue_pattern=r"\b(?:ATCC|HTB-14)\b",
        extra_require_rx=r"\b(?:original|Uppsala|1968)\b",
    ),
)

_CELL_SPEC_COMPILED = []
for _sp in _CELL_LINE_SPECS:
    _flags = 0 if _sp.case_sensitive else re.IGNORECASE
    if _sp.require_adjacent_cell_noun:
        _npat = (
            rf"(?<![\w-])(?P<line>{_sp.name_pattern})(?![\w-])"
            rf"(?:\s*\([^)]{{1,40}}\))?"
            rf"(?=\s+(?:cells?|cell\s+lines?|lines?|hepatocytes?|human\s+(?:normal\s+)?(?:liver|hepatic|oral|amnion|epidermoid)))"
        )
    else:
        _npat = rf"(?<![\w-])(?P<line>{_sp.name_pattern})(?![\w-])"
    _CELL_SPEC_COMPILED.append(
        (
            _sp,
            re.compile(_npat, _flags),
            re.compile(_sp.tissue_pattern, re.IGNORECASE),
            re.compile(_sp.extra_exclude_rx, re.IGNORECASE) if _sp.extra_exclude_rx else None,
            re.compile(_sp.extra_require_rx, re.IGNORECASE) if _sp.extra_require_rx else None,
        )
    )

_CELL_NOUN_RX = re.compile(r"\b(?:cells?|lines?|hepatocytes?)\b", re.IGNORECASE)
_META_AUTH_PAPER_RX = re.compile(
    r"\b(?:misidentifi(?:ed|cation)|cross[- ]?contaminat(?:ed|ion)|cell\s+line\s+authenticat|"
    r"ICLAC|Cellosaurus|contaminated\s+cell\s+lines?|STR\s+profil\w*\s+of\s+(?:human\s+)?cell\s+lines?|"
    r"problematic\s+cell\s+lines?|HeLa\s+contaminat)\b",
    re.IGNORECASE,
)
_DISCLOSURE_RX = re.compile(
    r"\b(?:misidentifi\w*|cross[- ]?contaminat\w*|ICLAC|Cellosaurus|"
    r"HeLa[- ]?(?:contaminat\w*|deriv\w*|hybrid|origin)|"
    r"contaminated\s+with\s+HeLa|actually\s+(?:a\s+)?(?:HeLa|M14|T24|OVCAR[- ]?8|melanoma|bladder|ovarian)|"
    r"reclassif\w*\s+as\s+(?:M14|melanoma|HeLa|T24|ovarian)|"
    r"hybrid\s+origin|originally\s+thought\s+to\s+be|formerly\s+(?:thought|considered|classified)|"
    r"known\s+to\s+be\s+(?:contaminated|misidentified|HeLa|M14))\b",
    re.IGNORECASE,
)
_NEGATION_SENT_RX = re.compile(
    r"\b(?:not|never|excluded|avoided|eliminated|previously\s+thought|"
    r"reported\s+by|originally\s+thought|misclassified|contaminated|HeLa|M14|T24|OVCAR[- ]?8)\b",
    re.IGNORECASE,
)
_ACTIVE_USE_RX = re.compile(
    r"\b(?:obtained\s+from|purchased\s+from|acquired\s+from|bought\s+from|provided\s+by|"
    r"gifted\s+by|supplied\s+by|cultured\s+in|maintained\s+in|grown\s+in|incubated\s+in|"
    r"seeded\s+(?:in|into|onto)|transfected|transduced|treated\s+with|stimulated\s+with|"
    r"harvested|lysed|xenograft|inoculated|injected\s+into|ATCC|Cell\s+Bank|"
    r"Chinese\s+Academy\s+of\s+Sciences|Procell|BNCC|iCell|DMEM|RPMI[- ]?1640|10%\s*FBS)\b",
    re.IGNORECASE,
)
_STR_AUTH_RX = re.compile(r"\b(?:STR(?:s)?|short\s+tandem\s+repeat\w*)\b", re.IGNORECASE)


def _article_discloses_cell_line_issue(article: ParsedArticle, spec: MisidentifiedLineSpec) -> bool:
    """True if the paper discloses contamination / misidentification / true origin anywhere."""
    text = (article.title + " " + article.abstract + " " + article.full_body_text).translate(DASH_TRANS)
    if _META_AUTH_PAPER_RX.search(article.title + " " + article.abstract):
        return True
    if _DISCLOSURE_RX.search(text):
        return True
    # Also check if HeLa / M14 / T24 / OVCAR-8 appears in the same sentence as the cell line
    # along with origin/contamination/authentication language
    origin_tok = (
        "M14"
        if spec.canonical == "MDA-MB-435"
        else "T24"
        if spec.canonical == "ECV-304"
        else "OVCAR-8"
        if spec.canonical == "NCI-ADR-RES"
        else "HeLa"
    )
    origin_rx = re.compile(rf"\b{re.escape(origin_tok)}\b", re.IGNORECASE)
    for para in article.paragraphs:
        pt = para.text.translate(DASH_TRANS)
        if origin_rx.search(pt) and re.search(
            r"\b(?:origin|deriv\w*|contamin\w*|identit\w*|authenticat\w*|misidentif\w*|subline|same\s+as|identical\s+to)\b",
            pt,
            re.IGNORECASE,
        ):
            return True
    return False


_ANY_CELL_LINE_RX = re.compile(
    r"(?:"
    + "|".join(
        f"(?-i:{sp.name_pattern})" if sp.case_sensitive else sp.name_pattern
        for sp in _CELL_LINE_SPECS
    )
    + r")",
    re.IGNORECASE,
)


def _scan_misidentified_cell_lines(article: ParsedArticle, filename: str) -> list[dict]:
    if article.is_retraction_or_correction:
        return []
    if article.article_type and article.article_type not in {
        "research-article",
        "brief-report",
        "rapid-communication",
        "short-communication",
    }:
        return []
    if _META_AUTH_PAPER_RX.search(article.title + " " + article.abstract):
        return []

    full_dash = article.full_body_text.translate(DASH_TRANS)
    if not full_dash or not _ANY_CELL_LINE_RX.search(full_dash):
        return []

    hits: list[dict] = []
    # Collect STR authentication mentions across Methods/Body (valuable editorial context)
    str_quotes: list[str] = []
    for para in article.paragraphs:
        if _STR_AUTH_RX.search(para.text) and re.search(
            r"authenticat|profil|identif|verifi", para.text, re.IGNORECASE
        ):
            m = _STR_AUTH_RX.search(para.text)
            if m:
                str_quotes.append(
                    para.text[max(0, m.start() - 100) : m.end() + 140]
                )
                if len(str_quotes) >= 2:
                    break

    for spec, name_rx, tissue_rx, excl_rx, req_rx in _CELL_SPEC_COMPILED:
        if not name_rx.search(full_dash):
            continue
        if _article_discloses_cell_line_issue(article, spec):
            continue

        # Verify active experimental usage (Methods/Cell Culture OR active culture/purchase/treatment verbs)
        actively_used = False
        active_use_quote = ""
        witnesses: list[dict] = []

        for para in article.paragraphs:
            pt = para.text.translate(DASH_TRANS)
            if not name_rx.search(pt):
                continue
            if para.section_kind == "methods" or _ACTIVE_USE_RX.search(pt):
                if not actively_used:
                    actively_used = True
                    m0 = name_rx.search(pt)
                    if m0:
                        active_use_quote = pt[max(0, m0.start() - 120) : m0.end() + 140]

            # Sentence-level wrong-tissue attribution check (skip Introduction/Discussion-only citations
            # unless actively used in Methods/Results!)
            for sent in re.split(r"(?<=[.!?])\s+", pt):
                for m in name_rx.finditer(sent):
                    excerpt = sent[max(0, m.start() - 160) : m.end() + 160]
                    if _NEGATION_SENT_RX.search(excerpt):
                        continue
                    if excl_rx is not None and excl_rx.search(excerpt):
                        continue
                    if req_rx is not None and not req_rx.search(excerpt):
                        continue
                    if not tissue_rx.search(excerpt):
                        continue
                    if not _CELL_NOUN_RX.search(excerpt):
                        continue
                    # Do not count a sentence that cites another study as the sole attribution witness
                    if para.section_kind in {"intro", "discussion"} and re.search(
                        r"\b(?:et\s+al\.|previous\s+stud|earlier\s+stud|reported\s+that|showed\s+that)\b",
                        excerpt,
                        re.IGNORECASE,
                    ):
                        continue
                    if len(witnesses) < 4:
                        witnesses.append(
                            {
                                "section": para.section_title or para.section_kind,
                                "quote": excerpt,
                            }
                        )

        # Also check tables (e.g., Key Resources Table / Cell Lines table)
        for tbl in article.tables:
            tbl_text = f"{tbl.label} {tbl.caption} " + " ".join(tbl.headers)
            for row in tbl.rows:
                rt = " ".join(row).translate(DASH_TRANS)
                if not name_rx.search(rt):
                    continue
                if re.search(r"\b(?:cell\s+line|resource|source|atcc|cell\s+bank|culture)\b", tbl_text + " " + rt, re.IGNORECASE):
                    actively_used = True
                    if not active_use_quote:
                        active_use_quote = rt[:240]
                for m in name_rx.finditer(rt):
                    excerpt = rt[max(0, m.start() - 140) : m.end() + 140]
                    if _NEGATION_SENT_RX.search(excerpt):
                        continue
                    if excl_rx is not None and excl_rx.search(excerpt):
                        continue
                    if req_rx is not None and not req_rx.search(excerpt):
                        continue
                    if tissue_rx.search(excerpt) and (_CELL_NOUN_RX.search(excerpt) or "cell" in tbl_text.lower()):
                        if len(witnesses) < 4:
                            witnesses.append(
                                {
                                    "section": f"Table {tbl.index}",
                                    "quote": excerpt,
                                }
                            )

        if not actively_used or not witnesses:
            continue

        hits.append(
            {
                "rule": "misidentified_cell_line_claim",
                "module": MODULE,
                "tier": "high",
                "score": 0.95,
                "file": filename,
                "evidence": {
                    "cell_line": spec.canonical,
                    "cellosaurus_id": spec.cvcl,
                    "registry_url": f"https://www.cellosaurus.org/{spec.cvcl}",
                    "claimed_tissue": spec.false_tissue_label,
                    "true_origin": spec.true_origin,
                    "active_use_quote": active_use_quote,
                    "witnesses": witnesses,
                    "str_authentication_claims": str_quotes,
                    "disclosed_in_article": False,
                },
            }
        )

    return hits


# ===========================================================================
# RULE 3: antibody_species_or_rrid_conflict
# ===========================================================================

_RRID_AB_RX = re.compile(r"\bRRID\s*[:;]\s*(AB_[A-Za-z0-9]{4,12})\b", re.IGNORECASE)
_PLACEHOLDER_RRID_RX = re.compile(
    r"^AB_(?:0{4,}|123456?|999999?|X{3,}|N/?A|TBD|NONE|PENDING)$", re.IGNORECASE
)

_ANTIBODY_TABLE_RX = re.compile(
    r"\b(?:antibod(?:y|ies)|antisera|primary\s+antibod|key\s+resources?|reagents?\s+and\s+antibodies|"
    r"western\s+blot\s+antibod|immunohistochem\w*\s+antibod|flow\s+cytometr\w*\s+antibod)\b",
    re.IGNORECASE,
)
_CAT_HEADER_RX = re.compile(
    r"\b(?:cat(?:alog(?:ue)?)?\.?\s*(?:no\.?|num(?:ber)?|#)?|product\s*(?:no\.?|id|code|#)|"
    r"order\s*(?:no\.?|#)|item\s*(?:no\.?|#)|identifier|rrid|ref(?:erence)?\s*(?:no\.?|#))\b",
    re.IGNORECASE,
)
_VENDOR_HEADER_RX = re.compile(
    r"\b(?:company|vendor|supplier|source|manufacturer|brand|provider)\b",
    re.IGNORECASE,
)
_TARGET_HEADER_RX = re.compile(
    r"\b(?:antibod(?:y|ies)|antigen|target|protein|marker|reagent|name|specificity|gene)\b",
    re.IGNORECASE,
)
_SECONDARY_OR_TAG_RX = re.compile(
    r"\b(?:secondary|anti[- ]?(?:rabbit|mouse|goat|rat|sheep|donkey|chicken|guinea\s+pig|hamster|"
    r"human\s+ig[gmade]|ig[gmade])|ig[gmade][- ]?(?:hrp|fitc|pe|apc|cy[35]|tritc|alexa)|"
    r"hrp[- ]?conjugated|peroxidase[- ]?conjugated|alexa\s*fluor|isotype\s+control|"
    r"normal\s+(?:rabbit|mouse|goat)\s+igg|dapi|hoechst|phalloidin|streptavidin|biotin|"
    r"anti[- ]?(?:flag|ha|his|6x?his|myc|gfp|egfp|rfp|mcherry|gst|v5|mbp|strep|fc|tag)|"
    r"\b(?:flag|ha|his|6x?his|myc|gfp|egfp|rfp|mcherry|gst|v5)[- ]?tag\b|"
    r"live/?dead|fixable\s+viability|7[- ]?aad|annexin\s*v|propidium\s+iodide)\b",
    re.IGNORECASE,
)
_KIT_OR_PANEL_RX = re.compile(
    r"\b(?:kit|sampler|panel|cocktail|multiplex|array|set\b|assay|buffer|medium|serum|"
    r"primer|sirna|shrna|plasmid|vector|lentivirus|cell\s+line|strain|software|algorithm)\b",
    re.IGNORECASE,
)
_SMALL_MOLECULE_ROW_RX = re.compile(
    r"\b(?:agonist|antagonist|inhibitor|activator|hydrochloride|dihydrochloride|"
    r"sodium\s+salt|trifluoroacetate|mesylate|maleate|sulfate|citrate|hydrate|"
    r"chemical|compound|drug|pharmacolog\w*)\b",
    re.IGNORECASE,
)
_EXPLICIT_AB_ROW_RX = re.compile(
    r"\b(?:anti[- ][A-Za-z0-9]|antibod(?:y|ies)|clone\b|monoclonal|polyclonal|RRID\s*[:;]\s*AB_)\b",
    re.IGNORECASE,
)
# Known Cell Signaling Technology multi-antibody Sampler Kit catalog numbers
_KNOWN_ANTIBODY_KITS: set[str] = {
    "9915", "9926", "9916", "9782", "9953", "9910", "9922", "9913", "9914",
    "9917", "9918", "9919", "9920", "9921", "9923", "9924", "9925", "9927",
    "9928", "9929", "9930", "9931", "9932", "9933", "9934", "9935", "9936",
    "9937", "9938", "9939", "9940", "9941", "9942", "9943", "9944", "9945",
    "9946", "9947", "9948", "9949", "9950", "9951", "9952", "9954", "9955",
    "9956", "9957", "9958", "9959", "9960", "9961", "9962", "9963", "9964",
    "9965", "9966", "9967", "9968", "9969", "9970", "9971", "9972", "9973",
    "9974", "9975", "9976", "9977", "9978", "9979", "9980", "9981", "9982",
    "9983", "9984", "9985", "9986", "9987", "9988", "9989", "9990", "9991",
    "9992", "9993", "9994", "9995", "9996", "9997", "9998", "9999",
    "4445", "8355", "8655", "8352", "9770", "9862", "9863", "9864", "9865",
    "9868", "9869", "9870", "4781", "4782", "12653", "12741", "12742", "12751",
    "12896", "12977", "13406", "13943", "14605", "30835", "37435", "40778",
    "46166", "48506", "51192", "52354", "55312", "56625", "57462", "58894",
    "61213", "63269", "64941", "68265", "73493", "74115", "75640", "77576",
    "78620", "82330", "85156", "86104", "86588", "90249", "91079", "93804",
    "94650", "95185", "97489", "98882",
}

# Vendor canonicalization
_VENDOR_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:cell\s+signaling|cst)\b", re.I), "CST"),
    (re.compile(r"\babcam\b", re.I), "ABCAM"),
    (re.compile(r"\bsanta\s+cruz\b|\bscbt\b", re.I), "SANTA_CRUZ"),
    (re.compile(r"\bproteintech\b", re.I), "PROTEINTECH"),
    (re.compile(r"\b(?:thermo\s*fisher|invitrogen|ebioscience|pierce)\b", re.I), "THERMO"),
    (re.compile(r"\b(?:sigma(?:[- ]?aldrich)?|millipore|merck)\b", re.I), "MILLIPORE_SIGMA"),
    (re.compile(r"\bbiolegend\b", re.I), "BIOLEGEND"),
    (re.compile(r"\b(?:bd\s+biosciences|bd\s+pharmingen|becton\s+dickinson)\b", re.I), "BD"),
    (re.compile(r"\br&d\s+systems?\b", re.I), "RD_SYSTEMS"),
    (re.compile(r"\bnovus\b", re.I), "NOVUS"),
    (re.compile(r"\babclonal\b", re.I), "ABCLONAL"),
    (re.compile(r"\baffinity\b", re.I), "AFFINITY"),
    (re.compile(r"\bwanleibio\b", re.I), "WANLEIBIO"),
    (re.compile(r"\bbioss\b", re.I), "BIOSS"),
    (re.compile(r"\bgenetex\b", re.I), "GENETEX"),
    (re.compile(r"\b(?:beyotime|boster|servicebio|zen[- ]?bio|huabio|huaan|bioworld|sab|signalway|solarbio|elabs?cience|cusabio|bioss|sangon|origene|sino\s+biological)\b", re.I), "OTHER_NAMED"),
    (re.compile(r"\b(?:dako|agilent|roche|ventana|leica|jackson|vector\s+lab|miltenyi|tonbo|bio[- ]?rad|bethyl|active\s+motif|diagenode|abnova|atlas\s+antibodies|aviva|biorbyt|cloud[- ]?clone|epigentek|lifespan|lsbio|mybiosource|prosci|raybiotech|rockland|st\s+john|synaptic\s+systems)\b", re.I), "OTHER_NAMED2"),
]

# Unambiguous vendor-specific catalog formats (when vendor column is absent/unrecognized)
_UNAMBIGUOUS_CAT_RX = re.compile(
    r"^(?:"
    r"ab\d{4,6}|"
    r"sc-\d{4,6}|"
    r"[126]\d{4}-\d-(?:ap|ig)|"
    r"(?:pa|ma)[15]-\d{4,6}|"
    r"nbp\d-\d{4,6}|"
    r"gtx\d{5,6}|"
    r"sab\d{7}|"
    r"hpa\d{6}|"
    r"bs-\d{4,5}r|"
    r"wl\d{4,5}[a-z]?|"
    r"df\d{4}|af\d{4}|bf\d{4}|"
    r"mab\d{3,5}|"
    r"gb1\d{4}"
    r")$",
    re.IGNORECASE,
)

# Valid catalog number token (not a dilution 1:1000, not kDa, not year, not short 1-3 digit number)
_CAT_TOKEN_RX = re.compile(
    r"(?<![A-Za-z0-9:./-])"
    r"(?:"
    r"ab\d{4,6}|"
    r"sc-\d{4,6}|"
    r"[126]\d{4}-\d-(?:AP|Ig)|"
    r"(?:PA|MA)[15]-\d{4,6}|"
    r"NBP\d-\d{4,6}|"
    r"GTX\d{5,6}|"
    r"SAB\d{7}|HPA\d{6}|"
    r"bs-\d{4,5}R|"
    r"WL\d{4,5}[a-z]?|DF\d{4}|AF\d{4}|BF\d{4}|GB1\d{4}|MAB\d{3,5}|"
    r"[A-Z]{1,4}[-#]?\d{4,7}(?:-[A-Z0-9]{1,4})?|"
    r"#\s*\d{4,7}|"
    r"\d{4,7}"
    r")"
    r"(?![A-Za-z0-9:/-])",
    re.IGNORECASE,
)
_NOT_CATALOG_RX = re.compile(
    r"^(?:19\d\d|20[0-3]\d|1000|2000|5000|10000|100000|0+|1234\d*|9999\d*)$"
)
_DILUTION_OR_MW_CTX_RX = re.compile(
    r"(?:1\s*:\s*\d+|\bkda\b|\bmg/ml\b|\bμg/ml\b|\bug/ml\b|\bmin\b|\bhours?\b|\b°c\b)",
    re.IGNORECASE,
)


def _normalize_vendor(text: str) -> str:
    t = _norm_ws(text).translate(DASH_TRANS)
    if not t:
        return ""
    for rx, name in _VENDOR_PATTERNS:
        if rx.search(t):
            if name in {"OTHER_NAMED", "OTHER_NAMED2"}:
                m = rx.search(t)
                return m.group(0).upper().replace(" ", "_") if m else name
            return name
    # Fallback: first meaningful word of vendor cell
    m = re.search(r"[A-Za-z][A-Za-z0-9&.-]{2,}", t)
    return m.group(0).upper() if m else ""


def _extract_catalog_from_cell(cell_text: str) -> str | None:
    """Extract a clean catalog number from a dedicated Catalog/Identifier cell."""
    t = _norm_ws(cell_text).translate(DASH_TRANS)
    if not t or len(t) > 120:
        return None
    # Strip RRIDs and dilutions before extracting catalog
    t_no_rrid = _RRID_AB_RX.sub(" ", t)
    t_clean = re.sub(r"\b1\s*:\s*\d+(?:,\d+)*\b", " ", t_no_rrid)
    t_clean = re.sub(r"\b\d+(?:\.\d+)?\s*kDa\b", " ", t_clean, flags=re.IGNORECASE)
    # Strip "Cat#:" / "Cat. No." / "No." prefixes
    t_clean = re.sub(
        r"\b(?:cat(?:alog(?:ue)?)?\.?\s*(?:no\.?|num(?:ber)?|#)?|no\.?|ref\.?|id)\s*[:#]?\s*",
        " ",
        t_clean,
        flags=re.IGNORECASE,
    )
    matches = [m.group(0).lstrip("#").strip() for m in _CAT_TOKEN_RX.finditer(t_clean)]
    # Keep only valid non-year, non-placeholder tokens
    good: list[str] = []
    for tok in matches:
        canon = re.sub(r"\s+", "", tok).upper()
        # Strip trailing CST letter suffix like "9272S" -> "9272" or "4060T" -> "4060"
        m_cst = re.fullmatch(r"(\d{4,6})[STLP]", canon)
        if m_cst:
            canon = m_cst.group(1)
        if _NOT_CATALOG_RX.match(canon):
            continue
        if len(canon) < 4:
            continue
        # Reject pure digits with < 4 digits or obvious years
        if canon.isdigit() and (len(canon) < 4 or 1980 <= int(canon) <= 2030):
            continue
        # Reject clone IDs like "D1E11" or "EPR1234" only when ambiguous? Actually EPR1234 isn't matched (3 letters+4 digits could be clone!).
        # Guard against clone names like "D2B5", "E2F1", "4A11" -> require >=4 digits if pure digits or known vendor prefix!
        if not _UNAMBIGUOUS_CAT_RX.match(canon) and not canon.isdigit():
            # Require at least 4 consecutive digits in generic alphanumeric catalog IDs
            if not re.search(r"\d{4,}", canon):
                continue
        good.append(canon)
    if len(good) != 1:
        return None
    return good[0]


# Protein target normalization for antibody conflict checking
_AB_TARGET_STRIP_RX = re.compile(
    r"\b(?:anti[- ]?|rabbit|mouse|goat|rat|sheep|donkey|chicken|human|murine|porcine|"
    r"monoclonal|polyclonal|recombinant|primary|antibody|antibodies|ab\b|mab\b|pab\b|"
    r"total|cleaved|full[- ]?length|pro[- ]?|active|mature|precursor|native|pan[- ]?|"
    r"phospho(?:rylated)?[- ]?|acetyl(?:ated)?[- ]?|methyl(?:ated)?[- ]?|ubiquitin\w*|"
    r"wb|ihc|if|icc|fc|facs|ip|chip|elisa|clone\s+\S+|"
    r"fitc|pe|apc|percp|bv\d+|af\d+|alexa\s*fluor\s*\d+|cy[357]|pb|pacific\s+blue|"
    r"conjugated|purified|biotinylated|unconjugated|hrp)\b",
    re.IGNORECASE,
)
_PHOSPHO_SITE_RX = re.compile(
    r"\(\s*(?:ser|thr|tyr|lys|arg|[stykr])\s*\d+(?:\s*/\s*(?:ser|thr|tyr|lys|arg|[stykr])?\s*\d+)*\s*\)|"
    r"\b(?:ser|thr|tyr|lys)\d+\b|\bp[- ]?(?=[A-Z][a-zA-Z0-9])",
    re.IGNORECASE,
)
_PROTEIN_EQUIV_GROUPS: list[set[str]] = _ALIAS_GROUPS + [
    {"ERK", "ERK1", "ERK2", "ERK12", "P4442MAPK", "P4442", "MAPK1", "MAPK3", "MAPK13"},
    {"AKT", "AKT1", "AKT2", "AKT3", "PKB", "AKT123"},
    {"P38", "P38MAPK", "MAPK14", "P38A"},
    {"JNK", "SAPKJNK", "SAPK", "JNK1", "JNK2", "JNK12", "MAPK8", "MAPK9"},
    {"NFKB", "P65", "RELA", "NFKBP65", "NFKB1", "P50", "P105"},
    {"IKB", "IKBA", "NFKBIA", "IKK", "IKKA", "IKKB"},
    {"PI3K", "P85", "P110", "PIK3R1", "PIK3CA", "PI3KP85", "PI3KP110"},
    {"STAT3", "STAT3A", "STAT3B"},
    {"STAT1", "STAT1A", "STAT1B"},
    {"STAT5", "STAT5A", "STAT5B"},
    {"SMAD2", "SMAD3", "SMAD23"},
    {"LC3", "LC3I", "LC3II", "LC3A", "LC3B", "LC3AB", "MAP1LC3B", "MAP1LC3A", "LC3III"},
    {"CASP3", "CASPASE3", "CASP3P17", "CASP3P19"},
    {"CASP1", "CASPASE1", "CASP1P20", "CASP1P10"},
    {"CASP8", "CASPASE8"},
    {"CASP9", "CASPASE9"},
    {"PARP", "PARP1", "PARP89", "PARP116"},
    {"GSDMD", "GSDMDN", "GSDMDFL", "GSDMDC"},
    {"GSDME", "GSDMEN", "GSDMEFL"},
    {"IL1B", "PROIL1B", "IL1BP17", "IL1BETA"},
    {"IL18", "PROIL18"},
    {"H3", "HISTONEH3", "H3K27AC", "H3K4ME3", "H3K9ME3", "H3K27ME3", "H3K36ME3", "H3K9AC", "H3S10P"},
    {"H2AX", "GH2AX", "GAMMAH2AX", "H2AFX"},
    {"H4", "HISTONEH4", "H4K16AC"},
    {"TUBULIN", "ATUBULIN", "BTUBULIN", "ALPHATUBULIN", "BETATUBULIN", "TUBA1A", "TUBB"},
    {"ACTIN", "BACTIN", "BETAACTIN", "ACTB", "PANACTIN"},
    {"GAPDH", "G3PDH"},
    {"MYC", "CMYC"},
    {"JUN", "CJUN"},
    {"FOS", "CFOS"},
    {"SRC", "CSRC"},
    {"KIT", "CKIT", "CD117"},
    {"MET", "CMET"},
    {"BCLXL", "BCL2L1", "BCLX"},
    {"S6", "RPS6", "S6RP"},
    {"S6K", "P70S6K", "RPS6KB1", "S6K1"},
    {"4EBP1", "EIF4EBP1"},
    {"EIF2A", "EIF2ALPHA", "EIF2S1"},
    {"AMPK", "AMPKA", "AMPKALPHA", "PRKAA1", "PRKAA2"},
    {"ACC", "ACC1", "ACACA"},
    {"GSK3", "GSK3B", "GSK3A", "GSK3AB", "GSK3BETA"},
    {"CTNNB1", "BCATENIN", "BETACATENIN"},
    {"CDH1", "ECADHERIN", "ECAD"},
    {"CDH2", "NCADHERIN", "NCAD"},
    {"CDH5", "VECADHERIN", "VECAD", "CD144"},
    {"VIM", "VIMENTIN"},
    {"ACTA2", "ASMA", "ALPHASMA", "SMA"},
    {"PDL1", "CD274", "B7H1"},
    {"PD1", "CD279", "PDCD1"},
    {"CD3", "CD3E", "CD3D", "CD3G"},
    {"CD8", "CD8A", "CD8B"},
    {"CD4", "CD4"},
    {"CD11B", "ITGAM", "MAC1"},
    {"CD11C", "ITGAX"},
    {"CD45", "PTPRC", "CD451", "CD452", "B220", "CD45R"},
    {"CD31", "PECAM1", "PECAM"},
    {"F480", "ADGRE1", "EMR1"},
    {"LY6G", "GR1", "LY6GC", "LY6C"},
    {"MHCII", "HLADR", "IAIE", "H2AB1"},
    {"TJP1", "ZO1"},
    {"OCLN", "OCCLUDIN"},
    {"SQSTM1", "P62"},
    {"BECN1", "BECLIN1"},
    {"HMOX1", "HO1"},
    {"NFE2L2", "NRF2"},
    {"PTGS2", "COX2"},
    {"NOS2", "INOS"},
    {"NOS3", "ENOS"},
    {"HIF1A", "HIF1ALPHA"},
    {"VEGFA", "VEGF"},
    {"TGFB1", "TGFB", "TGFBETA", "TGFBETA1"},
    {"TNF", "TNFA", "TNFALPHA"},
    {"IFNG", "IFNGAMMA"},
    {"NLRP3", "NALP3"},
    {"PYCARD", "ASC"},
    {"TMEM173", "STING", "STING1"},
    {"TBK1", "TBK1"},
    {"IRF3", "IRF3"},
    {"DDIT3", "CHOP", "GADD153"},
    {"HSPA5", "BIP", "GRP78"},
    {"ERN1", "IRE1", "IRE1A"},
    {"EIF2AK3", "PERK"},
    {"BIRC5", "SURVIVIN"},
    {"MKI67", "KI67"},
    {"RBFOX3", "NEUN"},
    {"AIF1", "IBA1"},
    {"DLG4", "PSD95"},
    {"TUBB3", "TUJ1", "BETATUBULINIII"},
    {"SPP1", "OPN", "OSTEOPONTIN"},
    {"COL1A1", "COL1", "COLLAGENI", "COLLAGEN1"},
    {"COL2A1", "COL2", "COLLAGENII", "COLLAGEN2"},
    {"COL3A1", "COL3", "COLLAGENIII", "COLLAGEN3"},
    {"FN1", "FIBRONECTIN"},
    {"SLC7A11", "XCT"},
    {"GPX4", "GPX4"},
    {"TP53", "TRP53", "P53"},
    {"CDKN1A", "P21", "WAF1", "CIP1"},
    {"CDKN2A", "P16", "P16INK4A", "ARF"},
    {"CDKN1B", "P27", "KIP1"},
    {"CCND1", "CYCLIND1"},
    {"CCNB1", "CYCLINB1"},
    {"CCNE1", "CYCLINE1"},
    {"CCNA2", "CYCLINA2"},
    {"MYOD1", "MYOD"},
    {"FOXP3", "FOXP3"},
    {"RORC", "RORGT"},
    {"TBX21", "TBET"},
    {"PRDM1", "BLIMP1"},
    {"TCF7", "TCF1"},
    {"HAVCR2", "TIM3"},
    {"LAG3", "CD223"},
    {"CTLA4", "CD152"},
    {"CD206", "MRC1"},
    {"ARG1", "ARGINASE1"},
    {"CD68", "CD68"},
    {"CD163", "CD163"},
    {"CD86", "CD86"},
    {"CD80", "CD80"},
    {"EGFR", "ERBB1", "HER1"},
    {"ERBB2", "HER2", "NEU"},
    {"MET", "HGFR"},
    {"PDGFRA", "CD140A"},
    {"PDGFRB", "CD140B"},
    {"KDR", "VEGFR2", "FLK1"},
    {"FLT1", "VEGFR1"},
    {"FLT4", "VEGFR3"},
    {"EPCAM", "CD326"},
    {"PROM1", "CD133"},
    {"THY1", "CD90"},
    {"ENG", "CD105"},
    {"NT5E", "CD73"},
    {"CD44", "CD44"},
    {"KRT8", "CK8"},
    {"KRT18", "CK18"},
    {"KRT19", "CK19"},
    {"KRT5", "CK5"},
    {"KRT14", "CK14"},
    {"SNAI1", "SNAIL"},
    {"SNAI2", "SLUG"},
    {"TWIST1", "TWIST"},
    {"ZEB1", "ZEB1"},
    {"PPARGC1A", "PGC1A", "PGC1ALPHA"},
    {"PPARG", "PPARGAMMA"},
    {"PPARA", "PPARALPHA"},
    {"SREBF1", "SREBP1", "SREBP1C"},
    {"SLC2A4", "GLUT4"},
    {"SLC2A1", "GLUT1"},
    {"PNPLA2", "ATGL"},
    {"LIPE", "HSL"},
    {"FASN", "FAS"},
    {"PCK1", "PEPCK"},
    {"G6PC", "G6PASE"},
    {"ADIPOQ", "ADIPONECTIN"},
    {"LEP", "LEPTIN"},
    {"SIRT1", "SIRT1"},
    {"DNM1L", "DRP1"},
    {"PRKN", "PARKIN", "PARK2"},
    {"MFN1", "MFN1"},
    {"MFN2", "MFN2"},
    {"OPA1", "OPA1"},
    {"TOMM20", "TOM20"},
    {"VDAC1", "VDAC", "PORIN"},
    {"CYCS", "CYTC", "CYTOCHROMEC"},
    {"LMNB1", "LAMINB1", "LAMINB"},
    {"LMNA", "LAMINAC", "LAMINA"},
    {"ATP1A1", "NAKATPASE"},
    {"CAV1", "CAVEOLIN1"},
    {"HSP90", "HSP90AA1", "HSP90AB1"},
    {"HSP70", "HSPA1A", "HSPA1B"},
    {"HSP60", "HSPD1"},
    {"HSP27", "HSPB1"},
]

_PROTEIN_EQUIV_MAP: dict[str, int] = {}
for _gid, _grp in enumerate(_PROTEIN_EQUIV_GROUPS):
    for _tok in _grp:
        _PROTEIN_EQUIV_MAP[_tok] = _gid


def _normalize_ab_target(raw_target: str) -> str:
    """Reduce an antibody target cell to a canonical alphanumeric protein key."""
    t = _norm_ws(raw_target).translate(DASH_TRANS)
    # Remove Greek letters -> ASCII equivalents before stripping
    t = (
        t.replace("α", "alpha")
        .replace("β", "beta")
        .replace("γ", "gamma")
        .replace("δ", "delta")
        .replace("κ", "k")
        .replace("Α", "alpha")
        .replace("Β", "beta")
        .replace("Γ", "gamma")
    )
    # Remove catalog/RRID/dilution fragments that sometimes share column 0
    t = _RRID_AB_RX.sub(" ", t)
    t = re.sub(r"\b1\s*:\s*\d+\b", " ", t)
    t = re.sub(r"\(\s*[^)]{1,35}\s*\)", lambda m: "" if re.search(r"ser|thr|tyr|lys|clone|wb|ihc|if|fc|cat|#|kda|1:|rabbit|mouse|goat|human", m.group(0), re.I) else m.group(0), t)
    t = _PHOSPHO_SITE_RX.sub(" ", t)
    t = _AB_TARGET_STRIP_RX.sub(" ", t)
    # Remove leading "p-" / "P-" phospho markers
    t = re.sub(r"(?:^|\s)[pP][- ]+(?=[A-Za-z0-9])", " ", t)
    t = re.sub(r"[^A-Za-z0-9]+", "", t).upper()
    return t


def _targets_are_clearly_different(raw_a: str, raw_b: str) -> bool:
    """True only when two antibody target strings unambiguously denote different proteins."""
    na = _normalize_ab_target(raw_a)
    nb = _normalize_ab_target(raw_b)
    if len(na) < 2 or len(nb) < 2:
        return False
    if na == nb:
        return False
    # Substring containment (e.g., AKT vs AKT1, CASPASE3 vs CLEAVEDCASPASE3, CD4 vs CD4V500, H3 vs H3K27AC)
    if na in nb or nb in na:
        return False
    # Equivalence group check
    ga = _PROTEIN_EQUIV_MAP.get(na)
    gb = _PROTEIN_EQUIV_MAP.get(nb)
    if ga is not None and ga == gb:
        return False
    # Strip trailing isoform/subunit digits or single letter (e.g. STAT5A vs STAT5B, ERK1 vs ERK2, MHC1 vs MHC2, CD45RA vs CD45RO)
    base_a = re.sub(r"(?:[0-9]+[A-Z]?|[AB])$", "", na)
    base_b = re.sub(r"(?:[0-9]+[A-Z]?|[AB])$", "", nb)
    if len(base_a) >= 3 and base_a == base_b:
        return False
    # Token overlap on cleaned words (handles "Rabbit anti-phospho-Akt (Ser473)" vs "Akt (pan)")
    toks_a = {w for w in re.findall(r"[A-Za-z]{2,}\d*|[A-Za-z]+\d+", raw_a.translate(DASH_TRANS).upper()) if w not in {"ANTI", "RABBIT", "MOUSE", "GOAT", "RAT", "HUMAN", "TOTAL", "PHOSPHO", "CLEAVED", "PRO", "ACTIVE", "RECOMBINANT", "MONOCLONAL", "POLYCLONAL", "ANTIBODY", "PROTEIN", "ALPHA", "BETA", "GAMMA", "DELTA", "FACTOR", "RECEPTOR", "CELL", "CELLS", "CLONE", "PRIMARY", "SECONDARY", "IGG", "HRP", "FITC", "APC", "ALEXA", "FLUOR", "BIOTIN", "CONJUGATED"}}
    toks_b = {w for w in re.findall(r"[A-Za-z]{2,}\d*|[A-Za-z]+\d+", raw_b.translate(DASH_TRANS).upper()) if w not in {"ANTI", "RABBIT", "MOUSE", "GOAT", "RAT", "HUMAN", "TOTAL", "PHOSPHO", "CLEAVED", "PRO", "ACTIVE", "RECOMBINANT", "MONOCLONAL", "POLYCLONAL", "ANTIBODY", "PROTEIN", "ALPHA", "BETA", "GAMMA", "DELTA", "FACTOR", "RECEPTOR", "CELL", "CELLS", "CLONE", "PRIMARY", "SECONDARY", "IGG", "HRP", "FITC", "APC", "ALEXA", "FLUOR", "BIOTIN", "CONJUGATED"}}
    if toks_a & toks_b:
        return False
    # Also check equivalence across individual tokens (handles "NF-κB p65" vs "RelA", "p44/42 MAPK (Erk1/2)" vs "ERK1/2")
    gids_a = {_PROTEIN_EQUIV_MAP[w] for w in toks_a if w in _PROTEIN_EQUIV_MAP}
    gids_b = {_PROTEIN_EQUIV_MAP[w] for w in toks_b if w in _PROTEIN_EQUIV_MAP}
    if gids_a & gids_b:
        return False
    return True


def _detect_table_columns(tbl: ParsedTable) -> tuple[int, int, int]:
    """Return (target_col, vendor_col, catalog_col); -1 if not found."""
    target_col = -1
    vendor_col = -1
    cat_col = -1
    for ci, h in enumerate(tbl.headers):
        if cat_col == -1 and _CAT_HEADER_RX.search(h):
            cat_col = ci
        if vendor_col == -1 and _VENDOR_HEADER_RX.search(h):
            vendor_col = ci
        if target_col == -1 and _TARGET_HEADER_RX.search(h):
            target_col = ci
    if target_col == -1 and tbl.headers:
        target_col = 0
    return target_col, vendor_col, cat_col


def _is_antibody_table(tbl: ParsedTable) -> bool:
    meta = f"{tbl.label} {tbl.caption} {tbl.section_title} " + " ".join(tbl.headers)
    if _ANTIBODY_TABLE_RX.search(meta):
        return True
    # Check if table has a Catalog/Identifier column AND multiple rows mentioning antibody vendors or RRID:AB_
    if any(_CAT_HEADER_RX.search(h) for h in tbl.headers):
        ab_rows = 0
        for r in tbl.rows[:30]:
            rt = " ".join(r)
            if _RRID_AB_RX.search(rt) or re.search(
                r"\b(?:cell\s+signaling|cst|abcam|santa\s+cruz|proteintech|biolegend|abclonal|affinity|bd\s+biosciences)\b",
                rt,
                re.IGNORECASE,
            ):
                ab_rows += 1
        if ab_rows >= 3:
            return True
    return False


def _scan_antibody_conflicts(article: ParsedArticle, filename: str) -> list[dict]:
    if article.is_retraction_or_correction:
        return []

    hits: list[dict] = []
    seen_conflict_keys: set[tuple[str, str]] = set()

    # 1. Placeholder RRIDs anywhere in Methods/Tables
    for para in article.paragraphs:
        for m in _RRID_AB_RX.finditer(para.text):
            rrid = m.group(1).upper()
            if _PLACEHOLDER_RRID_RX.match(rrid):
                ck = ("placeholder_rrid", rrid)
                if ck not in seen_conflict_keys:
                    seen_conflict_keys.add(ck)
                    hits.append(
                        {
                            "rule": "antibody_species_or_rrid_conflict",
                            "module": MODULE,
                            "tier": "high",
                            "score": 0.95,
                            "file": filename,
                            "evidence": {
                                "conflict_kind": "placeholder_rrid",
                                "rrid": f"RRID:{rrid}",
                                "quote": para.text[max(0, m.start() - 100) : m.end() + 100],
                                "section": para.section_title or para.section_kind,
                            },
                        }
                    )

    # 2. Antibody tables: duplicate RRID & duplicate (vendor, catalog) for distinct proteins
    rrid_entries: dict[str, list[dict]] = defaultdict(list)
    cat_entries: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for tbl in article.tables:
        if not _is_antibody_table(tbl):
            continue
        if _KIT_OR_PANEL_RX.search(tbl.caption) and "key resource" not in (tbl.caption + " " + tbl.section_title).lower():
            continue

        t_col, v_col, c_col = _detect_table_columns(tbl)
        is_krt = bool(re.search(r"key\s+resources?", f"{tbl.label} {tbl.caption} {tbl.section_title}", re.I))
        in_antibody_section = not is_krt

        for r_idx, row in enumerate(tbl.rows):
            if not row:
                continue
            row_joined = " ".join(row)
            # In Key Resources Tables (STAR Methods), track section subheaders ("Antibodies" vs "Chemicals" / "Oligonucleotides")
            if is_krt:
                non_empty = [c for c in row if c.strip()]
                if len(non_empty) == 1:
                    hdr = non_empty[0].lower()
                    if "antibod" in hdr:
                        in_antibody_section = True
                    elif any(
                        k in hdr
                        for k in (
                            "chemical", "peptide", "commercial", "assay", "cell line",
                            "oligo", "primer", "plasmid", "recombinant", "software",
                            "deposited", "organism", "mouse", "strain", "bacteria", "virus",
                        )
                    ):
                        in_antibody_section = False
                    continue
                if not in_antibody_section:
                    continue

            # Skip secondary antibodies, isotype controls, tag antibodies, kits/samplers,
            # and small-molecule drugs/antagonists lacking antibody markers.
            if _SECONDARY_OR_TAG_RX.search(row_joined) or _KIT_OR_PANEL_RX.search(row_joined):
                continue
            if _SMALL_MOLECULE_ROW_RX.search(row_joined) and not _EXPLICIT_AB_ROW_RX.search(row_joined):
                continue

            # Check placeholder RRIDs in table rows too
            row_rrids = [m.group(1).upper() for m in _RRID_AB_RX.finditer(row_joined)]
            for rrid in row_rrids:
                if _PLACEHOLDER_RRID_RX.match(rrid):
                    ck = ("placeholder_rrid", rrid)
                    if ck not in seen_conflict_keys:
                        seen_conflict_keys.add(ck)
                        hits.append(
                            {
                                "rule": "antibody_species_or_rrid_conflict",
                                "module": MODULE,
                                "tier": "high",
                                "score": 0.95,
                                "file": filename,
                                "evidence": {
                                    "conflict_kind": "placeholder_rrid",
                                    "rrid": f"RRID:{rrid}",
                                    "quote": row_joined[:220],
                                    "section": f"Table {tbl.index}",
                                },
                            }
                        )

            if t_col >= len(row):
                continue
            target_raw = row[t_col].strip()
            if not target_raw or len(target_raw) > 100:
                continue
            if _SECONDARY_OR_TAG_RX.search(target_raw) or _KIT_OR_PANEL_RX.search(target_raw):
                continue

            vendor_raw = row[v_col] if (0 <= v_col < len(row)) else row_joined
            vendor = _normalize_vendor(vendor_raw)

            # Collect RRID entries (globally unique across all vendors)
            if len(row_rrids) == 1:
                rrid = row_rrids[0]
                if not _PLACEHOLDER_RRID_RX.match(rrid):
                    rrid_entries[rrid].append(
                        {
                            "target": target_raw,
                            "vendor": vendor,
                            "table": tbl.index,
                            "row": r_idx + 1,
                            "row_text": row_joined[:240],
                        }
                    )

            # Collect catalog entries (requires explicit catalog column OR unambiguous vendor-prefixed catalog)
            cat_cell = row[c_col] if (0 <= c_col < len(row)) else ""
            cat = _extract_catalog_from_cell(cat_cell) if cat_cell else None
            if cat is None and c_col == -1:
                # Scan non-target cells for unambiguous vendor-prefixed catalog numbers only
                for ci, cell in enumerate(row):
                    if ci == t_col:
                        continue
                    cand = _extract_catalog_from_cell(cell)
                    if cand and _UNAMBIGUOUS_CAT_RX.match(cand):
                        cat = cand
                        break
            if cat is None:
                continue
            if cat in _KNOWN_ANTIBODY_KITS:
                continue
            # Require a known vendor OR an unambiguous vendor-specific catalog prefix
            if not vendor and not _UNAMBIGUOUS_CAT_RX.match(cat):
                continue
            # For pure numeric catalogs (like CST 9272), require an explicit recognized vendor
            if cat.isdigit() and vendor not in {
                "CST", "ABCAM", "SANTA_CRUZ", "PROTEINTECH", "THERMO",
                "MILLIPORE_SIGMA", "BIOLEGEND", "BD", "RD_SYSTEMS", "NOVUS",
                "ABCLONAL", "AFFINITY", "WANLEIBIO", "BIOSS", "GENETEX",
            }:
                continue
            # If the row has a catalog AND a different RRID than another row, track RRID alongside
            cat_key = (vendor or "PREFIXED", cat)
            cat_entries[cat_key].append(
                {
                    "target": target_raw,
                    "vendor": vendor,
                    "catalog": cat,
                    "rrids": row_rrids,
                    "table": tbl.index,
                    "row": r_idx + 1,
                    "row_text": row_joined[:240],
                }
            )

    # Evaluate duplicate RRIDs
    for rrid, entries in rrid_entries.items():
        if len(entries) < 2:
            continue
        distinct_pair = None
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                if _targets_are_clearly_different(entries[i]["target"], entries[j]["target"]):
                    distinct_pair = (entries[i], entries[j])
                    break
            if distinct_pair:
                break
        if distinct_pair:
            a, b = distinct_pair
            ck = ("duplicate_rrid", rrid)
            if ck not in seen_conflict_keys:
                seen_conflict_keys.add(ck)
                hits.append(
                    {
                        "rule": "antibody_species_or_rrid_conflict",
                        "module": MODULE,
                        "tier": "high",
                        "score": 0.95,
                        "file": filename,
                        "evidence": {
                            "conflict_kind": "duplicate_rrid",
                            "rrid": f"RRID:{rrid}",
                            "target_a": a["target"],
                            "target_b": b["target"],
                            "row_a": a["row_text"],
                            "row_b": b["row_text"],
                            "table_a": a["table"],
                            "table_b": b["table"],
                        },
                    }
                )

    # Evaluate duplicate (vendor, catalog) pairs
    for (vendor, cat), entries in cat_entries.items():
        if len(entries) < 2:
            continue
        # If the same catalog appears on >= 5 completely different proteins, it is almost certainly
        # a multi-antibody panel / kit / lot / misparsed column rather than a copy-paste pair!
        distinct_targets: list[dict] = []
        for e in entries:
            if all(_targets_are_clearly_different(e["target"], d["target"]) for d in distinct_targets):
                distinct_targets.append(e)
        if not (2 <= len(distinct_targets) <= 4):
            continue
        a, b = distinct_targets[0], distinct_targets[1]
        # Skip if both rows already triggered duplicate_rrid on the same RRID
        if a["rrids"] and a["rrids"] == b["rrids"] and ("duplicate_rrid", a["rrids"][0]) in seen_conflict_keys:
            continue
        # If both rows have explicit *different* valid RRIDs, catalog column may be a kit/panel ID
        if a["rrids"] and b["rrids"] and set(a["rrids"]).isdisjoint(b["rrids"]):
            continue
        ck = ("duplicate_catalog", f"{vendor}:{cat}")
        if ck not in seen_conflict_keys:
            seen_conflict_keys.add(ck)
            hits.append(
                {
                    "rule": "antibody_species_or_rrid_conflict",
                    "module": MODULE,
                    "tier": "high",
                    "score": 0.95,
                    "file": filename,
                    "evidence": {
                        "conflict_kind": "duplicate_catalog",
                        "vendor": vendor,
                        "catalog": cat,
                        "target_a": a["target"],
                        "target_b": b["target"],
                        "distinct_target_count": len(distinct_targets),
                        "row_a": a["row_text"],
                        "row_b": b["row_text"],
                        "table_a": a["table"],
                        "table_b": b["table"],
                    },
                }
            )

    return hits


# ===========================================================================
# Public entry points
# ===========================================================================


def scan_xml(
    source: Path | str | bytes,
    *,
    filename: str | None = None,
    mouse_gencode: str | Path | None = None,
    human_gencode: str | Path | None = None,
) -> list[dict]:
    """Scan a single JATS XML file or raw XML bytes with all batch_v14 rules."""
    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        fname = filename or "article.xml"
    else:
        p = Path(source)
        if not p.is_file():
            return []
        raw = p.read_bytes()
        fname = filename or p.name

    article = _parse_jats(raw)
    if article is None:
        return []

    hits: list[dict] = []
    hits.extend(
        _scan_mouse_reagents(
            article,
            fname,
            mouse_gencode=mouse_gencode,
            human_gencode=human_gencode,
        )
    )
    hits.extend(_scan_misidentified_cell_lines(article, fname))
    hits.extend(_scan_antibody_conflicts(article, fname))
    return hits


def _iter_xml_inputs(
    files: Iterable[Path | str] | None,
    xml: Path | str | bytes | Iterable[Path | str | bytes] | None,
) -> list[tuple[Path | bytes, str]]:
    out: list[tuple[Path | bytes, str]] = []
    seen_paths: set[str] = set()

    def _add_item(item: Path | str | bytes) -> None:
        if isinstance(item, (bytes, bytearray)):
            out.append((bytes(item), "article.xml"))
            return
        p = Path(item)
        if not p.is_file():
            return
        suf = p.suffix.lower()
        is_xml = suf in XML_SUFFIXES or p.name.lower().endswith((".xml.gz", ".nxml.gz"))
        if not is_xml:
            return
        key = str(p.resolve())
        if key not in seen_paths:
            seen_paths.add(key)
            out.append((p, p.name))

    if xml is not None:
        if isinstance(xml, (Path, str, bytes, bytearray)):
            _add_item(xml)
        else:
            for item in xml:
                _add_item(item)
    if files is not None:
        for item in files:
            _add_item(item)
    return out


def scan_paper(
    files: Sequence[Path | str] | Iterable[Path | str],
    *,
    xml: Path | str | bytes | Iterable[Path | str | bytes] | None = None,
    mouse_gencode: str | Path | None = None,
    human_gencode: str | Path | None = None,
) -> list[dict]:
    """Scan a paper's JATS XML file(s) with all batch_v14 biomedical reagent rules."""
    xml_items = _iter_xml_inputs(files, xml)
    if not xml_items:
        return []
    hits: list[dict] = []
    for item, fname in xml_items:
        try:
            hits.extend(
                scan_xml(
                    item,
                    filename=fname,
                    mouse_gencode=mouse_gencode,
                    human_gencode=human_gencode,
                )
            )
        except Exception as exc:  # noqa: BLE001
            LOG.warning("reagent_bio_v14 failed on %s: %s", fname, exc)
    return hits
