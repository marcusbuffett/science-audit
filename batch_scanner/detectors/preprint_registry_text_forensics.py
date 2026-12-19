"""batch_v14 Preprint-to-Published Diff, Tortured Phrases, LLM Leakage,
Ethics Timelines & Citation/Registry Forensics.

Cleanly split into:
- Offline XML rules (``V14_OFFLINE_RULES``): zero network calls, safe to run in
  ``worker.py`` on every paper via ``scan_paper(files)`` / ``scan_xml(path)``:
    1. ``tortured_phrases_cluster``
    2. ``llm_prompt_leakage``
    3. ``ethics_timeline_impossibility``
- Online cross-check rules (``V14_ONLINE_RULES``): run via ``scan_preprint_pair``,
  ``scan_preprint_batch``, or ``scan_online``:
    4. ``preprint_authorship_swap``
    5. ``preprint_silent_n_or_p_flip``
    6. ``non_us_registry_or_ref_anomaly``
"""

from __future__ import annotations

import calendar
import difflib
import json
import logging
import re
import threading
import time
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote

import requests
from lxml import etree

LOG = logging.getLogger(__name__)

MODULE_NAME = "text_preprint_v14"

V14_OFFLINE_RULES = {
    "tortured_phrases_cluster",
    "llm_prompt_leakage",
    "ethics_timeline_impossibility",
}

V14_ONLINE_RULES = {
    "preprint_authorship_swap",
    "preprint_silent_n_or_p_flip",
    "non_us_registry_or_ref_anomaly",
}

V14_RULES = V14_OFFLINE_RULES | V14_ONLINE_RULES
V14_TEXT_PREPRINT_RULES = V14_RULES

XML_SUFFIXES = {".xml", ".nxml"}

# ---------------------------------------------------------------------------
# Shared Text & JATS XML Utilities
# ---------------------------------------------------------------------------

_NORM_TABLE = str.maketrans({
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
    "\u2009": " ",
    "\u200b": "",
    "\ufeff": "",
})

# Strip short inline double-quoted spans (up to 160 chars) so papers quoting a
# phrase verbatim as an example do not trigger text-forensic detectors.
_INLINE_DOUBLE_QUOTE_RX = re.compile(r'"[^"\n]{1,160}"')
_INLINE_SMART_QUOTE_RX = re.compile(r"\u201c[^\u201d\n]{1,160}\u201d")

_NON_RESEARCH_ARTICLE_TYPES = {
    "retraction",
    "correction",
    "erratum",
    "corrigendum",
    "expression-of-concern",
    "book-review",
    "obituary",
    "calendar",
    "announcement",
    "news",
    "in-brief",
}

_EXCLUDED_BODY_TAGS = {
    "ref-list",
    "back",
    "fn-group",
    "ack",
    "glossary",
    "disp-quote",
    "preformat",
    "code",
    "bio",
    "notes",
    "supplementary-material",
}


def _norm_ws(text: str) -> str:
    if not text:
        return ""
    if not text.isascii():
        text = text.translate(_NORM_TABLE)
    return " ".join(text.split())


def _plain(node: etree._Element | None) -> str:
    if node is None:
        return ""
    return _norm_ws("".join(node.itertext()))


def _iter_clean_text(node: etree._Element | None, skip_tags: set[str]) -> str:
    """Fast C-accelerated text extraction skipping excluded JATS subtrees."""
    if node is None:
        return ""
    parts: list[str] = []
    stack: list[tuple[etree._Element, bool]] = [(node, False)]
    while stack:
        el, visiting_tail = stack.pop()
        if visiting_tail:
            if el.tail:
                parts.append(el.tail)
            continue
        tag = el.tag
        if tag in skip_tags:
            if el.tail:
                parts.append(el.tail)
            continue
        if el.text:
            parts.append(el.text)
        if el.tail:
            stack.append((el, True))
        children = list(el)
        for child in reversed(children):
            stack.append((child, False))
    return _norm_ws(" ".join(parts))


def _extract_front_only(root: etree._Element) -> dict[str, Any]:
    """Lightweight <front>-only extraction for preprint-vs-published pair checks."""
    article_type = (root.get("article-type") or "").strip().lower()
    title_el = root.find("./front/article-meta/title-group/article-title")
    if title_el is None:
        title_el = root.find(".//front//article-title")
    title = _plain(title_el)
    abstract_nodes = root.findall("./front/article-meta/abstract")
    if not abstract_nodes:
        abstract_nodes = root.findall(".//front//abstract")
    abstract_raw = _norm_ws(" ".join(_plain(n) for n in abstract_nodes))
    return {
        "article_type": article_type,
        "title": title,
        "abstract_raw": abstract_raw,
    }


def _strip_inline_quotes(text: str) -> str:
    if not text or ('"' not in text and "\u201c" not in text):
        return text
    if "\u201c" in text:
        text = _INLINE_SMART_QUOTE_RX.sub(" ", text)
    if '"' in text:
        text = _INLINE_DOUBLE_QUOTE_RX.sub(" ", text)
    return " ".join(text.split())


def _parse_jats(xml_bytes: bytes) -> etree._Element | None:
    if not xml_bytes:
        return None
    try:
        root = etree.fromstring(
            xml_bytes,
            etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True),
        )
    except (etree.XMLSyntaxError, ValueError):
        return None
    if isinstance(root.tag, str) and root.tag.startswith("{"):
        for node in root.iter():
            if isinstance(node.tag, str):
                node.tag = etree.QName(node).localname
    if root.tag != "article":
        article = root.find(".//article")
        if article is None:
            return None
        root = article
    return root


def _extract_article_meta(root: etree._Element) -> dict[str, Any]:
    article_type = (root.get("article-type") or "").strip().lower()
    title_el = root.find(".//front//article-title")
    title = _plain(title_el)

    abstract_nodes = root.findall(".//front//abstract")
    abstract = _norm_ws(" ".join(_iter_clean_text(n, _EXCLUDED_BODY_TAGS) for n in abstract_nodes))
    abstract_raw = _norm_ws(" ".join(_plain(n) for n in abstract_nodes))

    keywords = [
        _plain(k)
        for k in root.findall(".//front//kwd-group//kwd")
        if _plain(k)
    ]

    doi = ""
    pmcid = ""
    for aid in root.findall(".//front//article-meta/article-id"):
        id_type = (aid.get("pub-id-type") or "").lower()
        val = _plain(aid)
        if id_type == "doi" and not doi:
            doi = val
        elif id_type in ("pmc", "pmcid") and not pmcid:
            pmcid = val if val.upper().startswith("PMC") else f"PMC{val}"

    journal = _plain(root.find(".//front//journal-meta//journal-title"))

    # Publication & history dates
    history_dates: dict[str, date] = {}
    for dnode in root.findall(".//front//article-meta/history/date"):
        dtype = (dnode.get("date-type") or "").strip().lower()
        parsed = _parse_jats_date_node(dnode)
        if dtype and parsed:
            history_dates[dtype] = parsed

    pub_dates: list[date] = []
    for pnode in root.findall(".//front//article-meta/pub-date"):
        parsed = _parse_jats_date_node(pnode)
        if parsed:
            pub_dates.append(parsed)

    body_el = root.find("./body")
    body_text = _iter_clean_text(body_el, _EXCLUDED_BODY_TAGS) if body_el is not None else ""

    # Section-level paragraphs for targeted inspection (ethics, methods, captions)
    sec_headings = [_plain(t) for t in root.findall("./body//sec/title") if _plain(t)]
    caption_texts = [
        _iter_clean_text(c, _EXCLUDED_BODY_TAGS)
        for c in root.findall(".//fig/caption") + root.findall(".//table-wrap/caption")
    ]
    table_texts = [
        _iter_clean_text(t, _EXCLUDED_BODY_TAGS)
        for t in root.findall(".//table-wrap//table")
    ]

    # Collect ethics / IRB notes that sometimes live in <fn-group> or <notes>
    ethics_notes: list[str] = []
    for node in root.findall(".//back//notes") + root.findall(".//back//fn"):
        txt = _plain(node)
        if txt and re.search(
            r"\b(?:ethic|irb|institutional review|approval|helsinki|consent)\b",
            txt,
            re.IGNORECASE,
        ):
            ethics_notes.append(txt)

    return {
        "article_type": article_type,
        "title": title,
        "abstract": abstract,
        "abstract_raw": abstract_raw,
        "keywords": keywords,
        "doi": doi,
        "pmcid": pmcid,
        "journal": journal,
        "history_dates": history_dates,
        "pub_dates": pub_dates,
        "body_text": body_text,
        "sec_headings": sec_headings,
        "caption_texts": caption_texts,
        "table_texts": table_texts,
        "ethics_notes": ethics_notes,
    }


def _parse_jats_date_node(node: etree._Element) -> date | None:
    y_txt = _plain(node.find("year"))
    m_txt = _plain(node.find("month"))
    d_txt = _plain(node.find("day"))
    if not y_txt or not re.fullmatch(r"\d{4}", y_txt):
        return None
    year = int(y_txt)
    if not (1900 <= year <= 2035):
        return None
    month = 1
    if m_txt:
        if m_txt.isdigit():
            month = max(1, min(12, int(m_txt)))
        else:
            month = _MONTH_MAP.get(m_txt[:3].lower(), 1)
    day = 1
    if d_txt and d_txt.isdigit():
        max_d = calendar.monthrange(year, month)[1]
        day = max(1, min(max_d, int(d_txt)))
    return date(year, month, day)


def _snippet(text: str, start: int, end: int, radius: int = 120) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    prefix = "..." if lo > 0 else ""
    suffix = "..." if hi < len(text) else ""
    return f"{prefix}{text[lo:hi].strip()}{suffix}"


def _make_hit(
    rule: str,
    file_name: str,
    evidence: dict[str, Any],
    *,
    score: float = 0.95,
    tier: str = "high",
) -> dict[str, Any]:
    hit = {
        "rule": rule,
        "module": MODULE_NAME,
        "tier": tier,
        "score": round(float(score), 4),
        "file": file_name,
        "evidence": evidence,
    }
    json.dumps(hit, allow_nan=False)
    return hit


# ---------------------------------------------------------------------------
# Rule 1: tortured_phrases_cluster (Offline XML)
# ---------------------------------------------------------------------------

# Curated high-precision Cabanac Problematic Paper Screener (PPS) tortured
# phrases mapped to their canonical scientific phrase.
#
# Tier A (UNAMBIGUOUS): phrases that essentially never occur in legitimate
# English scientific writing. Trigger on >= 2 distinct tortured phrases OR
# >= 3 occurrences of a single unambiguous phrase.
UNAMBIGUOUS_TORTURED_PHRASES: dict[str, str] = {
    # Medicine / Oncology / Clinical
    "bosom peril": "breast cancer",
    "bosom malignancy": "breast cancer",
    "bosom cancer": "breast cancer",
    "bosom disease": "breast cancer",
    "bosom tumor": "breast tumor",
    "bosom tumour": "breast tumour",
    "bosom malignant growth": "breast cancer",
    "bosom carcinoma": "breast carcinoma",
    "parkinson's infection": "Parkinson's disease",
    "parkinson infection": "Parkinson's disease",
    "alzheimer's infection": "Alzheimer's disease",
    "alzheimer infection": "Alzheimer's disease",
    "cardiovascular breakdown": "heart failure",
    "heart disappointment": "heart failure",
    "cardiovascular disappointment": "heart failure",
    "kidney disappointment": "kidney failure",
    "renal disappointment": "renal failure",
    "liver disappointment": "liver failure",
    "respiratory disappointment": "respiratory failure",
    "organ disappointment": "organ failure",
    "circulatory strain": "blood pressure",
    "glucose bigotry": "glucose intolerance",
    "insusceptible framework": "immune system",
    "insusceptible reaction": "immune response",
    "insusceptible cells": "immune cells",
    "focal apprehensive framework": "central nervous system",
    "focal sensory framework": "central nervous system",
    "mitochondrial brokenness": "mitochondrial dysfunction",
    "endothelial brokenness": "endothelial dysfunction",
    "erectile brokenness": "erectile dysfunction",
    "intellectual brokenness": "cognitive dysfunction",
    "intellectual impedance": "cognitive impairment",
    "intellectual debilitation": "cognitive impairment",
    "provocative cytokines": "inflammatory cytokines",
    "provocative markers": "inflammatory markers",
    "receptive oxygen species": "reactive oxygen species",
    "oxidative pressure": "oxidative stress",
    "anti-infection obstruction": "antibiotic resistance",
    "antimicrobial obstruction": "antimicrobial resistance",
    "insulin obstruction": "insulin resistance",
    "polymerase chain response": "polymerase chain reaction",
    "western smear": "Western blot",
    "northern smear": "Northern blot",
    "southern smear": "Southern blot",
    "stream cytometry": "flow cytometry",
    "compound connected immunosorbent": "enzyme-linked immunosorbent",
    "catalyst connected immunosorbent": "enzyme-linked immunosorbent",
    # AI / Machine Learning / Statistics
    "counterfeit consciousness": "artificial intelligence",
    "counterfeit intelligence": "artificial intelligence",
    "man-made consciousness": "artificial intelligence",
    "man-made brainpower": "artificial intelligence",
    "fake consciousness": "artificial intelligence",
    "counterfeit neural": "artificial neural",
    "counterfeit brain organization": "artificial neural network",
    "fake brain organization": "artificial neural network",
    "convolutional brain organization": "convolutional neural network",
    "convolutional neural organization": "convolutional neural network",
    "profound brain organization": "deep neural network",
    "profound neural organization": "deep neural network",
    "profound neural system": "deep neural network",
    "profound conviction organization": "deep belief network",
    "intermittent neural organization": "recurrent neural network",
    "intermittent brain organization": "recurrent neural network",
    "repetitive brain organization": "recurrent neural network",
    "arbitrary backwoods": "random forest",
    "arbitrary timberland": "random forest",
    "irregular timberland": "random forest",
    "colossal information": "big data",
    "enormous information": "big data",
    "gargantuan information": "big data",
    "signal to clamor": "signal to noise",
    "flag to commotion": "signal to noise",
    "flag to clamor": "signal to noise",
    "signal to commotion": "signal to noise",
    "sign to commotion": "signal to noise",
    "sign to clamor": "signal to noise",
    "fluffy rationale": "fuzzy logic",
    "fluffy logic": "fuzzy logic",
    "fluffy bunching": "fuzzy clustering",
    "fluffy c-implies": "fuzzy c-means",
    "fluffy c-means": "fuzzy c-means",
    "subterranean insect province": "ant colony",
    "subterranean insect settlement": "ant colony",
    "subterranean insect state": "ant colony",
    "underground insect province": "ant colony",
    "mean squared blunder": "mean squared error",
    "mean square blunder": "mean square error",
    "root mean square blunder": "root mean square error",
    "mean outright blunder": "mean absolute error",
    "mean supreme blunder": "mean absolute error",
    "standard blunder": "standard error",
    "bolster vector machine": "support vector machine",
    "help vector machine": "support vector machine",
    "backing vector machine": "support vector machine",
    "uphold vector machine": "support vector machine",
    "support vector gadget": "support vector machine",
    "innocent bayes": "naive Bayes",
    "guileless bayes": "naive Bayes",
    "credulous bayes": "naive Bayes",
    "unsuspecting bayes": "naive Bayes",
    "k-implies bunching": "k-means clustering",
    "k-implies clustering": "k-means clustering",
    "k-signifies bunching": "k-means clustering",
    "chief segment examination": "principal component analysis",
    "head segment examination": "principal component analysis",
    "head part examination": "principal component analysis",
    "essential segment examination": "principal component analysis",
    "hereditary calculation": "genetic algorithm",
    "molecule swarm": "particle swarm",
    "molecule multitude": "particle swarm",
    "back engendering": "backpropagation",
    "back proliferation": "backpropagation",
    "inclination plummet": "gradient descent",
    "angle plummet": "gradient descent",
    "slope plummet": "gradient descent",
    "strategic relapse": "logistic regression",
    "calculated relapse": "logistic regression",
    "straight relapse": "linear regression",
    "fortification learning": "reinforcement learning",
    "disarray grid": "confusion matrix",
    "disarray matrix": "confusion matrix",
    "perplexity grid": "confusion matrix",
    "perplexity matrix": "confusion matrix",
    "recipient working trademark": "receiver operating characteristic",
    "collector working trademark": "receiver operating characteristic",
    "beneficiary working trademark": "receiver operating characteristic",
    "receiver working trademark": "receiver operating characteristic",
    "zone under the bend": "area under the curve",
    "region under the bend": "area under the curve",
    "territory under the bend": "area under the curve",
    "area under the bend": "area under the curve",
    "factually huge": "statistically significant",
    "measurably huge": "statistically significant",
    "factually critical": "statistically significant",
    "measurably critical": "statistically significant",
    "factually noteworthy": "statistically significant",
    "measurably noteworthy": "statistically significant",
    "p-esteem": "p-value",
    "certainty interim": "confidence interval",
    "confidence interim": "confidence interval",
    "bogus positive": "false positive",
    "bogus negative": "false negative",
    "highlight extraction": "feature extraction",
    "highlight determination": "feature selection",
    "dimensionality decrease": "dimensionality reduction",
    "dimensionality lessening": "dimensionality reduction",
    "normal dialect preparing": "natural language processing",
    "characteristic language handling": "natural language processing",
    "common language preparing": "natural language processing",
    "regular dialect handling": "natural language processing",
    "discourse acknowledgment": "speech recognition",
    "face acknowledgment": "face recognition",
    "design acknowledgment": "pattern recognition",
    "object acknowledgment": "object recognition",
    "flag handling": "signal processing",
    "flag processing": "signal processing",
    "remote sensor organize": "wireless sensor network",
    "remote sensor organization": "wireless sensor network",
    "worldwide positioning framework": "global positioning system",
    "worldwide situating framework": "global positioning system",
    "web of things": "Internet of Things",
    "trap of things": "Internet of Things",
    "cloud figuring": "cloud computing",
    "haze figuring": "fog computing",
    "savvy lattice": "smart grid",
    "blame discovery": "fault detection",
    # Chemistry / Materials / Physics / Environment / Engineering
    "sub-atomic docking": "molecular docking",
    "sub-atomic elements": "molecular dynamics",
    "sub-atomic dynamics": "molecular dynamics",
    "sub-atomic weight": "molecular weight",
    "sub-atomic science": "molecular biology",
    "checking electron microscopy": "scanning electron microscopy",
    "examining electron microscopy": "scanning electron microscopy",
    "filtering electron microscopy": "scanning electron microscopy",
    "nuclear power microscopy": "atomic force microscopy",
    "nuclear force microscopy": "atomic force microscopy",
    "x-beam diffraction": "X-ray diffraction",
    "x-beam crystallography": "X-ray crystallography",
    "x-beam fluorescence": "X-ray fluorescence",
    "fourier change infrared": "Fourier transform infrared",
    "a dangerous atmospheric devation": "global warming",
    "an earth-wide temperature boost": "global warming",
    "worldwide temperature alteration": "global warming",
    "nursery gas": "greenhouse gas",
    "nursery gases": "greenhouse gases",
    "nursery impact": "greenhouse effect",
    "squander water": "wastewater",
    "overwhelming metal": "heavy metal",
    "overwhelming metals": "heavy metals",
    "sunlight based vitality": "solar energy",
    "sunlight based energy": "solar energy",
    "sun oriented vitality": "solar energy",
    "sun oriented energy": "solar energy",
    "sustainable vitality": "renewable energy",
    "wind vitality": "wind energy",
    "motor vitality": "kinetic energy",
    "vitality stockpiling": "energy storage",
    "vitality utilization": "energy consumption",
    "vitality productivity": "energy efficiency",
    "lithium-particle battery": "lithium-ion battery",
    "lithium particle battery": "lithium-ion battery",
    "lithium particle batteries": "lithium-ion batteries",
    "limited component strategy": "finite element method",
    "limited component examination": "finite element analysis",
    "limited component analysis": "finite element analysis",
    "limited contrast strategy": "finite difference method",
    "computational liquid elements": "computational fluid dynamics",
    "computational liquid dynamics": "computational fluid dynamics",
    "warmth move": "heat transfer",
    "warmth exchange": "heat transfer",
    "warmth conductivity": "thermal conductivity",
    "warm conductivity": "thermal conductivity",
    "warmth exchanger": "heat exchanger",
    "stage change material": "phase change material",
    "stage change materials": "phase change materials",
    "non-ruinous testing": "non-destructive testing",
    "acoustic outflow": "acoustic emission",
    "surface unpleasantness": "surface roughness",
    "crack durability": "fracture toughness",
    "consumption opposition": "corrosion resistance",
    "consumption obstruction": "corrosion resistance",
    "halfway differential condition": "partial differential equation",
    "customary differential condition": "ordinary differential equation",
    "haphazardly controlled": "randomized controlled",
    "arbitrarily controlled": "randomized controlled",
    "orderly survey": "systematic review",
    "methodical audit": "systematic review",
}

# Tier B (CLUSTER_ONLY): tortured phrases that can occasionally appear in
# specialized legitimate fields (e.g. "cell reinforcement" in foams,
# "choice tree" in decision analysis). Only counted toward a multi-phrase
# cluster (>= 2 distinct phrases, with at least 1 from UNAMBIGUOUS or >= 2
# strong hits).
CLUSTER_ONLY_TORTURED_PHRASES: dict[str, str] = {
    "cell reinforcement": "antioxidant",
    "irregular woodland": "random forest",
    "choice tree": "decision tree",
    "cross-approval": "cross-validation",
    "exchange learning": "transfer learning",
    "information digging": "data mining",
    "pc vision": "computer vision",
    "picture handling": "image processing",
    "picture preparing": "image processing",
    "carbon impression": "carbon footprint",
    "provocative reaction": "inflammatory response",
    "square chain": "blockchain",
    "k-implies": "k-means",
    "fluffy set": "fuzzy set",
    "fluffy framework": "fuzzy system",
    "fake neural": "artificial neural",
    "focal sensory system": "central nervous system",
    "drug obstruction": "drug resistance",
    "medicate obstruction": "drug resistance",
    "yield quality": "yield strength",
    "compressive quality": "compressive strength",
    "flexural quality": "flexural strength",
    "elastic quality": "tensile strength",
}

ALL_TORTURED_PHRASES: dict[str, str] = {
    **UNAMBIGUOUS_TORTURED_PHRASES,
    **CLUSTER_ONLY_TORTURED_PHRASES,
}


# Precomputed normalized phrase index for C-speed substring prefiltering.
# Each entry: (canonical_key, normalized_space_phrase, boundary_regex)
_TORTURED_INDEX: list[tuple[str, str, re.Pattern[str]]] = []
for _phrase in sorted(ALL_TORTURED_PHRASES.keys(), key=len, reverse=True):
    _norm_p = re.sub(r"[\s-]+", " ", _phrase.strip().lower())
    _parts = _norm_p.split(" ")
    _rx = re.compile(
        r"(?<![a-z0-9])" + r"[\s-]+".join(re.escape(w) for w in _parts) + r"(?![a-z0-9])",
        re.IGNORECASE,
    )
    _TORTURED_INDEX.append((_phrase, _norm_p, _rx))

_TORTURED_META_STUDY_RX = re.compile(
    r"\b(?:"
    r"tortured phrases?|"
    r"problematic paper screener|"
    r"paper mills?|"
    r"paraphrasing tools?|"
    r"automated paraphrasing|"
    r"text spinning|"
    r"spinbot|"
    r"synonym substitution|"
    r"scigen|"
    r"cabanac|"
    r"predatory journals?|"
    r"research integrity|"
    r"scientific misconduct|"
    r"retraction watch|"
    r"citation manipulation|"
    r"fake papers?|"
    r"fabricated papers?|"
    r"hijacked journals?"
    r")\b",
    re.IGNORECASE,
)


def _canonical_phrase_key(matched_text: str) -> str:
    norm = re.sub(r"[\s-]+", " ", matched_text.strip().lower())
    if norm in ALL_TORTURED_PHRASES:
        return norm
    # Try matching hyphenated key
    hyph = norm.replace(" ", "-")
    if hyph in ALL_TORTURED_PHRASES:
        return hyph
    for key in ALL_TORTURED_PHRASES:
        if re.sub(r"[\s-]+", " ", key) == norm:
            return key
    return norm


def detect_tortured_phrases(
    meta: dict[str, Any], *, file_name: str = "article.xml"
) -> list[dict[str, Any]]:
    if meta["article_type"] in _NON_RESEARCH_ARTICLE_TYPES:
        return []

    topic_blob = " ".join([meta["title"], meta["abstract_raw"], " ".join(meta["keywords"])])
    if _TORTURED_META_STUDY_RX.search(topic_blob):
        return []

    # Scan abstract + body + captions (excluding back/refs/quotes)
    scan_sections = [
        ("abstract", _strip_inline_quotes(meta["abstract"])),
        ("body", _strip_inline_quotes(meta["body_text"])),
        ("captions", _strip_inline_quotes(" ".join(meta["caption_texts"]))),
    ]

    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, str]]] = {}

    for sec_name, text in scan_sections:
        if not text:
            continue
        # Fast C-speed lowercase + hyphen-to-space fold for substring prefiltering
        text_fold = re.sub(r"[\s-]+", " ", text.lower())
        # Track matched character intervals in this section so longer phrases win
        # over shorter sub-phrases (e.g. "k-implies bunching" over "k-implies").
        occupied: list[tuple[int, int]] = []
        for key, norm_p, rx in _TORTURED_INDEX:
            if norm_p not in text_fold:
                continue
            for m in rx.finditer(text):
                ms, me = m.start(), m.end()
                if any(ms < oe and me > os for os, oe in occupied):
                    continue
                occupied.append((ms, me))
                counts[key] += 1
                ex_list = examples.setdefault(key, [])
                if len(ex_list) < 2:
                    ex_list.append(
                        {
                            "section": sec_name,
                            "matched": m.group(0),
                            "snippet": _snippet(text, ms, me, 100),
                        }
                    )

    if not counts:
        return []

    unambiguous_hits = {k: v for k, v in counts.items() if k in UNAMBIGUOUS_TORTURED_PHRASES}
    total_distinct = len(counts)
    total_occurrences = sum(counts.values())
    max_unambiguous_single = max(unambiguous_hits.values(), default=0)

    # Trigger rules:
    # (a) >= 2 distinct tortured phrases with at least 1 from UNAMBIGUOUS, OR
    # (b) >= 3 distinct cluster-only phrases, OR
    # (c) >= 3 occurrences of a strictly unambiguous phrase.
    triggered = (
        (total_distinct >= 2 and len(unambiguous_hits) >= 1)
        or (total_distinct >= 3)
        or (max_unambiguous_single >= 3)
    )
    if not triggered:
        return []

    score = min(0.99, 0.88 + 0.03 * total_distinct + 0.01 * min(total_occurrences, 5))
    phrases_summary = [
        {
            "phrase": k,
            "canonical_meaning": ALL_TORTURED_PHRASES[k],
            "unambiguous": k in UNAMBIGUOUS_TORTURED_PHRASES,
            "count": v,
            "examples": examples.get(k, []),
        }
        for k, v in counts.most_common(15)
    ]

    return [
        _make_hit(
            "tortured_phrases_cluster",
            file_name,
            {
                "distinct_phrases": total_distinct,
                "unambiguous_distinct": len(unambiguous_hits),
                "total_occurrences": total_occurrences,
                "phrases": phrases_summary,
                "title": meta["title"][:240],
                "journal": meta["journal"],
                "doi": meta["doi"],
                "pmcid": meta["pmcid"],
            },
            score=score,
        )
    ]


# ---------------------------------------------------------------------------
# Rule 2: llm_prompt_leakage (Offline XML)
# ---------------------------------------------------------------------------

LLM_LEAKAGE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("as_an_ai_language_model", re.compile(r"\bas an ai(?: language)? model\b", re.IGNORECASE)),
    ("as_a_large_language_model", re.compile(r"\bas a large language model\b", re.IGNORECASE)),
    ("regenerate_response", re.compile(r"\bregenerate response\b", re.IGNORECASE)),
    (
        "certainly_here_is",
        re.compile(
            r"\bcertainly[,!]\s+here(?:\s+is|\s+are|'s)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sure_here_is_revised",
        re.compile(
            r"\bsure[,!]\s+here(?:\s+is|\s+are|'s)\s+(?:a|an|the)\s+"
            r"(?:revised|rewritten|edited|polished|improved|summary|paraphrased|draft|version|updated|concise|brief)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "of_course_here_is_revised",
        re.compile(
            r"\bof course[,!]\s+here(?:\s+is|\s+are|'s)\s+(?:a|an|the)\s+"
            r"(?:revised|rewritten|edited|polished|improved|summary|paraphrased|draft|version|updated)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sorry_as_an_ai",
        re.compile(r"\bi(?:'m| am)\s+sorry,?\s+(?:but\s+)?as an ai\b", re.IGNORECASE),
    ),
    (
        "cannot_fulfill_request",
        re.compile(r"\bi cannot fulfill this request\b", re.IGNORECASE),
    ),
    (
        "apologize_as_an_ai",
        re.compile(
            r"\bi apologize,?\s+(?:but\s+)?(?:as an ai|i cannot fulfill|i don't have access to real-time)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "knowledge_update_cutoff",
        re.compile(
            r"\b(?:as of my last (?:knowledge )?(?:update|cutoff)|my knowledge cutoff)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "here_is_revised_version",
        re.compile(
            r"\bhere is a (?:revised|rewritten|paraphrased|polished|edited|concise|brief) version of\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_realtime_access",
        re.compile(
            r"\bi (?:don't|do not) have access to real[- ]time (?:information|data|updates)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "i_am_an_ai_assistant",
        re.compile(r"\bi(?:'m| am) an ai(?: language model| assistant)\b", re.IGNORECASE),
    ),
    (
        "feel_free_further_assistance",
        re.compile(
            r"\bfeel free to (?:ask|let me know) if you (?:need|have|would like) (?:any )?"
            r"(?:further|more|additional) (?:assistance|help|revisions|clarification)\b",
            re.IGNORECASE,
        ),
    ),
]

# Strict topic exclusion: papers explicitly studying LLMs / chatbots / AI writing
_LLM_TOPIC_EXCLUSION_RX = re.compile(
    r"\b(?:"
    r"large language models?|"
    r"llms?|"
    r"chatgpt|"
    r"gpt-?3(?:\.5)?|"
    r"gpt-?4[ov]?|"
    r"openai|"
    r"chatbots?|"
    r"conversational (?:ai|agents?|assistants?)|"
    r"generative (?:ai|artificial intelligence|pre-?trained)|"
    r"prompt engineering|"
    r"prompting|"
    r"ai[- ]generated|"
    r"llm[- ]generated|"
    r"machine[- ]generated text|"
    r"synthetic text|"
    r"natural language generation|"
    r"language models?|"
    r"claude\s*(?:2|3|3\.5)?(?=\s+(?:and|or|vs|versus|model|ai|sonnet|opus|haiku))|"
    r"gemini\s+(?:pro|ultra|flash|1\.5|ai|model)|"
    r"llama-?[23]|"
    r"copilot|"
    r"bard(?=\s+(?:and|or|vs|versus|by google|ai|chatbot))|"
    r"turing test|"
    r"ai[- ]assisted writing|"
    r"academic integrity|"
    r"research integrity|"
    r"scientific misconduct|"
    r"retracted articles?|"
    r"reasons for retraction|"
    r"paper mills?|"
    r"tortured phrases?"
    r")\b",
    re.IGNORECASE,
)

# Local context exclusion: verbatim transcript / example / quoted prompt output
# or peer-review / retraction-reason discussion quoting an LLM leak.
_LLM_LOCAL_EXCLUSION_RX = re.compile(
    r"\b(?:"
    r"chatgpt|gpt-?3|gpt-?4|openai|llm|chatbot|prompt|replied|responded|"
    r"answered|generated output|verbatim|example response|sample response|"
    r"model output|ai response|bot responded|participant asked|user asked|"
    r"disclaimer|refusal|jailbreak|red[- ]teaming|"
    r"retract(?:ed|ion)|reasons for retraction|peer review|misconduct|"
    r"fabricated references?|hallucinated"
    r")\b",
    re.IGNORECASE,
)


# Fast lowercase substring anchors matching each LLM_LEAKAGE_PATTERNS entry
_LLM_PATTERN_ANCHORS: list[tuple[str, str, re.Pattern[str]]] = [
    ("as_an_ai_language_model", "as an ai", LLM_LEAKAGE_PATTERNS[0][1]),
    ("as_a_large_language_model", "large language model", LLM_LEAKAGE_PATTERNS[1][1]),
    ("regenerate_response", "regenerate response", LLM_LEAKAGE_PATTERNS[2][1]),
    ("certainly_here_is", "certainly", LLM_LEAKAGE_PATTERNS[3][1]),
    ("sure_here_is_revised", "sure", LLM_LEAKAGE_PATTERNS[4][1]),
    ("of_course_here_is_revised", "of course", LLM_LEAKAGE_PATTERNS[5][1]),
    ("sorry_as_an_ai", "as an ai", LLM_LEAKAGE_PATTERNS[6][1]),
    ("cannot_fulfill_request", "cannot fulfill this request", LLM_LEAKAGE_PATTERNS[7][1]),
    ("apologize_as_an_ai", "apologize", LLM_LEAKAGE_PATTERNS[8][1]),
    ("knowledge_update_cutoff", "knowledge", LLM_LEAKAGE_PATTERNS[9][1]),
    ("here_is_revised_version", "version of", LLM_LEAKAGE_PATTERNS[10][1]),
    ("no_realtime_access", "real", LLM_LEAKAGE_PATTERNS[11][1]),
    ("i_am_an_ai_assistant", "an ai", LLM_LEAKAGE_PATTERNS[12][1]),
    ("feel_free_further_assistance", "feel free to", LLM_LEAKAGE_PATTERNS[13][1]),
]


def detect_llm_prompt_leakage(
    meta: dict[str, Any], *, file_name: str = "article.xml"
) -> list[dict[str, Any]]:
    if meta["article_type"] in _NON_RESEARCH_ARTICLE_TYPES:
        return []

    topic_blob = " ".join(
        [
            meta["title"],
            meta["abstract_raw"],
            " ".join(meta["keywords"]),
            " ".join(meta["sec_headings"]),
        ]
    )
    if _LLM_TOPIC_EXCLUSION_RX.search(topic_blob):
        return []

    sections = [
        ("title", _strip_inline_quotes(meta["title"])),
        ("abstract", _strip_inline_quotes(meta["abstract"])),
        ("body", _strip_inline_quotes(meta["body_text"])),
        ("captions", _strip_inline_quotes(" ".join(meta["caption_texts"]))),
        ("tables", _strip_inline_quotes(" ".join(meta["table_texts"]))),
    ]

    matches: list[dict[str, Any]] = []
    seen_spans: set[tuple[str, int]] = set()

    for sec_name, text in sections:
        if not text:
            continue
        text_lc = text.lower()
        for pat_name, anchor, rx in _LLM_PATTERN_ANCHORS:
            if anchor not in text_lc:
                continue
            for m in rx.finditer(text):
                # Local window guard: skip if nearby text explicitly discusses
                # a chatbot/LLM output or prompt transcript.
                local_ctx = text[max(0, m.start() - 180) : min(len(text), m.end() + 180)]
                if _LLM_LOCAL_EXCLUSION_RX.search(local_ctx):
                    continue
                span_key = (sec_name, m.start() // 20)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    {
                        "pattern": pat_name,
                        "section": sec_name,
                        "matched": m.group(0),
                        "snippet": _snippet(text, m.start(), m.end(), 130),
                    }
                )

    if not matches:
        return []

    score = 0.98 if len(matches) >= 2 else 0.96
    return [
        _make_hit(
            "llm_prompt_leakage",
            file_name,
            {
                "n_matches": len(matches),
                "patterns": sorted({m["pattern"] for m in matches}),
                "matches": matches[:10],
                "title": meta["title"][:240],
                "journal": meta["journal"],
                "doi": meta["doi"],
                "pmcid": meta["pmcid"],
            },
            score=score,
        )
    ]


# ---------------------------------------------------------------------------
# Rule 3: ethics_timeline_impossibility (Offline XML)
# ---------------------------------------------------------------------------

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH_NAMES_RX = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\.?"
)

# Date expressions (ISO, Month Day Year, Day Month Year, Month Year)
_DATE_FULL_RX = re.compile(
    rf"(?:"
    rf"(?P<iso_y>20[0-3]\d|19[89]\d)-(?P<iso_m>0?[1-9]|1[0-2])-(?P<iso_d>0?[1-9]|[12]\d|3[01])|"
    rf"(?P<mdy_m>{_MONTH_NAMES_RX})\s+(?P<mdy_d>[0-3]?\d)(?:st|nd|rd|th)?,?\s+(?P<mdy_y>20[0-3]\d|19[89]\d)|"
    rf"(?P<dmy_d>[0-3]?\d)(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<dmy_m>{_MONTH_NAMES_RX}),?\s+(?P<dmy_y>20[0-3]\d|19[89]\d)|"
    rf"(?P<my_m>{_MONTH_NAMES_RX}),?\s+(?P<my_y>20[0-3]\d|19[89]\d)"
    rf")",
    re.IGNORECASE,
)

# Strict date or bare year for range endpoints
_ENDPOINT_DATE_RX = (
    rf"(?:"
    rf"(?:20[0-3]\d|19[89]\d)-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12]\d|3[01])|"
    rf"{_MONTH_NAMES_RX}\s+[0-3]?\d(?:st|nd|rd|th)?,?\s+(?:20[0-3]\d|19[89]\d)|"
    rf"[0-3]?\d(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_NAMES_RX},?\s+(?:20[0-3]\d|19[89]\d)|"
    rf"{_MONTH_NAMES_RX},?\s+(?:20[0-3]\d|19[89]\d)|"
    rf"(?:20[0-3]\d|19[89]\d)"
    rf")"
)

_ENROLLMENT_RANGE_RX = re.compile(
    rf"\b(?:from|between)\s+(?P<start>{_ENDPOINT_DATE_RX})\s+(?:to|and|through|until|-)\s+(?P<end>{_ENDPOINT_DATE_RX})\b",
    re.IGNORECASE,
)

# Explicit past-tense study conduct / enrollment / recruitment verb in the same sentence
_PAST_ENROLLMENT_VERB_RX = re.compile(
    r"\b(?:"
    r"(?:were|was)\s+(?:prospectively\s+)?(?:enrolled|recruited|included|collected|conducted|"
    r"followed|treated|hospitalized|admitted|diagnosed|screened|randomized|evaluated|examined|"
    r"sampled|measured|assessed|registered|accrued|operated|surveyed|interviewed)|"
    r"(?:we|this study|the study|the trial)\s+(?:prospectively\s+)?(?:enrolled|recruited|"
    r"included|collected|conducted|followed|evaluated|examined|screened|randomized|surveyed)"
    r")\b",
    re.IGNORECASE,
)

_PROSPECTIVE_STUDY_RX = re.compile(
    r"\b(?:"
    r"prospective(?:ly)?\s+(?:cohort|study|trial|randomized|multicenter|multi-center|"
    r"observational|clinical|enrolled|recruited|collected|conducted|interventional)|"
    r"randomized\s+controlled\s+trial|"
    r"randomised\s+controlled\s+trial"
    r")\b",
    re.IGNORECASE,
)

_RETROSPECTIVE_OR_SECONDARY_RX = re.compile(
    r"\b(?:"
    r"retrospective|retrospectively|chart review|medical records?|electronic health records?|"
    r"secondary analysis|post[- ]hoc|biobank|archived|previously collected|"
    r"previously conducted|parent (?:study|trial)|original (?:study|trial)|"
    r"ancillary study|sub-?study|existing (?:cohort|data|dataset)|"
    r"stored samples?|banked|waived|waiver|exempt(?:ed|ion)?|"
    r"de-?identified|anonymized|anonymised|publicly available|"
    r"nhanes|seer|uk biobank|mimic|tcga|gbd|global burden|"
    r"registry data|database study|surveillance data|claims data|"
    r"postmortem|autopsy|cadaver|historical (?:cohort|control|data)|"
    r"systematic review|meta-?analysis|scoping review|literature search|pubmed|embase"
    r")\b",
    re.IGNORECASE,
)

_PROTOCOL_TITLE_RX = re.compile(
    r"\b(?:"
    r"study protocol|trial protocol|protocol for\b|design and rationale|"
    r"rationale and design|research protocol|clinical trial protocol|"
    r"protocol paper|statistical analysis plan"
    r")\b",
    re.IGNORECASE,
)

_FUTURE_OR_PROJECTION_SENT_RX = re.compile(
    r"\b(?:"
    r"will\s+(?:be|enroll|recruit|include|collect|conduct|follow|run|continue|last|span)|"
    r"planned|expected|estimated|anticipated|projected|projection|projections|"
    r"scheduled|ongoing|currently recruiting|aims to|is designed to|to be conducted|"
    r"interim|preliminary|baseline data|data cut-?off|follow-?up is ongoing|"
    r"forecast|forecasts|forecasting|scenario|scenarios|simulation|simulations|"
    r"target(?:ed)?\s+by|sustainable development goals?|who\s+target|"
    r"grant|funded|funding|award|valid until|expir(?:es?|ing|ation)|"
    r"systematic review|meta-?analysis|literature search|searched|pubmed|embase|scopus|web of science|"
    r"climate|emission|warming|cmip[56]|rcp\s*\d|ssp\s*\d|model(?:ed|led|ing|ling)\s+from"
    r")\b",
    re.IGNORECASE,
)

# Explicit IRB/ethics approval date phrasing
_ETHICS_CONTEXT_RX = re.compile(
    r"\b(?:"
    r"ethics\s+committee|ethical\s+(?:committee|board|review|approval|clearance)|"
    r"institutional\s+review\s+board|\birb\b|research\s+ethics|"
    r"human\s+(?:research|subjects)\s+(?:committee|ethics)|"
    r"animal\s+(?:care|ethics|use)\s+committee|\biacuc\b"
    r")\b",
    re.IGNORECASE,
)

_ETHICS_APPROVAL_DATE_RX = re.compile(
    rf"(?:"
    rf"(?:approved|approval(?:\s+was)?\s+(?:granted|obtained|given|received)|"
    rf"cleared|authorized|authorised)[^.;\n]{{0,140}}?\b(?:on|dated)\s+(?P<d1>{_ENDPOINT_DATE_RX})|"
    rf"(?:approved|approval(?:\s+was)?\s+(?:granted|obtained|given|received))\s+in\s+(?P<d4>{_ENDPOINT_DATE_RX})|"
    rf"approval\s+date\s*[:=]?\s*(?P<d2>{_ENDPOINT_DATE_RX})|"
    rf"date\s+of\s+(?:ethics|ethical|irb)?\s*approval\s*[:=]?\s*(?P<d3>{_ENDPOINT_DATE_RX})"
    rf")",
    re.IGNORECASE,
)

_ETHICS_RENEWAL_OR_GUIDELINE_RX = re.compile(
    r"\b(?:"
    r"renew(?:ed|al)?|amend(?:ed|ment)?|re-?approv(?:ed|al)?|exten(?:ded|sion)|"
    r"continuing review|updat(?:ed|e)|revis(?:ed|ion)|modif(?:ied|ication)|"
    r"valid\s+(?:until|through|to)|expir(?:es?|ing|ation)|annual\s+review|"
    r"helsinki|declaration|directive|belmont|cioms|ich[- ]gcp|consort|strobe|arrive|gdpr|hipaa"
    r")\b",
    re.IGNORECASE,
)

_SENT_SPLIT_RX = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+")


def _parse_date_token(token: str, *, is_end: bool = False) -> tuple[date, str] | None:
    """Parse a date token into (date, precision) where precision in {'day','month','year'}."""
    s = _norm_ws(token).strip(" ,.;:")
    if not s:
        return None
    if re.fullmatch(r"(?:20[0-3]\d|19[89]\d)", s):
        y = int(s)
        return (date(y, 12, 31) if is_end else date(y, 1, 1)), "year"
    m = _DATE_FULL_RX.fullmatch(s)
    if not m:
        return None
    if m.group("iso_y"):
        y, mo, d = int(m.group("iso_y")), int(m.group("iso_m")), int(m.group("iso_d"))
        max_d = calendar.monthrange(y, mo)[1]
        if d > max_d:
            return None
        return date(y, mo, d), "day"
    if m.group("mdy_y"):
        y = int(m.group("mdy_y"))
        mo = _MONTH_MAP.get(m.group("mdy_m").rstrip(".").lower())
        d = int(m.group("mdy_d"))
        if not mo:
            return None
        max_d = calendar.monthrange(y, mo)[1]
        if d < 1 or d > max_d:
            return None
        return date(y, mo, d), "day"
    if m.group("dmy_y"):
        y = int(m.group("dmy_y"))
        mo = _MONTH_MAP.get(m.group("dmy_m").rstrip(".").lower())
        d = int(m.group("dmy_d"))
        if not mo:
            return None
        max_d = calendar.monthrange(y, mo)[1]
        if d < 1 or d > max_d:
            return None
        return date(y, mo, d), "day"
    if m.group("my_y"):
        y = int(m.group("my_y"))
        mo = _MONTH_MAP.get(m.group("my_m").rstrip(".").lower())
        if not mo:
            return None
        d = calendar.monthrange(y, mo)[1] if is_end else 1
        return date(y, mo, d), "month"
    return None


def _lower_bound_date(token: str) -> tuple[date, str] | None:
    """Earliest possible calendar date consistent with token (conservative for future checks)."""
    return _parse_date_token(token, is_end=False)


def detect_ethics_timeline_impossibility(
    meta: dict[str, Any], *, file_name: str = "article.xml"
) -> list[dict[str, Any]]:
    if meta["article_type"] in _NON_RESEARCH_ARTICLE_TYPES:
        return []
    if _PROTOCOL_TITLE_RX.search(meta["title"]):
        return []

    # Reference manuscript timeline date: use latest of received/rev-recd/accepted
    # so revisions during peer review are never flagged.
    hist = meta["history_dates"]
    ref_candidates: list[tuple[str, date]] = []
    for k in ("accepted", "rev-recd", "received"):
        if k in hist:
            ref_candidates.append((k, hist[k]))
    if not ref_candidates:
        # Fallback to earliest pub_date only if history dates are absent
        if meta["pub_dates"]:
            ref_candidates.append(("pub_date", min(meta["pub_dates"])))

    ref_date_label, ref_date = (
        max(ref_candidates, key=lambda kv: kv[1]) if ref_candidates else ("", None)
    )

    full_text = _norm_ws(
        " ".join([meta["abstract"], meta["body_text"], " ".join(meta["ethics_notes"])])
    )
    if not full_text:
        return []

    sentences = _SENT_SPLIT_RX.split(full_text)

    # 1. Extract completed enrollment/collection windows (past-tense, non-future)
    enrollment_windows: list[dict[str, Any]] = []
    for sent in sentences:
        if len(sent) > 900:
            continue
        sent_lc = sent.lower()
        if "from " not in sent_lc and "between " not in sent_lc:
            continue
        if not _PAST_ENROLLMENT_VERB_RX.search(sent):
            continue
        if _FUTURE_OR_PROJECTION_SENT_RX.search(sent):
            continue
        for m in _ENROLLMENT_RANGE_RX.finditer(sent):
            start_parsed = _parse_date_token(m.group("start"), is_end=False)
            end_low = _lower_bound_date(m.group("end"))
            end_high = _parse_date_token(m.group("end"), is_end=True)
            if not start_parsed or not end_low or not end_high:
                continue
            start_dt, start_prec = start_parsed
            end_dt_lo, end_prec = end_low
            end_dt_hi, _ = end_high
            if end_dt_hi < start_dt:
                continue
            enrollment_windows.append(
                {
                    "start_raw": m.group("start"),
                    "end_raw": m.group("end"),
                    "start_date": start_dt,
                    "end_date_lo": end_dt_lo,
                    "end_date_hi": end_dt_hi,
                    "end_precision": end_prec,
                    "sentence": sent[:360],
                }
            )

    # 2. Sub-rule (b): Impossible future study completion date > 90 days after
    #    manuscript acceptance/revision/receipt.
    anomalies: list[dict[str, Any]] = []
    if ref_date is not None and enrollment_windows:
        for win in enrollment_windows:
            # Use conservative lower bound of end date: e.g. "2026" means at least 2026-01-01,
            # "October 2025" means at least 2025-10-01.
            delta_days = (win["end_date_lo"] - ref_date).days
            if delta_days > 90:
                # Guard against obvious historical citation ranges (e.g. 1990-2030)
                if win["end_date_lo"].year > ref_date.year + 6:
                    continue
                anomalies.append(
                    {
                        "subtype": "future_completion_after_acceptance",
                        "enrollment_start": win["start_raw"],
                        "enrollment_end": win["end_raw"],
                        "enrollment_end_lower_bound": win["end_date_lo"].isoformat(),
                        "manuscript_ref_type": ref_date_label,
                        "manuscript_ref_date": ref_date.isoformat(),
                        "days_after_ref": delta_days,
                        "sentence": win["sentence"],
                    }
                )
                break

    # 3. Sub-rule (a): Claimed PROSPECTIVE study whose explicit ethics approval
    #    date is strictly AFTER enrollment ended (or after manuscript receipt),
    #    strictly excluding retrospective/chart-review/secondary/waiver studies.
    #    Scope retro/secondary check to title, abstract, and enrollment/ethics
    #    sentences (NOT the Discussion section citing prior retrospective studies).
    header_plus_methods = f"{meta['title']} {meta['abstract']} {meta['body_text'][:6000]}"
    is_prospective = bool(_PROSPECTIVE_STUDY_RX.search(header_plus_methods))
    enroll_sents_blob = " ".join(w["sentence"] for w in enrollment_windows)
    study_design_blob = f"{meta['title']} {meta['abstract']} {enroll_sents_blob} {' '.join(meta['ethics_notes'])}"
    has_retro_or_secondary = bool(_RETROSPECTIVE_OR_SECONDARY_RX.search(study_design_blob))

    if is_prospective and not has_retro_or_secondary and enrollment_windows:
        latest_enroll_end = max(w["end_date_hi"] for w in enrollment_windows)
        latest_win = max(enrollment_windows, key=lambda w: w["end_date_hi"])

        ethics_dates: list[dict[str, Any]] = []
        for sent in sentences:
            if len(sent) > 900:
                continue
            if not _ETHICS_CONTEXT_RX.search(sent):
                continue
            if _ETHICS_RENEWAL_OR_GUIDELINE_RX.search(sent):
                continue
            if _RETROSPECTIVE_OR_SECONDARY_RX.search(sent):
                # Ethics statement itself mentions retrospective/waiver/secondary -> abort
                ethics_dates = []
                break
            for m in _ETHICS_APPROVAL_DATE_RX.finditer(sent):
                tok = m.group("d1") or m.group("d2") or m.group("d3") or m.group("d4")
                if not tok:
                    continue
                parsed = _lower_bound_date(tok)
                if not parsed:
                    continue
                dt, prec = parsed
                ethics_dates.append(
                    {
                        "raw": tok,
                        "date_lo": dt,
                        "precision": prec,
                        "sentence": sent[:360],
                    }
                )

        if ethics_dates:
            # Use the earliest approval date in case multiple approvals/amendments exist
            earliest_irb = min(ethics_dates, key=lambda x: x["date_lo"])
            gap_after_enroll = (earliest_irb["date_lo"] - latest_enroll_end).days
            if gap_after_enroll > 90:
                anomalies.append(
                    {
                        "subtype": "prospective_irb_after_study_end",
                        "irb_approval_raw": earliest_irb["raw"],
                        "irb_approval_date": earliest_irb["date_lo"].isoformat(),
                        "enrollment_start": latest_win["start_raw"],
                        "enrollment_end": latest_win["end_raw"],
                        "enrollment_end_date": latest_enroll_end.isoformat(),
                        "days_after_enrollment_end": gap_after_enroll,
                        "irb_sentence": earliest_irb["sentence"],
                        "enrollment_sentence": latest_win["sentence"],
                    }
                )

    if not anomalies:
        return []

    return [
        _make_hit(
            "ethics_timeline_impossibility",
            file_name,
            {
                "anomalies": anomalies,
                "subtypes": [a["subtype"] for a in anomalies],
                "history_dates": {k: v.isoformat() for k, v in hist.items()},
                "title": meta["title"][:240],
                "journal": meta["journal"],
                "doi": meta["doi"],
                "pmcid": meta["pmcid"],
            },
            score=0.93,
        )
    ]


# ---------------------------------------------------------------------------
# Offline Entry Points (Zero Network Calls)
# ---------------------------------------------------------------------------


def scan_xml_bytes(
    xml_bytes: bytes, *, file_name: str = "article.xml"
) -> list[dict[str, Any]]:
    """Run all V14 offline XML rules against JATS XML bytes (zero network calls)."""
    root = _parse_jats(xml_bytes)
    if root is None:
        return []
    meta = _extract_article_meta(root)
    hits: list[dict[str, Any]] = []
    for detector in (
        detect_tortured_phrases,
        detect_llm_prompt_leakage,
        detect_ethics_timeline_impossibility,
    ):
        try:
            hits.extend(detector(meta, file_name=file_name))
        except Exception as exc:  # noqa: BLE001
            LOG.warning("v14 offline %s failed on %s: %s", detector.__name__, file_name, exc)
    return hits


def scan_xml(xml_path: Path | str) -> list[dict[str, Any]]:
    """Run all V14 offline XML rules on a JATS XML file path."""
    path = Path(xml_path)
    return scan_xml_bytes(path.read_bytes(), file_name=path.name)


def scan_paper(files: Iterable[Path | str] | Path | str) -> list[dict[str, Any]]:
    """Run all V14 offline rules on a paper's local files (safe for worker.py)."""
    if isinstance(files, (str, Path)):
        file_list = [Path(files)]
    else:
        file_list = [Path(f) for f in files]

    hits: list[dict[str, Any]] = []
    for f in file_list:
        if f.suffix.lower() not in XML_SUFFIXES:
            continue
        if not f.is_file():
            continue
        hits.extend(scan_xml(f))
    return hits


# ---------------------------------------------------------------------------
# Rule 4: preprint_authorship_swap (Online / Pairwise)
# ---------------------------------------------------------------------------

_TRANSLIT_MAP = str.maketrans(
    {
        "ß": "ss",
        "ø": "o",
        "Ø": "o",
        "ł": "l",
        "Ł": "l",
        "đ": "d",
        "Đ": "d",
        "æ": "ae",
        "Æ": "ae",
        "œ": "oe",
        "Œ": "oe",
        "þ": "th",
        "Þ": "th",
        "ð": "d",
        "Ð": "d",
    }
)

_UMLAUT_MAP = {
    "ä": "ae",
    "ö": "oe",
    "ü": "ue",
    "Ä": "ae",
    "Ö": "oe",
    "Ü": "ue",
}

_CONSORTIUM_RX = re.compile(
    r"\b(?:"
    r"consortium|collaborators?|investigators?|study group|working group|"
    r"research group|task force|initiative|alliance|network|committee|"
    r"cohort|biobank|team|project|panel|registry|society|association|"
    r"et\s+al\.?"
    r")\b",
    re.IGNORECASE,
)

_SURNAME_PARTICLES = {"de", "del", "della", "da", "di", "van", "von", "der", "den", "la", "le", "du", "dos", "das", "el", "al", "ben", "st", "san"}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are",
    "have", "has", "had", "been", "being", "their", "these", "those", "into",
    "over", "under", "between", "among", "during", "after", "before", "through",
    "using", "used", "study", "studies", "results", "result", "method", "methods",
    "conclusion", "conclusions", "background", "objective", "objectives", "data",
    "analysis", "analyses", "showed", "found", "observed", "associated", "also",
    "both", "than", "more", "most", "such", "other", "well", "while", "where",
    "when", "which", "who", "what", "but", "not", "can", "may", "could", "would",
    "our", "here", "however", "although", "within", "across", "compared",
}


def _ascii_fold(text: str) -> str:
    if not text:
        return ""
    s = text.translate(_TRANSLIT_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z\s-]", " ", s.lower()).strip()


def _umlaut_fold(text: str) -> str:
    if not text:
        return ""
    s = "".join(_UMLAUT_MAP.get(ch, ch) for ch in text)
    return _ascii_fold(s)


def _surname_tokens(surname: str) -> list[str]:
    folded = _ascii_fold(surname)
    toks = [t for t in re.split(r"[\s-]+", folded) if t and len(t) >= 2]
    core = [t for t in toks if t not in _SURNAME_PARTICLES]
    return core or toks


def _parse_biorxiv_authors(raw: str) -> tuple[list[dict[str, str]], bool]:
    """Parse bioRxiv 'Surname, I.; Surname2, J. K.' author string.

    Returns (authors, has_consortium_or_truncated).
    """
    if not raw or not raw.strip():
        return [], True
    s = _norm_ws(raw)
    truncated = s.endswith("...") or "et al" in s.lower()
    has_consortium = bool(_CONSORTIUM_RX.search(s))
    parts = [p.strip() for p in s.split(";") if p.strip()]
    authors: list[dict[str, str]] = []
    for p in parts:
        if _CONSORTIUM_RX.search(p):
            has_consortium = True
            continue
        if "," in p:
            fam, giv = p.split(",", 1)
            surname = fam.strip()
            given = giv.strip()
        else:
            toks = p.split()
            if not toks:
                continue
            surname = toks[-1]
            given = " ".join(toks[:-1])
        if not _ascii_fold(surname):
            continue
        authors.append({"surname": surname, "given": given, "raw": p})
    return authors, (has_consortium or truncated)


def _extract_published_authors_from_jats(
    root: etree._Element,
) -> tuple[list[dict[str, Any]], bool]:
    """Extract ordered published authors and corresponding flags from JATS XML."""
    authors: list[dict[str, Any]] = []
    has_consortium = False

    # Only scan <article-meta> contrib-groups (avoid sub-articles/comments)
    article_meta = root.find("./front/article-meta")
    if article_meta is None:
        return [], True

    corresp_text = _norm_ws(
        " ".join(_plain(c) for c in article_meta.findall(".//author-notes/corresp"))
    )
    corresp_folded = _ascii_fold(corresp_text)

    for cg in article_meta.findall("./contrib-group"):
        cg_type = (cg.get("content-type") or "").lower()
        if any(k in cg_type for k in ("editor", "reviewer", "collab", "consortium")):
            if "collab" in cg_type or "consortium" in cg_type:
                has_consortium = True
            continue
        for contrib in cg.findall("./contrib"):
            ctype = (contrib.get("contrib-type") or "author").lower()
            if ctype != "author":
                continue
            collab = contrib.find("collab")
            if collab is not None:
                has_consortium = True
                continue
            name_el = contrib.find("name")
            if name_el is None:
                name_el = contrib.find("string-name")
            if name_el is None:
                continue
            surname = _plain(name_el.find("surname"))
            given = _plain(name_el.find("given-names"))
            if not surname:
                raw_name = _plain(name_el)
                toks = raw_name.split()
                if not toks:
                    continue
                surname = toks[-1]
                given = " ".join(toks[:-1])
            if _CONSORTIUM_RX.search(f"{given} {surname}"):
                has_consortium = True
                continue

            is_corresp = (contrib.get("corresp") or "").lower() == "yes"
            if not is_corresp:
                for xref in contrib.findall("xref"):
                    if (xref.get("ref-type") or "").lower() == "corresp":
                        is_corresp = True
                        break
            if not is_corresp and corresp_folded:
                stoks = _surname_tokens(surname)
                if stoks and any(len(t) >= 4 and re.search(rf"\b{re.escape(t)}\b", corresp_folded) for t in stoks):
                    is_corresp = True

            if not _ascii_fold(surname):
                continue
            authors.append(
                {
                    "surname": surname,
                    "given": given,
                    "corresp": is_corresp,
                }
            )

    return authors, has_consortium


def _extract_published_authors_from_crossref(
    crossref_msg: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    raw_authors = crossref_msg.get("author") or []
    authors: list[dict[str, Any]] = []
    has_consortium = False
    for a in raw_authors:
        if "name" in a and not a.get("family"):
            has_consortium = True
            continue
        surname = (a.get("family") or "").strip()
        given = (a.get("given") or "").strip()
        if not surname:
            continue
        if _CONSORTIUM_RX.search(f"{given} {surname}"):
            has_consortium = True
            continue
        authors.append({"surname": surname, "given": given, "corresp": False})
    return authors, has_consortium


def _author_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Return similarity score in [0, 1] between two author records.

    Handles diacritics, German umlaut transliteration, hyphenated/compound
    surnames, minor spelling typos, and East Asian surname/given-name swaps.
    """
    sa_f = _ascii_fold(a.get("surname", ""))
    sb_f = _ascii_fold(b.get("surname", ""))
    if not sa_f or not sb_f:
        return 0.0
    if sa_f == sb_f:
        return 1.0

    # Umlaut transliteration match (Müller <-> Mueller)
    sa_u = _umlaut_fold(a.get("surname", ""))
    sb_u = _umlaut_fold(b.get("surname", ""))
    if sa_u == sb_u:
        return 0.98

    # Compact without spaces/hyphens (De La Cruz <-> Delacruz)
    sa_c = re.sub(r"[\s-]+", "", sa_f)
    sb_c = re.sub(r"[\s-]+", "", sb_f)
    if sa_c == sb_c:
        return 0.97

    # Compound / hyphenated surname token overlap (e.g. "Garcia-Lopez" vs "Garcia")
    ta = set(_surname_tokens(a.get("surname", "")))
    tb = set(_surname_tokens(b.get("surname", "")))
    common_toks = [t for t in (ta & tb) if len(t) >= 3]
    if common_toks:
        return 0.92

    # Fuzzy ratio on folded and umlaut-folded surnames
    ratio = max(
        difflib.SequenceMatcher(None, sa_c, sb_c).ratio(),
        difflib.SequenceMatcher(None, re.sub(r"[\s-]+", "", sa_u), re.sub(r"[\s-]+", "", sb_u)).ratio(),
    )
    if ratio >= 0.80:
        return ratio

    # East Asian or parsing surname/given-name swap check:
    # e.g., preprint "Wei, Z." vs published given="Wei" surname="Zhang"
    ga_f = _ascii_fold(a.get("given", ""))
    gb_f = _ascii_fold(b.get("given", ""))
    ga_toks = [t for t in re.split(r"[\s.-]+", ga_f) if t]
    gb_toks = [t for t in re.split(r"[\s.-]+", gb_f) if t]

    if ga_toks and gb_toks:
        # Check if a.surname appears in b.given AND b.surname initial matches a.given initial
        if (
            any(len(t) >= 2 and t == sa_c for t in gb_toks)
            and sb_c
            and ga_toks[0][0] == sb_c[0]
        ):
            return 0.88
        if (
            any(len(t) >= 2 and t == sb_c for t in ga_toks)
            and sa_c
            and gb_toks[0][0] == sa_c[0]
        ):
            return 0.88
        # Patronymic / Indian initial-surname swap: e.g. preprint "KL, Ashalatha" vs
        # published surname="Ashalatha", given="K. L." (or "KL")
        ga_initials = "".join(t[0] for t in ga_toks)
        gb_initials = "".join(t[0] for t in gb_toks)
        if len(sa_c) <= 3 and (sa_c == gb_initials or sa_c == "".join(gb_toks)):
            if any(len(t) >= 3 and t == sb_c for t in ga_toks):
                return 0.88
        if len(sb_c) <= 3 and (sb_c == ga_initials or sb_c == "".join(ga_toks)):
            if any(len(t) >= 3 and t == sa_c for t in gb_toks):
                return 0.88
        # Full given-name exact match + same first letter of surname (helps with heavy transliteration)
        if len(ga_toks[0]) >= 4 and ga_toks[0] == gb_toks[0] and sa_c[0] == sb_c[0] and ratio >= 0.65:
            return 0.84

    return ratio if ratio >= 0.80 else 0.0


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", _ascii_fold(text))
    return {w for w in words if w not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _match_author_lists(
    pre_authors: list[dict[str, Any]], pub_authors: list[dict[str, Any]], threshold: float = 0.80
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Greedy maximum-similarity 1-to-1 matching between preprint and published authors."""
    scored: list[tuple[float, int, int]] = []
    for i, pa in enumerate(pre_authors):
        for j, qa in enumerate(pub_authors):
            sim = _author_similarity(pa, qa)
            if sim >= threshold:
                scored.append((sim, i, j))
    scored.sort(key=lambda x: -x[0])

    used_pre: set[int] = set()
    used_pub: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for sim, i, j in scored:
        if i in used_pre or j in used_pub:
            continue
        used_pre.add(i)
        used_pub.add(j)
        pairs.append((i, j, sim))
    return pairs, used_pre, used_pub


def _name_matches_any(target: dict[str, Any], pool: list[dict[str, Any]], threshold: float = 0.80) -> bool:
    return any(_author_similarity(target, cand) >= threshold for cand in pool)


def detect_preprint_authorship_swap(
    preprint_meta: dict[str, Any],
    published_authors: list[dict[str, Any]],
    *,
    pub_has_consortium: bool = False,
    published_title: str = "",
    published_abstract: str = "",
    published_article_type: str = "",
    file_name: str = "article.xml",
) -> list[dict[str, Any]]:
    if published_article_type in _NON_RESEARCH_ARTICLE_TYPES or published_article_type in {
        "editorial",
        "letter",
        "commentary",
        "reply",
    }:
        return []

    raw_pre_authors = preprint_meta.get("preprint_authors") or preprint_meta.get("authors") or ""
    pre_authors, pre_has_consortium = _parse_biorxiv_authors(raw_pre_authors)

    if pre_has_consortium or pub_has_consortium:
        return []
    if len(pre_authors) < 2 or len(published_authors) < 2:
        return []
    if len(pre_authors) > 20 or len(published_authors) > 20:
        return []

    # Guard against bioRxiv API mislinkage (linking two unrelated papers)
    pre_title = preprint_meta.get("preprint_title") or preprint_meta.get("title") or ""
    pre_abs = preprint_meta.get("preprint_abstract") or preprint_meta.get("abstract") or ""
    title_jac = _jaccard(_content_words(pre_title), _content_words(published_title))
    abs_jac = _jaccard(_content_words(pre_abs), _content_words(published_abstract))
    if published_title and title_jac < 0.15 and (not published_abstract or abs_jac < 0.12):
        return []

    matched_pairs, used_pre, used_pub = _match_author_lists(pre_authors, published_authors)
    n_matched = len(matched_pairs)
    removed_pre = [pre_authors[i] for i in range(len(pre_authors)) if i not in used_pre]
    added_pub = [published_authors[j] for j in range(len(published_authors)) if j not in used_pub]

    denom = len(pre_authors) + len(published_authors)
    turnover = 1.0 - (2.0 * n_matched / denom)

    # Check first author complete replacement (neither first author appears anywhere in the other list)
    first_replaced = (
        not _name_matches_any(pre_authors[0], published_authors)
        and not _name_matches_any(published_authors[0], pre_authors)
    )

    # Check corresponding / last author complete replacement
    pre_corresp_raw = (
        preprint_meta.get("preprint_author_corresponding")
        or preprint_meta.get("author_corresponding")
        or ""
    ).strip()
    pre_senior_pool = [pre_authors[-1]]
    if pre_corresp_raw and not _CONSORTIUM_RX.search(pre_corresp_raw):
        toks = pre_corresp_raw.split()
        if toks:
            pre_senior_pool.append({"surname": toks[-1], "given": " ".join(toks[:-1])})

    pub_corresps = [a for a in published_authors if a.get("corresp")]
    pub_senior_pool = list(pub_corresps) + [published_authors[-1]]

    last_or_corresp_replaced = (
        all(not _name_matches_any(a, published_authors) for a in pre_senior_pool)
        and all(not _name_matches_any(a, pre_authors) for a in pub_senior_pool)
    )

    # Married-name / co-author stability safety: for first+last replacement, ensure
    # at least 2 distinct preprint authors were removed (prevents a 1-person rename
    # when first == corresponding in a 2-author paper).
    criterion_first_and_last = (
        first_replaced
        and last_or_corresp_replaced
        and len(removed_pre) >= 2
        and len(added_pub) >= 2
    )
    criterion_bulk_swap = (
        len(added_pub) >= 3
        and len(removed_pre) >= 2
        and turnover >= 0.50
    )

    if not (criterion_first_and_last or criterion_bulk_swap):
        return []

    reasons: list[str] = []
    if criterion_first_and_last:
        reasons.append("first_and_last_or_corresponding_replaced")
    if criterion_bulk_swap:
        reasons.append("bulk_author_turnover_ge_50pct")

    score = 0.97 if (criterion_first_and_last and turnover >= 0.50) else 0.93
    return [
        _make_hit(
            "preprint_authorship_swap",
            file_name,
            {
                "reasons": reasons,
                "preprint_doi": preprint_meta.get("preprint_doi", ""),
                "published_doi": preprint_meta.get("published_doi", ""),
                "preprint_platform": preprint_meta.get("preprint_platform", ""),
                "published_journal": preprint_meta.get("published_journal", ""),
                "preprint_date": preprint_meta.get("preprint_date", ""),
                "published_date": preprint_meta.get("published_date", ""),
                "preprint_title": pre_title[:240],
                "published_title": published_title[:240],
                "title_jaccard": round(title_jac, 3),
                "abstract_jaccard": round(abs_jac, 3),
                "n_preprint_authors": len(pre_authors),
                "n_published_authors": len(published_authors),
                "n_matched_authors": n_matched,
                "n_removed_preprint": len(removed_pre),
                "n_added_published": len(added_pub),
                "turnover": round(turnover, 4),
                "preprint_first": f"{pre_authors[0]['surname']}, {pre_authors[0]['given']}".strip(", "),
                "published_first": f"{published_authors[0]['surname']}, {published_authors[0]['given']}".strip(", "),
                "preprint_last": f"{pre_authors[-1]['surname']}, {pre_authors[-1]['given']}".strip(", "),
                "published_last": f"{published_authors[-1]['surname']}, {published_authors[-1]['given']}".strip(", "),
                "removed_preprint_surnames": [a["surname"] for a in removed_pre[:12]],
                "added_published_surnames": [a["surname"] for a in added_pub[:12]],
            },
            score=score,
        )
    ]


# ---------------------------------------------------------------------------
# Rule 5: preprint_silent_n_or_p_flip (Online / Pairwise)
# ---------------------------------------------------------------------------

_PVAL_RX = re.compile(
    r"(?<![A-Za-z0-9])p\s*(?P<op>=|<|>|≤|≥|<=|>=)\s*"
    r"(?P<val>0?\.\d+(?:\s*[×x]\s*10\s*[-−]\s*\d+)?|\d+(?:\.\d+)?\s*[eE]\s*[-−]\s*\d+)",
    re.IGNORECASE,
)

# High-precision sample size patterns tied to study units or explicit N=
# Support international thousands separators: comma, apostrophe, prime (′), right quote (’), thin space.
_THOU_SEP = r"[,''\u2032\u2019\u2009]"
_NUM_INT_RX = rf"(?:\d{{1,3}}(?:{_THOU_SEP}\d{{3}})+|\d{{2,7}})"
_SEP_STRIP_RX = re.compile(r"[,''\u2032\u2019\u2009\s]")

_EXPLICIT_N_RX = re.compile(
    rf"(?<![A-Za-z0-9])n\s*=\s*(?P<val>{_NUM_INT_RX})(?!\s*(?:%|mg|ml|mm|cm|kg|kb|mb|gb|bp|hz|mM|μM|uM|nm|ng|ug|μg|ms|min|hr|day|week|month|year|\d))",
    re.IGNORECASE,
)

_UNIT_N_RX = re.compile(
    r"\b(?:enrolled|recruited|included|analyzed|analysed|evaluated|studied|randomized|randomised|"
    r"total\s+of|cohort\s+of|sample\s+of|comprising|consisted\s+of|collected\s+from)\s+"
    rf"(?P<val>{_NUM_INT_RX})\s+"
    r"(?P<unit>patients?|participants?|subjects?|individuals?|adults?|children|women|men|"
    r"cases?|samples?|mice|rats|animals?|donors?|volunteers?|specimens?|biopsies)\b",
    re.IGNORECASE,
)

_N_CHANGE_EXPLANATION_RX = re.compile(
    r"\b(?:"
    r"interim|subset|sub-?cohort|subgroup|sub-?sample|excluded|exclusion|"
    r"eligible|complete\s+data|after\s+quality\s+control|quality\s+control|"
    r"filtered|qc|sensitivity\s+analys|validation\s+cohort|discovery\s+cohort|"
    r"additional|expanded|longer\s+follow-?up|updated|replicated|multi-?variable|"
    r"adjusted|per-?protocol|intention-?to-?treat|itt\b|matched\s+cohort|propensity|"
    r"final\s+sample|remaining|retained|after\s+excluding"
    r")\b",
    re.IGNORECASE,
)

_P_FLIP_EXPLANATION_RX = re.compile(
    r"\b(?:"
    r"interim|updated|additional|expanded|longer\s+follow-?up|more\s+patients|"
    r"adjusted|multivariable|multivariate|sensitivity\s+analys|subgroup|"
    r"re-?analys|bonferroni|fdr|corrected|correction|permutation|meta-?analys"
    r")\b",
    re.IGNORECASE,
)


def _parse_p_number(raw: str) -> float | None:
    s = raw.strip().replace("−", "-").replace(" ", "")
    m_sci = re.fullmatch(r"(\d+(?:\.\d+)?)[×x]10-(\d+)", s, re.IGNORECASE)
    if m_sci:
        val = float(m_sci.group(1)) * (10.0 ** -int(m_sci.group(2)))
    else:
        try:
            val = float(s)
        except ValueError:
            return None
    if 0.0 <= val <= 1.0:
        return val
    return None


def _extract_pvals_from_sentence(sent: str) -> list[tuple[str, float, str]]:
    out: list[tuple[str, float, str]] = []
    for m in _PVAL_RX.finditer(sent):
        op = m.group("op").replace("≤", "<=").replace("≥", ">=")
        val = _parse_p_number(m.group("val"))
        if val is not None:
            out.append((op, val, m.group(0)))
    return out


def _extract_sample_sizes(text: str) -> list[dict[str, Any]]:
    """Extract candidate study sample sizes with surrounding sentence context."""
    found: list[dict[str, Any]] = []
    for sent in _SENT_SPLIT_RX.split(text):
        for m in _UNIT_N_RX.finditer(sent):
            val = int(_SEP_STRIP_RX.sub("", m.group("val")))
            if 20 <= val <= 10_000_000:
                found.append(
                    {
                        "n": val,
                        "unit": m.group("unit").lower().rstrip("s"),
                        "kind": "unit",
                        "raw": m.group(0),
                        "sentence": sent,
                    }
                )
        for m in _EXPLICIT_N_RX.finditer(sent):
            val = int(_SEP_STRIP_RX.sub("", m.group("val")))
            if 20 <= val <= 10_000_000:
                found.append(
                    {
                        "n": val,
                        "unit": "explicit_n",
                        "kind": "explicit_n",
                        "raw": m.group(0),
                        "sentence": sent,
                    }
                )
    return found


def _sentence_skeleton_words(sent: str) -> set[str]:
    cleaned = _PVAL_RX.sub(" ", sent)
    cleaned = re.sub(r"\d+(?:\.\d+)?%?", " ", cleaned)
    return _content_words(cleaned)


def detect_preprint_silent_n_or_p_flip(
    preprint_meta: dict[str, Any],
    published_abstract: str,
    *,
    published_title: str = "",
    published_article_type: str = "",
    file_name: str = "article.xml",
) -> list[dict[str, Any]]:
    if published_article_type in _NON_RESEARCH_ARTICLE_TYPES:
        return []

    pre_abs = _norm_ws(preprint_meta.get("preprint_abstract") or preprint_meta.get("abstract") or "")
    pub_abs = _norm_ws(published_abstract)
    if len(pre_abs) < 120 or len(pub_abs) < 120:
        return []

    # Verify abstracts refer to the same study
    abs_jac = _jaccard(_content_words(pre_abs), _content_words(pub_abs))
    if abs_jac < 0.20:
        return []

    pre_ns = _extract_sample_sizes(pre_abs)
    pub_ns = _extract_sample_sizes(pub_abs)
    pre_all_n_vals = {x["n"] for x in pre_ns}
    pub_all_n_vals = {x["n"] for x in pub_ns}

    # Estimate headline N (largest unit-matched N, else largest explicit N)
    pre_max_n = max(pre_all_n_vals) if pre_all_n_vals else None
    pub_max_n = max(pub_all_n_vals) if pub_all_n_vals else None

    sub_findings: list[dict[str, Any]] = []

    # --- Sub-check A: Primary p-value significance flip (p > 0.06 -> p < 0.04) ---
    if not _P_FLIP_EXPLANATION_RX.search(pub_abs):
        # Only flag if N stayed identical or shrank (or N was not increased)
        n_increased = (
            pre_max_n is not None
            and pub_max_n is not None
            and pub_max_n > pre_max_n * 1.02
        )
        if not n_increased:
            pre_sents = _SENT_SPLIT_RX.split(pre_abs)
            pub_sents = _SENT_SPLIT_RX.split(pub_abs)

            for ps in pre_sents:
                p_pre_list = _extract_pvals_from_sentence(ps)
                nonsig_pre = [
                    (op, v, raw)
                    for op, v, raw in p_pre_list
                    if op in ("=", ">", ">=") and v > 0.06
                ]
                if not nonsig_pre:
                    continue
                ps_words = _sentence_skeleton_words(ps)
                if len(ps_words) < 5:
                    continue

                # Find best-matching sentence in published abstract
                best_pub = None
                best_jac = 0.0
                for qs in pub_sents:
                    q_list = _extract_pvals_from_sentence(qs)
                    if not q_list:
                        continue
                    jac = _jaccard(ps_words, _sentence_skeleton_words(qs))
                    if jac > best_jac:
                        best_jac = jac
                        best_pub = (qs, q_list)

                if best_pub is None or best_jac < 0.50:
                    continue

                qs, q_list = best_pub
                # Require unambiguous 1-to-1 sentence p-value pairing so multi-endpoint
                # sentences cannot mismatch endpoint A's p-value against endpoint B's.
                if len(p_pre_list) != 1 or len(q_list) != 1:
                    continue

                op_pre, val_pre, raw_pre = p_pre_list[0]
                op_pub, val_pub, raw_pub = q_list[0]
                if op_pre in ("=", ">", ">=") and val_pre > 0.06 and op_pub in ("=", "<", "<=") and val_pub < 0.04:
                    sub_findings.append(
                        {
                            "subtype": "p_value_significance_flip",
                            "preprint_p_raw": raw_pre,
                            "preprint_p": val_pre,
                            "published_p_raw": raw_pub,
                            "published_p": val_pub,
                            "sentence_jaccard": round(best_jac, 3),
                            "preprint_max_n": pre_max_n,
                            "published_max_n": pub_max_n,
                            "preprint_sentence": ps[:320],
                            "published_sentence": qs[:320],
                        }
                    )
                    break

    # --- Sub-check B: Silent sample size N drop > 20% ---
    if pre_ns and pub_ns and not _N_CHANGE_EXPLANATION_RX.search(pub_abs):
        best_n_pair = None
        best_n_jac = 0.0
        for p_item in pre_ns:
            pw = _sentence_skeleton_words(p_item["sentence"])
            if len(pw) < 5:
                continue
            for q_item in pub_ns:
                # Must share unit type (e.g. both "patient" or both "explicit_n")
                if p_item["unit"] != q_item["unit"]:
                    continue
                if p_item["n"] <= q_item["n"]:
                    continue
                drop_frac = (p_item["n"] - q_item["n"]) / p_item["n"]
                if drop_frac <= 0.20:
                    continue
                # Guard: if q_item["n"] already appeared in preprint or p_item["n"]
                # still appears in published, it's just reporting a different subset.
                if q_item["n"] in pre_all_n_vals or p_item["n"] in pub_all_n_vals:
                    continue
                # Guard: ignore obvious 10x / 100x unit-scaling shifts or different
                # sub-arm counts if sentence similarity is weak.
                jac = _jaccard(pw, _sentence_skeleton_words(q_item["sentence"]))
                if jac > best_n_jac:
                    best_n_jac = jac
                    best_n_pair = (p_item, q_item, drop_frac)

        # Require high sentence similarity (>= 0.55) so the two numbers describe
        # the exact same cohort claim in both abstracts.
        if best_n_pair is not None and best_n_jac >= 0.55:
            p_item, q_item, drop_frac = best_n_pair
            # Also require that BOTH represent the same rank (e.g. headline/largest N
            # of that unit in each abstract) to avoid matching subgroup vs total.
            pre_unit_max = max(x["n"] for x in pre_ns if x["unit"] == p_item["unit"])
            pub_unit_max = max(x["n"] for x in pub_ns if x["unit"] == q_item["unit"])
            if p_item["n"] == pre_unit_max and q_item["n"] == pub_unit_max:
                sub_findings.append(
                    {
                        "subtype": "silent_sample_size_drop",
                        "unit": p_item["unit"],
                        "preprint_n": p_item["n"],
                        "published_n": q_item["n"],
                        "drop_pct": round(drop_frac * 100.0, 2),
                        "sentence_jaccard": round(best_n_jac, 3),
                        "preprint_raw": p_item["raw"],
                        "published_raw": q_item["raw"],
                        "preprint_sentence": p_item["sentence"][:320],
                        "published_sentence": q_item["sentence"][:320],
                    }
                )

    if not sub_findings:
        return []

    score = 0.96 if any(f["subtype"] == "p_value_significance_flip" for f in sub_findings) else 0.92
    return [
        _make_hit(
            "preprint_silent_n_or_p_flip",
            file_name,
            {
                "subtypes": [f["subtype"] for f in sub_findings],
                "findings": sub_findings,
                "preprint_doi": preprint_meta.get("preprint_doi", ""),
                "published_doi": preprint_meta.get("published_doi", ""),
                "preprint_platform": preprint_meta.get("preprint_platform", ""),
                "published_journal": preprint_meta.get("published_journal", ""),
                "preprint_title": (preprint_meta.get("preprint_title") or "")[:240],
                "published_title": published_title[:240],
                "abstract_jaccard": round(abs_jac, 3),
            },
            score=score,
        )
    ]


def scan_preprint_pair(
    preprint_meta: dict[str, Any],
    published_xml_bytes: bytes | dict[str, Any],
    *,
    file_name: str = "article.xml",
) -> list[dict[str, Any]]:
    """Run V14 preprint-vs-published comparison rules on a single pair.

    ``published_xml_bytes`` may be raw JATS XML bytes (preferred, yields both
    exact authorship and abstract) or a pre-extracted/Crossref dict.
    """
    if isinstance(published_xml_bytes, (bytes, bytearray)):
        root = _parse_jats(bytes(published_xml_bytes))
        if root is None:
            return []
        meta = _extract_front_only(root)
        pub_authors, pub_consortium = _extract_published_authors_from_jats(root)
        pub_title = meta["title"]
        pub_abstract = meta["abstract_raw"]
        pub_article_type = meta["article_type"]
    elif isinstance(published_xml_bytes, dict):
        pub_authors, pub_consortium = _extract_published_authors_from_crossref(published_xml_bytes)
        titles = published_xml_bytes.get("title") or []
        pub_title = titles[0] if isinstance(titles, list) and titles else str(titles or "")
        pub_abstract = re.sub(r"<[^>]+>", " ", str(published_xml_bytes.get("abstract") or ""))
        pub_abstract = _norm_ws(pub_abstract)
        pub_article_type = str(published_xml_bytes.get("type") or "").lower()
    else:
        return []

    hits: list[dict[str, Any]] = []
    hits.extend(
        detect_preprint_authorship_swap(
            preprint_meta,
            pub_authors,
            pub_has_consortium=pub_consortium,
            published_title=pub_title,
            published_abstract=pub_abstract,
            published_article_type=pub_article_type,
            file_name=file_name,
        )
    )
    hits.extend(
        detect_preprint_silent_n_or_p_flip(
            preprint_meta,
            pub_abstract,
            published_title=pub_title,
            published_article_type=pub_article_type,
            file_name=file_name,
        )
    )
    return hits


def scan_preprint_batch(
    pairs: Iterable[tuple[dict[str, Any], bytes | Path | dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Run ``scan_preprint_pair`` over a batch of (preprint_meta, published_source) pairs."""
    all_hits: list[dict[str, Any]] = []
    for preprint_meta, pub_src in pairs:
        if isinstance(pub_src, Path):
            file_name = pub_src.name
            payload: bytes | dict[str, Any] = pub_src.read_bytes()
        elif isinstance(pub_src, str) and Path(pub_src).is_file():
            p = Path(pub_src)
            file_name = p.name
            payload = p.read_bytes()
        else:
            file_name = preprint_meta.get("published_doi") or "article.xml"
            payload = pub_src  # type: ignore[assignment]
        try:
            all_hits.extend(scan_preprint_pair(preprint_meta, payload, file_name=file_name))
        except Exception as exc:  # noqa: BLE001
            LOG.warning(
                "v14 preprint pair scan failed for %s: %s",
                preprint_meta.get("preprint_doi"),
                exc,
            )
    return all_hits


# ---------------------------------------------------------------------------
# Rule 6: non_us_registry_or_ref_anomaly (Online Reference DOI Validator)
# ---------------------------------------------------------------------------

MAINSTREAM_CROSSREF_PREFIXES: set[str] = {
    "10.1038",  # Nature Portfolio
    "10.1016",  # Elsevier
    "10.1007",  # Springer
    "10.1002",  # Wiley
    "10.1093",  # Oxford University Press
    "10.1371",  # PLOS
    "10.1186",  # BMC
    "10.1073",  # PNAS
    "10.1126",  # Science / AAAS
    "10.1056",  # NEJM
    "10.1001",  # JAMA
    "10.1136",  # BMJ
    "10.3389",  # Frontiers
    "10.3390",  # MDPI
    "10.1080",  # Taylor & Francis
    "10.1177",  # SAGE
    "10.1101",  # bioRxiv / medRxiv / CSHL
    "10.1021",  # ACS
    "10.1039",  # RSC
    "10.1109",  # IEEE
    "10.1145",  # ACM
    "10.1097",  # Wolters Kluwer
    "10.1161",  # AHA
    "10.1200",  # ASCO
    "10.1158",  # AACR
    "10.1037",  # APA
    "10.1017",  # Cambridge University Press
    "10.7554",  # eLife
    "10.1084",  # Rockefeller University Press
    "10.1172",  # JCI
}

_DOI_CLEAN_PREFIX_RX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def _normalize_doi(raw: str) -> str:
    s = _norm_ws(raw)
    s = _DOI_CLEAN_PREFIX_RX.sub("", s).strip()
    s = s.rstrip(".,;)]}")
    return s


def extract_recent_ref_dois(root: etree._Element) -> list[dict[str, Any]]:
    """Extract cited DOIs for 2015-2026 mainstream-prefix references from <ref-list>."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ref in root.findall(".//back//ref-list//ref"):
        ref_id = ref.get("id") or ""
        year_el = ref.find(".//year")
        year_txt = _plain(year_el)
        ym = re.search(r"(20[12]\d)", year_txt or _plain(ref))
        if not ym:
            continue
        year = int(ym.group(1))
        if not (2015 <= year <= 2026):
            continue
        doi_el = ref.find(".//pub-id[@pub-id-type='doi']")
        if doi_el is None:
            continue
        doi = _normalize_doi(_plain(doi_el))
        if not doi or "/" not in doi:
            continue
        prefix = doi.split("/", 1)[0]
        if prefix not in MAINSTREAM_CROSSREF_PREFIXES:
            continue
        key = doi.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "ref_id": ref_id,
                "year": year,
                "doi": doi,
                "prefix": prefix,
                "citation_text": _plain(ref)[:260],
            }
        )
    return out


class OnlineVerifierClient:
    """Rate-limited, cached HTTP client for bioRxiv, Crossref, and DOI Handle checks."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        mailto: str = "audit@audit.science",
        timeout: float = 12.0,
        min_interval: float = 0.05,
    ) -> None:
        self.session = session or requests.Session()
        self.session.headers.setdefault(
            "User-Agent", f"AuditScienceV14/1.0 (mailto:{mailto})"
        )
        self.timeout = timeout
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_ts = 0.0
        self._doi_cache: dict[str, bool | None] = {}

    def _pace(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_ts = time.monotonic()

    def doi_exists(self, doi: str) -> bool | None:
        """Return True if DOI resolves, False if confirmed 404 on BOTH Crossref
        and DOI Handle API, or None on transient/network errors."""
        key = doi.lower()
        if key in self._doi_cache:
            return self._doi_cache[key]

        encoded = quote(doi, safe="/")
        self._pace()
        try:
            r = self.session.get(
                f"https://api.crossref.org/works/{encoded}",
                timeout=self.timeout,
            )
        except requests.RequestException:
            return None

        if r.status_code == 200:
            self._doi_cache[key] = True
            return True
        if r.status_code != 404:
            return None

        # Double-check DOI Handle API to eliminate Crossref lag / non-Crossref false 404s
        self._pace()
        try:
            rh = self.session.get(
                f"https://doi.org/api/handles/{encoded}",
                timeout=self.timeout,
            )
            if rh.status_code == 200:
                payload = rh.json()
                code = payload.get("responseCode")
                if code == 1:
                    self._doi_cache[key] = True
                    return True
                if code == 100:
                    self._doi_cache[key] = False
                    return False
                return None
            if rh.status_code == 404:
                self._doi_cache[key] = False
                return False
        except (requests.RequestException, ValueError):
            return None
        return None

    def fetch_biorxiv_pub_by_doi(self, published_doi: str) -> dict[str, Any] | None:
        """Fetch bioRxiv/medRxiv publication link record for a published DOI."""
        encoded = quote(published_doi, safe="/")
        for server in ("biorxiv", "medrxiv"):
            self._pace()
            try:
                r = self.session.get(
                    f"https://api.biorxiv.org/pubs/{server}/{encoded}",
                    timeout=self.timeout,
                )
                if r.status_code != 200:
                    continue
                coll = r.json().get("collection") or []
                if coll:
                    return coll[-1]
            except (requests.RequestException, ValueError):
                continue
        return None


def detect_fabricated_ref_dois(
    root: etree._Element,
    meta: dict[str, Any],
    *,
    client: OnlineVerifierClient | None = None,
    doi_resolver: Callable[[str], bool | None] | None = None,
    file_name: str = "article.xml",
    max_checks: int = 40,
) -> list[dict[str, Any]]:
    if meta["article_type"] in _NON_RESEARCH_ARTICLE_TYPES:
        return []
    refs = extract_recent_ref_dois(root)
    if len(refs) < 3:
        return []

    resolver = doi_resolver or (client or OnlineVerifierClient()).doi_exists
    dead: list[dict[str, Any]] = []
    checked = 0

    for item in refs[:max_checks]:
        status = resolver(item["doi"])
        if status is None:
            continue
        checked += 1
        if status is False:
            dead.append(item)

    if len(dead) < 3:
        return []

    score = min(0.98, 0.90 + 0.02 * len(dead))
    return [
        _make_hit(
            "non_us_registry_or_ref_anomaly",
            file_name,
            {
                "subtype": "dead_mainstream_reference_dois",
                "n_dead_dois": len(dead),
                "n_checked_recent_dois": checked,
                "dead_refs": dead[:15],
                "title": meta["title"][:240],
                "journal": meta["journal"],
                "doi": meta["doi"],
                "pmcid": meta["pmcid"],
            },
            score=score,
        )
    ]


def scan_online(
    xml_bytes_or_path: bytes | Path | str,
    *,
    preprint_meta: dict[str, Any] | None = None,
    client: OnlineVerifierClient | None = None,
    enable_preprint: bool = True,
    enable_ref_doi_check: bool = True,
    file_name: str | None = None,
) -> list[dict[str, Any]]:
    """Run all V14 online cross-check rules on a published JATS XML."""
    if isinstance(xml_bytes_or_path, (str, Path)):
        p = Path(xml_bytes_or_path)
        xml_bytes = p.read_bytes()
        fname = file_name or p.name
    else:
        xml_bytes = bytes(xml_bytes_or_path)
        fname = file_name or "article.xml"

    root = _parse_jats(xml_bytes)
    if root is None:
        return []
    meta = _extract_article_meta(root)
    cli = client or OnlineVerifierClient()

    hits: list[dict[str, Any]] = []
    if enable_preprint:
        pmeta = preprint_meta
        if pmeta is None and meta["doi"]:
            pmeta = cli.fetch_biorxiv_pub_by_doi(meta["doi"])
        if pmeta is not None:
            hits.extend(scan_preprint_pair(pmeta, xml_bytes, file_name=fname))

    if enable_ref_doi_check:
        hits.extend(detect_fabricated_ref_dois(root, meta, client=cli, file_name=fname))

    return hits
