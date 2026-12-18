# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "opencv-python-headless>=4.10,<5", "numpy>=2,<3", "pillow>=11",
#   "psycopg[binary]>=3.2,<4", "requests>=2.32,<3", "defusedxml>=0.7",
# ]
# ///
"""Track 4D: Supplemental-figure SIFT sweep runner for already-corrected papers.

Papers with published corrections addressing figure/panel issues frequently leave
uncorrected overlaps in their supplemental or extended-data figures (e.g. eLife
#9597 / PMC4996650 fixed Fig. 3 and Fig. 2—fig. supp. 1 while leaving Fig. 6—
fig. supp. 1 untouched).

This runner:
  1. Queries Postgres (read-only in --dry-run) for corrected papers.
  2. Fetches correction notice metadata/text via Europe PMC and Crossref.
  3. Guards against misattributed related-article links (DOI/PMCID verification).
  4. Parses already-corrected figure tokens out of verified notices.
  5. Lists supplemental/extended-data figure assets from s3://pmc-oa-opendata
     and excludes any figure already addressed by the correction notice.
  6. Under --write-hits, downloads the remaining uncorrected supplemental
     figures, runs visual_sift_forensics, and inserts qualifying hits into
     scanner_hits under scanner_name='batch_v12/corrected_paper_supp_sift'
     protected by pg_advisory_xact_lock(99001).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import cv2 as cv
import requests
from defusedxml import ElementTree as ET
from PIL import Image
from psycopg.types.json import Jsonb
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "python")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import audit_db

SCANNER_NAME = "batch_v12/corrected_paper_supp_sift"
ADVISORY_LOCK_KEY = 99001
S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
EUROPE_PMC_REST = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
CROSSREF_API = "https://api.crossref.org/works/"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".gif"}
XML_EXTS = {".xml", ".nxml"}
MAX_PAPER_PIXELS = 320_000_000
MAX_IMAGE_PIXELS = 40_000_000
MAX_RANGE_SPAN = 20

NOTICE_FIGURE_KEYWORD_RX = re.compile(
    r"\b(?:fig(?:ure)?s?|panel(?:s)?|image(?:s)?|duplicat(?:ed|ion)|"
    r"overlap(?:ping|s)?|micrograph(?:s)?|blot(?:s)?|extended\s+data|"
    r"supplement(?:al|ary)?)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def normalize_doi(doi: str | None) -> str:
    """Normalize a DOI string for case-insensitive exact comparison."""
    if not doi or not isinstance(doi, str):
        return ""
    value = doi.strip()
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE)
    return value.strip().rstrip(".,;").lower()


def normalize_pmcid(pmcid: str | None) -> str:
    """Normalize a PMCID string to uppercase 'PMC<digits>' form."""
    if not pmcid or not isinstance(pmcid, str):
        return ""
    value = pmcid.strip().upper()
    if value.isdigit():
        return f"PMC{value}"
    m = re.fullmatch(r"PMC(\d+)(?:\.\d+)?", value)
    if m:
        return f"PMC{m.group(1)}"
    return value


def _expand_num_list(raw: str, *, allow_s_prefix: bool = False) -> list[int]:
    """Expand a number list/range like '1, 2, and 3' or 'S1-S3' into ints."""
    nums: list[int] = []
    # Strip trailing panel letters attached to digits (e.g. '4c', '3A-C', '2a,b').
    cleaned = re.sub(
        r"(\d+)[A-Za-z]\b(?:\s*[-–—]\s*[A-Za-z]\b)?(?:\s*,\s*[A-Za-z]\b)*",
        r"\1",
        raw,
    )
    prefix = r"S?" if allow_s_prefix else ""
    range_rx = re.compile(
        rf"\b{prefix}(\d+)\s*[-–—]\s*{prefix}(\d+)\b",
        re.IGNORECASE,
    )

    def _consume_range(match: re.Match[str]) -> str:
        start, end = int(match.group(1)), int(match.group(2))
        if start <= end and (end - start) <= MAX_RANGE_SPAN:
            nums.extend(range(start, end + 1))
        else:
            nums.extend([start, end])
        return " "

    cleaned = range_rx.sub(_consume_range, cleaned)
    for m in re.finditer(rf"\b{prefix}(\d+)\b", cleaned, re.IGNORECASE):
        nums.append(int(m.group(1)))
    return nums


# ---------------------------------------------------------------------------
# 1. Correction-Notice Figure Parser + related-article DOI Guard
# ---------------------------------------------------------------------------

# Number-list fragment used across patterns (e.g., "1", "2a", "1 and 2", "1, 2, and 3", "1-3").
_NUM_ITEM = r"\d+(?:[A-Za-z](?:\s*[-–—]\s*[A-Za-z])?)?"
_NUM_LIST = rf"{_NUM_ITEM}(?:\s*(?:[-–—]|,\s*(?:and\s+)?|\s+and\s+)\s*{_NUM_ITEM})*"

_SNUM_ITEM = r"S?\d+(?:[A-Za-z](?:\s*[-–—]\s*[A-Za-z])?)?"
_SNUM_LIST = rf"{_SNUM_ITEM}(?:\s*(?:[-–—]|,\s*(?:and\s+)?|\s+and\s+)\s*{_SNUM_ITEM})*"

_EV_ITEM = r"EV\d+(?:[A-Za-z](?:\s*[-–—]\s*[A-Za-z])?)?"
_EV_LIST = rf"{_EV_ITEM}(?:\s*(?:[-–—]|,\s*(?:and\s+)?|\s+and\s+)\s*{_EV_ITEM})*"

# Order matters: most specific patterns run first and mask their matched spans
# so e.g. "Figure 2—figure supplement 1" emits only 'fig:2-supp1' and not 'fig:2'.
_ELIFE_SUPP_RX = re.compile(
    rf"\b(?:fig(?:ure)?\.?\s*)(\d+)\s*(?:[—–\-]\s*)?"
    rf"(?:fig(?:ure)?\.?\s*supp(?:lement)?s?\.?\s*|[-–—]\s*S)"
    rf"({_NUM_LIST})",
    re.IGNORECASE,
)

_EXTENDED_DATA_RX = re.compile(
    rf"\b(?:extended\s+data|ext\.?\s*data|ed)\s+fig(?:ure)?s?\.?\s*({_NUM_LIST})",
    re.IGNORECASE,
)

_EV_FIG_RX = re.compile(
    rf"\bfig(?:ure)?s?\.?\s*({_EV_LIST})",
    re.IGNORECASE,
)

_SUPP_WORD_FIG_RX = re.compile(
    rf"\b(?:supplement(?:al|ary)|suppl?\.?|appendix)\s+fig(?:ure)?s?\.?\s*({_SNUM_LIST})",
    re.IGNORECASE,
)

_FIG_S_RX = re.compile(
    rf"\bfig(?:ure)?s?\.?\s*(S\d+(?:[A-Za-z](?:\s*[-–—]\s*[A-Za-z])?)?"
    rf"(?:\s*(?:[-–—]|,\s*(?:and\s+)?|\s+and\s+)\s*S?\d+(?:[A-Za-z])?)*)",
    re.IGNORECASE,
)

_PLOS_S_FIG_RX = re.compile(
    r"\bS(\d+)\s+fig(?:ure)?s?\.?\b",
    re.IGNORECASE,
)

_MAIN_FIG_RX = re.compile(
    rf"\bfig(?:ure)?s?\.?\s*({_NUM_LIST})",
    re.IGNORECASE,
)


def _mask_span(buf: list[str], start: int, end: int) -> None:
    for idx in range(start, end):
        buf[idx] = " "


def parse_corrected_figures(notice_text: str) -> set[str]:
    """Extract normalized figure identifiers from a correction/erratum notice.

    Examples:
        "Figure 3 and Figure 2—figure supplement 1" -> {"fig:3", "fig:2-supp1"}
        "Extended Data Fig. 4c"                     -> {"edfig:4"}
        "Supplementary Fig. S2"                     -> {"sfig:2"}
        "Fig. S3C"                                  -> {"sfig:3"}
        "Figure EV2B"                               -> {"evfig:2"}
    """
    if not notice_text or not isinstance(notice_text, str):
        return set()

    tokens: set[str] = set()
    buf = list(notice_text)

    # 1) eLife figure supplements: "Figure 2—figure supplement 1", "Fig. 2-S1"
    text = "".join(buf)
    for m in _ELIFE_SUPP_RX.finditer(text):
        main_num = int(m.group(1))
        for supp_num in _expand_num_list(m.group(2)):
            tokens.add(f"fig:{main_num}-supp{supp_num}")
        _mask_span(buf, m.start(), m.end())

    # 2) Extended Data figures: "Extended Data Fig. 4c", "ED Fig. 1 and 2"
    text = "".join(buf)
    for m in _EXTENDED_DATA_RX.finditer(text):
        for n in _expand_num_list(m.group(1)):
            tokens.add(f"edfig:{n}")
        _mask_span(buf, m.start(), m.end())

    # 3) EMBO EV figures: "Figure EV1", "Figs. EV1 and EV3"
    text = "".join(buf)
    for m in _EV_FIG_RX.finditer(text):
        for ev_m in re.finditer(r"EV(\d+)", m.group(1), re.IGNORECASE):
            tokens.add(f"evfig:{int(ev_m.group(1))}")
        _mask_span(buf, m.start(), m.end())

    # 4) Supplementary/Supplemental/Appendix figures: "Supplementary Fig. S2"
    text = "".join(buf)
    for m in _SUPP_WORD_FIG_RX.finditer(text):
        for n in _expand_num_list(m.group(1), allow_s_prefix=True):
            tokens.add(f"sfig:{n}")
        _mask_span(buf, m.start(), m.end())

    # 5) "Fig. S3C" / "Figure S3" / "Figs. S1 and S2"
    text = "".join(buf)
    for m in _FIG_S_RX.finditer(text):
        for n in _expand_num_list(m.group(1), allow_s_prefix=True):
            tokens.add(f"sfig:{n}")
        _mask_span(buf, m.start(), m.end())

    # 6) PLOS style: "S1 Fig", "S2 Figure"
    text = "".join(buf)
    for m in _PLOS_S_FIG_RX.finditer(text):
        tokens.add(f"sfig:{int(m.group(1))}")
        _mask_span(buf, m.start(), m.end())

    # 7) Main figures: "Fig. 3", "Figure 5a", "Figs. 1 and 3"
    text = "".join(buf)
    for m in _MAIN_FIG_RX.finditer(text):
        for n in _expand_num_list(m.group(1)):
            tokens.add(f"fig:{n}")
        _mask_span(buf, m.start(), m.end())

    return tokens


_DISALLOWED_LINK_TYPES = {
    "retraction-forward",
    "commentary",
    "commentary-article",
    "companion",
    "letter",
    "reply",
}


def _extract_related_entries(notice_meta: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize related-article target pointers from JATS/EPMC/Crossref dicts."""
    entries: list[dict[str, str]] = []

    def _add(doi: Any = None, pmcid: Any = None, link_type: Any = None) -> None:
        d = normalize_doi(doi if isinstance(doi, str) else "")
        p = normalize_pmcid(pmcid if isinstance(pmcid, str) else "")
        t = str(link_type or "").strip().lower()
        if d or p:
            entries.append({"doi": d, "pmcid": p, "type": t})

    top_type = (
        notice_meta.get("related_article_type")
        or notice_meta.get("link_type")
        or notice_meta.get("relation_type")
        or ""
    )

    # Single-value target fields
    direct_doi = (
        notice_meta.get("target_doi")
        or notice_meta.get("related_doi")
        or notice_meta.get("corrected_doi")
        or notice_meta.get("retracted_doi")
        or notice_meta.get("article_doi")
    )
    direct_pmcid = (
        notice_meta.get("target_pmcid")
        or notice_meta.get("related_pmcid")
        or notice_meta.get("corrected_pmcid")
        or notice_meta.get("retracted_pmcid")
        or notice_meta.get("article_pmcid")
    )
    if direct_doi or direct_pmcid:
        _add(direct_doi, direct_pmcid, top_type)

    # List-value target fields
    for doi_val in notice_meta.get("related_dois") or ():
        _add(doi_val, None, top_type)
    for pmc_val in notice_meta.get("related_pmcids") or ():
        _add(None, pmc_val, top_type)

    # JATS / structured related_articles list
    for item in notice_meta.get("related_articles") or ():
        if not isinstance(item, dict):
            continue
        href = item.get("xlink:href") or item.get("href") or ""
        ext_type = str(item.get("ext_link_type") or item.get("ext-link-type") or "").lower()
        doi_val = item.get("doi") or item.get("DOI") or ""
        pmc_val = item.get("pmcid") or item.get("pmc") or ""
        if not doi_val and isinstance(href, str) and (
            ext_type == "doi" or "10." in href
        ):
            m = re.search(r"10\.\d{4,9}/[^\s\"'<>]+", href)
            if m:
                doi_val = m.group(0)
        if not pmc_val and isinstance(href, str) and (
            ext_type in ("pmc", "pmcid") or re.fullmatch(r"PMC\d+", href.strip(), re.I)
        ):
            pmc_val = href
        item_type = (
            item.get("related_article_type")
            or item.get("related-article-type")
            or item.get("type")
            or top_type
        )
        _add(doi_val, pmc_val, item_type)

    # Crossref "update-to" list
    for item in notice_meta.get("update-to") or notice_meta.get("update_to") or ():
        if isinstance(item, dict):
            _add(
                item.get("DOI") or item.get("doi"),
                item.get("pmcid"),
                item.get("type") or "correction",
            )

    # Crossref "relation" dict (e.g. {"updates": [{"id": "10.7554/...", "id-type": "doi"}]})
    relation = notice_meta.get("relation")
    if isinstance(relation, dict):
        for rel_type, rel_items in relation.items():
            if not isinstance(rel_items, list):
                continue
            for item in rel_items:
                if not isinstance(item, dict):
                    continue
                id_type = str(item.get("id-type") or item.get("id_type") or "").lower()
                val = item.get("id") or ""
                if id_type == "doi":
                    _add(val, None, rel_type)
                elif id_type in ("pmc", "pmcid"):
                    _add(None, val, rel_type)

    return entries


def notice_applies_to_paper(
    target_doi: str | None,
    target_pmcid: str | None,
    notice_meta: dict[str, Any] | None,
) -> bool:
    """Verify via related-article DOI/PMCID guard that a notice targets this paper.

    Fails closed when no related-article target matches `target_doi` or
    `target_pmcid`, or when a link is an unrelated `retraction-forward` /
    commentary / companion pointer to a different paper.
    """
    if not isinstance(notice_meta, dict) or not notice_meta:
        return False

    norm_doi = normalize_doi(target_doi)
    norm_pmcid = normalize_pmcid(target_pmcid)
    if not norm_doi and not norm_pmcid:
        return False

    top_type = str(
        notice_meta.get("related_article_type")
        or notice_meta.get("link_type")
        or notice_meta.get("notice_type")
        or ""
    ).strip().lower()
    if top_type in _DISALLOWED_LINK_TYPES:
        return False

    entries = _extract_related_entries(notice_meta)
    if not entries:
        return False

    for entry in entries:
        if entry["type"] in _DISALLOWED_LINK_TYPES:
            continue
        entry_doi = entry["doi"]
        entry_pmcid = entry["pmcid"]

        # Reject contradictory entries where one ID matches and the other disagrees.
        if norm_doi and entry_doi and entry_doi != norm_doi:
            continue
        if norm_pmcid and entry_pmcid and entry_pmcid != norm_pmcid:
            continue

        if (norm_doi and entry_doi == norm_doi) or (
            norm_pmcid and entry_pmcid == norm_pmcid
        ):
            return True

    return False


# ---------------------------------------------------------------------------
# 2. Supplemental / Extended-Data Figure Classifier + Already-Corrected Filter
# ---------------------------------------------------------------------------

_SUPP_ASSET_PATTERNS = (
    # eLife figure supplements
    re.compile(r"fig[-_]?supp\d*", re.IGNORECASE),
    re.compile(r"figure[-_\s]+supplement", re.IGNORECASE),
    re.compile(r"fig\.?\s*supp\.?", re.IGNORECASE),
    re.compile(r"fig\d+[-_]s\d+", re.IGNORECASE),
    # Nature / Springer Extended Data & ESM / MOESM
    re.compile(r"(?:ext(?:ended)?[-_\s]*data|ed[-_\s]*fig)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:moesm\d+|esm\d*)(?:[^a-z0-9]|$)", re.IGNORECASE),
    # Elsevier / Cell Press mmc* and FigS / SFig
    re.compile(r"(?:^|[^a-z0-9])mmc\d+(?:[^a-z0-9]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:s[-_]?fig|fig[-_\s]?s)\d+", re.IGNORECASE),
    re.compile(r"\bfig(?:ure)?\.?\s*s\d+", re.IGNORECASE),
    # PLOS S1_Fig / pone.0123456.s001.tif
    re.compile(r"(?:^|[^a-z0-9])s\d+[-_\s]+fig", re.IGNORECASE),
    re.compile(r"\.s\d{3}(?:[^a-z0-9]|$)", re.IGNORECASE),
    # EMBO EV figures (strict boundary so 'review'/'level' never match)
    re.compile(r"(?:^|[^a-z0-9])(?:fig(?:ure)?[-_\s.]*)?ev\d+(?:[^a-z0-9]|$)", re.IGNORECASE),
    re.compile(r"[-_]ev\d*(?:\.[a-z0-9]+)?$", re.IGNORECASE),
    # General supplemental / supplementary / appendix figure
    re.compile(r"(?:^|[^a-z0-9])supp(?:l(?:ement(?:al|ary)?)?)?(?:[-_\s]*fig|\d*)", re.IGNORECASE),
    re.compile(r"appendix[-_\s]*fig", re.IGNORECASE),
)


def is_supplemental_figure_asset(filename: str, figure_label: str = "") -> bool:
    """Return True if an image asset is a supplemental / extended-data / EV figure.

    Non-image files (e.g. .xlsx, .pdf, .xml, .mp4) always return False.
    """
    name = Path(filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix and suffix not in IMAGE_EXTS:
        return False

    stem = Path(name).stem if suffix else name
    candidates = [c for c in (name, stem, figure_label or "") if c]
    if not candidates:
        return False

    for text in candidates:
        for rx in _SUPP_ASSET_PATTERNS:
            if rx.search(text):
                return True
    return False


# Filename token extractors (complementing prose parse_corrected_figures)
_FN_ELIFE_SUPP_RX = re.compile(
    r"fig[-_]?(\d+)[-_](?:fig[-_]?supp|supp|s)[-_]?(\d+)", re.IGNORECASE
)
_FN_EDFIG_RX = re.compile(
    r"(?:ext(?:ended)?[-_]?data[-_]?fig|ed[-_]?fig)[-_]?(\d+)", re.IGNORECASE
)
_FN_EVFIG_RX = re.compile(
    r"(?:^|[^a-z0-9])(?:fig(?:ure)?[-_.]*)?ev[-_]?(\d+)(?:[^a-z0-9]|$)", re.IGNORECASE
)
_FN_SFIG_RX = re.compile(
    r"(?:(?:supp(?:l(?:ement(?:al|ary)?)?)?[-_]?)?fig[-_]?s|s[-_]?fig|"
    r"supp(?:l(?:ement(?:al|ary)?)?)?[-_]?fig)[-_]?(\d+)",
    re.IGNORECASE,
)
_FN_PLOS_S_RX = re.compile(
    r"(?:(?:^|[^a-z0-9])s(\d+)[-_]fig|\.s0*(\d+)(?:[^a-z0-9]|$))",
    re.IGNORECASE,
)
_FN_SPRINGER_ESM_FIG_RX = re.compile(
    r"fig[-_]?(\d+)[-_]esm(?:[^a-z0-9]|$)", re.IGNORECASE
)
_FN_MMC_RX = re.compile(r"(?:^|[^a-z0-9])mmc(\d+)(?:[^a-z0-9]|$)", re.IGNORECASE)
_FN_MOESM_RX = re.compile(r"(?:^|[^a-z0-9])moesm(\d+)(?:[^a-z0-9]|$)", re.IGNORECASE)
_FN_MAIN_FIG_RX = re.compile(
    r"(?:^|[^a-z0-9])fig(?:ure)?[-_]?(\d+)(?:[^a-z0-9]|$)", re.IGNORECASE
)


def extract_asset_figure_tokens(asset_label: str, filename: str = "") -> set[str]:
    """Extract normalized figure tokens from a figure label and/or asset filename."""
    tokens: set[str] = set()

    for raw in (asset_label or "", filename or ""):
        if not raw:
            continue
        # Prose / label parser (handles "Figure 2—figure supplement 1", "Extended Data Fig. 4", etc.)
        tokens.update(parse_corrected_figures(raw))

        # Filename-oriented patterns
        stem = Path(raw).stem if Path(raw).suffix else raw
        matched_specific = False

        for m in _FN_ELIFE_SUPP_RX.finditer(stem):
            tokens.add(f"fig:{int(m.group(1))}-supp{int(m.group(2))}")
            matched_specific = True

        for m in _FN_EDFIG_RX.finditer(stem):
            tokens.add(f"edfig:{int(m.group(1))}")
            matched_specific = True

        for m in _FN_EVFIG_RX.finditer(stem):
            tokens.add(f"evfig:{int(m.group(1))}")
            matched_specific = True

        for m in _FN_SFIG_RX.finditer(stem):
            tokens.add(f"sfig:{int(m.group(1))}")
            matched_specific = True

        for m in _FN_PLOS_S_RX.finditer(stem):
            num = m.group(1) or m.group(2)
            if num:
                tokens.add(f"sfig:{int(num)}")
                matched_specific = True

        for m in _FN_SPRINGER_ESM_FIG_RX.finditer(stem):
            tokens.add(f"sfig:{int(m.group(1))}")
            matched_specific = True

        for m in _FN_MMC_RX.finditer(stem):
            tokens.add(f"mmc:{int(m.group(1))}")
            matched_specific = True

        for m in _FN_MOESM_RX.finditer(stem):
            tokens.add(f"moesm:{int(m.group(1))}")
            matched_specific = True

        if not matched_specific and not tokens:
            for m in _FN_MAIN_FIG_RX.finditer(stem):
                tokens.add(f"fig:{int(m.group(1))}")

    return tokens


def figure_already_corrected(
    asset_label: str,
    corrected_figures: set[str] | frozenset[str],
    filename: str = "",
) -> bool:
    """Return True if the figure identified by `asset_label` (or `filename`) is in `corrected_figures`."""
    if not corrected_figures:
        return False
    normalized_corrected = {t.strip().lower() for t in corrected_figures if t}
    asset_tokens = extract_asset_figure_tokens(asset_label, filename=filename)
    return bool(asset_tokens & normalized_corrected)


# ---------------------------------------------------------------------------
# 3. Notice Metadata & S3 Supplemental Asset Helpers
# ---------------------------------------------------------------------------


def make_http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "ScienceAudit/2.0 (https://audit.science; mailto:audit@audit.science)"}
    )
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def parse_jats_related_articles(xml_bytes: bytes) -> tuple[list[dict[str, str]], str]:
    """Parse `<related-article>` metadata and full text from a JATS XML notice."""
    related: list[dict[str, str]] = []
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return related, ""

    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag != "related-article":
            continue
        href = ""
        for k, v in elem.attrib.items():
            if k == "href" or k.endswith("}href"):
                href = v
                break
        related.append(
            {
                "related_article_type": elem.attrib.get("related-article-type", ""),
                "ext_link_type": elem.attrib.get("ext-link-type", ""),
                "href": href,
                "doi": elem.attrib.get("doi", ""),
                "pmcid": elem.attrib.get("pmcid", ""),
            }
        )

    full_text = " ".join(" ".join(root.itertext()).split())
    return related, full_text


def parse_jats_figure_labels(xml_bytes: bytes) -> dict[str, str]:
    """Map graphic basename/stem -> JATS `<fig><label>` from an article XML."""
    labels: dict[str, str] = {}
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return labels

    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag not in ("fig", "supplementary-material"):
            continue
        label_text = ""
        for child in elem:
            ctag = child.tag.rsplit("}", 1)[-1]
            if ctag == "label":
                label_text = " ".join("".join(child.itertext()).split())
                break
        if not label_text:
            continue
        for sub in elem.iter():
            stag = sub.tag.rsplit("}", 1)[-1]
            if stag in ("graphic", "media", "supplementary-material"):
                href = ""
                for k, v in sub.attrib.items():
                    if k == "href" or k.endswith("}href"):
                        href = v
                        break
                if href:
                    base = Path(href).name
                    labels[base.lower()] = label_text
                    labels[Path(base).stem.lower()] = label_text
    return labels


def fetch_correction_notices(
    pmcid: str,
    doi: str | None = None,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch and DOI-guard correction notices via Europe PMC and Crossref."""
    own_session = session is None
    sess = session or make_http_session()
    verified_notices: list[dict[str, Any]] = []
    rejected_notices: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    try:
        # 1) Europe PMC core search for commentCorrectionList
        query = f"PMCID:{normalize_pmcid(pmcid)}" if pmcid else f'DOI:"{normalize_doi(doi)}"'
        try:
            resp = sess.get(
                f"{EUROPE_PMC_REST}search",
                params={"query": query, "resultType": "core", "format": "json"},
                timeout=15,
            )
            if resp.status_code == 200:
                results = (resp.json().get("resultList") or {}).get("result") or []
                for rec in results:
                    cc_list = (rec.get("commentCorrectionList") or {}).get(
                        "commentCorrection"
                    ) or []
                    for cc in cc_list:
                        cc_type = str(cc.get("type") or "")
                        if not re.search(
                            r"errat|correct|corrigend", cc_type, re.IGNORECASE
                        ):
                            continue
                        cc_id = str(cc.get("id") or "").strip()
                        cc_src = str(cc.get("source") or "MED").strip()
                        if not cc_id or f"{cc_src}:{cc_id}" in seen_ids:
                            continue
                        seen_ids.add(f"{cc_src}:{cc_id}")

                        notice_meta: dict[str, Any] = {
                            "source": "europe_pmc",
                            "notice_id": cc_id,
                            "notice_type": cc_type,
                            "related_articles": [],
                        }
                        notice_text = ""

                        # Resolve notice record to get its PMCID/DOI/abstract
                        n_resp = sess.get(
                            f"{EUROPE_PMC_REST}search",
                            params={
                                "query": f"EXT_ID:{cc_id} AND SRC:{cc_src}",
                                "resultType": "core",
                                "format": "json",
                            },
                            timeout=15,
                        )
                        notice_pmcid = ""
                        if n_resp.status_code == 200:
                            n_results = (
                                n_resp.json().get("resultList") or {}
                            ).get("result") or []
                            if n_results:
                                nr = n_results[0]
                                notice_pmcid = str(nr.get("pmcid") or "")
                                notice_meta["notice_pmcid"] = notice_pmcid
                                notice_meta["notice_doi"] = str(nr.get("doi") or "")
                                notice_text = " ".join(
                                    filter(
                                        None,
                                        [
                                            str(nr.get("title") or ""),
                                            str(nr.get("abstractText") or ""),
                                        ],
                                    )
                                )

                        # Fetch fullTextXML of the notice if PMCID exists
                        if notice_pmcid:
                            xml_resp = sess.get(
                                f"{EUROPE_PMC_REST}{notice_pmcid}/fullTextXML",
                                timeout=15,
                            )
                            if xml_resp.status_code == 200 and xml_resp.content:
                                rels, full_txt = parse_jats_related_articles(
                                    xml_resp.content
                                )
                                notice_meta["related_articles"].extend(rels)
                                if full_txt:
                                    notice_text = full_txt

                        # Fallback: if EPMC commentCorrection had no XML related-article,
                        # check Crossref for the notice DOI to verify target linkage.
                        if not notice_meta["related_articles"] and notice_meta.get(
                            "notice_doi"
                        ):
                            cr_n = sess.get(
                                f"{CROSSREF_API}{quote(notice_meta['notice_doi'], safe='')}",
                                timeout=15,
                            )
                            if cr_n.status_code == 200:
                                msg = cr_n.json().get("message") or {}
                                if msg.get("update-to"):
                                    notice_meta["update-to"] = msg["update-to"]
                                if msg.get("relation"):
                                    notice_meta["relation"] = msg["relation"]

                        notice_meta["text"] = notice_text
                        if notice_applies_to_paper(doi, pmcid, notice_meta):
                            verified_notices.append(notice_meta)
                        else:
                            rejected_notices.append(notice_meta)
        except requests.RequestException:
            pass

        # 2) Crossref relation / is-updated-by lookup when DOI is available
        norm_doi = normalize_doi(doi)
        if norm_doi:
            try:
                cr_resp = sess.get(
                    f"{CROSSREF_API}{quote(norm_doi, safe='')}",
                    timeout=15,
                )
                if cr_resp.status_code == 200:
                    msg = cr_resp.json().get("message") or {}
                    rel = msg.get("relation") or {}
                    candidate_dois: list[str] = []
                    for rel_key in ("is-updated-by", "has-correction", "updated-by"):
                        for item in rel.get(rel_key) or ():
                            if isinstance(item, dict) and item.get("id-type") == "doi":
                                candidate_dois.append(str(item.get("id") or ""))
                    for upd in msg.get("updated-by") or ():
                        if isinstance(upd, dict) and upd.get("DOI"):
                            candidate_dois.append(str(upd["DOI"]))

                    for c_doi in candidate_dois:
                        c_norm = normalize_doi(c_doi)
                        if not c_norm or f"CR:{c_norm}" in seen_ids:
                            continue
                        seen_ids.add(f"CR:{c_norm}")
                        c_resp = sess.get(
                            f"{CROSSREF_API}{quote(c_norm, safe='')}",
                            timeout=15,
                        )
                        if c_resp.status_code != 200:
                            continue
                        c_msg = c_resp.json().get("message") or {}
                        title = " ".join(c_msg.get("title") or [])
                        abstract = re.sub(r"<[^>]+>", " ", str(c_msg.get("abstract") or ""))
                        c_meta: dict[str, Any] = {
                            "source": "crossref",
                            "notice_doi": c_norm,
                            "update-to": c_msg.get("update-to") or [],
                            "relation": c_msg.get("relation") or {},
                            "text": f"{title} {abstract}".strip(),
                        }
                        if notice_applies_to_paper(norm_doi, pmcid, c_meta):
                            verified_notices.append(c_meta)
                        else:
                            rejected_notices.append(c_meta)
            except requests.RequestException:
                pass
    finally:
        if own_session:
            sess.close()

    corrected_figures: set[str] = set()
    mentions_figure = False
    for notice in verified_notices:
        txt = notice.get("text") or ""
        if NOTICE_FIGURE_KEYWORD_RX.search(txt):
            mentions_figure = True
        corrected_figures.update(parse_corrected_figures(txt))

    return {
        "notices": verified_notices,
        "rejected_notices": rejected_notices,
        "corrected_figures": corrected_figures,
        "mentions_figure": mentions_figure,
    }


def list_s3_paper_keys(
    pmcid: str,
    s3_key: str | None = None,
    *,
    session: requests.Session | None = None,
) -> list[str]:
    """List latest-version object keys for `pmcid` in s3://pmc-oa-opendata."""
    own_session = session is None
    sess = session or make_http_session()
    norm_pmc = normalize_pmcid(pmcid)
    prefix = ""
    if s3_key and "/" in s3_key and not s3_key.endswith((".tar.gz", ".tgz")):
        first_seg = s3_key.split("/", 1)[0]
        if re.fullmatch(re.escape(norm_pmc) + r"\.\d+", first_seg):
            prefix = first_seg + "/"
    if not prefix:
        prefix = f"{norm_pmc}."

    params: dict[str, Any] = {"list-type": 2, "prefix": prefix}
    versions: dict[int, list[str]] = {}
    try:
        while True:
            resp = sess.get(S3_BASE, params=params, timeout=15)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.findall("{*}Contents"):
                key = item.findtext("{*}Key") or ""
                m = re.match(re.escape(norm_pmc) + r"\.(\d+)/", key)
                if m:
                    versions.setdefault(int(m.group(1)), []).append(key)
            token = root.findtext("{*}NextContinuationToken")
            if not token:
                break
            params["continuation-token"] = token
    finally:
        if own_session:
            sess.close()

    if not versions:
        return []
    return sorted(versions[max(versions)])


def download_s3_key(
    key: str,
    dest: Path,
    *,
    session: requests.Session | None = None,
) -> Path:
    own_session = session is None
    sess = session or make_http_session()
    try:
        with sess.get(S3_BASE + quote(key), stream=True, timeout=(6, 30)) as resp:
            resp.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 18):
                    if chunk:
                        fh.write(chunk)
        return dest
    finally:
        if own_session:
            sess.close()


# ---------------------------------------------------------------------------
# 4. DB Queries & Advisory-Locked Hit Writer
# ---------------------------------------------------------------------------


def fetch_corrected_papers(
    db: Any,
    *,
    limit: int = 50,
    pmcids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Read-only Postgres query for corrected papers (or explicit PMCIDs)."""
    if pmcids:
        norm_ids = [normalize_pmcid(p) for p in pmcids if p and p.strip()]
        rows = db.execute(
            """SELECT p.pmcid,
                      COALESCE(p.doi, g.doi) AS doi,
                      COALESCE(p.title, g.title, '') AS title,
                      COALESCE(p.journal_canonical, p.journal_raw, g.journal, '') AS journal,
                      COALESCE(p.year, g.year) AS year,
                      COALESCE(p.citations, g.citations, 0) AS citations,
                      COALESCE(p.has_correction, FALSE) AS has_correction,
                      g.s3_key,
                      g.ftp_path
               FROM papers p
               LEFT JOIN grade_s_candidates g ON g.pmcid = p.pmcid
               WHERE p.pmcid = ANY(%s)
               ORDER BY COALESCE(p.citations, g.citations, 0) DESC, p.pmcid ASC
               LIMIT %s""",
            (norm_ids, limit),
        ).fetchall()
    else:
        rows = db.execute(
            """SELECT p.pmcid,
                      COALESCE(p.doi, g.doi) AS doi,
                      COALESCE(p.title, g.title, '') AS title,
                      COALESCE(p.journal_canonical, p.journal_raw, g.journal, '') AS journal,
                      COALESCE(p.year, g.year) AS year,
                      COALESCE(p.citations, g.citations, 0) AS citations,
                      COALESCE(p.has_correction, FALSE) AS has_correction,
                      g.s3_key,
                      g.ftp_path
               FROM papers p
               LEFT JOIN grade_s_candidates g ON g.pmcid = p.pmcid
               WHERE p.has_correction = TRUE
                 AND COALESCE(p.is_retracted, FALSE) = FALSE
                 AND p.pmcid ~ '^PMC[0-9]+$'
               ORDER BY COALESCE(p.citations, g.citations, 0) DESC, p.pmcid ASC
               LIMIT %s""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def compute_hit_fingerprint(pmcid: str, hit: dict[str, Any]) -> str:
    """Deterministic fingerprint for deduplicating supplemental SIFT hits."""
    payload = {
        "paper_id": normalize_pmcid(pmcid),
        "rule": hit.get("rule", "sift_overlap"),
        "a": hit.get("a"),
        "b": hit.get("b"),
        "mirror": bool(hit.get("mirror", False)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def write_scanner_hits(
    db: Any,
    paper: dict[str, Any],
    hits: list[dict[str, Any]],
    *,
    corrected_figures: set[str],
    notice_dois: list[str],
) -> list[int]:
    """Insert qualifying hits under pg_advisory_xact_lock(99001) with deduplication."""
    if not hits:
        return []
    pmcid = normalize_pmcid(paper["pmcid"])
    inserted_ids: list[int] = []

    db.execute(f"SELECT pg_advisory_xact_lock({ADVISORY_LOCK_KEY})")
    next_id = db.execute(
        "SELECT COALESCE(MAX(id), 0) + 1 AS id FROM scanner_hits"
    ).fetchone()["id"]

    for hit in hits:
        fingerprint = compute_hit_fingerprint(pmcid, hit)
        existing = db.execute(
            """SELECT id FROM scanner_hits
               WHERE paper_id = %s
                 AND scanner_name = %s
                 AND evidence_json->>'fingerprint' = %s""",
            (pmcid, SCANNER_NAME, fingerprint),
        ).fetchone()
        if existing:
            continue

        zncc = float(hit.get("zncc", 0.0))
        inliers = int(hit.get("inliers", 0))
        a_ref = (hit.get("a") or ["?"])[0]
        b_ref = (hit.get("b") or ["?"])[0]
        score = min(0.99, max(0.0, round(zncc, 3)))
        summary = (
            f"Uncorrected supplemental figure SIFT overlap in corrected paper {pmcid} "
            f"({a_ref} vs {b_ref}, ZNCC={zncc:.3f}, {inliers} inliers)"
        )
        evidence = dict(
            hit,
            fingerprint=fingerprint,
            corrected_figures=sorted(corrected_figures),
            notice_dois=notice_dois,
            doi=paper.get("doi"),
        )
        db.execute(
            """INSERT INTO scanner_hits
               (id, paper_id, scanner_name, score, status, summary, evidence_json)
               VALUES (%s, %s, %s, %s, 'new', %s, %s)""",
            (next_id, pmcid, SCANNER_NAME, score, summary, Jsonb(evidence)),
        )
        inserted_ids.append(next_id)
        next_id += 1

    return inserted_ids


# ---------------------------------------------------------------------------
# 5. End-to-End Paper Sweep & CLI
# ---------------------------------------------------------------------------


def _default_sift_scan(images: dict[str, Any]) -> list[dict[str, Any]]:
    from batch_scanner.detectors import visual_sift_forensics

    return visual_sift_forensics.scan(images)


def load_images_for_sift(paths: list[Path]) -> dict[str, Any]:
    """Load downloaded figure images into BGR numpy arrays within pixel budget."""
    images: dict[str, Any] = {}
    total_pixels = 0
    for path in paths:
        try:
            with Image.open(path) as im:
                px = im.width * im.height
                if px > MAX_IMAGE_PIXELS or (total_pixels + px) > MAX_PAPER_PIXELS:
                    continue
                total_pixels += px
        except Exception:
            continue
        arr = cv.imread(str(path))
        if arr is None or min(arr.shape[:2]) < 12:
            continue
        images[path.name] = arr
    return images


def select_uncorrected_supplemental_keys(
    s3_keys: list[str],
    corrected_figures: set[str],
    figure_labels: dict[str, str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Partition supplemental image keys into (uncorrected_candidates, skipped_corrected)."""
    labels = figure_labels or {}
    candidates: list[dict[str, str]] = []
    skipped_corrected: list[dict[str, str]] = []

    for key in s3_keys:
        name = Path(key).name
        if Path(name).suffix.lower() not in IMAGE_EXTS:
            continue
        label = (
            labels.get(name.lower())
            or labels.get(Path(name).stem.lower())
            or ""
        )
        if not is_supplemental_figure_asset(name, label):
            continue
        entry = {
            "s3_key": key,
            "filename": name,
            "figure_label": label,
            "tokens": sorted(extract_asset_figure_tokens(label, filename=name)),
        }
        if figure_already_corrected(label, corrected_figures, filename=name):
            skipped_corrected.append(entry)
        else:
            candidates.append(entry)

    return candidates, skipped_corrected


def sweep_paper(
    paper: dict[str, Any],
    *,
    write_hits: bool = False,
    db: Any = None,
    session: requests.Session | None = None,
    fetch_notices_fn: Callable[..., dict[str, Any]] = fetch_correction_notices,
    list_s3_fn: Callable[..., list[str]] = list_s3_paper_keys,
    download_s3_fn: Callable[..., Path] = download_s3_key,
    sift_scan_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] = _default_sift_scan,
) -> dict[str, Any]:
    """Process one corrected paper in either dry-run or write-hits mode."""
    pmcid = normalize_pmcid(paper["pmcid"])
    doi = paper.get("doi")

    notice_info = fetch_notices_fn(pmcid, doi, session=session)
    corrected_figures: set[str] = set(notice_info.get("corrected_figures") or ())
    notice_dois = [
        n["notice_doi"]
        for n in notice_info.get("notices") or ()
        if n.get("notice_doi")
    ]

    s3_keys = list_s3_fn(pmcid, paper.get("s3_key"), session=session)

    # Optionally parse JATS XML from S3 for exact figure labels
    figure_labels: dict[str, str] = {}
    xml_keys = [k for k in s3_keys if Path(k).suffix.lower() in XML_EXTS]
    if xml_keys:
        with tempfile.TemporaryDirectory(prefix=f"corr_xml_{pmcid}_") as tmp:
            try:
                xml_path = download_s3_fn(
                    xml_keys[0], Path(tmp) / Path(xml_keys[0]).name, session=session
                )
                figure_labels = parse_jats_figure_labels(xml_path.read_bytes())
            except Exception:
                figure_labels = {}

    candidates, skipped_corrected = select_uncorrected_supplemental_keys(
        s3_keys, corrected_figures, figure_labels
    )

    result: dict[str, Any] = {
        "pmcid": pmcid,
        "doi": doi,
        "verified_notices": len(notice_info.get("notices") or ()),
        "rejected_notices": len(notice_info.get("rejected_notices") or ()),
        "corrected_figures": sorted(corrected_figures),
        "candidate_supplements": candidates,
        "skipped_corrected_supplements": skipped_corrected,
        "hits_found": 0,
        "hits_written": 0,
        "written_hit_ids": [],
    }

    if not write_hits or not candidates:
        return result

    with tempfile.TemporaryDirectory(prefix=f"corr_sift_{pmcid}_") as tmpdir:
        tmp_root = Path(tmpdir)
        downloaded: list[Path] = []
        for cand in candidates:
            dest = tmp_root / cand["filename"]
            try:
                downloaded.append(
                    download_s3_fn(cand["s3_key"], dest, session=session)
                )
            except Exception:
                continue

        images = load_images_for_sift(downloaded)
        hits = sift_scan_fn(images) if images else []
        result["hits_found"] = len(hits)

        if hits and db is not None:
            written_ids = write_scanner_hits(
                db,
                paper,
                hits,
                corrected_figures=corrected_figures,
                notice_dois=notice_dois,
            )
            db.commit()
            result["hits_written"] = len(written_ids)
            result["written_hit_ids"] = written_ids

    return result


def run_sweep(
    db: Any,
    *,
    limit: int = 50,
    write_hits: bool = False,
    pmcids: list[str] | None = None,
    session: requests.Session | None = None,
    fetch_notices_fn: Callable[..., dict[str, Any]] = fetch_correction_notices,
    list_s3_fn: Callable[..., list[str]] = list_s3_paper_keys,
    download_s3_fn: Callable[..., Path] = download_s3_key,
    sift_scan_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] = _default_sift_scan,
) -> list[dict[str, Any]]:
    """Run the sweep across corrected papers from Postgres."""
    papers = fetch_corrected_papers(db, limit=limit, pmcids=pmcids)
    own_session = session is None
    sess = session or make_http_session()
    results: list[dict[str, Any]] = []
    try:
        for paper in papers:
            res = sweep_paper(
                paper,
                write_hits=write_hits,
                db=db if write_hits else None,
                session=sess,
                fetch_notices_fn=fetch_notices_fn,
                list_s3_fn=list_s3_fn,
                download_s3_fn=download_s3_fn,
                sift_scan_fn=sift_scan_fn,
            )
            results.append(res)
    finally:
        if own_session:
            sess.close()
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep uncorrected supplemental figures of already-corrected papers."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of corrected papers to process (default: 50).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Read-only preview of candidate uncorrected supplemental figures (default).",
    )
    mode.add_argument(
        "--write-hits",
        action="store_true",
        help="Download uncorrected supplemental figures, run SIFT, and write hits to Postgres.",
    )
    parser.add_argument(
        "--pmcids",
        nargs="+",
        default=None,
        help="Specific PMCID(s) to target (space- or comma-separated).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as formatted JSON.",
    )
    return parser.parse_args(argv)


def _flatten_pmcids(raw_pmcids: list[str] | None) -> list[str] | None:
    if not raw_pmcids:
        return None
    out: list[str] = []
    for item in raw_pmcids:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(normalize_pmcid(part))
    return out or None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    write_hits = bool(args.write_hits)
    pmcids = _flatten_pmcids(args.pmcids)

    with audit_db.connect() as db:
        results = run_sweep(
            db,
            limit=args.limit,
            write_hits=write_hits,
            pmcids=pmcids,
        )

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    mode_label = "WRITE-HITS" if write_hits else "DRY-RUN"
    print(f"[{mode_label}] Processed {len(results)} corrected paper(s):")
    for r in results:
        cands = [c["filename"] for c in r["candidate_supplements"]]
        skipped = [c["filename"] for c in r["skipped_corrected_supplements"]]
        print(
            f"  {r['pmcid']} (doi={r['doi'] or '-'})\n"
            f"    verified_notices={r['verified_notices']} rejected_notices={r['rejected_notices']} "
            f"corrected_figures={r['corrected_figures']}\n"
            f"    uncorrected_supplements ({len(cands)}): {cands}\n"
            f"    skipped_corrected ({len(skipped)}): {skipped}"
        )
        if write_hits:
            print(
                f"    hits_found={r['hits_found']} hits_written={r['hits_written']} "
                f"ids={r['written_hit_ids']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
