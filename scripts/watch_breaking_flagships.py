#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "lxml>=5",
#   "openpyxl>=3.1",
#   "pillow>=10",
#   "psycopg[binary]>=3.2",
#   "pymupdf>=1.24",
#   "requests>=2.32",
# ]
# ///
"""48-Hour Breaking Flagship Papers Watcher for Audit Science.

Polls Crossref (real-time publication dates) and OpenAlex (`publishedVersion` OA
locations & metadata enrichment) for newly published research articles in top
flagship journals, stages Source Data spreadsheets, full-resolution figures, and
published OA PDFs immediately, runs fast deterministic Source Data + image
forensics, pushes deterministic hits straight to the front of the Stage-1/Stage-2
audit worker queue (`breaking_flagship`), and emits compact digests when fresh
flagship papers produce cross-model-confirmed high/critical findings.

Usage:
  # Read-only dry-run against the last 72h of real flagship releases
  python3 scripts/watch_breaking_flagships.py watch --hours 72 --limit 15

  # Production run (stages bundles, scans, queues breaking hits, emits digest)
  python3 scripts/watch_breaking_flagships.py watch --hours 72 --apply --emit-digest

  # Print fresh (<7d) cross-model-confirmed high/critical flagship digest
  python3 scripts/watch_breaking_flagships.py digest --days 7 --all
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

import cv2 as cv
import requests
from lxml import html as markup
from PIL import Image
from psycopg.types.json import Jsonb
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "python"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from batch_scanner import staged, worker
from batch_scanner.detectors import (
    closures_v20,
    container_hidden_history,
    discovery_flywheel_v18,
    figure_vs_sourcedata,
    high_prec_v19,
    source_data_forensics,
    source_data_forensics_v8,
    source_data_forensics_v10,
    source_data_forensics_v15,
    supp_pdf_image_extract,
    vector_plot_forensics,
    visual_forensics_v12,
    visual_forensics_v13,
    visual_sift_forensics,
    visual_transforms_v21,
)
from batch_scanner.external_repos import extract_repo_links
from batch_scanner.fetch import (
    BOOKS,
    FIGURES,
    XML,
    FetchError,
    Package,
    _guard_response,
    dataset_links,
)
from batch_scanner.pacing import HostPacer, PublisherAdapter, RateLimited
from scripts import audit_db, audit_queue_cli

# ---------------------------------------------------------------------------
# Flagship Journal Registry (ISSNs, tiers, publisher routing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlagshipJournal:
    name: str
    slug: str
    tier: int  # 1 = core flagship, 2 = top portfolio flagship
    issns: tuple[str, ...]
    publisher: str  # "springer_nature" | "aaas" | "cell_press" | "nejm" | "lancet" | "jama"


FLAGSHIP_JOURNALS: tuple[FlagshipJournal, ...] = (
    # Tier 1: Core flagships
    FlagshipJournal("Nature", "nature", 1, ("0028-0836", "1476-4687"), "springer_nature"),
    FlagshipJournal("Science", "science", 1, ("0036-8075", "1095-9203"), "aaas"),
    FlagshipJournal("Cell", "cell", 1, ("0092-8674", "1097-4172"), "cell_press"),
    FlagshipJournal(
        "New England Journal of Medicine",
        "nejm",
        1,
        ("0028-4793", "1533-4406"),
        "nejm",
    ),
    FlagshipJournal("The Lancet", "lancet", 1, ("0140-6736", "1474-547X"), "lancet"),
    FlagshipJournal("JAMA", "jama", 1, ("0098-7484", "1538-3598"), "jama"),
    # Tier 2: Top Nature / Science / Cell / Lancet flagships
    FlagshipJournal(
        "Nature Medicine", "nat-med", 2, ("1078-8956", "1546-170X"), "springer_nature"
    ),
    FlagshipJournal(
        "Nature Biotechnology",
        "nat-biotechnol",
        2,
        ("1087-0156", "1546-1696"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Genetics", "nat-genet", 2, ("1061-4036", "1546-1718"), "springer_nature"
    ),
    FlagshipJournal(
        "Nature Communications", "nat-commun", 2, ("2041-1723",), "springer_nature"
    ),
    FlagshipJournal(
        "Science Translational Medicine",
        "sci-transl-med",
        2,
        ("1946-6234", "1946-6242"),
        "aaas",
    ),
    FlagshipJournal("Science Immunology", "sci-immunol", 2, ("2470-9468",), "aaas"),
    FlagshipJournal("Science Advances", "sci-adv", 2, ("2375-2548",), "aaas"),
    FlagshipJournal(
        "Nature Cell Biology",
        "nat-cell-biol",
        2,
        ("1465-7392", "1476-4679"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Immunology",
        "nat-immunol",
        2,
        ("1529-2908", "1529-2916"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Neuroscience",
        "nat-neurosci",
        2,
        ("1097-6256", "1546-1726"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Methods", "nat-methods", 2, ("1548-7091", "1548-7105"), "springer_nature"
    ),
    FlagshipJournal("Nature Cancer", "nat-cancer", 2, ("2662-1347",), "springer_nature"),
    FlagshipJournal(
        "Nature Metabolism", "nat-metab", 2, ("2522-5812",), "springer_nature"
    ),
    FlagshipJournal("Nature Aging", "nat-aging", 2, ("2662-8465",), "springer_nature"),
    FlagshipJournal(
        "Nature Biomedical Engineering",
        "nat-biomed-eng",
        2,
        ("2157-846X",),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Microbiology", "nat-microbiol", 2, ("2058-5276",), "springer_nature"
    ),
    FlagshipJournal(
        "Nature Chemical Biology",
        "nat-chem-biol",
        2,
        ("1552-4450", "1552-4469"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Structural & Molecular Biology",
        "nat-struct-mol-biol",
        2,
        ("1545-9985", "1545-9993"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Nature Materials",
        "nat-mater",
        2,
        ("1476-1122", "1476-4660"),
        "springer_nature",
    ),
    FlagshipJournal("Nature Energy", "nat-energy", 2, ("2058-7546",), "springer_nature"),
    FlagshipJournal(
        "Nature Chemistry",
        "nat-chem",
        2,
        ("1755-4330", "1755-4349"),
        "springer_nature",
    ),
    FlagshipJournal(
        "Cell Metabolism", "cell-metab", 2, ("1550-4131", "1932-7420"), "cell_press"
    ),
    FlagshipJournal(
        "Cell Stem Cell", "cell-stem-cell", 2, ("1934-5909", "1875-9777"), "cell_press"
    ),
    FlagshipJournal(
        "Cancer Cell", "cancer-cell", 2, ("1535-6108", "1878-3686"), "cell_press"
    ),
    FlagshipJournal(
        "Immunity", "immunity", 2, ("1074-7613", "1097-4180"), "cell_press"
    ),
    FlagshipJournal(
        "Molecular Cell", "mol-cell", 2, ("1097-2765", "1097-4164"), "cell_press"
    ),
    FlagshipJournal("Neuron", "neuron", 2, ("0896-6273", "1097-4199"), "cell_press"),
    FlagshipJournal(
        "The Lancet Oncology", "lancet-oncol", 2, ("1470-2045", "1474-5488"), "lancet"
    ),
    FlagshipJournal(
        "The Lancet Neurology", "lancet-neurol", 2, ("1474-4422", "1474-4465"), "lancet"
    ),
    FlagshipJournal(
        "The Lancet Infectious Diseases",
        "lancet-infect-dis",
        2,
        ("1473-3099", "1474-4457"),
        "lancet",
    ),
)

ISSN_TO_JOURNAL: dict[str, FlagshipJournal] = {
    issn.upper(): j for j in FLAGSHIP_JOURNALS for issn in j.issns
}

CROSSREF_URL = "https://api.crossref.org/works"
OPENALEX_URL = "https://api.openalex.org/works"
OPENALEX_SELECT = (
    "id,doi,ids,title,type,publication_date,publication_year,cited_by_count,"
    "primary_location,best_oa_location"
)
USER_AGENT = "ScienceAudit-FlagshipWatcher/1.0 (https://audit.science; mailto:audit@audit.science)"
WATCHER_LOCK_ID = 99004
DEFAULT_STATE_DIR = ROOT / "data_tmp" / "breaking_flagships"
MAX_FIGURES = 20
MAX_PDF_BYTES = 35 << 20
MAX_FIGURE_BYTES = 15 << 20
MAX_FAST_SCAN_BOOK_BYTES = 12 << 20

# Non-research front-matter / editorial / notice filters
NON_RESEARCH_TITLE_RE = re.compile(
    r"^\s*(?:"
    r"author\s+correction|publisher\s+correction|correction(?:\s+to|:|\b)|"
    r"erratum|corrigendum|retraction(?:\s+note|\s+notice|:|\b)|retracted:|"
    r"expression\s+of\s+concern|editorial(?:\s*:|$)|comment(?:\s+on|:|$)|"
    r"reply\s+to|author\s+reply|matters\s+arising|correspondence(?:\s*:|$)|"
    r"news\s*(?:&|and)\s*views|research\s+highlight|in\s+brief|world\s+view|"
    r"obituary|book\s+review|books\s+and\s+arts|books\s+et\s+al\.|"
    r"this\s+week\s+in\s+science|editors['’]?\s+choice|working\s+life|"
    r"spotlight(?:\s*:|$)|preview(?:\s*:|$)|commentary(?:\s*:|$)|"
    r"perspective(?:\s*:|$)|policy\s+forum|letter(?:\s+to\s+the\s+editor|:|$)|"
    r"clinical\s+problem-solving|images\s+in\s+clinical\s+medicine|"
    r"case\s+records\s+of\s+the\s+massachusetts\s+general\s+hospital"
    r")",
    re.IGNORECASE,
)

NEJM_NON_RESEARCH_DOI_RE = re.compile(
    r"^10\.1056/nejm(?:p|c|e|icm|clde|ms|hpr|vcm|pv|ra|cp|cpc|cps|cat|ai|cme)\d",
    re.IGNORECASE,
)

SPRINGER_IMAGE_RX = re.compile(
    r"(?:https?:)?//media\.springernature\.com/"
    r"(?:full|original|lw\d+|m\d+|w\d+)/springer-static/image/"
    r"[^\x22'\s<>?#]+?\.(?:png|jpe?g|webp|tiff?)\b",
    re.IGNORECASE,
)

SPRINGER_SIZE_PREFIX_RX = re.compile(
    r"(https://media\.springernature\.com/)(?:lw\d+|m\d+|w\d+)(/springer-static/image/)",
    re.IGNORECASE,
)


@dataclass
class DiscoveredPaper:
    doi: str
    title: str
    journal: str
    journal_slug: str
    tier: int
    publisher: str
    published_date: str  # YYYY-MM-DD
    year: int
    pmcid: str | None = None
    pmid: str | None = None
    oa_pdf_url: str | None = None
    oa_pdf_version: str | None = None
    repo_urls: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    citations: int = 0
    existing_pmcid: str | None = None
    existing_status: str | None = None

    @property
    def canonical_id(self) -> str:
        if self.existing_pmcid:
            return self.existing_pmcid
        if self.pmcid and re.fullmatch(r"PMC\d+", self.pmcid):
            return self.pmcid
        return "DOI_" + re.sub(r"[^A-Za-z0-9._-]+", "_", self.doi)

    @property
    def priority_score(self) -> float:
        return 1200.0 if self.tier == 1 else 1100.0

    @property
    def expected_impact_floor(self) -> float:
        return 100.0 if self.tier == 1 else 75.0


# ---------------------------------------------------------------------------
# Normalization & filtering helpers
# ---------------------------------------------------------------------------


def normalize_doi(raw: str | None) -> str:
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", (raw or "").strip().lower()
    )


def normalize_pmcid(raw: str | None) -> str | None:
    m = re.search(r"\bPMC(\d+)\b", str(raw or ""), re.IGNORECASE)
    return f"PMC{m.group(1)}" if m else None


def normalize_pmid(raw: str | None) -> str | None:
    m = re.search(r"(\d+)/?$", str(raw or "").strip())
    return m.group(1) if m else None


def clean_title(raw: str | None) -> str:
    return " ".join(
        html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", raw or "")).split()
    )


def is_research_article(
    doi: str,
    title: str,
    *,
    crossref_type: str | None = None,
    openalex_type: str | None = None,
) -> bool:
    doi_l = normalize_doi(doi)
    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi_l):
        return False
    # Springer Nature news/editorial/commentary prefixes use `10.1038/d...`
    if re.match(r"^10\.1038/d\d+", doi_l):
        return False
    if NEJM_NON_RESEARCH_DOI_RE.match(doi_l):
        return False
    if crossref_type and crossref_type not in ("journal-article",):
        return False
    if openalex_type and openalex_type not in ("article",):
        return False
    t = clean_title(title)
    if not t or len(t) < 12:
        return False
    if NON_RESEARCH_TITLE_RE.search(t):
        return False
    return True


def parse_crossref_date(item: dict[str, Any]) -> str | None:
    for key in ("published-online", "published", "published-print", "issued"):
        block = item.get(key)
        if not isinstance(block, dict):
            continue
        parts = block.get("date-parts")
        if not (isinstance(parts, list) and parts and isinstance(parts[0], list)):
            continue
        dp = parts[0]
        if len(dp) >= 3 and all(isinstance(x, int) for x in dp[:3]):
            return f"{dp[0]:04d}-{dp[1]:02d}-{dp[2]:02d}"
    created = (item.get("created") or {}).get("date-time") or ""
    if re.match(r"^\d{4}-\d{2}-\d{2}", created):
        return created[:10]
    return None


def resolve_journals(
    *,
    journals_filter: str | None = None,
    tier: str = "all",
) -> list[FlagshipJournal]:
    selected = list(FLAGSHIP_JOURNALS)
    if tier in ("1", "2"):
        t_int = int(tier)
        selected = [j for j in selected if j.tier == t_int]
    if journals_filter:
        tokens = {
            tok.strip().lower()
            for tok in journals_filter.split(",")
            if tok.strip()
        }
        matched = [
            j
            for j in selected
            if j.name.lower() in tokens
            or j.slug.lower() in tokens
            or any(i.lower() in tokens for i in j.issns)
        ]
        if not matched:
            raise ValueError(
                f"No flagship journals matched --journals={journals_filter!r}"
            )
        selected = matched
    return selected


def match_journal_by_issns(issns: list[str] | tuple[str, ...]) -> FlagshipJournal | None:
    for raw in issns or ():
        j = ISSN_TO_JOURNAL.get(str(raw).strip().upper())
        if j:
            return j
    return None


# ---------------------------------------------------------------------------
# Crossref & OpenAlex Polling
# ---------------------------------------------------------------------------


class MetadataPoller:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4,
                    backoff_factor=1.0,
                    status_forcelist=(429, 500, 502, 503, 504),
                    respect_retry_after_header=True,
                    raise_on_status=False,
                )
            ),
        )
        self.oa_key = audit_db.get_env("OPENALEX_API_KEY")
        self._next_oa = 0.0
        self._next_cr = 0.0

    def close(self) -> None:
        self.session.close()

    def _get_json(self, url: str, params: dict[str, Any], *, is_oa: bool = False) -> dict[str, Any]:
        if is_oa:
            wait = max(0.0, self._next_oa - time.monotonic())
            if wait:
                time.sleep(wait)
            self._next_oa = time.monotonic() + (0.12 if self.oa_key else 0.5)
            params = {"mailto": "audit@audit.science", **params}
            if self.oa_key:
                params["api_key"] = self.oa_key
        else:
            wait = max(0.0, self._next_cr - time.monotonic())
            if wait:
                time.sleep(wait)
            self._next_cr = time.monotonic() + 0.2
        try:
            with self.session.get(
                url, params=params, timeout=(10, 45), allow_redirects=False
            ) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"{url} HTTP {resp.status_code}")
                return resp.json()
        except requests.RequestException as exc:
            raise RuntimeError(f"{url} {type(exc).__name__}") from None

    def poll_crossref(
        self,
        journals: list[FlagshipJournal],
        since_date: str,
        until_date: str,
        *,
        max_pages_per_chunk: int = 8,
    ) -> list[DiscoveredPaper]:
        all_issns = sorted({issn for j in journals for issn in j.issns})
        allowed_slugs = {j.slug for j in journals}
        by_doi: dict[str, DiscoveredPaper] = {}
        chunk_size = 16

        for i in range(0, len(all_issns), chunk_size):
            chunk = all_issns[i : i + chunk_size]
            flt = ",".join(
                [
                    f"from-pub-date:{since_date}",
                    f"until-pub-date:{until_date}",
                    "type:journal-article",
                    *(f"issn:{issn}" for issn in chunk),
                ]
            )
            cursor = "*"
            for _ in range(max_pages_per_chunk):
                data = self._get_json(
                    CROSSREF_URL,
                    {
                        "filter": flt,
                        "rows": 200,
                        "cursor": cursor,
                        "select": (
                            "DOI,title,container-title,ISSN,published,"
                            "published-online,published-print,created,type,"
                            "link,relation"
                        ),
                    },
                )
                msg = data.get("message") or {}
                items = msg.get("items") or []
                if not items:
                    break
                for item in items:
                    doi = normalize_doi(item.get("DOI"))
                    title = clean_title((item.get("title") or [""])[0])
                    if not is_research_article(doi, title, crossref_type=item.get("type")):
                        continue
                    journal = match_journal_by_issns(item.get("ISSN") or [])
                    if not journal or journal.slug not in allowed_slugs:
                        continue
                    pub_date = parse_crossref_date(item)
                    if not pub_date or pub_date < since_date or pub_date > until_date:
                        continue
                    repo_urls = _extract_crossref_repo_urls(item)
                    existing = by_doi.get(doi)
                    if existing:
                        existing.repo_urls = sorted(set(existing.repo_urls) | set(repo_urls))
                        continue
                    by_doi[doi] = DiscoveredPaper(
                        doi=doi,
                        title=title,
                        journal=journal.name,
                        journal_slug=journal.slug,
                        tier=journal.tier,
                        publisher=journal.publisher,
                        published_date=pub_date,
                        year=int(pub_date[:4]),
                        repo_urls=repo_urls,
                        sources=["crossref"],
                    )
                nxt = msg.get("next-cursor")
                if not nxt or nxt == cursor or len(items) < 200:
                    break
                cursor = nxt
        return list(by_doi.values())

    def poll_openalex_published_oa(
        self,
        journals: list[FlagshipJournal],
        since_date: str,
        until_date: str,
        *,
        max_pages: int = 8,
    ) -> list[DiscoveredPaper]:
        """Poll OpenAlex for freshly published OA `publishedVersion` works in flagship ISSNs."""
        all_issns = sorted({issn for j in journals for issn in j.issns})
        allowed_slugs = {j.slug for j in journals}
        by_doi: dict[str, DiscoveredPaper] = {}
        chunk_size = 25

        for i in range(0, len(all_issns), chunk_size):
            chunk = all_issns[i : i + chunk_size]
            flt = (
                f"primary_location.source.issn:{'|'.join(chunk)},"
                f"from_publication_date:{since_date},"
                f"to_publication_date:{until_date},"
                "type:article,"
                "best_oa_location.version:publishedVersion"
            )
            cursor = "*"
            for _ in range(max_pages):
                page = self._get_json(
                    OPENALEX_URL,
                    {
                        "filter": flt,
                        "sort": "publication_date:desc",
                        "per-page": 100,
                        "cursor": cursor,
                        "select": OPENALEX_SELECT,
                    },
                    is_oa=True,
                )
                results = page.get("results") or []
                if not results:
                    break
                for w in results:
                    paper = _paper_from_openalex(w, allowed_slugs)
                    if paper and paper.doi not in by_doi:
                        by_doi[paper.doi] = paper
                nxt = (page.get("meta") or {}).get("next_cursor")
                if not nxt or nxt == cursor or len(results) < 100:
                    break
                cursor = nxt
        return list(by_doi.values())

    def enrich_with_openalex(self, papers: list[DiscoveredPaper]) -> int:
        """Batch-enrich discovered papers via OpenAlex (50 DOIs/call) for PMCID, PMID, and publishedVersion PDFs."""
        need = [p for p in papers if "openalex" not in p.sources]
        if not need:
            return 0
        by_doi = {p.doi: p for p in need}
        matched = 0
        dois = list(by_doi.keys())
        for i in range(0, len(dois), 50):
            batch = dois[i : i + 50]
            try:
                page = self._get_json(
                    OPENALEX_URL,
                    {
                        "filter": "doi:" + "|".join(batch),
                        "per-page": 50,
                        "select": OPENALEX_SELECT,
                    },
                    is_oa=True,
                )
            except RuntimeError:
                continue
            for w in page.get("results") or []:
                doi = normalize_doi(w.get("doi"))
                paper = by_doi.get(doi)
                if not paper:
                    continue
                matched += 1
                if "openalex" not in paper.sources:
                    paper.sources.append("openalex")
                ids = w.get("ids") or {}
                if not paper.pmcid:
                    paper.pmcid = normalize_pmcid(ids.get("pmcid"))
                if not paper.pmid:
                    paper.pmid = normalize_pmid(ids.get("pmid"))
                paper.citations = max(paper.citations, int(w.get("cited_by_count") or 0))
                loc = w.get("best_oa_location") or {}
                if loc.get("version") == "publishedVersion" and loc.get("pdf_url"):
                    paper.oa_pdf_url = loc["pdf_url"]
                    paper.oa_pdf_version = "publishedVersion"
        return matched


def _extract_crossref_repo_urls(item: dict[str, Any]) -> list[str]:
    relation = item.get("relation") or {}
    rel_ids = [
        entry["id"]
        for key in ("is-supplemented-by", "has-part", "references")
        for entry in (relation.get(key) or [])
        if isinstance(entry, dict) and entry.get("id")
    ]
    if not rel_ids:
        return []
    return sorted({link["url"] for link in dataset_links(" ".join(rel_ids))})


def _paper_from_openalex(
    work: dict[str, Any], allowed_slugs: set[str]
) -> DiscoveredPaper | None:
    doi = normalize_doi(work.get("doi"))
    title = clean_title(work.get("title"))
    if not is_research_article(doi, title, openalex_type=work.get("type")):
        return None
    src = (work.get("primary_location") or {}).get("source") or {}
    issns = list(src.get("issn") or [])
    if src.get("issn_l"):
        issns.append(src["issn_l"])
    journal = match_journal_by_issns(issns)
    if not journal or journal.slug not in allowed_slugs:
        return None
    pub_date = str(work.get("publication_date") or "")[:10]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", pub_date):
        return None
    ids = work.get("ids") or {}
    loc = work.get("best_oa_location") or {}
    oa_pdf = loc.get("pdf_url") if loc.get("version") == "publishedVersion" else None
    return DiscoveredPaper(
        doi=doi,
        title=title,
        journal=journal.name,
        journal_slug=journal.slug,
        tier=journal.tier,
        publisher=journal.publisher,
        published_date=pub_date,
        year=int(work.get("publication_year") or pub_date[:4]),
        pmcid=normalize_pmcid(ids.get("pmcid")),
        pmid=normalize_pmid(ids.get("pmid")),
        oa_pdf_url=oa_pdf,
        oa_pdf_version="publishedVersion" if oa_pdf else None,
        sources=["openalex"],
        citations=int(work.get("cited_by_count") or 0),
    )


def merge_discovered(
    crossref_papers: list[DiscoveredPaper],
    openalex_papers: list[DiscoveredPaper],
) -> list[DiscoveredPaper]:
    merged: dict[str, DiscoveredPaper] = {}
    for p in crossref_papers:
        merged[p.doi] = p
    for p in openalex_papers:
        cur = merged.get(p.doi)
        if not cur:
            merged[p.doi] = p
            continue
        if "openalex" not in cur.sources:
            cur.sources.append("openalex")
        cur.pmcid = cur.pmcid or p.pmcid
        cur.pmid = cur.pmid or p.pmid
        cur.oa_pdf_url = cur.oa_pdf_url or p.oa_pdf_url
        cur.oa_pdf_version = cur.oa_pdf_version or p.oa_pdf_version
        cur.citations = max(cur.citations, p.citations)
    return sorted(
        merged.values(),
        key=lambda p: (p.tier, -int(p.published_date.replace("-", "")), p.doi),
    )


# ---------------------------------------------------------------------------
# DB Deduplication & Reconciliation
# ---------------------------------------------------------------------------


def filter_existing_candidates(
    papers: list[DiscoveredPaper], *, rescan_existing: bool = False
) -> tuple[list[DiscoveredPaper], dict[str, int]]:
    """Query grade_s_candidates read-only to prevent duplicate ingestion."""
    if not papers:
        return [], {"already_watched": 0, "already_scanned": 0, "upgraded_pending": 0, "new": 0}
    dois = sorted({p.doi for p in papers})
    ids = sorted({p.canonical_id for p in papers})

    existing_by_doi: dict[str, dict[str, Any]] = {}
    existing_by_id: dict[str, dict[str, Any]] = {}
    with audit_db.connect() as conn:
        conn.read_only = True
        rows = conn.execute(
            """
            SELECT pmcid, lower(doi) AS doi, scan_status, scanned_at,
                   (impact_signals ? 'breaking_flagship_scanned_at') AS already_watched
            FROM grade_s_candidates
            WHERE pmcid = ANY(%s) OR (doi IS NOT NULL AND doi <> '' AND lower(doi) = ANY(%s))
            """,
            (ids, dois),
        ).fetchall()
        for r in rows:
            existing_by_id[r["pmcid"]] = dict(r)
            if r["doi"]:
                existing_by_doi[r["doi"]] = dict(r)

    eligible: list[DiscoveredPaper] = []
    counts = Counter()
    for p in papers:
        row = existing_by_doi.get(p.doi) or existing_by_id.get(p.canonical_id)
        if row:
            p.existing_pmcid = row["pmcid"]
            p.existing_status = row["scan_status"]
            if row["already_watched"] and not rescan_existing:
                counts["already_watched"] += 1
                continue
            if (
                row["scan_status"] in ("scanned_clean", "flagged")
                and row["scanned_at"] is not None
                and not rescan_existing
            ):
                counts["already_scanned"] += 1
                continue
            counts["upgraded_pending"] += 1
        else:
            counts["new"] += 1
        eligible.append(p)

    return eligible, {
        "already_watched": counts["already_watched"],
        "already_scanned": counts["already_scanned"],
        "upgraded_pending": counts["upgraded_pending"],
        "new": counts["new"],
    }


# ---------------------------------------------------------------------------
# Fast Asset Staging (Source Data + Full-Res Figures + OA PDF)
# ---------------------------------------------------------------------------


def extract_springer_figure_urls(article_html: str) -> list[str]:
    """Extract full-resolution Springer Nature figure image URLs from article HTML."""
    urls: list[str] = []
    seen: set[str] = set()
    for raw in SPRINGER_IMAGE_RX.findall(article_html):
        url = html.unescape(raw)
        if url.startswith("//"):
            url = "https:" + url
        elif url.startswith("http://"):
            url = "https://" + url[7:]
        # Upgrade resized thumbnail paths (/lw685/, /m685/, /w300/) to /full/
        url = SPRINGER_SIZE_PREFIX_RX.sub(r"\1full\2", url)
        if "nature-cms" in url or "logo" in url.lower():
            continue
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls[:MAX_FIGURES]


def extract_springer_pdf_url(article_html: str, article_url: str) -> str | None:
    try:
        tree = markup.fromstring(article_html.encode("utf-8"))
    except Exception:
        return None
    for meta in tree.xpath("//meta[@name='citation_pdf_url']"):
        content = (meta.get("content") or "").strip()
        if content:
            return urljoin(article_url, content)
    return None


def _download_checked_pdf(
    pkg: Package,
    url: str,
    dest_name: str,
    *,
    pacer: HostPacer | None = None,
    allow_external_host: bool = False,
) -> Path | None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    target = pkg.root / dest_name
    try:
        if allow_external_host:
            if pacer is not None:
                pacer.wait(parsed.hostname)
            with requests.get(
                url,
                stream=True,
                timeout=(6, 20),
                headers={"User-Agent": USER_AGENT},
            ) as resp:
                if pacer is not None:
                    pacer.record(parsed.hostname, resp.status_code, resp.headers.get("Retry-After"))
                if resp.status_code != 200:
                    return None
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit() and int(cl) > MAX_PDF_BYTES:
                    return None
                resp.raw.decode_content = True
                pkg.copy(resp.raw, dest_name, max_bytes=MAX_PDF_BYTES)
        else:
            pkg._download_bounded(url, dest_name, max_bytes=MAX_PDF_BYTES)
        if not target.is_file() or target.stat().st_size < 1024:
            target.unlink(missing_ok=True)
            return None
        with target.open("rb") as fh:
            magic = fh.read(5)
        if magic != b"%PDF-":
            target.unlink(missing_ok=True)
            return None
        if pkg.staged_urls is not None:
            pkg.staged_urls.append(url)
        return target
    except (FetchError, RateLimited):
        target.unlink(missing_ok=True)
        raise
    except Exception:
        target.unlink(missing_ok=True)
        return None


def _download_figures(pkg: Package, urls: list[str]) -> list[Path]:
    saved: list[Path] = []
    for idx, url in enumerate(urls[:MAX_FIGURES]):
        if pkg.remaining <= 0:
            break
        raw_name = Path(urlparse(url).path).name[-110:]
        ext = Path(raw_name).suffix.lower()
        if ext not in FIGURES:
            continue
        dest = f"fig{idx}-{raw_name}"
        try:
            pkg._download_bounded(url, dest, max_bytes=MAX_FIGURE_BYTES)
            p = pkg.root / dest
            if p.is_file() and p.stat().st_size > 1024:
                saved.append(p)
                if pkg.staged_urls is not None:
                    pkg.staged_urls.append(url)
            else:
                p.unlink(missing_ok=True)
        except (FetchError, RateLimited):
            (pkg.root / dest).unlink(missing_ok=True)
            raise
        except Exception:
            (pkg.root / dest).unlink(missing_ok=True)
            continue
    return saved


def _extract_pdf_figures(pdf_path: Path, root: Path, *, max_figures: int = MAX_FIGURES) -> list[Path]:
    """Extract embedded raster figures from an OA/AAP PDF when HTML figures aren't typeset yet."""
    tmp_dir = root / "_pdf_figs_tmp"
    extracted: list[Path] = []
    try:
        records = supp_pdf_image_extract.extract_supp_pdf_images(
            pdf_path, tmp_dir, render=False, max_pages=30
        )
        for idx, rec in enumerate(records):
            if len(extracted) >= max_figures:
                break
            src = Path(rec["path"])
            if not src.is_file():
                continue
            try:
                with Image.open(src) as im:
                    w, h = im.size
                if min(w, h) < 180 or w * h > 30_000_000:
                    continue
            except Exception:
                continue
            dest = root / f"pdffig-{idx:02d}{src.suffix.lower() or '.png'}"
            shutil.copy2(src, dest)
            extracted.append(dest)
    except Exception:
        pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return extracted


def stage_paper_assets(
    paper: DiscoveredPaper,
    root: Path,
    pacer: HostPacer,
    *,
    include_images: bool = True,
) -> dict[str, Any]:
    """Download available Source Data workbooks, full-res figures, and OA PDF into `root`."""
    pkg = Package(root)
    pkg.staged_urls = []
    pkg.session.mount("https://", PublisherAdapter(pacer, staging=True))
    pkg.session.hooks["response"].append(_guard_response)

    paper_dict = {
        "pmcid": paper.canonical_id,
        "doi": paper.doi,
        "source_urls": list(paper.repo_urls),
    }

    def configure(sub_pkg: Package) -> None:
        sub_pkg.session.mount("https://", PublisherAdapter(pacer, staging=True))
        sub_pkg.session.hooks["response"].append(_guard_response)
        sub_pkg.staged_urls = pkg.staged_urls

    article_html_chunks: list[str] = []
    source_data_urls: list[str] = []
    links: list[dict[str, Any]] = []
    if paper.repo_urls:
        links.extend(dataset_links(" ".join(paper.repo_urls), stored=True))
    pdf_path: Path | None = None
    html_figures: list[Path] = []
    pdf_figures: list[Path] = []
    errors: list[str] = []

    try:
        # 1) PMC S3 / Europe PMC if PMCID already exists (typically 48-72h OA releases)
        if paper.pmcid and re.fullmatch(r"PMC\d+", paper.pmcid):
            try:
                pkg.s3({"pmcid": paper.pmcid})
            except Exception:
                try:
                    pkg.europe({"pmcid": paper.pmcid})
                except Exception:
                    pass

        # 2) Springer Nature direct HTML (Source Data + full-res HTML figures + OA/AAP PDF)
        if paper.doi.startswith("10.1038/"):
            suffix = paper.doi.split("/", 1)[1]
            article_url = f"https://www.nature.com/articles/{quote(suffix, safe='.-_')}"
            try:
                source_data_urls = pkg._discover_publisher_book_urls(
                    paper_dict,
                    include_xml=True,
                    strict=True,
                    on_article=lambda txt: (
                        article_html_chunks.append(txt),
                        links.extend(extract_repo_links(txt) + dataset_links(txt)),
                    ),
                )
            except RateLimited:
                raise
            except Exception as exc:
                errors.append(f"nature_html:{type(exc).__name__}:{str(exc)[:100]}")

            if source_data_urls:
                try:
                    pkg.fetch_tables(source_data_urls, strict=False)
                except RateLimited:
                    raise
                except Exception as exc:
                    errors.append(f"tables:{type(exc).__name__}")

            if article_html_chunks:
                html_text = article_html_chunks[0]
                if include_images:
                    fig_urls = extract_springer_figure_urls(html_text)
                    if fig_urls:
                        try:
                            html_figures = _download_figures(pkg, fig_urls)
                        except RateLimited:
                            raise
                        except Exception as exc:
                            errors.append(f"figures:{type(exc).__name__}")

                pdf_url = extract_springer_pdf_url(html_text, article_url)
                if pdf_url:
                    try:
                        pdf_path = _download_checked_pdf(pkg, pdf_url, "article.pdf")
                    except RateLimited:
                        raise
                    except Exception as exc:
                        errors.append(f"nature_pdf:{type(exc).__name__}")

        # 3) Published-version OA PDF from OpenAlex (Science, Cell, NEJM, Lancet, etc.)
        if pdf_path is None and paper.oa_pdf_url and paper.oa_pdf_version == "publishedVersion":
            try:
                pdf_path = _download_checked_pdf(
                    pkg,
                    paper.oa_pdf_url,
                    "article.pdf",
                    pacer=pacer,
                    allow_external_host=True,
                )
            except RateLimited:
                raise
            except Exception as exc:
                errors.append(f"oa_pdf:{type(exc).__name__}")

        # 4) Public data repositories (Zenodo, Figshare, Dryad, OSF, GitHub)
        if links:
            existing_books = sum(1 for p in root.iterdir() if p.is_file() and p.suffix.lower() in BOOKS)
            try:
                pkg._repository_tables(links, existing_books, configure=configure)
            except RateLimited:
                raise
            except Exception as exc:
                errors.append(f"repos:{type(exc).__name__}")

        # 5) Extract embedded figures from OA/AAP PDF when no HTML figures were found
        if include_images and pdf_path is not None and not html_figures:
            existing_figs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in FIGURES]
            if not existing_figs:
                pdf_figures = _extract_pdf_figures(pdf_path, root)
    finally:
        pkg.session.close()

    all_files = [p for p in root.iterdir() if p.is_file()]
    assets = {
        "workbooks": sum(1 for p in all_files if p.suffix.lower() in BOOKS),
        "figures": sum(1 for p in all_files if p.suffix.lower() in FIGURES),
        "pdf": sum(1 for p in all_files if p.suffix.lower() == ".pdf"),
        "xml": sum(1 for p in all_files if p.suffix.lower() in XML),
        "html_figures": len(html_figures),
        "pdf_figures": len(pdf_figures),
    }
    return {
        "assets": assets,
        "staged_urls": list(dict.fromkeys(pkg.staged_urls or [])),
        "source_data_urls_discovered": len(source_data_urls),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Fast Deterministic Scanning (Source Data + Image Overlap + Cross-Modal PDF)
# ---------------------------------------------------------------------------


class _DetectorTimeout(TimeoutError):
    pass


def _run_bounded(fn, timeout_sec: int, *, label: str, timeouts: list[str] | None = None):
    """Run a deterministic detector with a soft per-detector wall-clock cap."""
    use_alarm = (
        timeout_sec > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        try:
            return fn()
        except Exception:
            return []

    def _on_alarm(_signum, _frame):
        raise _DetectorTimeout(label)

    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(int(timeout_sec))
    try:
        return fn()
    except _DetectorTimeout:
        if timeouts is not None:
            timeouts.append(f"timeout:{label}")
        return []
    except Exception:
        return []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def _load_quarantined_rules() -> set[str]:
    """Load empirically quarantined rules from audit_queue_cli so breaking queue stays high-EV."""
    excluded = set(audit_queue_cli.ZERO_TP_RULES)
    try:
        with audit_db.connect() as conn:
            conn.read_only = True
            excluded.update(audit_queue_cli._auto_quarantined_rules(conn).keys())
    except Exception:
        pass
    return excluded


@source_data_forensics.shared_workbooks()
def scan_flagship_bundle(
    root: Path,
    *,
    include_images: bool = True,
    timings: dict[str, float] | None = None,
    timeouts: list[str] | None = None,
    quarantined_rules: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run fast deterministic Source Data, image overlap, and PDF cross-modal scanners."""
    files = sorted(p for p in root.iterdir() if p.is_file())
    if not files:
        return []
    dedup = worker._dedup_by_sha256(files)
    all_books = [f for f in dedup if f.suffix.lower() in BOOKS]
    books = [f for f in all_books if f.stat().st_size <= MAX_FAST_SCAN_BOOK_BYTES]
    xlsx_files = [f for f in books if f.suffix.lower() == ".xlsx"]
    xml_files = [f for f in dedup if f.suffix.lower() in XML]
    pdf_files = [f for f in dedup if f.suffix.lower() == ".pdf"]
    fig_files = [f for f in dedup if f.suffix.lower() in FIGURES]

    hits: list[dict[str, Any]] = []

    # 1) Source Data forensics (formula, offset, midpoint, replicate, PRNG, affine, closures)
    t_sd = time.monotonic()
    if books:
        disclosed = source_data_forensics_v8.disclosed_books(books, xml_files)
        hits.extend(
            _run_bounded(
                lambda: source_data_forensics_v10.scan_paper(
                    books, disclosed=disclosed, xml=xml_files, only=False
                ),
                30,
                label="sd_v10",
                timeouts=timeouts,
            )
        )
        hits.extend(
            _run_bounded(
                lambda: source_data_forensics_v15.scan_paper(
                    books, disclosed=disclosed, xml=xml_files
                ),
                12,
                label="sd_v15",
                timeouts=timeouts,
            )
        )
        hits.extend(
            _run_bounded(
                lambda: high_prec_v19.scan_paper(workbook_paths=books),
                12,
                label="sd_v19",
                timeouts=timeouts,
            )
        )
        hits.extend(
            _run_bounded(
                lambda: discovery_flywheel_v18.scan_paper(
                    xml_paths=xml_files, workbook_paths=books, pdf_paths=()
                ),
                12,
                label="sd_v18",
                timeouts=timeouts,
            )
        )
        hits.extend(
            _run_bounded(
                lambda: closures_v20.scan_paper(
                    xml_paths=xml_files, workbook_paths=books, image_paths=()
                ),
                12,
                label="sd_v20",
                timeouts=timeouts,
            )
        )
        if xlsx_files:
            hits.extend(
                _run_bounded(
                    lambda: container_hidden_history.scan_paper(
                        xlsx_files, xml=xml_files[0] if xml_files else None
                    ),
                    10,
                    label="container_v14",
                    timeouts=timeouts,
                )
            )
    if timings is not None:
        timings["sd_sec"] = round(time.monotonic() - t_sd, 2)

    # 2) Image duplication / overlap / transform forensics
    t_img = time.monotonic()
    if include_images and fig_files:
        images: dict[str, Any] = {}
        pixels = 0
        for f in fig_files:
            try:
                with Image.open(f) as im:
                    pixels += im.width * im.height
                    if pixels > 240_000_000 or im.width * im.height > 30_000_000:
                        continue
                arr = cv.imread(str(f))
                if arr is not None and min(arr.shape[:2]) >= 64:
                    images[f.name] = arr
            except Exception:
                continue
        if images:
            hits.extend(
                _run_bounded(
                    lambda: visual_sift_forensics.scan(images),
                    15,
                    label="visual_sift",
                    timeouts=timeouts,
                )
            )
            hits.extend(
                _run_bounded(
                    lambda: visual_forensics_v12.scan_paper_v12(images, max_panels=48),
                    25,
                    label="visual_v12",
                    timeouts=timeouts,
                )
            )
            hits.extend(
                _run_bounded(
                    lambda: visual_forensics_v13.scan_paper_v13(
                        images, max_panels=48, max_strips=48
                    ),
                    15,
                    label="visual_v13",
                    timeouts=timeouts,
                )
            )
            hits.extend(
                _run_bounded(
                    lambda: visual_transforms_v21.scan_paper(images),
                    20,
                    label="visual_v21",
                    timeouts=timeouts,
                )
            )
    if timings is not None:
        timings["img_sec"] = round(time.monotonic() - t_img, 2)

    # 3) Fast cross-modal PDF vs Source Data / vector dot checks
    t_pdf = time.monotonic()
    if pdf_files:
        hits.extend(
            _run_bounded(
                lambda: vector_plot_forensics.scan_paper(pdf_files[:1]),
                10,
                label="vector_v11",
                timeouts=timeouts,
            )
        )
        if xlsx_files:
            hits.extend(
                _run_bounded(
                    lambda: figure_vs_sourcedata.scan_paper(
                        pdf_files[:1], xlsx_files, xml_files
                    ),
                    10,
                    label="fig_vs_sd_v11",
                    timeouts=timeouts,
                )
            )
    if timings is not None:
        timings["pdf_sec"] = round(time.monotonic() - t_pdf, 2)

    # Exclude known 0% TP, high-FP, and live auto-quarantined rules before queuing at the front of Stage-1
    excluded = worker.ZERO_TP_RULES | worker.HIGH_FP_RULES
    hits = [h for h in hits if h.get("rule") not in excluded]
    if quarantined_rules:
        hits = [h for h in hits if worker.scanner_name(h) not in quarantined_rules]
    if not hits:
        return []
    return json.loads(
        json.dumps(worker.reserved_leads(hits, {}), default=worker.convert, allow_nan=False)
    )


# ---------------------------------------------------------------------------
# Atomic DB Commit (Upsert candidate + Front-of-queue scanner_hits)
# ---------------------------------------------------------------------------


def commit_flagship_result(
    conn,
    paper: DiscoveredPaper,
    stage_info: dict[str, Any],
    staged_signals: dict[str, Any] | None,
    hits: list[dict[str, Any]],
    *,
    scanned: bool,
) -> tuple[str, list[int]]:
    """Atomically upsert grade_s_candidates and push hits to the front of scanner_hits."""
    now_iso = datetime.now(timezone.utc).isoformat()
    assets = stage_info["assets"]
    has_sd = assets["workbooks"] > 0
    scan_status = (
        ("flagged" if hits else "scanned_clean")
        if scanned
        else "pending"
    )
    impact_signals: dict[str, Any] = {
        "breaking_flagship": True,
        "breaking_tier": paper.tier,
        "breaking_journal_slug": paper.journal_slug,
        "breaking_published_date": paper.published_date,
        "breaking_discovered_at": now_iso,
        "breaking_sources": paper.sources,
        "assets": {
            "xml": assets["xml"],
            "pdf": assets["pdf"],
            "figures": assets["figures"],
            "workbooks": assets["workbooks"],
        },
    }
    if scanned:
        impact_signals["breaking_flagship_scanned_at"] = now_iso
    if paper.oa_pdf_url:
        impact_signals["oa_pdf_url"] = paper.oa_pdf_url
        impact_signals["oa_pdf_version"] = paper.oa_pdf_version
    if staged_signals:
        impact_signals.update(staged_signals)

    source_urls = sorted(
        set(paper.repo_urls)
        | set(stage_info.get("staged_urls") or [])
        | ({paper.oa_pdf_url} if paper.oa_pdf_url else set())
    )

    inserted_hit_ids: list[int] = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(99001)")
        # Re-check by lower(doi) under lock to guarantee zero duplicate rows
        existing = conn.execute(
            """
            SELECT pmcid FROM grade_s_candidates
            WHERE pmcid = %s OR (doi IS NOT NULL AND doi <> '' AND lower(doi) = %s)
            LIMIT 1
            """,
            (paper.canonical_id, paper.doi),
        ).fetchone()
        pmcid = existing["pmcid"] if existing else paper.canonical_id

        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, pmid, doi, title, journal, year, citations,
                corpus_source, source_urls, has_source_data,
                predicted_grade, priority_score, impact_signals,
                scan_status, scanned_at, findings_proposed, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s,
                'breaking_flagship', %s, %s,
                'S', %s, %s,
                %s, CASE WHEN %s THEN NOW() ELSE NULL END, %s, NOW()
            )
            ON CONFLICT (pmcid) DO UPDATE SET
                pmid = COALESCE(grade_s_candidates.pmid, EXCLUDED.pmid),
                doi = COALESCE(NULLIF(grade_s_candidates.doi, ''), EXCLUDED.doi),
                title = COALESCE(NULLIF(grade_s_candidates.title, ''), EXCLUDED.title),
                journal = COALESCE(NULLIF(grade_s_candidates.journal, ''), EXCLUDED.journal),
                year = COALESCE(grade_s_candidates.year, EXCLUDED.year),
                citations = GREATEST(grade_s_candidates.citations, EXCLUDED.citations),
                source_urls = CASE
                    WHEN jsonb_typeof(grade_s_candidates.source_urls) = 'array'
                         AND jsonb_array_length(grade_s_candidates.source_urls) > 0
                    THEN grade_s_candidates.source_urls
                    ELSE EXCLUDED.source_urls
                END,
                has_source_data = grade_s_candidates.has_source_data OR EXCLUDED.has_source_data,
                predicted_grade = 'S',
                priority_score = GREATEST(grade_s_candidates.priority_score, EXCLUDED.priority_score),
                impact_signals = COALESCE(grade_s_candidates.impact_signals, '{}'::jsonb) || EXCLUDED.impact_signals,
                scan_status = CASE
                    WHEN %s THEN EXCLUDED.scan_status
                    ELSE grade_s_candidates.scan_status
                END,
                scanned_at = CASE
                    WHEN %s THEN COALESCE(grade_s_candidates.scanned_at, NOW())
                    ELSE grade_s_candidates.scanned_at
                END,
                findings_proposed = GREATEST(grade_s_candidates.findings_proposed, EXCLUDED.findings_proposed),
                updated_at = NOW()
            """,
            (
                pmcid,
                paper.pmid,
                paper.doi,
                paper.title,
                paper.journal,
                paper.year,
                paper.citations,
                Jsonb(source_urls),
                has_sd,
                paper.priority_score,
                Jsonb(impact_signals),
                scan_status,
                scanned,
                len(hits),
                scanned,
                scanned,
            ),
        )

        if hits:
            next_id = int(
                conn.execute("SELECT COALESCE(MAX(id), 0) + 1 AS id FROM scanner_hits").fetchone()["id"]
            )
            for hit in hits:
                fp = hashlib.sha256(json.dumps(hit, sort_keys=True).encode()).hexdigest()
                sname = worker.scanner_name(hit)
                dup = conn.execute(
                    """
                    SELECT id FROM scanner_hits
                    WHERE paper_id = %s AND scanner_name = %s
                      AND evidence_json->>'fingerprint' = %s
                    LIMIT 1
                    """,
                    (pmcid, sname, fp),
                ).fetchone()
                if dup:
                    continue
                score = float(hit.get("score", 0.95) or 0.95)
                expected_impact = round(
                    paper.expected_impact_floor + min(9.9, max(0.0, score)), 6
                )
                evidence = dict(
                    hit,
                    fingerprint=fp,
                    cohort="breaking_flagship",
                    breaking_flagship=True,
                    breaking_tier=paper.tier,
                    published_date=paper.published_date,
                    doi=paper.doi,
                    journal=paper.journal,
                    grade="S",
                )
                smeta = {
                    "breaking_flagship": True,
                    "breaking_tier": paper.tier,
                    "breaking_journal": paper.journal,
                    "breaking_published_date": paper.published_date,
                    "breaking_detected_at": now_iso,
                }
                summary = (
                    f"[Breaking {paper.journal} {paper.published_date}] "
                    f"Review {hit['rule'].replace('_', ' ')}"
                )
                conn.execute(
                    """
                    INSERT INTO scanner_hits (
                        id, paper_id, scanner_name, score, status,
                        summary, evidence_json, source_metadata,
                        expected_impact, is_private, private_scope
                    )
                    VALUES (%s, %s, %s, %s, 'new', %s, %s, %s, %s, FALSE, NULL)
                    """,
                    (
                        next_id,
                        pmcid,
                        sname,
                        score,
                        summary,
                        Jsonb(evidence),
                        Jsonb(smeta),
                        expected_impact,
                    ),
                )
                inserted_hit_ids.append(next_id)
                next_id += 1
    return pmcid, inserted_hit_ids


# ---------------------------------------------------------------------------
# Compact Daily / On-Hit Digest for Fresh Confirmed Flagship Findings
# ---------------------------------------------------------------------------


def gather_breaking_digest(*, days: int = 7) -> dict[str, Any]:
    """Query fresh (<days) breaking flagship findings that are cross-model-confirmed high/critical."""
    cutoff_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    with audit_db.connect() as conn:
        conn.read_only = True
        confirmed = [
            dict(r)
            for r in conn.execute(
                """
                SELECT f.id AS finding_id,
                       f.paper_id,
                       f.effective_severity,
                       f.conclusion_impact,
                       f.category_canonical,
                       COALESCE(NULLIF(f.lay_title, ''), f.title) AS headline,
                       f.is_embargoed,
                       f.updated_at AS confirmed_at,
                       COALESCE(p.doi, g.doi) AS doi,
                       COALESCE(NULLIF(p.journal_canonical, ''), g.journal, '') AS journal,
                       COALESCE(
                           f.source_metadata->>'breaking_published_date',
                           g.impact_signals->>'breaking_published_date'
                       ) AS published_date
                FROM findings f
                LEFT JOIN papers p ON p.pmcid = f.paper_id
                LEFT JOIN grade_s_candidates g ON g.pmcid = f.paper_id
                WHERE f.effective_verdict = 'confirmed'
                  AND f.cross_model_verified = TRUE
                  AND f.effective_severity IN ('critical', 'high')
                  AND (
                      COALESCE((f.source_metadata->>'breaking_flagship')::boolean, FALSE)
                      OR COALESCE((g.impact_signals->>'breaking_flagship')::boolean, FALSE)
                  )
                  AND (
                      f.updated_at >= NOW() - make_interval(days => %s)
                      OR COALESCE(
                          f.source_metadata->>'breaking_published_date',
                          g.impact_signals->>'breaking_published_date',
                          ''
                      ) >= %s
                  )
                ORDER BY
                    CASE f.effective_severity WHEN 'critical' THEN 0 ELSE 1 END,
                    f.updated_at DESC
                """,
                (days, cutoff_date),
            ).fetchall()
        ]
        queue_counts = dict(
            conn.execute(
                """
                SELECT
                  (SELECT COUNT(*) FROM scanner_hits
                   WHERE status = 'new' AND NOT is_private
                     AND (COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE)
                       OR COALESCE((evidence_json->>'breaking_flagship')::boolean, FALSE))) AS hits_new,
                  (SELECT COUNT(*) FROM scanner_hits
                   WHERE status = 'under_review' AND NOT is_private
                     AND (COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE)
                       OR COALESCE((evidence_json->>'breaking_flagship')::boolean, FALSE))) AS hits_s1_in_progress,
                  (SELECT COUNT(*) FROM findings
                   WHERE effective_verdict = 'under_review'
                     AND COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE)) AS findings_s2_waiting
                """
            ).fetchone()
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_days": days,
        "confirmed_high_critical": confirmed,
        "queue": queue_counts,
    }


def render_digest_markdown(digest: dict[str, Any], *, unseen_only: list[dict[str, Any]] | None = None) -> str:
    items = unseen_only if unseen_only is not None else digest["confirmed_high_critical"]
    q = digest["queue"]
    lines = [
        f"# Breaking Flagship Digest ({digest['generated_at'][:16]} UTC)",
        "",
        f"- **Fresh confirmed high/critical ({digest['window_days']}d):** {len(items)}",
        f"- **Active breaking queue:** {q['hits_new']} new hits | {q['hits_s1_in_progress']} in Stage-1 | {q['findings_s2_waiting']} awaiting Stage-2",
        "",
    ]
    if not items:
        lines.append("No new cross-model-confirmed high/critical breaking flagship findings in this window.")
    else:
        for it in items:
            emb = " [EMBARGOED]" if it.get("is_embargoed") else ""
            lines.append(
                f"- **#{it['finding_id']} [{it['effective_severity'].upper()}]**{emb} "
                f"*{it['journal']}* ({it.get('published_date') or 'recent'}) — "
                f"{it['headline']} (`{it.get('doi') or it['paper_id']}`)"
            )
    return "\n".join(lines) + "\n"


def emit_digest(
    *,
    days: int = 7,
    include_seen: bool = False,
    state_file: Path = DEFAULT_STATE_DIR / "digest_state.json",
    out_dir: Path = DEFAULT_STATE_DIR,
    mark_seen: bool = False,
    as_json: bool = False,
) -> dict[str, Any]:
    digest = gather_breaking_digest(days=days)
    seen_ids: set[int] = set()
    if state_file.is_file():
        with suppress(Exception):
            seen_ids = {int(x) for x in json.loads(state_file.read_text()).get("alerted_finding_ids", [])}

    confirmed = digest["confirmed_high_critical"]
    to_emit = confirmed if include_seen else [c for c in confirmed if int(c["finding_id"]) not in seen_ids]
    digest["emitted_count"] = len(to_emit)
    digest["emitted"] = to_emit

    if mark_seen:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest_digest.json").write_text(
            json.dumps(digest, indent=2, default=str) + "\n", encoding="utf-8"
        )
        (out_dir / "latest_digest.md").write_text(
            render_digest_markdown(digest, unseen_only=to_emit), encoding="utf-8"
        )
        if to_emit:
            seen_ids.update(int(c["finding_id"]) for c in to_emit)
            state_file.parent.mkdir(parents=True, exist_ok=True)
            state_file.write_text(
                json.dumps(
                    {
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                        "alerted_finding_ids": sorted(seen_ids),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    if as_json:
        print(json.dumps(digest, indent=2, default=str))
    else:
        print(render_digest_markdown(digest, unseen_only=to_emit), end="")
    return digest


# ---------------------------------------------------------------------------
# Watch Orchestrator
# ---------------------------------------------------------------------------


def run_watch(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    journals = resolve_journals(journals_filter=args.journals, tier=args.tier)
    now = datetime.now(timezone.utc)
    since_cr = (now - timedelta(hours=args.hours)).strftime("%Y-%m-%d")
    until_cr = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    oa_hours = max(args.hours, args.openalex_hours)
    since_oa = (now - timedelta(hours=oa_hours)).strftime("%Y-%m-%d")

    poller = MetadataPoller()
    try:
        cr_papers = poller.poll_crossref(journals, since_cr, until_cr)
        oa_papers = poller.poll_openalex_published_oa(journals, since_oa, until_cr)
        merged = merge_discovered(cr_papers, oa_papers)
        oa_enriched = poller.enrich_with_openalex(merged)
    finally:
        poller.close()

    eligible, dedup_counts = filter_existing_candidates(
        merged, rescan_existing=args.rescan_existing
    )
    to_process = eligible[: args.limit] if args.limit and args.limit > 0 else eligible

    summary: dict[str, Any] = {
        "mode": "apply" if args.apply else "dry_run",
        "window_hours": args.hours,
        "openalex_window_hours": oa_hours,
        "since_date": since_cr,
        "journals_monitored": len(journals),
        "discovered": {
            "crossref": len(cr_papers),
            "openalex_published_oa": len(oa_papers),
            "merged_unique_dois": len(merged),
            "openalex_enriched": oa_enriched,
            "by_journal": dict(Counter(p.journal for p in merged).most_common()),
        },
        "dedup": dedup_counts,
        "selected_for_staging": len(to_process),
        "processed": 0,
        "with_source_data": 0,
        "with_figures": 0,
        "with_pdf": 0,
        "total_workbooks": 0,
        "total_figures": 0,
        "papers_with_hits": 0,
        "hits_detected": 0,
        "hits_enqueued": 0,
        "rate_limited": 0,
        "records": [],
    }

    if args.discover_only or not to_process:
        summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
        return summary

    if args.apply and args.local_dir:
        args.local_dir.mkdir(parents=True, exist_ok=True)
    if args.apply and audit_db.get_env("GCP_PROJECT"):
        os.environ["GCP_PROJECT"] = audit_db.get_env("GCP_PROJECT")

    pacer = HostPacer(args.min_interval, args.max_interval)
    quarantined_rules = set() if args.skip_scan else _load_quarantined_rules()
    db_conn = audit_db.connect() if args.apply else None
    try:
        if db_conn is not None:
            db_conn.autocommit = True
            locked = db_conn.execute(
                "SELECT pg_try_advisory_lock(%s) AS locked", (args.lock_id,)
            ).fetchone()["locked"]
            if not locked:
                raise SystemExit(
                    f"breaking flagship watcher already running (lock {args.lock_id})"
                )

        for idx, paper in enumerate(to_process, 1):
            with tempfile.TemporaryDirectory(prefix="flagship_") as tmp:
                root = Path(tmp)
                t_stage = time.monotonic()
                try:
                    stage_info = stage_paper_assets(
                        paper, root, pacer, include_images=not args.skip_images
                    )
                except RateLimited as exc:
                    summary["rate_limited"] += 1
                    summary["records"].append(
                        {
                            "doi": paper.doi,
                            "journal": paper.journal,
                            "published_date": paper.published_date,
                            "status": "rate_limited",
                            "error": str(exc),
                        }
                    )
                    break
                stage_sec = round(time.monotonic() - t_stage, 2)

                assets = stage_info["assets"]
                scan_timings: dict[str, float] = {}
                scan_timeouts: list[str] = []
                hits = (
                    []
                    if args.skip_scan
                    else scan_flagship_bundle(
                        root,
                        include_images=not args.skip_images,
                        timings=scan_timings,
                        timeouts=scan_timeouts,
                        quarantined_rules=quarantined_rules,
                    )
                )
                if scan_timeouts:
                    stage_info["errors"].extend(scan_timeouts)

                staged_signals: dict[str, Any] | None = None
                enqueued_ids: list[int] = []
                saved_pmcid = paper.canonical_id
                if args.apply and db_conn is not None:
                    has_stageable = (
                        assets["workbooks"] + assets["figures"] + assets["pdf"]
                    ) > 0
                    if has_stageable and (args.gcs_bucket or args.local_dir):
                        try:
                            staged_signals = staged.publish(
                                root,
                                paper.canonical_id,
                                stage_info["staged_urls"],
                                args.local_dir,
                                args.gcs_bucket,
                                extensions=staged.STAGED_ASSETS,
                            )
                        except FetchError as exc:
                            stage_info["errors"].append(f"publish:{exc}")
                    saved_pmcid, enqueued_ids = commit_flagship_result(
                        db_conn,
                        paper,
                        stage_info,
                        staged_signals,
                        hits,
                        scanned=not args.skip_scan,
                    )

                summary["processed"] += 1
                summary["with_source_data"] += int(assets["workbooks"] > 0)
                summary["with_figures"] += int(assets["figures"] > 0)
                summary["with_pdf"] += int(assets["pdf"] > 0)
                summary["total_workbooks"] += assets["workbooks"]
                summary["total_figures"] += assets["figures"]
                summary["papers_with_hits"] += int(bool(hits))
                summary["hits_detected"] += len(hits)
                summary["hits_enqueued"] += len(enqueued_ids)
                rec_entry = {
                    "pmcid": saved_pmcid,
                    "doi": paper.doi,
                    "journal": paper.journal,
                    "tier": paper.tier,
                    "published_date": paper.published_date,
                    "sources": paper.sources,
                    "assets": assets,
                    "timings": {"stage_sec": stage_sec, **scan_timings},
                    "hits_detected": len(hits),
                    "hit_rules": [worker.scanner_name(h) for h in hits],
                    "enqueued_hit_ids": enqueued_ids,
                    "errors": stage_info["errors"],
                }
                summary["records"].append(rec_entry)
                if not args.json:
                    print(
                        f"[flagship {idx}/{len(to_process)}] {paper.journal} {paper.doi} "
                        f"wb={assets['workbooks']} fig={assets['figures']} pdf={assets['pdf']} "
                        f"stage={stage_sec}s sd={scan_timings.get('sd_sec', 0)}s "
                        f"img={scan_timings.get('img_sec', 0)}s pdf_s={scan_timings.get('pdf_sec', 0)}s "
                        f"hits={len(hits)}",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        if db_conn is not None:
            db_conn.close()

    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="48-Hour Breaking Flagship Papers Watcher & Digest CLI"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("watch", help="Poll, stage, scan, and fast-track fresh flagship releases")
    mode = w.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="Read-only validation mode: poll, dedup, stage to temp dir, and scan without DB/GCS writes (default)",
    )
    mode.add_argument(
        "--apply",
        dest="apply",
        action="store_true",
        help="Commit candidates, staged GCS bundles, and front-of-queue breaking_flagship hits",
    )
    w.set_defaults(apply=False)
    w.add_argument("--hours", type=int, default=72, help="Crossref rolling publication window in hours (default: 72)")
    w.add_argument(
        "--openalex-hours",
        type=int,
        default=168,
        help="OpenAlex publishedVersion OA lookback in hours to cover indexing lag (default: 168)",
    )
    w.add_argument(
        "--journals",
        default="",
        help="Optional comma-separated flagship journal names, slugs, or ISSNs to filter",
    )
    w.add_argument("--tier", choices=("all", "1", "2"), default="all")
    w.add_argument("--limit", type=int, default=50, help="Max new papers to stage/scan per run (0 = unlimited)")
    w.add_argument("--discover-only", action="store_true", help="Poll Crossref + OpenAlex and DB dedup only")
    w.add_argument("--skip-scan", action="store_true", help="Stage assets without running detectors")
    w.add_argument("--skip-images", action="store_true", help="Skip figure download/PDF extraction and visual detectors")
    w.add_argument("--rescan-existing", action="store_true", help="Include papers already scanned in grade_s_candidates")
    w.add_argument("--min-interval", type=float, default=2.0, help="Per-host minimum pacing interval in seconds")
    w.add_argument("--max-interval", type=float, default=30.0)
    w.add_argument("--local-dir", type=Path, default=None, help="Optional local cache directory for staged bundles")
    w.add_argument("--gcs-bucket", default=audit_db.get_env("GCS_CORPUS_BUCKET"))
    w.add_argument("--no-gcs", action="store_true")
    w.add_argument("--lock-id", type=int, default=WATCHER_LOCK_ID)
    w.add_argument("--emit-digest", action="store_true", help="Emit breaking-flagship confirmed findings digest after run")
    w.add_argument("--digest-days", type=int, default=7)
    w.add_argument("--json", action="store_true", help="Print full machine-readable JSON summary")

    d = sub.add_parser("digest", help="Emit compact digest of fresh cross-model-confirmed high/critical flagship findings")
    d.add_argument("--days", type=int, default=7)
    d.add_argument("--all", dest="include_seen", action="store_true", help="Show all findings in window even if already alerted")
    d.add_argument("--mark-seen", action="store_true", help="Persist latest digest files and mark emitted finding IDs seen")
    d.add_argument("--state-file", type=Path, default=DEFAULT_STATE_DIR / "digest_state.json")
    d.add_argument("--out-dir", type=Path, default=DEFAULT_STATE_DIR)
    d.add_argument("--json", action="store_true")

    return ap


def _print_watch_summary(s: dict[str, Any]) -> None:
    print(
        f"=== Breaking Flagship Watcher ({s['mode']}) ===\n"
        f"Window: last {s['window_hours']}h Crossref (since {s['since_date']}) + "
        f"{s['openalex_window_hours']}h OpenAlex OA | Venues: {s['journals_monitored']}\n"
        f"Discovered: {s['discovered']['merged_unique_dois']} unique research articles "
        f"(Crossref={s['discovered']['crossref']}, OpenAlex publishedVersion OA={s['discovered']['openalex_published_oa']}, "
        f"OA-enriched={s['discovered']['openalex_enriched']})\n"
        f"DB Dedup: new={s['dedup']['new']}, upgraded_pending={s['dedup']['upgraded_pending']}, "
        f"already_watched={s['dedup']['already_watched']}, already_scanned={s['dedup']['already_scanned']}\n"
        f"Processed: {s['processed']}/{s['selected_for_staging']} | "
        f"SourceData={s['with_source_data']} ({s['total_workbooks']} books) | "
        f"Figures={s['with_figures']} ({s['total_figures']} imgs) | "
        f"PDFs={s['with_pdf']} | "
        f"Hits={s['hits_detected']} across {s['papers_with_hits']} papers (enqueued={s['hits_enqueued']}) | "
        f"Elapsed={s['elapsed_sec']}s"
    )
    if s["discovered"]["by_journal"]:
        top_j = ", ".join(f"{k}={v}" for k, v in list(s["discovered"]["by_journal"].items())[:8])
        print(f"By journal: {top_j}")
    for rec in s["records"][:20]:
        a = rec.get("assets") or {}
        rules = f" HITS={rec['hit_rules']}" if rec.get("hit_rules") else ""
        errs = f" errs={rec['errors']}" if rec.get("errors") else ""
        print(
            f"  [{rec.get('published_date')}] {rec.get('journal'):28s} {rec.get('doi'):34s} "
            f"wb={a.get('workbooks', 0)} fig={a.get('figures', 0)} pdf={a.get('pdf', 0)}{rules}{errs}"
        )


def main(argv: list[str] | None = None) -> int:
    cv.setNumThreads(1)
    args = build_parser().parse_args(argv)
    if args.cmd == "digest":
        emit_digest(
            days=args.days,
            include_seen=args.include_seen,
            state_file=args.state_file,
            out_dir=args.out_dir,
            mark_seen=args.mark_seen,
            as_json=args.json,
        )
        return 0

    if args.no_gcs:
        args.gcs_bucket = None
    summary = run_watch(args)
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        _print_watch_summary(summary)

    if args.emit_digest:
        emit_digest(
            days=args.digest_days,
            include_seen=not args.apply,
            mark_seen=args.apply,
            as_json=args.json,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
