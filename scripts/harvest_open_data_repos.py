#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27,<1", "psycopg[binary]>=3.2,<4"]
# ///
"""Super-linear impact-ranked $0 Open-Data Repository Harvester.

Discovers high-citation scientific papers across ALL biomedical, clinical,
life-science, and materials/energy journals that deposit raw spreadsheets or
tabular archives (.xlsx, .xls, .xlsm, .csv, .tsv, .zip <= 60 MB) on five $0
open repositories: Dryad, Zenodo, Figshare, Harvard Dataverse, and OSF.

Discovery paths (--mode {datacite,openalex_links,both}):
  - datacite:       Broad DataCite /dois cursor pagination across all 5 repo
                    prefixes (no 12-prefix restriction) with OpenAlex batch-50
                    metadata enrichment.
  - openalex_links: High-citation & recent flagship OpenAlex papers reverse-
                    linked via DataCite, plus fast native Dryad v2 & Zenodo
                    dataset feeds joined to OpenAlex.

Default mode is --dry-run (never writes to Postgres). Pass --apply for atomic
upserts into grade_s_candidates under pg_advisory_xact_lock(99001).
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_db  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Registry (strictly aligned with crates/batch-worker/src/fetch.rs)
# ---------------------------------------------------------------------------

USER_AGENT = "ScienceAudit-OpenDataHarvester/1.0 (https://audit.science; mailto:audit@audit.science)"
DATACITE_API = "https://api.datacite.org/dois"
OPENALEX_API = "https://api.openalex.org/works"
OPENALEX_MAILTO = "audit@audit.science"
OPENALEX_SELECT = (
    "id,doi,ids,title,type,publication_year,cited_by_count,"
    "primary_location,primary_topic,has_content,open_access"
)

ADVISORY_LOCK_ID = 99001
PRIORITY_MIN = 18000.0
PRIORITY_MAX = 25000.0
MAX_FILE_BYTES = 60 << 20  # 60 MiB — matches PUBLISHER_BOOK_MAX_BYTES in fetch.rs
DEFAULT_CACHE_DIR = ROOT / "data_tmp" / "open_data_harvester"

DIRECT_SPREADSHEET_EXTS = frozenset({".xlsx", ".xls", ".xlsm", ".csv", ".tsv"})
TABULAR_ARCHIVE_EXTS = DIRECT_SPREADSHEET_EXTS | frozenset({".zip"})

ALLOWED_DATACITE_RELATIONS = frozenset(
    {
        "IsSupplementTo",
        "IsReferencedBy",
        "IsDerivedFrom",
        "IsCitedBy",
    }
)
ALLOWED_ZENODO_RELATIONS = frozenset(
    {
        "issupplementto",
        "isreferencedby",
        "isderivedfrom",
        "iscitedby",
    }
)

SCIENCE_DOMAINS = frozenset(
    {
        "Life Sciences",
        "Health Sciences",
        "Physical Sciences",
    }
)

NON_RESEARCH_TYPES = frozenset(
    {
        "dataset",
        "erratum",
        "retraction",
        "editorial",
        "letter",
        "paratext",
        "libguides",
        "supplementary-materials",
        "peer-review",
        "book-review",
    }
)

NON_RESEARCH_TITLE_RX = re.compile(
    r"^(?:author\s+correction|publisher\s+correction|corrigendum|erratum|"
    r"retraction(?:\s+note)?|expression\s+of\s+concern|editorial:|"
    r"daily\s+briefing:|reply\s+to\s|comment\s+on\s|matters\s+arising:)",
    re.IGNORECASE,
)

# Exact mirror of REPOS in crates/batch-worker/src/fetch.rs lines 552-561.
FETCH_RS_REPOS_RX = re.compile(
    r"""(?ix)
    (?:zenodo\.org/records?/|10\.5281/zenodo\.)([0-9]+)
    |(?:figshare\.com/articles/(?:[^/\s<>]+/)*?|10\.6084/m9\.figshare\.)([0-9]+)(?:(?:/|\.v)([0-9]+))?
    |(?:osf\.io/)([a-z0-9]+)
    |(10\.5061/dryad\.[\w.-]+)
    |(10\.7910/dvn/[a-z0-9]+)
    |github\.com/([\w.-]+/[\w.-]+)(?:/(?:tree|blob)/([\w.-]+))?
    """
)

REPO_SPECS: dict[str, dict[str, str]] = {
    "dryad": {"prefix": "10.5061", "doi_prefix": "10.5061/dryad."},
    "zenodo": {"prefix": "10.5281", "doi_prefix": "10.5281/zenodo."},
    "figshare": {"prefix": "10.6084", "doi_prefix": "10.6084/m9.figshare."},
    "dataverse": {"prefix": "10.7910", "doi_prefix": "10.7910/dvn/"},
    "osf": {"prefix": "10.17605", "doi_prefix": "10.17605/osf.io/"},
}

REPO_DOI_PREFIXES = tuple(spec["doi_prefix"] for spec in REPO_SPECS.values())

# Flagship journal ISSNs & normalized names (Tier 1 = core flagships, Tier 2 = top portfolio/specialty)
TIER1_FLAGSHIP_ISSNS: frozenset[str] = frozenset(
    {
        "0028-0836", "1476-4687",  # Nature
        "0036-8075", "1095-9203",  # Science
        "0092-8674", "1097-4172",  # Cell
        "0028-4793", "1533-4406",  # NEJM
        "0140-6736", "1474-547X",  # The Lancet
        "0098-7484", "1538-3598",  # JAMA
        "0959-8138", "1756-1833",  # BMJ
    }
)

TIER2_FLAGSHIP_ISSNS: frozenset[str] = frozenset(
    {
        "0027-8424", "1091-6490",  # PNAS
        "1078-8956", "1546-170X",  # Nature Medicine
        "1061-4036", "1546-1718",  # Nature Genetics
        "1087-0156", "1546-1696",  # Nature Biotechnology
        "1465-7392", "1476-4679",  # Nature Cell Biology
        "1476-1122", "1476-4660",  # Nature Materials
        "2058-7546",               # Nature Energy
        "1097-6256", "1546-1726",  # Nature Neuroscience
        "1529-2908", "1529-2916",  # Nature Immunology
        "1548-7091", "1548-7105",  # Nature Methods
        "1755-4330", "1755-4349",  # Nature Chemistry
        "1745-2473", "1745-2481",  # Nature Physics
        "1748-3387", "1748-3395",  # Nature Nanotechnology
        "2520-1158",               # Nature Catalysis
        "2662-1347",               # Nature Cancer
        "2662-8465",               # Nature Aging
        "2522-5812",               # Nature Metabolism
        "1552-4450", "1552-4469",  # Nature Chemical Biology
        "1545-9985", "1545-9993",  # Nature Structural & Molecular Biology
        "2157-846X",               # Nature Biomedical Engineering
        "2058-5276",               # Nature Microbiology
        "2398-9629",               # Nature Sustainability
        "2041-1723",               # Nature Communications
        "1946-6234", "1946-6242",  # Science Translational Medicine
        "2470-9468",               # Science Immunology
        "2375-2548",               # Science Advances
        "1937-9145",               # Science Signaling
        "1535-6108", "1878-3686",  # Cancer Cell
        "1074-7613", "1097-4180",  # Immunity
        "0896-6273", "1097-4199",  # Neuron
        "1097-2765", "1097-4164",  # Molecular Cell
        "1550-4131", "1932-7420",  # Cell Metabolism
        "1934-5909", "1875-9777",  # Cell Stem Cell
        "1931-3128", "1934-6069",  # Cell Host & Microbe
        "1534-5807", "1878-1551",  # Developmental Cell
        "2211-1247",               # Cell Reports
        "0960-9822", "1879-0445",  # Current Biology
        "1470-2045", "1474-5488",  # Lancet Oncology
        "1473-3099", "1474-4457",  # Lancet Infectious Diseases
        "1474-4422", "1474-4465",  # Lancet Neurology
        "2374-2437", "2374-2445",  # JAMA Oncology
        "2168-6106", "2168-6114",  # JAMA Internal Medicine
        "2050-084X",               # eLife
        "0003-4819", "1539-3704",  # Annals of Internal Medicine
        "0009-7322", "1524-4539",  # Circulation
        "0195-668X", "1522-9645",  # European Heart Journal
        "0732-183X", "1527-7755",  # Journal of Clinical Oncology
        "0016-5085", "1528-0012",  # Gastroenterology
        "0270-9139", "1527-3350",  # Hepatology
        "0022-1007", "1540-9538",  # Journal of Experimental Medicine
        "0021-9738", "1558-8238",  # Journal of Clinical Investigation
        "0006-4971", "1528-0020",  # Blood
        "0935-9648", "1521-4095",  # Advanced Materials
        "1614-6832", "1614-6840",  # Advanced Energy Materials
        "2542-4351",               # Joule
        "2451-9294",               # Chem
        "1754-5692", "1754-5706",  # Energy & Environmental Science
        "0002-7863", "1520-5126",  # JACS
        "1433-7851", "1521-3773",  # Angewandte Chemie Int Ed
        "1936-0851", "1936-086X",  # ACS Nano
        "0737-4038", "1537-1719",  # Molecular Biology and Evolution
        "1544-9173", "1545-7885",  # PLOS Biology
        "1549-1277", "1549-1676",  # PLOS Medicine
        "0305-1048", "1362-4962",  # Nucleic Acids Research
        "1088-9051", "1549-5469",  # Genome Research
        "1474-760X",               # Genome Biology
    }
)

TIER1_FLAGSHIP_NAMES: frozenset[str] = frozenset(
    {
        "nature",
        "science",
        "cell",
        "new england journal of medicine",
        "the new england journal of medicine",
        "the lancet",
        "lancet",
        "jama",
        "bmj",
    }
)

TIER2_FLAGSHIP_NAMES: frozenset[str] = frozenset(
    {
        "proceedings of the national academy of sciences",
        "proceedings of the national academy of sciences of the united states of america",
        "pnas",
        "elife",
        "nature medicine",
        "nature genetics",
        "nature biotechnology",
        "nature cell biology",
        "nature materials",
        "nature energy",
        "nature neuroscience",
        "nature immunology",
        "nature methods",
        "nature chemistry",
        "nature physics",
        "nature nanotechnology",
        "nature catalysis",
        "nature cancer",
        "nature aging",
        "nature metabolism",
        "nature chemical biology",
        "nature structural & molecular biology",
        "nature biomedical engineering",
        "nature microbiology",
        "nature sustainability",
        "nature communications",
        "science translational medicine",
        "science immunology",
        "science advances",
        "science signaling",
        "cancer cell",
        "immunity",
        "neuron",
        "molecular cell",
        "cell metabolism",
        "cell stem cell",
        "cell host & microbe",
        "developmental cell",
        "cell reports",
        "current biology",
        "the lancet oncology",
        "the lancet infectious diseases",
        "the lancet neurology",
        "jama oncology",
        "jama internal medicine",
        "annals of internal medicine",
        "circulation",
        "european heart journal",
        "journal of clinical oncology",
        "gastroenterology",
        "hepatology",
        "journal of experimental medicine",
        "journal of clinical investigation",
        "blood",
        "advanced materials",
        "advanced energy materials",
        "joule",
        "chem",
        "energy & environmental science",
        "journal of the american chemical society",
        "angewandte chemie international edition",
        "acs nano",
        "molecular biology and evolution",
        "plos biology",
        "plos medicine",
        "nucleic acids research",
        "genome research",
        "genome biology",
    }
)

OPENALEX_FLAGSHIP_QUERY_ISSNS: tuple[str, ...] = (
    "0036-8075",  # Science
    "0092-8674",  # Cell
    "0028-0836",  # Nature
    "0027-8424",  # PNAS
    "0028-4793",  # NEJM
    "0140-6736",  # Lancet
    "0098-7484",  # JAMA
    "0959-8138",  # BMJ
    "2050-084X",  # eLife
    "1078-8956",  # Nature Medicine
    "1061-4036",  # Nature Genetics
    "1087-0156",  # Nature Biotechnology
    "1465-7392",  # Nature Cell Biology
    "1476-1122",  # Nature Materials
    "2058-7546",  # Nature Energy
    "2041-1723",  # Nature Communications
    "1946-6234",  # Science Translational Medicine
    "2375-2548",  # Science Advances
    "1535-6108",  # Cancer Cell
    "1074-7613",  # Immunity
    "0896-6273",  # Neuron
    "1097-2765",  # Molecular Cell
    "1550-4131",  # Cell Metabolism
    "0960-9822",  # Current Biology
    "0935-9648",  # Advanced Materials
    "0002-7863",  # JACS
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepoRef:
    repo: str  # dryad | zenodo | figshare | dataverse | osf
    identifier: str
    canonical_url: str
    version: str | None = None


@dataclass
class VerifiedFile:
    name: str
    ext: str
    size: int | None = None


@dataclass
class RepoVerification:
    repo: str
    canonical_url: str
    verified: bool
    files: list[VerifiedFile] = field(default_factory=list)
    spreadsheet_count: int = 0
    archive_count: int = 0
    total_bytes: int = 0
    error: str | None = None


@dataclass
class HarvestCandidate:
    doi: str
    pmcid: str  # real PMC\d+ or DOI_<sanitized>
    has_real_pmcid: bool
    pmid: str | None
    title: str
    journal: str
    issns: list[str]
    year: int | None
    citations: int
    domain: str
    primary_topic: str
    has_oa_pdf: bool
    flagship_tier: int  # 0, 1, 2
    source_urls: list[str]
    repos: list[str]
    relation_types: list[str]
    discovery_paths: list[str]
    verified_file_count: int
    spreadsheet_count: int
    archive_count: int
    total_verified_bytes: int
    sample_files: list[dict[str, Any]]
    files_verified: bool
    predicted_grade: str
    priority_score: float
    harvested_at: str

    def to_impact_signal(self) -> dict[str, Any]:
        return {
            "open_data_repo": {
                "repos": sorted(set(self.repos)),
                "repo_urls": list(self.source_urls),
                "relation_types": sorted(set(self.relation_types)),
                "discovery_paths": sorted(set(self.discovery_paths)),
                "files_verified": self.files_verified,
                "verified_file_count": self.verified_file_count,
                "spreadsheet_count": self.spreadsheet_count,
                "archive_count": self.archive_count,
                "total_verified_bytes": self.total_verified_bytes,
                "sample_files": self.sample_files[:10],
                "domain": self.domain,
                "primary_topic": self.primary_topic,
                "has_oa_pdf": self.has_oa_pdf,
                "flagship_tier": self.flagship_tier,
                "harvested_at": self.harvested_at,
            }
        }

    def to_cache_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_cache_dict(cls, data: dict[str, Any]) -> "HarvestCandidate":
        return cls(**data)


# ---------------------------------------------------------------------------
# Pure Normalization, Parsing & Scoring Functions
# ---------------------------------------------------------------------------


def normalize_doi(value: str | None) -> str:
    if not value:
        return ""
    raw = unquote(str(value)).strip()
    raw = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", raw, flags=re.IGNORECASE)
    raw = raw.split("?", 1)[0].split("#", 1)[0].strip().rstrip(".,;)]")
    return raw.lower()


def is_valid_article_doi(doi: str) -> bool:
    if not doi or not re.fullmatch(r"10\.\d{4,9}/[^\s<>\"']+", doi):
        return False
    # Exclude dataset repository DOIs so we don't chase dataset-to-dataset links
    if doi.startswith(REPO_DOI_PREFIXES):
        return False
    return True


def clean_title(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", str(value))).split())


def normalize_pmcid(value: str | None) -> str | None:
    if not value:
        return None
    raw = str(value).strip()
    m = re.search(r"PMC(\d+)", raw, re.IGNORECASE)
    if m:
        return f"PMC{m.group(1)}"
    # OpenAlex formats ids.pmcid as "https://www.ncbi.nlm.nih.gov/pmc/articles/8371605"
    m = re.search(r"/pmc/articles/(\d+)/?$", raw, re.IGNORECASE)
    if m:
        return f"PMC{m.group(1)}"
    return None


def normalize_pmid(value: str | None) -> str | None:
    if not value:
        return None
    m = re.search(r"(\d+)/?$", str(value).strip())
    return m.group(1) if m else None


def valid_identifier(ident: str) -> bool:
    """Exact Python equivalent of valid_identifier() in crates/batch-worker/src/fetch.rs."""
    if not ident or len(ident) > 255 or ".." in ident:
        return False
    if ident.startswith("DOI_"):
        rest = ident[4:]
        return bool(rest) and all(
            c.isascii() and (c.isalnum() or c in "._-") for c in rest
        )
    for prefix in ("PMC", "PMID"):
        if ident.startswith(prefix):
            rest = ident[len(prefix) :]
            return bool(rest) and rest.isascii() and rest.isdigit()
    return False


def synthetic_doi_pmcid(doi: str) -> str | None:
    norm = normalize_doi(doi)
    if not norm:
        return None
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", norm)
    sanitized = re.sub(r"\.{2,}", ".", sanitized).strip(".")
    ident = f"DOI_{sanitized}"
    if not valid_identifier(ident):
        return None
    return ident


def parse_repo_reference(raw: str | None) -> RepoRef | None:
    """Parse any repo DOI or URL into a RepoRef whose canonical_url matches fetch.rs REPOS."""
    if not raw:
        return None
    text = str(raw).strip()
    m = FETCH_RS_REPOS_RX.search(text)
    if not m:
        return None
    if m.group(1):
        ident = m.group(1)
        return RepoRef("zenodo", ident, f"https://doi.org/10.5281/zenodo.{ident}")
    if m.group(2):
        ident = m.group(2)
        ver = m.group(3)
        suffix = f".v{ver}" if ver else ""
        return RepoRef(
            "figshare",
            ident,
            f"https://doi.org/10.6084/m9.figshare.{ident}{suffix}",
            version=ver,
        )
    if m.group(4):
        ident = m.group(4).lower()
        return RepoRef("osf", ident, f"https://doi.org/10.17605/osf.io/{ident}")
    if m.group(5):
        dryad_doi = m.group(5).rstrip(".").lower()
        return RepoRef("dryad", dryad_doi, f"https://doi.org/{dryad_doi}")
    if m.group(6):
        dvn_doi = m.group(6).lower()
        return RepoRef("dataverse", dvn_doi, f"https://doi.org/{dvn_doi}")
    # Group 7 is github — out of scope for the 5 open data repositories
    return None


def is_tabular_or_archive(filename: str | None, size: int | None) -> tuple[bool, str]:
    """Return (eligible, ext) matching crates/batch-worker/src/fetch.rs workbook/zip rules."""
    if not filename:
        return False, ""
    name = filename.strip()
    if not name or "\\" in name or "\x00" in name:
        return False, ""
    ext = Path(name).suffix.lower()
    if ext not in TABULAR_ARCHIVE_EXTS:
        return False, ext
    if size is not None:
        try:
            sz = int(size)
        except (TypeError, ValueError):
            return False, ext
        if sz <= 0 or sz > MAX_FILE_BYTES:
            return False, ext
    return True, ext


def classify_flagship_tier(journal: str, issns: Sequence[str] = ()) -> int:
    norm_issns = {str(x).strip().upper() for x in issns if x}
    if norm_issns & TIER1_FLAGSHIP_ISSNS:
        return 1
    if norm_issns & TIER2_FLAGSHIP_ISSNS:
        return 2
    norm_name = " ".join(journal.lower().split())
    if norm_name in TIER1_FLAGSHIP_NAMES:
        return 1
    if norm_name in TIER2_FLAGSHIP_NAMES:
        return 2
    return 0


def is_research_work(work: dict[str, Any]) -> bool:
    wtype = (work.get("type") or "").lower()
    if wtype in NON_RESEARCH_TYPES:
        return False
    title = clean_title(work.get("title"))
    if not title or NON_RESEARCH_TITLE_RX.search(title):
        return False
    return True


def is_allowed_domain(domain: str, flagship_tier: int, domain_mode: str) -> bool:
    if domain_mode == "all":
        return True
    if flagship_tier > 0 or not domain:
        return True
    return domain in SCIENCE_DOMAINS


def compute_priority_score(
    *,
    citations: int,
    year: int | None,
    flagship_tier: int,
    spreadsheet_count: int,
    archive_count: int = 0,
    repo_count: int = 1,
    current_year: int | None = None,
) -> float:
    """Super-linear priority score strictly bounded in [18000.0, 25000.0]."""
    now_year = current_year if current_year is not None else datetime.now(timezone.utc).year
    cites = max(0, int(citations))

    # 1. Super-linear citation component (0 .. 3400) driven by citations ** 0.65
    cite_power = cites ** 0.65
    cite_term = 3400.0 * (cite_power / (cite_power + 58.0)) if cite_power > 0 else 0.0

    # 2. Recency velocity + freshness boost (0 .. 1200)
    if year is not None and 1900 <= year <= now_year + 1:
        age = max(1, now_year - year + 1)
        velocity = (cites / age) ** 0.65
        vel_term = 900.0 * (velocity / (velocity + 18.0)) if velocity > 0 else 0.0
        freshness = (
            300.0
            if year >= now_year - 1
            else 200.0
            if year == now_year - 2
            else 100.0
            if year == now_year - 3
            else 50.0
            if year == now_year - 4
            else 0.0
        )
        recency_term = min(1200.0, vel_term + freshness)
    else:
        recency_term = 0.0

    # 3. Flagship journal bonus (0 .. 1600)
    flagship_bonus = 1600.0 if flagship_tier == 1 else 950.0 if flagship_tier == 2 else 0.0

    # 4. Spreadsheet & multi-repository richness bonus (0 .. 800)
    eff_files = max(0, int(spreadsheet_count)) + 0.5 * max(0, int(archive_count))
    file_bonus = min(650.0, 220.0 * math.log1p(eff_files))
    multi_repo_bonus = 150.0 if repo_count >= 2 else 0.0
    richness_term = min(800.0, file_bonus + multi_repo_bonus)

    raw = PRIORITY_MIN + cite_term + recency_term + flagship_bonus + richness_term
    clamped = min(PRIORITY_MAX, max(PRIORITY_MIN, raw))
    return round(clamped, 2)


def compute_predicted_grade(
    *,
    citations: int,
    flagship_tier: int,
    spreadsheet_count: int,
    year: int | None,
) -> str:
    if (
        flagship_tier > 0
        or citations >= 100
        or (citations >= 40 and spreadsheet_count >= 1 and (year or 0) >= 2022)
    ):
        return "S"
    if citations >= 20 or spreadsheet_count >= 1:
        return "A"
    return "B"


def extract_datacite_article_links(
    records: Iterable[dict[str, Any]],
    allowed_repos: frozenset[str] | None = None,
) -> list[tuple[str, RepoRef, str]]:
    """Extract (article_doi, RepoRef, relation_type) tuples from DataCite records."""
    out: list[tuple[str, RepoRef, str]] = []
    for item in records:
        attrs = item.get("attributes") or {}
        ds_doi = normalize_doi(attrs.get("doi") or item.get("id"))
        ref = parse_repo_reference(ds_doi)
        if not ref:
            continue
        if allowed_repos is not None and ref.repo not in allowed_repos:
            continue
        for rel in attrs.get("relatedIdentifiers") or []:
            rel_type = rel.get("relationType") or ""
            if rel_type not in ALLOWED_DATACITE_RELATIONS:
                continue
            id_type = (rel.get("relatedIdentifierType") or "").upper()
            if id_type and id_type != "DOI":
                continue
            art_doi = normalize_doi(rel.get("relatedIdentifier"))
            if is_valid_article_doi(art_doi):
                out.append((art_doi, ref, rel_type))
    return out


def extract_zenodo_native_links(
    hits: Iterable[dict[str, Any]],
) -> tuple[list[tuple[str, RepoRef, str]], dict[str, RepoVerification]]:
    """Extract article links AND inline file verification from Zenodo search hits."""
    links: list[tuple[str, RepoRef, str]] = []
    verifications: dict[str, RepoVerification] = {}
    for hit in hits:
        rec_id = str(hit.get("id") or "").strip()
        if not rec_id.isdigit():
            continue
        ref = parse_repo_reference(f"10.5281/zenodo.{rec_id}")
        if not ref:
            continue
        meta = hit.get("metadata") or {}
        art_pairs: list[tuple[str, str]] = []
        for rel in meta.get("related_identifiers") or []:
            relation = str(rel.get("relation") or "").lower()
            if relation not in ALLOWED_ZENODO_RELATIONS:
                continue
            scheme = str(rel.get("scheme") or "").lower()
            if scheme and scheme != "doi":
                continue
            art_doi = normalize_doi(rel.get("identifier"))
            if is_valid_article_doi(art_doi):
                art_pairs.append((art_doi, rel.get("relation") or relation))
        if not art_pairs:
            continue
        ver = summarize_file_entries(
            "zenodo",
            ref.canonical_url,
            [(f.get("key"), f.get("size")) for f in (hit.get("files") or [])],
        )
        verifications[ref.canonical_url] = ver
        for art_doi, rel_type in art_pairs:
            links.append((art_doi, ref, rel_type))
    return links, verifications


def extract_dryad_native_links(
    datasets: Iterable[dict[str, Any]],
) -> tuple[list[tuple[str, RepoRef, str]], dict[str, str]]:
    """Extract (article_doi, RepoRef, relation) and version href hints from Dryad v2 datasets."""
    links: list[tuple[str, RepoRef, str]] = []
    version_hrefs: dict[str, str] = {}
    for ds in datasets:
        ident = ds.get("identifier") or ""
        ref = parse_repo_reference(ident)
        if not ref or ref.repo != "dryad":
            continue
        ver_href = ((ds.get("_links") or {}).get("stash:version") or {}).get("href")
        if isinstance(ver_href, str) and ver_href.startswith("/api/v2/"):
            version_hrefs[ref.canonical_url] = ver_href
        for rw in ds.get("relatedWorks") or []:
            if str(rw.get("identifierType") or "").upper() not in ("", "DOI"):
                continue
            rel = str(rw.get("relationship") or "primary_article")
            if rel.lower() not in ("primary_article", "article", "issupplementto", "iscitedby"):
                continue
            art_doi = normalize_doi(rw.get("identifier"))
            if is_valid_article_doi(art_doi):
                links.append((art_doi, ref, rel))
    return links, version_hrefs


def summarize_file_entries(
    repo: str,
    canonical_url: str,
    entries: Iterable[tuple[str | None, int | None]],
) -> RepoVerification:
    verified_files: list[VerifiedFile] = []
    spreadsheets = 0
    archives = 0
    total_bytes = 0
    seen_names: set[str] = set()
    for name, size in entries:
        ok, ext = is_tabular_or_archive(name, size)
        if not ok or not name:
            continue
        base = Path(name).name
        if base.lower() in seen_names:
            continue
        seen_names.add(base.lower())
        sz = int(size) if size is not None else None
        verified_files.append(VerifiedFile(name=base, ext=ext, size=sz))
        if ext in DIRECT_SPREADSHEET_EXTS:
            spreadsheets += 1
        elif ext == ".zip":
            archives += 1
        if sz:
            total_bytes += sz
    return RepoVerification(
        repo=repo,
        canonical_url=canonical_url,
        verified=bool(verified_files),
        files=verified_files,
        spreadsheet_count=spreadsheets,
        archive_count=archives,
        total_bytes=total_bytes,
    )


def parse_years_arg(spec: str) -> list[int]:
    m = re.fullmatch(r"(\d{4})-(\d{4})", spec.strip())
    if m:
        start, end = int(m.group(1)), int(m.group(2))
        if start > end:
            raise ValueError(f"Expected ascending year range YYYY-YYYY, got {spec!r}")
        all_years = list(range(end, start - 1, -1))
        # Prioritize mature high-citation recent years first (2023/2024/2022/2025)
        # before brand-new 2026 papers (which rarely have >=20 citations yet).
        preferred = [y for y in (2023, 2024, 2022, 2025, 2021, 2020, 2026) if y in all_years]
        rest = [y for y in all_years if y not in preferred]
        return preferred + rest
    if re.fullmatch(r"\d{4}", spec.strip()):
        return [int(spec.strip())]
    raise ValueError(f"Expected --years YYYY or YYYY-YYYY, got {spec!r}")


def parse_repos_arg(spec: str) -> list[str]:
    repos: list[str] = []
    for tok in spec.split(","):
        name = tok.strip().lower()
        if not name:
            continue
        if name not in REPO_SPECS:
            raise ValueError(
                f"Unknown repo {name!r}; expected subset of {sorted(REPO_SPECS)}"
            )
        if name not in repos:
            repos.append(name)
    if not repos:
        raise ValueError("Expected at least one repository in --repos")
    return repos


def chunks(seq: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


# ---------------------------------------------------------------------------
# Polite Async HTTP Client & Repository File Verifier
# ---------------------------------------------------------------------------


class PoliteAsyncClient:
    """Async HTTP client with per-host pacing, retries, and secret-safe errors."""

    def __init__(
        self,
        *,
        concurrency: int = 10,
        min_interval_by_host: dict[str, float] | None = None,
        default_interval: float = 0.2,
        timeout: float = 35.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._sem = asyncio.Semaphore(max(1, concurrency))
        self._default_interval = default_interval
        self._host_intervals = {
            "api.openalex.org": 0.1,
            "api.datacite.org": 0.35,
            "zenodo.org": 0.4,
            "api.figshare.com": 0.2,
            "datadryad.org": 2.1,  # Dryad public API limit: 30 req/min
            "api.osf.io": 0.5,
            "dataverse.harvard.edu": 1.5,
            **(min_interval_by_host or {}),
        }
        self._host_next: dict[str, float] = {}
        self._host_locks: dict[str, asyncio.Lock] = {}
        self._host_429_streak: dict[str, int] = {}
        self._host_open_until: dict[str, float] = {}
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=15.0, pool=15.0),
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            limits=httpx.Limits(
                max_connections=max(20, concurrency * 2),
                max_keepalive_connections=max(10, concurrency),
            ),
        )

    async def __aenter__(self) -> "PoliteAsyncClient":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _pace(self, host: str) -> None:
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            open_until = self._host_open_until.get(host, 0.0)
            if open_until > now:
                raise RuntimeError(f"{host} rate-limited (breaker open)")
            interval = self._host_intervals.get(host, self._default_interval)
            wait = self._host_next.get(host, 0.0) - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._host_next[host] = time.monotonic() + interval

    async def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any] | list[Any]:
        host = urlparse(url).hostname or ""
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            async with self._sem:
                await self._pace(host)
                try:
                    kwargs: dict[str, Any] = {"params": params}
                    if timeout is not None:
                        kwargs["timeout"] = httpx.Timeout(
                            connect=10.0, read=timeout, write=15.0, pool=15.0
                        )
                    resp = await self._client.get(url, **kwargs)
                except httpx.HTTPError as exc:
                    # Never include params/URL (which may hold OPENALEX_API_KEY) in error text
                    last_err = RuntimeError(f"{host} {type(exc).__name__}")
                    if attempt < max_retries:
                        await asyncio.sleep(min(8.0, 0.8 * (2**attempt)))
                        continue
                    raise last_err from None

                if resp.status_code == 200:
                    self._host_429_streak[host] = 0
                    try:
                        return resp.json()
                    except ValueError:
                        raise RuntimeError(f"{host} invalid JSON") from None

                if resp.status_code == 429:
                    streak = self._host_429_streak.get(host, 0) + 1
                    self._host_429_streak[host] = streak
                    retry_after = resp.headers.get("Retry-After")
                    delay = min(10.0, 1.5 * (2**attempt))
                    if retry_after and retry_after.isdigit():
                        delay = min(15.0, max(delay, float(retry_after)))
                    self._host_intervals[host] = min(
                        10.0, max(self._host_intervals.get(host, self._default_interval) * 1.5, 1.0)
                    )
                    self._host_next[host] = time.monotonic() + delay
                    if streak >= 3:
                        self._host_open_until[host] = time.monotonic() + 30.0
                        raise RuntimeError(f"{host} HTTP 429 (breaker opened)")
                    if attempt < max_retries:
                        await asyncio.sleep(delay)
                        continue
                    raise RuntimeError(f"{host} HTTP 429")

                if resp.status_code in (500, 502, 503, 504) and attempt < max_retries:
                    await asyncio.sleep(min(8.0, 1.0 * (2**attempt)))
                    continue

                raise RuntimeError(f"{host} HTTP {resp.status_code}")

        raise last_err or RuntimeError(f"{host} request failed")


async def verify_repo_ref(
    http: PoliteAsyncClient,
    ref: RepoRef,
    *,
    dryad_version_href: str | None = None,
) -> RepoVerification:
    """Query the repo's $0 metadata API to verify at least one tabular/zip file <= 60 MB."""
    try:
        entries: list[tuple[str | None, int | None]] = []

        if ref.repo == "zenodo":
            data = await http.get_json(f"https://zenodo.org/api/records/{ref.identifier}")
            if isinstance(data, dict):
                for f in data.get("files") or []:
                    entries.append((f.get("key"), f.get("size")))

        elif ref.repo == "figshare":
            ver = f"/versions/{ref.version}" if ref.version else ""
            data = await http.get_json(
                f"https://api.figshare.com/v2/articles/{ref.identifier}{ver}"
            )
            if isinstance(data, dict):
                for f in data.get("files") or []:
                    entries.append((f.get("name"), f.get("size")))

        elif ref.repo == "dryad":
            enc = quote(ref.identifier.rstrip("."), safe="")
            files_data: Any = None
            if dryad_version_href and dryad_version_href.startswith("/api/v2/"):
                files_data = await http.get_json(
                    f"https://datadryad.org{dryad_version_href}/files"
                )
            else:
                try:
                    ds_data = await http.get_json(
                        f"https://datadryad.org/api/v2/datasets/doi%3A{enc}"
                    )
                    if isinstance(ds_data, dict):
                        embedded = ds_data.get("_embedded") or {}
                        if "stash:files" in embedded:
                            files_data = ds_data
                        else:
                            ver_href = (
                                (ds_data.get("_links") or {}).get("stash:version") or {}
                            ).get("href")
                            if isinstance(ver_href, str) and ver_href.startswith("/api/v2/"):
                                files_data = await http.get_json(
                                    f"https://datadryad.org{ver_href}/files"
                                )
                except RuntimeError:
                    files_data = None
                if files_data is None:
                    # Fallback matching crates/batch-worker/src/fetch.rs
                    files_data = await http.get_json(
                        f"https://datadryad.org/api/v2/datasets/doi%3A{enc}/files"
                    )
            if isinstance(files_data, dict):
                for f in (files_data.get("_embedded") or {}).get("stash:files") or []:
                    entries.append((f.get("path"), f.get("size")))

        elif ref.repo == "osf":
            pages = [f"https://api.osf.io/v2/nodes/{ref.identifier}/files/osfstorage/"]
            seen_pages: set[str] = set()
            while pages and len(seen_pages) < 12:
                url = pages.pop(0)
                if not url or url in seen_pages or not url.startswith("https://api.osf.io/"):
                    continue
                seen_pages.add(url)
                page = await http.get_json(url)
                if not isinstance(page, dict):
                    continue
                nxt = (page.get("links") or {}).get("next")
                if isinstance(nxt, str):
                    pages.append(nxt)
                for f in page.get("data") or []:
                    attrs = f.get("attributes") or {}
                    if attrs.get("kind") == "folder":
                        rel_href = (
                            (f.get("relationships") or {})
                            .get("files", {})
                            .get("links", {})
                            .get("related", {})
                            .get("href")
                        )
                        if isinstance(rel_href, str):
                            pages.append(rel_href)
                    else:
                        dl = (f.get("links") or {}).get("download")
                        if dl:
                            entries.append((attrs.get("name"), attrs.get("size")))

        elif ref.repo == "dataverse":
            pid = f"doi:{ref.identifier.upper()}"
            data = await http.get_json(
                "https://dataverse.harvard.edu/api/datasets/:persistentId/",
                params={"persistentId": pid},
            )
            if isinstance(data, dict):
                latest = (data.get("data") or {}).get("latestVersion") or {}
                for f in latest.get("files") or []:
                    if f.get("restricted") is True:
                        continue
                    df = f.get("dataFile") or {}
                    if not df.get("id"):
                        continue
                    name = df.get("originalFileName") or df.get("filename")
                    entries.append((name, df.get("filesize")))

        return summarize_file_entries(ref.repo, ref.canonical_url, entries)
    except Exception as exc:
        return RepoVerification(
            repo=ref.repo,
            canonical_url=ref.canonical_url,
            verified=False,
            error=str(exc)[:120],
        )


# ---------------------------------------------------------------------------
# OpenAlex Enrichment & Discovery Helpers
# ---------------------------------------------------------------------------


async def resolve_openalex_dois(
    http: PoliteAsyncClient,
    dois: Sequence[str],
    *,
    api_key: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve parent article DOIs in batches of 50 via OpenAlex /works."""
    unique = sorted({normalize_doi(d) for d in dois if is_valid_article_doi(normalize_doi(d))})
    works: dict[str, dict[str, Any]] = {}

    async def fetch_batch(batch: Sequence[str]) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "filter": "doi:" + "|".join(batch),
            "per-page": 50,
            "select": OPENALEX_SELECT,
            "mailto": OPENALEX_MAILTO,
        }
        if api_key:
            params["api_key"] = api_key
        try:
            data = await http.get_json(OPENALEX_API, params=params, timeout=30.0)
            return list(data.get("results") or []) if isinstance(data, dict) else []
        except Exception as exc:
            print(f"[warn] OpenAlex batch ({len(batch)} DOIs) failed: {exc}", file=sys.stderr)
            return []

    tasks = [fetch_batch(batch) for batch in chunks(unique, 50)]
    for batch_results in await asyncio.gather(*tasks):
        for work in batch_results:
            art_doi = normalize_doi(work.get("doi") or (work.get("ids") or {}).get("doi"))
            if art_doi:
                works[art_doi] = work
    return works


def work_passes_filters(
    work: dict[str, Any],
    *,
    min_citations: int,
    recent_flagship_year: int,
    domain_mode: str,
) -> tuple[bool, int, str]:
    """Return (eligible, flagship_tier, domain)."""
    if not is_research_work(work):
        return False, 0, ""
    src = (work.get("primary_location") or {}).get("source") or {}
    journal = clean_title(src.get("display_name"))
    issns = list(src.get("issn") or [])
    if src.get("issn_l") and src["issn_l"] not in issns:
        issns.append(src["issn_l"])
    flagship_tier = classify_flagship_tier(journal, issns)

    ptopic = work.get("primary_topic") or {}
    domain = str((ptopic.get("domain") or {}).get("display_name") or "").strip()
    if not is_allowed_domain(domain, flagship_tier, domain_mode):
        return False, flagship_tier, domain

    citations = max(0, int(work.get("cited_by_count") or 0))
    year = work.get("publication_year")
    year_int = int(year) if isinstance(year, int) else None

    if citations >= min_citations:
        return True, flagship_tier, domain
    if flagship_tier > 0 and year_int is not None and year_int >= recent_flagship_year:
        return True, flagship_tier, domain
    return False, flagship_tier, domain


# ---------------------------------------------------------------------------
# Path A: DataCite Broad Cursor Discovery (All 5 Repos, No Prefix Filter)
# ---------------------------------------------------------------------------


async def discover_datacite_page(
    http: PoliteAsyncClient,
    *,
    repo: str,
    year: int,
    cursor: str = "1",
    page_size: int = 500,
) -> tuple[list[tuple[str, RepoRef, str]], str | None, int | None]:
    prefix = REPO_SPECS[repo]["prefix"]
    query = (
        "relatedIdentifiers.relationType:(IsSupplementTo OR IsReferencedBy OR IsDerivedFrom OR IsCitedBy) "
        "AND relatedIdentifiers.relatedIdentifierType:DOI"
    )
    params = {
        "resource-type-id": "dataset",
        "prefix": prefix,
        "registered": str(year),
        "disable-facets": "true",
        "query": query,
        "page[size]": page_size,
        "page[cursor]": cursor,
        "fields[dois]": "doi,relatedIdentifiers,published,registered",
    }
    data = await http.get_json(DATACITE_API, params=params, timeout=60.0)
    if not isinstance(data, dict):
        return [], None, None
    total = (data.get("meta") or {}).get("total")
    links = extract_datacite_article_links(data.get("data") or [], frozenset({repo}))
    next_url = (data.get("links") or {}).get("next")
    next_cursor: str | None = None
    if isinstance(next_url, str):
        parsed = parse_qs(urlparse(next_url).query)
        vals = parsed.get("page[cursor]")
        if vals and vals[0] != cursor:
            next_cursor = vals[0]
    return links, next_cursor, total


# ---------------------------------------------------------------------------
# Path B: OpenAlex High-Citation Reverse-Link + Native Dryad/Zenodo Feeds
# ---------------------------------------------------------------------------


async def discover_openalex_reverse_links(
    http: PoliteAsyncClient,
    *,
    years: Sequence[int],
    min_citations: int,
    recent_flagship_year: int,
    allowed_repos: frozenset[str],
    api_key: str | None = None,
    cursor: str = "*",
    per_page: int = 25,
) -> tuple[
    list[tuple[str, RepoRef, str]],
    dict[str, dict[str, Any]],
    str | None,
]:
    """Fetch high-citation flagship/non-PMC OpenAlex works and reverse-lookup DataCite repos."""
    min_yr, max_yr = min(years), max(years)
    # Prioritize flagship venues (both PMC and non-PMC) across the requested years
    flt_parts = [
        "type:article",
        f"publication_year:{min_yr}-{max_yr}",
        "primary_location.source.issn:" + "|".join(OPENALEX_FLAGSHIP_QUERY_ISSNS),
    ]
    eff_min_cites = min_citations if max_yr < recent_flagship_year else max(0, min_citations)
    if eff_min_cites > 0:
        flt_parts.append(f"cited_by_count:>{eff_min_cites - 1}")
    params: dict[str, Any] = {
        "filter": ",".join(flt_parts),
        "sort": "cited_by_count:desc",
        "per-page": per_page,
        "cursor": cursor,
        "select": OPENALEX_SELECT,
        "mailto": OPENALEX_MAILTO,
    }
    if api_key:
        params["api_key"] = api_key

    data = await http.get_json(OPENALEX_API, params=params, timeout=30.0)
    if not isinstance(data, dict):
        return [], {}, None

    works_by_doi: dict[str, dict[str, Any]] = {}
    for w in data.get("results") or []:
        art_doi = normalize_doi(w.get("doi") or (w.get("ids") or {}).get("doi"))
        if is_valid_article_doi(art_doi):
            works_by_doi[art_doi] = w

    next_cursor = (data.get("meta") or {}).get("next_cursor")
    if next_cursor == cursor:
        next_cursor = None

    if not works_by_doi:
        return [], works_by_doi, next_cursor

    target_dois = set(works_by_doi.keys())
    repo_prefixes = " OR ".join(REPO_SPECS[r]["prefix"] for r in sorted(allowed_repos))
    quoted_dois = " OR ".join(f'"{d}"' for d in sorted(target_dois))
    query = (
        f"relatedIdentifiers.relatedIdentifier:({quoted_dois}) "
        f"AND relatedIdentifiers.relationType:(IsSupplementTo OR IsReferencedBy OR IsDerivedFrom OR IsCitedBy) "
        f"AND prefix:({repo_prefixes})"
    )
    dc_data = await http.get_json(
        DATACITE_API,
        params={
            "resource-type-id": "dataset",
            "disable-facets": "true",
            "query": query,
            "page[size]": 200,
            "fields[dois]": "doi,relatedIdentifiers",
        },
        timeout=60.0,
    )
    raw_links = (
        extract_datacite_article_links(dc_data.get("data") or [], allowed_repos)
        if isinstance(dc_data, dict)
        else []
    )
    # Strictly validate locally that the linked DOI is in our queried OpenAlex batch
    matched = [t for t in raw_links if t[0] in target_dois]
    return matched, works_by_doi, next_cursor


async def discover_zenodo_native_page(
    http: PoliteAsyncClient,
    *,
    page: int = 1,
    size: int = 25,
) -> tuple[list[tuple[str, RepoRef, str]], dict[str, RepoVerification], bool]:
    # Zenodo unauthenticated /api/records caps size at 25.
    clamped_size = min(25, max(1, size))
    data = await http.get_json(
        "https://zenodo.org/api/records",
        params={
            "type": "dataset",
            "q": "_exists_:metadata.related_identifiers",
            "size": clamped_size,
            "page": page,
            "sort": "mostrecent",
        },
        timeout=30.0,
    )
    if not isinstance(data, dict):
        return [], {}, False
    hits = (data.get("hits") or {}).get("hits") or []
    links, verifications = extract_zenodo_native_links(hits)
    has_more = bool((data.get("links") or {}).get("next")) and len(hits) == clamped_size
    return links, verifications, has_more


async def discover_dryad_native_page(
    http: PoliteAsyncClient,
    *,
    page: int = 1,
    per_page: int = 100,
) -> tuple[list[tuple[str, RepoRef, str]], dict[str, str], bool]:
    data = await http.get_json(
        "https://datadryad.org/api/v2/datasets",
        params={"per_page": per_page, "page": page},
        timeout=30.0,
    )
    if not isinstance(data, dict):
        return [], {}, False
    datasets = (data.get("_embedded") or {}).get("stash:datasets") or []
    links, ver_hrefs = extract_dryad_native_links(datasets)
    has_more = bool((data.get("_links") or {}).get("next")) and bool(datasets)
    return links, ver_hrefs, has_more


# ---------------------------------------------------------------------------
# Resumable Local Cache (JSONL + cursor state)
# ---------------------------------------------------------------------------


class HarvestCache:
    """Resumable JSONL + state persistence under data_tmp/open_data_harvester/."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.state_path = cache_dir / "state.json"
        self.jsonl_path = cache_dir / "candidates.jsonl"
        self.state: dict[str, Any] = {
            "datacite_cursors": {},
            "datacite_done": [],
            "openalex_cursor": "*",
            "zenodo_page": 1,
            "dryad_page": 1,
            "updated_at": None,
        }
        self.candidates: dict[str, HarvestCandidate] = {}

    def load(self, *, reset: bool = False) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if reset:
            self.state_path.unlink(missing_ok=True)
            self.jsonl_path.unlink(missing_ok=True)
            return
        if self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text())
                if isinstance(loaded, dict):
                    self.state.update(loaded)
            except (OSError, ValueError):
                pass
        if self.jsonl_path.is_file():
            for line in self.jsonl_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    cand = HarvestCandidate.from_cache_dict(json.loads(line))
                    self.candidates[cand.doi] = cand
                except (ValueError, TypeError):
                    continue

    def save_state(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.state_path)

    def append_candidates(self, items: Iterable[HarvestCandidate]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            for cand in items:
                self.candidates[cand.doi] = cand
                fh.write(json.dumps(cand.to_cache_dict(), ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Candidate Assembly & Merging
# ---------------------------------------------------------------------------


def build_candidate(
    doi: str,
    work: dict[str, Any],
    refs: Sequence[RepoRef],
    verifications: dict[str, RepoVerification],
    relation_types: Iterable[str],
    discovery_paths: Iterable[str],
    *,
    verify_files: bool,
    harvested_at: str,
    current_year: int | None = None,
) -> HarvestCandidate | None:
    ids = work.get("ids") or {}
    real_pmcid = normalize_pmcid(ids.get("pmcid"))
    pmid = normalize_pmid(ids.get("pmid"))
    if real_pmcid and valid_identifier(real_pmcid):
        pmcid = real_pmcid
        has_real_pmcid = True
    else:
        synth = synthetic_doi_pmcid(doi)
        if not synth:
            return None
        pmcid = synth
        has_real_pmcid = False

    kept_urls: list[str] = []
    kept_repos: set[str] = set()
    total_spreadsheets = 0
    total_archives = 0
    total_bytes = 0
    sample_files: list[dict[str, Any]] = []

    seen_urls: set[str] = set()
    for ref in refs:
        if ref.canonical_url in seen_urls:
            continue
        seen_urls.add(ref.canonical_url)
        ver = verifications.get(ref.canonical_url)
        if verify_files:
            if not ver or not ver.verified:
                continue
            kept_urls.append(ref.canonical_url)
            kept_repos.add(ref.repo)
            total_spreadsheets += ver.spreadsheet_count
            total_archives += ver.archive_count
            total_bytes += ver.total_bytes
            for vf in ver.files:
                if len(sample_files) < 10:
                    sample_files.append(
                        {"name": vf.name, "ext": vf.ext, "size": vf.size, "repo": ref.repo}
                    )
        else:
            kept_urls.append(ref.canonical_url)
            kept_repos.add(ref.repo)

    if not kept_urls:
        return None

    src = (work.get("primary_location") or {}).get("source") or {}
    journal = clean_title(src.get("display_name"))
    issns = list(src.get("issn") or [])
    if src.get("issn_l") and src["issn_l"] not in issns:
        issns.append(src["issn_l"])
    flagship_tier = classify_flagship_tier(journal, issns)

    year_raw = work.get("publication_year")
    year = int(year_raw) if isinstance(year_raw, int) else None
    citations = max(0, int(work.get("cited_by_count") or 0))
    ptopic = work.get("primary_topic") or {}
    domain = str((ptopic.get("domain") or {}).get("display_name") or "").strip()
    primary_topic = str(ptopic.get("display_name") or "").strip()
    has_content = work.get("has_content") or {}
    oa = work.get("open_access") or {}
    has_oa_pdf = bool(has_content.get("pdf") or oa.get("oa_url"))

    verified_count = total_spreadsheets + total_archives
    priority = compute_priority_score(
        citations=citations,
        year=year,
        flagship_tier=flagship_tier,
        spreadsheet_count=total_spreadsheets if verify_files else max(1, len(kept_urls)),
        archive_count=total_archives,
        repo_count=len(kept_repos),
        current_year=current_year,
    )
    grade = compute_predicted_grade(
        citations=citations,
        flagship_tier=flagship_tier,
        spreadsheet_count=total_spreadsheets if verify_files else 1,
        year=year,
    )

    return HarvestCandidate(
        doi=doi,
        pmcid=pmcid,
        has_real_pmcid=has_real_pmcid,
        pmid=pmid,
        title=clean_title(work.get("title")),
        journal=journal,
        issns=sorted(set(issns)),
        year=year,
        citations=citations,
        domain=domain,
        primary_topic=primary_topic,
        has_oa_pdf=has_oa_pdf,
        flagship_tier=flagship_tier,
        source_urls=sorted(kept_urls),
        repos=sorted(kept_repos),
        relation_types=sorted(set(relation_types)),
        discovery_paths=sorted(set(discovery_paths)),
        verified_file_count=verified_count,
        spreadsheet_count=total_spreadsheets,
        archive_count=total_archives,
        total_verified_bytes=total_bytes,
        sample_files=sample_files,
        files_verified=verify_files,
        predicted_grade=grade,
        priority_score=priority,
        harvested_at=harvested_at,
    )


def merge_harvest_candidates(a: HarvestCandidate, b: HarvestCandidate) -> HarvestCandidate:
    urls = sorted(set(a.source_urls) | set(b.source_urls))
    repos = sorted(set(a.repos) | set(b.repos))
    rels = sorted(set(a.relation_types) | set(b.relation_types))
    paths = sorted(set(a.discovery_paths) | set(b.discovery_paths))
    files_by_key = {(f["name"], f.get("repo")): f for f in a.sample_files}
    for f in b.sample_files:
        files_by_key.setdefault((f["name"], f.get("repo")), f)
    merged_samples = list(files_by_key.values())[:10]

    # Prefer real PMCID over synthetic DOI_
    pmcid = a.pmcid if a.has_real_pmcid else (b.pmcid if b.has_real_pmcid else a.pmcid)
    has_real = a.has_real_pmcid or b.has_real_pmcid
    citations = max(a.citations, b.citations)
    spreadsheets = max(a.spreadsheet_count, b.spreadsheet_count)
    archives = max(a.archive_count, b.archive_count)
    verified_files = max(a.verified_file_count, b.verified_file_count, spreadsheets + archives)
    total_bytes = max(a.total_verified_bytes, b.total_verified_bytes)
    flagship_tier = min(
        [t for t in (a.flagship_tier, b.flagship_tier) if t > 0], default=0
    )
    year = a.year or b.year
    verified = a.files_verified or b.files_verified
    priority = compute_priority_score(
        citations=citations,
        year=year,
        flagship_tier=flagship_tier,
        spreadsheet_count=spreadsheets if verified else max(1, len(urls)),
        archive_count=archives,
        repo_count=len(repos),
    )
    grade = compute_predicted_grade(
        citations=citations,
        flagship_tier=flagship_tier,
        spreadsheet_count=spreadsheets if verified else 1,
        year=year,
    )
    return HarvestCandidate(
        doi=a.doi,
        pmcid=pmcid,
        has_real_pmcid=has_real,
        pmid=a.pmid or b.pmid,
        title=a.title or b.title,
        journal=a.journal or b.journal,
        issns=sorted(set(a.issns) | set(b.issns)),
        year=year,
        citations=citations,
        domain=a.domain or b.domain,
        primary_topic=a.primary_topic or b.primary_topic,
        has_oa_pdf=a.has_oa_pdf or b.has_oa_pdf,
        flagship_tier=flagship_tier,
        source_urls=urls,
        repos=repos,
        relation_types=rels,
        discovery_paths=paths,
        verified_file_count=verified_files,
        spreadsheet_count=spreadsheets,
        archive_count=archives,
        total_verified_bytes=total_bytes,
        sample_files=merged_samples,
        files_verified=verified,
        predicted_grade=grade,
        priority_score=priority,
        harvested_at=max(a.harvested_at, b.harvested_at),
    )


# ---------------------------------------------------------------------------
# End-to-End Async Harvest Orchestrator
# ---------------------------------------------------------------------------


async def process_link_batch(
    http: PoliteAsyncClient,
    link_tuples: Sequence[tuple[str, RepoRef, str, str]],  # (art_doi, ref, rel, path)
    *,
    preloaded_works: dict[str, dict[str, Any]],
    preverified: dict[str, RepoVerification],
    dryad_ver_hrefs: dict[str, str],
    seen_dois: set[str],
    api_key: str | None,
    min_citations: int,
    recent_flagship_year: int,
    domain_mode: str,
    verify_files: bool,
    harvested_at: str,
    limit_remaining: int | None,
    stats: Counter[str],
) -> list[HarvestCandidate]:
    """Enrich a batch of (article_doi, repo_ref) links via OpenAlex + async repo verification."""
    grouped_refs: dict[str, dict[str, RepoRef]] = defaultdict(dict)
    grouped_rels: dict[str, set[str]] = defaultdict(set)
    grouped_paths: dict[str, set[str]] = defaultdict(set)

    for art_doi, ref, rel, path in link_tuples:
        if art_doi in seen_dois:
            continue
        grouped_refs[art_doi][ref.canonical_url] = ref
        grouped_rels[art_doi].add(rel)
        grouped_paths[art_doi].add(path)

    if not grouped_refs:
        return []

    stats["unique_article_dois_seen"] += len(grouped_refs)
    missing_dois = [d for d in grouped_refs if d not in preloaded_works]
    if missing_dois:
        resolved = await resolve_openalex_dois(http, missing_dois, api_key=api_key)
        preloaded_works.update(resolved)

    eligible_dois: list[tuple[str, int, int]] = []  # (doi, flagship_tier, citations)
    for art_doi in grouped_refs:
        work = preloaded_works.get(art_doi)
        if not work:
            stats["openalex_not_found"] += 1
            continue
        ok, tier, _dom = work_passes_filters(
            work,
            min_citations=min_citations,
            recent_flagship_year=recent_flagship_year,
            domain_mode=domain_mode,
        )
        if not ok:
            stats["filtered_out_metadata"] += 1
            continue
        cites = max(0, int(work.get("cited_by_count") or 0))
        eligible_dois.append((art_doi, tier, cites))

    if not eligible_dois:
        return []

    # Sort highest-impact papers first (Tier 1 > Tier 2 > non-flagship, then citations desc)
    eligible_dois.sort(
        key=lambda x: (-(2 if x[1] == 1 else 1 if x[1] == 2 else 0), -x[2], x[0])
    )
    if limit_remaining is not None:
        cap = max(limit_remaining * 2, limit_remaining + 10)
        eligible_dois = eligible_dois[:cap]

    built: list[HarvestCandidate] = []
    wave_size = (
        min(12, max(4, limit_remaining))
        if limit_remaining is not None
        else 25
    )

    for wave in chunks(eligible_dois, wave_size):
        if limit_remaining is not None and len(built) >= limit_remaining:
            break
        if verify_files:
            refs_to_verify: dict[str, RepoRef] = {}
            for art_doi, _, _ in wave:
                for url, ref in grouped_refs[art_doi].items():
                    if url not in preverified:
                        refs_to_verify[url] = ref
            if refs_to_verify:
                stats["repo_api_checks"] += len(refs_to_verify)
                results = await asyncio.gather(
                    *(
                        verify_repo_ref(
                            http,
                            ref,
                            dryad_version_href=dryad_ver_hrefs.get(ref.canonical_url),
                        )
                        for ref in refs_to_verify.values()
                    )
                )
                for ver in results:
                    preverified[ver.canonical_url] = ver
                    if ver.verified:
                        stats["repo_verified_with_tabular"] += 1
                    elif ver.error:
                        stats["repo_verify_errors"] += 1
                    else:
                        stats["repo_verified_no_tabular"] += 1

        for art_doi, _, _ in wave:
            if limit_remaining is not None and len(built) >= limit_remaining:
                break
            cand = build_candidate(
                art_doi,
                preloaded_works[art_doi],
                list(grouped_refs[art_doi].values()),
                preverified,
                grouped_rels[art_doi],
                grouped_paths[art_doi],
                verify_files=verify_files,
                harvested_at=harvested_at,
            )
            if cand:
                seen_dois.add(art_doi)
                built.append(cand)
                stats["eligible_candidates"] += 1
            else:
                stats["dropped_no_tabular_files"] += 1
    return built


async def run_harvest(
    *,
    mode: str,
    repos: Sequence[str],
    years: Sequence[int],
    min_citations: int,
    recent_flagship_year: int,
    domain_mode: str,
    verify_files: bool,
    concurrency: int,
    limit: int,
    max_datacite_pages: int,
    max_openalex_pages: int,
    cache: HarvestCache,
    api_key: str | None = None,
    http_client: PoliteAsyncClient | None = None,
) -> tuple[list[HarvestCandidate], dict[str, Any]]:
    harvested_at = datetime.now(timezone.utc).isoformat()
    allowed_repos = frozenset(repos)
    stats: Counter[str] = Counter()

    results_by_doi: dict[str, HarvestCandidate] = dict(cache.candidates)
    seen_dois: set[str] = set(results_by_doi.keys())
    preloaded_works: dict[str, dict[str, Any]] = {}
    preverified: dict[str, RepoVerification] = {}
    dryad_ver_hrefs: dict[str, str] = {}

    def remaining() -> int | None:
        if limit <= 0:
            return None
        return max(0, limit - len(results_by_doi))

    def record(items: list[HarvestCandidate]) -> None:
        if not items:
            return
        fresh: list[HarvestCandidate] = []
        for cand in items:
            prev = results_by_doi.get(cand.doi)
            merged = merge_harvest_candidates(prev, cand) if prev else cand
            results_by_doi[cand.doi] = merged
            fresh.append(merged)
        cache.append_candidates(fresh)

    async def _execute(http: PoliteAsyncClient) -> None:
        # When running both paths with a finite --limit, cap Path B at ~55% of
        # the target so Path A broad DataCite cursor always contributes Figshare,
        # Dataverse, OSF, Zenodo, and Dryad across all publishers.
        path_b_target = (
            max(1, math.ceil(limit * 0.55))
            if (mode == "both" and limit > 0)
            else (limit if limit > 0 else 0)
        )

        def remaining_path_b() -> int | None:
            if path_b_target <= 0:
                return None
            return max(0, path_b_target - len(results_by_doi))

        # Path B: OpenAlex flagship reverse-lookup + fast native Dryad/Zenodo feeds
        if mode in ("openalex_links", "both"):
            oa_pages = 0
            oa_page_cap = max_openalex_pages if max_openalex_pages > 0 else (2 if limit > 0 else 40)
            oa_cursor = cache.state.get("openalex_cursor") or "*"
            while oa_cursor and oa_pages < oa_page_cap and (remaining_path_b() is None or remaining_path_b() > 0):
                try:
                    links, works, next_cur = await discover_openalex_reverse_links(
                        http,
                        years=years,
                        min_citations=min_citations,
                        recent_flagship_year=recent_flagship_year,
                        allowed_repos=allowed_repos,
                        api_key=api_key,
                        cursor=oa_cursor,
                        per_page=40,
                    )
                    oa_pages += 1
                    stats["path_b_oa_pages"] += 1
                    preloaded_works.update(works)
                    batch_tuples = [(d, r, rel, "openalex_links") for d, r, rel in links]
                    built = await process_link_batch(
                        http,
                        batch_tuples,
                        preloaded_works=preloaded_works,
                        preverified=preverified,
                        dryad_ver_hrefs=dryad_ver_hrefs,
                        seen_dois=seen_dois,
                        api_key=api_key,
                        min_citations=min_citations,
                        recent_flagship_year=recent_flagship_year,
                        domain_mode=domain_mode,
                        verify_files=verify_files,
                        harvested_at=harvested_at,
                        limit_remaining=remaining_path_b(),
                        stats=stats,
                    )
                    record(built)
                    oa_cursor = next_cur
                    cache.state["openalex_cursor"] = oa_cursor
                    cache.save_state()
                except Exception as exc:
                    stats["path_b_oa_errors"] += 1
                    print(f"[warn] Path B OpenAlex reverse lookup error: {exc}", file=sys.stderr)
                    break

            # Native Zenodo feed FIRST (inline files + related_identifiers at ~0.8s/page, 0 extra checks)
            if "zenodo" in allowed_repos and (remaining_path_b() is None or remaining_path_b() > 0):
                zen_page = int(cache.state.get("zenodo_page") or 1)
                zen_cap = max_openalex_pages if max_openalex_pages > 0 else (3 if limit > 0 else 40)
                for _ in range(zen_cap):
                    if remaining_path_b() is not None and remaining_path_b() <= 0:
                        break
                    try:
                        links, vers, has_more = await discover_zenodo_native_page(
                            http, page=zen_page, size=25
                        )
                        stats["path_b_zenodo_pages"] += 1
                        preverified.update(vers)
                        batch_tuples = [(d, r, rel, "zenodo_native") for d, r, rel in links]
                        built = await process_link_batch(
                            http,
                            batch_tuples,
                            preloaded_works=preloaded_works,
                            preverified=preverified,
                            dryad_ver_hrefs=dryad_ver_hrefs,
                            seen_dois=seen_dois,
                            api_key=api_key,
                            min_citations=min_citations,
                            recent_flagship_year=recent_flagship_year,
                            domain_mode=domain_mode,
                            verify_files=verify_files,
                            harvested_at=harvested_at,
                            limit_remaining=remaining_path_b(),
                            stats=stats,
                        )
                        record(built)
                        zen_page += 1
                        cache.state["zenodo_page"] = zen_page
                        cache.save_state()
                        if not has_more:
                            break
                    except Exception as exc:
                        stats["path_b_zenodo_errors"] += 1
                        print(f"[warn] Path B Zenodo native error: {exc}", file=sys.stderr)
                        break

            # Native Dryad v2 feed (respecting Dryad's 30 req/min API limit)
            if "dryad" in allowed_repos and (remaining_path_b() is None or remaining_path_b() > 0):
                dryad_page = int(cache.state.get("dryad_page") or 1)
                dryad_cap = max_openalex_pages if max_openalex_pages > 0 else (1 if limit > 0 else 50)
                for _ in range(dryad_cap):
                    if remaining_path_b() is not None and remaining_path_b() <= 0:
                        break
                    try:
                        links, vhrefs, has_more = await discover_dryad_native_page(
                            http, page=dryad_page, per_page=25 if limit > 0 else 100
                        )
                        stats["path_b_dryad_pages"] += 1
                        dryad_ver_hrefs.update(vhrefs)
                        batch_tuples = [(d, r, rel, "dryad_native") for d, r, rel in links]
                        built = await process_link_batch(
                            http,
                            batch_tuples,
                            preloaded_works=preloaded_works,
                            preverified=preverified,
                            dryad_ver_hrefs=dryad_ver_hrefs,
                            seen_dois=seen_dois,
                            api_key=api_key,
                            min_citations=min_citations,
                            recent_flagship_year=recent_flagship_year,
                            domain_mode=domain_mode,
                            verify_files=verify_files,
                            harvested_at=harvested_at,
                            limit_remaining=remaining_path_b(),
                            stats=stats,
                        )
                        record(built)
                        dryad_page += 1
                        cache.state["dryad_page"] = dryad_page
                        cache.save_state()
                        if not has_more:
                            break
                    except Exception as exc:
                        stats["path_b_dryad_errors"] += 1
                        print(f"[warn] Path B Dryad native error: {exc}", file=sys.stderr)
                        break

        # Path A: Broad DataCite cursor pagination across ALL 5 repos & years
        if mode in ("datacite", "both"):
            dc_cursors: dict[str, str] = dict(cache.state.get("datacite_cursors") or {})
            dc_done: set[str] = set(cache.state.get("datacite_done") or [])
            # Order repos so Figshare, Zenodo, Dryad, Dataverse, OSF are all sampled promptly
            repo_order = [r for r in ("figshare", "dryad", "zenodo", "dataverse", "osf") if r in repos]
            for r in repos:
                if r not in repo_order:
                    repo_order.append(r)
            slices = [(repo, yr) for yr in years for repo in repo_order]
            per_slice_cap = (
                max_datacite_pages
                if max_datacite_pages > 0
                else (1 if limit > 0 else 200)
            )
            page_size = 250 if limit > 0 else 500

            for repo, yr in slices:
                if remaining() is not None and remaining() <= 0:
                    break
                slice_key = f"{repo}:{yr}"
                if slice_key in dc_done:
                    continue
                cursor = dc_cursors.get(slice_key, "1")
                pages_done = 0
                while cursor and pages_done < per_slice_cap:
                    if remaining() is not None and remaining() <= 0:
                        break
                    try:
                        links, next_cur, _total = await discover_datacite_page(
                            http,
                            repo=repo,
                            year=yr,
                            cursor=cursor,
                            page_size=page_size,
                        )
                        pages_done += 1
                        stats["path_a_datacite_pages"] += 1
                        batch_tuples = [(d, r, rel, "datacite") for d, r, rel in links]
                        built = await process_link_batch(
                            http,
                            batch_tuples,
                            preloaded_works=preloaded_works,
                            preverified=preverified,
                            dryad_ver_hrefs=dryad_ver_hrefs,
                            seen_dois=seen_dois,
                            api_key=api_key,
                            min_citations=min_citations,
                            recent_flagship_year=recent_flagship_year,
                            domain_mode=domain_mode,
                            verify_files=verify_files,
                            harvested_at=harvested_at,
                            limit_remaining=remaining(),
                            stats=stats,
                        )
                        record(built)
                        if next_cur:
                            dc_cursors[slice_key] = next_cur
                        else:
                            dc_cursors.pop(slice_key, None)
                            dc_done.add(slice_key)
                        cache.state["datacite_cursors"] = dc_cursors
                        cache.state["datacite_done"] = sorted(dc_done)
                        cache.save_state()
                        cursor = next_cur
                    except Exception as exc:
                        stats["path_a_datacite_errors"] += 1
                        print(
                            f"[warn] Path A DataCite {slice_key} error: {exc}",
                            file=sys.stderr,
                        )
                        break

    if http_client is not None:
        await _execute(http_client)
    else:
        async with PoliteAsyncClient(concurrency=concurrency) as http:
            await _execute(http)

    candidates = sorted(
        results_by_doi.values(),
        key=lambda c: (-c.priority_score, -c.citations, c.doi),
    )
    if limit > 0:
        candidates = candidates[:limit]
    return candidates, dict(stats)


# ---------------------------------------------------------------------------
# Atomic Database Upsert & Post-Commit Readback
# ---------------------------------------------------------------------------


def _extract_existing_urls(raw: Any) -> tuple[list[str], dict[str, Any] | None]:
    """Normalize existing grade_s_candidates.source_urls to a list[str] for fetch.rs."""
    if isinstance(raw, list):
        return [u for u in raw if isinstance(u, str) and u.strip()], None
    if isinstance(raw, dict) and raw:
        urls = [v for v in raw.values() if isinstance(v, str) and v.strip()]
        return urls, dict(raw)
    return [], None


def _upgrade_grade(existing: str | None, incoming: str) -> str:
    rank = {"S": 3, "A": 2, "B": 1, "C": 0, "D": 0}
    cur = (existing or "").strip().upper()
    inc = (incoming or "A").strip().upper()
    return cur if rank.get(cur, -1) >= rank.get(inc, -1) else inc


def upsert_candidates(
    conn: Any,
    candidates: Sequence[HarvestCandidate],
    *,
    requeue_enriched: bool = True,
    batch_size: int = 250,
) -> dict[str, Any]:
    """Atomically upsert candidates under pg_advisory_xact_lock(99001).

    Preserves existing PMC links, corpus_source, is_private, and private_scope.
    Skips already-scanned rows that already had has_source_data=TRUE and all URLs.
    Enriches rows with has_source_data=FALSE and optionally requeues them to 'pending'.
    """
    deduped: dict[str, HarvestCandidate] = {}
    for cand in candidates:
        prev = deduped.get(cand.doi)
        deduped[cand.doi] = merge_harvest_candidates(prev, cand) if prev else cand

    ordered = list(deduped.values())
    counts: Counter[str] = Counter()
    touched_pmcids: list[tuple[str, HarvestCandidate, bool]] = []  # (db_pmcid, cand, bumped_prio)

    for batch in chunks(ordered, batch_size):
        pmcids = [c.pmcid for c in batch]
        dois = [c.doi.lower() for c in batch]

        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADVISORY_LOCK_ID,))
            existing_rows = conn.execute(
                """
                SELECT pmcid, pmid, doi, title, journal, year, citations,
                       corpus_source, source_urls, has_source_data,
                       predicted_grade, priority_score, scan_status,
                       impact_signals, is_private, private_scope
                FROM grade_s_candidates
                WHERE pmcid = ANY(%s)
                   OR (doi IS NOT NULL AND doi <> '' AND lower(doi) = ANY(%s))
                """,
                (pmcids, dois),
            ).fetchall()

            by_pmcid = {r["pmcid"]: dict(r) for r in existing_rows}
            by_doi = {
                normalize_doi(r["doi"]): dict(r)
                for r in existing_rows
                if r.get("doi")
            }

            for cand in batch:
                existing = by_pmcid.get(cand.pmcid) or by_doi.get(cand.doi)

                if existing is not None:
                    db_pmcid = existing["pmcid"]
                    existing_urls, preserved_map = _extract_existing_urls(
                        existing.get("source_urls")
                    )
                    new_urls = [u for u in cand.source_urls if u not in existing_urls]
                    merged_urls = existing_urls + new_urls
                    old_has_sd = bool(existing.get("has_source_data"))
                    old_status = existing.get("scan_status") or "pending"

                    # Already scanned WITH source data: skip if no new repo URLs
                    if old_has_sd and old_status in ("scanned_clean", "flagged"):
                        if not new_urls:
                            counts["skipped_already_scanned"] += 1
                            continue
                        signal = cand.to_impact_signal()
                        if preserved_map:
                            signal["open_data_repo"]["preserved_source_urls_map"] = preserved_map
                        merged_signals = {**(existing.get("impact_signals") or {}), **signal}
                        new_prio = max(float(existing.get("priority_score") or 0.0), cand.priority_score)
                        new_cites = max(int(existing.get("citations") or 0), cand.citations)
                        new_grade = _upgrade_grade(existing.get("predicted_grade"), cand.predicted_grade)
                        conn.execute(
                            """
                            UPDATE grade_s_candidates
                            SET source_urls = %s,
                                citations = %s,
                                predicted_grade = %s,
                                priority_score = %s,
                                impact_signals = %s,
                                updated_at = NOW()
                            WHERE pmcid = %s
                            """,
                            (
                                Jsonb(merged_urls),
                                new_cites,
                                new_grade,
                                new_prio,
                                Jsonb(merged_signals),
                                db_pmcid,
                            ),
                        )
                        counts["attached_new_urls"] += 1
                        touched_pmcids.append((db_pmcid, cand, True))
                        continue

                    # Existing row with has_source_data=FALSE -> enrich & optionally requeue!
                    should_requeue = (
                        not old_has_sd
                        and requeue_enriched
                        and old_status in ("scanned_clean", "flagged", "failed", "skipped_audited")
                    )
                    signal = cand.to_impact_signal()
                    if preserved_map:
                        signal["open_data_repo"]["preserved_source_urls_map"] = preserved_map
                    if should_requeue:
                        signal["open_data_repo"]["requeued_from_status"] = old_status
                    merged_signals = {**(existing.get("impact_signals") or {}), **signal}
                    new_prio = max(float(existing.get("priority_score") or 0.0), cand.priority_score)
                    new_cites = max(int(existing.get("citations") or 0), cand.citations)
                    new_grade = _upgrade_grade(existing.get("predicted_grade"), cand.predicted_grade)

                    if should_requeue:
                        conn.execute(
                            """
                            UPDATE grade_s_candidates
                            SET pmid = COALESCE(NULLIF(TRIM(pmid), ''), %s),
                                doi = COALESCE(NULLIF(TRIM(doi), ''), %s),
                                title = COALESCE(NULLIF(TRIM(title), ''), %s),
                                journal = COALESCE(NULLIF(TRIM(journal), ''), %s),
                                year = COALESCE(year, %s),
                                citations = %s,
                                source_urls = %s,
                                has_source_data = TRUE,
                                predicted_grade = %s,
                                priority_score = %s,
                                impact_signals = %s,
                                scan_status = 'pending',
                                batch_job_id = NULL,
                                claimed_at = NULL,
                                error_message = NULL,
                                updated_at = NOW()
                            WHERE pmcid = %s
                            """,
                            (
                                cand.pmid,
                                cand.doi,
                                cand.title,
                                cand.journal,
                                cand.year,
                                new_cites,
                                Jsonb(merged_urls),
                                new_grade,
                                new_prio,
                                Jsonb(merged_signals),
                                db_pmcid,
                            ),
                        )
                        counts["enriched_and_requeued"] += 1
                    else:
                        conn.execute(
                            """
                            UPDATE grade_s_candidates
                            SET pmid = COALESCE(NULLIF(TRIM(pmid), ''), %s),
                                doi = COALESCE(NULLIF(TRIM(doi), ''), %s),
                                title = COALESCE(NULLIF(TRIM(title), ''), %s),
                                journal = COALESCE(NULLIF(TRIM(journal), ''), %s),
                                year = COALESCE(year, %s),
                                citations = %s,
                                source_urls = %s,
                                has_source_data = TRUE,
                                predicted_grade = %s,
                                priority_score = %s,
                                impact_signals = %s,
                                updated_at = NOW()
                            WHERE pmcid = %s
                            """,
                            (
                                cand.pmid,
                                cand.doi,
                                cand.title,
                                cand.journal,
                                cand.year,
                                new_cites,
                                Jsonb(merged_urls),
                                new_grade,
                                new_prio,
                                Jsonb(merged_signals),
                                db_pmcid,
                            ),
                        )
                        if not old_has_sd:
                            counts["enriched_no_source_data"] += 1
                        else:
                            counts["updated_pending_or_other"] += 1
                    touched_pmcids.append((db_pmcid, cand, True))
                    continue

                # Brand-new paper: insert as corpus_source='datacite_repo', has_source_data=TRUE
                res = conn.execute(
                    """
                    INSERT INTO grade_s_candidates (
                        pmcid, pmid, doi, title, journal, year, citations,
                        corpus_source, source_urls, has_source_data,
                        predicted_grade, priority_score, impact_signals, scan_status
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s,
                        'datacite_repo', %s, TRUE,
                        %s, %s, %s, 'pending'
                    )
                    ON CONFLICT (pmcid) DO NOTHING
                    RETURNING pmcid
                    """,
                    (
                        cand.pmcid,
                        cand.pmid,
                        cand.doi,
                        cand.title,
                        cand.journal,
                        cand.year,
                        cand.citations,
                        Jsonb(cand.source_urls),
                        cand.predicted_grade,
                        cand.priority_score,
                        Jsonb(cand.to_impact_signal()),
                    ),
                ).fetchone()
                if res:
                    counts["inserted"] += 1
                    touched_pmcids.append((res["pmcid"], cand, True))
                else:
                    counts["conflict_skipped"] += 1

    return {
        "total_input": len(ordered),
        "inserted": counts["inserted"],
        "enriched_and_requeued": counts["enriched_and_requeued"],
        "enriched_no_source_data": counts["enriched_no_source_data"],
        "attached_new_urls": counts["attached_new_urls"],
        "updated_pending_or_other": counts["updated_pending_or_other"],
        "skipped_already_scanned": counts["skipped_already_scanned"],
        "conflict_skipped": counts["conflict_skipped"],
        "touched_pmcids": [pmcid for pmcid, _, _ in touched_pmcids],
        "_touched_pairs": touched_pmcids,
    }


def verify_upserts_readback(
    touched_pairs: Sequence[tuple[str, HarvestCandidate, bool]],
) -> None:
    """Fresh-connection read-only readback verifying every committed row."""
    if not touched_pairs:
        return
    by_id = {pmcid: (cand, bumped) for pmcid, cand, bumped in touched_pairs}
    ids = list(by_id.keys())
    with audit_db.connect() as conn:
        conn.read_only = True
        found: dict[str, dict[str, Any]] = {}
        for batch in chunks(ids, 500):
            rows = conn.execute(
                """
                SELECT pmcid, has_source_data, source_urls, priority_score,
                       impact_signals->'open_data_repo' AS open_data_repo
                FROM grade_s_candidates
                WHERE pmcid = ANY(%s)
                """,
                (list(batch),),
            ).fetchall()
            for r in rows:
                found[r["pmcid"]] = dict(r)
        for pmcid, (cand, bumped) in by_id.items():
            row = found.get(pmcid)
            if not row:
                raise RuntimeError(f"Post-commit readback missing {pmcid}")
            if not row["has_source_data"]:
                raise RuntimeError(f"Readback has_source_data is FALSE for {pmcid}")
            urls = row["source_urls"]
            if not isinstance(urls, list) or not set(cand.source_urls).issubset(set(urls)):
                raise RuntimeError(f"Readback missing expected source_urls for {pmcid}")
            if bumped and float(row["priority_score"]) < cand.priority_score:
                raise RuntimeError(
                    f"Readback priority_score too low for {pmcid}: "
                    f"{row['priority_score']} < {cand.priority_score}"
                )
            if not isinstance(row.get("open_data_repo"), dict):
                raise RuntimeError(f"Readback missing impact_signals.open_data_repo for {pmcid}")


# ---------------------------------------------------------------------------
# CLI & Summary Formatting
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Commit discovered candidates to PostgreSQL under pg_advisory_xact_lock(99001).",
    )
    mode.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="Discover, verify, and rank without writing to PostgreSQL (default).",
    )
    ap.set_defaults(apply=False)

    ap.add_argument(
        "--mode",
        choices=("datacite", "openalex_links", "both"),
        default="both",
        help="Discovery strategy (default: both).",
    )
    ap.add_argument(
        "--repos",
        default="dryad,zenodo,figshare,dataverse,osf",
        help="Comma-separated repositories to harvest (default: all 5).",
    )
    ap.add_argument(
        "--years",
        default="2020-2026",
        help="Publication/registration year range YYYY-YYYY (default: 2020-2026).",
    )
    ap.add_argument(
        "--min-citations",
        type=int,
        default=20,
        help="Minimum citation count for non-recent-flagship papers (default: 20).",
    )
    ap.add_argument(
        "--recent-flagship-year",
        type=int,
        default=2023,
        help="Flagship papers published >= this year bypass --min-citations (default: 2023).",
    )
    ap.add_argument(
        "--domains",
        choices=("science", "all"),
        default="science",
        help="OpenAlex domain filter: 'science' (Life/Health/Physical + flagships) or 'all'.",
    )
    ap.add_argument(
        "--verify-files",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify downloadable tabular/archive files <= 60 MB via repo metadata APIs (default: True).",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Async concurrency for repo verification & API enrichment (default: 10).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum eligible candidates to harvest (0 = unlimited).",
    )
    ap.add_argument(
        "--max-datacite-pages",
        type=int,
        default=0,
        help="Max DataCite pages per (repo, year) slice (0 = default).",
    )
    ap.add_argument(
        "--max-openalex-pages",
        type=int,
        default=0,
        help="Max Path B pages per feed (0 = default).",
    )
    ap.add_argument(
        "--requeue-enriched",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reset scan_status='pending' when enriching existing has_source_data=FALSE rows (default: True).",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Resumable JSONL + cursor state directory.",
    )
    ap.add_argument(
        "--reset-cache",
        action="store_true",
        help="Clear local cache & cursors before harvesting.",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        help="Optional path to write structured summary + candidates JSON.",
    )
    return ap.parse_args(argv)


def format_preview(candidates: Sequence[HarvestCandidate], top_n: int = 10) -> str:
    lines = [
        f"Top {min(top_n, len(candidates))} harvested candidates (ranked by priority_score):",
        f"{'#':>2}  {'Score':>8}  {'Cites':>6}  {'Year':>4}  {'Files':>5}  {'Repos':<18}  {'Journal':<28}  DOI",
        "-" * 110,
    ]
    for idx, c in enumerate(candidates[:top_n], start=1):
        repos_str = ",".join(c.repos)[:18]
        j_str = (c.journal or "Unknown")[:28]
        yr = str(c.year or "-")
        lines.append(
            f"{idx:>2}  {c.priority_score:>8.2f}  {c.citations:>6}  {yr:>4}  "
            f"{c.verified_file_count:>5}  {repos_str:<18}  {j_str:<28}  {c.doi}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_citations < 0 or args.concurrency < 1 or args.limit < 0:
        raise SystemExit("Invalid numeric CLI argument")

    repos = parse_repos_arg(args.repos)
    years = parse_years_arg(args.years)
    api_key = audit_db.get_env("OPENALEX_API_KEY")

    cache = HarvestCache(args.cache_dir)
    cache.load(reset=args.reset_cache)

    candidates, stats = asyncio.run(
        run_harvest(
            mode=args.mode,
            repos=repos,
            years=years,
            min_citations=args.min_citations,
            recent_flagship_year=args.recent_flagship_year,
            domain_mode=args.domains,
            verify_files=args.verify_files,
            concurrency=args.concurrency,
            limit=args.limit,
            max_datacite_pages=args.max_datacite_pages,
            max_openalex_pages=args.max_openalex_pages,
            cache=cache,
            api_key=api_key,
        )
    )

    repo_counts = Counter(r for c in candidates for r in c.repos)
    grade_counts = Counter(c.predicted_grade for c in candidates)
    non_pmc_count = sum(1 for c in candidates if not c.has_real_pmcid)

    db_summary: dict[str, Any] | None = None
    if args.apply and candidates:
        with audit_db.connect() as conn:
            raw_res = upsert_candidates(
                conn,
                candidates,
                requeue_enriched=args.requeue_enriched,
            )
        verify_upserts_readback(raw_res.pop("_touched_pairs"))
        db_summary = raw_res

    summary = {
        "mode": args.mode,
        "apply": args.apply,
        "verify_files": args.verify_files,
        "total_candidates": len(candidates),
        "non_pmc_candidates": non_pmc_count,
        "pmc_candidates": len(candidates) - non_pmc_count,
        "by_repo": dict(repo_counts),
        "by_grade": dict(grade_counts),
        "stats": stats,
        "db_summary": db_summary,
    }
    print(json.dumps(summary, indent=2))
    if candidates:
        print()
        print(format_preview(candidates, top_n=10))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "candidates": [c.to_cache_dict() for c in candidates],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
