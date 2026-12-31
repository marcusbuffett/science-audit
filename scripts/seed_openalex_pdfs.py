#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["requests>=2.32", "psycopg[binary]>=3.2", "google-cloud-storage>=3"]
# ///
"""Resumable, budget-hard-capped OpenAlex PDF harvester and GCS stager for Audit Science.

Usage:
  # Dry-run metadata discovery & match-rate check ($0 PDF spend, zero DB writes):
  uv run scripts/seed_openalex_pdfs.py --cohort landmarks --dry-run --limit 25
  uv run scripts/seed_openalex_pdfs.py --cohort blast_radius --dry-run --limit 25

  # Apply with strict spend guard and balance reserve:
  uv run scripts/seed_openalex_pdfs.py --cohort blast_radius --apply --max-spend-usd 20.0 --min-balance-usd 100.0
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

import requests
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_db  # noqa: E402

OPENALEX_API_BASE = "https://api.openalex.org"
OPENALEX_CONTENT_BASE = "https://content.openalex.org"
OPENALEX_MAILTO = "audit@audit.science"
USER_AGENT = "ScienceAudit-OpenAlexPDFHarvester/1.0 (https://audit.science; mailto:audit@audit.science)"
OPENALEX_WORK_SELECT = (
    "id,doi,ids,title,type,publication_year,publication_date,"
    "cited_by_count,has_content,primary_location,primary_topic,open_access"
)

PDF_COST_USD = 0.01
MIN_PDF_BYTES = 4096
MAX_PDF_BYTES = 150 * 1024 * 1024  # 150 MiB
ADVISORY_LOCK_ID = 99001
PRIORITY_MIN = 26000.0
PRIORITY_MAX = 35000.0
DOI_BATCH_SIZE = 50

DEFAULT_MANIFEST_FILE = ROOT / "data_tmp" / "openalex_pdfs" / "manifest.jsonl"
DEFAULT_GCS_BUCKET = "mbuffett-science-audit-corpus"
GCS_OBJECT_PREFIX = "openalex_pdfs"

PMC_CORPUS_SOURCES: frozenset[str] = frozenset(
    {"pmc_oa", "nih_author_manuscript", "europe_pmc_ft", "blast_radius_pmc"}
)
SCANNED_STATUSES: frozenset[str] = frozenset(
    {"scanned_clean", "flagged", "skipped_audited"}
)

# Core flagship journals for breaking_flagships & tier-1/tier-2 priority scoring.
TIER1_FLAGSHIP_ISSNS: frozenset[str] = frozenset(
    {
        "0028-0836", "1476-4687",  # Nature
        "0036-8075", "1095-9203",  # Science
        "0092-8674", "1097-4172",  # Cell
        "0028-4793", "1533-4406",  # NEJM
        "0140-6736", "1474-547X",  # The Lancet
        "0098-7484", "1538-3598",  # JAMA
    }
)

BREAKING_FLAGSHIP_ISSNS: tuple[str, ...] = (
    # Nature
    "0028-0836", "1476-4687",
    # Science
    "0036-8075", "1095-9203",
    # Cell
    "0092-8674", "1097-4172",
    # NEJM
    "0028-4793", "1533-4406",
    # The Lancet
    "0140-6736", "1474-547X",
    # JAMA
    "0098-7484", "1538-3598",
    # Nature Medicine
    "1078-8956", "1546-170X",
    # Cancer Cell
    "1535-6108", "1878-3686",
    # Immunity
    "1074-7613", "1097-4180",
    # Neuron
    "0896-6273", "1097-4199",
    # BMJ
    "0959-8138", "1756-1833",
    # PNAS
    "0027-8424", "1091-6490",
    # Journal of Clinical Oncology (JCO)
    "0732-183X", "1527-7755",
)

TIER2_FLAGSHIP_ISSNS: frozenset[str] = frozenset(BREAKING_FLAGSHIP_ISSNS) - TIER1_FLAGSHIP_ISSNS | frozenset(
    {
        "1087-0156", "1546-1696",  # Nature Biotechnology
        "1061-4036", "1546-1718",  # Nature Genetics
        "1465-7392", "1476-4679",  # Nature Cell Biology
        "1529-2908", "1529-2916",  # Nature Immunology
        "1097-6256", "1546-1726",  # Nature Neuroscience
        "1548-7091", "1548-7105",  # Nature Methods
        "2662-1347",               # Nature Cancer
        "1476-1122", "1476-4660",  # Nature Materials
        "2058-7546",               # Nature Energy
        "1755-4330", "1755-4349",  # Nature Chemistry
        "1946-6234", "1946-6242",  # Science Translational Medicine
        "2470-9468",               # Science Immunology
        "1550-4131", "1932-7420",  # Cell Metabolism
        "1934-5909", "1875-9777",  # Cell Stem Cell
        "1097-2765", "1097-4164",  # Molecular Cell
        "1470-2045", "1474-5488",  # The Lancet Oncology
        "2374-2437", "2374-2445",  # JAMA Oncology
        "0006-4971", "1528-0020",  # Blood
        "0003-4819", "1539-3704",  # Annals of Internal Medicine
    }
)

FLAGSHIP_TIER1_NAMES: frozenset[str] = frozenset(
    {
        "nature",
        "science",
        "cell",
        "new england journal of medicine",
        "the new england journal of medicine",
        "n engl j med",
        "nejm",
        "lancet",
        "the lancet",
        "jama",
    }
)

FLAGSHIP_TIER2_NAMES: frozenset[str] = frozenset(
    {
        "nature medicine",
        "nat med",
        "cancer cell",
        "immunity",
        "neuron",
        "bmj",
        "the bmj",
        "british medical journal",
        "pnas",
        "proceedings of the national academy of sciences",
        "proceedings of the national academy of sciences of the united states of america",
        "proc natl acad sci u s a",
        "journal of clinical oncology",
        "j clin oncol",
        "nature biotechnology",
        "nature genetics",
        "nature immunology",
        "nature cell biology",
        "nature neuroscience",
        "nature methods",
        "nature cancer",
        "nature materials",
        "nature energy",
        "nature chemistry",
        "science translational medicine",
        "science immunology",
        "cell metabolism",
        "cell stem cell",
        "molecular cell",
        "the lancet oncology",
        "lancet oncology",
        "jama oncology",
        "blood",
        "annals of internal medicine",
    }
)

# OpenAlex domain/field IDs for biomedical, clinical, life science, materials, and energy.
LANDMARK_DOMAIN_IDS: tuple[str, ...] = ("1", "4")  # Life Sciences, Health Sciences
LANDMARK_PHYSICAL_FIELD_IDS: tuple[str, ...] = ("25", "21", "16")  # Materials Science, Energy, Chemistry

NON_RESEARCH_TITLE_RE = re.compile(
    r"^\s*(?:"
    r"author\s+correction|publisher\s+correction|correction(?:\s+to|:|\b)|"
    r"erratum|corrigendum|retraction(?:\s+note|\s+notice|:|\b)|retracted:|"
    r"expression\s+of\s+concern|editorial(?:\s*:|$)|comment(?:\s+on|:|$)|"
    r"reply\s+to|author\s+reply|matters\s+arising|correspondence(?:\s*:|$)|"
    r"news\s*(?:&|and)\s*views|research\s+highlight|in\s+brief|world\s+view|"
    r"obituary|book\s+review|letter(?:\s+to\s+the\s+editor|:|$)|"
    r"daily\s+briefing:|books\s+in\s+brief|seven\s+days"
    r")",
    re.IGNORECASE,
)

NON_RESEARCH_DOI_RE = re.compile(
    r"^(?:"
    r"10\.1038/d\d+|"
    r"10\.1056/nejm(?:icm|p|c|e|cpc|sr|sra|hpr|vcm)\d*"
    r")",
    re.IGNORECASE,
)

SOURCE_DATA_DOI_PREFIXES: tuple[str, ...] = (
    "10.1038/",
    "10.7554/elife.",
    "10.1371/",
    "10.15252/",
    "10.26508/",
    "10.1083/jcb.",
    "10.1084/jem.",
)


# ---------------------------------------------------------------------------
# Normalization & Identifier Helpers (compatible with crates/batch-worker)
# ---------------------------------------------------------------------------


def short_openalex_id(raw: str | None) -> str | None:
    text = (raw or "").strip().rstrip("/").split("/")[-1].upper()
    if re.fullmatch(r"W\d+", text):
        return text
    return None


def normalize_doi(raw: str | None) -> str | None:
    cleaned = re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)",
        "",
        (raw or "").strip().lower(),
    )
    cleaned = cleaned.rstrip(".,;)")
    if not cleaned or not re.fullmatch(r"10\.\d{4,9}/\S+", cleaned):
        return None
    return cleaned


def normalize_pmcid(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.search(r"(?:^|/|\b)(?:PMC)?(\d+)/?$", text, re.IGNORECASE)
    return f"PMC{m.group(1)}" if m else None


def normalize_pmid(raw: str | None) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    m = re.search(r"(?:^|/|\b)(\d+)/?$", text)
    return m.group(1) if m else None


def sanitize_doi_pmcid(doi: str) -> str:
    """Convert a DOI into a batch-worker valid_identifier() compatible DOI_* key."""
    norm = normalize_doi(doi)
    if not norm:
        raise ValueError(f"Invalid DOI: {doi!r}")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", norm)
    while ".." in safe:
        safe = safe.replace("..", ".")
    safe = safe.strip("_") or hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    key = f"DOI_{safe}"
    if len(key) > 255:
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
        prefix = key[: 255 - 13].rstrip("._")
        key = f"{prefix}_{digest}"
    if not valid_worker_identifier(key):
        raise ValueError(f"Sanitized DOI key failed worker validation: {key!r}")
    return key


def valid_worker_identifier(paper_id: str) -> bool:
    """Exact Python mirror of crates/batch-worker/src/fetch.rs::valid_identifier."""
    if not paper_id or len(paper_id) > 255 or ".." in paper_id:
        return False
    if paper_id.startswith("DOI_"):
        body = paper_id[4:]
        return bool(body) and all(
            ch.isascii() and (ch.isalnum() or ch in "._-") for ch in body
        )
    if paper_id.startswith("PMC"):
        body = paper_id[3:]
        return bool(body) and body.isascii() and body.isdigit()
    if paper_id.startswith("PMID"):
        body = paper_id[4:]
        return bool(body) and body.isascii() and body.isdigit()
    return False


def clean_title(raw: str | None) -> str:
    return " ".join(
        html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", raw or "")).split()
    )


def is_research_article(
    doi: str | None,
    title: str,
    *,
    openalex_type: str | None = None,
) -> bool:
    if openalex_type and openalex_type not in ("article",):
        return False
    if doi and NON_RESEARCH_DOI_RE.match(doi):
        return False
    cleaned = clean_title(title)
    if len(cleaned) < 12:
        return False
    if NON_RESEARCH_TITLE_RE.search(cleaned):
        return False
    return True


def work_has_pdf(work: dict[str, Any]) -> bool:
    hc = work.get("has_content")
    if isinstance(hc, dict):
        return bool(hc.get("pdf"))
    return False


def extract_issns(work: dict[str, Any]) -> set[str]:
    src = (work.get("primary_location") or {}).get("source") or {}
    issns: set[str] = set()
    if issn_l := src.get("issn_l"):
        issns.add(str(issn_l).strip().upper())
    for raw in src.get("issn") or ():
        if raw:
            issns.add(str(raw).strip().upper())
    return issns


def flagship_tier(doi: str | None, journal: str | None, issns: Iterable[str] = ()) -> int:
    """Return 1 for Tier-1 flagship, 2 for Tier-2 flagship, 0 otherwise."""
    issn_set = {str(x).strip().upper() for x in issns if x}
    if issn_set & TIER1_FLAGSHIP_ISSNS:
        return 1
    if issn_set & TIER2_FLAGSHIP_ISSNS:
        return 2
    norm_j = " ".join(re.sub(r"[.:]", " ", (journal or "").lower()).split())
    if norm_j in FLAGSHIP_TIER1_NAMES:
        return 1
    if norm_j in FLAGSHIP_TIER2_NAMES:
        return 2
    doi_l = (doi or "").strip().lower()
    if doi_l.startswith("10.1056/nejmoa"):
        return 1
    return 0


def compute_priority_score(
    *,
    citations: int,
    year: int | None,
    flagship: int = 0,
    is_blast_radius: bool = False,
    cohort: str = "landmarks",
    now_year: int | None = None,
) -> float:
    """Super-linear priority scoring strictly in [26000.0, 35000.0]."""
    cur_year = now_year or datetime.now(timezone.utc).year
    cites = max(0, int(citations or 0))

    # Super-linear citation term: up to 4000 pts
    cite_score = min(4000.0, 12.0 * (cites**0.65))

    # Citation velocity term: up to 2000 pts
    age_years = max(1.0, float(cur_year - year + 1)) if year else 10.0
    velocity = cites / age_years
    velocity_score = min(2000.0, 40.0 * (velocity**0.65))

    # Flagship venue & breaking recency bonus: up to 1500 pts (+500 breaking boost)
    venue_score = 1500.0 if flagship == 1 else (1000.0 if flagship == 2 else 0.0)
    if cohort == "breaking_flagships" and flagship > 0:
        venue_score = min(2000.0, venue_score + 500.0)

    # Blast-radius membership bonus: 1500 pts
    blast_score = 1500.0 if (is_blast_radius or cohort == "blast_radius") else 0.0

    raw = PRIORITY_MIN + cite_score + velocity_score + venue_score + blast_score
    return max(PRIORITY_MIN, min(PRIORITY_MAX, round(raw, 2)))


def predict_grade(*, flagship: int, citations: int, is_blast_radius: bool) -> str:
    if flagship > 0 or is_blast_radius or citations >= 150:
        return "S"
    return "A"


def validate_pdf_bytes(data: bytes) -> tuple[bool, str | None]:
    if len(data) < MIN_PDF_BYTES:
        return False, f"pdf_too_small ({len(data)} bytes < {MIN_PDF_BYTES})"
    if len(data) > MAX_PDF_BYTES:
        return False, f"pdf_too_large ({len(data)} bytes > {MAX_PDF_BYTES})"
    if not data.startswith(b"%PDF-"):
        return False, "invalid_pdf_header"
    return True, None


def chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ---------------------------------------------------------------------------
# Spend Guard & Manifest Cache
# ---------------------------------------------------------------------------


class SpendGuard:
    """Thread-safe hard cap on OpenAlex PDF spend and prepaid balance reserve."""

    def __init__(
        self,
        *,
        max_spend_usd: float = 20.0,
        min_balance_usd: float = 100.0,
        cost_per_pdf_usd: float = PDF_COST_USD,
    ) -> None:
        if max_spend_usd < 0 or not math.isfinite(max_spend_usd):
            raise ValueError(f"Invalid max_spend_usd: {max_spend_usd}")
        if min_balance_usd < 0 or not math.isfinite(min_balance_usd):
            raise ValueError(f"Invalid min_balance_usd: {min_balance_usd}")
        self.max_spend_usd = float(max_spend_usd)
        self.min_balance_usd = float(min_balance_usd)
        self.cost_per_pdf_usd = float(cost_per_pdf_usd)
        self.max_paid_pdfs = int(math.floor((self.max_spend_usd + 1e-9) / self.cost_per_pdf_usd))
        self._lock = threading.Lock()
        self.pdfs_reserved = 0
        self.pdfs_downloaded = 0
        self.last_prepaid_remaining_usd: float | None = None
        self.stop_reason: str | None = None

    @property
    def estimated_spend_usd(self) -> float:
        with self._lock:
            return round(self.pdfs_downloaded * self.cost_per_pdf_usd, 4)

    def update_balance(self, prepaid_remaining_usd: float | None) -> None:
        if prepaid_remaining_usd is None:
            return
        with self._lock:
            self.last_prepaid_remaining_usd = float(prepaid_remaining_usd)
            if self.last_prepaid_remaining_usd < self.min_balance_usd and self.stop_reason is None:
                self.stop_reason = (
                    f"prepaid_balance_below_reserve "
                    f"({self.last_prepaid_remaining_usd:.2f} < {self.min_balance_usd:.2f})"
                )

    def reserve_paid_download(self) -> tuple[bool, str | None]:
        with self._lock:
            if self.stop_reason is not None:
                return False, self.stop_reason
            if (
                self.last_prepaid_remaining_usd is not None
                and self.last_prepaid_remaining_usd < self.min_balance_usd
            ):
                self.stop_reason = (
                    f"prepaid_balance_below_reserve "
                    f"({self.last_prepaid_remaining_usd:.2f} < {self.min_balance_usd:.2f})"
                )
                return False, self.stop_reason
            if self.pdfs_reserved >= self.max_paid_pdfs:
                self.stop_reason = (
                    f"max_spend_cap_reached "
                    f"({self.pdfs_reserved * self.cost_per_pdf_usd:.2f} >= {self.max_spend_usd:.2f})"
                )
                return False, self.stop_reason
            self.pdfs_reserved += 1
            return True, None

    def commit_paid_download(self) -> None:
        with self._lock:
            self.pdfs_downloaded += 1

    def release_unbilled_slot(self) -> None:
        with self._lock:
            if self.pdfs_reserved > self.pdfs_downloaded:
                self.pdfs_reserved -= 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_spend_usd": self.max_spend_usd,
                "min_balance_usd": self.min_balance_usd,
                "max_paid_pdfs": self.max_paid_pdfs,
                "pdfs_downloaded": self.pdfs_downloaded,
                "estimated_spend_usd": round(self.pdfs_downloaded * self.cost_per_pdf_usd, 4),
                "last_prepaid_remaining_usd": self.last_prepaid_remaining_usd,
                "stop_reason": self.stop_reason,
            }


def parse_prepaid_balance_header(headers: dict[str, Any] | Any) -> float | None:
    if not headers:
        return None
    raw = None
    for key in ("X-RateLimit-Prepaid-Remaining-Usd", "X-RateLimit-Prepaid-Remaining-USD"):
        raw = headers.get(key)
        if raw is not None:
            break
    if raw is None:
        for k, v in headers.items():
            if k.lower() == "x-ratelimit-prepaid-remaining-usd":
                raw = v
                break
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
        return val if math.isfinite(val) else None
    except ValueError:
        return None


class ManifestCache:
    """Thread-safe JSONL manifest tracking already-staged OpenAlex PDFs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                wid = short_openalex_id(rec.get("work_id"))
                if wid and rec.get("gcs_uri") and rec.get("sha256"):
                    self._entries[wid] = rec

    def get(self, work_id: str, expected_gcs_uri: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._entries.get(work_id)
            if not rec:
                return None
            if rec.get("gcs_uri") != expected_gcs_uri:
                return None
            if int(rec.get("size_bytes") or 0) < MIN_PDF_BYTES:
                return None
            return dict(rec)

    def put(self, entry: dict[str, Any]) -> None:
        wid = short_openalex_id(entry.get("work_id"))
        if not wid:
            return
        with self._lock:
            self._entries[wid] = dict(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()


# ---------------------------------------------------------------------------
# GCS Storage Abstraction
# ---------------------------------------------------------------------------


class PdfStorage(Protocol):
    bucket_name: str

    def object_uri(self, work_id: str) -> str: ...

    def inspect_existing(self, work_id: str) -> tuple[str, int] | None:
        """Return (sha256, size_bytes) if already in GCS, else None."""
        ...

    def upload_pdf(self, work_id: str, data: bytes, sha256: str) -> str: ...


class GcsPdfStorage:
    """Google Cloud Storage client using ADC with gcloud CLI token fallback."""

    def __init__(self, bucket_name: str) -> None:
        if not bucket_name or not re.fullmatch(r"[A-Za-z0-9._-]+", bucket_name):
            raise ValueError(f"Invalid GCS bucket name: {bucket_name!r}")
        self.bucket_name = bucket_name
        self._bucket = None
        self._lock = threading.Lock()
        self._token_lock = threading.Lock()

    def _get_bucket(self):
        with self._lock:
            if self._bucket is not None:
                return self._bucket
            from google.auth.exceptions import DefaultCredentialsError
            from google.cloud import storage
            from google.oauth2.credentials import Credentials

            project = audit_db.get_env("GCP_PROJECT")
            try:
                client = storage.Client(project=project)
            except DefaultCredentialsError:
                if not project:
                    try:
                        project = subprocess.check_output(
                            ["gcloud", "config", "get-value", "project"],
                            text=True,
                            stderr=subprocess.DEVNULL,
                        ).strip()
                    except (OSError, subprocess.CalledProcessError):
                        project = ""
                if not project or project == "(unset)":
                    raise

                def refresh(_request, _scopes):
                    with self._token_lock:
                        token = subprocess.check_output(
                            ["gcloud", "auth", "print-access-token"], text=True
                        )
                        return (
                            token.strip(),
                            datetime.now(timezone.utc).replace(tzinfo=None)
                            + timedelta(minutes=45),
                        )

                client = storage.Client(
                    project=project, credentials=Credentials(None, refresh_handler=refresh)
                )
            self._bucket = client.bucket(self.bucket_name)
            return self._bucket

    def object_name(self, work_id: str) -> str:
        wid = short_openalex_id(work_id)
        if not wid:
            raise ValueError(f"Invalid OpenAlex work_id: {work_id!r}")
        return f"{GCS_OBJECT_PREFIX}/{wid}.pdf"

    def object_uri(self, work_id: str) -> str:
        return f"gs://{self.bucket_name}/{self.object_name(work_id)}"

    def inspect_existing(self, work_id: str) -> tuple[str, int] | None:
        blob = self._get_bucket().blob(self.object_name(work_id))
        if not blob.exists():
            return None
        blob.reload()
        meta = blob.metadata or {}
        size = int(blob.size or 0)
        sha256 = str(meta.get("sha256") or "").strip().lower()
        if size >= MIN_PDF_BYTES and re.fullmatch(r"[0-9a-f]{64}", sha256):
            return sha256, size
        # Existing blob lacks sha256 custom metadata: download from GCS ($0) to validate & hash.
        raw = blob.download_as_bytes()
        ok, _err = validate_pdf_bytes(raw)
        if not ok:
            return None
        sha256 = hashlib.sha256(raw).hexdigest()
        return sha256, len(raw)

    def upload_pdf(self, work_id: str, data: bytes, sha256: str) -> str:
        blob = self._get_bucket().blob(self.object_name(work_id))
        blob.metadata = {"sha256": sha256, "openalex_work_id": work_id}
        blob.upload_from_string(data, content_type="application/pdf")
        return self.object_uri(work_id)


# ---------------------------------------------------------------------------
# OpenAlex HTTP Client (metadata + content PDF download)
# ---------------------------------------------------------------------------


class OpenAlexClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        mailto: str = OPENALEX_MAILTO,
        spend_guard: SpendGuard | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else audit_db.get_env("OPENALEX_API_KEY")
        self.mailto = mailto
        self.spend_guard = spend_guard
        self._local = threading.local()
        self._rate_lock = threading.Lock()
        self._next_at = 0.0
        self.min_interval = 0.11 if self._api_key else 0.35
        self.stats: Counter[str] = Counter()
        self._stats_lock = threading.Lock()
        self.last_prepaid_remaining_usd: float | None = None

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers["User-Agent"] = USER_AGENT
            self._local.session = sess
        return sess

    def _bump(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] += delta

    def _pace(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            wait = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def _record_headers(self, headers: Any) -> None:
        bal = parse_prepaid_balance_header(headers)
        if bal is not None:
            self.last_prepaid_remaining_usd = bal
            if self.spend_guard is not None:
                self.spend_guard.update_balance(bal)

    def get_metadata(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        req_params = {"mailto": self.mailto, **params}
        if self._api_key:
            req_params["api_key"] = self._api_key
        url = f"{OPENALEX_API_BASE}/{endpoint.lstrip('/')}"

        last_err = "unknown"
        for attempt in range(6):
            self._pace()
            self._bump("metadata_requests")
            if attempt:
                self._bump("retries")
            delay = min(30.0, float(2**attempt) + random.uniform(0.0, 0.5))
            try:
                with self._session().get(
                    url,
                    params=req_params,
                    timeout=(10, 60),
                    allow_redirects=False,
                ) as resp:
                    self._record_headers(resp.headers)
                    status = resp.status_code
                    if status == 200:
                        return resp.json()
                    last_err = f"HTTP {status}"
                    if status != 429 and status < 500:
                        break
                    retry_after = resp.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, float(retry_after))
            except requests.RequestException as exc:
                last_err = type(exc).__name__
            if attempt < 5:
                time.sleep(delay)
        raise RuntimeError(f"OpenAlex {endpoint} failed ({last_err})") from None

    def download_pdf(self, work_id: str) -> bytes:
        wid = short_openalex_id(work_id)
        if not wid:
            raise ValueError(f"Invalid OpenAlex work_id: {work_id!r}")
        if not self._api_key:
            raise RuntimeError("OPENALEX_API_KEY is required to download OpenAlex PDFs")
        url = f"{OPENALEX_CONTENT_BASE}/works/{wid}.pdf"
        req_params = {"api_key": self._api_key}

        last_err = "unknown"
        for attempt in range(6):
            self._pace()
            self._bump("pdf_requests")
            if attempt:
                self._bump("pdf_retries")
            delay = min(30.0, float(2**attempt) + random.uniform(0.0, 0.5))
            try:
                with self._session().get(
                    url,
                    params=req_params,
                    timeout=(15, 120),
                    stream=True,
                    allow_redirects=True,
                ) as resp:
                    self._record_headers(resp.headers)
                    status = resp.status_code
                    if status == 200:
                        content_len = resp.headers.get("Content-Length")
                        if content_len and content_len.isdigit() and int(content_len) > MAX_PDF_BYTES:
                            raise ValueError(
                                f"pdf_too_large (Content-Length {content_len} > {MAX_PDF_BYTES})"
                            )
                        buf = bytearray()
                        for chunk in resp.iter_content(chunk_size=65536):
                            if not chunk:
                                continue
                            buf.extend(chunk)
                            if len(buf) > MAX_PDF_BYTES:
                                raise ValueError(f"pdf_too_large (> {MAX_PDF_BYTES} bytes)")
                        return bytes(buf)
                    last_err = f"HTTP {status}"
                    if status != 429 and status < 500:
                        break
                    retry_after = resp.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, float(retry_after))
            except requests.RequestException as exc:
                last_err = type(exc).__name__
            if attempt < 5:
                time.sleep(delay)
        raise RuntimeError(f"OpenAlex PDF download failed for {wid} ({last_err})") from None


# ---------------------------------------------------------------------------
# Candidate Model & Cohort Discovery
# ---------------------------------------------------------------------------


@dataclass
class PdfCandidate:
    work_id: str
    pmcid: str
    doi: str
    pmid: str | None
    title: str
    journal: str
    year: int | None
    citations: int
    cohort: str
    corpus_source: str
    flagship_tier: int
    predicted_grade: str
    priority_score: float
    has_source_data: bool = False
    is_blast_radius: bool = False
    existing_pmcid: str | None = None
    existing_corpus_source: str | None = None
    source_urls: list[str] = field(default_factory=list)
    gcs_uri: str | None = None
    sha256: str | None = None
    pdf_bytes: int | None = None
    staged_at: str | None = None
    reused_source: str | None = None  # None (downloaded), "manifest", "gcs"

    def impact_signals_patch(self) -> dict[str, Any]:
        patch: dict[str, Any] = {
            "openalex_work_id": self.work_id,
            "openalex_cohort": self.cohort,
        }
        if self.gcs_uri:
            patch["openalex_pdf_gcs_uri"] = self.gcs_uri
        if self.sha256:
            patch["openalex_pdf_sha256"] = self.sha256
        if self.pdf_bytes is not None:
            patch["openalex_pdf_bytes"] = self.pdf_bytes
        if self.staged_at:
            patch["openalex_pdf_staged_at"] = self.staged_at
        return patch

    def to_db_record(self) -> dict[str, Any]:
        return {
            "pmcid": self.existing_pmcid or self.pmcid,
            "pmid": self.pmid,
            "doi": self.doi,
            "title": self.title,
            "journal": self.journal,
            "year": self.year,
            "citations": self.citations,
            "corpus_source": self.existing_corpus_source or self.corpus_source,
            "source_urls": self.source_urls,
            "has_source_data": self.has_source_data,
            "predicted_grade": self.predicted_grade,
            "priority_score": self.priority_score,
            "impact_signals": self.impact_signals_patch(),
        }


def _build_source_urls(work: dict[str, Any], doi: str) -> list[str]:
    urls: list[str] = [f"https://doi.org/{doi}"]
    if doi.startswith("10.1038/"):
        urls.append(f"https://www.nature.com/articles/{doi.split('/', 1)[1]}")
    elif doi.startswith("10.7554/elife."):
        slug = doi.split("10.7554/elife.", 1)[1].split(".", 1)[0]
        if slug:
            urls.append(f"https://elifesciences.org/articles/{slug}")
    if oa_id := work.get("id"):
        urls.append(str(oa_id))
    return list(dict.fromkeys(urls))


def work_to_candidate(
    work: dict[str, Any],
    *,
    cohort: str,
    existing_row: dict[str, Any] | None = None,
    require_research_filter: bool = True,
) -> PdfCandidate | None:
    if not isinstance(work, dict) or not work_has_pdf(work):
        return None
    wid = short_openalex_id(work.get("id"))
    if not wid:
        return None

    ids = work.get("ids") or {}
    doi = normalize_doi(work.get("doi") or ids.get("doi") or (existing_row or {}).get("doi"))
    if not doi:
        return None

    title = clean_title(work.get("title") or (existing_row or {}).get("title"))
    if require_research_filter and not is_research_article(
        doi, title, openalex_type=work.get("type")
    ):
        return None

    # For non-blast_radius cohorts, never spend $0.01 on papers that already have a PMCID.
    oa_pmcid = normalize_pmcid(ids.get("pmcid"))
    if oa_pmcid and cohort in ("landmarks", "breaking_flagships"):
        return None

    pmid = normalize_pmid(ids.get("pmid")) or (existing_row or {}).get("pmid")
    src = (work.get("primary_location") or {}).get("source") or {}
    journal = " ".join(str(src.get("display_name") or (existing_row or {}).get("journal") or "").split())
    year_raw = work.get("publication_year")
    year = int(year_raw) if isinstance(year_raw, int) else (existing_row or {}).get("year")
    citations = max(
        0,
        int(work.get("cited_by_count") or 0),
        int((existing_row or {}).get("citations") or 0),
    )
    issns = extract_issns(work)
    tier = flagship_tier(doi, journal, issns)

    existing_corpus = (existing_row or {}).get("corpus_source")
    is_blast = cohort == "blast_radius" or existing_corpus in (
        "blast_radius_non_pmc",
        "blast_radius_springer",
    )

    existing_pmcid = (existing_row or {}).get("pmcid")
    pmcid = existing_pmcid if (existing_pmcid and valid_worker_identifier(existing_pmcid)) else sanitize_doi_pmcid(doi)
    corpus_source = existing_corpus if existing_corpus else "openalex_pdf"
    has_sd = bool((existing_row or {}).get("has_source_data")) or doi.startswith(SOURCE_DATA_DOI_PREFIXES)

    score = compute_priority_score(
        citations=citations,
        year=year,
        flagship=tier,
        is_blast_radius=is_blast,
        cohort=cohort,
    )
    grade = predict_grade(flagship=tier, citations=citations, is_blast_radius=is_blast)

    return PdfCandidate(
        work_id=wid,
        pmcid=pmcid,
        doi=doi,
        pmid=pmid,
        title=title,
        journal=journal,
        year=year,
        citations=citations,
        cohort=cohort,
        corpus_source=corpus_source,
        flagship_tier=tier,
        predicted_grade=grade,
        priority_score=score,
        has_source_data=has_sd,
        is_blast_radius=is_blast,
        existing_pmcid=existing_pmcid,
        existing_corpus_source=existing_corpus,
        source_urls=_build_source_urls(work, doi),
    )


def lookup_existing_by_dois_and_pmcids(
    conn,
    *,
    dois: Iterable[str],
    pmcids: Iterable[str] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (by_lower_doi, by_pmcid) maps of existing grade_s_candidates rows."""
    norm_dois = sorted({d.lower() for d in dois if d})
    norm_pmcids = sorted({p for p in pmcids if p})
    by_doi: dict[str, dict[str, Any]] = {}
    by_pmcid: dict[str, dict[str, Any]] = {}
    if not norm_dois and not norm_pmcids:
        return by_doi, by_pmcid

    for batch in chunks(norm_dois, 500):
        rows = conn.execute(
            """
            SELECT g.pmcid, g.pmid, g.doi, g.title, g.journal, g.year, g.citations,
                   g.corpus_source, g.scan_status, g.priority_score, g.has_source_data,
                   g.is_private,
                   (g.impact_signals ? 'openalex_pdf_gcs_uri') AS has_openalex_pdf
            FROM unnest(%s::text[]) AS q(d)
            CROSS JOIN LATERAL (
                SELECT pmcid, pmid, doi, title, journal, year, citations, corpus_source,
                       scan_status, priority_score, has_source_data, is_private, impact_signals
                FROM grade_s_candidates
                WHERE doi IS NOT NULL AND doi <> '' AND lower(doi) = q.d
                LIMIT 10
            ) g
            """,
            (batch,),
        ).fetchall()
        for row in rows:
            rec = dict(row)
            by_pmcid[rec["pmcid"]] = rec
            if rec.get("doi"):
                d_l = rec["doi"].strip().lower()
                # Prefer already-scanned or PMC rows if duplicates exist on DOI
                prev = by_doi.get(d_l)
                if prev is None or _row_exclusion_precedence(rec) > _row_exclusion_precedence(prev):
                    by_doi[d_l] = rec

    for batch in chunks(norm_pmcids, 500):
        rows = conn.execute(
            """
            SELECT pmcid, pmid, doi, title, journal, year, citations, corpus_source,
                   scan_status, priority_score, has_source_data, is_private,
                   (impact_signals ? 'openalex_pdf_gcs_uri') AS has_openalex_pdf
            FROM grade_s_candidates
            WHERE pmcid = ANY(%s)
            """,
            (batch,),
        ).fetchall()
        for row in rows:
            rec = dict(row)
            by_pmcid[rec["pmcid"]] = rec
            if rec.get("doi"):
                d_l = rec["doi"].strip().lower()
                prev = by_doi.get(d_l)
                if prev is None or _row_exclusion_precedence(rec) > _row_exclusion_precedence(prev):
                    by_doi[d_l] = rec

    return by_doi, by_pmcid


def _row_exclusion_precedence(row: dict[str, Any]) -> int:
    if row.get("is_private"):
        return 5
    if row.get("scan_status") in SCANNED_STATUSES:
        return 4
    if row.get("has_openalex_pdf"):
        return 3
    if str(row.get("pmcid") or "").startswith("PMC") or row.get("corpus_source") in PMC_CORPUS_SOURCES:
        return 2
    return 1


def should_skip_existing_row(row: dict[str, Any] | None) -> str | None:
    if not row:
        return None
    if row.get("is_private"):
        return "private_row"
    if row.get("scan_status") in SCANNED_STATUSES:
        return "already_scanned"
    if row.get("has_openalex_pdf"):
        return "already_has_openalex_pdf"
    if str(row.get("pmcid") or "").startswith("PMC") or row.get("corpus_source") in PMC_CORPUS_SOURCES:
        return "already_in_pmc"
    return None


def build_landmarks_query_specs(
    *,
    min_citations: int,
    min_year: int = 0,
    landmark_spec: str = "all",
) -> list[dict[str, str]]:
    cite_gt = max(0, int(min_citations) - 1)
    domains = "|".join(LANDMARK_DOMAIN_IDS)
    fields = "|".join(LANDMARK_PHYSICAL_FIELD_IDS)
    issns = "|".join(BREAKING_FLAGSHIP_ISSNS)
    year_clause = f",publication_year:>{int(min_year) - 1}" if int(min_year or 0) > 0 else ""
    base = "has_content.pdf:true,locations.source.type:journal,type:article,has_pmcid:false"
    all_specs = [
        {
            "name": "landmarks_bio_health",
            "filter": f"{base}{year_clause},primary_topic.domain.id:{domains},cited_by_count:>{cite_gt}",
            "sort": "cited_by_count:desc",
        },
        {
            "name": "landmarks_materials_energy",
            "filter": f"{base}{year_clause},primary_topic.field.id:{fields},cited_by_count:>{cite_gt}",
            "sort": "cited_by_count:desc",
        },
        {
            "name": "landmarks_recent_flagships",
            "filter": f"{base},primary_location.source.issn:{issns},publication_year:>2021,cited_by_count:>49",
            "sort": "cited_by_count:desc",
        },
    ]
    if landmark_spec == "all":
        return all_specs
    target = f"landmarks_{landmark_spec}"
    return [s for s in all_specs if s["name"] == target]


def build_breaking_flagships_query_spec(*, days: int) -> dict[str, str]:
    cutoff = (datetime.now(timezone.utc).date() - timedelta(days=max(1, int(days)))).isoformat()
    issns = "|".join(BREAKING_FLAGSHIP_ISSNS)
    return {
        "name": f"breaking_flagships_{days}d",
        "filter": (
            f"has_content.pdf:true,locations.source.type:journal,type:article,"
            f"has_pmcid:false,primary_location.source.issn:{issns},"
            f"from_publication_date:{cutoff}"
        ),
        "sort": "publication_date:desc",
    }


def discover_cursor_cohort(
    client: OpenAlexClient,
    conn,
    *,
    cohort: str,
    specs: list[dict[str, str]],
    limit: int,
) -> tuple[list[PdfCandidate], dict[str, Any]]:
    candidates: dict[str, PdfCandidate] = {}
    stats: Counter[str] = Counter()
    meta_counts: dict[str, int] = {}
    per_page = min(200, max(50, limit * 3)) if limit > 0 else 200

    for spec in specs:
        if limit > 0 and len(candidates) >= limit:
            break
        cursor: str | None = "*"
        while cursor:
            if limit > 0 and len(candidates) >= limit:
                break
            page = client.get_metadata(
                "works",
                {
                    "filter": spec["filter"],
                    "sort": spec["sort"],
                    "per-page": per_page,
                    "cursor": cursor,
                    "select": OPENALEX_WORK_SELECT,
                },
            )
            stats["pages_fetched"] += 1
            meta = page.get("meta") or {}
            if cursor == "*":
                meta_counts[spec["name"]] = int(meta.get("count") or 0)
            results = page.get("results") or []
            if not results:
                break

            page_dois: list[str] = []
            page_pmcids: list[str] = []
            for work in results:
                ids = work.get("ids") or {}
                if d := normalize_doi(work.get("doi") or ids.get("doi")):
                    page_dois.append(d)
                if p := normalize_pmcid(ids.get("pmcid")):
                    page_pmcids.append(p)

            by_doi, by_pmcid = (
                lookup_existing_by_dois_and_pmcids(conn, dois=page_dois, pmcids=page_pmcids)
                if conn is not None
                else ({}, {})
            )

            for work in results:
                if limit > 0 and len(candidates) >= limit:
                    break
                stats["works_inspected"] += 1
                if not work_has_pdf(work):
                    stats["skipped_no_pdf"] += 1
                    continue
                ids = work.get("ids") or {}
                doi = normalize_doi(work.get("doi") or ids.get("doi"))
                if not doi:
                    stats["skipped_no_doi"] += 1
                    continue
                oa_pmcid = normalize_pmcid(ids.get("pmcid"))
                if oa_pmcid:
                    stats["skipped_has_pmcid"] += 1
                    continue
                existing = by_doi.get(doi) or (by_pmcid.get(oa_pmcid) if oa_pmcid else None)
                skip_reason = should_skip_existing_row(existing)
                if skip_reason:
                    stats[f"skipped_{skip_reason}"] += 1
                    continue
                cand = work_to_candidate(work, cohort=cohort, existing_row=existing)
                if cand is None:
                    stats["skipped_non_research"] += 1
                    continue
                if cand.doi not in candidates:
                    candidates[cand.doi] = cand
                    stats["eligible"] += 1

            nxt = meta.get("next_cursor")
            cursor = nxt if (nxt and nxt != cursor) else None

    ranked = sorted(
        candidates.values(),
        key=lambda c: (-c.priority_score, -c.citations, c.pmcid),
    )
    if limit > 0:
        ranked = ranked[:limit]
    return ranked, {
        "cohort": cohort,
        "meta_counts": meta_counts,
        **dict(stats),
    }


def discover_blast_radius_cohort(
    client: OpenAlexClient,
    conn,
    *,
    limit: int,
) -> tuple[list[PdfCandidate], dict[str, Any]]:
    if conn is None:
        raise RuntimeError("Database connection is required for --cohort blast_radius")
    # Fetch candidate rows ordered by citations DESC. When --limit is specified,
    # inspect enough DB rows to check live OpenAlex PDF availability without scanning the whole table.
    row_limit = max(limit * 4, DOI_BATCH_SIZE) if limit > 0 else 50000
    rows = conn.execute(
        """
        SELECT pmcid, pmid, doi, title, journal, year, citations, corpus_source,
               scan_status, priority_score, has_source_data, is_private,
               (impact_signals ? 'openalex_pdf_gcs_uri') AS has_openalex_pdf
        FROM grade_s_candidates
        WHERE NOT is_private
          AND corpus_source = 'blast_radius_non_pmc'
          AND doi IS NOT NULL
          AND TRIM(doi) <> ''
          AND NOT (impact_signals ? 'openalex_pdf_gcs_uri')
          AND scan_status IN ('pending', 'failed')
        ORDER BY citations DESC, priority_score DESC, pmcid
        LIMIT %s
        """,
        (row_limit,),
    ).fetchall()

    stats: Counter[str] = Counter()
    stats["db_rows_loaded"] = len(rows)
    row_by_doi: dict[str, dict[str, Any]] = {}
    ordered_dois: list[str] = []
    for row in rows:
        d = normalize_doi(row["doi"])
        if not d:
            stats["skipped_invalid_doi"] += 1
            continue
        if d not in row_by_doi:
            row_by_doi[d] = dict(row)
            ordered_dois.append(d)

    # Check if any of these DOIs also exist as already-scanned or PMC rows under another pmcid.
    by_doi_all, _ = lookup_existing_by_dois_and_pmcids(conn, dois=ordered_dois)
    query_dois: list[str] = []
    for d in ordered_dois:
        skip = should_skip_existing_row(by_doi_all.get(d))
        if skip:
            stats[f"skipped_{skip}"] += 1
            continue
        query_dois.append(d)

    candidates: dict[str, PdfCandidate] = {}
    for batch in chunks(query_dois, DOI_BATCH_SIZE):
        if limit > 0 and len(candidates) >= limit:
            break
        stats["dois_queried"] += len(batch)
        filter_val = "doi:" + "|".join(f"https://doi.org/{d}" for d in batch)
        page = client.get_metadata(
            "works",
            {
                "filter": filter_val,
                "per-page": DOI_BATCH_SIZE,
                "select": OPENALEX_WORK_SELECT,
            },
        )
        results = page.get("results") or []
        stats["openalex_matched"] += len(results)
        for work in results:
            d = normalize_doi(work.get("doi") or (work.get("ids") or {}).get("doi"))
            if not d or d not in row_by_doi:
                continue
            if not work_has_pdf(work):
                stats["no_pdf_available"] += 1
                continue
            stats["pdf_available"] += 1
            cand = work_to_candidate(
                work,
                cohort="blast_radius",
                existing_row=row_by_doi[d],
                require_research_filter=False,
            )
            if cand and cand.doi not in candidates:
                candidates[cand.doi] = cand

    ranked = sorted(
        candidates.values(),
        key=lambda c: (-c.priority_score, -c.citations, c.pmcid),
    )
    if limit > 0:
        ranked = ranked[:limit]
    queried = stats["dois_queried"]
    match_rate = round(100.0 * stats["pdf_available"] / queried, 2) if queried else 0.0
    return ranked, {
        "cohort": "blast_radius",
        "pdf_match_rate_pct": match_rate,
        **dict(stats),
    }


def load_dois_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"DOIs file not found: {path}")
    dois: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        d = normalize_doi(line.split()[0])
        if d and d not in seen:
            seen.add(d)
            dois.append(d)
    return dois


def discover_dois_cohort(
    client: OpenAlexClient,
    conn,
    *,
    dois: list[str],
    limit: int,
) -> tuple[list[PdfCandidate], dict[str, Any]]:
    stats: Counter[str] = Counter()
    stats["input_dois"] = len(dois)
    by_doi, _ = (
        lookup_existing_by_dois_and_pmcids(conn, dois=dois)
        if conn is not None
        else ({}, {})
    )
    query_dois: list[str] = []
    for d in dois:
        skip = should_skip_existing_row(by_doi.get(d))
        if skip:
            stats[f"skipped_{skip}"] += 1
            continue
        query_dois.append(d)

    candidates: dict[str, PdfCandidate] = {}
    for batch in chunks(query_dois, DOI_BATCH_SIZE):
        if limit > 0 and len(candidates) >= limit:
            break
        stats["dois_queried"] += len(batch)
        filter_val = "doi:" + "|".join(f"https://doi.org/{d}" for d in batch)
        page = client.get_metadata(
            "works",
            {
                "filter": filter_val,
                "per-page": DOI_BATCH_SIZE,
                "select": OPENALEX_WORK_SELECT,
            },
        )
        results = page.get("results") or []
        stats["openalex_matched"] += len(results)
        for work in results:
            d = normalize_doi(work.get("doi") or (work.get("ids") or {}).get("doi"))
            if not d:
                continue
            if not work_has_pdf(work):
                stats["no_pdf_available"] += 1
                continue
            stats["pdf_available"] += 1
            cand = work_to_candidate(
                work,
                cohort="dois",
                existing_row=by_doi.get(d),
                require_research_filter=False,
            )
            if cand and cand.doi not in candidates:
                candidates[cand.doi] = cand

    ranked = sorted(
        candidates.values(),
        key=lambda c: (-c.priority_score, -c.citations, c.pmcid),
    )
    if limit > 0:
        ranked = ranked[:limit]
    queried = stats["dois_queried"]
    match_rate = round(100.0 * stats["pdf_available"] / queried, 2) if queried else 0.0
    return ranked, {
        "cohort": "dois",
        "pdf_match_rate_pct": match_rate,
        **dict(stats),
    }


# ---------------------------------------------------------------------------
# Resumable, Spend-Guarded PDF Acquisition & GCS Staging
# ---------------------------------------------------------------------------


def acquire_and_stage_pdfs(
    candidates: list[PdfCandidate],
    *,
    client: OpenAlexClient,
    storage: PdfStorage,
    manifest: ManifestCache,
    spend_guard: SpendGuard,
    concurrency: int = 8,
) -> tuple[list[PdfCandidate], dict[str, Any]]:
    """Download missing PDFs (under strict SpendGuard) and upload to GCS, reusing cached/GCS blobs for $0."""
    staged: list[PdfCandidate] = []
    stats: Counter[str] = Counter()
    errors: list[dict[str, str]] = []
    stats_lock = threading.Lock()
    now_iso = datetime.now(timezone.utc).isoformat()

    def process_one(cand: PdfCandidate) -> PdfCandidate | None:
        target_uri = storage.object_uri(cand.work_id)

        # 1. Zero-cost local manifest cache reuse
        cached = manifest.get(cand.work_id, target_uri)
        if cached is not None:
            cand.gcs_uri = target_uri
            cand.sha256 = str(cached["sha256"])
            cand.pdf_bytes = int(cached["size_bytes"])
            cand.staged_at = str(cached.get("staged_at") or now_iso)
            cand.reused_source = "manifest"
            with stats_lock:
                stats["reused_manifest"] += 1
            return cand

        # 2. Zero-cost GCS existence check before paying $0.01 to OpenAlex
        try:
            existing = storage.inspect_existing(cand.work_id)
        except Exception as exc:
            with stats_lock:
                stats["gcs_check_errors"] += 1
                errors.append({"work_id": cand.work_id, "error": f"gcs_inspect: {type(exc).__name__}"})
            return None

        if existing is not None:
            sha256, size_bytes = existing
            cand.gcs_uri = target_uri
            cand.sha256 = sha256
            cand.pdf_bytes = size_bytes
            cand.staged_at = now_iso
            cand.reused_source = "gcs"
            manifest.put(
                {
                    "work_id": cand.work_id,
                    "doi": cand.doi,
                    "pmcid": cand.existing_pmcid or cand.pmcid,
                    "gcs_uri": target_uri,
                    "sha256": sha256,
                    "size_bytes": size_bytes,
                    "staged_at": now_iso,
                    "source": "gcs_reuse",
                }
            )
            with stats_lock:
                stats["reused_gcs"] += 1
            return cand

        # 3. Paid OpenAlex PDF download — strictly gated by SpendGuard
        allowed, reason = spend_guard.reserve_paid_download()
        if not allowed:
            with stats_lock:
                stats["stopped_by_budget"] += 1
            return None

        billed = False
        try:
            raw = client.download_pdf(cand.work_id)
            billed = True
            spend_guard.commit_paid_download()
        except Exception as exc:
            if not billed:
                spend_guard.release_unbilled_slot()
            with stats_lock:
                stats["download_errors"] += 1
                errors.append({"work_id": cand.work_id, "error": str(exc)})
            return None

        ok, err_reason = validate_pdf_bytes(raw)
        if not ok:
            with stats_lock:
                stats["invalid_pdf"] += 1
                errors.append({"work_id": cand.work_id, "error": err_reason or "invalid_pdf"})
            return None

        sha256 = hashlib.sha256(raw).hexdigest()
        try:
            uri = storage.upload_pdf(cand.work_id, raw, sha256)
        except Exception as exc:
            with stats_lock:
                stats["upload_errors"] += 1
                errors.append({"work_id": cand.work_id, "error": f"gcs_upload: {type(exc).__name__}"})
            return None

        cand.gcs_uri = uri
        cand.sha256 = sha256
        cand.pdf_bytes = len(raw)
        cand.staged_at = now_iso
        cand.reused_source = None
        manifest.put(
            {
                "work_id": cand.work_id,
                "doi": cand.doi,
                "pmcid": cand.existing_pmcid or cand.pmcid,
                "gcs_uri": uri,
                "sha256": sha256,
                "size_bytes": len(raw),
                "staged_at": now_iso,
                "source": "openalex_paid",
            }
        )
        with stats_lock:
            stats["downloaded_paid"] += 1
        return cand

    workers = max(1, int(concurrency))
    if workers == 1:
        for cand in candidates:
            res = process_one(cand)
            if res is not None:
                staged.append(res)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(process_one, c) for c in candidates]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    staged.append(res)

    staged.sort(key=lambda c: (-c.priority_score, -c.citations, c.pmcid))
    return staged, {
        **dict(stats),
        "staged_total": len(staged),
        "spend": spend_guard.snapshot(),
        "errors_sample": errors[:10],
    }


# ---------------------------------------------------------------------------
# Atomic PostgreSQL Upsert + Fresh-Connection Readback
# ---------------------------------------------------------------------------


UPSERT_SQL = """
INSERT INTO grade_s_candidates AS g (
    pmcid, pmid, doi, title, journal, year, citations,
    corpus_source, source_urls, has_source_data,
    predicted_grade, priority_score, impact_signals, scan_status
)
SELECT
    pmcid, pmid, doi, title, journal, year, citations,
    corpus_source, source_urls, has_source_data,
    predicted_grade, priority_score, impact_signals, 'pending'
FROM jsonb_to_recordset(%s) AS incoming(
    pmcid text,
    pmid text,
    doi text,
    title text,
    journal text,
    year int,
    citations int,
    corpus_source text,
    source_urls jsonb,
    has_source_data boolean,
    predicted_grade text,
    priority_score float8,
    impact_signals jsonb
)
ON CONFLICT (pmcid) DO UPDATE SET
    pmid = COALESCE(NULLIF(TRIM(g.pmid), ''), EXCLUDED.pmid),
    doi = COALESCE(NULLIF(TRIM(g.doi), ''), EXCLUDED.doi),
    title = COALESCE(NULLIF(TRIM(g.title), ''), EXCLUDED.title),
    journal = COALESCE(NULLIF(TRIM(g.journal), ''), EXCLUDED.journal),
    year = COALESCE(g.year, EXCLUDED.year),
    citations = GREATEST(COALESCE(g.citations, 0), COALESCE(EXCLUDED.citations, 0)),
    has_source_data = COALESCE(g.has_source_data, FALSE) OR COALESCE(EXCLUDED.has_source_data, FALSE),
    source_urls = CASE
        WHEN g.source_urls IS NULL OR g.source_urls = '{}'::jsonb OR g.source_urls = '[]'::jsonb
            THEN EXCLUDED.source_urls
        ELSE g.source_urls
    END,
    predicted_grade = CASE
        WHEN g.predicted_grade = 'S' OR EXCLUDED.predicted_grade = 'S' THEN 'S'
        WHEN g.predicted_grade = 'A' OR EXCLUDED.predicted_grade = 'A' THEN 'A'
        ELSE COALESCE(NULLIF(TRIM(g.predicted_grade), ''), EXCLUDED.predicted_grade)
    END,
    priority_score = GREATEST(COALESCE(g.priority_score, 0), EXCLUDED.priority_score),
    impact_signals = COALESCE(g.impact_signals, '{}'::jsonb) || EXCLUDED.impact_signals,
    scan_status = CASE
        WHEN g.scan_status IN ('failed', 'pending') THEN 'pending'
        ELSE g.scan_status
    END,
    error_message = CASE
        WHEN g.scan_status IN ('failed', 'pending') THEN NULL
        ELSE g.error_message
    END,
    claimed_at = CASE
        WHEN g.scan_status = 'failed' THEN NULL
        ELSE g.claimed_at
    END,
    batch_job_id = CASE
        WHEN g.scan_status = 'failed' THEN NULL
        ELSE g.batch_job_id
    END,
    updated_at = NOW()
WHERE NOT g.is_private
RETURNING pmcid, corpus_source, scan_status, (xmax = 0) AS inserted
"""


def upsert_candidates(
    conn,
    candidates: list[PdfCandidate],
    *,
    batch_size: int = 500,
) -> tuple[dict[str, Any], list[PdfCandidate]]:
    """Atomically upsert staged PDF candidates under pg_advisory_xact_lock(99001)."""
    staged_only = [c for c in candidates if c.gcs_uri and c.sha256]
    inserted = 0
    updated = 0
    skipped_private = 0
    status_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    written_candidates: list[PdfCandidate] = []

    for batch in chunks(staged_only, batch_size):
        if conn.info.transaction_status != 0:
            conn.commit()
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (ADVISORY_LOCK_ID,))
            batch_dois = [c.doi for c in batch if c.doi]
            batch_pmcids = [c.existing_pmcid or c.pmcid for c in batch]
            by_doi, by_pmcid = lookup_existing_by_dois_and_pmcids(
                conn, dois=batch_dois, pmcids=batch_pmcids
            )

            dedup_records: dict[str, tuple[PdfCandidate, dict[str, Any]]] = {}
            for cand in batch:
                existing = by_pmcid.get(cand.existing_pmcid or cand.pmcid) or by_doi.get(cand.doi)
                if existing is not None:
                    if existing.get("is_private"):
                        skipped_private += 1
                        continue
                    cand.existing_pmcid = existing["pmcid"]
                    cand.pmcid = existing["pmcid"]
                    cand.existing_corpus_source = existing["corpus_source"]
                rec = cand.to_db_record()
                prev = dedup_records.get(rec["pmcid"])
                if prev is None or cand.priority_score > prev[0].priority_score:
                    dedup_records[rec["pmcid"]] = (cand, rec)

            if not dedup_records:
                continue
            payload = [rec for _, rec in dedup_records.values()]
            rows = conn.execute(UPSERT_SQL, (Jsonb(payload),)).fetchall()
            returned_ids = {r["pmcid"] for r in rows}
            for row in rows:
                if row["inserted"]:
                    inserted += 1
                else:
                    updated += 1
                status_counts[row["scan_status"]] += 1
                source_counts[row["corpus_source"]] += 1
            for pmcid, (cand, _rec) in dedup_records.items():
                if pmcid in returned_ids:
                    written_candidates.append(cand)

    return (
        {
            "total": len(written_candidates),
            "inserted": inserted,
            "updated": updated,
            "skipped_private": skipped_private,
            "by_scan_status": dict(status_counts),
            "by_corpus_source": dict(source_counts),
        },
        written_candidates,
    )


def verify_upserts(candidates: list[PdfCandidate], *, connect_fn=audit_db.connect) -> None:
    """Fresh-connection readback confirming GCS URI, SHA-256, and priority_score."""
    if not candidates:
        return
    by_id = {c.existing_pmcid or c.pmcid: c for c in candidates if c.gcs_uri and c.sha256}
    if not by_id:
        return
    with connect_fn() as conn:
        conn.read_only = True
        found: dict[str, dict[str, Any]] = {}
        for batch in chunks(list(by_id.keys()), 1000):
            rows = conn.execute(
                """
                SELECT pmcid, priority_score, is_private,
                       impact_signals->>'openalex_pdf_gcs_uri' AS openalex_pdf_gcs_uri,
                       impact_signals->>'openalex_pdf_sha256' AS openalex_pdf_sha256,
                       impact_signals->>'openalex_work_id' AS openalex_work_id
                FROM grade_s_candidates
                WHERE pmcid = ANY(%s)
                """,
                (batch,),
            ).fetchall()
            for r in rows:
                found[r["pmcid"]] = dict(r)
        for pmcid, cand in by_id.items():
            row = found.get(pmcid)
            if not row:
                raise RuntimeError(f"Post-commit readback missing {pmcid}")
            if row.get("is_private"):
                raise RuntimeError(f"Post-commit readback unexpectedly matched private row {pmcid}")
            if row.get("openalex_pdf_gcs_uri") != cand.gcs_uri:
                raise RuntimeError(
                    f"Readback openalex_pdf_gcs_uri mismatch for {pmcid}: "
                    f"{row.get('openalex_pdf_gcs_uri')!r} != {cand.gcs_uri!r}"
                )
            if row.get("openalex_pdf_sha256") != cand.sha256:
                raise RuntimeError(
                    f"Readback openalex_pdf_sha256 mismatch for {pmcid}: "
                    f"{row.get('openalex_pdf_sha256')!r} != {cand.sha256!r}"
                )
            if float(row["priority_score"]) < cand.priority_score:
                raise RuntimeError(
                    f"Readback priority_score too low for {pmcid}: "
                    f"{row['priority_score']} < {cand.priority_score}"
                )


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Resumable, budget-hard-capped OpenAlex PDF harvester and GCS stager."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Download PDFs (within budget guard), upload to GCS, and upsert PostgreSQL.",
    )
    mode.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="Discover, filter, and score via OpenAlex metadata only (default; $0 PDF spend, zero DB writes).",
    )
    ap.set_defaults(apply=False)

    ap.add_argument(
        "--cohort",
        choices=("landmarks", "blast_radius", "breaking_flagships", "dois"),
        required=True,
        help="Target paper cohort to harvest.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum eligible candidates to process (0 = all).",
    )
    ap.add_argument(
        "--min-citations",
        type=int,
        default=200,
        help="Minimum citations for landmarks cohort (default: 200).",
    )
    ap.add_argument(
        "--min-year",
        type=int,
        default=0,
        help="Optional minimum publication year for landmarks cohort (0 = no lower bound).",
    )
    ap.add_argument(
        "--landmark-spec",
        choices=("all", "bio_health", "materials_energy", "recent_flagships"),
        default="all",
        help="Restrict landmarks cohort to a specific query bucket (default: all).",
    )
    ap.add_argument(
        "--days",
        type=int,
        default=30,
        help="Lookback window in days for breaking_flagships cohort (default: 30).",
    )
    ap.add_argument(
        "--dois-file",
        type=Path,
        default=None,
        help="Path to newline-delimited DOI list (required for --cohort dois).",
    )
    ap.add_argument(
        "--max-spend-usd",
        type=float,
        default=20.0,
        help="Hard per-run OpenAlex PDF spend cap in USD (default: 20.0).",
    )
    ap.add_argument(
        "--min-balance-usd",
        type=float,
        default=100.0,
        help="Minimum OpenAlex prepaid balance safety reserve in USD (default: 100.0).",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Concurrent PDF download/upload workers (default: 8).",
    )
    ap.add_argument(
        "--gcs-bucket",
        type=str,
        default=audit_db.get_env("GCS_CORPUS_BUCKET") or DEFAULT_GCS_BUCKET,
        help="Target GCS bucket for openalex_pdfs/{work_id}.pdf.",
    )
    ap.add_argument(
        "--manifest-file",
        type=Path,
        default=DEFAULT_MANIFEST_FILE,
        help=f"Resumable local JSONL manifest cache (default: {DEFAULT_MANIFEST_FILE}).",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="PostgreSQL upsert batch size (default: 500).",
    )
    ap.add_argument(
        "--no-db",
        action="store_true",
        help="Skip read-only DB dedup during --dry-run (not allowed with --apply or --cohort blast_radius).",
    )
    ap.add_argument("--json", action="store_true", help="Print JSON summary.")

    args = ap.parse_args(argv)
    if args.limit < 0:
        ap.error("--limit must be nonnegative")
    if args.min_citations < 0:
        ap.error("--min-citations must be nonnegative")
    if args.days < 1:
        ap.error("--days must be >= 1")
    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.max_spend_usd < 0 or not math.isfinite(args.max_spend_usd):
        ap.error("--max-spend-usd must be a finite nonnegative number")
    if args.min_balance_usd < 0 or not math.isfinite(args.min_balance_usd):
        ap.error("--min-balance-usd must be a finite nonnegative number")
    if args.cohort == "dois" and not args.dois_file:
        ap.error("--dois-file is required when --cohort dois")
    if args.no_db and (args.apply or args.cohort == "blast_radius"):
        ap.error("--no-db cannot be combined with --apply or --cohort blast_radius")
    return args


def print_summary(
    candidates: list[PdfCandidate],
    discovery_stats: dict[str, Any],
    *,
    applied: bool,
    stage_stats: dict[str, Any] | None,
    db_stats: dict[str, Any] | None,
    prepaid_remaining_usd: float | None,
    elapsed: float,
    as_json: bool,
) -> None:
    scores = [c.priority_score for c in candidates]
    payload = {
        "mode": "apply" if applied else "dry_run",
        "candidates": len(candidates),
        "discovery": discovery_stats,
        "prepaid_remaining_usd": prepaid_remaining_usd,
        "priority_score": {
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
        },
        "estimated_max_pdf_cost_usd": round(len(candidates) * PDF_COST_USD, 4),
        "staging": stage_stats,
        "db_upsert": db_stats,
        "elapsed_sec": round(elapsed, 2),
        "top_candidates": [
            {
                "pmcid": c.existing_pmcid or c.pmcid,
                "work_id": c.work_id,
                "doi": c.doi,
                "year": c.year,
                "citations": c.citations,
                "journal": c.journal,
                "priority_score": c.priority_score,
                "corpus_source": c.existing_corpus_source or c.corpus_source,
                "flagship_tier": c.flagship_tier,
                "gcs_uri": c.gcs_uri,
            }
            for c in candidates[:15]
        ],
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return

    mode_label = "APPLIED" if applied else "DRY RUN"
    print(f"=== OpenAlex PDF Harvester ({mode_label} | cohort={discovery_stats['cohort']}) ===")
    print(
        f"candidates={len(candidates):,} "
        f"est_max_pdf_cost=${len(candidates) * PDF_COST_USD:.2f} "
        f"prepaid_remaining_usd={prepaid_remaining_usd if prepaid_remaining_usd is not None else 'n/a'}"
    )
    print(f"discovery={json.dumps(discovery_stats)}")
    if scores:
        print(f"priority_score: min={min(scores):.2f} max={max(scores):.2f}")
    if stage_stats:
        print(f"staging={json.dumps(stage_stats)}")
    if db_stats:
        print(f"db_upsert={json.dumps(db_stats)}")
    print("Top 10 candidates:")
    for c in candidates[:10]:
        print(
            f"  {c.priority_score:8.2f} [T{c.flagship_tier}] {c.work_id:12s} "
            f"{(c.existing_pmcid or c.pmcid)[:32]:32s} ({c.year or '----'}) "
            f"cites={c.citations:6,d} {c.journal[:26]:26s} :: {c.title[:55]}"
        )
    print(f"elapsed={elapsed:.2f}s")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()

    spend_guard = SpendGuard(
        max_spend_usd=args.max_spend_usd,
        min_balance_usd=args.min_balance_usd,
    )
    client = OpenAlexClient(spend_guard=spend_guard)

    conn = None
    try:
        if not args.no_db:
            conn = audit_db.connect()
            if not args.apply:
                conn.read_only = True

        if args.cohort == "landmarks":
            specs = build_landmarks_query_specs(
                min_citations=args.min_citations,
                min_year=args.min_year,
                landmark_spec=args.landmark_spec,
            )
            candidates, discovery_stats = discover_cursor_cohort(
                client, conn, cohort="landmarks", specs=specs, limit=args.limit
            )
        elif args.cohort == "breaking_flagships":
            spec = build_breaking_flagships_query_spec(days=args.days)
            candidates, discovery_stats = discover_cursor_cohort(
                client, conn, cohort="breaking_flagships", specs=[spec], limit=args.limit
            )
        elif args.cohort == "blast_radius":
            candidates, discovery_stats = discover_blast_radius_cohort(
                client, conn, limit=args.limit
            )
        elif args.cohort == "dois":
            dois = load_dois_file(args.dois_file)
            candidates, discovery_stats = discover_dois_cohort(
                client, conn, dois=dois, limit=args.limit
            )
        else:
            raise ValueError(f"Unsupported cohort: {args.cohort}")

        stage_stats = None
        db_stats = None
        if args.apply and candidates:
            manifest = ManifestCache(args.manifest_file)
            storage = GcsPdfStorage(args.gcs_bucket)
            staged, stage_stats = acquire_and_stage_pdfs(
                candidates,
                client=client,
                storage=storage,
                manifest=manifest,
                spend_guard=spend_guard,
                concurrency=args.concurrency,
            )
            if staged:
                db_stats, written = upsert_candidates(
                    conn, staged, batch_size=args.batch_size
                )
                verify_upserts(written)
            candidates = staged
    finally:
        if conn is not None:
            conn.close()

    print_summary(
        candidates,
        discovery_stats,
        applied=args.apply,
        stage_stats=stage_stats,
        db_stats=db_stats,
        prepaid_remaining_usd=client.last_prepaid_remaining_usd,
        elapsed=time.monotonic() - t0,
        as_json=args.json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
