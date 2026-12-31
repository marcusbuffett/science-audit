#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "psycopg[binary]>=3.2,<4",
#   "requests>=2.31,<3",
# ]
# ///
"""Seed grade_s_candidates with ClinicalTrials.gov v2 industry-sponsored trials with posted results.

Priority band is strictly [10000.0, 14999.0], positioned strictly below Top-25 Big Pharma
(15,000-25,000) and above standard PMC OA candidates. Existing higher priority_score values
(e.g. Big Pharma rows) are preserved via GREATEST(...) on conflict, and scan_status / is_private
are never overwritten.

Usage:
  uv run scripts/seed_ctgov_trials_corpus.py --dry-run --max-studies 100
  uv run scripts/seed_ctgov_trials_corpus.py --apply --max-studies 10000 --limit 5000
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gzip
import json
import logging
import math
from pathlib import Path
import re
import sys
import time
from typing import Callable

from psycopg.types.json import Jsonb
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_db import connect  # noqa: E402

LOG = logging.getLogger(__name__)

CTGOV_SEARCH_URL = "https://clinicaltrials.gov/api/v2/studies"
EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

CTGOV_FIELDS = ",".join(
    [
        "protocolSection.identificationModule",
        "protocolSection.sponsorCollaboratorsModule",
        "protocolSection.designModule",
        "protocolSection.statusModule",
        "protocolSection.referencesModule",
        "resultsSection.adverseEventsModule.eventGroups",
        "derivedSection",
    ]
)

PRIORITY_MIN = 10000.0
PRIORITY_MAX = 14999.0

NCT_RE = re.compile(r"^NCT\d{8}$")
PMCID_RE = re.compile(r"^PMC\d+$")
PMID_RE = re.compile(r"^\d+$")

# Priority order when a study links the same PMID under multiple reference types.
REF_TYPE_PRIORITY = {
    "RESULT": 3,
    "DERIVED": 2,
    "EPMC_ACCESSION": 1,
}

_EXCLUDED_EPMC_PUBTYPE_RX = re.compile(
    r"\b(?:review|systematic review|meta-analysis|editorial|comment|letter|"
    r"erratum|corrigendum|retraction|retracted publication|published erratum|"
    r"case reports?|protocol|preprint|news|biography|interview)\b",
    re.IGNORECASE,
)
_CLINICAL_TRIAL_PUBTYPE_RX = re.compile(
    r"\b(?:randomized controlled trial|clinical trial|controlled clinical trial|"
    r"multicenter study|research-article)\b",
    re.IGNORECASE,
)
_EXCLUDED_EPMC_TITLE_RX = re.compile(
    r"\b(?:protocol|meta[- ]?analysis|systematic review|editorial|commentary|"
    r"erratum|corrigendum|correction|retraction|review of|update on)\b",
    re.IGNORECASE,
)

# Normalized major clinical & flagship venues (MEDLINE abbreviations + full titles).
_RAW_FLAGSHIP_VENUES = {
    "n engl j med",
    "new england journal of medicine",
    "nejm",
    "lancet",
    "lancet oncol",
    "lancet oncology",
    "lancet neurol",
    "lancet neurology",
    "lancet infect dis",
    "lancet infectious diseases",
    "lancet respir med",
    "lancet respiratory medicine",
    "lancet diabetes endocrinol",
    "lancet diabetes endocrinology",
    "lancet gastroenterol hepatol",
    "lancet gastroenterology hepatology",
    "lancet psychiatry",
    "lancet haematol",
    "lancet haematology",
    "lancet hiv",
    "lancet child adolesc health",
    "lancet public health",
    "lancet glob health",
    "jama",
    "jama oncol",
    "jama oncology",
    "jama intern med",
    "jama internal medicine",
    "jama cardiol",
    "jama cardiology",
    "jama neurol",
    "jama neurology",
    "jama surg",
    "jama surgery",
    "jama pediatr",
    "jama pediatrics",
    "jama psychiatry",
    "jama netw open",
    "bmj",
    "british medical journal",
    "ann intern med",
    "annals of internal medicine",
    "nat med",
    "nature medicine",
    "nature",
    "science",
    "sci transl med",
    "science translational medicine",
    "cell",
    "med",
    "j clin oncol",
    "journal of clinical oncology",
    "ann oncol",
    "annals of oncology",
    "blood",
    "circulation",
    "eur heart j",
    "european heart journal",
    "j am coll cardiol",
    "journal of the american college of cardiology",
    "gastroenterology",
    "hepatology",
    "gut",
    "diabetes care",
    "am j respir crit care med",
    "j am soc nephrol",
    "kidney int",
    "ann rheum dis",
    "ann neurol",
    "brain",
    "clin infect dis",
    "j clin invest",
    "cancer discov",
    "cancer cell",
}


def normalize_journal_name(journal: str | None) -> str:
    if not journal:
        return ""
    norm = re.sub(r"[^a-z0-9\s]", " ", journal.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if norm.startswith("the "):
        norm = norm[4:].strip()
    return norm


FLAGSHIP_CLINICAL_VENUES = {normalize_journal_name(v) for v in _RAW_FLAGSHIP_VENUES}


def is_flagship_clinical_venue(journal: str | None) -> bool:
    norm = normalize_journal_name(journal)
    if not norm:
        return False
    return norm in FLAGSHIP_CLINICAL_VENUES


def _recent_year_bonus(year: int | None) -> float:
    if not year:
        return 0.0
    if year >= 2024:
        return 150.0
    if year >= 2022:
        return 100.0
    if year >= 2020:
        return 50.0
    return 0.0


def compute_priority_score(
    *,
    phases: list[str] | set[str] | tuple[str, ...] = (),
    journal: str | None = None,
    enrollment: int | None = None,
    has_result_ref: bool = False,
    citations: int = 0,
    year: int | None = None,
) -> float:
    """Compute deterministic priority score strictly inside [10000.0, 14999.0]."""
    score = PRIORITY_MIN
    norm_phases = {str(p).upper().strip() for p in phases if p}
    if "PHASE3" in norm_phases or "PHASE4" in norm_phases:
        score += 1500.0
    if is_flagship_clinical_venue(journal):
        score += 1200.0
    enroll = max(0, int(enrollment or 0))
    if enroll >= 300:
        score += 800.0
    elif enroll >= 100:
        score += 400.0
    if has_result_ref:
        score += 700.0
    cites = max(0, int(citations or 0))
    tail_bonus = min(799.0, 180.0 * math.log10(1.0 + cites) + _recent_year_bonus(year))
    score += tail_bonus
    return round(min(PRIORITY_MAX, max(PRIORITY_MIN, score)), 4)


def predict_grade(
    *,
    priority_score: float,
    phases: list[str] | set[str] = (),
    journal: str | None = None,
    citations: int = 0,
) -> str:
    norm_phases = {str(p).upper().strip() for p in phases if p}
    if (
        is_flagship_clinical_venue(journal)
        or "PHASE3" in norm_phases
        or "PHASE4" in norm_phases
        or citations >= 100
        or priority_score >= 12000.0
    ):
        return "S"
    return "A"


def _parse_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if s.isdigit():
        return int(s)
    return None


@dataclass
class StudyRecord:
    nct_id: str
    brief_title: str = ""
    sponsor_name: str = ""
    sponsor_class: str = ""
    study_type: str = ""
    phases: list[str] = field(default_factory=list)
    enrollment: int = 0
    enrollment_type: str = ""
    overall_status: str = ""
    primary_completion_date: str = ""
    references: dict[str, str] = field(default_factory=dict)  # pmid -> RESULT | DERIVED
    deaths_affected: int | None = None
    deaths_at_risk: int | None = None
    serious_affected: int | None = None
    serious_at_risk: int | None = None
    other_affected: int | None = None
    event_group_count: int = 0


def parse_ctgov_study(study: dict) -> StudyRecord | None:
    """Extract normalized protocol, reference (RESULT/DERIVED only), and SAE/death totals."""
    if not isinstance(study, dict):
        return None
    proto = study.get("protocolSection") or {}
    ident = proto.get("identificationModule") or {}
    nct_id = str(ident.get("nctId") or "").upper().strip()
    if not NCT_RE.fullmatch(nct_id):
        return None

    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}
    lead_sponsor = sponsor_mod.get("leadSponsor") or {}
    sponsor_name = str(lead_sponsor.get("name") or "").strip()
    sponsor_class = str(lead_sponsor.get("class") or "").upper().strip()

    design = proto.get("designModule") or {}
    study_type = str(design.get("studyType") or "").upper().strip()
    phases = [str(p).upper().strip() for p in (design.get("phases") or []) if p]
    enroll_info = design.get("enrollmentInfo") or {}
    enrollment = _parse_int(enroll_info.get("count")) or 0
    enrollment_type = str(enroll_info.get("type") or "").upper().strip()

    status_mod = proto.get("statusModule") or {}
    overall_status = str(status_mod.get("overallStatus") or "").upper().strip()
    pcomp = str((status_mod.get("primaryCompletionDateStruct") or {}).get("date") or "").strip()

    # Prioritize RESULT over DERIVED; strictly exclude BACKGROUND references.
    refs: dict[str, str] = {}
    for ref in (proto.get("referencesModule") or {}).get("references") or []:
        if not isinstance(ref, dict):
            continue
        rtype = str(ref.get("type") or "").upper().strip()
        if rtype not in ("RESULT", "DERIVED"):
            continue
        pmid = str(ref.get("pmid") or "").strip()
        if not PMID_RE.fullmatch(pmid):
            continue
        prev = refs.get(pmid)
        if prev is None or REF_TYPE_PRIORITY[rtype] > REF_TYPE_PRIORITY[prev]:
            refs[pmid] = rtype

    # Parse adverseEventsModule eventGroups summary counts when present.
    ae = (study.get("resultsSection") or {}).get("adverseEventsModule") or {}
    event_groups = ae.get("eventGroups") or []
    deaths_vals: list[int] = []
    deaths_risk: list[int] = []
    serious_vals: list[int] = []
    serious_risk: list[int] = []
    other_vals: list[int] = []
    for grp in event_groups:
        if not isinstance(grp, dict):
            continue
        da = _parse_int(grp.get("deathsNumAffected"))
        dr = _parse_int(grp.get("deathsNumAtRisk"))
        sa = _parse_int(grp.get("seriousNumAffected"))
        sr = _parse_int(grp.get("seriousNumAtRisk"))
        oa = _parse_int(grp.get("otherNumAffected"))
        if da is not None:
            deaths_vals.append(da)
        if dr is not None:
            deaths_risk.append(dr)
        if sa is not None:
            serious_vals.append(sa)
        if sr is not None:
            serious_risk.append(sr)
        if oa is not None:
            other_vals.append(oa)

    return StudyRecord(
        nct_id=nct_id,
        brief_title=str(ident.get("briefTitle") or "").strip(),
        sponsor_name=sponsor_name,
        sponsor_class=sponsor_class,
        study_type=study_type,
        phases=phases,
        enrollment=enrollment,
        enrollment_type=enrollment_type,
        overall_status=overall_status,
        primary_completion_date=pcomp,
        references=refs,
        deaths_affected=sum(deaths_vals) if deaths_vals else None,
        deaths_at_risk=sum(deaths_risk) if deaths_risk else None,
        serious_affected=sum(serious_vals) if serious_vals else None,
        serious_at_risk=sum(serious_risk) if serious_risk else None,
        other_affected=sum(other_vals) if other_vals else None,
        event_group_count=len(event_groups),
    )


class PoliteHTTPClient:
    """Paced requests wrapper with exponential backoff for CT.gov and Europe PMC."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        min_interval: float = 0.25,
        timeout: float = 30.0,
        max_attempts: int = 5,
    ) -> None:
        self.session = session or requests.Session()
        self.session.headers.setdefault(
            "User-Agent",
            "AuditScienceForensics/2.0 (+https://audit.science; ctgov-seeder)",
        )
        self.min_interval = max(0.0, float(min_interval))
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self._last_req: dict[str, float] = {}

    def _pace(self, host: str) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        last = self._last_req.get(host, 0.0)
        wait = last + self.min_interval - now
        if wait > 0:
            time.sleep(wait)
        self._last_req[host] = time.monotonic()

    def get_json(self, url: str, *, host: str, params: dict) -> dict:
        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            self._pace(host)
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_attempts - 1:
                    ra = resp.headers.get("Retry-After", "")
                    delay = max(1.5 * (2**attempt), float(ra) if ra.isdigit() else 0.0)
                    time.sleep(min(delay, 30.0))
                    continue
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt == self.max_attempts - 1:
                    break
                time.sleep(min(1.5 * (2**attempt), 20.0))
        raise RuntimeError(f"GET {url} failed after {self.max_attempts} attempts: {last_exc}")


def _load_cached_studies(cache_path: Path) -> list[dict] | None:
    if not cache_path.is_file():
        return None
    if cache_path.name.endswith(".gz"):
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            raw = fh.read()
    else:
        raw = cache_path.read_text(encoding="utf-8")
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.startswith("["):
        data = json.loads(stripped)
        return data if isinstance(data, list) else None
    return [json.loads(line) for line in stripped.splitlines() if line.strip()]


def _save_cached_studies(cache_path: Path, studies: list[dict]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    if cache_path.name.endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as fh:
            for s in studies:
                fh.write(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n")
    elif cache_path.suffix == ".json":
        tmp.write_text(json.dumps(studies, ensure_ascii=False), encoding="utf-8")
    else:
        with tmp.open("w", encoding="utf-8") as fh:
            for s in studies:
                fh.write(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(cache_path)


def build_ctgov_filter(*, include_non_industry: bool = False) -> str:
    if include_non_industry:
        return "AREA[HasResults]true"
    return "AREA[HasResults]true AND AREA[LeadSponsorClass]INDUSTRY"


def fetch_ctgov_studies(
    *,
    include_non_industry: bool = False,
    max_studies: int | None = None,
    page_size: int = 100,
    cache_file: Path | str | None = None,
    refresh_cache: bool = False,
    http_client: PoliteHTTPClient | None = None,
    fetch_page: Callable[[dict], dict] | None = None,
) -> list[dict]:
    """Fetch posted-results CT.gov v2 studies using pageToken cursor pagination."""
    cache_path = Path(cache_file) if cache_file else None
    if cache_path is not None and not refresh_cache:
        cached = _load_cached_studies(cache_path)
        if cached is not None:
            return cached[:max_studies] if max_studies is not None else cached

    client = http_client or PoliteHTTPClient()
    filter_expr = build_ctgov_filter(include_non_industry=include_non_industry)
    effective_page_size = max(1, min(1000, int(page_size)))
    if max_studies is not None:
        effective_page_size = min(effective_page_size, max(1, int(max_studies)))

    studies: list[dict] = []
    seen_ncts: set[str] = set()
    page_token: str | None = None

    while True:
        params: dict[str, str | int] = {
            "filter.advanced": filter_expr,
            "pageSize": effective_page_size,
            "fields": CTGOV_FIELDS,
        }
        if page_token:
            params["pageToken"] = page_token

        if fetch_page is not None:
            data = fetch_page(params)
        else:
            data = client.get_json(CTGOV_SEARCH_URL, host="clinicaltrials.gov", params=params)

        batch = data.get("studies") or []
        if not batch:
            break

        for study in batch:
            nct = (
                ((study.get("protocolSection") or {}).get("identificationModule") or {})
                .get("nctId", "")
                .upper()
                .strip()
            )
            if nct and nct in seen_ncts:
                continue
            if nct:
                seen_ncts.add(nct)
            studies.append(study)
            if max_studies is not None and len(studies) >= max_studies:
                break

        if max_studies is not None and len(studies) >= max_studies:
            break

        next_token = data.get("nextPageToken")
        if not next_token or next_token == page_token:
            break
        page_token = next_token

    if cache_path is not None:
        _save_cached_studies(cache_path, studies)
    return studies


def _normalize_epmc_article(item: dict) -> dict | None:
    """Normalize a Europe PMC lite search result to a verified open-access PMCID record."""
    if not isinstance(item, dict):
        return None
    pmcid = str(item.get("pmcid") or "").upper().strip()
    if not PMCID_RE.fullmatch(pmcid):
        return None
    is_oa = str(item.get("isOpenAccess") or "").upper().strip() == "Y"
    if not is_oa:
        return None
    pmid = str(item.get("pmid") or "").strip()
    if pmid and not PMID_RE.fullmatch(pmid):
        pmid = ""
    doi = str(item.get("doi") or "").strip().lower() or None
    title = re.sub(r"<[^>]+>", "", str(item.get("title") or "")).strip()
    journal = str(item.get("journalTitle") or "").strip()
    if not journal:
        jinfo = (item.get("journalInfo") or {}).get("journal") or {}
        journal = str(jinfo.get("medlineAbbreviation") or jinfo.get("title") or "").strip()
    year = _parse_int(item.get("pubYear"))
    citations = _parse_int(item.get("citedByCount")) or 0
    pub_type = str(item.get("pubType") or "").strip()
    return {
        "pmcid": pmcid,
        "pmid": pmid or None,
        "doi": doi,
        "title": title,
        "journal": journal,
        "year": year,
        "citations": citations,
        "is_open_access": True,
        "in_pmc": str(item.get("inPMC") or "").upper().strip() == "Y",
        "pub_type": pub_type,
    }


def lookup_epmc_by_pmids(
    pmids: list[str],
    *,
    batch_size: int = 40,
    http_client: PoliteHTTPClient | None = None,
    fetch_epmc: Callable[[dict], dict] | None = None,
) -> dict[str, dict]:
    """Resolve PMIDs to verified Open-Access PMCID metadata via Europe PMC batched EXT_ID."""
    client = http_client or PoliteHTTPClient()
    unique_pmids = sorted({p for p in pmids if PMID_RE.fullmatch(str(p))})
    resolved: dict[str, dict] = {}

    for idx in range(0, len(unique_pmids), max(1, batch_size)):
        chunk = unique_pmids[idx : idx + max(1, batch_size)]
        expr = " OR ".join(f"EXT_ID:{p}" for p in chunk)
        params = {
            "query": f"({expr}) AND SRC:MED AND OPEN_ACCESS:y",
            "format": "json",
            "resultType": "lite",
            "pageSize": min(1000, max(100, len(chunk) * 2)),
        }
        if fetch_epmc is not None:
            data = fetch_epmc(params)
        else:
            data = client.get_json(EPMC_SEARCH_URL, host="www.ebi.ac.uk", params=params)
        for item in (data.get("resultList") or {}).get("result") or []:
            art = _normalize_epmc_article(item)
            if art and art["pmid"]:
                resolved[art["pmid"]] = art
    return resolved


def lookup_epmc_by_nct(
    nct_id: str,
    *,
    http_client: PoliteHTTPClient | None = None,
    fetch_epmc: Callable[[dict], dict] | None = None,
    max_results: int = 5,
) -> list[dict]:
    """Fallback Europe PMC lookup for a trial with no RESULT/DERIVED PMIDs."""
    client = http_client or PoliteHTTPClient()
    params = {
        "query": f"ACCESSION_ID:{nct_id} AND OPEN_ACCESS:y",
        "format": "json",
        "resultType": "lite",
        "pageSize": max_results,
    }
    if fetch_epmc is not None:
        data = fetch_epmc(params)
    else:
        data = client.get_json(EPMC_SEARCH_URL, host="www.ebi.ac.uk", params=params)

    out: list[dict] = []
    for item in (data.get("resultList") or {}).get("result") or []:
        art = _normalize_epmc_article(item)
        if not art:
            continue
        pub_type = art.get("pub_type", "")
        title = art.get("title", "")
        if _EXCLUDED_EPMC_PUBTYPE_RX.search(pub_type) or _EXCLUDED_EPMC_TITLE_RX.search(title):
            continue
        if pub_type and not _CLINICAL_TRIAL_PUBTYPE_RX.search(pub_type):
            continue
        out.append(art)
    return out


def resolve_studies_to_candidates(
    studies: list[dict],
    *,
    http_client: PoliteHTTPClient | None = None,
    fetch_epmc: Callable[[dict], dict] | None = None,
    epmc_batch_size: int = 40,
    enable_nct_fallback: bool = True,
    max_nct_fallback_queries: int = 25,
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Resolve CT.gov studies to deduplicated, priority-scored PMCID candidate records."""
    parsed_studies: list[StudyRecord] = []
    for raw in studies:
        rec = parse_ctgov_study(raw)
        if rec is not None:
            parsed_studies.append(rec)

    all_pmids: list[str] = []
    studies_with_refs = 0
    for rec in parsed_studies:
        if rec.references:
            studies_with_refs += 1
            all_pmids.extend(rec.references.keys())

    client = http_client or PoliteHTTPClient()
    pmid_to_art = lookup_epmc_by_pmids(
        all_pmids,
        batch_size=epmc_batch_size,
        http_client=client,
        fetch_epmc=fetch_epmc,
    )

    # Map pmcid -> merged accumulator across all linked NCTs.
    merged: dict[str, dict] = {}
    matched_ncts: set[str] = set()

    def _accumulate(art: dict, rec: StudyRecord, ref_type: str) -> None:
        pmcid = art["pmcid"]
        matched_ncts.add(rec.nct_id)
        slot = merged.get(pmcid)
        if slot is None:
            slot = {
                "pmcid": pmcid,
                "pmid": art.get("pmid"),
                "doi": art.get("doi"),
                "title": art.get("title") or "",
                "journal": art.get("journal") or "",
                "year": art.get("year"),
                "citations": int(art.get("citations") or 0),
                "nct_ids": set(),
                "ref_types": set(),
                "phases": set(),
                "sponsors": set(),
                "sponsor_classes": set(),
                "max_enrollment": 0,
                "trials": {},
            }
            merged[pmcid] = slot
        else:
            if not slot["pmid"] and art.get("pmid"):
                slot["pmid"] = art["pmid"]
            if not slot["doi"] and art.get("doi"):
                slot["doi"] = art["doi"]
            if not slot["title"] and art.get("title"):
                slot["title"] = art["title"]
            if not slot["journal"] and art.get("journal"):
                slot["journal"] = art["journal"]
            if not slot["year"] and art.get("year"):
                slot["year"] = art["year"]
            slot["citations"] = max(slot["citations"], int(art.get("citations") or 0))

        slot["nct_ids"].add(rec.nct_id)
        slot["ref_types"].add(ref_type)
        slot["phases"].update(rec.phases)
        if rec.sponsor_name:
            slot["sponsors"].add(rec.sponsor_name)
        if rec.sponsor_class:
            slot["sponsor_classes"].add(rec.sponsor_class)
        slot["max_enrollment"] = max(slot["max_enrollment"], rec.enrollment)

        existing_trial = slot["trials"].get(rec.nct_id)
        if existing_trial is None or REF_TYPE_PRIORITY.get(ref_type, 0) > REF_TYPE_PRIORITY.get(
            existing_trial.get("ref_type", ""), 0
        ):
            trial_summary: dict = {
                "nct_id": rec.nct_id,
                "ref_type": ref_type,
                "sponsor": rec.sponsor_name,
                "sponsor_class": rec.sponsor_class,
                "phases": rec.phases,
                "enrollment": rec.enrollment,
                "status": rec.overall_status,
            }
            if rec.deaths_affected is not None:
                trial_summary["deaths_affected"] = rec.deaths_affected
            if rec.deaths_at_risk is not None:
                trial_summary["deaths_at_risk"] = rec.deaths_at_risk
            if rec.serious_affected is not None:
                trial_summary["serious_affected"] = rec.serious_affected
            if rec.serious_at_risk is not None:
                trial_summary["serious_at_risk"] = rec.serious_at_risk
            if rec.other_affected is not None:
                trial_summary["other_affected"] = rec.other_affected
            slot["trials"][rec.nct_id] = trial_summary

    for rec in parsed_studies:
        for pmid, ref_type in rec.references.items():
            art = pmid_to_art.get(pmid)
            if art is not None:
                _accumulate(art, rec, ref_type)

    # Optional targeted Europe PMC ACCESSION_ID fallback for unlinked Phase 3/4 or large trials.
    fallback_queries = 0
    if enable_nct_fallback and max_nct_fallback_queries > 0:
        unmatched = [
            rec
            for rec in parsed_studies
            if rec.nct_id not in matched_ncts and not rec.references
        ]
        unmatched.sort(
            key=lambda r: (
                "PHASE3" in r.phases or "PHASE4" in r.phases,
                r.enrollment,
                r.nct_id,
            ),
            reverse=True,
        )
        for rec in unmatched[:max_nct_fallback_queries]:
            fallback_queries += 1
            for art in lookup_epmc_by_nct(
                rec.nct_id,
                http_client=client,
                fetch_epmc=fetch_epmc,
            ):
                _accumulate(art, rec, "EPMC_ACCESSION")

    candidates: list[dict] = []
    for pmcid, slot in merged.items():
        nct_ids = sorted(slot["nct_ids"])
        phases = sorted(slot["phases"])
        ref_types = sorted(slot["ref_types"])
        has_result_ref = "RESULT" in slot["ref_types"]
        score = compute_priority_score(
            phases=phases,
            journal=slot["journal"],
            enrollment=slot["max_enrollment"],
            has_result_ref=has_result_ref,
            citations=slot["citations"],
            year=slot["year"],
        )
        grade = predict_grade(
            priority_score=score,
            phases=phases,
            journal=slot["journal"],
            citations=slot["citations"],
        )
        trial_list = [slot["trials"][nct] for nct in nct_ids]
        deaths_vals = [t["deaths_affected"] for t in trial_list if "deaths_affected" in t]
        serious_vals = [t["serious_affected"] for t in trial_list if "serious_affected" in t]

        ctgov_signal: dict = {
            "source": "ctgov_v2_trials_seeder",
            "nct_ids": nct_ids,
            "ref_types": ref_types,
            "has_result_ref": has_result_ref,
            "phases": phases,
            "max_enrollment": slot["max_enrollment"],
            "sponsors": sorted(slot["sponsors"])[:10],
            "sponsor_classes": sorted(slot["sponsor_classes"]),
            "flagship_venue": is_flagship_clinical_venue(slot["journal"]),
            "trials": trial_list[:10],
        }
        if deaths_vals:
            ctgov_signal["max_deaths_affected"] = max(deaths_vals)
        if serious_vals:
            ctgov_signal["max_serious_affected"] = max(serious_vals)

        candidates.append(
            {
                "pmcid": pmcid,
                "pmid": slot["pmid"],
                "doi": slot["doi"],
                "title": slot["title"][:1000],
                "journal": slot["journal"][:300],
                "year": slot["year"],
                "citations": slot["citations"],
                "corpus_source": "pmc_oa",
                "source_urls": {
                    "pmc": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                    "ctgov": f"https://clinicaltrials.gov/study/{nct_ids[0]}",
                },
                "citing_ncts": nct_ids,
                "predicted_grade": grade,
                "priority_score": score,
                "impact_signals": {"ctgov": ctgov_signal},
            }
        )

    candidates.sort(key=lambda c: (-c["priority_score"], -c["citations"], c["pmcid"]))
    total_before_limit = len(candidates)
    if limit is not None and limit >= 0:
        candidates = candidates[:limit]

    stats = {
        "studies_fetched": len(studies),
        "studies_parsed": len(parsed_studies),
        "studies_with_result_or_derived_refs": studies_with_refs,
        "unique_pmids_extracted": len(set(all_pmids)),
        "pmids_resolved_oa": len(pmid_to_art),
        "nct_fallback_queries": fallback_queries,
        "candidates_before_limit": total_before_limit,
        "candidates_selected": len(candidates),
    }
    return candidates, stats


UPSERT_SQL = """
INSERT INTO grade_s_candidates (
    pmcid,
    pmid,
    doi,
    title,
    journal,
    year,
    citations,
    corpus_source,
    source_urls,
    citing_ncts,
    predicted_grade,
    priority_score,
    impact_signals
)
VALUES (
    %(pmcid)s,
    %(pmid)s,
    %(doi)s,
    %(title)s,
    %(journal)s,
    %(year)s,
    %(citations)s,
    %(corpus_source)s,
    %(source_urls)s,
    %(citing_ncts)s,
    %(predicted_grade)s,
    %(priority_score)s,
    %(impact_signals)s
)
ON CONFLICT (pmcid) DO UPDATE SET
    priority_score = GREATEST(
        COALESCE(grade_s_candidates.priority_score, 0),
        EXCLUDED.priority_score
    ),
    citing_ncts = COALESCE(
        (
            SELECT jsonb_agg(DISTINCT val ORDER BY val)
            FROM (
                SELECT jsonb_array_elements_text(
                    CASE
                        WHEN jsonb_typeof(grade_s_candidates.citing_ncts) = 'array'
                        THEN grade_s_candidates.citing_ncts
                        ELSE '[]'::jsonb
                    END
                ) AS val
                UNION
                SELECT jsonb_array_elements_text(EXCLUDED.citing_ncts) AS val
            ) merged_ncts
            WHERE val IS NOT NULL AND val <> ''
        ),
        '[]'::jsonb
    ),
    impact_signals = COALESCE(grade_s_candidates.impact_signals, '{}'::jsonb)
        || EXCLUDED.impact_signals,
    pmid = COALESCE(NULLIF(grade_s_candidates.pmid, ''), EXCLUDED.pmid),
    doi = COALESCE(NULLIF(grade_s_candidates.doi, ''), EXCLUDED.doi),
    title = COALESCE(NULLIF(grade_s_candidates.title, ''), EXCLUDED.title),
    journal = COALESCE(NULLIF(grade_s_candidates.journal, ''), EXCLUDED.journal),
    year = COALESCE(grade_s_candidates.year, EXCLUDED.year),
    citations = GREATEST(COALESCE(grade_s_candidates.citations, 0), EXCLUDED.citations),
    predicted_grade = CASE
        WHEN grade_s_candidates.predicted_grade = 'S' OR EXCLUDED.predicted_grade = 'S' THEN 'S'
        WHEN grade_s_candidates.predicted_grade = 'A' OR EXCLUDED.predicted_grade = 'A' THEN 'A'
        ELSE EXCLUDED.predicted_grade
    END,
    source_urls = EXCLUDED.source_urls
        || COALESCE(grade_s_candidates.source_urls, '{}'::jsonb),
    updated_at = NOW()
RETURNING (xmax = 0) AS inserted
"""


def upsert_candidates(
    candidates: list[dict],
    *,
    conn=None,
    batch_size: int = 500,
) -> dict[str, int]:
    """Atomically upsert candidates into grade_s_candidates without touching scan_status/is_private."""
    if not candidates:
        return {"processed": 0, "inserted": 0, "updated": 0}

    def _run(db) -> dict[str, int]:
        inserted = 0
        updated = 0
        with db.transaction():
            db.execute("SELECT pg_advisory_xact_lock(99001)")
            for start in range(0, len(candidates), max(1, batch_size)):
                chunk = candidates[start : start + max(1, batch_size)]
                for item in chunk:
                    score = float(item["priority_score"])
                    if not (PRIORITY_MIN <= score <= PRIORITY_MAX):
                        raise ValueError(
                            f"priority_score {score} out of [{PRIORITY_MIN}, {PRIORITY_MAX}] for {item['pmcid']}"
                        )
                    row = db.execute(
                        UPSERT_SQL,
                        {
                            "pmcid": item["pmcid"],
                            "pmid": item.get("pmid"),
                            "doi": item.get("doi"),
                            "title": item.get("title") or "",
                            "journal": item.get("journal") or "",
                            "year": item.get("year"),
                            "citations": int(item.get("citations") or 0),
                            "corpus_source": "pmc_oa",
                            "source_urls": Jsonb(item.get("source_urls") or {}),
                            "citing_ncts": Jsonb(item.get("citing_ncts") or []),
                            "predicted_grade": item.get("predicted_grade") or "A",
                            "priority_score": score,
                            "impact_signals": Jsonb(item.get("impact_signals") or {}),
                        },
                    ).fetchone()
                    is_inserted = row["inserted"] if isinstance(row, dict) else bool(row[0])
                    if is_inserted:
                        inserted += 1
                    else:
                        updated += 1
        return {"processed": len(candidates), "inserted": inserted, "updated": updated}

    if conn is not None:
        return _run(conn)
    with connect() as db:
        return _run(db)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Seed grade_s_candidates from ClinicalTrials.gov v2 posted-results trials "
            "(priority band 10,000-14,999, strictly below Top-25 Big Pharma)."
        )
    )
    ap.add_argument(
        "--include-non-industry",
        action="store_true",
        help="Include non-industry sponsors in addition to INDUSTRY sponsors.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview resolved candidates without writing to PostgreSQL (default).",
    )
    ap.add_argument(
        "--apply",
        action="store_true",
        help="Upsert resolved candidates into grade_s_candidates.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of deduplicated PMCID candidates to output/upsert.",
    )
    ap.add_argument(
        "--max-studies",
        type=int,
        default=None,
        help="Maximum number of CT.gov studies to fetch across paginated pages.",
    )
    ap.add_argument(
        "--page-size",
        type=int,
        default=100,
        help="ClinicalTrials.gov v2 API pageSize (default: 100).",
    )
    ap.add_argument(
        "--cache-file",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL/JSONL.GZ cache path for fetched CT.gov studies.",
    )
    ap.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore existing --cache-file and re-fetch fresh studies from CT.gov v2.",
    )
    ap.add_argument(
        "--no-nct-fallback",
        action="store_true",
        help="Disable Europe PMC ACCESSION_ID fallback for studies without RESULT/DERIVED PMIDs.",
    )
    ap.add_argument(
        "--max-nct-fallback",
        type=int,
        default=25,
        help="Maximum Europe PMC ACCESSION_ID fallback queries for unlinked studies (default: 25).",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON summary.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    do_apply = bool(args.apply) and not bool(args.dry_run)

    t0 = time.monotonic()
    client = PoliteHTTPClient()
    studies = fetch_ctgov_studies(
        include_non_industry=args.include_non_industry,
        max_studies=args.max_studies,
        page_size=args.page_size,
        cache_file=args.cache_file,
        refresh_cache=args.refresh_cache,
        http_client=client,
    )
    candidates, stats = resolve_studies_to_candidates(
        studies,
        http_client=client,
        enable_nct_fallback=not args.no_nct_fallback,
        max_nct_fallback_queries=args.max_nct_fallback,
        limit=args.limit,
    )

    db_result = None
    if do_apply:
        db_result = upsert_candidates(candidates)

    elapsed = round(time.monotonic() - t0, 2)
    payload = {
        "mode": "apply" if do_apply else "dry_run",
        "filter": build_ctgov_filter(include_non_industry=args.include_non_industry),
        "elapsed_sec": elapsed,
        "stats": stats,
        "db": db_result,
        "sample": [
            {
                "pmcid": c["pmcid"],
                "pmid": c["pmid"],
                "doi": c["doi"],
                "priority_score": c["priority_score"],
                "predicted_grade": c["predicted_grade"],
                "citations": c["citations"],
                "year": c["year"],
                "journal": c["journal"],
                "citing_ncts": c["citing_ncts"],
                "phases": c["impact_signals"]["ctgov"]["phases"],
                "max_enrollment": c["impact_signals"]["ctgov"]["max_enrollment"],
                "has_result_ref": c["impact_signals"]["ctgov"]["has_result_ref"],
            }
            for c in candidates[:15]
        ],
    }

    if args.json_output:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"[{payload['mode']}] filter={payload['filter']!r} "
            f"studies={stats['studies_fetched']} refs={stats['studies_with_result_or_derived_refs']} "
            f"pmids={stats['unique_pmids_extracted']} oa_resolved={stats['pmids_resolved_oa']} "
            f"candidates={stats['candidates_selected']} elapsed={elapsed}s"
        )
        if db_result is not None:
            print(
                f"Upsert committed: processed={db_result['processed']} "
                f"inserted={db_result['inserted']} updated={db_result['updated']}"
            )
        else:
            print("Dry run complete (pass --apply to upsert into grade_s_candidates). Top preview:")
        for row in payload["sample"][:10]:
            print(
                f"  score={row['priority_score']:.1f} [{row['predicted_grade']}] {row['pmcid']} "
                f"ncts={row['citing_ncts']} phases={row['phases']} N={row['max_enrollment']} "
                f"cites={row['citations']} ({row['year']}) {row['journal']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
