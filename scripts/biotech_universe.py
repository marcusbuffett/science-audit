#!/usr/bin/env python3
"""Private public-biotech & pharma issuer, SEC EDGAR, ClinicalTrials.gov, and literature harvester.

Links publicly traded US biotech/pharma tickers (via SEC EDGAR CIK + SIC + filings) to:
  1. ClinicalTrials.gov v2 industry-sponsored trials & posted results
  2. SEC 10-K / 20-F / 10-Q / 8-K / S-1 cited NCT IDs, DOIs, PMIDs, and quantitative claim snippets
  3. Corporate-affiliated & trial-linked scientific papers (Europe PMC + existing Audit Science DB)

All newly ingested candidates are strictly tagged `is_private = TRUE, private_scope = 'public_biotech'`
so they are excluded from all public audit.science views and public worker pools.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import requests
from psycopg.types.json import Jsonb

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.audit_db import connect

CACHE_DIR = REPO_ROOT / "data_tmp" / "biotech_cache"
SEC_UA = "AuditScienceResearch/1.0 (research@audit.science)"
BIOTECH_SICS = {"2833", "2834", "2835", "2836", "3826", "3841", "8731"}

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}"
CTGOV_API = "https://clinicaltrials.gov/api/v2/studies"
EPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# Curated starter set spanning large-cap pharma, mid-cap commercial biotech, and active clinical-stage biotech.
DEFAULT_WATCHLIST_TICKERS: tuple[str, ...] = (
    "MRNA", "BIIB", "VRTX", "ALNY", "SRPT", "SANA", "CRSP", "EDIT", "NTLA", "BEAM",
    "VKTX", "ALT", "ANVS", "ATYR", "IOVA", "DNLI", "KYMR", "ARWR", "IONS", "RARE",
    "MDGL", "RXRX", "SAVA", "REGN", "GILD", "AMGN", "BMY", "PFE", "LLY", "ABBV",
)

NCT_RX = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
DOI_RX = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
PMID_RX = re.compile(r"\bPMID\s*[:#]?\s*(\d{7,8})\b", re.IGNORECASE)
PMCID_RX = re.compile(r"\b(PMC\d{6,9})\b", re.IGNORECASE)
TAG_RX = re.compile(r"<[^>]+>")
WS_RX = re.compile(r"\s+")

LEGAL_SUFFIX_RX = re.compile(
    r",?\s*\b(?:inc\.?|incorporated|corp\.?|corporation|ltd\.?|limited|llc|plc|co\.?|company|"
    r"n\.v\.|s\.a\.|ag|se|holdings?|group|biotechnology|biotherapeutics|therapeutics|"
    r"pharmaceuticals?|pharma|biosciences?|biopharma|sciences?|medicines?|laboratories|labs?)\b\.?",
    re.IGNORECASE,
)

HIGH_IMPACT_JOURNALS = {
    "nature", "science", "cell", "n engl j med", "new england journal of medicine",
    "lancet", "the lancet", "jama", "bmj", "nature medicine", "nat med",
    "nature biotechnology", "nat biotechnol", "nature genetics", "nat genet",
    "nature communications", "nat commun", "science translational medicine",
    "sci transl med", "j clin oncol", "journal of clinical oncology",
    "ann intern med", "circulation", "lancet oncol", "lancet neurol",
    "jama oncol", "cell stem cell", "cell metabolism", "molecular cell",
    "journal of clinical investigation", "j clin invest", "pnas",
}


class RateLimiter:
    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delta = self.min_interval - (now - self._last)
        if delta > 0:
            time.sleep(delta)
        self._last = time.monotonic()


SEC_PACE = RateLimiter(0.22)     # <= ~4.5 req/sec (well below SEC 10 req/sec cap)
CTGOV_PACE = RateLimiter(0.15)
EPMC_PACE = RateLimiter(0.15)


def make_session(user_agent: str = SEC_UA) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    return s


def normalize_company_stem(name: str) -> str:
    cleaned = re.sub(r"\s*/\s*[A-Z]{2,3}/?\s*$", "", name.strip())
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    stem = LEGAL_SUFFIX_RX.sub(" ", cleaned)
    stem = WS_RX.sub(" ", stem).strip(" ,.-/")
    return stem if len(stem) >= 3 else WS_RX.sub(" ", cleaned).strip(" ,.-/")


def clean_company_for_query(name: str) -> str:
    cleaned = re.sub(r"\s*/\s*[A-Z]{2,3}/?\s*$", "", name.strip())
    cleaned = re.sub(r",?\s*\b(?:inc\.?|incorporated|corp\.?|corporation|ltd\.?|limited|llc|plc|n\.v\.|s\.a\.|ag|se)\b\.?", "", cleaned, flags=re.IGNORECASE)
    return WS_RX.sub(" ", cleaned).strip(" ,.-/")


def strip_html_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = TAG_RX.sub(" ", raw)
    raw = html.unescape(raw)
    return WS_RX.sub(" ", raw).strip()


def load_sec_company_tickers(session: requests.Session, *, refresh: bool = False) -> dict[str, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "sec_company_tickers.json"
    if not refresh and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 86400:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        SEC_PACE.wait()
        resp = session.get(SEC_TICKERS_URL, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        cache_path.write_text(json.dumps(data), encoding="utf-8")

    by_ticker: dict[str, dict[str, Any]] = {}
    for entry in data.values():
        t = str(entry.get("ticker") or "").upper().strip()
        if not t:
            continue
        by_ticker[t] = {
            "ticker": t,
            "cik": str(int(entry["cik_str"])).zfill(10),
            "title": str(entry.get("title") or "").strip(),
        }
    return by_ticker


def fetch_sec_submissions(session: requests.Session, cik: str, *, refresh: bool = False) -> dict[str, Any]:
    sub_dir = CACHE_DIR / "sec_submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    cache_path = sub_dir / f"CIK{cik}.json"
    if not refresh and cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 43200:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    SEC_PACE.wait()
    resp = session.get(SEC_SUBMISSIONS_URL.format(cik=cik), timeout=30)
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    return data


def extract_recent_filings(sub: dict[str, Any], *, max_per_form: dict[str, int] | None = None) -> list[dict[str, str]]:
    recent = (sub.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    accessions = recent.get("accessionNumber") or []
    dates = recent.get("filingDate") or []
    docs = recent.get("primaryDocument") or []
    descs = recent.get("primaryDocDescription") or []

    limits = max_per_form or {"10-K": 2, "20-F": 2, "S-1": 1, "10-Q": 2, "8-K": 4}
    counts: dict[str, int] = {}
    picked: list[dict[str, str]] = []
    cik_int = str(int(sub.get("cik") or 0))
    for i, form in enumerate(forms):
        f_norm = str(form or "").upper().strip()
        base_form = f_norm.split("/")[0]
        if base_form not in limits:
            continue
        if counts.get(base_form, 0) >= limits[base_form]:
            continue
        acc = str(accessions[i]) if i < len(accessions) else ""
        doc = str(docs[i]) if i < len(docs) else ""
        fdate = str(dates[i]) if i < len(dates) else ""
        desc = str(descs[i]) if i < len(descs) else ""
        if not acc or not doc:
            continue
        counts[base_form] = counts.get(base_form, 0) + 1
        acc_nodash = acc.replace("-", "")
        picked.append(
            {
                "form": f_norm,
                "accession": acc,
                "filing_date": fdate,
                "primary_document": doc,
                "description": desc,
                "url": SEC_ARCHIVE_URL.format(cik_int=cik_int, acc_nodash=acc_nodash, doc=doc),
            }
        )
    return picked


def sync_issuers(
    tickers: list[str],
    *,
    priority_tier: str = "priority",
    discover_sic: bool = False,
    discover_limit: int = 100,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    session = make_session()
    sec_map = load_sec_company_tickers(session, refresh=refresh)

    targets: list[tuple[str, str, str]] = []  # (ticker, cik, tier)
    seen_tickers: set[str] = set()
    for t in tickers:
        tu = t.upper().strip()
        if tu in sec_map and tu not in seen_tickers:
            targets.append((tu, sec_map[tu]["cik"], priority_tier))
            seen_tickers.add(tu)

    if discover_sic:
        # Scan SEC tickers sequentially (preferring biotech/pharma-named firms first so we hit SIC 2834/2836 fast)
        bio_kw = re.compile(
            r"\b(?:bio|pharma|therapeut|medic|genom|oncol|immun|neuro|cell|gene|rx|vax|life sci|laborator|health|diagnos)\b",
            re.IGNORECASE,
        )
        candidates = [
            entry for entry in sec_map.values()
            if entry["ticker"] not in seen_tickers and bio_kw.search(entry["title"])
        ]
        added = 0
        for entry in candidates:
            if added >= discover_limit:
                break
            targets.append((entry["ticker"], entry["cik"], "standard"))
            seen_tickers.add(entry["ticker"])
            added += 1

    synced: list[dict[str, Any]] = []
    with connect() as conn:
        for ticker, cik, tier in targets:
            try:
                sub = fetch_sec_submissions(session, cik, refresh=refresh)
            except Exception as exc:
                print(f"[warn] SEC submission fetch failed for {ticker} ({cik}): {exc}", file=sys.stderr)
                continue
            sic = str(sub.get("sic") or "").strip()
            sic_desc = str(sub.get("sicDescription") or "").strip()
            if discover_sic and tier == "standard" and sic not in BIOTECH_SICS:
                continue

            company_name = str(sub.get("name") or sec_map[ticker]["title"]).strip()
            exchanges = [e for e in (sub.get("exchanges") or []) if e]
            exchange = str(exchanges[0]) if exchanges else ""
            former_names = [
                str(fn.get("name") or "").strip()
                for fn in (sub.get("formerNames") or [])
                if fn.get("name")
            ]
            aliases = sorted({a for a in [clean_company_for_query(company_name), *former_names] if a})
            recent_filings = extract_recent_filings(sub)

            meta = {
                "entity_type": sub.get("entityType"),
                "fiscal_year_end": sub.get("fiscalYearEnd"),
                "state_of_incorporation": sub.get("stateOfIncorporation"),
                "website": sub.get("website") or "",
                "recent_filings": recent_filings,
            }

            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO public_biotech_issuers (
                        ticker, cik, company_name, exchange, sic, sic_description,
                        priority_tier, aliases, metadata_json, last_sec_sync_at, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, NOW(), NOW())
                    ON CONFLICT (ticker) DO UPDATE SET
                        cik = EXCLUDED.cik,
                        company_name = EXCLUDED.company_name,
                        exchange = COALESCE(NULLIF(EXCLUDED.exchange, ''), public_biotech_issuers.exchange),
                        sic = COALESCE(NULLIF(EXCLUDED.sic, ''), public_biotech_issuers.sic),
                        sic_description = COALESCE(NULLIF(EXCLUDED.sic_description, ''), public_biotech_issuers.sic_description),
                        priority_tier = CASE
                            WHEN public_biotech_issuers.priority_tier = 'priority' THEN 'priority'
                            ELSE EXCLUDED.priority_tier
                        END,
                        aliases = EXCLUDED.aliases,
                        metadata_json = COALESCE(public_biotech_issuers.metadata_json, '{}'::jsonb) || EXCLUDED.metadata_json,
                        last_sec_sync_at = NOW(),
                        updated_at = NOW()
                    """,
                    (
                        ticker, cik, company_name, exchange, sic, sic_desc,
                        tier, json.dumps(aliases), json.dumps(meta),
                    ),
                )
            conn.commit()
            synced.append(
                {
                    "ticker": ticker,
                    "cik": cik,
                    "company_name": company_name,
                    "exchange": exchange,
                    "sic": sic,
                    "filings": len(recent_filings),
                }
            )
    return synced


def mine_sec_filings_for_issuer(
    session: requests.Session,
    ticker: str,
    filings: list[dict[str, str]],
    *,
    max_filings: int = 3,
    max_bytes: int = 6_000_000,
) -> dict[str, Any]:
    """Download recent 10-K/20-F/S-1/8-K primary docs and extract NCTs, DOIs, PMIDs, PMCIDs, and local claim snippets."""
    nct_mentions: dict[str, list[dict[str, Any]]] = {}
    cited_dois: dict[str, dict[str, Any]] = {}
    cited_pmids: dict[str, dict[str, Any]] = {}
    cited_pmcids: dict[str, dict[str, Any]] = {}
    scanned_filings: list[str] = []

    # Prioritize 10-K / 20-F / S-1 first, then 8-K / 10-Q
    order_rank = {"10-K": 0, "20-F": 0, "S-1": 1, "8-K": 2, "10-Q": 3}
    ordered = sorted(
        filings,
        key=lambda f: (order_rank.get(f["form"].split("/")[0], 9), -(int(f["filing_date"].replace("-", "") or 0))),
    )[:max_filings]

    doc_dir = CACHE_DIR / "sec_docs" / ticker
    doc_dir.mkdir(parents=True, exist_ok=True)

    for f in ordered:
        acc = f["accession"]
        cache_file = doc_dir / f"{acc}.txt"
        text = ""
        if cache_file.exists():
            text = cache_file.read_text(encoding="utf-8", errors="replace")
        else:
            try:
                SEC_PACE.wait()
                with session.get(f["url"], stream=True, timeout=30) as resp:
                    if resp.status_code != 200:
                        continue
                    chunks = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=65536):
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= max_bytes:
                            break
                raw = b"".join(chunks).decode("utf-8", errors="replace")
                text = strip_html_text(raw)
                cache_file.write_text(text, encoding="utf-8")
            except Exception as exc:
                print(f"[warn] SEC filing download failed {ticker} {acc}: {exc}", file=sys.stderr)
                continue

        scanned_filings.append(f"{f['form']}:{acc}({f['filing_date']})")

        for m in NCT_RX.finditer(text):
            nct = m.group(0).upper()
            lo = max(0, m.start() - 320)
            hi = min(len(text), m.end() + 480)
            snippet = text[lo:hi].strip()
            lst = nct_mentions.setdefault(nct, [])
            if len(lst) < 3:
                lst.append(
                    {
                        "accession": acc,
                        "form": f["form"],
                        "filing_date": f["filing_date"],
                        "url": f["url"],
                        "snippet": snippet,
                    }
                )

        for m in DOI_RX.finditer(text):
            doi = m.group(1).rstrip(".,;)]}")
            if len(doi) > 80 or "/" not in doi:
                continue
            cited_dois.setdefault(
                doi.lower(),
                {"doi": doi, "accession": acc, "form": f["form"], "filing_date": f["filing_date"], "url": f["url"]},
            )

        for m in PMID_RX.finditer(text):
            pmid = m.group(1)
            cited_pmids.setdefault(
                pmid,
                {"pmid": pmid, "accession": acc, "form": f["form"], "filing_date": f["filing_date"], "url": f["url"]},
            )

        for m in PMCID_RX.finditer(text):
            pmcid = m.group(1).upper()
            cited_pmcids.setdefault(
                pmcid,
                {"pmcid": pmcid, "accession": acc, "form": f["form"], "filing_date": f["filing_date"], "url": f["url"]},
            )

    return {
        "scanned_filings": scanned_filings,
        "nct_mentions": nct_mentions,
        "cited_dois": cited_dois,
        "cited_pmids": cited_pmids,
        "cited_pmcids": cited_pmcids,
    }


def _sponsor_matches_company(sponsor_name: str, company_name: str, aliases: list[str]) -> bool:
    s_low = sponsor_name.lower().strip()
    if not s_low:
        return False
    stems = {normalize_company_stem(company_name).lower()}
    for a in aliases:
        st = normalize_company_stem(a).lower()
        if len(st) >= 4:
            stems.add(st)
    for st in stems:
        if len(st) >= 4 and st in s_low:
            return True
    return False


def fetch_ctgov_trials_for_issuer(
    session: requests.Session,
    company_name: str,
    aliases: list[str],
    sec_nct_ids: list[str],
    *,
    max_trials: int = 40,
) -> list[dict[str, Any]]:
    """Harvest ClinicalTrials.gov v2 studies sponsored by the issuer + any NCTs explicitly cited in SEC filings."""
    ct_dir = CACHE_DIR / "ctgov"
    ct_dir.mkdir(parents=True, exist_ok=True)
    studies_by_nct: dict[str, dict[str, Any]] = {}

    # 1. Exact NCTs explicitly cited in SEC filings
    for nct in sec_nct_ids[:30]:
        cache_p = ct_dir / f"{nct}.json"
        if cache_p.exists() and (time.time() - cache_p.stat().st_mtime) < 86400 * 3:
            studies_by_nct[nct] = json.loads(cache_p.read_text(encoding="utf-8"))
            continue
        try:
            CTGOV_PACE.wait()
            resp = session.get(f"{CTGOV_API}/{nct}", timeout=25)
            if resp.status_code == 200:
                st = resp.json()
                cache_p.write_text(json.dumps(st), encoding="utf-8")
                studies_by_nct[nct] = st
        except Exception:
            pass

    # 2. Industry-sponsored trials matching company name (prioritize with results + Phase 2/3)
    query_name = clean_company_for_query(company_name)
    for extra_params in (
        {"query.spons": query_name, "filter.advanced": "AREA[LeadSponsorClass]INDUSTRY AND AREA[HasResults]true", "pageSize": min(max_trials, 50)},
        {"query.spons": query_name, "filter.advanced": "AREA[LeadSponsorClass]INDUSTRY", "pageSize": min(max_trials, 50)},
    ):
        if len(studies_by_nct) >= max_trials:
            break
        try:
            CTGOV_PACE.wait()
            resp = session.get(CTGOV_API, params=extra_params, timeout=30)
            if resp.status_code != 200:
                continue
            for st in resp.json().get("studies") or []:
                proto = st.get("protocolSection") or {}
                nct = (proto.get("identificationModule") or {}).get("nctId")
                sponsor = ((proto.get("sponsorCollaboratorsModule") or {}).get("leadSponsor") or {}).get("name") or ""
                if not nct or nct in studies_by_nct:
                    continue
                if not _sponsor_matches_company(sponsor, company_name, aliases):
                    continue
                studies_by_nct[nct] = st
                (ct_dir / f"{nct}.json").write_text(json.dumps(st), encoding="utf-8")
                if len(studies_by_nct) >= max_trials:
                    break
        except Exception as exc:
            print(f"[warn] CT.gov search failed for {company_name}: {exc}", file=sys.stderr)

    return list(studies_by_nct.values())


def query_epmc(session: requests.Session, query: str, *, page_size: int = 25) -> list[dict[str, Any]]:
    EPMC_PACE.wait()
    url = f"{EPMC_API}?{urlencode({'query': query, 'resultType': 'core', 'format': 'json', 'pageSize': page_size, 'sort': 'CITED desc'})}"
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    return ((resp.json().get("resultList") or {}).get("result")) or []


def resolve_epmc_records(
    session: requests.Session,
    *,
    pmids: list[str],
    dois: list[str],
    pmcids: list[str],
    company_name: str,
    max_aff_papers: int = 20,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Resolve explicit PMIDs/DOIs/PMCIDs and fetch top open-access corporate-affiliated papers via Europe PMC."""
    resolved: dict[str, dict[str, Any]] = {}

    def _key_for(rec: dict[str, Any]) -> str | None:
        pmcid = (rec.get("pmcid") or "").upper().strip()
        pmid = str(rec.get("pmid") or "").strip()
        doi = (rec.get("doi") or "").strip()
        if pmcid and re.fullmatch(r"PMC\d+", pmcid):
            return pmcid
        if pmid and pmid.isdigit():
            return f"PMID{pmid}"
        if doi:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", doi)[:180]
            return f"DOI_{safe}"
        return None

    # Batch resolve PMIDs (up to 40 per query)
    clean_pmids = [p for p in dict.fromkeys(pmids) if p.isdigit()]
    for i in range(0, len(clean_pmids), 35):
        batch = clean_pmids[i : i + 35]
        q = " OR ".join(f"EXT_ID:{p}" for p in batch)
        try:
            for rec in query_epmc(session, f"({q}) AND SRC:MED", page_size=50):
                k = _key_for(rec)
                if k:
                    resolved[k] = rec
        except Exception as exc:
            print(f"[warn] EPMC PMID resolve failed: {exc}", file=sys.stderr)

    # Batch resolve PMCIDs
    clean_pmcids = [p.upper() for p in dict.fromkeys(pmcids) if re.fullmatch(r"PMC\d+", p.upper())]
    for i in range(0, len(clean_pmcids), 35):
        batch = clean_pmcids[i : i + 35]
        q = " OR ".join(f"PMCID:{p}" for p in batch)
        try:
            for rec in query_epmc(session, q, page_size=50):
                k = _key_for(rec)
                if k:
                    resolved[k] = rec
        except Exception:
            pass

    # Batch resolve DOIs
    clean_dois = list(dict.fromkeys(dois))[:25]
    for i in range(0, len(clean_dois), 10):
        batch = clean_dois[i : i + 10]
        q = " OR ".join(f'DOI:"{d}"' for d in batch)
        try:
            for rec in query_epmc(session, q, page_size=25):
                k = _key_for(rec)
                if k:
                    resolved[k] = rec
        except Exception:
            pass

    # Corporate-affiliated open-access primary research articles (high signal for source data & figures!)
    aff_records: list[dict[str, Any]] = []
    q_name = clean_company_for_query(company_name)
    if len(q_name) >= 4 and max_aff_papers > 0:
        aff_q = f'AFF:"{q_name}" AND OPEN_ACCESS:y AND NOT PUB_TYPE:"Review" AND NOT PUB_TYPE:"Erratum" AND NOT PUB_TYPE:"Published Erratum"'
        try:
            aff_records = query_epmc(session, aff_q, page_size=max_aff_papers)
            for rec in aff_records:
                k = _key_for(rec)
                if k and k not in resolved:
                    resolved[k] = rec
        except Exception as exc:
            print(f"[warn] EPMC affiliation query failed for {company_name}: {exc}", file=sys.stderr)

    return resolved, aff_records


def compute_biotech_priority(
    rec: dict[str, Any],
    *,
    is_sec_cited: bool,
    is_ctgov_result: bool,
    has_phase23: bool,
) -> tuple[str, float]:
    cites = int(rec.get("citedByCount") or 0)
    year = int(rec.get("pubYear") or 0)
    journal = (rec.get("journalTitle") or ((rec.get("journalInfo") or {}).get("journal") or {}).get("title") or "").lower()
    score = math.log1p(max(cites, 0)) * 12.0
    if is_sec_cited:
        score += 100.0
    if is_ctgov_result:
        score += 80.0
    if has_phase23:
        score += 40.0
    if journal in HIGH_IMPACT_JOURNALS:
        score += 35.0
    if year >= 2020:
        score += 20.0
    if (rec.get("pmcid") or "").upper().startswith("PMC"):
        score += 15.0
    grade = "S" if (is_sec_cited or is_ctgov_result or journal in HIGH_IMPACT_JOURNALS or cites >= 30) else "A"
    return grade, round(score, 2)


def harvest_issuer(
    session: requests.Session,
    issuer: dict[str, Any],
    *,
    max_filings: int = 3,
    max_trials: int = 35,
    max_aff_papers: int = 15,
) -> dict[str, Any]:
    ticker = issuer["ticker"]
    company_name = issuer["company_name"]
    aliases = issuer.get("aliases") or []
    meta = dict(issuer.get("metadata_json") or {})
    filings = meta.get("recent_filings") or []

    # 1. Mine SEC filings
    sec_mined = mine_sec_filings_for_issuer(session, ticker, filings, max_filings=max_filings)
    sec_ncts = sorted(sec_mined["nct_mentions"].keys())

    # 2. Harvest ClinicalTrials.gov trials
    trials = fetch_ctgov_trials_for_issuer(
        session, company_name, aliases, sec_ncts, max_trials=max_trials
    )

    lead_assets: set[str] = set(issuer.get("lead_assets") or [])
    ctgov_pmid_map: dict[str, dict[str, Any]] = {}  # pmid -> {nct_id, ref_type, phase, has_results}
    trial_summaries: list[dict[str, Any]] = []

    for st in trials:
        proto = st.get("protocolSection") or {}
        nct = (proto.get("identificationModule") or {}).get("nctId") or ""
        status_mod = proto.get("statusModule") or {}
        design_mod = proto.get("designModule") or {}
        phases = design_mod.get("phases") or []
        phase_str = "/".join(phases) if phases else ""
        has_results = bool(st.get("hasResults"))
        for iv in (proto.get("armsInterventionsModule") or {}).get("interventions") or []:
            if (iv.get("type") or "").upper() in ("DRUG", "BIOLOGICAL", "GENETIC"):
                nm = (iv.get("name") or "").strip()
                if nm and nm.lower() not in ("placebo", "saline", "standard of care", "vehicle"):
                    lead_assets.add(nm)
        for ref in (proto.get("referencesModule") or {}).get("references") or []:
            pmid = str(ref.get("pmid") or "").strip()
            rtype = str(ref.get("type") or "BACKGROUND").upper()
            if pmid.isdigit():
                prev = ctgov_pmid_map.get(pmid)
                # Prefer RESULT > DERIVED > BACKGROUND
                rank = {"RESULT": 0, "DERIVED": 1, "BACKGROUND": 2}
                if prev is None or rank.get(rtype, 9) < rank.get(prev["ref_type"], 9):
                    ctgov_pmid_map[pmid] = {
                        "nct_id": nct,
                        "ref_type": rtype,
                        "phase": phase_str,
                        "has_results": has_results,
                        "citation": (ref.get("citation") or "")[:300],
                    }
        trial_summaries.append(
            {
                "nct_id": nct,
                "status": status_mod.get("overallStatus") or "",
                "phase": phase_str,
                "has_results": has_results,
                "primary_completion": (status_mod.get("primaryCompletionDateStruct") or {}).get("date") or "",
                "why_stopped": status_mod.get("whyStopped") or "",
            }
        )

    # 3. Resolve papers via Europe PMC
    all_pmids = list(sec_mined["cited_pmids"].keys()) + list(ctgov_pmid_map.keys())
    all_dois = [v["doi"] for v in sec_mined["cited_dois"].values()]
    all_pmcids = list(sec_mined["cited_pmcids"].keys())

    resolved, aff_records = resolve_epmc_records(
        session,
        pmids=all_pmids,
        dois=all_dois,
        pmcids=all_pmcids,
        company_name=company_name,
        max_aff_papers=max_aff_papers,
    )
    aff_keys = set()
    for rec in aff_records:
        pmcid = (rec.get("pmcid") or "").upper().strip()
        pmid = str(rec.get("pmid") or "").strip()
        if pmcid and re.fullmatch(r"PMC\d+", pmcid):
            aff_keys.add(pmcid)
        elif pmid.isdigit():
            aff_keys.add(f"PMID{pmid}")

    # 4. Write links & strictly private candidates into PostgreSQL
    links_upserted = 0
    new_private_candidates = 0
    existing_public_matches = 0
    existing_findings_matched = 0

    with connect() as conn:
        with conn.cursor() as cur:
            # Batch-check existing grade_s_candidates using indexed PK (pmcid) + indexed lower(doi)
            all_keys = list(resolved.keys())
            all_lower_dois = sorted(
                {(r.get("doi") or "").strip().lower() for r in resolved.values() if (r.get("doi") or "").strip()}
            )
            existing_by_pmcid: dict[str, dict[str, Any]] = {}
            existing_by_doi: dict[str, dict[str, Any]] = {}
            if all_keys:
                cur.execute(
                    "SELECT pmcid, is_private, scan_status, lower(doi) AS ldoi FROM grade_s_candidates WHERE pmcid = ANY(%s)",
                    (all_keys,),
                )
                for r in cur.fetchall():
                    existing_by_pmcid[r["pmcid"]] = dict(r)
            if all_lower_dois:
                cur.execute(
                    """
                    SELECT pmcid, is_private, scan_status, lower(doi) AS ldoi
                    FROM grade_s_candidates
                    WHERE doi IS NOT NULL AND doi <> '' AND lower(doi) = ANY(%s)
                    """,
                    (all_lower_dois,),
                )
                for r in cur.fetchall():
                    if r["ldoi"]:
                        existing_by_doi[r["ldoi"]] = dict(r)

            # Batch-check existing confirmed findings
            candidate_ids = list({*all_keys, *(r["pmcid"] for r in existing_by_doi.values())})
            confirmed_paper_ids: set[str] = set()
            if candidate_ids:
                cur.execute(
                    "SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s) AND effective_verdict = 'confirmed'",
                    (candidate_ids,),
                )
                confirmed_paper_ids = {r["paper_id"] for r in cur.fetchall()}

            for paper_id, rec in resolved.items():
                pmcid_norm = (rec.get("pmcid") or "").upper().strip() or None
                pmid_norm = str(rec.get("pmid") or "").strip() or None
                doi_norm = (rec.get("doi") or "").strip() or None
                title = (rec.get("title") or "").strip()
                journal = (rec.get("journalTitle") or ((rec.get("journalInfo") or {}).get("journal") or {}).get("title") or "").strip()
                year = int(rec["pubYear"]) if str(rec.get("pubYear") or "").isdigit() else None
                cites = int(rec.get("citedByCount") or 0)

                existing_row = existing_by_pmcid.get(paper_id) or (
                    existing_by_doi.get(doi_norm.lower()) if doi_norm else None
                )
                canonical_paper_id = existing_row["pmcid"] if existing_row else paper_id

                # Determine all link types for this paper
                link_rows: list[tuple[str, float, str | None, str | None, dict[str, Any]]] = []
                is_sec_cited = False
                is_ctgov_result = False
                has_phase23 = False
                nct_list: list[str] = []

                if doi_norm and doi_norm.lower() in sec_mined["cited_dois"]:
                    ev = sec_mined["cited_dois"][doi_norm.lower()]
                    link_rows.append(("sec_filing_citation", 0.98, None, ev["accession"], ev))
                    is_sec_cited = True
                elif pmid_norm and pmid_norm in sec_mined["cited_pmids"]:
                    ev = sec_mined["cited_pmids"][pmid_norm]
                    link_rows.append(("sec_filing_citation", 0.98, None, ev["accession"], ev))
                    is_sec_cited = True
                elif pmcid_norm and pmcid_norm in sec_mined["cited_pmcids"]:
                    ev = sec_mined["cited_pmcids"][pmcid_norm]
                    link_rows.append(("sec_filing_citation", 0.98, None, ev["accession"], ev))
                    is_sec_cited = True

                if pmid_norm and pmid_norm in ctgov_pmid_map:
                    cev = ctgov_pmid_map[pmid_norm]
                    conf = 0.96 if cev["ref_type"] in ("RESULT", "DERIVED") else 0.78
                    link_rows.append(("ctgov_industry_sponsor", conf, cev["nct_id"], None, cev))
                    nct_list.append(cev["nct_id"])
                    if cev["ref_type"] in ("RESULT", "DERIVED"):
                        is_ctgov_result = True
                    if "2" in cev["phase"] or "3" in cev["phase"]:
                        has_phase23 = True

                if paper_id in aff_keys:
                    link_rows.append(
                        (
                            "corporate_affiliation",
                            0.90,
                            None,
                            None,
                            {"company_query": clean_company_for_query(company_name), "open_access": rec.get("isOpenAccess")},
                        )
                    )

                if not link_rows:
                    link_rows.append(("drug_or_asset_match", 0.70, None, None, {}))

                for ltype, conf, nct_id, acc, ev in link_rows:
                    cur.execute(
                        """
                        INSERT INTO issuer_paper_links (
                            ticker, paper_id, doi, pmid, link_type, confidence,
                            nct_id, filing_accession, evidence_json, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                        ON CONFLICT (ticker, paper_id, link_type) DO UPDATE SET
                            doi = COALESCE(EXCLUDED.doi, issuer_paper_links.doi),
                            pmid = COALESCE(EXCLUDED.pmid, issuer_paper_links.pmid),
                            confidence = GREATEST(EXCLUDED.confidence, issuer_paper_links.confidence),
                            nct_id = COALESCE(EXCLUDED.nct_id, issuer_paper_links.nct_id),
                            filing_accession = COALESCE(EXCLUDED.filing_accession, issuer_paper_links.filing_accession),
                            evidence_json = issuer_paper_links.evidence_json || EXCLUDED.evidence_json,
                            updated_at = NOW()
                        """,
                        (ticker, canonical_paper_id, doi_norm, pmid_norm, ltype, conf, nct_id, acc, json.dumps(ev)),
                    )
                    links_upserted += 1

                # Check if existing confirmed findings exist for this paper
                if canonical_paper_id in confirmed_paper_ids:
                    existing_findings_matched += 1

                if existing_row:
                    if not existing_row["is_private"]:
                        existing_public_matches += 1
                    continue

                # Insert brand-new paper into grade_s_candidates as STRICTLY PRIVATE
                # Only insert identifiers valid for batch_scanner.worker.valid_identifier()
                if not re.fullmatch(r"(?:PMC\d+|PMID\d+|DOI_[A-Za-z0-9._-]+)", canonical_paper_id):
                    continue
                grade, prio = compute_biotech_priority(
                    rec,
                    is_sec_cited=is_sec_cited,
                    is_ctgov_result=is_ctgov_result,
                    has_phase23=has_phase23,
                )
                signals = {
                    "public_biotech": {
                        "tickers": [ticker],
                        "nct_ids": sorted(set(nct_list)),
                        "link_types": sorted({lr[0] for lr in link_rows}),
                    }
                }
                cur.execute(
                    """
                    INSERT INTO grade_s_candidates (
                        pmcid, pmid, doi, title, journal, year, citations,
                        corpus_source, citing_ncts, predicted_grade, priority_score,
                        impact_signals, scan_status, is_private, private_scope
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s,
                            'public_biotech', %s::jsonb, %s, %s,
                            %s::jsonb, 'pending', TRUE, 'public_biotech')
                    ON CONFLICT (pmcid) DO NOTHING
                    """,
                    (
                        canonical_paper_id, pmid_norm, doi_norm, title[:1000], journal[:300],
                        year, cites, json.dumps(sorted(set(nct_list))), grade, prio,
                        json.dumps(signals),
                    ),
                )
                if cur.rowcount == 1:
                    new_private_candidates += 1

            # Update issuer metadata with SEC NCT mentions & trial summaries
            meta_patch = {
                "scanned_filings": sec_mined["scanned_filings"],
                "sec_nct_mentions": sec_mined["nct_mentions"],
                "trial_count": len(trial_summaries),
                "trials_with_results": sum(1 for t in trial_summaries if t["has_results"]),
                "trial_summaries": trial_summaries[:60],
            }
            cur.execute(
                """
                UPDATE public_biotech_issuers
                SET lead_assets = %s::jsonb,
                    metadata_json = COALESCE(metadata_json, '{}'::jsonb) || %s::jsonb,
                    last_ctgov_sync_at = NOW(),
                    last_lit_sync_at = NOW(),
                    updated_at = NOW()
                WHERE ticker = %s
                """,
                (json.dumps(sorted(lead_assets)[:60]), json.dumps(meta_patch), ticker),
            )
        conn.commit()

    return {
        "ticker": ticker,
        "company_name": company_name,
        "sec_filings_scanned": len(sec_mined["scanned_filings"]),
        "sec_ncts_found": len(sec_ncts),
        "ctgov_trials": len(trials),
        "trials_with_results": sum(1 for t in trial_summaries if t["has_results"]),
        "papers_resolved": len(resolved),
        "links_upserted": links_upserted,
        "new_private_candidates": new_private_candidates,
        "existing_public_matches": existing_public_matches,
        "existing_findings_matched": existing_findings_matched,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("sync-issuers", help="Sync public biotech/pharma issuers from SEC EDGAR")
    s1.add_argument("--tickers", default="", help="Comma-separated ticker list (default: curated biotech watchlist)")
    s1.add_argument("--priority-tier", default="priority", choices=["priority", "standard", "watchlist"])
    s1.add_argument("--discover-sic", action="store_true", help="Also auto-discover biotech/pharma tickers by SEC SIC")
    s1.add_argument("--discover-limit", type=int, default=100)
    s1.add_argument("--refresh", action="store_true")

    s2 = sub.add_parser("harvest", help="Harvest SEC filings, CT.gov trials, and papers for synced issuers")
    s2.add_argument("--tickers", default="", help="Comma-separated subset of tickers")
    s2.add_argument("--priority-only", action="store_true")
    s2.add_argument("--limit", type=int, default=20)
    s2.add_argument("--max-filings", type=int, default=3)
    s2.add_argument("--max-trials", type=int, default=35)
    s2.add_argument("--max-aff-papers", type=int, default=15)

    args = ap.parse_args()

    if args.cmd == "sync-issuers":
        tickers = (
            [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
            if args.tickers.strip()
            else list(DEFAULT_WATCHLIST_TICKERS)
        )
        synced = sync_issuers(
            tickers,
            priority_tier=args.priority_tier,
            discover_sic=args.discover_sic,
            discover_limit=args.discover_limit,
            refresh=args.refresh,
        )
        print(json.dumps({"ok": True, "synced_count": len(synced), "issuers": synced}, indent=2))
        return 0

    if args.cmd == "harvest":
        session = make_session()
        with connect() as conn:
            where = ["TRUE"]
            params: list[Any] = []
            if args.tickers.strip():
                tlist = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
                where.append("ticker = ANY(%s)")
                params.append(tlist)
            elif args.priority_only:
                where.append("priority_tier = 'priority'")
            params.append(args.limit)
            issuers = conn.execute(
                f"""
                SELECT ticker, cik, company_name, aliases, lead_assets, metadata_json
                FROM public_biotech_issuers
                WHERE {' AND '.join(where)}
                ORDER BY
                    CASE priority_tier WHEN 'priority' THEN 0 WHEN 'watchlist' THEN 1 ELSE 2 END,
                    last_lit_sync_at NULLS FIRST,
                    ticker
                LIMIT %s
                """,
                params,
            ).fetchall()

        results = []
        for iss in issuers:
            res = harvest_issuer(
                session,
                dict(iss),
                max_filings=args.max_filings,
                max_trials=args.max_trials,
                max_aff_papers=args.max_aff_papers,
            )
            results.append(res)
            print(json.dumps(res), flush=True)

        summary = {
            "ok": True,
            "issuers_harvested": len(results),
            "total_trials": sum(r["ctgov_trials"] for r in results),
            "total_trials_with_results": sum(r["trials_with_results"] for r in results),
            "total_links_upserted": sum(r["links_upserted"] for r in results),
            "total_new_private_candidates": sum(r["new_private_candidates"] for r in results),
            "total_existing_public_matches": sum(r["existing_public_matches"] for r in results),
            "total_existing_findings_matched": sum(r["existing_findings_matched"] for r in results),
        }
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
