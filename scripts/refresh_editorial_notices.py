#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.27", "psycopg[binary]>=3.2"]
# ///
"""Automated multi-source checker for published corrections, expressions of concern, and retractions.

Checks confirmed-finding papers in `papers` across four free public channels:
  1. Crossref Retraction Watch CSV (bulk download, cached 24h) — retractions & EoCs by DOI.
  2. OpenAlex batch Works API (50 DOIs/request) — `is_retracted` flag.
  3. PubMed E-utilities batch (`esummary` + `elink`, 100 PMIDs/request) — RetractionIn,
     ErratumIn, ExpressionOfConcernIn, and Retracted Publication pubtypes.
  4. Crossref Works API (`--include-crossref`) — `updated-by` and `relation` edges for
     publisher-registered corrections, errata, corrigenda, retractions, and EoCs.

Usage:
  uv run scripts/refresh_editorial_notices.py --dry-run --limit 50
  uv run scripts/refresh_editorial_notices.py --apply --only-unchecked
  uv run scripts/refresh_editorial_notices.py --apply --include-crossref
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_db import CONFIRMED, connect, get_env

RW_CSV_URL = "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"
OPENALEX_URL = "https://api.openalex.org/works"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
CROSSREF_URL = "https://api.crossref.org/works/"

CACHE_DIR = Path.home() / ".cache" / "audit_science"
RW_CACHE_PATH = CACHE_DIR / "retraction_watch.csv"
RW_CACHE_TTL_SEC = 24 * 3600
USER_AGENT = "AuditScienceNoticeSync/1.0 (mailto:audit@audit.science)"


def normalize_doi(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", raw.strip(), flags=re.I)
    return cleaned.strip().lower()


def parse_retraction_watch_csv(path: Path, target_dois: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Scan Retraction Watch CSV and return matching notice records keyed by normalized DOI."""
    hits: dict[str, list[dict[str, Any]]] = {}
    if not target_dois or not path.exists():
        return hits
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            doi = normalize_doi(row.get("OriginalPaperDOI"))
            if not doi or doi not in target_dois:
                continue
            nature = (row.get("RetractionNature") or "").strip()
            hits.setdefault(doi, []).append(
                {
                    "record_id": (row.get("Record ID") or "").strip(),
                    "nature": nature,
                    "retraction_date": (row.get("RetractionDate") or "").strip(),
                    "retraction_doi": normalize_doi(row.get("RetractionDOI")),
                    "reason": (row.get("Reason") or "").strip(),
                }
            )
    return hits


def classify_rw_records(records: list[dict[str, Any]]) -> tuple[bool, bool, bool]:
    """Return (is_retracted, has_correction, has_eoc) from Retraction Watch rows."""
    retracted = False
    corrected = False
    eoc = False
    for rec in records:
        nature = (rec.get("nature") or "").lower()
        if "retraction" in nature or "withdrawal" in nature:
            retracted = True
        elif "expression of concern" in nature or "concern" in nature:
            eoc = True
        elif "correction" in nature or "corrigendum" in nature or "erratum" in nature:
            corrected = True
    return retracted, corrected, eoc


def download_retraction_watch(client: httpx.Client, cache_path: Path = RW_CACHE_PATH) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < RW_CACHE_TTL_SEC:
        return cache_path
    tmp = cache_path.with_suffix(f".tmp.{os.getpid()}")
    with client.stream("GET", RW_CSV_URL, timeout=60.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1 << 18):
                out.write(chunk)
    tmp.replace(cache_path)
    return cache_path


def fetch_openalex_retractions(client: httpx.Client, dois: list[str]) -> dict[str, dict[str, Any]]:
    """Batch-check DOIs via OpenAlex (50 DOIs per request) for `is_retracted`."""
    api_key = get_env("OPENALEX_API_KEY")
    results: dict[str, dict[str, Any]] = {}
    unique = sorted({d for d in dois if d})
    for i in range(0, len(unique), 50):
        batch = unique[i : i + 50]
        params: dict[str, Any] = {
            "filter": "doi:" + "|".join(batch),
            "select": "doi,is_retracted,is_pulled,pull_notice_works,type,ids",
            "per-page": 100,
            "mailto": "audit@audit.science",
        }
        if api_key:
            params["api_key"] = api_key
        for attempt in range(3):
            try:
                resp = client.get(OPENALEX_URL, params=params, timeout=20.0)
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                for item in resp.json().get("results") or []:
                    d = normalize_doi(item.get("doi"))
                    if d:
                        raw_pmid = str((item.get("ids") or {}).get("pmid") or "")
                        m = re.search(r"(\d+)/?$", raw_pmid)
                        results[d] = {
                            "is_retracted": bool(item.get("is_retracted")),
                            "is_pulled": bool(item.get("is_pulled")),
                            "pull_notice_works": item.get("pull_notice_works") or [],
                            "type": item.get("type"),
                            "pmid": m.group(1) if m else None,
                        }
                break
            except Exception:
                if attempt == 2:
                    break
                time.sleep(1.0 * (attempt + 1))
        time.sleep(0.12)
    return results


def parse_pubmed_efetch_xml(xml_bytes: bytes) -> dict[str, dict[str, Any]]:
    """Parse PubMed efetch XML for PublicationTypeList and CommentsCorrectionsList."""
    out: dict[str, dict[str, Any]] = {}
    if not xml_bytes:
        return out
    root = ET.fromstring(xml_bytes)
    for art in root.findall(".//PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        if not pmid:
            continue
        pubtypes = [
            (e.text or "").strip()
            for e in art.findall(".//PublicationTypeList/PublicationType")
            if (e.text or "").strip()
        ]
        pt_lower = {p.lower() for p in pubtypes}
        notice_links: list[dict[str, Any]] = []
        ref_types_lower: set[str] = set()
        for cc in art.findall(".//CommentsCorrectionsList/CommentsCorrections"):
            rtype = (cc.attrib.get("RefType") or "").strip()
            rl = rtype.lower()
            if rl in (
                "retractionin",
                "partialretractionin",
                "erratumin",
                "expressionofconcernin",
                "correctedandrepublishedin",
            ):
                ref_types_lower.add(rl)
                notice_links.append(
                    {
                        "ref_type": rtype,
                        "pmid": (cc.findtext("PMID") or "").strip() or None,
                        "ref_source": (cc.findtext("RefSource") or "").strip() or None,
                    }
                )
        is_retracted = "retracted publication" in pt_lower or "retractionin" in ref_types_lower
        has_correction = bool(
            ref_types_lower & {"erratumin", "partialretractionin", "correctedandrepublishedin"}
        ) or "corrected and republished article" in pt_lower
        has_eoc = "expressionofconcernin" in ref_types_lower
        out[pmid] = {
            "is_retracted": is_retracted,
            "has_correction": has_correction,
            "has_expression_of_concern": has_eoc,
            "pubtypes": pubtypes,
            "notice_links": notice_links,
        }
    return out


def fetch_pubmed_notices(client: httpx.Client, pmids: list[str]) -> dict[str, dict[str, Any]]:
    """Batch-fetch PubMed notice metadata via efetch XML (200 PMIDs per request)."""
    api_key = get_env("NCBI_API_KEY")
    pause = 0.14 if api_key else 0.40
    unique = sorted({p.strip() for p in pmids if p and p.strip().isdigit()})
    results: dict[str, dict[str, Any]] = {}
    for i in range(0, len(unique), 200):
        batch = unique[i : i + 200]
        params: dict[str, Any] = {"db": "pubmed", "retmode": "xml", "id": ",".join(batch)}
        if api_key:
            params["api_key"] = api_key
        for attempt in range(3):
            try:
                resp = client.post(PUBMED_EFETCH_URL, data=params, timeout=30.0)
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code == 200:
                    results.update(parse_pubmed_efetch_xml(resp.content))
                break
            except Exception:
                if attempt == 2:
                    break
                time.sleep(1.0 * (attempt + 1))
        time.sleep(pause)
    return results


def parse_crossref_work(work: dict[str, Any]) -> dict[str, Any]:
    """Extract correction/retraction/EoC signals from a Crossref work `message` object."""
    types: set[str] = set()
    updated_by = work.get("updated-by") or []
    for entry in updated_by:
        t = (entry.get("type") or "").strip().lower().replace("-", "_")
        if t:
            types.add(t)
    relation = work.get("relation") or {}
    for key, entries in relation.items():
        if not entries:
            continue
        k = key.lower()
        if k in ("is-retracted-by", "has-retraction"):
            types.add("retraction")
        elif k in ("is-corrected-by", "has-correction"):
            types.add("correction")
        elif k == "has-expression-of-concern":
            types.add("expression_of_concern")

    return {
        "is_retracted": bool(types & {"retraction", "withdrawal"}),
        "has_correction": bool(types & {"erratum", "correction", "corrigendum", "partial_retraction"}),
        "has_expression_of_concern": "expression_of_concern" in types,
        "updated_by": updated_by,
        "relation_notice_keys": [
            k
            for k in ("is-retracted-by", "has-retraction", "is-corrected-by", "has-correction", "has-expression-of-concern")
            if relation.get(k)
        ],
    }


def fetch_crossref_one(doi: str) -> tuple[str, dict[str, Any] | None]:
    time.sleep(0.25)
    try:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=15.0) as c:
            r = c.get(CROSSREF_URL + quote(doi, safe="/"))
            if r.status_code != 200:
                return doi, None
            msg = r.json().get("message") or {}
            if normalize_doi(msg.get("DOI")) != doi:
                return doi, None
            return doi, parse_crossref_work(msg)
    except Exception:
        return doi, None


def merge_notice_signals(
    *,
    rw_records: list[dict[str, Any]] | None,
    openalex: dict[str, Any] | None,
    pubmed: dict[str, Any] | None,
    crossref: dict[str, Any] | None,
    checked_at: str,
) -> tuple[bool, bool, bool, dict[str, Any]]:
    """Combine all available notice channels into (is_retracted, has_correction, has_eoc, audit_payload)."""
    rw_ret, rw_corr, rw_eoc = classify_rw_records(rw_records or [])
    oa_ret = bool((openalex or {}).get("is_retracted")) or bool((openalex or {}).get("is_pulled"))
    pm_ret = bool((pubmed or {}).get("is_retracted"))
    pm_corr = bool((pubmed or {}).get("has_correction"))
    pm_eoc = bool((pubmed or {}).get("has_expression_of_concern"))
    cr_ret = bool((crossref or {}).get("is_retracted"))
    cr_corr = bool((crossref or {}).get("has_correction"))
    cr_eoc = bool((crossref or {}).get("has_expression_of_concern"))

    is_retracted = rw_ret or oa_ret or pm_ret or cr_ret
    has_correction = rw_corr or pm_corr or cr_corr
    has_eoc = rw_eoc or pm_eoc or cr_eoc

    channels = []
    if rw_records is not None:
        channels.append("retraction_watch")
    if openalex is not None:
        channels.append("openalex")
    if pubmed is not None:
        channels.append("pubmed")
    if crossref is not None:
        channels.append("crossref")

    payload: dict[str, Any] = {
        "checked_at": checked_at,
        "channels": channels,
        "is_retracted": is_retracted,
        "has_correction": has_correction,
        "has_expression_of_concern": has_eoc,
    }
    if rw_records:
        payload["retraction_watch"] = rw_records
    if openalex and (openalex.get("is_pulled") or openalex.get("pull_notice_works")):
        payload["openalex_is_pulled"] = bool(openalex.get("is_pulled"))
        if openalex.get("pull_notice_works"):
            payload["openalex_pull_notice_works"] = openalex["pull_notice_works"]
    if pubmed and pubmed.get("notice_links"):
        payload["pubmed_notice_links"] = pubmed["notice_links"]
    if crossref and (crossref.get("updated_by") or crossref.get("relation_notice_keys")):
        payload["crossref_updated_by"] = crossref.get("updated_by") or []
        payload["crossref_relation_keys"] = crossref.get("relation_notice_keys") or []
    return is_retracted, has_correction, has_eoc, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write updates to PostgreSQL (default: dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Explicitly run without DB writes")
    parser.add_argument("--only-unchecked", action="store_true", help="Only check papers with empty notice_details")
    parser.add_argument("--include-crossref", action="store_true", help="Also query Crossref per DOI (slower)")
    parser.add_argument("--skip-retraction-watch", action="store_true", help="Skip bulk Retraction Watch CSV")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of papers to check (0 = all)")
    args = parser.parse_args(argv)
    apply = args.apply and not args.dry_run

    from psycopg.types.json import Jsonb

    with connect() as conn:
        where_unchecked = (
            "AND (p.notice_details IS NULL OR p.notice_details::text IN ('{}', '[]', 'null'))"
            if args.only_unchecked
            else ""
        )
        limit_sql = f"LIMIT {int(args.limit)}" if args.limit > 0 else ""
        rows = conn.execute(
            f"""
            SELECT p.pmcid, p.doi,
                   COALESCE(NULLIF(trim(p.pmid), ''), NULLIF(trim(g.pmid), '')) AS pmid,
                   p.journal_canonical,
                   p.is_retracted, p.has_correction, p.has_expression_of_concern
            FROM papers p
            LEFT JOIN grade_s_candidates g ON g.pmcid = p.pmcid
            WHERE p.pmcid IN (SELECT DISTINCT paper_id FROM findings WHERE {CONFIRMED})
              {where_unchecked}
            ORDER BY p.pmcid
            {limit_sql}
            """
        ).fetchall()

    print(f"Loaded {len(rows)} confirmed papers to check (apply={apply})")
    if not rows:
        return 0

    dois = [normalize_doi(r["doi"]) for r in rows if r["doi"]]
    checked_at = datetime.now(UTC).isoformat()

    rw_hits: dict[str, list[dict[str, Any]]] | None = None
    with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True) as client:
        if not args.skip_retraction_watch:
            print("Checking Crossref Retraction Watch bulk CSV...")
            rw_path = download_retraction_watch(client)
            rw_hits = parse_retraction_watch_csv(rw_path, set(dois))
            print(f"  Retraction Watch matched {len(rw_hits)} DOIs")

        print(f"Checking OpenAlex batch API for {len(set(dois))} DOIs...")
        oa_hits = fetch_openalex_retractions(client, dois)
        print(f"  OpenAlex returned {len(oa_hits)} records ({sum(1 for v in oa_hits.values() if v['is_retracted'])} retracted)")

        pmids = []
        for r in rows:
            p = str(r["pmid"]).strip() if r.get("pmid") else ""
            if not p:
                d = normalize_doi(r["doi"])
                p = (oa_hits.get(d) or {}).get("pmid") or ""
            if p:
                pmids.append(p)
        print(f"Checking PubMed E-utilities batch API for {len(set(pmids))} PMIDs...")
        pm_hits = fetch_pubmed_notices(client, pmids)
        print(
            f"  PubMed returned {len(pm_hits)} records ("
            f"{sum(1 for v in pm_hits.values() if v['is_retracted'])} retracted, "
            f"{sum(1 for v in pm_hits.values() if v['has_correction'])} corrected, "
            f"{sum(1 for v in pm_hits.values() if v['has_expression_of_concern'])} EoC)"
        )

    cr_hits: dict[str, dict[str, Any]] = {}
    if args.include_crossref:
        unique_dois = sorted(set(dois))
        print(f"Checking Crossref Works API for {len(unique_dois)} DOIs...")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for d, info in pool.map(fetch_crossref_one, unique_dois):
                if info is not None:
                    cr_hits[d] = info
        print(f"  Crossref returned {len(cr_hits)} records")

    updates = []
    new_retracted = 0
    new_corrected = 0
    new_eoc = 0
    for r in rows:
        doi = normalize_doi(r["doi"])
        pmid = str(r["pmid"]).strip() if r.get("pmid") else ((oa_hits.get(doi) or {}).get("pmid") or "")
        ret, corr, eoc, payload = merge_notice_signals(
            rw_records=(rw_hits.get(doi, []) if rw_hits is not None else None),
            openalex=oa_hits.get(doi),
            pubmed=pm_hits.get(pmid) if pmid else None,
            crossref=cr_hits.get(doi) if args.include_crossref else None,
            checked_at=checked_at,
        )
        if ret and not r["is_retracted"]:
            new_retracted += 1
        if corr and not r["has_correction"]:
            new_corrected += 1
        if eoc and not r["has_expression_of_concern"]:
            new_eoc += 1
        updates.append((ret, corr, eoc, Jsonb({"automated_notice_check": payload}), r["pmcid"]))

    print(
        f"Summary: {len(updates)} papers checked · "
        f"newly detected: +{new_retracted} retractions, +{new_corrected} corrections, +{new_eoc} EoCs"
    )

    if apply and updates:
        with connect() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        UPDATE papers
                        SET is_retracted = is_retracted OR %s,
                            has_correction = has_correction OR %s,
                            has_expression_of_concern = has_expression_of_concern OR %s,
                            notice_details = COALESCE(notice_details, '{}'::jsonb) || %s,
                            updated_at = now()
                        WHERE pmcid = %s
                        """,
                        updates,
                    )
        print(f"Committed updates for {len(updates)} papers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
