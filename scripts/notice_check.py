#!/usr/bin/env python3
"""Shared rate-limited, cached 4-channel notice checker for parallel audit waves.

Checks:
  1. PubMed E-utilities (esummary + elink) via a cross-process file lock & token bucket
     (3 req/s without NCBI_API_KEY, 9 req/s with NCBI_API_KEY).
  2. Europe PMC Article Status Monitor (resilient when general search returns 503) + core record.
  3. Crossref work record + reverse updates (`filter=updates:<doi>`).

Caches JSON results for 12 hours in ~/.cache/notice_cache/ so concurrent Stage-1,
Stage-2, and Stage-3 waves never duplicate upstream requests or trigger HTTP 429s.

Usage:
  uv run --with httpx python scripts/notice_check.py --dois 10.1038/... 10.7554/...
  uv run --with httpx python scripts/notice_check.py --pmcids PMC123456 PMC789012
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

CACHE_DIR = Path.home() / ".cache" / "notice_cache"
CACHE_TTL_SECONDS = 12 * 3600

UA = "AuditScienceNoticeCheck/1.0 (mailto:audit@audit.science)"


def _throttle(bucket: str, min_interval: float) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_DIR / f".next_slot.{bucket}", "a+") as slot:
        fcntl.flock(slot.fileno(), fcntl.LOCK_EX)
        slot.seek(0)
        try:
            last = float(slot.read())
        except ValueError:
            last = 0.0
        now = time.time()
        start = max(now, last + min_interval)
        slot.seek(0)
        slot.truncate()
        slot.write(repr(start))
        slot.flush()
    time.sleep(max(0.0, start - now))


def _cache_path(kind: str, key: str) -> Path:
    h = hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:24]
    return CACHE_DIR / f"{kind}_{h}.json"


def _read_cache(kind: str, key: str) -> Any | None:
    p = _cache_path(kind, key)
    if not p.exists():
        return None
    if time.time() - p.stat().st_mtime > CACHE_TTL_SECONDS:
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _write_cache(kind: str, key: str, data: Any) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _cache_path(kind, key)
    tmp = p.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)


def _get_json(client: httpx.Client, url: str, bucket: str, min_interval: float, params: dict | None = None, retries: int = 2, timeout: float = 10.0) -> dict[str, Any]:
    last_err = None
    for attempt in range(retries):
        _throttle(bucket, min_interval)
        try:
            resp = client.get(url, params=params, headers={"User-Agent": UA}, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(1.0 * (attempt + 1))
                continue
            if resp.status_code == 404:
                return {"_status": 404}
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_err = str(e)
            time.sleep(0.5 * (attempt + 1))
    return {"_error": last_err or "request_failed"}


def resolve_ids_via_epmc(client: httpx.Client, identifiers: list[str]) -> dict[str, dict[str, str]]:
    """Resolve PMCIDs/DOIs/PMIDs to {doi, pmid, pmcid} via NCBI ID Converter + Europe PMC core fallback."""
    out: dict[str, dict[str, str]] = {}
    uncached = []
    for ident in identifiers:
        ident = ident.strip()
        c = _read_cache("resolve", ident)
        if c is not None:
            out[ident] = c
        else:
            uncached.append(ident)
    if not uncached:
        return out

    # Fast batch NCBI ID Converter for PMCIDs/PMIDs/DOIs (1 request for the whole batch!)
    idconv = _get_json(
        client,
        "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
        bucket="ncbi_idconv",
        min_interval=0.25,
        params={"ids": ",".join(u[4:] if u.upper().startswith("PMID") else u for u in uncached), "format": "json"},
        retries=2,
        timeout=10.0,
    )
    by_req: dict[str, dict[str, Any]] = {}
    for rec in (idconv.get("records") or []) if isinstance(idconv, dict) else []:
        for k in ("requested-id", "pmcid", "pmid", "doi"):
            if rec.get(k):
                by_req[str(rec[k]).lower()] = rec

    for ident in uncached:
        rec: dict[str, Any] = {"input": ident}
        lookup_key = ident[4:].lower() if ident.upper().startswith("PMID") else ident.lower()
        hit = by_req.get(lookup_key) or {}
        if ident.upper().startswith("PMC"):
            rec["pmcid"] = ident.upper()
        elif ident.upper().startswith("PMID"):
            rec["pmid"] = ident[4:]
        elif ident.startswith("10."):
            rec["doi"] = ident
        if hit.get("doi"):
            rec["doi"] = hit["doi"]
        if hit.get("pmid"):
            rec["pmid"] = str(hit["pmid"])
        if hit.get("pmcid"):
            rec["pmcid"] = hit["pmcid"]
        # Direct Europe PMC core record by PMID or PMCID (does NOT hit the flaky /search endpoint!)
        if rec.get("pmid"):
            core = _get_json(client, f"https://www.ebi.ac.uk/europepmc/webservices/rest/article/MED/{rec['pmid']}", "epmc", 0.2, {"resultType": "core", "format": "json"}, retries=2, timeout=8.0)
            res = core.get("result") if isinstance(core, dict) else None
            if isinstance(res, dict):
                if res.get("doi") and not rec.get("doi"):
                    rec["doi"] = res["doi"]
                rec["epmc_core"] = {
                    "pubTypeList": (res.get("pubTypeList") or {}).get("pubType", []),
                    "commentCorrectionList": (res.get("commentCorrectionList") or {}).get("commentCorrection", []),
                }
        _write_cache("resolve", ident, rec)
        out[ident] = rec
    return out


def check_pubmed_batch(client: httpx.Client, pmids: list[str]) -> dict[str, Any]:
    api_key = os.environ.get("NCBI_API_KEY", "").strip()
    min_interval = 0.12 if api_key else 0.40
    results: dict[str, Any] = {}
    uncached: list[str] = []
    for pmid in pmids:
        c = _read_cache("pubmed", pmid)
        if c is not None:
            results[pmid] = c
        else:
            uncached.append(pmid)
    if not uncached:
        return results

    # Batch esummary (all uncached PMIDs in 1 request)
    params: dict[str, Any] = {"db": "pubmed", "id": ",".join(uncached), "retmode": "json"}
    if api_key:
        params["api_key"] = api_key
    esum = _get_json(client, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", "pubmed", min_interval, params)

    # Batch elink for erratum/retraction links (all uncached PMIDs in 1 request)
    elink_params: dict[str, Any] = {
        "dbfrom": "pubmed",
        "db": "pubmed",
        "id": uncached,
        "retmode": "json",
    }
    if api_key:
        elink_params["api_key"] = api_key
    elink = _get_json(client, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi", "pubmed", min_interval, elink_params)

    elink_by_id: dict[str, list[dict[str, Any]]] = {}
    for ls in (elink.get("linksets") or []) if isinstance(elink, dict) else []:
        ids = ls.get("ids") or []
        if not ids:
            continue
        pid = str(ids[0])
        notice_links = []
        for ldb in ls.get("linksetdbs") or []:
            lname = (ldb.get("linkname") or "").lower()
            if any(k in lname for k in ("errat", "retract", "correct", "concern", "comment", "update")):
                notice_links.append({"linkname": ldb.get("linkname"), "links": ldb.get("links", [])[:10]})
        elink_by_id[pid] = notice_links

    esum_res = (esum.get("result") or {}) if isinstance(esum, dict) else {}
    for pmid in uncached:
        item = esum_res.get(pmid) or {}
        rec = {
            "pmid": pmid,
            "pubtype": item.get("pubtype", []),
            "attributes": item.get("attributes", []),
            "notice_links": elink_by_id.get(pmid, []),
            "error": esum.get("_error") if isinstance(esum, dict) else None,
        }
        _write_cache("pubmed", pmid, rec)
        results[pmid] = rec
    return results


def _crossref_updates(doi: str, work: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the work type separate from the editorial actions on this DOI."""
    notices: dict[str, dict[str, Any]] = {}
    for item in items:
        notice_doi = item.get("DOI")
        if not notice_doi:
            continue
        # One notice can update multiple papers in different ways.
        links = item.get("update-to") or []
        matching = [link for link in links if (link.get("DOI") or "").lower() == doi.lower()]
        if links and not matching:
            continue
        notices[notice_doi.lower()] = {
            "doi": notice_doi,
            "type": item.get("type"),
            "title": (item.get("title") or [""])[0][:140],
            "update_types": sorted({link["type"] for link in matching if link.get("type")}),
        }

    # The original can still supply the action if the reverse query failed or
    # returned only its first page. Its own update-to links point the other way.
    if (work.get("DOI") or "").lower() == doi.lower():
        for link in work.get("updated-by") or []:
            notice_doi = link.get("DOI")
            if not notice_doi:
                continue
            notice = notices.setdefault(notice_doi.lower(), {
                "doi": notice_doi, "type": None, "title": "", "update_types": [],
            })
            if link.get("type") and link["type"] not in notice["update_types"]:
                notice["update_types"].append(link["type"])
                notice["update_types"].sort()
    return list(notices.values())


def check_crossref(client: httpx.Client, doi: str) -> dict[str, Any]:
    cache_kind = "crossref_v2"
    cached = _read_cache(cache_kind, doi.lower())
    if cached is not None:
        return cached
    work = _get_json(client, f"https://api.crossref.org/works/{doi}", "crossref", 0.15)
    msg = (work.get("message") or {}) if isinstance(work, dict) else {}
    rev = _get_json(
        client,
        "https://api.crossref.org/works",
        "crossref",
        0.15,
        params={"filter": f"updates:{doi}", "rows": 10},
    )
    rev_items = ((rev.get("message") or {}).get("items") or []) if isinstance(rev, dict) else []
    updates = _crossref_updates(doi, msg, rev_items)
    rec = {
        "doi": doi,
        "update_to": msg.get("update-to", []),
        "updated_by_count": len(updates),
        "updated_by": updates,
        "relation_keys": list((msg.get("relation") or {}).keys()),
        "error": work.get("_error") or rev.get("_error"),
    }
    _write_cache(cache_kind, doi.lower(), rec)
    return rec


def check_epmc_status(client: httpx.Client, doi: str) -> dict[str, Any]:
    cached = _read_cache("epmc_status", doi.lower())
    if cached is not None:
        return cached
    # Europe PMC Article Status Monitor works even when general search 503s
    _throttle("epmc", 0.25)
    try:
        resp = client.post(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/status-update-search",
            json={"ids": [{"src": "DOI", "id": doi}]},
            headers={"User-Agent": UA, "Content-Type": "application/json"},
            timeout=20.0,
        )
        if resp.status_code == 200:
            rec = resp.json()
            _write_cache("epmc_status", doi.lower(), rec)
            return rec
        return {"_status": resp.status_code}
    except Exception as e:
        return {"_error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True, help="List of PMCIDs, PMIDs (PMID12345), or DOIs")
    args = ap.parse_args()

    with httpx.Client(follow_redirects=True) as client:
        resolved = resolve_ids_via_epmc(client, args.ids)
        pmids = sorted({r["pmid"] for r in resolved.values() if r.get("pmid")})
        pm_data = check_pubmed_batch(client, pmids) if pmids else {}

        out: dict[str, Any] = {}
        for ident, rec in resolved.items():
            doi = rec.get("doi")
            pmid = rec.get("pmid")
            out[ident] = {
                "resolved": {k: rec.get(k) for k in ("pmcid", "pmid", "doi")},
                "pubmed": pm_data.get(pmid) if pmid else None,
                "epmc_core": rec.get("epmc_core"),
                "epmc_status_monitor": check_epmc_status(client, doi) if doi else None,
                "crossref": check_crossref(client, doi) if doi else None,
            }
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
