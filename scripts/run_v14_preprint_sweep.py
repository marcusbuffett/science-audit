#!/usr/bin/env python3
"""Standalone bulk bioRxiv/medRxiv preprint-to-published audit sweep (batch_v14).

Paginates the bioRxiv/medRxiv published-mapping API (100 mappings per request),
joins published DOIs against ``grade_s_candidates`` (with PMC OA S3 XML keys),
and runs ``preprint_authorship_swap`` and ``preprint_silent_n_or_p_flip``.

Dry-run by default; pass ``--apply`` to insert verified hits into
``scanner_hits`` under ``batch_v14/<rule>`` atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_db import connect  # noqa: E402
from batch_scanner.detectors.preprint_registry_text_forensics import (  # noqa: E402
    scan_preprint_pair,
)

S3_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"


def _fetch_biorxiv_published_batch(
    server: str, start_date: str, end_date: str, max_records: int
) -> list[dict]:
    records: list[dict] = []
    cursor = 0
    sess = requests.Session()
    sess.headers["User-Agent"] = "ScienceAudit/2.0 (https://audit.science)"
    while len(records) < max_records:
        url = f"https://api.biorxiv.org/pubs/{server}/{start_date}/{end_date}/{cursor}"
        r = sess.get(url, timeout=(6, 20))
        r.raise_for_status()
        payload = r.json()
        coll = payload.get("collection") or []
        if not coll:
            break
        records.extend(coll)
        cursor += len(coll)
        if len(coll) < 100:
            break
    return records[:max_records]


def _norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s.strip()


def _fetch_and_scan_pair(pair: dict, row: dict) -> list[dict]:
    s3_key = row.get("s3_key") or ""
    if not s3_key:
        return []
    url = S3_BASE + quote(s3_key)
    try:
        r = requests.get(
            url,
            timeout=(6, 15),
            headers={"User-Agent": "ScienceAudit/2.0 (https://audit.science)"},
        )
        r.raise_for_status()
        xml_bytes = r.content
    except Exception:
        return []
    hits = scan_preprint_pair(pair, xml_bytes, file_name=f"{row['pmcid']}.xml")
    for h in hits:
        h["pmcid"] = row["pmcid"]
        h["grade"] = row.get("predicted_grade")
    return hits


def _insert_hits(hits: list[dict], job_id: str) -> int:
    if not hits:
        return 0
    inserted = 0
    with connect() as conn:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(99001)")
            next_id = conn.execute(
                "SELECT COALESCE(MAX(id), 0) + 1 AS id FROM scanner_hits"
            ).fetchone()["id"]
            for h in hits:
                pmcid = h["pmcid"]
                name = "batch_v14/" + h["rule"]
                fp = hashlib.sha256(
                    json.dumps(h, sort_keys=True).encode()
                ).hexdigest()
                exists = conn.execute(
                    """SELECT id FROM scanner_hits
                       WHERE paper_id = %s AND scanner_name = %s
                         AND evidence_json->>'fingerprint' = %s""",
                    (pmcid, name, fp),
                ).fetchone()
                if exists:
                    continue
                ev = dict(h, fingerprint=fp, job=job_id)
                conn.execute(
                    """INSERT INTO scanner_hits
                       (id, paper_id, scanner_name, score, status, summary, evidence_json)
                       VALUES (%s, %s, %s, %s, 'new', %s, %s)""",
                    (
                        next_id,
                        pmcid,
                        name,
                        h.get("score", 0.93),
                        "Review " + h["rule"].replace("_", " "),
                        Jsonb(ev),
                    ),
                )
                next_id += 1
                inserted += 1
    return inserted


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", choices=("biorxiv", "medrxiv"), default="biorxiv")
    ap.add_argument("--start", default="2024-01-01", help="YYYY-MM-DD")
    ap.add_argument("--end", default="2026-12-31", help="YYYY-MM-DD")
    ap.add_argument("--max-pairs", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--apply", action="store_true", help="Insert hits into scanner_hits")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    t0 = time.monotonic()
    pairs = _fetch_biorxiv_published_batch(
        server=args.server,
        start_date=args.start,
        end_date=args.end,
        max_records=args.max_pairs,
    )
    doi_to_pair: dict[str, dict] = {}
    for p in pairs:
        d = _norm_doi(p.get("published_doi"))
        if d:
            doi_to_pair[d] = p

    if not doi_to_pair:
        print(json.dumps({"pairs_fetched": len(pairs), "matched_db": 0, "hits": 0}))
        return

    with connect() as conn:
        rows = conn.execute(
            """SELECT pmcid, lower(doi) AS doi, journal, year, predicted_grade, s3_key
               FROM grade_s_candidates
               WHERE lower(doi) = ANY(%s) AND s3_key IS NOT NULL""",
            (list(doi_to_pair.keys()),),
        ).fetchall()

    matched = [(doi_to_pair[r["doi"]], dict(r)) for r in rows if r["doi"] in doi_to_pair]
    all_hits: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_fetch_and_scan_pair, p, r) for p, r in matched]
        for fut in as_completed(futs):
            all_hits.extend(fut.result())

    inserted = 0
    if args.apply and all_hits:
        job_id = f"v14_preprint_{args.server}_{args.start}_{args.end}"
        inserted = _insert_hits(all_hits, job_id)

    summary = {
        "server": args.server,
        "window": f"{args.start}..{args.end}",
        "pairs_fetched": len(pairs),
        "matched_pmc_oa": len(matched),
        "hits": len(all_hits),
        "inserted": inserted,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "examples": [
            {
                "pmcid": h["pmcid"],
                "rule": h["rule"],
                "preprint_doi": h.get("evidence", {}).get("preprint_doi"),
                "published_doi": h.get("evidence", {}).get("published_doi"),
            }
            for h in all_hits[:20]
        ],
    }
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "hits": all_hits}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
