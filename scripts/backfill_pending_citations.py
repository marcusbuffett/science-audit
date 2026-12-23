# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2", "requests>=2.32"]
# ///
"""Backfill NIH iCite citation counts onto pending OA/NIHMS candidates and reprioritize.

Papers ingested from PMC OA S3 (e.g. Scientific Reports, Wiley/Elsevier/OUP OA, BMC,
etc.) start with citations = 0 and a pure year-based priority_score. This script queries
the free NIH iCite API in batches of 200 PMIDs, writes `citations` and `icite_rcr` to
`grade_s_candidates`, and recomputes `priority_score` within each tier band so the
highest-cited, highest-RCR papers are scanned first.

Rows without a PMID in tier cohorts are also normalized to the 0-citation baseline so
they do not remain stranded ahead of highly-cited papers.

Usage:
  python scripts/backfill_pending_citations.py --dry-run --limit 1000
  python scripts/backfill_pending_citations.py --apply
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_db import connect

ICITE_URL = "https://icite.od.nih.gov/api/pubs"
DEFAULT_CORPUS_SOURCES = ("pmc_oa", "nih_author_manuscript")

# Non-overlapping (base, span) priority bands matching scripts/ingest_full_oa_journals.py TIERS.
TIER_BANDS: dict[str, tuple[float, float]] = {
    "plos_one": (90.0, 8.0),
    "plos_sisters": (82.0, 7.0),
    "flagship_oa": (74.0, 7.5),
    "sci_rep": (64.0, 8.0),
    "wiley_elsevier_oup_oa": (58.0, 5.5),
    "bmc_all": (52.0, 5.5),
    "remaining_pmc_oa": (46.0, 5.5),
    "frontiers_all": (40.0, 5.5),
    "mdpi_all": (34.0, 5.5),
    "hindawi_dove_spandidos": (28.0, 5.5),
    "megajournals_oa": (50.0, 12.0),
}


def compute_priority(
    *,
    cohort: str | None,
    existing_priority: float,
    citations: int,
    rcr: float | None,
    year: int | None,
) -> float:
    """Compute a citation- and RCR-weighted priority_score inside the cohort's tier band.

    Preserves manually boosted scores (>= 100.0) and non-tier custom cohorts.
    """
    if existing_priority >= 100.0:
        return round(float(existing_priority), 4)
    band = TIER_BANDS.get(cohort or "")
    if band is None:
        return round(float(existing_priority), 4)

    base, span = band
    cites = max(0, int(citations or 0))
    rcr_val = max(0.0, float(rcr)) if rcr is not None else 0.0
    yr = int(year) if year and 1990 <= int(year) <= 2030 else 2015

    # Smooth monotonic log scales: 0->0, 10->0.30, 100->0.57, 1000->0.86, 3162+->1.0
    cite_norm = min(1.0, math.log10(1.0 + cites) / 3.5)
    # RCR scale: 0->0, 1->0.15, 3->0.30, 10->0.52, 100+->1.0
    rcr_norm = min(1.0, math.log10(1.0 + rcr_val) / 2.0)
    # Small recency tiebreaker so newer 0-cite papers beat older 0-cite papers,
    # while any cited paper beats a 0-citation paper in the same tier.
    recency = max(0.0, min(1.0, (yr - 2005) / 21.0))

    weight = 0.80 * cite_norm + 0.15 * rcr_norm + 0.05 * recency
    return round(min(98.5, base + span * weight), 4)


def clean_pmid(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s.upper().startswith("PMID"):
        s = s[4:].strip(": ")
    return s if s.isdigit() else None


def chunked(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def fetch_icite_batch(
    pmids: list[str],
    *,
    timeout: float = 20.0,
    max_attempts: int = 5,
) -> dict[str, tuple[int, float | None]]:
    """Query NIH iCite for up to 200 PMIDs; returns {pmid: (citation_count, rcr)}."""
    if not pmids:
        return {}
    params = {
        "pmids": ",".join(pmids),
        "fl": "pmid,citation_count,relative_citation_ratio",
    }
    backoff = 0.75
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(ICITE_URL, params=params, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                out: dict[str, tuple[int, float | None]] = {}
                for rec in payload.get("data") or []:
                    pid = str(rec.get("pmid", "")).strip()
                    if not pid:
                        continue
                    cites = rec.get("citation_count")
                    rcr = rec.get("relative_citation_ratio")
                    out[pid] = (
                        int(cites) if cites is not None else 0,
                        round(float(rcr), 4) if rcr is not None else None,
                    )
                return out
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code}")
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 10.0)
                continue
            resp.raise_for_status()
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 10.0)
    raise RuntimeError(f"iCite batch of {len(pmids)} PMIDs failed after {max_attempts} attempts: {last_err}")


def load_pending_rows(
    corpus_sources: list[str],
    *,
    force: bool = False,
    limit: int = 0,
) -> list[dict]:
    sql = """
        SELECT
            pmcid,
            pmid,
            year,
            COALESCE(citations, 0) AS citations,
            COALESCE(priority_score, 0.0) AS priority_score,
            impact_signals->>'cohort' AS cohort
        FROM grade_s_candidates
        WHERE scan_status = 'pending'
          AND corpus_source = ANY(%s)
    """
    params: list = [corpus_sources]
    if not force:
        sql += " AND NOT COALESCE((impact_signals->>'icite_checked')::boolean, false)"
    sql += " ORDER BY pmcid"
    if limit > 0:
        sql += " LIMIT %s"
        params.append(limit)
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def apply_updates(updates: list[tuple[int, float, str, str]], *, commit_chunk: int = 2000) -> int:
    """Batch-update citations, priority_score, and impact_signals in short transactions."""
    if not updates:
        return 0
    total = 0
    sql = """
        UPDATE grade_s_candidates AS g
        SET citations = u.cites,
            priority_score = u.prio,
            impact_signals = COALESCE(g.impact_signals, '{}'::jsonb) || u.patch,
            updated_at = now()
        FROM unnest(%s::int[], %s::double precision[], %s::jsonb[], %s::text[])
            AS u(cites, prio, patch, pmcid)
        WHERE g.pmcid = u.pmcid
          AND g.scan_status = 'pending'
    """
    with connect() as conn:
        for batch in chunked(updates, commit_chunk):
            cites_col = [row[0] for row in batch]
            prio_col = [row[1] for row in batch]
            patch_col = [row[2] for row in batch]
            pmcid_col = [row[3] for row in batch]
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(sql, (cites_col, prio_col, patch_col, pmcid_col))
                    total += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill NIH iCite citations onto pending OA candidates")
    ap.add_argument("--apply", action="store_true", help="Write updates to Postgres (default is dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Preview updates without writing to Postgres")
    ap.add_argument("--force", action="store_true", help="Re-check rows already marked icite_checked=true")
    ap.add_argument("--batch-size", type=int, default=200, help="PMIDs per iCite request (<=200 avoids HTTP 413)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent iCite HTTP threads")
    ap.add_argument("--commit-chunk", type=int, default=2000, help="Rows per Postgres update transaction")
    ap.add_argument("--limit", type=int, default=0, help="Cap total rows processed (0 = all)")
    ap.add_argument(
        "--corpus-sources",
        default=",".join(DEFAULT_CORPUS_SOURCES),
        help="Comma-separated corpus_source values",
    )
    args = ap.parse_args()
    do_apply = args.apply and not args.dry_run
    batch_size = max(1, min(200, args.batch_size))
    corpus_sources = [s.strip() for s in args.corpus_sources.split(",") if s.strip()]

    t0 = time.monotonic()
    rows = load_pending_rows(corpus_sources, force=args.force, limit=args.limit)
    print(
        f"Loaded {len(rows):,} unchecked pending rows from {corpus_sources} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    if not rows:
        return 0

    pmid_set: set[str] = set()
    cleaned_pmids: list[str | None] = []
    for r in rows:
        p = clean_pmid(r.get("pmid"))
        cleaned_pmids.append(p)
        if p:
            pmid_set.add(p)

    unique_pmids = sorted(pmid_set)
    batches = list(chunked(unique_pmids, batch_size))
    print(
        f"Querying NIH iCite for {len(unique_pmids):,} unique PMIDs ({len(batches):,} batches of {batch_size}, {args.workers} workers)...",
        flush=True,
    )

    icite_map: dict[str, tuple[int, float | None]] = {}
    failed_pmids: set[str] = set()
    failed_batches = 0
    done_batches = 0
    t_fetch = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(fetch_icite_batch, b): b for b in batches}
        for fut in as_completed(futs):
            batch_pmids = futs[fut]
            done_batches += 1
            try:
                res = fut.result()
                icite_map.update(res)
            except Exception as exc:
                failed_batches += 1
                failed_pmids.update(batch_pmids)
                print(f"WARN: iCite batch failed: {exc}", flush=True)
            if done_batches % 100 == 0 or done_batches == len(batches):
                elapsed = time.monotonic() - t_fetch
                rate = len(icite_map) / max(elapsed, 0.01)
                print(
                    f"  iCite progress: {done_batches:,}/{len(batches):,} batches "
                    f"({len(icite_map):,} matched, {failed_batches} failed, {rate:,.0f} pmids/s)",
                    flush=True,
                )

    updates: list[tuple[int, float, str, str]] = []
    matched_count = 0
    nonzero_cites = 0
    top_preview: list[tuple[float, int, float | None, str, str | None]] = []

    for r, pid in zip(rows, cleaned_pmids):
        if pid and pid in failed_pmids:
            continue
        existing_cites = int(r["citations"] or 0)
        existing_prio = float(r["priority_score"] or 0.0)
        cohort = r.get("cohort")
        hit = icite_map.get(pid) if pid else None
        if hit is not None:
            matched_count += 1
            cites = max(existing_cites, hit[0])
            rcr = hit[1]
        else:
            cites = existing_cites
            rcr = None
        if cites > 0:
            nonzero_cites += 1

        new_prio = compute_priority(
            cohort=cohort,
            existing_priority=existing_prio,
            citations=cites,
            rcr=rcr,
            year=r.get("year"),
        )
        patch = {"icite_checked": True}
        if rcr is not None:
            patch["icite_rcr"] = rcr
        updates.append((cites, new_prio, json.dumps(patch), r["pmcid"]))
        if len(top_preview) < 10 or new_prio > top_preview[-1][0]:
            top_preview.append((new_prio, cites, rcr, r["pmcid"], cohort))
            top_preview.sort(key=lambda x: (x[0], x[1]), reverse=True)
            del top_preview[10:]

    print(
        f"Computed priorities for {len(updates):,} rows "
        f"(iCite matched={matched_count:,}, nonzero_cites={nonzero_cites:,}, failed_batches={failed_batches})",
        flush=True,
    )
    print("Top 10 after reprioritization:", flush=True)
    for prio, cites, rcr, pmcid, cohort in top_preview:
        print(f"  {pmcid} cohort={cohort} prio={prio:.4f} cites={cites:,} rcr={rcr}", flush=True)

    if not do_apply:
        print("Dry-run only (pass --apply to write updates to Postgres).", flush=True)
        return 0

    t_upd = time.monotonic()
    written = apply_updates(updates, commit_chunk=args.commit_chunk)
    print(
        f"Updated {written:,} pending rows in Postgres in {time.monotonic() - t_upd:.1f}s "
        f"(total {time.monotonic() - t0:.1f}s).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
