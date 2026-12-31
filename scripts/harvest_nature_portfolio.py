# /// script
# requires-python = ">=3.11"
# dependencies = ["requests", "psycopg[binary]", "defusedxml", "lxml"]
# ///
"""Append new DOI records to JSONL. Reuse the same output to resume a run.

Use --assets-dir to download tables. --write-db imports manifest rows with real
PMCIDs only. NIHMS reconciliation preserves existing scanner status and metadata.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.lib.external_repos import RepositoryClient, extract_repo_links
from scripts.lib.fetch import Package
from scripts import audit_db

JOURNALS = {
    "Nature": "0028-0836",
    "Nature Medicine": "1078-8956",
    "Nature Biotechnology": "1087-0156",
    "Nature Genetics": "1061-4036",
    "Nature Methods": "1548-7091",
    "Nature Materials": "1476-1122",
    "Nature Cell Biology": "1465-7392",
    "Nature Immunology": "1529-2908",
    "Nature Neuroscience": "1097-6256",
    "Nature Chemistry": "1755-4330",
    "Nature Physics": "1745-2473",
    "Nature Energy": "2058-7546",
    "Nature Cancer": "2662-1347",
    "Nature Aging": "2662-8465",
}


def normalize_doi(value):
    return re.sub(
        r"^(?:https?://(?:dx\.)?doi.org/|doi:\s*)", "", (value or "").strip().lower()
    )


def works(min_citations):
    key = audit_db.get_env("OPENALEX_API_KEY")
    params = {
        "filter": f"primary_location.source.issn:{'|'.join(JOURNALS.values())},publication_year:2018-2026,cited_by_count:>{min_citations - 1}",
        "sort": "cited_by_count:desc",
        "per_page": 100,
        "cursor": "*",
        "select": "doi,ids,title,publication_year,cited_by_count,primary_location",
    }
    if key:
        params["api_key"] = key
    while params["cursor"]:
        time.sleep(0.15 if key else 1)
        response = requests.get(
            "https://api.openalex.org/works", params=params, timeout=45
        )
        if not response.ok:
            raise RuntimeError(f"OpenAlex HTTP {response.status_code}")
        page = response.json()
        yield from page["results"]
        params["cursor"] = page["meta"].get("next_cursor")


def candidates(records, existing, seen, reconcile=False):
    for work in records:
        doi = normalize_doi(work.get("doi"))
        if not re.fullmatch(r"10\.\d{4,9}/\S+", doi) or doi in seen:
            continue
        old = existing.get(doi)
        if old and not (reconcile and old["corpus_source"] == "nih_author_manuscript"):
            continue
        pmc = re.search(
            r"PMC\d+", (work.get("ids") or {}).get("pmcid") or "", re.IGNORECASE
        )
        source = (work.get("primary_location") or {}).get("source") or {}
        seen.add(doi)
        yield {
            "doi": doi,
            "title": work.get("title") or "",
            "journal": source.get("display_name") or "",
            "year": work.get("publication_year"),
            "citations": work["cited_by_count"],
            "pmcid": old["pmcid"] if old else pmc[0].upper() if pmc else None,
            "reconcile_nihms": bool(old),
        }


def import_manifest(rows):
    with audit_db.connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(99001)")
        for row in rows:
            if not row["pmcid"] or row["reconcile_nihms"]:
                continue
            conn.execute(
                """INSERT INTO grade_s_candidates
            (pmcid,doi,title,journal,year,citations,corpus_source,source_urls)
            SELECT %(pmcid)s,%(doi)s,%(title)s,%(journal)s,%(year)s,%(citations)s,
            'europe_pmc_ft',%(urls)s::jsonb
            WHERE NOT EXISTS (SELECT FROM grade_s_candidates WHERE lower(doi)=%(doi)s)
            ON CONFLICT (pmcid) DO NOTHING""",
                {**row, "urls": json.dumps({"publisher": row["urls"]})},
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-db", action="store_true")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Export metadata only, without fetching publisher pages or writing DB",
    )
    parser.add_argument("--min-citations", type=int, default=150)
    parser.add_argument("--limit", type=int, help="Maximum new records this invocation")
    parser.add_argument("--reconcile-nihms", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("nature-portfolio.jsonl"))
    parser.add_argument("--assets-dir", type=Path)
    args = parser.parse_args(argv)
    if args.min_citations < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Expected nonnegative citations and positive limit")
    with audit_db.connect() as conn:
        existing = {
            normalize_doi(r["doi"]): r
            for r in conn.execute(
                "SELECT doi,pmcid,corpus_source FROM grade_s_candidates WHERE doi IS NOT NULL"
            )
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    if args.output.exists():
        with args.output.open() as stream:
            for line in stream:
                row = json.loads(line)
                rows[row["doi"]] = row
    seen = {
        d
        for d, r in rows.items()
        if args.dry_run
        or (
            "error" not in r
            and r.get("urls") is not None
            and (not args.assets_dir or "files" in r)
        )
    }
    count = 0
    with args.output.open("a") as stream:
        for row in candidates(
            works(args.min_citations), existing, seen, args.reconcile_nihms
        ):
            doi = row["doi"]
            if not args.dry_run:
                time.sleep(0.5)
                pkg = Package(args.output.parent)
                articles = []
                try:
                    row["urls"] = pkg._discover_publisher_book_urls(
                        row, include_xml=False, strict=True, on_article=articles.append
                    )
                    row["repositories"] = (
                        extract_repo_links(articles[0]) if articles else []
                    )
                    if args.assets_dir:
                        pkg.root = args.assets_dir / re.sub(r"[^a-z0-9.-]", "_", doi)
                        pkg.root.mkdir(parents=True, exist_ok=True)
                        row["download_errors"] = []
                        row["files"] = [
                            str(p)
                            for p in pkg.fetch_tables(
                                row["urls"], errors=row["download_errors"]
                            )
                        ]
                        client = RepositoryClient(pkg.root)
                        try:
                            row["external"] = [
                                item
                                for ref in row["repositories"]
                                for item in client.fetch(ref)
                            ]
                        finally:
                            client.close()
                except (requests.RequestException, ValueError) as exc:
                    row["error"] = type(exc).__name__
                    print(f"{doi} failed: {row['error']}", file=sys.stderr)
                finally:
                    pkg.session.close()
            print(json.dumps(row), file=stream, flush=True)
            rows[doi] = row
            count += 1
            if count == args.limit:
                break
    if args.write_db:
        import_manifest(r for r in rows.values() if "urls" in r and "error" not in r)
    print(f"{count} new records, {len(rows)} unique DOIs in {args.output}")


if __name__ == "__main__":
    main()
