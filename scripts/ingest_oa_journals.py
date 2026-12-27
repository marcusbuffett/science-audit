# /// script
# requires-python = ">=3.11"
# dependencies = ["requests>=2.32", "psycopg[binary]>=3.2", "lxml>=5", "defusedxml>=0.7"]
# ///

import re
import sys
from collections import Counter
from datetime import date
from itertools import islice, zip_longest
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch_scanner.fetch import EU, dataset_links
from scripts import audit_db
from scripts.ingest_springer_nature_corpus import (
    OPENALEX,
    MetadataClient,
    candidate,
    clean_title,
    insert_batch,
    normalize_doi,
    parser_for,
    score,
    validate,
)

PREFIXES = {
    "frontiers": "10.3389/",
    "mdpi": "10.3390/",
    "bmc": "10.1186/",
    "plos": "10.1371/",
}


def existing_keys(rows):
    ids = [row["pmcid"] for row in rows]
    dois = [row["doi"] for row in rows]
    with audit_db.connect() as conn:
        conn.read_only = True
        matches = conn.execute(
            """SELECT key FROM unnest(%s::text[]) key WHERE EXISTS (
                   SELECT 1 FROM grade_s_candidates WHERE pmcid = key
               ) UNION ALL
               SELECT key FROM unnest(%s::text[]) key WHERE EXISTS (
                   SELECT 1 FROM grade_s_candidates WHERE doi <> '' AND lower(doi) = key
               )""",
            (ids, dois),
        )
        return {row["key"] for row in matches}


def europe_pages(client, journal, args, seen):
    prefix = PREFIXES[journal]
    query = (
        f"OPEN_ACCESS:Y AND IN_PMC:Y AND DOI:{prefix}* "
        f"AND PUB_YEAR:[{args.since_year} TO {date.today().year}] "
        f"AND CITED:[{args.min_citations} TO 9999999] "
        'AND (HAS_SUPPL:Y OR "zenodo.org" OR "figshare.com" OR "datadryad.org" '
        'OR "osf.io" OR "10.5281/zenodo" OR "10.6084/m9.figshare" OR "10.5061/dryad") '
        "sort_cited:y"
    )
    cursor = "*"
    while cursor:
        page = client.get(
            EU + "search",
            {
                "query": query,
                "format": "json",
                "pageSize": 500,
                "cursorMark": cursor,
            },
        )
        rows = []
        for hit in page["resultList"]["result"]:
            pmcid = hit.get("pmcid") or ""
            doi = normalize_doi(hit.get("doi"))
            citations = int(hit.get("citedByCount") or 0)
            year = int(hit.get("pubYear") or 0)
            if (
                not re.fullmatch(r"PMC\d+", pmcid)
                or not doi.startswith(prefix)
                or hit.get("isOpenAccess") != "Y"
                or year < args.since_year
                or citations < args.min_citations
                or pmcid in seen
                or doi in seen
            ):
                continue
            seen.update((doi, pmcid))
            journal_name = hit.get("journalTitle") or ""
            grade, priority = score(journal_name, citations)
            rows.append(
                {
                    "pmcid": pmcid,
                    "pmid": hit.get("pmid"),
                    "doi": doi,
                    "title": clean_title(hit.get("title")),
                    "journal": journal_name,
                    "year": year,
                    "citations": citations,
                    "corpus_source": "europe_pmc_ft",
                    "source_urls": [],
                    "predicted_grade": grade,
                    "priority_score": priority,
                    "supplement": hit.get("hasSuppl") == "Y",
                }
            )
        yield rows
        nxt = page.get("nextCursorMark")
        if nxt == cursor or not page["resultList"]["result"]:
            break
        cursor = nxt


def non_pmc_pages(client, journal, args, seen):
    prefix = PREFIXES[journal]
    filters = [
        "type:article",
        "is_oa:true",
        "has_pmcid:false",
        f"doi_starts_with:{prefix}",
        f"from_publication_date:{args.since_year}-01-01",
    ]
    if args.min_citations:
        filters.append(f"cited_by_count:>{args.min_citations - 1}")
    cursor = "*"
    while cursor:
        page = client.get(
            OPENALEX,
            {
                "filter": ",".join(filters),
                "sort": "cited_by_count:desc",
                "per-page": 25,
                "cursor": cursor,
            },
        )
        rows = []
        for work in page["results"]:
            doi = normalize_doi(work.get("doi"))
            if not doi.startswith(prefix) or not re.fullmatch(
                r"10\.\d+/[a-z0-9._/-]+", doi
            ):
                continue
            row = candidate(work, seen, source="datacite_repo")
            if row:
                rows.append(row)
        yield rows
        nxt = page["meta"].get("next_cursor")
        if not page["results"] or nxt == cursor:
            break
        cursor = nxt


def crossref_links(client, rows):
    page = client.get(
        "https://api.crossref.org/works",
        {
            "filter": ",".join("doi:" + row["doi"] for row in rows),
            "select": "DOI,relation",
            "rows": len(rows),
        },
    )
    relations = {
        normalize_doi(item["DOI"]): item.get("relation") or {}
        for item in page["message"]["items"]
    }
    for row in rows:
        doi = row["doi"]
        relation = relations.get(doi, {})
        ids = [
            item["id"]
            for key in ("is-supplemented-by", "has-part", "references")
            for item in relation.get(key, [])
            if item.get("id")
        ]
        urls = [link["url"] for link in dataset_links(" ".join(ids))]
        if any(normalize_doi(i).startswith(doi + ".s") for i in ids):
            articles = client.get(
                "https://api.figshare.com/v2/articles", {"resource_doi": doi}
            )
            urls.extend(
                f"https://figshare.com/articles/{item['id']}"
                for item in articles
                if normalize_doi(item.get("resource_doi")) == doi
            )
        if urls:
            row["source_urls"] = sorted(set(urls))
            yield row


def europe_links(client, rows):
    for row in rows:
        if not row.pop("supplement"):
            url = EU + row["pmcid"] + "/fullTextXML?format=xml"
            try:
                with client.session.get(url, stream=True, timeout=15) as r:
                    r.raise_for_status()
                    xml = b"".join(islice(r.iter_content(1 << 18), 64))
                    links = dataset_links(xml.decode(errors="ignore"))
            except requests.RequestException as exc:
                print(
                    f"Skipping {row['pmcid']} ({type(exc).__name__})", file=sys.stderr
                )
                continue
            if not links:
                continue
            row["source_urls"] = [link["url"] for link in links]
        yield row


def candidates(client, journals, args, counts):
    seen = set()
    pages, resolve = (
        (non_pmc_pages, crossref_links)
        if args.non_pmc
        else (europe_pages, europe_links)
    )
    streams = [pages(client, j, args, seen) for j in journals]
    for group in zip_longest(*streams, fillvalue=()):
        rows = [row for page in group for row in page]
        if not rows:
            continue
        existing = existing_keys(rows)
        pending = []
        for page in group:
            new = [
                r
                for r in page
                if r["pmcid"] not in existing and r["doi"] not in existing
            ]
            pending.append(resolve(client, new) if new else ())
        for batch in zip_longest(*pending):
            for journal, row in zip(journals, batch):
                if row:
                    counts[journal] += 1
                    yield row


def main(argv=None):
    parser = parser_for(
        "Queue open-access papers with supplements or public datasets.", 10
    )
    parser.add_argument(
        "--non-pmc",
        action="store_true",
        help="Find papers without PMC IDs via OpenAlex, Crossref and Figshare",
    )
    parser.add_argument("--since-year", type=int, default=2024)
    parser.add_argument(
        "--journals",
        nargs="+",
        default=list(PREFIXES),
        help="Space- or comma-separated families: " + ", ".join(PREFIXES),
    )
    parser.set_defaults(limit=1000)
    args = parser.parse_args(argv)
    validate(parser, args)
    if not 1900 <= args.since_year <= date.today().year:
        parser.error("Expected a publication year between 1900 and the current year")
    journals = dict.fromkeys(
        j.strip().lower() for group in args.journals for j in group.split(",")
    )
    if journals.keys() - PREFIXES.keys():
        parser.error("Choose journals from " + ", ".join(PREFIXES))
    client = MetadataClient()
    counts = Counter()
    inserted = 0
    try:
        stream = islice(candidates(client, journals, args, counts), args.limit)
        while batch := list(islice(stream, 1000)):
            if not args.dry_run:
                inserted += insert_batch(batch)
    finally:
        client.session.close()
    print(
        f"{'Dry run' if args.dry_run else 'Complete'}: {counts.total()} eligible, "
        f"{inserted} inserted, by journal family {dict(counts)}"
    )


if __name__ == "__main__":
    main()
