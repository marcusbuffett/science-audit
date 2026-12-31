"""Read-only OpenAlex expansion. Run from repo root with PYTHONPATH=.

Dry runs perform discovery only. Downloads reuse existing paper assets.
Use --scan-v9 alone to scan previously downloaded assets in the output directory.
"""

import argparse
import hashlib
import json
import logging
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from lxml import html
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scripts import audit_db
from scripts.lib import blood_runner, external_repos, fetch

LOG = logging.getLogger(__name__)
PUBLISHERS = {
    "10.1038": "Nature Portfolio",
    "10.7554": "eLife",
    "10.1371": "PLOS",
    "10.1126": "Science",
    "10.1016": "Elsevier",
    "10.1073": "PNAS",
}


def doi(value):
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", (value or "").strip().lower())


def seeds(args):
    with audit_db.connect() as conn:
        conn.read_only = True
        return conn.execute(
            """
            SELECT p.pmcid,p.doi FROM papers p JOIN findings f ON f.paper_id=p.pmcid
            WHERE f.effective_verdict='confirmed'
              AND (f.effective_severity='critical' OR (%s='high' AND f.effective_severity='high'))
              AND (%s OR p.pmcid=ANY(%s))
            GROUP BY p.pmcid,p.doi ORDER BY max(f.created_at) DESC,p.pmcid LIMIT %s
        """,
            (args.min_severity, not args.pmcid, args.pmcid, args.limit_seeds),
        ).fetchall()


class OpenAlex(requests.Session):
    def __init__(self):
        super().__init__()
        email = audit_db.require_env("UNPAYWALL_EMAIL")
        self.headers["User-Agent"] = f"ScienceAudit/1.0 (mailto:{email})"
        self.params.update(
            api_key=audit_db.require_env("OPENALEX_API_KEY"), mailto=email
        )
        self.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=1,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )

    def lookup(self, path, **params):
        try:
            response = self.get(
                "https://api.openalex.org/" + path, params=params, timeout=30
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            # Request exception strings contain the API key.
            LOG.warning(
                "OpenAlex %s failed (%s, %s)",
                path,
                type(exc).__name__,
                getattr(exc.response, "status_code", None),
            )
            return None


def eligible(profile, institutions):
    if profile.get("orcid"):
        return True
    count = profile.get("works_count")
    if count is None or count > 400:
        return False
    ids = {i.get("id") for i in profile.get("last_known_institutions") or []}
    ids.update(
        a["institution"].get("id")
        for a in profile.get("affiliations") or []
        if a.get("institution")
    )
    return bool((ids - {None}) & institutions)


def authors(api, rows, include_first):
    profiles = {}
    accepted = {}
    for seed in rows:
        key = (
            "https://doi.org/" + doi(seed["doi"])
            if seed["doi"]
            else "pmcid:" + seed["pmcid"]
        )
        work = api.lookup("works/" + quote(key, safe=":/"), select="authorships")
        if not work:
            continue
        for entry in work["authorships"]:
            position = entry.get("author_position")
            if not (
                entry.get("is_corresponding")
                or position == "last"
                or (include_first and position == "first")
            ):
                continue
            aid = (entry["author"].get("id") or "").split("/")[-1]
            if not re.fullmatch(r"A[1-9]\d*", aid):
                LOG.warning("%s skipped missing author ID", seed["pmcid"])
                continue
            if aid not in profiles:
                profiles[aid] = api.lookup("authors/" + aid)
            profile = profiles[aid]
            # Only this author's affiliations on this seed count as a match.
            institutions = {i.get("id") for i in entry["institutions"]}
            if not profile or not eligible(profile, institutions):
                LOG.warning(
                    "%s skipped ambiguous %s works_count=%s",
                    seed["pmcid"],
                    aid,
                    (profile or {}).get("works_count"),
                )
                continue
            accepted.setdefault(aid, []).append(seed["pmcid"])
    return accepted


def candidate(work):
    ids = work.get("ids") or {}
    key = doi(work.get("doi") or ids.get("doi"))
    match = re.search(r"(?:^|/)(?:PMC)?(\d+)/?$", ids.get("pmcid") or "", re.IGNORECASE)
    pmcid = "PMC" + match[1] if match else None
    if not key and not pmcid:
        return None
    publisher = PUBLISHERS.get(key.partition("/")[0])
    if key.startswith("10.1016/j.cell."):
        publisher = "Cell"
    return {
        "doi": key or None,
        "pmcid": pmcid,
        "title": work.get("title"),
        "citations": work["cited_by_count"],
        "publisher": publisher,
        "openalex": work["id"],
    }


def annotate(papers):
    dois = list({p["doi"] for p in papers if p["doi"]})
    ids = list({p["pmcid"] for p in papers if p["pmcid"]})
    with audit_db.connect() as conn:
        conn.read_only = True
        matches = conn.execute(
            """
            SELECT lower(doi) AS doi, pmcid FROM grade_s_candidates
            WHERE lower(doi)=ANY(%s) OR pmcid=ANY(%s)
        """,
            (dois, ids),
        ).fetchall()
        by_doi = {m["doi"]: m["pmcid"] for m in matches if m["doi"]}
        grade = {m["pmcid"] for m in matches}
        audited = conn.execute(
            """
            SELECT lower(doi) AS doi,pmcid FROM papers
            WHERE lower(doi)=ANY(%s) OR pmcid=ANY(%s)
        """,
            (dois, ids + list(grade)),
        ).fetchall()
    audited_ids = {m["pmcid"] for m in audited}
    audited_dois = {m["doi"] for m in audited if m["doi"]}
    for p in papers:
        pmc = p["pmcid"] or by_doi.get(p["doi"])
        p.update(
            in_grade_s_candidates=pmc in grade or p["doi"] in by_doi,
            audited=pmc in audited_ids or p["doi"] in audited_dois,
        )
        if pmc and re.fullmatch(r"PMC\d+", pmc):
            p["pmcid"] = pmc
        p.update(
            has_pmcid=bool(p["pmcid"]),
            non_pmc_publisher_doi=bool(p["doi"] and not p["pmcid"]),
        )


def harvest(api, selected, rows, args):
    excluded = {v for s in rows for v in (doi(s["doi"]), s["pmcid"]) if v}
    cursors = dict.fromkeys(selected, "*")
    seen = {aid: set() for aid in selected}
    found = {}
    while cursors:
        page = []
        for aid, cursor in list(cursors.items()):
            result = api.lookup(
                "works",
                filter="author.id:" + aid,
                sort="cited_by_count:desc",
                cursor=cursor,
                select="id,doi,ids,title,cited_by_count",
                **{"per-page": 100},
            )
            following = result and result["meta"].get("next_cursor")
            if following and following != cursor:
                cursors[aid] = following
            else:
                del cursors[aid]
            for work in (result or {}).get("results", []):
                paper = candidate(work)
                if paper:
                    page.append((aid, paper))
        if page:
            annotate([p for _, p in page])
        for aid, p in page:
            if (
                p["doi"] in excluded
                or p["pmcid"] in excluded
                or (p["audited"] and not args.include_audited)
            ):
                continue
            key = p["doi"] or p["pmcid"]
            if key in seen[aid] or len(seen[aid]) >= args.max_papers_per_author:
                continue
            seen[aid].add(key)
            item = found.setdefault(key, dict(p, authors={}))
            item["authors"][aid] = selected[aid]
            if len(seen[aid]) >= args.max_papers_per_author:
                cursors.pop(aid, None)
    return sorted(found.values(), key=lambda p: -p["citations"])


def publisher_figures(pkg, article, errors):
    """Collect direct figure images from Nature/eLife article HTML."""
    tree = html.fromstring(article.encode())
    urls = tree.xpath("//figure//img/@data-src | //figure//img/@src")
    for index, url in enumerate(dict.fromkeys(urls)):
        if index >= 48:
            break
        if url.startswith("//"):
            url = "https:" + url
        parsed = urlparse(url)
        suffix = Path(parsed.path).suffix.lower()
        if (
            parsed.scheme != "https"
            or parsed.hostname
            not in {
                "media.springernature.com",
                "static-content.springer.com",
                "cdn.elifesciences.org",
            }
            or suffix not in fetch.FIGURES
        ):
            continue
        try:
            pkg._download_bounded(url, f"figure-{index}{suffix}")
        except (requests.RequestException, ValueError, OSError) as exc:
            errors.append({"url": url, "error": type(exc).__name__})


def download(p, root):
    documents = []
    errors = p["errors"] = []
    if p["doi"]:
        publisher = root / "publisher"
        publisher.mkdir(parents=True, exist_ok=True)
        pkg = fetch.Package(publisher)
        try:
            urls = pkg._discover_publisher_book_urls(
                p, include_xml=False, on_article=documents.append, strict=True
            )
            pkg.fetch_tables(urls, errors=errors)
            if not p["pmcid"]:
                for article in documents:
                    publisher_figures(pkg, article, errors)
        except (requests.RequestException, ValueError, OSError) as exc:
            errors.append({"publisher": type(exc).__name__})
        finally:
            pkg.session.close()
    if p["pmcid"]:
        pmc = root / "pmc"
        pmc.mkdir(parents=True, exist_ok=True)
        try:
            fetch.Package(pmc).fetch(p, fetch_publisher_books=False)
        except fetch.FetchError as exc:
            errors.append({"pmc": str(exc)})
        documents.extend(
            f.read_bytes() for f in pmc.iterdir() if f.suffix.lower() in fetch.XML
        )
    client = external_repos.RepositoryClient(root / "repos")
    links = {}
    try:
        for doc in documents:
            for link in external_repos.extract_repo_links(doc):
                links[link["url"]] = link
        p["repositories"] = [r for link in links.values() for r in client.fetch(link)]
    finally:
        client.close()


def process(p, args):
    key = p["doi"] or p["pmcid"]
    slug = (
        re.sub(r"[^\w.-]", "_", key)[:100]
        + "-"
        + hashlib.sha256(key.encode()).hexdigest()[:12]
    )
    root = args.output / "assets" / slug
    p["assets"] = []
    books = []
    xml = []
    if args.download_assets and not any(f.is_file() for f in root.rglob("*")):
        try:
            download(p, root)
        except Exception as exc:  # noqa: BLE001 -- retain usable files from partial downloads
            LOG.warning("%s download failed: %s", key, type(exc).__name__)
            p.setdefault("errors", []).append({"download": type(exc).__name__})
    elif not root.is_dir():
        p["errors"] = [{"scan": "missing asset directory"}]
    try:
        seen = set()
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            p["assets"].append(
                {"path": str(path.relative_to(args.output)), "sha256": digest}
            )
            if path.suffix.lower() in fetch.BOOKS and digest not in seen:
                if path.suffix.lower() == ".xlsx" and not zipfile.is_zipfile(path):
                    p.setdefault("invalid_workbooks", []).append(path.name)
                    continue
                books.append(path)
                seen.add(digest)
            if path.suffix.lower() in fetch.XML:
                xml.append(path)
        p["workbooks"] = len(books)
        if args.scan_v9 and books:
            return [
                dict(
                    paper=key,
                    pmcid=p["pmcid"],
                    citations=p["citations"],
                    high_signal_rule=h["rule"] in blood_runner.V9_RULES,
                    **h,
                )
                for h in blood_runner.scan_paper(root, mode="workbook")
            ]
    except Exception as exc:  # noqa: BLE001 -- isolate malformed public files per paper
        LOG.warning("%s failed: %s", key, type(exc).__name__)
        p.setdefault("errors", []).append({"processing": type(exc).__name__})
    return []


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-severity", choices=["critical", "high"], default="critical"
    )
    parser.add_argument(
        "--pmcid", action="extend", nargs="+", default=[], type=str.upper
    )
    parser.add_argument("--limit-seeds", type=positive)
    parser.add_argument("--max-papers-per-author", type=positive, default=100)
    parser.add_argument("--output", type=Path, default=Path("blast_radius"))
    for flag in (
        "download-assets",
        "scan-v9",
        "include-audited",
        "include-first-author",
        "dry-run",
    ):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    rows = seeds(args)
    with OpenAlex() as api:
        selected = authors(api, rows, args.include_first_author)
        papers = harvest(api, selected, rows, args)
    print(
        f"seeds={len(rows)} authors={len(selected)} siblings={len(papers)}", flush=True
    )
    if args.dry_run:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    hits = []
    manifest = args.output / "blast_radius.jsonl"
    if manifest.exists() and (args.download_assets or args.scan_v9):
        with manifest.open() as previous:
            cached = {
                r["openalex"]: r for r in map(json.loads, previous) if "openalex" in r
            }
        for paper in papers:
            old = cached.get(paper.get("openalex"), {})
            for field in ("repositories", "errors"):
                if field in old:
                    paper[field] = [
                        item
                        for item in old[field]
                        if "processing" not in item and "scan" not in item
                    ]
    with (
        manifest.open("w") as out,
        ThreadPoolExecutor(4) as pool,
    ):
        results = (
            pool.map(lambda p: process(p, args), papers)
            if args.download_assets or args.scan_v9
            else ([] for _ in papers)
        )
        for p, leads in zip(papers, results):
            print(json.dumps(p), file=out, flush=True)
            hits.extend(leads)
    if args.scan_v9:
        hits.sort(key=lambda h: (not h["high_signal_rule"], -h["citations"]))
        with (args.output / "blast_radius_hits.jsonl").open("w") as out:
            for h in hits:
                print(json.dumps(h, default=str), file=out)
    print(
        "workbooks=",
        sum(p.get("workbooks", 0) for p in papers),
        "batch_v9=",
        sum(h["high_signal_rule"] for h in hits),
        "papers_with_errors=",
        sum(bool(p.get("errors")) for p in papers),
    )


if __name__ == "__main__":
    main()
