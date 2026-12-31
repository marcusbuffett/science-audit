"""Unit and scratch-DB tests for scripts/harvest_open_data_repos.py."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import psycopg
import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_db_invariants, harvest_open_data_repos as harvester  # noqa: E402
from scripts.lib import blood_runner as worker  # noqa: E402
from scripts.lib import fetch as py_fetch  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_work(
    *,
    doi: str = "10.1126/science.abc1234",
    pmcid: str | None = None,
    pmid: str | None = "https://pubmed.ncbi.nlm.nih.gov/38123456",
    title: str = "Single-cell multi-omic atlas of human immune response",
    journal: str = "Science",
    issns: list[str] | None = None,
    year: int = 2024,
    citations: int = 120,
    domain: str = "Life Sciences",
    topic: str = "Immunology",
    work_type: str = "article",
    has_pdf: bool = True,
) -> dict[str, Any]:
    ids: dict[str, Any] = {"doi": f"https://doi.org/{doi}"}
    if pmcid:
        ids["pmcid"] = pmcid
    if pmid:
        ids["pmid"] = pmid
    return {
        "id": "https://openalex.org/W9990001",
        "doi": f"https://doi.org/{doi}",
        "ids": ids,
        "title": title,
        "type": work_type,
        "publication_year": year,
        "cited_by_count": citations,
        "primary_location": {
            "source": {
                "display_name": journal,
                "issn": issns if issns is not None else ["0036-8075"],
                "issn_l": (issns[0] if issns else "0036-8075"),
            }
        },
        "primary_topic": {
            "display_name": topic,
            "domain": {"display_name": domain},
        },
        "has_content": {"pdf": has_pdf},
        "open_access": {"oa_url": "https://example.org/paper.pdf" if has_pdf else None},
    }


def _make_candidate(
    *,
    doi: str = "10.1126/science.abc1234",
    pmcid: str | None = None,
    has_real_pmcid: bool = False,
    pmid: str | None = "38123456",
    journal: str = "Science",
    year: int = 2024,
    citations: int = 150,
    source_urls: list[str] | None = None,
    repos: list[str] | None = None,
    spreadsheet_count: int = 3,
    archive_count: int = 0,
    priority_score: float = 21500.0,
) -> harvester.HarvestCandidate:
    cid = pmcid or harvester.synthetic_doi_pmcid(doi)
    assert cid is not None
    urls = source_urls if source_urls is not None else ["https://doi.org/10.5281/zenodo.1234567"]
    rep = repos if repos is not None else ["zenodo"]
    return harvester.HarvestCandidate(
        doi=doi,
        pmcid=cid,
        has_real_pmcid=has_real_pmcid,
        pmid=pmid,
        title="Test high-impact study",
        journal=journal,
        issns=["0036-8075"],
        year=year,
        citations=citations,
        domain="Life Sciences",
        primary_topic="Immunology",
        has_oa_pdf=True,
        flagship_tier=1,
        source_urls=urls,
        repos=rep,
        relation_types=["IsSupplementTo"],
        discovery_paths=["datacite"],
        verified_file_count=spreadsheet_count + archive_count,
        spreadsheet_count=spreadsheet_count,
        archive_count=archive_count,
        total_verified_bytes=4096,
        sample_files=[{"name": "source_data.xlsx", "ext": ".xlsx", "size": 4096, "repo": rep[0]}],
        files_verified=True,
        predicted_grade="S",
        priority_score=priority_score,
        harvested_at="2026-12-31T00:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# 1. Repo URL / DOI Parsing & 100% Compatibility with fetch.rs REPOS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected_repo", "expected_url"),
    [
        ("10.5061/dryad.7rh4625", "dryad", "https://doi.org/10.5061/dryad.7rh4625"),
        ("https://doi.org/10.5061/dryad.hhmgqnkm1.", "dryad", "https://doi.org/10.5061/dryad.hhmgqnkm1"),
        ("10.5281/zenodo.8437424", "zenodo", "https://doi.org/10.5281/zenodo.8437424"),
        ("https://zenodo.org/records/10448086", "zenodo", "https://doi.org/10.5281/zenodo.10448086"),
        ("https://zenodo.org/record/999111", "zenodo", "https://doi.org/10.5281/zenodo.999111"),
        ("10.6084/m9.figshare.6849656.v2", "figshare", "https://doi.org/10.6084/m9.figshare.6849656.v2"),
        ("10.6084/m9.figshare.4335539", "figshare", "https://doi.org/10.6084/m9.figshare.4335539"),
        ("https://figshare.com/articles/dataset/foo/12345678/3", "figshare", "https://doi.org/10.6084/m9.figshare.12345678.v3"),
        ("10.7910/DVN/ABC123", "dataverse", "https://doi.org/10.7910/dvn/abc123"),
        ("https://doi.org/10.7910/dvn/xyz789/file1", "dataverse", "https://doi.org/10.7910/dvn/xyz789"),
        ("10.17605/OSF.IO/SP8K2", "osf", "https://doi.org/10.17605/osf.io/sp8k2"),
        ("https://osf.io/ntzgc/", "osf", "https://doi.org/10.17605/osf.io/ntzgc"),
    ],
)
def test_parse_repo_reference_matches_fetch_rs_and_python_fetch(
    raw: str, expected_repo: str, expected_url: str
) -> None:
    ref = harvester.parse_repo_reference(raw)
    assert ref is not None
    assert ref.repo == expected_repo
    assert ref.canonical_url == expected_url
    # Must match crates/batch-worker/src/fetch.rs REPOS regex directly
    assert harvester.FETCH_RS_REPOS_RX.search(ref.canonical_url) is not None
    # Must also parse cleanly via scripts/lib/fetch.py dataset_links(..., stored=True)
    py_links = py_fetch.dataset_links(ref.canonical_url, stored=True)
    assert any(link["repo"] == expected_repo for link in py_links), (
        f"scripts/lib/fetch.py did not recognize {ref.canonical_url}: {py_links}"
    )


def test_parse_repo_reference_rejects_figshare_collections_and_github() -> None:
    # Figshare collections (m9.figshare.c.<id>) do NOT match fetch.rs REPOS
    assert harvester.parse_repo_reference("10.6084/m9.figshare.c.123456") is None
    assert harvester.parse_repo_reference("https://github.com/org/repo") is None
    assert harvester.parse_repo_reference("10.1038/s41586-024-00001-1") is None
    assert harvester.parse_repo_reference("") is None


def test_fetch_rs_source_still_contains_expected_repos_regex() -> None:
    """Guardrail ensuring our regex stays aligned with crates/batch-worker/src/fetch.rs."""
    fetch_rs = (ROOT / "crates/batch-worker/src/fetch.rs").read_text()
    for token in (
        r"10\.5281/zenodo\.",
        r"10\.6084/m9\.figshare\.",
        r"osf\.io/",
        r"10\.5061/dryad\.",
        r"10\.7910/dvn/",
    ):
        assert token in fetch_rs


# ---------------------------------------------------------------------------
# 2. valid_identifier() and synthetic_doi_pmcid() (matching fetch.rs)
# ---------------------------------------------------------------------------


def test_valid_identifier_and_synthetic_doi_pmcid() -> None:
    assert harvester.valid_identifier("PMC1234567")
    assert harvester.valid_identifier("PMID38123456")
    assert harvester.valid_identifier("DOI_10.1126_science.abc1234")

    assert not harvester.valid_identifier("")
    assert not harvester.valid_identifier("PMC")
    assert not harvester.valid_identifier("PMC123abc")
    assert not harvester.valid_identifier("DOI_")
    assert not harvester.valid_identifier("DOI_10.1000_foo..bar")
    assert not harvester.valid_identifier("DOI_10.1000/slash")
    assert not harvester.valid_identifier("DOI_" + "a" * 252)

    # Sanitizes slashes, parentheses, colons, and collapses ".."
    cid = harvester.synthetic_doi_pmcid("https://doi.org/10.1016/S0140-6736(24)00123-X")
    assert cid == "DOI_10.1016_s0140-6736_24_00123-x"
    assert harvester.valid_identifier(cid)

    cid_dots = harvester.synthetic_doi_pmcid("10.1000/foo..bar...baz")
    assert cid_dots == "DOI_10.1000_foo.bar.baz"
    assert harvester.valid_identifier(cid_dots)

    # OpenAlex pmcid URL format (numeric suffix without "PMC") + standard formats
    assert harvester.normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/8371605") == "PMC8371605"
    assert harvester.normalize_pmcid("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8371605/") == "PMC8371605"
    assert harvester.normalize_pmcid("pmc12345") == "PMC12345"
    assert harvester.normalize_pmcid("") is None

    # Too long (>255) returns None
    assert harvester.synthetic_doi_pmcid("10.1000/" + "x" * 260) is None


# ---------------------------------------------------------------------------
# 3. DataCite & Native Feed Extraction
# ---------------------------------------------------------------------------


def test_extract_datacite_article_links_unrestricted_prefixes() -> None:
    records = [
        {
            "id": "10.5281/zenodo.1111111",
            "attributes": {
                "doi": "10.5281/zenodo.1111111",
                "relatedIdentifiers": [
                    {
                        "relationType": "IsSupplementTo",
                        "relatedIdentifierType": "DOI",
                        "relatedIdentifier": "https://doi.org/10.1021/jacs.4c01234",  # ACS (non-12-prefix!)
                    },
                    {
                        "relationType": "IsSupplementTo",
                        "relatedIdentifierType": "URL",
                        "relatedIdentifier": "https://github.com/org/repo",  # ignored (URL)
                    },
                    {
                        "relationType": "IsDerivedFrom",
                        "relatedIdentifierType": "DOI",
                        "relatedIdentifier": "10.5281/zenodo.1111110",  # ignored (repo DOI)
                    },
                ],
            },
        },
        {
            "id": "10.5061/dryad.abc999",
            "attributes": {
                "doi": "10.5061/dryad.abc999",
                "relatedIdentifiers": [
                    {
                        "relationType": "IsCitedBy",
                        "relatedIdentifierType": "DOI",
                        "relatedIdentifier": "10.1093/molbev/msae001",  # Oxford
                    },
                    {
                        "relationType": "IsPartOf",
                        "relatedIdentifierType": "DOI",
                        "relatedIdentifier": "10.1002/adma.202400001",  # ignored relation
                    },
                ],
            },
        },
    ]
    links = harvester.extract_datacite_article_links(records)
    assert [(d, r.repo, r.canonical_url, rel) for d, r, rel in links] == [
        ("10.1021/jacs.4c01234", "zenodo", "https://doi.org/10.5281/zenodo.1111111", "IsSupplementTo"),
        ("10.1093/molbev/msae001", "dryad", "https://doi.org/10.5061/dryad.abc999", "IsCitedBy"),
    ]


# ---------------------------------------------------------------------------
# 4. Async Repo Metadata Verification Across All 5 Repos (Mocked HTTP)
# ---------------------------------------------------------------------------


def test_verify_repo_ref_all_five_repositories_and_size_filtering() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://zenodo.org/api/records/8437424":
            return httpx.Response(
                200,
                json={
                    "files": [
                        {"key": "Source_Data_Fig1.xlsx", "size": 500_000},
                        {"key": "TooBig.csv", "size": 65 * 1024 * 1024},  # > 60 MB skipped
                        {"key": "README.md", "size": 1024},
                        {"key": "Empty.tsv", "size": 0},  # 0-byte skipped
                    ]
                },
            )
        if url == "https://api.figshare.com/v2/articles/6849656/versions/2":
            return httpx.Response(
                200,
                json={
                    "files": [
                        {"name": "Supplemental_Tables.zip", "size": 8_000_000},
                        {"name": "panel.csv", "size": 12_000},
                    ]
                },
            )
        if url == "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.7rh4625":
            return httpx.Response(
                200,
                json={"_links": {"stash:version": {"href": "/api/v2/versions/124910"}}},
            )
        if url == "https://datadryad.org/api/v2/versions/124910/files":
            return httpx.Response(
                200,
                json={
                    "_embedded": {
                        "stash:files": [
                            {"path": "measurements.xls", "size": 220_000},
                            {"path": "script.R", "size": 3_000},
                        ]
                    }
                },
            )
        if url == "https://api.osf.io/v2/nodes/sp8k2/files/osfstorage/":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "attributes": {"kind": "folder", "name": "Data"},
                            "relationships": {
                                "files": {
                                    "links": {
                                        "related": {
                                            "href": "https://api.osf.io/v2/nodes/sp8k2/files/osfstorage/folder1/"
                                        }
                                    }
                                }
                            },
                        }
                    ],
                    "links": {"next": None},
                },
            )
        if url == "https://api.osf.io/v2/nodes/sp8k2/files/osfstorage/folder1/":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "attributes": {"kind": "file", "name": "trial_outcomes.xlsm", "size": 95_000},
                            "links": {"download": "https://files.osf.io/v1/resources/sp8k2/dl"},
                        }
                    ],
                    "links": {"next": None},
                },
            )
        if url.startswith("https://dataverse.harvard.edu/api/datasets/:persistentId/"):
            qs = parse_qs(urlparse(url).query)
            assert qs["persistentId"] == ["doi:10.7910/DVN/ABC123"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "latestVersion": {
                            "files": [
                                {
                                    "restricted": True,
                                    "dataFile": {
                                        "id": 1,
                                        "originalFileName": "secret.xlsx",
                                        "filesize": 10_000,
                                    },
                                },
                                {
                                    "restricted": False,
                                    "dataFile": {
                                        "id": 2,
                                        "originalFileName": "public_cohort.tsv",
                                        "filesize": 45_000,
                                    },
                                },
                            ]
                        }
                    }
                },
            )
        if url == "https://zenodo.org/api/records/9999999":
            return httpx.Response(
                200,
                json={"files": [{"key": "model_weights.pt", "size": 10_000_000}]},
            )
        return httpx.Response(404)

    async def _run() -> None:
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with harvester.PoliteAsyncClient(
            concurrency=5,
            min_interval_by_host={
                h: 0.0
                for h in (
                    "zenodo.org",
                    "api.figshare.com",
                    "datadryad.org",
                    "api.osf.io",
                    "dataverse.harvard.edu",
                )
            },
            client=mock_client,
        ) as http:
            zen = await harvester.verify_repo_ref(
                http, harvester.parse_repo_reference("10.5281/zenodo.8437424")
            )
            assert zen.verified
            assert zen.spreadsheet_count == 1
            assert zen.archive_count == 0
            assert [f.name for f in zen.files] == ["Source_Data_Fig1.xlsx"]

            fig = await harvester.verify_repo_ref(
                http, harvester.parse_repo_reference("10.6084/m9.figshare.6849656.v2")
            )
            assert fig.verified
            assert fig.spreadsheet_count == 1
            assert fig.archive_count == 1

            dry = await harvester.verify_repo_ref(
                http, harvester.parse_repo_reference("10.5061/dryad.7rh4625")
            )
            assert dry.verified
            assert dry.spreadsheet_count == 1
            assert [f.name for f in dry.files] == ["measurements.xls"]

            osf = await harvester.verify_repo_ref(
                http, harvester.parse_repo_reference("10.17605/osf.io/sp8k2")
            )
            assert osf.verified
            assert osf.spreadsheet_count == 1
            assert [f.name for f in osf.files] == ["trial_outcomes.xlsm"]

            dvn = await harvester.verify_repo_ref(
                http, harvester.parse_repo_reference("10.7910/dvn/abc123")
            )
            assert dvn.verified
            assert dvn.spreadsheet_count == 1
            assert [f.name for f in dvn.files] == ["public_cohort.tsv"]

            non_tab = await harvester.verify_repo_ref(
                http, harvester.parse_repo_reference("10.5281/zenodo.9999999")
            )
            assert not non_tab.verified
            assert non_tab.files == []

        await mock_client.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Super-Linear Priority Score Bounds & Monotonicity ([18000, 25000])
# ---------------------------------------------------------------------------


def test_priority_score_bounds_and_monotonicity() -> None:
    # Extreme boundary checks
    floor = harvester.compute_priority_score(
        citations=0, year=1980, flagship_tier=0, spreadsheet_count=0, current_year=2026
    )
    ceiling = harvester.compute_priority_score(
        citations=10_000_000,
        year=2026,
        flagship_tier=1,
        spreadsheet_count=500,
        archive_count=50,
        repo_count=4,
        current_year=2026,
    )
    assert floor == 18000.0
    assert ceiling <= 25000.0
    assert ceiling > 24500.0

    # Strict monotonicity in citations, flagship tier, recency, spreadsheet count, and multi-repo
    s_low_c = harvester.compute_priority_score(
        citations=20, year=2023, flagship_tier=0, spreadsheet_count=2, current_year=2026
    )
    s_mid_c = harvester.compute_priority_score(
        citations=200, year=2023, flagship_tier=0, spreadsheet_count=2, current_year=2026
    )
    s_hi_c = harvester.compute_priority_score(
        citations=2000, year=2023, flagship_tier=0, spreadsheet_count=2, current_year=2026
    )
    assert 18000.0 < s_low_c < s_mid_c < s_hi_c < 25000.0

    s_tier2 = harvester.compute_priority_score(
        citations=200, year=2023, flagship_tier=2, spreadsheet_count=2, current_year=2026
    )
    s_tier1 = harvester.compute_priority_score(
        citations=200, year=2023, flagship_tier=1, spreadsheet_count=2, current_year=2026
    )
    assert s_mid_c < s_tier2 < s_tier1 <= 25000.0

    s_older = harvester.compute_priority_score(
        citations=100, year=2016, flagship_tier=0, spreadsheet_count=1, current_year=2026
    )
    s_recent = harvester.compute_priority_score(
        citations=100, year=2025, flagship_tier=0, spreadsheet_count=1, current_year=2026
    )
    assert s_older < s_recent

    s_more_sheets = harvester.compute_priority_score(
        citations=100, year=2024, flagship_tier=0, spreadsheet_count=8, current_year=2026
    )
    s_one_sheet = harvester.compute_priority_score(
        citations=100, year=2024, flagship_tier=0, spreadsheet_count=1, current_year=2026
    )
    assert s_one_sheet < s_more_sheets

    s_multi_repo = harvester.compute_priority_score(
        citations=100, year=2024, flagship_tier=0, spreadsheet_count=2, repo_count=2, current_year=2026
    )
    s_single_repo = harvester.compute_priority_score(
        citations=100, year=2024, flagship_tier=0, spreadsheet_count=2, repo_count=1, current_year=2026
    )
    assert s_single_repo < s_multi_repo


# ---------------------------------------------------------------------------
# 6. End-to-End Mocked Harvest + Resumable Cache
# ---------------------------------------------------------------------------


def test_run_harvest_both_modes_and_resumable_cache(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if url.startswith("https://api.openalex.org/works"):
            qs = parse_qs(urlparse(url).query)
            flt = qs.get("filter", [""])[0]
            if "doi:" in flt:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            _make_work(
                                doi="10.1016/j.cell.2024.01.001",
                                journal="Cell",
                                issns=["0092-8674"],
                                citations=85,
                                year=2024,
                            ),
                            _make_work(
                                doi="10.1021/jacs.4c00555",
                                journal="Journal of the American Chemical Society",
                                issns=["0002-7863"],
                                citations=45,
                                year=2024,
                                domain="Physical Sciences",
                            ),
                        ]
                    },
                )
            # Path B flagship query
            return httpx.Response(
                200,
                json={
                    "meta": {"next_cursor": None},
                    "results": [
                        _make_work(
                            doi="10.1126/science.abc1234",
                            journal="Science",
                            issns=["0036-8075"],
                            citations=310,
                            year=2024,
                        )
                    ],
                },
            )
        if url.startswith("https://api.datacite.org/dois"):
            qs = parse_qs(urlparse(url).query)
            q = qs.get("query", [""])[0]
            if "10.1126/science.abc1234" in q:
                return httpx.Response(
                    200,
                    json={
                        "meta": {"total": 1},
                        "links": {},
                        "data": [
                            {
                                "id": "10.6084/m9.figshare.555111",
                                "attributes": {
                                    "doi": "10.6084/m9.figshare.555111",
                                    "relatedIdentifiers": [
                                        {
                                            "relationType": "IsSupplementTo",
                                            "relatedIdentifierType": "DOI",
                                            "relatedIdentifier": "10.1126/science.abc1234",
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            # Path A broad DataCite query
            return httpx.Response(
                200,
                json={
                    "meta": {"total": 1},
                    "links": {},
                    "data": [
                        {
                            "id": "10.5281/zenodo.777001",
                            "attributes": {
                                "doi": "10.5281/zenodo.777001",
                                "relatedIdentifiers": [
                                    {
                                        "relationType": "IsSupplementTo",
                                        "relatedIdentifierType": "DOI",
                                        "relatedIdentifier": "10.1021/jacs.4c00555",
                                    }
                                ],
                            },
                        }
                    ],
                },
            )
        if url.startswith("https://datadryad.org/api/v2/datasets?"):
            return httpx.Response(
                200,
                json={
                    "_links": {},
                    "_embedded": {
                        "stash:datasets": [
                            {
                                "identifier": "doi:10.5061/dryad.cell001",
                                "_links": {"stash:version": {"href": "/api/v2/versions/9001"}},
                                "relatedWorks": [
                                    {
                                        "relationship": "primary_article",
                                        "identifierType": "DOI",
                                        "identifier": "https://doi.org/10.1016/j.cell.2024.01.001",
                                    }
                                ],
                            }
                        ]
                    },
                },
            )
        if url == "https://datadryad.org/api/v2/versions/9001/files":
            return httpx.Response(
                200,
                json={"_embedded": {"stash:files": [{"path": "Fig1_data.xlsx", "size": 50_000}]}},
            )
        if url.startswith("https://zenodo.org/api/records?"):
            return httpx.Response(200, json={"hits": {"hits": []}, "links": {}})
        if url == "https://zenodo.org/api/records/777001":
            return httpx.Response(
                200,
                json={"files": [{"key": "electrochem.csv", "size": 18_000}]},
            )
        if url == "https://api.figshare.com/v2/articles/555111":
            return httpx.Response(
                200,
                json={"files": [{"name": "Science_SourceData.xlsx", "size": 120_000}]},
            )
        return httpx.Response(404)

    async def _run() -> list[harvester.HarvestCandidate]:
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cache = harvester.HarvestCache(tmp_path / "cache")
        cache.load()
        async with harvester.PoliteAsyncClient(
            concurrency=5,
            min_interval_by_host={
                h: 0.0
                for h in (
                    "api.openalex.org",
                    "api.datacite.org",
                    "zenodo.org",
                    "api.figshare.com",
                    "datadryad.org",
                )
            },
            client=mock_client,
        ) as http:
            cands, _stats = await harvester.run_harvest(
                mode="both",
                repos=["dryad", "zenodo", "figshare"],
                years=[2024],
                min_citations=20,
                recent_flagship_year=2023,
                domain_mode="science",
                verify_files=True,
                concurrency=5,
                limit=50,
                max_datacite_pages=1,
                max_openalex_pages=1,
                cache=cache,
                http_client=http,
            )
        await mock_client.aclose()
        return cands

    cands = asyncio.run(_run())
    assert len(cands) == 3
    # Science (310 cites, Tier 1) should rank #1, Cell (85 cites, Tier 1) #2, JACS (45 cites, Tier 2) #3
    assert [c.doi for c in cands] == [
        "10.1126/science.abc1234",
        "10.1016/j.cell.2024.01.001",
        "10.1021/jacs.4c00555",
    ]
    assert all(18000.0 <= c.priority_score <= 25000.0 for c in cands)
    assert all(harvester.valid_identifier(c.pmcid) for c in cands)

    # Reload cache and confirm resumability preserved all 3 candidates & cursor state
    cache2 = harvester.HarvestCache(tmp_path / "cache")
    cache2.load()
    assert set(cache2.candidates.keys()) == {c.doi for c in cands}
    assert (tmp_path / "cache" / "state.json").is_file()


# ---------------------------------------------------------------------------
# 7. Scratch-DB Atomic Upsert, Preservation, Idempotency & Invariants
# ---------------------------------------------------------------------------


def test_upsert_candidates_scratch_db_semantics_and_invariants(
    scratch_db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_url = os.environ["DATABASE_URL"]
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        conn.execute("TRUNCATE grade_s_candidates")
        # Seed 5 pre-existing rows covering all preservation edge cases:
        # 1) Already scanned_clean WITH has_source_data=TRUE and same URL -> must SKIP
        # 2) Already flagged WITH has_source_data=TRUE and different URL -> attach new URL, keep flagged
        # 3) Existing PMC row scanned_clean with has_source_data=FALSE (and dict source_urls) -> enrich & requeue to pending, preserve pmcid & corpus_source!
        # 4) Existing private biotech row with has_source_data=FALSE -> preserve is_private=TRUE & private_scope='public_biotech'!
        # 5) Existing claimed row with has_source_data=FALSE -> enrich metadata but do NOT break active 'claimed' lease!
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations, corpus_source,
                source_urls, has_source_data, predicted_grade, priority_score,
                scan_status, batch_job_id, claimed_at, is_private, private_scope, impact_signals
            ) VALUES
            (
                'PMC1000001', '10.1038/already-scanned-same', 'Already Scanned Same',
                'Nature', 2023, 200, 'pmc_oa',
                '["https://doi.org/10.5281/zenodo.1001"]'::jsonb, TRUE, 'S', 19000.0,
                'scanned_clean', NULL, NULL, FALSE, NULL, '{"existing": true}'::jsonb
            ),
            (
                'PMC1000002', '10.1038/already-flagged-new-url', 'Already Flagged New URL',
                'Nature', 2023, 180, 'pmc_oa',
                '["https://doi.org/10.5281/zenodo.2001"]'::jsonb, TRUE, 'S', 19000.0,
                'flagged', NULL, NULL, FALSE, NULL, '{"existing": true}'::jsonb
            ),
            (
                'PMC1000003', '10.1073/pnas.xml-only-old', 'XML Only Scanned',
                'PNAS', 2022, 95, 'europe_pmc_ft',
                '{"oa_pdf": "https://example.org/pnas.pdf"}'::jsonb, FALSE, 'A', 120.0,
                'scanned_clean', 'old-job', NOW() - INTERVAL '2 days', FALSE, NULL, '{"prior": 1}'::jsonb
            ),
            (
                'PMC1000004', '10.1056/private-biotech-trial', 'Private Biotech Study',
                'NEJM', 2024, 140, 'pmc_oa',
                '{}'::jsonb, FALSE, 'S', 20000.0,
                'scanned_clean', NULL, NULL, TRUE, 'public_biotech', '{}'::jsonb
            ),
            (
                'PMC1000005', '10.1126/currently-claimed', 'Active Worker Lease',
                'Science', 2024, 110, 'pmc_oa',
                '[]'::jsonb, FALSE, 'S', 18500.0,
                'claimed', 'active-worker-1', NOW() - INTERVAL '5 minutes', FALSE, NULL, '{}'::jsonb
            )
            """
        )
        conn.commit()

        batch = [
            # Matches PMC1000001 by DOI with identical URL -> should skip
            _make_candidate(
                doi="10.1038/already-scanned-same",
                source_urls=["https://doi.org/10.5281/zenodo.1001"],
                priority_score=22000.0,
            ),
            # Matches PMC1000002 by DOI with a brand-new Dryad URL -> should attach without changing 'flagged'
            _make_candidate(
                doi="10.1038/already-flagged-new-url",
                source_urls=["https://doi.org/10.5061/dryad.new2002"],
                repos=["dryad"],
                priority_score=22100.0,
            ),
            # Matches PMC1000003 by DOI (even though candidate has synthetic DOI_ pmcid) -> enrich & requeue!
            _make_candidate(
                doi="10.1073/pnas.xml-only-old",
                source_urls=["https://doi.org/10.6084/m9.figshare.3003"],
                repos=["figshare"],
                citations=160,
                priority_score=21400.0,
            ),
            # Matches private PMC1000004 -> must NEVER clobber is_private/private_scope
            _make_candidate(
                doi="10.1056/private-biotech-trial",
                source_urls=["https://doi.org/10.7910/dvn/priv4004"],
                repos=["dataverse"],
                priority_score=23000.0,
            ),
            # Matches active claimed PMC1000005 -> must keep scan_status='claimed'
            _make_candidate(
                doi="10.1126/currently-claimed",
                source_urls=["https://doi.org/10.17605/osf.io/clm55"],
                repos=["osf"],
                priority_score=21800.0,
            ),
            # Brand-new non-PMC paper -> DOI_ synthetic ID, datacite_repo, pending
            _make_candidate(
                doi="10.1126/science.brandnew999",
                source_urls=["https://doi.org/10.5281/zenodo.999001"],
                repos=["zenodo"],
                priority_score=23456.78,
            ),
            # Brand-new PMC paper -> real PMCID, datacite_repo, pending
            _make_candidate(
                doi="10.7554/elife.88888",
                pmcid="PMC8888888",
                has_real_pmcid=True,
                source_urls=["https://doi.org/10.5061/dryad.elife888"],
                repos=["dryad"],
                priority_score=20500.0,
            ),
        ]

        res = harvester.upsert_candidates(conn, batch, requeue_enriched=True)
        assert res["skipped_already_scanned"] == 1
        assert res["attached_new_urls"] == 1
        assert res["enriched_and_requeued"] == 2  # PMC1000003 + PMC1000004
        assert res["enriched_no_source_data"] == 1  # PMC1000005 (claimed, not requeued)
        assert res["inserted"] == 2

        # Fresh-connection readback verification must succeed
        harvester.verify_upserts_readback(res["_touched_pairs"])

        rows = {
            r["pmcid"]: dict(r)
            for r in conn.execute("SELECT * FROM grade_s_candidates").fetchall()
        }
        # Exact row count: 5 pre-existing + 2 brand-new = 7 (no duplicate DOI_ rows for existing PMCs!)
        assert len(rows) == 7

        # 1) Skipped untouched
        assert rows["PMC1000001"]["priority_score"] == 19000.0
        assert rows["PMC1000001"]["scan_status"] == "scanned_clean"

        # 2) Attached new URL while staying flagged & keeping pmc_oa
        assert rows["PMC1000002"]["scan_status"] == "flagged"
        assert rows["PMC1000002"]["corpus_source"] == "pmc_oa"
        assert set(rows["PMC1000002"]["source_urls"]) == {
            "https://doi.org/10.5281/zenodo.2001",
            "https://doi.org/10.5061/dryad.new2002",
        }
        assert rows["PMC1000002"]["impact_signals"]["existing"] is True
        assert "open_data_repo" in rows["PMC1000002"]["impact_signals"]

        # 3) Enriched XML-only PMC row -> has_source_data=TRUE, requeued to pending, preserved PMC + corpus_source
        r3 = rows["PMC1000003"]
        assert r3["corpus_source"] == "europe_pmc_ft"
        assert r3["has_source_data"] is True
        assert r3["scan_status"] == "pending"
        assert r3["batch_job_id"] is None
        assert r3["claimed_at"] is None
        assert r3["citations"] == 160
        assert r3["priority_score"] == 21400.0
        assert "https://doi.org/10.6084/m9.figshare.3003" in r3["source_urls"]
        assert "https://example.org/pnas.pdf" in r3["source_urls"]
        assert r3["impact_signals"]["prior"] == 1
        assert r3["impact_signals"]["open_data_repo"]["requeued_from_status"] == "scanned_clean"

        # 4) Private biotech flags preserved!
        r4 = rows["PMC1000004"]
        assert r4["is_private"] is True
        assert r4["private_scope"] == "public_biotech"
        assert r4["has_source_data"] is True
        assert r4["scan_status"] == "pending"

        # 5) Active claimed lease preserved!
        r5 = rows["PMC1000005"]
        assert r5["scan_status"] == "claimed"
        assert r5["batch_job_id"] == "active-worker-1"
        assert r5["has_source_data"] is True

        # 6) Brand-new non-PMC row
        r6 = rows["DOI_10.1126_science.brandnew999"]
        assert r6["corpus_source"] == "datacite_repo"
        assert r6["has_source_data"] is True
        assert r6["scan_status"] == "pending"
        assert r6["is_private"] is False
        assert r6["private_scope"] is None
        assert r6["source_urls"] == ["https://doi.org/10.5281/zenodo.999001"]

        # 7) Brand-new PMC row
        r7 = rows["PMC8888888"]
        assert r7["corpus_source"] == "datacite_repo"
        assert r7["has_source_data"] is True
        assert r7["scan_status"] == "pending"

        # Idempotency: second run inserts 0, creates no duplicates
        res2 = harvester.upsert_candidates(conn, batch, requeue_enriched=True)
        assert res2["inserted"] == 0
        assert res2["enriched_and_requeued"] == 0
        assert res2["skipped_already_scanned"] == 2  # PMC1000001 + PMC1000002 now both have all URLs

        # Verify Blood worker can claim the new datacite_repo rows with priority gate >= 18000
        monkeypatch.delenv("BATCH_SCAN_MODE", raising=False)
        monkeypatch.setenv("BATCH_MIN_PRIORITY", "18000")
        claimed = worker.claim(conn, "test-datacite-job", 10, "datacite_repo")
        assert sorted(c["pmcid"] for c in claimed) == [
            "DOI_10.1126_science.brandnew999",
            "PMC8888888",
        ]

        # Run strict DB invariant checks on a fresh tuple-row connection
        with psycopg.connect(db_url, autocommit=True) as inv_conn:
            errors, warnings = check_db_invariants.check_invariants(inv_conn)
        assert errors == []
        assert warnings == []


def test_polite_client_429_circuit_breaker_isolates_hosts() -> None:
    calls = {"dryad": 0, "zenodo": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "datadryad.org":
            calls["dryad"] += 1
            return httpx.Response(429, headers={"Retry-After": "0"})
        calls["zenodo"] += 1
        return httpx.Response(200, json={"files": [{"key": "a.csv", "size": 500}]})

    async def _run() -> None:
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with harvester.PoliteAsyncClient(
            concurrency=4,
            min_interval_by_host={"datadryad.org": 0.0, "zenodo.org": 0.0},
            client=mock_client,
        ) as http:
            # First call hits 429 three times (attempt 0, 1, 2) and opens the breaker
            with pytest.raises(RuntimeError, match="breaker opened"):
                await http.get_json("https://datadryad.org/api/v2/datasets", max_retries=2)
            assert calls["dryad"] == 3
            # Subsequent dryad call fails fast WITHOUT sending another HTTP request
            with pytest.raises(RuntimeError, match="breaker open"):
                await http.get_json("https://datadryad.org/api/v2/datasets", max_retries=2)
            assert calls["dryad"] == 3
            # Other hosts (zenodo.org) remain unaffected
            data = await http.get_json("https://zenodo.org/api/records/1")
            assert data == {"files": [{"key": "a.csv", "size": 500}]}
            assert calls["zenodo"] == 1
        await mock_client.aclose()

    asyncio.run(_run())


def test_cli_parsers_and_candidate_merge_and_preview() -> None:
    years = harvester.parse_years_arg("2020-2026")
    assert set(years) == {2020, 2021, 2022, 2023, 2024, 2025, 2026}
    assert years[0] == 2023 and years[-1] == 2026
    assert harvester.parse_years_arg("2024") == [2024]
    with pytest.raises(ValueError):
        harvester.parse_years_arg("2026-2020")

    assert harvester.parse_repos_arg("dryad,zenodo,figshare") == ["dryad", "zenodo", "figshare"]
    with pytest.raises(ValueError):
        harvester.parse_repos_arg("unknown_repo")

    a = _make_candidate(
        doi="10.1038/s41586-024-11111-1",
        source_urls=["https://doi.org/10.5281/zenodo.111"],
        repos=["zenodo"],
        citations=100,
    )
    b = _make_candidate(
        doi="10.1038/s41586-024-11111-1",
        pmcid="PMC7654321",
        has_real_pmcid=True,
        source_urls=["https://doi.org/10.5061/dryad.222"],
        repos=["dryad"],
        citations=180,
    )
    merged = harvester.merge_harvest_candidates(a, b)
    assert merged.pmcid == "PMC7654321"
    assert merged.has_real_pmcid is True
    assert merged.citations == 180
    assert merged.repos == ["dryad", "zenodo"]
    assert len(merged.source_urls) == 2
    assert 18000.0 <= merged.priority_score <= 25000.0
    preview = harvester.format_preview([merged], top_n=5)
    assert "10.1038/s41586-024-11111-1" in preview


def test_upsert_candidates_respects_requeue_enriched_false(scratch_db: None) -> None:
    db_url = os.environ["DATABASE_URL"]
    with psycopg.connect(db_url, row_factory=dict_row) as conn:
        conn.execute("TRUNCATE grade_s_candidates")
        conn.execute(
            """
            INSERT INTO grade_s_candidates (
                pmcid, doi, title, journal, year, citations, corpus_source,
                source_urls, has_source_data, predicted_grade, priority_score, scan_status
            ) VALUES (
                'PMC2000001', '10.1016/j.cell.no-requeue', 'No Requeue Study',
                'Cell', 2023, 80, 'pmc_oa',
                '[]'::jsonb, FALSE, 'S', 150.0, 'scanned_clean'
            )
            """
        )
        conn.commit()

        cand = _make_candidate(
            doi="10.1016/j.cell.no-requeue",
            source_urls=["https://doi.org/10.5281/zenodo.2000001"],
            priority_score=21200.0,
        )
        res = harvester.upsert_candidates(conn, [cand], requeue_enriched=False)
        assert res["enriched_and_requeued"] == 0
        assert res["enriched_no_source_data"] == 1
        row = conn.execute(
            "SELECT scan_status, has_source_data, priority_score FROM grade_s_candidates WHERE pmcid = 'PMC2000001'"
        ).fetchone()
        assert row["scan_status"] == "scanned_clean"
        assert row["has_source_data"] is True
        assert row["priority_score"] == 21200.0
