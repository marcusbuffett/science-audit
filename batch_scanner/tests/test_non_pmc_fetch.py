import io
import json
import os
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from batch_scanner import fetch
from scripts import ingest_datacite_repos as repos
from scripts import ingest_springer_nature_corpus as nature

ARTICLE = "https://www.nature.com/articles/example"
STATIC = "https://static-content.springer.com/esm/10.1038%2Fexample/"
MEDIA = "https://media.springernature.com/"
PAPER = {"pmcid": "PMID1", "corpus_source": "springer_nature", "doi": "10.1038/example"}


@pytest.fixture
def http(monkeypatch):
    """Mock only the transport so response hooks and status handling still run."""
    routes, calls = {}, []

    def send(adapter, request, **kwargs):
        calls.append(request.url)
        data = routes[request.url]
        if isinstance(data, Exception):
            raise data
        response = requests.Response()
        response.url = request.url
        response.status_code = 200
        if isinstance(data, int):
            response.status_code = data
            data = b""
        elif isinstance(data, tuple):
            response.status_code, response.headers["Location"] = data
            data = b""
        elif isinstance(data, dict):
            data = json.dumps(data).encode()
        response.raw = io.BytesIO(data)
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    # HostPacer.wait() loops until monotonic() passes a deadline. Stubbing only
    # sleep() makes it spin on the CPU for the whole real back-off.
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr("time.monotonic", lambda: clock.now)
    monkeypatch.setattr(
        "time.sleep", lambda delay: setattr(clock, "now", clock.now + delay)
    )
    return routes, calls


def test_source_data_and_repo_share_budget(tmp_path, http):
    routes, calls = http
    media = MEDIA + "original/springer-static/esm/si.xls"
    archive = MEDIA + "full/springer-static/data.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data/safe.tsv", b"tsv")
        z.writestr("../escape.xlsx", b"bad")
    routes[ARTICLE] = f"""
      <a href="{media}">SI</a>
      <a href="{STATIC}a.xlsx">Source Data</a>
      <a href="{archive}">Other</a>
      <a href="https://static-content.springer.com.evil.test/esm/no.csv">SI</a>
      <section id="data-availability">https://zenodo.org/records/12</section>
    """.encode()
    routes[STATIC + "a.xlsx"] = b"xlsx"
    routes[media] = b"xls"
    routes[archive] = buf.getvalue()
    routes["https://zenodo.org/api/records/12"] = {
        "metadata": {},
        "files": [{"key": "a.csv", "links": {"content": "https://zenodo.org/files/a"}}],
    }
    routes["https://zenodo.org/files/a"] = b"csv"
    pkg = fetch.Package(tmp_path)
    assert (
        pkg.fetch({**PAPER, "source_urls": ["10.5281/zenodo.12"]}) == "publisher_direct"
    )
    assert calls == [
        ARTICLE,
        STATIC + "a.xlsx",
        media,
        archive,
        "https://zenodo.org/api/records/12",
        "https://zenodo.org/files/a",
    ]
    assert {p.read_bytes() for p in tmp_path.iterdir() if p.name != "_archive_manifest.json"} == {
        b"xlsx",
        b"xls",
        b"tsv",
        b"csv",
    }
    assert pkg.remaining == fetch.LIMIT - len(buf.getvalue()) - 13


def test_repo_budget_and_untrusted_source(tmp_path, http):
    routes, calls = http
    routes["https://api.figshare.com/v2/articles/123/versions/2"] = {
        "files": [
            {"name": "a.xlsx", "downloadUrl": "https://ndownloader.figshare.com/a"}
        ]
    }
    routes["https://ndownloader.figshare.com/a"] = b"abc"
    pkg = fetch.Package(tmp_path)
    pkg.remaining = 3
    assert (
        pkg.fetch(
            {
                "pmcid": "DOI_10.1126_a",
                "corpus_source": "datacite_repo",
                "source_urls": [
                    "http://127.0.0.1/private",
                    "10.6084/m9.figshare.123.v2",
                    "https://osf.io/abc/",
                ],
            }
        )
        == "publisher_direct"
    )
    assert calls == list(routes)
    assert pkg.remaining == 0
    assert next(tmp_path.iterdir()).read_bytes() == b"abc"


def test_file_limit_includes_publisher_and_repository(tmp_path, http):
    routes, calls = http
    n = fetch.PUBLISHER_BOOK_MAX_FILES - 1
    routes[ARTICLE] = " ".join(f"{STATIC}{i}.csv" for i in range(n)).encode()
    routes.update({f"{STATIC}{i}.csv": b"ok" for i in range(n)})
    routes["https://zenodo.org/api/records/1"] = {
        "metadata": {},
        "files": [
            {"key": f"{i}.csv", "links": {"self": f"https://zenodo.org/f/{i}"}}
            for i in range(2)
        ],
    }
    routes["https://zenodo.org/f/0"] = b"csv"
    fetch.Package(tmp_path).fetch({**PAPER, "source_urls": ["10.5281/zenodo.1"]})
    assert calls == list(routes)
    assert len(list(tmp_path.iterdir())) == n + 1


def test_dryad_and_dataverse_public_tables(tmp_path, http):
    routes, calls = http
    routes["https://datadryad.org/dataset/doi:10.5061/dryad.abc"] = (
        b'<a href="/downloads/file_stream/123">a.csv</a><a href="https://evil.test">bad.tsv</a>'
    )
    routes["https://datadryad.org/downloads/file_stream/123"] = b"dryad"
    base = "https://dataverse.harvard.edu/api"
    routes[base + "/datasets/:persistentId/?persistentId=doi:10.7910/DVN/XYZ"] = {
        "data": {
            "latestVersion": {
                "files": [
                    {
                        "restricted": True,
                        "dataFile": {"id": 100, "filename": "hidden.csv"},
                    },
                    {
                        "dataFile": {
                            "id": 123,
                            "filename": "data.tab",
                            "originalFileName": "data.tsv",
                        }
                    },
                ]
            }
        }
    }
    routes[base + "/access/datafile/123?format=original"] = b"dataverse"
    pkg = fetch.Package(tmp_path)
    pkg.fetch(
        {"pmcid": "PMID222", "source_urls": ["10.5061/dryad.abc", "10.7910/dvn/xyz"]}
    )
    assert calls == list(routes)
    assert {p.read_bytes() for p in tmp_path.iterdir()} == {b"dryad", b"dataverse"}


@pytest.mark.parametrize(
    "article",
    [b"<p>Nothing available</p>", 403, 404, (302, "http://127.0.0.1/private")],
)
def test_no_public_workbook(tmp_path, http, article):
    routes, calls = http
    routes[ARTICLE] = article
    assert fetch.Package(tmp_path).fetch(PAPER) == "publisher_direct"
    assert calls == [ARTICLE]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", [requests.Timeout(), 503, 429])
@pytest.mark.parametrize("stage", ["article", "file", "repo"])
def test_transient_failures(tmp_path, http, failure, stage):
    routes, _ = http
    if stage == "article":
        routes[ARTICLE] = failure
    elif stage == "file":
        routes[ARTICLE] = (STATIC + "a.csv").encode()
        routes[STATIC + "a.csv"] = failure
    else:
        routes[ARTICLE] = b'<section id="data-availability">10.5281/zenodo.1</section>'
        routes["https://zenodo.org/api/records/1"] = failure
    with pytest.raises(fetch.FetchError):
        fetch.Package(tmp_path).fetch(PAPER)


@pytest.mark.parametrize(
    "source", ["springer_nature", "datacite_repo", "science_aaas", "cell_press"]
)
def test_explicit_provider(tmp_path, source):
    pkg = fetch.Package(tmp_path)
    pkg.publisher_direct = Mock()
    paper = {"pmcid": "PMC123", "corpus_source": source}
    assert pkg.fetch(paper, xml_only=True) == "publisher_direct"
    pkg.publisher_direct.assert_called_once_with(paper)


@pytest.mark.parametrize(
    "xml_only,order",
    [(False, ["s3", "ftp", "europe"]), (True, ["s3_xml", "europe_xml"])],
)
def test_pmc_fallback_order(tmp_path, xml_only, order):
    pkg = fetch.Package(tmp_path)
    calls = []

    def provider(name):
        def run(paper):
            calls.append(name)
            if name != order[-1]:
                raise ValueError("missing")
            (tmp_path / "paper.xml").touch()

        run.__name__ = name
        return run

    for name in order:
        setattr(pkg, name, provider(name))
    assert pkg.fetch({"pmcid": "PMC123"}, xml_only=xml_only) == order[-1]
    assert calls == order


def work(doi="10.1038/EXAMPLE", pmid="123"):
    return {
        "doi": "https://doi.org/" + doi,
        "title": "A <i>β</i><sub>2</sub> &amp; μ",
        "ids": {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"} if pmid else {},
        "primary_location": {
            "source": {"display_name": "Nature", "issn": ["0028-0836"]}
        },
        "publication_year": 2024,
        "cited_by_count": 100,
    }


@pytest.mark.parametrize("source", ["springer_nature", "datacite_repo"])
def test_candidate_identity_and_dedup(source):
    seen = {"PMC123", "10.1038/old"}

    def add(item):
        return nature.candidate(item, seen, source=source)

    assert add(work("10.1038/OLD")) is None
    assert (
        add(
            {
                **work(),
                "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123/"},
            }
        )
        is None
    )
    assert add({**work(), "ids": {"pmcid": "PMC456"}}) is None
    row = add(work())
    assert row["title"] == "A β2 & μ"
    assert row["pmcid"] == "PMID123" and row["pmid"] == "123"
    assert row["predicted_grade"] == "S"
    assert add(work("10.1038/new")) is None
    assert add(work("10.1038/example", "456")) is None
    assert add(work("10.1038/abc(1)/2", None))["pmcid"] == "DOI_10.1038_abc_1__2"


def test_grades_and_priority():
    assert nature.score("Nature Medicine", 99)[0] == "A"
    assert nature.score("Nature Methods", 0)[0] == "A"
    assert nature.score("Nature Communications", 19)[0] == "B"
    assert nature.score("Nature Communications", 20)[0] == "A"
    assert (
        nature.score("Nature", 101)[1]
        > nature.score("Nature", 100)[1]
        > nature.score("Nature Methods", 100)[1]
    )


def test_nature_cursor_and_dry_run(monkeypatch, capsys):
    client = Mock()
    client.get.side_effect = [
        {"results": [work()], "meta": {"next_cursor": "next"}},
        {"results": [work("10.1038/b", "456")], "meta": {}},
    ]
    monkeypatch.setattr(nature, "existing_keys", lambda: {"10.1038/example"})
    monkeypatch.setattr(nature, "MetadataClient", lambda: client)
    monkeypatch.setattr(
        nature, "insert_batch", lambda _: pytest.fail("dry run wrote rows")
    )
    nature.main(
        [
            "--dry-run",
            "--limit",
            "1",
            "--years",
            "2019-2024",
            "--min-citations",
            "20",
            "--journal-tier",
            "flagships",
        ]
    )
    assert "1 eligible, 0 inserted" in capsys.readouterr().out
    first, second = [c.args[1] for c in client.get.call_args_list]
    assert first["cursor"] == "*" and second["cursor"] == "next"
    assert first["per-page"] == 200
    assert "publication_year:2019-2024" in first["filter"]
    assert "cited_by_count:>19" in first["filter"]
    assert "2041-1723" not in first["filter"]


def test_datacite_join_across_pages():
    def dataset(doi, relation):
        return {
            "id": doi,
            "attributes": {
                "relatedIdentifiers": [
                    {
                        "relationType": relation,
                        "relatedIdentifier": "10.1126/science.a",
                    },
                    {
                        "relationType": "References",
                        "relatedIdentifier": "10.1126/science.b",
                    },
                    {
                        "relationType": "IsSupplementTo",
                        "relatedIdentifier": "10.1073/pnas.old",
                    },
                ]
            },
        }

    client = Mock()
    article = work("10.1126/science.a")
    article["primary_location"]["source"] = {
        "display_name": "Science",
        "issn": ["0036-8075"],
    }
    client.get.side_effect = [
        {
            "meta": {"total": 2},
            "data": [dataset("10.5281/zenodo.1", "IsSupplementTo")],
            "links": {"next": "https://api.datacite.org/dois?page%5Bcursor%5D=abc"},
        },
        {"data": [dataset("10.5061/dryad.abc", "IsReferencedBy")]},
        {"results": [article, article]},
    ]
    args = SimpleNamespace(dry_run=False, limit=None, max_pages=2, min_citations=20)
    (row,) = repos.repo_candidates(client, {"10.1073/pnas.old"}, args)
    assert row["source_urls"] == [
        "https://doi.org/10.5061/dryad.abc",
        "https://doi.org/10.5281/zenodo.1",
    ]
    assert row["corpus_source"] == "datacite_repo"
    assert client.get.call_args_list[1].args[1]["page[cursor]"] == "abc"
    assert (
        client.get.call_args.args[1]["filter"].split(",")[2] == "doi:10.1126/science.a"
    )


def test_openalex_doi_batch_size():
    client = Mock()
    client.get.return_value = {"results": []}
    list(
        repos.enrich(client, set(), {f"10.1126/science.{i}": [] for i in range(51)}, 0)
    )
    assert [
        call.args[1]["filter"].count("|") for call in client.get.call_args_list
    ] == [49, 0]


def test_batch_boundary_and_limit(monkeypatch):
    monkeypatch.setattr(nature, "existing_keys", set)
    inserter = Mock(side_effect=len)
    monkeypatch.setattr(nature, "insert_batch", inserter)

    def candidates(client, seen, args):
        for i in range(1200):
            yield {"pmcid": f"PMID{i}", "predicted_grade": "A"}

    nature.run(SimpleNamespace(limit=1001, dry_run=False), candidates)
    assert [len(c.args[0]) for c in inserter.call_args_list] == [1000, 1]
    assert inserter.call_args.args[0][0]["pmcid"] == "PMID1000"


@pytest.mark.skipif(
    os.getenv("NON_PMC_LIVE_TESTS") != "1",
    reason="requires live APIs and DB read access",
)
@pytest.mark.parametrize("script", [nature, repos])
def test_live_dry_run(script, capsys):
    script.main(["--limit", "20", "--dry-run"])
    assert "20 eligible, 0 inserted" in capsys.readouterr().out
