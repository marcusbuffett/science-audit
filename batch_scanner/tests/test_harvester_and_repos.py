import hashlib
import io
import json
import zipfile
from unittest.mock import MagicMock, patch

import pytest
import requests

from batch_scanner import fetch
from batch_scanner.external_repos import RepositoryClient, extract_repo_links
from scripts import harvest_nature_portfolio as harvest

BASE = "https://static-content.springer.com/esm/"


def response(body=b"", data=None):
    r = MagicMock(
        status_code=200, content=body, text=body.decode(errors="ignore"), headers={}
    )
    r.__enter__.return_value = r
    r.raw = io.BytesIO(body)
    r.json.return_value = data
    return r


def test_source_priority(tmp_path):
    pkg = fetch.Package(tmp_path)
    links = [f'<a href="{BASE}{i}.xlsx">SI</a>' for i in range(1, 31)]
    links[9] = f'<a href="{BASE}10.xlsx"><b>Source Data</b></a>'
    links[10] = f'<a title="Source_Data" href="{BASE}11.xlsx">Figure</a>'
    pkg.session.get = MagicMock(return_value=response("".join(links).encode()))
    urls = pkg._discover_publisher_book_urls({"doi": "10.1038/example"})
    assert len(urls) == 24
    assert urls[:2] == [BASE + "10.xlsx", BASE + "11.xlsx"]


def test_size(tmp_path):
    assert fetch.PUBLISHER_BOOK_MAX_BYTES == 60 << 20
    pkg = fetch.Package(tmp_path)
    large = response()
    large.headers = {"Content-Length": str((60 << 20) + 1)}
    pkg.session.get = MagicMock(side_effect=[large, response(b"12345")])
    with pytest.raises(ValueError):
        pkg._download_bounded(BASE, "x.xlsx")
    with pytest.raises(ValueError):
        pkg._download_bounded(BASE, "x.xlsx", 4)
    assert not list(tmp_path.iterdir())


def test_doi_only_zip(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for n in (
            "../escape.csv",
            "/abs.tsv",
            "nested.zip",
            "image.png",
            "data/a.xlsx",
            "b.csv",
            "c.tsv",
        ):
            archive.writestr(n, b"safe")
        archive.writestr("bomb.csv", b"x" * 1000000)
    page = f'<a href="{BASE}MOESM10.zip">Source Data</a><a href="{BASE}MOESM11.xlsx">SI</a>'
    with patch(
        "requests.Session.get",
        side_effect=[response(page.encode()), response(buf.getvalue()), response(b"x")],
    ) as get:
        paths = fetch.fetch_publisher_assets_by_doi("10.1038/example", tmp_path)
    assert get.call_args_list[0].args[0] == "https://www.nature.com/articles/example"
    assert [p.read_bytes() for p in paths] == [b"safe"] * 3 + [b"x"]
    assert set(paths) == {p for p in tmp_path.iterdir() if p.name != "_archive_manifest.json"}


@pytest.mark.parametrize(
    "ref,metadata,url",
    [
        (
            "https://zenodo.org/records/123",
            {
                "metadata": {"license": "CC0"},
                "files": [{"key": "a.csv", "links": {"self": "https://zenodo.org/a"}}],
            },
            "https://zenodo.org/a",
        ),
        (
            "10.6084/m9.figshare.123.v2",
            {
                "files": [
                    {
                        "name": "a.tsv",
                        "downloadUrl": "https://ndownloader.figshare.com/a",
                    }
                ]
            },
            "https://ndownloader.figshare.com/a",
        ),
        (
            "https://osf.io/xyz/",
            {
                "data": [
                    {
                        "attributes": {"name": "a.xlsx"},
                        "links": {"download": "https://osf.io/a"},
                    }
                ]
            },
            "https://osf.io/a",
        ),
    ],
)
def test_repositories(tmp_path, ref, metadata, url):
    (link,) = extract_repo_links(
        f'<article><sec><title>Data availability</title><ext-link xlink:href="{ref}"/></sec></article>'
    )
    client = RepositoryClient(tmp_path, 0)
    client.package.session.get = MagicMock(
        side_effect=[response(data=metadata), response(b"abc")]
    )
    (item,) = client.fetch(link)
    assert item["download_url"] == url
    assert item["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert item["url"] == ref
    if link["repo"] == "figshare":
        assert (
            client.package.session.get.call_args_list[0]
            .args[0]
            .endswith("/123/versions/2")
        )
    if link["repo"] == "zenodo":
        assert item["license"] == "CC0"


def test_github(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test")
    (link,) = extract_repo_links(
        "<section><h2>Data Availability</h2>https://github.com/a/b/tree/main</section>"
    )
    client = RepositoryClient(tmp_path, 0)
    tree = [
        {"type": "blob", "path": p, "size": 20}
        for p in ("tests/test.csv", "figure1/x.csv", "README.md")
    ]
    get = client.package.session.get = MagicMock(
        side_effect=[
            response(data={"sha": "deadbeef"}),
            response(data={"tree": tree}),
            response(b"x"),
        ]
    )
    (item,) = client.fetch(link)
    assert item["version"] == "deadbeef"
    assert get.call_args_list[0].kwargs["headers"]["Authorization"] == "Bearer test"
    assert get.call_args_list[1].args[0].endswith("/trees/deadbeef?recursive=1")
    assert (
        get.call_args.args[0]
        == "https://raw.githubusercontent.com/a/b/deadbeef/figure1/x.csv"
    )
    assert "Authorization" not in get.call_args.kwargs["headers"]


def test_unavailable(tmp_path):
    links = extract_repo_links(
        "<section id='data-availability'>10.5061/dryad.abc 10.17632/xyz.1 10.7910/DVN/xyz</section><section>https://github.com/a/b</section>"
    )
    client = RepositoryClient(tmp_path, 0)
    assert [client.fetch(l)[0]["status"] for l in links] == [
        "auth_required",
        "auth_required",
        "unsupported",
    ]
    r = response()
    r.status_code = 403
    r.raise_for_status.side_effect = requests.HTTPError(response=r)
    client.package.session.get = MagicMock(return_value=r)
    assert client.fetch({"repo": "osf", "id": "abc"})[0]["status"] == "auth_required"


def test_openalex(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "test")
    rows = [
        {"doi": d, "cited_by_count": 150}
        for d in ["https://doi.org/10.1038/A", "10.1038/B", "10.1038/b", "10.1038/C"]
    ]
    db = MagicMock()
    db.return_value.__enter__.return_value.execute.return_value = [
        {"doi": "10.1038/a", "pmcid": "PMC1", "corpus_source": "nih_author_manuscript"}
    ]
    out = tmp_path / "out"
    with (
        patch.object(harvest.audit_db, "connect", db),
        patch(
            "requests.get", return_value=response(data={"results": rows, "meta": {}})
        ) as get,
        patch("time.sleep"),
    ):
        args = ["--output", str(out), "--dry-run"]
        harvest.main(args + ["--limit", "1"])
        harvest.main(args + ["--reconcile-nihms"])
        params = get.call_args.kwargs["params"]
        assert params["api_key"] == "test" and "cited_by_count:>149" in params["filter"]
        assert len(harvest.JOURNALS) == 14
        assert all(issn in params["filter"] for issn in harvest.JOURNALS.values())
    assert db.call_count == 2
    items = list(map(json.loads, out.read_text().splitlines()))
    assert [r["doi"] for r in items] == ["10.1038/b", "10.1038/a", "10.1038/c"]
    assert items[1]["pmcid"] == "PMC1"


def test_bad_zip(tmp_path):
    client = RepositoryClient(tmp_path, 0)
    client.package.session.get = MagicMock(
        side_effect=[
            response(
                data={
                    "metadata": {},
                    "files": [
                        {"key": "a.zip", "links": {"self": "https://zenodo.org/a"}}
                    ],
                }
            ),
            response(b"not zip"),
        ]
    )
    assert client.fetch({"repo": "zenodo", "id": "123"})[0]["status"] == "error"
    assert not list(tmp_path.iterdir())


def test_retry_publisher(tmp_path):
    out = tmp_path / "manifest"
    article = response(
        b"<section><h2>Data availability</h2>https://figshare.com/articles/dataset/name/123/2</section>"
    )
    with (
        patch.object(harvest.audit_db, "connect"),
        patch.object(
            harvest, "works", return_value=[{"doi": "10.1038/a", "cited_by_count": 200}]
        ),
        patch("requests.Session.get", side_effect=[requests.Timeout(), article]) as get,
        patch("time.sleep"),
    ):
        for _ in range(3):
            harvest.main(["--output", str(out)])
    assert get.call_count == 2
    failed, success = map(json.loads, out.read_text().splitlines())
    assert failed["error"] == "Timeout"
    assert success["repositories"][0]["id"] == "123"
    assert success["repositories"][0]["version"] == "2"


def test_44_mib_accepted(tmp_path):
    pkg = fetch.Package(tmp_path)
    r = response()
    r.headers = {"Content-Length": str(44 << 20)}
    r.raw = MagicMock()
    r.raw.read.side_effect = [bytes(1 << 18)] * 176 + [b""]
    pkg.session.get = MagicMock(return_value=r)
    pkg._download_bounded(BASE, "large.xlsx")
    assert (tmp_path / "large.xlsx").stat().st_size == 44 << 20


def test_import_requires_pmcid_and_preserves_nihms():
    rows = [
        {"doi": "10.1038/a", "pmcid": None, "reconcile_nihms": False},
        {"doi": "10.1038/b", "pmcid": "PMC2", "reconcile_nihms": True},
        {"doi": "10.1038/c", "pmcid": "PMC3", "reconcile_nihms": False, "urls": []},
    ]
    with patch.object(harvest.audit_db, "connect") as db:
        harvest.import_manifest(rows)
        calls = db.return_value.__enter__.return_value.execute.call_args_list
        assert len(calls) == 2
        assert calls[-1].args[1]["doi"] == "10.1038/c"
