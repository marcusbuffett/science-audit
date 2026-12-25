"""Fetch one version of one article into bounded, ephemeral storage."""

import html
import io
import os
import re
import shutil
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from urllib.parse import quote, unquote, urljoin, urlparse

import requests
from defusedxml import ElementTree as ET
from lxml import etree
from lxml import html as markup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .pacing import BREAKER, FetchError, HostPacer, PublisherAdapter, RateLimited

S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
EU = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
FIGURES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
XML = {".xml", ".nxml"}
BOOKS = {".xlsx", ".xls", ".csv", ".tsv"}
ASSETS = FIGURES | XML | (BOOKS - {".xls"}) | {".pdf"}
TABLE_ASSETS = ASSETS - FIGURES - {".pdf"}
LIMIT = 512 << 20
ZIP_TAIL = 256 << 10
PUBLISHER_BOOK_MAX_FILES = 24
PUBLISHER_BOOK_MAX_BYTES = int(os.getenv("PUBLISHER_BOOK_MAX_BYTES", str(60 << 20)))
_PUBLISHER_LOCK = Lock()
_PUBLISHER_NEXT_AT = 0.0


def _pace_publisher():
    interval = float(os.getenv("PUBLISHER_MIN_INTERVAL_SEC", "0") or 0)
    if interval <= 0:
        return
    global _PUBLISHER_NEXT_AT
    with _PUBLISHER_LOCK:
        now = time.monotonic()
        wait = max(0.0, _PUBLISHER_NEXT_AT - now)
        _PUBLISHER_NEXT_AT = max(now, _PUBLISHER_NEXT_AT) + interval
    if wait > 0:
        time.sleep(wait)
ALLOWED_PUBLISHER_HOSTS = (
    "static-content.springer.com",
    "media.springernature.com",
    "cdn.elifesciences.org",
    "journals.plos.org",
    "ndownloader.figshare.com",
    "figshare.com",
    "zenodo.org",
    "datadryad.org",
    "osf.io",
)
SPRINGER_ESM_RX = re.compile(
    r"https://(?:static-content\.springer\.com/esm/|"
    r"media\.springernature\.com/(?:original|full)/springer-static/)"
    r"[^\x22'\s<>?#]+?\.(?:xlsx?|csv|tsv|zip)\b(?:\?[^\x22'\s<>]*)?",
    re.IGNORECASE,
)
ELIFE_BOOK_RX = re.compile(
    r"https://cdn\.elifesciences\.org/articles/[^\"'\s<>]+?\.(?:xlsx|csv|tsv|zip)(?:\?[^\"'\s<>]*)?",
    re.IGNORECASE,
)
XML_BOOK_URL_RX = re.compile(
    r"https://[A-Za-z0-9.-]+/[^\"'\s<>]+?\.(?:xlsx|csv|tsv|zip)(?:\?[^\"'\s<>]*)?",
    re.IGNORECASE,
)


class Package:
    def __init__(self, root):
        self.root = root
        self.remaining = LIMIT
        self.staged_urls = None
        self.assets = ASSETS
        self.skipped_pdf = False
        self.lock = Lock()
        self.session = requests.Session()
        paced = float(os.getenv("PUBLISHER_MIN_INTERVAL_SEC", "0") or 0) > 0
        self.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4 if paced else 2,
                    backoff_factor=1.5 if paced else 0.5,
                    respect_retry_after_header=True,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )

    def copy(self, source, name):
        with (self.root / name).open("xb") as out:
            while chunk := source.read(1 << 18):
                with self.lock:
                    self.remaining -= len(chunk)
                    if self.remaining < 0:
                        raise ValueError("package limit")
                out.write(chunk)

    def download(self, url, name):
        with self.session.get(url, stream=True, timeout=(6, 30)) as r:
            r.raise_for_status()
            r.raw.decode_content = True
            self.copy(r.raw, name)

    def unpack(self, name, depth=0):
        if depth > 2:
            raise ValueError("archive depth")
        path = self.root / name
        iszip = name.lower().endswith(".zip")
        with zipfile.ZipFile(path) if iszip else tarfile.open(path, "r|gz") as archive:
            for i, item in enumerate(archive.infolist() if iszip else archive):
                if i >= 5000:
                    raise ValueError("archive limit")
                if not iszip and not item.isfile():
                    continue
                file = Path(item.filename if iszip else item.name)
                ext = file.suffix.lower()
                if ext not in self.assets | {".zip"}:
                    self.skipped_pdf |= ext == ".pdf"
                    continue
                dest = f"{path.stem[:35]}-{i}-{file.name[-130:]}"
                with archive.open(item) if iszip else archive.extractfile(item) as src:
                    self.copy(src, dest)
                if ext == ".zip":
                    self.unpack(dest, depth + 1)
        path.unlink()

    def holds_no_assets(self, url, size):
        if size <= ZIP_TAIL:
            return False
        try:
            with self.session.get(
                url,
                headers={"Range": f"bytes={size - ZIP_TAIL}-{size - 1}"},
                stream=True,
                timeout=(6, 30),
            ) as r:
                if r.status_code != 206:
                    return False
                tail = r.content
            with zipfile.ZipFile(io.BytesIO(tail)) as archive:
                names = archive.namelist()
        except (requests.RequestException, zipfile.BadZipFile, OSError):
            return False
        suffixes = {Path(name).suffix.lower() for name in names}
        if len(names) > 5000 or suffixes & (self.assets | {".zip"}):
            return False
        with self.lock:
            self.remaining -= size
            if self.remaining < 0:
                raise ValueError("package limit")
            self.skipped_pdf |= ".pdf" in suffixes
        return True

    def s3(self, paper):
        pmc = paper["pmcid"]
        key = paper.get("s3_key") or ""
        if key.endswith((".tar.gz", ".tgz")):
            self.download(S3 + quote(key), "article.tgz")
            self.unpack("article.tgz")
            return
        # NIH's versioned layout stores siblings next to the article XML.
        prefix = key.split("/")[0]
        params = {
            "list-type": 2,
            "prefix": prefix + "/"
            if re.fullmatch(pmc + r"\.\d+", prefix)
            else pmc + ".",
        }
        versions = {}
        while True:
            with self.session.get(S3, params=params, timeout=15) as r:
                r.raise_for_status()
                root = ET.fromstring(r.content)
            for item in root.findall("{*}Contents"):
                k = item.findtext("{*}Key")
                match = re.match(pmc + r"\.(\d+)/", k)
                if match and Path(k).suffix.lower() in ASSETS | {".zip"}:
                    versions.setdefault(int(match[1]), []).append(
                        (k, int(item.findtext("{*}Size")))
                    )
            token = root.findtext("{*}NextContinuationToken")
            if not token:
                break
            params["continuation-token"] = token
        objects = versions[max(versions)]
        wanted = [
            (k, n) for k, n in objects if Path(k).suffix.lower() in self.assets | {".zip"}
        ]
        self.skipped_pdf |= any(
            k.lower().endswith(".pdf") for k, n in objects if (k, n) not in wanted
        )
        objects = wanted
        if sum(n for k, n in objects) > LIMIT:
            raise ValueError("package limit")

        def get(pair):
            i, (k, n) = pair
            name = f"{i}-{Path(k).name[-150:]}"
            if (
                self.assets is TABLE_ASSETS
                and k.lower().endswith(".zip")
                and self.holds_no_assets(S3 + quote(k), n)
            ):
                return
            self.download(S3 + quote(k), name)
            if (self.root / name).stat().st_size != n:
                raise ValueError("short object")
            if name.lower().endswith(".zip"):
                self.unpack(name)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get, enumerate(objects)))

    def ftp(self, paper):
        path = urlparse(paper.get("ftp_path") or "").path.lstrip("/")
        if not path:
            with self.session.get(
                "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi",
                params={"id": paper["pmcid"]},
                timeout=15,
            ) as r:
                r.raise_for_status()
                link = ET.fromstring(r.content).find(".//link[@format='tgz']")
                if link is None:
                    raise ValueError("no package")
                path = urlparse(link.attrib["href"]).path.lstrip("/")
        self.download(
            "https://ftp.ncbi.nlm.nih.gov/"
            + ("" if path.startswith("pub/") else "pub/pmc/")
            + quote(path),
            "article.tgz",
        )
        self.unpack("article.tgz")

    def europe(self, paper):
        base = EU + paper["pmcid"] + "/"
        self.europe_xml(paper)
        try:
            self.download(base + "supplementaryFiles", "supp.zip")
            self.unpack("supp.zip")
        except requests.HTTPError as e:
            if e.response.status_code != 404:
                raise

    def s3_xml(self, paper):
        key = paper.get("s3_key") or ""
        if Path(key).suffix.lower() not in XML:
            raise ValueError("no XML key")
        self.download(S3 + quote(key), "article.xml")

    def europe_xml(self, paper):
        self.download(EU + paper["pmcid"] + "/fullTextXML", "article.xml")

    def _download_bounded(self, url, name, max_bytes=PUBLISHER_BOOK_MAX_BYTES):
        max_bytes = min(max_bytes, self.remaining)
        if max_bytes <= 0:
            raise ValueError("package limit")
        with self.session.get(
            url,
            stream=True,
            timeout=(5, 15),
            headers={"User-Agent": "ScienceAudit/2.0 (https://audit.science)"},
        ) as r:
            r.raise_for_status()
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                raise ValueError("publisher file too large")
            r.raw.decode_content = True
            written = 0
            target = self.root / name
            out = target.open("xb")
            try:
                with out:
                    while chunk := r.raw.read(1 << 18):
                        written += len(chunk)
                        if written > max_bytes:
                            raise ValueError("publisher file too large")
                        with self.lock:
                            self.remaining -= len(chunk)
                            if self.remaining < 0:
                                raise ValueError("package limit")
                        out.write(chunk)
            except Exception:
                target.unlink(missing_ok=True)
                raise

    def _discover_publisher_book_urls(
        self, paper, *, include_xml=True, strict=False, on_article=None
    ):
        """Find publicly downloadable publisher Source Data (.xlsx/.csv/.tsv) URLs."""
        urls = []
        seen = set()

        priority = set()

        def discover(text, pattern):
            for match in pattern.finditer(text):
                add_url(html.unescape(match[0]))
            if not text.strip():
                return
            try:
                tree = markup.fromstring(text.encode("utf-8"))
            except etree.ParserError:
                return
            for a in tree.xpath("//a|//ext-link"):
                label = a.get("title", "") + " " + a.text_content()
                if re.search(r"source[ _-]+data", label, re.IGNORECASE):
                    href = a.get("href") or a.get("xlink:href", "")
                    if pattern.fullmatch(href):
                        add_url(href)
                        priority.add(href)

        def add_url(u):
            u = u.rstrip(").,;")
            host = (urlparse(u).hostname or "").lower()
            if u not in seen and any(
                host == h or host.endswith("." + h) for h in ALLOWED_PUBLISHER_HOSTS
            ):
                seen.add(u)
                urls.append(u)

        # 1) Direct spreadsheet URLs already embedded in fetched PMC XML
        for f in sorted(self.root.iterdir()) if include_xml else ():
            if f.suffix.lower() in XML:
                try:
                    txt = f.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                discover(txt, XML_BOOK_URL_RX)

        doi = (paper.get("doi") or "").strip()

        # 2) Springer Nature family (10.1038/...): public static-content.springer.com ESM links
        if doi.lower().startswith("10.1038/"):
            suffix = doi.split("/", 1)[1]
            article_url = f"https://www.nature.com/articles/{quote(suffix, safe='.-_')}"
            pattern = SPRINGER_ESM_RX
        elif doi.lower().startswith("10.7554/elife."):
            art_id = doi.split(".", 2)[-1].split(".")[0]
            article_url = f"https://elifesciences.org/articles/{quote(art_id, safe='')}"
            pattern = ELIFE_BOOK_RX
        else:
            article_url = None

        if article_url:
            host = urlparse(article_url).hostname
            try:
                direct = isinstance(self.session.get_adapter(article_url), PublisherAdapter)
                if not direct:
                    BREAKER.check(host)
                    _pace_publisher()
                r = self.session.get(
                    article_url,
                    timeout=(5, 12),
                    headers={
                        "User-Agent": "Mozilla/5.0 (compatible; ScienceAudit/2.0; +https://audit.science)"
                    },
                )
                if not direct:
                    BREAKER.record(host, r.status_code)
                r.raise_for_status()
                if len(r.content) > 4_000_000:
                    raise ValueError("article HTML too large")
                discover(r.text, pattern)
                if on_article:
                    on_article(r.text)
            except Exception as exc:
                if isinstance(exc, requests.exceptions.RetryError) and re.search(
                    r"too many (429|503) error", str(exc)
                ):
                    BREAKER.record(host, 503)
                if strict:
                    raise

        urls.sort(key=lambda url: url not in priority)
        return urls[:PUBLISHER_BOOK_MAX_FILES]

    def download_tables(self, url, name, slots=PUBLISHER_BOOK_MAX_FILES):
        """Return local tables. Never use archive paths as destinations or recurse."""
        if slots <= 0 or Path(name).name != name:
            return []
        target = self.root / name
        self._download_bounded(url, name)
        if self.staged_urls is not None:
            self.staged_urls.append(url)
        if target.suffix.lower() != ".zip":
            return [target]
        tables = []
        try:
            with zipfile.ZipFile(target) as archive:
                if len(archive.filelist) > 5000:
                    return []
                for i, item in enumerate(archive.filelist):
                    path = Path(item.filename)
                    if len(tables) >= slots:
                        break
                    if (
                        path.suffix.lower() not in BOOKS
                        or path.is_absolute()
                        or ".." in path.parts
                        or chr(92) in item.filename
                        or item.flag_bits & 1
                        or item.is_dir()
                        or item.compress_type
                        not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or item.file_size
                        > min(
                            PUBLISHER_BOOK_MAX_BYTES,
                            self.remaining,
                            200 * item.compress_size,
                        )
                    ):
                        continue
                    dest = self.root / f"{target.stem[:35]}-{i}-{path.name[-130:]}"
                    if dest.exists():
                        continue
                    try:
                        with archive.open(item) as src:
                            self.copy(src, dest.name)
                    except Exception:
                        dest.unlink(missing_ok=True)
                        raise
                    tables.append(dest)
            return tables
        except Exception:
            for table in tables:
                table.unlink(missing_ok=True)
            raise
        finally:
            target.unlink(missing_ok=True)

    def enrich_publisher_books(self, paper):
        """Best-effort fetch of public publisher Source Data spreadsheets missing from PMC."""
        existing_names = {
            re.sub(r"^\d+-", "", p.name).lower()
            for p in self.root.iterdir()
            if p.suffix.lower() in BOOKS
        }
        # Only hit publisher HTML if the PMC package has no spreadsheets yet (or NIHMS deposit).
        has_books = bool(existing_names)
        is_nihms = paper.get("corpus_source") == "nih_author_manuscript"
        if has_books and not is_nihms:
            return 0
        urls = self._discover_publisher_book_urls(paper)
        return len(self.fetch_tables(urls, existing_names))

    def fetch_tables(self, urls, existing_names=None, *, errors=None, strict=False):
        existing_names = set(existing_names or ())
        downloaded = []
        for idx, url in enumerate(urls):
            if len(downloaded) >= PUBLISHER_BOOK_MAX_FILES or self.remaining <= 0:
                break
            raw_name = Path(urlparse(url).path).name[-130:]
            if not raw_name or Path(raw_name).suffix.lower() not in BOOKS | {".zip"}:
                continue
            if raw_name.lower() in existing_names:
                continue
            dest = f"pub{idx}-{raw_name}"
            try:
                downloaded.extend(
                    self.download_tables(
                        url, dest, PUBLISHER_BOOK_MAX_FILES - len(downloaded)
                    )
                )
                existing_names.add(raw_name.lower())

            except FetchError:
                raise
            except Exception as exc:  # noqa: BLE001 -- optional publisher asset
                if strict:
                    _raise_transient(exc)
                if errors is not None:
                    errors.append({"url": url, "error": type(exc).__name__})
        return downloaded

    def publisher_direct(self, paper, *, pacer=None):
        """Fetch only public tables. A paper may legitimately have none."""
        # external_repos imports Package for its bounded archive downloader.
        from .external_repos import RepositoryClient, extract_repo_links

        staging = pacer is not None
        if pacer is None:
            minimum = float(os.getenv("PUBLISHER_MIN_INTERVAL_SEC") or 0) or 2.5
            pacer = HostPacer(minimum, max(30, minimum))

        def configure(package):
            package.session.mount("https://", PublisherAdapter(pacer, staging=staging))
            package.session.hooks["response"].append(_guard_response)
            package.staged_urls = self.staged_urls

        self.staged_urls = []
        configure(self)
        links = []
        urls = []
        if (paper.get("doi") or "").strip().lower().startswith("10.1038/"):
            try:
                urls = self._discover_publisher_book_urls(
                    paper,
                    include_xml=False,
                    strict=True,
                    on_article=lambda text: links.extend(extract_repo_links(text)),
                )
            except (requests.RequestException, ValueError, etree.ParserError) as exc:
                if staging:
                    raise FetchError(f"publisher_direct {type(exc).__name__}") from exc
                _raise_transient(exc)
        sources = paper.get("source_urls")
        if isinstance(sources, list) and sources:
            # Parse stored DOIs through the same allowlisted resolver as HTML.
            text = " ".join(html.escape(v) for v in sources if isinstance(v, str))
            links.extend(
                extract_repo_links(f'<section id="data-availability">{text}</section>')
            )

        if staging and not links and not (paper.get("doi") or "").strip().lower().startswith("10.1038/"):
            raise FetchError("no supported publisher or repository")
        errors = []
        tables = self.fetch_tables(urls, strict=True, errors=errors)
        # Non-transient per-file errors (e.g. oversized table ValueError or corrupt zip)
        # should not discard other already-downloaded publisher tables.
        if staging and errors and not tables and any(
            e.get("error") not in ("ValueError", "BadZipFile") for e in errors
        ):
            raise FetchError("incomplete publisher download")
        if not links or len(tables) >= PUBLISHER_BOOK_MAX_FILES or self.remaining <= 0:
            return
        client = RepositoryClient(self.root)
        configure(client.package)
        client.count = len(tables)
        client.package.remaining = self.remaining
        seen = set()
        try:
            for link in links:
                key = link["repo"], link["id"], link.get("version")
                if key in seen:
                    continue
                if (
                    len(seen) >= PUBLISHER_BOOK_MAX_FILES
                    or client.count >= PUBLISHER_BOOK_MAX_FILES
                    or client.package.remaining <= 0
                ):
                    break
                seen.add(key)
                try:
                    if link["repo"] in ("dryad", "dataverse"):
                        _fetch_public_dataset(client, link, staging=staging)
                        continue
                    for result in client.fetch(link):
                        if result.get("error") in NETWORK_ERRORS and not tables:
                            raise FetchError("repository " + result["error"])
                except RateLimited:
                    raise
                except FetchError as exc:
                    # External repo 401/403/404 or any external error when Springer
                    # tables were already downloaded should not discard the paper.
                    msg = str(exc)
                    if tables or any(code in msg for code in ("HTTP 401", "HTTP 403", "HTTP 404")):
                        continue
                    raise
        finally:
            self.remaining = client.package.remaining
            client.close()

    def fetch(
        self, paper, *, xml_only=False, workbooks_and_xml_only=False, fetch_publisher_books=True
    ):
        if workbooks_and_xml_only:
            self.assets = TABLE_ASSETS
        errors = []
        try:
            if (paper.get("impact_signals") or {}).get("staged_gcs_prefix"):
                from .staged import load_bundle
                load_bundle(paper, self.root, local=False)
                return "gcs_staged"
            if paper.get("corpus_source") in (
                "springer_nature",
                "datacite_repo",
                "cell_press",
                "science_aaas",
            ) or not re.fullmatch(r"PMC\d+", str(paper.get("pmcid", ""))):
                self.publisher_direct(paper)
                return "publisher_direct"
            providers = (
                (self.s3_xml, self.europe_xml)
                if xml_only
                else (self.s3, self.ftp, self.europe)
            )
            for provider in providers:
                try:
                    provider(paper)
                    if not self.skipped_pdf and not any(
                        p.suffix.lower() in XML
                        or (not xml_only and p.suffix.lower() == ".pdf")
                        for p in self.root.iterdir()
                    ):
                        raise ValueError("no full text")
                    if not xml_only and fetch_publisher_books:
                        self.enrich_publisher_books(paper)
                    return provider.__name__
                except Exception as exc:  # noqa: BLE001 -- isolate malformed public inputs
                    errors.append(provider.__name__ + "=" + type(exc).__name__)
                    shutil.rmtree(self.root)
                    self.root.mkdir()
                    self.remaining = LIMIT
                    self.skipped_pdf = False
            raise FetchError(",".join(errors))
        finally:
            self.session.close()


# RepositoryClient reports recoverable failures by exception class name.
NETWORK_ERRORS = {
    "Timeout",
    "ReadTimeout",
    "ConnectTimeout",
    "ConnectionError",
    "SSLError",
    "ProxyError",
    "RetryError",
    "ChunkedEncodingError",
    "ProtocolError",
    "ReadTimeoutError",
}


def _raise_transient(exc):
    status = getattr(getattr(exc, "response", None), "status_code", 0) or 0
    if not status and type(exc).__name__ == "RetryError":
        match = re.search(r"too many (\d{3}) error", str(exc))
        if match:
            status = int(match[1])
    if status in (408, 429) or status >= 500 or type(exc).__name__ in NETWORK_ERRORS:
        detail = f"HTTP {status}" if status else type(exc).__name__
        raise FetchError("publisher_direct " + detail) from exc


def _guard_response(response, **kwargs):
    # Inspect before requests follows a redirect or RepositoryClient turns a
    # server error into an ambiguous HTTPError result.
    if response.status_code in (408, 429) or response.status_code >= 500:
        response.close()
        raise FetchError(f"publisher_direct HTTP {response.status_code}")
    if response.is_redirect:
        target = urlparse(urljoin(response.url, response.headers["Location"]))
        hosts = ALLOWED_PUBLISHER_HOSTS + (
            "nature.com",
            "github.com",
            "raw.githubusercontent.com",
            "dataverse.harvard.edu",
            "amazonaws.com",
            "storage.googleapis.com",
        )
        if (
            target.scheme != "https"
            or target.username is not None
            or not any(
                target.hostname == host or (target.hostname or "").endswith("." + host)
                for host in hosts
            )
        ):
            response.close()
            raise ValueError("untrusted repository redirect")


def _public_dataset_files(client, link):
    """Resolve only public file IDs on fixed hosts. Never follow a supplied URL."""
    raw = unquote(link["url"])
    if link["repo"] == "dryad":
        match = re.search(r"10\.5061/dryad\.[\w.-]+", raw, re.IGNORECASE)
        if not match:
            return
        base = "https://datadryad.org"
        client._pace()
        with client.package.session.get(
            base + "/dataset/doi:" + match[0], timeout=20
        ) as page:
            page.raise_for_status()
            tree = markup.fromstring(page.content)
        for a in tree.xpath("//a[@href]"):
            if re.fullmatch(r"/downloads/file_stream/\d+", a.get("href")):
                yield a.text_content().strip(), base + a.get("href")
    else:
        match = re.search(r"10\.7910/dvn/[a-z0-9]+", raw, re.IGNORECASE)
        if not match:
            return
        base = "https://dataverse.harvard.edu/api"
        dataset = client._json(
            base + "/datasets/:persistentId/?persistentId=doi:" + match[0].upper()
        )
        for item in dataset["data"]["latestVersion"]["files"]:
            file = item["dataFile"]
            if item.get("restricted") or not str(file["id"]).isdigit():
                continue
            name = file.get("originalFileName") or file["filename"]
            yield name, f"{base}/access/datafile/{file['id']}?format=original"


def _fetch_public_dataset(client, link, *, staging=False):
    try:
        for name, url in _public_dataset_files(client, link):
            if (
                client.count >= PUBLISHER_BOOK_MAX_FILES
                or client.package.remaining <= 0
            ):
                break
            if Path(name).suffix.lower() not in BOOKS | {".zip"}:
                continue
            client._pace()
            try:
                paths = client.package.download_tables(
                    url,
                    f"repo-{client.count}-{Path(name).name[-120:]}",
                    PUBLISHER_BOOK_MAX_FILES - client.count,
                )
                client.count += len(paths)
            except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
                _raise_transient(exc)
    except (requests.RequestException, ValueError, KeyError, etree.ParserError) as exc:
        _raise_transient(exc)


def fetch_publisher_assets_by_doi(doi, root):
    """Download public tables into a per-paper directory and return their paths."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    pkg = Package(root)
    try:
        return pkg.fetch_tables(
            pkg._discover_publisher_book_urls({"doi": doi}, include_xml=False)
        )
    finally:
        pkg.session.close()
