"""Fetch one version of one article into bounded, ephemeral storage."""

import html
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Timer
from urllib.parse import quote, unquote, urljoin, urlparse

import requests
from lxml import etree
from lxml import html as markup
from requests.adapters import HTTPAdapter
from urllib3.exceptions import HTTPError as TransportError
from urllib3.util.retry import Retry

from . import safe_etree as ET
from .pacing import BREAKER, FetchError, HostPacer, PublisherAdapter, RateLimited

S3 = "https://pmc-oa-opendata.s3.amazonaws.com/"
EU = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
FIGURES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
XML = {".xml", ".nxml"}
BOOKS = {".xlsx", ".xls", ".csv", ".tsv"}
RAW_FILES = {".fcs"}
ARCHIVES = {".zip", ".rar"}
ASSETS = FIGURES | XML | BOOKS | RAW_FILES | {".pdf"}
REPOSITORY_MAX_BYTES = 50 << 20
TABLE_ASSETS = ASSETS - FIGURES - RAW_FILES - {".pdf"}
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


REPOSITORY_HOSTS = ("figshare.com", "zenodo.org", "datadryad.org", "osf.io")
ALLOWED_PUBLISHER_HOSTS = (
    "static-content.springer.com",
    "media.springernature.com",
    "cdn.elifesciences.org",
    "journals.plos.org",
) + REPOSITORY_HOSTS
SPRINGER_ESM_RX = re.compile(
    r"https://(?:static-content\.springer\.com/esm/|"
    r"media\.springernature\.com/(?:original|full)/springer-static/)"
    r"[^\x22'\s<>?#]+?\.(?:xlsx?|csv|tsv|zip|rar)\b(?:\?[^\x22'\s<>]*)?",
    re.IGNORECASE,
)
ELIFE_BOOK_RX = re.compile(
    r"https://cdn\.elifesciences\.org/articles/[^\"'\s<>]+?\.(?:xlsx?|csv|tsv|zip|rar)(?:\?[^\"'\s<>]*)?",
    re.IGNORECASE,
)
XML_BOOK_URL_RX = re.compile(
    r"https://[A-Za-z0-9.-]+/[^\"'\s<>]+?\.(?:xlsx?|csv|tsv|zip|rar)(?:\?[^\"'\s<>]*)?",
    re.IGNORECASE,
)


def _repository_url(url):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return (
        parsed.scheme == "https"
        and parsed.username is None
        and parsed.port in (None, 443)
        and any(host == h or host.endswith("." + h) for h in REPOSITORY_HOSTS)
    )


def dataset_links(text, *, stored=False):
    from .external_repos import extract_repo_links

    text = re.sub(
        r"<ref-list\b.*?</ref-list>", " ", text, flags=re.IGNORECASE | re.DOTALL
    )
    refs = []
    links = []
    for match in re.finditer(
        r"""(?<![\w./-])(?:https?://|(?:zenodo\.org|figshare\.com|datadryad\.org|osf\.io)/"""
        r"""|10\.\d{4,9}/)[^\s<>"']+""",
        text,
        re.IGNORECASE,
    ):
        url = html.unescape(match[0]).rstrip(".,);]")
        if not url.lower().startswith(("http:", "https:", "10.")):
            url = "https://" + url
        if XML_BOOK_URL_RX.fullmatch(url):
            try:
                if _repository_url(url):
                    links.append({"repo": "file", "id": url, "url": url})
            except ValueError:
                continue
        else:
            refs.append(html.escape(unquote(url)))
    if refs:
        parsed = extract_repo_links(
            f'<section id="data-availability">{" ".join(refs)}</section>'
        )
        links.extend(
            link
            for link in parsed
            if stored or link["repo"] in {"zenodo", "figshare", "dryad", "osf"}
        )
    return links


def _paper_links(paper):
    values = [paper.get("text"), paper.get("data_availability")]
    links = dataset_links(" ".join(v for v in values if isinstance(v, str)))
    if isinstance(paper.get("source_urls"), list):
        sources = " ".join(v for v in paper["source_urls"] if isinstance(v, str))
        links.extend(dataset_links(sources, stored=True))
    return links


@contextmanager
def _rar_output(command, deadline):
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        timer = Timer(max(0, deadline - time.monotonic()), proc.kill)
        timer.start()
        try:
            yield proc.stdout
            if proc.wait():
                raise ValueError("RAR extraction failed")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()


def _rar_members(path):
    tool = next((t for t in ("bsdtar", "unrar", "7z", "7zz") if shutil.which(t)), None)
    if not tool:
        try:
            import rarfile
        except ImportError:
            return
        with rarfile.RarFile(path) as archive:
            if len(archive.infolist()) > 5000:
                return
            for entry in archive.infolist():
                if (
                    entry.is_file()
                    and not entry.needs_password()
                    and not entry.file_redir
                ):
                    yield entry.filename, partial(archive.open, entry)
        return
    deadline = time.monotonic() + 15
    source = str(path.resolve())
    if tool == "bsdtar":
        listing = [tool, "-tf", source]
        extract = [tool, "-xOf", source, "--"]
    elif tool == "unrar":
        listing = [tool, "lb", "-p-", "--", source]
        extract = [tool, "p", "-inul", "-p-", "--", source]
    else:
        listing = [tool, "l", "-ba", "-slt", "--", source]
        extract = [tool, "x", "-so", "-spd", "--", source]
    with _rar_output(listing, deadline) as output:
        data = output.read((2 << 20) + 1)
        if len(data) > 2 << 20:
            raise ValueError("RAR listing limit")
    names = data.decode().splitlines()
    if tool in ("7z", "7zz"):
        names = [n[7:] for n in names if n.startswith("Path = ")]
    if len(names) > 5000:
        return
    for name in names:
        if not re.search(r"[\x00-\x1f*?\[\]]", name) and not name.startswith(
            ("-", "@")
        ):
            yield name, partial(_rar_output, [*extract, name], deadline)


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

    def copy(self, source, name, *, max_bytes=LIMIT):
        with (self.root / name).open("xb") as out:
            while chunk := source.read(min(1 << 18, max_bytes + 1)):
                with self.lock:
                    self.remaining -= len(chunk)
                    if self.remaining < 0:
                        self.remaining = 0
                        raise ValueError("package limit")
                max_bytes -= len(chunk)
                if max_bytes < 0:
                    raise ValueError("file limit")
                out.write(chunk)

    def download(self, url, name):
        with self.session.get(url, stream=True, timeout=(6, 30)) as r:
            r.raise_for_status()
            r.raw.decode_content = True
            self.copy(r.raw, name)

    def _record_members(self, archive: Path, members: dict[Path, str]):
        if not members:
            return
        path = self.root / "_archive_manifest.json"
        with self.lock:
            manifest = json.loads(path.read_bytes()) if path.exists() else {}
            for dest, member in members.items():
                manifest[dest.name] = {"archive": archive.name, "member_path": member}
            with NamedTemporaryFile("w", dir=self.root, delete=False) as out:
                json.dump(manifest, out, separators=(",", ":"))
            os.replace(out.name, path)

    def _rar_tables(self, path, slots):
        tables = {}
        try:
            with path.open("rb") as stream:
                if stream.read(7) not in (b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01"):
                    return []
            limit = min(PUBLISHER_BOOK_MAX_BYTES, 200 * path.stat().st_size)
            for i, (name, open_member) in enumerate(_rar_members(path)):
                if len(tables) >= slots or self.remaining <= 0 or limit <= 0:
                    break
                item = Path(name)
                if (
                    item.suffix.lower() not in BOOKS
                    or item.is_absolute()
                    or ".." in item.parts
                    or "\\" in name
                ):
                    continue
                dest = self.root / f"{path.stem[:35]}-{i}-{item.name[-130:]}"
                if dest.exists():
                    continue
                try:
                    with open_member() as src:
                        self.copy(src, dest.name, max_bytes=min(self.remaining, limit))
                    size = dest.stat().st_size
                    if size:
                        limit -= size
                        tables[dest] = name
                    else:
                        dest.unlink()
                except Exception:
                    dest.unlink(missing_ok=True)
                    raise
            self._record_members(path, tables)
        except Exception:
            logging.getLogger(__name__).debug("RAR extraction failed", exc_info=True)
            for table in tables:
                table.unlink(missing_ok=True)
            return []
        finally:
            path.unlink(missing_ok=True)
        return list(tables)

    def unpack(self, name, depth=0):
        if depth > 2:
            raise ValueError("archive depth")
        path = self.root / name
        if path.suffix.lower() == ".rar":
            return self._rar_tables(path, PUBLISHER_BOOK_MAX_FILES)
        members = {}
        iszip = name.lower().endswith(".zip")
        with zipfile.ZipFile(path) if iszip else tarfile.open(path, "r|gz") as archive:
            for i, item in enumerate(archive.infolist() if iszip else archive):
                if i >= 5000:
                    raise ValueError("archive limit")
                if not iszip and not item.isfile():
                    continue
                member = item.filename if iszip else item.name
                file = Path(member)
                ext = file.suffix.lower()
                if ext not in self.assets | ARCHIVES:
                    self.skipped_pdf |= ext == ".pdf"
                    continue
                dest = self.root / f"{path.stem[:35]}-{i}-{file.name[-130:]}"
                with archive.open(item) if iszip else archive.extractfile(item) as src:
                    self.copy(src, dest.name)
                if ext in ARCHIVES:
                    self.unpack(dest.name, depth + 1)
                else:
                    members[dest] = member
        self._record_members(path, members)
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
        if len(names) > 5000 or suffixes & (self.assets | ARCHIVES):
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
                if match and Path(k).suffix.lower() in ASSETS | ARCHIVES:
                    versions.setdefault(int(match[1]), []).append(
                        (k, int(item.findtext("{*}Size")))
                    )
            token = root.findtext("{*}NextContinuationToken")
            if not token:
                break
            params["continuation-token"] = token
        objects = versions[max(versions)]
        wanted = [
            (k, n)
            for k, n in objects
            if Path(k).suffix.lower() in self.assets | ARCHIVES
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
            if Path(name).suffix.lower() in ARCHIVES:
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
            try:
                self.copy(r.raw, name, max_bytes=max_bytes)
            except FileExistsError:
                raise
            except Exception:
                (self.root / name).unlink(missing_ok=True)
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
                direct = isinstance(
                    self.session.get_adapter(article_url), PublisherAdapter
                )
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
        if target.suffix.lower() == ".rar":
            return self._rar_tables(target, slots)
        if target.suffix.lower() != ".zip":
            return [target]
        tables = {}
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
                    tables[dest] = item.filename
            self._record_members(target, tables)
            return list(tables)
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
        links = _paper_links(paper)
        for path in self.root.iterdir():
            if path.suffix.lower() in XML:
                with path.open("rb") as stream:
                    links.extend(
                        dataset_links(stream.read(16 << 20).decode(errors="ignore"))
                    )
        tables = []
        if not existing_names or paper.get("corpus_source") == "nih_author_manuscript":
            urls = self._discover_publisher_book_urls(
                paper, on_article=lambda text: links.extend(dataset_links(text))
            )
            tables = self.fetch_tables(
                [u for u in urls if not _repository_url(u)], existing_names
            )
        return self._repository_tables(links, len(tables))

    def fetch_tables(self, urls, existing_names=None, *, errors=None, strict=False):
        existing_names = set(existing_names or ())
        downloaded = []
        for idx, url in enumerate(urls):
            if len(downloaded) >= PUBLISHER_BOOK_MAX_FILES or self.remaining <= 0:
                break
            raw_name = Path(urlparse(url).path).name[-130:]
            if not raw_name or Path(raw_name).suffix.lower() not in BOOKS | ARCHIVES:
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
        from .external_repos import extract_repo_links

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
        links = _paper_links(paper)
        urls = []
        if (paper.get("doi") or "").strip().lower().startswith("10.1038/"):
            try:
                urls = self._discover_publisher_book_urls(
                    paper,
                    include_xml=False,
                    strict=True,
                    on_article=lambda text: links.extend(
                        extract_repo_links(text) + dataset_links(text)
                    ),
                )
            except (requests.RequestException, ValueError, etree.ParserError) as exc:
                if staging:
                    raise FetchError(f"publisher_direct {type(exc).__name__}") from exc
                _raise_transient(exc)
        if (
            staging
            and not links
            and not (paper.get("doi") or "").strip().lower().startswith("10.1038/")
        ):
            raise FetchError("no supported publisher or repository")
        errors = []
        tables = self.fetch_tables(urls, strict=True, errors=errors)
        # Non-transient per-file errors (e.g. oversized table ValueError or corrupt zip)
        # should not discard other already-downloaded publisher tables.
        if (
            staging
            and errors
            and not tables
            and any(e.get("error") not in ("ValueError", "BadZipFile") for e in errors)
        ):
            raise FetchError("incomplete publisher download")
        self._repository_tables(links, len(tables), configure=configure)

    def _repository_tables(self, links, count, *, configure=None):
        if not links or count >= PUBLISHER_BOOK_MAX_FILES or self.remaining <= 0:
            return count
        client = _repository_client(self.root)
        if configure:
            configure(client.package)
        else:
            client.package.session.mount("https://", HTTPAdapter(max_retries=0))
            client.package.session.hooks["response"].append(_guard_response)
        client.count = count
        budget = min(self.remaining, REPOSITORY_MAX_BYTES)
        client.package.remaining = budget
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
                    or client.attempts <= 0
                ):
                    break
                seen.add(key)
                try:
                    if link["repo"] == "github":
                        for result in client.fetch(link):
                            if result.get("error") in NETWORK_ERRORS:
                                raise FetchError("repository " + result["error"])
                    else:
                        _fetch_public_dataset(client, link, direct=bool(configure))
                except RateLimited:
                    if configure:
                        raise
                except FetchError as exc:
                    if (
                        configure
                        and not client.count
                        and not any(
                            code in str(exc)
                            for code in ("HTTP 401", "HTTP 403", "HTTP 404")
                        )
                    ):
                        raise
                except TransportError as exc:
                    if configure and not client.count:
                        _raise_transient(exc)
                except (
                    TypeError,
                    AttributeError,
                    OSError,
                    RuntimeError,
                    OverflowError,
                ):
                    continue
            return client.count
        finally:
            self.remaining -= budget - client.package.remaining
            client.close()

    def fetch(
        self,
        paper,
        *,
        xml_only=False,
        workbooks_and_xml_only=False,
        figures_and_xml_only=False,
        fetch_publisher_books=True,
    ):
        if workbooks_and_xml_only:
            self.assets = TABLE_ASSETS
        elif figures_and_xml_only:
            self.assets = FIGURES | XML
        errors = []
        try:
            if (paper.get("impact_signals") or {}).get("mirror_core_uri"):
                from .staged import load_mirror_bundle

                load_mirror_bundle(
                    paper,
                    self.root,
                    include_supp_pdf=not xml_only and not workbooks_and_xml_only and not figures_and_xml_only,
                )
                if not xml_only and fetch_publisher_books:
                    self.enrich_publisher_books(paper)
                return "gcs_mirror"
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


def _repository_client(root):
    from .external_repos import RepositoryClient

    class Client(RepositoryClient):
        attempts = PUBLISHER_BOOK_MAX_FILES
        metadata_remaining = 8 << 20

        def _json(self, url):
            if url.startswith("https://api.github.com/"):
                return super()._json(url)
            if self.metadata_remaining <= 0:
                raise ValueError("repository metadata limit")
            self._pace()
            with self.package.session.get(url, stream=True, timeout=15) as response:
                response.raise_for_status()
                response.raw.decode_content = True
                data = response.raw.read(self.metadata_remaining + 1)
                self.metadata_remaining -= len(data)
                if self.metadata_remaining < 0:
                    raise ValueError("repository metadata limit")
                return json.loads(data)

    return Client(root)


def _dryad_files(client, doi):
    base = "https://datadryad.org"
    dataset = base + "/api/v2/datasets/" + quote("doi:" + doi, safe="")
    try:
        page = client._json(dataset + "/files")
    except requests.HTTPError as exc:
        if exc.response.status_code != 404:
            raise
        version = client._json(dataset)["_links"]["stash:version"]["href"]
        if not re.fullmatch(r"/api/v2/versions/\d+", version):
            return
        page = client._json(base + version + "/files")
    for file in page["_embedded"]["stash:files"]:
        href = file["_links"]["stash:download"]["href"]
        match = re.fullmatch(r"/api/v2/files/(\d+)/download", href)
        if match:
            yield file["path"], base + href, file.get("size")


def _public_dataset_files(client, link, direct):
    """Resolve only public file IDs on fixed hosts. Never follow a supplied URL."""
    raw = unquote(link["url"])
    if link["repo"] == "file":
        yield Path(urlparse(raw).path).name, link["url"], None
    elif link["repo"] == "dryad":
        match = re.search(r"10\.5061/dryad\.[\w.-]+", raw, re.IGNORECASE)
        if not match:
            return
        if not direct or "/stash/dataset/" in raw:
            yield from _dryad_files(client, match[0])
            return
        base = "https://datadryad.org"
        client._pace()
        with client.package.session.get(
            base + "/dataset/doi:" + match[0], timeout=15
        ) as page:
            page.raise_for_status()
            tree = markup.fromstring(page.content)
        for a in tree.xpath("//a[@href]"):
            if re.fullmatch(r"/downloads/file_stream/\d+", a.get("href")):
                yield a.text_content().strip(), base + a.get("href"), None
    elif link["repo"] == "dataverse":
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
            yield name, f"{base}/access/datafile/{file['id']}?format=original", None
    else:
        yield from client._files(link.copy())


def _download_dataset_file(client, url, dest, slots):
    try:
        return client.package.download_tables(url, dest, slots)
    except requests.HTTPError as exc:
        match = re.fullmatch(r"https://datadryad\.org/api/v2/files/(\d+)/download", url)
        if not match or exc.response.status_code not in (401, 403):
            raise
        client._pace()
        public = "https://datadryad.org/downloads/file_stream/" + match[1]
        return client.package.download_tables(public, dest, slots)


def _fetch_public_dataset(client, link, *, direct):
    try:
        for name, url, size in _public_dataset_files(client, link, direct):
            if (
                client.count >= PUBLISHER_BOOK_MAX_FILES
                or client.package.remaining <= 0
                or client.attempts <= 0
            ):
                break
            if Path(name).suffix.lower() not in BOOKS | ARCHIVES:
                continue
            if size and int(size) > min(
                PUBLISHER_BOOK_MAX_BYTES, client.package.remaining
            ):
                continue
            if link["repo"] != "dataverse" and not _repository_url(url):
                continue
            client.attempts -= 1
            client._pace()
            dest = f"repo-{client.count}-{Path(name).name[-120:]}"
            slots = PUBLISHER_BOOK_MAX_FILES - client.count
            try:
                paths = _download_dataset_file(client, url, dest, slots)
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
