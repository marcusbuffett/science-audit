"""Resolve public data availability references and retain per-table provenance."""

import hashlib
import os
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import quote, urlparse

import requests
from lxml import html

from .fetch import BOOKS, PUBLISHER_BOOK_MAX_BYTES, PUBLISHER_BOOK_MAX_FILES, Package

PATTERNS = {
    "zenodo": r"(?:zenodo\.org/records?/|10\.5281/zenodo\.)(\d+)",
    "figshare": r"(?:figshare\.com/articles/(?:[^/]+/)*?(\d+)(?:/(\d+))?|10\.6084/m9\.figshare\.(\d+)(?:\.v(\d+))?)",
    "osf": r"(?:osf\.io/|10\.17605/osf\.io/)([a-z0-9]+)",
    "github": r"github\.com/([\w.-]+/[\w.-]+)(?:/(?:tree|blob)/([\w.-]+))?",
    "dryad": r"(?:datadryad\.org/|10\.5061/dryad\.)(.+)",
    "mendeley": r"(?:data\.mendeley\.com/datasets/|10\.17632/)(.+)",
    "dataverse": r"(?:[\w.-]*dataverse[\w.-]*/|10\.7910/dvn/)(.+)",
}


def extract_repo_links(document):
    """Accept JATS or HTML, including plain-text DOIs and xlink:href."""
    if not document.strip():
        return []
    tree = html.fromstring(document.encode() if isinstance(document, str) else document)
    sections = []
    for tag in tree.iter("sec", "section", "div", "h2", "h3", "title"):
        label = " ".join(
            [tag.get("id", ""), tag.get("sec-type", ""), tag.get("class", "")]
        )
        if tag.tag in ("h2", "h3", "title"):
            label = tag.text_content()
        if re.search(
            r"(?:data[ _-]*(?:and code[ _-]*)?availab|availability of data)",
            label,
            re.IGNORECASE,
        ):
            sections.append(
                tag.getparent() if tag.tag in ("h2", "h3", "title") else tag
            )
    links = {}
    for section in sections:
        values = [
            v
            for el in section.iter()
            for k, v in el.attrib.items()
            if k.endswith("href")
        ]
        values.extend(section.itertext())
        for value in values:
            for raw in re.findall(
                r"https?://[^\s<>\"']+|10\.\d{4,9}/[^\s<>\"']+", value, re.IGNORECASE
            ):
                url = raw.rstrip(".,);]")
                key = re.sub(
                    r"^https?://(?:(?:dx\.)?doi\.org/|www\.)?",
                    "",
                    url,
                    flags=re.IGNORECASE,
                )
                for repo, pattern in PATTERNS.items():
                    match = re.match(pattern, key, re.IGNORECASE)
                    if not match:
                        continue
                    groups = [g for g in match.groups() if g]
                    ident = groups[0].removesuffix(".git")
                    version = groups[1] if len(groups) > 1 else None
                    if repo == "github" and any(
                        s in (".", "..") for s in ident.split("/")
                    ):
                        continue
                    links.setdefault(
                        (repo, ident, version),
                        {"repo": repo, "id": ident, "url": url, "version": version},
                    )
                    break
    return list(links.values())


class RepositoryClient:
    """Reuse one client per paper to share the download budget and request pacing."""

    def __init__(self, root, interval=0.5):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.package = Package(root)
        self.interval = interval
        self.next_request = 0.0
        self.count = 0

    def close(self):
        self.package.session.close()

    def _pace(self):
        time.sleep(max(0, self.next_request - time.monotonic()))
        self.next_request = time.monotonic() + self.interval

    def _json(self, url):
        self._pace()
        headers = {}
        token = os.getenv("GITHUB_TOKEN")
        if token and url.startswith("https://api.github.com/"):
            headers["Authorization"] = f"Bearer {token}"
        with self.package.session.get(url, headers=headers, timeout=20) as response:
            response.raise_for_status()
            return response.json()

    def _files(self, link):
        repo, ident = link["repo"], link["id"]
        if repo == "zenodo":
            record = self._json(f"https://zenodo.org/api/records/{ident}")
            meta = record.get("metadata") or {}
            link.update(
                version=meta.get("version") or ident, license=meta.get("license")
            )
            for f in record.get("files") or []:
                links = f.get("links") or {}
                dl = links.get("content") or links.get("self")
                name = f.get("key")
                if name and dl:
                    yield (name, dl, f.get("size"))
        elif repo == "figshare":
            version = link.get("version")
            record = self._json(
                f"https://api.figshare.com/v2/articles/{ident}"
                + (f"/versions/{version}" if version else "")
            )
            link.update(
                version=record.get("version", version), license=record.get("license")
            )
            for f in record.get("files") or []:
                name = f.get("name")
                dl = f.get("download_url") or f.get("downloadUrl")
                if name and dl:
                    yield name, dl, f.get("size")
        elif repo == "osf":
            pages = [f"https://api.osf.io/v2/nodes/{ident}/files/osfstorage/"]
            seen = set()
            while pages and len(seen) < 12:
                url = pages.pop(0)
                if not url or url in seen or not url.startswith("https://api.osf.io/"):
                    continue
                seen.add(url)
                page = self._json(url)
                pages.append((page.get("links") or {}).get("next"))
                for f in page.get("data") or []:
                    attrs = f.get("attributes") or {}
                    if attrs.get("kind") == "folder":
                        rel = (
                            (f.get("relationships") or {})
                            .get("files", {})
                            .get("links", {})
                            .get("related", {})
                            .get("href")
                        )
                        if rel:
                            pages.append(rel)
                    else:
                        dl = (f.get("links") or {}).get("download")
                        name = attrs.get("name")
                        if name and dl:
                            link["version"] = attrs.get("current_version") or attrs.get(
                                "date_modified"
                            )
                            yield name, dl, attrs.get("size")
        elif repo == "github":
            base = f"https://api.github.com/repos/{ident}"
            ref = quote(link.get("version") or "HEAD", safe="")
            sha = (self._json(f"{base}/commits/{ref}") or {}).get("sha")
            if not sha:
                return
            link["version"] = sha
            tree = self._json(f"{base}/git/trees/{sha}?recursive=1") or {}
            for f in tree.get("tree") or []:
                path = f.get("path")
                if not path or f.get("type") != "blob" or (
                    f.get("size", 0) < 4096
                    and not re.search(
                        r"(?:^|/)(?:data|source|fig)", path, re.IGNORECASE
                    )
                ):
                    continue
                yield (
                    path,
                    f"https://raw.githubusercontent.com/{ident}/{sha}/{quote(path)}",
                    f.get("size"),
                )

    def fetch(self, reference):
        link = {"license": None, "version": None, **reference}
        if link["repo"] in ("dryad", "mendeley"):
            return [dict(link, status="auth_required")]
        if link["repo"] == "dataverse":
            return [dict(link, status="unsupported")]
        results = []
        try:
            for name, url, size in self._files(link):
                if self.count >= PUBLISHER_BOOK_MAX_FILES:
                    break
                if Path(name).suffix.lower() not in BOOKS | {".zip"} or (
                    size and size > PUBLISHER_BOOK_MAX_BYTES
                ):
                    continue
                parsed = urlparse(url)
                if parsed.scheme != "https" or not any(
                    parsed.hostname == h or (parsed.hostname or "").endswith("." + h)
                    for h in (
                        "zenodo.org",
                        "figshare.com",
                        "osf.io",
                        "raw.githubusercontent.com",
                    )
                ):
                    continue
                self._pace()
                dest = f"repo-{self.count}-{Path(name).name[-120:]}"
                paths = self.package.download_tables(
                    url, dest, PUBLISHER_BOOK_MAX_FILES - self.count
                )
                for path in paths:
                    with path.open("rb") as stream:
                        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                    results.append(
                        dict(
                            link,
                            status="downloaded",
                            download_url=url,
                            path=str(path),
                            sha256=checksum,
                        )
                    )
                    self.count += 1
        except (
            requests.RequestException,
            OSError,
            ValueError,
            KeyError,
            zipfile.BadZipFile,
        ) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            results.append(
                dict(
                    link,
                    status="auth_required" if status in (401, 403) else "error",
                    error=type(exc).__name__,
                )
            )
        return results or [dict(link, status="no_tables")]
