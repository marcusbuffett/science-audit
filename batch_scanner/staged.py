"""Publish the manifest last, and check only its verified tables."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from .fetch import BOOKS, FIGURES, FetchError, PUBLISHER_BOOK_MAX_FILES

STAGED_ASSETS = BOOKS | FIGURES | {".pdf"}
STAGED_MAX_FILES = 80

_BUCKET_LOCK = threading.Lock()
_TOKEN_LOCK = threading.Lock()


def parse_doi_prefixes(values) -> tuple[str, ...]:
    """Normalize repeatable or comma-separated DOI prefix filters."""
    if not values:
        return ()
    if isinstance(values, str):
        values = [values]
    prefixes = []
    for raw in values:
        for part in str(raw).split(","):
            prefix = part.strip().lower()
            if not prefix:
                continue
            if re.fullmatch(r"10\.\d+", prefix):
                prefix += "/"
            if prefix not in prefixes:
                prefixes.append(prefix)
    return tuple(prefixes)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _pmcid_doi_prefix(prefix: str) -> str:
    return "doi_" + re.sub(r"[^a-z0-9._-]+", "_", prefix.lower())


def doi_prefix_sql(values) -> tuple[str, tuple[str, ...]]:
    """Build parameterized SQL predicate matching doi or DOI_* pmcid prefixes."""
    prefixes = parse_doi_prefixes(values)
    if not prefixes:
        return "", ()
    clauses = []
    params = []
    for prefix in prefixes:
        clauses.append(
            "(lower(COALESCE(doi, '')) LIKE %s ESCAPE '\\' OR lower(pmcid) LIKE %s ESCAPE '\\')"
        )
        params.append(_escape_like(prefix) + "%")
        params.append(_escape_like(_pmcid_doi_prefix(prefix)) + "%")
    return "(" + " OR ".join(clauses) + ")", tuple(params)


def matches_doi_prefixes(paper, values) -> bool:
    """Return True if paper matches any requested DOI prefix (or no filter is set)."""
    prefixes = parse_doi_prefixes(values)
    if not prefixes:
        return True
    doi = (paper.get("doi") or "").strip().lower()
    pmcid = (paper.get("pmcid") or "").strip().lower()
    return any(doi.startswith(p) or pmcid.startswith(_pmcid_doi_prefix(p)) for p in prefixes)


@lru_cache
def _create_bucket(name):
    from google.auth.exceptions import DefaultCredentialsError
    from google.cloud import storage
    from google.oauth2.credentials import Credentials

    project = os.getenv("GCP_PROJECT")
    try:
        client = storage.Client(project=project)
    except DefaultCredentialsError:
        if not project:
            try:
                project = subprocess.check_output(
                    ["gcloud", "config", "get-value", "project"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            except (OSError, subprocess.CalledProcessError):
                project = ""
        if not project or project == "(unset)":
            raise

        def refresh(request, scopes):
            with _TOKEN_LOCK:
                token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True)
                return token.strip(), datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=45)

        client = storage.Client(project=project, credentials=Credentials(None, refresh_handler=refresh))
    return client.bucket(name)


def bucket(name):
    with _BUCKET_LOCK:
        return _create_bucket(name)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(root, pmcid, urls, local_dir, bucket_name, *, extensions=BOOKS):
    files = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )
    if any(not path.stat().st_size for path in files):
        raise FetchError("empty table")
    signals = dict(staged_at=datetime.now(timezone.utc).isoformat(),
                   staged_files=len(files), staged_urls=urls)
    if not files:
        return signals
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(dict(pmcid=pmcid, **signals,
                                        sha256={p.name: digest(p) for p in files})))
    if bucket_name:
        prefix = f"staged_publisher/{pmcid}/"
        target = bucket(bucket_name)
        for path in [*files, manifest]:
            target.blob(prefix + path.name).upload_from_filename(str(path))
        signals["staged_gcs_prefix"] = f"gs://{bucket_name}/{prefix}"
    if local_dir:
        target = local_dir / pmcid
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for path in [*files, manifest]:
            path.replace(target / path.name)
        signals["staged_local_dir"] = str(target.resolve())
    return signals


def load_bundle(paper, root, *, local=True):
    signals = paper.get("impact_signals") or {}
    directory = signals.get("staged_local_dir")
    if local and directory and (Path(directory) / "manifest.json").is_file():
        def copy(name):
            try:
                shutil.copyfile(Path(directory) / name, root / name)
            except OSError as exc:
                raise FetchError("staged file unavailable") from exc
    else:
        prefix = urlparse(signals.get("staged_gcs_prefix", ""))
        if prefix.scheme != "gs" or not prefix.netloc:
            raise FetchError("staged bundle unavailable")
        prefix_path = prefix.path.lstrip("/")
        if prefix_path and not prefix_path.endswith("/"):
            prefix_path += "/"
        source = bucket(prefix.netloc)

        def copy(name):
            try:
                source.blob(prefix_path + name).download_to_filename(str(root / name))
            except Exception as exc:
                raise FetchError("staged file unavailable") from exc

    copy("manifest.json")
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_bytes())
    except (ValueError, OSError) as exc:
        raise FetchError("invalid staged manifest") from exc
    finally:
        manifest_path.unlink(missing_ok=True)
    files = manifest.get("sha256") if isinstance(manifest, dict) else None
    if (not isinstance(files, dict)
            or manifest.get("pmcid") != paper["pmcid"]
            or len(files) != signals.get("staged_files")
            or not 0 < len(files) <= STAGED_MAX_FILES):
        raise FetchError("invalid staged manifest")
    for name, checksum in files.items():
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() not in STAGED_ASSETS:
            raise FetchError("invalid staged filename")
        copy(name)
        if digest(root / name) != checksum:
            raise FetchError("staged checksum mismatch")


def _extract_mirror_tar_zst(uri: str, offset: int, length: int, root: Path, *, expected_sha256: str = "") -> None:
    import io
    import tarfile
    import zstandard as zstd

    parsed = urlparse(uri)
    if parsed.scheme != "gs" or not parsed.netloc or length <= 0:
        raise FetchError("invalid mirror URI")
    blob = bucket(parsed.netloc).blob(parsed.path.lstrip("/"))
    try:
        raw = blob.download_as_bytes(start=offset, end=offset + length - 1)
    except Exception as exc:
        raise FetchError("mirror download failed") from exc
    if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise FetchError("mirror checksum mismatch")
    tar_bytes = zstd.ZstdDecompressor().decompress(raw)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name or name == "_mirror_meta.json" or ".." in member.name:
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            (root / name).write_bytes(src.read())


def load_mirror_bundle(paper, root, *, include_supp_pdf: bool = True) -> None:
    signals = paper.get("impact_signals") or {}
    core_uri = signals.get("mirror_core_uri")
    core_off = int(signals.get("mirror_core_offset") or 0)
    core_len = int(signals.get("mirror_core_length") or 0)
    if not core_uri or core_len <= 0:
        raise FetchError("mirror metadata incomplete")
    _extract_mirror_tar_zst(
        core_uri,
        core_off,
        core_len,
        Path(root),
        expected_sha256=str(signals.get("mirror_core_sha256") or ""),
    )
    if include_supp_pdf and signals.get("mirror_supp_uri") and int(signals.get("mirror_supp_length") or 0) > 0:
        try:
            _extract_mirror_tar_zst(
                signals["mirror_supp_uri"],
                int(signals.get("mirror_supp_offset") or 0),
                int(signals["mirror_supp_length"]),
                Path(root),
            )
        except FetchError:
            pass
