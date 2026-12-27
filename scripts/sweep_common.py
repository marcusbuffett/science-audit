import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

import requests
from psycopg.errors import UndefinedTable
from psycopg.types.json import Jsonb
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if __package__:
    from .audit_db import connect
else:
    from audit_db import connect


def load_cursor(sweep_name: str, fallback_file: Path | None = None) -> set[str]:
    checked = set()
    if fallback_file and fallback_file.is_file():
        with fallback_file.open(encoding="utf-8") as stream:
            checked.update(line.strip() for line in stream if line.strip())
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT item_key FROM sweep_cursors WHERE sweep_name = %s",
                (sweep_name,),
            )
            checked.update(row["item_key"] for row in rows)
    except UndefinedTable:
        pass
    return checked


def record_cursor(
    sweep_name: str, keys: Iterable[str], fallback_file: Path | None = None
) -> int:
    items = sorted({key.strip() for key in keys if key.strip()})
    if not items:
        return 0
    if any("\n" in key or "\r" in key for key in items):
        raise ValueError("Cursor keys must fit on a single line")
    try:
        with connect() as conn:
            inserted = conn.execute(
                """INSERT INTO sweep_cursors (sweep_name, item_key)
                   SELECT %s, item_key FROM unnest(%s::text[]) AS items(item_key)
                   ON CONFLICT DO NOTHING""",
                (sweep_name, items),
            ).rowcount
    except UndefinedTable:
        if fallback_file is None:
            raise
        inserted = 0
    if inserted:
        with connect() as conn:
            rows = conn.execute(
                """SELECT item_key FROM sweep_cursors
                   WHERE sweep_name = %s AND item_key = ANY(%s)""",
                (sweep_name, items),
            )
            if {row["item_key"] for row in rows} != set(items):
                raise RuntimeError("Sweep cursor post-commit readback mismatch")
    if fallback_file:
        fallback_file.parent.mkdir(parents=True, exist_ok=True)
        with fallback_file.open("a+b") as stream:
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
            stream.write(("\n".join(items) + "\n").encode())
    return inserted


class _GitHubAuth(requests.auth.AuthBase):
    def __call__(self, request):
        url = urlsplit(request.url)
        if url.scheme != "https" or url.netloc not in (
            "api.github.com",
            "api.github.com:443",
        ):
            return request
        if token := os.getenv("GITHUB_TOKEN"):
            request.headers.setdefault("Authorization", f"Bearer {token}")
        return request


def make_session(
    user_agent: str = "AuditScienceForensics/1.8 (+https://audit.science)",
    total_retries: int = 3,
) -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    session.auth = _GitHubAuth()
    retries = Retry(
        total=total_retries,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        raise_on_status=False,
    )
    for scheme in ("http://", "https://"):
        session.mount(scheme, HTTPAdapter(max_retries=retries))
    return session


def canonical_paper_id(
    conn, *, pmcid: str | None = None, doi: str | None = None, pmid: str | None = None
) -> str | None:
    doi = doi.strip() if doi else None
    for predicate, value in (
        ("pmcid = %s", pmcid),
        ("doi <> '' AND lower(doi) = lower(%s)", doi),
        ("pmid = %s", pmid),
    ):
        if not value or not value.strip():
            continue
        row = conn.execute(
            f"""SELECT pmcid FROM (
                    SELECT pmcid FROM grade_s_candidates WHERE {predicate}
                    UNION ALL
                    SELECT pmcid FROM papers WHERE {predicate}
                ) matches ORDER BY (pmcid ~ '^PMC[0-9]+$') DESC, pmcid LIMIT 1""",
            (value.strip(), value.strip()),
        ).fetchone()
        if row:
            return row["pmcid"]
    return "DOI_" + doi.replace("/", "_") if doi else None


def _prepare_hit(record):
    paper_id = record["paper_id"]
    if not isinstance(paper_id, str) or not paper_id.strip():
        raise ValueError("Each hit needs a paper_id")
    evidence = record.get("evidence_json", record)
    fingerprint = record.get("fingerprint") or evidence.get("fingerprint")
    if not fingerprint:
        fingerprint = hashlib.sha256(
            json.dumps(evidence, sort_keys=True).encode()
        ).hexdigest()
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("Invalid hit fingerprint")
    evidence = json.loads(
        json.dumps(dict(evidence, fingerprint=fingerprint), allow_nan=False)
    )
    return {
        "paper_id": paper_id,
        "score": float(record.get("score", 0.95)),
        "summary": record.get("summary", evidence.get("rule", "")),
        "evidence_json": evidence,
    }


def _insert_hits(conn, scanner_name, hits):
    rows = conn.execute(
        """WITH allocation AS (
               SELECT CASE WHEN a.attidentity <> ''
                           THEN pg_get_serial_sequence('scanner_hits', 'id')::regclass
                           ELSE (
                               SELECT seq.oid FROM pg_attrdef d
                               JOIN pg_depend dep ON dep.classid = 'pg_attrdef'::regclass
                                   AND dep.objid = d.oid AND dep.refclassid = 'pg_class'::regclass
                               JOIN pg_class seq ON seq.oid = dep.refobjid AND seq.relkind = 'S'
                               WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum
                           ) END AS seq,
                      (SELECT COALESCE(MAX(id), 0) FROM scanner_hits) AS last_id
               FROM pg_attribute a
               WHERE a.attrelid = 'scanner_hits'::regclass AND a.attname = 'id'
           )
           INSERT INTO scanner_hits
               (id, paper_id, scanner_name, score, status, summary, evidence_json)
           OVERRIDING SYSTEM VALUE
           SELECT GREATEST(nextval(seq), last_id + row_number() OVER ()),
                  paper_id, %s, score, 'new', summary, evidence_json
           FROM allocation CROSS JOIN jsonb_to_recordset(%s) AS hit(
               paper_id text, score double precision, summary text, evidence_json jsonb)
           RETURNING id, paper_id, evidence_json->>'fingerprint' AS fingerprint""",
        (scanner_name, Jsonb(list(hits.values()))),
    )
    inserted = {row["id"]: hits[row["paper_id"], row["fingerprint"]] for row in rows}
    if len(inserted) != len(hits):
        raise RuntimeError("Scanner hit insert count mismatch")
    return inserted


def enqueue_hits(
    scanner_name: str,
    records: Iterable[dict],
    *,
    skip_existing_findings: bool = True,
    check_invariants: bool = False,
) -> dict[str, int]:
    counts = {"enqueued": 0, "already_queued": 0, "skipped_existing_finding": 0}
    prepared = [_prepare_hit(record) for record in records]
    if not prepared:
        return counts

    paper_ids = list({hit["paper_id"] for hit in prepared})
    with connect() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(99001)")
        existing = set()
        if skip_existing_findings:
            existing = {
                row["paper_id"]
                for row in conn.execute(
                    "SELECT DISTINCT paper_id FROM findings WHERE paper_id = ANY(%s)",
                    (paper_ids,),
                )
            }
        queued = {
            (row["paper_id"], row["fingerprint"])
            for row in conn.execute(
                """SELECT paper_id, evidence_json->>'fingerprint' AS fingerprint
                   FROM scanner_hits WHERE scanner_name = %s AND paper_id = ANY(%s)
                   AND evidence_json ? 'fingerprint'""",
                (scanner_name, paper_ids),
            )
        }
        hits = {}
        for hit in prepared:
            key = hit["paper_id"], hit["evidence_json"]["fingerprint"]
            if hit["paper_id"] in existing:
                counts["skipped_existing_finding"] += 1
            elif key in queued or key in hits:
                counts["already_queued"] += 1
            else:
                hits[key] = hit
        if not hits:
            return counts
        inserted = _insert_hits(conn, scanner_name, hits)

    with connect() as conn:
        rows = conn.execute(
            """SELECT id, paper_id, score, summary, evidence_json
               FROM scanner_hits WHERE scanner_name = %s AND id = ANY(%s)""",
            (scanner_name, list(inserted)),
        )
        actual = {row.pop("id"): row for row in rows}
    if actual != inserted:
        raise RuntimeError("Scanner hit post-commit readback mismatch")
    if check_invariants:
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("check_db_invariants.py"),
                "--strict",
            ],
            check=True,
            stdout=sys.stderr,
        )
    counts["enqueued"] = len(inserted)
    return counts
