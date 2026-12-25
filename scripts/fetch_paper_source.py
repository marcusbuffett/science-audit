#!/usr/bin/env python3
"""Fetch primary-source files for a paper from sanctioned, zero-503 mirrors first.

Order of sources:
1. Staged publisher bundle from grade_s_candidates.impact_signals
   (staged_local_dir or staged_gcs_prefix in gs://mbuffett-science-audit-corpus/staged_publisher/...)
2. PMC Open Access S3 (https://pmc-oa-opendata.s3.amazonaws.com/<PMCID>.<v>/...)
   for XML, PDF, full text, and all MOESM/supplementary spreadsheets
3. Europe PMC metadata & fullTextXML (when available) + Crossref JSON metadata
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
BOOK_EXTS = {".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".zip", ".xml", ".pdf", ".txt", ".json"}


def _load_env() -> None:
    env_file = ROOT / ".env.local"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _http_get(url: str, dest: Path, timeout: int = 30) -> bool:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ScienceAudit/2.0 (+https://audit.science)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
            if not data:
                return False
            dest.write_bytes(data)
            return True
    except Exception:
        return False


def _http_json(url: str, timeout: int = 20) -> dict | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ScienceAudit/2.0 (+https://audit.science)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _s3_to_https(s3_url: str) -> str:
    clean = s3_url.split("?", 1)[0]
    if clean.startswith("s3://"):
        rest = clean[5:]
        bucket, _, key = rest.partition("/")
        return f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key, safe='/._-')}"
    return clean


def fetch_paper(paper_id: str, out_dir: Path, *, include_figures: bool = False) -> dict:
    _load_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "paper_id": paper_id,
        "out_dir": str(out_dir.resolve()),
        "sources_used": [],
        "files": [],
        "doi": None,
        "pmcid": paper_id if paper_id.startswith("PMC") else None,
        "errors": [],
    }

    row = None
    db_url = os.environ.get("DATABASE_URL")
    if db_url:
        with psycopg.connect(db_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT pmcid, pmid, doi, s3_bucket, s3_key, impact_signals, source_urls
                FROM grade_s_candidates
                WHERE pmcid = %s
                """,
                (paper_id,),
            )
            r = cur.fetchone()
            if r:
                row = {
                    "pmcid": r[0],
                    "pmid": r[1],
                    "doi": r[2],
                    "s3_bucket": r[3],
                    "s3_key": r[4],
                    "impact_signals": r[5] or {},
                    "source_urls": r[6],
                }
                result["doi"] = r[2]

    # 1. Staged publisher bundle (local cache or GCS gs://mbuffett-science-audit-corpus/staged_publisher/...)
    signals = (row or {}).get("impact_signals") or {}
    local_dir = signals.get("staged_local_dir")
    gcs_prefix = signals.get("staged_gcs_prefix")
    staged_ok = False
    if local_dir and Path(local_dir).is_dir() and (Path(local_dir) / "manifest.json").is_file():
        staged_dir = out_dir / "staged"
        staged_dir.mkdir(exist_ok=True)
        for p in sorted(Path(local_dir).iterdir()):
            if p.is_file():
                dst = staged_dir / p.name
                shutil.copy2(p, dst)
                result["files"].append(str(dst))
        staged_ok = True
        result["sources_used"].append("staged_local_dir")
    elif gcs_prefix:
        staged_dir = out_dir / "staged"
        staged_dir.mkdir(exist_ok=True)
        prefix_clean = gcs_prefix.rstrip("/") + "/*"
        gcloud = shutil.which("gcloud")
        if gcloud:
            proc = subprocess.run(
                [gcloud, "storage", "cp", prefix_clean, str(staged_dir) + "/"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0:
                copied = sorted(p for p in staged_dir.iterdir() if p.is_file())
                for p in copied:
                    result["files"].append(str(p))
                if copied:
                    staged_ok = True
                    result["sources_used"].append("staged_gcs_prefix")
            else:
                result["errors"].append(f"gcloud storage cp failed: {proc.stderr.strip()[:200]}")

    # 2. Resolve PMCID via Europe PMC if paper_id is DOI_* or PMID*
    pmcid = result["pmcid"]
    if not pmcid and result["doi"]:
        epmc = _http_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
            + urllib.parse.urlencode({"query": f'DOI:"{result["doi"]}"', "format": "json", "resultType": "core"})
        )
        res_list = ((epmc or {}).get("resultList") or {}).get("result") or []
        if res_list:
            (out_dir / "europepmc_meta.json").write_text(json.dumps(res_list[0], indent=2), encoding="utf-8")
            result["files"].append(str(out_dir / "europepmc_meta.json"))
            result["sources_used"].append("europepmc_meta")
            if res_list[0].get("pmcid"):
                pmcid = res_list[0]["pmcid"]
                result["pmcid"] = pmcid

    # 3. PMC Open Access S3 (XML, PDF, text, and ALL MOESM spreadsheets — zero bot-blocks)
    if pmcid and pmcid.startswith("PMC"):
        meta_url = f"https://pmc-oa-opendata.s3.amazonaws.com/metadata/{pmcid}.1.json"
        s3_meta = _http_json(meta_url)
        if s3_meta:
            s3_dir = out_dir / "pmc_s3"
            s3_dir.mkdir(exist_ok=True)
            (s3_dir / f"{pmcid}.metadata.json").write_text(json.dumps(s3_meta, indent=2), encoding="utf-8")
            result["files"].append(str(s3_dir / f"{pmcid}.metadata.json"))
            result["sources_used"].append("pmc_oa_s3")
            if not result["doi"] and s3_meta.get("doi"):
                result["doi"] = s3_meta["doi"]
            urls_to_fetch: list[str] = []
            for k in ("xml_url", "text_url", "pdf_url"):
                if s3_meta.get(k):
                    urls_to_fetch.append(_s3_to_https(s3_meta[k]))
            for mu in s3_meta.get("media_urls") or []:
                https_u = _s3_to_https(mu)
                ext = Path(urllib.parse.urlparse(https_u).path).suffix.lower()
                if include_figures or ext in {".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".zip", ".pdf", ".docx", ".doc"}:
                    urls_to_fetch.append(https_u)
            for u in urls_to_fetch:
                fname = Path(urllib.parse.urlparse(u).path).name
                dst = s3_dir / fname
                if _http_get(u, dst, timeout=45):
                    result["files"].append(str(dst))
        elif row and row.get("s3_bucket") and row.get("s3_key"):
            s3_dir = out_dir / "pmc_s3"
            s3_dir.mkdir(exist_ok=True)
            u = f"https://{row['s3_bucket']}.s3.amazonaws.com/{urllib.parse.quote(row['s3_key'], safe='/._-')}"
            dst = s3_dir / Path(row["s3_key"]).name
            if _http_get(u, dst, timeout=45):
                result["files"].append(str(dst))
                result["sources_used"].append("pmc_oa_s3_key")

        # Also try Europe PMC fullTextXML if PMC S3 had no XML
        if not any(f.endswith(".xml") for f in result["files"]):
            xml_dst = out_dir / f"{pmcid}.europepmc.xml"
            if _http_get(
                f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                xml_dst,
                timeout=30,
            ):
                result["files"].append(str(xml_dst))
                result["sources_used"].append("europepmc_fulltext_xml")

    # 4. Crossref metadata fallback for title/abstract/journal/notices when DOI exists
    if result["doi"]:
        cr = _http_json(f"https://api.crossref.org/works/{urllib.parse.quote(result['doi'], safe='')}")
        if cr and cr.get("message"):
            cr_dst = out_dir / "crossref_meta.json"
            cr_dst.write_text(json.dumps(cr["message"], indent=2), encoding="utf-8")
            result["files"].append(str(cr_dst))
            result["sources_used"].append("crossref_meta")

    result["ok"] = bool(staged_ok or any(f.endswith((".xlsx", ".xls", ".csv", ".tsv", ".xml")) for f in result["files"]))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch primary paper sources via staged GCS and PMC OA S3")
    ap.add_argument("--paper-id", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--include-figures", action="store_true")
    args = ap.parse_args()
    res = fetch_paper(args.paper_id, args.out, include_figures=args.include_figures)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
