#!/usr/bin/env python3
"""Positive-Hit Sibling Escalation (Blueprint #13 from Signifier Mining).

Papers with a confirmed critical anomaly have a ~70% empirical base rate of
harboring additional unreported anomalies in sibling Source Data workbooks or
untouched figures.

This script:
1. Queries confirmed cross-model-verified `critical` papers (flagship &
   leading-specialty venues first, then citations DESC).
2. Fetches ALL available Source Data workbooks for each paper (GCS staged
   bundle, publisher direct Springer Nature / eLife, and/or PMC S3/Europe PMC)
   with our xl/media/* zip bypass active.
3. Extracts OOXML `docProps/core.xml` provenance (`lastModifiedBy`, `creator`,
   `modified`) to identify shared-editor and outlier workbooks.
4. Runs both `batch_v15` (excluding noisy `row_stratified_keyboard_mashing`)
   and `batch_v10` (excluding `ZERO_TP_RULES`) across every workbook.
5. Filters out any hit whose workbook + sheet are already covered by existing
   findings on that paper, deduplicates via deterministic fingerprint, and
   enqueues brand-new sibling leads into `scanner_hits` under
   `batch_v15/sibling_escalation` (top priority in `audit_queue_cli.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defusedxml import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from batch_scanner.detectors import source_data_forensics_v10 as v10
from batch_scanner.detectors import source_data_forensics_v15 as v15
from batch_scanner.fetch import BOOKS, Package
from scripts.audit_db import connect
from scripts.audit_queue_cli import ZERO_TP_RULES

SKIP_RULES: set[str] = {
    "row_stratified_keyboard_mashing",
    *{r.split("/", 1)[-1] for r in ZERO_TP_RULES},
}

MOESM_RE = re.compile(r"moesm(\d+)", re.IGNORECASE)
SUPP_FILE_RE = re.compile(r"\b([a-z0-9_.-]+\.(?:xlsx?|csv|tsv))\b", re.IGNORECASE)
GENERIC_EDITORS = {"", "user", "admin", "administrator", "author", "microsoft office user", "openpyxl", "python", "pc", "owner"}
CHECKPOINT_FILE = REPO_ROOT / "data_tmp" / "sibling_escalation_swept.jsonl"


def normalize_asset_name(name: str) -> str:
    """Strip fetch prefixes like 'pub3-' or '0-' and lowercase."""
    s = Path(str(name or "")).name.strip().lower()
    s = re.sub(r"^(?:pub)?\d+-", "", s)
    return s


def extract_moesm_id(text: str) -> str | None:
    m = MOESM_RE.search(text or "")
    return f"moesm{m.group(1)}" if m else None


def normalize_sheet_token(name: str) -> str:
    """Normalize sheet/figure names for conservative overlap matching."""
    s = (name or "").strip().lower()
    s = re.sub(r"\bextended\s+data\s+", "ed ", s)
    s = re.sub(r"\bsupplementary\s+", "supp ", s)
    s = re.sub(r"\bfigures?\b|\bfigs?\.?", "fig", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def extract_existing_coverage(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Build sets of assets, MOESM tags, and normalized text from existing findings."""
    blobs: list[str] = []
    assets: set[str] = set()
    moesms: set[str] = set()
    sheets: set[str] = set()
    summaries: list[dict[str, Any]] = []

    for f in findings:
        ev = f.get("evidence_json") or {}
        if isinstance(ev, str):
            try:
                ev = json.loads(ev)
            except json.JSONDecodeError:
                ev = {}
        blob = " ".join(
            [
                str(f.get("title") or ""),
                str(f.get("summary") or ""),
                json.dumps(ev, default=str),
            ]
        )
        blobs.append(blob.lower())

        for m in MOESM_RE.finditer(blob):
            moesms.add(f"moesm{m.group(1)}")
        for m in SUPP_FILE_RE.finditer(blob):
            assets.add(normalize_asset_name(m.group(1)))

        # Pull explicit sheet names if stored in evidence_json
        def _walk_sheets(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("sheet", "sheet_a", "sheet_b", "sheet_name") and isinstance(v, str) and v.strip():
                        sheets.add(normalize_sheet_token(v))
                    elif k in ("a", "b") and isinstance(v, list) and v and isinstance(v[0], str):
                        sheets.add(normalize_sheet_token(v[0]))
                    else:
                        _walk_sheets(v)
            elif isinstance(obj, list):
                for item in obj:
                    _walk_sheets(item)

        _walk_sheets(ev)
        summaries.append(
            {
                "finding_id": f.get("id"),
                "severity": f.get("effective_severity"),
                "verdict": f.get("effective_verdict"),
                "title": str(f.get("title") or "")[:180],
                "summary": str(f.get("summary") or "")[:400],
            }
        )

    return {
        "blob": "\n".join(blobs),
        "assets": assets,
        "moesms": moesms,
        "sheets": {s for s in sheets if s},
        "summaries": summaries,
    }


def extract_hit_sheets(hit: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in ("a", "b"):
        val = hit.get(key)
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], str):
            out.append(val[0])
    if isinstance(hit.get("sheet"), str):
        out.append(hit["sheet"])
    # Preserve order, deduplicate
    seen: set[str] = set()
    uniq: list[str] = []
    for s in out:
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def is_hit_already_covered(hit: dict[str, Any], coverage: dict[str, Any]) -> bool:
    """Return True if the hit's workbook AND all referenced sheets are already covered."""
    asset_norm = normalize_asset_name(hit.get("asset") or "")
    moesm = extract_moesm_id(asset_norm)
    blob = coverage["blob"]

    asset_covered = (
        (asset_norm and asset_norm in coverage["assets"])
        or (moesm is not None and moesm in coverage["moesms"])
        or (asset_norm and asset_norm in blob)
    )
    if not asset_covered:
        # Completely untouched workbook -> definitely new!
        return False

    hit_sheets = extract_hit_sheets(hit)
    if not hit_sheets:
        return True

    # If the workbook is already cited, check whether ANY sheet in this hit is untouched.
    for s in hit_sheets:
        s_low = s.strip().lower()
        s_norm = normalize_sheet_token(s)
        in_sheets = s_norm in coverage["sheets"]
        in_blob = (len(s_low) >= 4 and s_low in blob) or (len(s_norm) >= 5 and s_norm in normalize_sheet_token(blob))
        if not (in_sheets or in_blob):
            return False
    return True


def inspect_ooxml_provenance(paths: list[Path], coverage: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract docProps/core.xml creator/lastModifiedBy/modified across workbooks."""
    raw: dict[str, dict[str, Any]] = {}
    editor_counts: Counter[str] = Counter()
    confirmed_editors: set[str] = set()

    for p in paths:
        if p.suffix.lower() != ".xlsx":
            continue
        norm = normalize_asset_name(p.name)
        meta: dict[str, Any] = {
            "asset": p.name,
            "norm_asset": norm,
            "creator": None,
            "last_modified_by": None,
            "created": None,
            "modified": None,
        }
        try:
            with zipfile.ZipFile(p) as zf:
                if "docProps/core.xml" in zf.namelist():
                    xml_bytes = zf.read("docProps/core.xml")
                    root = ET.fromstring(xml_bytes)
                    for elem in root.iter():
                        tag = elem.tag.split("}", 1)[-1]
                        txt = (elem.text or "").strip()
                        if not txt:
                            continue
                        if tag == "creator":
                            meta["creator"] = txt
                        elif tag == "lastModifiedBy":
                            meta["last_modified_by"] = txt
                        elif tag == "created":
                            meta["created"] = txt
                        elif tag == "modified":
                            meta["modified"] = txt
        except Exception:
            pass

        editor = (meta["last_modified_by"] or "").strip()
        if editor and editor.lower() not in GENERIC_EDITORS:
            editor_counts[editor] += 1
            moesm = extract_moesm_id(norm)
            if norm in coverage["assets"] or (moesm and moesm in coverage["moesms"]):
                confirmed_editors.add(editor)
        raw[p.name] = meta

    total_named = sum(editor_counts.values())
    majority_editor = editor_counts.most_common(1)[0][0] if editor_counts else None
    for name, meta in raw.items():
        ed = (meta.get("last_modified_by") or "").strip()
        meta["matches_confirmed_editor"] = bool(ed and ed in confirmed_editors)
        meta["is_editor_outlier"] = bool(
            total_named >= 4
            and ed
            and ed.lower() not in GENERIC_EDITORS
            and ed != majority_editor
            and editor_counts[ed] <= 2
        )
    return raw


def fetch_paper_workbooks(paper: dict[str, Any], root: Path) -> tuple[list[Path], str]:
    """Download all available Source Data spreadsheets for a paper into `root`."""
    # Allow larger workbook bundles for flagship papers (with xl/media/* bypass in loader).
    os.environ.setdefault("PUBLISHER_BOOK_MAX_BYTES", str(120 << 20))
    os.environ.setdefault("PUBLISHER_MIN_INTERVAL_SEC", "1.0")
    pkg = Package(root)
    source_used = "none"

    impact = paper.get("impact_signals") or {}
    if isinstance(impact, str):
        try:
            impact = json.loads(impact)
        except json.JSONDecodeError:
            impact = {}

    # 1) Fast GCS staged bundle if available
    if impact.get("staged_gcs_prefix"):
        try:
            from batch_scanner.staged import load_bundle

            load_bundle({**paper, "impact_signals": impact}, root, local=False)
            source_used = "gcs_staged"
        except Exception:
            pass

    def _list_books() -> list[Path]:
        return sorted(
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in BOOKS and p.stat().st_size > 0
        )

    books = _list_books()

    # 2) Direct Springer Nature / eLife publisher Source Data links (gets ALL MOESMs!)
    doi = (paper.get("doi") or "").strip()
    if not books and (doi.lower().startswith("10.1038/") or doi.lower().startswith("10.7554/elife.")):
        try:
            urls = pkg._discover_publisher_book_urls(paper, include_xml=False, strict=False)
            if urls:
                pkg.fetch_tables(urls)
                books = _list_books()
                if books:
                    source_used = "publisher_direct"
        except Exception:
            pass

    # 3) PMC S3 / Europe PMC fallback if PMCID exists and still no books
    pmcid = str(paper.get("pmcid") or "")
    if not books and re.fullmatch(r"PMC\d+", pmcid):
        for method in ("s3", "europe"):
            try:
                getattr(pkg, method)(paper)
                pkg.enrich_publisher_books(paper)
                books = _list_books()
                if books:
                    source_used = f"pmc_{method}"
                    break
            except Exception:
                continue

    return books, source_used


def hit_fingerprint(paper_id: str, sub_rule: str, hit: dict[str, Any]) -> str:
    norm_asset = normalize_asset_name(hit.get("asset") or "")
    sheets = "|".join(sorted(normalize_sheet_token(s) for s in extract_hit_sheets(hit)))
    raw = f"{paper_id}|{sub_rule}|{norm_asset}|{sheets}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def scan_one_paper(
    paper: dict[str, Any],
    findings: list[dict[str, Any]],
    max_hits_per_paper: int = 4,
) -> dict[str, Any]:
    """Download all workbooks for one confirmed-critical paper and detect untouched sibling hits."""
    paper_id = paper["paper_id"]
    coverage = extract_existing_coverage(findings)
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="sib_esc_") as tmp:
        root = Path(tmp)
        books, source_used = fetch_paper_workbooks(paper, root)
        if not books:
            return {
                "paper_id": paper_id,
                "source": source_used,
                "books": 0,
                "raw_hits": 0,
                "candidates": [],
                "elapsed_sec": round(time.monotonic() - t0, 2),
            }

        provenance = inspect_ooxml_provenance(books, coverage)

        raw_hits: list[tuple[str, dict[str, Any]]] = []
        try:
            for h in v15.scan_paper(books):
                if h.get("rule") not in SKIP_RULES:
                    raw_hits.append(("batch_v15", h))
        except Exception:
            pass
        try:
            for h in v10.scan_paper(books):
                if h.get("rule") not in SKIP_RULES:
                    raw_hits.append(("batch_v10", h))
        except Exception:
            pass

        candidates: list[dict[str, Any]] = []
        seen_fps: set[str] = set()
        for prefix, h in raw_hits:
            if is_hit_already_covered(h, coverage):
                continue
            sub_rule = f"{prefix}/{h.get('rule', 'unknown')}"
            fp = hit_fingerprint(paper_id, sub_rule, h)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)

            asset = str(h.get("asset") or "")
            prov = provenance.get(asset, {})
            base_score = float(h.get("score") or 0.95)
            # Prioritize untouched-workbook hits and shared-editor-with-confirmed-finding hits
            norm_asset = normalize_asset_name(asset)
            moesm = extract_moesm_id(norm_asset)
            untouched_book = not (norm_asset in coverage["assets"] or (moesm and moesm in coverage["moesms"]))
            boost = (0.02 if untouched_book else 0.0) + (0.015 if prov.get("matches_confirmed_editor") else 0.0)
            score = min(0.999, round(base_score + boost, 4))

            sheets = extract_hit_sheets(h)
            summary = (
                f"Sibling escalation ({sub_rule}) on untouched "
                f"{'workbook' if untouched_book else 'sheet'} {norm_asset}"
                + (f" [{', '.join(sheets[:2])}]" if sheets else "")
                + f" (paper already has {len(findings)} confirmed critical finding(s))"
            )
            candidates.append(
                {
                    "paper_id": paper_id,
                    "scanner_name": "batch_v15/sibling_escalation",
                    "score": score,
                    "summary": summary[:480],
                    "evidence_json": {
                        "fingerprint": fp,
                        "sub_rule": sub_rule,
                        "asset": asset,
                        "norm_asset": norm_asset,
                        "sheets": sheets,
                        "untouched_workbook": untouched_book,
                        "workbook_provenance": prov,
                        "allow_second_finding_on_paper": True,
                        "existing_findings": coverage["summaries"],
                        "raw_hit": h,
                    },
                    "source_metadata": {
                        "escalation_source": source_used,
                        "books_scanned": len(books),
                        "escalated_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
            )

        candidates.sort(key=lambda c: (-c["score"], c["evidence_json"]["sub_rule"]))
        return {
            "paper_id": paper_id,
            "source": source_used,
            "books": len(books),
            "raw_hits": len(raw_hits),
            "candidates": candidates[:max_hits_per_paper],
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }


def load_swept_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if rec.get("paper_id"):
                out.add(str(rec["paper_id"]))
        except json.JSONDecodeError:
            continue
    return out


def append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def select_target_papers(
    *,
    limit: int,
    offset: int,
    prestigious_only: bool,
    min_cites: int,
    paper_ids: list[str] | None,
    skip_ids: set[str],
    severities: list[str] | None = None,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    sev_list = [s.strip().lower() for s in (severities or ["critical"]) if s.strip()]
    if not sev_list:
        sev_list = ["critical"]
    with connect() as conn, conn.cursor() as cur:
        where = [
            "f.effective_verdict = 'confirmed'",
            "f.cross_model_verified = TRUE",
            "f.effective_severity = ANY(%s)",
        ]
        params: list[Any] = [sev_list]
        if prestigious_only:
            where.append(
                "("
                "p.venue_tier IN ('flagship', 'leading_specialty') "
                "OR p.journal_canonical ILIKE 'Nature%%' "
                "OR p.journal_canonical ILIKE 'Nat %%' "
                "OR p.journal_canonical ILIKE 'Communications %%' "
                "OR p.journal_canonical ILIKE 'Science%%' "
                "OR p.journal_canonical = 'eLife' "
                "OR p.journal_canonical ILIKE 'PLOS Biology%%'"
                ")"
            )
        if min_cites > 0:
            where.append("COALESCE(p.citations, 0) >= %s")
            params.append(min_cites)
        if paper_ids:
            where.append("p.pmcid = ANY(%s)")
            params.append(paper_ids)
        elif skip_ids:
            where.append("NOT (p.pmcid = ANY(%s))")
            params.append(list(skip_ids))

        cur.execute(
            f"""
            SELECT DISTINCT ON (p.pmcid)
                   p.pmcid AS paper_id,
                   p.pmcid,
                   p.doi,
                   p.pmid,
                   p.journal_canonical,
                   p.venue_tier,
                   p.year,
                   COALESCE(p.citations, 0) AS citations,
                   g.s3_key,
                   g.ftp_path,
                   g.corpus_source,
                   g.impact_signals
            FROM findings f
            JOIN papers p ON p.pmcid = f.paper_id
            LEFT JOIN grade_s_candidates g ON g.pmcid = p.pmcid
            WHERE {' AND '.join(where)}
            ORDER BY p.pmcid
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]

        tier_rank = {"flagship": 0, "leading_specialty": 1, "standard": 2, "preprint_or_other": 3}
        rows.sort(
            key=lambda r: (
                tier_rank.get(r.get("venue_tier") or "standard", 2),
                0 if (r.get("doi") or "").lower().startswith("10.1038/") else 1,
                -int(r.get("citations") or 0),
                r["paper_id"],
            )
        )
        selected = rows[offset : offset + limit]
        if not selected:
            return []

        sel_ids = [r["paper_id"] for r in selected]
        cur.execute(
            """
            SELECT id, paper_id, title, summary, effective_severity, effective_verdict, evidence_json
            FROM findings
            WHERE paper_id = ANY(%s)
            ORDER BY id ASC
            """,
            (sel_ids,),
        )
        by_paper: dict[str, list[dict[str, Any]]] = {pid: [] for pid in sel_ids}
        for r in cur.fetchall():
            by_paper[r["paper_id"]].append(dict(r))

    return [(p, by_paper[p["paper_id"]]) for p in selected]


def insert_sibling_hits(candidates: list[dict[str, Any]]) -> int:
    if not candidates:
        return 0
    inserted = 0
    with connect() as conn, conn.cursor() as cur:
        for c in candidates:
            fp = c["evidence_json"]["fingerprint"]
            cur.execute(
                """
                SELECT 1 FROM scanner_hits
                WHERE paper_id = %s
                  AND scanner_name = %s
                  AND evidence_json->>'fingerprint' = %s
                LIMIT 1
                """,
                (c["paper_id"], c["scanner_name"], fp),
            )
            if cur.fetchone():
                continue
            cur.execute(
                """
                INSERT INTO scanner_hits (paper_id, scanner_name, score, status, summary, evidence_json, source_metadata)
                VALUES (%s, %s, %s, 'new', %s, %s::jsonb, %s::jsonb)
                """,
                (
                    c["paper_id"],
                    c["scanner_name"],
                    c["score"],
                    c["summary"],
                    json.dumps(c["evidence_json"], default=str),
                    json.dumps(c["source_metadata"], default=str),
                ),
            )
            inserted += 1
        conn.commit()
    return inserted


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Positive-Hit Sibling Escalation sweep over confirmed critical papers.")
    ap.add_argument("--limit", type=int, default=50, help="Max confirmed-critical papers to sweep.")
    ap.add_argument("--offset", type=int, default=0, help="Offset in ranked paper list.")
    ap.add_argument("--prestigious-only", action="store_true", help="Only flagship & leading_specialty venues (including mis-tiered Nature/Science/eLife/PLOS Biology).")
    ap.add_argument("--severities", default="critical", help="Comma-separated confirmed severities to escalate (default: critical; e.g. critical,high or high).")
    ap.add_argument("--min-cites", type=int, default=0, help="Minimum citations.")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel paper workers.")
    ap.add_argument("--max-hits-per-paper", type=int, default=4, help="Cap enqueued hits per paper.")
    ap.add_argument("--paper-id", action="append", help="Explicit paper_id(s) to sweep.")
    ap.add_argument("--no-skip-swept", action="store_true", help="Re-sweep papers even if already checkpointed.")
    ap.add_argument("--dry-run", action="store_true", help="Scan and report without inserting into scanner_hits.")
    args = ap.parse_args(argv)

    skip_ids = set() if (args.no_skip_swept or args.paper_id) else load_swept_set(CHECKPOINT_FILE)
    severities = [s.strip().lower() for s in args.severities.split(",") if s.strip()]
    targets = select_target_papers(
        limit=args.limit,
        offset=args.offset,
        prestigious_only=args.prestigious_only,
        min_cites=args.min_cites,
        paper_ids=args.paper_id,
        skip_ids=skip_ids,
        severities=severities,
    )

    if not targets:
        print(json.dumps({"ok": True, "papers_swept": 0, "hits_inserted": 0, "note": "no eligible papers"}))
        return 0

    total_books = 0
    total_raw = 0
    total_candidates = 0
    total_inserted = 0
    papers_with_new_leads = 0
    top_leads: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = {
            pool.submit(scan_one_paper, paper, findings, args.max_hits_per_paper): paper
            for paper, findings in targets
        }
        for fut in as_completed(futs):
            paper = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {
                    "paper_id": paper["paper_id"],
                    "source": "error",
                    "books": 0,
                    "raw_hits": 0,
                    "candidates": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            total_books += res.get("books", 0)
            total_raw += res.get("raw_hits", 0)
            cands = res.get("candidates", [])
            total_candidates += len(cands)
            inserted = 0
            if cands and not args.dry_run:
                inserted = insert_sibling_hits(cands)
                total_inserted += inserted
            if cands:
                papers_with_new_leads += 1
                for c in cands[:2]:
                    top_leads.append(
                        {
                            "paper_id": paper["paper_id"],
                            "journal": paper.get("journal_canonical"),
                            "year": paper.get("year"),
                            "citations": paper.get("citations"),
                            "sub_rule": c["evidence_json"]["sub_rule"],
                            "asset": c["evidence_json"]["norm_asset"],
                            "sheets": c["evidence_json"]["sheets"],
                            "untouched_workbook": c["evidence_json"]["untouched_workbook"],
                            "score": c["score"],
                        }
                    )
            if not args.dry_run:
                append_checkpoint(
                    CHECKPOINT_FILE,
                    {
                        "paper_id": paper["paper_id"],
                        "swept_at": datetime.now(timezone.utc).isoformat(),
                        "source": res.get("source"),
                        "books": res.get("books", 0),
                        "raw_hits": res.get("raw_hits", 0),
                        "candidates": len(cands),
                        "inserted": inserted,
                    },
                )

    print(
        json.dumps(
            {
                "ok": True,
                "dry_run": args.dry_run,
                "papers_swept": len(targets),
                "papers_with_new_leads": papers_with_new_leads,
                "total_books_scanned": total_books,
                "total_raw_hits": total_raw,
                "total_new_candidates": total_candidates,
                "hits_inserted": total_inserted,
                "sample_leads": top_leads[:25],
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
