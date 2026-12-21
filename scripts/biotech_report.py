#!/usr/bin/env python3
"""Private Public-Biotech & Pharma Diligence Dashboard and Ticker Dossier CLI.

Reads private biotech issuer links, private scanner hits, SEC/CT.gov/paper clinical
claim audits, and cross-matched Audit Science findings directly from PostgreSQL.
Never publishes or exposes data to audit.science.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scripts.audit_db import connect


def portfolio_summary() -> dict[str, Any]:
    with connect() as conn:
        totals = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM public_biotech_issuers) AS issuers,
                (SELECT COUNT(*) FROM issuer_paper_links) AS paper_links,
                (SELECT COUNT(DISTINCT paper_id) FROM issuer_paper_links) AS unique_linked_papers,
                (SELECT COUNT(*) FROM grade_s_candidates WHERE is_private AND private_scope = 'public_biotech') AS private_candidates,
                (SELECT COUNT(*) FROM grade_s_candidates WHERE is_private AND private_scope = 'public_biotech' AND scan_status IN ('scanned_clean', 'flagged')) AS private_scanned,
                (SELECT COUNT(*) FROM grade_s_candidates WHERE is_private AND private_scope = 'public_biotech' AND scan_status = 'pending') AS private_pending,
                (SELECT COUNT(*) FROM scanner_hits WHERE is_private AND private_scope = 'public_biotech') AS private_hits,
                (SELECT COUNT(*) FROM issuer_clinical_claims) AS clinical_claims,
                (SELECT COUNT(*) FROM issuer_clinical_claims WHERE severity IN ('critical', 'high')) AS high_crit_claims,
                (SELECT COUNT(DISTINCT f.id)
                   FROM findings f
                   JOIN issuer_paper_links l ON l.paper_id = f.paper_id
                  WHERE f.effective_verdict = 'confirmed') AS linked_confirmed_findings,
                (SELECT COUNT(*) FROM findings WHERE is_embargoed AND COALESCE(embargo_reason, '') LIKE 'private_biotech%%') AS private_biotech_findings
            """
        ).fetchone()

        by_ticker = conn.execute(
            """
            SELECT
                i.ticker,
                i.company_name,
                i.exchange,
                i.sic,
                i.priority_tier,
                COALESCE((i.metadata_json->>'trial_count')::int, 0) AS trials,
                COALESCE((i.metadata_json->>'trials_with_results')::int, 0) AS trials_with_results,
                (SELECT COUNT(DISTINCT l.paper_id) FROM issuer_paper_links l WHERE l.ticker = i.ticker) AS linked_papers,
                (SELECT COUNT(DISTINCT sh.id) FROM scanner_hits sh
                   JOIN issuer_paper_links l ON l.paper_id = sh.paper_id
                  WHERE l.ticker = i.ticker AND sh.is_private AND sh.private_scope = 'public_biotech') AS private_hits,
                (SELECT COUNT(DISTINCT sh.id) FROM scanner_hits sh
                   JOIN issuer_paper_links l ON l.paper_id = sh.paper_id
                  WHERE l.ticker = i.ticker AND NOT sh.is_private AND sh.status = 'new') AS existing_new_hits,
                (SELECT COUNT(DISTINCT f.id) FROM findings f
                   JOIN issuer_paper_links l ON l.paper_id = f.paper_id
                  WHERE l.ticker = i.ticker AND f.effective_verdict = 'confirmed') AS confirmed_findings,
                (SELECT COUNT(*) FROM issuer_clinical_claims c WHERE c.ticker = i.ticker) AS clinical_claims,
                (SELECT COUNT(*) FROM issuer_clinical_claims c WHERE c.ticker = i.ticker AND c.severity IN ('critical', 'high')) AS high_crit_claims
            FROM public_biotech_issuers i
            ORDER BY high_crit_claims DESC, confirmed_findings DESC, private_hits DESC, linked_papers DESC, i.ticker
            """
        ).fetchall()

        top_claims = conn.execute(
            """
            SELECT id, ticker, nct_id, form_type, filing_date, claim_kind, severity, status, summary, linked_paper_id
            FROM issuer_clinical_claims
            ORDER BY
                CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END,
                id DESC
            LIMIT 25
            """
        ).fetchall()

        top_hits = conn.execute(
            """
            SELECT sh.id, l.ticker, sh.paper_id, sh.scanner_name, sh.score, sh.status, sh.is_private,
                   COALESCE(g.journal, p.journal_canonical, '') AS journal,
                   COALESCE(g.year, p.year) AS year,
                   COALESCE(g.title, p.title, '') AS title
            FROM scanner_hits sh
            JOIN (SELECT DISTINCT paper_id, ticker FROM issuer_paper_links) l ON l.paper_id = sh.paper_id
            LEFT JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
            LEFT JOIN papers p ON p.pmcid = sh.paper_id
            WHERE sh.is_private = TRUE AND sh.private_scope = 'public_biotech'
            ORDER BY sh.score DESC, sh.id DESC
            LIMIT 25
            """
        ).fetchall()

        linked_findings = conn.execute(
            """
            SELECT * FROM (
                SELECT DISTINCT ON (f.id, l.ticker)
                       f.id, l.ticker, f.paper_id, f.effective_severity, f.conclusion_impact,
                       f.is_embargoed, f.embargo_reason, f.lay_title, p.journal_canonical, p.year, p.citations
                FROM findings f
                JOIN issuer_paper_links l ON l.paper_id = f.paper_id
                JOIN papers p ON p.pmcid = f.paper_id
                WHERE f.effective_verdict = 'confirmed'
                ORDER BY f.id, l.ticker
            ) sub
            ORDER BY
                CASE effective_severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 ELSE 2 END,
                citations DESC, id DESC
            LIMIT 25
            """
        ).fetchall()

    return {
        "totals": dict(totals),
        "by_ticker": [dict(r) for r in by_ticker],
        "top_claims": [dict(r) for r in top_claims],
        "top_private_hits": [dict(r) for r in top_hits],
        "linked_confirmed_findings": [dict(r) for r in linked_findings],
    }


def ticker_dossier(ticker: str) -> dict[str, Any]:
    tu = ticker.upper().strip()
    with connect() as conn:
        issuer = conn.execute(
            "SELECT * FROM public_biotech_issuers WHERE ticker = %s", (tu,)
        ).fetchone()
        if not issuer:
            return {"ok": False, "error": f"Ticker {tu} not found in public_biotech_issuers"}
        links = conn.execute(
            """
            SELECT l.paper_id, l.doi, l.pmid, l.link_type, l.confidence, l.nct_id, l.filing_accession,
                   COALESCE(g.title, p.title, '') AS title,
                   COALESCE(g.journal, p.journal_canonical, '') AS journal,
                   COALESCE(g.year, p.year) AS year,
                   COALESCE(g.citations, p.citations, 0) AS citations,
                   g.scan_status, g.is_private
            FROM issuer_paper_links l
            LEFT JOIN grade_s_candidates g ON g.pmcid = l.paper_id
            LEFT JOIN papers p ON p.pmcid = l.paper_id
            WHERE l.ticker = %s
            ORDER BY l.confidence DESC, citations DESC
            LIMIT 50
            """,
            (tu,),
        ).fetchall()
        claims = conn.execute(
            """
            SELECT * FROM issuer_clinical_claims
            WHERE ticker = %s
            ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, id DESC
            """,
            (tu,),
        ).fetchall()
        hits = conn.execute(
            """
            SELECT sh.id, sh.paper_id, sh.scanner_name, sh.score, sh.status, sh.is_private, sh.summary, sh.evidence_json
            FROM scanner_hits sh
            JOIN (SELECT DISTINCT paper_id FROM issuer_paper_links WHERE ticker = %s) l ON l.paper_id = sh.paper_id
            ORDER BY sh.is_private DESC, sh.score DESC, sh.id DESC
            LIMIT 40
            """,
            (tu,),
        ).fetchall()
        findings = conn.execute(
            """
            SELECT DISTINCT f.id, f.paper_id, f.effective_verdict, f.effective_severity, f.conclusion_impact,
                   f.is_embargoed, f.embargo_reason, f.lay_title, f.lay_summary
            FROM findings f
            JOIN issuer_paper_links l ON l.paper_id = f.paper_id
            WHERE l.ticker = %s
            ORDER BY f.id DESC
            """,
            (tu,),
        ).fetchall()

    return {
        "ok": True,
        "issuer": dict(issuer),
        "links": [dict(r) for r in links],
        "clinical_claims": [dict(r) for r in claims],
        "scanner_hits": [dict(r) for r in hits],
        "findings": [dict(r) for r in findings],
    }


def print_human_summary(data: dict[str, Any]) -> None:
    t = data["totals"]
    print("=== PRIVATE PUBLIC-BIOTECH & PHARMA DILIGENCE STATUS (OFF audit.science) ===")
    print(
        f"Issuers: {t['issuers']} | Linked papers: {t['unique_linked_papers']} ({t['paper_links']} links) | "
        f"Private queue: {t['private_candidates']} (scanned={t['private_scanned']}, pending={t['private_pending']})"
    )
    print(
        f"Private scanner hits: {t['private_hits']} | Clinical/SEC claims: {t['clinical_claims']} "
        f"(high/crit={t['high_crit_claims']}) | Linked confirmed findings: {t['linked_confirmed_findings']} "
        f"(private_biotech={t['private_biotech_findings']})"
    )
    print("\n--- By Ticker ---")
    print(f"  {'TICKER':<7} {'SIC':<5} {'TRIALS':>6} {'RES':>4} {'PAPERS':>6} {'PRIV_HITS':>9} {'CLAIMS(HC)':>10} {'CONF_F':>6}  COMPANY")
    for r in data["by_ticker"]:
        print(
            f"  {r['ticker']:<7} {r['sic']:<5} {r['trials']:>6} {r['trials_with_results']:>4} "
            f"{r['linked_papers']:>6} {r['private_hits']:>9} "
            f"{r['clinical_claims']:>4}({r['high_crit_claims']:>2})   {r['confirmed_findings']:>6}  {r['company_name'][:42]}"
        )
    if data["top_claims"]:
        print("\n--- Top SEC / CT.gov / Paper Clinical Claims ---")
        for c in data["top_claims"][:15]:
            print(f"  [{c['severity'].upper():<8}] {c['ticker']:<6} {c['nct_id'] or '-':<12} {c['claim_kind']:<26} | {c['summary'][:110]}")
    if data["top_private_hits"]:
        print("\n--- Top Private Forensic Scanner Hits ---")
        for h in data["top_private_hits"][:15]:
            print(f"  hit#{h['id']:<7} {h['ticker']:<6} {h['paper_id']:<12} {h['scanner_name']:<38} | {h['journal']} ({h['year']})")
    if data["linked_confirmed_findings"]:
        print("\n--- Confirmed Audit Science Findings Linked to Public Tickers ---")
        for f in data["linked_confirmed_findings"][:15]:
            emb = "EMBARGOED" if f["is_embargoed"] else "existing_public"
            print(f"  #{f['id']:<6} {f['ticker']:<6} {f['paper_id']:<12} {f['effective_severity']:<8} [{emb:<15}] | {(f['lay_title'] or '')[:85]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticker", default="", help="Show detailed dossier for a single ticker")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    if args.ticker.strip():
        out = ticker_dossier(args.ticker)
        print(json.dumps(out, indent=2, default=str))
        return 0 if out.get("ok") else 1

    data = portfolio_summary()
    if args.json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print_human_summary(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
