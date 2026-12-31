# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2"]
# ///
"""Print live Audit Science database, queue, and coverage status.

Usage:
  uv run scripts/project_status.py           # full DB status (findings, papers, corpus, hits)
  uv run scripts/project_status.py --json    # machine-readable JSON output
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_db import connect


def gather():
    with connect() as conn:
        findings_by_verdict_sev = conn.execute(
            """
            SELECT effective_verdict, effective_severity, COUNT(*) AS n
            FROM findings
            GROUP BY 1, 2
            ORDER BY 1,
              CASE effective_severity
                WHEN 'critical' THEN 1
                WHEN 'high' THEN 2
                WHEN 'medium' THEN 3
                WHEN 'low' THEN 4
                WHEN 'inconsequential' THEN 5
                ELSE 6
              END
            """
        ).fetchall()

        completeness = conn.execute(
            """
            SELECT
              COUNT(*) FILTER (WHERE effective_verdict = 'confirmed') AS confirmed_findings,
              COUNT(*) FILTER (WHERE effective_verdict = 'under_review') AS under_review_findings,
              COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND cross_model_verified) AS cross_model_verified_confirmed,
              COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND NOT (evidence_json ? 'reader_brief')) AS missing_reader_brief,
              COUNT(*) FILTER (WHERE effective_verdict = 'confirmed' AND (lay_title IS NULL OR lay_title = '')) AS missing_lay_copy
            FROM findings
            """
        ).fetchone()

        papers_summary = conn.execute(
            """
            WITH confirmed_papers AS (
              SELECT DISTINCT paper_id AS pmcid FROM findings WHERE effective_verdict = 'confirmed'
            )
            SELECT
              COUNT(*) AS confirmed_papers,
              COUNT(*) FILTER (WHERE p.impact_grade IS NULL) AS missing_impact_grade,
              COUNT(*) FILTER (WHERE p.pubpeer_checked_at IS NULL) AS missing_pubpeer_check,
              COUNT(*) FILTER (WHERE p.is_on_pubpeer IS FALSE) AS pubpeer_novel,
              COUNT(*) FILTER (WHERE p.is_on_pubpeer IS TRUE) AS on_pubpeer,
              COUNT(*) FILTER (WHERE p.impact_grade = 'S') AS grade_s,
              COUNT(*) FILTER (WHERE p.impact_grade = 'A') AS grade_a,
              COUNT(*) FILTER (WHERE p.impact_grade = 'B') AS grade_b,
              COUNT(*) FILTER (WHERE p.impact_grade = 'C') AS grade_c,
              COUNT(*) FILTER (WHERE p.impact_grade = 'D') AS grade_d
            FROM confirmed_papers cp
            JOIN papers p ON p.pmcid = cp.pmcid
            """
        ).fetchone()

        corpus_summary = conn.execute(
            """
            SELECT
              corpus_source,
              predicted_grade,
              COUNT(*) AS total,
              COUNT(*) FILTER (WHERE scan_status = 'pending') AS pending,
              COUNT(*) FILTER (WHERE scan_status = 'claimed') AS claimed,
              COUNT(*) FILTER (WHERE scan_status IN ('scanned_clean', 'flagged')) AS scanned,
              COUNT(*) FILTER (WHERE scan_status = 'flagged') AS flagged,
              COUNT(*) FILTER (WHERE scan_status = 'failed') AS failed,
              COUNT(*) FILTER (WHERE impact_signals ? 'v5_done') AS v5_done,
              COUNT(*) FILTER (WHERE impact_signals ? 'v6_done') AS v6_done
            FROM grade_s_candidates
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        ).fetchall()

        new_hits = conn.execute(
            """
            SELECT
              h.scanner_name,
              COUNT(*) AS total_new,
              COUNT(*) FILTER (WHERE c.predicted_grade = 'S') AS grade_s_new,
              COUNT(*) FILTER (WHERE c.predicted_grade = 'A') AS grade_a_new
            FROM scanner_hits h
            LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
            WHERE h.status = 'new'
            GROUP BY 1
            ORDER BY grade_s_new DESC, total_new DESC
            LIMIT 25
            """
        ).fetchall()

        top_v6_hits = conn.execute(
            """
            SELECT h.id, h.paper_id, h.scanner_name, c.journal, c.year, c.citations, c.predicted_grade
            FROM scanner_hits h
            LEFT JOIN grade_s_candidates c ON c.pmcid = h.paper_id
            WHERE h.status = 'new' AND h.scanner_name LIKE 'batch_v6/%'
            ORDER BY c.priority_score DESC NULLS LAST, c.citations DESC NULLS LAST, h.id DESC
            LIMIT 15
            """
        ).fetchall()

        latest_findings = conn.execute(
            """
            SELECT id, paper_id, effective_verdict, effective_severity, category_canonical,
                   COALESCE(lay_title, title) AS headline
            FROM findings
            ORDER BY id DESC
            LIMIT 8
            """
        ).fetchall()

        breaking_flagship = conn.execute(
            """
            SELECT
              (SELECT COUNT(*) FROM grade_s_candidates
               WHERE corpus_source = 'breaking_flagship'
                  OR COALESCE((impact_signals->>'breaking_flagship')::boolean, FALSE)) AS candidates,
              (SELECT COUNT(*) FROM scanner_hits
               WHERE status = 'new' AND NOT is_private
                 AND (COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE)
                   OR COALESCE((evidence_json->>'breaking_flagship')::boolean, FALSE))) AS new_hits,
              (SELECT COUNT(*) FROM findings
               WHERE effective_verdict = 'under_review'
                 AND COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE)) AS under_review_findings,
              (SELECT COUNT(*) FROM findings
               WHERE effective_verdict = 'confirmed' AND cross_model_verified = TRUE
                 AND effective_severity IN ('critical', 'high')
                 AND COALESCE((source_metadata->>'breaking_flagship')::boolean, FALSE)
                 AND created_at >= NOW() - INTERVAL '7 days') AS confirmed_7d_high_crit
            """
        ).fetchone()

    return {
        "completeness": dict(completeness),
        "papers": dict(papers_summary),
        "findings_by_verdict_severity": [dict(r) for r in findings_by_verdict_sev],
        "corpus": [dict(r) for r in corpus_summary],
        "new_scanner_hits": [dict(r) for r in new_hits],
        "top_v6_hits": [dict(r) for r in top_v6_hits],
        "latest_findings": [dict(r) for r in latest_findings],
        "breaking_flagship": dict(breaking_flagship),
    }


def render(data):
    c = data["completeness"]
    p = data["papers"]
    print("=== AUDIT SCIENCE LIVE STATUS ===")
    print(
        f"Confirmed findings: {c['confirmed_findings']:,} | "
        f"Under review: {c['under_review_findings']:,} | "
        f"Cross-model verified (v2): {c['cross_model_verified_confirmed']:,} | "
        f"Missing brief: {c['missing_reader_brief']:,} | "
        f"Missing lay copy: {c['missing_lay_copy']:,}"
    )
    novel_pct = (100.0 * p["pubpeer_novel"] / p["confirmed_papers"]) if p["confirmed_papers"] else 0.0
    print(
        f"Confirmed papers:   {p['confirmed_papers']:,} "
        f"(S={p['grade_s']}, A={p['grade_a']}, B={p['grade_b']}, C={p['grade_c']}, D={p['grade_d']}) | "
        f"PubPeer novel: {p['pubpeer_novel']:,} ({novel_pct:.1f}%) | "
        f"Missing grade: {p['missing_impact_grade']} | Missing PubPeer: {p['missing_pubpeer_check']}"
    )

    bf = data.get("breaking_flagship") or {}
    if any(bf.values()):
        print(
            f"Breaking flagships: {bf.get('candidates', 0):,} watched | "
            f"{bf.get('new_hits', 0):,} queued hits | "
            f"{bf.get('under_review_findings', 0):,} in S2 review | "
            f"{bf.get('confirmed_7d_high_crit', 0):,} confirmed high/crit (7d)"
        )

    print("\n--- Findings by Verdict / Severity ---")
    for r in data["findings_by_verdict_severity"]:
        print(f"  {r['effective_verdict']:14s} {r['effective_severity']:16s} {r['n']:>6,}")

    print("\n--- Corpus Coverage (grade_s_candidates) ---")
    print(f"  {'source':22s} {'grd':3s} {'total':>8s} {'scanned':>8s} {'pending':>8s} {'claimed':>7s} {'flagged':>7s} {'v5_done':>8s} {'v6_done':>8s}")
    tot_all = tot_scan = tot_pend = 0
    for r in data["corpus"]:
        tot_all += r["total"]
        tot_scan += r["scanned"]
        tot_pend += r["pending"]
        print(
            f"  {str(r['corpus_source']):22s} {str(r['predicted_grade']):3s} "
            f"{r['total']:8,d} {r['scanned']:8,d} {r['pending']:8,d} {r['claimed']:7,d} "
            f"{r['flagged']:7,d} {r['v5_done']:8,d} {r['v6_done']:8,d}"
        )
    print(f"  {'TOTAL':26s} {tot_all:8,d} {tot_scan:8,d} {tot_pend:8,d}")

    print("\n--- Unreviewed Scanner Hits Queue (status='new', top 25) ---")
    if not data["new_scanner_hits"]:
        print("  (empty)")
    else:
        for r in data["new_scanner_hits"]:
            print(
                f"  {r['scanner_name']:38s} total={r['total_new']:>6,}  "
                f"S={r['grade_s_new']:>5,}  A={r['grade_a_new']:>5,}"
            )

    if data["top_v6_hits"]:
        print("\n--- Top New batch_v6 Hits ---")
        for r in data["top_v6_hits"]:
            print(
                f"  hit#{r['id']} {r['paper_id']} [{r['predicted_grade']}] "
                f"{r['scanner_name']} | {r['journal']} ({r['year']}, {r['citations']}c)"
            )

    print("\n--- Latest Findings ---")
    for r in data["latest_findings"]:
        head = (r["headline"] or "")[:72]
        print(
            f"  #{r['id']:<5d} {r['paper_id']:11s} {r['effective_verdict']:12s} "
            f"{r['effective_severity']:10s} {head}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()
    data = gather()
    if args.json:
        print(json.dumps(data, indent=2, default=str))
    else:
        render(data)


if __name__ == "__main__":
    main()
