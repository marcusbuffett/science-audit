#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["psycopg[binary]"]
# ///
"""Backend database invariant verification suite for science-audit Cloud SQL.

Checks data integrity, adversarial review separation, severity/scope alignment,
public visual-proof hygiene, and scanner queue health without touching frontend code.

Usage:
    python3 scripts/check_db_invariants.py
    python3 scripts/check_db_invariants.py --strict
    python3 scripts/check_db_invariants.py --check-proof-urls 25
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explainer_spec_builder import validate_explainer_spec  # noqa: E402
from image_compare_align import validate_image_compare_align  # noqa: E402


def load_database_url() -> str:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    env_file = Path(__file__).resolve().parent.parent / ".env.local"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("DATABASE_URL="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("DATABASE_URL not found in environment or .env.local")


def query_json(db_url: str, sql: str) -> list[dict]:
    wrapped = f"SELECT COALESCE(json_agg(t), '[]'::json) FROM ({sql}) t;"
    proc = subprocess.run(
        ["psql", db_url, "-t", "-A", "-c", wrapped],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = proc.stdout.strip()
    return json.loads(raw) if raw else []


def check_invariants(db_url: str, check_proof_sample: int = 0) -> tuple[list[dict], list[dict]]:
    errors: list[dict] = []
    warnings: list[dict] = []

    def fail(name: str, count: int, sample: list):
        errors.append({"check": name, "count": count, "sample": sample[:5]})

    def warn(name: str, count: int, sample: list):
        warnings.append({"check": name, "count": count, "sample": sample[:5]})

    # 1. Confirmed Critical/High findings must have at least one independent review
    rows = query_json(
        db_url,
        """
        SELECT f.id, f.paper_id, f.effective_severity
        FROM findings f
        LEFT JOIN reviews r ON r.finding_id = f.id
        WHERE f.effective_verdict = 'confirmed'
          AND f.effective_severity IN ('critical', 'high')
        GROUP BY f.id, f.paper_id, f.effective_severity
        HAVING COUNT(r.id) = 0
        ORDER BY f.id
        """,
    )
    if rows:
        fail("confirmed_critical_high_missing_review", len(rows), rows)

    # 2. Confirmed Critical/High findings must have non-empty plain-English copy
    rows = query_json(
        db_url,
        """
        SELECT id, paper_id, effective_severity
        FROM findings
        WHERE effective_verdict = 'confirmed'
          AND effective_severity IN ('critical', 'high')
          AND (
            COALESCE(NULLIF(TRIM(lay_title), ''), '') = ''
            OR COALESCE(NULLIF(TRIM(lay_summary), ''), '') = ''
          )
        ORDER BY id
        """,
    )
    if rows:
        fail("confirmed_critical_high_missing_lay_copy", len(rows), rows)

    # 3. Every visual_proofs URL must be a clean HTTPS URL
    rows = query_json(
        db_url,
        """
        SELECT f.id, p->>'url' AS url
        FROM findings f, jsonb_array_elements(f.visual_proofs) p
        WHERE f.effective_verdict = 'confirmed'
          AND COALESCE(p->>'url', '') !~ '^https://'
        ORDER BY f.id
        """,
    )
    if rows:
        fail("non_https_visual_proof_url", len(rows), rows)

    # 4. No duplicate (paper_id, normalized title) confirmed findings
    rows = query_json(
        db_url,
        """
        SELECT paper_id, LOWER(TRIM(title)) AS norm_title, COUNT(*) AS cnt,
               array_agg(id ORDER BY id) AS ids
        FROM findings
        WHERE effective_verdict = 'confirmed'
        GROUP BY 1, 2
        HAVING COUNT(*) > 1
        ORDER BY cnt DESC
        """,
    )
    if rows:
        fail("duplicate_confirmed_finding_titles", len(rows), rows)

    # 5. Severity vs reader_brief scope calibration:
    #    - Critical findings cannot be tagged amber/teal (non-central)
    #    - High findings cannot be tagged teal (purely minor/intact)
    rows = query_json(
        db_url,
        """
        SELECT id, paper_id, effective_severity,
               evidence_json->'reader_brief'->>'scope_tone' AS scope_tone,
               evidence_json->'reader_brief'->>'scope_verdict' AS scope_verdict
        FROM findings
        WHERE effective_verdict = 'confirmed'
          AND evidence_json ? 'reader_brief'
          AND (
            (effective_severity = 'critical' AND evidence_json->'reader_brief'->>'scope_tone' IN ('amber', 'teal'))
            OR (effective_severity = 'high' AND evidence_json->'reader_brief'->>'scope_tone' = 'teal')
          )
        ORDER BY id
        """,
    )
    if rows:
        fail("high_or_critical_severity_with_non_central_scope", len(rows), rows)

    # 6. No Critical finding should be labeled minor_reporting_error or unknown
    rows = query_json(
        db_url,
        """
        SELECT id, paper_id, conclusion_impact
        FROM findings
        WHERE effective_verdict = 'confirmed'
          AND effective_severity = 'critical'
          AND conclusion_impact IN ('minor_reporting_error', 'unknown')
        ORDER BY id
        """,
    )
    if rows:
        fail("critical_finding_with_minor_or_unknown_impact", len(rows), rows)

    # 7. Grade S papers should have plausible impact_score (>= 45) or verified clinical signal
    rows = query_json(
        db_url,
        """
        SELECT pmcid, impact_grade, impact_score, impact_clinical
        FROM papers
        WHERE impact_grade = 'S'
          AND COALESCE(impact_score, 0) < 45
          AND COALESCE(impact_clinical, 0) < 8
        ORDER BY impact_score ASC NULLS FIRST
        """,
    )
    if rows:
        warn("grade_s_low_score_and_low_clinical", len(rows), rows)

    # 8. No stale claimed rows older than 3 hours in grade_s_candidates
    rows = query_json(
        db_url,
        """
        SELECT pmcid, batch_job_id, claimed_at
        FROM grade_s_candidates
        WHERE scan_status = 'claimed'
          AND claimed_at < now() - interval '3 hours'
        ORDER BY claimed_at ASC
        """,
    )
    if rows:
        warn("stale_claimed_corpus_candidates", len(rows), rows)

    # 9. The primary paper trigger must cover every finding, including older rows.
    rows = query_json(
        db_url,
        """
        SELECT f.id, f.paper_id
        FROM findings f
        WHERE NOT EXISTS (
            SELECT 1 FROM finding_papers fp
            WHERE fp.finding_id = f.id AND fp.paper_id = f.paper_id AND fp.role = 'primary'
        )
        ORDER BY f.id
        """,
    )
    if rows:
        fail("finding_missing_primary_paper", len(rows), rows)

    # 10. Data-driven Stage-4 explainers must pass the same schema and geometry
    #     checks the web renderer relies on, and paired crops need both crops.
    rows = query_json(
        db_url,
        """
        SELECT f.id, f.evidence_json #> '{reader_brief,explainer_spec}' AS spec,
               f.evidence_json #>> '{reader_brief,image_compare,panel_a_url}' AS panel_a_url,
               f.evidence_json #>> '{reader_brief,image_compare,panel_b_url}' AS panel_b_url
        FROM findings f
        WHERE f.evidence_json #> '{reader_brief,explainer_spec}' IS NOT NULL
          AND f.evidence_json #>> '{reader_brief,explainer_spec}' <> 'null'
        ORDER BY f.id
        """,
    )
    invalid = []
    for row in rows:
        problems = validate_explainer_spec(row["spec"])
        spec = row["spec"]
        if (isinstance(spec, dict) and spec.get("kind") == "paired_crops"
                and not (row["panel_a_url"] and row["panel_b_url"])):
            problems.append("paired_crops requires reader_brief.image_compare panel_a_url and panel_b_url")
        if problems:
            invalid.append({"id": row["id"], "errors": problems[:3]})
    if invalid:
        fail("invalid_explainer_spec", len(invalid), invalid)

    # 10b. image_compare.align (optional color_match included) must match the schema the web
    #      stepper, animated explainer and link previews parse.
    rows = query_json(
        db_url,
        """
        SELECT f.id, f.evidence_json #> '{reader_brief,image_compare,align}' AS align
        FROM findings f
        WHERE f.evidence_json #> '{reader_brief,image_compare,align}' IS NOT NULL
          AND f.evidence_json #>> '{reader_brief,image_compare,align}' <> 'null'
        ORDER BY f.id
        """,
    )
    invalid = []
    for row in rows:
        problems = validate_image_compare_align(row["align"])
        if problems:
            invalid.append({"id": row["id"], "errors": problems[:3]})
    if invalid:
        fail("invalid_image_compare_align", len(invalid), invalid)

    # 10c. Embargoed papers must not have non-embargoed confirmed findings
    rows = query_json(
        db_url,
        """
        SELECT f.id, f.paper_id
        FROM findings f
        JOIN papers p ON p.pmcid = f.paper_id
        WHERE p.is_embargoed
          AND NOT f.is_embargoed
          AND f.effective_verdict = 'confirmed'
        ORDER BY f.id
        """,
    )
    if rows:
        fail("embargoed_paper_has_public_finding", len(rows), rows)

    # 10d. Embargoed findings or papers should carry a non-empty embargo_reason
    rows = query_json(
        db_url,
        """
        SELECT 'finding' AS kind, id::text AS key
        FROM findings
        WHERE is_embargoed AND COALESCE(NULLIF(TRIM(embargo_reason), ''), '') = ''
        UNION ALL
        SELECT 'paper' AS kind, pmcid AS key
        FROM papers
        WHERE is_embargoed AND COALESCE(NULLIF(TRIM(embargo_reason), ''), '') = ''
        """,
    )
    if rows:
        warn("embargoed_missing_reason", len(rows), rows)

    # 10e. Private candidates / hits / biotech claims must NEVER link to non-embargoed findings
    rows = query_json(
        db_url,
        """
        SELECT f.id, f.paper_id, g.private_scope
        FROM findings f
        JOIN grade_s_candidates g ON g.pmcid = f.paper_id
        WHERE g.is_private
          AND NOT f.is_embargoed
        ORDER BY f.id
        """,
    )
    if rows:
        fail("private_candidate_has_public_finding", len(rows), rows)

    rows = query_json(
        db_url,
        """
        SELECT f.id, f.paper_id, sh.id AS hit_id, sh.private_scope
        FROM findings f
        JOIN scanner_hits sh ON sh.id = f.source_hit_id
        WHERE sh.is_private
          AND NOT f.is_embargoed
        ORDER BY f.id
        """,
    )
    if rows:
        fail("private_hit_has_public_finding", len(rows), rows)

    rows = query_json(
        db_url,
        """
        SELECT c.id AS claim_id, c.ticker, c.linked_finding_id AS finding_id
        FROM issuer_clinical_claims c
        JOIN findings f ON f.id = c.linked_finding_id
        WHERE NOT f.is_embargoed
        ORDER BY c.id
        """,
    )
    if rows:
        fail("private_biotech_claim_linked_public_finding", len(rows), rows)

    # 11. Check sample of public proof PNGs return HTTP 200
    if check_proof_sample > 0:
        sample_rows = query_json(
            db_url,
            f"""
            SELECT f.id, p->>'url' AS url
            FROM findings f, jsonb_array_elements(f.visual_proofs) p
            WHERE f.effective_verdict = 'confirmed'
              AND f.effective_severity IN ('critical', 'high', 'medium')
            ORDER BY f.updated_at DESC
            LIMIT {int(check_proof_sample)}
            """,
        )
        broken = []
        for row in sample_rows:
            url = row["url"]
            try:
                req = urllib.request.Request(url, method="HEAD")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status != 200:
                        broken.append({"id": row["id"], "url": url, "status": resp.status})
            except Exception as exc:
                broken.append({"id": row["id"], "url": url, "error": str(exc)[:120]})
        if broken:
            fail("broken_public_proof_urls", len(broken), broken)

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify science-audit Cloud SQL invariants.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings too.")
    parser.add_argument(
        "--check-proof-urls",
        type=int,
        default=0,
        help="HEAD-check N most recently updated public proof URLs.",
    )
    args = parser.parse_args()

    db_url = load_database_url()
    errors, warnings = check_invariants(db_url, check_proof_sample=args.check_proof_urls)

    print(json.dumps({"errors": errors, "warnings": warnings}, indent=2))
    if errors or (args.strict and warnings):
        return 1
    print("ALL DATABASE INVARIANTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
