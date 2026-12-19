#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["psycopg[binary]>=3.2"]
# ///
"""Draw a reproducible stratified uniform random sample of unreviewed scanner leads per journal.

Tags selected `scanner_hits` rows with `source_metadata.scorecard_random_sample` so Stage-2/3
audit waves can adjudicate an unbiased random benchmark across major journals (eliminating
within-rule priority-queue selection bias).

Usage:
  uv run scripts/sample_journal_audit_queue.py --dry-run --per-journal 40 --top-journals 25
  uv run scripts/sample_journal_audit_queue.py --apply --per-journal 40 --top-journals 25 --seed 20261219
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_db import connect


def deterministic_hash_rank(seed: int, hit_id: int) -> str:
    """Stable SHA-256 rank key for uniform random sampling without DB random() variance."""
    return hashlib.sha256(f"{seed}:{hit_id}".encode()).hexdigest()


def select_stratified_sample(
    candidates: list[dict[str, Any]],
    *,
    per_journal: int,
    seed: int,
    existing_per_journal: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Select up to `per_journal` uniform-random hits per journal (proportional across rules).

    Each candidate dict must have: `id`, `journal`, `scanner_name`.
    Deduplicates by `paper_id` within a journal when `paper_id` is present so one paper
    doesn't consume multiple slots in the same journal sample.
    """
    existing = existing_per_journal or {}
    by_journal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_journal[row["journal"]].append(row)

    selected: list[dict[str, Any]] = []
    for journal in sorted(by_journal):
        already = int(existing.get(journal, 0))
        need = max(0, per_journal - already)
        if need == 0:
            continue
        pool = sorted(
            by_journal[journal],
            key=lambda r: deterministic_hash_rank(seed, int(r["id"])),
        )
        seen_papers: set[str] = set()
        picked = 0
        for row in pool:
            pid = row.get("paper_id")
            if pid and pid in seen_papers:
                continue
            if pid:
                seen_papers.add(pid)
            selected.append(row)
            picked += 1
            if picked >= need:
                break
    return selected


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true", help="Tag selected hits in PostgreSQL (default: dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Print sample summary without writing")
    ap.add_argument("--per-journal", type=int, default=40, help="Target random sample size per journal")
    ap.add_argument("--top-journals", type=int, default=25, help="Number of largest unbiased journals to sample")
    ap.add_argument("--min-rule-decided", type=int, default=10, help="Minimum global decided hits for an active rule")
    ap.add_argument("--seed", type=int, default=20261219, help="Deterministic sampling seed")
    ap.add_argument("--cohort-tag", default="v1_scorecard_random", help="Cohort label recorded in source_metadata")
    args = ap.parse_args(argv)
    apply = args.apply and not args.dry_run

    from psycopg.types.json import Jsonb

    with connect() as conn:
        top_journals = [
            r["journal"]
            for r in conn.execute(
                """
                SELECT trim(journal) AS journal, COUNT(*) AS n
                FROM grade_s_candidates
                WHERE scan_status IN ('scanned_clean', 'flagged')
                  AND corpus_source NOT LIKE 'blast_radius%%'
                  AND journal IS NOT NULL AND trim(journal) <> ''
                GROUP BY 1
                ORDER BY n DESC
                LIMIT %s
                """,
                (args.top_journals,),
            ).fetchall()
        ]
        if not top_journals:
            print("No eligible journals found.")
            return 0

        existing_rows = conn.execute(
            """
            SELECT trim(g.journal) AS journal, COUNT(*) AS n
            FROM scanner_hits sh
            JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
            WHERE trim(g.journal) = ANY(%s)
              AND sh.source_metadata IS NOT NULL
              AND sh.source_metadata ? 'scorecard_random_sample'
            GROUP BY 1
            """,
            (top_journals,),
        ).fetchall()
        existing_counts = {r["journal"]: r["n"] for r in existing_rows}

        candidates = conn.execute(
            """
            WITH active_rules AS (
                SELECT scanner_name
                FROM scanner_hits
                GROUP BY scanner_name
                HAVING COUNT(*) FILTER (WHERE status IN ('promoted', 'dismissed')) >= %s
                   AND COUNT(*) FILTER (WHERE status = 'promoted') > 0
            )
            SELECT sh.id, sh.paper_id, sh.scanner_name, trim(g.journal) AS journal
            FROM scanner_hits sh
            JOIN active_rules ar ON ar.scanner_name = sh.scanner_name
            JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
            WHERE sh.status = 'new'
              AND trim(g.journal) = ANY(%s)
              AND g.scan_status IN ('scanned_clean', 'flagged')
              AND g.corpus_source NOT LIKE 'blast_radius%%'
              AND (sh.source_metadata IS NULL OR NOT (sh.source_metadata ? 'scorecard_random_sample'))
            """,
            (args.min_rule_decided, top_journals),
        ).fetchall()

        picked = select_stratified_sample(
            candidates,
            per_journal=args.per_journal,
            seed=args.seed,
            existing_per_journal=existing_counts,
        )

        counts_by_j: dict[str, int] = defaultdict(int)
        for row in picked:
            counts_by_j[row["journal"]] += 1

        print(
            f"Candidate pool: {len(candidates):,} unreviewed active-rule hits across "
            f"{len(top_journals)} journals"
        )
        print(f"Selected {len(picked):,} new random-sample hits (seed={args.seed}, apply={apply}):")
        for j in top_journals:
            print(f"  {j:<34} existing={existing_counts.get(j, 0):>3}  +new={counts_by_j.get(j, 0):>3}")

        if apply and picked:
            now_iso = datetime.now(UTC).isoformat()
            payload = {
                "scorecard_random_sample": {
                    "cohort": args.cohort_tag,
                    "seed": args.seed,
                    "sampled_at": now_iso,
                }
            }
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        UPDATE scanner_hits
                        SET source_metadata = COALESCE(source_metadata, '{}'::jsonb) || %s
                        WHERE id = %s AND status = 'new'
                        """,
                        [(Jsonb(payload), row["id"]) for row in picked],
                    )
            print(f"Committed random-sample tags for {len(picked):,} scanner_hits.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
