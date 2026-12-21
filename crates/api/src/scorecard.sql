WITH conf_papers AS MATERIALIZED (
    SELECT
        f.paper_id,
        COUNT(*) AS findings_count,
        COUNT(*) FILTER (WHERE f.effective_severity = 'critical') AS critical_count,
        COUNT(*) FILTER (WHERE f.conclusion_impact = 'changes_or_invalidates_outcome') AS outcome_changing_count
    FROM findings f
    WHERE f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT f.is_embargoed
    GROUP BY f.paper_id
),
direct_hits AS MATERIALIZED (
    SELECT DISTINCT source_hit_id
    FROM findings
    WHERE source_hit_id IS NOT NULL
      AND effective_verdict = 'confirmed'
      AND effective_severity IN ('critical', 'high')
      AND issue_type <> 'legacy_cell_line'
      AND NOT is_embargoed
),
corpus AS (
    SELECT
        COALESCE(trim(journal), '') AS journal,
        COALESCE(corpus_source, '') AS corpus_source,
        COUNT(*) AS scanned,
        COUNT(*) FILTER (WHERE has_source_data IS TRUE) AS with_workbooks
    FROM grade_s_candidates
    WHERE scan_status IN ('scanned_clean', 'flagged')
      AND NOT is_private
      AND corpus_source NOT LIKE 'blast_radius%'
    GROUP BY 1, 2
),
rule_agg AS (
    SELECT
        COALESCE(trim(g.journal), '') AS journal,
        sh.scanner_name,
        COUNT(*) AS total_hits,
        COUNT(*) FILTER (WHERE sh.status IN ('promoted', 'dismissed')) AS decided_hits,
        COUNT(*) FILTER (
            WHERE sh.status IN ('promoted', 'dismissed')
              AND (dh.source_hit_id IS NOT NULL OR (sh.status = 'promoted' AND cp.paper_id IS NOT NULL))
        ) AS confirmed_hits,
        COUNT(*) FILTER (
            WHERE sh.source_metadata IS NOT NULL
              AND sh.source_metadata ? 'scorecard_random_sample'
              AND sh.status IN ('promoted', 'dismissed')
        ) AS random_decided_hits,
        COUNT(*) FILTER (
            WHERE sh.source_metadata IS NOT NULL
              AND sh.source_metadata ? 'scorecard_random_sample'
              AND sh.status IN ('promoted', 'dismissed')
              AND (dh.source_hit_id IS NOT NULL OR (sh.status = 'promoted' AND cp.paper_id IS NOT NULL))
        ) AS random_confirmed_hits
    FROM scanner_hits sh
    JOIN grade_s_candidates g ON g.pmcid = sh.paper_id
    LEFT JOIN direct_hits dh ON dh.source_hit_id = sh.id
    LEFT JOIN conf_papers cp ON cp.paper_id = sh.paper_id
    WHERE g.scan_status IN ('scanned_clean', 'flagged')
      AND NOT g.is_private
      AND NOT sh.is_private
      AND g.corpus_source NOT LIKE 'blast_radius%'
    GROUP BY 1, 2
),
paper_notices AS (
    SELECT
        COALESCE(NULLIF(trim(p.journal_canonical), ''), '') AS p_journal,
        COALESCE(NULLIF(trim(g.journal), ''), '') AS g_journal,
        COALESCE(NULLIF(trim(p.venue_tier), ''), 'standard') AS venue_tier,
        (g.pmcid IS NOT NULL AND NOT g.is_private AND g.scan_status IN ('scanned_clean', 'flagged') AND g.corpus_source NOT LIKE 'blast_radius%') AS is_unbiased,
        COUNT(*) AS confirmed_papers,
        COALESCE(SUM(c.findings_count), 0)::bigint AS confirmed_findings,
        COALESCE(SUM(c.critical_count), 0)::bigint AS critical_findings,
        COALESCE(SUM(c.outcome_changing_count), 0)::bigint AS outcome_changing_findings,
        COUNT(*) FILTER (WHERE p.is_retracted) AS retracted_papers,
        COUNT(*) FILTER (WHERE p.has_correction) AS corrected_papers,
        COUNT(*) FILTER (WHERE p.has_expression_of_concern) AS eoc_papers,
        COUNT(*) FILTER (WHERE p.is_retracted OR p.has_correction OR p.has_expression_of_concern) AS any_notice_papers,
        COUNT(*) FILTER (WHERE p.notice_details IS NOT NULL AND p.notice_details::text NOT IN ('{}', '[]', 'null')) AS notice_checked_papers
    FROM conf_papers c
    JOIN papers p ON p.pmcid = c.paper_id
    LEFT JOIN grade_s_candidates g ON g.pmcid = c.paper_id
    WHERE NOT p.is_embargoed
    GROUP BY 1, 2, 3, 4
),
aliases AS (
    SELECT
        trim(g.journal) AS raw_journal,
        mode() WITHIN GROUP (ORDER BY trim(p.journal_canonical)) AS canonical_journal,
        mode() WITHIN GROUP (ORDER BY p.venue_tier) AS venue_tier
    FROM papers p
    JOIN grade_s_candidates g ON g.pmcid = p.pmcid
    WHERE g.journal IS NOT NULL AND trim(g.journal) <> ''
      AND p.journal_canonical IS NOT NULL AND trim(p.journal_canonical) <> ''
      AND NOT p.is_embargoed
      AND NOT g.is_private
    GROUP BY 1
)
SELECT
    to_jsonb(ARRAY(SELECT c FROM corpus c)) AS corpus_buckets,
    to_jsonb(ARRAY(SELECT r FROM rule_agg r)) AS rule_buckets,
    to_jsonb(ARRAY(SELECT n FROM paper_notices n)) AS notice_buckets,
    to_jsonb(ARRAY(SELECT a FROM aliases a)) AS alias_rows
