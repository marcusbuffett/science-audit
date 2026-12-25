CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_grade_s_candidates_discovery_lease
    ON grade_s_candidates (pmcid)
    WHERE impact_signals ? 'discovery_lease';
