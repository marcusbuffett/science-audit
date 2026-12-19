-- 0008: Covering partial indexes for fast Journal Scorecard aggregation and asset queries.
-- Safe to run online (autocommit) with active Spot VMs and Wave Managers.

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_grade_s_candidates_scorecard
    ON grade_s_candidates (journal, corpus_source, scan_status, has_source_data)
    WHERE scan_status IN ('scanned_clean', 'flagged');

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_scanner_hits_scorecard_mod
    ON scanner_hits (scanner_name, paper_id, status);

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_scanner_hits_random_sample
    ON scanner_hits (status, id)
    WHERE source_metadata ? 'scorecard_random_sample';
