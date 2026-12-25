-- 0013: priority-ordered queue for the v16 rescan claim in batch_scanner/worker.py.
--
-- The claim also skips papers whose impact_signals->>'v16_deferred_until' is in the
-- future (parked after a publisher rate limit). That test uses now(), so it cannot be
-- part of the index predicate: deferred rows stay in the index and are filtered while
-- scanning it. Keep this file to one statement (CONCURRENTLY cannot run in a batch).
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_gsc_v16_rescan_priority
    ON grade_s_candidates (priority_score DESC, citations DESC, pmcid)
    WHERE scan_status IN ('scanned_clean', 'flagged') AND NOT (impact_signals ? 'v16_done');
