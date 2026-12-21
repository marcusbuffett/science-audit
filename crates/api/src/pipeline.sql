-- Aggregate each large table once. Version flags live in JSONB and have no index.
WITH queue AS (
    SELECT corpus_source, predicted_grade, count(*) AS total,
        count(*) FILTER (WHERE scan_status = 'pending') AS pending,
        count(*) FILTER (WHERE scan_status = 'claimed') AS claimed,
        count(*) FILTER (WHERE scan_status = 'flagged') AS flagged,
        count(*) FILTER (WHERE scan_status = 'scanned_clean') AS scanned_clean,
        count(*) FILTER (WHERE scan_status = 'failed') AS failed,
        count(*) FILTER (WHERE impact_signals ? 'v8_done') AS v8_done,
        count(*) FILTER (WHERE impact_signals ? 'v9_done') AS v9_done,
        count(*) FILTER (WHERE updated_at >= now() - interval '10 minutes'
            AND impact_signals ? 'v9_done') AS v9_last_10m,
        count(*) FILTER (WHERE scan_status IN ('flagged','scanned_clean')
            AND scanned_at >= now() - interval '1 hour') AS scanned_last_1h,
        count(*) FILTER (WHERE scan_status IN ('flagged','scanned_clean')
            AND scanned_at >= now() - interval '24 hours') AS scanned_last_24h
    FROM grade_s_candidates WHERE NOT is_private GROUP BY corpus_source, predicted_grade
), totals AS (
    SELECT coalesce(sum(total),0) AS total_candidates,
        coalesce(sum(flagged + scanned_clean),0) AS scanned_total,
        coalesce(sum(pending),0) AS pending_total, coalesce(sum(claimed),0) AS claimed_total,
        coalesce(sum(failed),0) AS failed_total,
        coalesce(sum(total) FILTER (WHERE predicted_grade = 'S'),0) AS grade_s_total,
        coalesce(sum(v9_done) FILTER (WHERE predicted_grade = 'S'),0) AS grade_s_v9_done,
        coalesce(sum(v8_done),0) AS v8_done, coalesce(sum(v9_done),0) AS v9_done,
        coalesce(sum(scanned_last_1h),0) AS scanned_last_1h,
        coalesce(sum(scanned_last_24h),0) AS scanned_last_24h,
        coalesce(sum(v9_last_10m),0) AS v9_last_10m
    FROM queue
), sources AS (
    SELECT CASE WHEN pmcid LIKE 'PMC%' THEN 'PMC (OA / NIHMS)'
                WHEN pmcid LIKE 'PMID%' THEN 'Non-PMC Publisher (PMID)'
                WHEN starts_with(pmcid,'DV_') THEN 'Harvard Dataverse'
                ELSE 'Other' END AS source, count(*) AS papers
    FROM papers WHERE NOT is_embargoed GROUP BY 1
), hits AS (
    SELECT scanner_name COLLATE "C" AS scanner_name, count(*) AS total_hits, count(DISTINCT paper_id COLLATE "C") AS unique_papers,
        count(*) FILTER (WHERE status = 'new') AS unreviewed,
        count(*) FILTER (WHERE status = 'promoted') AS promoted,
        count(*) FILTER (WHERE status = 'dismissed') AS dismissed,
        count(*) FILTER (WHERE created_at >= now() - interval '24 hours') AS recent
    FROM scanner_hits WHERE NOT is_private GROUP BY 1
), scanners AS (
    SELECT hits.*, substring(scanner_name from '^batch_(v[0-9]+)') AS version,
        round(100.0 * promoted / nullif(promoted + dismissed,0), 1) AS promo_rate_pct,
        round(100.0 * dismissed / nullif(promoted + dismissed,0), 1) AS fp_rate_pct
    FROM hits WHERE scanner_name ~ '^batch_v[0-9]+'
), outcomes AS (
    SELECT effective_verdict, effective_severity, count(*) AS n,
        count(*) FILTER (WHERE cross_model_verified) AS verified,
        count(*) FILTER (WHERE created_at >= now() - interval '24 hours') AS recent
    FROM findings WHERE NOT is_embargoed GROUP BY 1,2
), stages AS (
    SELECT coalesce(sum(n) FILTER (WHERE effective_verdict = 'under_review'),0) AS under_review,
        coalesce(sum(verified),0) AS s2_reviewed,
        coalesce(sum(verified) FILTER (WHERE effective_verdict = 'confirmed'),0) AS s2_confirmed,
        coalesce(sum(verified) FILTER (WHERE effective_verdict = 'downgraded'),0) AS s2_downgraded,
        coalesce(sum(verified) FILTER (WHERE effective_verdict = 'dismissed'),0) AS s2_dismissed
    FROM outcomes
), latency AS (
    SELECT r.created_at, extract(epoch FROM r.created_at - f.created_at) / 60 AS minutes
    FROM reviews r JOIN findings f ON f.id = r.finding_id
    WHERE NOT f.is_embargoed AND r.created_at >= now() - interval '7 days'
), timings AS (
    SELECT round(avg(minutes),2) AS s1_to_s2_avg_min,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY minutes) AS s1_to_s2_median_min,
        percentile_cont(0.9) WITHIN GROUP (ORDER BY minutes) AS s1_to_s2_p90_min,
        count(*) AS s1_to_s2_n,
        count(*) FILTER (WHERE created_at >= now() - interval '24 hours') AS reviews_last_24h,
        (SELECT coalesce(sum(recent),0) FROM outcomes) AS findings_last_24h,
        (SELECT coalesce(sum(recent),0) FROM hits) AS hits_last_24h
    FROM latency
)
SELECT json_build_object(
    'generated_at', to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"'),
    'totals', totals,
    'queue_by_source', (SELECT coalesce(json_agg(queue ORDER BY corpus_source,predicted_grade DESC),'[]') FROM queue),
    'audited_sources', (SELECT coalesce(json_agg(sources ORDER BY papers DESC),'[]') FROM sources),
    'scanners', (SELECT coalesce(json_agg(scanners ORDER BY substring(version,2)::int DESC,total_hits DESC),'[]') FROM scanners),
    'verdicts', to_jsonb(stages) || jsonb_build_object(
        's2_confirm_pct', round(100 * s2_confirmed / nullif(s2_reviewed,0),1),
        'breakdown', (SELECT coalesce(json_agg(outcomes),'[]') FROM outcomes)),
    'timings', to_jsonb(timings) || jsonb_build_object('v9_papers_per_hour_est', v9_last_10m * 6,
        'benchmarks', jsonb_build_array(
            ARRAY['batch_v9 workbook','5.6 ms median · 40 ms p95 per paper'],
            ARRAY['v9_rescan on Spot VM','≈2.8 s per paper (wall time)'],
            ARRAY['Full normal scan','≈10 s per paper'],
            ARRAY['VLM SIFT triage','≈2.2 s per lead'],
            ARRAY['Stage 1 · primary audit','≈5 min per six hits · 50 s per hit'],
            ARRAY['Stage 2 · independent review','≈12 min per review'],
            ARRAY['Stage 3 · grading','≈2 min per batch']))
)::text FROM totals, stages, timings
