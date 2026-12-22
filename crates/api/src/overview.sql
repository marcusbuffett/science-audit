WITH confirmed AS (
    SELECT paper_id, effective_severity, has_visual_proof, conclusion_impact,
        effective_severity IN ('critical','high') AS headline
    FROM findings
    WHERE effective_verdict = 'confirmed'
      AND issue_type <> 'legacy_cell_line'
      AND NOT is_embargoed
      AND (effective_severity NOT IN ('critical', 'high') OR has_explainer)
)
SELECT
    (
        (SELECT count(*) FROM grade_s_candidates WHERE scan_status IN ('scanned_clean', 'flagged') AND NOT is_private)
        + (SELECT count(*) FROM papers p
           WHERE NOT p.is_embargoed
             AND NOT EXISTS (
               SELECT 1 FROM grade_s_candidates c
               WHERE c.pmcid = p.pmcid AND c.scan_status IN ('scanned_clean', 'flagged')
           ))
    ) AS total_papers,
    (SELECT count(*) FROM findings WHERE NOT is_embargoed) AS total_findings,
    count(*) FILTER (WHERE effective_severity = 'critical') AS confirmed_critical,
    count(*) FILTER (WHERE effective_severity = 'high') AS confirmed_high,
    count(*) FILTER (WHERE effective_severity IN ('medium','low')) AS confirmed_medium_low,
    count(DISTINCT paper_id) FILTER (WHERE headline AND impact_grade IN ('S', 'A')) AS grade_s_a_papers,
    count(DISTINCT paper_id) FILTER (WHERE headline AND is_novel_discovery) AS novel_high_crit_papers,
    count(DISTINCT paper_id) FILTER (WHERE headline AND venue_tier = 'flagship') AS flagship_high_crit_papers,
    count(DISTINCT paper_id) FILTER (WHERE headline AND (venue_tier = 'flagship' OR citations >= 200))
        AS flagship_or_high_cite_papers,
    count(*) FILTER (WHERE headline AND conclusion_impact = 'changes_or_invalidates_outcome')
        AS outcome_changing_critical,
    count(*) FILTER (WHERE has_visual_proof) AS with_visual_proof_count,
    (SELECT count(*) FROM papers WHERE NOT is_embargoed AND is_on_pubpeer IS NOT NULL) AS pubpeer_checked_papers,
    (SELECT count(*) FROM papers WHERE NOT is_embargoed AND is_on_pubpeer) AS already_on_pubpeer_papers,
    (SELECT count(*) FROM papers WHERE NOT is_embargoed AND is_retracted) AS retracted_papers
FROM confirmed JOIN papers ON paper_id = pmcid WHERE NOT papers.is_embargoed
