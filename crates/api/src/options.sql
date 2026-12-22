WITH facets AS (
    SELECT DISTINCT f.paper_id, p.field_canonical, p.journal_canonical, p.venue_tier, f.issue_type
    FROM findings f JOIN papers p ON p.pmcid = f.paper_id
    WHERE f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT f.is_embargoed
      AND NOT p.is_embargoed
      AND f.has_explainer
)
SELECT
    to_jsonb(ARRAY(SELECT jsonb_build_object('value', field_canonical, 'count', count(DISTINCT paper_id))
        FROM facets WHERE field_canonical <> '' GROUP BY field_canonical ORDER BY count(DISTINCT paper_id) DESC, field_canonical)) AS fields,
    to_jsonb(ARRAY(SELECT jsonb_build_object('value', journal_canonical, 'count', count(DISTINCT paper_id))
        FROM facets WHERE journal_canonical <> '' GROUP BY journal_canonical ORDER BY count(DISTINCT paper_id) DESC, journal_canonical LIMIT 40)) AS journals,
    to_jsonb(ARRAY(SELECT jsonb_build_object('value', venue_tier, 'count', count(DISTINCT paper_id))
        FROM facets WHERE venue_tier <> '' GROUP BY venue_tier ORDER BY count(DISTINCT paper_id) DESC, venue_tier)) AS venue_tiers,
    to_jsonb(ARRAY(SELECT jsonb_build_object('value', issue_type, 'count', count(DISTINCT paper_id))
        FROM facets WHERE issue_type <> '' GROUP BY issue_type ORDER BY count(DISTINCT paper_id) DESC, issue_type)) AS issue_types
