-- Track whether a confirmed finding has an interactive explainer ready for the
-- public site (either a legacy frontend catalog scene, visual proof crops, or a
-- data-driven reader_brief.explainer_spec). Stored as a generated column so
-- public list/count queries stay fast without touching TOASTed evidence_json.

ALTER TABLE findings
  ADD COLUMN IF NOT EXISTS has_catalog_explainer BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE findings
  ADD COLUMN IF NOT EXISTS has_explainer BOOLEAN GENERATED ALWAYS AS (
    has_catalog_explainer
    OR (jsonb_array_length(visual_proofs) > 0)
    OR (evidence_json #> '{reader_brief,explainer_spec}' IS NOT NULL)
  ) STORED;

CREATE INDEX IF NOT EXISTS idx_findings_public_has_explainer
  ON findings (created_at DESC, id DESC)
  WHERE effective_verdict = 'confirmed'
    AND effective_severity IN ('critical', 'high')
    AND issue_type <> 'legacy_cell_line'
    AND NOT is_embargoed
    AND has_explainer;
