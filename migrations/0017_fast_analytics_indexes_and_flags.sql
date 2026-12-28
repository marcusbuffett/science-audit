ALTER TABLE public.findings
    ADD COLUMN IF NOT EXISTS has_explainer_spec BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS has_image_compare BOOLEAN NOT NULL DEFAULT FALSE;

CREATE OR REPLACE FUNCTION public.sync_finding_ui_flags()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.has_explainer_spec := NEW.evidence_json #> '{reader_brief,explainer_spec}' IS NOT NULL;
    NEW.has_image_compare := COALESCE(jsonb_typeof(NEW.visual_proofs) = 'array' AND jsonb_array_length(NEW.visual_proofs) > 0, FALSE)
        AND COALESCE(NEW.evidence_json #>> '{reader_brief,image_compare,panel_a_url}', '') <> ''
        AND COALESCE(NEW.evidence_json #>> '{reader_brief,image_compare,panel_b_url}', '') <> '';
    RETURN NEW;
END;
$$;

CREATE OR REPLACE TRIGGER trg_sync_finding_ui_flags
    BEFORE INSERT OR UPDATE OF evidence_json, visual_proofs ON public.findings
    FOR EACH ROW EXECUTE FUNCTION public.sync_finding_ui_flags();

UPDATE public.findings
SET has_explainer_spec = evidence_json #> '{reader_brief,explainer_spec}' IS NOT NULL,
    has_image_compare = has_visual_proof
        AND COALESCE(evidence_json #>> '{reader_brief,image_compare,panel_a_url}', '') <> ''
        AND COALESCE(evidence_json #>> '{reader_brief,image_compare,panel_b_url}', '') <> '';

CREATE INDEX IF NOT EXISTS idx_sh_public_stats_cover
    ON public.scanner_hits (scanner_name COLLATE "C", status)
    INCLUDE (paper_id, id, created_at)
    WHERE NOT is_private;

CREATE INDEX IF NOT EXISTS idx_gsc_public_scanned_cover
    ON public.grade_s_candidates (pmcid)
    INCLUDE (corpus_source, journal, has_source_data)
    WHERE scan_status IN ('scanned_clean', 'flagged') AND NOT is_private;

CREATE INDEX IF NOT EXISTS idx_gsc_public_pipeline_cover
    ON public.grade_s_candidates (corpus_source, predicted_grade, scan_status)
    INCLUDE (scanned_at)
    WHERE NOT is_private;

CREATE INDEX IF NOT EXISTS idx_gsc_pending_not_private_priority
    ON public.grade_s_candidates (corpus_source, priority_score DESC, citations DESC, pmcid)
    WHERE scan_status = 'pending' AND NOT is_private;
