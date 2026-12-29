CREATE OR REPLACE FUNCTION public.sync_finding_ui_flags()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.has_explainer_spec := NEW.evidence_json #> '{reader_brief,explainer_spec}' IS NOT NULL;
    NEW.has_image_compare := COALESCE(NEW.evidence_json #>> '{reader_brief,image_compare,panel_a_url}', '') <> ''
        AND COALESCE(NEW.evidence_json #>> '{reader_brief,image_compare,panel_b_url}', '') <> '';
    RETURN NEW;
END;
$$;

UPDATE public.findings
SET has_image_compare = COALESCE(evidence_json #>> '{reader_brief,image_compare,panel_a_url}', '') <> ''
    AND COALESCE(evidence_json #>> '{reader_brief,image_compare,panel_b_url}', '') <> ''
WHERE has_image_compare IS DISTINCT FROM (
    COALESCE(evidence_json #>> '{reader_brief,image_compare,panel_a_url}', '') <> ''
    AND COALESCE(evidence_json #>> '{reader_brief,image_compare,panel_b_url}', '') <> ''
);
