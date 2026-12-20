-- Support clean embargoing of findings and papers (e.g., NIH-funded studies held
-- back from public display while keeping internal audit records intact).

ALTER TABLE papers
    ADD COLUMN IF NOT EXISTS is_embargoed BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS embargo_reason TEXT,
    ADD COLUMN IF NOT EXISTS embargoed_at TIMESTAMPTZ;

ALTER TABLE findings
    ADD COLUMN IF NOT EXISTS is_embargoed BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS embargo_reason TEXT,
    ADD COLUMN IF NOT EXISTS embargoed_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_papers_embargoed
    ON papers (pmcid) WHERE is_embargoed;

CREATE INDEX IF NOT EXISTS idx_findings_embargoed
    ON findings (id) WHERE is_embargoed;

-- Keep finding embargo synchronized when a paper is newly embargoed.
CREATE OR REPLACE FUNCTION sync_paper_embargo_to_findings()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.is_embargoed AND NOT OLD.is_embargoed THEN
        UPDATE findings
        SET is_embargoed = TRUE,
            embargo_reason = COALESCE(embargo_reason, NEW.embargo_reason),
            embargoed_at = COALESCE(embargoed_at, NEW.embargoed_at, NOW()),
            updated_at = NOW()
        WHERE paper_id = NEW.pmcid
          AND NOT is_embargoed;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_sync_paper_embargo_to_findings ON papers;
CREATE TRIGGER trg_sync_paper_embargo_to_findings
    AFTER UPDATE OF is_embargoed ON papers
    FOR EACH ROW
    EXECUTE FUNCTION sync_paper_embargo_to_findings();
