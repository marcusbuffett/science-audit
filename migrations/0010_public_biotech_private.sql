-- 0010: Private public-biotech / pharma diligence tables, privacy flags on queue
-- tables, and database-level fail-closed embargo triggers so private targets can
-- never leak to public audit.science views.

ALTER TABLE grade_s_candidates
    ADD COLUMN IF NOT EXISTS is_private BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS private_scope TEXT;

ALTER TABLE scanner_hits
    ADD COLUMN IF NOT EXISTS is_private BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS private_scope TEXT;

CREATE INDEX IF NOT EXISTS idx_grade_s_candidates_private
    ON grade_s_candidates (private_scope, scan_status, priority_score DESC)
    WHERE is_private;

CREATE INDEX IF NOT EXISTS idx_scanner_hits_private
    ON scanner_hits (private_scope, status, score DESC)
    WHERE is_private;

-- 1. Publicly traded biotech / pharma / medtech issuers tracked via SEC EDGAR.
CREATE TABLE IF NOT EXISTS public_biotech_issuers (
    ticker TEXT PRIMARY KEY,
    cik TEXT NOT NULL,
    company_name TEXT NOT NULL,
    exchange TEXT NOT NULL DEFAULT '',
    sic TEXT NOT NULL DEFAULT '',
    sic_description TEXT NOT NULL DEFAULT '',
    sector_tag TEXT NOT NULL DEFAULT 'biotech_pharma',
    priority_tier TEXT NOT NULL DEFAULT 'standard'
        CHECK (priority_tier IN ('priority', 'standard', 'watchlist')),
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    lead_assets JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_sec_sync_at TIMESTAMPTZ,
    last_ctgov_sync_at TIMESTAMPTZ,
    last_lit_sync_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_public_biotech_issuers_cik
    ON public_biotech_issuers (cik);
CREATE INDEX IF NOT EXISTS idx_public_biotech_issuers_priority
    ON public_biotech_issuers (priority_tier, ticker);

-- 2. Provenance links tying public tickers to scientific papers / source data.
CREATE TABLE IF NOT EXISTS issuer_paper_links (
    id BIGSERIAL PRIMARY KEY,
    ticker TEXT NOT NULL REFERENCES public_biotech_issuers(ticker) ON DELETE CASCADE,
    paper_id TEXT NOT NULL,
    doi TEXT,
    pmid TEXT,
    link_type TEXT NOT NULL CHECK (link_type IN (
        'sec_filing_citation',
        'ctgov_industry_sponsor',
        'corporate_affiliation',
        'drug_or_asset_match',
        'existing_db_match'
    )),
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.85,
    nct_id TEXT,
    filing_accession TEXT,
    evidence_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (ticker, paper_id, link_type)
);

CREATE INDEX IF NOT EXISTS idx_issuer_paper_links_ticker
    ON issuer_paper_links (ticker, link_type);
CREATE INDEX IF NOT EXISTS idx_issuer_paper_links_paper
    ON issuer_paper_links (paper_id);
CREATE INDEX IF NOT EXISTS idx_issuer_paper_links_nct
    ON issuer_paper_links (nct_id) WHERE nct_id IS NOT NULL;

-- 3. Clinical trial / SEC filing / publication claim discrepancies tied to tickers.
CREATE TABLE IF NOT EXISTS issuer_clinical_claims (
    id BIGSERIAL PRIMARY KEY,
    ticker TEXT NOT NULL REFERENCES public_biotech_issuers(ticker) ON DELETE CASCADE,
    nct_id TEXT,
    filing_accession TEXT,
    form_type TEXT,
    filing_date DATE,
    filing_url TEXT,
    drug_name TEXT,
    phase TEXT,
    claim_kind TEXT NOT NULL CHECK (claim_kind IN (
        'ctgov_vs_paper_mismatch',
        'sec_vs_ctgov_mismatch',
        'sec_vs_paper_mismatch',
        'primary_endpoint_change',
        'unposted_overdue_results',
        'terminated_or_safety_stop',
        'statistical_impossibility',
        'source_data_anomaly',
        'other'
    )),
    severity TEXT NOT NULL DEFAULT 'medium'
        CHECK (severity IN ('critical', 'high', 'medium', 'low', 'info')),
    status TEXT NOT NULL DEFAULT 'new'
        CHECK (status IN ('new', 'under_review', 'confirmed', 'dismissed')),
    summary TEXT NOT NULL,
    linked_paper_id TEXT,
    linked_finding_id BIGINT REFERENCES findings(id) ON DELETE SET NULL,
    evidence_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    fingerprint TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_issuer_clinical_claims_ticker
    ON issuer_clinical_claims (ticker, severity, status);
CREATE INDEX IF NOT EXISTS idx_issuer_clinical_claims_nct
    ON issuer_clinical_claims (nct_id) WHERE nct_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_issuer_clinical_claims_finding
    ON issuer_clinical_claims (linked_finding_id) WHERE linked_finding_id IS NOT NULL;

-- 4. Database-level fail-closed embargo enforcement for private biotech targets.
CREATE OR REPLACE FUNCTION enforce_private_paper_embargo()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    cand_scope TEXT;
BEGIN
    SELECT COALESCE(NULLIF(TRIM(private_scope), ''), 'private_biotech')
      INTO cand_scope
      FROM grade_s_candidates
     WHERE pmcid = NEW.pmcid
       AND is_private = TRUE
     LIMIT 1;

    IF FOUND THEN
        NEW.is_embargoed := TRUE;
        NEW.embargo_reason := COALESCE(NULLIF(TRIM(NEW.embargo_reason), ''), cand_scope);
        NEW.embargoed_at := COALESCE(NEW.embargoed_at, NOW());
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_enforce_private_paper_embargo ON papers;
CREATE TRIGGER trg_enforce_private_paper_embargo
    BEFORE INSERT OR UPDATE ON papers
    FOR EACH ROW
    EXECUTE FUNCTION enforce_private_paper_embargo();

CREATE OR REPLACE FUNCTION enforce_private_finding_embargo()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    priv_scope TEXT;
BEGIN
    IF NEW.source_hit_id IS NOT NULL THEN
        SELECT COALESCE(NULLIF(TRIM(private_scope), ''), 'private_biotech')
          INTO priv_scope
          FROM scanner_hits
         WHERE id = NEW.source_hit_id
           AND is_private = TRUE
         LIMIT 1;
    END IF;

    IF priv_scope IS NULL THEN
        SELECT COALESCE(NULLIF(TRIM(private_scope), ''), 'private_biotech')
          INTO priv_scope
          FROM grade_s_candidates
         WHERE pmcid = NEW.paper_id
           AND is_private = TRUE
         LIMIT 1;
    END IF;

    IF priv_scope IS NOT NULL THEN
        NEW.is_embargoed := TRUE;
        NEW.embargo_reason := COALESCE(NULLIF(TRIM(NEW.embargo_reason), ''), priv_scope);
        NEW.embargoed_at := COALESCE(NEW.embargoed_at, NOW());
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_enforce_private_finding_embargo ON findings;
CREATE TRIGGER trg_enforce_private_finding_embargo
    BEFORE INSERT OR UPDATE ON findings
    FOR EACH ROW
    EXECUTE FUNCTION enforce_private_finding_embargo();
