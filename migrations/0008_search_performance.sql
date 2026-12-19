-- Accelerate full-text, substring, and fuzzy search in findings.list without
-- detoasting findings.evidence_json or sequentially scanning finding_papers.
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE OR REPLACE FUNCTION papers_search_text(
    pmcid TEXT,
    title TEXT,
    doi TEXT,
    pmid TEXT,
    journal_canonical TEXT,
    field_canonical TEXT,
    authors JSONB
) RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT COALESCE(pmcid, '') || ' ' ||
           COALESCE(title, '') || ' ' ||
           COALESCE(doi, '') || ' ' ||
           COALESCE(pmid, '') || ' ' ||
           COALESCE(journal_canonical, '') || ' ' ||
           COALESCE(field_canonical, '') || ' ' ||
           COALESCE(authors::text, '');
$$;

CREATE OR REPLACE FUNCTION finding_search_text(
    lay_title TEXT,
    title TEXT,
    lay_summary TEXT,
    summary TEXT,
    issue_type TEXT,
    evidence_json JSONB
) RETURNS TEXT
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT COALESCE(lay_title, title, '') || ' ' ||
           COALESCE(lay_summary, summary, '') || ' ' ||
           replace(COALESCE(issue_type, ''), '_', ' ') || ' ' ||
           COALESCE(evidence_json #>> '{reader_brief,paper_overview}', '');
$$;

CREATE INDEX IF NOT EXISTS idx_papers_title_trgm
    ON papers USING GIN (title gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_papers_journal_canonical_trgm
    ON papers USING GIN (journal_canonical gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_papers_search_text_trgm
    ON papers USING GIN (
        papers_search_text(pmcid, title, doi, pmid, journal_canonical, field_canonical, authors) gin_trgm_ops
    );

CREATE INDEX IF NOT EXISTS idx_findings_paper_id_trgm
    ON findings USING GIN (paper_id gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_findings_public_search_trgm
    ON findings USING GIN (
        finding_search_text(lay_title, title, lay_summary, summary, issue_type, evidence_json) gin_trgm_ops
    )
    WHERE effective_verdict = 'confirmed'
      AND effective_severity IN ('critical', 'high')
      AND issue_type <> 'legacy_cell_line';

CREATE INDEX IF NOT EXISTS idx_finding_papers_paper_finding
    ON finding_papers (paper_id, finding_id);
