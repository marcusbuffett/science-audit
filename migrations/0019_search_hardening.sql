ALTER TABLE public.papers
    ADD COLUMN IF NOT EXISTS search_tsv TSVECTOR NOT NULL DEFAULT ''::tsvector;

CREATE OR REPLACE FUNCTION public.compute_paper_search_tsv(
    pmcid TEXT,
    title TEXT,
    doi TEXT,
    pmid TEXT,
    journal_canonical TEXT,
    field_canonical TEXT,
    authors JSONB
) RETURNS TSVECTOR
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT
        setweight(
            to_tsvector(
                'english',
                COALESCE(title, '') || ' ' ||
                COALESCE(journal_canonical, '') || ' ' ||
                COALESCE(field_canonical, '')
            ),
            'A'
        ) ||
        setweight(
            to_tsvector(
                'simple',
                COALESCE(title, '') || ' ' ||
                COALESCE(journal_canonical, '') || ' ' ||
                COALESCE(field_canonical, '') || ' ' ||
                COALESCE(pmcid, '') || ' ' ||
                COALESCE(doi, '') || ' ' ||
                COALESCE(pmid, '')
            ),
            'B'
        ) ||
        setweight(
            to_tsvector('simple', COALESCE(authors::text, '')),
            'C'
        );
$$;

CREATE OR REPLACE FUNCTION public.sync_paper_search_tsv()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.search_tsv := public.compute_paper_search_tsv(
        NEW.pmcid,
        NEW.title,
        NEW.doi,
        NEW.pmid,
        NEW.journal_canonical,
        NEW.field_canonical,
        NEW.authors
    );
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_sync_paper_search_tsv ON public.papers;
CREATE TRIGGER trg_sync_paper_search_tsv
    BEFORE INSERT OR UPDATE OF pmcid, title, doi, pmid, journal_canonical, field_canonical, authors
    ON public.papers
    FOR EACH ROW EXECUTE FUNCTION public.sync_paper_search_tsv();

UPDATE public.papers
SET search_tsv = public.compute_paper_search_tsv(
    pmcid, title, doi, pmid, journal_canonical, field_canonical, authors
)
WHERE search_tsv = ''::tsvector;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_papers_search_tsv
    ON public.papers USING GIN (search_tsv)
    WHERE NOT is_embargoed;

ALTER TABLE public.findings
    ADD COLUMN IF NOT EXISTS full_search_tsv TSVECTOR NOT NULL DEFAULT ''::tsvector;

CREATE OR REPLACE FUNCTION public.compute_finding_full_search_tsv(
    lay_title TEXT,
    title TEXT,
    lay_summary TEXT,
    summary TEXT,
    issue_type TEXT,
    evidence_json JSONB
) RETURNS TSVECTOR
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT
        setweight(to_tsvector('english', COALESCE(lay_title, '') || ' ' || COALESCE(title, '')), 'A') ||
        setweight(to_tsvector('english', COALESCE(lay_summary, '') || ' ' || COALESCE(summary, '')), 'B') ||
        setweight(
            to_tsvector(
                'english',
                replace(COALESCE(issue_type, ''), '_', ' ') || ' ' ||
                COALESCE(evidence_json #>> '{reader_brief,paper_overview}', '')
            ),
            'C'
        );
$$;

CREATE OR REPLACE FUNCTION public.sync_finding_full_search_tsv()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.full_search_tsv := public.compute_finding_full_search_tsv(
        NEW.lay_title,
        NEW.title,
        NEW.lay_summary,
        NEW.summary,
        NEW.issue_type,
        NEW.evidence_json
    );
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_sync_finding_full_search_tsv ON public.findings;
CREATE TRIGGER trg_sync_finding_full_search_tsv
    BEFORE INSERT OR UPDATE OF lay_title, title, lay_summary, summary, issue_type, evidence_json
    ON public.findings
    FOR EACH ROW EXECUTE FUNCTION public.sync_finding_full_search_tsv();

UPDATE public.findings
SET full_search_tsv = public.compute_finding_full_search_tsv(
    lay_title, title, lay_summary, summary, issue_type, evidence_json
)
WHERE full_search_tsv = ''::tsvector;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_findings_full_search_tsv
    ON public.findings USING GIN (full_search_tsv)
    WHERE effective_verdict = 'confirmed'
      AND effective_severity IN ('critical', 'high')
      AND issue_type <> 'legacy_cell_line'
      AND NOT is_embargoed
      AND has_explainer;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_finding_papers_non_primary
    ON public.finding_papers (finding_id, paper_id)
    WHERE role <> 'primary';
