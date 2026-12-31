use crate::{
    ApiError, AppState, RawJson,
    cache::{CacheHit, get_or_load_shared_snapshot, get_or_load_swr},
    json_response_cached,
    ratelimit::extract_client_ip,
};
use axum::{
    Json,
    extract::{RawQuery, State},
    http::HeaderMap,
};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use science_audit_core::{FindingListItem, PaperSummary};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{FromRow, PgPool, Postgres, QueryBuilder};
use std::time::Duration;

const MAX_PAGE: i64 = 500;
const MAX_QUERY_CHARS: usize = 120;
const MAX_FILTER_ITEMS: usize = 20;

const CACHE_CORE_HEADER: &str = "public, max-age=60, s-maxage=300, stale-while-revalidate=3600";
const CACHE_LIST_HEADER: &str = "public, max-age=30, s-maxage=300, stale-while-revalidate=600";
const CACHE_SEARCH_HEADER: &str = "public, max-age=30, s-maxage=120, stale-while-revalidate=300";
const CACHE_DETAIL_HEADER: &str = "public, max-age=60, s-maxage=600, stale-while-revalidate=3600";

// Omit the large p.impact_evidence JSONB blob on list/overview/sibling rows;
// full impact_evidence is loaded on the parent paper object in findings.get / papers.get.
const ITEM_COLUMNS: &str = "f.id, f.paper_id, p.title AS paper_title, p.doi AS paper_doi,
    p.journal_canonical, p.venue_tier, p.field_canonical, p.year, p.citations,
    p.is_on_pubpeer, p.pubpeer_url, p.pubpeer_comment_count, p.is_retracted, p.is_novel_discovery,
    p.impact_clinical, p.impact_industry, p.impact_academic, p.impact_public,
    p.impact_score, p.impact_grade, p.impact_summary, '{}'::jsonb AS impact_evidence, p.impact_graded_at,
    f.category_canonical, f.issue_type, f.conclusion_impact, f.effective_severity,
    f.effective_verdict, f.title, f.summary, f.lay_title, f.lay_summary, f.lay_what_happened,
    f.lay_why_it_matters, f.visual_proofs, f.has_visual_proof, f.created_at,
    p.has_correction, p.has_expression_of_concern,
    CASE WHEN p.has_correction THEN f.evidence_json #>> '{reader_brief,correction_status}' END AS correction_status,
    CASE WHEN f.has_image_compare OR f.has_visual_proof THEN f.evidence_json #> '{reader_brief,image_compare}' END AS image_compare,
    f.evidence_json #> '{reader_brief,explainer_spec}' AS explainer_spec";
const JOIN: &str = " FROM findings f JOIN papers p ON f.paper_id = p.pmcid";
const PUBLIC_FINDING_FILTER: &str = "f.effective_verdict = 'confirmed' AND f.effective_severity IN ('critical', 'high') AND f.issue_type <> 'legacy_cell_line' AND NOT f.is_embargoed AND f.has_explainer";
const IMPACT_JOIN: &str = "
    LEFT JOIN (
        SELECT fp.finding_id, MAX(lp.impact_score) AS max_linked_impact
        FROM finding_papers fp JOIN papers lp ON lp.pmcid = fp.paper_id
        WHERE fp.role <> 'primary'
        GROUP BY fp.finding_id
    ) AS linked ON linked.finding_id = f.id";
const EFFECTIVE_IMPACT: &str =
    "GREATEST(COALESCE(p.impact_score, 0), COALESCE(linked.max_linked_impact, 0))";
const IMPACT_SCORE: &str = "(
    CASE f.effective_severity
        WHEN 'critical' THEN 65.0
        WHEN 'high' THEN 25.0
        WHEN 'medium' THEN 10.0
        WHEN 'low' THEN 4.0
        ELSE 0.0
    END
    + CASE f.issue_type
        WHEN 'synthetic_or_prng_data' THEN 16.0
        WHEN 'cross_paper_image_reuse' THEN 10.0
        WHEN 'unexplained_image_duplication' THEN 6.0
        WHEN 'vector_or_data_duplication' THEN 6.0
        WHEN 'impossible_statistics' THEN 3.0
        ELSE 0.0
    END
    + CASE f.conclusion_impact
        WHEN 'changes_or_invalidates_outcome' THEN 8.0
        WHEN 'undermines_key_figure' THEN 4.0
        ELSE 0.0
    END
    + GREATEST(COALESCE(p.impact_score, 0), COALESCE(linked.max_linked_impact, 0)) * 0.45
    + CASE
        WHEN p.venue_tier = 'flagship'
            OR p.journal_canonical IN (
                'Nature','Science','Cell','The Lancet','NEJM','New England Journal of Medicine',
                'JAMA','BMJ','The BMJ','Nature Medicine','Nature Biotechnology','Nature Immunology',
                'Nature Methods','Nature Microbiology','Nature Aging','Nature Genetics','Nat Genet',
                'Nature Cell Biology','Nature Neuroscience','Nature Structural & Molecular Biology',
                'Nature Biomedical Engineering','Nature Nanotechnology','Cancer Cell','Cell Metabolism',
                'Immunity','Neuron','The Lancet Oncology','Lancet Oncology',
                'The Lancet Infectious Diseases','Lancet Infectious Diseases','Circulation',
                'European Heart Journal','Journal of Hepatology','Gastroenterology','Gut','Hepatology'
            ) THEN 20.0
        WHEN p.venue_tier = 'leading_specialty'
            OR p.journal_canonical IN ('Nature Communications','Nat Commun','Science Advances','PNAS','eLife')
            THEN 14.0
        ELSE 0.0
    END
    + LEAST(18.0, LN(1.0 + GREATEST(COALESCE(p.citations, 0), 0)) * 3.0)
    + CASE WHEN p.is_novel_discovery THEN 10.0 ELSE 0.0 END
    - CASE WHEN p.is_retracted THEN 15.0 ELSE 0.0 END
    + CASE WHEN f.has_visual_proof THEN 2.0 ELSE 0.0 END
    + CASE WHEN f.cross_model_verified THEN 3.0 ELSE 0.0 END
)";
const HERO_FINDING_IDS_SQL: &str = "11513, 9130, 9432";
const FEATURED_SCORE: &str = "(
    CASE f.id
        WHEN 9290 THEN 10120.0
        WHEN 13345 THEN 10110.0
        WHEN 4266 THEN 10100.0
        WHEN 9113 THEN 10090.0
        WHEN 4943 THEN 10080.0
        WHEN 3944 THEN 10070.0
        WHEN 10192 THEN 10060.0
        WHEN 8683 THEN 10050.0
        WHEN 3477 THEN 10040.0
        WHEN 4722 THEN 10030.0
        WHEN 13359 THEN 10020.0
        WHEN 10806 THEN 10010.0
        WHEN 11513 THEN -1000.0
        WHEN 9130 THEN -1000.0
        WHEN 9432 THEN -1000.0
        ELSE
            CASE
                WHEN f.issue_type IN (
                    'synthetic_or_prng_data',
                    'vector_or_data_duplication',
                    'unexplained_image_duplication',
                    'cross_paper_image_reuse'
                ) AND NOT p.is_retracted
                THEN (CASE WHEN f.has_catalog_explainer OR f.has_image_compare THEN 25.0 ELSE 0.0 END)
                ELSE -200.0
            END
    END
)";
const IMPACT: &str =
    " ORDER BY (f.effective_severity = 'critical') DESC, GREATEST(COALESCE(p.impact_score, 0), COALESCE(linked.max_linked_impact, 0)) DESC,
    CASE f.effective_severity WHEN 'high' THEN 2
    WHEN 'medium' THEN 3 WHEN 'low' THEN 4 ELSE 5 END, f.has_visual_proof DESC,
    p.is_novel_discovery DESC, CASE p.venue_tier WHEN 'flagship' THEN 1 WHEN 'leading_specialty'
    THEN 2 WHEN 'standard' THEN 3 ELSE 4 END, p.citations DESC, f.id DESC";

#[derive(Serialize, FromRow)]
struct Item {
    #[sqlx(flatten)]
    #[serde(flatten)]
    finding: FindingListItem,
    pubpeer_comment_count: Option<i32>,
    has_correction: bool,
    has_expression_of_concern: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    correction_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_compare: Option<Value>,
    // Data-driven Stage-4 explainer (web DynamicExplainerSpec), validated client-side.
    #[serde(skip_serializing_if = "Option::is_none")]
    explainer_spec: Option<Value>,
}

#[derive(FromRow)]
struct PagedItem {
    #[sqlx(flatten)]
    item: Item,
    _total_count: i64,
}

#[derive(Serialize, FromRow)]
struct Counts {
    total_papers: i64,
    total_findings: i64,
    confirmed_critical: i64,
    confirmed_high: i64,
    confirmed_medium_low: i64,
    grade_s_a_papers: i64,
    novel_high_crit_papers: i64,
    flagship_high_crit_papers: i64,
    flagship_or_high_cite_papers: i64,
    outcome_changing_critical: i64,
    with_visual_proof_count: i64,
    pubpeer_checked_papers: i64,
    already_on_pubpeer_papers: i64,
    retracted_papers: i64,
}

#[derive(Serialize)]
pub struct Overview {
    #[serde(flatten)]
    counts: Counts,
    confirmed_findings: i64,
    featured_findings: Vec<Item>,
    recent_findings: Vec<Item>,
}

pub async fn pipeline(State(state): State<AppState>) -> RawJson {
    let ttl = Duration::from_secs(45);
    let bytes = get_or_load_shared_snapshot(
        &state.pool,
        &state.cache.core,
        "rpc:stats.pipeline",
        ttl,
        ttl,
        Duration::from_secs(600),
        |conn| {
            Box::pin(async move {
                let json = sqlx::query_scalar::<_, String>(include_str!("pipeline.sql"))
                    .fetch_one(conn)
                    .await?;
                Ok(Bytes::from(json))
            })
        },
    )
    .await?;
    Ok(json_response_cached(bytes, "no-store"))
}

pub async fn overview_bytes(state: &AppState) -> Result<Bytes, ApiError> {
    const KEY: &str = "rpc:stats.overview:v2";
    get_or_load_shared_snapshot(
        &state.pool,
        &state.cache.core,
        KEY,
        Duration::from_secs(120),
        Duration::from_secs(900),
        Duration::from_secs(600),
        |conn| {
            Box::pin(async move {
                let counts = sqlx::query_as::<_, Counts>(include_str!("overview.sql"))
                    .fetch_one(&mut *conn)
                    .await?;
                let featured_sql = format!(
                    "SELECT * FROM (
                    SELECT DISTINCT ON (f.paper_id)
                        {ITEM_COLUMNS}, {IMPACT_SCORE} AS _rank_score
                    {JOIN}{IMPACT_JOIN}
                    WHERE {PUBLIC_FINDING_FILTER}
                    AND NOT p.is_embargoed
                    AND f.has_visual_proof
                    ORDER BY f.paper_id, _rank_score DESC, f.id DESC
                ) AS featured
                ORDER BY _rank_score DESC, citations DESC, id DESC LIMIT 6"
                );
                let featured_findings = sqlx::query_as::<_, Item>(&featured_sql)
                    .fetch_all(&mut *conn)
                    .await?;
                let recent_sql = format!(
                    "SELECT * FROM (
                    SELECT DISTINCT ON (f.paper_id)
                        {ITEM_COLUMNS}
                    {JOIN}
                    WHERE {PUBLIC_FINDING_FILTER}
                    AND NOT p.is_embargoed
                    AND NOT p.is_retracted
                    AND f.id NOT IN ({HERO_FINDING_IDS_SQL})
                    ORDER BY f.paper_id, f.created_at DESC, f.id DESC
                ) AS recent
                ORDER BY created_at DESC, id DESC LIMIT 12"
                );
                let recent_findings = sqlx::query_as::<_, Item>(&recent_sql)
                    .fetch_all(conn)
                    .await?;
                Ok(Bytes::from(
                    serde_json::to_vec(&Overview {
                        // The homepage and its social image share the same public total
                        // of confirmed critical findings (critical + high in DB, excluding legacy cell lines).
                        confirmed_findings: counts.confirmed_critical + counts.confirmed_high,
                        counts,
                        featured_findings,
                        recent_findings,
                    })
                    .unwrap_or_else(|_| b"{}".to_vec()),
                ))
            })
        },
    )
    .await
}

pub async fn overview(State(state): State<AppState>) -> RawJson {
    Ok(json_response_cached(
        overview_bytes(&state).await?,
        CACHE_CORE_HEADER,
    ))
}

#[derive(Default, Deserialize, Serialize, Clone, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Sort {
    #[default]
    Featured,
    Impact,
    Relevance,
    RealWorldImpact,
    Citations,
    Newest,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Filters {
    page: Option<i64>,
    page_size: Option<i64>,
    q: Option<String>,
    severities: Option<Vec<String>>,
    impact_grades: Option<Vec<String>>,
    include_author_diagnostics: bool,
    only_novel: bool,
    only_with_visuals: bool,
    only_outcome_changing: bool,
    exclude_legacy_cell_lines: Option<bool>,
    venue_tiers: Vec<String>,
    fields: Vec<String>,
    journals: Vec<String>,
    issue_types: Vec<String>,
    min_citations: Option<i32>,
    year_min: Option<i32>,
    year_max: Option<i32>,
    sort: Sort,
}

pub fn severities(input: Option<Vec<String>>, _diagnostics: bool) -> Result<Vec<String>, ApiError> {
    let allowed: &[&str] = &["critical", "high"];
    let mut values = input.unwrap_or_else(|| allowed.iter().map(|s| s.to_string()).collect());
    if values.is_empty() || values.iter().any(|s| !allowed.contains(&s.as_str())) {
        return Err(ApiError::BadRequest("Invalid severity selection"));
    }
    values.sort();
    values.dedup();
    Ok(values)
}

#[derive(Serialize)]
pub struct Page {
    items: Vec<Item>,
    total: i64,
    page: i64,
    page_size: i64,
    total_pages: i64,
}

fn normalize_vec(v: &mut Vec<String>) {
    v.retain(|s| !s.trim().is_empty());
    v.sort();
    v.dedup();
    v.truncate(MAX_FILTER_ITEMS);
}

fn parse_bool(raw: &str) -> Result<bool, ApiError> {
    match raw {
        "1" | "true" | "TRUE" | "True" => Ok(true),
        "0" | "false" | "FALSE" | "False" => Ok(false),
        _ => Err(ApiError::BadRequest("Invalid boolean parameter")),
    }
}

fn normalize_search_query(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    // Extract bare DOI from doi.org links or doi: prefix.
    for prefix in [
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi.org/",
        "dx.doi.org/",
        "doi:",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let start = trimmed.len() - rest.len();
            let candidate = trimmed[start..]
                .split(['?', '#'])
                .next()
                .unwrap_or("")
                .trim()
                .trim_end_matches(['/', '.', ',', ';', ')']);
            if !candidate.is_empty() {
                return candidate.chars().take(MAX_QUERY_CHARS).collect();
            }
        }
    }
    // Extract PMCID from PMC / Audit Science URLs.
    if lower.contains("pmc") && (lower.starts_with("http://") || lower.starts_with("https://")) {
        for segment in trimmed.split(['/', '?', '#']) {
            let seg = segment.trim();
            if seg.len() >= 4
                && seg[..3].eq_ignore_ascii_case("pmc")
                && seg[3..].bytes().all(|b| b.is_ascii_digit())
            {
                return format!("PMC{}", &seg[3..]);
            }
        }
    }
    // Extract numeric PMID from PubMed URLs.
    if lower.contains("pubmed.ncbi.nlm.nih.gov/") {
        for segment in trimmed.split(['/', '?', '#']) {
            let seg = segment.trim();
            if seg.len() >= 6 && seg.bytes().all(|b| b.is_ascii_digit()) {
                return seg.to_owned();
            }
        }
    }
    trimmed.chars().take(MAX_QUERY_CHARS).collect()
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ParsedSearchQuery {
    text: String,
    year_min: Option<i32>,
    year_max: Option<i32>,
}

fn parse_year_value(raw: &str) -> Option<(i32, Option<(u32, u32)>)> {
    let trimmed = raw.trim();
    if trimmed.len() == 4 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let y = trimmed.parse::<i32>().ok()?;
        if (1800..=2200).contains(&y) {
            return Some((y, None));
        }
        return None;
    }
    // Support YYYY-MM or YYYY-MM-DD (or YYYY/MM/DD)
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 7
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && (bytes[4] == b'-' || bytes[4] == b'/')
    {
        let y = trimmed[0..4].parse::<i32>().ok()?;
        if !(1800..=2200).contains(&y) {
            return None;
        }
        let rest = &trimmed[5..];
        let mut parts = rest.split(['-', '/']);
        let m = parts.next()?.parse::<u32>().ok()?;
        if !(1..=12).contains(&m) {
            return None;
        }
        let d = match parts.next() {
            Some(ds) if !ds.is_empty() => {
                let d = ds.parse::<u32>().ok()?;
                if !(1..=31).contains(&d) {
                    return None;
                }
                d
            }
            None => 1,
            _ => return None,
        };
        if parts.next().is_some() {
            return None;
        }
        return Some((y, Some((m, d))));
    }
    None
}

fn parse_date_operator_token(token: &str) -> Option<(Option<i32>, Option<i32>)> {
    // Strip trailing punctuation users might type after a filter token.
    let tok = token.trim_end_matches([',', ';']);
    let lower = tok.to_ascii_lowercase();
    const PREFIXES: &[&str] = &[
        "publicationdate",
        "publication_date",
        "pubdate",
        "pub_date",
        "published",
        "year",
        "date",
    ];
    let rest = PREFIXES
        .iter()
        .find_map(|p| lower.strip_prefix(p).map(|r| &tok[tok.len() - r.len()..]))?;
    if rest.is_empty() {
        return None;
    }
    // Allow optional ':' before a comparator, e.g. publicationDate:<2016 or publicationDate<2016
    let expr = rest.strip_prefix(':').unwrap_or(rest);
    if expr.is_empty() {
        return None;
    }
    if let Some(val) = expr.strip_prefix("<=") {
        let (y, _) = parse_year_value(val)?;
        return Some((None, Some(y)));
    }
    if let Some(val) = expr.strip_prefix('<') {
        let (y, md) = parse_year_value(val)?;
        // Strictly before Jan 1 (or bare year) -> year <= y - 1; mid-year date -> year <= y
        let upper = match md {
            None | Some((1, 1)) => y - 1,
            Some(_) => y,
        };
        return Some((None, Some(upper)));
    }
    if let Some(val) = expr.strip_prefix(">=") {
        let (y, _) = parse_year_value(val)?;
        return Some((Some(y), None));
    }
    if let Some(val) = expr.strip_prefix('>') {
        let (y, md) = parse_year_value(val)?;
        // Strictly after Dec 31 (or bare year) -> year >= y + 1; mid-year date -> year >= y
        let lower_bound = match md {
            None | Some((12, 31)) => y + 1,
            Some(_) => y,
        };
        return Some((Some(lower_bound), None));
    }
    let eq_val = if let Some(v) = expr.strip_prefix('=') {
        v
    } else if rest.starts_with(':') {
        expr
    } else {
        return None;
    };
    // Range syntax: 2005..2015, ..2015, 2005..
    if let Some((a, b)) = eq_val.split_once("..") {
        let lo = if a.is_empty() {
            None
        } else {
            Some(parse_year_value(a)?.0)
        };
        let hi = if b.is_empty() {
            None
        } else {
            Some(parse_year_value(b)?.0)
        };
        if lo.is_none() && hi.is_none() {
            return None;
        }
        return Some((lo, hi));
    }
    // Exact year: publicationDate:2015 or publicationDate=2015
    let (y, _) = parse_year_value(eq_val)?;
    Some((Some(y), Some(y)))
}

fn parse_search_query(raw: &str) -> ParsedSearchQuery {
    let mut out = ParsedSearchQuery::default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return out;
    }
    // Split on whitespace while preserving quoted phrases untouched.
    let mut kept: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let flush = |buf: &mut String, kept: &mut Vec<String>, out: &mut ParsedSearchQuery| {
        if buf.is_empty() {
            return;
        }
        let tok = std::mem::take(buf);
        if !tok.contains('"') {
            if let Some((lo, hi)) = parse_date_operator_token(&tok) {
                if let Some(v) = lo {
                    out.year_min = Some(out.year_min.map_or(v, |prev| prev.max(v)));
                }
                if let Some(v) = hi {
                    out.year_max = Some(out.year_max.map_or(v, |prev| prev.min(v)));
                }
                return;
            }
        }
        kept.push(tok);
    };
    for ch in trimmed.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
            cur.push(ch);
        } else if ch.is_whitespace() && !in_quotes {
            flush(&mut cur, &mut kept, &mut out);
        } else {
            cur.push(ch);
        }
    }
    flush(&mut cur, &mut kept, &mut out);
    out.text = kept.join(" ");
    out
}

fn is_english_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "about"
            | "above"
            | "after"
            | "again"
            | "against"
            | "all"
            | "am"
            | "an"
            | "and"
            | "any"
            | "are"
            | "as"
            | "at"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "by"
            | "can"
            | "did"
            | "do"
            | "does"
            | "doing"
            | "don"
            | "down"
            | "during"
            | "each"
            | "few"
            | "for"
            | "from"
            | "further"
            | "had"
            | "has"
            | "have"
            | "having"
            | "he"
            | "her"
            | "here"
            | "hers"
            | "herself"
            | "him"
            | "himself"
            | "his"
            | "how"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "itself"
            | "just"
            | "me"
            | "more"
            | "most"
            | "my"
            | "myself"
            | "no"
            | "nor"
            | "not"
            | "now"
            | "of"
            | "off"
            | "on"
            | "once"
            | "only"
            | "or"
            | "other"
            | "our"
            | "ours"
            | "ourselves"
            | "out"
            | "over"
            | "own"
            | "s"
            | "same"
            | "she"
            | "should"
            | "so"
            | "some"
            | "such"
            | "t"
            | "than"
            | "that"
            | "the"
            | "their"
            | "theirs"
            | "them"
            | "themselves"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "to"
            | "too"
            | "under"
            | "until"
            | "up"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "who"
            | "whom"
            | "why"
            | "will"
            | "with"
            | "you"
            | "your"
            | "yours"
            | "yourself"
            | "yourselves"
    )
}

fn has_websearch_operators(q: &str) -> bool {
    q.contains('"') || q.contains(" OR ") || q.contains(" -") || q.starts_with('-')
}

fn is_identifier_query(q: &str) -> bool {
    let lower = q.to_ascii_lowercase();
    if lower.starts_with("10.")
        || (lower.starts_with("pmc")
            && lower.len() >= 4
            && lower[3..].bytes().all(|b| b.is_ascii_digit()))
        || (q.len() >= 5 && q.bytes().all(|b| b.is_ascii_digit()))
    {
        return true;
    }
    if !q.contains(' ') {
        if q.contains('/') && q.bytes().any(|b| b.is_ascii_digit()) {
            return true;
        }
        if q.bytes().filter(|b| b.is_ascii_digit()).count() >= 5
            && q.bytes().any(|b| matches!(b, b'-' | b'.' | b'_'))
        {
            return true;
        }
    }
    false
}

fn has_non_ascii_word_char(q: &str) -> bool {
    q.chars().any(|c| !c.is_ascii() && c.is_alphanumeric())
}

fn has_english_content_lexemes(q: &str) -> bool {
    q.split(|c: char| !c.is_alphanumeric()).any(|tok| {
        if tok.is_empty() {
            return false;
        }
        if tok.chars().any(|c| !c.is_ascii()) {
            return true;
        }
        let lower = tok.to_ascii_lowercase();
        lower.len() >= 2 && !is_english_stopword(&lower)
    })
}

fn build_prefix_tsquery(q: &str) -> Option<String> {
    if has_websearch_operators(q) || is_identifier_query(q) || has_non_ascii_word_char(q) {
        return None;
    }
    let tokens: Vec<String> = q
        .split(|c: char| !c.is_ascii_alphanumeric())
        .map(|tok| tok.to_ascii_lowercase())
        .filter(|tok| {
            (tok.len() >= 2 && !is_english_stopword(tok))
                || (tok.len() == 1 && tok.bytes().all(|b| b.is_ascii_digit()))
        })
        .take(6)
        .map(|tok| format!("{tok}:*"))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" & "))
    }
}

fn build_simple_prefix_tsquery(q: &str) -> Option<String> {
    if has_websearch_operators(q) || is_identifier_query(q) || has_non_ascii_word_char(q) {
        return None;
    }
    let raw_tokens: Vec<String> = q
        .split(|c: char| !c.is_ascii_alphanumeric())
        .map(|tok| tok.to_ascii_lowercase())
        .filter(|tok| tok.len() >= 2 || (tok.len() == 1 && tok.bytes().all(|b| b.is_ascii_digit())))
        .take(6)
        .collect();
    if raw_tokens.is_empty()
        || !raw_tokens
            .iter()
            .any(|tok| tok.len() >= 2 && !is_english_stopword(tok))
    {
        return None;
    }
    Some(
        raw_tokens
            .into_iter()
            .map(|tok| format!("{tok}:*"))
            .collect::<Vec<_>>()
            .join(" & "),
    )
}

fn is_searchable_text(q: &str) -> bool {
    is_identifier_query(q)
        || has_english_content_lexemes(q)
        || build_prefix_tsquery(q).is_some()
        || build_simple_prefix_tsquery(q).is_some()
}

fn append_search_hits_cte<'a>(query: &mut QueryBuilder<'a, Postgres>, q: &str) {
    query.push("search_hits AS (");
    if is_identifier_query(q) {
        let literal = q.replace('!', "!!").replace('%', "!%").replace('_', "!_");
        let pattern = format!("%{literal}%");
        query
            .push(
                "SELECT fp.finding_id AS id FROM papers lp \
                JOIN finding_papers fp ON fp.paper_id = lp.pmcid WHERE NOT lp.is_embargoed \
                AND papers_search_text(lp.pmcid, lp.title, lp.doi, lp.pmid, lp.journal_canonical, lp.field_canonical, lp.authors) ILIKE ",
            )
            .push_bind(pattern)
            .push(" ESCAPE '!')");
        return;
    }

    let mut branches = 0usize;
    let en_prefix = build_prefix_tsquery(q);
    let simple_prefix = build_simple_prefix_tsquery(q);

    if let Some(ref pq) = en_prefix {
        query
            .push("SELECT f.id FROM findings f WHERE ")
            .push(PUBLIC_FINDING_FILTER)
            .push(" AND f.full_search_tsv @@ to_tsquery('english', ")
            .push_bind(pq.clone())
            .push(")");
        branches += 1;
    } else if has_english_content_lexemes(q) {
        query
            .push("SELECT f.id FROM findings f WHERE ")
            .push(PUBLIC_FINDING_FILTER)
            .push(" AND f.full_search_tsv @@ websearch_to_tsquery('english', ")
            .push_bind(q.to_owned())
            .push(")");
        branches += 1;
    }

    if let Some(ref spq) = simple_prefix {
        if branches > 0 {
            query.push(" UNION ");
        }
        query
            .push(
                "SELECT fp.finding_id AS id FROM papers lp \
                JOIN finding_papers fp ON fp.paper_id = lp.pmcid WHERE NOT lp.is_embargoed \
                AND lp.search_tsv @@ to_tsquery('simple', ",
            )
            .push_bind(spq.clone())
            .push(")");
        branches += 1;
    }
    if let Some(ref pq) = en_prefix {
        if branches > 0 {
            query.push(" UNION ");
        }
        query
            .push(
                "SELECT fp.finding_id AS id FROM papers lp \
                JOIN finding_papers fp ON fp.paper_id = lp.pmcid WHERE NOT lp.is_embargoed \
                AND lp.search_tsv @@ to_tsquery('english', ",
            )
            .push_bind(pq.clone())
            .push(")");
        branches += 1;
    } else if has_english_content_lexemes(q) {
        if branches > 0 {
            query.push(" UNION ");
        }
        query
            .push(
                "SELECT fp.finding_id AS id FROM papers lp \
                JOIN finding_papers fp ON fp.paper_id = lp.pmcid WHERE NOT lp.is_embargoed \
                AND (lp.search_tsv @@ websearch_to_tsquery('english', ",
            )
            .push_bind(q.to_owned())
            .push(") OR lp.search_tsv @@ websearch_to_tsquery('simple', ")
            .push_bind(q.to_owned())
            .push("))");
        branches += 1;
    }

    if branches == 0 {
        query.push("SELECT NULL::bigint AS id WHERE FALSE");
    }
    query.push(")");
}

impl Filters {
    fn normalize(&mut self) {
        if let Some(q) = self.q.take() {
            let normalized = normalize_search_query(&q);
            if !normalized.is_empty() {
                self.q = Some(normalized);
            }
        }
        if let Some(grades) = self.impact_grades.as_mut() {
            normalize_vec(grades);
            if grades.is_empty() {
                self.impact_grades = None;
            }
        }
        normalize_vec(&mut self.venue_tiers);
        normalize_vec(&mut self.fields);
        normalize_vec(&mut self.journals);
        normalize_vec(&mut self.issue_types);
    }

    fn has_search(&self) -> bool {
        self.q.as_deref().is_some_and(|q| !q.trim().is_empty())
    }

    fn is_default(&self, levels: &[String], page: i64, page_size: i64) -> bool {
        page == 1
            && page_size == 20
            && levels == ["critical", "high"]
            && !self.include_author_diagnostics
            && !self.only_novel
            && !self.only_with_visuals
            && !self.only_outcome_changing
            && self.exclude_legacy_cell_lines.unwrap_or(true)
            && self.q.is_none()
            && self.impact_grades.is_none()
            && self.venue_tiers.is_empty()
            && self.fields.is_empty()
            && self.journals.is_empty()
            && self.issue_types.is_empty()
            && self.min_citations.is_none()
            && self.year_min.is_none()
            && self.year_max.is_none()
            && self.sort == Sort::Featured
    }

    pub fn from_raw_query(raw: Option<&str>) -> Result<Self, ApiError> {
        let mut f = Filters::default();
        let Some(raw) = raw else {
            return Ok(f);
        };
        let mut severities_acc: Vec<String> = Vec::new();
        let mut grades_acc: Vec<String> = Vec::new();
        for (k, v) in form_urlencoded::parse(raw.as_bytes()) {
            let v_str = v.into_owned();
            if v_str.is_empty() {
                continue;
            }
            match k.as_ref() {
                "page" => {
                    f.page = Some(
                        v_str
                            .parse::<i64>()
                            .map_err(|_| ApiError::BadRequest("Invalid page"))?,
                    );
                }
                "page_size" => {
                    f.page_size = Some(
                        v_str
                            .parse::<i64>()
                            .map_err(|_| ApiError::BadRequest("Invalid page_size"))?,
                    );
                }
                "q" => f.q = Some(v_str),
                "sort" => {
                    f.sort = match v_str.as_str() {
                        "featured" => Sort::Featured,
                        "impact" => Sort::Impact,
                        "relevance" => Sort::Relevance,
                        "real_world_impact" => Sort::RealWorldImpact,
                        "citations" => Sort::Citations,
                        "newest" => Sort::Newest,
                        _ => return Err(ApiError::BadRequest("Invalid sort")),
                    };
                }
                "include_author_diagnostics" => f.include_author_diagnostics = parse_bool(&v_str)?,
                "only_novel" => f.only_novel = parse_bool(&v_str)?,
                "only_with_visuals" => f.only_with_visuals = parse_bool(&v_str)?,
                "only_outcome_changing" => f.only_outcome_changing = parse_bool(&v_str)?,
                "exclude_legacy_cell_lines" => {
                    f.exclude_legacy_cell_lines = Some(parse_bool(&v_str)?)
                }
                "min_citations" => {
                    f.min_citations = Some(
                        v_str
                            .parse::<i32>()
                            .map_err(|_| ApiError::BadRequest("Invalid min_citations"))?,
                    );
                }
                "year_min" => {
                    f.year_min = Some(
                        v_str
                            .parse::<i32>()
                            .map_err(|_| ApiError::BadRequest("Invalid year_min"))?,
                    );
                }
                "year_max" => {
                    f.year_max = Some(
                        v_str
                            .parse::<i32>()
                            .map_err(|_| ApiError::BadRequest("Invalid year_max"))?,
                    );
                }
                "severities" => severities_acc.push(v_str),
                "impact_grades" => grades_acc.push(v_str),
                "venue_tiers" => f.venue_tiers.push(v_str),
                "fields" => f.fields.push(v_str),
                "journals" => f.journals.push(v_str),
                "issue_types" => f.issue_types.push(v_str),
                _ => return Err(ApiError::BadRequest("Unknown filter parameter")),
            }
        }
        if !severities_acc.is_empty() {
            f.severities = Some(severities_acc);
        }
        if !grades_acc.is_empty() {
            f.impact_grades = Some(grades_acc);
        }
        Ok(f)
    }

    fn pagination(&self) -> (i64, i64, i64) {
        let page = self.page.unwrap_or(1).clamp(1, MAX_PAGE);
        let size = self.page_size.unwrap_or(20).clamp(1, 100);
        (page, size, (page - 1).saturating_mul(size))
    }

    fn count_query<'a>(&'a self, levels: &'a [String]) -> QueryBuilder<'a, Postgres> {
        let parsed = parse_search_query(self.q.as_deref().unwrap_or_default());
        let q = parsed.text;
        let mut query = QueryBuilder::new(String::new());
        if !q.is_empty() {
            query.push("WITH ");
            append_search_hits_cte(&mut query, &q);
            query.push(
                " SELECT count(DISTINCT f.paper_id) FROM search_hits sh \
                JOIN findings f ON f.id = sh.id JOIN papers p ON f.paper_id = p.pmcid",
            );
        } else {
            query
                .push("SELECT count(DISTINCT f.paper_id)")
                .push(JOIN);
        }
        self.append_base_where(&mut query, levels);
        query
    }

    fn append_base_where<'a>(
        &'a self,
        query: &mut QueryBuilder<'a, Postgres>,
        levels: &'a [String],
    ) {
        query
            .push(" WHERE f.effective_verdict = 'confirmed' AND f.effective_severity = ANY(")
            .push_bind(levels)
            .push(")");
        query.push(" AND f.issue_type <> 'legacy_cell_line' AND NOT f.is_embargoed AND NOT p.is_embargoed AND f.has_explainer");
        if self.only_novel {
            query.push(" AND p.is_novel_discovery");
        }
        if self.only_with_visuals {
            query.push(" AND f.has_visual_proof");
        }
        if self.only_outcome_changing {
            query.push(" AND f.conclusion_impact = 'changes_or_invalidates_outcome'");
        }
        if let Some(n) = self.min_citations {
            query.push(" AND p.citations >= ").push_bind(n);
        }
        for (column, values) in [
            (
                "p.impact_grade",
                self.impact_grades.as_deref().unwrap_or_default(),
            ),
            ("p.venue_tier", &self.venue_tiers),
            ("p.field_canonical", &self.fields),
            ("p.journal_canonical", &self.journals),
            ("f.issue_type", &self.issue_types),
        ] {
            if !values.is_empty() {
                query
                    .push(" AND ")
                    .push(column)
                    .push(" = ANY(")
                    .push_bind(values)
                    .push(")");
            }
        }
        let parsed = parse_search_query(self.q.as_deref().unwrap_or_default());
        let eff_year_min = match (self.year_min, parsed.year_min) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        let eff_year_max = match (self.year_max, parsed.year_max) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(y) = eff_year_min {
            query.push(" AND p.year >= ").push_bind(y);
        }
        if let Some(y) = eff_year_max {
            query.push(" AND p.year <= ").push_bind(y);
        }
    }

    fn list_query<'a>(
        &'a self,
        levels: &'a [String],
        page_size: i64,
        offset: i64,
    ) -> QueryBuilder<'a, Postgres> {
        let parsed = parse_search_query(self.q.as_deref().unwrap_or_default());
        let q = parsed.text;
        let has_q = !q.is_empty();
        let use_relevance = self.sort == Sort::Relevance && has_q;
        let mut query = QueryBuilder::new("WITH ");
        if has_q {
            append_search_hits_cte(&mut query, &q);
            query.push(", ");
        }
        query.push(format!(
            "deduped AS (SELECT DISTINCT ON (f.paper_id) \
            f.id, f.paper_id, p.citations, f.created_at, \
            {EFFECTIVE_IMPACT} AS effective_impact, {IMPACT_SCORE} AS _rank_score, \
            ({FEATURED_SCORE} + {IMPACT_SCORE}) AS _featured_score"
        ));
        if use_relevance {
            let literal = q.replace('!', "!!").replace('%', "!%").replace('_', "!_");
            let pattern = format!("%{literal}%");
            query
                .push(", (CASE WHEN lower(f.paper_id) = lower(")
                .push_bind(q.clone())
                .push(") OR lower(COALESCE(p.doi, '')) = lower(")
                .push_bind(q.clone())
                .push(") OR lower(COALESCE(p.pmid, '')) = lower(")
                .push_bind(q.clone())
                .push(") THEN 120.0 WHEN f.paper_id ILIKE ")
                .push_bind(pattern.clone())
                .push(" ESCAPE '!' OR COALESCE(p.doi, '') ILIKE ")
                .push_bind(pattern.clone())
                .push(" ESCAPE '!' OR COALESCE(p.pmid, '') ILIKE ")
                .push_bind(pattern.clone())
                .push(" ESCAPE '!' THEN 80.0 ELSE 0.0 END")
                .push(" + CASE WHEN COALESCE(f.lay_title, f.title) ILIKE ")
                .push_bind(pattern.clone())
                .push(" ESCAPE '!' THEN 35.0 ELSE 0.0 END")
                .push(" + CASE WHEN p.title ILIKE ")
                .push_bind(pattern.clone())
                .push(" ESCAPE '!' THEN 30.0 ELSE 0.0 END")
                .push(" + CASE WHEN p.journal_canonical ILIKE ")
                .push_bind(pattern)
                .push(" ESCAPE '!' THEN 22.0 ELSE 0.0 END");
            if let Some(en_prefix) = build_prefix_tsquery(&q) {
                query
                    .push(" + ts_rank(f.full_search_tsv, to_tsquery('english', ")
                    .push_bind(en_prefix)
                    .push(")) * 25.0");
            } else if has_english_content_lexemes(&q) && !is_identifier_query(&q) {
                query
                    .push(" + ts_rank(f.full_search_tsv, websearch_to_tsquery('english', ")
                    .push_bind(q.clone())
                    .push(")) * 25.0");
            }
            query.push(") AS _search_rank");
        }
        if has_q {
            query.push(
                " FROM search_hits sh JOIN findings f ON f.id = sh.id \
                JOIN papers p ON f.paper_id = p.pmcid",
            );
        } else {
            query.push(JOIN);
        }
        query.push(IMPACT_JOIN);
        self.append_base_where(&mut query, levels);
        match self.sort {
            Sort::Featured => {
                query.push(" ORDER BY f.paper_id, _featured_score DESC, f.id DESC");
            }
            Sort::Newest => {
                query.push(" ORDER BY f.paper_id, f.created_at DESC, f.id DESC");
            }
            Sort::Relevance if use_relevance => {
                query.push(" ORDER BY f.paper_id, _search_rank DESC, _rank_score DESC, f.id DESC");
            }
            _ => {
                query.push(" ORDER BY f.paper_id, _rank_score DESC, f.id DESC");
            }
        }
        let outer_order = match self.sort {
            Sort::Featured => " ORDER BY _featured_score DESC, citations DESC, id DESC",
            Sort::Impact => " ORDER BY _rank_score DESC, citations DESC, id DESC",
            Sort::Relevance if use_relevance => {
                " ORDER BY _search_rank DESC, _rank_score DESC, citations DESC, id DESC"
            }
            Sort::Relevance => " ORDER BY _rank_score DESC, citations DESC, id DESC",
            Sort::RealWorldImpact => {
                " ORDER BY effective_impact DESC, _rank_score DESC, citations DESC, id DESC"
            }
            Sort::Citations => " ORDER BY citations DESC, _rank_score DESC, id DESC",
            Sort::Newest => " ORDER BY created_at DESC, id DESC",
        };
        query
            .push("), paged AS (SELECT id, count(*) OVER () AS _total_count, row_number() OVER (")
            .push(outer_order)
            .push(") AS _row_order FROM deduped")
            .push(outer_order)
            .push(" LIMIT ")
            .push_bind(page_size)
            .push(" OFFSET ")
            .push_bind(offset)
            .push(format!(
                ") SELECT {ITEM_COLUMNS}, paged._total_count FROM paged \
                JOIN findings f ON f.id = paged.id JOIN papers p ON f.paper_id = p.pmcid \
                ORDER BY paged._row_order"
            ));
        query
    }
}

async fn execute_list_query(
    pool: &PgPool,
    filters: &Filters,
    levels: &[String],
    page: i64,
    page_size: i64,
    offset: i64,
) -> Result<Bytes, ApiError> {
    let mut items_q = filters.list_query(levels, page_size, offset);
    let paged: Vec<PagedItem> = items_q.build_query_as().fetch_all(pool).await?;
    let total = if let Some(first) = paged.first() {
        first._total_count
    } else if offset == 0 {
        0
    } else {
        let mut count_q = filters.count_query(levels);
        count_q.build_query_scalar().fetch_one(pool).await?
    };
    let items: Vec<Item> = paged.into_iter().map(|row| row.item).collect();
    Ok(Bytes::from(
        serde_json::to_vec(&Page {
            items,
            total,
            page,
            page_size,
            total_pages: total / page_size + i64::from(total % page_size != 0),
        })
        .unwrap_or_else(|_| b"{}".to_vec()),
    ))
}

pub async fn list_bytes(
    state: &AppState,
    mut filters: Filters,
    client_ip: Option<&str>,
) -> Result<Bytes, ApiError> {
    filters.normalize();
    let levels = severities(
        filters.severities.take(),
        filters.include_author_diagnostics,
    )?;
    let (page, page_size, offset) = filters.pagination();

    if filters.is_default(&levels, page, page_size) {
        const DEFAULT_KEY: &str = "rpc:findings.list:default";
        let pool = state.pool.clone();
        return get_or_load_swr(
            &state.cache.core,
            DEFAULT_KEY,
            Duration::from_secs(60),
            Duration::from_secs(900),
            move || async move {
                execute_list_query(&pool, &filters, &levels, page, page_size, offset).await
            },
        )
        .await;
    }

    let parsed_q = parse_search_query(filters.q.as_deref().unwrap_or_default());
    if !parsed_q.text.is_empty() && !is_searchable_text(&parsed_q.text) {
        return Ok(Bytes::from(
            serde_json::to_vec(&Page {
                items: Vec::new(),
                total: 0,
                page,
                page_size,
                total_pages: 0,
            })
            .unwrap_or_else(|_| b"{}".to_vec()),
        ));
    }

    let q_lower = filters
        .q
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let mut key_filters = Filters {
        q: if q_lower.is_empty() {
            None
        } else {
            Some(q_lower)
        },
        ..filters
    };
    let cache_key = format!(
        "rpc:findings.list:v5:{}:{}:{}:{}:{}",
        page,
        page_size,
        levels.join(","),
        serde_json::to_string(&key_filters).unwrap_or_default(),
        key_filters.exclude_legacy_cell_lines.unwrap_or(true)
    );
    let cached_state = state.cache.queries.get_state(&cache_key);
    if let Some(CacheHit::Fresh(hit)) = cached_state {
        return Ok(hit);
    }

    if cached_state.is_none() && key_filters.has_search() {
        if let Some(ip) = client_ip {
            if let Err(retry) = state.expensive_limiter.check(ip, 1.0) {
                return Err(ApiError::RateLimited(retry));
            }
        }
    }

    let pool = state.pool.clone();
    let search_sem = if key_filters.has_search() {
        Some(state.search_query_sem.clone())
    } else {
        None
    };
    let (soft_ttl, hard_ttl) = if key_filters.has_search() {
        (Duration::from_secs(180), Duration::from_secs(600))
    } else {
        (Duration::from_secs(90), Duration::from_secs(300))
    };
    key_filters.page = Some(page);
    key_filters.page_size = Some(page_size);
    get_or_load_swr(
        &state.cache.queries,
        &cache_key,
        soft_ttl,
        hard_ttl,
        move || async move {
            let _permit = match search_sem {
                Some(sem) => Some(
                    tokio::time::timeout(Duration::from_secs(3), sem.acquire_owned())
                        .await
                        .map_err(|_| ApiError::Busy)?
                        .map_err(|_| ApiError::Busy)?,
                ),
                None => None,
            };
            execute_list_query(&pool, &key_filters, &levels, page, page_size, offset).await
        },
    )
    .await
}

pub async fn default_list_bytes(state: &AppState) -> Result<Bytes, ApiError> {
    list_bytes(state, Filters::default(), None).await
}

pub async fn list(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(filters): Json<Filters>,
) -> RawJson {
    let ip = extract_client_ip(&headers, state.trusted_proxy_hops);
    let is_search = filters.has_search();
    let bytes = list_bytes(&state, filters, Some(&ip)).await?;
    Ok(json_response_cached(
        bytes,
        if is_search {
            CACHE_SEARCH_HEADER
        } else {
            CACHE_LIST_HEADER
        },
    ))
}

pub async fn list_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    RawQuery(raw): RawQuery,
) -> RawJson {
    let filters = Filters::from_raw_query(raw.as_deref())?;
    let ip = extract_client_ip(&headers, state.trusted_proxy_hops);
    let is_search = filters.has_search();
    let bytes = list_bytes(&state, filters, Some(&ip)).await?;
    Ok(json_response_cached(
        bytes,
        if is_search {
            CACHE_SEARCH_HEADER
        } else {
            CACHE_LIST_HEADER
        },
    ))
}

#[derive(Serialize, FromRow)]
struct Paper {
    #[serde(flatten)]
    #[sqlx(flatten)]
    summary: PaperSummary,
    authors: Value,
    journal_raw: String,
    gcs_prefix: Option<String>,
    pubpeer_checked_at: Option<DateTime<Utc>>,
    notice_details: Value,
    status: String,
    notes: Option<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
}

#[derive(Serialize, FromRow)]
struct LinkedPaper {
    #[serde(flatten)]
    #[sqlx(flatten)]
    summary: PaperSummary,
    authors: Value,
    notice_details: Value,
    role: String,
    figure_ref: String,
    #[sqlx(rename = "link_notes")]
    notes: String,
}

#[derive(Serialize, FromRow)]
struct Finding {
    #[serde(flatten)]
    #[sqlx(flatten)]
    item: Item,
    auditor_agent: String,
    category_raw: String,
    initial_severity: String,
    initial_confidence: Option<f64>,
    evidence_json: Value,
    verification_script: Option<String>,
    verification_output: Option<String>,
    verification_sha256: Option<String>,
    cross_model_verified: bool,
    vlm_visual_verified: bool,
    updated_at: DateTime<Utc>,
}

#[derive(Serialize, FromRow)]
struct Review {
    id: i64,
    finding_id: i64,
    reviewer_agent: String,
    reviewer_model: String,
    verdict: String,
    final_severity: String,
    rationale: String,
    counter_checks_json: Value,
    created_at: DateTime<Utc>,
}

#[derive(Deserialize)]
pub struct FindingId {
    id: i64,
}
#[derive(Deserialize)]
pub struct PaperId {
    pmcid: String,
}

#[derive(Serialize)]
pub struct Detail {
    finding: Finding,
    paper: Paper,
    linked_papers: Vec<LinkedPaper>,
    reviews: Vec<Review>,
    sibling_findings: Vec<Item>,
}

pub fn is_valid_pmcid(pmcid: &str) -> bool {
    !pmcid.is_empty()
        && pmcid.len() <= 32
        && pmcid
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

async fn parent(pool: &PgPool, pmcid: &str) -> Result<Paper, sqlx::Error> {
    sqlx::query_as("SELECT * FROM papers WHERE pmcid = $1 AND NOT is_embargoed")
        .bind(pmcid)
        .fetch_one(pool)
        .await
}

async fn related(
    pool: &PgPool,
    pmcid: &str,
    except: Option<i64>,
) -> Result<Vec<Item>, sqlx::Error> {
    sqlx::query_as(&format!(
        "SELECT {ITEM_COLUMNS}{JOIN}{IMPACT_JOIN}
         WHERE EXISTS (SELECT 1 FROM finding_papers fp
                       WHERE fp.finding_id = f.id AND fp.paper_id = $1)
           AND f.id IS DISTINCT FROM $2
           AND {PUBLIC_FINDING_FILTER}
           AND NOT p.is_embargoed{IMPACT}"
    ))
    .bind(pmcid)
    .bind(except)
    .fetch_all(pool)
    .await
}

pub async fn detail_bytes(state: &AppState, id: i64) -> Result<Bytes, ApiError> {
    if id <= 0 {
        return Err(ApiError::Database(sqlx::Error::RowNotFound));
    }
    let cache_key = format!("rpc:findings.get:{id}");
    if state.cache.negative.contains(&cache_key) {
        return Err(ApiError::Database(sqlx::Error::RowNotFound));
    }
    let pool = state.pool.clone();
    let neg = state.cache.negative.clone();
    let neg_key = cache_key.clone();
    get_or_load_swr(
        &state.cache.entities,
        &cache_key,
        Duration::from_secs(180),
        Duration::from_secs(900),
        move || async move {
            let finding_res: Result<Finding, sqlx::Error> = sqlx::query_as(&format!(
                "SELECT {ITEM_COLUMNS}, f.auditor_agent, f.category_raw, f.initial_severity,
                f.initial_confidence, f.evidence_json, f.verification_script, f.verification_output,
                f.verification_sha256, f.cross_model_verified, f.vlm_visual_verified, f.updated_at{JOIN}
                WHERE f.id = $1 AND {PUBLIC_FINDING_FILTER} AND NOT p.is_embargoed"
            ))
            .bind(id)
            .fetch_one(&pool)
            .await;
            let finding = match finding_res {
                Ok(f) => f,
                Err(sqlx::Error::RowNotFound) => {
                    neg.insert(neg_key, Duration::from_secs(60));
                    return Err(ApiError::Database(sqlx::Error::RowNotFound));
                }
                Err(e) => return Err(ApiError::Database(e)),
            };
            let pmcid = finding.item.finding.paper_id.clone();
            let (paper, linked_papers, sibling_findings, reviews) = tokio::try_join!(
                parent(&pool, &pmcid),
                sqlx::query_as::<_, LinkedPaper>(
                    "SELECT p.*, fp.role, fp.figure_ref, fp.notes AS link_notes
                     FROM finding_papers fp JOIN papers p ON p.pmcid = fp.paper_id
                     WHERE fp.finding_id = $1 AND NOT p.is_embargoed
                     ORDER BY (fp.role = 'primary') DESC, p.impact_score DESC NULLS LAST,
                              p.year DESC NULLS LAST, fp.paper_id"
                )
                .bind(id)
                .fetch_all(&pool),
                related(&pool, &pmcid, Some(id)),
                sqlx::query_as::<_, Review>(
                    "SELECT * FROM reviews WHERE finding_id = $1 ORDER BY created_at, id"
                )
                .bind(id)
                .fetch_all(&pool),
            )?;
            Ok(Bytes::from(
                serde_json::to_vec(&Detail {
                    finding,
                    paper,
                    linked_papers,
                    reviews,
                    sibling_findings,
                })
                .unwrap_or_else(|_| b"{}".to_vec()),
            ))
        },
    )
    .await
}

pub async fn detail(
    State(state): State<AppState>,
    Json(FindingId { id }): Json<FindingId>,
) -> RawJson {
    Ok(json_response_cached(
        detail_bytes(&state, id).await?,
        CACHE_CORE_HEADER,
    ))
}

pub async fn detail_get(State(state): State<AppState>, RawQuery(raw): RawQuery) -> RawJson {
    let mut id: Option<i64> = None;
    if let Some(raw) = raw {
        for (k, v) in form_urlencoded::parse(raw.as_bytes()) {
            if k == "id" {
                id = Some(
                    v.parse::<i64>()
                        .map_err(|_| ApiError::BadRequest("Invalid id"))?,
                );
            }
        }
    }
    let id = id.ok_or(ApiError::BadRequest("Missing id"))?;
    Ok(json_response_cached(
        detail_bytes(&state, id).await?,
        CACHE_CORE_HEADER,
    ))
}

#[derive(Serialize)]
pub struct Dossier {
    paper: Paper,
    headline_findings: Vec<Item>,
    author_diagnostics: Vec<Item>,
    inconsequential_findings: Vec<Item>,
}

pub async fn paper_bytes(state: &AppState, pmcid: &str) -> Result<Bytes, ApiError> {
    if !is_valid_pmcid(pmcid) {
        return Err(ApiError::Database(sqlx::Error::RowNotFound));
    }
    let cache_key = format!("rpc:papers.get:{pmcid}");
    if state.cache.negative.contains(&cache_key) {
        return Err(ApiError::Database(sqlx::Error::RowNotFound));
    }
    let pool = state.pool.clone();
    let neg = state.cache.negative.clone();
    let neg_key = cache_key.clone();
    let pmcid_owned = pmcid.to_owned();
    get_or_load_swr(
        &state.cache.entities,
        &cache_key,
        Duration::from_secs(180),
        Duration::from_secs(900),
        move || async move {
            let res = tokio::try_join!(
                parent(&pool, &pmcid_owned),
                related(&pool, &pmcid_owned, None),
            );
            let (paper, all_related) = match res {
                Ok((paper, all_related)) if !all_related.is_empty() => (paper, all_related),
                Ok(_) | Err(sqlx::Error::RowNotFound) => {
                    neg.insert(neg_key, Duration::from_secs(60));
                    return Err(ApiError::Database(sqlx::Error::RowNotFound));
                }
                Err(e) => return Err(ApiError::Database(e)),
            };
            let (headline_findings, remaining): (Vec<_>, Vec<_>) = all_related
                .into_iter()
                .partition(|i| {
                    matches!(i.finding.effective_severity.as_str(), "critical" | "high")
                });
            let (author_diagnostics, inconsequential_findings) = remaining
                .into_iter()
                .partition(|i| {
                    matches!(i.finding.effective_severity.as_str(), "medium" | "low")
                });
            Ok(Bytes::from(
                serde_json::to_vec(&Dossier {
                    paper,
                    headline_findings,
                    author_diagnostics,
                    inconsequential_findings,
                })
                .unwrap_or_else(|_| b"{}".to_vec()),
            ))
        },
    )
    .await
}

pub async fn paper(
    State(state): State<AppState>,
    Json(PaperId { pmcid }): Json<PaperId>,
) -> RawJson {
    Ok(json_response_cached(
        paper_bytes(&state, &pmcid).await?,
        CACHE_DETAIL_HEADER,
    ))
}

pub async fn paper_get(State(state): State<AppState>, RawQuery(raw): RawQuery) -> RawJson {
    let mut pmcid: Option<String> = None;
    if let Some(raw) = raw {
        for (k, v) in form_urlencoded::parse(raw.as_bytes()) {
            if k == "pmcid" {
                pmcid = Some(v.into_owned());
            }
        }
    }
    let pmcid = pmcid
        .filter(|s| !s.is_empty())
        .ok_or(ApiError::BadRequest("Missing pmcid"))?;
    Ok(json_response_cached(
        paper_bytes(&state, &pmcid).await?,
        CACHE_DETAIL_HEADER,
    ))
}

#[derive(Serialize, FromRow)]
struct RelatedItem {
    #[sqlx(flatten)]
    #[serde(flatten)]
    item: Item,
    match_reason: String,
}

#[derive(Serialize)]
struct RelatedResponse {
    items: Vec<RelatedItem>,
}

#[derive(FromRow)]
struct RelatedSeed {
    paper_id: String,
    issue_type: String,
    field_canonical: String,
    journal_canonical: String,
}

pub async fn related_findings_bytes(state: &AppState, id: i64) -> Result<Bytes, ApiError> {
    if id <= 0 {
        return Err(ApiError::Database(sqlx::Error::RowNotFound));
    }
    let cache_key = format!("rpc:findings.related:{id}");
    if state.cache.negative.contains(&cache_key) {
        return Err(ApiError::Database(sqlx::Error::RowNotFound));
    }
    let pool = state.pool.clone();
    let neg = state.cache.negative.clone();
    let neg_key = cache_key.clone();
    get_or_load_swr(
        &state.cache.entities,
        &cache_key,
        Duration::from_secs(900),
        Duration::from_secs(3600),
        move || async move {
            let seed_res: Result<RelatedSeed, sqlx::Error> = sqlx::query_as(&format!(
                "SELECT f.paper_id, f.issue_type, p.field_canonical, p.journal_canonical{JOIN}
                 WHERE f.id = $1 AND {PUBLIC_FINDING_FILTER} AND NOT p.is_embargoed"
            ))
            .bind(id)
            .fetch_one(&pool)
            .await;
            let seed = match seed_res {
                Ok(s) => s,
                Err(sqlx::Error::RowNotFound) => {
                    neg.insert(neg_key, Duration::from_secs(60));
                    return Err(ApiError::Database(sqlx::Error::RowNotFound));
                }
                Err(e) => return Err(ApiError::Database(e)),
            };
            let build_related_sql = |prefilter: bool| {
                let extra_where = if prefilter {
                    " AND (f.issue_type = $2 OR (p.field_canonical = $3 AND $3 NOT IN ('', 'other')) OR (p.journal_canonical = $4 AND $4 <> ''))"
                } else {
                    ""
                };
                format!(
                    "WITH ranked AS MATERIALIZED (
                    SELECT * FROM (
                        SELECT DISTINCT ON (f.paper_id)
                            f.id,
                            CASE
                                WHEN f.issue_type = $2 AND p.field_canonical = $3 AND $3 NOT IN ('', 'other') THEN 'same_issue_and_field'
                                WHEN f.issue_type = $2 THEN 'same_issue'
                                WHEN p.field_canonical = $3 AND $3 NOT IN ('', 'other') THEN 'same_field'
                                WHEN p.journal_canonical = $4 AND $4 <> '' THEN 'same_journal'
                                ELSE 'high_impact'
                            END AS match_reason,
                            (
                                CASE WHEN f.issue_type = $2 THEN 42.0 ELSE 0.0 END
                                + CASE WHEN p.field_canonical = $3 AND $3 NOT IN ('', 'other') THEN 32.0 ELSE 0.0 END
                                + CASE WHEN p.journal_canonical = $4 AND $4 <> '' THEN 20.0 ELSE 0.0 END
                                + CASE
                                    WHEN f.has_visual_proof OR NOT f.has_catalog_explainer THEN 14.0
                                    WHEN f.has_explainer_spec THEN 14.0
                                    ELSE 0.0
                                  END
                                + CASE WHEN f.conclusion_impact = 'changes_or_invalidates_outcome' THEN 8.0 ELSE 0.0 END
                                + ({IMPACT_SCORE}) * 0.20
                                + (abs(hashtext(f.id::text || ':' || $1::text)) % 1000) * 0.004
                            ) AS _rel_score,
                            {IMPACT_SCORE} AS _rank_score
                        {JOIN}{IMPACT_JOIN}
                        WHERE {PUBLIC_FINDING_FILTER}
                          AND NOT p.is_embargoed
                          AND f.paper_id <> $5{extra_where}
                          AND NOT EXISTS (
                              SELECT 1 FROM finding_papers fp
                              WHERE fp.finding_id = $1 AND fp.paper_id = f.paper_id
                          )
                        ORDER BY f.paper_id, _rel_score DESC, _rank_score DESC, f.id DESC
                    ) AS candidates
                    ORDER BY _rel_score DESC, _rank_score DESC, id DESC
                    LIMIT 18
                 )
                 SELECT {ITEM_COLUMNS}, ranked.match_reason
                 {JOIN} JOIN ranked ON ranked.id = f.id
                 ORDER BY ranked._rel_score DESC, ranked._rank_score DESC, ranked.id DESC"
                )
            };
            let mut items: Vec<RelatedItem> = sqlx::query_as(&build_related_sql(true))
                .bind(id)
                .bind(&seed.issue_type)
                .bind(&seed.field_canonical)
                .bind(&seed.journal_canonical)
                .bind(&seed.paper_id)
                .fetch_all(&pool)
                .await?;
            if items.len() < 18 {
                items = sqlx::query_as(&build_related_sql(false))
                    .bind(id)
                    .bind(&seed.issue_type)
                    .bind(&seed.field_canonical)
                    .bind(&seed.journal_canonical)
                    .bind(&seed.paper_id)
                    .fetch_all(&pool)
                    .await?;
            }
            Ok(Bytes::from(
                serde_json::to_vec(&RelatedResponse { items })
                    .unwrap_or_else(|_| b"{}".to_vec()),
            ))
        },
    )
    .await
}

pub async fn related_findings(
    State(state): State<AppState>,
    Json(FindingId { id }): Json<FindingId>,
) -> RawJson {
    Ok(json_response_cached(
        related_findings_bytes(&state, id).await?,
        CACHE_CORE_HEADER,
    ))
}

pub async fn related_findings_get(
    State(state): State<AppState>,
    RawQuery(raw): RawQuery,
) -> RawJson {
    let mut id: Option<i64> = None;
    if let Some(raw) = raw {
        for (k, v) in form_urlencoded::parse(raw.as_bytes()) {
            if k == "id" {
                id = Some(
                    v.parse::<i64>()
                        .map_err(|_| ApiError::BadRequest("Invalid id"))?,
                );
            }
        }
    }
    let id = id.ok_or(ApiError::BadRequest("Missing id"))?;
    Ok(json_response_cached(
        related_findings_bytes(&state, id).await?,
        CACHE_CORE_HEADER,
    ))
}

#[derive(Serialize, FromRow)]
struct PoolEntry {
    id: i64,
    paper_id: String,
    issue_type: String,
    effective_severity: String,
    has_explainer_spec: bool,
    has_visual_proof: bool,
    has_image_compare: bool,
    outcome_changing: bool,
    is_eligible_for_scene: bool,
}

#[derive(Serialize)]
struct PoolResponse {
    items: Vec<PoolEntry>,
}

pub async fn pool_bytes(state: &AppState) -> Result<Bytes, ApiError> {
    const KEY: &str = "rpc:findings.pool";
    get_or_load_shared_snapshot(
        &state.pool,
        &state.cache.core,
        KEY,
        Duration::from_secs(300),
        Duration::from_secs(1800),
        Duration::from_secs(600),
        |conn| Box::pin(async move {
            let sql = format!(
                "SELECT id, paper_id, issue_type, effective_severity,
                        has_explainer_spec, has_visual_proof,
                        has_image_compare,
                        outcome_changing, is_eligible_for_scene
                 FROM (
                     SELECT DISTINCT ON (f.paper_id)
                         f.id,
                         f.paper_id,
                         f.issue_type,
                         f.effective_severity,
                         CASE WHEN NOT f.has_catalog_explainer AND NOT f.has_visual_proof THEN TRUE
                              ELSE f.has_explainer_spec
                         END AS has_explainer_spec,
                         f.has_visual_proof,
                         f.has_image_compare,
                         (f.conclusion_impact = 'changes_or_invalidates_outcome') AS outcome_changing,
                         (
                             NOT p.is_retracted
                             AND NOT p.has_expression_of_concern
                         ) AS is_eligible_for_scene,
                         {IMPACT_SCORE} AS _rank_score
                     {JOIN}{IMPACT_JOIN}
                     WHERE {PUBLIC_FINDING_FILTER}
                       AND NOT p.is_embargoed
                     ORDER BY
                         f.paper_id,
                         has_explainer_spec DESC,
                         _rank_score DESC,
                         f.id DESC
                 ) AS pool
                 ORDER BY _rank_score DESC, id DESC"
            );
            let items: Vec<PoolEntry> = sqlx::query_as(&sql).fetch_all(conn).await?;
            Ok(Bytes::from(
                serde_json::to_vec(&PoolResponse { items }).unwrap_or_else(|_| b"{}".to_vec()),
            ))
        }),
    )
    .await
}

pub async fn pool(State(state): State<AppState>) -> RawJson {
    Ok(json_response_cached(
        pool_bytes(&state).await?,
        CACHE_CORE_HEADER,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn page_limits_and_defaults() {
        let request: Filters = serde_json::from_str("{}").unwrap();
        assert_eq!(request.pagination(), (1, 20, 0));
        assert_eq!(severities(None, false).unwrap(), ["critical", "high"]);
        assert!(severities(Some(vec!["low".into()]), false).is_err());
        assert!(severities(Some(vec!["medium".into()]), true).is_err());
        assert!(severities(Some(vec!["low".into()]), true).is_err());
        assert!(PUBLIC_FINDING_FILTER.contains("effective_verdict = 'confirmed'"));
        assert!(PUBLIC_FINDING_FILTER.contains("effective_severity IN ('critical', 'high')"));
        assert!(PUBLIC_FINDING_FILTER.contains("issue_type <> 'legacy_cell_line'"));
        assert!(PUBLIC_FINDING_FILTER.contains("NOT f.is_embargoed"));
        assert!(PUBLIC_FINDING_FILTER.contains("f.has_explainer"));
        let levels = vec!["critical".to_string(), "high".to_string()];
        let list_sql = request.list_query(&levels, 20, 0).into_sql();
        assert!(list_sql.contains("NOT f.is_embargoed"));
        assert!(list_sql.contains("NOT p.is_embargoed"));
        assert!(list_sql.contains("f.has_explainer"));
        let count_sql = request.count_query(&levels).into_sql();
        assert!(count_sql.contains("NOT f.is_embargoed"));
        assert!(count_sql.contains("NOT p.is_embargoed"));
        assert!(count_sql.contains("f.has_explainer"));
        // Verify static SQL endpoints exclude both embargoed and private rows,
        // and gate public counts/facets on explainer readiness.
        assert!(include_str!("overview.sql").contains("NOT is_private"));
        assert!(include_str!("overview.sql").contains("NOT is_embargoed"));
        assert!(include_str!("overview.sql").contains("has_explainer"));
        assert!(include_str!("pipeline.sql").contains("NOT is_private"));
        assert!(include_str!("pipeline.sql").contains("NOT is_embargoed"));
        assert!(include_str!("scorecard.sql").contains("NOT is_private"));
        assert!(include_str!("scorecard.sql").contains("NOT sh.is_private"));
        assert!(include_str!("scorecard.sql").contains("NOT f.is_embargoed"));
        assert!(include_str!("concentration.sql").contains("NOT is_embargoed"));
        assert!(include_str!("concentration.sql").contains("has_explainer"));
        assert!(include_str!("options.sql").contains("NOT f.is_embargoed"));
        assert!(include_str!("options.sql").contains("f.has_explainer"));
        let request: Filters =
            serde_json::from_value(json!({"page":3,"page_size":500})).unwrap();
        assert_eq!(request.pagination(), (3, 100, 200));
        let deep: Filters = serde_json::from_value(json!({"page":999999})).unwrap();
        assert_eq!(deep.pagination().0, MAX_PAGE);
        let response = Page {
            items: vec![],
            total: 0,
            page: 1,
            page_size: 20,
            total_pages: 0,
        };
        assert_eq!(
            serde_json::to_value(response).unwrap(),
            json!({"items":[],"total":0,"page":1,"page_size":20,"total_pages":0})
        );
    }

    #[test]
    fn parses_get_query_parameters_including_commas() {
        let f = Filters::from_raw_query(Some(
            "page=2&sort=citations&impact_grades=S&impact_grades=A&journals=Nature%2C+Medicine&only_with_visuals=1&q=myeloma",
        ))
        .unwrap();
        assert_eq!(f.page, Some(2));
        assert!(matches!(f.sort, Sort::Citations));
        assert_eq!(f.impact_grades.unwrap(), vec!["S", "A"]);
        assert_eq!(f.journals, vec!["Nature, Medicine"]);
        assert!(f.only_with_visuals);
        assert_eq!(f.q.as_deref(), Some("myeloma"));
    }

    #[test]
    fn grade_filter_applies_to_both_queries() {
        let filters: Filters =
            serde_json::from_value(json!({"impact_grades":["S","A"], "sort":"real_world_impact"}))
                .unwrap();
        assert!(matches!(filters.sort, Sort::RealWorldImpact));
        let levels = severities(None, false).unwrap();
        let count_sql = filters.count_query(&levels);
        let list_sql = filters.list_query(&levels, 20, 0);
        for sql in [count_sql.sql(), list_sql.sql()] {
            assert!(sql.contains("p.impact_grade = ANY($2)"));
        }
        assert!(
            !Filters::default()
                .count_query(&levels)
                .sql()
                .contains("p.impact_grade = ANY")
        );
        assert!(
            !Filters::default()
                .list_query(&levels, 20, 0)
                .sql()
                .contains("p.impact_grade = ANY")
        );
    }

    #[test]
    fn untrusted_values_are_bound() {
        let filters: Filters = serde_json::from_value(
            json!({"q":"';DROP TABLE papers","journals":["unsafe"], "only_novel":true}),
        )
        .unwrap();
        let levels = severities(None, false).unwrap();
        let query = filters.list_query(&levels, 20, 0);
        let sql = query.sql();
        assert!(
            sql.contains("search_hits AS")
                && sql.contains("full_search_tsv")
                && sql.contains("lp.search_tsv")
                && sql.contains("legacy_cell_line")
                && sql.contains("AND p.is_novel_discovery")
        );
        assert!(sql.contains("JOIN finding_papers fp"));
        assert!(!sql.contains("DROP") && !sql.contains("unsafe"));
    }

    #[test]
    fn list_deduplicates_one_finding_per_paper_and_ranks_by_composite_score() {
        let filters = Filters::default();
        let levels = severities(None, false).unwrap();
        let count_sql = filters.count_query(&levels);
        assert!(count_sql.sql().contains("count(DISTINCT f.paper_id)"));
        let list_sql = filters.list_query(&levels, 20, 0);
        let sql = list_sql.sql();
        assert!(sql.contains("SELECT DISTINCT ON (f.paper_id)"));
        assert!(sql.contains("count(*) OVER () AS _total_count"));
        assert!(sql.contains("MAX(lp.impact_score)"));
        assert!(sql.contains("linked.max_linked_impact"));
        assert!(sql.contains("changes_or_invalidates_outcome"));
        assert!(sql.contains("synthetic_or_prng_data"));
        assert!(sql.contains("ORDER BY _featured_score DESC, citations DESC, id DESC"));
        let impact_filters = Filters {
            sort: Sort::Impact,
            ..Filters::default()
        };
        assert!(
            impact_filters
                .list_query(&levels, 20, 0)
                .sql()
                .contains("ORDER BY _rank_score DESC, citations DESC, id DESC")
        );
        let limit_pos = sql.find("LIMIT ").unwrap();
        let evidence_pos = sql.find("f.evidence_json").unwrap();
        assert!(evidence_pos > limit_pos);
    }

    #[test]
    fn normalizes_pasted_urls_and_builds_safe_prefix_tsquery() {
        assert_eq!(
            normalize_search_query("https://doi.org/10.1038/s41467-025-56566-w?ref=foo"),
            "10.1038/s41467-025-56566-w"
        );
        assert_eq!(
            normalize_search_query("doi:10.1126/science.abc1234."),
            "10.1126/science.abc1234"
        );
        assert_eq!(
            normalize_search_query("https://pmc.ncbi.nlm.nih.gov/articles/PMC11775347/"),
            "PMC11775347"
        );
        assert_eq!(
            normalize_search_query("https://pubmed.ncbi.nlm.nih.gov/30305731/"),
            "30305731"
        );
        assert_eq!(
            build_prefix_tsquery("myelo tumor"),
            Some("myelo:* & tumor:*".to_string())
        );
        assert_eq!(
            build_prefix_tsquery("in vivo"),
            Some("vivo:*".to_string())
        );
        assert_eq!(
            build_simple_prefix_tsquery("Wei He"),
            Some("wei:* & he:*".to_string())
        );
        assert_eq!(build_prefix_tsquery("the"), None);
        assert_eq!(build_simple_prefix_tsquery("the"), None);
        assert_eq!(build_prefix_tsquery("\"exact phrase\""), None);
        assert_eq!(build_prefix_tsquery("10.1038/s41467"), None);
        assert_eq!(build_prefix_tsquery("PMC11775347"), None);
        assert_eq!(build_prefix_tsquery("30305731"), None);
    }

    #[test]
    fn relevance_sort_scores_search_matches() {
        let mut filters = Filters::from_raw_query(Some("q=alzheimer&sort=relevance")).unwrap();
        filters.normalize();
        let levels = severities(None, false).unwrap();
        let query = filters.list_query(&levels, 10, 0);
        let sql = query.sql();
        assert!(sql.contains("_search_rank"));
        assert!(sql.contains("ts_rank("));
        assert!(sql.contains("full_search_tsv"));
        assert!(sql.contains("lp.search_tsv"));
        assert!(!sql.contains("finding_search_text("));
        assert!(!sql.contains("<% lp.title"));
        assert!(!sql.contains("word_similarity("));
        assert!(sql.contains("ORDER BY _search_rank DESC, _rank_score DESC"));

        let mut doi = Filters::from_raw_query(Some("q=10.1038/s41467-023-43768-0&sort=relevance")).unwrap();
        doi.normalize();
        let doi_sql = doi.list_query(&levels, 10, 0);
        assert!(doi_sql.sql().contains("papers_search_text("));
        assert!(!doi_sql.sql().contains("websearch_to_tsquery"));

        let mut short = Filters::from_raw_query(Some("q=To&sort=relevance")).unwrap();
        short.normalize();
        let short_sql = short.list_query(&levels, 10, 0);
        assert!(!short_sql.sql().contains("finding_search_text("));
        assert!(!short_sql.sql().contains("websearch_to_tsquery"));
        assert!(!short_sql.sql().contains("<% lp.title"));
        assert!(!short_sql.sql().contains("word_similarity("));
    }

    #[test]
    fn parses_publication_date_and_year_search_operators() {
        assert_eq!(
            parse_search_query("publicationDate<2016 parkinson"),
            ParsedSearchQuery {
                text: "parkinson".to_string(),
                year_min: None,
                year_max: Some(2015),
            }
        );
        assert_eq!(
            parse_search_query("parkinson publicationDate<=2015 year>=2008"),
            ParsedSearchQuery {
                text: "parkinson".to_string(),
                year_min: Some(2008),
                year_max: Some(2015),
            }
        );
        assert_eq!(
            parse_search_query("publicationDate:2010..2015 \"alpha-synuclein\""),
            ParsedSearchQuery {
                text: "\"alpha-synuclein\"".to_string(),
                year_min: Some(2010),
                year_max: Some(2015),
            }
        );
        assert_eq!(
            parse_search_query("publicationDate:<2016-01-01"),
            ParsedSearchQuery {
                text: String::new(),
                year_min: None,
                year_max: Some(2015),
            }
        );
        assert_eq!(
            parse_search_query("pub_date=2014 synuclein"),
            ParsedSearchQuery {
                text: "synuclein".to_string(),
                year_min: Some(2014),
                year_max: Some(2014),
            }
        );
        // Quoted operators stay literal text
        assert_eq!(
            parse_search_query("\"publicationDate<2016\" parkinson"),
            ParsedSearchQuery {
                text: "\"publicationDate<2016\" parkinson".to_string(),
                year_min: None,
                year_max: None,
            }
        );

        let mut filters =
            Filters::from_raw_query(Some("q=publicationDate%3C2016+parkinson&sort=relevance"))
                .unwrap();
        filters.normalize();
        let levels = severities(None, false).unwrap();
        let list_sql = filters.list_query(&levels, 20, 0);
        let sql = list_sql.sql();
        assert!(sql.contains("AND p.year <= "));
        assert!(sql.contains("to_tsquery('english', "));
        assert!(sql.contains("_search_rank"));

        let mut date_only =
            Filters::from_raw_query(Some("q=publicationDate%3C2016&sort=relevance")).unwrap();
        date_only.normalize();
        let date_sql = date_only.list_query(&levels, 20, 0);
        assert!(date_sql.sql().contains("AND p.year <= "));
        assert!(!date_sql.sql().contains("to_tsquery("));
        assert!(!date_sql.sql().contains("websearch_to_tsquery"));
        assert!(!date_sql.sql().contains("_search_rank"));
    }
}
