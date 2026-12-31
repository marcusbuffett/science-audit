use crate::{
    ApiError, AppState, json_response_cached, og,
    ratelimit::extract_client_ip,
};
use axum::{
    Json,
    extract::{Path, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{FromRow, PgPool};
use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};
use tower_http::services::ServeDir;

pub const MAX_BATCH_DOIS: usize = 100;
const MAX_DOI_LEN: usize = 256;

const API_DOI_CACHE_CONTROL: &str =
    "public, max-age=120, s-maxage=600, stale-while-revalidate=3600";
const REDIRECT_CACHE_CONTROL: &str =
    "public, max-age=300, s-maxage=600, stale-while-revalidate=3600";

const PUBLIC_DOI_FINDING_SQL: &str = "
    SELECT
        fp.paper_id AS matched_paper_id,
        f.id,
        f.effective_severity,
        f.conclusion_impact,
        f.issue_type,
        f.category_canonical,
        f.title,
        f.summary,
        f.lay_title,
        f.lay_summary,
        f.lay_what_happened,
        f.lay_why_it_matters,
        f.has_visual_proof,
        f.cross_model_verified,
        f.created_at,
        f.updated_at,
        COALESCE(
            NULLIF(f.evidence_json #>> '{reader_brief,zenodo_doi}', ''),
            NULLIF(f.evidence_json ->> 'audit_zenodo_doi', ''),
            NULLIF(f.evidence_json ->> 'zenodo_doi', '')
        ) AS zenodo_doi
    FROM finding_papers fp
    JOIN findings f ON f.id = fp.finding_id
    JOIN papers p ON p.pmcid = f.paper_id
    JOIN papers mp ON mp.pmcid = fp.paper_id
    WHERE fp.paper_id = ANY($1)
      AND f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT COALESCE(f.is_embargoed, false)
      AND NOT COALESCE(p.is_embargoed, false)
      AND NOT COALESCE(mp.is_embargoed, false)
      AND f.has_explainer
    ORDER BY (f.effective_severity = 'critical') DESC, f.has_visual_proof DESC, f.id DESC
";

const PAPERS_BY_DOI_SQL: &str = "
    SELECT
        p.pmcid,
        p.pmid,
        p.doi,
        p.title,
        p.authors,
        p.journal_canonical,
        p.venue_tier,
        p.field_canonical,
        p.year,
        p.citations,
        p.impact_grade,
        p.impact_score,
        p.is_retracted,
        p.has_correction,
        p.has_expression_of_concern,
        p.is_on_pubpeer,
        p.pubpeer_url,
        p.status,
        p.updated_at,
        (
            COALESCE(p.is_embargoed, false)
            OR EXISTS (
                SELECT 1 FROM grade_s_candidates g
                WHERE g.pmcid = p.pmcid AND COALESCE(g.is_private, false)
            )
        ) AS is_blocked
    FROM papers p
    WHERE lower(p.doi) = ANY($1)
";

const CANDIDATES_BY_DOI_SQL: &str = "
    SELECT
        g.pmcid,
        g.pmid,
        g.doi,
        g.title,
        g.journal,
        g.year,
        g.citations,
        g.scan_status,
        g.scanned_at,
        COALESCE(g.is_private, false) AS is_private
    FROM grade_s_candidates g
    WHERE lower(g.doi) = ANY($1)
";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DoiStatus {
    AuditedWithFindings,
    AuditedClean,
    NotAudited,
    InvalidDoi,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoiPaperMetadata {
    pub pmcid: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pmid: Option<String>,
    pub doi: String,
    pub title: String,
    pub authors: Vec<String>,
    pub journal: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub venue_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub year: Option<i32>,
    pub citations: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub impact_grade: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub impact_score: Option<f64>,
    pub is_retracted: bool,
    pub has_correction: bool,
    pub has_expression_of_concern: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_on_pubpeer: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pubpeer_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scanned_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoiPublicFinding {
    pub id: i64,
    pub severity: String,
    pub outcome_impact: String,
    pub modality: String,
    pub category: String,
    pub headline: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub what_happened: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why_it_matters: Option<String>,
    pub has_visual_proof: bool,
    pub cross_model_verified: bool,
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zenodo_doi: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoiLookupResponse {
    pub doi: String,
    pub status: DoiStatus,
    pub audited: bool,
    pub audit_url: String,
    pub doi_url: String,
    pub paper: Option<DoiPaperMetadata>,
    pub public_finding_count: usize,
    pub findings: Vec<DoiPublicFinding>,
}

#[derive(Debug, Deserialize)]
pub struct BatchDoiRequest {
    pub dois: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchDoiItem {
    pub query: String,
    pub doi: Option<String>,
    pub status: DoiStatus,
    pub audited: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audit_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doi_url: Option<String>,
    pub paper: Option<DoiPaperMetadata>,
    pub public_finding_count: usize,
    pub findings: Vec<DoiPublicFinding>,
}

#[derive(Debug, Serialize)]
pub struct BatchDoiResponse {
    pub count: usize,
    pub results: Vec<BatchDoiItem>,
}

#[derive(FromRow)]
struct PaperDoiRow {
    pmcid: String,
    pmid: Option<String>,
    doi: Option<String>,
    title: String,
    authors: Value,
    journal_canonical: String,
    venue_tier: String,
    field_canonical: String,
    year: Option<i32>,
    citations: i32,
    impact_grade: Option<String>,
    impact_score: Option<f64>,
    is_retracted: bool,
    has_correction: bool,
    has_expression_of_concern: bool,
    is_on_pubpeer: Option<bool>,
    pubpeer_url: Option<String>,
    status: String,
    updated_at: DateTime<Utc>,
    is_blocked: bool,
}

#[derive(FromRow)]
struct CandidateDoiRow {
    pmcid: String,
    pmid: Option<String>,
    doi: Option<String>,
    title: String,
    journal: String,
    year: Option<i32>,
    citations: i32,
    scan_status: String,
    scanned_at: Option<DateTime<Utc>>,
    is_private: bool,
}

#[derive(FromRow)]
struct FindingDoiRow {
    matched_paper_id: String,
    id: i64,
    effective_severity: String,
    conclusion_impact: String,
    issue_type: String,
    category_canonical: String,
    title: String,
    summary: String,
    lay_title: Option<String>,
    lay_summary: Option<String>,
    lay_what_happened: Option<String>,
    lay_why_it_matters: Option<String>,
    has_visual_proof: Option<bool>,
    cross_model_verified: bool,
    created_at: DateTime<Utc>,
    #[allow(dead_code)]
    updated_at: DateTime<Utc>,
    zenodo_doi: Option<String>,
}

/// RFC 3986 percent-decoding that preserves literal `+` (which is valid inside DOIs).
fn percent_decode_path(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_val(bytes[i + 1])?;
            let lo = hex_val(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Normalize and validate a DOI string (bare, URL-prefixed, `doi:`-prefixed, or percent-encoded).
/// Returns the canonical lowercased DOI (`10.<4-9 digits>/<suffix>`) if valid.
pub fn normalize_doi(raw: &str) -> Option<String> {
    let decoded = if raw.contains('%') {
        percent_decode_path(raw)?
    } else {
        raw.to_owned()
    };
    let mut s = decoded.trim().trim_start_matches('/');
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    let mut stripped_url = false;
    for prefix in [
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "https://audit.science/doi/",
        "https://audit.science/",
        "doi.org/",
        "dx.doi.org/",
        "doi:",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let start = s.len() - rest.len();
            s = s[start..].trim();
            if prefix.starts_with("http") || prefix.ends_with("doi.org/") {
                stripped_url = true;
            }
            break;
        }
    }
    if stripped_url {
        s = s.split(['?', '#']).next().unwrap_or("").trim();
    }
    s = s.trim_end_matches('/');
    if s.is_empty() || s.len() > MAX_DOI_LEN {
        return None;
    }
    if s.chars().any(|c| c.is_whitespace() || c.is_control() || c == '?' || c == '#') {
        return None;
    }
    let rest = s.strip_prefix("10.")?;
    let (registrant, suffix) = rest.split_once('/')?;
    if !(4..=9).contains(&registrant.len()) || !registrant.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if suffix.is_empty() || suffix.starts_with('/') {
        return None;
    }
    Some(s.to_ascii_lowercase())
}

/// Fast path check for top-level `/{*doi}` routing (matches `^/10\.\d{4,9}/.+`).
pub fn extract_top_level_doi(uri_path: &str) -> Option<String> {
    let trimmed = uri_path.strip_prefix('/').unwrap_or(uri_path);
    if !trimmed.starts_with("10.") {
        return None;
    }
    normalize_doi(trimmed)
}

pub fn extract_author_names(authors: &Value) -> Vec<String> {
    let Some(arr) = authors.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|entry| {
            if let Some(s) = entry.as_str() {
                let t = s.trim();
                if !t.is_empty() {
                    return Some(t.to_owned());
                }
            } else if let Some(obj) = entry.as_object() {
                if let Some(name) = obj.get("name").and_then(Value::as_str).map(str::trim) {
                    if !name.is_empty() {
                        return Some(name.to_owned());
                    }
                }
                let given = obj.get("given").and_then(Value::as_str).map(str::trim).unwrap_or("");
                let family = obj.get("family").and_then(Value::as_str).map(str::trim).unwrap_or("");
                let joined = [given, family]
                    .into_iter()
                    .filter(|p| !p.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                if !joined.is_empty() {
                    return Some(joined);
                }
            }
            None
        })
        .collect()
}

fn not_audited_response(base_url: &str, doi: &str) -> DoiLookupResponse {
    let doi_url = format!("{base_url}/{doi}");
    DoiLookupResponse {
        doi: doi.to_owned(),
        status: DoiStatus::NotAudited,
        audited: false,
        audit_url: doi_url.clone(),
        doi_url,
        paper: None,
        public_finding_count: 0,
        findings: Vec::new(),
    }
}

fn is_candidate_audited(scan_status: &str) -> bool {
    matches!(scan_status, "scanned_clean" | "flagged" | "skipped_audited")
}

fn is_paper_audited(status: &str) -> bool {
    !matches!(status, "queued" | "pending" | "failed")
}

pub async fn resolve_dois_from_db(
    pool: &PgPool,
    base_url: &str,
    normalized_dois: &[String],
) -> Result<HashMap<String, DoiLookupResponse>, ApiError> {
    if normalized_dois.is_empty() {
        return Ok(HashMap::new());
    }
    let mut unique: Vec<String> = normalized_dois.to_vec();
    unique.sort();
    unique.dedup();

    let (paper_rows, cand_rows) = tokio::try_join!(
        sqlx::query_as::<_, PaperDoiRow>(PAPERS_BY_DOI_SQL)
            .bind(&unique)
            .fetch_all(pool),
        sqlx::query_as::<_, CandidateDoiRow>(CANDIDATES_BY_DOI_SQL)
            .bind(&unique)
            .fetch_all(pool),
    )?;

    // Fail-closed embargo & privacy wall: if ANY row for a DOI is embargoed or private,
    // treat the entire DOI identically to "not_audited".
    let mut blocked_dois: HashSet<String> = HashSet::new();
    let mut papers_by_doi: HashMap<String, Vec<PaperDoiRow>> = HashMap::new();
    for row in paper_rows {
        let Some(key) = row.doi.as_deref().map(|d| d.trim().to_ascii_lowercase()) else {
            continue;
        };
        if row.is_blocked {
            blocked_dois.insert(key);
            continue;
        }
        papers_by_doi.entry(key).or_default().push(row);
    }

    let mut cands_by_doi: HashMap<String, Vec<CandidateDoiRow>> = HashMap::new();
    for row in cand_rows {
        let Some(key) = row.doi.as_deref().map(|d| d.trim().to_ascii_lowercase()) else {
            continue;
        };
        if row.is_private {
            blocked_dois.insert(key);
            continue;
        }
        cands_by_doi.entry(key).or_default().push(row);
    }

    // Collect candidate pmcids for non-blocked papers so we can fetch public confirmed findings in 1 query.
    let mut pmcids: Vec<String> = Vec::new();
    for (doi_key, rows) in &papers_by_doi {
        if blocked_dois.contains(doi_key) {
            continue;
        }
        for r in rows {
            pmcids.push(r.pmcid.clone());
        }
    }
    pmcids.sort();
    pmcids.dedup();

    let mut findings_by_pmcid: HashMap<String, Vec<DoiPublicFinding>> = HashMap::new();
    if !pmcids.is_empty() {
        let finding_rows: Vec<FindingDoiRow> = sqlx::query_as(PUBLIC_DOI_FINDING_SQL)
            .bind(&pmcids)
            .fetch_all(pool)
            .await?;
        for f in finding_rows {
            let headline = f
                .lay_title
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&f.title)
                .to_owned();
            let summary = f
                .lay_summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&f.summary)
                .to_owned();
            let entry = DoiPublicFinding {
                id: f.id,
                severity: f.effective_severity,
                outcome_impact: f.conclusion_impact,
                modality: f.issue_type,
                category: f.category_canonical,
                headline,
                summary,
                what_happened: f.lay_what_happened.filter(|s| !s.trim().is_empty()),
                why_it_matters: f.lay_why_it_matters.filter(|s| !s.trim().is_empty()),
                has_visual_proof: f.has_visual_proof.unwrap_or(false),
                cross_model_verified: f.cross_model_verified,
                url: format!("{base_url}/finding/{}", f.id),
                zenodo_doi: f.zenodo_doi.filter(|s| !s.trim().is_empty()),
                created_at: f.created_at,
            };
            findings_by_pmcid
                .entry(f.matched_paper_id)
                .or_default()
                .push(entry);
        }
    }

    let mut results = HashMap::with_capacity(unique.len());
    for doi_key in unique {
        if blocked_dois.contains(&doi_key) {
            results.insert(doi_key.clone(), not_audited_response(base_url, &doi_key));
            continue;
        }

        if let Some(mut p_rows) = papers_by_doi.remove(&doi_key) {
            // Prefer a paper row that has confirmed public findings, then PMC IDs, then citations.
            p_rows.sort_by(|a, b| {
                let a_n = findings_by_pmcid.get(&a.pmcid).map_or(0, Vec::len);
                let b_n = findings_by_pmcid.get(&b.pmcid).map_or(0, Vec::len);
                b_n.cmp(&a_n)
                    .then_with(|| b.pmcid.starts_with("PMC").cmp(&a.pmcid.starts_with("PMC")))
                    .then_with(|| b.citations.cmp(&a.citations))
            });

            // Merge deduplicated findings across matching paper rows for this DOI.
            let mut seen_finding_ids: HashSet<i64> = HashSet::new();
            let mut merged_findings: Vec<DoiPublicFinding> = Vec::new();
            for row in &p_rows {
                if let Some(fs) = findings_by_pmcid.get(&row.pmcid) {
                    for f in fs {
                        if seen_finding_ids.insert(f.id) {
                            merged_findings.push(f.clone());
                        }
                    }
                }
            }

            let best = &p_rows[0];
            let scanned_at = cands_by_doi
                .get(&doi_key)
                .and_then(|cs| cs.iter().filter_map(|c| c.scanned_at).max())
                .or(Some(best.updated_at));
            let display_doi = best
                .doi
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&doi_key)
                .to_owned();
            let doi_url = format!("{base_url}/{display_doi}");
            let meta = DoiPaperMetadata {
                pmcid: best.pmcid.clone(),
                pmid: best.pmid.clone().filter(|s| !s.is_empty()),
                doi: display_doi.clone(),
                title: best.title.clone(),
                authors: extract_author_names(&best.authors),
                journal: best.journal_canonical.clone(),
                venue_tier: Some(best.venue_tier.clone()).filter(|s| !s.is_empty()),
                field: Some(best.field_canonical.clone()).filter(|s| !s.is_empty()),
                year: best.year,
                citations: best.citations,
                impact_grade: best.impact_grade.clone(),
                impact_score: best.impact_score,
                is_retracted: best.is_retracted,
                has_correction: best.has_correction,
                has_expression_of_concern: best.has_expression_of_concern,
                is_on_pubpeer: best.is_on_pubpeer,
                pubpeer_url: best.pubpeer_url.clone().filter(|s| !s.is_empty()),
                scanned_at,
            };

            if !merged_findings.is_empty() {
                let count = merged_findings.len();
                results.insert(
                    doi_key,
                    DoiLookupResponse {
                        doi: display_doi,
                        status: DoiStatus::AuditedWithFindings,
                        audited: true,
                        audit_url: format!("{base_url}/paper/{}", best.pmcid),
                        doi_url,
                        paper: Some(meta),
                        public_finding_count: count,
                        findings: merged_findings,
                    },
                );
                continue;
            }

            let cand_audited = cands_by_doi
                .get(&doi_key)
                .is_some_and(|cs| cs.iter().any(|c| is_candidate_audited(&c.scan_status)));
            if is_paper_audited(&best.status) || cand_audited {
                results.insert(
                    doi_key,
                    DoiLookupResponse {
                        doi: display_doi,
                        status: DoiStatus::AuditedClean,
                        audited: true,
                        audit_url: doi_url.clone(),
                        doi_url,
                        paper: Some(meta),
                        public_finding_count: 0,
                        findings: Vec::new(),
                    },
                );
                continue;
            }
        }

        if let Some(c_rows) = cands_by_doi.remove(&doi_key) {
            if let Some(best) = c_rows
                .into_iter()
                .filter(|c| is_candidate_audited(&c.scan_status))
                .max_by(|a, b| {
                    a.scanned_at
                        .cmp(&b.scanned_at)
                        .then_with(|| a.citations.cmp(&b.citations))
                })
            {
                let display_doi = best
                    .doi
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&doi_key)
                    .to_owned();
                let doi_url = format!("{base_url}/{display_doi}");
                let journal = science_audit_core::canonicalize_journal(&best.journal);
                let meta = DoiPaperMetadata {
                    pmcid: best.pmcid,
                    pmid: best.pmid.filter(|s| !s.is_empty()),
                    doi: display_doi.clone(),
                    title: best.title,
                    authors: Vec::new(),
                    journal,
                    venue_tier: None,
                    field: None,
                    year: best.year,
                    citations: best.citations,
                    impact_grade: None,
                    impact_score: None,
                    is_retracted: false,
                    has_correction: false,
                    has_expression_of_concern: false,
                    is_on_pubpeer: None,
                    pubpeer_url: None,
                    scanned_at: best.scanned_at,
                };
                results.insert(
                    doi_key,
                    DoiLookupResponse {
                        doi: display_doi,
                        status: DoiStatus::AuditedClean,
                        audited: true,
                        audit_url: doi_url.clone(),
                        doi_url,
                        paper: Some(meta),
                        public_finding_count: 0,
                        findings: Vec::new(),
                    },
                );
                continue;
            }
        }

        results.insert(doi_key.clone(), not_audited_response(base_url, &doi_key));
    }

    Ok(results)
}

pub async fn lookup_doi_bytes(
    state: &AppState,
    normalized_doi: &str,
) -> Result<Bytes, ApiError> {
    let cache_key = format!("api:v1:doi:{normalized_doi}");
    let pool = state.pool.clone();
    let base_url = state.base_url.clone();
    let doi_owned = normalized_doi.to_owned();
    crate::cache::get_or_load_swr(
        &state.cache.entities,
        &cache_key,
        Duration::from_secs(180),
        Duration::from_secs(900),
        move || async move {
            let mut map =
                resolve_dois_from_db(&pool, &base_url, std::slice::from_ref(&doi_owned)).await?;
            let resp = map
                .remove(&doi_owned)
                .unwrap_or_else(|| not_audited_response(&base_url, &doi_owned));
            Ok(Bytes::from(
                serde_json::to_vec(&resp).unwrap_or_else(|_| b"{}".to_vec()),
            ))
        },
    )
    .await
}

/// `GET /api/v1/doi/{*doi}` — free, zero-key public DOI lookup.
pub async fn api_get_doi(
    State(state): State<AppState>,
    Path(raw_doi): Path<String>,
) -> Result<Response, ApiError> {
    let normalized = normalize_doi(&raw_doi)
        .ok_or(ApiError::BadRequest("Invalid DOI format. Expected e.g. 10.1038/s41586-022-04754-6."))?;
    let bytes = lookup_doi_bytes(&state, &normalized).await?;
    Ok(json_response_cached(bytes, API_DOI_CACHE_CONTROL))
}

/// `POST /api/v1/dois` — free, zero-key batch DOI lookup (up to 100 DOIs per request).
pub async fn api_batch_dois(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<BatchDoiRequest>,
) -> Result<Response, ApiError> {
    if req.dois.is_empty() {
        return Err(ApiError::BadRequest(
            "Provide at least 1 DOI in the `dois` array.",
        ));
    }
    if req.dois.len() > MAX_BATCH_DOIS {
        return Err(ApiError::BadRequest(
            "Batch limit exceeded: at most 100 DOIs per request.",
        ));
    }
    let ip = extract_client_ip(&headers, state.trusted_proxy_hops);
    if let Err(retry_after) = state.doi_batch_limiter.check(&ip, 1.0) {
        return Err(ApiError::RateLimited(retry_after));
    }

    let parsed: Vec<(String, Option<String>)> = req
        .dois
        .into_iter()
        .map(|q| {
            let norm = normalize_doi(&q);
            (q, norm)
        })
        .collect();

    let valid_dois: Vec<String> = parsed.iter().filter_map(|(_, n)| n.clone()).collect();
    let resolved = resolve_dois_from_db(&state.pool, &state.base_url, &valid_dois).await?;

    let mut items = Vec::with_capacity(parsed.len());
    for (query, norm) in parsed {
        match norm {
            Some(doi_key) => {
                let entry = resolved
                    .get(&doi_key)
                    .cloned()
                    .unwrap_or_else(|| not_audited_response(&state.base_url, &doi_key));
                items.push(BatchDoiItem {
                    query,
                    doi: Some(entry.doi),
                    status: entry.status,
                    audited: entry.audited,
                    audit_url: Some(entry.audit_url),
                    doi_url: Some(entry.doi_url),
                    paper: entry.paper,
                    public_finding_count: entry.public_finding_count,
                    findings: entry.findings,
                });
            }
            None => {
                items.push(BatchDoiItem {
                    query,
                    doi: None,
                    status: DoiStatus::InvalidDoi,
                    audited: false,
                    audit_url: None,
                    doi_url: None,
                    paper: None,
                    public_finding_count: 0,
                    findings: Vec::new(),
                });
            }
        }
    }

    let payload = Bytes::from(
        serde_json::to_vec(&BatchDoiResponse {
            count: items.len(),
            results: items,
        })
        .unwrap_or_else(|_| b"{}".to_vec()),
    );
    Ok(json_response_cached(payload, "public, max-age=60, s-maxage=300"))
}

/// Shared handler for `GET /doi/{*doi}` and top-level `GET /10.<registrant>/<suffix>`.
pub async fn doi_page(State(state): State<AppState>, Path(raw_doi): Path<String>) -> Response {
    let Some(normalized) = normalize_doi(&raw_doi) else {
        return og::not_found_html_response(&state);
    };
    render_doi_resolution(&state, &normalized).await
}

pub async fn render_doi_resolution(state: &AppState, normalized_doi: &str) -> Response {
    match lookup_doi_bytes(state, normalized_doi).await {
        Ok(bytes) => {
            if let Ok(parsed) = serde_json::from_slice::<DoiLookupResponse>(&bytes) {
                if parsed.status == DoiStatus::AuditedWithFindings {
                    if let Some(ref paper) = parsed.paper {
                        let target = format!("/paper/{}", paper.pmcid);
                        if let Ok(loc) = HeaderValue::from_str(&target) {
                            return (
                                StatusCode::FOUND,
                                [
                                    (header::LOCATION, loc),
                                    (
                                        header::CACHE_CONTROL,
                                        HeaderValue::from_static(REDIRECT_CACHE_CONTROL),
                                    ),
                                ],
                            )
                                .into_response();
                        }
                    }
                }
                return og::doi_status_page(state, &parsed, &bytes).await;
            }
            og::not_found_html_response(state)
        }
        Err(_) => {
            let fallback = not_audited_response(&state.base_url, normalized_doi);
            let bytes = Bytes::from(serde_json::to_vec(&fallback).unwrap_or_default());
            let mut resp = og::doi_status_page(state, &fallback, &bytes).await;
            resp.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            resp
        }
    }
}

/// Fallback handler: resolves top-level `audit.science/10.<4-9 digits>/...` DOIs
/// without colliding with static files served from `state.static_dir` (`/favicon.ico`, `/favicon.svg`, etc.).
pub async fn fallback_doi_or_static(
    State(state): State<AppState>,
    req: Request,
) -> Response {
    if matches!(*req.method(), Method::GET | Method::HEAD) {
        if let Some(normalized) = extract_top_level_doi(req.uri().path()) {
            return render_doi_resolution(&state, &normalized).await;
        }
    }
    let mut serve = ServeDir::new(&state.static_dir);
    match serve.try_call(req).await {
        Ok(resp) => resp.into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// Permissive read-only CORS middleware for public API & AI discovery endpoints.
pub async fn public_cors_middleware(
    req: Request,
    next: axum::middleware::Next,
) -> Response {
    if *req.method() == Method::OPTIONS {
        return (
            StatusCode::NO_CONTENT,
            [
                (header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*")),
                (
                    header::ACCESS_CONTROL_ALLOW_METHODS,
                    HeaderValue::from_static("GET, POST, OPTIONS"),
                ),
                (
                    header::ACCESS_CONTROL_ALLOW_HEADERS,
                    HeaderValue::from_static("Content-Type, Accept"),
                ),
                (header::ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("86400")),
            ],
        )
            .into_response();
    }
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Content-Type, Accept"),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_and_validates_dois() {
        assert_eq!(
            normalize_doi("10.1038/s41586-022-04754-6").as_deref(),
            Some("10.1038/s41586-022-04754-6")
        );
        assert_eq!(
            normalize_doi("10.1038/S41586-022-04754-6").as_deref(),
            Some("10.1038/s41586-022-04754-6")
        );
        assert_eq!(
            normalize_doi("https://doi.org/10.1126/science.abc1234?ref=foo").as_deref(),
            Some("10.1126/science.abc1234")
        );
        assert_eq!(
            normalize_doi("doi:10.1016/j.cell.2023.01.001").as_deref(),
            Some("10.1016/j.cell.2023.01.001")
        );
        assert_eq!(
            normalize_doi("10.1038%2Fs41586-022-04754-6").as_deref(),
            Some("10.1038/s41586-022-04754-6")
        );
        // Preserves literal '+' inside DOIs.
        assert_eq!(
            normalize_doi("10.1002/foo+bar/baz").as_deref(),
            Some("10.1002/foo+bar/baz")
        );
        // Rejects invalid DOIs and non-DOI paths.
        for bad in [
            "",
            "10.123/short-prefix",
            "10.1234567890/too-long-prefix",
            "11.1038/wrong-directory",
            "10.1038/",
            "10.1038/has space",
            "favicon.ico",
            "paper/PMC123456",
            "10.1038/foo?bar=1",
        ] {
            assert!(normalize_doi(bad).is_none(), "should reject {bad:?}");
        }
    }

    #[test]
    fn top_level_doi_matcher_never_collides_with_site_paths() {
        assert_eq!(
            extract_top_level_doi("/10.1038/s41586-022-04754-6").as_deref(),
            Some("10.1038/s41586-022-04754-6")
        );
        for path in [
            "/",
            "/favicon.ico",
            "/favicon.svg",
            "/robots.txt",
            "/sitemap.xml",
            "/llms.txt",
            "/openapi.json",
            "/paper/PMC123",
            "/finding/42",
            "/api/v1/doi/10.1038/foo",
            "/assets/index.js",
            "/10.12/bad",
        ] {
            assert!(
                extract_top_level_doi(path).is_none(),
                "must not match {path}"
            );
        }
    }

    #[test]
    fn doi_sql_enforces_embargo_and_privacy_wall() {
        assert!(PUBLIC_DOI_FINDING_SQL.contains("NOT COALESCE(f.is_embargoed, false)"));
        assert!(PUBLIC_DOI_FINDING_SQL.contains("NOT COALESCE(p.is_embargoed, false)"));
        assert!(PUBLIC_DOI_FINDING_SQL.contains("NOT COALESCE(mp.is_embargoed, false)"));
        assert!(PUBLIC_DOI_FINDING_SQL.contains("f.effective_verdict = 'confirmed'"));
        assert!(PUBLIC_DOI_FINDING_SQL.contains("f.has_explainer"));
        assert!(PAPERS_BY_DOI_SQL.contains("COALESCE(p.is_embargoed, false)"));
        assert!(PAPERS_BY_DOI_SQL.contains("COALESCE(g.is_private, false)"));
        assert!(CANDIDATES_BY_DOI_SQL.contains("COALESCE(g.is_private, false)"));
    }

    #[test]
    fn extracts_authors_from_mixed_json_shapes() {
        let v = json!([
            "Alice Smith",
            {"name": "Bob Jones"},
            {"given": "Carol", "family": "Lee"},
            {"given": "", "family": ""},
            42
        ]);
        assert_eq!(
            extract_author_names(&v),
            vec!["Alice Smith", "Bob Jones", "Carol Lee"]
        );
    }
}
