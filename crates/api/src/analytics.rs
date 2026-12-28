use crate::{
    ApiError, AppState, RawJson,
    cache::{get_or_load_shared_snapshot, get_or_load_swr},
    findings::severities,
    json_response_cached,
};
use axum::{
    Json,
    extract::{RawQuery, State},
};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use sqlx::FromRow;
use std::time::Duration;

const CACHE_ANALYTICS_HEADER: &str = "public, max-age=60, s-maxage=300, stale-while-revalidate=3600";

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Selection {
    severities: Option<Vec<String>>,
    exclude_legacy_cell_lines: Option<bool>,
}

#[derive(Deserialize, Serialize)]
struct Field {
    field: String,
    papers: i64,
    critical_count: i64,
    high_count: i64,
    total_citations: i64,
    novel_papers: i64,
    diagnostic_count: i64,
}
#[derive(Deserialize, Serialize)]
struct Journal {
    journal: String,
    venue_tier: String,
    papers: i64,
    critical_count: i64,
    high_count: i64,
    total_citations: i64,
}
#[derive(Deserialize, Serialize)]
struct Venue {
    venue_tier: String,
    papers: i64,
    findings: i64,
    total_citations: i64,
}
#[derive(Deserialize, Serialize)]
struct Issue {
    issue_type: String,
    findings: i64,
    papers: i64,
    with_visuals: i64,
}
#[derive(Deserialize, Serialize)]
struct Impact {
    conclusion_impact: String,
    findings: i64,
    papers: i64,
}
#[derive(Deserialize, Serialize)]
struct Bucket {
    bucket: String,
    papers: i64,
    findings: i64,
}
#[derive(Deserialize, Serialize)]
struct Year {
    year: i32,
    papers: i64,
    critical_count: i64,
    high_count: i64,
}
#[derive(Deserialize, Serialize)]
struct Novelty {
    checked_papers: i64,
    novel_papers: i64,
    on_pubpeer_papers: i64,
    retracted_papers: i64,
    unchecked_papers: i64,
}

#[derive(Deserialize, Serialize)]
struct Grade {
    grade: String,
    papers: i64,
    critical_count: i64,
    high_count: i64,
    total_citations: i64,
    avg_clinical: Option<f64>,
    avg_industry: Option<f64>,
    avg_academic: Option<f64>,
    avg_public: Option<f64>,
}

#[derive(Deserialize, Serialize)]
struct ImpactPaper {
    pmcid: String,
    title: String,
    journal_canonical: String,
    year: Option<i32>,
    citations: i32,
    impact_grade: Option<String>,
    impact_score: Option<f64>,
    impact_clinical: Option<i16>,
    impact_industry: Option<i16>,
    impact_academic: Option<i16>,
    impact_public: Option<i16>,
    impact_summary: Option<String>,
    critical_count: i64,
    high_count: i64,
    is_novel_discovery: Option<bool>,
}

#[derive(FromRow, Serialize)]
pub struct Concentration {
    #[sqlx(json)]
    by_impact_grade: Vec<Grade>,
    #[sqlx(json)]
    top_real_world_impact_papers: Vec<ImpactPaper>,
    #[sqlx(json)]
    by_field: Vec<Field>,
    #[sqlx(json)]
    by_journal: Vec<Journal>,
    #[sqlx(json)]
    by_venue_tier: Vec<Venue>,
    #[sqlx(json)]
    by_issue_type: Vec<Issue>,
    #[sqlx(json)]
    by_conclusion_impact: Vec<Impact>,
    #[sqlx(json)]
    by_citation_bucket: Vec<Bucket>,
    #[sqlx(json)]
    by_year: Vec<Year>,
    #[sqlx(json)]
    novelty_summary: Novelty,
}

impl Selection {
    fn levels(self) -> Result<Vec<String>, crate::ApiError> {
        severities(self.severities, false)
    }

    fn from_raw_query(raw: Option<&str>) -> Result<Self, ApiError> {
        let mut s = Selection::default();
        let Some(raw) = raw else {
            return Ok(s);
        };
        let mut sevs = Vec::new();
        for (k, v) in form_urlencoded::parse(raw.as_bytes()) {
            match k.as_ref() {
                "severities" => sevs.push(v.into_owned()),
                "exclude_legacy_cell_lines" => {
                    s.exclude_legacy_cell_lines = Some(matches!(v.as_ref(), "1" | "true" | "TRUE"));
                }
                _ => return Err(ApiError::BadRequest("Unknown analytics parameter")),
            }
        }
        if !sevs.is_empty() {
            s.severities = Some(sevs);
        }
        Ok(s)
    }
}

pub async fn concentration_bytes(
    state: &AppState,
    request: Selection,
) -> Result<Bytes, ApiError> {
    let exclude_legacy = request.exclude_legacy_cell_lines.unwrap_or(true);
    let levels = request.levels()?;
    let is_default = exclude_legacy && levels == ["critical", "high"];
    let cache_key = format!(
        "rpc:analytics.concentration:{}:{}",
        levels.join(","),
        exclude_legacy
    );
    let pool = state.pool.clone();
    if is_default {
        return get_or_load_swr(
            &state.cache.core,
            &cache_key,
            Duration::from_secs(120),
            Duration::from_secs(900),
            move || async move {
                let row: Concentration = sqlx::query_as(include_str!("concentration.sql"))
                    .bind(levels)
                    .bind(exclude_legacy)
                    .fetch_one(&pool)
                    .await?;
                Ok(Bytes::from(
                    serde_json::to_vec(&row).unwrap_or_else(|_| b"{}".to_vec()),
                ))
            },
        )
        .await;
    }
    state
        .cache
        .queries
        .get_or_try_load(
            &cache_key,
            Duration::from_secs(120),
            Duration::from_secs(300),
            move || async move {
                let row: Concentration = sqlx::query_as(include_str!("concentration.sql"))
                    .bind(levels)
                    .bind(exclude_legacy)
                    .fetch_one(&pool)
                    .await?;
                Ok(Bytes::from(
                    serde_json::to_vec(&row).unwrap_or_else(|_| b"{}".to_vec()),
                ))
            },
        )
        .await
}

pub async fn default_concentration_bytes(state: &AppState) -> Result<Bytes, ApiError> {
    concentration_bytes(
        state,
        Selection {
            severities: None,
            exclude_legacy_cell_lines: Some(true),
        },
    )
    .await
}

pub async fn concentration(
    State(state): State<AppState>,
    Json(request): Json<Selection>,
) -> RawJson {
    Ok(json_response_cached(
        concentration_bytes(&state, request).await?,
        CACHE_ANALYTICS_HEADER,
    ))
}

pub async fn concentration_get(
    State(state): State<AppState>,
    RawQuery(raw): RawQuery,
) -> RawJson {
    let request = Selection::from_raw_query(raw.as_deref())?;
    Ok(json_response_cached(
        concentration_bytes(&state, request).await?,
        CACHE_ANALYTICS_HEADER,
    ))
}

#[derive(Deserialize, Serialize)]
struct OptionCount {
    value: String,
    count: i64,
}

#[derive(FromRow, Serialize)]
pub struct Facets {
    #[sqlx(json)]
    fields: Vec<OptionCount>,
    #[sqlx(json)]
    journals: Vec<OptionCount>,
    #[sqlx(json)]
    venue_tiers: Vec<OptionCount>,
    #[sqlx(json)]
    issue_types: Vec<OptionCount>,
}

pub async fn options_bytes(state: &AppState) -> Result<Bytes, ApiError> {
    const KEY: &str = "rpc:filters.options";
    get_or_load_shared_snapshot(
        &state.pool,
        &state.cache.core,
        KEY,
        Duration::from_secs(300),
        Duration::from_secs(1800),
        Duration::from_secs(900),
        |conn| {
            Box::pin(async move {
                let row: Facets = sqlx::query_as(include_str!("options.sql"))
                    .fetch_one(conn)
                    .await?;
                Ok(Bytes::from(
                    serde_json::to_vec(&row).unwrap_or_else(|_| b"{}".to_vec()),
                ))
            })
        },
    )
    .await
}

pub async fn options(State(state): State<AppState>) -> RawJson {
    Ok(json_response_cached(
        options_bytes(&state).await?,
        CACHE_ANALYTICS_HEADER,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concentration_defaults_to_headline_findings() {
        let default: Selection = serde_json::from_str("{}").unwrap();
        assert_eq!(default.levels().unwrap(), ["critical", "high"]);
        let rejected: Selection =
            serde_json::from_str(r#"{"severities":["medium","low"]}"#).unwrap();
        assert!(rejected.levels().is_err());
    }
}
