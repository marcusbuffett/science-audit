use crate::{ApiError, AppState, cache::get_or_load_swr};
use axum::{
    extract::{Path, State},
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use serde_json::json;
use sqlx::FromRow;
use std::time::Duration;

pub const SITEMAP_SHARD_SIZE: i64 = 5_000;
const MAX_SITEMAP_SHARDS: i64 = 200;

const SITEMAP_CACHE_CONTROL: &str =
    "public, max-age=600, s-maxage=3600, stale-while-revalidate=86400";
const TEXT_CACHE_CONTROL: &str =
    "public, max-age=3600, s-maxage=86400, stale-while-revalidate=86400";

const PUBLIC_PAPERS_COUNT_SQL: &str = "
    SELECT count(DISTINCT fp.paper_id)
    FROM finding_papers fp
    JOIN findings f ON f.id = fp.finding_id
    JOIN papers p ON p.pmcid = f.paper_id
    JOIN papers mp ON mp.pmcid = fp.paper_id
    WHERE f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT COALESCE(f.is_embargoed, false)
      AND NOT COALESCE(p.is_embargoed, false)
      AND NOT COALESCE(mp.is_embargoed, false)
      AND f.has_explainer
";

const PUBLIC_PAPERS_SHARD_SQL: &str = "
    SELECT
        fp.paper_id AS pmcid,
        MAX(GREATEST(mp.updated_at, f.updated_at)) AS lastmod
    FROM finding_papers fp
    JOIN findings f ON f.id = fp.finding_id
    JOIN papers p ON p.pmcid = f.paper_id
    JOIN papers mp ON mp.pmcid = fp.paper_id
    WHERE f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT COALESCE(f.is_embargoed, false)
      AND NOT COALESCE(p.is_embargoed, false)
      AND NOT COALESCE(mp.is_embargoed, false)
      AND f.has_explainer
    GROUP BY fp.paper_id
    ORDER BY fp.paper_id ASC
    LIMIT $1 OFFSET $2
";

const PUBLIC_FINDINGS_COUNT_SQL: &str = "
    SELECT count(*)
    FROM findings f
    JOIN papers p ON p.pmcid = f.paper_id
    WHERE f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT COALESCE(f.is_embargoed, false)
      AND NOT COALESCE(p.is_embargoed, false)
      AND f.has_explainer
";

const PUBLIC_FINDINGS_SHARD_SQL: &str = "
    SELECT f.id, f.updated_at AS lastmod
    FROM findings f
    JOIN papers p ON p.pmcid = f.paper_id
    WHERE f.effective_verdict = 'confirmed'
      AND f.effective_severity IN ('critical', 'high')
      AND f.issue_type <> 'legacy_cell_line'
      AND NOT COALESCE(f.is_embargoed, false)
      AND NOT COALESCE(p.is_embargoed, false)
      AND f.has_explainer
    ORDER BY f.id ASC
    LIMIT $1 OFFSET $2
";

#[derive(FromRow)]
struct PaperSitemapRow {
    pmcid: String,
    lastmod: DateTime<Utc>,
}

#[derive(FromRow)]
struct FindingSitemapRow {
    id: i64,
    lastmod: DateTime<Utc>,
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn xml_response(body: Bytes) -> Response {
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/xml; charset=utf-8"),
            ),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(SITEMAP_CACHE_CONTROL),
            ),
        ],
        body,
    )
        .into_response()
}

fn shard_count(total: i64) -> i64 {
    if total <= 0 {
        0
    } else {
        ((total + SITEMAP_SHARD_SIZE - 1) / SITEMAP_SHARD_SIZE).min(MAX_SITEMAP_SHARDS)
    }
}

fn parse_shard_param(shard_xml: &str) -> Option<i64> {
    let num = shard_xml.strip_suffix(".xml")?;
    let n = num.parse::<i64>().ok()?;
    (1..=MAX_SITEMAP_SHARDS).contains(&n).then_some(n)
}

pub fn build_robots_txt(base_url: &str) -> String {
    format!(
        "User-agent: *\n\
         Allow: /\n\
         Disallow: /pipeline\n\
         Disallow: /rpc/\n\
         \n\
         Sitemap: {base_url}/sitemap.xml\n"
    )
}

pub async fn robots_txt(State(state): State<AppState>) -> Response {
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            ),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(TEXT_CACHE_CONTROL),
            ),
        ],
        build_robots_txt(&state.base_url),
    )
        .into_response()
}

pub fn build_sitemap_index_xml(base_url: &str, paper_shards: i64, finding_shards: i64) -> String {
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
"#,
    );
    let base = xml_escape(base_url);
    xml.push_str(&format!("  <sitemap><loc>{base}/sitemaps/pages.xml</loc></sitemap>\n"));
    for i in 1..=paper_shards {
        xml.push_str(&format!(
            "  <sitemap><loc>{base}/sitemaps/papers/{i}.xml</loc></sitemap>\n"
        ));
    }
    for i in 1..=finding_shards {
        xml.push_str(&format!(
            "  <sitemap><loc>{base}/sitemaps/findings/{i}.xml</loc></sitemap>\n"
        ));
    }
    xml.push_str("</sitemapindex>\n");
    xml
}

pub fn build_pages_sitemap_xml(base_url: &str) -> String {
    let base = xml_escape(base_url);
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
"#,
    );
    for (path, freq, prio) in [
        ("/", "daily", "1.0"),
        ("/scorecard", "daily", "0.8"),
        ("/methodology", "monthly", "0.7"),
    ] {
        xml.push_str(&format!(
            "  <url><loc>{base}{path}</loc><changefreq>{freq}</changefreq><priority>{prio}</priority></url>\n"
        ));
    }
    xml.push_str("</urlset>\n");
    xml
}

pub async fn sitemap_index(State(state): State<AppState>) -> Result<Response, ApiError> {
    const KEY: &str = "seo:sitemap:index";
    let pool = state.pool.clone();
    let base_url = state.base_url.clone();
    let bytes = get_or_load_swr(
        &state.cache.core,
        KEY,
        Duration::from_secs(600),
        Duration::from_secs(3600),
        move || async move {
            let (paper_total, finding_total) = tokio::try_join!(
                sqlx::query_scalar::<_, i64>(PUBLIC_PAPERS_COUNT_SQL).fetch_one(&pool),
                sqlx::query_scalar::<_, i64>(PUBLIC_FINDINGS_COUNT_SQL).fetch_one(&pool),
            )?;
            let xml = build_sitemap_index_xml(
                &base_url,
                shard_count(paper_total),
                shard_count(finding_total),
            );
            Ok::<Bytes, ApiError>(Bytes::from(xml))
        },
    )
    .await?;
    Ok(xml_response(bytes))
}

pub async fn sitemap_pages(State(state): State<AppState>) -> Response {
    xml_response(Bytes::from(build_pages_sitemap_xml(&state.base_url)))
}

pub async fn sitemap_papers_shard(
    State(state): State<AppState>,
    Path(shard_xml): Path<String>,
) -> Result<Response, ApiError> {
    let Some(shard) = parse_shard_param(&shard_xml) else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    let key = format!("seo:sitemap:papers:{shard}");
    let pool = state.pool.clone();
    let base_url = state.base_url.clone();
    let offset = (shard - 1) * SITEMAP_SHARD_SIZE;
    let res = get_or_load_swr(
        &state.cache.queries,
        &key,
        Duration::from_secs(600),
        Duration::from_secs(3600),
        move || async move {
            let rows: Vec<PaperSitemapRow> = sqlx::query_as(PUBLIC_PAPERS_SHARD_SQL)
                .bind(SITEMAP_SHARD_SIZE)
                .bind(offset)
                .fetch_all(&pool)
                .await?;
            if rows.is_empty() {
                return Err(ApiError::Database(sqlx::Error::RowNotFound));
            }
            let base = xml_escape(&base_url);
            let mut xml = String::with_capacity(rows.len() * 110 + 160);
            xml.push_str(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
"#,
            );
            for row in rows {
                let pmcid = xml_escape(&row.pmcid);
                let lastmod = row.lastmod.format("%Y-%m-%d");
                xml.push_str(&format!(
                    "  <url><loc>{base}/paper/{pmcid}</loc><lastmod>{lastmod}</lastmod></url>\n"
                ));
            }
            xml.push_str("</urlset>\n");
            Ok::<Bytes, ApiError>(Bytes::from(xml))
        },
    )
    .await;

    match res {
        Ok(bytes) => Ok(xml_response(bytes)),
        Err(ApiError::Database(sqlx::Error::RowNotFound)) => Ok(StatusCode::NOT_FOUND.into_response()),
        Err(e) => Err(e),
    }
}

pub async fn sitemap_findings_shard(
    State(state): State<AppState>,
    Path(shard_xml): Path<String>,
) -> Result<Response, ApiError> {
    let Some(shard) = parse_shard_param(&shard_xml) else {
        return Ok(StatusCode::NOT_FOUND.into_response());
    };
    let key = format!("seo:sitemap:findings:{shard}");
    let pool = state.pool.clone();
    let base_url = state.base_url.clone();
    let offset = (shard - 1) * SITEMAP_SHARD_SIZE;
    let res = get_or_load_swr(
        &state.cache.queries,
        &key,
        Duration::from_secs(600),
        Duration::from_secs(3600),
        move || async move {
            let rows: Vec<FindingSitemapRow> = sqlx::query_as(PUBLIC_FINDINGS_SHARD_SQL)
                .bind(SITEMAP_SHARD_SIZE)
                .bind(offset)
                .fetch_all(&pool)
                .await?;
            if rows.is_empty() {
                return Err(ApiError::Database(sqlx::Error::RowNotFound));
            }
            let base = xml_escape(&base_url);
            let mut xml = String::with_capacity(rows.len() * 100 + 160);
            xml.push_str(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
"#,
            );
            for row in rows {
                let lastmod = row.lastmod.format("%Y-%m-%d");
                xml.push_str(&format!(
                    "  <url><loc>{base}/finding/{}</loc><lastmod>{lastmod}</lastmod></url>\n",
                    row.id
                ));
            }
            xml.push_str("</urlset>\n");
            Ok::<Bytes, ApiError>(Bytes::from(xml))
        },
    )
    .await;

    match res {
        Ok(bytes) => Ok(xml_response(bytes)),
        Err(ApiError::Database(sqlx::Error::RowNotFound)) => Ok(StatusCode::NOT_FOUND.into_response()),
        Err(e) => Err(e),
    }
}

pub fn build_llms_txt(base_url: &str) -> String {
    format!(
        "# Audit Science\n\
         \n\
         > Automated, reproducible post-publication scientific forensics on published studies. Every public finding is mathematically or visually verified from primary source files and checked by an independent cross-model adversarial review.\n\
         \n\
         ## Direct DOI Resolution (Human & Agent Friendly)\n\
         \n\
         Prepend `{base_url}/` to any paper DOI (or use `{base_url}/doi/<DOI>`):\n\
         \n\
         - Example: `{base_url}/10.1038/s41586-022-04754-6`\n\
         - If the paper has confirmed public findings, this redirects (`302`) to the canonical paper dossier `{base_url}/paper/<PMCID>`.\n\
         - If the paper was screened with 0 confirmed public findings, this renders a status page (`Audited · 0 confirmed public findings`).\n\
         - If the paper is not yet in the public audited corpus, this renders a `Not yet audited` status page.\n\
         \n\
         ## Free, Zero-Key Public JSON API\n\
         \n\
         No API key required. CORS-enabled (`*`) for browser and agent access.\n\
         \n\
         - Single DOI lookup:\n\
           `GET {base_url}/api/v1/doi/<DOI>`\n\
           Example: `curl -s {base_url}/api/v1/doi/10.1038/s41586-022-04754-6`\n\
         - Batch DOI lookup (up to 100 DOIs per request):\n\
           `POST {base_url}/api/v1/dois`\n\
           Body: `{{\"dois\": [\"10.1038/s41586-022-04754-6\", \"10.1126/science.abc1234\"]}}`\n\
         - OpenAPI 3.1 specification:\n\
           `GET {base_url}/openapi.json`\n\
         \n\
         ### Status Values\n\
         \n\
         - `audited_with_findings`: Paper has one or more confirmed, cross-model-verified high/critical public findings (`findings[]` includes `id`, `severity`, `outcome_impact`, `modality`, `headline`, `summary`, `url`, `zenodo_doi`).\n\
         - `audited_clean`: Paper was screened by automated detectors and has 0 confirmed public findings. Automated screening covers specific reproducible checks and does not guarantee a paper is free of errors.\n\
         - `not_audited`: Paper is not yet in the public audited corpus.\n\
         \n\
         ## MCP Server for AI Research Agents\n\
         \n\
         Install or run the official MCP server (`audit-science-mcp`) from the repository's `mcp/` package to give Claude, Cursor, Codex, or custom agents native `check_doi`, `check_dois_batch`, `search_findings`, and `get_finding` tools.\n\
         \n\
         ## Site Index & Pages\n\
         \n\
         - [Homepage & Findings Feed]({base_url}/)\n\
         - [Journal Scorecard]({base_url}/scorecard)\n\
         - [Methodology]({base_url}/methodology)\n\
         - [XML Sitemap]({base_url}/sitemap.xml)\n\
         - [OpenAPI Schema]({base_url}/openapi.json)\n\
         \n\
         ## Interpretation Policy\n\
         \n\
         Audit Science reports verifiable, reproducible discrepancies in published figures, spreadsheets, vectors, statistics, and reagents without alleging author intent. Always inspect the linked primary sources, verification script, and any published correction, expression of concern, or retraction.\n"
    )
}

pub async fn llms_txt(State(state): State<AppState>) -> Response {
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            ),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(TEXT_CACHE_CONTROL),
            ),
        ],
        build_llms_txt(&state.base_url),
    )
        .into_response()
}

pub fn build_openapi_json(base_url: &str) -> serde_json::Value {
    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "Audit Science Public API",
            "version": "1.0.0",
            "summary": "Free, zero-key DOI lookup API for reproducible post-publication scientific audit findings.",
            "description": "Query whether published scientific papers have been audited by Audit Science and inspect confirmed, cross-model-verified public findings. CORS-enabled; no API key required.",
            "contact": {
                "name": "Audit Science",
                "url": base_url
            }
        },
        "servers": [
            { "url": base_url }
        ],
        "paths": {
            "/api/v1/doi/{doi}": {
                "get": {
                    "operationId": "getDoiAudit",
                    "summary": "Look up audit status and confirmed public findings for a single DOI",
                    "parameters": [
                        {
                            "name": "doi",
                            "in": "path",
                            "required": true,
                            "description": "Paper DOI (e.g. 10.1038/s41586-022-04754-6). Slashes may be literal or percent-encoded.",
                            "schema": {
                                "type": "string",
                                "pattern": "^10\\.\\d{4,9}/.+$"
                            },
                            "example": "10.1038/s41586-022-04754-6"
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "Audit status and any confirmed public findings for the DOI.",
                            "content": {
                                "application/json": {
                                    "schema": { "$ref": "#/components/schemas/DoiLookupResponse" }
                                }
                            }
                        },
                        "400": {
                            "description": "Invalid DOI format.",
                            "content": {
                                "application/json": {
                                    "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                                }
                            }
                        },
                        "429": {
                            "description": "Rate limit exceeded; retry after the Retry-After header duration.",
                            "content": {
                                "application/json": {
                                    "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                                }
                            }
                        }
                    }
                }
            },
            "/api/v1/dois": {
                "post": {
                    "operationId": "batchLookupDois",
                    "summary": "Batch look up audit status for up to 100 DOIs",
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "schema": { "$ref": "#/components/schemas/BatchDoiRequest" }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Ordered list of audit lookup results matching the submitted DOIs.",
                            "content": {
                                "application/json": {
                                    "schema": { "$ref": "#/components/schemas/BatchDoiResponse" }
                                }
                            }
                        },
                        "400": {
                            "description": "Empty or oversized (>100) DOI list.",
                            "content": {
                                "application/json": {
                                    "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                                }
                            }
                        },
                        "429": {
                            "description": "Rate limit exceeded.",
                            "content": {
                                "application/json": {
                                    "schema": { "$ref": "#/components/schemas/ErrorResponse" }
                                }
                            }
                        }
                    }
                }
            }
        },
        "components": {
            "schemas": {
                "DoiStatus": {
                    "type": "string",
                    "enum": ["audited_with_findings", "audited_clean", "not_audited", "invalid_doi"]
                },
                "PaperMetadata": {
                    "type": "object",
                    "required": ["pmcid", "doi", "title", "authors", "journal", "citations", "is_retracted", "has_correction", "has_expression_of_concern"],
                    "properties": {
                        "pmcid": { "type": "string" },
                        "pmid": { "type": ["string", "null"] },
                        "doi": { "type": "string" },
                        "title": { "type": "string" },
                        "authors": { "type": "array", "items": { "type": "string" } },
                        "journal": { "type": "string" },
                        "venue_tier": { "type": ["string", "null"] },
                        "field": { "type": ["string", "null"] },
                        "year": { "type": ["integer", "null"] },
                        "citations": { "type": "integer" },
                        "impact_grade": { "type": ["string", "null"], "enum": ["S", "A", "B", "C", "D", null] },
                        "impact_score": { "type": ["number", "null"] },
                        "is_retracted": { "type": "boolean" },
                        "has_correction": { "type": "boolean" },
                        "has_expression_of_concern": { "type": "boolean" },
                        "is_on_pubpeer": { "type": ["boolean", "null"] },
                        "pubpeer_url": { "type": ["string", "null"], "format": "uri" },
                        "scanned_at": { "type": ["string", "null"], "format": "date-time" }
                    }
                },
                "PublicFinding": {
                    "type": "object",
                    "required": ["id", "severity", "outcome_impact", "modality", "category", "headline", "summary", "has_visual_proof", "cross_model_verified", "url", "created_at"],
                    "properties": {
                        "id": { "type": "integer", "format": "int64" },
                        "severity": { "type": "string", "enum": ["critical", "high"] },
                        "outcome_impact": { "type": "string" },
                        "modality": { "type": "string" },
                        "category": { "type": "string" },
                        "headline": { "type": "string" },
                        "summary": { "type": "string" },
                        "what_happened": { "type": ["string", "null"] },
                        "why_it_matters": { "type": ["string", "null"] },
                        "has_visual_proof": { "type": "boolean" },
                        "cross_model_verified": { "type": "boolean" },
                        "url": { "type": "string", "format": "uri" },
                        "zenodo_doi": { "type": ["string", "null"] },
                        "created_at": { "type": "string", "format": "date-time" }
                    }
                },
                "DoiLookupResponse": {
                    "type": "object",
                    "required": ["doi", "status", "audited", "audit_url", "doi_url", "paper", "public_finding_count", "findings"],
                    "properties": {
                        "doi": { "type": "string" },
                        "status": { "$ref": "#/components/schemas/DoiStatus" },
                        "audited": { "type": "boolean" },
                        "audit_url": { "type": "string", "format": "uri" },
                        "doi_url": { "type": "string", "format": "uri" },
                        "paper": { "oneOf": [{ "$ref": "#/components/schemas/PaperMetadata" }, { "type": "null" }] },
                        "public_finding_count": { "type": "integer", "minimum": 0 },
                        "findings": { "type": "array", "items": { "$ref": "#/components/schemas/PublicFinding" } }
                    }
                },
                "BatchDoiRequest": {
                    "type": "object",
                    "required": ["dois"],
                    "properties": {
                        "dois": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 100,
                            "items": { "type": "string" },
                            "example": ["10.1038/s41586-022-04754-6", "https://doi.org/10.1126/science.abc1234"]
                        }
                    }
                },
                "BatchDoiItem": {
                    "type": "object",
                    "required": ["query", "doi", "status", "audited", "paper", "public_finding_count", "findings"],
                    "properties": {
                        "query": { "type": "string" },
                        "doi": { "type": ["string", "null"] },
                        "status": { "$ref": "#/components/schemas/DoiStatus" },
                        "audited": { "type": "boolean" },
                        "audit_url": { "type": ["string", "null"], "format": "uri" },
                        "doi_url": { "type": ["string", "null"], "format": "uri" },
                        "paper": { "oneOf": [{ "$ref": "#/components/schemas/PaperMetadata" }, { "type": "null" }] },
                        "public_finding_count": { "type": "integer", "minimum": 0 },
                        "findings": { "type": "array", "items": { "$ref": "#/components/schemas/PublicFinding" } }
                    }
                },
                "BatchDoiResponse": {
                    "type": "object",
                    "required": ["count", "results"],
                    "properties": {
                        "count": { "type": "integer", "minimum": 0 },
                        "results": { "type": "array", "items": { "$ref": "#/components/schemas/BatchDoiItem" } }
                    }
                },
                "ErrorResponse": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {
                        "error": { "type": "string" }
                    }
                }
            }
        }
    })
}

pub async fn openapi_json(State(state): State<AppState>) -> Response {
    let body = Bytes::from(
        serde_json::to_vec_pretty(&build_openapi_json(&state.base_url))
            .unwrap_or_else(|_| b"{}".to_vec()),
    );
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json; charset=utf-8"),
            ),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(TEXT_CACHE_CONTROL),
            ),
        ],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sitemap_sql_strictly_excludes_embargoed_records() {
        for sql in [
            PUBLIC_PAPERS_COUNT_SQL,
            PUBLIC_PAPERS_SHARD_SQL,
            PUBLIC_FINDINGS_COUNT_SQL,
            PUBLIC_FINDINGS_SHARD_SQL,
        ] {
            assert!(sql.contains("NOT COALESCE(f.is_embargoed, false)"));
            assert!(sql.contains("NOT COALESCE(p.is_embargoed, false)"));
            assert!(sql.contains("f.effective_verdict = 'confirmed'"));
            assert!(sql.contains("f.has_explainer"));
        }
        assert!(PUBLIC_PAPERS_COUNT_SQL.contains("NOT COALESCE(mp.is_embargoed, false)"));
        assert!(PUBLIC_PAPERS_SHARD_SQL.contains("NOT COALESCE(mp.is_embargoed, false)"));
    }

    #[test]
    fn sitemap_index_and_shard_parsing() {
        assert_eq!(shard_count(0), 0);
        assert_eq!(shard_count(1), 1);
        assert_eq!(shard_count(5000), 1);
        assert_eq!(shard_count(5001), 2);
        assert_eq!(parse_shard_param("1.xml"), Some(1));
        assert_eq!(parse_shard_param("0.xml"), None);
        assert_eq!(parse_shard_param("1"), None);
        assert_eq!(parse_shard_param("abc.xml"), None);

        let idx = build_sitemap_index_xml("https://audit.science", 2, 2);
        assert!(idx.contains("<loc>https://audit.science/sitemaps/pages.xml</loc>"));
        assert!(idx.contains("<loc>https://audit.science/sitemaps/papers/1.xml</loc>"));
        assert!(idx.contains("<loc>https://audit.science/sitemaps/papers/2.xml</loc>"));
        assert!(idx.contains("<loc>https://audit.science/sitemaps/findings/1.xml</loc>"));
        assert!(idx.contains("<loc>https://audit.science/sitemaps/findings/2.xml</loc>"));
    }

    #[test]
    fn robots_llms_and_openapi_render_cleanly() {
        let robots = build_robots_txt("https://audit.science");
        assert!(robots.contains("Sitemap: https://audit.science/sitemap.xml"));
        assert!(robots.contains("Disallow: /pipeline"));

        let llms = build_llms_txt("https://audit.science");
        assert!(llms.contains("https://audit.science/api/v1/doi/<DOI>"));
        assert!(llms.contains("https://audit.science/api/v1/dois"));
        assert!(llms.contains("audit-science-mcp"));

        let spec = build_openapi_json("https://audit.science");
        assert_eq!(spec["openapi"], "3.1.0");
        assert!(spec["paths"]["/api/v1/doi/{doi}"]["get"].is_object());
        assert!(spec["paths"]["/api/v1/dois"]["post"].is_object());
    }
}
