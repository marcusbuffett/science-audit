use crate::{
    ApiError, AppState,
    align::{self, AlignSpec, Rect},
    analytics,
    cache::get_or_load_swr,
    findings,
    ratelimit::extract_client_ip,
    scorecard,
};
use base64::Engine;
use axum::{
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use resvg::{tiny_skia, usvg};
use serde_json::Value;
use std::{
    sync::{Arc, OnceLock},
    time::Duration,
};

const SITE_NAME: &str = "Audit Science";
const DEFAULT_TITLE: &str = "Audit Science — What peer review missed";
const DEFAULT_DESC: &str = "We use AI to recheck published studies. Compare images, trace repeated measurements and rerun the calculations yourself.";

const HTML_CACHE_CONTROL: &str = "public, max-age=60, s-maxage=300, stale-while-revalidate=3600";
const HTML_NOT_FOUND_CACHE: &str = "public, max-age=60, s-maxage=60";
const PNG_CACHE_CONTROL: &str = "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800";

pub fn load_fonts() -> Arc<usvg::fontdb::Database> {
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    // Ensure Liberation / DejaVu / Noto fallbacks resolve cleanly on both Linux & Debian slim.
    db.set_serif_family("Liberation Serif");
    db.set_sans_serif_family("Liberation Sans");
    db.set_monospace_family("Liberation Mono");
    Arc::new(db)
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn json_script_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 32);
    let mut last = 0usize;
    for (idx, ch) in raw.char_indices() {
        let replacement = match ch {
            '<' => "\\u003c",
            '>' => "\\u003e",
            '&' => "\\u0026",
            '\u{2028}' => "\\u2028",
            '\u{2029}' => "\\u2029",
            _ => continue,
        };
        out.push_str(&raw[last..idx]);
        out.push_str(replacement);
        last = idx + ch.len_utf8();
    }
    out.push_str(&raw[last..]);
    out
}

fn truncate(s: &str, max_chars: usize) -> String {
    let trimmed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.chars().count() <= max_chars {
        return trimmed;
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    if let Some(pos) = out.rfind(' ') {
        if pos > max_chars / 2 {
            out.truncate(pos);
        }
    }
    out.push('…');
    out
}

fn format_number(n: i64) -> String {
    let neg = n < 0;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if neg {
        out.push('-');
    }
    out.chars().rev().collect()
}

fn label(value: &str) -> String {
    match value {
        "unexplained_image_duplication" => "Unexplained image duplication".into(),
        "cross_paper_image_reuse" => "Cross-paper image reuse".into(),
        "vector_or_data_duplication" => "Vector or data duplication".into(),
        "synthetic_or_prng_data" => "Synthetic or PRNG data".into(),
        "impossible_statistics" => "Impossible statistics".into(),
        "miscalculation_or_reporting" => "Miscalculation or reporting error".into(),
        "wrong_target_reagent" => "Wrong-target reagent".into(),
        "retracted_source_dependency" => "Retracted source".into(),
        "legacy_cell_line" => "Legacy cell line".into(),
        "critical" => "Critical".into(),
        "high" => "High".into(),
        "medium" => "Medium".into(),
        "low" => "Low".into(),
        "inconsequential" => "Inconsequential".into(),
        other => {
            let spaced = other.replace('_', " ");
            let mut chars = spaced.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        }
    }
}

struct Meta<'a> {
    title: String,
    description: String,
    url: String,
    image: String,
    image_alt: String,
    og_type: &'a str,
}

fn inject_html(template: &str, meta: &Meta<'_>, initial_entries: &[(&str, &Bytes)]) -> Bytes {
    let t = html_escape(&meta.title);
    // The homepage image and site_name already identify the site on small cards.
    let social_title = t.strip_prefix("Audit Science — ").unwrap_or(&t);
    let d = html_escape(&meta.description);
    let u = html_escape(&meta.url);
    let img = html_escape(&meta.image);
    let alt = html_escape(&meta.image_alt);
    let head_tags = format!(
        r#"<title>{t}</title>
    <meta name="description" content="{d}"/>
    <link rel="canonical" href="{u}"/>
    <meta property="og:site_name" content="{SITE_NAME}"/>
    <meta property="og:type" content="{}"/>
    <meta property="og:title" content="{social_title}"/>
    <meta property="og:description" content="{d}"/>
    <meta property="og:url" content="{u}"/>
    <meta property="og:image" content="{img}"/>
    <meta property="og:image:type" content="image/png"/>
    <meta property="og:image:width" content="1200"/>
    <meta property="og:image:height" content="630"/>
    <meta property="og:image:alt" content="{alt}"/>
    <meta name="twitter:card" content="summary_large_image"/>
    <meta name="twitter:title" content="{social_title}"/>
    <meta name="twitter:description" content="{d}"/>
    <meta name="twitter:image" content="{img}"/>
    <meta name="twitter:image:alt" content="{alt}"/>"#,
        meta.og_type
    );

    let mut html = template.replace("<title>Audit Science</title>", "");

    let extra_cap: usize = initial_entries.iter().map(|(_, b)| b.len() + 32).sum();
    let mut payload = String::with_capacity(extra_cap + 64);
    if !initial_entries.is_empty() {
        payload.push_str(r#"<script id="__INITIAL_DATA__" type="application/json">{"#);
        for (idx, (k, bytes)) in initial_entries.iter().enumerate() {
            if idx > 0 {
                payload.push(',');
            }
            payload.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
            payload.push(':');
            if let Ok(s) = std::str::from_utf8(bytes) {
                payload.push_str(&json_script_escape(s));
            } else {
                payload.push_str("null");
            }
        }
        payload.push_str("}</script>");
    }

    let injection = format!("{head_tags}\n    {payload}\n  </head>");
    if html.contains("</head>") {
        html = html.replacen("</head>", &injection, 1);
    }
    Bytes::from(html.into_bytes())
}

fn html_bytes_response(status: StatusCode, body: Bytes, cache_control: &'static str) -> Response {
    (
        status,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/html; charset=utf-8"),
            ),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(cache_control),
            ),
        ],
        body,
    )
        .into_response()
}

#[derive(serde::Deserialize)]
struct AuditCounts {
    total_papers: i64,
    confirmed_findings: i64,
}

impl AuditCounts {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let counts: Self = serde_json::from_slice(bytes).ok()?;
        (counts.total_papers > 0 && counts.confirmed_findings >= 0).then_some(counts)
    }

    fn version(&self) -> String {
        format!("{}-{}", self.total_papers, self.confirmed_findings)
    }
}

fn home_meta(base_url: &str, counts: Option<&AuditCounts>) -> Meta<'static> {
    let mut meta = Meta {
        title: DEFAULT_TITLE.to_owned(),
        description: DEFAULT_DESC.to_owned(),
        url: format!("{base_url}/"),
        image: format!("{base_url}/og/default.png"),
        image_alt: SITE_NAME.to_owned(),
        og_type: "website",
    };
    if let Some(counts) = counts {
        meta.image.push_str(&format!("?v={}", counts.version()));
        meta.image_alt = format!(
            "{SITE_NAME} — {} papers audited, {} critical findings",
            format_number(counts.total_papers),
            format_number(counts.confirmed_findings),
        );
    }
    meta
}

pub async fn build_home_html(state: &AppState) -> Result<Bytes, ApiError> {
    let (ov, list, opts) = tokio::join!(
        findings::overview_bytes(state),
        findings::default_list_bytes(state),
        analytics::options_bytes(state),
    );
    let mut initial: Vec<(&str, &Bytes)> = Vec::new();
    let counts = ov.as_ref().ok().and_then(|b| AuditCounts::parse(b));
    let mut ok_count = 0usize;
    if let Ok(ref b) = ov {
        ok_count += 1;
        initial.push(("stats.overview", b));
    }
    if let Ok(ref b) = list {
        ok_count += 1;
        initial.push(("findings.list:default", b));
    }
    if let Ok(ref b) = opts {
        ok_count += 1;
        initial.push(("filters.options", b));
    }
    let meta = home_meta(&state.base_url, counts.as_ref());
    let html = inject_html(&state.index_html, &meta, &initial);
    // Avoid caching a degraded page when the database is completely unreachable.
    if ok_count == 0 {
        if let Err(e) = ov {
            return Err(e);
        }
    }
    Ok(html)
}

pub async fn home_page(State(state): State<AppState>) -> Response {
    const KEY: &str = "html:home";
    let st = state.clone();
    match get_or_load_swr(
        &state.cache.core,
        KEY,
        Duration::from_secs(60),
        Duration::from_secs(900),
        move || async move { build_home_html(&st).await },
    )
    .await
    {
        Ok(html) => html_bytes_response(StatusCode::OK, html, HTML_CACHE_CONTROL),
        Err(_) => {
            let meta = home_meta(&state.base_url, None);
            html_bytes_response(
                StatusCode::OK,
                inject_html(&state.index_html, &meta, &[]),
                "no-store",
            )
        }
    }
}

pub async fn pipeline_page(State(state): State<AppState>) -> Response {
    let meta = Meta {
        title: "Pipeline Telemetry — Audit Science".to_owned(),
        description: "Live corpus coverage, scanner hits and review timings.".to_owned(),
        url: format!("{}/pipeline", state.base_url),
        image: format!("{}/og/default.png", state.base_url),
        image_alt: "Audit Science".to_owned(),
        og_type: "website",
    };
    let template = state.index_html.replacen(
        "</head>",
        r#"<meta name="robots" content="noindex, nofollow"></head>"#,
        1,
    );
    html_bytes_response(
        StatusCode::OK,
        inject_html(&template, &meta, &[]),
        HTML_CACHE_CONTROL,
    )
}

pub async fn explore_page(State(state): State<AppState>) -> Response {
    const KEY: &str = "html:explore";
    let st = state.clone();
    match get_or_load_swr(
        &state.cache.core,
        KEY,
        Duration::from_secs(60),
        Duration::from_secs(900),
        move || async move {
            let (ov, conc) = tokio::join!(
                findings::overview_bytes(&st),
                analytics::default_concentration_bytes(&st),
            );
            let mut initial: Vec<(&str, &Bytes)> = Vec::new();
            if let Ok(ref b) = ov {
                initial.push(("stats.overview", b));
            }
            if let Ok(ref b) = conc {
                initial.push(("analytics.concentration:default", b));
            }
            let meta = Meta {
                title: "Where Bad Science Concentrates — Audit Science".to_owned(),
                description: "Explore how verified scientific discrepancies concentrate across journals, fields, influence grades, and discrepancy types.".to_owned(),
                url: format!("{}/explore", st.base_url),
                image: format!("{}/og/default.png", st.base_url),
                image_alt: "Audit Science concentration explorer".to_owned(),
                og_type: "website",
            };
            Ok::<Bytes, ApiError>(inject_html(&st.index_html, &meta, &initial))
        },
    )
    .await
    {
        Ok(html) => html_bytes_response(StatusCode::OK, html, HTML_CACHE_CONTROL),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

pub async fn scorecard_page(State(state): State<AppState>) -> Response {
    const KEY: &str = "html:scorecard";
    let st = state.clone();
    match get_or_load_swr(
        &state.cache.core,
        KEY,
        Duration::from_secs(120),
        Duration::from_secs(1800),
        move || async move {
            let (ov, sc) = tokio::join!(
                findings::overview_bytes(&st),
                scorecard::scorecard_bytes(&st),
            );
            let mut initial: Vec<(&str, &Bytes)> = Vec::new();
            if let Ok(ref b) = ov {
                initial.push(("stats.overview", b));
            }
            if let Ok(ref b) = sc {
                initial.push(("analytics.scorecard", b));
            }
            let meta = Meta {
                title: "Journal Scorecard — Audit Science".to_owned(),
                description: "Compare audited journals by papers screened, open-access share, confirmed critical finding rates, access-adjusted baseline expectations, and published corrections or retractions.".to_owned(),
                url: format!("{}/scorecard", st.base_url),
                image: format!("{}/og/default.png", st.base_url),
                image_alt: "Audit Science journal scorecard".to_owned(),
                og_type: "website",
            };
            Ok::<Bytes, ApiError>(inject_html(&st.index_html, &meta, &initial))
        },
    )
    .await
    {
        Ok(html) => html_bytes_response(StatusCode::OK, html, HTML_CACHE_CONTROL),
        Err(_) => {
            let meta = Meta {
                title: "Journal Scorecard — Audit Science".to_owned(),
                description: DEFAULT_DESC.to_owned(),
                url: format!("{}/scorecard", state.base_url),
                image: format!("{}/og/default.png", state.base_url),
                image_alt: "Audit Science journal scorecard".to_owned(),
                og_type: "website",
            };
            html_bytes_response(
                StatusCode::OK,
                inject_html(&state.index_html, &meta, &[]),
                "no-store",
            )
        }
    }
}

pub async fn methodology_page(State(state): State<AppState>) -> Response {
    const KEY: &str = "html:methodology";
    let st = state.clone();
    match get_or_load_swr(
        &state.cache.core,
        KEY,
        Duration::from_secs(120),
        Duration::from_secs(1800),
        move || async move {
            let ov = findings::overview_bytes(&st).await;
            let mut initial: Vec<(&str, &Bytes)> = Vec::new();
            if let Ok(ref b) = ov {
                initial.push(("stats.overview", b));
            }
            let meta = Meta {
                title: "Methodology — Audit Science".to_owned(),
                description: "How Audit Science screens published papers using deterministic scanners, reproducible verification scripts, and independent cross-model review.".to_owned(),
                url: format!("{}/methodology", st.base_url),
                image: format!("{}/og/default.png", st.base_url),
                image_alt: "Audit Science methodology".to_owned(),
                og_type: "article",
            };
            Ok::<Bytes, ApiError>(inject_html(&st.index_html, &meta, &initial))
        },
    )
    .await
    {
        Ok(html) => html_bytes_response(StatusCode::OK, html, HTML_CACHE_CONTROL),
        Err(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
    }
}

pub async fn finding_page(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    if id <= 0 {
        let meta = Meta {
            title: format!("Not Found — {SITE_NAME}"),
            description: DEFAULT_DESC.to_owned(),
            url: format!("{}/", state.base_url),
            image: format!("{}/og/default.png", state.base_url),
            image_alt: SITE_NAME.to_owned(),
            og_type: "website",
        };
        return html_bytes_response(
            StatusCode::NOT_FOUND,
            inject_html(&state.index_html, &meta, &[]),
            HTML_NOT_FOUND_CACHE,
        );
    }
    let cache_key = format!("html:finding:{id}");
    if let Some(hit) = state.cache.entities.get(&cache_key) {
        return html_bytes_response(StatusCode::OK, hit, HTML_CACHE_CONTROL);
    }
    let st = state.clone();
    let res = state
        .cache
        .entities
        .get_or_try_load(
            &cache_key,
            Duration::from_secs(180),
            Duration::from_secs(600),
            move || async move {
                let (ov, det) = tokio::join!(
                    findings::overview_bytes(&st),
                    findings::detail_bytes(&st, id),
                );
                let det_bytes = det?;
                let mut initial: Vec<(&str, &Bytes)> = Vec::new();
                if let Ok(ref b) = ov {
                    initial.push(("stats.overview", b));
                }
                let detail_key = format!("findings.get:{id}");
                let mut meta = Meta {
                    title: format!("Finding #{id} — {SITE_NAME}"),
                    description: DEFAULT_DESC.to_owned(),
                    url: format!("{}/finding/{id}", st.base_url),
                    image: format!("{}/og/finding/{id}.png", st.base_url),
                    image_alt: format!("Audit Science finding #{id}"),
                    og_type: "article",
                };
                initial.push((&detail_key, &det_bytes));
                if let Ok(v) = serde_json::from_slice::<Value>(&det_bytes) {
                    let f = &v["finding"];
                    let p = &v["paper"];
                    let headline = f["lay_title"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| f["title"].as_str())
                        .unwrap_or("Audit finding");
                    let journal = p["journal_canonical"].as_str().unwrap_or("");
                    let year = p["year"]
                        .as_i64()
                        .map(|y| y.to_string())
                        .unwrap_or_default();
                    let venue = [journal, &year]
                        .into_iter()
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let summary = f["lay_summary"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| f["summary"].as_str())
                        .unwrap_or(DEFAULT_DESC);
                    meta.title = if venue.is_empty() {
                        format!("{} — {SITE_NAME}", truncate(headline, 72))
                    } else {
                        format!("{} ({venue}) — {SITE_NAME}", truncate(headline, 64))
                    };
                    meta.description = truncate(&format!("[Critical] {summary}"), 210);
                    meta.image_alt = truncate(headline, 120);
                }
                Ok::<Bytes, ApiError>(inject_html(&st.index_html, &meta, &initial))
            },
        )
        .await;

    match res {
        Ok(html) => html_bytes_response(StatusCode::OK, html, HTML_CACHE_CONTROL),
        Err(ApiError::Database(sqlx::Error::RowNotFound)) => {
            let meta = Meta {
                title: format!("Finding #{id} — {SITE_NAME}"),
                description: DEFAULT_DESC.to_owned(),
                url: format!("{}/finding/{id}", state.base_url),
                image: format!("{}/og/default.png", state.base_url),
                image_alt: format!("Audit Science finding #{id}"),
                og_type: "article",
            };
            html_bytes_response(
                StatusCode::NOT_FOUND,
                inject_html(&state.index_html, &meta, &[]),
                HTML_NOT_FOUND_CACHE,
            )
        }
        Err(_) => {
            let meta = Meta {
                title: format!("Finding #{id} — {SITE_NAME}"),
                description: DEFAULT_DESC.to_owned(),
                url: format!("{}/finding/{id}", state.base_url),
                image: format!("{}/og/default.png", state.base_url),
                image_alt: format!("Audit Science finding #{id}"),
                og_type: "article",
            };
            html_bytes_response(
                StatusCode::OK,
                inject_html(&state.index_html, &meta, &[]),
                "no-store",
            )
        }
    }
}

pub async fn paper_page(State(state): State<AppState>, Path(pmcid): Path<String>) -> Response {
    if !findings::is_valid_pmcid(&pmcid) {
        let meta = Meta {
            title: format!("Not Found — {SITE_NAME}"),
            description: DEFAULT_DESC.to_owned(),
            url: format!("{}/", state.base_url),
            image: format!("{}/og/default.png", state.base_url),
            image_alt: SITE_NAME.to_owned(),
            og_type: "website",
        };
        return html_bytes_response(
            StatusCode::NOT_FOUND,
            inject_html(&state.index_html, &meta, &[]),
            HTML_NOT_FOUND_CACHE,
        );
    }
    let cache_key = format!("html:paper:{pmcid}");
    if let Some(hit) = state.cache.entities.get(&cache_key) {
        return html_bytes_response(StatusCode::OK, hit, HTML_CACHE_CONTROL);
    }
    let st = state.clone();
    let pmcid_owned = pmcid.clone();
    let res = state
        .cache
        .entities
        .get_or_try_load(
            &cache_key,
            Duration::from_secs(180),
            Duration::from_secs(600),
            move || async move {
                let (ov, dos) = tokio::join!(
                    findings::overview_bytes(&st),
                    findings::paper_bytes(&st, &pmcid_owned),
                );
                let dos_bytes = dos?;
                let mut initial: Vec<(&str, &Bytes)> = Vec::new();
                if let Ok(ref b) = ov {
                    initial.push(("stats.overview", b));
                }
                let paper_key = format!("papers.get:{pmcid_owned}");
                let mut meta = Meta {
                    title: format!("{pmcid_owned} — {SITE_NAME}"),
                    description: DEFAULT_DESC.to_owned(),
                    url: format!("{}/paper/{pmcid_owned}", st.base_url),
                    image: format!("{}/og/paper/{pmcid_owned}.png", st.base_url),
                    image_alt: format!("Audit Science dossier for {pmcid_owned}"),
                    og_type: "article",
                };
                initial.push((&paper_key, &dos_bytes));
                if let Ok(v) = serde_json::from_slice::<Value>(&dos_bytes) {
                    let p = &v["paper"];
                    let title = p["title"].as_str().unwrap_or(&pmcid_owned);
                    let journal = p["journal_canonical"].as_str().unwrap_or("");
                    let year = p["year"]
                        .as_i64()
                        .map(|y| y.to_string())
                        .unwrap_or_default();
                    let cites = p["citations"].as_i64().unwrap_or(0);
                    let headline_n = v["headline_findings"]
                        .as_array()
                        .map(|a| a.len())
                        .unwrap_or(0);
                    let noun = if headline_n == 1 {
                        "critical finding"
                    } else {
                        "critical findings"
                    };
                    meta.title = format!("{} — {SITE_NAME}", truncate(title, 76));
                    meta.description = truncate(
                        &format!(
                            "{journal} ({year}, {} citations) · {headline_n} {noun} audited on Audit Science.",
                            format_number(cites)
                        ),
                        210,
                    );
                    meta.image_alt = truncate(title, 120);
                }
                Ok::<Bytes, ApiError>(inject_html(&st.index_html, &meta, &initial))
            },
        )
        .await;

    match res {
        Ok(html) => html_bytes_response(StatusCode::OK, html, HTML_CACHE_CONTROL),
        Err(ApiError::Database(sqlx::Error::RowNotFound)) => {
            let meta = Meta {
                title: format!("{pmcid} — {SITE_NAME}"),
                description: DEFAULT_DESC.to_owned(),
                url: format!("{}/paper/{pmcid}", state.base_url),
                image: format!("{}/og/default.png", state.base_url),
                image_alt: format!("Audit Science dossier for {pmcid}"),
                og_type: "article",
            };
            html_bytes_response(
                StatusCode::NOT_FOUND,
                inject_html(&state.index_html, &meta, &[]),
                HTML_NOT_FOUND_CACHE,
            )
        }
        Err(_) => {
            let meta = Meta {
                title: format!("{pmcid} — {SITE_NAME}"),
                description: DEFAULT_DESC.to_owned(),
                url: format!("{}/paper/{pmcid}", state.base_url),
                image: format!("{}/og/default.png", state.base_url),
                image_alt: format!("Audit Science dossier for {pmcid}"),
                og_type: "article",
            };
            html_bytes_response(
                StatusCode::OK,
                inject_html(&state.index_html, &meta, &[]),
                "no-store",
            )
        }
    }
}

fn wrap_lines(text: &str, max_chars: usize, max_lines: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for (idx, word) in words.iter().enumerate() {
        let candidate = if cur.is_empty() {
            (*word).to_owned()
        } else {
            format!("{cur} {word}")
        };
        if candidate.chars().count() <= max_chars || cur.is_empty() {
            cur = candidate;
        } else {
            lines.push(cur);
            if lines.len() >= max_lines {
                if let Some(last) = lines.last_mut() {
                    if !last.ends_with('…') {
                        *last = truncate(last, max_chars.saturating_sub(1));
                        if !last.ends_with('…') {
                            last.push('…');
                        }
                    }
                }
                return lines;
            }
            cur = (*word).to_owned();
        }
        if idx + 1 == words.len() && !cur.is_empty() {
            lines.push(cur);
            break;
        }
    }
    lines
}

fn render_svg_to_png(svg: &str, fonts: &Arc<usvg::fontdb::Database>) -> Result<Bytes, String> {
    let mut opt = usvg::Options::default();
    opt.fontdb = fonts.clone();
    opt.font_family = "Liberation Sans".to_owned();
    let tree = usvg::Tree::from_str(svg, &opt).map_err(|e| e.to_string())?;
    let mut pixmap = tiny_skia::Pixmap::new(1200, 630).ok_or_else(|| "pixmap alloc".to_owned())?;
    resvg::render(&tree, tiny_skia::Transform::default(), &mut pixmap.as_mut());
    let png = pixmap.encode_png().map_err(|e| e.to_string())?;
    Ok(Bytes::from(png))
}

async fn render_svg_to_png_bounded(
    state: &AppState,
    svg: String,
) -> Result<Bytes, ApiError> {
    let permit = tokio::time::timeout(
        Duration::from_secs(5),
        state.og_render_sem.clone().acquire_owned(),
    )
    .await
    .map_err(|_| ApiError::Busy)?
    .map_err(|_| ApiError::Busy)?;

    let fonts = state.fonts.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        render_svg_to_png(&svg, &fonts)
    })
    .await
    .map_err(|_| ApiError::Busy)?
    .map_err(|e| {
        tracing::error!(error = %e, "OG SVG->PNG render failed");
        ApiError::Busy
    })
}

fn og_sanitize(s: &str) -> String {
    // Normalize rare Unicode superscript/math glyphs missing from Liberation Sans
    // so rendered PNG social cards never show missing-glyph boxes.
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        let sup = |c: char| match c {
            '⁻' => Some('-'),
            '⁺' => Some('+'),
            '⁰' => Some('0'),
            '¹' => Some('1'),
            '²' => Some('2'),
            '³' => Some('3'),
            '⁴' => Some('4'),
            '⁵' => Some('5'),
            '⁶' => Some('6'),
            '⁷' => Some('7'),
            '⁸' => Some('8'),
            '⁹' => Some('9'),
            _ => None,
        };
        if let Some(d) = sup(ch) {
            out.push('^');
            out.push(d);
            while let Some(&next) = chars.peek() {
                if let Some(nd) = sup(next) {
                    out.push(nd);
                    chars.next();
                } else {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

// Match the 16 blades of the masthead mark in web/src/components/Mark.tsx.
fn brand_mark() -> String {
    (0..16)
        .map(|i| {
            format!(
                r##"<path d="M6.54 -.88 L17.52 7.35 14.98 11.70 6.54 .88Z" fill="#e74a23" transform="rotate({})"/>"##,
                i as f32 * 22.5
            )
        })
        .collect()
}

fn home_card_svg(counts: Option<&AuditCounts>) -> String {
    let mark = brand_mark();
    let Some(counts) = counts else {
        return format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630">
  <rect width="1200" height="630" fill="#fcf9ee"/>
  <g transform="translate(214 315) scale(3.4)">{mark}</g>
  <text x="312" y="352" font-family="Liberation Sans, sans-serif" font-weight="700" font-size="108" letter-spacing="-5" fill="#21172a">{SITE_NAME}</text>
</svg>"##
        );
    };
    let papers = format_number(counts.total_papers);
    let findings = format_number(counts.confirmed_findings);
    // Keep the two rows aligned as the counts gain digits and commas.
    let size = 111 * 7 / papers.len().max(findings.len()).max(7);
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630">
 <rect width="1200" height="630" fill="#fcf9ee"/>
 <g transform="translate(1208 310) scale(17)">{mark}</g>
 <g font-family="Liberation Sans, sans-serif" font-weight="700" fill="#21172a">
  <text x="64" y="163" font-size="125" letter-spacing="-7">{SITE_NAME}</text>
  <path d="M72 216H830M72 365H830" stroke="#b8afa6" stroke-width="3"/>
  <g font-family="Liberation Serif, serif" font-size="{size}" font-weight="400" letter-spacing="-5">
    <text x="66" y="324">{papers}</text>
    <text x="66" y="473" fill="#dc411c">{findings}</text>
  </g>
  <g font-size="51" font-weight="400" letter-spacing="-1">
    <text x="475" y="310">Papers audited</text>
    <text x="475" y="459">Critical findings</text>
  </g>
 </g>
</svg>"##
    )
}

/// Image pair for finding cards: the two panels exactly as the web "Crop overlap" step frames them.
struct CompareArt {
    /// Both tiles with their frames, captions, clip paths, (optional) tone filter and disclosure note.
    tiles_svg: String,
    /// What was done to panel B, e.g. "Aligned: rotated 8.9° clockwise, cropped to overlap".
    disclosure: String,
}

#[allow(clippy::too_many_arguments)]
fn build_card_svg(
    accent: &str,
    pill_bg: &str,
    pill_border: &str,
    pill_text: &str,
    secondary_pills: &[String],
    headline: &str,
    body: &str,
    footer_left: &str,
    footer_right: &str,
    art: Option<&CompareArt>,
) -> String {
    let headline_clean = og_sanitize(headline);
    let body_clean = og_sanitize(body);
    // With an image pair the copy moves to a narrower left column.
    let (h_chars, h_lines, h_size, h_step, h_y) = if art.is_some() { (25, 4, 38, 46, 234) } else { (40, 3, 48, 58, 244) };
    let (b_chars, b_lines, b_size, b_step) = if art.is_some() { (45, 3, 21, 30) } else { (74, 2, 24, 35) };
    let headline_lines = wrap_lines(&headline_clean, h_chars, h_lines);
    let body_lines = wrap_lines(&body_clean, b_chars, b_lines);
    let pill_right = if art.is_some() { 570.0 } else { 1124.0 };
    let pill_text = &if art.is_some() { truncate(pill_text, 40) } else { pill_text.to_owned() };

    let mut pills_svg = String::new();
    let main_cap = if art.is_some() { pill_right - 76.0 } else { 860.0 };
    let main_w = (pill_text.chars().count() as f32 * 10.6 + 34.0).min(main_cap);
    pills_svg.push_str(&format!(
        r##"<rect x="76" y="138" width="{main_w:.0}" height="38" rx="19" fill="{pill_bg}" stroke="{pill_border}" stroke-width="1.5"/>
        <text x="93" y="162" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="16" font-weight="700" fill="{accent}" letter-spacing="0.8">{}</text>"##,
        html_escape(&pill_text.to_uppercase())
    ));
    let mut x = 76.0 + main_w + 14.0;
    for sp in secondary_pills {
        let w = sp.chars().count() as f32 * 10.2 + 30.0;
        if x + w > pill_right {
            break;
        }
        pills_svg.push_str(&format!(
            r##"<rect x="{x:.0}" y="138" width="{w:.0}" height="38" rx="19" fill="#ffffff" stroke="#d9d8d0" stroke-width="1.5"/>
            <text x="{:.0}" y="162" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="15" font-weight="600" fill="#4f5663" letter-spacing="0.6">{}</text>"##,
            x + 15.0,
            html_escape(&sp.to_uppercase())
        ));
        x += w + 12.0;
    }

    let mut h_svg = String::new();
    let mut y = h_y;
    for line in &headline_lines {
        h_svg.push_str(&format!(
            r##"<text x="76" y="{y}" font-family="Liberation Serif, DejaVu Serif, Georgia, serif" font-size="{h_size}" font-weight="700" fill="#14181f">{}</text>"##,
            html_escape(line)
        ));
        y += h_step;
    }

    let mut b_svg = String::new();
    let mut by = y + 22;
    for line in &body_lines {
        b_svg.push_str(&format!(
            r##"<text x="76" y="{by}" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="{b_size}" font-weight="400" fill="#4f5663">{}</text>"##,
            html_escape(line)
        ));
        by += b_step;
    }

    let mark = brand_mark();
    let art_svg = art.map_or("", |a| a.tiles_svg.as_str());

    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <rect width="1200" height="630" fill="#f5f4ef"/>
  <rect x="36" y="36" width="1128" height="558" rx="18" fill="#ffffff" stroke="#e4e3db" stroke-width="2"/>
  <rect x="36" y="36" width="1128" height="9" rx="4" fill="{accent}"/>
  <g transform="translate(95 86)">{mark}</g>
  <text x="126" y="96" font-family="Liberation Sans, sans-serif" font-size="30" letter-spacing="-1" font-weight="700" fill="#21172a">{SITE_NAME}</text>
  <text x="1124" y="94" text-anchor="end" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="18" fill="#6b7280">audit.science</text>
  <line x1="76" y1="118" x2="1124" y2="118" stroke="#ecebe4" stroke-width="1.5"/>
  {pills_svg}
  {h_svg}
  {b_svg}
  {art_svg}
  <line x1="76" y1="518" x2="1124" y2="518" stroke="#ecebe4" stroke-width="1.5"/>
  <text x="76" y="558" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="22" font-weight="600" fill="#1f2530">{}</text>
  <text x="1124" y="558" text-anchor="end" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="19" fill="#6b7280">{}</text>
</svg>"##,
        html_escape(&truncate(footer_left, 56)),
        html_escape(&truncate(footer_right, 34)),
    )
}


// ── Image-comparison previews ────────────────────────────────────────────────
//
// Findings with `reader_brief.image_compare` show the two panels in the card. With a valid `align`
// both tiles frame the same region of panel A: the left tile is panel A cropped to the shared viewport,
// the right tile is panel B transformed by `align.matrix` (and tone-matched when `color_match` is
// present) and cropped to that same viewport, so every landmark sits at the same pixel in both tiles.
// Without `align` the raw panels are shown as published.

const COMPARE_X: f64 = 596.0;
const TILE_W: f64 = 255.0;
const TILE_GAP: f64 = 18.0;
const TILE_MAX_H: f64 = 290.0;
const COLUMN_TOP: f64 = 150.0;
const COLUMN_H: f64 = 350.0;
const CAPTION_DROP: f64 = 28.0;
const NOTE_DROP: f64 = 28.0;
const NOTE_STEP: f64 = 19.0;
// 15px mono is ~9px a glyph: 56 characters fill the 528px image column.
const NOTE_CHARS: usize = 56;
const PANEL_URL_PREFIX: &str = "https://storage.googleapis.com/mbuffett-science-audit-public/";
const PANEL_MAX_BYTES: usize = 8 * 1024 * 1024;
const PANEL_TIMEOUT: Duration = Duration::from_secs(5);

struct Panel {
    mime: &'static str,
    bytes: Vec<u8>,
}

impl Panel {
    fn data_uri(&self) -> String {
        format!(
            "data:{};base64,{}",
            self.mime,
            base64::engine::general_purpose::STANDARD.encode(&self.bytes)
        )
    }
}

fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn panel_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(PANEL_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent("audit-science-og/1.0")
            .build()
            .expect("HTTP client")
    })
}

/// Only our public proof bucket is fetched, so a finding can never make the server request arbitrary URLs.
async fn fetch_panel(url: &str) -> Option<Panel> {
    if !url.starts_with(PANEL_URL_PREFIX) || url.contains(['\\', '\n', '\r']) {
        return None;
    }
    let mut resp = panel_client().get(url).send().await.ok()?.error_for_status().ok()?;
    if resp.content_length().is_some_and(|n| n > PANEL_MAX_BYTES as u64) {
        return None;
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = resp.chunk().await.ok()? {
        if bytes.len() + chunk.len() > PANEL_MAX_BYTES {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    let mime = sniff_mime(&bytes)?;
    Some(Panel { mime, bytes })
}

fn short_label(label: &str, max: usize) -> String {
    og_sanitize(&truncate(label.trim(), max))
}

fn tile_frame(x: f64, y: f64, w: f64, h: f64) -> String {
    format!(
        r##"<rect x="{x:.1}" y="{y:.1}" width="{w:.1}" height="{h:.1}" rx="3" fill="#f3eee1" stroke="#d8d3c9" stroke-width="1.5"/>"##
    )
}

fn tile_caption(x: f64, y: f64, tag: &str, label: &str) -> String {
    format!(
        r##"<text x="{x:.1}" y="{y:.1}" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="15" font-weight="700" fill="#076e66">{tag}</text><text x="{:.1}" y="{y:.1}" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="15" fill="#4f5663">{}</text>"##,
        x + 24.0,
        html_escape(&short_label(label, 20)),
    )
}

struct TileLayout {
    scale: f64,
    w: f64,
    h: f64,
    top: f64,
    ax: f64,
    bx: f64,
}

/// Height of everything under the tiles: caption line, gap and the disclosure note.
fn under_tiles_height(note_lines: usize) -> f64 {
    CAPTION_DROP + NOTE_DROP + NOTE_STEP * (note_lines.max(1) - 1) as f64 + 4.0
}

/// Both tiles show the shared viewport at one scale, side by side; tiles, captions and note are
/// centred together in the right-hand column.
fn aligned_tile_layout(v: Rect, disclosure: &str) -> TileLayout {
    let note_lines = wrap_lines(disclosure, NOTE_CHARS, 2).len();
    let scale = (TILE_W / v.w).min(TILE_MAX_H / v.h);
    let (w, h) = (v.w * scale, v.h * scale);
    TileLayout {
        scale,
        w,
        h,
        top: COLUMN_TOP + (COLUMN_H - h - under_tiles_height(note_lines)) / 2.0,
        ax: COMPARE_X + (TILE_W - w) / 2.0,
        bx: COMPARE_X + TILE_W + TILE_GAP + (TILE_W - w) / 2.0,
    }
}

/// Up to two lines of disclosure text under the captions.
fn note_svg(x: f64, y0: f64, text: &str) -> (String, usize) {
    let lines = wrap_lines(text, NOTE_CHARS, 2);
    let svg = lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            format!(
                r##"<text x="{x:.1}" y="{:.1}" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="15" fill="#4f5663">{}</text>"##,
                y0 + NOTE_STEP * i as f64,
                html_escape(line)
            )
        })
        .collect();
    (svg, lines.len())
}

/// Builds the image pair for a card from `image_compare` and the two fetched panels.
fn compare_art(ic: &Value, a: &Panel, b: &Panel) -> CompareArt {
    let label_a = ic["panel_a_label"].as_str().unwrap_or("Panel A");
    let label_b = ic["panel_b_label"].as_str().unwrap_or("Panel B");
    let (uri_a, uri_b) = (a.data_uri(), b.data_uri());
    let right_x = COMPARE_X + TILE_W + TILE_GAP;

    let aligned = ic
        .get("align")
        .and_then(AlignSpec::parse)
        .and_then(|spec| align::plan(&spec).map(|plan| (spec, plan)));

    if let Some((spec, plan)) = aligned {
        let v: Rect = plan.viewport;
        // "Aligned:" already says it; a trailing ", aligned" or a bare "aligned" would just repeat it.
        let what = plan.summary.strip_suffix(", aligned").unwrap_or(&plan.summary);
        let what = if what == "aligned" { "same framing" } else { what };
        let disclosure = og_sanitize(&format!("Aligned: {what}"));
        let TileLayout { scale, w, h, top, ax, bx } = aligned_tile_layout(v, &disclosure);
        let (note, _) = note_svg(COMPARE_X, top + h + CAPTION_DROP + NOTE_DROP, &disclosure);
        let m = align::tile_matrix(&spec.matrix, v, scale);
        let (filter_def, filter_attr) = match &spec.color_match {
            Some(cm) => (
                format!(
                    r##"<filter id="cm-tone" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB"><feColorMatrix type="matrix" values="{}"/></filter>"##,
                    cm.fe_color_matrix.iter().map(|n| format!("{n:.4}")).collect::<Vec<_>>().join(" ")
                ),
                r##" filter="url(#cm-tone)""##,
            ),
            None => (String::new(), ""),
        };
        let a_matrix = [scale, 0.0, 0.0, scale, -v.x * scale, -v.y * scale];
        let tiles_svg = format!(
            r##"<defs><clipPath id="cm-clip"><rect x="0" y="0" width="{w:.2}" height="{h:.2}"/></clipPath>{filter_def}</defs>
  {frame_a}{frame_b}
  <g transform="translate({ax:.2} {top:.2})"><g clip-path="url(#cm-clip)"><image x="0" y="0" width="{aw}" height="{ah}" preserveAspectRatio="none" transform="matrix({})" href="{uri_a}"/></g></g>
  <g transform="translate({bx:.2} {top:.2})"><g clip-path="url(#cm-clip)"><image x="0" y="0" width="{bw}" height="{bh}" preserveAspectRatio="none" transform="matrix({})"{filter_attr} href="{uri_b}"/></g></g>
  {cap_a}{cap_b}{note}"##,
            matrix_attr(&a_matrix),
            matrix_attr(&m),
            aw = spec.a_w,
            ah = spec.a_h,
            bw = spec.b_w,
            bh = spec.b_h,
            frame_a = tile_frame(ax - 1.0, top - 1.0, w + 2.0, h + 2.0),
            frame_b = tile_frame(bx - 1.0, top - 1.0, w + 2.0, h + 2.0),
            cap_a = tile_caption(COMPARE_X, top + h + CAPTION_DROP, "A", label_a),
            cap_b = tile_caption(right_x, top + h + CAPTION_DROP, "B", label_b),
        );
        return CompareArt { tiles_svg, disclosure };
    }

    // Raw panels are fitted (never cropped) into equal boxes.
    let box_h = TILE_W * 0.86;
    let top = COLUMN_TOP + (COLUMN_H - box_h - under_tiles_height(1)) / 2.0;
    let tile = |x: f64, uri: &str| {
        format!(
            r##"{}<image x="{x:.1}" y="{top:.1}" width="{TILE_W}" height="{box_h:.1}" preserveAspectRatio="xMidYMid meet" href="{uri}"/>"##,
            tile_frame(x, top, TILE_W, box_h)
        )
    };
    let disclosure = "Panels shown as published".to_owned();
    let (note, _) = note_svg(COMPARE_X, top + box_h + CAPTION_DROP + NOTE_DROP, &disclosure);
    let tiles_svg = format!(
        "{}{}{}{}{note}",
        tile(COMPARE_X, &uri_a),
        tile(right_x, &uri_b),
        tile_caption(COMPARE_X, top + box_h + CAPTION_DROP, "A", label_a),
        tile_caption(right_x, top + box_h + CAPTION_DROP, "B", label_b),
    );
    CompareArt { tiles_svg, disclosure }
}

fn matrix_attr(m: &align::Mat) -> String {
    m.iter().map(|v| format!("{v:.5}")).collect::<Vec<_>>().join(" ")
}

/// Fetches both panels and builds the card art; `None` (plain text card) when anything is missing or slow.
async fn load_compare_art(ic: &Value) -> Option<CompareArt> {
    let url_a = ic["panel_a_url"].as_str()?;
    let url_b = ic["panel_b_url"].as_str()?;
    let both = async { tokio::join!(fetch_panel(url_a), fetch_panel(url_b)) };
    let (a, b) = tokio::time::timeout(PANEL_TIMEOUT + Duration::from_secs(1), both).await.ok()?;
    Some(compare_art(ic, &a?, &b?))
}

fn png_response(bytes: Bytes) -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("image/png")),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(PNG_CACHE_CONTROL),
            ),
        ],
        bytes,
    )
        .into_response()
}

fn og_not_found() -> Response {
    (
        StatusCode::NOT_FOUND,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            ),
            (
                header::CACHE_CONTROL,
                HeaderValue::from_static(HTML_NOT_FOUND_CACHE),
            ),
        ],
        "Not found",
    )
        .into_response()
}

pub async fn og_default(State(state): State<AppState>) -> Response {
    // Only server-side counts determine the rendered content and cache key.
    // The URL version lets link crawlers pick up a new image on their next fetch.
    let counts = findings::overview_bytes(&state)
        .await
        .ok()
        .and_then(|b| AuditCounts::parse(&b));
    let key = match &counts {
        Some(c) => format!("og:default:{}", c.version()),
        None => "og:default:brand".to_owned(),
    };
    let st = state.clone();
    match get_or_load_swr(
        &state.cache.og_png,
        &key,
        Duration::from_secs(3600),
        Duration::from_secs(86400),
        move || async move {
            render_svg_to_png_bounded(&st, home_card_svg(counts.as_ref())).await
        },
    )
    .await
    {
        Ok(png) => png_response(png),
        Err(e) => e.into_response(),
    }
}

/// The finding card for `GET /og/finding/{id}.png`; `v` is the `findings.get` payload.
async fn finding_card_svg(id: i64, v: &Value) -> String {
    let f = &v["finding"];
    let p = &v["paper"];
    let (accent, bg, border) = ("#b42336", "#fce4e8", "#e6b2bc");
    let pill = format!(
        "Critical · {}",
        label(f["issue_type"].as_str().unwrap_or("discrepancy"))
    );
    let mut extras = Vec::new();
    if f["is_retracted"].as_bool() == Some(true) {
        extras.push("Retracted".to_owned());
    }
    if let Some(g) = p["impact_grade"].as_str() {
        extras.push(format!("Grade {g}"));
    }
    let headline = f["lay_title"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| f["title"].as_str())
        .unwrap_or("Verified audit finding");
    let summary = f["lay_summary"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| f["summary"].as_str())
        .unwrap_or(DEFAULT_DESC);
    let journal = p["journal_canonical"]
        .as_str()
        .unwrap_or("Published article");
    let year = p["year"]
        .as_i64()
        .map(|y| format!(" · {y}"))
        .unwrap_or_default();
    let cites = p["citations"]
        .as_i64()
        .map(|c| format!(" · {} citations", format_number(c)))
        .unwrap_or_default();
    let footer_left = format!("{journal}{year}{cites}");
    let pmcid = p["pmcid"].as_str().unwrap_or("");
    let footer_right = format!("{pmcid} · Finding #{id}");

    let art = match f["evidence_json"]["reader_brief"].get("image_compare") {
        Some(ic) if ic.is_object() => load_compare_art(ic).await,
        _ => None,
    };
    if let Some(art) = &art {
        tracing::debug!(finding = id, disclosure = %art.disclosure, "OG card with panel pair");
    }
    build_card_svg(
        accent,
        bg,
        border,
        &pill,
        &extras,
        headline,
        summary,
        &footer_left,
        &footer_right,
        art.as_ref(),
    )
}

pub async fn og_finding(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Response {
    let Some(id_str) = raw.strip_suffix(".png") else {
        return og_not_found();
    };
    let Ok(id) = id_str.parse::<i64>() else {
        return og_not_found();
    };
    if id <= 0 {
        return og_not_found();
    }
    let cache_key = format!("og:finding:{id}");
    if let Some(hit) = state.cache.og_png.get(&cache_key) {
        return png_response(hit);
    }
    let neg_key = format!("rpc:findings.get:{id}");
    if state.cache.negative.contains(&neg_key) {
        return og_not_found();
    }
    let ip = extract_client_ip(&headers, state.trusted_proxy_hops);
    if let Err(retry) = state.expensive_limiter.check(&ip, 1.0) {
        return ApiError::RateLimited(retry).into_response();
    }

    let st = state.clone();
    let res = state
        .cache
        .og_png
        .get_or_try_load(
            &cache_key,
            Duration::from_secs(3600),
            Duration::from_secs(86400),
            move || async move {
                let bytes = findings::detail_bytes(&st, id).await?;
                let v: Value = serde_json::from_slice(&bytes)
                    .map_err(|_| ApiError::Database(sqlx::Error::RowNotFound))?;
                let svg = finding_card_svg(id, &v).await;
                render_svg_to_png_bounded(&st, svg).await
            },
        )
        .await;

    match res {
        Ok(png) => png_response(png),
        Err(ApiError::Database(sqlx::Error::RowNotFound)) => og_not_found(),
        Err(e) => e.into_response(),
    }
}

pub async fn og_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(raw): Path<String>,
) -> Response {
    let Some(pmcid) = raw.strip_suffix(".png") else {
        return og_not_found();
    };
    if !findings::is_valid_pmcid(pmcid) {
        return og_not_found();
    }
    let cache_key = format!("og:paper:{pmcid}");
    if let Some(hit) = state.cache.og_png.get(&cache_key) {
        return png_response(hit);
    }
    let neg_key = format!("rpc:papers.get:{pmcid}");
    if state.cache.negative.contains(&neg_key) {
        return og_not_found();
    }
    let ip = extract_client_ip(&headers, state.trusted_proxy_hops);
    if let Err(retry) = state.expensive_limiter.check(&ip, 1.0) {
        return ApiError::RateLimited(retry).into_response();
    }

    let st = state.clone();
    let pmcid_owned = pmcid.to_owned();
    let res = state
        .cache
        .og_png
        .get_or_try_load(
            &cache_key,
            Duration::from_secs(3600),
            Duration::from_secs(86400),
            move || async move {
                let bytes = findings::paper_bytes(&st, &pmcid_owned).await?;
                let v: Value = serde_json::from_slice(&bytes)
                    .map_err(|_| ApiError::Database(sqlx::Error::RowNotFound))?;
                let p = &v["paper"];
                let headline_n = v["headline_findings"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                let (accent, bg, border) = ("#b42336", "#fce4e8", "#e6b2bc");
                let pill = format!(
                    "Paper dossier · {} critical {}",
                    headline_n,
                    if headline_n == 1 {
                        "finding"
                    } else {
                        "findings"
                    }
                );
                let mut extras = Vec::new();
                if let Some(g) = p["impact_grade"].as_str() {
                    extras.push(format!("Grade {g}"));
                }
                let title = p["title"].as_str().unwrap_or(&pmcid_owned);
                let summary = p["impact_summary"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Inspect every independently verified finding, evidence summary, and review record for this paper.");
                let journal = p["journal_canonical"].as_str().unwrap_or("");
                let year = p["year"]
                    .as_i64()
                    .map(|y| format!(" · {y}"))
                    .unwrap_or_default();
                let cites = p["citations"]
                    .as_i64()
                    .map(|c| format!(" · {} citations", format_number(c)))
                    .unwrap_or_default();
                let svg = build_card_svg(
                    accent,
                    bg,
                    border,
                    &pill,
                    &extras,
                    title,
                    summary,
                    &format!("{journal}{year}{cites}"),
                    &pmcid_owned,
                    None,
                );
                render_svg_to_png_bounded(&st, svg).await
            },
        )
        .await;

    match res {
        Ok(png) => png_response(png),
        Err(ApiError::Database(sqlx::Error::RowNotFound)) => og_not_found(),
        Err(e) => e.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_preview_uses_public_findings_total_and_tracks_changes() {
        let counts = AuditCounts::parse(
            br#"{"total_papers":252595,"confirmed_findings":4035,"confirmed_critical":311,"total_findings":4636}"#,
        )
        .unwrap();
        let meta = home_meta("https://example.org", Some(&counts));
        let html = inject_html("<head><title>Audit Science</title></head>", &meta, &[]);
        let html = std::str::from_utf8(&html).unwrap();
        assert_eq!(html.matches("<title>").count(), 1);
        assert!(html.contains(&format!("<title>{DEFAULT_TITLE}</title>")));
        assert_eq!(html.matches(r#"content="What peer review missed""#).count(), 2);
        assert_eq!(html.matches("name=\"description\"").count(), 1);
        assert_eq!(html.matches("default.png?v=252595-4035").count(), 2);
        assert_eq!(html.matches("252,595 papers audited, 4,035 critical findings").count(), 2);
        let svg = home_card_svg(Some(&counts));
        assert!(svg.contains(">252,595</text>") && svg.contains(">4,035</text>"));
        assert!(svg.contains(">Critical findings</text>"));
        let next = AuditCounts { confirmed_findings: 4036, ..counts };
        assert_ne!(meta.image, home_meta("https://example.org", Some(&next)).image);
        let png = render_svg_to_png(&svg, &load_fonts()).unwrap();
        let image = tiny_skia::Pixmap::decode_png(&png).unwrap();
        assert_eq!((image.width(), image.height()), (1200, 630));
    }

    #[test]
    fn missing_stats_never_imply_zero_findings() {
        assert!(AuditCounts::parse(br#"{"total_papers":252595}"#).is_none());
        assert!(AuditCounts::parse(br#"{"total_papers":0,"confirmed_findings":0}"#).is_none());
        let svg = home_card_svg(None);
        assert!(svg.contains(SITE_NAME));
        assert!(!svg.contains("Critical findings"));
    }

    #[test]
    fn renders_crisp_og_png_and_escapes_html_script() {
        let fonts = load_fonts();
        let svg = build_card_svg(
            "#b42336",
            "#fce4e8",
            "#e6b2bc",
            "Critical · Synthetic or PRNG data",
            &["Grade S".into()],
            "All 6,396 adult-mouse muscle fiber sizes match a hidden formula",
            "Every fiber measurement and blank cell is reproduced to machine precision.",
            "Nature Aging · 2025 · 35 citations",
            "PMC12350153 · Finding #1043",
            None,
        );
        let png = render_svg_to_png(&svg, &fonts).expect("PNG render");
        assert!(svg.contains("audit.science"));
        assert!(svg.contains(SITE_NAME));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.len() > 2000);

        let escaped = json_script_escape(r#"{"x":"</script><img onerror=1>&\u2028"}"#);
        assert!(!escaped.contains("</script>"));
        assert!(!escaped.contains('&'));
    }

    // ── image-comparison previews ───────────────────────────────────────────

    /// A smooth, feature-rich field standing in for the photographed specimen, in panel A's pixel space.
    fn specimen(x: f64, y: f64) -> [u8; 3] {
        let r = 128.0 + 110.0 * (x / 17.0).sin() * (y / 23.0).cos();
        let g = 128.0 + 110.0 * ((x + y) / 31.0).sin();
        let b = 128.0 + 110.0 * ((x - 2.0 * y) / 19.0).cos() + 12.0 * (x / 5.0).sin();
        [r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]
    }

    fn panel_from(w: u32, h: u32, f: impl Fn(f64, f64) -> [u8; 3]) -> Panel {
        let mut pm = tiny_skia::Pixmap::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = f(x as f64 + 0.5, y as f64 + 0.5);
                let i = ((y * w + x) * 4) as usize;
                pm.data_mut()[i..i + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
        Panel { mime: "image/png", bytes: pm.encode_png().unwrap() }
    }

    /// Panel A is the specimen; panel B photographs it through `matrix` (B pixel q shows A point M·q).
    fn synthetic_pair(matrix: [f64; 6], size_b: (u32, u32), tone: impl Fn([u8; 3]) -> [u8; 3]) -> (Panel, Panel) {
        let a = panel_from(300, 220, specimen);
        let b = panel_from(size_b.0, size_b.1, |x, y| {
            tone(specimen(matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5]))
        });
        (a, b)
    }

    fn ic_json(matrix: [f64; 6], size_b: (u32, u32), color: Option<[f64; 20]>) -> Value {
        let mut ic = serde_json::json!({
            "panel_a_label": "Fig. 4A · OB IN 5d (BAsyn/Saline)",
            "panel_b_label": "Fig. 4A · OB IN 20d (WT/MPTP)",
            "panel_a_url": "x", "panel_b_url": "y",
            "align": {"a_w": 300, "a_h": 220, "b_w": size_b.0, "b_h": size_b.1, "matrix": matrix},
        });
        if let Some(fe) = color {
            ic["align"]["color_match"] = serde_json::json!({"fe_color_matrix": fe, "note": "inverted polarity"});
        }
        ic
    }

    fn render_card(art: Option<&CompareArt>) -> tiny_skia::Pixmap {
        let svg = build_card_svg(
            "#b42336", "#fce4e8", "#e6b2bc", "Critical · Image duplication", &[], "Two panels show the same tissue",
            "One panel is a rotated copy of the other.", "PLOS ONE · 2012", "PMC3813626 · Finding #10111", art,
        );
        tiny_skia::Pixmap::decode_png(&render_svg_to_png(&svg, &load_fonts()).unwrap()).unwrap()
    }

    /// Mean absolute RGB difference (0–255) between the left and right tile interiors.
    fn tile_difference(img: &tiny_skia::Pixmap, l: &TileLayout) -> f64 {
        let (mut sum, mut n) = (0.0, 0.0);
        let margin = 6.0;
        let mut y = l.top + margin;
        while y < l.top + l.h - margin {
            let mut x = margin;
            while x < l.w - margin {
                let at = |origin: f64| {
                    let p = img.pixel((origin + x) as u32, y as u32).unwrap();
                    [p.red() as f64, p.green() as f64, p.blue() as f64]
                };
                let (pa, pb) = (at(l.ax), at(l.bx));
                sum += (0..3).map(|c| (pa[c] - pb[c]).abs()).sum::<f64>() / 3.0;
                n += 1.0;
                x += 3.0;
            }
            y += 3.0;
        }
        sum / n
    }

    const ROT_M: [f64; 6] = [0.98791, 0.1554, -0.1554, 0.98791, 40.0, -20.0];

    #[test]
    fn aligned_tiles_show_the_same_landmarks_for_a_rotated_panel() {
        let (a, b) = synthetic_pair(ROT_M, (310, 220), |c| c);
        let ic = ic_json(ROT_M, (310, 220), None);
        let art = compare_art(&ic, &a, &b);
        assert!(art.tiles_svg.contains("matrix("), "panel B is transformed by align.matrix");
        assert!(art.tiles_svg.contains("clip-path"));
        assert_eq!(art.disclosure, "Aligned: rotated 8.9° clockwise, cropped to overlap");
        let plan = align::plan(&AlignSpec::parse(&ic["align"]).unwrap()).unwrap();
        let layout = aligned_tile_layout(plan.viewport, &art.disclosure);
        let img = render_card(Some(&art));
        let aligned = tile_difference(&img, &layout);
        assert!(aligned < 14.0, "tiles agree pixel for pixel: {aligned}");

        // A control that skips the transform (raw B in the same framing) must disagree clearly.
        let identity_ic = {
            let mut v = ic.clone();
            v["align"]["matrix"] = serde_json::json!([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            v
        };
        let wrong = compare_art(&identity_ic, &a, &b);
        let wrong_plan = align::plan(&AlignSpec::parse(&identity_ic["align"]).unwrap()).unwrap();
        let wrong_diff = tile_difference(&render_card(Some(&wrong)), &aligned_tile_layout(wrong_plan.viewport, &wrong.disclosure));
        assert!(wrong_diff > aligned * 2.5 && wrong_diff > 30.0, "control {wrong_diff} vs {aligned}");
    }

    #[test]
    fn mirrored_and_quarter_turn_panels_align() {
        // Horizontal mirror: B pixel (x, y) shows A point (W − x, y).
        let mirror = [-1.0, 0.0, 0.0, 1.0, 300.0, 0.0];
        // Quarter turn: B pixel (x, y) shows A point (y, 220 − x) → matrix [0, -1, 1, 0, 0, 220].
        let quarter = [0.0, -1.0, 1.0, 0.0, 0.0, 220.0];
        for (m, size, summary) in [
            (mirror, (300, 220), "mirrored"),
            (quarter, (220, 220), "rotated 90° counter-clockwise, cropped to overlap"),
        ] {
            let (a, b) = synthetic_pair(m, size, |c| c);
            let ic = ic_json(m, size, None);
            let art = compare_art(&ic, &a, &b);
            assert_eq!(art.disclosure, format!("Aligned: {summary}"));
            let plan = align::plan(&AlignSpec::parse(&ic["align"]).unwrap()).unwrap();
            let diff = tile_difference(&render_card(Some(&art)), &aligned_tile_layout(plan.viewport, &art.disclosure));
            assert!(diff < 14.0, "{summary}: {diff}");
        }
    }

    #[test]
    fn color_match_filter_renders_in_resvg() {
        // Panel B is photographed with inverted polarity; the feColorMatrix undoes it (offsets on a 0–1 scale).
        let invert: [f64; 20] = [
            -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let (a, b) = synthetic_pair(ROT_M, (310, 220), |[r, g, b]| [255 - r, 255 - g, 255 - b]);
        let plan = align::plan(&AlignSpec::parse(&ic_json(ROT_M, (310, 220), None)["align"]).unwrap()).unwrap();

        let matched = compare_art(&ic_json(ROT_M, (310, 220), Some(invert)), &a, &b);
        assert!(matched.tiles_svg.contains("feColorMatrix") && matched.tiles_svg.contains(r#"color-interpolation-filters="sRGB""#));
        assert_eq!(matched.disclosure, "Aligned: rotated 8.9° clockwise, cropped to overlap, tone matched");
        let plain = compare_art(&ic_json(ROT_M, (310, 220), None), &a, &b);
        let with = tile_difference(&render_card(Some(&matched)), &aligned_tile_layout(plan.viewport, &matched.disclosure));
        let without = tile_difference(&render_card(Some(&plain)), &aligned_tile_layout(plan.viewport, &plain.disclosure));
        assert!(with < 18.0, "tone-matched tiles agree: {with}");
        assert!(without > 60.0, "without the filter the inverted panel clearly differs: {without}");
    }

    #[test]
    fn missing_or_invalid_align_falls_back_to_raw_panels() {
        let (a, b) = synthetic_pair(ROT_M, (310, 220), |c| c);
        for align in [serde_json::Value::Null, serde_json::json!({"a_w": 1}), serde_json::json!({"a_w":10,"a_h":10,"b_w":10,"b_h":10,"matrix":[1,1,1,1,0,0]})] {
            let mut ic = ic_json(ROT_M, (310, 220), None);
            ic["align"] = align;
            let art = compare_art(&ic, &a, &b);
            assert!(!art.tiles_svg.contains("matrix("), "raw panels are not transformed");
            assert!(art.tiles_svg.contains(r#"preserveAspectRatio="xMidYMid meet""#), "never cropped");
            assert_eq!(art.disclosure, "Panels shown as published");
            let card = render_card(Some(&art));
            assert_eq!((card.width(), card.height()), (1200, 630));
        }
        let mut no_key = ic_json(ROT_M, (310, 220), None);
        no_key.as_object_mut().unwrap().remove("align");
        assert_eq!(compare_art(&no_key, &a, &b).disclosure, "Panels shown as published");
    }

    #[test]
    fn disjoint_panels_fall_back_to_raw() {
        let (a, b) = synthetic_pair(ROT_M, (310, 220), |c| c);
        let ic = ic_json([1.0, 0.0, 0.0, 1.0, 5000.0, 5000.0], (310, 220), None);
        assert_eq!(compare_art(&ic, &a, &b).disclosure, "Panels shown as published");
    }

    #[test]
    fn cards_without_images_are_unchanged_and_image_cards_keep_copy_clear_of_the_tiles() {
        let plain = build_card_svg(
            "#b42336", "#fce4e8", "#e6b2bc", "Critical · Image duplication", &["Grade S".into()],
            "Headline", "Body copy.", "Journal", "PMC1 · Finding #1", None,
        );
        assert!(!plain.contains("<image") && !plain.contains("Aligned:"));
        let (a, b) = synthetic_pair(ROT_M, (310, 220), |c| c);
        let art = compare_art(&ic_json(ROT_M, (310, 220), None), &a, &b);
        let long = "Critical · A very long issue type label that would run under the images";
        let svg = build_card_svg(
            "#b42336", "#fce4e8", "#e6b2bc", long, &["Retracted".into(), "Grade S".into()],
            "A deliberately long headline that needs several lines to say what happened here",
            "A long body sentence repeated so the copy column has to wrap onto more than one line, again and again.",
            "Journal", "PMC1 · Finding #1", Some(&art),
        );
        // Pills never reach into the image column.
        for cap in svg.split(r#"<rect x=""#).skip(3).take(3) {
            if let Some((x, rest)) = cap.split_once('"') {
                if let Ok(x) = x.parse::<f64>() {
                    if x < COMPARE_X - 20.0 {
                        let w: f64 = rest.split(r#"width=""#).nth(1).and_then(|t| t.split('"').next()).and_then(|t| t.parse().ok()).unwrap_or(0.0);
                        assert!(x + w <= 575.0, "pill at {x} width {w}");
                    }
                }
            }
        }
        assert!(svg.contains("Aligned: rotated 8.9° clockwise, cropped to overlap"));
        let card = render_card(Some(&art));
        // Image column pixels differ from the empty card, and the left copy column is untouched by them.
        let empty = render_card(None);
        assert_ne!(card.pixel(800, 300).unwrap(), empty.pixel(800, 300).unwrap());
    }

    #[test]
    fn only_our_proof_bucket_is_ever_fetched() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        for url in [
            "http://storage.googleapis.com/mbuffett-science-audit-public/x.png",
            "https://example.com/x.png",
            "https://storage.googleapis.com/other-bucket/x.png",
            "https://storage.googleapis.com.evil.example/mbuffett-science-audit-public/x.png",
            "file:///etc/passwd",
            "http://169.254.169.254/",
        ] {
            assert!(rt.block_on(fetch_panel(url)).is_none(), "{url}");
        }
    }

    #[test]
    fn sniffs_image_types_from_bytes() {
        assert_eq!(sniff_mime(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
        assert_eq!(sniff_mime(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 0]), Some("image/jpeg"));
        assert_eq!(sniff_mime(b"RIFF\0\0\0\0WEBPVP8 "), Some("image/webp"));
        assert_eq!(sniff_mime(b"<svg xmlns='http://www.w3.org/2000/svg'/>"), None);
        assert_eq!(sniff_mime(b""), None);
    }

    #[test]
    fn disclosure_never_repeats_itself() {
        let (a, b) = synthetic_pair([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], (300, 220), |c| c);
        let same = compare_art(&ic_json([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], (300, 220), None), &a, &b);
        assert_eq!(same.disclosure, "Aligned: same framing");
        let (a, b) = synthetic_pair([-0.97, 0.0, 0.0, 0.97, 291.0, 0.0], (300, 220), |c| c);
        let mirrored = compare_art(&ic_json([-0.97, 0.0, 0.0, 0.97, 291.0, 0.0], (300, 220), None), &a, &b);
        assert_eq!(mirrored.disclosure, "Aligned: mirrored, scaled");
    }

    /// Renders a real finding's card from a saved `findings.get` payload, fetching its panels over the network:
    /// `OG_PREVIEW_JSON=detail.json OG_PREVIEW_OUT=card.png cargo test -p science-audit-api render_live_preview -- --ignored`
    #[tokio::test]
    #[ignore = "needs network access and OG_PREVIEW_JSON/OG_PREVIEW_OUT"]
    async fn render_live_preview() {
        let json = std::env::var("OG_PREVIEW_JSON").expect("OG_PREVIEW_JSON");
        let out = std::env::var("OG_PREVIEW_OUT").expect("OG_PREVIEW_OUT");
        let v: Value = serde_json::from_str(&std::fs::read_to_string(json).unwrap()).unwrap();
        let id = v["finding"]["id"].as_i64().unwrap();
        let svg = finding_card_svg(id, &v).await;
        assert!(svg.contains("<image"), "panels were fetched and embedded");
        std::fs::write(out, render_svg_to_png(&svg, &load_fonts()).unwrap()).unwrap();
    }
}
