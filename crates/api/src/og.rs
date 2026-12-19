use crate::{
    ApiError, AppState, analytics, cache::get_or_load_swr, findings, ratelimit::extract_client_ip,
    scorecard,
};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use resvg::{tiny_skia, usvg};
use serde_json::Value;
use std::{sync::Arc, time::Duration};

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
) -> String {
    let headline_clean = og_sanitize(headline);
    let body_clean = og_sanitize(body);
    let headline_lines = wrap_lines(&headline_clean, 40, 3);
    let body_lines = wrap_lines(&body_clean, 74, 2);

    let mut pills_svg = String::new();
    let main_w = (pill_text.chars().count() as f32 * 10.6 + 34.0).min(860.0);
    pills_svg.push_str(&format!(
        r##"<rect x="76" y="138" width="{main_w:.0}" height="38" rx="19" fill="{pill_bg}" stroke="{pill_border}" stroke-width="1.5"/>
        <text x="93" y="162" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="16" font-weight="700" fill="{accent}" letter-spacing="0.8">{}</text>"##,
        html_escape(&pill_text.to_uppercase())
    ));
    let mut x = 76.0 + main_w + 14.0;
    for sp in secondary_pills {
        let w = sp.chars().count() as f32 * 10.2 + 30.0;
        if x + w > 1124.0 {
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
    let mut y = 244;
    for line in &headline_lines {
        h_svg.push_str(&format!(
            r##"<text x="76" y="{y}" font-family="Liberation Serif, DejaVu Serif, Georgia, serif" font-size="48" font-weight="700" fill="#14181f">{}</text>"##,
            html_escape(line)
        ));
        y += 58;
    }

    let mut b_svg = String::new();
    let mut by = y + 22;
    for line in &body_lines {
        b_svg.push_str(&format!(
            r##"<text x="76" y="{by}" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="24" font-weight="400" fill="#4f5663">{}</text>"##,
            html_escape(line)
        ));
        by += 35;
    }

    let mark = brand_mark();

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
  <line x1="76" y1="518" x2="1124" y2="518" stroke="#ecebe4" stroke-width="1.5"/>
  <text x="76" y="558" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="22" font-weight="600" fill="#1f2530">{}</text>
  <text x="1124" y="558" text-anchor="end" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="19" fill="#6b7280">{}</text>
</svg>"##,
        html_escape(&truncate(footer_left, 56)),
        html_escape(&truncate(footer_right, 34)),
    )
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

                let svg = build_card_svg(
                    accent,
                    bg,
                    border,
                    &pill,
                    &extras,
                    headline,
                    summary,
                    &footer_left,
                    &footer_right,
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
}
