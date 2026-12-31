use crate::{
    ApiError, AppState,
    align::{self, AlignSpec, Rect},
    analytics,
    cache::get_or_load_swr,
    doi::{self, DoiLookupResponse, DoiStatus},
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

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clean_doi(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("https://doi.org/")
        .or_else(|| trimmed.strip_prefix("http://doi.org/"))
        .or_else(|| trimmed.strip_prefix("https://dx.doi.org/"))
        .or_else(|| trimmed.strip_prefix("http://dx.doi.org/"))
        .or_else(|| trimmed.strip_prefix("doi:"))
        .unwrap_or(trimmed)
        .trim();
    (!stripped.is_empty()).then(|| stripped.to_owned())
}

fn build_scholarly_article_ld(
    title: &str,
    doi_opt: Option<&str>,
    journal: &str,
    year: Option<i64>,
    authors: &[String],
) -> Value {
    let mut article = serde_json::Map::new();
    article.insert("@type".into(), Value::String("ScholarlyArticle".into()));
    if !title.is_empty() {
        article.insert("name".into(), Value::String(title.to_owned()));
        article.insert("headline".into(), Value::String(title.to_owned()));
    }
    if let Some(d) = doi_opt {
        let doi_url = format!("https://doi.org/{d}");
        article.insert("identifier".into(), Value::String(doi_url.clone()));
        article.insert("sameAs".into(), Value::String(doi_url.clone()));
        article.insert("url".into(), Value::String(doi_url));
    }
    if !authors.is_empty() {
        let people: Vec<Value> = authors
            .iter()
            .take(50)
            .map(|name| {
                serde_json::json!({
                    "@type": "Person",
                    "name": name,
                })
            })
            .collect();
        article.insert("author".into(), Value::Array(people));
    }
    if !journal.is_empty() {
        article.insert(
            "isPartOf".into(),
            serde_json::json!({
                "@type": "Periodical",
                "name": journal,
            }),
        );
    }
    if let Some(y) = year {
        article.insert("datePublished".into(), Value::String(y.to_string()));
    }
    Value::Object(article)
}

fn build_review_ld(
    base_url: &str,
    page_url: &str,
    review_name: &str,
    review_body: &str,
    date_published: Option<&str>,
    date_modified: Option<&str>,
    item_reviewed: Value,
) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("@context".into(), Value::String("https://schema.org".into()));
    obj.insert("@type".into(), Value::String("Review".into()));
    obj.insert("name".into(), Value::String(review_name.to_owned()));
    obj.insert("url".into(), Value::String(page_url.to_owned()));
    obj.insert(
        "author".into(),
        serde_json::json!({
            "@type": "Organization",
            "name": SITE_NAME,
            "url": base_url,
        }),
    );
    obj.insert(
        "publisher".into(),
        serde_json::json!({
            "@type": "Organization",
            "name": SITE_NAME,
            "url": base_url,
        }),
    );
    if !review_body.is_empty() {
        obj.insert("reviewBody".into(), Value::String(review_body.to_owned()));
    }
    if let Some(dp) = date_published.filter(|s| !s.is_empty()) {
        obj.insert("datePublished".into(), Value::String(dp.to_owned()));
    }
    if let Some(dm) = date_modified.filter(|s| !s.is_empty()) {
        obj.insert("dateModified".into(), Value::String(dm.to_owned()));
    }
    obj.insert("itemReviewed".into(), item_reviewed);
    serde_json::to_string(&Value::Object(obj)).unwrap_or_default()
}

fn build_website_ld(base_url: &str) -> String {
    serde_json::to_string(&serde_json::json!({
        "@context": "https://schema.org",
        "@type": "WebSite",
        "name": SITE_NAME,
        "url": format!("{base_url}/"),
        "description": DEFAULT_DESC,
        "potentialAction": {
            "@type": "SearchAction",
            "target": format!("{base_url}/?q={{search_term_string}}"),
            "query-input": "required name=search_term_string"
        }
    }))
    .unwrap_or_default()
}

fn render_paper_ssr_html(v: &Value, pmcid: &str) -> String {
    let p = &v["paper"];
    let title = strip_html_tags(p["title"].as_str().unwrap_or(pmcid));
    let doi_opt = p["doi"].as_str().and_then(clean_doi);
    let journal = p["journal_canonical"].as_str().unwrap_or("");
    let year = p["year"].as_i64().map(|y| y.to_string()).unwrap_or_default();
    let citations = p["citations"].as_i64().unwrap_or(0);
    let authors = doi::extract_author_names(&p["authors"]);
    let findings = v["headline_findings"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut out = String::with_capacity(2048);
    out.push_str("<main class=\"wrap\"><article class=\"inner reading\">");
    out.push_str("<p class=\"kicker\">Paper audit dossier · Audit Science</p>");
    out.push_str(&format!("<h1>{}</h1>", html_escape(&title)));
    if !authors.is_empty() {
        let shown: Vec<&str> = authors.iter().take(25).map(String::as_str).collect();
        let suffix = if authors.len() > 25 { " et al." } else { "" };
        out.push_str(&format!(
            "<p class=\"fd-authors\">{}{}</p>",
            html_escape(&shown.join(", ")),
            suffix
        ));
    }
    out.push_str("<div class=\"meta\">");
    if !journal.is_empty() {
        out.push_str(&format!("<b>{}</b> ", html_escape(journal)));
    }
    if !year.is_empty() {
        out.push_str(&format!("<span>{}</span> ", html_escape(&year)));
    }
    out.push_str(&format!("<span>{} citations</span> ", format_number(citations)));
    out.push_str(&format!("<span>{}</span>", html_escape(pmcid)));
    if let Some(ref d) = doi_opt {
        let esc = html_escape(d);
        out.push_str(&format!(
            " · <a href=\"https://doi.org/{esc}\" rel=\"noopener noreferrer\">DOI: {esc}</a>"
        ));
    }
    out.push_str("</div>");

    if p["is_retracted"].as_bool().unwrap_or(false) {
        out.push_str("<p><strong>Retracted paper.</strong> The journal has retracted this article.</p>");
    }
    if p["has_expression_of_concern"].as_bool().unwrap_or(false) {
        out.push_str("<p><strong>Expression of concern.</strong> The journal has issued an editorial expression of concern.</p>");
    }
    if p["has_correction"].as_bool().unwrap_or(false) {
        out.push_str("<p><strong>Correction published.</strong> A published correction exists for this paper.</p>");
    }

    out.push_str(&format!(
        "<h2>Confirmed audit findings ({})</h2>",
        findings.len()
    ));
    for f in findings {
        let fid = f["id"].as_i64().unwrap_or(0);
        let headline = strip_html_tags(
            f["lay_title"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| f["title"].as_str())
                .unwrap_or("Audit finding"),
        );
        let summary = strip_html_tags(
            f["lay_summary"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| f["summary"].as_str())
                .unwrap_or(""),
        );
        let sev = f["effective_severity"].as_str().unwrap_or("");
        let impact = f["conclusion_impact"].as_str().unwrap_or("");
        out.push_str("<section>");
        if fid > 0 {
            out.push_str(&format!(
                "<h3><a href=\"/finding/{fid}\">{}</a></h3>",
                html_escape(&headline)
            ));
        } else {
            out.push_str(&format!("<h3>{}</h3>", html_escape(&headline)));
        }
        if !sev.is_empty() || !impact.is_empty() {
            out.push_str(&format!(
                "<p>{} · {}</p>",
                html_escape(sev),
                html_escape(&impact.replace('_', " "))
            ));
        }
        if !summary.is_empty() {
            out.push_str(&format!("<p>{}</p>", html_escape(&summary)));
        }
        out.push_str("</section>");
    }
    out.push_str("</article></main>");
    out
}

struct AuthorResponseSsr {
    status: Option<String>,
    author: Option<String>,
    date: Option<String>,
    summary: String,
    link_url: Option<String>,
    link_label: Option<String>,
}

fn parse_safe_https_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with("https://") {
        return None;
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    let rest = &trimmed["https://".len()..];
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() {
        return None;
    }
    Some(trimmed.to_owned())
}

fn extract_author_response_value(val: &Value) -> Option<AuthorResponseSsr> {
    if let Some(s) = val.as_str() {
        let summary = strip_html_tags(s);
        if summary.is_empty() {
            return None;
        }
        return Some(AuthorResponseSsr {
            status: None,
            author: None,
            date: None,
            summary,
            link_url: None,
            link_label: None,
        });
    }
    let obj = val.as_object()?;
    let summary = strip_html_tags(obj.get("summary")?.as_str()?);
    if summary.is_empty() {
        return None;
    }
    let status = obj
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| matches!(*s, "correction_pending" | "responded" | "disputed"))
        .map(str::to_owned);
    let author = obj
        .get("author")
        .and_then(Value::as_str)
        .map(strip_html_tags)
        .filter(|s| !s.is_empty());
    let date = obj
        .get("date")
        .and_then(Value::as_str)
        .map(strip_html_tags)
        .filter(|s| !s.is_empty());
    let link_url = obj
        .get("link_url")
        .and_then(Value::as_str)
        .and_then(parse_safe_https_url);
    let link_label = if link_url.is_some() {
        obj.get("link_label")
            .and_then(Value::as_str)
            .map(strip_html_tags)
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    Some(AuthorResponseSsr {
        status,
        author,
        date,
        summary,
        link_url,
        link_label,
    })
}

fn extract_author_response(evidence: &Value) -> Option<AuthorResponseSsr> {
    extract_author_response_value(&evidence["reader_brief"]["author_response"])
        .or_else(|| extract_author_response_value(&evidence["author_response"]))
}

fn render_finding_ssr_html(v: &Value, id: i64) -> String {
    let f = &v["finding"];
    let p = &v["paper"];
    let headline = strip_html_tags(
        f["lay_title"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| f["title"].as_str())
            .unwrap_or("Audit finding"),
    );
    let summary = strip_html_tags(
        f["lay_summary"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| f["summary"].as_str())
            .unwrap_or(""),
    );
    let what = strip_html_tags(
        f["evidence_json"]["reader_brief"]["what_we_found"]
            .as_str()
            .or_else(|| f["lay_what_happened"].as_str())
            .unwrap_or(""),
    );
    let why = strip_html_tags(
        f["evidence_json"]["reader_brief"]["scope_explanation"]
            .as_str()
            .or_else(|| f["lay_why_it_matters"].as_str())
            .unwrap_or(""),
    );
    let paper_title = strip_html_tags(p["title"].as_str().unwrap_or(""));
    let pmcid = p["pmcid"].as_str().unwrap_or("");
    let doi_opt = p["doi"].as_str().and_then(clean_doi);
    let journal = p["journal_canonical"].as_str().unwrap_or("");
    let year = p["year"].as_i64().map(|y| y.to_string()).unwrap_or_default();
    let authors = doi::extract_author_names(&p["authors"]);
    let sev = f["effective_severity"].as_str().unwrap_or("");
    let impact = f["conclusion_impact"].as_str().unwrap_or("");

    let mut out = String::with_capacity(2048);
    out.push_str("<main class=\"wrap\"><article class=\"inner reading\">");
    out.push_str(&format!(
        "<p class=\"kicker\">Audit Science · Finding #{id} · {} · {}</p>",
        html_escape(sev),
        html_escape(&impact.replace('_', " "))
    ));
    out.push_str(&format!("<h1>{}</h1>", html_escape(&headline)));
    if !summary.is_empty() {
        out.push_str(&format!("<p class=\"lead\">{}</p>", html_escape(&summary)));
    }
    if let Some(ar) = extract_author_response(&f["evidence_json"]) {
        let heading = match ar.status.as_deref() {
            Some("correction_pending") => "Author response — Formal correction pending.",
            Some("disputed") => "Author response — Disputed.",
            _ => "Author response.",
        };
        let attribution = match (ar.author.as_deref(), ar.date.as_deref()) {
            (Some(a), Some(d)) => format!(" ({a} · {d})"),
            (Some(a), None) => format!(" ({a})"),
            (None, Some(d)) => format!(" ({d})"),
            (None, None) => String::new(),
        };
        out.push_str("<aside class=\"notice notice-author\" aria-label=\"Author response\"><p><strong>");
        out.push_str(heading);
        out.push_str("</strong>");
        if !attribution.is_empty() {
            out.push_str(&html_escape(&attribution));
        }
        out.push(' ');
        out.push_str(&html_escape(&ar.summary));
        if let Some(ref url) = ar.link_url {
            let label = ar.link_label.as_deref().unwrap_or("View supporting document");
            out.push_str(&format!(
                " <a href=\"{}\" rel=\"noopener noreferrer\">{}</a>",
                html_escape(url),
                html_escape(label)
            ));
        }
        out.push_str("</p></aside>");
    }
    if !what.is_empty() {
        out.push_str("<h2>What we found</h2>");
        out.push_str(&format!("<p>{}</p>", html_escape(&what)));
    }
    if !why.is_empty() {
        out.push_str("<h2>Why it matters</h2>");
        out.push_str(&format!("<p>{}</p>", html_escape(&why)));
    }
    if !paper_title.is_empty() {
        out.push_str("<section><h2>Audited paper</h2>");
        if !pmcid.is_empty() {
            out.push_str(&format!(
                "<p><a href=\"/paper/{}\">{}</a></p>",
                html_escape(pmcid),
                html_escape(&paper_title)
            ));
        } else {
            out.push_str(&format!("<p>{}</p>", html_escape(&paper_title)));
        }
        if !authors.is_empty() {
            let shown: Vec<&str> = authors.iter().take(25).map(String::as_str).collect();
            let suffix = if authors.len() > 25 { " et al." } else { "" };
            out.push_str(&format!(
                "<p>{}{}</p>",
                html_escape(&shown.join(", ")),
                suffix
            ));
        }
        out.push_str("<p>");
        if !journal.is_empty() {
            out.push_str(&format!("<b>{}</b> ", html_escape(journal)));
        }
        if !year.is_empty() {
            out.push_str(&format!("({}) ", html_escape(&year)));
        }
        if let Some(ref d) = doi_opt {
            let esc = html_escape(d);
            out.push_str(&format!(
                "DOI: <a href=\"https://doi.org/{esc}\" rel=\"noopener noreferrer\">{esc}</a>"
            ));
        }
        out.push_str("</p></section>");
    }
    out.push_str("</article></main>");
    out
}

fn render_doi_status_ssr_html(lookup: &DoiLookupResponse) -> String {
    let doi_esc = html_escape(&lookup.doi);
    let mut out = String::with_capacity(1024);
    out.push_str("<main class=\"wrap\"><article class=\"inner reading\">");
    match lookup.status {
        DoiStatus::AuditedClean => {
            out.push_str("<p class=\"kicker\">Audit Science · DOI Audit Status</p>");
            if let Some(ref p) = lookup.paper {
                let title = strip_html_tags(&p.title);
                if !title.is_empty() {
                    out.push_str(&format!("<h1>{}</h1>", html_escape(&title)));
                } else {
                    out.push_str(&format!("<h1>DOI {doi_esc}</h1>"));
                }
                if !p.authors.is_empty() {
                    let shown: Vec<&str> = p.authors.iter().take(25).map(String::as_str).collect();
                    let suffix = if p.authors.len() > 25 { " et al." } else { "" };
                    out.push_str(&format!(
                        "<p>{}{}</p>",
                        html_escape(&shown.join(", ")),
                        suffix
                    ));
                }
                out.push_str("<p>");
                if !p.journal.is_empty() {
                    out.push_str(&format!("<b>{}</b> ", html_escape(&p.journal)));
                }
                if let Some(y) = p.year {
                    out.push_str(&format!("({y}) "));
                }
                out.push_str(&format!(
                    "DOI: <a href=\"https://doi.org/{doi_esc}\" rel=\"noopener noreferrer\">{doi_esc}</a>"
                ));
                out.push_str("</p>");
            } else {
                out.push_str(&format!("<h1>DOI {doi_esc}</h1>"));
            }
            out.push_str("<p><strong>Audited · 0 confirmed public findings.</strong> This paper has been screened by Audit Science&rsquo;s automated forensic detectors and currently has no confirmed public findings. Automated screening checks specific reproducible patterns (figures, source data, statistics, reagents) and does not guarantee a study is error-free.</p>");
        }
        _ => {
            out.push_str("<p class=\"kicker\">Audit Science · DOI Audit Status</p>");
            out.push_str(&format!("<h1>DOI {doi_esc}</h1>"));
            out.push_str("<p><strong>Not yet audited.</strong> This DOI is not yet in Audit Science&rsquo;s public audited corpus.</p>");
            out.push_str(&format!(
                "<p>Original publisher link: <a href=\"https://doi.org/{doi_esc}\" rel=\"noopener noreferrer\">https://doi.org/{doi_esc}</a></p>"
            ));
        }
    }
    out.push_str("<p><a href=\"/\">Browse confirmed findings</a> · <a href=\"/methodology\">Methodology</a></p>");
    out.push_str("</article></main>");
    out
}

struct Meta<'a> {
    title: String,
    description: String,
    url: String,
    image: String,
    image_alt: String,
    og_type: &'a str,
    robots: Option<&'a str>,
    json_ld: Option<String>,
    ssr_body: Option<String>,
}

fn inject_html(template: &str, meta: &Meta<'_>, initial_entries: &[(&str, &Bytes)]) -> Bytes {
    let t = html_escape(&meta.title);
    // Strip redundant site name from social card titles (site_name already displays it).
    let social_title = t
        .strip_prefix("Audit Science — ")
        .or_else(|| t.strip_suffix(" — Audit Science"))
        .or_else(|| t.strip_suffix(" | Audit Science"))
        .unwrap_or(&t);
    let d = html_escape(&meta.description);
    let u = html_escape(&meta.url);
    let img = html_escape(&meta.image);
    let alt = html_escape(&meta.image_alt);
    let robots_tag = meta
        .robots
        .map(|r| format!("\n    <meta name=\"robots\" content=\"{}\"/>", html_escape(r)))
        .unwrap_or_default();
    let json_ld_tag = meta
        .json_ld
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| {
            format!(
                "\n    <script type=\"application/ld+json\">{}</script>",
                json_script_escape(s)
            )
        })
        .unwrap_or_default();
    let head_tags = format!(
        r#"<title>{t}</title>
    <meta name="description" content="{d}"/>{robots_tag}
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
    <meta name="twitter:image:alt" content="{alt}"/>{json_ld_tag}"#,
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
    if let Some(ref body) = meta.ssr_body {
        if html.contains("<div id=\"root\"></div>") {
            html = html.replacen(
                "<div id=\"root\"></div>",
                &format!("<div id=\"root\">{body}</div>"),
                1,
            );
        }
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
        robots: None,
        json_ld: Some(build_website_ld(base_url)),
        ssr_body: None,
    };
    if let Some(counts) = counts {
        meta.image.push_str(&format!("?v={}", counts.version()));
        meta.image_alt = format!(
            "{SITE_NAME} — {} papers audited, {} findings",
            format_number(counts.total_papers),
            format_number(counts.confirmed_findings),
        );
    }
    meta
}

pub async fn build_home_html(state: &AppState) -> Result<Bytes, ApiError> {
    let (ov, list, opts, hero_img) = tokio::join!(
        findings::overview_bytes(state),
        findings::default_list_bytes(state),
        analytics::options_bytes(state),
        findings::detail_bytes(state, 9432),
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
    if let Ok(ref b) = hero_img {
        initial.push(("findings.get:9432", b));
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
        robots: None,
        json_ld: None,
        ssr_body: None,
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
                robots: None,
                json_ld: None,
                ssr_body: None,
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
                description: "Compare audited journals by papers screened, open-access share, confirmed finding rates, access-adjusted baseline expectations, and published corrections or retractions.".to_owned(),
                url: format!("{}/scorecard", st.base_url),
                image: format!("{}/og/default.png", st.base_url),
                image_alt: "Audit Science journal scorecard".to_owned(),
                og_type: "website",
                robots: None,
                json_ld: None,
                ssr_body: None,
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
                robots: None,
                json_ld: None,
                ssr_body: None,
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
                description: "How Audit Science screens published papers using deterministic scanners, reproducible verification scripts, and independent adversarial review.".to_owned(),
                url: format!("{}/methodology", st.base_url),
                image: format!("{}/og/default.png", st.base_url),
                image_alt: "Audit Science methodology".to_owned(),
                og_type: "article",
                robots: None,
                json_ld: None,
                ssr_body: None,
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

pub fn not_found_html_response(state: &AppState) -> Response {
    let meta = Meta {
        title: format!("Not Found — {SITE_NAME}"),
        description: DEFAULT_DESC.to_owned(),
        url: format!("{}/", state.base_url),
        image: format!("{}/og/default.png", state.base_url),
        image_alt: SITE_NAME.to_owned(),
        og_type: "website",
        robots: Some("noindex, follow"),
        json_ld: None,
        ssr_body: None,
    };
    html_bytes_response(
        StatusCode::NOT_FOUND,
        inject_html(&state.index_html, &meta, &[]),
        HTML_NOT_FOUND_CACHE,
    )
}

pub async fn doi_status_page(
    state: &AppState,
    lookup: &DoiLookupResponse,
    raw_json: &Bytes,
) -> Response {
    let ov = findings::overview_bytes(state).await.ok();
    let mut initial: Vec<(&str, &Bytes)> = Vec::new();
    if let Some(ref b) = ov {
        initial.push(("stats.overview", b));
    }
    let doi_key = format!("doi.lookup:{}", lookup.doi.to_ascii_lowercase());
    initial.push((&doi_key, raw_json));

    let page_url = format!("{}/{}", state.base_url, lookup.doi);
    let ssr_body = render_doi_status_ssr_html(lookup);

    let meta = match lookup.status {
        DoiStatus::AuditedClean => {
            let (title_text, journal, year, authors) = match lookup.paper {
                Some(ref p) => (
                    strip_html_tags(&p.title),
                    p.journal.as_str(),
                    p.year.map(i64::from),
                    p.authors.as_slice(),
                ),
                None => (String::new(), "", None, &[][..]),
            };
            let page_title = if !title_text.is_empty() {
                format!(
                    "{} ({}) — Audited · 0 Findings | {SITE_NAME}",
                    truncate(&title_text, 64),
                    lookup.doi
                )
            } else {
                format!("{} — Audited · 0 Findings | {SITE_NAME}", lookup.doi)
            };
            let venue = [
                journal.to_owned(),
                year.map(|y| y.to_string()).unwrap_or_default(),
            ]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
            let desc = if !title_text.is_empty() {
                let venue_part = if venue.is_empty() {
                    String::new()
                } else {
                    format!(", {venue}")
                };
                truncate(
                    &format!(
                        "Audit status for \"{}\" (DOI: {}{venue_part}): screened by Audit Science with 0 confirmed public findings.",
                        title_text, lookup.doi
                    ),
                    240,
                )
            } else {
                format!(
                    "DOI {} was screened by Audit Science with 0 confirmed public findings.",
                    lookup.doi
                )
            };
            let article_ld = build_scholarly_article_ld(
                if title_text.is_empty() {
                    &lookup.doi
                } else {
                    &title_text
                },
                Some(&lookup.doi),
                journal,
                year,
                authors,
            );
            let review_ld = build_review_ld(
                &state.base_url,
                &page_url,
                &format!("Automated audit status for {}", lookup.doi),
                "Screened by Audit Science automated forensic detectors with 0 confirmed public findings.",
                None,
                lookup
                    .paper
                    .as_ref()
                    .and_then(|p| p.scanned_at)
                    .map(|dt| dt.to_rfc3339())
                    .as_deref(),
                article_ld,
            );
            Meta {
                title: page_title,
                description: desc,
                url: page_url,
                image: format!("{}/og/default.png", state.base_url),
                image_alt: format!("Audit status for {}", lookup.doi),
                og_type: "article",
                robots: None,
                json_ld: Some(review_ld),
                ssr_body: Some(ssr_body),
            }
        }
        _ => Meta {
            title: format!("{} — Not Yet Audited | {SITE_NAME}", lookup.doi),
            description: format!(
                "DOI {} is not yet in Audit Science's public audited corpus.",
                lookup.doi
            ),
            url: page_url,
            image: format!("{}/og/default.png", state.base_url),
            image_alt: format!("Audit status for {}", lookup.doi),
            og_type: "website",
            robots: Some("noindex, follow"),
            json_ld: None,
            ssr_body: Some(ssr_body),
        },
    };

    html_bytes_response(
        StatusCode::OK,
        inject_html(&state.index_html, &meta, &initial),
        HTML_CACHE_CONTROL,
    )
}

pub async fn finding_page(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    if id <= 0 {
        return not_found_html_response(&state);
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
                let page_url = format!("{}/finding/{id}", st.base_url);
                let mut meta = Meta {
                    title: format!("Finding #{id} — {SITE_NAME}"),
                    description: DEFAULT_DESC.to_owned(),
                    url: page_url.clone(),
                    image: format!("{}/og/finding/{id}.png", st.base_url),
                    image_alt: format!("Audit Science finding #{id}"),
                    og_type: "article",
                    robots: None,
                    json_ld: None,
                    ssr_body: None,
                };
                initial.push((&detail_key, &det_bytes));
                if let Ok(v) = serde_json::from_slice::<Value>(&det_bytes) {
                    let f = &v["finding"];
                    let p = &v["paper"];
                    let headline = strip_html_tags(
                        f["lay_title"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .or_else(|| f["title"].as_str())
                            .unwrap_or("Audit finding"),
                    );
                    let paper_title = strip_html_tags(p["title"].as_str().unwrap_or(""));
                    let doi_opt = p["doi"].as_str().and_then(clean_doi);
                    let journal = p["journal_canonical"].as_str().unwrap_or("");
                    let year_num = p["year"].as_i64();
                    let year = year_num.map(|y| y.to_string()).unwrap_or_default();
                    let venue = [journal, &year]
                        .into_iter()
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let summary = strip_html_tags(
                        f["lay_summary"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .or_else(|| f["summary"].as_str())
                            .unwrap_or(DEFAULT_DESC),
                    );
                    let what = strip_html_tags(
                        f["evidence_json"]["reader_brief"]["what_we_found"]
                            .as_str()
                            .or_else(|| f["lay_what_happened"].as_str())
                            .unwrap_or(""),
                    );
                    let authors = doi::extract_author_names(&p["authors"]);

                    meta.title = match (paper_title.is_empty(), doi_opt.as_deref()) {
                        (false, Some(d)) => format!(
                            "{} — {} ({d}) | {SITE_NAME}",
                            truncate(&headline, 62),
                            truncate(&paper_title, 44),
                        ),
                        (false, None) => format!(
                            "{} — {} | {SITE_NAME}",
                            truncate(&headline, 68),
                            truncate(&paper_title, 48),
                        ),
                        (true, Some(d)) => {
                            format!("{} ({d}) — {SITE_NAME}", truncate(&headline, 76))
                        }
                        (true, None) => {
                            if venue.is_empty() {
                                format!("{} — {SITE_NAME}", truncate(&headline, 96))
                            } else {
                                format!("{} ({venue}) — {SITE_NAME}", truncate(&headline, 86))
                            }
                        }
                    };

                    let mut context_parts: Vec<String> = Vec::new();
                    if let Some(ref d) = doi_opt {
                        context_parts.push(format!("DOI: {d}"));
                    }
                    if !venue.is_empty() {
                        context_parts.push(venue.clone());
                    }
                    let desc_raw = if !paper_title.is_empty() && !context_parts.is_empty() {
                        format!(
                            "{} ({}): {summary}",
                            truncate(&paper_title, 78),
                            context_parts.join(", ")
                        )
                    } else if !paper_title.is_empty() {
                        format!("{}: {summary}", truncate(&paper_title, 82))
                    } else {
                        summary.clone()
                    };
                    meta.description = truncate(&desc_raw, 240);
                    meta.image_alt = truncate(&headline, 120);

                    let review_body = if !what.is_empty() && what != summary {
                        format!("{summary} {what}")
                    } else {
                        summary
                    };
                    let article_ld = build_scholarly_article_ld(
                        &paper_title,
                        doi_opt.as_deref(),
                        journal,
                        year_num,
                        &authors,
                    );
                    meta.json_ld = Some(build_review_ld(
                        &st.base_url,
                        &page_url,
                        &headline,
                        &review_body,
                        f["created_at"].as_str(),
                        f["updated_at"].as_str(),
                        article_ld,
                    ));
                    meta.ssr_body = Some(render_finding_ssr_html(&v, id));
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
                robots: Some("noindex, follow"),
                json_ld: None,
                ssr_body: None,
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
                robots: None,
                json_ld: None,
                ssr_body: None,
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
        return not_found_html_response(&state);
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
                let page_url = format!("{}/paper/{pmcid_owned}", st.base_url);
                let mut meta = Meta {
                    title: format!("{pmcid_owned} — {SITE_NAME}"),
                    description: DEFAULT_DESC.to_owned(),
                    url: page_url.clone(),
                    image: format!("{}/og/paper/{pmcid_owned}.png", st.base_url),
                    image_alt: format!("Audit Science dossier for {pmcid_owned}"),
                    og_type: "article",
                    robots: None,
                    json_ld: None,
                    ssr_body: None,
                };
                initial.push((&paper_key, &dos_bytes));
                if let Ok(v) = serde_json::from_slice::<Value>(&dos_bytes) {
                    let p = &v["paper"];
                    let title = strip_html_tags(p["title"].as_str().unwrap_or(&pmcid_owned));
                    let doi_opt = p["doi"].as_str().and_then(clean_doi);
                    let journal = p["journal_canonical"].as_str().unwrap_or("");
                    let year_num = p["year"].as_i64();
                    let year = year_num.map(|y| y.to_string()).unwrap_or_default();
                    let cites = p["citations"].as_i64().unwrap_or(0);
                    let authors = doi::extract_author_names(&p["authors"]);
                    let headline_arr = v["headline_findings"]
                        .as_array()
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let headline_n = headline_arr.len();
                    let noun = if headline_n == 1 {
                        "finding"
                    } else {
                        "findings"
                    };
                    meta.title = match doi_opt.as_deref() {
                        Some(d) => format!("{} ({d}) — {SITE_NAME}", truncate(&title, 72)),
                        None => format!("{} — {SITE_NAME}", truncate(&title, 82)),
                    };

                    let first_summary = headline_arr.first().and_then(|f| {
                        f["lay_title"]
                            .as_str()
                            .filter(|s| !s.trim().is_empty())
                            .or_else(|| f["title"].as_str())
                    });
                    let mut meta_parts: Vec<String> = Vec::new();
                    if let Some(ref d) = doi_opt {
                        meta_parts.push(format!("DOI: {d}"));
                    }
                    if !journal.is_empty() {
                        if !year.is_empty() {
                            meta_parts.push(format!("{journal} {year}"));
                        } else {
                            meta_parts.push(journal.to_owned());
                        }
                    } else if !year.is_empty() {
                        meta_parts.push(year.clone());
                    }
                    if cites > 0 {
                        meta_parts.push(format!("{} citations", format_number(cites)));
                    }
                    let tail = first_summary
                        .map(|s| format!(": {}", strip_html_tags(s)))
                        .unwrap_or_default();
                    meta.description = truncate(
                        &format!(
                            "Audit of \"{}\" ({}) — {headline_n} confirmed {noun} on Audit Science{tail}",
                            truncate(&title, 84),
                            meta_parts.join(", "),
                        ),
                        240,
                    );
                    meta.image_alt = truncate(&title, 120);

                    let review_summaries: Vec<String> = headline_arr
                        .iter()
                        .take(5)
                        .filter_map(|f| {
                            f["lay_summary"]
                                .as_str()
                                .filter(|s| !s.trim().is_empty())
                                .or_else(|| f["lay_title"].as_str())
                                .or_else(|| f["title"].as_str())
                                .map(strip_html_tags)
                        })
                        .collect();
                    let review_body = if review_summaries.is_empty() {
                        format!("{headline_n} confirmed audit {noun} documented on Audit Science.")
                    } else {
                        review_summaries.join(" ")
                    };
                    let article_ld = build_scholarly_article_ld(
                        &title,
                        doi_opt.as_deref(),
                        journal,
                        year_num,
                        &authors,
                    );
                    meta.json_ld = Some(build_review_ld(
                        &st.base_url,
                        &page_url,
                        &format!("Post-publication audit of {title}"),
                        &review_body,
                        headline_arr
                            .iter()
                            .filter_map(|f| f["created_at"].as_str())
                            .min(),
                        p["updated_at"].as_str(),
                        article_ld,
                    ));
                    meta.ssr_body = Some(render_paper_ssr_html(&v, &pmcid_owned));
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
                robots: Some("noindex, follow"),
                json_ld: None,
                ssr_body: None,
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
                robots: None,
                json_ld: None,
                ssr_body: None,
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
    <text x="475" y="459">Findings</text>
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

fn build_card_svg(
    headline: &str,
    meta_left: &str,
    meta_right: &str,
    art: Option<&CompareArt>,
) -> String {
    let headline_clean = og_sanitize(headline);
    // Keep headlines compact so full titles fit cleanly without ellipses or body copy clutter.
    let (h_chars, h_lines, h_size, h_step) = if art.is_some() {
        (28, 6, 36, 46)
    } else {
        (44, 5, 46, 58)
    };
    let headline_lines = wrap_lines(&headline_clean, h_chars, h_lines);
    let body_top = 188.0_f32;
    let body_bottom = 556.0_f32;
    let block_h = headline_lines.len().saturating_sub(1) as f32 * h_step as f32;
    let h_y = (body_top + (body_bottom - body_top - block_h) / 2.0) as i32;

    let mut h_svg = String::new();
    let mut y = h_y;
    for line in &headline_lines {
        h_svg.push_str(&format!(
            r##"<text x="72" y="{y}" font-family="Liberation Serif, DejaVu Serif, Georgia, serif" font-size="{h_size}" font-weight="500" fill="#21172a">{}</text>"##,
            html_escape(line)
        ));
        y += h_step;
    }

    let mark = brand_mark();
    let art_svg = art.map_or("", |a| a.tiles_svg.as_str());

    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <rect width="1200" height="630" fill="#fcf9ee"/>
  <g transform="translate(91 74)">{mark}</g>
  <text x="122" y="84" font-family="Liberation Sans, sans-serif" font-size="30" letter-spacing="-1" font-weight="700" fill="#21172a">{SITE_NAME}</text>
  <text x="1128" y="82" text-anchor="end" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="18" fill="#706a64">audit.science</text>
  <line x1="72" y1="108" x2="1128" y2="108" stroke="#e2ddd2" stroke-width="1.5"/>
  <text x="72" y="148" font-family="Liberation Sans, DejaVu Sans, sans-serif" font-size="22" font-weight="600" fill="#5b5552">{}</text>
  <text x="1128" y="148" text-anchor="end" font-family="Liberation Mono, DejaVu Sans Mono, monospace" font-size="18" fill="#7d7670">{}</text>
  {h_svg}
  {art_svg}
</svg>"##,
        html_escape(&truncate(meta_left, 64)),
        html_escape(&truncate(meta_right, 34)),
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
const COLUMN_TOP: f64 = 185.0;
const COLUMN_H: f64 = 370.0;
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

fn first_match(ic: &Value) -> (&Value, String) {
    let Some(matches) = ic["derived"].as_array().filter(|items| !items.is_empty() && items.len() <= 20) else {
        return (ic, String::new());
    };
    let (first, count) = if matches.len() == 1 { (ic, 2) } else { (&matches[0], matches.len()) };
    let kind = if ic["context_markers"].is_object() { "stamped copies" } else { "derived panels" };
    (first, format!(" · 1 of {count} {kind}"))
}

/// Builds the image pair for a card from `image_compare` and the two fetched panels.
fn compare_art(ic: &Value, a: &Panel, b: &Panel) -> CompareArt {
    let label_a = ic["panel_a_label"].as_str().unwrap_or("Panel A");
    let (target, suffix) = first_match(ic);
    let label_b = target["panel_b_label"].as_str().unwrap_or("Panel B");
    let (uri_a, uri_b) = (a.data_uri(), b.data_uri());
    let right_x = COMPARE_X + TILE_W + TILE_GAP;

    let aligned = target
        .get("align")
        .and_then(AlignSpec::parse)
        .and_then(|mut spec| {
            spec.local_warp = None;
            spec.shading_match = None;
            align::plan(&spec).map(|plan| (spec, plan))
        });

    if let Some((spec, plan)) = aligned {
        let v: Rect = plan.viewport;
        // "Aligned:" already says it; a trailing ", aligned" or a bare "aligned" would just repeat it.
        let what = plan.summary.strip_suffix(", aligned").unwrap_or(&plan.summary);
        let what = if what == "aligned" { "same framing" } else { what };
        let mut disclosure = og_sanitize(&format!("Aligned: {what}"));
        if !suffix.is_empty() {
            if wrap_lines(&disclosure, NOTE_CHARS, 3).len() > 1 {
                disclosure = truncate(&disclosure, NOTE_CHARS);
            }
            disclosure.push_str(&suffix);
        }
        let TileLayout { scale, w, h, top, ax, bx } = aligned_tile_layout(v, &disclosure);
        let (note, _) = note_svg(COMPARE_X, top + h + CAPTION_DROP + NOTE_DROP, &disclosure);
        let m = align::tile_matrix(&spec.matrix, v, scale);
        let matrix_filter = |fe: &[f64]| {
            let values = fe.iter().map(f64::to_string).collect::<Vec<_>>().join(" ");
            format!(r#"<feColorMatrix type="matrix" values="{values}"/>"#)
        };
        let mut a_steps = String::new();
        let mut b_steps = String::new();
        if let Some(blur) = &spec.blur_match {
            let steps = if blur.target == "a" { &mut a_steps } else { &mut b_steps };
            steps.push_str(&format!(r#"<feGaussianBlur stdDeviation="{:.2}"/>"#, blur.sigma));
        }
        if let Some(sc) = &spec.shared_channels {
            a_steps.push_str(&matrix_filter(&sc.fe_color_matrix_a));
            b_steps.push_str(&matrix_filter(&sc.fe_color_matrix_b));
        }
        if let Some(cm) = &spec.color_match {
            b_steps.push_str(&matrix_filter(&cm.fe_color_matrix));
            if let Some(g) = &cm.gamma {
                b_steps.push_str("<feComponentTransfer>");
                for (channel, [amp, exp, off]) in [("R", g.r), ("G", g.g), ("B", g.b)] {
                    b_steps.push_str(&format!(
                        r#"<feFunc{channel} type="gamma" amplitude="{amp}" exponent="{exp}" offset="{off}"/>"#
                    ));
                }
                b_steps.push_str("</feComponentTransfer>");
            }
            if let Some(table) = &cm.table {
                b_steps.push_str("<feComponentTransfer>");
                for (channel, values) in [("R", &table.r), ("G", &table.g), ("B", &table.b)] {
                    let knots = values.iter().map(f64::to_string).collect::<Vec<_>>().join(" ");
                    b_steps.push_str(&format!(r#"<feFunc{channel} type="table" tableValues="{knots}"/>"#));
                }
                b_steps.push_str("</feComponentTransfer>");
            }
        }
        let mut filter_def = String::new();
        let mut filter = |id: &str, steps: String| {
            if steps.is_empty() {
                return String::new();
            }
            filter_def.push_str(&format!(
                r#"<filter id="{id}" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB">{steps}</filter>"#
            ));
            format!(r#" filter="url(#{id})""#)
        };
        let filter_a = filter("cm-a", a_steps);
        let filter_b = filter("cm-b", b_steps);
        let a_matrix = [scale, 0.0, 0.0, scale, -v.x * scale, -v.y * scale];
        let tiles_svg = format!(
            r##"<defs><clipPath id="cm-clip"><rect x="0" y="0" width="{w:.2}" height="{h:.2}"/></clipPath>{filter_def}</defs>
  {frame_a}{frame_b}
  <g transform="translate({ax:.2} {top:.2})"><g clip-path="url(#cm-clip)"><image x="0" y="0" width="{aw}" height="{ah}" preserveAspectRatio="none" transform="matrix({})"{filter_a} href="{uri_a}"/></g></g>
  <g transform="translate({bx:.2} {top:.2})"><g clip-path="url(#cm-clip)"><image x="0" y="0" width="{bw}" height="{bh}" preserveAspectRatio="none" transform="matrix({})"{filter_b} href="{uri_b}"/></g></g>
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
    let disclosure = format!("Panels shown as published{suffix}");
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
    let url_b = first_match(ic).0["panel_b_url"].as_str()?;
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
    let headline = f["lay_title"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or_else(|| f["title"].as_str())
        .unwrap_or("Verified audit finding");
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
    let meta_left = format!("{journal}{year}{cites}");
    let pmcid = p["pmcid"].as_str().unwrap_or("");
    let meta_right = if pmcid.is_empty() {
        format!("Finding #{id}")
    } else {
        pmcid.to_owned()
    };

    let art = match f["evidence_json"]["reader_brief"].get("image_compare") {
        Some(ic) if ic.is_object() => load_compare_art(ic).await,
        _ => None,
    };
    if let Some(art) = &art {
        tracing::debug!(finding = id, disclosure = %art.disclosure, "OG card with panel pair");
    }
    build_card_svg(headline, &meta_left, &meta_right, art.as_ref())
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
                let title = p["title"].as_str().unwrap_or(&pmcid_owned);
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
                    title,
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
        assert_eq!(html.matches("252,595 papers audited, 4,035 findings").count(), 2);
        let svg = home_card_svg(Some(&counts));
        assert!(svg.contains(">252,595</text>") && svg.contains(">4,035</text>"));
        assert!(svg.contains(">Findings</text>"));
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
        assert!(!svg.contains("Findings"));
    }

    #[test]
    fn renders_crisp_og_png_and_escapes_html_script() {
        let fonts = load_fonts();
        let svg = build_card_svg(
            "All 6,396 adult-mouse muscle fiber sizes match a hidden formula",
            "Nature Aging · 2025 · 35 citations",
            "PMC12350153",
            None,
        );
        let png = render_svg_to_png(&svg, &fonts).expect("PNG render");
        assert!(svg.contains("audit.science"));
        assert!(svg.contains(SITE_NAME));
        assert!(!svg.contains("height=\"9\""));
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.len() > 2000);

        let escaped = json_script_escape(r#"{"x":"</script><img onerror=1>&\u2028"}"#);
        assert!(!escaped.contains("</script>"));
        assert!(!escaped.contains('&'));

        let meta = Meta {
            title: "Two panels flipped (Nature 2024) — Audit Science".into(),
            description: "Summary".into(),
            url: "https://audit.science/finding/1".into(),
            image: "https://audit.science/og/finding/1.png".into(),
            image_alt: "Alt".into(),
            og_type: "article",
            robots: None,
            json_ld: None,
            ssr_body: None,
        };
        let html = inject_html("<head><title>Audit Science</title></head>", &meta, &[]);
        let html = std::str::from_utf8(&html).unwrap();
        assert!(html.contains(r#"property="og:title" content="Two panels flipped (Nature 2024)""#));
        assert!(html.contains(r#"name="twitter:title" content="Two panels flipped (Nature 2024)""#));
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
        let svg = build_card_svg("Two panels show the same tissue", "PLOS ONE · 2012", "PMC3813626", art);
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
    fn isolated_channels_and_gamma_render_in_order() {
        let m = [1., 0., 0., 1., 0., 0.];
        let (a, b) = synthetic_pair(m, (300, 220), |rgb| rgb);
        let mut ic = ic_json(m, (300, 220), None);
        let constant = |v: f64| [0.,0.,0.,0.,v, 0.,0.,0.,0.,v, 0.,0.,0.,0.,v, 0.,0.,0.,1.,0.];
        ic["align"]["shared_channels"] = serde_json::json!({
            "fe_color_matrix_a":constant(0.25),"fe_color_matrix_b":constant(0.4),"note":"test"
        });
        ic["align"]["color_match"] = serde_json::json!({
            "fe_color_matrix":[1,0,0,0,0.1, 0,1,0,0,0.1, 0,0,1,0,0.1, 0,0,0,1,0],
            "gamma":{"r":[1,2,0],"g":[1,1,0],"b":[1,3,0]}
        });
        let art = compare_art(&ic, &a, &b);
        let viewport = align::plan(&AlignSpec::parse(&ic["align"]).unwrap()).unwrap().viewport;
        let l = aligned_tile_layout(viewport, &art.disclosure);
        let img = render_card(Some(&art));
        for (x, expected) in [(l.ax, [64,64,64]), (l.bx, [64,128,32])] {
            let p = img.pixel((x + l.w / 2.) as u32, (l.top + l.h / 2.) as u32).unwrap();
            for (actual, target) in [p.red(), p.green(), p.blue()].into_iter().zip(expected) {
                assert!(actual.abs_diff(target) <= 2, "{p:?}");
            }
        }
    }

    #[test]
    fn blur_softens_only_target_in_resvg() {
        let panel = panel_from(300, 220, |x, _| if x < 150. { [0; 3] } else { [255; 3] });
        let mut ic = ic_json([1., 0., 0., 1., 0., 0.], (300, 220), None);
        ic["align"]["blur_match"] = serde_json::json!({"target":"a","sigma":6});
        let art = compare_art(&ic, &panel, &panel);
        let viewport = align::plan(&AlignSpec::parse(&ic["align"]).unwrap()).unwrap().viewport;
        let l = aligned_tile_layout(viewport, &art.disclosure);
        let img = render_card(Some(&art));
        let edge = |x: f64| img.pixel((x + l.w / 2. - 3.) as u32, (l.top + l.h / 2.) as u32).unwrap().red();
        assert!((20..140).contains(&edge(l.ax)));
        assert!(edge(l.bx) < 5);
    }

    #[test]
    fn tone_table_interpolates_in_resvg() {
        let m = [1., 0., 0., 1., 0., 0.];
        let (a, b) = synthetic_pair(m, (300, 220), |rgb| rgb);
        let mut ic = ic_json(m, (300, 220), None);
        ic["align"]["color_match"] = serde_json::json!({
            "fe_color_matrix":[0,0,0,0,0.25, 0,0,0,0,0.25, 0,0,0,0,0.25, 0,0,0,1,0],
            "table":{"r":[0,1,0],"g":[1,0],"b":[0,1]}
        });
        let art = compare_art(&ic, &a, &b);
        let viewport = align::plan(&AlignSpec::parse(&ic["align"]).unwrap()).unwrap().viewport;
        let l = aligned_tile_layout(viewport, &art.disclosure);
        let img = render_card(Some(&art));
        let p = img.pixel((l.bx + l.w / 2.) as u32, (l.top + l.h / 2.) as u32).unwrap();
        for (actual, target) in [p.red(), p.green(), p.blue()].into_iter().zip([128,191,64]) {
            assert!(actual.abs_diff(target) <= 2, "{p:?}");
        }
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
        let plain = build_card_svg("Headline", "Journal", "PMC1", None);
        assert!(!plain.contains("<image") && !plain.contains("Aligned:"));
        let (a, b) = synthetic_pair(ROT_M, (310, 220), |c| c);
        let art = compare_art(&ic_json(ROT_M, (310, 220), None), &a, &b);
        let svg = build_card_svg(
            "A deliberately long headline that needs several lines to say what happened here",
            "Journal · 2024", "PMC1", Some(&art),
        );
        assert!(svg.contains("Aligned: rotated 8.9° clockwise, cropped to overlap"));
        let card = render_card(Some(&art));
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
    fn disclosure_counts_matches_and_uses_first_alignment() {
        let matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let (a, b) = synthetic_pair(matrix, (300, 220), |c| c);
        let mut ic = serde_json::json!({"derived": [ic_json(matrix, (300, 220), None), {}]});
        assert_eq!(compare_art(&ic, &a, &b).disclosure, "Aligned: same framing · 1 of 2 derived panels");
        ic["context_markers"] = serde_json::json!({});
        assert!(compare_art(&ic, &a, &b).disclosure.ends_with("1 of 2 stamped copies"));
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

    #[test]
    fn finding_ssr_renders_structured_and_legacy_author_responses_safely() {
        let base_paper = serde_json::json!({
            "title": "Example Study",
            "pmcid": "PMC1234567",
            "journal_canonical": "Nature",
            "year": 2026,
            "authors": ["Quan Wu"]
        });

        let pending = serde_json::json!({
            "paper": base_paper,
            "finding": {
                "lay_title": "Headline",
                "lay_summary": "Summary text",
                "effective_severity": "high",
                "conclusion_impact": "undermines_key_figure",
                "evidence_json": {
                    "reader_brief": {
                        "author_response": {
                            "status": "correction_pending",
                            "author": "Quan Wu (corresponding author, Kyoto University)",
                            "date": "2026-12-31",
                            "summary": "Authors confirmed the figure overlap and submitted a formal correction.",
                            "link_url": "https://example.org/response.pdf",
                            "link_label": "Read author note"
                        }
                    }
                }
            }
        });
        let html = render_finding_ssr_html(&pending, 9038);
        assert!(html.contains("Author response — Formal correction pending."));
        assert!(html.contains("Quan Wu (corresponding author, Kyoto University) · 2026-12-31"));
        assert!(html.contains("Authors confirmed the figure overlap and submitted a formal correction."));
        assert!(html.contains(r#"<a href="https://example.org/response.pdf" rel="noopener noreferrer">Read author note</a>"#));

        let disputed_unsafe = serde_json::json!({
            "paper": base_paper,
            "finding": {
                "lay_title": "Headline",
                "effective_severity": "high",
                "conclusion_impact": "undermines_key_figure",
                "evidence_json": {
                    "reader_brief": {
                        "author_response": {
                            "status": "disputed",
                            "summary": "Authors maintain the panels show distinct samples.",
                            "link_url": "javascript:alert(1)"
                        }
                    }
                }
            }
        });
        let html_disputed = render_finding_ssr_html(&disputed_unsafe, 42);
        assert!(html_disputed.contains("Author response — Disputed."));
        assert!(html_disputed.contains("Authors maintain the panels show distinct samples."));
        assert!(!html_disputed.contains("javascript:"));
        assert!(!html_disputed.contains("View supporting document"));

        let legacy_string = serde_json::json!({
            "paper": base_paper,
            "finding": {
                "lay_title": "Headline",
                "effective_severity": "high",
                "conclusion_impact": "undermines_key_figure",
                "evidence_json": {
                    "author_response": "The corresponding author attributed the mismatch to a file upload error."
                }
            }
        });
        let html_legacy = render_finding_ssr_html(&legacy_string, 3308);
        assert!(html_legacy.contains("<strong>Author response.</strong>"));
        assert!(html_legacy.contains("The corresponding author attributed the mismatch to a file upload error."));

        let absent = serde_json::json!({
            "paper": base_paper,
            "finding": {
                "lay_title": "Headline",
                "effective_severity": "high",
                "conclusion_impact": "undermines_key_figure",
                "evidence_json": { "reader_brief": {} }
            }
        });
        let html_absent = render_finding_ssr_html(&absent, 1);
        assert!(!html_absent.contains("Author response"));
        assert!(!html_absent.contains("notice-author"));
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
