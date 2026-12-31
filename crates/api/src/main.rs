mod align;
mod analytics;
mod cache;
mod doi;
mod findings;
mod newsletter;
mod og;
mod ratelimit;
mod scorecard;
mod seo;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use bytes::Bytes;
use cache::AppCache;
use ratelimit::{RateLimiter, extract_client_ip};
use resvg::usvg;
use serde_json::json;
use sqlx::{
    PgPool,
    postgres::{PgConnectOptions, PgPoolOptions},
};
use std::{env, path::PathBuf, sync::Arc, time::Duration};
use tokio::sync::Semaphore;
use tower_http::{
    CompressionLevel,
    compression::CompressionLayer,
    services::ServeDir,
    set_header::SetResponseHeaderLayer,
    trace::TraceLayer,
};

#[derive(Clone)]
pub struct AppState {
    pub pool: PgPool,
    pub cache: Arc<AppCache>,
    pub index_html: Arc<String>,
    pub static_dir: PathBuf,
    pub fonts: Arc<usvg::fontdb::Database>,
    pub base_url: Arc<String>,
    pub redirect_hosts: Arc<Vec<String>>,
    pub general_limiter: Arc<RateLimiter>,
    pub expensive_limiter: Arc<RateLimiter>,
    pub subscribe_limiter: Arc<RateLimiter>,
    pub doi_batch_limiter: Arc<RateLimiter>,
    pub trusted_proxy_hops: usize,
    pub origin_secret: Option<Arc<String>>,
    pub og_render_sem: Arc<Semaphore>,
    pub search_query_sem: Arc<Semaphore>,
}

async fn canonical_host_redirect(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    if !state.redirect_hosts.is_empty() && req.uri().path() != "/healthz" {
        if let Some(host) = req
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(|h| h.split(':').next().unwrap_or(h).to_ascii_lowercase())
        {
            if state.redirect_hosts.iter().any(|r| r == &host) {
                let pq = req
                    .uri()
                    .path_and_query()
                    .map(|p| p.as_str())
                    .unwrap_or("/");
                let target = format!("{}{}", state.base_url, pq);
                return Redirect::permanent(&target).into_response();
            }
        }
    }
    next.run(req).await
}

async fn edge_guard_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path();
    if path != "/healthz" {
        if let Some(ref secret) = state.origin_secret {
            let provided = req
                .headers()
                .get("x-origin-secret")
                .and_then(|v| v.to_str().ok());
            if provided != Some(secret.as_str()) {
                return (
                    StatusCode::FORBIDDEN,
                    [(header::CACHE_CONTROL, HeaderValue::from_static("no-store"))],
                    "Forbidden",
                )
                    .into_response();
            }
        }
        if !path.starts_with("/assets/") {
            let ip = extract_client_ip(req.headers(), state.trusted_proxy_hops);
            if let Err(retry_after) = state.general_limiter.check(&ip, 1.0) {
                return ApiError::RateLimited(retry_after).into_response();
            }
        }
    }
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("strict-origin-when-cross-origin"),
    );
    resp
}

pub type RawJson = Result<Response, ApiError>;

pub fn json_response_cached(body: Bytes, cache_control: &'static str) -> Response {
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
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

#[derive(Debug)]
pub enum ApiError {
    Database(sqlx::Error),
    BadRequest(&'static str),
    RateLimited(u64),
    Busy,
}

impl From<sqlx::Error> for ApiError {
    fn from(err: sqlx::Error) -> Self {
        Self::Database(err)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        match self {
            Self::RateLimited(retry_after) => {
                let mut resp = (
                    StatusCode::TOO_MANY_REQUESTS,
                    Json(json!({"error": "Too many requests; please slow down."})),
                )
                    .into_response();
                if let Ok(v) = HeaderValue::from_str(&retry_after.to_string()) {
                    resp.headers_mut().insert(header::RETRY_AFTER, v);
                }
                resp.headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                resp
            }
            Self::Busy => {
                let mut resp = (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error": "Service temporarily busy; please retry shortly."})),
                )
                    .into_response();
                resp.headers_mut()
                    .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
                resp.headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                resp
            }
            Self::BadRequest(message) => {
                (StatusCode::BAD_REQUEST, Json(json!({"error": message}))).into_response()
            }
            Self::Database(sqlx::Error::RowNotFound) => {
                let mut resp = (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error": "Record not found"})),
                )
                    .into_response();
                resp.headers_mut().insert(
                    header::CACHE_CONTROL,
                    HeaderValue::from_static("public, max-age=60, s-maxage=60"),
                );
                resp
            }
            Self::Database(err) => {
                tracing::error!(error = %err, "database request failed");
                let mut resp = (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error": "Data temporarily unavailable"})),
                )
                    .into_response();
                resp.headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                resp
            }
        }
    }
}

async fn health(State(state): State<AppState>) -> StatusCode {
    match tokio::time::timeout(
        Duration::from_secs(2),
        sqlx::query("SELECT 1").execute(&state.pool),
    )
    .await
    {
        Ok(Ok(_)) => StatusCode::OK,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

fn app(state: AppState, dir: PathBuf) -> Router {
    let rpc = Router::new()
        .route(
            "/stats.pipeline",
            get(findings::pipeline).post(findings::pipeline),
        )
        .route("/stats.overview", get(findings::overview).post(findings::overview))
        .route("/findings.list", get(findings::list_get).post(findings::list))
        .route("/findings.get", get(findings::detail_get).post(findings::detail))
        .route(
            "/findings.related",
            get(findings::related_findings_get).post(findings::related_findings),
        )
        .route("/findings.pool", get(findings::pool).post(findings::pool))
        .route("/papers.get", get(findings::paper_get).post(findings::paper))
        .route(
            "/analytics.concentration",
            get(analytics::concentration_get).post(analytics::concentration),
        )
        .route(
            "/analytics.scorecard",
            get(scorecard::scorecard).post(scorecard::scorecard),
        )
        .route("/filters.options", get(analytics::options).post(analytics::options))
        .route("/newsletter.subscribe", post(newsletter::subscribe))
        .fallback((
            StatusCode::NOT_FOUND,
            Json(json!({"error":"Unknown method"})),
        ))
        .layer(DefaultBodyLimit::max(64 * 1024));

    let assets = Router::new()
        .fallback_service(ServeDir::new(dir.join("assets")))
        .layer(SetResponseHeaderLayer::overriding(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=31536000, immutable"),
        ));

    let public_api = Router::new()
        .route("/api/v1/doi/{*doi}", get(doi::api_get_doi))
        .route("/api/v1/dois", post(doi::api_batch_dois))
        .route("/llms.txt", get(seo::llms_txt))
        .route("/openapi.json", get(seo::openapi_json))
        .layer(DefaultBodyLimit::max(64 * 1024))
        .layer(middleware::from_fn(doi::public_cors_middleware));

    Router::new()
        .nest("/rpc", rpc)
        .nest("/assets", assets)
        .merge(public_api)
        .route("/healthz", get(health))
        .route("/robots.txt", get(seo::robots_txt))
        .route("/sitemap.xml", get(seo::sitemap_index))
        .route("/sitemaps/pages.xml", get(seo::sitemap_pages))
        .route("/sitemaps/papers/{shard_xml}", get(seo::sitemap_papers_shard))
        .route(
            "/sitemaps/findings/{shard_xml}",
            get(seo::sitemap_findings_shard),
        )
        .route("/og/default.png", get(og::og_default))
        .route("/og/finding/{id_png}", get(og::og_finding))
        .route("/og/paper/{pmcid_png}", get(og::og_paper))
        .route("/", get(og::home_page))
        .route("/pipeline", get(og::pipeline_page))
        .route(
            "/api/stats.pipeline",
            get(findings::pipeline).post(findings::pipeline),
        )
        .route("/explore", get(og::explore_page))
        .route("/scorecard", get(og::scorecard_page))
        .route("/methodology", get(og::methodology_page))
        .route("/finding/{id}", get(og::finding_page))
        .route("/paper/{pmcid}", get(og::paper_page))
        .route("/doi/{*doi}", get(doi::doi_page))
        .fallback(doi::fallback_doi_or_static)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            canonical_host_redirect,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            edge_guard_middleware,
        ))
        // Fastest compression cuts CPU cost on dynamic HTML/JSON by ~5-10x vs default Brotli.
        .layer(CompressionLayer::new().quality(CompressionLevel::Fastest))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

fn connect_options(url: &str) -> Result<PgConnectOptions, sqlx::Error> {
    // The URL parser requires a host after credentials. SQLx gives ?host=/path
    // precedence over this placeholder and connects via that Unix socket.
    let (address, params) = url.split_once('?').unwrap_or((url, ""));
    let parsed: PgConnectOptions =
        if address.contains("@/") && params.split('&').any(|p| p.starts_with("host=")) {
            url.replacen("@/", "@localhost/", 1).parse()?
        } else {
            url.parse()?
        };
    Ok(parsed.options([("statement_timeout", "5000")]))
}

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> T {
    env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn escape_html_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn inject_analytics_script(
    html: String,
    script_url: Option<&str>,
    website_id: Option<&str>,
    domains: Option<&str>,
) -> String {
    let Some(url) = script_url.map(str::trim).filter(|s| !s.is_empty()) else {
        return html;
    };
    let Some(id) = website_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return html;
    };
    if !(url.starts_with("https://") || url.starts_with('/')) {
        tracing::warn!("ignoring ANALYTICS_SCRIPT_URL with unsupported scheme");
        return html;
    }
    let domains_attr = domains
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|d| format!(" data-domains=\"{}\"", escape_html_attr(d)))
        .unwrap_or_default();
    let tag = format!(
        "    <script defer src=\"{}\" data-website-id=\"{}\"{}></script>\n  </head>",
        escape_html_attr(url),
        escape_html_attr(id),
        domains_attr,
    );
    if html.contains("</head>") {
        html.replacen("</head>", &tag, 1)
    } else {
        html
    }
}

fn build_state(pool: PgPool, dir: &PathBuf) -> AppState {
    let raw_index_html = std::fs::read_to_string(dir.join("index.html"))
        .unwrap_or_else(|_| "<!doctype html><html><head><title>Audit Science</title></head><body><div id=\"root\"></div></body></html>".into());
    let analytics_script_url = env::var("ANALYTICS_SCRIPT_URL").ok();
    let analytics_website_id = env::var("ANALYTICS_WEBSITE_ID").ok();
    let analytics_domains = env::var("ANALYTICS_DOMAINS").ok();
    let index_html = inject_analytics_script(
        raw_index_html,
        analytics_script_url.as_deref(),
        analytics_website_id.as_deref(),
        analytics_domains.as_deref(),
    );
    let base_url = env::var("PUBLIC_BASE_URL")
        .unwrap_or_else(|_| "https://audit.science".into())
        .trim_end_matches('/')
        .to_owned();
    let redirect_hosts: Vec<String> = env::var("REDIRECT_HOSTS")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let rate_limit_enabled = env::var("RATE_LIMIT_ENABLED")
        .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE"))
        .unwrap_or(true);
    let general_burst: f64 = env_parse("RATE_LIMIT_GENERAL_BURST", 150.0);
    let general_rps: f64 = env_parse("RATE_LIMIT_GENERAL_RPS", 40.0);
    let expensive_burst: f64 = env_parse("RATE_LIMIT_EXPENSIVE_BURST", 12.0);
    let expensive_rps: f64 = env_parse("RATE_LIMIT_EXPENSIVE_RPS", 2.0);
    let doi_batch_burst: f64 = env_parse("RATE_LIMIT_DOI_BATCH_BURST", 20.0);
    let doi_batch_rps: f64 = env_parse("RATE_LIMIT_DOI_BATCH_RPS", 4.0);
    let trusted_proxy_hops: usize = env_parse("TRUSTED_PROXY_HOPS", 1);
    let origin_secret = env::var("ORIGIN_SHARED_SECRET")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(Arc::new);
    let max_og_renders: usize = env_parse("MAX_CONCURRENT_OG_RENDERS", 4);
    let max_search_queries: usize = env_parse("MAX_CONCURRENT_SEARCH_QUERIES", 4);

    AppState {
        pool,
        cache: Arc::new(AppCache::new()),
        index_html: Arc::new(index_html),
        static_dir: dir.clone(),
        fonts: og::load_fonts(),
        base_url: Arc::new(base_url),
        redirect_hosts: Arc::new(redirect_hosts),
        general_limiter: Arc::new(RateLimiter::new(
            general_burst,
            general_rps,
            rate_limit_enabled,
        )),
        expensive_limiter: Arc::new(RateLimiter::new(
            expensive_burst,
            expensive_rps,
            rate_limit_enabled,
        )),
        subscribe_limiter: Arc::new(RateLimiter::new(5.0, 0.05, rate_limit_enabled)),
        doi_batch_limiter: Arc::new(RateLimiter::new(
            doi_batch_burst,
            doi_batch_rps,
            rate_limit_enabled,
        )),
        trusted_proxy_hops,
        origin_secret,
        og_render_sem: Arc::new(Semaphore::new(max_og_renders.max(1))),
        search_query_sem: Arc::new(Semaphore::new(max_search_queries.max(1))),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let options = connect_options(&env::var("DATABASE_URL")?)?;
    let max_conns: u32 = env_parse("DB_MAX_CONNECTIONS", 10);
    let pool = PgPoolOptions::new()
        .max_connections(max_conns.clamp(2, 50))
        .acquire_timeout(Duration::from_secs(5))
        .connect_lazy_with(options);
    let dir: PathBuf = env::var("STATIC_DIR").unwrap_or_else(|_| "./web/dist".into()).into();
    let state = build_state(pool.clone(), &dir);

    // Warm the most common views (including homepage SSR HTML) right after startup.
    let warm_state = state.clone();
    tokio::spawn(async move {
        let _ = tokio::join!(
            findings::overview_bytes(&warm_state),
            findings::default_list_bytes(&warm_state),
            findings::pool_bytes(&warm_state),
            analytics::options_bytes(&warm_state),
            analytics::default_concentration_bytes(&warm_state),
        );
        if let Ok(home_html) = og::build_home_html(&warm_state).await {
            warm_state.cache.core.insert_swr(
                "html:home".into(),
                home_html,
                Duration::from_secs(60),
                Duration::from_secs(900),
            );
        }
        // Warm scorecard after overview so both don't scan grade_s_candidates concurrently.
        let _ = scorecard::scorecard_bytes(&warm_state).await;
        tracing::info!("initial cache warmup finished");
    });

    let port = env::var("PORT")
        .unwrap_or_else(|_| "8080".into())
        .parse::<u16>()?;
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    tracing::info!(port, max_conns, "listening");
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    axum::serve(listener, app(state, dir))
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => (),
                _ = term.recv() => (),
            }
        })
        .await?;
    pool.close().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    #[test]
    fn database_urls() {
        let opts = connect_options(
            "postgres://postgres:p%40ss@/science_audit?host=/cloudsql/org:region:instance",
        )
        .unwrap();
        assert_eq!(
            opts.get_socket().unwrap().to_str(),
            Some("/cloudsql/org:region:instance")
        );
        assert_eq!(opts.get_database(), Some("science_audit"));
        assert_eq!(
            connect_options("postgres://postgres@db:5432/a")
                .unwrap()
                .get_host(),
            "db"
        );
    }

    #[tokio::test]
    async fn pipeline_shell_and_cached_rpc() {
        let pool = PgPoolOptions::new()
            .connect_lazy("postgres://localhost/test")
            .unwrap();
        pool.close().await;
        let dir = PathBuf::from(".");
        let mut state = build_state(pool, &dir);
        state.index_html = Arc::new("<head><title>Audit Science</title></head>".into());
        state.cache.core.insert(
            "rpc:stats.pipeline".into(),
            Bytes::from_static(b"{}"),
            Duration::from_secs(45),
        );
        let router = app(state, dir);
        let response = router
            .clone()
            .oneshot(Request::get("/pipeline").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let html = axum::body::to_bytes(response.into_body(), 8192)
            .await
            .unwrap();
        let html = std::str::from_utf8(&html).unwrap();
        assert!(html.contains("<title>Pipeline Telemetry — Audit Science</title>"));
        assert!(html.contains(r#"<meta name="robots" content="noindex, nofollow">"#));
        for url in ["/rpc/stats.pipeline", "/api/stats.pipeline"] {
            for method in ["GET", "POST"] {
                let request = Request::builder()
                    .method(method)
                    .uri(url)
                    .body(Body::empty())
                    .unwrap();
                let response = router.clone().oneshot(request).await.unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                assert_eq!(
                    axum::body::to_bytes(response.into_body(), 10)
                        .await
                        .unwrap(),
                    "{}"
                );
            }
        }
    }

    #[tokio::test]
    async fn scorecard_page_and_cached_rpc() {
        let pool = PgPoolOptions::new()
            .connect_lazy("postgres://localhost/test")
            .unwrap();
        pool.close().await;
        let dir = PathBuf::from(".");
        let mut state = build_state(pool, &dir);
        state.index_html = Arc::new("<head><title>Audit Science</title></head>".into());
        state.cache.core.insert_swr(
            "rpc:analytics.scorecard".into(),
            Bytes::from_static(br#"{"journals":[]}"#),
            Duration::from_secs(300),
            Duration::from_secs(1800),
        );
        let router = app(state, dir);
        let response = router
            .clone()
            .oneshot(Request::get("/scorecard").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let html = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let html = std::str::from_utf8(&html).unwrap();
        assert!(html.contains("<title>Journal Scorecard — Audit Science</title>"));
        assert!(html.contains(r#""analytics.scorecard":{"journals":[]}"#));
        for method in ["GET", "POST"] {
            let request = Request::builder()
                .method(method)
                .uri("/rpc/analytics.scorecard")
                .body(Body::empty())
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                axum::body::to_bytes(response.into_body(), 64)
                    .await
                    .unwrap(),
                r#"{"journals":[]}"#
            );
        }
    }

    #[tokio::test]
    async fn routes_reject_bad_calls_without_a_database() {
        let pool = PgPoolOptions::new()
            .connect_lazy("postgres://localhost/test")
            .unwrap();
        pool.close().await;
        let dir = PathBuf::from(".");
        let state = build_state(pool, &dir);
        let router = app(state, dir);
        for (method, url, status) in [
            ("GET", "/healthz", 503),
            ("POST", "/rpc/unknown", 404),
            ("DELETE", "/rpc/findings.list", 405),
            ("POST", "/rpc/findings.get", 422),
            ("GET", "/rpc/findings.get", 400),
            ("GET", "/rpc/findings.get?id=0", 404),
            ("GET", "/rpc/findings.related", 400),
            ("GET", "/rpc/findings.related?id=0", 404),
            ("GET", "/og/default.png", 200),
            ("GET", "/og/finding/0.png", 404),
            ("GET", "/og/paper/invalid%20id.png", 404),
        ] {
            let request = Request::builder()
                .method(method)
                .uri(url)
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap();
            assert_eq!(
                router.clone().oneshot(request).await.unwrap().status(),
                status,
                "failed for {method} {url}"
            );
        }
    }

    #[tokio::test]
    async fn middleware_enforces_rate_limit_and_origin_secret() {
        let pool = PgPoolOptions::new()
            .connect_lazy("postgres://localhost/test")
            .unwrap();
        pool.close().await;
        let dir = PathBuf::from(".");
        let mut state = build_state(pool, &dir);
        state.general_limiter = Arc::new(RateLimiter::new(2.0, 0.01, true));
        state.origin_secret = Some(Arc::new("s3cr3t".into()));
        let router = app(state, dir);

        // Missing secret -> 403
        let req = Request::builder()
            .method("GET")
            .uri("/og/default.png")
            .body(Body::empty())
            .unwrap();
        assert_eq!(router.clone().oneshot(req).await.unwrap().status(), 403);

        // Valid secret -> 2 allowed, 3rd returns 429 with Retry-After
        for expected in [200, 200, 429] {
            let req = Request::builder()
                .method("GET")
                .uri("/og/default.png")
                .header("x-origin-secret", "s3cr3t")
                .header("x-forwarded-for", "198.51.100.42")
                .body(Body::empty())
                .unwrap();
            let resp = router.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), expected);
            if expected == 429 {
                assert!(resp.headers().contains_key(header::RETRY_AFTER));
            }
        }
    }

    #[test]
    fn analytics_script_injection() {
        let base = "<html><head><title>Test</title></head><body></body></html>".to_owned();
        assert_eq!(inject_analytics_script(base.clone(), None, Some("id"), None), base);
        assert_eq!(
            inject_analytics_script(base.clone(), Some("https://stats.example/s.js"), None, None),
            base
        );
        assert_eq!(
            inject_analytics_script(
                base.clone(),
                Some("javascript:alert(1)"),
                Some("abc"),
                None
            ),
            base
        );

        let injected = inject_analytics_script(
            base,
            Some("https://stats.example/s.js"),
            Some("site-123"),
            Some("audit.science"),
        );
        assert!(injected.contains(
            "<script defer src=\"https://stats.example/s.js\" data-website-id=\"site-123\" data-domains=\"audit.science\"></script>"
        ));
        assert!(injected.ends_with("</head><body></body></html>"));
    }

    #[tokio::test]
    async fn public_doi_api_llms_openapi_robots_and_sitemaps_work() {
        let pool = PgPoolOptions::new()
            .connect_lazy("postgres://localhost/test")
            .unwrap();
        pool.close().await;
        let dir = PathBuf::from(".");
        let mut state = build_state(pool, &dir);
        state.index_html = Arc::new(
            "<html><head><title>Audit Science</title></head><body><div id=\"root\"></div></body></html>"
                .into(),
        );
        // Pre-populate cached DOI responses covering all 3 states.
        let found_json = json!({
            "doi": "10.1038/s41586-022-04754-6",
            "status": "audited_with_findings",
            "audited": true,
            "audit_url": "https://audit.science/paper/PMC9123456",
            "doi_url": "https://audit.science/10.1038/s41586-022-04754-6",
            "paper": {
                "pmcid": "PMC9123456",
                "doi": "10.1038/s41586-022-04754-6",
                "title": "Example High-Impact Paper",
                "authors": ["Alice Smith", "Bob Jones"],
                "journal": "Nature",
                "year": 2022,
                "citations": 420,
                "is_retracted": false,
                "has_correction": false,
                "has_expression_of_concern": false
            },
            "public_finding_count": 1,
            "findings": [{
                "id": 999,
                "severity": "critical",
                "outcome_impact": "changes_or_invalidates_outcome",
                "modality": "synthetic_or_prng_data",
                "category": "data_integrity",
                "headline": "Synthetic column in Figure 2",
                "summary": "Column values match a PRNG stream.",
                "has_visual_proof": false,
                "cross_model_verified": true,
                "url": "https://audit.science/finding/999",
                "created_at": "2026-01-01T00:00:00Z"
            }]
        });
        let clean_json = json!({
            "doi": "10.1038/clean-paper-2024",
            "status": "audited_clean",
            "audited": true,
            "audit_url": "https://audit.science/10.1038/clean-paper-2024",
            "doi_url": "https://audit.science/10.1038/clean-paper-2024",
            "paper": {
                "pmcid": "PMC7777777",
                "doi": "10.1038/clean-paper-2024",
                "title": "Clean Screened Study",
                "authors": ["Carol Lee"],
                "journal": "Nature",
                "year": 2024,
                "citations": 12,
                "is_retracted": false,
                "has_correction": false,
                "has_expression_of_concern": false
            },
            "public_finding_count": 0,
            "findings": []
        });
        let missing_json = json!({
            "doi": "10.9999/not-audited-yet",
            "status": "not_audited",
            "audited": false,
            "audit_url": "https://audit.science/10.9999/not-audited-yet",
            "doi_url": "https://audit.science/10.9999/not-audited-yet",
            "paper": null,
            "public_finding_count": 0,
            "findings": []
        });
        state.cache.entities.insert(
            "api:v1:doi:10.1038/s41586-022-04754-6".into(),
            Bytes::from(serde_json::to_vec(&found_json).unwrap()),
            Duration::from_secs(60),
        );
        state.cache.entities.insert(
            "api:v1:doi:10.1038/clean-paper-2024".into(),
            Bytes::from(serde_json::to_vec(&clean_json).unwrap()),
            Duration::from_secs(60),
        );
        state.cache.entities.insert(
            "api:v1:doi:10.9999/not-audited-yet".into(),
            Bytes::from(serde_json::to_vec(&missing_json).unwrap()),
            Duration::from_secs(60),
        );

        let router = app(state, dir);

        // 1. Direct DOI route with findings redirects to /paper/{pmcid}
        for path in [
            "/10.1038/s41586-022-04754-6",
            "/doi/10.1038/s41586-022-04754-6",
        ] {
            let resp = router
                .clone()
                .oneshot(Request::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::FOUND, "{path}");
            assert_eq!(
                resp.headers().get(header::LOCATION).unwrap(),
                "/paper/PMC9123456"
            );
        }

        // 2. Direct DOI route for audited clean paper renders 200 status page with JSON-LD + semantic HTML
        let clean_resp = router
            .clone()
            .oneshot(
                Request::get("/10.1038/clean-paper-2024")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(clean_resp.status(), StatusCode::OK);
        let clean_html = String::from_utf8(
            axum::body::to_bytes(clean_resp.into_body(), 32768)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(clean_html.contains("Clean Screened Study"));
        assert!(clean_html.contains("Audited · 0 confirmed public findings"));
        assert!(clean_html.contains(r#"type="application/ld+json""#));
        assert!(clean_html.contains("https://doi.org/10.1038/clean-paper-2024"));

        // 3. Direct DOI route for not-audited (or embargoed) paper renders 200 with noindex
        let miss_resp = router
            .clone()
            .oneshot(
                Request::get("/10.9999/not-audited-yet")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(miss_resp.status(), StatusCode::OK);
        let miss_html = String::from_utf8(
            axum::body::to_bytes(miss_resp.into_body(), 32768)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(miss_html.contains("Not yet audited"));
        assert!(miss_html.contains(r#"<meta name="robots" content="noindex, follow"/>"#));

        // 4. JSON API with CORS + OPTIONS preflight + validation
        let api_resp = router
            .clone()
            .oneshot(
                Request::get("/api/v1/doi/10.1038/s41586-022-04754-6")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(api_resp.status(), StatusCode::OK);
        assert_eq!(
            api_resp.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(),
            "*"
        );
        let bad_api = router
            .clone()
            .oneshot(
                Request::get("/api/v1/doi/not-a-doi")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_api.status(), StatusCode::BAD_REQUEST);

        let preflight = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("OPTIONS")
                    .uri("/api/v1/dois")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            preflight.headers().get(header::ACCESS_CONTROL_ALLOW_ORIGIN).unwrap(),
            "*"
        );

        // Batch validation: empty & >100 rejected with 400
        let empty_batch = router
            .clone()
            .oneshot(
                Request::post("/api/v1/dois")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"dois":[]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_batch.status(), StatusCode::BAD_REQUEST);

        let huge = serde_json::to_string(&json!({"dois": vec!["10.1038/x"; 101]})).unwrap();
        let huge_batch = router
            .clone()
            .oneshot(
                Request::post("/api/v1/dois")
                    .header("content-type", "application/json")
                    .body(Body::from(huge))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(huge_batch.status(), StatusCode::BAD_REQUEST);

        // 5. /robots.txt, /llms.txt, /openapi.json, /sitemaps/pages.xml
        for (url, expected_snippet) in [
            ("/robots.txt", "Sitemap: https://audit.science/sitemap.xml"),
            ("/llms.txt", "/api/v1/doi/<DOI>"),
            ("/openapi.json", "\"openapi\": \"3.1.0\""),
            ("/sitemaps/pages.xml", "https://audit.science/scorecard"),
        ] {
            let r = router
                .clone()
                .oneshot(Request::get(url).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::OK, "{url}");
            let body = String::from_utf8(
                axum::body::to_bytes(r.into_body(), 65536)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert!(body.contains(expected_snippet), "{url} missing {expected_snippet}");
        }
    }

    #[tokio::test]
    async fn paper_and_finding_pages_render_seo_title_json_ld_and_ssr_markup() {
        let pool = PgPoolOptions::new()
            .connect_lazy("postgres://localhost/test")
            .unwrap();
        pool.close().await;
        let dir = PathBuf::from(".");
        let mut state = build_state(pool, &dir);
        state.index_html = Arc::new(
            "<html><head><title>Audit Science</title></head><body><div id=\"root\"></div></body></html>"
                .into(),
        );
        let paper_payload = json!({
            "paper": {
                "pmcid": "PMC1234567",
                "doi": "10.1038/s41586-024-00001-x",
                "title": "CRISPR <i>in vivo</i> editing in mice",
                "authors": ["Jane Doe", {"name": "John Roe"}],
                "journal_canonical": "Nature",
                "year": 2024,
                "citations": 250,
                "is_retracted": false,
                "has_correction": false,
                "has_expression_of_concern": false,
                "updated_at": "2026-02-01T00:00:00Z"
            },
            "headline_findings": [{
                "id": 42,
                "effective_severity": "critical",
                "conclusion_impact": "changes_or_invalidates_outcome",
                "lay_title": "Duplicated microscopy panel in Figure 3b",
                "lay_summary": "Two panels reported as distinct treatments share identical tissue regions.",
                "created_at": "2026-01-15T00:00:00Z"
            }],
            "author_diagnostics": [],
            "inconsequential_findings": []
        });
        let finding_payload = json!({
            "finding": {
                "id": 42,
                "effective_severity": "critical",
                "conclusion_impact": "changes_or_invalidates_outcome",
                "title": "Panel duplication",
                "summary": "Technical summary",
                "lay_title": "Duplicated microscopy panel in Figure 3b",
                "lay_summary": "Two panels reported as distinct treatments share identical tissue regions.",
                "lay_what_happened": "Exact pixel overlap confirmed.",
                "lay_why_it_matters": "Undermines the primary treatment claim.",
                "evidence_json": {},
                "created_at": "2026-01-15T00:00:00Z",
                "updated_at": "2026-02-01T00:00:00Z"
            },
            "paper": {
                "pmcid": "PMC1234567",
                "doi": "10.1038/s41586-024-00001-x",
                "title": "CRISPR <i>in vivo</i> editing in mice",
                "authors": ["Jane Doe", {"name": "John Roe"}],
                "journal_canonical": "Nature",
                "year": 2024,
                "citations": 250
            },
            "linked_papers": [],
            "reviews": [],
            "sibling_findings": []
        });
        state.cache.entities.insert(
            "rpc:papers.get:PMC1234567".into(),
            Bytes::from(serde_json::to_vec(&paper_payload).unwrap()),
            Duration::from_secs(60),
        );
        state.cache.entities.insert(
            "rpc:findings.get:42".into(),
            Bytes::from(serde_json::to_vec(&finding_payload).unwrap()),
            Duration::from_secs(60),
        );

        let router = app(state, dir);

        let paper_resp = router
            .clone()
            .oneshot(Request::get("/paper/PMC1234567").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(paper_resp.status(), StatusCode::OK);
        let paper_html = String::from_utf8(
            axum::body::to_bytes(paper_resp.into_body(), 65536)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(paper_html.contains("<title>CRISPR in vivo editing in mice (10.1038/s41586-024-00001-x) — Audit Science</title>"));
        assert!(paper_html.contains("DOI: 10.1038/s41586-024-00001-x"));
        assert!(paper_html.contains(r#"<script type="application/ld+json">"#));
        assert!(paper_html.contains("ScholarlyArticle"));
        assert!(paper_html.contains("https://doi.org/10.1038/s41586-024-00001-x"));
        assert!(paper_html.contains("Jane Doe, John Roe"));
        assert!(paper_html.contains("Duplicated microscopy panel in Figure 3b"));

        let finding_resp = router
            .clone()
            .oneshot(Request::get("/finding/42").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(finding_resp.status(), StatusCode::OK);
        let finding_html = String::from_utf8(
            axum::body::to_bytes(finding_resp.into_body(), 65536)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(finding_html.contains("10.1038/s41586-024-00001-x"));
        assert!(finding_html.contains("CRISPR in vivo editing in mice"));
        assert!(finding_html.contains(r#"<script type="application/ld+json">"#));
        assert!(finding_html.contains("Exact pixel overlap confirmed."));
        assert!(finding_html.contains("Undermines the primary treatment claim."));
    }
}
