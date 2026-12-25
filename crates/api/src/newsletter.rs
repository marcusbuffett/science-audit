use crate::{ApiError, AppState, ratelimit::extract_client_ip};
use axum::{
    Json,
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::json;

const MAX_EMAIL_LEN: usize = 254;
const MAX_SOURCE_LEN: usize = 200;

#[derive(Deserialize)]
pub struct SubscribeRequest {
    email: String,
    #[serde(default)]
    source_page: Option<String>,
    #[serde(default)]
    website: Option<String>,
}

fn normalize_email(raw: &str) -> Option<String> {
    let email = raw.trim().to_ascii_lowercase();
    if email.len() < 5 || email.len() > MAX_EMAIL_LEN {
        return None;
    }
    if email.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    let (local, domain) = email.split_once('@')?;
    if local.is_empty() || domain.is_empty() || domain.contains('@') {
        return None;
    }
    if !domain.contains('.') || domain.starts_with('.') || domain.ends_with('.') {
        return None;
    }
    let (_, tld) = domain.rsplit_once('.')?;
    if tld.len() < 2 || !tld.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    Some(email)
}

fn ok_response() -> Response {
    (
        StatusCode::OK,
        [(header::CACHE_CONTROL, HeaderValue::from_static("no-store"))],
        Json(json!({ "ok": true })),
    )
        .into_response()
}

pub async fn subscribe(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SubscribeRequest>,
) -> Result<Response, ApiError> {
    let ip = extract_client_ip(&headers, state.trusted_proxy_hops);
    if let Err(retry_after) = state.subscribe_limiter.check(&ip, 1.0) {
        return Err(ApiError::RateLimited(retry_after));
    }

    // Silent honeypot drop so naive bots cannot tell they were filtered.
    if req.website.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        return Ok(ok_response());
    }

    let email = normalize_email(&req.email)
        .ok_or(ApiError::BadRequest("Please enter a valid email address."))?;

    let source_page: Option<String> = req
        .source_page
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(MAX_SOURCE_LEN).collect());

    sqlx::query(
        "INSERT INTO newsletter_subscribers (email, source_page) VALUES ($1, $2) ON CONFLICT (email) DO NOTHING",
    )
    .bind(&email)
    .bind(source_page)
    .execute(&state.pool)
    .await?;

    Ok(ok_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_normalizes_email() {
        assert_eq!(
            normalize_email("  Alice.Smith@University.EDU "),
            Some("alice.smith@university.edu".into())
        );
        for bad in ["", "alice", "alice@domain", "a@b.c", "a@@b.com", "a b@c.com", "a@.com", "a@com."] {
            assert!(normalize_email(bad).is_none(), "should reject {bad:?}");
        }
    }
}
