use anyhow::{Result, ensure};
use reqwest::{
    Client, Response, Url,
    header::{LOCATION, RETRY_AFTER},
};
use std::{
    collections::HashMap,
    time::{Duration, SystemTime},
};
use tokio::time::{Instant, sleep_until};

#[derive(Debug, thiserror::Error)]
#[error("rate limited by {0}")]
pub struct RateLimited(String);

struct Host {
    next: Instant,
    interval: Duration,
    successes: u32,
    failures: u32,
    open_until: Instant,
}

pub struct Http {
    client: Client,
    hosts: HashMap<String, Host>,
    minimum: Duration,
    threshold: u32,
    cooldown: Duration,
}

fn retry_after(value: &str) -> Duration {
    let value = value.trim();
    if let Ok(s) = value.parse::<u64>() {
        return Duration::from_secs(s);
    }
    httpdate::parse_http_date(value)
        .ok()
        .and_then(|t| t.duration_since(SystemTime::now()).ok())
        .unwrap_or_default()
}

pub fn trusted(url: &Url) -> bool {
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && url.port().is_none()
        && url.host_str().is_some_and(|h| {
            [
                "pmc-oa-opendata.s3.amazonaws.com",
                "www.ebi.ac.uk",
                "ftp.ncbi.nlm.nih.gov",
                "www.ncbi.nlm.nih.gov",
                "static-content.springer.com",
                "media.springernature.com",
                "cdn.elifesciences.org",
                "elifesciences.org",
                "journals.plos.org",
                "nature.com",
                "figshare.com",
                "zenodo.org",
                "datadryad.org",
                "osf.io",
                "api.github.com",
                "raw.githubusercontent.com",
                "dataverse.harvard.edu",
            ]
            .iter()
            .any(|domain| h == *domain || h.strip_suffix(domain).is_some_and(|s| s.ends_with('.')))
        })
}

impl Http {
    pub fn new() -> Result<Self> {
        let min = std::env::var("PUBLISHER_MIN_INTERVAL_SEC").unwrap_or_default();
        let seconds = if min.is_empty() { 2.5 } else { min.parse()? };
        let minimum = Duration::try_from_secs_f64(if seconds == 0. { 2.5 } else { seconds })?;
        ensure!(
            minimum <= Duration::from_secs(86400),
            "invalid publisher pacing interval"
        );
        Ok(Self {
            client: Client::builder()
                .https_only(true)
                .redirect(reqwest::redirect::Policy::none())
                .user_agent("ScienceAudit/2.0 (https://audit.science)")
                .connect_timeout(Duration::from_secs(6))
                .timeout(Duration::from_secs(90))
                .build()?,
            hosts: HashMap::new(),
            minimum,
            threshold: std::env::var("PUBLISHER_BREAKER_THRESHOLD")
                .unwrap_or_else(|_| "3".into())
                .parse::<u32>()?
                .max(1),
            cooldown: Duration::try_from_secs_f64(
                std::env::var("PUBLISHER_BREAKER_COOLDOWN_SEC")
                    .unwrap_or_else(|_| "600".into())
                    .parse()?,
            )?,
        })
    }

    pub async fn get(&mut self, mut url: Url) -> Result<Response> {
        let mut retries = 0;
        for hop in 0..9 {
            let host = url.host_str().unwrap_or_default().to_owned();
            ensure!(
                trusted(&url)
                    || (hop > 0
                        && url.scheme() == "https"
                        && url.username().is_empty()
                        && url.password().is_none()
                        && url.port().is_none()
                        && (host.ends_with(".amazonaws.com") || host == "storage.googleapis.com")),
                "untrusted HTTP destination"
            );
            let minimum = match host.as_str() {
                "pmc-oa-opendata.s3.amazonaws.com" => Duration::from_millis(50),
                "www.ebi.ac.uk" | "ftp.ncbi.nlm.nih.gov" | "www.ncbi.nlm.nih.gov" => {
                    Duration::from_millis(350)
                }
                _ => self.minimum,
            };
            let state = self.hosts.entry(host.clone()).or_insert_with(|| Host {
                next: Instant::now(),
                interval: minimum,
                successes: 0,
                failures: 0,
                open_until: Instant::now(),
            });
            if state.open_until > Instant::now()
                || state.next.saturating_duration_since(Instant::now()) > Duration::from_secs(30)
            {
                return Err(RateLimited(host).into());
            }
            sleep_until(state.next).await;
            state.next = Instant::now() + state.interval;
            let response = self
                .client
                .get(url.clone())
                .send()
                .await
                .map_err(reqwest::Error::without_url)?;
            let status = response.status();
            state.successes = if status.as_u16() == 200 {
                state.successes + 1
            } else {
                0
            };
            if matches!(status.as_u16(), 429 | 503) {
                state.interval = (state.interval * 2).min(Duration::from_secs(30).max(minimum));
                let delay = response
                    .headers()
                    .get(RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .map(retry_after)
                    .unwrap_or_default();
                state.next = Instant::now()
                    + delay
                        .max(state.interval)
                        .min(Duration::from_secs(86400 * 365));
                state.failures += 1;
                if state.failures >= self.threshold {
                    state.open_until = state
                        .next
                        .max(Instant::now() + self.cooldown.min(Duration::from_secs(86400 * 365)));
                    return Err(RateLimited(host).into());
                }
                retries += 1;
                if retries >= 4 {
                    return Err(RateLimited(host).into());
                }
                continue;
            }
            state.failures = 0;
            if state.successes == 20 {
                state.interval = minimum.max(state.interval.mul_f64(0.9));
                state.successes = 0;
            }
            if status.is_redirection() {
                let target = response
                    .headers()
                    .get(LOCATION)
                    .ok_or_else(|| anyhow::anyhow!("redirect missing location"))?;
                url = url.join(target.to_str()?)?;
                continue;
            }
            return response
                .error_for_status()
                .map_err(|e| e.without_url().into());
        }
        anyhow::bail!("too many redirects")
    }
}
