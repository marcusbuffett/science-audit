use crate::runner::{Mode, PaperScanSummary};
use anyhow::{Context, Result, bail, ensure};
use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use sqlx::{
    PgPool, Row,
    postgres::{PgConnectOptions, PgPoolOptions, PgSslMode},
};
use std::{future::Future, time::Duration};

const FILTERS: &[(&str, &str)] = &[
    ("all", "NOT is_private"),
    ("pmc_oa", "NOT is_private AND corpus_source='pmc_oa'"),
    (
        "europe_pmc_ft",
        "NOT is_private AND corpus_source='europe_pmc_ft'",
    ),
    (
        "staged_publisher",
        "NOT is_private AND (impact_signals ? 'staged_gcs_prefix') AND COALESCE((impact_signals->>'staged_files')::int, 0) > 0",
    ),
    (
        "staged_offline",
        "NOT is_private AND (impact_signals ? 'staged_at') AND COALESCE((impact_signals->>'staged_files')::int, 0) > 0",
    ),
    ("S_only", "NOT is_private AND predicted_grade='S'"),
    ("A_only", "NOT is_private AND predicted_grade='A'"),
    ("B_only", "NOT is_private AND predicted_grade='B'"),
    (
        "nih_author_manuscript",
        "NOT is_private AND corpus_source='nih_author_manuscript'",
    ),
    (
        "springer_nature",
        "NOT is_private AND corpus_source='springer_nature'",
    ),
    (
        "datacite_repo",
        "NOT is_private AND corpus_source='datacite_repo'",
    ),
    (
        "non_pmc",
        "NOT is_private AND corpus_source IN ('springer_nature','datacite_repo','blast_radius_springer','blast_radius_non_pmc')",
    ),
    (
        "blast_radius",
        "NOT is_private AND (impact_signals ? 'blast_radius' OR corpus_source IN ('blast_radius_pmc','blast_radius_springer','blast_radius_non_pmc'))",
    ),
    (
        "blast_radius_pmc",
        "NOT is_private AND (corpus_source='blast_radius_pmc' OR (impact_signals ? 'blast_radius' AND left(pmcid, 3)='PMC'))",
    ),
    (
        "blast_radius_springer",
        "NOT is_private AND (corpus_source='blast_radius_springer' OR (impact_signals ? 'blast_radius' AND corpus_source='springer_nature'))",
    ),
    (
        "blast_radius_non_pmc",
        "NOT is_private AND corpus_source IN ('blast_radius_springer','blast_radius_non_pmc')",
    ),
    (
        "openalex_pdf",
        "NOT is_private AND (corpus_source='openalex_pdf' OR impact_signals ? 'openalex_pdf_gcs_uri')",
    ),
    (
        "high_impact_oa",
        "NOT is_private AND corpus_source IN ('pmc_oa','nih_author_manuscript','blast_radius_pmc','europe_pmc_ft') AND (predicted_grade='S' OR COALESCE(citations,0) >= 50)",
    ),
    (
        "public_biotech",
        "is_private = TRUE AND private_scope = 'public_biotech'",
    ),
];

fn filter_sql(name: &str) -> Result<&'static str> {
    FILTERS
        .iter()
        .find(|(key, _)| *key == name)
        .map(|(_, sql)| *sql)
        .context("unknown BATCH_CORPUS_FILTER")
}

#[derive(Clone, Copy)]
pub struct Queue {
    filter: &'static str,
    kind: &'static str,
    pub mode: Mode,
    min_priority: Option<f64>,
}

pub struct Paper {
    pub id: String,
    pub doi: Option<String>,
    pub title: Option<String>,
    pub journal: Option<String>,
    pub year: Option<i32>,
    pub s3_key: Option<String>,
    #[allow(dead_code)]
    pub ftp_path: Option<String>,
    pub corpus_source: String,
    pub impact_signals: Value,
    pub source_urls: Value,
    job: String,
    grade: String,
    private: bool,
    scope: Option<String>,
    lease: Lease,
}

enum Lease {
    Normal(DateTime<Utc>),
    Rescan { kind: &'static str, stamp: String },
}

#[derive(Debug, thiserror::Error)]
#[error("lost claim")]
pub struct LostClaim;

fn fenced(rows: u64) -> Result<()> {
    ensure!(rows == 1, LostClaim);
    Ok(())
}

pub async fn retry<F, Fut, T>(mut work: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut delays = [2, 4, 8, 16, 32].into_iter();
    loop {
        let err = match work().await {
            Ok(v) => return Ok(v),
            Err(e) => e,
        };
        let transient = match err.downcast_ref::<sqlx::Error>() {
            Some(
                sqlx::Error::Io(_)
                | sqlx::Error::PoolTimedOut
                | sqlx::Error::Tls(_)
                | sqlx::Error::Protocol(_),
            ) => true,
            Some(sqlx::Error::Database(e)) => e.code().is_some_and(|code| {
                code.starts_with("08")
                    || matches!(code.as_ref(), "57P01" | "57P02" | "57P03" | "53300")
            }),
            _ => false,
        };
        let Some(delay) = delays.next().filter(|_| transient) else {
            return Err(err);
        };
        tracing::warn!(delay, "retrying database connection");
        tokio::time::sleep(Duration::from_secs(delay)).await;
    }
}

pub fn pool(url: &str) -> Result<PgPool> {
    let (address, params) = url.split_once('?').unwrap_or((url, ""));
    let mut opts: PgConnectOptions =
        if address.contains("@/") && params.split('&').any(|p| p.starts_with("host=")) {
            url.replacen("@/", "@localhost/", 1).parse()?
        } else {
            url.parse()?
        };
    if opts.get_socket().is_none()
        && !matches!(opts.get_host(), "localhost" | "127.0.0.1" | "::1")
        && matches!(
            opts.get_ssl_mode(),
            PgSslMode::Disable | PgSslMode::Allow | PgSslMode::Prefer
        )
    {
        opts = opts.ssl_mode(PgSslMode::VerifyFull);
    }
    Ok(PgPoolOptions::new()
        .max_connections(1)
        .idle_timeout(Duration::from_secs(5))
        .acquire_timeout(Duration::from_secs(8))
        .connect_lazy_with(opts))
}

impl Queue {
    pub fn new(corpus: &str, scan_mode: &str, fast: bool, min_priority: f64) -> Result<Self> {
        ensure!(
            min_priority.is_finite() && min_priority >= 0.0,
            "invalid BATCH_MIN_PRIORITY"
        );
        let filter = filter_sql(corpus)?;
        let (kind, mode) = match scan_mode {
            "normal" => ("scan", if fast { Mode::Xml } else { Mode::All }),
            "v4_xml_rescan" => ("v4_xml", Mode::Xml),
            "v5_rescan" => ("v5", Mode::All),
            "v6_rescan" => ("v6", Mode::All),
            "v7_rescan" => ("v7", Mode::All),
            "v8_rescan" => ("v8", Mode::All),
            "v9_rescan" => ("v9", Mode::All),
            "v10_rescan" => ("v10", Mode::All),
            "v10b_rescan" => ("v10b", Mode::All),
            "v12_rescan" => ("v12", Mode::All),
            "v13_rescan" => ("v13", Mode::All),
            "v14_rescan" => ("v14", Mode::All),
            "v15_rescan" => ("v15", Mode::All),
            "v16_rescan" => ("v16", Mode::All),
            "images_only" => ("v21_img", Mode::Visual),
            "panel_index_backfill" => ("panel_idx", Mode::PanelIndex),
            "v16_numeric_index" => ("v16_numeric", Mode::Workbook),
            _ => bail!("unknown BATCH_SCAN_MODE"),
        };
        Ok(Self {
            filter,
            kind,
            mode,
            min_priority: (min_priority > 0.0).then_some(min_priority),
        })
    }

    fn claim_normal_sql(&self) -> String {
        let min_clause = if self.min_priority.is_some() {
            " AND priority_score >= $3"
        } else {
            ""
        };
        format!(
            "UPDATE grade_s_candidates SET scan_status='claimed',batch_job_id=$2,claimed_at=now(),updated_at=now()
                WHERE pmcid IN (SELECT pmcid FROM grade_s_candidates WHERE scan_status='pending'
                AND {}{} AND COALESCE((impact_signals->>'scan_deferred_until')::timestamptz <= now(),true)
                ORDER BY priority_score DESC,citations DESC,pmcid FOR UPDATE SKIP LOCKED LIMIT $1)
                RETURNING *",
            self.filter, min_clause
        )
    }

    pub async fn requeue(&self, pool: &PgPool, task: u32) -> Result<()> {
        if task == 0 && self.kind == "scan" {
            sqlx::query(
                "UPDATE grade_s_candidates SET scan_status='pending',
                batch_job_id=NULL,claimed_at=NULL,updated_at=now()
                WHERE scan_status='claimed' AND claimed_at < now()-interval '65 minutes'",
            )
            .execute(pool)
            .await?;
        }
        Ok(())
    }

    fn claim_rescan(&self) -> String {
        let kind = self.kind;
        let scope = match kind {
            "v21_img" => "NOT is_private AND corpus_source='pmc_oa' AND priority_score >= 70 AND scan_status=states.status".into(),
            "v4_xml" => "NOT is_private AND predicted_grade='S' AND scan_status IN ('scanned_clean','flagged')".into(),
            "v5" if self.filter != filter_sql("S_only").unwrap() => "NOT is_private AND predicted_grade IN ('S','A') AND scan_status IN ('scanned_clean','flagged')".into(),
            _ => format!("{} AND scan_status IN ('scanned_clean','flagged')",self.filter),
        };
        let min_clause = if self.min_priority.is_some() {
            " AND priority_score >= $2"
        } else {
            ""
        };
        let mut candidates = format!(
            "SELECT pmcid,priority_score,citations FROM grade_s_candidates
            WHERE {scope}{min_clause} AND NOT (impact_signals ? '{kind}_done')
            AND COALESCE((impact_signals->>'{kind}_deferred_until')::timestamptz <= now(),true)
            AND (NOT (impact_signals ? '{kind}_claimed') OR
                (impact_signals->>'{kind}_claimed')::timestamptz < now()-interval '65 minutes')
            ORDER BY priority_score DESC,citations DESC,pmcid
            FOR UPDATE SKIP LOCKED LIMIT $1"
        );
        if kind == "v21_img" {
            candidates = format!("SELECT candidates.pmcid FROM (VALUES ('pending'),('scanned_clean'),('flagged')) AS states(status)
                CROSS JOIN LATERAL ({candidates}) candidates ORDER BY priority_score DESC,citations DESC,pmcid LIMIT $1");
        }
        format!(
            "UPDATE grade_s_candidates SET impact_signals=impact_signals ||
            jsonb_build_object('{kind}_claimed',now()), updated_at=now()
            WHERE pmcid IN (SELECT pmcid FROM ({candidates}) queue)
            RETURNING *,impact_signals->>'{kind}_claimed' AS lease"
        )
    }

    pub async fn claim(&self, pool: &PgPool, job: &str, count: u32) -> Result<Vec<Paper>> {
        let mut tx = pool.begin().await?;
        let rows = if self.kind == "scan" {
            let sql = self.claim_normal_sql();
            let mut q = sqlx::query(&sql).bind(i64::from(count)).bind(job);
            if let Some(min_p) = self.min_priority {
                q = q.bind(min_p);
            }
            q.fetch_all(&mut *tx).await?
        } else {
            let sql = self.claim_rescan();
            let mut q = sqlx::query(&sql).bind(i64::from(count));
            if let Some(min_p) = self.min_priority {
                q = q.bind(min_p);
            }
            q.fetch_all(&mut *tx).await?
        };
        let mut papers = Vec::with_capacity(rows.len());
        for row in rows {
            papers.push(Paper {
                id: row.try_get("pmcid")?,
                doi: row.try_get("doi")?,
                title: row.try_get("title").ok().flatten(),
                journal: row.try_get("journal").ok().flatten(),
                year: row.try_get("year").ok().flatten(),
                s3_key: row.try_get("s3_key")?,
                ftp_path: row.try_get("ftp_path")?,
                corpus_source: row.try_get("corpus_source")?,
                impact_signals: row.try_get("impact_signals")?,
                source_urls: row.try_get("source_urls")?,
                job: job.into(),
                grade: row.try_get("predicted_grade")?,
                private: row.try_get("is_private")?,
                scope: row.try_get("private_scope")?,
                lease: if self.kind == "scan" {
                    Lease::Normal(row.try_get("claimed_at")?)
                } else {
                    Lease::Rescan {
                        kind: self.kind,
                        stamp: row.try_get("lease")?,
                    }
                },
            });
        }
        tx.commit().await?;
        Ok(papers)
    }

    pub async fn defer(&self, pool: &PgPool, p: &Paper) -> Result<()> {
        let kind = self.kind;
        let deferrals = format!("COALESCE((impact_signals->>'{kind}_deferrals')::int,0)");
        let patch = format!(
            "jsonb_build_object('{kind}_deferrals',{deferrals}+1,
            '{kind}_deferred_until',now()+interval '6 hours'*least(4,power(2,{deferrals})))"
        );
        let result = match &p.lease {
            Lease::Normal(stamp) => {
                sqlx::query(&format!(
                    "UPDATE grade_s_candidates SET scan_status='pending',
                batch_job_id=NULL,claimed_at=NULL,error_message=NULL,
                impact_signals=COALESCE(impact_signals,'{{}}'::jsonb)||{patch},updated_at=now()
                WHERE pmcid=$1 AND scan_status='claimed' AND batch_job_id=$2 AND claimed_at=$3"
                ))
                .bind(&p.id)
                .bind(&p.job)
                .bind(stamp)
                .execute(pool)
                .await?
            }
            Lease::Rescan { stamp, .. } => {
                sqlx::query(&format!(
                    "UPDATE grade_s_candidates SET
                impact_signals=(impact_signals-'{kind}_claimed')||{patch},updated_at=now()
                WHERE pmcid=$1 AND impact_signals->>'{kind}_claimed'=$2"
                ))
                .bind(&p.id)
                .bind(stamp)
                .execute(pool)
                .await?
            }
        };
        fenced(result.rows_affected())
    }

    pub async fn finish(
        &self,
        pool: &PgPool,
        p: &Paper,
        scan: Result<&PaperScanSummary, &str>,
        pdf: u64,
    ) -> Result<(&'static str, Vec<i64>)> {
        let mut patch = json!({});
        let mut has_books = false;
        let (hits, error, state) = match scan {
            Ok(s) => {
                if !matches!(self.mode, Mode::Xml | Mode::Visual | Mode::PanelIndex) {
                    has_books = s.workbooks > 0;
                    if !matches!(self.kind, "v16" | "v16_numeric") {
                        patch["assets"] = json!({"xml":s.xmls,"pdf":pdf,"figures":s.figures,"workbooks":s.workbooks});
                    }
                }
                (
                    s.hits.as_slice(),
                    None,
                    if s.hits.is_empty() {
                        "scanned_clean"
                    } else {
                        "flagged"
                    },
                )
            }
            Err(_) if matches!(p.lease, Lease::Rescan { .. }) => return Ok(("failed", vec![])),
            Err(e) => (&[][..], Some(e), "failed"),
        };
        let mut tx = pool.begin().await?;
        let update=match &p.lease {
            Lease::Normal(stamp)=>sqlx::query("UPDATE grade_s_candidates SET scan_status=$1,findings_proposed=$2,error_message=$3,
                has_source_data=has_source_data OR $4,impact_signals=COALESCE(impact_signals,'{}'::jsonb)||$5,
                scanned_at=now(),updated_at=now() WHERE pmcid=$6 AND scan_status='claimed' AND batch_job_id=$7 AND claimed_at=$8")
                .bind(state).bind(i32::try_from(hits.len())?).bind(error).bind(has_books).bind(patch)
                .bind(&p.id).bind(&p.job).bind(stamp).execute(&mut *tx).await?,
            Lease::Rescan {kind,stamp}=>{
                patch[format!("{kind}_done")]=true.into();
                sqlx::query(&format!("UPDATE grade_s_candidates SET has_source_data=has_source_data OR $1,
                    impact_signals=(impact_signals-'{kind}_claimed')||$2,updated_at=now()
                    WHERE pmcid=$3 AND impact_signals->>'{kind}_claimed'=$4 AND NOT (impact_signals ? '{kind}_done')"))
                    .bind(has_books).bind(patch).bind(&p.id).bind(stamp).execute(&mut *tx).await?
            }
        };
        fenced(update.rows_affected())?;
        let mut ids = vec![];
        if !hits.is_empty() {
            sqlx::query("SELECT pg_advisory_xact_lock(99001)")
                .execute(&mut *tx)
                .await?;
            let mut id: i64 = sqlx::query_scalar("SELECT COALESCE(MAX(id),0)+1 FROM scanner_hits")
                .fetch_one(&mut *tx)
                .await?;
            for hit in hits {
                let name = &hit.scanner_name;
                let version = name
                    .split_once('/')
                    .and_then(|(prefix, _)| prefix.strip_prefix("batch_v")?.parse::<u8>().ok());
                let evidence = hit.evidence(&p.job, &p.grade)?;
                if matches!(version,Some(10..=17)) && sqlx::query_scalar::<_,bool>(
                    "SELECT EXISTS (SELECT 1 FROM findings f JOIN scanner_hits sh ON sh.id=f.source_hit_id
                    WHERE f.paper_id=$1 AND f.effective_verdict='confirmed' AND sh.scanner_name=$2
                    AND ($3='' OR trim(COALESCE(NULLIF(sh.evidence_json->>'book',''),NULLIF(sh.evidence_json->>'file',''),
                        NULLIF(sh.evidence_json->>'figure',''),NULLIF(sh.evidence_json->'evidence_json'->>'figure',''),
                        sh.evidence_json->>'asset','')) IN ('',$3)))")
                    .bind(&p.id).bind(name).bind(hit.asset.trim()).fetch_one(&mut *tx).await? { continue; }
                let result=sqlx::query("INSERT INTO scanner_hits (id,paper_id,scanner_name,score,status,summary,evidence_json,is_private,private_scope)
                    SELECT $1,$2,$3,$4,'new',$5,$6,$7,$8 WHERE NOT EXISTS (
                    SELECT 1 FROM scanner_hits WHERE paper_id=$2 AND scanner_name=$3 AND ($9 OR evidence_json->>'fingerprint'=$10))")
                    .bind(id).bind(&p.id).bind(name).bind(hit.score).bind(format!("Review {}",hit.rule.replace('_'," ")))
                    .bind(&evidence).bind(p.private).bind(if p.private {p.scope.as_deref()} else {None})
                    .bind(matches!(version,Some(4..=6))).bind(evidence["fingerprint"].as_str()).execute(&mut *tx).await?;
                if result.rows_affected() == 1 {
                    ids.push(id);
                    id += 1;
                }
            }
        }
        tx.commit().await?;
        Ok((
            if matches!(p.lease, Lease::Rescan { .. }) {
                "rescanned"
            } else {
                state
            },
            ids,
        ))
    }
}

#[cfg(test)]
impl Paper {
    pub(crate) fn test_fixture(
        id: &str,
        doi: Option<&str>,
        corpus_source: &str,
        impact_signals: Value,
        source_urls: Value,
    ) -> Self {
        Self {
            id: id.into(),
            doi: doi.map(Into::into),
            title: None,
            journal: None,
            year: Some(2024),
            s3_key: None,
            ftp_path: None,
            corpus_source: corpus_source.into(),
            impact_signals,
            source_urls,
            job: "test-job".into(),
            grade: "S".into(),
            private: false,
            scope: None,
            lease: Lease::Normal(Utc::now()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whitelist() {
        assert_eq!(FILTERS.len(), 19);
        for (name, sql) in FILTERS {
            assert_eq!(filter_sql(name).unwrap(), *sql);
            assert_eq!(sql.starts_with("NOT is_private"), *name != "public_biotech");
        }
        assert_eq!(
            filter_sql("openalex_pdf").unwrap(),
            "NOT is_private AND (corpus_source='openalex_pdf' OR impact_signals ? 'openalex_pdf_gcs_uri')"
        );
        let q_oa = Queue::new("openalex_pdf", "normal", false, 0.0).unwrap();
        assert!(q_oa.claim_normal_sql().contains("openalex_pdf_gcs_uri"));
        let q_all_prio = Queue::new("all", "normal", false, 26000.0).unwrap();
        assert!(q_all_prio.claim_normal_sql().contains("NOT is_private"));
        assert!(q_all_prio.claim_normal_sql().contains("priority_score >= $3"));
        for bad in ["", "ALL", "all OR true", "S_only; DROP TABLE scanner_hits"] {
            assert!(Queue::new(bad, "normal", false, 0.0).is_err());
        }
        assert!(Queue::new("all", "v6_rescan';--", false, 0.0).is_err());
    }

    #[test]
    fn min_priority_filter_sql() {
        let q0 = Queue::new("pmc_oa", "normal", false, 0.0).unwrap();
        assert_eq!(q0.min_priority, None);
        assert!(!q0.claim_normal_sql().contains("priority_score >="));

        let q_hi = Queue::new("pmc_oa", "normal", false, 10000.0).unwrap();
        assert_eq!(q_hi.min_priority, Some(10000.0));
        assert!(q_hi.claim_normal_sql().contains("AND priority_score >= $3"));

        let q_rescan = Queue::new("pmc_oa", "v16_rescan", false, 10000.0).unwrap();
        assert!(q_rescan.claim_rescan().contains("AND priority_score >= $2"));

        assert!(Queue::new("pmc_oa", "normal", false, -1.0).is_err());
        assert!(Queue::new("pmc_oa", "normal", false, f64::NAN).is_err());
        assert!(Queue::new("pmc_oa", "normal", false, f64::INFINITY).is_err());
    }
}
