mod fetch;
mod pacing;
mod queue;
mod runner;
mod shards;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use pacing::{Http, RateLimited};
use queue::{LostClaim, Queue, retry};
use runner::{Index, Mode, Runner};
use shards::{NumericShardEmitter, PanelShardEmitter};
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::signal::unix::{SignalKind, signal};

#[derive(Parser)]
#[command(name = "science-audit-worker")]
struct Cli {
    #[command(subcommand)]
    command: Action,
    #[arg(long, global = true, env = "BLOOD_SCANNER_BIN")]
    blood_bin: Option<PathBuf>,
    #[arg(long, global = true)]
    preflight_verify: bool,
    #[arg(
        long,
        global = true,
        env = "BATCH_PAPER_TIMEOUT_SEC",
        default_value_t = 180
    )]
    timeout_sec: u64,
}

#[derive(Subcommand)]
enum Action {
    Run {
        #[arg(long)]
        local_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "all", requires = "local_dir")]
        mode: Mode,
        #[arg(long, env = "CLOUD_RUN_TASK_INDEX", default_value_t = 0)]
        task: u32,
        #[arg(long, env = "BATCH_MAX_PAPERS", default_value_t = 50)]
        max_papers: u32,
        #[arg(long, env = "BATCH_CLAIM_SIZE", default_value_t = 10)]
        claim_size: u32,
        #[arg(long, env = "BATCH_SOFT_DEADLINE_SEC", default_value_t = 0.)]
        soft_deadline_sec: f64,
        #[arg(long, env = "BATCH_CORPUS_FILTER", default_value = "all")]
        corpus: String,
        #[arg(long, env = "BATCH_SCAN_MODE", default_value = "normal")]
        scan_mode: String,
        #[arg(long, env = "BATCH_MIN_PRIORITY", default_value_t = 0.0)]
        min_priority: f64,
    },
    ScanLocal {
        #[arg(long, alias = "local-dir")]
        input: PathBuf,
        #[arg(long, value_enum, default_value = "all")]
        mode: Mode,
    },
    IndexLocal {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, value_enum)]
        kind: Index,
    },
    Smoke,
}

async fn local(runner: &Runner, path: &Path, mode: Mode) -> Result<()> {
    let root = path.canonicalize()?;
    let mut dirs = vec![];
    let mut paper = false;
    for entry in fs::read_dir(&root)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            dirs.push(entry.path());
        }
        if kind.is_file()
            && entry
                .path()
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "xml"
                            | "nxml"
                            | "png"
                            | "jpg"
                            | "jpeg"
                            | "bmp"
                            | "gif"
                            | "csv"
                            | "tsv"
                            | "xlsx"
                            | "xlsm"
                    )
                })
        {
            paper = true;
        }
    }
    if paper || dirs.is_empty() {
        dirs = vec![root];
    }
    dirs.sort();
    let panel_dir = env::var("BATCH_EMIT_PANEL_INDEX_DIR")
        .ok()
        .filter(|s| !s.is_empty());
    let numeric_dir = env::var("BATCH_EMIT_NUMERIC_INDEX_DIR")
        .ok()
        .filter(|s| !s.is_empty());
    let mut panel_emitter = panel_dir.map(|d| PanelShardEmitter::new(d, "local".into()));
    let mut numeric_emitter = numeric_dir.map(|d| NumericShardEmitter::new(d, "local".into()));
    for dir in dirs {
        let tmp = tempfile::tempdir()?;
        let pfile = panel_emitter
            .is_some()
            .then(|| tmp.path().join("panels.json"));
        let nfile = numeric_emitter
            .is_some()
            .then(|| tmp.path().join("numeric.json"));
        let summary = runner
            .scan_with_exports(&dir, mode, pfile.as_deref(), nfile.as_deref())
            .await?;
        if let (Some(em), Some(p)) = (panel_emitter.as_mut(), pfile.as_deref()) {
            em.ingest_local_file(&summary.paper_id, p).await?;
        }
        if let (Some(em), Some(p)) = (numeric_emitter.as_mut(), nfile.as_deref()) {
            em.ingest_local_file(&summary.paper_id, p)?;
        }
        println!("{}", serde_json::to_string(&summary)?);
    }
    if let Some(em) = panel_emitter.as_mut() {
        em.flush().await?;
    }
    if let Some(em) = numeric_emitter.as_mut() {
        em.flush().await?;
    }
    Ok(())
}

async fn run(runner: &Runner, action: Action) -> Result<()> {
    let Action::Run {
        task,
        max_papers,
        claim_size,
        soft_deadline_sec,
        corpus,
        scan_mode,
        min_priority,
        ..
    } = action
    else {
        unreachable!()
    };
    let queue = Queue::new(
        &corpus,
        &scan_mode,
        env::var("BATCH_FAST_CLINICAL_ONLY").as_deref() == Ok("1"),
        min_priority,
    )?;
    let panel_target = env::var("BATCH_EMIT_PANEL_INDEX_GCS")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            env::var("BATCH_EMIT_PANEL_INDEX_DIR")
                .ok()
                .filter(|s| !s.is_empty())
        });
    let numeric_target = env::var("BATCH_EMIT_NUMERIC_INDEX_GCS")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            env::var("BATCH_EMIT_NUMERIC_INDEX_DIR")
                .ok()
                .filter(|s| !s.is_empty())
        });
    let index_only = matches!(
        scan_mode.as_str(),
        "panel_index_backfill" | "v16_numeric_index"
    );
    ensure!(
        scan_mode != "panel_index_backfill" || panel_target.is_some(),
        "panel_index_backfill requires BATCH_EMIT_PANEL_INDEX_GCS or BATCH_EMIT_PANEL_INDEX_DIR"
    );
    ensure!(
        scan_mode != "v16_numeric_index" || numeric_target.is_some(),
        "v16_numeric_index requires BATCH_EMIT_NUMERIC_INDEX_GCS or BATCH_EMIT_NUMERIC_INDEX_DIR"
    );
    let deadline = Duration::try_from_secs_f64(soft_deadline_sec)?;
    let start = Instant::now();
    let expired = || !deadline.is_zero() && start.elapsed() >= deadline;
    let mut http = Http::new()?;
    let mut term = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let stop = async {
        tokio::select! {_=term.recv()=>(),_=interrupt.recv()=>()}
    };
    tokio::pin!(stop);
    let job = ["BATCH_JOB_ID", "CLOUD_RUN_EXECUTION"]
        .iter()
        .find_map(|k| env::var(k).ok().filter(|v| !v.is_empty()))
        .unwrap_or_else(|| {
            format!(
                "{}-{}",
                chrono::Utc::now().timestamp_micros(),
                std::process::id()
            )
        });
    let worker_id = format!(
        "t{task}-{:x}-{}",
        chrono::Utc::now().timestamp_micros() & 0xffff_ffff,
        std::process::id()
    );
    let mut panel_emitter = panel_target.map(|t| PanelShardEmitter::new(t, worker_id.clone()));
    let mut numeric_emitter = numeric_target.map(|t| NumericShardEmitter::new(t, worker_id));
    let pool = queue::pool(&env::var("DATABASE_URL").context("missing DATABASE_URL")?)?;
    retry(|| queue.requeue(&pool, task)).await?;
    let mut done = 0;
    let mut failed = 0;
    'work: while done < max_papers && !expired() {
        let count = claim_size.max(1).min(max_papers - done);
        let papers = tokio::select! {
            biased;
            _=&mut stop=>break,
            result=retry(||queue.claim(&pool,&job,count))=>result?,
        };
        if papers.is_empty() {
            break;
        }
        let mut pending_index_commits = Vec::new();
        for paper in papers {
            if expired() {
                break 'work;
            }
            let want_panels = panel_emitter.is_some()
                && !matches!(queue.mode, Mode::Xml | Mode::Workbook);
            let want_numeric = numeric_emitter.is_some()
                && !matches!(queue.mode, Mode::Xml | Mode::Visual | Mode::PanelIndex);
            let process = async {
                let stage = fetch::fetch(&mut http, &paper, queue.mode).await?;
                let export_dir = stage.path.parent().unwrap_or(&stage.path);
                let panels_file = want_panels.then(|| export_dir.join("export_panels.json"));
                let numeric_file = want_numeric.then(|| export_dir.join("export_numeric.json"));
                let mut scan = runner
                    .scan_with_exports(
                        &stage.path,
                        queue.mode,
                        panels_file.as_deref(),
                        numeric_file.as_deref(),
                    )
                    .await?;
                ensure!(
                    scan.xmls + scan.workbooks + scan.figures + stage.pdf > 0,
                    "no supported assets scanned"
                );
                if index_only {
                    scan.hits.clear();
                }
                Ok::<_, anyhow::Error>((stage, scan, panels_file, numeric_file))
            };
            let result = tokio::select! {
                biased;
                _=&mut stop=>break 'work,
                result=process=>result,
            };
            done += 1;
            let result = match result {
                Ok((stage, scan, panels_file, numeric_file)) => {
                    let pdf = stage.pdf;
                    let ingest = async {
                        if let (Some(emitter), Some(path)) =
                            (panel_emitter.as_mut(), panels_file.as_deref())
                        {
                            emitter.ingest_file(&paper, path).await?;
                        }
                        if let (Some(emitter), Some(path)) =
                            (numeric_emitter.as_mut(), numeric_file.as_deref())
                        {
                            emitter.ingest_file(&paper, path)?;
                        }
                        Ok::<_, anyhow::Error>(())
                    }
                    .await;
                    drop(stage);
                    ingest.map(|()| (scan, pdf))
                }
                Err(e) => Err(e),
            };
            if index_only {
                if let Ok((scan, pdf)) = result {
                    pending_index_commits.push((paper, scan, pdf));
                } else if let Err(e) = result {
                    if e.is::<RateLimited>() {
                        let _ = retry(|| queue.defer(&pool, &paper)).await;
                    } else {
                        failed += 1;
                        tracing::warn!(%job,task,pmcid=%paper.id,message=%e,"index scan failed");
                    }
                }
                continue;
            }
            if let Some(emitter) = panel_emitter.as_mut()
                && emitter.should_flush()
            {
                emitter.flush().await?;
            }
            if let Some(emitter) = numeric_emitter.as_mut()
                && emitter.should_flush()
            {
                emitter.flush().await?;
            }
            let outcome = match &result {
                Err(e) if e.is::<RateLimited>() => retry(|| queue.defer(&pool, &paper))
                    .await
                    .map(|_| ("deferred", vec![])),
                _ => {
                    let error = result.as_ref().err().map(|e| e.to_string());
                    if let Some(message) = &error {
                        failed += 1;
                        tracing::warn!(%job,task,pmcid=%paper.id,%message,"scan failed");
                    }
                    let scan = result
                        .as_ref()
                        .map(|(s, _)| s)
                        .map_err(|_| error.as_deref().unwrap());
                    let pdf = result.as_ref().map_or(0, |(_, n)| *n);
                    retry(|| queue.finish(&pool, &paper, scan, pdf)).await
                }
            };
            match outcome {
                Ok((state, ids)) => tracing::info!(%job,task,pmcid=%paper.id,state,?ids),
                Err(e) if e.is::<LostClaim>() => {
                    tracing::warn!(%job,task,pmcid=%paper.id,"lost claim")
                }
                Err(e) => return Err(e),
            }
        }
        if !pending_index_commits.is_empty() {
            if let Some(emitter) = panel_emitter.as_mut() {
                emitter.flush().await?;
            }
            if let Some(emitter) = numeric_emitter.as_mut() {
                emitter.flush().await?;
            }
            for (paper, scan, pdf) in pending_index_commits {
                match retry(|| queue.finish(&pool, &paper, Ok(&scan), pdf)).await {
                    Ok((state, ids)) => tracing::info!(%job,task,pmcid=%paper.id,state,?ids),
                    Err(e) if e.is::<LostClaim>() => {
                        tracing::warn!(%job,task,pmcid=%paper.id,"lost claim")
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    if let Some(emitter) = panel_emitter.as_mut() {
        emitter.flush().await?;
    }
    if let Some(emitter) = numeric_emitter.as_mut() {
        emitter.flush().await?;
    }
    pool.close().await;
    tracing::info!(
        %job,
        task,
        done,
        failed,
        panels_exported = panel_emitter.as_ref().map_or(0, |e| e.total_panels),
        panel_shards = panel_emitter.as_ref().map_or(0, |e| e.shards_written),
        numeric_cols_exported = numeric_emitter.as_ref().map_or(0, |e| e.total_cols),
        numeric_shards = numeric_emitter.as_ref().map_or(0, |e| e.shards_written),
        seconds = start.elapsed().as_secs_f64()
    );
    ensure!(done == 0 || failed < done, "all papers failed");
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    ensure!(cli.timeout_sec > 0, "timeout must be positive");
    let runner = Runner::new(cli.blood_bin, Duration::from_secs(cli.timeout_sec));
    if cli.preflight_verify && !matches!(cli.command, Action::Smoke) {
        runner.verify().await?;
    }
    match cli.command {
        Action::Smoke => println!("{}", runner.smoke().await?),
        Action::IndexLocal { input, kind } => println!("{}", runner.index(&input, kind).await?),
        Action::ScanLocal { input, mode }
        | Action::Run {
            local_dir: Some(input),
            mode,
            ..
        } => local(&runner, &input, mode).await?,
        action => {
            tracing_subscriber::fmt()
                .json()
                .with_writer(std::io::stderr)
                .init();
            run(&runner, action).await?;
        }
    }
    Ok(())
}
