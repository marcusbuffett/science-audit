mod fetch;
mod pacing;
mod queue;
mod runner;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use pacing::{Http, RateLimited};
use queue::{LostClaim, Queue, retry};
use runner::{Index, Mode, Runner};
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
    for dir in dirs {
        println!(
            "{}",
            serde_json::to_string(&runner.scan(&dir, mode).await?)?
        );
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
        ..
    } = action
    else {
        unreachable!()
    };
    let queue = Queue::new(
        &corpus,
        &scan_mode,
        env::var("BATCH_FAST_CLINICAL_ONLY").as_deref() == Ok("1"),
    )?;
    ensure!(
        !matches!(
            scan_mode.as_str(),
            "images_only" | "panel_index_backfill" | "v16_numeric_index"
        ) && ![
            "BATCH_EMIT_PANEL_INDEX_GCS",
            "BATCH_EMIT_PANEL_INDEX_DIR",
            "BATCH_EMIT_NUMERIC_INDEX_GCS",
            "BATCH_EMIT_NUMERIC_INDEX_DIR"
        ]
        .iter()
        .any(|k| env::var_os(k).is_some_and(|s| !s.is_empty())),
        "blood_scanner does not export durable index shards, cannot commit index jobs"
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
        for paper in papers {
            if expired() {
                break 'work;
            }
            let process = async {
                let stage = fetch::fetch(&mut http, &paper, queue.mode).await?;
                let scan = runner.scan(&stage.path, queue.mode).await?;
                ensure!(
                    scan.xmls + scan.workbooks + scan.figures > 0,
                    "no supported assets scanned"
                );
                Ok::<_, anyhow::Error>((scan, stage.pdf))
            };
            let result = tokio::select! {
                biased;
                _=&mut stop=>break 'work,
                result=process=>result,
            };
            done += 1;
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
    }
    pool.close().await;
    tracing::info!(%job,task,done,failed,seconds=start.elapsed().as_secs_f64());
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
