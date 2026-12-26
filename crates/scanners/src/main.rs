use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use science_audit_scanners::{
    Finding, image_forensics as image, pdf_vector as pdf, prng_sweep, reagent_gencode as reagent,
    sedivy_sweep, stats_closure as stats,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
use walkdir::WalkDir;

const VERSION: &str = "rust-forensics-v1";

#[derive(Parser)]
#[command(
    version,
    about = "Generate forensic review candidates from JATS, PDF and raster assets"
)]
struct Cli {
    #[command(subcommand)]
    action: Action,
    #[arg(long,global=true,value_parser=clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,
    /// Human GENCODE v47 transcript FASTA (.fa or .fa.gz).
    #[arg(long, global = true)]
    gencode: Option<String>,
}
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Module {
    All,
    Reagent,
    Pdf,
    Image,
    Stats,
}
#[derive(Subcommand)]
enum Action {
    Scan {
        #[arg(long)]
        input: String,
        #[arg(long, value_delimiter = ',', default_value = "all")]
        modules: Vec<Module>,
        #[arg(long)]
        out: String,
        /// Reuse descriptors produced by extract-features.
        #[arg(long)]
        cache: Option<PathBuf>,
    },
    ExtractFeatures {
        #[arg(long)]
        input: String,
        #[arg(long)]
        out: String,
    },
    Benchmark {
        #[arg(long)]
        sample_dir: String,
    },
    PrngSweep {
        #[arg(long)]
        corpus: Option<PathBuf>,
        #[arg(long, default_value = "deep")]
        mode: String,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        depth: Option<usize>,
        #[arg(long)]
        max_seed: Option<u64>,
        #[arg(long, default_value_t = 300)]
        ts_window_sec: i64,
        #[arg(long, default_value_t = 85.0)]
        min_bits: f64,
        #[arg(long, value_delimiter = ',')]
        generators: Option<Vec<String>>,
        #[arg(long)]
        self_test: bool,
    },
    SedivySweep {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        groups: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1e-5)]
        rel_tol: f64,
        #[arg(long, default_value_t = 100.0)]
        min_bits: f64,
    },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Xml,
    Pdf,
    Figure,
}
impl Kind {
    fn enabled(self, modules: &[Module]) -> bool {
        modules.contains(&Module::All)
            || match self {
                Kind::Xml => modules.contains(&Module::Stats) || modules.contains(&Module::Reagent),
                Kind::Pdf => modules.contains(&Module::Pdf),
                Kind::Figure => modules.contains(&Module::Image),
            }
    }
}
#[derive(Debug)]
struct Asset {
    kind: Kind,
    path: PathBuf,
    pmcid: String,
    name: String,
}
fn inventory(root: &Path) -> Result<Vec<Asset>> {
    let mut assets = vec![];
    for entry in WalkDir::new(root) {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let file = entry.file_name().to_string_lossy().to_lowercase();
        let kind = match file.rsplit('.').next().unwrap_or_default() {
            "xml" | "nxml" => Kind::Xml,
            "gz" if file.ends_with(".xml.gz") || file.ends_with(".nxml.gz") => Kind::Xml,
            "pdf" => Kind::Pdf,
            "jpg" | "jpeg" | "tif" | "tiff" | "png" | "gif" | "bmp" | "webp" => Kind::Figure,
            _ => continue,
        };
        let name = path.strip_prefix(root)?.to_string_lossy().to_string();
        let pmcid = path
            .ancestors()
            .skip(1)
            .filter_map(Path::file_name)
            .filter_map(|s| s.to_str())
            .find(|s| {
                s.strip_prefix("PMC")
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            })
            .or_else(|| name.split_once('/').map(|p| p.0))
            .unwrap_or_else(|| {
                root.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sample")
            });
        assets.push(Asset {
            kind,
            path: path.to_owned(),
            pmcid: pmcid.to_owned(),
            name,
        })
    }
    assets.sort_by(|a, b| (&a.pmcid, &a.name).cmp(&(&b.pmcid, &b.name)));
    ensure!(
        !assets.is_empty(),
        "no supported assets in {}",
        root.display()
    );
    Ok(assets)
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Features {
    Xml {
        claims: Vec<reagent::Claim>,
        findings: Vec<Finding>,
        #[serde(default)]
        reagent_findings: Vec<Finding>,
    },
    Pdf(pdf::Features),
    Figure(Vec<image::Panel>),
}
fn extract(kind: Kind, bytes: &[u8], modules: &[Module]) -> Result<Features> {
    Ok(match kind {
        Kind::Xml => {
            let mut plain = vec![];
            let xml = if bytes.starts_with(&[31, 139]) {
                flate2::read::MultiGzDecoder::new(bytes)
                    .take(64 << 20)
                    .read_to_end(&mut plain)?;
                &plain[..]
            } else {
                bytes
            };
            let article = stats::parse(xml)?;
            let claims = if enabled(modules, Module::Reagent) {
                reagent::extract(&article)
            } else {
                vec![]
            };
            let findings = if enabled(modules, Module::Stats) {
                stats::scan(&article)
            } else {
                vec![]
            };
            let reagent_findings = if enabled(modules, Module::Reagent) {
                let mut v = reagent::control_duplicate_findings(&article);
                v.extend(reagent::non_complementary_duplex_findings(&article));
                v
            } else {
                vec![]
            };
            Features::Xml {
                claims,
                findings,
                reagent_findings,
            }
        }
        Kind::Pdf => Features::Pdf(pdf::extract(bytes)?),
        Kind::Figure => Features::Figure(image::extract(bytes)?),
    })
}
#[derive(Deserialize, Serialize)]
struct CacheRow {
    asset_sha256: String,
    extractor_version: String,
    pmcid: String,
    asset_kind: Kind,
    features_json: Features,
}
#[derive(Default)]
struct Cache {
    path: PathBuf,
    offsets: HashMap<String, u64>,
}
impl Cache {
    fn open(path: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Key {
            asset_sha256: String,
            extractor_version: String,
        }
        let mut reader = BufReader::new(File::open(path)?);
        let mut offsets = HashMap::new();
        let mut line = String::new();
        loop {
            let offset = reader.stream_position()?;
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            ensure!(
                line.ends_with('\n'),
                "incomplete feature record at byte {offset}"
            );
            let key: Key = serde_json::from_str(&line)?;
            if key.extractor_version == VERSION {
                offsets.insert(key.asset_sha256, offset);
            }
        }
        Ok(Self {
            path: path.into(),
            offsets,
        })
    }
    fn get(&self, asset: &Asset, modules: &[Module]) -> Result<Features> {
        let bytes = fs::read(&asset.path)?;
        if !self.offsets.is_empty()
            && let Some(&offset) = self.offsets.get(&hex::encode(Sha256::digest(&bytes)))
        {
            let mut reader = BufReader::new(File::open(&self.path)?);
            reader.seek(SeekFrom::Start(offset))?;
            let mut line = String::new();
            reader.read_line(&mut line)?;
            let row: CacheRow = serde_json::from_str(&line)?;
            ensure!(row.asset_kind == asset.kind, "cache type mismatch");
            return Ok(row.features_json);
        }
        extract(asset.kind, &bytes, modules)
    }
}
fn save_cache(assets: &[Asset], path: &Path) -> Result<()> {
    let mut known: HashSet<_> = if path.exists() {
        Cache::open(path)?.offsets.into_keys().collect()
    } else {
        HashSet::new()
    };
    let before = known.len();
    let mut out = BufWriter::new(File::options().append(true).create(true).open(path)?);
    for chunk in assets.chunks(rayon::current_num_threads() * 2) {
        // Hash before scheduling decoders so duplicates within the same
        // batch share a single extraction and a deterministic first owner.
        let mut inputs: Vec<_> = chunk
            .par_iter()
            .map(|a| -> Result<_> {
                let bytes = fs::read(&a.path).with_context(|| a.name.clone())?;
                let hash = hex::encode(Sha256::digest(&bytes));
                Ok((a, hash, bytes))
            })
            .collect::<Result<_>>()?;
        inputs.retain(|(_, hash, _)| known.insert(hash.clone()));
        let rows: Vec<_> = inputs
            .into_par_iter()
            .map(|(a, hash, bytes)| -> Result<_> {
                let features_json =
                    extract(a.kind, &bytes, &[Module::All]).with_context(|| a.name.clone())?;
                Ok(CacheRow {
                    asset_sha256: hash,
                    extractor_version: VERSION.into(),
                    pmcid: a.pmcid.clone(),
                    asset_kind: a.kind,
                    features_json,
                })
            })
            .collect::<Result<_>>()?;
        for row in rows {
            serde_json::to_writer(&mut out, &row)?;
            writeln!(out)?
        }
        out.flush()?;
    }
    eprintln!(
        "{} new records, {} existing keys",
        known.len() - before,
        before
    );
    Ok(())
}
fn enabled(modules: &[Module], m: Module) -> bool {
    modules.contains(&Module::All) || modules.contains(&m)
}
fn emit(out: &mut impl Write, a: &Asset, module: &str, f: Finding) -> Result<()> {
    let asset = f.evidence["assets"][0].as_str().unwrap_or(&a.name);
    serde_json::to_writer(
        &mut *out,
        &json!({"pmcid":a.pmcid,"asset":asset,"module":module,"rule":f.rule,"tier":f.tier,"evidence":f.evidence}),
    )?;
    writeln!(out)?;
    Ok(())
}
fn scan(
    assets: &[Asset],
    modules: &[Module],
    cache: &Cache,
    gencode: Option<&Path>,
    mut out: impl Write,
) -> Result<()> {
    let mut index = pdf::Index::default();
    let mut claims = vec![];
    let mut owners = vec![];
    let mut figures = vec![];
    let mut failures = 0;
    let mut paper = None;
    let flush = |figures: &mut Vec<(&Asset, Vec<image::Panel>)>, out: &mut _| -> Result<()> {
        if let Some((asset, _)) = figures.first() {
            let views: Vec<_> = figures
                .iter()
                .map(|(a, p)| (a.name.as_str(), p.as_slice()))
                .collect();
            for f in image::scan(&views)? {
                emit(out, asset, "image", f)?
            }
        }
        figures.clear();
        Ok(())
    };
    for chunk in assets.chunks(rayon::current_num_threads() * 4) {
        let batch: Vec<_> = chunk
            .par_iter()
            .filter(|a| a.kind.enabled(modules))
            .map(|a| (a, cache.get(a, modules)))
            .collect();
        for (a, result) in batch {
            if paper != Some(&a.pmcid) {
                flush(&mut figures, &mut out)?;
                paper = Some(&a.pmcid)
            }
            let features = match result {
                Ok(f) => f,
                Err(e) => {
                    failures += 1;
                    eprintln!("{}: {e:#}", a.name);
                    continue;
                }
            };
            match features {
                Features::Xml {
                    claims: items,
                    findings,
                    reagent_findings,
                } => {
                    if enabled(modules, Module::Stats) {
                        for f in findings {
                            emit(&mut out, a, "stats", f)?
                        }
                    }
                    if enabled(modules, Module::Reagent) {
                        for f in reagent_findings {
                            emit(&mut out, a, "reagent", f)?
                        }
                        for (_, f) in reagent::self_pair_findings(&items) {
                            emit(&mut out, a, "reagent", f)?
                        }
                    }
                    if enabled(modules, Module::Reagent) && gencode.is_some() {
                        owners.extend(std::iter::repeat_n(a, items.len()));
                        claims.extend(items)
                    }
                }
                Features::Pdf(p) => {
                    for f in p.findings {
                        emit(&mut out, a, "pdf", f)?
                    }
                    for s in p.series {
                        for f in index.insert(&a.name, s) {
                            emit(&mut out, a, "pdf", f)?
                        }
                    }
                }
                Features::Figure(p) => figures.push((a, p)),
            }
        }
    }
    flush(&mut figures, &mut out)?;
    if enabled(modules, Module::Reagent)
        && let Some(path) = gencode
    {
        for (i, f) in reagent::audit(&claims, File::open(path)?)? {
            emit(&mut out, owners[i], "reagent", f)?
        }
    }
    out.flush()?;
    ensure!(
        failures == 0,
        "{failures} unreadable assets, output is partial"
    );
    Ok(())
}
fn benchmark(assets: &[Asset], gencode: Option<&Path>) -> Result<()> {
    let papers = assets
        .iter()
        .map(|a| &a.pmcid)
        .collect::<HashSet<_>>()
        .len();
    let mut summary = BTreeMap::new();
    for (name, modules) in [
        ("xml", vec![Module::Stats, Module::Reagent]),
        ("pdf", vec![Module::Pdf]),
        ("figure", vec![Module::Image]),
        ("paper", vec![Module::All]),
    ] {
        let count = if name == "paper" {
            papers
        } else {
            assets.iter().filter(|a| a.kind.enabled(&modules)).count()
        };
        if count == 0 {
            continue;
        }
        let start = Instant::now();
        scan(
            assets,
            &modules,
            &Cache::default(),
            gencode,
            std::io::sink(),
        )?;
        let seconds = start.elapsed().as_secs_f64();
        summary.insert(
            name,
            json!({"count":count,"seconds":seconds,"per_second":count as f64/seconds}),
        );
    }
    println!(
        "{}",
        json!({"threads":rayon::current_num_threads(),"gencode":gencode.is_some(),"benchmark":summary})
    );
    Ok(())
}
fn copy(from: &str, to: &str, recursive: bool) -> Result<()> {
    let mut cmd = Command::new("gcloud");
    cmd.args(["storage", "cp"]);
    if recursive {
        cmd.arg("--recursive");
    }
    ensure!(
        cmd.args(["--", from, to])
            .status()
            .context("launch gcloud storage cp")?
            .success(),
        "GCS copy failed"
    );
    Ok(())
}
fn stage(input: &str, dest: &Path, recursive: bool) -> Result<PathBuf> {
    if !input.starts_with("gs://") {
        return Ok(input.into());
    }
    if recursive {
        fs::create_dir_all(dest)?
    }
    copy(
        input,
        dest.to_str().context("non-UTF8 staging path")?,
        recursive,
    )?;
    Ok(dest.to_owned())
}
fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(n) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n as usize)
            .build_global()?
    }
    if let Action::PrngSweep {
        corpus,
        mode,
        out,
        depth,
        max_seed,
        ts_window_sec,
        min_bits,
        generators,
        self_test,
    } = cli.action
    {
        if self_test {
            return prng_sweep::self_test();
        }
        let corpus = corpus.context("--corpus is required unless --self-test is passed")?;
        let out = out.context("--out is required unless --self-test is passed")?;
        return prng_sweep::run_sweep(
            &corpus,
            &mode,
            &out,
            depth,
            max_seed,
            ts_window_sec,
            min_bits,
            generators.as_deref(),
        );
    }
    if let Action::SedivySweep {
        corpus,
        groups,
        out,
        rel_tol,
        min_bits,
    } = cli.action
    {
        return sedivy_sweep::run_sedivy_sweep(&corpus, &groups, &out, rel_tol, min_bits);
    }
    let tmp = tempfile::tempdir()?;
    let input = match &cli.action {
        Action::Scan { input, .. } | Action::ExtractFeatures { input, .. } => input,
        Action::Benchmark { sample_dir } => sample_dir,
        Action::PrngSweep { .. } | Action::SedivySweep { .. } => unreachable!(),
    };
    let root = stage(input, &tmp.path().join("input"), true)?;
    ensure!(
        root.is_dir(),
        "--input must be a directory or a gs:// prefix"
    );
    let assets = inventory(&root)?;
    let reference = cli.gencode.or_else(|| std::env::var("GENCODE_FASTA").ok());
    let need_reference = match &cli.action {
        Action::Scan { modules, .. } => enabled(modules, Module::Reagent),
        Action::Benchmark { .. } => true,
        _ => false,
    };
    let fasta = reference
        .filter(|_| need_reference)
        .map(|s| stage(&s, &tmp.path().join("reference"), false))
        .transpose()?;
    let path = match &cli.action {
        Action::Benchmark { .. } => return benchmark(&assets, fasta.as_deref()),
        Action::Scan { out, modules, .. } => {
            if enabled(modules, Module::Reagent) && fasta.is_none() {
                ensure!(
                    modules.contains(&Module::All),
                    "provide --gencode or GENCODE_FASTA for reagent scanning"
                );
                eprintln!(
                    "GENCODE reference missing, skipping reagent targeting. Set --gencode or GENCODE_FASTA."
                );
            }
            out
        }
        Action::ExtractFeatures { out, .. } => out,
        Action::PrngSweep { .. } | Action::SedivySweep { .. } => unreachable!(),
    };
    let remote = path.starts_with("gs://");
    let output = if remote {
        tmp.path().join("results.jsonl")
    } else {
        PathBuf::from(path)
    };
    ensure!(
        !output.exists()
            || !assets
                .iter()
                .any(|a| a.path.canonicalize().ok() == output.canonicalize().ok()),
        "output overlaps input"
    );
    match &cli.action {
        Action::Scan { modules, cache, .. } => {
            if output.exists() {
                let dest = output.canonicalize()?;
                for original in cache.iter().chain(fasta.iter()) {
                    ensure!(
                        original.canonicalize()? != dest,
                        "output would overwrite a scanner input"
                    );
                }
            }
            let cache = cache
                .as_deref()
                .map(Cache::open)
                .transpose()?
                .unwrap_or_default();
            scan(
                &assets,
                modules,
                &cache,
                fasta.as_deref(),
                BufWriter::new(File::create(&output)?),
            )?
        }
        Action::ExtractFeatures { .. } => save_cache(&assets, &output)?,
        Action::Benchmark { .. } | Action::PrngSweep { .. } | Action::SedivySweep { .. } => {
            unreachable!()
        }
    }
    if remote {
        copy(output.to_str().context("staging path")?, path, false)?
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_resume_and_filter() -> Result<()> {
        let d = tempfile::tempdir()?;
        let dir = d.path().join("PMC42");
        fs::create_dir(&dir)?;
        let xml=b"<article><table><tr><th>OR (95% CI)</th></tr><tr><td>0.54 (1.10-1.22)</td></tr></table></article>";
        fs::write(dir.join("x.xml"), xml)?;
        fs::write(dir.join("duplicate.xml"), xml)?;
        let path = d.path().join("features.jsonl");
        let assets = inventory(d.path())?;
        save_cache(&assets, &path)?;
        let first = fs::read(&path)?;
        save_cache(&assets, &path)?;
        assert_eq!(first, fs::read(&path)?);
        let cache = Cache::open(&path)?;
        assert_eq!(cache.offsets.len(), 1);
        let mut a = vec![];
        let mut b = vec![];
        scan(&assets, &[Module::Stats], &cache, None, &mut a)?;
        scan(&assets, &[Module::Stats], &Cache::default(), None, &mut b)?;
        assert_eq!(a, b);
        assert_eq!(a.lines().count(), 2);
        let mut filtered = vec![];
        scan(&assets, &[Module::Pdf], &cache, None, &mut filtered)?;
        assert!(filtered.is_empty());
        fs::write(dir.join("x.xml"), b"<article/>")?;
        save_cache(&assets, &path)?;
        assert_eq!(Cache::open(&path)?.offsets.len(), 2);
        Ok(())
    }
    #[test]
    fn corrupt_input_is_not_a_negative() -> Result<()> {
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join("broken.xml"), b"<article>")?;
        assert!(
            scan(
                &inventory(dir.path())?,
                &[Module::All],
                &Cache::default(),
                None,
                std::io::sink()
            )
            .is_err()
        );
        Ok(())
    }
}
