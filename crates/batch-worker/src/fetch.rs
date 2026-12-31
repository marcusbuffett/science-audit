use crate::{
    pacing::{Http, RateLimited, trusted},
    queue::Paper,
    runner::Mode,
};
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use regex::Regex;
use reqwest::{Client, Response, Url};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    env,
    fs::{self, File},
    io::{self, Cursor, Read},
    path::{Component, Path, PathBuf},
    sync::LazyLock,
    time::Duration,
};
use tempfile::TempDir;

const LIMIT: u64 = 512 << 20;
const S3: &str = "https://pmc-oa-opendata.s3.amazonaws.com/";
const MAX_TABLES: usize = 24;

fn valid_identifier(id: &str) -> bool {
    if id.len() > 255 || id.contains("..") {
        return false;
    }
    if let Some(v) = id.strip_prefix("DOI_") {
        return !v.is_empty()
            && v.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    }
    id.strip_prefix("PMC")
        .or_else(|| id.strip_prefix("PMID"))
        .is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
}

fn basename(path: &Path) -> Result<&str> {
    ensure!(
        !path.is_absolute()
            && path
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
            && !path.to_string_lossy().contains(['\\', ':', '\0']),
        "unsafe archive path"
    );
    path.file_name()
        .and_then(|n| n.to_str())
        .context("invalid filename")
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn book(ext: &str) -> bool {
    matches!(ext, "xlsx" | "xlsm" | "csv" | "tsv" | "xls")
}
fn xml(ext: &str) -> bool {
    matches!(ext, "xml" | "nxml")
}
fn wanted(ext: &str, mode: Mode) -> bool {
    xml(ext)
        || (mode != Mode::Xml
            && (ext == "zip"
                || (!matches!(mode, Mode::Visual | Mode::PanelIndex) && book(ext))
                || (mode != Mode::Workbook
                    && matches!(
                        ext,
                        "png"
                            | "jpg"
                            | "jpeg"
                            | "gif"
                            | "bmp"
                            | "tif"
                            | "tiff"
                            | "webp"
                            | "pdf"
                            | "fcs"
                    ))))
}

pub struct Stage {
    _temp: TempDir,
    pub path: PathBuf,
    remaining: u64,
    files: usize,
    pub pdf: u64,
}

impl Stage {
    fn new(id: &str) -> Result<Self> {
        ensure!(valid_identifier(id), "invalid identifier");
        let base = env::var_os("BATCH_WORK_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir);
        fs::create_dir_all(&base)?;
        let temp = tempfile::tempdir_in(base)?;
        let path = temp.path().join(id);
        fs::create_dir(&path)?;
        Ok(Self {
            _temp: temp,
            path,
            remaining: LIMIT,
            files: 0,
            pdf: 0,
        })
    }

    fn save(&mut self, name: &str, mut input: impl Read, size: u64) -> Result<()> {
        ensure!(basename(Path::new(name))? == name, "unsafe filename");
        ensure!(size <= self.remaining && self.files < 5000, "package limit");
        let path = self.path.join(name);
        let mut file = File::create_new(&path)?;
        ensure!(
            io::copy(&mut input.by_ref().take(size + 1), &mut file)? == size,
            "incorrect asset length"
        );
        self.remaining -= size;
        self.files += 1;
        self.pdf += u64::from(extension(&path) == "pdf");
        Ok(())
    }

    fn unpack(&mut self, reader: impl Read, mode: Mode) -> Result<()> {
        let mut archive = tar::Archive::new(reader.take(LIMIT + 1));
        let mut bytes = 0;
        for (i, entry) in archive.entries()?.enumerate() {
            ensure!(i < 5000, "archive entry limit");
            let mut entry = entry?;
            let path = entry.path()?.into_owned();
            if entry.header().entry_type().is_dir() && path == Path::new(".") {
                continue;
            }
            let name = basename(&path)?;
            let kind = entry.header().entry_type();
            if kind.is_dir() {
                continue;
            }
            ensure!(kind.is_file(), "non-regular archive entry");
            let size = entry.size();
            ensure!(size <= LIMIT - bytes, "unpacked size limit");
            bytes += size;
            let ext = extension(&path);
            if !wanted(&ext, mode) {
                continue;
            }
            ensure!(size <= self.remaining, "package limit");
            if ext == "zip" {
                let mut data = Vec::new();
                entry.read_to_end(&mut data)?;
                self.zip(&data, mode, None)?;
            } else {
                self.save(name, entry, size)?;
            }
        }
        let mut rest = archive.into_inner();
        io::copy(&mut rest, &mut io::sink())?;
        ensure!(rest.limit() > 0, "unpacked size limit");
        Ok(())
    }

    fn zip(&mut self, data: &[u8], mode: Mode, table_limit: Option<usize>) -> Result<()> {
        let mut zip = zip::ZipArchive::new(Cursor::new(data))?;
        ensure!(zip.len() <= 5000, "zip entry limit");
        let mut total = 0;
        for i in 0..zip.len() {
            if table_limit.is_some_and(|limit| self.files >= limit) {
                break;
            }
            let entry = zip.by_index(i)?;
            let path = Path::new(entry.name());
            let name = basename(path)?;
            if entry.is_dir() {
                continue;
            }
            ensure!(!entry.is_symlink(), "zip symlink");
            let size = entry.size();
            ensure!(size <= LIMIT - total, "zip size limit");
            total += size;
            let ext = extension(path);
            if !wanted(&ext, mode) || ext == "zip" || (table_limit.is_some() && !book(&ext)) {
                continue;
            }
            if table_limit.is_some()
                && (size > 60 << 20 || size > entry.compressed_size().saturating_mul(200))
            {
                continue;
            }
            let dest = format!("zip{}-{name}", self.files);
            self.save(&dest, entry, size)?;
        }
        Ok(())
    }

    fn store(
        &mut self,
        name: &str,
        data: &[u8],
        mode: Mode,
        table_limit: Option<usize>,
    ) -> Result<()> {
        ensure!(!data.is_empty(), "empty asset");
        if extension(Path::new(name)) == "zip" {
            self.zip(data, mode, table_limit)
        } else {
            self.save(name, data, data.len() as u64)
        }
    }
}

async fn bounded(mut response: Response, max: u64) -> Result<Vec<u8>> {
    ensure!(
        response.content_length().unwrap_or_default() <= max,
        "response too large"
    );
    let mut out = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(reqwest::Error::without_url)?
    {
        ensure!(
            (out.len() + chunk.len()) as u64 <= max,
            "response too large"
        );
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

async fn bytes(http: &mut Http, url: Url, max: u64) -> Result<Vec<u8>> {
    bounded(http.get(url).await?, max).await
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Listing {
    #[serde(default)]
    contents: Vec<Object>,
    next_continuation_token: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Object {
    key: String,
    size: u64,
}

fn object_url(key: &str) -> Result<Url> {
    basename(Path::new(key))?;
    let mut url = Url::parse(S3)?;
    url.set_path(key);
    Ok(url)
}

async fn s3(http: &mut Http, p: &Paper, stage: &mut Stage, mode: Mode) -> Result<()> {
    let key = p.s3_key.as_deref().unwrap_or_default();
    if key.ends_with(".tar.gz") || key.ends_with(".tgz") {
        let data = bytes(http, object_url(key)?, LIMIT).await?;
        return stage.unpack(GzDecoder::new(data.as_slice()), mode);
    }
    if mode == Mode::Xml && xml(&extension(Path::new(key))) {
        let data = bytes(http, object_url(key)?, LIMIT).await?;
        return stage.store("article.xml", &data, mode, None);
    }
    let prefix = format!("{}.", p.id);
    let pinned = key
        .split('/')
        .next()
        .and_then(|k| k.strip_prefix(&prefix))
        .and_then(|n| n.parse::<u32>().ok());
    let query = pinned.map_or_else(|| prefix.clone(), |v| format!("{prefix}{v}/"));
    let mut token = None::<String>;
    let mut objects = vec![];
    let mut latest = 0;
    for _ in 0..32 {
        let mut url = Url::parse(S3)?;
        url.query_pairs_mut()
            .append_pair("list-type", "2")
            .append_pair("prefix", &query);
        if let Some(t) = &token {
            url.query_pairs_mut().append_pair("continuation-token", t);
        }
        let data = bytes(http, url, 8 << 20).await?;
        let listing: Listing = quick_xml::de::from_reader(&data[..])?;
        for obj in listing.contents {
            let Some(ver) = obj
                .key
                .strip_prefix(&prefix)
                .and_then(|s| s.split_once('/'))
                .and_then(|(n, _)| n.parse::<u32>().ok())
            else {
                continue;
            };
            if ver > latest {
                latest = ver;
                objects.clear();
            }
            if ver == latest && wanted(&extension(Path::new(&obj.key)), mode) {
                objects.push(obj);
            }
        }
        token = listing.next_continuation_token;
        if token.is_none() {
            break;
        }
    }
    ensure!(
        token.is_none() && !objects.is_empty() && objects.len() <= 5000,
        "missing or excessive S3 objects"
    );
    for (i, obj) in objects.into_iter().enumerate() {
        ensure!(obj.size <= stage.remaining, "package limit");
        let data = bytes(http, object_url(&obj.key)?, obj.size).await?;
        ensure!(data.len() as u64 == obj.size, "short S3 object");
        stage.store(
            &format!("{i}-{}", basename(Path::new(&obj.key))?),
            &data,
            mode,
            None,
        )?;
    }
    Ok(())
}

async fn europe(http: &mut Http, p: &Paper, stage: &mut Stage, mode: Mode) -> Result<()> {
    let base = format!("https://www.ebi.ac.uk/europepmc/webservices/rest/{}/", p.id);
    let data = bytes(http, Url::parse(&format!("{base}fullTextXML"))?, LIMIT).await?;
    stage.store("article.xml", &data, mode, None)?;
    if mode != Mode::Xml {
        match bytes(
            http,
            Url::parse(&format!("{base}supplementaryFiles"))?,
            stage.remaining,
        )
        .await
        {
            Ok(data) => stage.zip(&data, mode, None)?,
            Err(e)
                if e.downcast_ref::<reqwest::Error>().and_then(|e| e.status())
                    == Some(reqwest::StatusCode::NOT_FOUND) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(crate) struct Gcs {
    client: Client,
    token: String,
}

impl Gcs {
    pub(crate) async fn new() -> Result<Self> {
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(Duration::from_secs(90))
            .build()?;
        let token = match env::var("GOOGLE_OAUTH_ACCESS_TOKEN") {
            Ok(v) => v,
            Err(_) => {
                let response=client.get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token")
                    .header("Metadata-Flavor","Google").timeout(Duration::from_secs(5)).send().await?.error_for_status()?;
                let body: Value = serde_json::from_slice(&bounded(response, 16384).await?)?;
                body["access_token"]
                    .as_str()
                    .context("missing GCS token")?
                    .to_owned()
            }
        };
        Ok(Self { client, token })
    }

    async fn get(&self, uri: &str, range: Option<(u64, u64)>, max: u64) -> Result<Vec<u8>> {
        let (bucket, key) = uri
            .strip_prefix("gs://")
            .and_then(|v| v.split_once('/'))
            .context("invalid GCS URI")?;
        ensure!(
            !bucket.is_empty()
                && !bucket.contains("..")
                && bucket != "."
                && bucket
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
            "invalid GCS bucket"
        );
        basename(Path::new(key))?;
        let mut url = Url::parse("https://storage.googleapis.com/storage/v1/b/")?;
        url.path_segments_mut()
            .unwrap()
            .pop_if_empty()
            .push(bucket)
            .push("o")
            .push(key);
        url.set_query(Some("alt=media"));
        let mut request = self.client.get(url).bearer_auth(&self.token);
        if let Some((start, len)) = range {
            ensure!(len > 0 && len <= max, "invalid mirror length");
            let end = start
                .checked_add(len - 1)
                .context("invalid mirror offset")?;
            request = request.header("Range", format!("bytes={start}-{end}"));
        }
        let response = request.send().await?.error_for_status()?;
        ensure!(
            response.status().as_u16() == if range.is_some() { 206 } else { 200 },
            "unexpected GCS response"
        );
        let data = bounded(response, range.map_or(max, |(_, n)| n)).await?;
        if let Some((_, len)) = range {
            ensure!(data.len() as u64 == len, "short mirror range");
        }
        Ok(data)
    }

    pub(crate) async fn put(&self, uri: &str, data: Vec<u8>) -> Result<()> {
        let (bucket, key) = uri
            .strip_prefix("gs://")
            .and_then(|v| v.split_once('/'))
            .context("invalid GCS URI")?;
        ensure!(
            !bucket.is_empty()
                && !bucket.contains("..")
                && bucket != "."
                && bucket
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
            "invalid GCS bucket"
        );
        basename(Path::new(key))?;
        let mut url = Url::parse("https://storage.googleapis.com/upload/storage/v1/b/")?;
        url.path_segments_mut()
            .unwrap()
            .pop_if_empty()
            .push(bucket)
            .push("o");
        url.query_pairs_mut()
            .append_pair("uploadType", "media")
            .append_pair("name", key);
        self.client
            .post(url)
            .bearer_auth(&self.token)
            .header("Content-Type", "application/octet-stream")
            .body(data)
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }
}

fn check_hash(data: &[u8], expected: &str) -> Result<()> {
    ensure!(
        hex::encode(Sha256::digest(data)) == expected,
        "staged checksum mismatch"
    );
    Ok(())
}

fn stage_openalex_pdf(
    stage: &mut Stage,
    data: &[u8],
    expected_sha256: Option<&str>,
    mode: Mode,
) -> Result<()> {
    ensure!(data.starts_with(b"%PDF-"), "invalid openalex PDF header");
    if let Some(hash) = expected_sha256.filter(|s| !s.is_empty()) {
        check_hash(data, hash)?;
    }
    stage.store("article.pdf", data, mode, None)
}

async fn openalex_pdf(uri: &str, p: &Paper, stage: &mut Stage, mode: Mode) -> Result<()> {
    let gcs = Gcs::new().await?;
    let data = gcs.get(uri, None, LIMIT).await?;
    stage_openalex_pdf(
        stage,
        &data,
        p.impact_signals["openalex_pdf_sha256"].as_str(),
        mode,
    )
}

async fn mirror(p: &Paper, stage: &mut Stage, mode: Mode) -> Result<()> {
    let gcs = Gcs::new().await?;
    for part in ["core", "supp"] {
        let field = |name: &str| &p.impact_signals[format!("mirror_{part}_{name}")];
        if part == "supp" && (mode != Mode::All || field("uri").is_null()) {
            continue;
        }
        let uri = field("uri").as_str().context("missing mirror URI")?;
        let offset = field("offset").as_u64().unwrap_or_default();
        let length = field("length").as_u64().context("missing mirror length")?;
        let data = gcs.get(uri, Some((offset, length)), LIMIT).await?;
        if let Some(hash) = field("sha256").as_str().filter(|s| !s.is_empty()) {
            check_hash(&data, hash)?;
        }
        stage.unpack(ruzstd::decoding::StreamingDecoder::new(&data[..])?, mode)?;
    }
    Ok(())
}

async fn staged(p: &Paper, stage: &mut Stage) -> Result<()> {
    let prefix = p.impact_signals["staged_gcs_prefix"].as_str();
    let local = env::var_os("BATCH_STAGED_DIR")
        .filter(|s| !s.is_empty())
        .map(|d| PathBuf::from(d).join(&p.id));
    let remote = if local.is_none() {
        Some(Gcs::new().await?)
    } else {
        None
    };
    let read = |name: String, max: u64| {
        let remote = &remote;
        let local = &local;
        async move {
            if let Some(gcs) = remote {
                return gcs
                    .get(
                        &format!(
                            "{}/{}",
                            prefix.context("missing GCS prefix")?.trim_end_matches('/'),
                            name
                        ),
                        None,
                        max,
                    )
                    .await;
            }
            let path = local.as_ref().unwrap().join(name);
            ensure!(path.symlink_metadata()?.is_file(), "invalid staged file");
            let mut data = vec![];
            File::open(path)?.take(max + 1).read_to_end(&mut data)?;
            ensure!(data.len() as u64 <= max, "package limit");
            Ok(data)
        }
    };
    let manifest: Value = serde_json::from_slice(&read("manifest.json".into(), 1 << 20).await?)?;
    let files = manifest["sha256"]
        .as_object()
        .context("invalid staged manifest")?;
    ensure!(
        manifest["pmcid"] == p.id
            && (1..=MAX_TABLES).contains(&files.len())
            && p.impact_signals["staged_files"] == files.len(),
        "staged manifest mismatch"
    );
    for (name, hash) in files {
        let path = Path::new(name);
        ensure!(
            basename(path)? == name && book(&extension(path)),
            "invalid staged filename"
        );
        let data = read(name.to_owned(), stage.remaining).await?;
        check_hash(&data, hash.as_str().context("missing staged checksum")?)?;
        stage.store(name, &data, Mode::Workbook, Some(MAX_TABLES))?;
    }
    Ok(())
}

static LINKS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)https://[^\s<>"']+?\.(?:xlsx?|xlsm|csv|tsv|zip)\b(?:\?[^\s<>"']*)?"#).unwrap()
});
static REPOS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?ix)
    (?:zenodo\.org/records?/|10\.5281/zenodo\.)([0-9]+)
    |(?:figshare\.com/articles/(?:[^/\s<>]+/)*?|10\.6084/m9\.figshare\.)([0-9]+)(?:(?:/|\.v)([0-9]+))?
    |(?:osf\.io/)([a-z0-9]+)
    |(10\.5061/dryad\.[\w.-]+)
    |(10\.7910/dvn/[a-z0-9]+)
    |github\.com/([\w.-]+/[\w.-]+)(?:/(?:tree|blob)/([\w.-]+))?
").unwrap()
});

async fn metadata(http: &mut Http, url: &str, budget: &mut u64) -> Result<Value> {
    ensure!(*budget > 0, "repository metadata limit");
    let data = bytes(http, Url::parse(url)?, *budget).await?;
    *budget -= data.len() as u64;
    Ok(serde_json::from_slice(&data)?)
}

async fn dataset(
    http: &mut Http,
    reference: &str,
    budget: &mut u64,
) -> Result<Vec<(String, String)>> {
    let caps = REPOS.captures(reference).context("invalid reference")?;
    let mut files = vec![];
    let mut add = |name: &Value, url: &Value| {
        if let (Some(n), Some(u)) = (name.as_str(), url.as_str()) {
            files.push((n.to_owned(), u.to_owned()));
        }
    };
    if let Some(id) = caps.get(1) {
        let record = metadata(
            http,
            &format!("https://zenodo.org/api/records/{}", id.as_str()),
            budget,
        )
        .await?;
        for f in record["files"].as_array().into_iter().flatten() {
            add(
                &f["key"],
                f["links"].get("content").unwrap_or(&f["links"]["self"]),
            );
        }
    } else if let Some(id) = caps.get(2) {
        let version = caps
            .get(3)
            .map(|v| format!("/versions/{}", v.as_str()))
            .unwrap_or_default();
        let record = metadata(
            http,
            &format!(
                "https://api.figshare.com/v2/articles/{}{version}",
                id.as_str()
            ),
            budget,
        )
        .await?;
        for f in record["files"].as_array().into_iter().flatten() {
            add(
                &f["name"],
                f.get("download_url").unwrap_or(&f["downloadUrl"]),
            );
        }
    } else if let Some(id) = caps.get(4) {
        let mut pages = vec![format!(
            "https://api.osf.io/v2/nodes/{}/files/osfstorage/",
            id.as_str()
        )];
        let mut seen = BTreeSet::new();
        while let Some(url) = pages.pop() {
            if seen.len() >= 12
                || !url.starts_with("https://api.osf.io/")
                || !seen.insert(url.clone())
            {
                continue;
            }
            let page = metadata(http, &url, budget).await?;
            if let Some(next) = page["links"]["next"].as_str() {
                pages.push(next.into());
            }
            for f in page["data"].as_array().into_iter().flatten() {
                if let Some(next) = f["relationships"]["files"]["links"]["related"]["href"].as_str()
                {
                    pages.push(next.into());
                }
                add(&f["attributes"]["name"], &f["links"]["download"]);
            }
        }
    } else if let Some(id) = caps.get(5) {
        let url = format!(
            "https://datadryad.org/api/v2/datasets/doi%3A{}",
            id.as_str().trim_end_matches('.').replace('/', "%2F")
        );
        let ds = metadata(http, &url, budget).await?;
        let files_url = ds["_links"]["stash:version"]["href"]
            .as_str()
            .filter(|s| s.starts_with("/api/v2/versions/"))
            .map_or_else(
                || format!("{url}/files"),
                |v| format!("https://datadryad.org{v}/files"),
            );
        let page = metadata(http, &files_url, budget).await?;
        for f in page["_embedded"]["stash:files"]
            .as_array()
            .into_iter()
            .flatten()
        {
            if let Some(path) = f["_links"]["stash:download"]["href"]
                .as_str()
                .filter(|s| s.starts_with("/api/v2/files/"))
            {
                add(
                    &f["path"],
                    &Value::String(format!("https://datadryad.org{path}")),
                );
            }
        }
    } else if let Some(id) = caps.get(6) {
        let url = format!(
            "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:{}",
            id.as_str().to_ascii_uppercase()
        );
        let page = metadata(http, &url, budget).await?;
        for f in page["data"]["latestVersion"]["files"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let file = &f["dataFile"];
            if f["restricted"] != true
                && let Some(id) = file["id"].as_u64()
            {
                add(
                    file.get("originalFileName").unwrap_or(&file["filename"]),
                    &Value::String(format!(
                        "https://dataverse.harvard.edu/api/access/datafile/{id}?format=original"
                    )),
                );
            }
        }
    } else if let Some(repo) = caps.get(7) {
        let repo = repo.as_str().trim_end_matches(".git");
        basename(Path::new(repo))?;
        let rev = caps.get(8).map_or("HEAD", |v| v.as_str());
        let base = format!("https://api.github.com/repos/{repo}");
        let commit = metadata(http, &format!("{base}/commits/{rev}"), budget).await?;
        let sha = commit["sha"].as_str().context("missing commit")?;
        let page = metadata(http, &format!("{base}/git/trees/{sha}?recursive=1"), budget).await?;
        for f in page["tree"].as_array().into_iter().flatten() {
            if f["type"] == "blob"
                && let Some(path) = f["path"].as_str()
            {
                add(
                    &f["path"],
                    &Value::String(format!(
                        "https://raw.githubusercontent.com/{repo}/{sha}/{path}"
                    )),
                );
            }
        }
    }
    Ok(files)
}

async fn publisher(http: &mut Http, p: &Paper, stage: &mut Stage, direct: bool) -> Result<()> {
    let mut text = match &p.source_urls {
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" "),
        Value::Object(map) => map
            .values()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    };
    let mut books = BTreeSet::new();
    for entry in fs::read_dir(&stage.path)? {
        let entry = entry?;
        let path = entry.path();
        let ext = extension(&path);
        if xml(&ext) && text.len() < 16 << 20 {
            let mut buf = vec![];
            File::open(path)?.take(16 << 20).read_to_end(&mut buf)?;
            let document = String::from_utf8_lossy(&buf);
            text.push(' ');
            text.push_str(document.split("<ref-list").next().unwrap_or_default());
        } else if book(&ext) {
            let file_name = entry.file_name();
            books.insert(
                file_name
                    .to_string_lossy()
                    .trim_start_matches(|c: char| c.is_ascii_digit())
                    .trim_start_matches('-')
                    .to_ascii_lowercase(),
            );
        }
    }
    let doi = p.doi.as_deref().unwrap_or_default().trim();
    text.push(' ');
    text.push_str(doi);
    let lower = doi.to_ascii_lowercase();
    let article = if lower.starts_with("10.1038/") {
        Some(("https://www.nature.com/articles/", &doi[8..]))
    } else {
        lower.strip_prefix("10.7554/elife.").map(|id| {
            (
                "https://elifesciences.org/articles/",
                id.split('.').next().unwrap_or_default(),
            )
        })
    };
    if (books.is_empty() || p.corpus_source == "nih_author_manuscript")
        && let Some((base, slug)) = article
    {
        let mut url = Url::parse(base)?;
        url.path_segments_mut().unwrap().pop_if_empty().push(slug);
        match bytes(http, url, 4_000_000).await {
            Ok(html) => {
                text.push(' ');
                text.push_str(&String::from_utf8_lossy(&html));
            }
            Err(e) if direct || e.is::<RateLimited>() => return Err(e),
            Err(_) => (),
        }
    }
    let mut files = Vec::new();
    for link in LINKS.find_iter(&text).take(128) {
        let raw = link.as_str().replace("&amp;", "&");
        if let Ok(url) = Url::parse(&raw)
            && trusted(&url)
            && let Ok(name) = basename(Path::new(url.path().trim_start_matches('/')))
        {
            files.push((name.to_owned(), raw, false));
        }
    }
    let mut budget = 8 << 20;
    let mut references = BTreeSet::new();
    for reference in REPOS.find_iter(&text).map(|m| m.as_str()) {
        if references.len() >= MAX_TABLES || budget == 0 {
            break;
        }
        if !references.insert(reference) {
            continue;
        }
        if reference.starts_with("github.com/") && !p.source_urls.to_string().contains(reference) {
            continue;
        }
        match dataset(http, reference, &mut budget).await {
            Ok(found) => files.extend(found.into_iter().map(|(n, u)| (n, u, true))),
            Err(e) if e.is::<RateLimited>() => return Err(e),
            Err(_) => (),
        }
    }
    let limit = env::var("PUBLISHER_BOOK_MAX_BYTES")
        .unwrap_or_else(|_| (60 << 20).to_string())
        .parse::<u64>()?;
    let mut repo_left = 50 << 20;
    let mut seen = BTreeSet::new();
    let before = stage.files;
    for (name, raw, repo) in files {
        if seen.len() >= MAX_TABLES || stage.files - before >= MAX_TABLES {
            break;
        }
        let ext = extension(Path::new(&name));
        if !book(&ext) && ext != "zip" {
            continue;
        }
        let Ok(url) = Url::parse(&raw) else { continue };
        let Ok(name) = basename(Path::new(&name)) else {
            continue;
        };
        if !trusted(&url) || books.contains(&name.to_ascii_lowercase()) || !seen.insert(raw) {
            continue;
        }
        let max = limit
            .min(stage.remaining)
            .min(if repo { repo_left } else { LIMIT });
        if max == 0 {
            continue;
        }
        match bytes(http, url, max).await {
            Ok(data) => {
                if repo {
                    repo_left -= data.len() as u64;
                }
                ensure!(
                    !data.starts_with(b"<!DOCTYPE html") && !data.starts_with(b"<html"),
                    "publisher returned HTML"
                );
                stage.store(
                    &format!("pub{}-{name}", seen.len() - 1),
                    &data,
                    Mode::Workbook,
                    Some(before + MAX_TABLES),
                )?;
            }
            Err(e) if e.is::<RateLimited>() => return Err(e),
            Err(_) => (),
        }
    }
    Ok(())
}

pub async fn fetch(http: &mut Http, p: &Paper, mode: Mode) -> Result<Stage> {
    let mut stage = Stage::new(&p.id)?;
    if p.impact_signals["mirror_core_uri"].is_string() {
        mirror(p, &mut stage, mode).await?;
    } else if p.impact_signals["staged_gcs_prefix"].is_string()
        || (p.impact_signals["staged_at"].is_string() && env::var_os("BATCH_STAGED_DIR").is_some())
    {
        staged(p, &mut stage).await?;
        return Ok(stage);
    } else if let Some(uri) = p.impact_signals["openalex_pdf_gcs_uri"]
        .as_str()
        .filter(|s| !s.is_empty())
    {
        openalex_pdf(uri, p, &mut stage, mode).await?;
    } else if !p.id.starts_with("PMC")
        || matches!(
            p.corpus_source.as_str(),
            "springer_nature" | "datacite_repo" | "cell_press" | "science_aaas"
        )
    {
        publisher(http, p, &mut stage, true).await?;
        ensure!(stage.files != 0, "no downloadable source data");
        return Ok(stage);
    } else {
        for provider in ["s3", "europe"] {
            let result = match provider {
                "s3" => s3(http, p, &mut stage, mode).await,
                _ => europe(http, p, &mut stage, mode).await,
            }
            .and_then(|_| {
                ensure!(
                    stage.pdf > 0
                        || fs::read_dir(&stage.path)?
                            .flatten()
                            .any(|f| xml(&extension(&f.path()))),
                    "no full text"
                );
                Ok(())
            });
            match result {
                Ok(()) => break,
                Err(e) if e.is::<RateLimited>() || provider == "europe" => return Err(e),
                Err(e) => {
                    tracing::warn!(paper=%p.id,provider,reason=%e,"trying next full-text source");
                    stage = Stage::new(&p.id)?;
                }
            }
        }
    }
    if matches!(mode, Mode::All | Mode::Workbook) {
        publisher(http, p, &mut stage, false).await?;
    }
    Ok(stage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};

    #[test]
    fn identifiers() {
        for id in ["PMC1", "PMID123456", "DOI_10.1038_s1-2", "DOI_a.B_"] {
            assert!(valid_identifier(id));
        }
        for id in [
            "",
            "PMC",
            "PMID",
            "DOI_",
            "PMC1/../2",
            "PMC2\n",
            "PMC１２",
            "DOI_a..b",
            "DOI_/foo",
            "DOI_foo\\bar",
            "DOI_foo?",
        ] {
            assert!(!valid_identifier(id));
        }
        assert!(valid_identifier(&format!("DOI_{}", "a".repeat(251))));
        assert!(!valid_identifier(&format!("DOI_{}", "a".repeat(252))));
    }

    fn package(name: &str, size: u64) -> Vec<u8> {
        let mut header = tar::Header::new_gnu();
        header.as_mut_bytes()[..name.len()].copy_from_slice(name.as_bytes());
        header.set_size(size);
        header.set_mode(0o600);
        header.set_cksum();
        let mut tar = tar::Builder::new(GzEncoder::new(vec![], Compression::fast()));
        tar.append(&header, &b"ok"[..]).unwrap();
        tar.into_inner().unwrap().finish().unwrap()
    }

    #[test]
    fn safe_extraction_and_cleanup() -> Result<()> {
        let mut stage = Stage::new("PMC1")?;
        for (name, size) in [
            ("../outside.xml", 2),
            ("/file.xml", 2),
            ("nested/../file.xml", 2),
            ("large.xml", LIMIT + 1),
        ] {
            let data = package(name, size);
            let error = stage
                .unpack(GzDecoder::new(&data[..]), Mode::All)
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                if size > LIMIT {
                    "unpacked size limit"
                } else {
                    "unsafe archive path"
                }
            );
        }
        let data = package("nested/test.xml", 2);
        stage.unpack(GzDecoder::new(&data[..]), Mode::All)?;
        let path = stage.path.join("test.xml");
        assert_eq!(fs::read(&path)?, b"ok");
        drop(stage);
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn openalex_pdf_validation_and_checksum() -> Result<()> {
        let pdf = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n";
        let good_sha = hex::encode(Sha256::digest(pdf));

        let mut stage = Stage::new("DOI_10.1056_nejmoa2400001")?;
        for bad in [&b""[..], &b"<html>Not Found</html>"[..], &b"%PDF"[..]] {
            let err = stage_openalex_pdf(&mut stage, bad, None, Mode::All).unwrap_err();
            assert_eq!(err.to_string(), "invalid openalex PDF header");
            assert_eq!(stage.pdf, 0);
            assert_eq!(stage.files, 0);
            assert!(!stage.path.join("article.pdf").exists());
        }

        let err =
            stage_openalex_pdf(&mut stage, pdf, Some("0000deadbeef"), Mode::All).unwrap_err();
        assert_eq!(err.to_string(), "staged checksum mismatch");
        assert_eq!(stage.pdf, 0);
        assert_eq!(stage.files, 0);
        assert!(!stage.path.join("article.pdf").exists());

        stage_openalex_pdf(&mut stage, pdf, Some(&good_sha), Mode::All)?;
        assert_eq!(stage.pdf, 1);
        assert_eq!(stage.files, 1);
        assert_eq!(fs::read(stage.path.join("article.pdf"))?, pdf);

        let mut stage_no_hash = Stage::new("DOI_10.1126_science.abc1234")?;
        stage_openalex_pdf(&mut stage_no_hash, pdf, None, Mode::All)?;
        assert_eq!(stage_no_hash.pdf, 1);
        assert_eq!(stage_no_hash.files, 1);

        let mut stage_empty_hash = Stage::new("DOI_10.1016_j.cell.2024.01.001")?;
        stage_openalex_pdf(&mut stage_empty_hash, pdf, Some(""), Mode::All)?;
        assert_eq!(stage_empty_hash.pdf, 1);
        assert_eq!(stage_empty_hash.files, 1);
        Ok(())
    }

    #[tokio::test]
    async fn publisher_tolerates_pdf_only_stage_without_xml() -> Result<()> {
        let pdf = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n";
        let mut stage = Stage::new("DOI_10.1056_nejmoa2400001")?;
        stage_openalex_pdf(&mut stage, pdf, None, Mode::All)?;
        let paper = Paper::test_fixture(
            "DOI_10.1056_nejmoa2400001",
            Some("10.1056/nejmoa2400001"),
            "openalex_pdf",
            serde_json::json!({
                "openalex_pdf_gcs_uri": "gs://test-bucket/openalex_pdfs/W123456.pdf"
            }),
            serde_json::json!([]),
        );
        let mut http = Http::new()?;
        publisher(&mut http, &paper, &mut stage, false).await?;
        assert_eq!(stage.pdf, 1);
        assert_eq!(stage.files, 1);
        assert_eq!(fs::read(stage.path.join("article.pdf"))?, pdf);
        Ok(())
    }
}
