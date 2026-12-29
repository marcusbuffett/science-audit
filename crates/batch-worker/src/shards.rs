use crate::{fetch::Gcs, queue::Paper};
use anyhow::{Context, Result};
use arrow_array::{
    ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, RecordBatch, StringArray, UInt8Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::{
    arrow::ArrowWriter,
    basic::{Compression, ZstdLevel},
    file::properties::WriterProperties,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

const PANEL_SCHEMA_VERSION: &str = "panel_index_v1";
const NUMERIC_SCHEMA_VERSION: &str = "numeric_index_v1";
const NUMERIC_EXTRACTOR_VERSION: &str = "num_shazam_v1";
const EMBED_DIM: usize = 512;
const BLOT_DCT_DIM: usize = 216;
const CURVE_VEC_DIM: usize = 64;

#[derive(Deserialize)]
struct PanelShardJson {
    embedder_version: String,
    panels: Vec<PanelJson>,
}

#[derive(Deserialize)]
struct PanelJson {
    figure: String,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    channel: String,
    entropy: f64,
    #[serde(default)]
    white_frac: f64,
    #[serde(default)]
    is_dark_fl: bool,
    phash64: u64,
    dhash64: u64,
    is_blot: bool,
    embed_q8: Vec<i8>,
    blot_dct_q8: Vec<i8>,
}

#[derive(Deserialize)]
struct NumericShardJson {
    genealogies: Vec<GenealogyJson>,
    cols: Vec<NumericColJson>,
    postings: Vec<PostingJson>,
}

#[derive(Deserialize)]
struct GenealogyJson {
    book: String,
    workbook_uid: String,
    creator: String,
    last_modified_by: String,
    created_ts: String,
    sheet_names_sig: String,
    styles_hash: u64,
    theme_hash: u64,
    calc_chain_hash: u64,
}

#[derive(Deserialize)]
struct NumericColJson {
    book: String,
    sheet: String,
    col_idx: u32,
    start_row: u32,
    end_row: u32,
    len: u32,
    header: String,
    roughness: f64,
    has_curve: bool,
    curve_q8: Vec<i8>,
}

#[derive(Deserialize)]
struct PostingJson {
    hash: u64,
    col_idx: u32,
    kind: u8,
    offset: u32,
}

#[derive(Clone)]
struct PaperMeta {
    paper_id: String,
    doi: String,
    year: i32,
    journal: String,
    title_norm: String,
    authors_json: String,
    article_type: String,
}

impl PaperMeta {
    fn from_paper(p: &Paper) -> Self {
        let title_norm = normalize_title(p.title.as_deref().unwrap_or_default());
        Self {
            paper_id: p.id.clone(),
            doi: p.doi.clone().unwrap_or_default(),
            year: p.year.unwrap_or(0),
            journal: p.journal.clone().unwrap_or_default(),
            title_norm,
            authors_json: "[]".to_owned(),
            article_type: "research-article".to_owned(),
        }
    }
}

fn normalize_title(title: &str) -> String {
    let mut out = String::with_capacity(title.len());
    let mut sep = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            if sep && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch.to_ascii_lowercase());
            sep = false;
        } else {
            sep = true;
        }
    }
    out
}

fn short_hash(parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            h.update(b"\x1f");
        }
        h.update(p.as_bytes());
    }
    hex::encode(&h.finalize()[..12])
}

fn hex_u64(v: u64) -> String {
    if v == 0 {
        String::new()
    } else {
        format!("{v:016x}")
    }
}

fn parse_created_ts(raw: &str) -> i64 {
    chrono::DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.timestamp())
        .unwrap_or(0)
}

fn encode_parquet(batch: &RecordBatch) -> Result<Vec<u8>> {
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props))?;
    writer.write(batch)?;
    writer.close()?;
    Ok(buf)
}

async fn write_blob(target: &str, rel_path: &str, data: Vec<u8>) -> Result<String> {
    if target.starts_with("gs://") {
        let base = target.trim_end_matches('/');
        let uri = format!("{base}/{rel_path}");
        let gcs = Gcs::new().await?;
        gcs.put(&uri, data).await?;
        Ok(uri)
    } else {
        let dest = PathBuf::from(target).join(rel_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = dest.with_extension("parquet.tmp");
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &dest)?;
        Ok(dest.display().to_string())
    }
}

fn fixed_i8_list(rows: &[Vec<i8>], dim: usize) -> Result<ArrayRef> {
    let mut flat = Vec::with_capacity(rows.len() * dim);
    for r in rows {
        if r.len() == dim {
            flat.extend_from_slice(r);
        } else {
            flat.extend(std::iter::repeat_n(0i8, dim));
        }
    }
    let field = Arc::new(Field::new("item", DataType::Int8, true));
    let values = Arc::new(Int8Array::from(flat)) as ArrayRef;
    Ok(Arc::new(FixedSizeListArray::try_new(
        field,
        dim as i32,
        values,
        None,
    )?))
}

fn nullable_fixed_i8_list(rows: &[Option<Vec<i8>>], dim: usize) -> Result<ArrayRef> {
    let mut flat = Vec::with_capacity(rows.len() * dim);
    let mut nulls = arrow_array::builder::NullBufferBuilder::new(rows.len());
    for r in rows {
        match r {
            Some(v) if v.len() == dim => {
                flat.extend_from_slice(v);
                nulls.append_non_null();
            }
            _ => {
                flat.extend(std::iter::repeat_n(0i8, dim));
                nulls.append_null();
            }
        }
    }
    let field = Arc::new(Field::new("item", DataType::Int8, true));
    let values = Arc::new(Int8Array::from(flat)) as ArrayRef;
    Ok(Arc::new(FixedSizeListArray::try_new(
        field,
        dim as i32,
        values,
        nulls.finish(),
    )?))
}

struct PanelRow {
    panel_id: String,
    meta: PaperMeta,
    figure: String,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    modality: String,
    channel: String,
    sha256: String,
    phash64: u64,
    dhash64: u64,
    entropy: f32,
    white_frac: f32,
    is_dark_fl: bool,
    embedder_version: String,
    vec_i8: Vec<i8>,
    blot_dct_i8: Option<Vec<i8>>,
    source_path: String,
}

pub struct PanelShardEmitter {
    target: String,
    worker_id: String,
    flush_every_papers: usize,
    flush_interval: Duration,
    rows: Vec<PanelRow>,
    embedder_version: String,
    papers_in_buf: usize,
    seq: usize,
    last_flush: Instant,
    pub total_panels: usize,
    pub shards_written: usize,
}

impl PanelShardEmitter {
    pub fn new(target: String, worker_id: String) -> Self {
        Self {
            target,
            worker_id,
            flush_every_papers: 50,
            flush_interval: Duration::from_secs(300),
            rows: Vec::new(),
            embedder_version: String::new(),
            papers_in_buf: 0,
            seq: 0,
            last_flush: Instant::now(),
            total_panels: 0,
            shards_written: 0,
        }
    }

    pub async fn ingest_local_file(&mut self, paper_id: &str, json_path: &Path) -> Result<usize> {
        let meta = PaperMeta {
            paper_id: paper_id.to_owned(),
            doi: String::new(),
            year: 0,
            journal: String::new(),
            title_norm: String::new(),
            authors_json: "[]".to_owned(),
            article_type: "research-article".to_owned(),
        };
        self.ingest_with_meta(meta, json_path).await
    }

    pub async fn ingest_file(&mut self, paper: &Paper, json_path: &Path) -> Result<usize> {
        self.ingest_with_meta(PaperMeta::from_paper(paper), json_path)
            .await
    }

    async fn ingest_with_meta(&mut self, meta: PaperMeta, json_path: &Path) -> Result<usize> {
        if !json_path.is_file() {
            return Ok(0);
        }
        let raw = fs::read(json_path)?;
        let parsed: PanelShardJson =
            serde_json::from_slice(&raw).context("invalid panel export JSON")?;
        if !self.embedder_version.is_empty() && self.embedder_version != parsed.embedder_version {
            self.flush().await?;
        }
        self.embedder_version = parsed.embedder_version.clone();
        let mut added = 0usize;
        for p in parsed.panels {
            if p.embed_q8.len() != EMBED_DIM {
                continue;
            }
            let pid_str = format!(
                "{}:{}:{}:{}:{}:{}:{}",
                meta.paper_id, p.figure, p.x, p.y, p.w, p.h, p.channel
            );
            let panel_id = short_hash(&[&pid_str]);
            let sha_seed = format!(
                "{}:{:016x}:{:016x}:{}x{}",
                pid_str, p.phash64, p.dhash64, p.w, p.h
            );
            let sha256 = hex::encode(Sha256::digest(sha_seed.as_bytes()));
            let modality = if p.is_blot { "blot" } else { "figure" }.to_owned();
            let blot_dct_i8 = if p.blot_dct_q8.len() == BLOT_DCT_DIM {
                Some(p.blot_dct_q8)
            } else {
                None
            };
            self.rows.push(PanelRow {
                panel_id,
                meta: meta.clone(),
                figure: p.figure.clone(),
                x: p.x as i32,
                y: p.y as i32,
                w: p.w as i32,
                h: p.h as i32,
                modality,
                channel: p.channel,
                sha256,
                phash64: p.phash64,
                dhash64: p.dhash64,
                entropy: p.entropy as f32,
                white_frac: p.white_frac as f32,
                is_dark_fl: p.is_dark_fl,
                embedder_version: parsed.embedder_version.clone(),
                vec_i8: p.embed_q8,
                blot_dct_i8,
                source_path: p.figure,
            });
            added += 1;
        }
        self.papers_in_buf += 1;
        self.total_panels += added;
        Ok(added)
    }

    pub fn should_flush(&self) -> bool {
        !self.rows.is_empty()
            && (self.papers_in_buf >= self.flush_every_papers
                || self.last_flush.elapsed() >= self.flush_interval)
    }

    pub async fn flush(&mut self) -> Result<Option<String>> {
        if self.rows.is_empty() {
            self.papers_in_buf = 0;
            return Ok(None);
        }
        let mut metadata = HashMap::new();
        metadata.insert("schema_version".to_owned(), PANEL_SCHEMA_VERSION.to_owned());
        metadata.insert(
            "embedder_version".to_owned(),
            self.embedder_version.clone(),
        );
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("panel_id", DataType::Utf8, true),
                Field::new("paper_id", DataType::Utf8, true),
                Field::new("doi", DataType::Utf8, true),
                Field::new("year", DataType::Int32, true),
                Field::new("journal", DataType::Utf8, true),
                Field::new("title_norm", DataType::Utf8, true),
                Field::new("authors_json", DataType::Utf8, true),
                Field::new("article_type", DataType::Utf8, true),
                Field::new("figure", DataType::Utf8, true),
                Field::new("x", DataType::Int32, true),
                Field::new("y", DataType::Int32, true),
                Field::new("w", DataType::Int32, true),
                Field::new("h", DataType::Int32, true),
                Field::new("modality", DataType::Utf8, true),
                Field::new("channel", DataType::Utf8, true),
                Field::new("sha256", DataType::Utf8, true),
                Field::new("phash64", DataType::UInt64, true),
                Field::new("dhash64", DataType::UInt64, true),
                Field::new("entropy", DataType::Float32, true),
                Field::new("white_frac", DataType::Float32, true),
                Field::new("is_dark_fl", DataType::Boolean, true),
                Field::new("embedder_version", DataType::Utf8, true),
                Field::new(
                    "vec_i8",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Int8, true)),
                        EMBED_DIM as i32,
                    ),
                    true,
                ),
                Field::new(
                    "blot_dct_i8",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Int8, true)),
                        BLOT_DCT_DIM as i32,
                    ),
                    true,
                ),
                Field::new("source_path", DataType::Utf8, true),
            ],
            metadata,
        ));
        let vecs: Vec<Vec<i8>> = self.rows.iter().map(|r| r.vec_i8.clone()).collect();
        let blots: Vec<Option<Vec<i8>>> = self.rows.iter().map(|r| r.blot_dct_i8.clone()).collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.panel_id.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.meta.paper_id.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.meta.doi.as_str()),
                )),
                Arc::new(Int32Array::from_iter_values(
                    self.rows.iter().map(|r| r.meta.year),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.meta.journal.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.meta.title_norm.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.meta.authors_json.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.meta.article_type.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.figure.as_str()),
                )),
                Arc::new(Int32Array::from_iter_values(self.rows.iter().map(|r| r.x))),
                Arc::new(Int32Array::from_iter_values(self.rows.iter().map(|r| r.y))),
                Arc::new(Int32Array::from_iter_values(self.rows.iter().map(|r| r.w))),
                Arc::new(Int32Array::from_iter_values(self.rows.iter().map(|r| r.h))),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.modality.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.channel.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.sha256.as_str()),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    self.rows.iter().map(|r| r.phash64),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    self.rows.iter().map(|r| r.dhash64),
                )),
                Arc::new(Float32Array::from_iter_values(
                    self.rows.iter().map(|r| r.entropy),
                )),
                Arc::new(Float32Array::from_iter_values(
                    self.rows.iter().map(|r| r.white_frac),
                )),
                Arc::new(BooleanArray::from(
                    self.rows.iter().map(|r| r.is_dark_fl).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.embedder_version.as_str()),
                )),
                fixed_i8_list(&vecs, EMBED_DIM)?,
                nullable_fixed_i8_list(&blots, BLOT_DCT_DIM)?,
                Arc::new(StringArray::from_iter_values(
                    self.rows.iter().map(|r| r.source_path.as_str()),
                )),
            ],
        )?;
        let bytes = encode_parquet(&batch)?;
        let name = format!("panels_{}_{:05}.parquet", self.worker_id, self.seq);
        let dest = write_blob(&self.target, &name, bytes).await?;
        self.seq += 1;
        self.shards_written += 1;
        self.rows.clear();
        self.papers_in_buf = 0;
        self.last_flush = Instant::now();
        tracing::info!(shard=%dest, panels=batch.num_rows(), "flushed panel shard");
        Ok(Some(dest))
    }
}

struct MetaRow {
    book_id: String,
    meta: PaperMeta,
    asset: String,
    file_size: i64,
    file_sha256: String,
    workbook_uid: String,
    calc_chain_sha256: String,
    styles_sha256: String,
    theme_sha256: String,
    created_ts_sec: i64,
    dc_creator_norm: String,
    last_modified_by_norm: String,
    sheet_names_sig: String,
    n_sheets: i32,
    n_cols_indexed: i32,
}

struct ColRow {
    col_id: String,
    book_id: String,
    meta: PaperMeta,
    asset: String,
    sheet: String,
    col_idx: i32,
    start_row: i32,
    end_row: i32,
    header: String,
    length: i32,
    roughness: f32,
    curve_vec_i8: Option<Vec<i8>>,
}

struct ShingleRow {
    shingle_hash: u64,
    kind: u8,
    col_id: String,
    paper_id: String,
    offset: i32,
}

pub struct NumericShardEmitter {
    target: String,
    worker_id: String,
    flush_every_papers: usize,
    flush_interval: Duration,
    meta_rows: Vec<MetaRow>,
    col_rows: Vec<ColRow>,
    shingle_rows: Vec<ShingleRow>,
    papers_in_buf: usize,
    seq: usize,
    last_flush: Instant,
    pub total_cols: usize,
    pub shards_written: usize,
}

impl NumericShardEmitter {
    pub fn new(target: String, worker_id: String) -> Self {
        Self {
            target,
            worker_id,
            flush_every_papers: 40,
            flush_interval: Duration::from_secs(300),
            meta_rows: Vec::new(),
            col_rows: Vec::new(),
            shingle_rows: Vec::new(),
            papers_in_buf: 0,
            seq: 0,
            last_flush: Instant::now(),
            total_cols: 0,
            shards_written: 0,
        }
    }

    pub fn ingest_local_file(&mut self, paper_id: &str, json_path: &Path) -> Result<usize> {
        let meta = PaperMeta {
            paper_id: paper_id.to_owned(),
            doi: String::new(),
            year: 0,
            journal: String::new(),
            title_norm: String::new(),
            authors_json: "[]".to_owned(),
            article_type: "research-article".to_owned(),
        };
        self.ingest_with_meta(meta, json_path)
    }

    pub fn ingest_file(&mut self, paper: &Paper, json_path: &Path) -> Result<usize> {
        self.ingest_with_meta(PaperMeta::from_paper(paper), json_path)
    }

    fn ingest_with_meta(&mut self, meta: PaperMeta, json_path: &Path) -> Result<usize> {
        if !json_path.is_file() {
            return Ok(0);
        }
        let raw = fs::read(json_path)?;
        let parsed: NumericShardJson =
            serde_json::from_slice(&raw).context("invalid numeric export JSON")?;
        let mut cols_by_book: HashMap<String, i32> = HashMap::new();
        let mut col_ids = Vec::with_capacity(parsed.cols.len());
        for c in parsed.cols {
            let book_id = short_hash(&[&meta.paper_id, &c.book]);
            let col_id = short_hash(&[
                &book_id,
                &c.sheet,
                &c.col_idx.to_string(),
                &c.start_row.to_string(),
                &c.end_row.to_string(),
            ]);
            *cols_by_book.entry(c.book.clone()).or_default() += 1;
            let curve = if c.has_curve && c.curve_q8.len() == CURVE_VEC_DIM {
                Some(c.curve_q8)
            } else {
                None
            };
            col_ids.push(col_id.clone());
            self.col_rows.push(ColRow {
                col_id,
                book_id,
                meta: meta.clone(),
                asset: c.book,
                sheet: c.sheet,
                col_idx: c.col_idx as i32,
                start_row: c.start_row as i32,
                end_row: c.end_row as i32,
                header: c.header,
                length: c.len as i32,
                roughness: c.roughness as f32,
                curve_vec_i8: curve,
            });
        }
        for p in parsed.postings {
            if let Some(col_id) = col_ids.get(p.col_idx as usize) {
                self.shingle_rows.push(ShingleRow {
                    shingle_hash: p.hash,
                    kind: p.kind,
                    col_id: col_id.clone(),
                    paper_id: meta.paper_id.clone(),
                    offset: p.offset as i32,
                });
            }
        }
        for g in parsed.genealogies {
            let book_id = short_hash(&[&meta.paper_id, &g.book]);
            let n_cols = cols_by_book.get(&g.book).copied().unwrap_or(0);
            let n_sheets = if g.sheet_names_sig.is_empty() {
                0
            } else {
                g.sheet_names_sig.split('|').count() as i32
            };
            self.meta_rows.push(MetaRow {
                book_id,
                meta: meta.clone(),
                asset: g.book,
                file_size: 0,
                file_sha256: String::new(),
                workbook_uid: g.workbook_uid,
                calc_chain_sha256: hex_u64(g.calc_chain_hash),
                styles_sha256: hex_u64(g.styles_hash),
                theme_sha256: hex_u64(g.theme_hash),
                created_ts_sec: parse_created_ts(&g.created_ts),
                dc_creator_norm: g.creator.to_ascii_lowercase(),
                last_modified_by_norm: g.last_modified_by.to_ascii_lowercase(),
                sheet_names_sig: g.sheet_names_sig,
                n_sheets,
                n_cols_indexed: n_cols,
            });
        }
        self.papers_in_buf += 1;
        self.total_cols += col_ids.len();
        Ok(col_ids.len())
    }

    pub fn should_flush(&self) -> bool {
        self.has_pending()
            && (self.papers_in_buf >= self.flush_every_papers
                || self.last_flush.elapsed() >= self.flush_interval)
    }

    pub fn has_pending(&self) -> bool {
        !self.meta_rows.is_empty() || !self.col_rows.is_empty() || !self.shingle_rows.is_empty()
    }

    fn numeric_meta() -> HashMap<String, String> {
        let mut m = HashMap::new();
        m.insert(
            "schema_version".to_owned(),
            NUMERIC_SCHEMA_VERSION.to_owned(),
        );
        m.insert(
            "extractor_version".to_owned(),
            NUMERIC_EXTRACTOR_VERSION.to_owned(),
        );
        m
    }

    pub async fn flush(&mut self) -> Result<Vec<String>> {
        if !self.has_pending() {
            self.papers_in_buf = 0;
            return Ok(vec![]);
        }
        let seq = self.seq;
        let mut written = Vec::new();
        if !self.meta_rows.is_empty() {
            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new("book_id", DataType::Utf8, true),
                    Field::new("paper_id", DataType::Utf8, true),
                    Field::new("doi", DataType::Utf8, true),
                    Field::new("year", DataType::Int32, true),
                    Field::new("journal", DataType::Utf8, true),
                    Field::new("title_norm", DataType::Utf8, true),
                    Field::new("authors_json", DataType::Utf8, true),
                    Field::new("article_type", DataType::Utf8, true),
                    Field::new("asset", DataType::Utf8, true),
                    Field::new("source_path", DataType::Utf8, true),
                    Field::new("file_size", DataType::Int64, true),
                    Field::new("file_sha256", DataType::Utf8, true),
                    Field::new("workbook_uid", DataType::Utf8, true),
                    Field::new("calc_chain_sha256", DataType::Utf8, true),
                    Field::new("styles_sha256", DataType::Utf8, true),
                    Field::new("theme_sha256", DataType::Utf8, true),
                    Field::new("created_ts_sec", DataType::Int64, true),
                    Field::new("dc_creator_norm", DataType::Utf8, true),
                    Field::new("last_modified_by_norm", DataType::Utf8, true),
                    Field::new("sheet_names_sig", DataType::Utf8, true),
                    Field::new("n_sheets", DataType::Int32, true),
                    Field::new("n_cols_indexed", DataType::Int32, true),
                    Field::new("public_benchmark_tag", DataType::Utf8, true),
                    Field::new("extractor_version", DataType::Utf8, true),
                ],
                Self::numeric_meta(),
            ));
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.book_id.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.paper_id.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.doi.as_str()),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.year),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.journal.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.title_norm.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.authors_json.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.meta.article_type.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.asset.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.asset.as_str()),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        self.meta_rows.iter().map(|r| r.file_size),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.file_sha256.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.workbook_uid.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.calc_chain_sha256.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.styles_sha256.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.theme_sha256.as_str()),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        self.meta_rows.iter().map(|r| r.created_ts_sec),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.dc_creator_norm.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows
                            .iter()
                            .map(|r| r.last_modified_by_norm.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.meta_rows.iter().map(|r| r.sheet_names_sig.as_str()),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.meta_rows.iter().map(|r| r.n_sheets),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.meta_rows.iter().map(|r| r.n_cols_indexed),
                    )),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                        "",
                        self.meta_rows.len(),
                    ))),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                        NUMERIC_EXTRACTOR_VERSION,
                        self.meta_rows.len(),
                    ))),
                ],
            )?;
            let rel = format!("meta/meta_{}_{:05}.parquet", self.worker_id, seq);
            written.push(write_blob(&self.target, &rel, encode_parquet(&batch)?).await?);
        }
        if !self.col_rows.is_empty() {
            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new("col_id", DataType::Utf8, true),
                    Field::new("book_id", DataType::Utf8, true),
                    Field::new("paper_id", DataType::Utf8, true),
                    Field::new("doi", DataType::Utf8, true),
                    Field::new("year", DataType::Int32, true),
                    Field::new("journal", DataType::Utf8, true),
                    Field::new("title_norm", DataType::Utf8, true),
                    Field::new("authors_json", DataType::Utf8, true),
                    Field::new("article_type", DataType::Utf8, true),
                    Field::new("asset", DataType::Utf8, true),
                    Field::new("source_path", DataType::Utf8, true),
                    Field::new("sheet", DataType::Utf8, true),
                    Field::new("col_idx", DataType::Int32, true),
                    Field::new("start_row", DataType::Int32, true),
                    Field::new("end_row", DataType::Int32, true),
                    Field::new("window_tag", DataType::Utf8, true),
                    Field::new("header", DataType::Utf8, true),
                    Field::new("length", DataType::Int32, true),
                    Field::new("n_unique", DataType::Int32, true),
                    Field::new("med_dec", DataType::Int16, true),
                    Field::new("val_min", DataType::Float64, true),
                    Field::new("val_max", DataType::Float64, true),
                    Field::new("val_mean", DataType::Float64, true),
                    Field::new("val_std", DataType::Float64, true),
                    Field::new("roughness", DataType::Float32, true),
                    Field::new("tail_eligible", DataType::Boolean, true),
                    Field::new("public_benchmark_tag", DataType::Utf8, true),
                    Field::new(
                        "curve_vec_i8",
                        DataType::FixedSizeList(
                            Arc::new(Field::new("item", DataType::Int8, true)),
                            CURVE_VEC_DIM as i32,
                        ),
                        true,
                    ),
                    Field::new("extractor_version", DataType::Utf8, true),
                ],
                Self::numeric_meta(),
            ));
            let n = self.col_rows.len();
            let curves: Vec<Option<Vec<i8>>> =
                self.col_rows.iter().map(|r| r.curve_vec_i8.clone()).collect();
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.col_id.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.book_id.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.paper_id.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.doi.as_str()),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.year),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.journal.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.title_norm.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.authors_json.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.meta.article_type.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.asset.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.asset.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.sheet.as_str()),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.col_idx),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.start_row),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.end_row),
                    )),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n("full", n))),
                    Arc::new(StringArray::from_iter_values(
                        self.col_rows.iter().map(|r| r.header.as_str()),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.length),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.length),
                    )),
                    Arc::new(Int16Array::from_iter_values(std::iter::repeat_n(0i16, n))),
                    Arc::new(Float64Array::from_iter_values(std::iter::repeat_n(0.0, n))),
                    Arc::new(Float64Array::from_iter_values(std::iter::repeat_n(0.0, n))),
                    Arc::new(Float64Array::from_iter_values(std::iter::repeat_n(0.0, n))),
                    Arc::new(Float64Array::from_iter_values(std::iter::repeat_n(0.0, n))),
                    Arc::new(Float32Array::from_iter_values(
                        self.col_rows.iter().map(|r| r.roughness),
                    )),
                    Arc::new(BooleanArray::from(vec![false; n])),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n("", n))),
                    nullable_fixed_i8_list(&curves, CURVE_VEC_DIM)?,
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                        NUMERIC_EXTRACTOR_VERSION,
                        n,
                    ))),
                ],
            )?;
            let rel = format!("cols/cols_{}_{:05}.parquet", self.worker_id, seq);
            written.push(write_blob(&self.target, &rel, encode_parquet(&batch)?).await?);
        }
        if !self.shingle_rows.is_empty() {
            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new("shingle_hash", DataType::UInt64, true),
                    Field::new("kind", DataType::UInt8, true),
                    Field::new("col_id", DataType::Utf8, true),
                    Field::new("paper_id", DataType::Utf8, true),
                    Field::new("offset", DataType::Int32, true),
                    Field::new("extractor_version", DataType::Utf8, true),
                ],
                Self::numeric_meta(),
            ));
            let n = self.shingle_rows.len();
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt64Array::from_iter_values(
                        self.shingle_rows.iter().map(|r| r.shingle_hash),
                    )),
                    Arc::new(UInt8Array::from_iter_values(
                        self.shingle_rows.iter().map(|r| r.kind),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.shingle_rows.iter().map(|r| r.col_id.as_str()),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        self.shingle_rows.iter().map(|r| r.paper_id.as_str()),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        self.shingle_rows.iter().map(|r| r.offset),
                    )),
                    Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                        NUMERIC_EXTRACTOR_VERSION,
                        n,
                    ))),
                ],
            )?;
            let rel = format!("shingles/shingles_{}_{:05}.parquet", self.worker_id, seq);
            written.push(write_blob(&self.target, &rel, encode_parquet(&batch)?).await?);
        }
        self.seq += 1;
        self.shards_written += written.len();
        self.meta_rows.clear();
        self.col_rows.clear();
        self.shingle_rows.clear();
        self.papers_in_buf = 0;
        self.last_flush = Instant::now();
        tracing::info!(shards=?written, "flushed numeric shards");
        Ok(written)
    }
}
