use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"PRNGCORP";
const GRP_MAGIC: &[u8; 8] = b"SEDI_GRP";

const UNIT_FACTORS: &[f64] = &[
    1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.2, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 100.0,
    1000.0, 1e4, 1e5, 1e6, 60.0, 1.0 / 60.0, 3600.0, 1.0 / 3600.0, 24.0, 1.0 / 24.0, 7.0,
    1.0 / 7.0, 12.0, 1.0 / 12.0, 365.0, 1.0 / 365.0, 1024.0, 1.0 / 1024.0,
    std::f64::consts::PI, 180.0 / std::f64::consts::PI, std::f64::consts::PI / 180.0,
    2.54, 1.0 / 2.54, 1.8, 5.0 / 9.0, 1000.0 / 60.0, 60.0 / 1000.0,
];

fn is_unit_factor(k: f64) -> bool {
    let ak = k.abs();
    for &f in UNIT_FACTORS {
        if (ak - f).abs() <= 1e-4 * f {
            return true;
        }
    }
    // Also skip small integer ratios p/q for 1 <= p,q <= 12
    for q in 1..=12u32 {
        let p = (ak * q as f64).round();
        if p >= 1.0 && p <= 24.0 && (ak - p / q as f64).abs() <= 1e-5 * ak {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct ColMeta {
    vals_offset: u64,
    vals_len: u32,
}

#[derive(Clone, Copy)]
struct GroupInfo {
    book_group: u32,
    sheet_hash: u64,
    _header_hash: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SedivyHit {
    pub col_a: u32,
    pub col_b: u32,
    pub kind: &'static str,
    pub n: usize,
    pub matched: usize,
    pub edited: usize,
    pub ratio_k: f64,
    pub max_inlier_rel_err: f64,
    pub median_edit_rel_err: f64,
    pub distinct_matched_vals: usize,
    pub bits_est: f64,
    pub same_sheet: bool,
    pub edited_offsets: Vec<usize>,
}

fn load_corpus_and_groups(
    corpus_bin: &Path,
    groups_bin: &Path,
) -> Result<(Vec<ColMeta>, Vec<f64>, Vec<GroupInfo>)> {
    let mut f = File::open(corpus_bin).with_context(|| format!("open {}", corpus_bin.display()))?;
    let mut hdr = [0u8; 24];
    f.read_exact(&mut hdr)?;
    ensure!(&hdr[0..8] == MAGIC, "bad magic in corpus");
    let n_cols = u32::from_le_bytes(hdr[12..16].try_into()?) as usize;
    let total_floats = u64::from_le_bytes(hdr[16..24].try_into()?) as usize;

    let mut meta_buf = vec![0u8; n_cols * 24];
    f.read_exact(&mut meta_buf)?;
    let mut metas = Vec::with_capacity(n_cols);
    for ch in meta_buf.chunks_exact(24) {
        metas.push(ColMeta {
            vals_offset: u64::from_le_bytes(ch[0..8].try_into()?),
            vals_len: u32::from_le_bytes(ch[8..12].try_into()?),
        });
    }

    let mut vals = vec![0.0f64; total_floats];
    let vals_bytes: &mut [u8] = unsafe {
        std::slice::from_raw_parts_mut(vals.as_mut_ptr() as *mut u8, total_floats * 8)
    };
    f.read_exact(vals_bytes)?;

    let mut fg = File::open(groups_bin).with_context(|| format!("open {}", groups_bin.display()))?;
    let mut ghdr = [0u8; 16];
    fg.read_exact(&mut ghdr)?;
    ensure!(&ghdr[0..8] == GRP_MAGIC, "bad magic in groups");
    let gn = u32::from_le_bytes(ghdr[8..12].try_into()?) as usize;
    ensure!(gn == n_cols, "groups count {} != corpus count {}", gn, n_cols);

    let mut gbuf = vec![0u8; n_cols * 20];
    fg.read_exact(&mut gbuf)?;
    let mut groups = Vec::with_capacity(n_cols);
    for ch in gbuf.chunks_exact(20) {
        groups.push(GroupInfo {
            book_group: u32::from_le_bytes(ch[0..4].try_into()?),
            sheet_hash: u64::from_le_bytes(ch[4..12].try_into()?),
            _header_hash: u64::from_le_bytes(ch[12..20].try_into()?),
        });
    }
    Ok((metas, vals, groups))
}

fn has_high_precision(x: &[f64]) -> bool {
    let mut hi_prec = 0usize;
    let check_n = x.len().min(64);
    for &v in &x[..check_n] {
        if v.abs() > 1e-12 && (v - (v * 100.0).round() / 100.0).abs() > 1e-7 * v.abs().max(1.0) {
            hi_prec += 1;
        }
    }
    hi_prec >= (check_n / 2).max(6)
}

fn check_pair(
    col_a: u32,
    col_b: u32,
    x: &[f64],
    y: &[f64],
    same_sheet: bool,
    rel_tol: f64,
    min_bits: f64,
) -> Option<SedivyHit> {
    let n = x.len();
    if n < 10 || y.len() != n || n > 2048 {
        return None;
    }

    // Collect non-zero pair ratios
    let mut ratios: Vec<(f64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        if x[i].abs() > 1e-12 && y[i].abs() > 1e-12 {
            let r = y[i] / x[i];
            if r.is_finite() {
                ratios.push((r, i));
            }
        }
    }
    if ratios.len() < 7 {
        return None;
    }
    ratios.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Sliding window to find largest tight cluster within relative error `2 * rel_tol`
    let mut best_lo = 0usize;
    let mut best_hi = 0usize;
    let mut left = 0usize;
    for right in 0..ratios.len() {
        let r_right = ratios[right].0;
        while left < right {
            let r_left = ratios[left].0;
            if (r_right - r_left).abs() <= 2.0 * rel_tol * r_right.abs().max(r_left.abs()) {
                break;
            }
            left += 1;
        }
        if right - left > best_hi - best_lo {
            best_lo = left;
            best_hi = right;
        }
    }

    let cluster_len = best_hi - best_lo + 1;
    let min_matched = if n <= 14 {
        7
    } else {
        ((0.55 * n as f64).ceil() as usize).max(8)
    };
    if cluster_len < min_matched {
        return None;
    }

    let k = ratios[(best_lo + best_hi) / 2].0;
    if !k.is_finite() || k.abs() < 1e-9 || k.abs() > 1e9 {
        return None;
    }

    let is_exact_one = (k - 1.0).abs() <= 1e-6;
    if !is_exact_one && is_unit_factor(k) {
        return None;
    }

    // Re-evaluate every row against k
    let mut inliers_x: Vec<f64> = Vec::with_capacity(cluster_len);
    let mut max_inlier_err = 0.0f64;
    let mut edited_offsets: Vec<usize> = Vec::new();
    let mut edit_errs: Vec<f64> = Vec::new();

    for i in 0..n {
        let pred = k * x[i];
        let denom = y[i].abs().max(pred.abs()).max(1e-12);
        let rel = (y[i] - pred).abs() / denom;
        if rel <= rel_tol && x[i].abs() > 1e-12 && y[i].abs() > 1e-12 {
            inliers_x.push(x[i]);
            max_inlier_err = max_inlier_err.max(rel);
        } else {
            edited_offsets.push(i);
            if x[i].abs() > 1e-12 || y[i].abs() > 1e-12 {
                edit_errs.push(rel);
            }
        }
    }

    let matched = inliers_x.len();
    let edited = edited_offsets.len();
    // MUST have edited cells (partial / tweaked scaled copy, NOT 100% normalized copy!)
    // For Sedivy pattern: 1 <= edited <= 45% of n, and at least one edit is > 50 * rel_tol (real perturbation, not rounding)
    if matched < min_matched || edited == 0 || edited * 100 > n * 45 {
        return None;
    }
    if edit_errs.is_empty() {
        return None;
    }
    edit_errs.sort_by(|a, b| a.total_cmp(b));
    let med_edit = edit_errs[edit_errs.len() / 2];
    if med_edit < 1e-3 {
        // Too tiny — just rounding boundary noise, not real edited cells
        return None;
    }

    // Distinctness of matched values (kills constant/binary/staircase columns!)
    inliers_x.sort_by(|a, b| a.total_cmp(b));
    let mut distinct = 1usize;
    for w in inliers_x.windows(2) {
        if (w[1] - w[0]).abs() > 1e-7 * w[1].abs().max(1.0) {
            distinct += 1;
        }
    }
    if distinct < 7 || distinct * 10 < matched * 7 {
        return None;
    }

    // Precision check on the matched x values themselves
    if !has_high_precision(&inliers_x) {
        return None;
    }

    // Information-bits estimate: each exact ratio match past the 1st contributes log2(1 / eff_err)
    let eff_err = max_inlier_err.max(1e-9);
    let per_val_bits = (1.0 / eff_err).log2().min(28.0);
    let bits_est = (distinct.saturating_sub(1) as f64) * per_val_bits;
    if bits_est < min_bits {
        return None;
    }

    // For exact k=1.0 noisy copies, require tighter threshold & higher bits (avoid benign shared baselines/outliers)
    let kind = if is_exact_one {
        if bits_est < min_bits + 40.0 || edited > (n / 3).max(2) {
            return None;
        }
        "noisy_exact_copy"
    } else {
        "noisy_rescaled_copy"
    };

    Some(SedivyHit {
        col_a,
        col_b,
        kind,
        n,
        matched,
        edited,
        ratio_k: k,
        max_inlier_rel_err: max_inlier_err,
        median_edit_rel_err: med_edit,
        distinct_matched_vals: distinct,
        bits_est,
        same_sheet,
        edited_offsets: edited_offsets.into_iter().take(16).collect(),
    })
}

pub fn run_sedivy_sweep(
    corpus_bin: &Path,
    groups_bin: &Path,
    out_jsonl: &Path,
    rel_tol: f64,
    min_bits: f64,
) -> Result<()> {
    let t0 = Instant::now();
    let (metas, vals, groups) = load_corpus_and_groups(corpus_bin, groups_bin)?;
    eprintln!(
        "[sedivy] loaded {} cols in {:.2}s",
        metas.len(),
        t0.elapsed().as_secs_f64()
    );

    // Group column indices by book_group
    let mut by_book: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, g) in groups.iter().enumerate() {
        let len = metas[i].vals_len;
        if (10..=2048).contains(&len) {
            by_book.entry(g.book_group).or_default().push(i as u32);
        }
    }
    let books: Vec<Vec<u32>> = by_book.into_values().filter(|v| v.len() >= 2).collect();
    eprintln!(
        "[sedivy] scanning {} workbooks (rel_tol={:.1e}, min_bits={:.1})...",
        books.len(),
        rel_tol,
        min_bits
    );

    let t1 = Instant::now();
    let all_hits: Vec<SedivyHit> = books
        .par_iter()
        .flat_map(|cols| {
            // Bucket by exact length within workbook
            let mut by_len: HashMap<u32, Vec<u32>> = HashMap::new();
            for &ci in cols {
                let m = metas[ci as usize];
                let s = m.vals_offset as usize;
                let x = &vals[s..s + m.vals_len as usize];
                if has_high_precision(x) {
                    by_len.entry(m.vals_len).or_default().push(ci);
                }
            }
            let mut local = Vec::new();
            for (_len, group) in by_len {
                if group.len() < 2 || group.len() > 250 {
                    continue;
                }
                for ii in 0..group.len() {
                    let ca = group[ii];
                    let ma = metas[ca as usize];
                    let xa = &vals[ma.vals_offset as usize..ma.vals_offset as usize + ma.vals_len as usize];
                    let ga = groups[ca as usize];
                    for jj in (ii + 1)..group.len() {
                        let cb = group[jj];
                        let gb = groups[cb as usize];
                        let same_sheet = ga.sheet_hash == gb.sheet_hash;
                        // Skip identical sheet + identical non-zero header (often repeated re-export)
                        let mb = metas[cb as usize];
                        let xb = &vals[mb.vals_offset as usize..mb.vals_offset as usize + mb.vals_len as usize];
                        if let Some(hit) = check_pair(ca, cb, xa, xb, same_sheet, rel_tol, min_bits) {
                            local.push(hit);
                            if local.len() >= 12 {
                                return local;
                            }
                        }
                    }
                }
            }
            local
        })
        .collect();

    eprintln!(
        "[sedivy] DONE: {} hits across {} workbooks in {:.2}s",
        all_hits.len(),
        books.len(),
        t1.elapsed().as_secs_f64()
    );

    if let Some(parent) = out_jsonl.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(out_jsonl)?);
    for h in &all_hits {
        writeln!(w, "{}", serde_json::to_string(h)?)?;
    }
    w.flush()?;
    Ok(())
}
