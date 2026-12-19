//! Audit printed labels against a frozen human transcript release. Scan the
//! FASTA once for the whole batch. A missing or ambiguous hit is inconclusive.
use crate::{Finding, Tier, stats_closure::Article};
use aho_corasick::AhoCorasick;
use anyhow::{Result, ensure};
use flate2::read::MultiGzDecoder;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    io::{BufRead, BufReader, Read},
    sync::LazyLock,
};

static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)[ACGTU]{17,80}").unwrap());
static NT_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b[ACGTU]{4,}\b").unwrap());
static CONTROL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:si|sh|sg)(?:rna)?[- ]?)?(?:nc|ntc|ctrl|neg\.?\s*ctrl|scrambl(?:e|ed)|negative control|non[- ]?targeting)\b|\b(?:sh|si)nt\b").unwrap()
});
// Outside a table, a control mentioned elsewhere in the paragraph does not
// label the next sequence. Allow only strand annotations between them.
static ATTACHED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[\s:=(,–-]*(?:(?:siRNA|shRNA|sequence|sense|antisense|forward|reverse)\b[\s:=(,–-]*)*(?:5[’′'-]*\s*)?$").unwrap()
});
static TAG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i:\b(?:si|sh)(?:rna|[-#]))|\b(?:si|sh)[A-Z]{2}").unwrap());
static SYMBOL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:sh|si|h)?(?:Drp1|[A-Z][A-Z0-9]{1,14}(?:-[A-Z0-9]+)?)\b").unwrap()
});
static LOOP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new("CTCGAG|TTCAAGAGA|TCAAGAG|AAGTTCTCT|TCTCTTGAA|CTTCCTGTCAGA").unwrap()
});
static GENOMIC_CTX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:promoter|chip(?:[-_ ]?q?pcr)?|chromatin\s+immunoprecipitation|binding\s+site|enhancer|mutagenesis|site[- ]directed|quik?k?change|exon\s*\d+|ex\.\s*\d+)\b",
    )
    .unwrap()
});

fn is_alias_pair(claimed: &str, matched: &str) -> bool {
    matches!(
        (claimed, matched),
        ("ACAT1", "SOAT1")
            | ("SOAT1", "ACAT1")
            | ("LAT2", "SLC7A8")
            | ("SLC7A8", "LAT2")
            | ("PGC", "PPARGC1A")
            | ("PGC-1", "PPARGC1A")
            | ("SRA1", "MSR1")
            | ("SR-A1", "MSR1")
            | ("FAS", "FASN")
            | ("NAT1", "EIF4G2")
            | ("EIF4G2", "NAT1")
            | ("M6PR", "IGF2R")
            | ("IGF2R", "M6PR")
            | ("PKD1", "PRKD1")
            | ("PRKD1", "PKD1")
    )
}

/// WM-590 parser misattributions: a SYMBOL match that is really an oligo ID, a receptor
/// label named after its ligand, or the tail of a numeric/Greek-prefixed name.
fn is_misparsed_symbol(text: &str, start: usize, end: usize) -> bool {
    let raw = &text[start..end];
    let before = &text[..start];
    let after = &text[end..];
    // "(F3)", "(R2)": oligo IDs in parentheses, not gene symbols.
    let b = raw.as_bytes();
    if b.len() >= 2
        && matches!(b[0], b'F' | b'R')
        && b[1..].iter().all(u8::is_ascii_digit)
        && before.ends_with('(')
        && after.starts_with(')')
    {
        return true;
    }
    // "PTH receptor" is PTH1R, not the ligand PTH.
    let rest = after.trim_start();
    if rest.len() >= 8
        && after.starts_with(char::is_whitespace)
        && rest.is_char_boundary(8)
        && rest[..8].eq_ignore_ascii_case("receptor")
        && !rest[8..].starts_with(|c: char| c.is_alphanumeric())
    {
        return true;
    }
    // "12-LOX" (ALOX12), "β1-AR" (ADRB1), "5-LOX": the prefix before '-' is part of the name.
    if let Some(prefix) = before.strip_suffix('-') {
        if prefix
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_digit() || (c.is_alphabetic() && !c.is_ascii()))
        {
            return true;
        }
    }
    // 231838: "(TF)" after "transcription factor" is an abbreviation, not transferrin (TF).
    if raw == "TF"
        && before.trim_end().ends_with('(')
        && after.starts_with(')')
        && before.to_ascii_lowercase().contains("transcription factor")
    {
        return true;
    }
    // 233458: "SRY (sex determining region Y)-box 9" is the full name of SOX9, not SRY.
    if raw == "SRY" && after.to_ascii_lowercase().contains("sex determining region") {
        return true;
    }
    // 242511: "E-CAD" / "N-CAD" / "P-CAD" / "VE-CAD" abbreviate cadherins (CDH1/CDH2/CDH3/CDH5), not CAD.
    if raw == "CAD" {
        if let Some(prefix) = before.strip_suffix('-') {
            let tail: String = prefix
                .chars()
                .rev()
                .take_while(|c| c.is_ascii_alphabetic())
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if matches!(tail.to_ascii_uppercase().as_str(), "E" | "N" | "P" | "VE") {
                return true;
            }
        }
    }
    false
}

fn canonical_symbol(raw: &str) -> String {
    let trimmed = raw
        .trim_start_matches("sh")
        .trim_start_matches("si")
        .trim_end_matches("-F")
        .trim_end_matches("-R");
    let stripped = if trimmed.starts_with('h')
        && trimmed.len() >= 3
        && trimmed.as_bytes()[1].is_ascii_uppercase()
    {
        &trimmed[1..]
    } else {
        trimmed
    };
    let upper = stripped.to_ascii_uppercase();
    match upper.as_str() {
        "DRP1" | "DRP-1" => "DNM1L".to_owned(),
        "HRS" | "HGS" => "HGS".to_owned(),
        _ => upper,
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Eq)]
pub enum Kind {
    PrimerPair,
    Knockdown,
    NegativeControl,
}
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Claim {
    pub kind: Kind,
    pub label: String,
    pub words: Vec<String>,
    /// Set for a primer pair whose "forward" and "reverse" oligos are identical
    /// (`"identical"`) or exact reverse complements (`"reverse_complement"`).
    #[serde(default)]
    pub self_pair: Option<String>,
    /// The article mentions ChIP, so promoter primers under a qRT-PCR heading
    /// may legitimately match a divergent antisense transcript.
    #[serde(default)]
    pub article_mentions_chip: bool,
}
fn rc(s: &str) -> String {
    s.bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'T' => 'A',
            b'G' => 'C',
            _ => 'G',
        })
        .collect()
}
static NOT_PRIMER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)si[- ]?rna|sh[- ]?rna|mi[- ]?rna|sg[- ]?rna|\bg[- ]?rna|crispr|guide|probe|duplex|oligo|anneal|adapt|linker|hairpin|antisense|\bsense\b|target(?:ing)?\s+sequence|taqman|molecular beacon|blocking").unwrap()
});
// Site-directed mutagenesis (QuikChange) primer pairs are exact reverse
// complements by design.
static MUTAGENESIS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{1,4}[ACDEFGHIKLMNPQRSTVWY]\b|(?i)\b(?:mut(?:ant|agenesis)?|quikchange|site[- ]?directed|point\s+mutation)\b").unwrap()
});
// CRISPR / shRNA cloning top+bottom oligos are annealed reverse complements by design.
static ANNEALING_OLIGO: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bsg[-_ ]?[a-z0-9]|\bgRNA\b|\bcrRNA\b|\bCRISPR\b|\bCas9\b|\bshRNA\b|\btop\b.*\bbottom\b|\boligo\s*(?:top|bottom|sense|antisense)").unwrap()
});
static CHIP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bChIP(?:[-_ ]?q?pcr)?\b|chromatin immunoprecipitation").unwrap()
});
static RNA_OLIGO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[ACGU]{15,}\b").unwrap());
static PRIMER_CTX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)primer|forward|reverse|\bfwd\b|\brev\b|q?rt-?pcr|qpcr").unwrap()
});

/// A PCR primer pair cannot amplify when both oligos are the same strand, or
/// when one is the exact reverse complement of the other (a primer dimer, not
/// a pair flanking a template). Duplexes (siRNA, probes, annealed oligos) are
/// excluded by context, as are palindromic and low-complexity oligos.
fn self_pair(row: &str, fwd: &str, rev: &str) -> Option<String> {
    let distinct = |s: &str| s.bytes().collect::<BTreeSet<_>>().len();
    if !(17..=40).contains(&fwd.len())
        || !(17..=40).contains(&rev.len())
        || distinct(fwd) < 3
        || distinct(rev) < 3
        || fwd == rc(fwd)
        || NOT_PRIMER.is_match(row)
    {
        return None;
    }
    if fwd == rev {
        Some("identical".into())
    } else if fwd == rc(rev)
        && fwd.len() <= 26
        && PRIMER_CTX.is_match(row)
        && !MUTAGENESIS.is_match(row)
        && !ANNEALING_OLIGO.is_match(row)
        && !RNA_OLIGO.find_iter(row).any(|m| m.as_str().contains('U'))
    {
        Some("reverse_complement".into())
    } else {
        None
    }
}
pub fn self_pair_findings(claims: &[Claim]) -> Vec<(usize, Finding)> {
    claims
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let relation = c.self_pair.as_ref()?;
            (c.kind == Kind::PrimerPair && c.words.len() == 2).then(|| {
                (
                    i,
                    Finding::new(
                        "identical_fwd_rev_primer",
                        Tier::High,
                        json!({"label":c.label,"forward":c.words[0],"reverse":c.words[1],"relation":relation,"claim_index":i}),
                    ),
                )
            })
        })
        .collect()
}
fn stem(s: &str) -> Option<String> {
    let mut candidates = BTreeSet::new();
    for m in LOOP.find_iter(s) {
        for n in 19..=23 {
            if m.start() < n || m.end() + n > s.len() {
                continue;
            }
            let start = m.start() - n;
            let arm = &s[start..m.start()];
            let tail = &s[m.end() + n..];
            if matches!(
                &s[..start],
                "" | "CCGG" | "GATCC" | "GATCCCC" | "TCGAG" | "CACC" | "ACCG" | "TTTG"
            ) && s[m.end()..m.end() + n] == rc(arm)
                && (tail.is_empty() || (tail.starts_with("TTT") && tail.len() <= 12))
            {
                candidates.insert(arm.to_owned());
            }
        }
    }
    (candidates.len() == 1).then(|| candidates.pop_first().unwrap())
}
/// Rejoin a printed oligo broken by one stray space ("TCCGAGTAGGC CAAGCAT").
/// Two runs glue only when at least one side is shorter than a primer
/// (< 17 nt), so two adjacent full-length primers stay separate. Pairs only.
fn glue_split_runs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let (mut copied, mut run_end, mut run_len) = (0, 0, 0);
    for m in NT_RUN.find_iter(s) {
        let joinable = run_len > 0
            && m.start() == run_end + 1
            && s.as_bytes()[run_end] == b' '
            && (run_len < 17 || m.len() < 17)
            && run_len + m.len() <= 80;
        if joinable {
            out.push_str(&s[copied..run_end]);
            copied = m.start();
            run_len = 0; // a glued oligo is closed: never chain onto the next one
        } else {
            run_len = m.len();
        }
        run_end = m.end();
    }
    out.push_str(&s[copied..]);
    out
}
fn group(s: &str, table: bool) -> Option<Claim> {
    let glued = glue_split_runs(s);
    let s = glued.as_str();
    let mut matches = WORD.find_iter(s);
    let first = matches.next()?;
    let raw_label = &s[..first.start()];
    // In prose (non-table), restrict label lookup to the current sentence so
    // "normalized to GAPDH. Primers were: E-cadherin: 5'-..." never bleeds GAPDH.
    let label = if !table {
        raw_label
            .rsplit_once(". ")
            .map(|(_, tail)| tail)
            .unwrap_or(raw_label)
    } else {
        raw_label
    };
    let control = if table {
        CONTROL.is_match(label)
            || (!WORD.is_match(&s[first.end()..]) && CONTROL.is_match(&s[first.end()..]))
    } else {
        CONTROL
            .find_iter(label)
            .any(|m| ATTACHED.is_match(&label[m.end()..]))
    };
    let duplex = TAG.is_match(label) || control;
    if !duplex && (GENOMIC_CTX.is_match(label) || (!table && GENOMIC_CTX.is_match(s))) {
        return None;
    }
    let normalize = |m: regex::Match| m.as_str().to_ascii_uppercase().replace('U', "T");
    let mut seq = normalize(first);
    let mut self_rel = None;
    let (kind, words) = if duplex {
        if seq.len() > 40 {
            seq = stem(&seq)?
        } else if seq.len() == 21
            && seq.ends_with("TT")
            && label.to_ascii_lowercase().contains("si")
        {
            seq.truncate(19)
        }
        if !(17..=30).contains(&seq.len()) {
            return None;
        }
        (
            if control {
                Kind::NegativeControl
            } else {
                Kind::Knockdown
            },
            vec![seq],
        )
    } else {
        let second = matches.next()?;
        if matches.next().is_some()
            || (!table
                && !["primer", "forward", "fw:", "sense", "upstream"]
                    .iter()
                    .any(|k| label.to_lowercase().contains(k)))
        {
            return None;
        }
        // 245798: prose pairing must not cross a sentence boundary (e.g. after skipping a 16-nt reverse primer).
        if !table {
            let between = &s[first.end()..second.start()];
            if let Some((_, after_dot)) = between.rsplit_once(". ") {
                static SHORT_OLIGO: LazyLock<Regex> =
                    LazyLock::new(|| Regex::new(r"(?i)\b[ACGTU]{12,16}\b").unwrap());
                static REV_START: LazyLock<Regex> = LazyLock::new(|| {
                    Regex::new(r"(?i)^\s*(?:reverse|rev\b|downstream|antisense)").unwrap()
                });
                if SHORT_OLIGO.is_match(between) || !REV_START.is_match(after_dot) {
                    return None;
                }
            }
        }
        let rev = normalize(second);
        self_rel = self_pair(s, &seq, &rev);
        (Kind::PrimerPair, vec![seq, rev])
    };
    let label = if control {
        "control".into()
    } else {
        static HRS: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"\b(?:si|sh)?(?:Hrs|HRS|Hgs)\b").unwrap());
        let canonical = HRS.replace_all(label, "HGS");
        let names = SYMBOL
            .find_iter(&canonical)
            .filter(|m| !is_misparsed_symbol(&canonical, m.start(), m.end()))
            .map(|m| canonical_symbol(m.as_str()))
            .filter(|s| {
                !matches!(
                    s.as_str(),
                    "RNA"
                        | "DNA"
                        | "PCR"
                        | "RT-PCR"
                        | "QPCR"
                        | "FP"
                        | "RP"
                        | "FW"
                        | "RV"
                        | "NC"
                        | "MRNA"
                        | "CDNA"
                        | "F5"
                        | "GC"
                        | "CP"
                        | "MAX"
                        | "RPE"
                        | "U6"
                        | "CFP"
                        | "GFP"
                        | "YFP"
                        | "RFP"
                        | "DAPI"
                        | "HP"
                        | "HC1"
                        | "HC4"
                        | "HC8"
                        | "AGA"
                        | "FBS"
                        | "PBS"
                        | "BSA"
                        | "DMSO"
                        | "DMEM"
                        | "RPMI"
                        | "EDTA"
                        | "SDS"
                        | "PAGE"
                        | "PVDF"
                        | "TBST"
                        | "SYBR"
                        | "TAQ"
                        | "CTR"
                        | "CTRL"
                        | "WT"
                        | "KO"
                        | "KD"
                        | "OE"
                )
            });
        match names.last() {
            Some(name) => name,
            None if self_rel.is_some() => {
                let fallback = label
                    .trim()
                    .trim_end_matches(|c: char| ":;,-–'′’ ".contains(c));
                if fallback.is_empty() {
                    return None;
                }
                fallback.chars().take(60).collect()
            }
            None => return None,
        }
    };
    Some(Claim {
        kind,
        label,
        words,
        self_pair: self_rel,
        article_mentions_chip: false,
    })
}
pub fn extract(article: &Article) -> Vec<Claim> {
    let mut claims = extract_claims(article);
    if article.paragraphs.iter().any(|p| CHIP.is_match(p)) {
        for c in &mut claims {
            c.article_mentions_chip = true;
        }
    }
    claims
}
fn extract_claims(article: &Article) -> Vec<Claim> {
    let mut claims = vec![];
    for table in &article.tables {
        let mut pending = None;
        for row in table {
            let s = glue_split_runs(&row.join(" "));
            if let Some(c) = group(&s, true) {
                claims.push(c);
                pending = None;
                continue;
            }
            if WORD.find_iter(&s).count() == 1 {
                let lower = s.to_lowercase();
                if lower.contains("forward") || lower.contains("-f ") {
                    pending = Some(s)
                } else if let Some(f) = pending.take()
                    && (lower.contains("reverse") || lower.contains("-r "))
                    && let Some(c) = group(&format!("{f} {s}"), true)
                    && c.kind == Kind::PrimerPair
                {
                    claims.push(c)
                }
            } else {
                pending = None
            }
        }
    }
    claims.extend(
        article
            .paragraphs
            .iter()
            .flat_map(|p| p.split(';'))
            .filter_map(|s| group(s, false)),
    );
    claims
}
#[derive(Default)]
struct Evidence {
    genes: BTreeSet<String>,
    claimed_hit: bool,
}
#[derive(Clone, Copy)]
struct Site {
    start: usize,
    end: usize,
    reverse: bool,
}
fn product(a: Site, b: Site) -> bool {
    let (left, right) = if a.reverse { (b, a) } else { (a, b) };
    !left.reverse
        && right.reverse
        && left.end <= right.start
        && (50..=600).contains(&(right.end - left.start))
}

pub fn audit(claims: &[Claim], input: impl Read) -> Result<Vec<(usize, Finding)>> {
    if claims.is_empty() {
        return Ok(vec![]);
    }
    let mut patterns = vec![];
    let mut owners = vec![];
    for (i, c) in claims.iter().enumerate() {
        ensure!(
            c.words.len() == if c.kind == Kind::PrimerPair { 2 } else { 1 },
            "invalid claim"
        );
        for (j, s) in c.words.iter().enumerate() {
            ensure!(
                !s.is_empty() && s.bytes().all(|x| b"ACGT".contains(&x)),
                "invalid sequence"
            );
            patterns.extend([s.clone(), rc(s)]);
            owners.extend([(i, j, false), (i, j, true)]);
        }
    }
    let ac = AhoCorasick::new(&patterns)?;
    let mut evidence: Vec<_> = claims.iter().map(|_| Evidence::default()).collect();
    let mut known = HashSet::new();
    let mut raw = BufReader::new(input);
    let mut reader: Box<dyn BufRead> = if raw.fill_buf()?.starts_with(&[31, 139]) {
        Box::new(BufReader::new(MultiGzDecoder::new(raw)))
    } else {
        Box::new(raw)
    };
    let mut line = String::new();
    let mut seq = Vec::new();
    let mut gene = String::new();
    let mut sites: HashMap<usize, [Vec<Site>; 2]> = HashMap::new();
    loop {
        line.clear();
        let eof = reader.read_line(&mut line)? == 0;
        if eof || line.starts_with('>') {
            if !gene.is_empty() {
                for m in ac.find_overlapping_iter(&seq) {
                    let (i, j, reverse) = owners[m.pattern().as_usize()];
                    let e = &mut evidence[i];
                    e.claimed_hit |= claims[i].label == gene;
                    if claims[i].kind == Kind::PrimerPair {
                        sites.entry(i).or_default()[j].push(Site {
                            start: m.start(),
                            end: m.end(),
                            reverse,
                        })
                    } else if e.genes.len() < 2 {
                        e.genes.insert(gene.clone());
                    }
                }
                for (i, [left, right]) in sites.drain() {
                    if evidence[i].genes.len() < 2
                        && left.iter().any(|&l| right.iter().any(|&r| product(l, r)))
                    {
                        evidence[i].genes.insert(gene.clone());
                    }
                }
                seq.clear();
            }
            if eof {
                break;
            }
            gene = line
                .trim()
                .split('|')
                .nth(5)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("expected GENCODE transcript FASTA headers"))?
                .to_uppercase();
            if gene == "HRS" {
                gene = "HGS".into();
            }
            known.insert(gene.clone());
        } else {
            seq.extend(line.trim().bytes().map(|c| c.to_ascii_uppercase()))
        }
    }
    ensure!(!known.is_empty(), "empty GENCODE reference");
    let mut result = vec![];
    for (i, (c, e)) in claims.iter().zip(evidence).enumerate() {
        if e.genes.len() != 1
            || e.claimed_hit
            || (c.kind != Kind::NegativeControl && !known.contains(&c.label))
        {
            continue;
        }
        let matched = e.genes.first().unwrap();
        if c.kind != Kind::NegativeControl && is_alias_pair(&c.label, matched) {
            continue;
        }
        // Head-to-head -AS1/-AS2/-DT transcripts overlap the claimed gene's
        // promoter, which ChIP-qPCR primers legitimately target.
        if c.kind == Kind::PrimerPair
            && c.article_mentions_chip
            && ["AS1", "AS2", "DT"]
                .iter()
                .any(|suf| *matched == format!("{}-{suf}", c.label))
        {
            continue;
        }
        let rule = match c.kind {
            Kind::PrimerPair => "wrong_gene_primers",
            Kind::Knockdown => "wrong_gene_knockdown",
            Kind::NegativeControl => "gene_targeting_control",
        };
        result.push((i,Finding::new(rule,Tier::High,json!({"claimed":c.label,"matched_gene":matched,"reference":"GENCODE human v47","claim_index":i}))))
    }

    // Intra-paper verbatim oligo duplication across two distinct valid gene symbols (v5)
    let mut seq_owners: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    for (i, c) in claims.iter().enumerate() {
        if c.kind == Kind::NegativeControl || !known.contains(&c.label) {
            continue;
        }
        for w in &c.words {
            if w.len() < 18 {
                continue;
            }
            let canon = w.clone().min(rc(w));
            seq_owners.entry(canon).or_default().push((i, c.label.clone()));
        }
    }
    let mut reported_dup_pairs: HashSet<(String, String)> = HashSet::new();
    for (seq_canon, owners) in seq_owners {
        let mut distinct_genes: Vec<(usize, String)> = vec![];
        for (idx, g) in owners {
            if !distinct_genes.iter().any(|(_, seen_g)| seen_g == &g) {
                distinct_genes.push((idx, g));
            }
        }
        if distinct_genes.len() < 2 {
            continue;
        }
        let (idx_a, ref gene_a) = distinct_genes[0];
        let (idx_b, ref gene_b) = distinct_genes[1];
        if is_alias_pair(gene_a, gene_b) {
            continue;
        }
        let pair_key = if gene_a < gene_b {
            (gene_a.clone(), gene_b.clone())
        } else {
            (gene_b.clone(), gene_a.clone())
        };
        if reported_dup_pairs.insert(pair_key) {
            result.push((
                idx_a,
                Finding::new(
                    "duplicate_reagent_sequence",
                    Tier::High,
                    json!({
                        "gene_a": gene_a,
                        "gene_b": gene_b,
                        "sequence": seq_canon,
                        "claim_indices": [idx_a, idx_b],
                    }),
                ),
            ));
        }
    }
    Ok(result)
}
// ---------------------------------------------------------------------------
// Track 4Q: article-level oligo table rules (no GENCODE needed).
// ---------------------------------------------------------------------------
static CTRL_EXTRA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:si|sh)(?:rna)?[- ]?(?:scr|ctrl|control|nt|nc)|control\s+(?:si|sh)rna|(?:si|sh)rna\s+control|ctrl\s+(?:si|sh)rna|negative\s+control|non[- ]?targeting|scrambled?)\b").unwrap()
});
static EXP_CONTROLISH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)control|ctrl|mock|empty|vector|vehicle|scrambl|non-?targeting|negative|luciferase|gfp|lacz|shnt|sinc|shnc|\bnc\b").unwrap()
});
static UNIVERSAL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bM13|\bT7\b|\bSP6\b|\bU6\b|\bCMV\b|pLKO|pGL3|adapter|adaptor|barcode|universal").unwrap()
});
static GENE_STOP: [&str; 14] = [
    "RNA", "SIRNA", "SHRNA", "NC", "NT", "ID", "SEQ", "DNA", "PCR", "QPCR", "SENSE", "ANTISENSE", "KEY", "TARGET",
];
static SIRNA_CTX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)si[- ]?rna|\bsi[- ]?[A-Za-z0-9]|\brnai\b|duplex").unwrap());
static NOT_SIRNA_CTX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)primer|q?rt-?pcr|qpcr|product\s*size|amplicon|\bchip(?:[-_ ]?q?pcr)?\b|sg[- ]?rna|\bguide|crispr|sh[- ]?rna\b|hairpin|probe").unwrap()
});
static SIDE_BY_SIDE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)#\s*1\b.*#\s*2\b|\b(?:si|sh)?[- ]?(?:rna)?[- ]?#?1\b.*\b(?:si|sh)?[- ]?(?:rna)?[- ]?#?2\b|\bsi-?1\b.*\bsi-?2\b").unwrap()
});
static FWD_HDR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)forward|\bfwd\b").unwrap());
static REV_HDR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)reverse|\brev\b").unwrap());
static SENSE_MARK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bsense\b").unwrap());
static ANTISENSE_MARK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\banti-?sense\b").unwrap());

struct OligoRow {
    label: String,
    raw: String,
    seqs: Vec<String>,
    table: Option<usize>,
    header: String,
    merged_continuation: bool,
}

fn clean_row(s: &str) -> String {
    let s = s
        .replace(['*', '\u{a0}'], " ")
        .replace(['\u{2010}', '\u{2011}', '\u{2012}', '\u{2013}', '\u{2212}'], "-");
    let s = glue_split_runs(&s);
    // "dTdT" -> "TT" only where it directly trails a sequence letter run.
    static TAIL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)([ACGTU]{16,})\s*d[Tt]\s*d[Tt]").unwrap());
    TAIL.replace_all(&s, "${1}TT").into_owned()
}

fn push_oligo_row(out: &mut Vec<OligoRow>, text: &str, table: Option<usize>, header: &str, prose: bool) {
    let text = clean_row(text);
    let found: Vec<_> = WORD.find_iter(&text).collect();
    let Some(first) = found.first() else { return };
    let mut label = text[..first.start()].to_owned();
    if prose {
        label = label.rsplit_once(". ").map(|(_, t)| t.to_owned()).unwrap_or(label);
    }
    if label.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
        label = text[found.last().unwrap().end()..].to_owned();
    }
    out.push(OligoRow {
        label: label.trim().to_owned(),
        seqs: found.iter().map(|m| m.as_str().to_ascii_uppercase().replace('U', "T")).collect(),
        raw: text,
        table,
        header: header.to_owned(),
        merged_continuation: false,
    });
}

fn oligo_rows(article: &Article) -> Vec<OligoRow> {
    let mut out: Vec<OligoRow> = vec![];
    for (ti, table) in article.tables.iter().enumerate() {
        let header = table.first().map(|r| r.join(" ")).unwrap_or_default();
        for row in table {
            let first_empty = row.first().is_some_and(|c| c.trim().is_empty());
            let joined = clean_row(&row.join(" "));
            let found: Vec<_> = WORD.find_iter(&joined).collect();
            if first_empty && found.len() == 1 {
                if let Some(prev) = out.last_mut() {
                    if prev.table == Some(ti) && prev.seqs.len() == 1 {
                        let seq = found[0].as_str().to_ascii_uppercase().replace('U', "T");
                        prev.seqs.push(seq);
                        prev.raw.push_str(" / ");
                        prev.raw.push_str(&joined);
                        prev.merged_continuation = true;
                        continue;
                    }
                }
            }
            push_oligo_row(&mut out, &row.join(" "), Some(ti), &header, false);
        }
    }
    for seg in article.paragraphs.iter().flat_map(|p| p.split(';')) {
        push_oligo_row(&mut out, seg, None, "", true);
    }
    out
}

/// Candidate cores of a printed oligo: as printed, and with a trailing 2-nt
/// `TT` overhang removed. Each must lie in `range`.
fn cores(seq: &str, range: std::ops::RangeInclusive<usize>) -> Vec<String> {
    let mut v = vec![];
    if range.contains(&seq.len()) {
        v.push(seq.to_owned());
    }
    if let Some(t) = seq.strip_suffix("TT")
        && range.contains(&t.len())
    {
        v.push(t.to_owned());
    }
    v
}
fn complex_enough(s: &str) -> bool {
    let n = |b: u8| s.bytes().filter(|&x| x == b).count();
    let max = [b'A', b'C', b'G', b'T'].into_iter().map(n).max().unwrap_or(0);
    s.bytes().collect::<BTreeSet<_>>().len() >= 3 && max * 10 <= s.len() * 6 && s != rc(s)
}
fn table_ctx(r: &OligoRow) -> String {
    match r.table {
        Some(t) => format!("table {} | header: {}", t + 1, r.header.chars().take(160).collect::<String>()),
        None => "paragraph".into(),
    }
}
fn is_control_label(label: &str) -> bool {
    CONTROL.is_match(label) || CTRL_EXTRA.is_match(label)
}
static OLIGO_LABEL_CTX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:si|sh|sg|g)(?:rna)?\b|target(?:ing)?\s+seq|oligo").unwrap());

fn experimental_gene(label: &str) -> Option<String> {
    if is_control_label(label)
        || EXP_CONTROLISH.is_match(label)
        || !(TAG.is_match(label) || OLIGO_LABEL_CTX.is_match(label))
    {
        return None;
    }
    SYMBOL
        .find_iter(label)
        .map(|m| canonical_symbol(m.as_str()))
        .filter(|g| !GENE_STOP.contains(&g.as_str()) && g.len() >= 2)
        .last()
}

/// `batch_v3/reagent_control_duplicate`: a negative-control oligo whose core
/// equals (or reverse-complements) a gene-targeting oligo elsewhere in the paper.
pub fn control_duplicate_findings(article: &Article) -> Vec<Finding> {
    let rows = oligo_rows(article);
    let mut out = vec![];
    let mut seen = HashSet::new();
    for c in rows.iter().filter(|r| r.table.is_some() && is_control_label(&r.label) && !UNIVERSAL.is_match(&r.raw)) {
        for e in rows.iter().filter(|r| r.table.is_some() && !UNIVERSAL.is_match(&r.raw)) {
            let Some(gene) = experimental_gene(&e.label) else { continue };
            for (cs, es) in c.seqs.iter().flat_map(|a| e.seqs.iter().map(move |b| (a, b))) {
                for (ca, eb) in cores(cs, 18..=28).into_iter().flat_map(|a| cores(es, 18..=28).into_iter().map(move |b| (a.clone(), b))) {
                    if !complex_enough(&ca) || !complex_enough(&eb) {
                        continue;
                    }
                    let kind = if ca == eb {
                        "identical"
                    } else if ca == rc(&eb) {
                        "reverse_complement"
                    } else {
                        continue;
                    };
                    if seen.insert((ca.clone().min(rc(&ca)), gene.clone())) {
                        out.push(Finding::new(
                            "reagent_control_duplicate",
                            Tier::High,
                            json!({
                                "control_label": c.label, "experimental_label": e.label,
                                "gene": gene, "core": ca, "experimental_core": eb,
                                "match_type": kind,
                                "control_row": c.raw, "experimental_row": e.raw,
                                "control_context": table_ctx(c), "experimental_context": table_ctx(e),
                            }),
                        ));
                    }
                }
            }
        }
    }
    out
}

fn comp(s: &str) -> String {
    s.bytes().map(|b| match b { b'A' => 'T', b'T' => 'A', b'G' => 'C', _ => 'G' }).collect()
}
/// Fewest mismatches between `a` and `t` over ungapped alignments shifted by 0..=2 nt.
fn min_mismatch(a: &str, t: &str) -> usize {
    let (a, t) = (a.as_bytes(), t.as_bytes());
    let mut best = usize::MAX;
    for s in 0..=2usize {
        for (x, y) in [(a, t), (t, a)] {
            let x = x.get(s..).unwrap_or_default();
            let n = x.len().min(y.len());
            if n >= 16 {
                best = best.min(x.iter().zip(y).filter(|(p, q)| p != q).count());
            }
        }
    }
    best
}
fn hamming(a: &str, b: &str) -> usize {
    let n = a.len().min(b.len());
    a.bytes().zip(b.bytes()).filter(|(x, y)| x != y).count() + (a.len().max(b.len()) - n)
}

/// `batch_v3/non_complementary_sirna_duplex`: sense/antisense strands of one
/// siRNA row that cannot anneal under any 0..=2 nt shift or 3'->5' notation.
pub fn non_complementary_duplex_findings(article: &Article) -> Vec<Finding> {
    let mut out = vec![];
    for r in oligo_rows(article) {
        if r.seqs.len() != 2 {
            continue;
        }
        let ctx = format!("{} {}", r.header, r.raw);
        let marked = SENSE_MARK.is_match(&r.raw) && ANTISENSE_MARK.is_match(&r.raw);
        let table_pair = r.table.is_some()
            && (r.merged_continuation
                || (SENSE_MARK.is_match(&ctx) && ANTISENSE_MARK.is_match(&ctx))
                || (FWD_HDR.is_match(&r.header) && REV_HDR.is_match(&r.header)));
        if !SIRNA_CTX.is_match(&ctx)
            || !(marked || table_pair)
            || NOT_SIRNA_CTX.is_match(&ctx)
            || UNIVERSAL.is_match(&ctx)
            || SIDE_BY_SIDE.is_match(&ctx)
        {
            continue;
        }
        // 245703: prose pairing must not bridge across separate sentences or parenthesized duplexes like `), siDu2 (`.
        if r.table.is_none() {
            let mut ms = WORD.find_iter(&r.raw);
            if let (Some(m0), Some(m1)) = (ms.next(), ms.next()) {
                let between = &r.raw[m0.end()..m1.start()];
                if between.contains(". ")
                    || between
                        .find(')')
                        .is_some_and(|rp| between[rp + 1..].contains('('))
                {
                    continue;
                }
            }
        }
        let (mut best, mut best_cores) = (usize::MAX, None);
        let mut skip = false;
        let ca = cores(&r.seqs[0], 18..=23);
        let cb = cores(&r.seqs[1], 18..=23);
        if ca.is_empty() || cb.is_empty() || [&r.seqs[0], &r.seqs[1]].iter().any(|s| s.len() > 25) {
            continue;
        }
        let mut mm = [usize::MAX; 3];
        for a in &ca {
            for b in &cb {
                if hamming(a, b) < 4 || !complex_enough(a) || !complex_enough(b) {
                    skip = true;
                }
                let rb: String = b.chars().rev().collect();
                let v = [min_mismatch(a, &rc(b)), min_mismatch(a, &rb), min_mismatch(a, &comp(b))];
                for i in 0..3 {
                    mm[i] = mm[i].min(v[i]);
                }
                let m = *v.iter().min().unwrap();
                if m < best {
                    best = m;
                    best_cores = Some((a.clone(), b.clone()));
                }
            }
        }
        if skip || best < 6 {
            continue;
        }
        let (a, b) = best_cores.unwrap();
        out.push(Finding::new(
            "non_complementary_sirna_duplex",
            Tier::High,
            json!({
                "label": r.label, "sequence_a": r.seqs[0], "sequence_b": r.seqs[1],
                "core_a": a, "core_b": b,
                "revcomp_mm": mm[0], "rev_mm": mm[1], "comp_mm": mm[2],
                "row": r.raw, "context": table_ctx(&r),
            }),
        ));
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    const A: &str = "ACTGGACTTAACGTACGAT";
    const B: &str = "AGCAAAGGCTATGGCACGT";
    fn claims(s: &str) -> Vec<Claim> {
        extract(
            &crate::stats_closure::parse(
                format!("<table><tr><td>{s}</td></tr></table>").as_bytes(),
            )
            .unwrap(),
        )
    }
    fn reference(gap: usize) -> String {
        format!(
            ">tx|id|||tx|ALPHA|\n{}\n>ty|id|||ty|BETA|\n{A}{}{rev}\n",
            "C".repeat(90),
            "G".repeat(gap),
            rev = rc(B)
        )
    }
    #[test]
    fn pairs() {
        let a = claims(&format!("ALPHA {A} {B}"));
        assert_eq!(audit(&a, reference(40).as_bytes()).unwrap().len(), 1);
        for n in [5, 600] {
            assert!(audit(&a, reference(n).as_bytes()).unwrap().is_empty())
        }
        assert!(
            audit(&claims(&format!("BETA {A} {B}")), reference(40).as_bytes())
                .unwrap()
                .is_empty()
        )
    }
    #[test]
    fn controls_and_hairpins() {
        for k in ["NC", "scrambled", "sh-NC", "si-ALPHA", "shRNA ALPHA"] {
            let c = claims(&format!("{k} {A}CTCGAG{}TTTT", rc(A)));
            assert_eq!(audit(&c, reference(20).as_bytes()).unwrap().len(), 1)
        }
        assert!(claims(&format!("sh-NC {A}CTCGAG{B}")).is_empty());
        let c = claims(&format!("si-ALPHA {}", rc(A)));
        assert_eq!(audit(&c, reference(30).as_bytes()).unwrap().len(), 1);
        assert!(
            audit(
                &c,
                format!("{}>tx|id|||t|GAMMA|\n{A}", reference(30)).as_bytes()
            )
            .unwrap()
            .is_empty()
        )
    }
    #[test]
    fn v5_parser_guards_and_duplicate_oligo() {
        // 1. Previous-sentence bleed: GAPDH in prior sentence must not bind to BETA primers
        let prose = format!(
            "<article><p>Normalized to GAPDH. Primers used were forward 5'-{A}-3' and reverse 5'-{B}-3'.</p></article>"
        );
        let parsed = crate::stats_closure::parse(prose.as_bytes()).unwrap();
        assert!(extract(&parsed).is_empty());

        // 2. Promoter / ChIP genomic PCR suppressed
        let chip = format!(
            "<article><p>Primers for the ALPHA promoter ChIP binding site: forward {A} and reverse {B}.</p></article>"
        );
        assert!(extract(&crate::stats_closure::parse(chip.as_bytes()).unwrap()).is_empty());

        // 3. Alias suppression (ACAT1 <-> SOAT1)
        let ref_alias = format!(
            ">tx|1|||tx|ACAT1|\n{}\n>ty|2|||ty|SOAT1|\n{A}{}{rev}\n",
            "C".repeat(90),
            "G".repeat(40),
            rev = rc(B)
        );
        let alias_claims = claims(&format!("ACAT1 {A} {B}"));
        assert!(audit(&alias_claims, ref_alias.as_bytes()).unwrap().is_empty());

        // 4. Intra-paper verbatim oligo duplication across two distinct valid genes (#3634 pattern)
        let dup_xml = format!(
            "<table><tr><td>ALPHA {A} {B}</td></tr><tr><td>BETA {A} {B}</td></tr></table>"
        );
        let dup_claims = extract(&crate::stats_closure::parse(dup_xml.as_bytes()).unwrap());
        let dup_hits = audit(&dup_claims, reference(40).as_bytes()).unwrap();
        assert!(dup_hits.iter().any(|(_, f)| f.rule == "duplicate_reagent_sequence"));

        // 5. hDrp1 canonicalization -> DNM1L (#3658 pattern)
        let drp = claims(&format!("siRNA hDrp1 {A}"));
        assert_eq!(drp.len(), 1);
        assert_eq!(drp[0].label, "DNM1L");
    }

    #[test]
    fn wm590_alias_pairs_and_parser_misattributions() {
        for (a, b) in [("NAT1", "EIF4G2"), ("EIF4G2", "NAT1"), ("M6PR", "IGF2R"), ("IGF2R", "M6PR")] {
            assert!(is_alias_pair(a, b), "{a}/{b}");
        }
        assert!(!is_alias_pair("NAT1", "NAT2"));
        let label = |s: &str| claims(&format!("{s} {A} {B}")).first().map(|c| c.label.clone());
        // Parenthetical oligo IDs never replace the gene symbol.
        assert_eq!(label("SERINC2 forward (F3)").as_deref(), Some("SERINC2"));
        assert_eq!(label("ALPHA (F1)").as_deref(), Some("ALPHA"));
        assert_eq!(label("ALPHA (R2)").as_deref(), Some("ALPHA"));
        assert_eq!(label("F3").as_deref(), Some("F3")); // bare F3 (coagulation factor) is a gene
        // Receptor labels named after the ligand are ambiguous.
        assert_eq!(label("PTH receptor"), None);
        assert_eq!(label("pth receptor"), None);
        assert_eq!(label("PTH1R").as_deref(), Some("PTH1R"));
        assert_eq!(label("PTHrP").as_deref(), None);
        // Numeric / Greek prefixed names keep their prefix.
        assert_eq!(label("12-LOX"), None);
        assert_eq!(label("5-LOX"), None);
        assert_eq!(label("β1-AR"), None);
        assert_eq!(label("α1-AR"), None);
        assert_eq!(label("β2-AR"), None);
        assert_eq!(label("ALPHA-LOX").as_deref(), Some("ALPHA-LOX"));
        assert_eq!(label("LOX").as_deref(), Some("LOX"));
    }

    #[test]
    fn identical_fwd_rev_primer() {
        let hit = |s: &str| self_pair_findings(&claims(s)).len();
        // identical forward/reverse
        assert_eq!(hit(&format!("ALPHA primer {A} {A}")), 1);
        // non-GENCODE / circRNA / lowercase-prefixed label (e.g. PMC12397420 circCDKAL1)
        let circ_article = Article {
            tables: vec![vec![
                vec!["circCDKAL1 (human)".into(), format!("Forward: {A}")],
                vec![format!("Reverse: {A}")],
            ]],
            paragraphs: vec![],
        };
        let circ_hits = self_pair_findings(&extract(&circ_article));
        assert_eq!(circ_hits.len(), 1);
        assert!(circ_hits[0].1.evidence["label"].as_str().unwrap().contains("circCDKAL1"));
        // exact reverse complement in an explicit primer row
        assert_eq!(hit(&format!("ALPHA forward {A} reverse {}", rc(A))), 1);
        // reverse complement without primer context, and duplex/probe rows: no flag
        assert_eq!(hit(&format!("ALPHA {A} {}", rc(A))), 0);
        assert_eq!(hit(&format!("ALPHA siRNA primer {A} {}", rc(A))), 0);
        assert_eq!(hit(&format!("ALPHA probe forward {A} {}", rc(A))), 0);
        assert_eq!(hit(&format!("ALPHA sense antisense forward {A} {A}")), 0);
        // ordinary distinct pair, palindromic and low-complexity oligos
        assert_eq!(hit(&format!("ALPHA primer {A} {B}")), 0);
        let pal = "GAATTCGAATTCGAATTC";
        assert_eq!(hit(&format!("ALPHA primer {pal} {pal}")), 0);
        let low = "ACACACACACACACACAC";
        assert_eq!(hit(&format!("ALPHA primer {low} {low}")), 0);
    }

    #[test]
    fn stray_internal_space_in_primer_is_glued() {
        let hit = |s: &str| self_pair_findings(&claims(s)).len();
        // 11 + 7 = 18 nt typo-split primer printed identically as forward and reverse
        let split = "TCCGAGTAGGC CAAGCAT";
        let whole = "TCCGAGTAGGCCAAGCAT";
        assert_eq!(hit(&format!("ALPHA primer {split} {whole}")), 1);
        assert_eq!(hit(&format!("ALPHA primer {split} {split}")), 1);
        // two distinct full-length primers separated by a space stay separate
        assert_eq!(hit(&format!("ALPHA ACTGGACTTAACGTACGAT AGCAAAGGCTATGGCACGT")), 0);
        assert_eq!(glue_split_runs("ALPHA ACTGGACTTAACGTACGAT AGCAAAGGCTATGGCACGT"), "ALPHA ACTGGACTTAACGTACGAT AGCAAAGGCTATGGCACGT");
        assert_eq!(glue_split_runs("5'-TCCGAGTAGGC CAAGCAT-3'"), "5'-TCCGAGTAGGCCAAGCAT-3'");
        // double space is not a typo-space
        assert_eq!(glue_split_runs("TCCGAGTAGGC  CAAGCAT"), "TCCGAGTAGGC  CAAGCAT");
    }

    #[test]
    fn mutagenesis_reverse_complement_guard() {
        let hit = |s: &str| self_pair_findings(&claims(s)).len();
        assert_eq!(hit(&format!("ALPHA forward {A} reverse {}", rc(A))), 1);
        for tag in ["N49A", "K123R", "S198A", "D614G", "quikchange", "site-directed", "point mutation", "mutant"] {
            assert_eq!(hit(&format!("ALPHA {tag} forward {A} reverse {}", rc(A))), 0, "{tag}");
        }
        // identical strings are never suppressed
        assert_eq!(hit(&format!("ALPHA N49A primer {A} {A}")), 1);
    }

    #[test]
    fn crispr_annealing_oligo_reverse_complement_guard() {
        let hit = |s: &str| self_pair_findings(&claims(s)).len();
        assert_eq!(hit(&format!("ALPHA forward {A} reverse {}", rc(A))), 1);
        for label in ["sgAsc", "sgcaspase1", "sg-Aim2", "sgCd36", "sgTlr2", "gRNA", "Cas9 target", "oligo top", "top strand bottom strand"] {
            assert_eq!(hit(&format!("{label} primer forward {A} reverse {}", rc(A))), 0, "{label}");
        }
        // same-strand identical primers are never suppressed
        assert_eq!(hit(&format!("sgAsc primer forward {A} reverse {A}")), 1);
        assert_eq!(hit(&format!("Foxp3 primer {A} {A}")), 1);
        assert_eq!(hit(&format!("TOP1 primer {A} {A}")), 1);
    }

    #[test]
    fn divergent_antisense_chip_guard() {
        let refr = format!(
            ">tx|1|||tx|RAD21|\n{}\n>ty|2|||ty|RAD21-AS1|\n{A}{}{rev}\n>tz|3|||tz|CD44|\n{}\n",
            "C".repeat(90),
            "G".repeat(40),
            "C".repeat(90),
            rev = rc(B)
        );
        let run = |chip: bool, label: &str| {
            let para = if chip { "<p>Binding was measured by ChIP.</p>" } else { "<p>Cells were grown.</p>" };
            let xml = format!("<article>{para}<table><tr><td>{label} {A} {B}</td></tr></table></article>");
            let cl = extract(&crate::stats_closure::parse(xml.as_bytes()).unwrap());
            assert!(!cl.is_empty());
            audit(&cl, refr.as_bytes()).unwrap().len()
        };
        assert_eq!(run(false, "RAD21"), 1);
        assert_eq!(run(true, "RAD21"), 0);
        // CD44 -> TNF is not a divergent antisense pair: still fires with ChIP
        let tnf = format!(">tz|3|||tz|CD44|\n{}\n>tw|4|||tw|TNF|\n{A}{}{}\n", "C".repeat(90), "G".repeat(40), rc(B));
        let xml = format!("<article><p>ChIP was done.</p><table><tr><td>CD44 {A} {B}</td></tr></table></article>");
        let cl = extract(&crate::stats_closure::parse(xml.as_bytes()).unwrap());
        assert_eq!(audit(&cl, tnf.as_bytes()).unwrap().len(), 1);
        let xml = format!("<article><p>chromatin immunoprecipitation done.</p><table><tr><td>RAD21 {A} {B}</td></tr></table></article>");
        assert!(extract(&crate::stats_closure::parse(xml.as_bytes()).unwrap())[0].article_mentions_chip);
    }


    fn art(tables: &[&[&[&str]]], paras: &[&str]) -> Article {
        Article {
            tables: tables
                .iter()
                .map(|t| t.iter().map(|r| r.iter().map(|c| c.to_string()).collect()).collect())
                .collect(),
            paragraphs: paras.iter().map(|s| s.to_string()).collect(),
        }
    }
    /// Mutate `s` at the given positions to a different base.
    fn mutate(s: &str, pos: &[usize]) -> String {
        s.bytes()
            .enumerate()
            .map(|(i, b)| if pos.contains(&i) { match b { b'A' => 'C', b'C' => 'T', b'G' => 'A', _ => 'G' } } else { b as char })
            .collect()
    }
    const SI: &str = "GCAGAAGTGCTACATCAAA";

    #[test]
    fn reagent_control_duplicate_rule() {
        let n = |a: &Article| control_duplicate_findings(a);
        // #9916: PBRM1 si-2 printed verbatim as the negative control.
        let a = art(&[&[&["PBRM1 si-2", SI], &["Negative Control", SI]]], &[]);
        let f = n(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].evidence["match_type"], "identical");
        assert_eq!(f[0].evidence["core"], SI);
        assert_eq!(f[0].evidence["gene"], "PBRM1");
        assert_eq!(f[0].evidence["control_label"], "Negative Control");
        // U, dTdT overhang and reverse complement normalize.
        let u = format!("{}UU", SI.replace('T', "U"));
        let a = art(&[&[&["si-AKT1", &rc(SI)], &["siNC", &u]]], &[]);
        let f = n(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].evidence["match_type"], "reverse_complement");
        let dt = format!("5'-{SI}dTdT-3'");
        assert_eq!(n(&art(&[&[&["sh-MYC", SI], &["shNC", &dt]]], &[])).len(), 1);
        for ctl in ["siCtrl", "siScr", "shNT", "control shRNA", "non-targeting", "NC-siRNA", "scrambled"] {
            assert_eq!(n(&art(&[&[&["si-AKT1", SI], &[ctl, SI]]], &[])).len(), 1, "{ctl}");
        }
        // Guards: control-ish experimental row, NC-1 vs NC-2, GFP, universal primers, other seq, short, low complexity.
        assert!(n(&art(&[&[&["Ctrl-GFP", SI], &["Negative Control", SI]]], &[])).is_empty());
        assert!(n(&art(&[&[&["NC-1", SI], &["NC-2", SI]]], &[])).is_empty());
        assert!(n(&art(&[&[&["si-GFP", SI], &["siNC", SI]]], &[])).is_empty());
        assert!(n(&art(&[&[&["PBRM1 si-2 M13 universal", SI], &["Negative Control", SI]]], &[])).is_empty());
        assert!(n(&art(&[&[&["PBRM1 si-2", SI], &["Negative Control", B]]], &[])).is_empty());
        assert!(n(&art(&[&[&["PBRM1 si-2", "GCAGAAGTGCTACATC"], &["Negative Control", "GCAGAAGTGCTACATC"]]], &[])).is_empty());
        let low = "ACACACACACACACACACA";
        assert!(n(&art(&[&[&["PBRM1 si-2", low], &["Negative Control", low]]], &[])).is_empty());
        // #9916 real Key Resources Table inline single-cell format.
        let krt = art(
            &[&[
                &["si targeting sequence: PBRM1 2# GGCATGGCCAAACCTAACA", "Tsingke", ""],
                &["si targeting sequence: Negative Control GGCATGGCCAAACCTAACA", "Tsingke", ""],
            ]],
            &[],
        );
        let kf = n(&krt);
        assert_eq!(kf.len(), 1);
        assert_eq!(kf[0].evidence["gene"], "PBRM1");
        // Prose listing control + gene siRNA in one sentence must not bleed labels.
        let prose = format!("Negative control siRNA (UUCUCCGAACGUGUC-ACGU), PBRM1 siRNA-1 ({SI}).");
        assert!(n(&art(&[&[&["PBRM1 si-1", SI]]], &[&prose])).is_empty());
        // Two genes sharing no control: no hit.
        assert!(n(&art(&[&[&["PBRM1 si-2", SI], &["ARID1A si-1", B]]], &[])).is_empty());
    }

    #[test]
    fn non_complementary_duplex_rule() {
        let d = |a: &Article| non_complementary_duplex_findings(a);
        let hdr: &[&str] = &["siRNA", "Sense (5'-3')", "Antisense (5'-3')"];
        // #9915: NC-siRNA with two METTL3-derived strands, 11/19 mismatches vs. reverse complement.
        let bad = mutate(&rc(SI), &[0, 2, 3, 5, 7, 9, 11, 12, 14, 16, 18]);
        let f = d(&art(&[&[hdr, &["NC-siRNA", SI, &bad]]], &[]));
        assert_eq!(f.len(), 1, "{f:?}");
        assert_eq!(f[0].evidence["core_a"], SI);
        assert!(f[0].evidence["revcomp_mm"].as_u64().unwrap() >= 6);
        // Explicit sense:/antisense: markers in prose.
        let p = format!("siRNA NC sense: {SI} antisense: {bad}");
        assert_eq!(d(&art(&[], &[&p])).len(), 1);
        // #9915 real two-row continuation siRNA table with Unicode hyphens (ALYREF valid, NC-siRNA non-complementary).
        let two_row = art(
            &[&[
                &["ALYREF siRNA", "5′-GGAACUCUUUGCUGAAUUUTT-3′"],
                &["", "5′- AAAUUCAGCAAAGAGUUCCTT-3′"],
                &["NC\u{2010}siRNA", "5′\u{2010}UAUCACAACAGAUCCACUGTT\u{2010}3′"],
                &["", "5′\u{2010}CUAAGGAACAACAGAGCAATT\u{2010}3′"],
            ]],
            &[],
        );
        let tf = d(&two_row);
        assert_eq!(tf.len(), 1, "{tf:?}");
        assert!(tf[0].evidence["label"].as_str().unwrap().contains("NC-siRNA"));
        // Proper duplexes: plain, with 2-nt overhangs, mismatch-engineered, shifted.
        let good = rc(SI);
        assert!(d(&art(&[&[hdr, &["si-X", SI, &good]]], &[])).is_empty());
        let (o1, o2) = (format!("{SI}TT"), format!("{good}TT"));
        assert!(d(&art(&[&[hdr, &["si-X", &o1, &o2]]], &[])).is_empty());
        let (u1, u2) = (format!("{SI}dTdT"), format!("{good}dTdT"));
        assert!(d(&art(&[&[hdr, &["si-X", &u1, &u2]]], &[])).is_empty());
        let wobble = mutate(&good, &[3, 9]);
        assert!(d(&art(&[&[hdr, &["si-X", SI, &wobble]]], &[])).is_empty());
        let shifted = format!("AG{}", &good[..17]);
        assert!(d(&art(&[&[hdr, &["si-X", SI, &shifted]]], &[])).is_empty());
        // 3'->5' notation of the antisense strand is a convention, not a defect.
        let rev: String = good.chars().rev().collect();
        assert!(d(&art(&[&[hdr, &["si-X", SI, &rev]]], &[])).is_empty());
        assert!(d(&art(&[&[hdr, &["si-X", SI, &comp(&rev)]]], &[])).is_empty());
        // Identical strand printed twice is left to identical_fwd_rev_primer.
        assert!(d(&art(&[&[hdr, &["si-X", SI, SI]]], &[])).is_empty());
        // PCR primer pairs, side-by-side distinct siRNAs, shRNA hairpins, no siRNA context.
        let ph: &[&str] = &["Gene", "Forward primer", "Reverse primer"];
        assert!(d(&art(&[&[ph, &["GAPDH", SI, B]]], &[])).is_empty());
        let sh: &[&str] = &["siRNA", "siRNA-1", "siRNA-2"];
        assert!(d(&art(&[&[sh, &["METTL3", SI, B]]], &[])).is_empty());
        let nh: &[&str] = &["siRNA", "#1", "#2"];
        assert!(d(&art(&[&[nh, &["METTL3", SI, B]]], &[])).is_empty());
        let fr: &[&str] = &["Name", "Forward", "Reverse"];
        assert!(d(&art(&[&[fr, &["Gene", SI, B]]], &[])).is_empty());
        let long = format!("{SI}CTCGAGAAAAAGCTT");
        assert!(d(&art(&[&[hdr, &["sh-X", &long, B]]], &[])).is_empty());
    }

    #[test]
    fn track4w_chip_underscore_rna_duplex_product_size_and_acronym_guards() {
        // 231271: ChIP_qPCR suppressed as genomic context
        let chip_u = format!("<article><table><tr><td>ChIP_qPCR GAPDH</td><td>{A}</td><td>{B}</td></tr></table></article>");
        assert!(extract(&crate::stats_closure::parse(chip_u.as_bytes()).unwrap()).is_empty());

        // 232234: RNA (U) reverse-complement duplex labeled Forward/Reverse suppressed
        let rna_a = "ACUGGACUUAACGUACGAU";
        let rna_rc = "AUCGUACGUUAAGUCCAGU";
        let xml_rna = format!(
            "<article><table><tr><th>Name</th><th>Forward</th><th>Reverse</th></tr><tr><td>NC</td><td>{rna_a}</td><td>{rna_rc}</td></tr></table></article>"
        );
        let c = extract(&crate::stats_closure::parse(xml_rna.as_bytes()).unwrap());
        assert!(self_pair_findings(&c).is_empty());

        // 232939: Table with Product size (bp) suppressed for non_complementary_sirna_duplex
        let xml_ps = format!(
            "<article><table><tr><th>siRNA/Gene</th><th>Sense</th><th>Antisense</th><th>Product size (bp)</th></tr><tr><td>si-X</td><td>{A}</td><td>{B}</td><td>142</td></tr></table></article>"
        );
        assert!(non_complementary_duplex_findings(&crate::stats_closure::parse(xml_ps.as_bytes()).unwrap()).is_empty());

        // 231838 & 233458: "(TF)" after transcription factor and "SRY (sex determining region Y)-box 9" skipped
        let s1 = "Primers for transcription factor (TF) SOX9:";
        let tf_pos = s1.find("TF").unwrap();
        assert!(is_misparsed_symbol(s1, tf_pos, tf_pos + 2));
        let s2 = "Sox9 | SRY (sex determining region Y)-box 9";
        let sry_pos = s2.find("SRY").unwrap();
        assert!(is_misparsed_symbol(s2, sry_pos, sry_pos + 3));
    }

    #[test]
    fn track4y_pkd1_alias_ecad_and_prose_boundary_guards() {
        // 244147: PKD1 <-> PRKD1 alias
        assert!(is_alias_pair("PKD1", "PRKD1"));
        assert!(is_alias_pair("PRKD1", "PKD1"));

        // 242511: E-CAD / N-CAD / P-CAD must not strip prefix to claim CAD; VE-CAD keeps its full hyphenated label
        let label = |s: &str| claims(&format!("{s} {A} {B}")).first().map(|c| c.label.clone());
        assert_eq!(label("E-CAD"), None);
        assert_eq!(label("N-CAD"), None);
        assert_eq!(label("P-CAD"), None);
        assert_eq!(label("VE-CAD").as_deref(), Some("VE-CAD"));
        assert_eq!(label("CAD").as_deref(), Some("CAD"));

        // 245703: prose pairing must not cross `), siDu2 (` between two duplexes
        let p_cross = format!(
            "<article><p>siDu1 (antisense {A}TT), siDu2 (sense {B}TT)</p></article>"
        );
        assert!(
            non_complementary_duplex_findings(
                &crate::stats_closure::parse(p_cross.as_bytes()).unwrap()
            )
            .is_empty()
        );

        // 245798: prose primer pair must not skip a 16-nt reverse primer and bridge into next sentence
        let short_rev = "GGCTGGCTGCTGGAAG"; // 16 nt
        let p_sent = format!(
            "<article><p>PCR used forward primer {A} and reverse primer {short_rev}. Next, forward primer {A} was re-used.</p></article>"
        );
        let c_sent = extract(&crate::stats_closure::parse(p_sent.as_bytes()).unwrap());
        assert!(self_pair_findings(&c_sent).is_empty());
    }

    #[test]
    fn real_xml() {
        let p = crate::fixture("PMC8186082/PMC8186082.1.xml");
        if p.exists() {
            let a = crate::stats_closure::parse(&std::fs::read(p).unwrap()).unwrap();
            assert!(
                extract(&a)
                    .iter()
                    .any(|c| c.label == "ATF3" && c.kind == Kind::PrimerPair)
            )
        }
    }
}
