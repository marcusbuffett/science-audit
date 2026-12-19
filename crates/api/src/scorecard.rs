use crate::{ApiError, AppState, RawJson, cache::get_or_load_swr, json_response_cached};
use axum::extract::State;
use bytes::Bytes;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sqlx::FromRow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Duration;

const CACHE_SCORECARD_HEADER: &str = "public, max-age=120, s-maxage=300, stale-while-revalidate=3600";

const TIER_OPEN: usize = 0;
const TIER_MS: usize = 1;
const TIER_TABLES: usize = 2;

const MOD_IMAGE: usize = 0;
const MOD_SD: usize = 1;
const MOD_TEXT: usize = 2;

const MIN_RULE_DECIDED: i64 = 10;

#[derive(Deserialize)]
struct CorpusBucket {
    journal: String,
    corpus_source: String,
    scanned: i64,
    with_workbooks: i64,
}

#[derive(Deserialize)]
struct RuleBucket {
    journal: String,
    scanner_name: String,
    total_hits: i64,
    decided_hits: i64,
    confirmed_hits: i64,
    random_decided_hits: i64,
    random_confirmed_hits: i64,
}

#[derive(Deserialize)]
struct NoticeBucket {
    p_journal: String,
    g_journal: String,
    venue_tier: String,
    is_unbiased: bool,
    confirmed_papers: i64,
    confirmed_findings: i64,
    outcome_changing_findings: i64,
    retracted_papers: i64,
    corrected_papers: i64,
    eoc_papers: i64,
    any_notice_papers: i64,
    notice_checked_papers: i64,
}

#[derive(Deserialize)]
struct AliasRow {
    raw_journal: String,
    canonical_journal: String,
    venue_tier: Option<String>,
}

#[derive(FromRow)]
struct RawScorecard {
    #[sqlx(json)]
    corpus_buckets: Vec<CorpusBucket>,
    #[sqlx(json)]
    rule_buckets: Vec<RuleBucket>,
    #[sqlx(json)]
    notice_buckets: Vec<NoticeBucket>,
    #[sqlx(json)]
    alias_rows: Vec<AliasRow>,
}

fn classify_access_tier(corpus_source: &str) -> usize {
    match corpus_source {
        "pmc_oa" | "blast_radius_pmc" => TIER_OPEN,
        "nih_author_manuscript" => TIER_MS,
        _ => TIER_TABLES,
    }
}

fn classify_rule_modality(scanner_name: &str) -> usize {
    let s = scanner_name.to_ascii_lowercase();
    if s.contains("sift")
        || s.contains("visual")
        || s.contains("blot")
        || s.contains("facs")
        || s.contains("dapi")
        || s.contains("mirror")
        || s.contains("scale_bar")
        || s.contains("sub_band")
        || s.contains("vertical_splice")
        || s.contains("dots_clone")
    {
        return MOD_IMAGE;
    }
    if s.starts_with("batch_v6/")
        || s.starts_with("batch_v8/")
        || s.starts_with("batch_v9/")
        || s.starts_with("batch_v10/")
        || s.contains("duplicate_column")
        || s.contains("seeded_stream")
        || s.contains("trace_clone")
        || s.contains("multiplicative_offset")
        || s.contains("additive_offset")
        || s.contains("midpoint")
        || s.contains("replicate_formula")
        || s.contains("live_rand")
        || s.contains("workbook_formula")
        || s.contains("shared_formula")
        || s.contains("fractional_tail")
    {
        return MOD_SD;
    }
    MOD_TEXT
}

fn curated_journal_name(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "plos one" | "plos one." => Some("PLOS ONE"),
        "plos biol" | "plos biology" => Some("PLOS Biology"),
        "plos genet" | "plos genetics" => Some("PLOS Genetics"),
        "plos pathog" | "plos pathogens" => Some("PLOS Pathogens"),
        "plos med" | "plos medicine" => Some("PLOS Medicine"),
        "plos comput biol" | "plos computational biology" => Some("PLOS Computational Biology"),
        "plos negl trop dis" | "plos neglected tropical diseases" => {
            Some("PLOS Neglected Tropical Diseases")
        }
        "plos glob public health" | "plos global public health" => {
            Some("PLOS Global Public Health")
        }
        "nat commun" | "nature communications" => Some("Nature Communications"),
        "nat med" | "nature medicine" => Some("Nature Medicine"),
        "nat genet" | "nature genetics" => Some("Nature Genetics"),
        "nat cell biol" | "nature cell biology" => Some("Nature Cell Biology"),
        "nat biotechnol" | "nature biotechnology" => Some("Nature Biotechnology"),
        "nat energy" | "nature energy" => Some("Nature Energy"),
        "nat mater" | "nature materials" => Some("Nature Materials"),
        "nat immunol" | "nature immunology" => Some("Nature Immunology"),
        "nat neurosci" | "nature neuroscience" => Some("Nature Neuroscience"),
        "nat methods" | "nature methods" => Some("Nature Methods"),
        "nat microbiol" | "nature microbiology" => Some("Nature Microbiology"),
        "nat metab" | "nature metabolism" => Some("Nature Metabolism"),
        "nat chem biol" | "nature chemical biology" => Some("Nature Chemical Biology"),
        "nat struct mol biol" | "nature structural & molecular biology" => {
            Some("Nature Structural & Molecular Biology")
        }
        "nat biomed eng" | "nature biomedical engineering" => {
            Some("Nature Biomedical Engineering")
        }
        "nat nanotechnol" | "nature nanotechnology" => Some("Nature Nanotechnology"),
        "nat cancer" | "nature cancer" => Some("Nature Cancer"),
        "nat aging" | "nature aging" => Some("Nature Aging"),
        "nat protoc" | "nature protocols" => Some("Nature Protocols"),
        "nat catal" | "nature catalysis" => Some("Nature Catalysis"),
        "nat chem" | "nature chemistry" => Some("Nature Chemistry"),
        "nat phys" | "nature physics" => Some("Nature Physics"),
        "nat photonics" | "nature photonics" => Some("Nature Photonics"),
        "nat plants" | "nature plants" => Some("Nature Plants"),
        "nat ecol evol" | "nature ecology & evolution" => Some("Nature Ecology & Evolution"),
        "nat hum behav" | "nature human behaviour" => Some("Nature Human Behaviour"),
        "nat mach intell" | "nature machine intelligence" => Some("Nature Machine Intelligence"),
        "nat rev cancer" | "nature reviews cancer" => Some("Nature Reviews Cancer"),
        "nat rev immunol" | "nature reviews immunology" => Some("Nature Reviews Immunology"),
        "nat rev mol cell biol" | "nature reviews molecular cell biology" => {
            Some("Nature Reviews Molecular Cell Biology")
        }
        "nature" => Some("Nature"),
        "science" => Some("Science"),
        "sci adv" | "science advances" => Some("Science Advances"),
        "sci transl med" | "science translational medicine" => {
            Some("Science Translational Medicine")
        }
        "sci signal" | "science signaling" => Some("Science Signaling"),
        "sci immunol" | "science immunology" => Some("Science Immunology"),
        "cell" => Some("Cell"),
        "cell rep" | "cell reports" => Some("Cell Reports"),
        "cell rep med" | "cell reports medicine" => Some("Cell Reports Medicine"),
        "cell metab" | "cell metabolism" => Some("Cell Metabolism"),
        "cell stem cell" => Some("Cell Stem Cell"),
        "cell host microbe" | "cell host & microbe" => Some("Cell Host & Microbe"),
        "cancer cell" => Some("Cancer Cell"),
        "mol cell" | "molecular cell" => Some("Molecular Cell"),
        "dev cell" | "developmental cell" => Some("Developmental Cell"),
        "immunity" => Some("Immunity"),
        "neuron" => Some("Neuron"),
        "iscience" => Some("iScience"),
        "cell death dis" | "cell death & disease" | "cell death and disease" => {
            Some("Cell Death & Disease")
        }
        "cell death discov" | "cell death discovery" => Some("Cell Death Discovery"),
        "cell death differ" | "cell death & differentiation" | "cell death and differentiation" => {
            Some("Cell Death & Differentiation")
        }
        "commun biol" | "communications biology" => Some("Communications Biology"),
        "commun med (lond)" | "communications medicine" => Some("Communications Medicine"),
        "sci rep" | "scientific reports" => Some("Scientific Reports"),
        "proc natl acad sci u s a"
        | "pnas"
        | "proceedings of the national academy of sciences"
        | "proceedings of the national academy of sciences of the united states of america" => {
            Some("PNAS")
        }
        "n engl j med" | "nejm" | "new england journal of medicine" | "the new england journal of medicine" => {
            Some("New England Journal of Medicine")
        }
        "lancet" | "the lancet" => Some("The Lancet"),
        "lancet oncol" | "the lancet oncology" | "lancet oncology" => Some("The Lancet Oncology"),
        "lancet infect dis" | "the lancet infectious diseases" | "lancet infectious diseases" => {
            Some("The Lancet Infectious Diseases")
        }
        "jama" => Some("JAMA"),
        "bmj" | "the bmj" => Some("BMJ"),
        "elife" => Some("eLife"),
        "peerj" => Some("PeerJ"),
        "adv sci (weinh)" | "advanced science" => Some("Advanced Science"),
        "adv mater" | "advanced materials" => Some("Advanced Materials"),
        "j exp clin cancer res" | "journal of experimental & clinical cancer research" => {
            Some("Journal of Experimental & Clinical Cancer Research")
        }
        "j exp med" | "journal of experimental medicine" | "the journal of experimental medicine" => {
            Some("Journal of Experimental Medicine")
        }
        "j clin invest" | "journal of clinical investigation" | "the journal of clinical investigation" => {
            Some("Journal of Clinical Investigation")
        }
        "j cell biol" | "journal of cell biology" | "the journal of cell biology" => {
            Some("Journal of Cell Biology")
        }
        "mol cancer" | "molecular cancer" => Some("Molecular Cancer"),
        "mol psychiatry" | "molecular psychiatry" => Some("Molecular Psychiatry"),
        "mol ther" | "molecular therapy" => Some("Molecular Therapy"),
        "redox biol" | "redox biology" => Some("Redox Biology"),
        "crit care" | "critical care" | "critical care (london, england)" => Some("Critical Care"),
        "nucleic acids res" | "nucleic acids research" => Some("Nucleic Acids Research"),
        "front oncol" | "frontiers in oncology" => Some("Frontiers in Oncology"),
        "front immunol" | "frontiers in immunology" => Some("Frontiers in Immunology"),
        "front cell dev biol" | "frontiers in cell and developmental biology" => {
            Some("Frontiers in Cell and Developmental Biology")
        }
        "front pharmacol" | "frontiers in pharmacology" => Some("Frontiers in Pharmacology"),
        "front microbiol" | "frontiers in microbiology" => Some("Frontiers in Microbiology"),
        "br j cancer" | "british journal of cancer" => Some("British Journal of Cancer"),
        "bmc cancer" => Some("BMC Cancer"),
        "bmc med" | "bmc medicine" => Some("BMC Medicine"),
        "bmc biol" | "bmc biology" => Some("BMC Biology"),
        "bmc genomics" => Some("BMC Genomics"),
        "bmc med imaging" | "bmc medical imaging" => Some("BMC Medical Imaging"),
        "genome biol" | "genome biology" => Some("Genome Biology"),
        "genome res" | "genome research" => Some("Genome Research"),
        "alzheimers dement" | "alzheimer's & dementia" => Some("Alzheimer's & Dementia"),
        "signal transduct target ther" | "signal transduction and targeted therapy" => {
            Some("Signal Transduction and Targeted Therapy")
        }
        "quant imaging med surg" | "quantitative imaging in medicine and surgery" => {
            Some("Quantitative Imaging in Medicine and Surgery")
        }
        "npj digit med" | "npj digital medicine" => Some("npj Digital Medicine"),
        "theranostics" => Some("Theranostics"),
        "oncotarget" => Some("Oncotarget"),
        "oncogene" => Some("Oncogene"),
        "cancer res" | "cancer research" => Some("Cancer Research"),
        "clin cancer res" | "clinical cancer research" => Some("Clinical Cancer Research"),
        "embo j" | "the embo journal" | "embo journal" => Some("The EMBO Journal"),
        "embo rep" | "embo reports" => Some("EMBO Reports"),
        "embo mol med" | "embo molecular medicine" => Some("EMBO Molecular Medicine"),
        "autophagy" => Some("Autophagy"),
        "aging (albany ny)" | "aging" => Some("Aging"),
        "diabetes care" => Some("Diabetes Care"),
        "circulation" => Some("Circulation"),
        "blood" => Some("Blood"),
        "gastroenterology" => Some("Gastroenterology"),
        "hepatology" => Some("Hepatology"),
        "gut" => Some("Gut"),
        "brain" => Some("Brain"),
        "int j mol sci" | "international journal of molecular sciences" => {
            Some("International Journal of Molecular Sciences")
        }
        "cancers (basel)" | "cancers" => Some("Cancers"),
        _ => None,
    }
}

fn known_venue_tier(canonical: &str) -> Option<&'static str> {
    match canonical {
        "Nature"
        | "Science"
        | "Cell"
        | "New England Journal of Medicine"
        | "The Lancet"
        | "The Lancet Oncology"
        | "The Lancet Infectious Diseases"
        | "JAMA"
        | "BMJ"
        | "Nature Medicine"
        | "Nature Genetics"
        | "Nature Biotechnology"
        | "Nature Cell Biology"
        | "Nature Immunology"
        | "Nature Neuroscience"
        | "Nature Methods"
        | "Nature Microbiology"
        | "Nature Metabolism"
        | "Nature Materials"
        | "Nature Energy"
        | "Nature Chemical Biology"
        | "Nature Structural & Molecular Biology"
        | "Nature Biomedical Engineering"
        | "Nature Nanotechnology"
        | "Nature Cancer"
        | "Nature Aging"
        | "Cancer Cell"
        | "Cell Metabolism"
        | "Cell Stem Cell"
        | "Molecular Cell"
        | "Immunity"
        | "Neuron"
        | "Science Translational Medicine"
        | "Circulation"
        | "Gastroenterology"
        | "Hepatology"
        | "Gut"
        | "Blood" => Some("flagship"),
        "Nature Communications"
        | "Science Advances"
        | "PNAS"
        | "eLife"
        | "PLOS Biology"
        | "PLOS Medicine"
        | "PLOS Genetics"
        | "PLOS Pathogens"
        | "Communications Biology"
        | "Cell Reports"
        | "Cell Reports Medicine"
        | "Cell Death & Disease"
        | "Cell Death & Differentiation"
        | "Journal of Experimental Medicine"
        | "Journal of Clinical Investigation"
        | "Journal of Cell Biology"
        | "Nucleic Acids Research"
        | "Genome Biology"
        | "Genome Research"
        | "Molecular Cancer"
        | "Molecular Psychiatry"
        | "Advanced Science"
        | "Advanced Materials"
        | "Theranostics"
        | "The EMBO Journal"
        | "EMBO Molecular Medicine"
        | "EMBO Reports"
        | "British Journal of Cancer"
        | "Cancer Research"
        | "Clinical Cancer Research"
        | "Oncogene"
        | "Signal Transduction and Targeted Therapy"
        | "Alzheimer's & Dementia"
        | "Diabetes Care"
        | "Brain"
        | "BMC Medicine"
        | "Critical Care"
        | "npj Digital Medicine" => Some("leading_specialty"),
        _ => None,
    }
}

fn tier_rank(tier: &str) -> u8 {
    match tier {
        "flagship" => 3,
        "leading_specialty" => 2,
        _ => 1,
    }
}

fn canonicalize_journal(raw: &str, db_aliases: &HashMap<String, String>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(name) = curated_journal_name(trimmed) {
        return name.to_owned();
    }
    let key = trimmed.to_ascii_lowercase();
    if let Some(mapped) = db_aliases.get(&key) {
        if let Some(name) = curated_journal_name(mapped) {
            return name.to_owned();
        }
        return mapped.clone();
    }
    trimmed.to_owned()
}

/// 95% Poisson confidence interval for Observed / Expected (SMR), using Byar's approximation.
pub fn poisson_oe_ci(observed: i64, expected: f64) -> (Option<f64>, Option<f64>) {
    if expected <= 0.0 || observed < 0 {
        return (None, None);
    }
    let z = 1.959_963_984_54_f64;
    let low = if observed == 0 {
        0.0
    } else {
        let o = observed as f64;
        let term = 1.0 - 1.0 / (9.0 * o) - z / (3.0 * o.sqrt());
        (o * term.max(0.0).powi(3)) / expected
    };
    let high = if observed == 0 {
        3.688_879_454_11 / expected
    } else {
        let o1 = (observed + 1) as f64;
        let term = 1.0 - 1.0 / (9.0 * o1) + z / (3.0 * o1.sqrt());
        (o1 * term.powi(3)) / expected
    };
    (Some(round3(low)), Some(round3(high)))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Serialize)]
pub struct ScorecardSummary {
    pub total_audited_papers: i64,
    pub total_open_full_papers: i64,
    pub total_manuscript_pdf_papers: i64,
    pub total_tables_only_papers: i64,
    pub total_with_workbooks_papers: i64,
    pub open_share_pct: f64,
    pub active_rules_count: usize,
    pub total_active_hits: i64,
    pub total_decided_hits: i64,
    pub total_confirmed_hits: i64,
    pub overall_rule_precision_pct: f64,
    pub queue_audited_pct: f64,
    pub random_sample_decided_hits: i64,
    pub random_sample_confirmed_hits: i64,
    pub unbiased_confirmed_papers: i64,
    pub targeted_confirmed_papers: i64,
    pub total_confirmed_papers: i64,
    pub total_confirmed_findings: i64,
    pub total_retracted_papers: i64,
    pub total_corrected_papers: i64,
    pub total_eoc_papers: i64,
    pub total_any_notice_papers: i64,
    pub total_notice_checked_papers: i64,
    pub total_journals: usize,
    pub journals_shown: usize,
}

#[derive(Serialize)]
pub struct RuleStandardizedMetrics {
    pub total_hits: i64,
    pub decided_hits: i64,
    pub queue_audited_pct: f64,
    pub confirmed_hits: i64,
    pub expected_hits: f64,
    pub precision_pct: Option<f64>,
    pub expected_precision_pct: Option<f64>,
    pub observed_expected_ratio: Option<f64>,
    pub oe_ci_low: Option<f64>,
    pub oe_ci_high: Option<f64>,
    pub low_sample: bool,
}

#[derive(Serialize)]
pub struct JournalScorecardRow {
    pub journal: String,
    pub venue_tier: String,
    pub filter_journal: Option<String>,
    pub audited_papers: i64,
    pub open_full_papers: i64,
    pub manuscript_pdf_papers: i64,
    pub tables_only_papers: i64,
    pub with_workbooks_papers: i64,
    pub open_share_pct: f64,
    pub rules_audited: usize,
    pub random_decided_hits: i64,
    pub random_confirmed_hits: i64,
    pub unbiased_confirmed_papers: i64,
    pub targeted_confirmed_papers: i64,
    pub total_confirmed_papers: i64,
    pub total_confirmed_findings: i64,
    pub outcome_changing_findings: i64,
    pub retracted_papers: i64,
    pub corrected_papers: i64,
    pub eoc_papers: i64,
    pub any_notice_papers: i64,
    pub notice_checked_papers: i64,
    pub overall: RuleStandardizedMetrics,
    pub image: RuleStandardizedMetrics,
    pub source_data: RuleStandardizedMetrics,
    pub text_stats: RuleStandardizedMetrics,
}

#[derive(Serialize)]
pub struct ScorecardResponse {
    pub generated_at: String,
    pub summary: ScorecardSummary,
    pub journals: Vec<JournalScorecardRow>,
}

#[derive(Default)]
struct ModAccum {
    total_hits: i64,
    decided_hits: i64,
    confirmed_hits: i64,
    expected_hits: f64,
}

#[derive(Default)]
struct JournalAccum {
    display_name: String,
    venue_tier: String,
    tier_votes: HashMap<String, i64>,
    filter_counts: HashMap<String, i64>,
    scanned: [i64; 3],
    with_workbooks: i64,
    rules_audited: HashSet<String>,
    random_decided_hits: i64,
    random_confirmed_hits: i64,
    mods: [ModAccum; 3],
    unbiased_confirmed_papers: i64,
    targeted_confirmed_papers: i64,
    total_confirmed_papers: i64,
    total_confirmed_findings: i64,
    outcome_changing_findings: i64,
    retracted_papers: i64,
    corrected_papers: i64,
    eoc_papers: i64,
    any_notice_papers: i64,
    notice_checked_papers: i64,
}

fn finalize_rule_metrics(m: &ModAccum) -> RuleStandardizedMetrics {
    let q_pct = if m.total_hits > 0 {
        round2((100.0 * m.decided_hits as f64 / m.total_hits as f64).min(100.0))
    } else {
        0.0
    };
    let precision_pct = if m.decided_hits > 0 {
        Some(round2((100.0 * m.confirmed_hits as f64 / m.decided_hits as f64).min(100.0)))
    } else {
        None
    };
    let expected_precision_pct = if m.decided_hits > 0 {
        Some(round2((100.0 * m.expected_hits / m.decided_hits as f64).min(100.0)))
    } else {
        None
    };
    let oe = if m.expected_hits > 0.0 {
        Some(round2(m.confirmed_hits as f64 / m.expected_hits))
    } else {
        None
    };
    let (oe_ci_low, oe_ci_high) = poisson_oe_ci(m.confirmed_hits, m.expected_hits);
    let low_sample = m.decided_hits < 25 || m.expected_hits < 3.0;

    RuleStandardizedMetrics {
        total_hits: m.total_hits,
        decided_hits: m.decided_hits,
        queue_audited_pct: q_pct,
        confirmed_hits: m.confirmed_hits,
        expected_hits: round2(m.expected_hits),
        precision_pct,
        expected_precision_pct,
        observed_expected_ratio: oe,
        oe_ci_low,
        oe_ci_high,
        low_sample,
    }
}

fn build_scorecard(raw: RawScorecard) -> ScorecardResponse {
    // 1. Dynamic alias lookup from papers <-> grade_s_candidates.
    let mut db_aliases: HashMap<String, String> = HashMap::new();
    let mut db_tiers: HashMap<String, String> = HashMap::new();
    for a in &raw.alias_rows {
        let raw_key = a.raw_journal.trim().to_ascii_lowercase();
        let mapped = curated_journal_name(&a.canonical_journal)
            .map(str::to_owned)
            .unwrap_or_else(|| a.canonical_journal.trim().to_owned());
        if !raw_key.is_empty() && !mapped.is_empty() {
            db_aliases.insert(raw_key, mapped.clone());
            if let Some(ref vt) = a.venue_tier {
                db_tiers
                    .entry(mapped.to_ascii_lowercase())
                    .or_insert_with(|| vt.clone());
            }
        }
    }

    // 2. Compute global corpus confirmation rate p_s for every exact active scanner rule.
    let mut rule_decided: HashMap<String, i64> = HashMap::new();
    let mut rule_confirmed: HashMap<String, i64> = HashMap::new();
    for r in &raw.rule_buckets {
        *rule_decided.entry(r.scanner_name.clone()).or_insert(0) += r.decided_hits;
        *rule_confirmed.entry(r.scanner_name.clone()).or_insert(0) += r.confirmed_hits;
    }

    let mut rule_precision: HashMap<String, f64> = HashMap::new();
    for (rule, &dec) in &rule_decided {
        let conf = *rule_confirmed.get(rule).unwrap_or(&0);
        if dec >= MIN_RULE_DECIDED && conf > 0 {
            rule_precision.insert(rule.clone(), conf as f64 / dec as f64);
        }
    }

    fn get_or_insert<'a>(
        map: &'a mut BTreeMap<String, JournalAccum>,
        canon: &str,
    ) -> &'a mut JournalAccum {
        let key = canon.to_ascii_lowercase();
        map.entry(key).or_insert_with(|| JournalAccum {
            display_name: canon.to_owned(),
            venue_tier: known_venue_tier(canon)
                .map(str::to_owned)
                .unwrap_or_else(|| "standard".into()),
            ..Default::default()
        })
    }

    let mut by_journal: BTreeMap<String, JournalAccum> = BTreeMap::new();
    let mut tier_audited = [0_i64; 3];
    let mut total_with_workbooks = 0_i64;

    // 3. Unbiased corpus counts.
    for row in raw.corpus_buckets {
        let tier = classify_access_tier(&row.corpus_source);
        tier_audited[tier] += row.scanned;
        total_with_workbooks += row.with_workbooks;

        let canon = canonicalize_journal(&row.journal, &db_aliases);
        if canon.is_empty() {
            continue;
        }
        let acc = get_or_insert(&mut by_journal, &canon);
        acc.scanned[tier] += row.scanned;
        acc.with_workbooks += row.with_workbooks;
    }

    // 4. Exact per-rule standardized expected hits per journal & modality.
    let mut total_active_hits = 0_i64;
    let mut total_decided_hits = 0_i64;
    let mut total_confirmed_hits = 0_i64;
    let mut total_random_decided = 0_i64;
    let mut total_random_confirmed = 0_i64;

    for row in raw.rule_buckets {
        let Some(&p_s) = rule_precision.get(&row.scanner_name) else {
            continue;
        };
        total_active_hits += row.total_hits;
        total_decided_hits += row.decided_hits;
        total_confirmed_hits += row.confirmed_hits;
        total_random_decided += row.random_decided_hits;
        total_random_confirmed += row.random_confirmed_hits;

        let canon = canonicalize_journal(&row.journal, &db_aliases);
        if canon.is_empty() {
            continue;
        }
        let m = classify_rule_modality(&row.scanner_name);
        let acc = get_or_insert(&mut by_journal, &canon);
        if row.decided_hits > 0 {
            acc.rules_audited.insert(row.scanner_name);
        }
        acc.random_decided_hits += row.random_decided_hits;
        acc.random_confirmed_hits += row.random_confirmed_hits;
        let bucket = &mut acc.mods[m];
        bucket.total_hits += row.total_hits;
        bucket.decided_hits += row.decided_hits;
        bucket.confirmed_hits += row.confirmed_hits;
        bucket.expected_hits += row.decided_hits as f64 * p_s;
    }

    // 5. Distinct paper counts, targeted counts, and editorial notices.
    let mut unbiased_confirmed_papers = 0_i64;
    let mut targeted_confirmed_papers = 0_i64;
    let mut total_confirmed_findings = 0_i64;
    let mut total_retracted = 0_i64;
    let mut total_corrected = 0_i64;
    let mut total_eoc = 0_i64;
    let mut total_any_notice = 0_i64;
    let mut total_notice_checked = 0_i64;

    for row in raw.notice_buckets {
        if row.is_unbiased {
            unbiased_confirmed_papers += row.confirmed_papers;
        } else {
            targeted_confirmed_papers += row.confirmed_papers;
        }
        total_confirmed_findings += row.confirmed_findings;
        total_retracted += row.retracted_papers;
        total_corrected += row.corrected_papers;
        total_eoc += row.eoc_papers;
        total_any_notice += row.any_notice_papers;
        total_notice_checked += row.notice_checked_papers;

        let source_name = if !row.p_journal.is_empty() {
            &row.p_journal
        } else {
            &row.g_journal
        };
        let canon = canonicalize_journal(source_name, &db_aliases);
        if canon.is_empty() {
            continue;
        }
        let acc = get_or_insert(&mut by_journal, &canon);
        if known_venue_tier(&acc.display_name).is_none() {
            *acc.tier_votes.entry(row.venue_tier.clone()).or_insert(0) += row.confirmed_papers;
        }
        if !row.p_journal.is_empty() {
            *acc.filter_counts.entry(row.p_journal).or_insert(0) += row.confirmed_papers;
        }
        if row.is_unbiased {
            acc.unbiased_confirmed_papers += row.confirmed_papers;
        } else {
            acc.targeted_confirmed_papers += row.confirmed_papers;
        }
        acc.total_confirmed_papers += row.confirmed_papers;
        acc.total_confirmed_findings += row.confirmed_findings;
        acc.outcome_changing_findings += row.outcome_changing_findings;
        acc.retracted_papers += row.retracted_papers;
        acc.corrected_papers += row.corrected_papers;
        acc.eoc_papers += row.eoc_papers;
        acc.any_notice_papers += row.any_notice_papers;
        acc.notice_checked_papers += row.notice_checked_papers;
    }

    for (k, acc) in &mut by_journal {
        if known_venue_tier(&acc.display_name).is_none() {
            if let Some((best_tier, _)) = acc
                .tier_votes
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| tier_rank(b.0).cmp(&tier_rank(a.0))))
            {
                acc.venue_tier = best_tier.clone();
            } else if let Some(vt) = db_tiers.get(k) {
                acc.venue_tier = vt.clone();
            }
        }
    }

    let total_journals = by_journal.len();
    let mut rows: Vec<JournalScorecardRow> = by_journal
        .into_values()
        .filter_map(|acc| {
            let audited = acc.scanned[0] + acc.scanned[1] + acc.scanned[2];
            if audited <= 0 {
                return None;
            }
            let overall_acc = ModAccum {
                total_hits: acc.mods.iter().map(|m| m.total_hits).sum(),
                decided_hits: acc.mods.iter().map(|m| m.decided_hits).sum(),
                confirmed_hits: acc.mods.iter().map(|m| m.confirmed_hits).sum(),
                expected_hits: acc.mods.iter().map(|m| m.expected_hits).sum(),
            };
            if overall_acc.decided_hits < 10
                && acc.total_confirmed_papers < 3
                && acc.venue_tier != "flagship"
            {
                return None;
            }
            let overall = finalize_rule_metrics(&overall_acc);
            let image = finalize_rule_metrics(&acc.mods[MOD_IMAGE]);
            let source_data = finalize_rule_metrics(&acc.mods[MOD_SD]);
            let text_stats = finalize_rule_metrics(&acc.mods[MOD_TEXT]);

            let filter_journal = acc
                .filter_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(name, _)| name);

            Some(JournalScorecardRow {
                journal: acc.display_name,
                venue_tier: acc.venue_tier,
                filter_journal,
                audited_papers: audited,
                open_full_papers: acc.scanned[TIER_OPEN],
                manuscript_pdf_papers: acc.scanned[TIER_MS],
                tables_only_papers: acc.scanned[TIER_TABLES],
                with_workbooks_papers: acc.with_workbooks,
                open_share_pct: round2(100.0 * acc.scanned[TIER_OPEN] as f64 / audited as f64),
                rules_audited: acc.rules_audited.len(),
                random_decided_hits: acc.random_decided_hits,
                random_confirmed_hits: acc.random_confirmed_hits,
                unbiased_confirmed_papers: acc.unbiased_confirmed_papers,
                targeted_confirmed_papers: acc.targeted_confirmed_papers,
                total_confirmed_papers: acc.total_confirmed_papers,
                total_confirmed_findings: acc.total_confirmed_findings,
                outcome_changing_findings: acc.outcome_changing_findings,
                retracted_papers: acc.retracted_papers,
                corrected_papers: acc.corrected_papers,
                eoc_papers: acc.eoc_papers,
                any_notice_papers: acc.any_notice_papers,
                notice_checked_papers: acc.notice_checked_papers,
                overall,
                image,
                source_data,
                text_stats,
            })
        })
        .collect();

    rows.sort_by(|a, b| {
        b.overall
            .decided_hits
            .cmp(&a.overall.decided_hits)
            .then_with(|| b.audited_papers.cmp(&a.audited_papers))
            .then_with(|| a.journal.cmp(&b.journal))
    });

    let total_audited = tier_audited[0] + tier_audited[1] + tier_audited[2];
    let journals_shown = rows.len();

    let summary = ScorecardSummary {
        total_audited_papers: total_audited,
        total_open_full_papers: tier_audited[TIER_OPEN],
        total_manuscript_pdf_papers: tier_audited[TIER_MS],
        total_tables_only_papers: tier_audited[TIER_TABLES],
        total_with_workbooks_papers: total_with_workbooks,
        open_share_pct: if total_audited > 0 {
            round2(100.0 * tier_audited[TIER_OPEN] as f64 / total_audited as f64)
        } else {
            0.0
        },
        active_rules_count: rule_precision.len(),
        total_active_hits,
        total_decided_hits,
        total_confirmed_hits,
        overall_rule_precision_pct: if total_decided_hits > 0 {
            round2(100.0 * total_confirmed_hits as f64 / total_decided_hits as f64)
        } else {
            0.0
        },
        queue_audited_pct: if total_active_hits > 0 {
            round2(100.0 * total_decided_hits as f64 / total_active_hits as f64)
        } else {
            0.0
        },
        random_sample_decided_hits: total_random_decided,
        random_sample_confirmed_hits: total_random_confirmed,
        unbiased_confirmed_papers,
        targeted_confirmed_papers,
        total_confirmed_papers: unbiased_confirmed_papers + targeted_confirmed_papers,
        total_confirmed_findings,
        total_retracted_papers: total_retracted,
        total_corrected_papers: total_corrected,
        total_eoc_papers: total_eoc,
        total_any_notice_papers: total_any_notice,
        total_notice_checked_papers: total_notice_checked,
        total_journals,
        journals_shown,
    };

    ScorecardResponse {
        generated_at: Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        summary,
        journals: rows,
    }
}

pub async fn scorecard_bytes(state: &AppState) -> Result<Bytes, ApiError> {
    const KEY: &str = "rpc:analytics.scorecard";
    let pool = state.pool.clone();
    get_or_load_swr(
        &state.cache.core,
        KEY,
        Duration::from_secs(300),
        Duration::from_secs(1800),
        move || async move {
            let mut tx = pool.begin().await?;
            sqlx::query("SET LOCAL TRANSACTION READ ONLY")
                .execute(&mut *tx)
                .await?;
            sqlx::query("SET LOCAL statement_timeout = '30000'")
                .execute(&mut *tx)
                .await?;
            let raw: RawScorecard = sqlx::query_as(include_str!("scorecard.sql"))
                .fetch_one(&mut *tx)
                .await?;
            tx.commit().await?;
            let resp = build_scorecard(raw);
            Ok(Bytes::from(
                serde_json::to_vec(&resp).unwrap_or_else(|_| b"{}".to_vec()),
            ))
        },
    )
    .await
}

pub async fn scorecard(State(state): State<AppState>) -> RawJson {
    Ok(json_response_cached(
        scorecard_bytes(&state).await?,
        CACHE_SCORECARD_HEADER,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_abbreviations_and_case_variants() {
        let aliases = HashMap::from([(
            "j custom med".to_owned(),
            "Journal of Custom Medicine".to_owned(),
        )]);
        assert_eq!(canonicalize_journal("Nat Commun", &aliases), "Nature Communications");
        assert_eq!(
            canonicalize_journal("Nature communications", &aliases),
            "Nature Communications"
        );
        assert_eq!(canonicalize_journal("PLoS One", &aliases), "PLOS ONE");
        assert_eq!(canonicalize_journal("Proc Natl Acad Sci U S A", &aliases), "PNAS");
        assert_eq!(
            canonicalize_journal("J Custom Med", &aliases),
            "Journal of Custom Medicine"
        );
    }

    #[test]
    fn per_rule_standardization_eliminates_rule_selection_and_source_data_bias() {
        // Two journals with identical true quality on every rule:
        //   Rule A (high-precision v10 rule, true p = 50%)
        //   Rule B (noisy v3 rule, true p = 5%)
        // Journal X ("Commun Biol") only had 20 Rule A leads audited (10 confirmed).
        // Journal Y ("Nature") had 20 Rule A leads (10 confirmed) + 200 Rule B leads (10 confirmed).
        // Pooling rules would make X look 5x worse than Y; exact per-rule standardization gives 1.0x for BOTH!
        let raw = RawScorecard {
            corpus_buckets: vec![
                CorpusBucket {
                    journal: "Commun Biol".into(),
                    corpus_source: "pmc_oa".into(),
                    scanned: 5000,
                    with_workbooks: 4000,
                },
                CorpusBucket {
                    journal: "Nature".into(),
                    corpus_source: "pmc_oa".into(),
                    scanned: 5000,
                    with_workbooks: 4000,
                },
            ],
            rule_buckets: vec![
                RuleBucket {
                    journal: "Commun Biol".into(),
                    scanner_name: "batch_v10/fractional_tail_null_scored".into(),
                    total_hits: 50,
                    decided_hits: 20,
                    confirmed_hits: 10,
                    random_decided_hits: 5,
                    random_confirmed_hits: 2,
                },
                RuleBucket {
                    journal: "Nature".into(),
                    scanner_name: "batch_v10/fractional_tail_null_scored".into(),
                    total_hits: 50,
                    decided_hits: 20,
                    confirmed_hits: 10,
                    random_decided_hits: 5,
                    random_confirmed_hits: 3,
                },
                RuleBucket {
                    journal: "Nature".into(),
                    scanner_name: "batch_v3/duplicate_column".into(),
                    total_hits: 400,
                    decided_hits: 200,
                    confirmed_hits: 10,
                    random_decided_hits: 20,
                    random_confirmed_hits: 1,
                },
            ],
            notice_buckets: vec![
                NoticeBucket {
                    p_journal: "Nature".into(),
                    g_journal: "Nature".into(),
                    venue_tier: "flagship".into(),
                    is_unbiased: true,
                    confirmed_papers: 20,
                    confirmed_findings: 20,
                    outcome_changing_findings: 8,
                    retracted_papers: 0,
                    corrected_papers: 4,
                    eoc_papers: 0,
                    any_notice_papers: 4,
                    notice_checked_papers: 20,
                },
            ],
            alias_rows: vec![],
        };

        let res = build_scorecard(raw);
        let cb = res
            .journals
            .iter()
            .find(|j| j.journal == "Communications Biology")
            .unwrap();
        let nat = res.journals.iter().find(|j| j.journal == "Nature").unwrap();

        assert_eq!(cb.overall.observed_expected_ratio, Some(1.0));
        assert_eq!(nat.overall.observed_expected_ratio, Some(1.0));
        assert_eq!(cb.overall.expected_hits, 10.0);
        assert_eq!(nat.overall.expected_hits, 20.0);
        assert_eq!(nat.rules_audited, 2);
        assert_eq!(cb.rules_audited, 1);
        assert_eq!(res.summary.random_sample_decided_hits, 30);
        assert_eq!(res.summary.random_sample_confirmed_hits, 6);
    }

    #[test]
    fn poisson_ci_bounds_are_ordered_and_valid() {
        let (lo0, hi0) = poisson_oe_ci(0, 5.0);
        assert_eq!(lo0, Some(0.0));
        assert!((hi0.unwrap() - 0.738).abs() < 0.01);

        let (lo, hi) = poisson_oe_ci(20, 10.0);
        assert!(lo.unwrap() > 1.0 && lo.unwrap() < 2.0);
        assert!(hi.unwrap() > 2.0 && hi.unwrap() < 3.5);
    }
}
