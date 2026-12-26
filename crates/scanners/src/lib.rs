//! Candidate generators for review. A match alone does not establish misconduct.
pub mod image_forensics;
pub mod pdf_vector;
pub mod prng_sweep;
pub mod prng_ziggurat;
pub mod reagent_gencode;
pub mod sedivy_sweep;
pub mod stats_closure;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub rule: String,
    pub tier: Tier,
    pub evidence: Value,
}
impl Finding {
    pub fn new(rule: &str, tier: Tier, evidence: Value) -> Self {
        Self {
            rule: rule.into(),
            tier,
            evidence,
        }
    }
}
#[cfg(test)]
pub(crate) fn fixture(name: &str) -> std::path::PathBuf {
    std::env::var_os("SCIENCE_AUDIT_PAPERS")
        .or_else(|| std::env::var_os("SCIENCE_AUDIT_CORPUS_DIR"))
        .or_else(|| std::env::var_os("CORPUS_DIR"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "data/papers".into())
        .join(name)
}
