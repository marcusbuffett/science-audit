use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    env,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{io::AsyncReadExt, process::Command, time::timeout};

#[derive(Clone, Copy, clap::ValueEnum, Debug, PartialEq, Eq)]
pub enum Mode {
    All,
    Visual,
    PanelIndex,
    Workbook,
    Xml,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Index {
    Panels,
    Numeric,
}

#[derive(Serialize, Deserialize)]
pub struct PaperScanSummary {
    pub paper_id: String,
    elapsed_ms: f64,
    pub figures: u64,
    pub workbooks: u64,
    pub xmls: u64,
    panels: u64,
    numeric_cols: u64,
    pub hits: Vec<Hit>,
}

#[derive(Serialize, Deserialize)]
pub struct Hit {
    pub rule: String,
    module: String,
    pub scanner_name: String,
    tier: String,
    pub score: f64,
    pub asset: String,
    summary: String,
    detail_json: String,
}

impl Hit {
    pub fn evidence(&self, job: &str, grade: &str) -> Result<Value> {
        let mut hit = serde_json::to_value(self)?;
        hit["fingerprint"] = fingerprint(&hit).into();
        hit["job"] = job.into();
        hit["grade"] = grade.into();
        hit["evidence"] = serde_json::from_str(&self.detail_json)?;
        if self.scanner_name.starts_with("batch_v21/") && !hit["evidence"]["cluster"].is_null() {
            hit["cluster"] = hit["evidence"]["cluster"].clone();
        }
        Ok(hit)
    }
}

fn fingerprint(hit: &Value) -> String {
    let mut json = String::new();
    fn encode(v: &Value, out: &mut String) {
        match v {
            Value::Object(map) => {
                out.push('{');
                let mut keys = map.keys().collect::<Vec<_>>();
                keys.sort_unstable();
                for (i, key) in keys.into_iter().enumerate() {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    encode(&Value::String(key.clone()), out);
                    out.push_str(": ");
                    encode(&map[key], out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    encode(item, out);
                }
                out.push(']');
            }
            Value::String(_) => {
                for unit in v.to_string().encode_utf16() {
                    if unit < 127 {
                        out.push(unit as u8 as char);
                    } else {
                        write!(out, "\\u{unit:04x}").unwrap();
                    }
                }
            }
            Value::Number(n) if n.is_f64() => {
                let repr = format!("{:?}", n.as_f64().unwrap());
                if let Some((base, exp)) = repr.split_once('e') {
                    write!(out, "{base}e{:+03}", exp.parse::<i32>().unwrap()).unwrap();
                } else {
                    out.push_str(&repr);
                }
            }
            _ => out.push_str(&v.to_string()),
        }
    }
    encode(hit, &mut json);
    hex::encode(Sha256::digest(json))
}

pub struct Runner {
    binary: PathBuf,
    timeout: Duration,
}

impl Runner {
    pub fn new(binary: Option<PathBuf>, timeout: Duration) -> Self {
        let binary = binary.unwrap_or_else(|| {
            let local = PathBuf::from("./blood_scanner/blood_scanner");
            if local.is_file() {
                local
            } else {
                "blood_scanner".into()
            }
        });
        Self { binary, timeout }
    }

    async fn invoke<T: serde::de::DeserializeOwned>(&self, args: &[&str]) -> Result<T> {
        let mut cmd = Command::new(&self.binary);
        cmd.args(args)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        for key in [
            "PATH",
            "BLOOD_THREADS",
            "GENCODE",
            "GENCODE_MOUSE",
            "SSCD_ONNX_PATH",
            "BATCH_SKIP_HIGH_FP",
            "BATCH_INCLUDE_ZERO_TP",
        ] {
            if let Some(v) = env::var_os(key) {
                cmd.env(key, v);
            }
        }
        if env::var_os("BLOOD_THREADS").is_none()
            && let Some(v) = env::var_os("BATCH_RUST_THREADS")
        {
            cmd.env("BLOOD_THREADS", v);
        }
        let mut child = cmd.spawn().context("could not start blood_scanner")?;
        let output = timeout(self.timeout, async {
            const MAX: u64 = 32 << 20;
            let mut buf = Vec::new();
            child
                .stdout
                .take()
                .unwrap()
                .take(MAX + 1)
                .read_to_end(&mut buf)
                .await?;
            ensure!(buf.len() as u64 <= MAX, "scanner output too large");
            let status = child.wait().await?;
            ensure!(status.success(), "blood_scanner exited with {status}");
            Ok::<_, anyhow::Error>(buf)
        })
        .await
        .context("blood_scanner timeout")??;
        serde_json::from_slice(&output).context("invalid blood_scanner JSON")
    }

    pub async fn index(&self, corpus: &Path, index: Index) -> Result<Value> {
        let command = match index {
            Index::Panels => "index-panels",
            Index::Numeric => "index-numeric",
        };
        let path = corpus.canonicalize()?;
        ensure!(path.is_dir(), "expected a corpus directory");
        let report: Value = self
            .invoke(&[command, path.to_str().context("non-UTF8 corpus path")?])
            .await?;
        ensure!(
            report["papers"].is_u64() && report["matches"].is_array(),
            "invalid index report"
        );
        Ok(report)
    }

    pub async fn verify(&self) -> Result<Value> {
        let proof: Value = self.invoke(&["verify-model"]).await?;
        ensure!(
            proof["fenced_proved"] == true
                && proof["unfenced_violated"] == true
                && proof["states_explored"].as_u64().is_some_and(|n| n > 0),
            "worker model verification failed"
        );
        Ok(proof)
    }

    pub async fn scan(&self, path: &Path, mode: Mode) -> Result<PaperScanSummary> {
        self.scan_with_exports(path, mode, None, None).await
    }

    pub async fn scan_with_exports(
        &self,
        path: &Path,
        mode: Mode,
        export_panels: Option<&Path>,
        export_numeric: Option<&Path>,
    ) -> Result<PaperScanSummary> {
        let mode_str = match mode {
            Mode::All => "all",
            Mode::Visual => "visual-deep",
            Mode::PanelIndex => "visual",
            Mode::Xml => "xml",
            Mode::Workbook => "workbook",
        };
        let input = path.to_str().context("non-UTF8 input path")?;
        let mut args = vec!["scan-paper", input, "--mode", mode_str];
        let panels_str;
        if let Some(p) = export_panels {
            panels_str = p.to_str().context("non-UTF8 panels export path")?.to_owned();
            args.push("--export-panels");
            args.push(&panels_str);
        }
        let numeric_str;
        if let Some(p) = export_numeric {
            numeric_str = p.to_str().context("non-UTF8 numeric export path")?.to_owned();
            args.push("--export-numeric");
            args.push(&numeric_str);
        }
        let summary: PaperScanSummary = self.invoke(&args).await?;
        ensure!(
            path.file_name().and_then(|s| s.to_str()) == Some(&summary.paper_id),
            "scanner returned wrong paper"
        );
        for hit in &summary.hits {
            ensure!(
                !hit.rule.is_empty()
                    && !hit.scanner_name.is_empty()
                    && serde_json::from_str::<Value>(&hit.detail_json)?.is_object(),
                "invalid scanner hit"
            );
        }
        Ok(summary)
    }

    pub async fn smoke(&self) -> Result<Value> {
        let proof = self.verify().await?;
        let dir = tempfile::tempdir()?;
        fs::write(dir.path().join("check.xml"), SMOKE_XML)?;
        let summary = self.scan(dir.path(), Mode::All).await?;
        let rules = [
            ("diagnostic_ci_full_n", 3),
            ("accuracy_outside_sens_spec", 3),
            ("effect_outside_ci", 3),
            ("statcheck_p", 4),
            ("iou_exceeds_dice", 4),
            ("f1_exceeds_harmonic_bound", 4),
            ("repeated_stat_collision", 5),
        ];
        ensure!(
            summary.hits.len() == rules.len(),
            "unexpected smoke hit count"
        );
        for (rule, version) in rules {
            let hit = summary
                .hits
                .iter()
                .find(|h| h.rule == rule)
                .with_context(|| format!("missing {rule}"))?;
            ensure!(
                hit.scanner_name == format!("batch_v{version}/{rule}"),
                "unexpected scanner name"
            );
            let detail: Value = serde_json::from_str(&hit.detail_json)?;
            match rule {
                "diagnostic_ci_full_n" => {
                    ensure!(detail["match_count"] == 2, "wrong diagnostic count")
                }
                "accuracy_outside_sens_spec" => ensure!(
                    detail["margin_pp"].as_f64() == Some(9.0),
                    "wrong accuracy margin"
                ),
                "effect_outside_ci" => ensure!(
                    detail["row"] == 4 && detail.get("match_count").is_none(),
                    "wrong interval finding"
                ),
                _ => (),
            }
        }
        Ok(serde_json::json!({"proof": proof, "rules":rules.map(|(name,_)| name)}))
    }
}

const SMOKE_XML: &str = concat!(
    "<article>",
    "<table><tr><th>OR (95% CI)</th></tr><tr><td>−0.5 (−12.0 to 10.2)</td></tr><tr><td>1,196 (76.0)</td></tr><tr><td>0.72 [1.20, 1.80]</td></tr></table>",
    "<table><tr><th>N</th><th>Cases</th><th>Sensitivity (95% CI)</th><th>Specificity</th><th>Accuracy</th></tr><tr><td>1000</td><td>100</td><td>80 (77.52-82.48)</td><td>90</td><td>99</td></tr><tr><td>1000</td><td>200</td><td>90 (88.14-91.86)</td><td>80</td><td>85</td></tr></table>",
    "<table><tr><th>Dice</th><th>IoU</th><th>Precision</th><th>Recall</th><th>F1</th></tr><tr><td>0.71</td><td>0.90</td><td>0.80</td><td>0.60</td><td>0.95</td></tr></table>",
    "<p>t(42) = 0.12, p = 0.001</p>",
    "<p>Region A F(3, 35) = 6.28, p = 0.08; Region B F(3, 35) = 6.28, p = 0.34.</p></article>",
);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sorted_ascii_fingerprint() {
        assert_eq!(
            fingerprint(&serde_json::json!({"b":"α","a":1})),
            "58bc7568f9a2ec14c03f0201ec96784d3e509a7b3f6420a3522f47dbd0765b6b"
        );
    }
    #[tokio::test]
    async fn model_and_seven_rules() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../blood_scanner/blood_scanner");
        if !path.is_file() {
            return Ok(());
        }
        Runner::new(Some(path), Duration::from_secs(180))
            .smoke()
            .await?;
        Ok(())
    }
}
