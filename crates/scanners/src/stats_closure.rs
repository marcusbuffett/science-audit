//! Conservative table checks. Use reported precision, including for percentages.
use crate::{Finding, Tier};
use anyhow::{Result, ensure};
use quick_xml::{Reader, events::Event};
use regex::Regex;
use serde_json::json;
use std::sync::LazyLock;

type Row = Vec<String>;
#[derive(Default, Debug)]
pub struct Article {
    pub tables: Vec<Vec<Row>>,
    pub paragraphs: Vec<String>,
}
pub fn parse(xml: &[u8]) -> Result<Article> {
    let mut reader = Reader::from_reader(xml);
    reader.config_mut().expand_empty_elements = true;
    let mut article = Article::default();
    let (mut table, mut row, mut text) = (vec![], vec![], String::new());
    let (mut intable, mut cell, mut para, mut depth) = (false, false, false, 0usize);
    loop {
        match reader.read_event()? {
            Event::Start(e) => {
                depth += 1;
                match e.local_name().as_ref() {
                    b"table" => {
                        intable = true;
                        table.clear()
                    }
                    b"tr" => row.clear(),
                    b"td" | b"th" => {
                        cell = true;
                        text.clear()
                    }
                    b"p" if !intable => {
                        para = true;
                        text.clear()
                    }
                    b"break" => text.push(' '),
                    _ => {}
                }
            }
            Event::End(e) => {
                depth = depth.saturating_sub(1);
                match e.local_name().as_ref() {
                    b"td" | b"th" => {
                        cell = false;
                        row.push(text.trim().replace(['–', '—', '−', '‐'], "-"))
                    }
                    b"tr" if !row.is_empty() => table.push(std::mem::take(&mut row)),
                    b"table" => {
                        intable = false;
                        article.tables.push(std::mem::take(&mut table))
                    }
                    b"p" if para => {
                        para = false;
                        article.paragraphs.push(std::mem::take(&mut text))
                    }
                    _ => {}
                }
            }
            Event::Text(e) if para || cell => text.push_str(&e.decode()?),
            Event::CData(e) if para || cell => text.push_str(&e.decode()?),
            Event::GeneralRef(e) if para || cell => {
                text.push(e.resolve_char_ref()?.unwrap_or(match e.as_ref() {
                    b"ndash" | b"minus" => '-',
                    b"lt" => '<',
                    b"gt" => '>',
                    b"amp" => '&',
                    _ => ' ',
                }))
            }
            Event::Eof => break,
            _ => {}
        }
    }
    ensure!(depth == 0, "truncated JATS");
    Ok(article)
}
static NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+(?:\.\d+)?|\.\d+").unwrap());
static EFFECT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:a?hr|a?rr|a?or|hazard ratio|odds ratio|risk ratio)\b").unwrap()
});
#[derive(Clone, Copy)]
struct Value {
    v: f64,
    eps: f64,
}
impl Value {
    fn parse(s: &str) -> Option<Self> {
        let token = s.trim().trim_end_matches('%').trim();
        let digits = token.split_once('.').map_or(0, |(_, d)| d.len());
        let v = token.parse::<f64>().ok()?;
        let mut eps = 0.5 * 10f64.powi(-(digits as i32));
        if v.is_finite() && v.abs() >= 10. && digits > 0 && token.ends_with('0') {
            let mag = v.abs().log10().floor() as i32;
            eps = eps.max(0.5 * 10f64.powi(mag - 2));
        }
        v.is_finite().then_some(Self { v, eps })
    }
    fn rate(mut self, percent: bool) -> Self {
        if percent || self.v > 1. {
            self.v /= 100.;
            self.eps /= 100.
        }
        self
    }
    fn inconsistent(self, expected: f64) -> bool {
        (self.v - expected).abs() > self.eps + 1e-8
    }
}
fn numbers(s: &str) -> Vec<Value> {
    static LEVEL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"95\s*%").unwrap());
    let s = LEVEL.replace_all(s, "");
    NUM.find_iter(&s)
        .filter_map(|m| Value::parse(m.as_str()))
        .collect()
}
fn grim(n: f64, mean: Value, sd: Option<Value>) -> Option<&'static str> {
    if n.fract() != 0. || !(2.0..=10000.).contains(&n) {
        return None;
    }
    let m_tol = 2.0 * mean.eps;
    let lo = ((mean.v - m_tol) * n - 1e-8).ceil();
    let hi = ((mean.v + m_tol) * n + 1e-8).floor();
    if lo > hi {
        return Some("grim");
    }
    let sd = sd?;
    let sd_tol = 2.0 * sd.eps;
    // Integer sum of squares has the same parity as the integer sum.
    for sum in lo as i64..=hi as i64 {
        let base = (sum as f64).powi(2) / n;
        for divisor in [n - 1., n] {
            let min = (base + divisor * (sd.v - sd_tol).max(0.).powi(2) - 1e-8).ceil() as i64;
            let max = (base + divisor * (sd.v + sd_tol).powi(2) + 1e-8).floor() as i64;
            if min < max || (min == max && min % 2 == sum.rem_euclid(2)) {
                return None;
            }
        }
    }
    Some("grimmer")
}
fn check(headers: &Row, row: &Row, table: usize, line: usize) -> Vec<Finding> {
    let mut out = vec![];
    let mut report = |rule: &str, tier, detail| {
        out.push(Finding::new(
            rule,
            tier,
            json!({"table":table,"row":line,"cells":row,"detail":detail}),
        ))
    };
    let column = |names: &[&str]| {
        headers
            .iter()
            .position(|h| names.contains(&h.trim_end_matches(" (%)").trim_end_matches('%').trim()))
    };
    let get = |names: &[&str]| Value::parse(&row[column(names)?]);
    let get_non_pct = |names: &[&str]| {
        let i = column(names)?;
        if headers[i].contains('%') || row[i].contains('%') {
            return None;
        }
        Value::parse(&row[i])
    };
    let rate = |names: &[&str]| {
        let i = column(names)?;
        Some(Value::parse(&row[i])?.rate(headers[i].contains('%') || row[i].contains('%')))
    };
    for (i, h) in headers
        .iter()
        .enumerate()
        .filter(|(_, h)| EFFECT.is_match(h))
    {
        let mut values = numbers(&row[i]);
        if values.len() == 1
            && headers.get(i + 1).is_some_and(|s| {
                s.contains("ci") || s.contains("confidence") || s.contains("lower")
            })
        {
            values.extend(numbers(&row[i + 1]));
            if values.len() == 2 && headers.get(i + 2).is_some_and(|s| s.contains("upper")) {
                values.extend(numbers(&row[i + 2]))
            }
        } else if !(h.contains("ci")
            || h.contains("confidence")
            || row[i].contains('(')
            || row[i].contains('['))
        {
            continue;
        }
        if let [e, l, u] = values.as_slice() {
            let reversed = l.v > u.v;
            let outside = e.v + e.eps < l.v - l.eps || e.v - e.eps > u.v + u.eps;
            if reversed || outside {
                let opposite = (e.v > 1. && u.v.max(l.v) < 1.) || (e.v < 1. && u.v.min(l.v) > 1.);
                report(
                    if reversed {
                        "reversed_ci"
                    } else {
                        "effect_outside_ci"
                    },
                    if opposite { Tier::High } else { Tier::Medium },
                    json!({"column":i+1,"effect":e.v,"ci":[l.v,u.v]}),
                );
            }
        }
    }
    let rates = [
        rate(&["sensitivity", "sens", "tpr"]),
        rate(&["specificity", "spec", "tnr"]),
        rate(&["ppv", "positive predictive value"]),
        rate(&["npv", "negative predictive value"]),
    ];
    if let [Some(tp), Some(fp), Some(tn), Some(fneg)] =
        ["tp", "fp", "tn", "fn"].map(|k| get(&[k]).map(|x| x.v))
    {
        for (i, (num, den)) in [
            (tp, tp + fneg),
            (tn, tn + fp),
            (tp, tp + fp),
            (tn, tn + fneg),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(actual) = rates[i]
                && den > 0.
                && actual.inconsistent(num / den)
            {
                report(
                    "matrix_rate",
                    if (num / den - actual.v).abs() > 0.05 {
                        Tier::High
                    } else {
                        Tier::Low
                    },
                    json!({"metric":(["sensitivity","specificity","ppv","npv"][i]),"expected":num/den}),
                )
            }
        }
        if let Some(n) = get(&["n", "total"])
            && n.v != tp + fp + tn + fneg
        {
            report("matrix_total", Tier::High, json!(tp + fp + tn + fneg))
        }
    }
    if let [Some(s), Some(t), ppv, npv] = rates {
        if let Some(j) = rate(&["youden", "youden index", "youden's index", "j"])
            && (j.v - s.v - t.v + 1.).abs() > s.eps + t.eps + j.eps + 1e-8
        {
            report("youden", Tier::Low, json!(s.v + t.v - 1.))
        }
        if let (Some(p), Some(q)) = (ppv, npv) {
            // Equate prevalence odds inferred from positive and negative predictions.
            let metrics = [s, t, p, q];
            let product = |upper: bool, reverse: bool| {
                metrics
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let value = if (i < 2) ^ reverse { x.v } else { 1. - x.v };
                        (value + if upper { x.eps } else { -x.eps }).clamp(0., 1.)
                    })
                    .product::<f64>()
            };
            if product(false, true) > product(true, false) + 1e-10
                || product(false, false) > product(true, true) + 1e-10
            {
                report(
                    "prevalence",
                    Tier::High,
                    json!({"sensitivity":s.v,"specificity":t.v,"ppv":p.v,"npv":q.v}),
                )
            }
        }
    }
    if let (Some(n), Some(mean)) = (
        get_non_pct(&["n", "sample size"]),
        get_non_pct(&["mean", "integer mean", "mean score"]),
    ) && n.v > 1.
    {
        let sd = get_non_pct(&["sd", "standard deviation"]);
        let min = get_non_pct(&["min", "minimum"]);
        let max = get_non_pct(&["max", "maximum"]);
        if let (Some(l), Some(u), Some(sd)) = (min, max, sd)
            && l.v <= u.v
        {
            let m = ((l.v + u.v) / 2.).clamp(mean.v - mean.eps, mean.v + mean.eps);
            let limit = ((u.v - m) * (m - l.v) * n.v / (n.v - 1.)).max(0.).sqrt();
            if sd.v - sd.eps > limit + 1e-8 {
                report("bhatia_davis", Tier::Medium, json!({"max_sample_sd":limit}))
            }
        }
        if (headers
            .iter()
            .any(|h| h.contains("integer") || h.contains("score"))
            || matches!((min,max),(Some(l),Some(u)) if l.v.fract()==0.&&u.v.fract()==0.))
            && let Some(rule) = grim(n.v, mean, sd)
        {
            report(
                rule,
                Tier::Low,
                json!("assumes independent integer observations and sample SD"),
            )
        }
    }
    out
}
pub fn scan(article: &Article) -> Vec<Finding> {
    let mut hits = vec![];
    for (i, table) in article.tables.iter().enumerate() {
        let Some(first) = table.first() else { continue };
        let headers = first.iter().map(|h| h.to_lowercase()).collect::<Row>();
        for (j, row) in table.iter().enumerate().skip(1) {
            if row.len() == headers.len() {
                hits.extend(check(&headers, row, i + 1, j + 1))
            }
        }
    }
    if hits
        .iter()
        .filter(|f| matches!(f.tier, Tier::Medium))
        .count()
        >= 2
    {
        for f in &mut hits {
            if matches!(f.tier, Tier::Medium) {
                f.tier = Tier::High
            }
        }
    }
    hits
}
#[cfg(test)]
mod tests {
    use super::*;
    fn test(h: &str, r: &str) -> Vec<Finding> {
        let row = |s: &str| format!("<tr><td>{}</td></tr>", s.replace('|', "</td><td>"));
        scan(&parse(format!("<table>{}{}</table>", row(h), row(r)).as_bytes()).unwrap())
    }
    #[test]
    fn ci() {
        assert_eq!(
            test("HR", "0.54 (95% CI 1.23–1.31)")[0].rule,
            "effect_outside_ci"
        );
        let a = test("OR (95% CI)", "0.72 (1.2&#x2013;1.8)");
        assert!(matches!(a[0].tier, Tier::High));
        assert_eq!(test("HR|95% CI", "1.3|1.7-1.2")[0].rule, "reversed_ci");
        assert!(test("RR|95% CI", "1.31|1.21-1.40").is_empty())
    }
    #[test]
    fn matrix() {
        let h = "Sensitivity (%)|Specificity|PPV|NPV|Youden|TP|FP|TN|FN";
        assert!(test(h, "80|0.90|0.89|0.82|0.70|80|10|90|20").is_empty());
        let hits = test(h, "80|0.90|0.30|0.82|0.61|80|10|90|20");
        assert_eq!(hits.len(), 3);
        assert!(hits.iter().any(|x| x.rule == "prevalence"))
    }
    #[test]
    fn integer_moments() {
        let h = "n|Integer mean|SD|min|max";
        assert!(test(h, "3|2.00|1.00|1|3").is_empty());
        assert_eq!(test(h, "3|2.11|1.00|1|3")[0].rule, "grim");
        assert_eq!(test(h, "3|2.00|0.12|1|3")[0].rule, "grimmer");
        assert_eq!(test(h, "3|2.00|5.00|1|3")[0].rule, "bhatia_davis")
    }
    #[test]
    fn grim_sigfig_and_percent_guards() {
        let h = "n|Integer mean|SD|min|max";
        // Trailing-zero 3-sig-fig value (12.30 rounded from 12.3) must not false-positive GRIM
        assert!(test(h, "15|12.30|2.00|8|18").is_empty());
        // Population SD (divisor n=4, values [1,1,3,3] -> mean 2.00, pop SD 1.00) must not false-positive GRIMMER
        assert!(test(h, "4|2.00|1.00|1|3").is_empty());
        // Percentage cells must never be parsed as integer mean/SD
        assert!(test(h, "15|45.2%|12.1%|0|100").is_empty());
    }
}
