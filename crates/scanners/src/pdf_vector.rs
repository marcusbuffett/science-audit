//! Interpret painted paths in PDF user space, including nested Form resources.
use crate::{Finding, Tier};
use anyhow::{Result, ensure};
use lopdf::{Dictionary, Document, Object, ObjectId, content::Content};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};

type Point = (f64, f64);
type Rect = [f64; 4];
type Matrix = [f64; 6];
const ID: Matrix = [1., 0., 0., 1., 0., 0.];
const LIMIT: usize = 64 << 20;
fn transform([a, b, c, d, e, f]: Matrix, (x, y): Point) -> Point {
    (a * x + c * y + e, b * x + d * y + f)
}
fn concat(m: Matrix, values: &[Object]) -> Matrix {
    let [a, b, c, d, e, f] = m;
    let [u, v, w, x, y, z] = std::array::from_fn(|i| number(values, i));
    [
        a * u + c * v,
        b * u + d * v,
        a * w + c * x,
        b * w + d * x,
        a * y + c * z + e,
        b * y + d * z + f,
    ]
}
fn number(v: &[Object], i: usize) -> f64 {
    v.get(i)
        .and_then(|o| o.as_float_f64().ok())
        .unwrap_or_default()
}
fn bounds(p: &[Point]) -> Rect {
    p.iter().fold(
        [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
        |[a, b, c, d], &(x, y)| [a.min(x), b.min(y), c.max(x), d.max(y)],
    )
}
fn inside([a, b, c, d]: Rect, (x, y): Point) -> bool {
    x >= a - 0.8 && x <= c + 0.8 && y >= b - 0.8 && y <= d + 0.8
}
fn rect_inside(frame: Rect, inner: Rect, pad: f64) -> bool {
    inner[0] >= frame[0] - pad
        && inner[2] <= frame[2] + pad
        && inner[1] >= frame[1] - pad
        && inner[3] <= frame[3] + pad
}
fn overlap_ratio(a: Rect, b: Rect) -> f64 {
    let ix = a[2].min(b[2]) - a[0].max(b[0]);
    let iy = a[3].min(b[3]) - a[1].max(b[1]);
    if ix <= 0. || iy <= 0. {
        return 0.;
    }
    let min_area = area(a).min(area(b));
    if min_area <= 0. {
        0.
    } else {
        (ix * iy) / min_area
    }
}
fn rects_near(a: Rect, b: Rect, tol: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}
fn page_media_box(doc: &Document, page_id: ObjectId) -> Rect {
    let mut cur = page_id;
    for _ in 0..5 {
        let Ok(dict) = doc.get_dictionary(cur) else {
            break;
        };
        for key in [b"CropBox".as_slice(), b"MediaBox".as_slice()] {
            if let Ok(arr) = dict.get_deref(key, doc).and_then(Object::as_array)
                && arr.len() == 4
            {
                let (x0, y0, x1, y1) = (
                    number(arr, 0),
                    number(arr, 1),
                    number(arr, 2),
                    number(arr, 3),
                );
                let r = [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)];
                if r[2] - r[0] >= 50. && r[3] - r[1] >= 50. {
                    return r;
                }
            }
        }
        let Ok(parent) = dict.get(b"Parent").and_then(Object::as_reference) else {
            break;
        };
        cur = parent;
    }
    [0., 0., 612., 792.]
}
fn is_furniture_rect(r: Rect, pb: Rect) -> bool {
    let (w, h) = (r[2] - r[0], r[3] - r[1]);
    let (pw, ph) = (pb[2] - pb[0], pb[3] - pb[1]);
    if w < 50. || h < 40. || w * h < 2500. || w / h > 5. || h / w > 5. {
        return true;
    }
    if pw > 0. && ph > 0. {
        if w >= 0.85 * pw && h >= 0.85 * ph {
            return true;
        }
        if r[1] >= pb[1] + 0.85 * ph || (r[3] >= pb[1] + 0.90 * ph && h < 0.16 * ph) {
            return true;
        }
        if r[3] <= pb[1] + 0.15 * ph || (r[1] <= pb[1] + 0.10 * ph && h < 0.16 * ph) {
            return true;
        }
        if (r[2] <= pb[0] + 0.10 * pw || r[0] >= pb[0] + 0.90 * pw) && w < 0.14 * pw {
            return true;
        }
    }
    false
}
fn curvature_sign_flips(pts: &[Point]) -> usize {
    let mut flips = 0usize;
    let mut last_sign = 0i8;
    for q in pts.windows(3) {
        let [(x, y), (u, v), (l, t)] = [q[0], q[1], q[2]];
        let cross = (u - x) * (t - v) - (v - y) * (l - u);
        if cross.abs() > 1e-6 {
            let sign = if cross > 0. { 1 } else { -1 };
            if last_sign != 0 && sign != last_sign {
                flips += 1;
            }
            last_sign = sign;
        }
    }
    flips
}
fn normalize(ps: &[Point]) -> Vec<Point> {
    let [a, b, c, d] = bounds(ps);
    ps.iter()
        .map(|&(x, y)| ((x - a) / (c - a).max(0.001), (y - b) / (d - b).max(0.001)))
        .collect()
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Series {
    pub kind: String,
    pub page: u32,
    pub bounds: Rect,
    pub points: Vec<Point>,
}
#[derive(Default, Debug, Serialize, Deserialize)]
pub struct Features {
    pub series: Vec<Series>,
    pub findings: Vec<Finding>,
}
#[derive(Default)]
struct Page {
    media_box: Rect,
    frames: Vec<Rect>,
    rects: Vec<Rect>,
    h: Vec<Rect>,
    v: Vec<Rect>,
    dots: BTreeMap<i32, Vec<Point>>,
    lines: Vec<Vec<Point>>,
    text: String,
    forms: Vec<(ObjectId, Rect)>,
    operations: usize,
}
#[derive(Default)]
struct Path {
    p: Vec<Point>,
    curve: bool,
}
impl Page {
    fn paint(&mut self, path: Path, filled: bool, stroke: bool) {
        let p = path.p;
        if p.len() < 2 {
            return;
        }
        let r @ [a, b, c, d] = bounds(&p);
        let (w, h) = (c - a, d - b);
        let rect = !path.curve
            && (4..=5).contains(&p.len())
            && p.windows(2).all(|s| s[0].0 == s[1].0 || s[0].1 == s[1].1);
        if rect {
            if w >= 25. && h >= 20. {
                self.frames.push(r)
            }
            if (3.0..100.).contains(&w) && h > 3. {
                self.rects.push(r)
            }
        }
        if filled
            && p.len() >= 4
            && w.min(h) >= 0.7
            && w.max(h) <= 11.
            && (0.77..1.3).contains(&(w / h))
        {
            self.dots
                .entry(((w + h) * 2.).round() as i32)
                .or_default()
                .push(((a + c) / 2., (b + d) / 2.));
            return;
        }
        if path.curve {
            return;
        }
        if stroke
            && p.len() >= 10
            && w >= 12.
            && h >= 2.
            && (p[0].0 - p[p.len() - 1].0).hypot(p[0].1 - p[p.len() - 1].1) >= 1.5
            && (p.windows(2).all(|q| q[0].0 <= q[1].0 + 0.001)
                || p.windows(2).all(|q| q[0].0 >= q[1].0 - 0.001))
        {
            let n = normalize(&p);
            let changes = n
                .windows(3)
                .filter(|q| {
                    let [(x, y), (u, v), (l, t)] = [q[0], q[1], q[2]];
                    ((u - x) * (t - v) - (v - y) * (l - u)).abs() > 0.00001
                })
                .count();
            if changes >= 4 && curvature_sign_flips(&n) >= 3 {
                self.lines.push(p);
                return;
            }
        }
        if stroke {
            for seg in p.windows(2) {
                let r @ [x, y, u, v] = bounds(seg);
                if v - y < 0.12 && u - x > 1. {
                    self.h.push(r)
                }
                if u - x < 0.12 && v - y > 0.4 {
                    self.v.push(r)
                }
            }
        }
    }
    fn interpret(
        &mut self,
        doc: &Document,
        resources: &[&Dictionary],
        raw: &[u8],
        mut m: Matrix,
        depth: usize,
    ) -> Result<()> {
        ensure!(depth < 24, "nested PDF form limit");
        let mut stack = vec![];
        let mut paths: Vec<Path> = vec![];
        for op in Content::decode_iter(raw) {
            let op = op?;
            self.operations += 1;
            ensure!(self.operations <= 2_000_000, "page operation limit");
            let args = &op.operands;
            let xy = |i| transform(m, (number(args, i), number(args, i + 1)));
            match op.operator.as_str() {
                "q" => stack.push(m),
                "Q" => {
                    if let Some(prev) = stack.pop() {
                        m = prev
                    }
                }
                "cm" => m = concat(m, args),
                "m" => paths.push(Path {
                    p: vec![xy(0)],
                    curve: false,
                }),
                "l" | "c" | "v" | "y" => {
                    if let Some(path) = paths.last_mut() {
                        path.curve |= op.operator != "l";
                        for i in (0..args.len()).step_by(2) {
                            path.p.push(xy(i))
                        }
                    }
                }
                "re" => {
                    let [x, y, w, h] = std::array::from_fn(|i| number(args, i));
                    paths.push(Path {
                        p: [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
                            .map(|p| transform(m, p))
                            .to_vec(),
                        curve: false,
                    });
                }
                "h" => {
                    if let Some(path) = paths.last_mut() {
                        path.p.push(path.p[0])
                    }
                }
                "n" => paths.clear(),
                "S" | "s" | "f" | "f*" | "F" | "B" | "B*" | "b" | "b*" => {
                    for path in paths.drain(..) {
                        self.paint(
                            path,
                            !matches!(op.operator.as_str(), "S" | "s"),
                            !matches!(op.operator.as_str(), "f" | "f*" | "F"),
                        )
                    }
                }
                "TJ" | "Tj" | "'" | "\"" => {
                    for obj in args.iter().flat_map(|o| {
                        o.as_array()
                            .map(Vec::as_slice)
                            .unwrap_or(std::slice::from_ref(o))
                    }) {
                        if let Ok(s) = obj.as_str() {
                            self.text.push_str(&String::from_utf8_lossy(s))
                        }
                    }
                    self.text.push(' ');
                }
                "Do" => {
                    let Some(name) = args.first().and_then(|o| o.as_name().ok()) else {
                        continue;
                    };
                    let Some(id) = resources.iter().find_map(|r| {
                        r.get_deref(b"XObject", doc)
                            .ok()?
                            .as_dict()
                            .ok()?
                            .get(name)
                            .ok()?
                            .as_reference()
                            .ok()
                    }) else {
                        continue;
                    };
                    let stream = doc.get_object(id)?.as_stream()?;
                    let d = &stream.dict;
                    if d.get(b"Subtype")?.as_name()? != b"Form" {
                        continue;
                    }
                    let fm = d
                        .get(b"Matrix")
                        .and_then(Object::as_array)
                        .map_or(m, |a| concat(m, a));
                    let mut own = resources.to_vec();
                    if let Ok(dict) = d.get_deref(b"Resources", doc).and_then(Object::as_dict) {
                        own.insert(0, dict)
                    }
                    let before = self.lines.len();
                    let before_dots = self.dots.values().map(Vec::len).sum::<usize>();
                    let before_rects = self.rects.len();
                    let bytes = if d.has(b"Filter") {
                        stream.decompressed_content_with_limit(LIMIT)?
                    } else {
                        stream.content.clone()
                    };
                    self.interpret(doc, &own, &bytes, fm, depth + 1)?;
                    if (self.lines.len() > before
                        || self.dots.values().map(Vec::len).sum::<usize>() >= before_dots + 8
                        || self.rects.len() >= before_rects + 4)
                        && let Ok(bb) = d.get(b"BBox").and_then(Object::as_array)
                    {
                        let r = bounds(&[
                            transform(fm, (number(bb, 0), number(bb, 1))),
                            transform(fm, (number(bb, 2), number(bb, 3))),
                        ]);
                        if r[2] - r[0] > 30. && r[3] - r[1] > 20. {
                            self.forms.push((id, r))
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    fn error(&self, [a, _, c, y]: Rect) -> Option<f64> {
        let x = (a + c) / 2.;
        self.v.iter().find_map(|&[u, b, _, d]| {
            if (u - x).abs() > 0.65
                || d - y < 0.35
                || ((b - y).abs() > 0.4 && ((b + d) / 2. - y).abs() > 0.5)
            {
                return None;
            }
            let cap = |z: f64| {
                self.h.iter().any(|&[l, t, r, _]| {
                    (t - z).abs() < 0.5 && ((l + r) / 2. - u).abs() < 0.5 && r - l <= c - a + 1.
                })
            };
            if !cap(d) {
                return None;
            }
            if y - b > 0.4 {
                cap(b).then_some((d - b) / 2.)
            } else {
                Some(d - y)
            }
        })
    }
    fn finish(mut self, page: u32, out: &mut Features) -> Result<()> {
        // Join perpendicular axes using a sorted index of baseline starts.
        self.h.sort_by(|l, r| l[0].total_cmp(&r[0]));
        for &[x, b, _, d] in &self.v {
            if d - b < 20. {
                continue;
            }
            let start = self.h.partition_point(|r| r[0] < x - 2.);
            for &[a, y, c, _] in self.h[start..].iter().take_while(|r| r[0] < x + 2.) {
                if c - a >= 25. && (y - b).abs() < 2. {
                    self.frames.push([x, y, c, d]);
                    ensure!(self.frames.len() < 20000, "frame limit")
                }
            }
        }
        let (pw, ph) = (
            self.media_box[2] - self.media_box[0],
            self.media_box[3] - self.media_box[1],
        );
        self.frames.retain(|r| {
            let (fw, fh) = (r[2] - r[0], r[3] - r[1]);
            (0.25..6.).contains(&(fw / fh)) && !(pw > 0. && ph > 0. && fw >= 0.88 * pw && fh >= 0.82 * ph)
        });
        self.frames.sort_by(|a, b| area(*a).total_cmp(&area(*b)));
        let mut accepted: Vec<Rect> = vec![];
        for ps in self.dots.values_mut() {
            ps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        }
        self.rects.sort_by(|a, b| a[0].total_cmp(&b[0]));
        for &r in self.frames.iter().take(512) {
            let [a, b, c, d] = r;
            if accepted
                .iter()
                .any(|&[l, t, u, v]| inside(r, (l, t)) && inside(r, (u, v)))
            {
                continue;
            }
            let start = out.series.len();
            for group in self.dots.values().filter(|g| g.len() >= 8) {
                let ps: Vec<_> = group.iter().copied().filter(|&p| inside(r, p)).collect();
                if !(8..=8000).contains(&ps.len()) {
                    continue;
                }
                let mut xs: Vec<_> = ps.iter().map(|p| (p.0 * 20.).round() as i64).collect();
                xs.sort_unstable();
                xs.dedup();
                let mut ys: Vec<_> = ps.iter().map(|p| (p.1 * 20.).round() as i64).collect();
                ys.sort_unstable();
                ys.dedup();
                if xs.len() >= 6 && ys.len() >= 6 && xs.len() * ys.len() > ps.len() * 2 {
                    out.series.push(Series {
                        kind: "dots".into(),
                        page,
                        bounds: r,
                        points: ps,
                    })
                }
            }
            let mut bars: Vec<_> = self
                .rects
                .iter()
                .copied()
                .filter(|q| {
                    (q[1] - b).abs() < 1. && q[0] > a + 0.3 && q[2] < c - 0.3 && q[3] <= d + 1.
                })
                .collect();
            bars.dedup_by(|l, r| (l[0] - r[0]).abs() < 0.5);
            if (4..=100).contains(&bars.len()) {
                let pts: Vec<_> = bars
                    .iter()
                    .filter_map(|&q| Some((q[3] - b, self.error(q)?)))
                    .collect();
                if pts.len() >= 4 && bounds(&pts)[2] - bounds(&pts)[0] > 1. {
                    out.series.push(Series {
                        kind: "bars".into(),
                        page,
                        bounds: r,
                        points: pts,
                    })
                }
            }
            if out.series.len() > start {
                accepted.push(r)
            }
        }
        static AUC: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"(?i)\bAUC\s*(?:=|:|of)?\s*(0?\.\d{2,}|1\.0+)\b").unwrap()
        });
        let claims: Vec<f64> = AUC
            .captures_iter(&self.text)
            .filter_map(|m| m[1].parse().ok())
            .collect();
        let candidates: Vec<_> = self
            .lines
            .iter()
            .filter(|p| {
                p.windows(2).all(|s| s[1].1 >= s[0].1)
                    && self
                        .frames
                        .iter()
                        .any(|r| r.iter().zip(bounds(p)).all(|(x, y)| (x - y).abs() < 1.))
            })
            .collect();
        if let ([p], [claim]) = (candidates.as_slice(), claims.as_slice()) {
            let auc: f64 = normalize(p)
                .windows(2)
                .map(|s| (s[1].0 - s[0].0) * (s[1].1 + s[0].1) / 2.)
                .sum();
            if (auc - claim).abs() > 0.025 {
                out.findings.push(Finding::new(
                    "roc_auc",
                    Tier::Medium,
                    json!({"page":page,"bounds":bounds(p),"printed":claim,"trapezoid":auc}),
                ))
            }
        }
        let frames_snapshot = self.frames;
        out.series.extend(self.lines.into_iter().filter_map(|points| {
            let b = bounds(&points);
            if !frames_snapshot.iter().any(|&f| rect_inside(f, b, 6.)) {
                return None;
            }
            Some(Series {
                page,
                bounds: b,
                kind: "trace".into(),
                points,
            })
        }));
        Ok(())
    }
}
fn area([a, b, c, d]: Rect) -> f64 {
    (c - a) * (d - b)
}

pub fn extract(bytes: &[u8]) -> Result<Features> {
    let doc = Document::load_mem(bytes)?;
    let mut out = Features::default();
    let mut forms: BTreeMap<ObjectId, Vec<(u32, Rect, Rect)>> = BTreeMap::new();
    let pages = doc.get_pages();
    let page_count = pages.len();
    for (page, id) in pages {
        let (dict, ids) = doc.get_page_resources(id)?;
        let mut resources: Vec<_> = dict.into_iter().collect();
        resources.extend(ids.into_iter().filter_map(|id| doc.get_dictionary(id).ok()));
        let mb = page_media_box(&doc, id);
        let mut p = Page {
            media_box: mb,
            ..Default::default()
        };
        p.interpret(
            &doc,
            &resources,
            &doc.get_page_content_with_limit(id, LIMIT)?,
            ID,
            0,
        )?;
        for (id, r) in p.forms.drain(..) {
            let uses = forms.entry(id).or_default();
            if !uses
                .iter()
                .any(|(n, b, _)| *n == page && inside(*b, ((r[0] + r[2]) / 2., (r[1] + r[3]) / 2.)))
            {
                uses.push((page, r, mb))
            }
        }
        p.finish(page, &mut out)?;
    }
    for (id, uses) in forms {
        let mut distinct_pages: Vec<u32> = uses.iter().map(|(p, _, _)| *p).collect();
        distinct_pages.sort_unstable();
        distinct_pages.dedup();
        if distinct_pages.len() > 3 || !(2..=4).contains(&uses.len()) {
            continue;
        }
        let body: Vec<(u32, Rect)> = uses
            .into_iter()
            .filter(|(_, r, mb)| !is_furniture_rect(*r, *mb))
            .map(|(p, r, _)| (p, r))
            .collect();
        if body.len() < 2 {
            continue;
        }
        let has_valid_pair = body.iter().enumerate().any(|(i, &(p1, r1))| {
            body[i + 1..].iter().any(|&(p2, r2)| {
                if p1 == p2 {
                    !(page_count >= 2 && p1 == 1) && overlap_ratio(r1, r2) <= 0.15
                } else {
                    !rects_near(r1, r2, 4.0)
                }
            })
        });
        if has_valid_pair {
            out.findings.push(Finding::new(
                "shared_form",
                Tier::High,
                json!({"object":id,"placements":body}),
            ))
        }
    }
    Ok(out)
}

fn residual(kind: &str, a: &[Point], b: &[Point]) -> Option<f64> {
    let tol = if kind == "bars" { 0.005 } else { 0.002 };
    let mut worst: f64 = 0.;
    let mut used = vec![false; b.len()];
    for (i, &(x, y)) in a.iter().enumerate() {
        let distance = |(u, v): (f64, f64)| (u - x).abs().max((v - y).abs());
        let j = if kind == "dots" {
            let l = b.partition_point(|p| p.0 < x - tol);
            let h = b.partition_point(|p| p.0 <= x + tol);
            (l..h)
                .filter(|&j| !used[j])
                .min_by(|&j, &k| distance(b[j]).total_cmp(&distance(b[k])))?
        } else {
            i
        };
        used[j] = true;
        worst = worst.max(distance(b[j]));
        if worst > tol {
            return None;
        }
    }
    Some(worst)
}

/// A match under the component-wise tolerance also has a similar centroid.
/// Probe adjacent bins so rounding at a bin boundary cannot hide a clone.
type Bin = (String, usize, i32, i32);
#[derive(Default)]
pub struct Index {
    groups: HashMap<Bin, Vec<(String, Series)>>,
}
impl Index {
    pub fn insert(&mut self, asset: &str, mut series: Series) -> Vec<Finding> {
        series.points = normalize(&series.points);
        let n = series.points.len();
        if n == 0 {
            return vec![];
        }
        let (x, y) = series
            .points
            .iter()
            .fold((0., 0.), |(x, y), p| (x + p.0, y + p.1));
        let bin = |v: f64| (v * 100. / n as f64).floor() as i32;
        let (i, j) = (bin(x), bin(y));
        let mut hits = vec![];
        for u in i - 1..=i + 1 {
            for v in j - 1..=j + 1 {
                let Some(group) = self.groups.get(&(series.kind.clone(), n, u, v)) else {
                    continue;
                };
                for (other, prev) in group {
                    if other == asset {
                        if prev.page == series.page
                            && (prev.bounds == series.bounds
                                || overlap_ratio(prev.bounds, series.bounds) > 0.15)
                        {
                            continue;
                        }
                        if prev.page != series.page && rects_near(prev.bounds, series.bounds, 4.0) {
                            continue;
                        }
                    }
                    if let Some(delta) = residual(&series.kind, &prev.points, &series.points) {
                        hits.push(Finding::new(
                            &format!("{}_clone", series.kind),
                            Tier::High,
                            json!({"other":other,"pages":[prev.page,series.page],
                                "bounds":[prev.bounds,series.bounds],"n":n,"max_residual":delta}),
                        ));
                    }
                }
            }
        }
        self.groups
            .entry((series.kind.clone(), n, i, j))
            .or_default()
            .push((asset.to_owned(), series));
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::{Stream, dictionary};
    fn pdf(raw: &str) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let content = doc.add_object(Stream::new(dictionary! {}, raw.as_bytes().to_vec()));
        let page=doc.add_object(dictionary!{"Type"=>"Page","Parent"=>pages,"Contents"=>content,"Resources"=>dictionary!{}});
        doc.objects.insert(pages,dictionary!{"Type"=>"Pages","Kids"=>vec![page.into()],"Count"=>1,"MediaBox"=>vec![0.into(),0.into(),600.into(),600.into()]}.into());
        let root = doc.add_object(dictionary! {"Type"=>"Catalog","Pages"=>pages});
        doc.trailer.set("Root", root);
        let mut bytes = vec![];
        doc.save_to(&mut bytes).unwrap();
        bytes
    }
    #[test]
    fn roc_and_cross_paper() {
        let p = "0 0 100 100 re S 0 0 m 2 25 l 4 30 l 7 50 l 10 52 l 20 70 l 30 74 l 55 83 l 65 92 l 98 99 l 100 100 l S BT (AUC = 0.51) Tj ET";
        let a = extract(&pdf(p)).unwrap();
        assert_eq!(a.findings[0].rule, "roc_auc");
        let b = extract(&pdf(&format!("2 0 0 3 20 20 cm {p}"))).unwrap();
        let mut index = Index::default();
        index.insert("a", a.series.into_iter().next().unwrap());
        assert_eq!(
            index.insert("b", b.series.into_iter().next().unwrap())[0].rule,
            "trace_clone"
        );
    }
    #[test]
    fn no_axes_or_regular_grid_hits() {
        assert!(
            extract(&pdf(
                "0 0 m 1 1 l 2 2 l 3 3 l 4 4 l 5 5 l 6 6 l 7 7 l 8 8 l 90 90 l S"
            ))
            .unwrap()
            .series
            .is_empty()
        );
    }
    #[test]
    fn affine_dots_and_bars() {
        let mut raw = String::from("0 0 100 100 re S ");
        for (i, y) in [11, 28, 15, 62, 42, 79, 53, 32].iter().enumerate() {
            raw.push_str(&format!("{} {y} 3 3 re f ", 10 + i * 10));
        }
        for (i, (h, e)) in [(20, 3), (55, 6), (39, 4), (60, 9)].into_iter().enumerate() {
            let x = 12 + i * 20;
            raw.push_str(&format!(
                "{} 0 10 {h} re f {x} {h} m {x} {} l S {} {} m {} {} l S ",
                x - 5,
                h + e,
                x - 3,
                h + e,
                x + 3,
                h + e
            ));
        }
        let first = extract(&pdf(&raw)).unwrap();
        let second = extract(&pdf(&format!("1.1 0 0 1.2 120 10 cm {raw}"))).unwrap();
        let mut index = Index::default();
        for s in first.series {
            assert!(index.insert("a", s).is_empty())
        }
        let hits: Vec<_> = second
            .series
            .into_iter()
            .flat_map(|s| index.insert("b", s))
            .collect();
        for k in ["dots_clone", "bars_clone"] {
            assert!(hits.iter().any(|f| f.rule == k), "{k}")
        }
    }
    #[test]
    fn distinct_clouds_do_not_match() {
        let a = [(0., 0.), (0.5, 0.6), (0.5, 0.6), (1., 1.)];
        let mut b = a;
        b[2].1 = 0.9;
        assert!(residual("dots", &a, &b).is_none())
    }
    #[test]
    fn cached_figures() {
        let mut failed = vec![];
        for (path, rule, n, pages) in [
            ("PMC6318225/mmc1.pdf", "shared_form", 0, [10, 10]),
            ("PMC4403443/PMC4403443.pdf", "bars_clone", 4, [2, 7]),
            (
                "PMC11156895/41467_2024_48326_MOESM1_ESM.pdf",
                "dots_clone",
                32,
                [8, 8],
            ),
            ("PMC6661302/PMC6661302.pdf", "dots_clone", 24, [2, 4]),
            ("PMC6981194/PMC6981194.1.pdf", "dots_clone", 12, [6, 6]),
        ] {
            let file = crate::fixture(path);
            if !file.exists() {
                continue;
            }
            let mut a = extract(&std::fs::read(file).unwrap()).unwrap();
            let mut index = Index::default();
            for s in a.series {
                a.findings.extend(index.insert(path, s));
            }
            if !a.findings.iter().any(|f| {
                f.rule == rule
                    && if n == 0 {
                        f.evidence["object"][0] == 1208
                    } else {
                        f.evidence["n"] == n && f.evidence["pages"] == json!(pages)
                    }
            }) {
                failed.push(path);
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }
    #[test]
    fn rejects_frameless_smooth_and_table_vectors() {
        // Frameless trace (schematic) produces no trace series
        let raw_trace = "0 0 m 2 25 l 4 30 l 7 50 l 10 52 l 20 70 l 30 74 l 55 83 l 65 92 l 98 99 l 100 100 l S";
        assert!(extract(&pdf(raw_trace)).unwrap().series.is_empty());
        // Smooth convex parabola inside frame (analytical reference curve) is rejected
        let mut parabola = String::from("0 0 120 120 re S 5 5 m ");
        for i in 1..20 {
            parabola.push_str(&format!("{} {} l ", 5 + i * 5, 5 + i * i / 4));
        }
        parabola.push('S');
        assert!(extract(&pdf(&parabola)).unwrap().series.is_empty());
        // Narrow 2-column table dots inside frame are rejected (xs < 6)
        let mut col = String::from("0 0 60 160 re S ");
        for i in 0..16 {
            col.push_str(&format!("{} {} 3 3 re f ", 10 + (i % 2) * 15, 10 + i * 9));
        }
        assert!(extract(&pdf(&col)).unwrap().series.is_empty());
    }
}
