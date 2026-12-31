//! Geometry for `reader_brief.image_compare.align`, shared in spirit with
//! `web/src/components/imageTransform.ts`: the link preview must frame panel A and the transformed
//! panel B exactly as the web stepper does on its "Crop overlap" stage.
//!
//! `matrix` is an SVG affine `[a, b, c, d, e, f]` mapping panel B pixels onto panel A pixels
//! (`x' = a·x + c·y + e`, `y' = b·x + d·y + f`).

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;

pub type Mat = [f64; 6];
type Pt = (f64, f64);

const ANGLE_MIN_DEG: f64 = 1.0;
const SCALE_MIN: f64 = 0.03;
const CROP_MAX_FRACTION: f64 = 0.92;
const MAX_COLOR_COEFFICIENT: f64 = 16.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SharedChannels {
    pub fe_color_matrix_a: Vec<f64>,
    pub fe_color_matrix_b: Vec<f64>,
    note: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GammaCurve {
    pub r: [f64; 3],
    pub g: [f64; 3],
    pub b: [f64; 3],
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToneTable {
    pub r: Vec<f64>,
    pub g: Vec<f64>,
    pub b: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DiffBox {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    label: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EditMask {
    pub grid_w: usize,
    pub grid_h: usize,
    pub bits: String,
    pub edited_frac: f64,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ColorMatch {
    pub table: Option<ToneTable>,
    pub gamma: Option<GammaCurve>,
    pub fe_color_matrix: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlurMatch {
    pub target: String,
    pub sigma: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LocalWarp {
    pub grid_w: usize,
    pub grid_h: usize,
    pub dx: Vec<f64>,
    pub dy: Vec<f64>,
    pub peak_px: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShadingMatch {
    pub grid_w: usize,
    pub grid_h: usize,
    pub gain: Vec<f64>,
}

/// Rows written before `color_match` existed carry only the first six keys and stay valid.
#[derive(Debug, Clone, Deserialize)]
pub struct AlignSpec {
    pub a_w: f64,
    pub a_h: f64,
    pub b_w: f64,
    pub b_h: f64,
    pub matrix: Mat,
    pub homography: Option<[f64; 9]>,
    pub diff_boxes: Option<Vec<DiffBox>>,
    pub edit_mask: Option<EditMask>,
    pub blur_match: Option<BlurMatch>,
    pub local_warp: Option<LocalWarp>,
    pub shared_channels: Option<SharedChannels>,
    pub color_match: Option<ColorMatch>,
    pub shading_match: Option<ShadingMatch>,
}

impl AlignSpec {
    /// Parses and validates an `align` JSON value; `None` when it is absent or malformed.
    pub fn parse(raw: &serde_json::Value) -> Option<Self> {
        let spec: AlignSpec = serde_json::from_value(raw.clone()).ok()?;
        let sizes = [spec.a_w, spec.a_h, spec.b_w, spec.b_h];
        if !sizes.iter().all(|v| v.is_finite() && *v > 0.0) {
            return None;
        }
        let m = spec.matrix;
        if !m.iter().all(|v| v.is_finite()) || (m[0] * m[3] - m[1] * m[2]).abs() < 1e-6 {
            return None;
        }
        if raw.get("homography").is_some() {
            let [a,b,c,d,e,f,g,h,i] = spec.homography?;
            let det = a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);
            if !det.is_finite() || det.abs() < 1e-6 || (i-1.).abs() >= 1e-6
                || 1. + (g*spec.b_w).min(0.) + (h*spec.b_h).min(0.) <= 0.1 {
                return None;
            }
        }
        if raw.get("diff_boxes").is_some() && raw.get("edit_mask").is_some() {
            return None;
        }
        if let Some(raw_boxes) = raw.get("diff_boxes") {
            let boxes = spec.diff_boxes.as_ref()?;
            if !(1..=8).contains(&boxes.len()) { return None; }
            for (index, b) in boxes.iter().enumerate() {
                if b.x < 0. || b.y < 0. || b.w <= 0. || b.h <= 0.
                    || b.x+b.w > spec.a_w || b.y+b.h > spec.a_h
                    || (raw_boxes[index].get("label").is_some() && b.label.as_ref()?.chars().count() > 40) {
                    return None;
                }
            }
        }
        if let Some(raw_em) = raw.get("edit_mask") {
            if !raw_em.is_object() {
                return None;
            }
            let em = spec.edit_mask.as_ref()?;
            if !(16..=128).contains(&em.grid_w)
                || !(16..=128).contains(&em.grid_h)
                || !em.edited_frac.is_finite()
                || !(0.20..=0.90).contains(&em.edited_frac)
                || (raw_em.get("note").is_some() && em.note.as_ref()?.chars().count() > 160)
                || em.bits.is_empty()
                || em.bits.len() % 4 != 0
            {
                return None;
            }
            let decoded = STANDARD.decode(&em.bits).ok()?;
            if decoded.len() != (em.grid_w * em.grid_h).div_ceil(8) {
                return None;
            }
        }
        for key in ["blur_match", "local_warp", "shading_match"] {
            if let Some(step) = raw.get(key) {
                if !step.is_object() || step.get("note").is_some() && step["note"].as_str()?.chars().count() > 160 {
                    return None;
                }
            }
        }
        if let Some(sh) = &spec.shading_match {
            if !(2..=9).contains(&sh.grid_w) || !(2..=9).contains(&sh.grid_h)
                || sh.gain.len() != sh.grid_w * sh.grid_h
                || sh.gain.iter().any(|x| !x.is_finite() || !(0.25..=4.0).contains(x))
            {
                return None;
            }
        }
        if let Some(blur) = &spec.blur_match {
            if !matches!(blur.target.as_str(), "a" | "b") || !(0.3..=8.).contains(&blur.sigma) {
                return None;
            }
        }
        if let Some(grid) = &spec.local_warp {
            if !(2..=24).contains(&grid.grid_w) || !(2..=24).contains(&grid.grid_h)
                || !(1.5..=40.).contains(&grid.peak_px)
                || [&grid.dx, &grid.dy].iter().any(|v| v.len() != grid.grid_w * grid.grid_h
                    || v.iter().any(|x| !x.is_finite() || x.abs() > 40.)) {
                return None;
            }
        }
        let valid_matrix = |fe: &[f64]| {
            fe.len() == 20 && fe.iter().all(|v| v.is_finite() && v.abs() <= MAX_COLOR_COEFFICIENT)
        };
        if raw.get("shared_channels").is_some() {
            let sc = spec.shared_channels.as_ref()?;
            if !valid_matrix(&sc.fe_color_matrix_a)
                || !valid_matrix(&sc.fe_color_matrix_b)
                || sc.note.chars().count() > 160
            {
                return None;
            }
        }
        if let Some(cm) = &spec.color_match {
            if !valid_matrix(&cm.fe_color_matrix) {
                return None;
            }
            if raw["color_match"].get("table").is_some() {
                let table = cm.table.as_ref()?;
                for values in [&table.r, &table.g, &table.b] {
                    if !(2..=32).contains(&values.len()) || !values.iter().all(|v| (0.0..=1.0).contains(v)) {
                        return None;
                    }
                }
            }
            if raw["color_match"].get("gamma").is_some() {
                let gamma = cm.gamma.as_ref()?;
                for [amp, exp, off] in [gamma.r, gamma.g, gamma.b] {
                    if !(0.05..=6.0).contains(&amp)
                        || !(0.25..=4.0).contains(&exp)
                        || !(-0.5..=0.5).contains(&off)
                    {
                        return None;
                    }
                }
            }
        }
        Some(spec)
    }
}

fn apply(m: &Mat, p: Pt) -> Pt {
    (
        m[0] * p.0 + m[2] * p.1 + m[4],
        m[1] * p.0 + m[3] * p.1 + m[5],
    )
}

/// Sutherland–Hodgman clip of a polygon (either winding) against an axis-aligned rectangle.
fn clip_to_rect(poly: &[Pt], x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Pt> {
    let planes: [Box<dyn Fn(Pt) -> f64>; 4] = [
        Box::new(move |p| p.0 - x0),
        Box::new(move |p| x1 - p.0),
        Box::new(move |p| p.1 - y0),
        Box::new(move |p| y1 - p.1),
    ];
    let mut out = poly.to_vec();
    for dist in &planes {
        let input = std::mem::take(&mut out);
        for i in 0..input.len() {
            let cur = input[i];
            let prev = input[(i + input.len() - 1) % input.len()];
            let (dc, dp) = (dist(cur), dist(prev));
            if (dc >= 0.0) != (dp >= 0.0) {
                let t = dp / (dp - dc);
                out.push((prev.0 + (cur.0 - prev.0) * t, prev.1 + (cur.1 - prev.1) * t));
            }
            if dc >= 0.0 {
                out.push(cur);
            }
        }
        if out.is_empty() {
            return out;
        }
    }
    out
}

fn polygon_area(poly: &[Pt]) -> f64 {
    let mut s = 0.0;
    for i in 0..poly.len() {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % poly.len()];
        s += x0 * y1 - x1 * y0;
    }
    s.abs() / 2.0
}

fn y_range_at(poly: &[Pt], x: f64) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..poly.len() {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % poly.len()];
        if x < x0.min(x1) - 1e-9 || x > x0.max(x1) + 1e-9 {
            continue;
        }
        if (x1 - x0).abs() < 1e-12 {
            lo = lo.min(y0).min(y1);
            hi = hi.max(y0).max(y1);
        } else {
            let y = y0 + (y1 - y0) * (x - x0) / (x1 - x0);
            lo = lo.min(y);
            hi = hi.max(y);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Largest axis-aligned rectangle inside a convex polygon (see the TypeScript twin for the argument).
fn largest_inscribed_rect(poly: &[Pt]) -> Option<Rect> {
    const SAMPLES: usize = 96;
    if poly.len() < 3 {
        return None;
    }
    let min_x = poly.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = poly.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    if max_x - min_x < 1e-9 {
        return None;
    }
    let mut xs: Vec<f64> = poly.iter().map(|p| p.0).collect();
    xs.extend((0..=SAMPLES).map(|i| min_x + (max_x - min_x) * i as f64 / SAMPLES as f64));
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.dedup();
    let ranges: Vec<Option<(f64, f64)>> = xs.iter().map(|&x| y_range_at(poly, x)).collect();
    let (mut best, mut best_area) = (None, 0.0);
    for i in 0..xs.len() {
        let Some(ri) = ranges[i] else { continue };
        for j in i + 1..xs.len() {
            let Some(rj) = ranges[j] else { continue };
            let (lo, hi) = (ri.0.max(rj.0), ri.1.min(rj.1));
            let w = xs[j] - xs[i];
            let area = w * (hi - lo);
            if hi > lo && area > best_area {
                best_area = area;
                best = Some(Rect {
                    x: xs[i],
                    y: lo,
                    w,
                    h: hi - lo,
                });
            }
        }
    }
    best
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Flip {
    None,
    Horizontal,
    Vertical,
}

#[derive(Debug, Clone, Copy)]
pub struct Decomposition {
    pub flip: Flip,
    /// Degrees, SVG convention (y down): positive turns panel B clockwise on screen.
    pub angle_deg: f64,
    pub sx: f64,
    pub sy: f64,
    pub shear: f64,
}

fn normalize_deg(mut d: f64) -> f64 {
    while d <= -180.0 {
        d += 360.0;
    }
    while d > 180.0 {
        d -= 360.0;
    }
    d
}

/// RQ split of the (already un-mirrored) matrix [[a, c], [b, d]] into U · R(θ), U = [[sx, h], [0, sy]].
fn rq(a: f64, b: f64, c: f64, d: f64) -> (f64, f64, f64, f64) {
    let sy = b.hypot(d);
    let (cs, sn) = (d / sy, b / sy);
    let sx = a * cs - c * sn;
    let h = a * sn + c * cs;
    (normalize_deg(sn.atan2(cs).to_degrees()), sx, sy, h / sy)
}

pub fn decompose(m: &Mat) -> Decomposition {
    let [a, b, c, d, ..] = *m;
    if a * d - b * c >= 0.0 {
        let (angle_deg, sx, sy, shear) = rq(a, b, c, d);
        return Decomposition {
            flip: Flip::None,
            angle_deg,
            sx,
            sy,
            shear,
        };
    }
    let h = rq(-a, -b, c, d);
    let v = rq(a, b, -c, -d);
    let (flip, (angle_deg, sx, sy, shear)) = if v.0.abs() < h.0.abs() - 1e-9 {
        (Flip::Vertical, v)
    } else {
        (Flip::Horizontal, h)
    };
    Decomposition {
        flip,
        angle_deg,
        sx,
        sy,
        shear,
    }
}

/// What the preview needs from the plan: the shared framing and the disclosure text.
#[derive(Debug, Clone)]
pub struct AlignPlan {
    pub viewport: Rect,
    /// e.g. "rotated 8.9° clockwise, cropped to overlap"
    pub summary: String,
}

fn fmt(n: f64, digits: usize) -> String {
    let s = format!("{n:.digits$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        s
    }
}

/// Mirrors `buildTransformPlan` in imageTransform.ts. `None` when the panels share no pixels.
pub fn plan(spec: &AlignSpec) -> Option<AlignPlan> {
    let m = spec.matrix;
    let dec = decompose(&m);
    let corners = [
        (0.0, 0.0),
        (spec.b_w, 0.0),
        (spec.b_w, spec.b_h),
        (0.0, spec.b_h),
    ]
    .map(|p| apply(&m, p));
    let poly = clip_to_rect(&corners, 0.0, 0.0, spec.a_w, spec.a_h);
    let area = polygon_area(&poly);
    if poly.len() < 3 || area <= 1e-6 {
        return None;
    }
    let xs = poly.iter().map(|p| p.0);
    let ys = poly.iter().map(|p| p.1);
    let (min_x, max_x) = (
        xs.clone().fold(f64::INFINITY, f64::min),
        xs.fold(f64::NEG_INFINITY, f64::max),
    );
    let (min_y, max_y) = (
        ys.clone().fold(f64::INFINITY, f64::min),
        ys.fold(f64::NEG_INFINITY, f64::max),
    );
    let bbox = Rect {
        x: min_x,
        y: min_y,
        w: max_x - min_x,
        h: max_y - min_y,
    };
    let rectangular = area >= bbox.w * bbox.h * (1.0 - 1e-6);
    let mut viewport = if rectangular {
        bbox
    } else {
        largest_inscribed_rect(&poly)?
    };
    if !rectangular {
        // Keep antialiased edge pixels of either panel out of the frame.
        let inset = 0.75_f64.min(viewport.w / 8.0).min(viewport.h / 8.0);
        viewport = Rect {
            x: viewport.x + inset,
            y: viewport.y + inset,
            w: viewport.w - 2.0 * inset,
            h: viewport.h - 2.0 * inset,
        };
    }
    let frac_a = area / (spec.a_w * spec.a_h);
    let frac_b = area / ((m[0] * m[3] - m[1] * m[2]).abs() * spec.b_w * spec.b_h);

    let mut parts: Vec<String> = Vec::new();
    match dec.flip {
        Flip::Horizontal => parts.push("mirrored".into()),
        Flip::Vertical => parts.push("flipped".into()),
        Flip::None => {}
    }
    if dec.angle_deg.abs() >= ANGLE_MIN_DEG {
        let turn = if dec.angle_deg > 0.0 {
            "clockwise"
        } else {
            "counter-clockwise"
        };
        let abs = dec.angle_deg.abs();
        parts.push(if (abs - 180.0).abs() <= 1.5 {
            "rotated 180°".into()
        } else if (abs - 90.0).abs() <= 1.5 {
            format!("rotated 90° {turn}")
        } else {
            format!("rotated {}° {turn}", fmt(abs, 1))
        });
    }
    if (dec.sx - 1.0).abs().max((dec.sy - 1.0).abs()) >= SCALE_MIN || dec.shear.abs() >= SCALE_MIN {
        parts.push(
            if (dec.sx - dec.sy).abs() > 0.04 || dec.shear.abs() >= SCALE_MIN {
                "stretched".into()
            } else {
                "scaled".into()
            },
        );
    }
    parts.push(
        if frac_a < CROP_MAX_FRACTION || frac_b < CROP_MAX_FRACTION {
            "cropped to overlap"
        } else {
            "aligned"
        }
        .into(),
    );
    if spec.local_warp.is_some() {
        parts.push("local warp reversed".into());
    }
    if spec.blur_match.is_some() {
        parts.push("blur matched".into());
    }
    if spec.shared_channels.is_some() {
        parts.push("channels isolated".into());
    }
    if spec.color_match.is_some() {
        parts.push("tone matched".into());
    }
    if spec.shading_match.is_some() {
        parts.push("lighting matched".into());
    }
    Some(AlignPlan {
        viewport,
        summary: parts.join(", "),
    })
}

/// SVG matrix taking panel B pixels into a tile that shows `viewport` (panel A pixels) at `scale`.
pub fn tile_matrix(m: &Mat, viewport: Rect, scale: f64) -> Mat {
    [
        scale * m[0],
        scale * m[1],
        scale * m[2],
        scale * m[3],
        scale * (m[4] - viewport.x),
        scale * (m[5] - viewport.y),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(m: Mat, a: (f64, f64), b: (f64, f64)) -> AlignSpec {
        AlignSpec {
            a_w: a.0,
            a_h: a.1,
            b_w: b.0,
            b_h: b.1,
            matrix: m,
            homography: None,
            diff_boxes: None,
            edit_mask: None,
            blur_match: None,
            local_warp: None,
            shared_channels: None,
            color_match: None,
            shading_match: None,
        }
    }
    fn rot(deg: f64) -> [f64; 4] {
        let t = deg.to_radians();
        [t.cos(), t.sin(), -t.sin(), t.cos()]
    }
    fn near(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "{a} !≈ {b}");
    }
    const S10111: Mat = [0.98791, 0.1554, -0.1554, 0.98791, 137.74, -313.27];

    #[test]
    fn local_warp_and_blur() {
        let mut raw = serde_json::json!({"a_w":100,"a_h":100,"b_w":100,"b_h":100,"matrix":[1,0,0,1,0,0],
            "local_warp":{"grid_w":2,"grid_h":2,"peak_px":4,"dx":[0,4,0,0],"dy":[0,0,0,0]},
            "blur_match":{"target":"b","sigma":2}});
        let summary = plan(&AlignSpec::parse(&raw).unwrap()).unwrap().summary;
        assert!(summary.contains("local warp reversed, blur matched"));
        raw["local_warp"]["grid_w"] = 3.into();
        assert!(AlignSpec::parse(&raw).is_none());
        raw["local_warp"]["grid_w"] = 2.into();
        raw["blur_match"]["sigma"] = 9.into();
        assert!(AlignSpec::parse(&raw).is_none());
    }

    #[test]
    fn shared_channels_and_gamma() {
        let fe = vec![16.0; 20];
        let raw = json!({
            "a_w":100,"a_h":100,"b_w":100,"b_h":100,"matrix":[1,0,0,1,0,0],
            "shared_channels":{"fe_color_matrix_a":fe,"fe_color_matrix_b":fe,"note":"red"},
            "color_match":{"fe_color_matrix":fe,"gamma":{"r":[0.05,4,-0.5],"g":[6,0.25,0.5],"b":[1,1,0]}}
        });
        let spec = AlignSpec::parse(&raw).unwrap();
        assert_eq!(plan(&spec).unwrap().summary, "aligned, channels isolated, tone matched");
        for (path, bad) in [
            ("/shared_channels/fe_color_matrix_a", json!([1])),
            ("/shared_channels/fe_color_matrix_b/0", json!(-16.01)),
            ("/shared_channels/note", json!("a".repeat(161))),
            ("/color_match/gamma", json!(null)),
            ("/color_match/gamma/r", json!([0,1,0])),
            ("/color_match/gamma/g", json!([1,4.1,0])),
            ("/color_match/gamma/b", json!([1,1,-0.51])),
            ("/color_match/gamma/b", json!([1,1])),
        ] {
            let mut invalid = raw.clone();
            *invalid.pointer_mut(path).unwrap() = bad;
            assert!(AlignSpec::parse(&invalid).is_none(), "{path}");
        }
    }

    #[test]
    fn parses_every_existing_shape_and_the_optional_color_match() {
        let old = json!({"a_w":948,"a_h":768,"b_w":954,"b_h":768,"matrix":S10111,"note":"Aligned for overlay (rot +9°)"});
        assert!(AlignSpec::parse(&old).unwrap().color_match.is_none());
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        ];
        let mut with = old.clone();
        with["color_match"] = json!({"fe_color_matrix": identity, "note": "inverted polarity"});
        assert_eq!(
            AlignSpec::parse(&with)
                .unwrap()
                .color_match
                .unwrap()
                .fe_color_matrix
                .len(),
            20
        );
    }

    #[test]
    fn rejects_malformed_align_payloads() {
        let ok = json!({"a_w":10,"a_h":10,"b_w":10,"b_h":10,"matrix":[1,0,0,1,0,0]});
        assert!(AlignSpec::parse(&ok).is_some());
        for (key, bad) in [
            ("a_w", json!(0)),
            ("b_h", json!(-2)),
            ("matrix", json!([1, 0, 0, 1, 0])),
            ("matrix", json!([1, 1, 1, 1, 0, 0])),
            ("matrix", json!("x")),
            ("color_match", json!({"fe_color_matrix": [1, 2, 3]})),
            ("color_match", json!({})),
            ("color_match", json!({"fe_color_matrix": vec![99.0; 20]})),
        ] {
            let mut v = ok.clone();
            v[key] = bad.clone();
            assert!(AlignSpec::parse(&v).is_none(), "{key}={bad}");
        }
        assert!(AlignSpec::parse(&json!(null)).is_none());
    }

    #[test]
    fn decomposition_recovers_each_transform_class() {
        let r = rot(-8.9);
        let d = decompose(&[r[0], r[1], r[2], r[3], 0.0, 0.0]);
        assert_eq!(d.flip, Flip::None);
        near(d.angle_deg, -8.9, 1e-9);
        near(d.sx, 1.0, 1e-9);
        let d = decompose(&[-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(d.flip, Flip::Horizontal);
        near(d.angle_deg, 0.0, 1e-9);
        let d = decompose(&[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]);
        assert_eq!(d.flip, Flip::Vertical);
        near(d.angle_deg, 0.0, 1e-9);
        let r = rot(90.0);
        near(
            decompose(&[r[0], r[1], r[2], r[3], 0.0, 0.0]).angle_deg,
            90.0,
            1e-9,
        );
        let r = rot(180.0);
        near(
            decompose(&[r[0], r[1], r[2], r[3], 0.0, 0.0])
                .angle_deg
                .abs(),
            180.0,
            1e-9,
        );
        let d = decompose(&[1.11, 0.0, 0.0, 0.99, 0.0, 0.0]);
        near(d.sx, 1.11, 1e-9);
        near(d.sy, 0.99, 1e-9);
    }

    #[test]
    fn pure_shift_frames_the_exact_shared_rectangle() {
        let p = plan(&spec(
            [1.0, 0.0, 0.0, 1.0, 50.0, 30.0],
            (200.0, 150.0),
            (200.0, 150.0),
        ))
        .unwrap();
        assert_eq!(
            p.viewport,
            Rect {
                x: 50.0,
                y: 30.0,
                w: 150.0,
                h: 120.0
            }
        );
        assert_eq!(p.summary, "cropped to overlap");
    }

    #[test]
    fn matches_the_typescript_plan_for_finding_10111() {
        // Values from imageTransform.ts buildTransformPlan on the production payload.
        let p = plan(&spec(S10111, (948.0, 768.0), (954.0, 768.0))).unwrap();
        near(p.viewport.x, 89.2120718486502, 0.05);
        near(p.viewport.y, 0.75, 1e-6);
        near(p.viewport.w, 858.0379281513498, 0.1);
        near(p.viewport.h, 454.9669010801391, 0.1);
        assert_eq!(p.summary, "rotated 8.9° clockwise, cropped to overlap");
    }

    #[test]
    fn summaries_cover_mirror_scale_stretch_and_tone() {
        let s = |m: Mat, a: (f64, f64), b: (f64, f64)| plan(&spec(m, a, b)).unwrap().summary;
        assert_eq!(
            s(
                [-0.9697, -0.00043, -0.00043, 0.9697, 188.82, 0.5],
                (189.0, 160.0),
                (193.0, 161.0)
            ),
            "mirrored, scaled, aligned"
        );
        assert_eq!(
            s(
                [0.01222, -0.98194, 0.95746, 0.0132, 14.66, 142.65],
                (227.0, 154.0),
                (227.0, 154.0)
            ),
            "rotated 90° counter-clockwise, scaled, cropped to overlap"
        );
        assert_eq!(
            s(
                [0.97544, -7e-5, 0.00024, 1.10829, 34.21, -25.63],
                (540.0, 355.0),
                (534.0, 355.0)
            ),
            "stretched, cropped to overlap"
        );
        assert_eq!(
            s([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], (10.0, 10.0), (10.0, 10.0)),
            "aligned"
        );
        let r = rot(180.0);
        assert_eq!(
            s(
                [r[0], r[1], r[2], r[3], 200.0, 150.0],
                (200.0, 150.0),
                (200.0, 150.0)
            ),
            "rotated 180°, aligned"
        );
        let mut toned = spec([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], (10.0, 10.0), (10.0, 10.0));
        toned.color_match = Some(ColorMatch {
            gamma: None,
            table: None,
            fe_color_matrix: vec![0.0; 20],
        });
        assert_eq!(plan(&toned).unwrap().summary, "aligned, tone matched");
    }

    #[test]
    fn viewport_lies_inside_both_panels_for_rotations_and_mirrors() {
        let cases: Vec<(Mat, (f64, f64), (f64, f64))> = vec![
            (S10111, (948.0, 768.0), (954.0, 768.0)),
            (
                [0.01222, -0.98194, 0.95746, 0.0132, 14.66, 142.65],
                (227.0, 154.0),
                (227.0, 154.0),
            ),
            (
                [-0.9697, -0.00043, -0.00043, 0.9697, 188.82, 0.5],
                (189.0, 160.0),
                (193.0, 161.0),
            ),
            (
                [0.99996, -2e-5, 2e-5, 0.99996, -1.81, -0.82],
                (742.0, 739.0),
                (742.0, 741.0),
            ),
        ];
        for (m, a, b) in cases {
            let p = plan(&spec(m, a, b)).unwrap();
            let v = p.viewport;
            // Invert the matrix and check the four corners land inside panel B.
            let det = m[0] * m[3] - m[1] * m[2];
            let inv = |x: f64, y: f64| {
                let (x, y) = (x - m[4], y - m[5]);
                ((m[3] * x - m[2] * y) / det, (-m[1] * x + m[0] * y) / det)
            };
            for (x, y) in [
                (v.x, v.y),
                (v.x + v.w, v.y),
                (v.x, v.y + v.h),
                (v.x + v.w, v.y + v.h),
            ] {
                assert!(
                    x >= -0.01 && x <= a.0 + 0.01 && y >= -0.01 && y <= a.1 + 0.01,
                    "inside A {m:?}"
                );
                let (bx, by) = inv(x, y);
                assert!(
                    bx >= -0.01 && bx <= b.0 + 0.01 && by >= -0.01 && by <= b.1 + 0.01,
                    "inside B {m:?} {bx},{by}"
                );
            }
        }
    }

    #[test]
    fn disjoint_panels_have_no_plan() {
        assert!(
            plan(&spec(
                [1.0, 0.0, 0.0, 1.0, 500.0, 500.0],
                (100.0, 100.0),
                (10.0, 10.0)
            ))
            .is_none()
        );
    }

    #[test]
    fn tile_matrix_lands_the_viewport_origin_at_zero() {
        let v = Rect {
            x: 50.0,
            y: 30.0,
            w: 150.0,
            h: 120.0,
        };
        let t = tile_matrix(&[1.0, 0.0, 0.0, 1.0, 50.0, 30.0], v, 2.0);
        assert_eq!(t, [2.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn validates_projective_and_photometric_extensions() {
        let mut row = serde_json::json!({
            "a_w":100,"a_h":100,"b_w":100,"b_h":100,"matrix":[1,0,0,1,0,0],
            "homography":[1,0,0,0,1,0,0.002,0,1],
            "diff_boxes":[{"x":0,"y":0,"w":20,"h":30}],
            "color_match":{"fe_color_matrix":vec![0.;20],"table":{"r":[0,1,0],"g":[0,1],"b":[1,0]}}
        });
        assert!(AlignSpec::parse(&row).is_some());
        for (path, value) in [("/homography/6",-0.01), ("/homography/0",0.), ("/diff_boxes/0/w",101.), ("/color_match/table/r/0",1.1)] {
            let mut invalid = row.clone();
            *invalid.pointer_mut(path).unwrap() = value.into();
            assert!(AlignSpec::parse(&invalid).is_none());
        }
        row["diff_boxes"] = serde_json::json!([]);
        assert!(AlignSpec::parse(&row).is_none());
    }

    #[test]
    fn validates_edit_mask_and_mutual_exclusion() {
        let bits_16x16 = STANDARD.encode(vec![0xffu8; 32]);
        let raw = json!({
            "a_w": 629, "a_h": 477, "b_w": 629, "b_h": 477, "matrix": [1, 0, 0, 1, 0, 0],
            "edit_mask": {
                "grid_w": 16,
                "grid_h": 16,
                "bits": bits_16x16,
                "edited_frac": 0.76,
                "note": "76% of the image was painted over; 24% stays pixel-identical"
            }
        });
        let parsed = AlignSpec::parse(&raw).unwrap();
        let em = parsed.edit_mask.as_ref().unwrap();
        assert_eq!(em.grid_w, 16);
        assert_eq!(em.grid_h, 16);
        assert!((em.edited_frac - 0.76).abs() < 1e-9);

        let mut both = raw.clone();
        both["diff_boxes"] = json!([{"x": 0, "y": 0, "w": 20, "h": 20}]);
        assert!(AlignSpec::parse(&both).is_none(), "diff_boxes and edit_mask are mutually exclusive");

        for (path, bad) in [
            ("/edit_mask/grid_w", json!(15)),
            ("/edit_mask/grid_h", json!(129)),
            ("/edit_mask/edited_frac", json!(0.19)),
            ("/edit_mask/edited_frac", json!(0.91)),
            ("/edit_mask/bits", json!("")),
            ("/edit_mask/bits", json!("not-valid-base64!")),
            ("/edit_mask/bits", json!(STANDARD.encode(vec![0u8; 31]))),
            ("/edit_mask/bits", json!(STANDARD.encode(vec![0u8; 33]))),
            ("/edit_mask/note", json!("x".repeat(161))),
            ("/edit_mask/note", json!(null)),
        ] {
            let mut invalid = raw.clone();
            *invalid.pointer_mut(path).unwrap() = bad;
            assert!(AlignSpec::parse(&invalid).is_none(), "{path}");
        }
    }
}
