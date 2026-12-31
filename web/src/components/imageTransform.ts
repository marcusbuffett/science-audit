// Pure geometry for the "make panel B look like panel A" explainer.
//
// `align.matrix` is an SVG affine [a, b, c, d, e, f] mapping panel B native pixels onto panel A
// native pixels:  x' = a·x + c·y + e,  y' = b·x + d·y + f.
//
// The linear part is split exactly into  L = U · R(θ) · F  — mirror first, then rotate, then scale
// or stretch along panel A's axes — so each stage is a transform a reader can recognise. Everything
// the explainer draws (web stepper, video frames, link previews) derives from this one module so all
// of them show the same panels in the same framing.

export type Pt = [number, number]
export type Mat6 = [number, number, number, number, number, number]
export interface Rect { x: number; y: number; w: number; h: number }

type GammaCurve = [amplitude: number, exponent: number, offset: number]
export type Gamma = Record<'r' | 'g' | 'b', GammaCurve>

interface SharedChannels {
  fe_color_matrix_a: number[]
  fe_color_matrix_b: number[]
  note: string
}

export type ToneTable = Record<'r' | 'g' | 'b', number[]>

export function sampleTable(knots: number[], value: number) {
  const x = Math.max(0, Math.min(1, value)) * (knots.length - 1)
  const i = Math.min(Math.floor(x), knots.length - 2)
  return lerp(knots[i], knots[i + 1], x - i)
}

export interface ColorMatch {
  /** 4×5 SVG feColorMatrix (row-major, offsets in the 5th column on a 0–1 scale), mapping B's sRGB to A's. */
  fe_color_matrix: number[]
  gamma?: Gamma
  table?: ToneTable
  note?: string
}

export type BlurMatch = { target: 'a' | 'b'; sigma: number; note?: string }
export type LocalWarp = { grid_w: number; grid_h: number; dx: number[]; dy: number[]; peak_px: number; note?: string }
export type ShadingMatch = { grid_w: number; grid_h: number; gain: number[]; note?: string }
export interface EditMask {
  grid_w: number
  grid_h: number
  /** Standard base64 of row-major MSB-first packed bitmask (length = ceil(grid_w * grid_h / 8)); 1 = edited, 0 = unchanged base. */
  bits: string
  edited_frac: number
  note?: string
}

export interface ImageCompareAlign {
  a_w: number
  a_h: number
  b_w: number
  b_h: number
  matrix: Mat6
  homography?: number[]
  diff_boxes?: (Rect & { label?: string })[]
  edit_mask?: EditMask
  /** Human-readable alignment disclosure, e.g. "Aligned for overlay · scale 0.91× · shift (−38, +4 px)" */
  note?: string
  local_warp?: LocalWarp
  blur_match?: BlurMatch
  shared_channels?: SharedChannels
  color_match?: ColorMatch
  shading_match?: ShadingMatch
}

export const IDENTITY: Mat6 = [1, 0, 0, 1, 0, 0]
export const IDENTITY_COLOR = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0]

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

const validMatrix = (m: unknown) =>
  Array.isArray(m) && m.length === 20 && m.every(v => finite(v) && Math.abs(v) <= 16)

function validCurve(curve: unknown) {
  if (!Array.isArray(curve) || curve.length !== 3 || !curve.every(finite)) return false
  const [amp, exp, off] = curve
  return amp >= 0.05 && amp <= 6 && exp >= 0.25 && exp <= 4 && Math.abs(off) <= 0.5
}

const B64_ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
const B64_LOOKUP = new Int8Array(128).fill(-1)
for (let i = 0; i < B64_ALPHA.length; i++) B64_LOOKUP[B64_ALPHA.charCodeAt(i)] = i

/** Strictly decode row-major MSB-first edit_mask bits into packed bytes, or null if malformed. */
export function decodeEditMaskBits(mask: Pick<EditMask, 'grid_w' | 'grid_h' | 'bits'>): Uint8Array | null {
  const { grid_w, grid_h, bits } = mask
  if (!Number.isInteger(grid_w) || !Number.isInteger(grid_h) || grid_w < 16 || grid_w > 128 || grid_h < 16 || grid_h > 128) {
    return null
  }
  if (typeof bits !== 'string' || bits.length === 0 || bits.length % 4 !== 0) return null
  const expected = Math.ceil((grid_w * grid_h) / 8)
  let pad = 0
  if (bits.endsWith('==')) pad = 2
  else if (bits.endsWith('=')) pad = 1
  const outLen = (bits.length / 4) * 3 - pad
  if (outLen !== expected) return null
  const out = new Uint8Array(outLen)
  let o = 0
  for (let i = 0; i < bits.length; i += 4) {
    const c0 = bits.charCodeAt(i)
    const c1 = bits.charCodeAt(i + 1)
    const c2 = bits.charCodeAt(i + 2)
    const c3 = bits.charCodeAt(i + 3)
    const v0 = c0 < 128 ? B64_LOOKUP[c0] : -1
    const v1 = c1 < 128 ? B64_LOOKUP[c1] : -1
    const isLast = i + 4 === bits.length
    const v2 = c2 === 61 && isLast && pad === 2 ? 0 : (c2 < 128 ? B64_LOOKUP[c2] : -1)
    const v3 = c3 === 61 && isLast && pad >= 1 ? 0 : (c3 < 128 ? B64_LOOKUP[c3] : -1)
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return null
    if (isLast && pad === 1 && (v2 & 0x03) !== 0) return null
    if (isLast && pad === 2 && (v1 & 0x0f) !== 0) return null
    const n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3
    out[o++] = (n >> 16) & 0xff
    if (o < outLen) out[o++] = (n >> 8) & 0xff
    if (o < outLen) out[o++] = n & 0xff
  }
  return out
}

export function editMaskCell(bytes: Uint8Array, gridW: number, x: number, y: number): boolean {
  const idx = y * gridW + x
  return ((bytes[idx >> 3] >> (7 - (idx & 7))) & 1) === 1
}

/** Strict validator. Existing rows carry only {a_w,a_h,b_w,b_h,matrix,note}; `color_match` is optional. */
export function parseImageCompareAlign(raw: unknown): ImageCompareAlign | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const o = raw as Record<string, unknown>
  for (const k of ['a_w', 'a_h', 'b_w', 'b_h'] as const) if (!finite(o[k]) || (o[k] as number) <= 0) return null
  const m = o.matrix
  if (!Array.isArray(m) || m.length !== 6 || !m.every(finite)) return null
  if (Math.abs(m[0] * m[3] - m[1] * m[2]) < 1e-6) return null
  if (o.homography !== undefined) {
    const H = o.homography
    if (!Array.isArray(H) || H.length !== 9 || !H.every(finite)) return null
    const [a,b,c,d,e,f,g,h,i] = H
    const det = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)
    if (!finite(det) || Math.abs(det) < 1e-6 || Math.abs(i-1) >= 1e-6 ||
        1 + Math.min(0, g * Number(o.b_w)) + Math.min(0, h * Number(o.b_h)) <= 0.1) return null
  }
  if (o.diff_boxes !== undefined && o.edit_mask !== undefined) return null
  if (o.diff_boxes !== undefined) {
    const boxes = o.diff_boxes
    if (!Array.isArray(boxes) || boxes.length < 1 || boxes.length > 8) return null
    for (const box of boxes) {
      if (!box || ![box.x, box.y, box.w, box.h].every(finite) || box.x < 0 || box.y < 0 ||
          box.w <= 0 || box.h <= 0 || box.x + box.w > Number(o.a_w) || box.y + box.h > Number(o.a_h) ||
          (box.label !== undefined && (typeof box.label !== 'string' || [...box.label].length > 40))) return null
    }
  }
  if (o.note !== undefined && typeof o.note !== 'string') return null
  const validNote = (v: unknown) => v === undefined || (typeof v === 'string' && [...v].length <= 160)
  if (o.edit_mask !== undefined) {
    const em = o.edit_mask as Record<string, unknown> | null
    if (!em || typeof em !== 'object' || Array.isArray(em)) return null
    if (!finite(em.edited_frac) || em.edited_frac < 0.2 || em.edited_frac > 0.9 || !validNote(em.note)) return null
    if (!decodeEditMaskBits(em as unknown as EditMask)) return null
  }
  if (o.blur_match !== undefined) {
    const blur = o.blur_match as BlurMatch
    if (!blur || !['a', 'b'].includes(blur.target) || !finite(blur.sigma) ||
        blur.sigma < 0.3 || blur.sigma > 8 || !validNote(blur.note)) return null
  }
  if (o.local_warp !== undefined) {
    const grid = o.local_warp as LocalWarp
    if (!grid || ![grid.grid_w, grid.grid_h].every(n => Number.isInteger(n) && n >= 2 && n <= 24) ||
        !finite(grid.peak_px) || grid.peak_px < 1.5 || grid.peak_px > 40 || !validNote(grid.note) ||
        ![grid.dx, grid.dy].every(v => Array.isArray(v) && v.length === grid.grid_w * grid.grid_h &&
          v.every(x => finite(x) && Math.abs(x) <= 40))) return null
  }
  if (o.shared_channels !== undefined) {
    const shared = o.shared_channels as Record<string, unknown> | null
    if (!shared || !validMatrix(shared.fe_color_matrix_a) || !validMatrix(shared.fe_color_matrix_b)) return null
    if (typeof shared.note !== 'string' || shared.note.length > 160) return null
  }
  if (o.color_match !== undefined) {
    const cm = o.color_match as Record<string, unknown> | null
    if (!cm || typeof cm !== 'object' || Array.isArray(cm)) return null
    if (!validMatrix(cm.fe_color_matrix)) return null
    if (cm.table !== undefined) {
      const table = cm.table as Record<string, unknown> | null
      for (const c of ['r', 'g', 'b']) {
        const knots = table?.[c]
        if (!Array.isArray(knots) || knots.length < 2 || knots.length > 32 ||
            !knots.every(v => finite(v) && v >= 0 && v <= 1)) return null
      }
    }
    if (cm.gamma !== undefined) {
      const gamma = cm.gamma as Record<string, unknown> | null
      if (!gamma || !['r', 'g', 'b'].every(c => validCurve(gamma[c]))) return null
    }
    if (cm.note !== undefined && (typeof cm.note !== 'string' || cm.note.length > 160)) return null
  }
  if (o.shading_match !== undefined) {
    const sh = o.shading_match as ShadingMatch
    if (!sh || ![sh.grid_w, sh.grid_h].every(n => Number.isInteger(n) && n >= 2 && n <= 9) ||
        !validNote(sh.note) || !Array.isArray(sh.gain) || sh.gain.length !== sh.grid_w * sh.grid_h ||
        !sh.gain.every(v => finite(v) && v >= 0.25 && v <= 4)) return null
  }
  return o as unknown as ImageCompareAlign
}

// ── affine helpers ───────────────────────────────────────────────────────────

export function apply(m: Mat6, p: Pt): Pt {
  return [m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]]
}

/** m ∘ n: apply `n` first, then `m`. */
export function compose(m: Mat6, n: Mat6): Mat6 {
  return [
    m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1],
    m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
    m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5],
  ]
}

export function invert(m: Mat6): Mat6 {
  const det = m[0] * m[3] - m[1] * m[2]
  const a = m[3] / det, b = -m[1] / det, c = -m[2] / det, d = m[0] / det
  return [a, b, c, d, -(a * m[4] + c * m[5]), -(b * m[4] + d * m[5])]
}

export function lerp(a: number, b: number, t: number) { return a + (b - a) * t }
function lerpMat(m: Mat6, n: Mat6, t: number): Mat6 {
  return m.map((v, i) => lerp(v, n[i], t)) as Mat6
}
function lerpRect(r: Rect, s: Rect, t: number): Rect {
  return { x: lerp(r.x, s.x, t), y: lerp(r.y, s.y, t), w: lerp(r.w, s.w, t), h: lerp(r.h, s.h, t) }
}

/** Smoothstep of `p` between `a` and `b`. */
export function ease(p: number, a: number, b: number) {
  const t = Math.max(0, Math.min(1, (p - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

export function fitRect(w: number, h: number, slot: Rect): Rect {
  const r = Math.min(slot.w / Math.max(1e-9, w), slot.h / Math.max(1e-9, h))
  return { x: slot.x + (slot.w - w * r) / 2, y: slot.y + (slot.h - h * r) / 2, w: w * r, h: h * r }
}

// ── polygon overlap ──────────────────────────────────────────────────────────

/** Sutherland–Hodgman clip of a polygon (either winding) against an axis-aligned rectangle. */
export function clipToRect(poly: Pt[], x0: number, y0: number, x1: number, y1: number): Pt[] {
  const edges: [(p: Pt) => number][] = [
    [p => p[0] - x0], [p => x1 - p[0]], [p => p[1] - y0], [p => y1 - p[1]],
  ]
  let out = poly
  for (const [dist] of edges) {
    const input = out
    out = []
    for (let i = 0; i < input.length; i++) {
      const cur = input[i]
      const prev = input[(i + input.length - 1) % input.length]
      const dc = dist(cur), dp = dist(prev)
      if ((dc >= 0) !== (dp >= 0)) {
        const t = dp / (dp - dc)
        out.push([prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t])
      }
      if (dc >= 0) out.push(cur)
    }
    if (!out.length) return []
  }
  return out
}

export function polygonArea(poly: Pt[]): number {
  let s = 0
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i]
    const [x1, y1] = poly[(i + 1) % poly.length]
    s += x0 * y1 - x1 * y0
  }
  return Math.abs(s) / 2
}

function yRangeAt(poly: Pt[], x: number): [number, number] | null {
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i]
    const [x1, y1] = poly[(i + 1) % poly.length]
    if (x < Math.min(x0, x1) - 1e-9 || x > Math.max(x0, x1) + 1e-9) continue
    if (Math.abs(x1 - x0) < 1e-12) {
      lo = Math.min(lo, y0, y1)
      hi = Math.max(hi, y0, y1)
    } else {
      const y = y0 + ((y1 - y0) * (x - x0)) / (x1 - x0)
      lo = Math.min(lo, y)
      hi = Math.max(hi, y)
    }
  }
  return lo <= hi ? [lo, hi] : null
}

/**
 * Largest axis-aligned rectangle inside a convex polygon. For a convex region the lower boundary is
 * convex and the upper concave, so a rectangle spanning [x0, x1] is limited only by the boundary at
 * its two ends; scanning candidate end pairs is exact up to the sampling of x.
 */
export function largestInscribedRect(poly: Pt[], samples = 96): Rect | null {
  if (poly.length < 3) return null
  const xs = poly.map(p => p[0])
  const minX = Math.min(...xs), maxX = Math.max(...xs)
  if (maxX - minX < 1e-9) return null
  const cand = new Set<number>(xs)
  for (let i = 0; i <= samples; i++) cand.add(minX + ((maxX - minX) * i) / samples)
  const cx = [...cand].sort((a, b) => a - b)
  const ranges = cx.map(x => yRangeAt(poly, x))
  let best: Rect | null = null
  let bestArea = 0
  for (let i = 0; i < cx.length; i++) {
    const ri = ranges[i]
    if (!ri) continue
    for (let j = i + 1; j < cx.length; j++) {
      const rj = ranges[j]
      if (!rj) continue
      const lo = Math.max(ri[0], rj[0])
      const hi = Math.min(ri[1], rj[1])
      const w = cx[j] - cx[i]
      const area = w * (hi - lo)
      if (hi > lo && area > bestArea) {
        bestArea = area
        best = { x: cx[i], y: lo, w, h: hi - lo }
      }
    }
  }
  return best
}

// ── linear decomposition ─────────────────────────────────────────────────────

export type FlipAxis = 'none' | 'horizontal' | 'vertical'
export interface Decomposition {
  flip: FlipAxis
  /** Degrees, SVG convention (y down): positive turns panel B clockwise on screen. */
  angleDeg: number
  sx: number
  sy: number
  /** Shear of the scale stage, relative to its height (0 for similarity transforms). */
  shear: number
  /** Raw shear term of U = [[sx, h], [0, sy]]. */
  h: number
}

function normalizeDeg(d: number) {
  while (d <= -180) d += 360
  while (d > 180) d -= 360
  return d
}

function rq(a: number, b: number, c: number, d: number): Omit<Decomposition, 'flip'> {
  // Rows of the (already un-mirrored) linear part: (a, c) and (b, d).  L = U · R(θ), U = [[sx, h], [0, sy]].
  const sy = Math.hypot(b, d)
  const cs = d / sy
  const sn = b / sy
  const sx = a * cs - c * sn
  const h = a * sn + c * cs
  return { angleDeg: normalizeDeg((Math.atan2(sn, cs) * 180) / Math.PI), sx, sy, h, shear: h / sy }
}

export function decompose(m: Mat6): Decomposition {
  const [a, b, c, d] = m
  if (a * d - b * c >= 0) return { flip: 'none', ...rq(a, b, c, d) }
  const horizontal = rq(-a, -b, c, d)
  const vertical = rq(a, b, -c, -d)
  return Math.abs(vertical.angleDeg) < Math.abs(horizontal.angleDeg) - 1e-9
    ? { flip: 'vertical', ...vertical }
    : { flip: 'horizontal', ...horizontal }
}

// ── steps & plan ─────────────────────────────────────────────────────────────

export type TransformStepKind = 'original' | 'flip' | 'rotate' | 'scale' | 'perspective' | 'crop' | 'warp' | 'blur' | 'channels' | 'color' | 'shading' | 'paste' | 'retouch' | 'compare'
export interface TransformStep { kind: TransformStepKind; label: string; detail: string }

export interface Overlap {
  /** Exact shared region in panel A pixels (convex polygon). */
  polyA: Pt[]
  /** The same region in panel B pixels (M⁻¹ of polyA). */
  polyB: Pt[]
  bbox: Rect
  /** Largest axis-aligned rectangle inside the region, in panel A pixels: both panels have pixels everywhere in it. */
  viewport: Rect
  fracA: number
  fracB: number
  /** True when the region itself is a rectangle (no rotation), so viewport === bbox. */
  rectangular: boolean
}

export interface TransformPlan {
  align: ImageCompareAlign
  decomposition: Decomposition
  /** The stages actually shown as steps (components under their thresholds are folded into the crop/registration step). */
  used: { flip: FlipAxis; angleDeg: number; sx: number; sy: number; h: number }
  overlap: Overlap | null
  /** Framing shown in the crop/compare stages, in panel A pixels. */
  viewport: Rect
  localWarp: LocalWarp | null
  blurMatch: BlurMatch | null
  sharedChannels: SharedChannels | null
  colorMatch: ColorMatch | null
  shadingMatch: ShadingMatch | null
  editMask: EditMask | null
  steps: TransformStep[]
}

const ANGLE_MIN = 1.0
const SCALE_MIN = 0.03
const CROP_MAX_FRACTION = 0.92

function fmt(n: number, digits = 2) {
  return n.toFixed(digits).replace(/\.?0+$/, '')
}
const fmtAngle = (deg: number) => fmt(Math.abs(deg), 1)

export function describeRotation(deg: number): { label: string; detail: string } {
  const abs = Math.abs(deg)
  const turn = deg > 0 ? 'clockwise' : 'counter-clockwise'
  if (Math.abs(abs - 180) <= 1.5) return { label: 'Rotate 180°', detail: 'Rotate panel B 180° (upside down)' }
  if (Math.abs(abs - 90) <= 1.5) {
    return { label: 'Rotate 90° ' + (deg > 0 ? 'CW' : 'CCW'), detail: `Rotate panel B a quarter turn ${turn}` }
  }
  return {
    label: `Rotate ${fmtAngle(deg)}° ${deg > 0 ? 'CW' : 'CCW'}`,
    detail: `Rotate panel B ${fmtAngle(deg)}° ${turn}`,
  }
}

function describeScale(sx: number, sy: number, shear: number) {
  if (Math.abs(sx - sy) > 0.04 || Math.abs(shear) >= SCALE_MIN) {
    const dims = `${fmt(sx)}× wide, ${fmt(sy)}× tall`
    return {
      label: Math.abs(sx - 1) < 0.005 ? `Stretch ${sy.toFixed(1)}×` : `Stretch ${fmt(sx)}× × ${fmt(sy)}×`,
      detail: `Stretch panel B (${dims}${Math.abs(shear) >= SCALE_MIN ? ', slightly sheared' : ''}) to match panel A's proportions`,
    }
  }
  const s = (sx + sy) / 2
  return { label: `Scale ${fmt(s)}×`, detail: `Resize panel B ${fmt(s)}× to match panel A's scale` }
}

function project([a,b,c,d,e,f,g,h,i]: number[], [x,y]: Pt): Pt {
  const w = g*x + h*y + i
  return [(a*x+b*y+c)/w, (d*x+e*y+f)/w]
}

export function inverseProjective([a,b,c,d,e,f,g,h,i]: number[]) {
  return [e*i-f*h,c*h-b*i,b*f-c*e, f*g-d*i,a*i-c*g,c*d-a*f, d*h-e*g,b*g-a*h,a*e-b*d]
}

function stageProjective([a,b,c,d,e,f]: Mat6, H: number[]) {
  const row = (x: number, y: number, z: number) =>
    [0,1,2].map(i => (x*H[i] + y*H[i+3] + z*H[i+6]) / H[8])
  return [...row(a,c,e), ...row(b,d,f), ...row(0,0,1)]
}

export function cssMatrix3d([a,b,c,d,e,f,g,h]: number[]) {
  return `matrix3d(${[a,d,0,g,b,e,0,h,0,0,1,0,c,f,0,1].join(', ')})`
}

function perspective(align: ImageCompareAlign) {
  const H = align.homography
  return H && Math.abs(H[6])*align.b_w + Math.abs(H[7])*align.b_h > 1e-6 ? H : undefined
}

export function buildTransformPlan(align: ImageCompareAlign): TransformPlan {
  const M = align.matrix
  const decomposition = decompose(M)
  const H = perspective(align)
  const used = {
    flip: decomposition.flip,
    angleDeg: !H && Math.abs(decomposition.angleDeg) >= ANGLE_MIN ? decomposition.angleDeg : 0,
    sx: 1, sy: 1, h: 0,
  }
  const needScale = !H && (Math.max(Math.abs(decomposition.sx - 1), Math.abs(decomposition.sy - 1)) >= SCALE_MIN ||
    Math.abs(decomposition.shear) >= SCALE_MIN)
  if (needScale) Object.assign(used, { sx: decomposition.sx, sy: decomposition.sy, h: decomposition.h })

  const cornersB: Pt[] = [[0, 0], [align.b_w, 0], [align.b_w, align.b_h], [0, align.b_h]]
  const polyA = clipToRect(cornersB.map(p => H ? project(H, p) : apply(M, p)), 0, 0, align.a_w, align.a_h)
  const area = polygonArea(polyA)
  let overlap: Overlap | null = null
  if (polyA.length >= 3 && area > 1e-6) {
    const inv = invert(M)
    const inverseH = H && inverseProjective(H)
    const polyB = polyA.map(p => inverseH ? project(inverseH, p) : apply(inv, p))
    const xs = polyA.map(p => p[0]), ys = polyA.map(p => p[1])
    const bbox = { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) }
    const rectangular = area >= bbox.w * bbox.h * (1 - 1e-6)
    let viewport = rectangular ? bbox : largestInscribedRect(polyA)
    if (viewport) {
      // Keep antialiased edge pixels of either panel out of the frame.
      const inset = Math.min(0.75, viewport.w / 8, viewport.h / 8)
      if (!rectangular) viewport = { x: viewport.x + inset, y: viewport.y + inset, w: viewport.w - 2 * inset, h: viewport.h - 2 * inset }
      overlap = {
        polyA, polyB, bbox, viewport,
        fracA: area / (align.a_w * align.a_h),
        fracB: H ? polygonArea(polyB) / (align.b_w * align.b_h) : area / (Math.abs(M[0] * M[3] - M[1] * M[2]) * align.b_w * align.b_h),
        rectangular,
      }
    }
  }

  const localWarp = align.local_warp ?? null
  const blurMatch = align.blur_match ?? null
  const sharedChannels = align.shared_channels ?? null
  const colorMatch = align.color_match ?? null
  const shadingMatch = align.shading_match ?? null
  const editMask = align.edit_mask ?? null
  const steps: TransformStep[] = [{
    kind: 'original', label: 'Original',
    detail: 'Both panels as published, with the region they share outlined',
  }]
  if (!overlap) {
    return { align, decomposition, used, overlap, viewport: { x: 0, y: 0, w: align.a_w, h: align.a_h }, localWarp, blurMatch, sharedChannels, colorMatch, shadingMatch, editMask, steps }
  }
  if (used.flip !== 'none') {
    steps.push({
      kind: 'flip', label: 'Mirror',
      detail: used.flip === 'horizontal' ? 'Mirror panel B left to right' : 'Flip panel B top to bottom',
    })
  }
  if (used.angleDeg !== 0) {
    const r = describeRotation(used.angleDeg)
    steps.push({ kind: 'rotate', label: r.label, detail: r.detail })
  }
  if (needScale) {
    const s = describeScale(decomposition.sx, decomposition.sy, decomposition.shear)
    steps.push({ kind: 'scale', label: s.label, detail: s.detail })
  }
  if (H) steps.push({ kind: 'perspective', label: 'Tilt perspective', detail: 'Adjust the viewing angle of panel B to match panel A' })
  const cropNeeded = overlap.fracA < CROP_MAX_FRACTION || overlap.fracB < CROP_MAX_FRACTION
  const edits = align.diff_boxes?.length ?? 0
  if (cropNeeded) steps.push({
    kind: 'crop',
    label: 'Crop overlap',
    detail: `Frame both panels on the region they share (${Math.round(overlap.fracA * 100)}% of panel A)`,
  })
  if (localWarp) steps.push({
    kind: 'warp', label: 'Reverse local warp',
    detail: localWarp.note || `Undo local shifts of up to ${localWarp.peak_px} px in panel B`,
  })
  if (blurMatch) steps.push({
    kind: 'blur', label: 'Match blur',
    detail: blurMatch.note || `Soften panel ${blurMatch.target.toUpperCase()} (σ = ${blurMatch.sigma} px)`,
  })
  if (sharedChannels) {
    steps.push({ kind: 'channels', label: 'Isolate channels', detail: sharedChannels.note })
  }
  if (colorMatch) {
    steps.push({
      kind: 'color', label: colorMatch.gamma || colorMatch.table ? 'Match contrast / tone' : 'Match tone',
      detail: colorMatch.note ? `Adjust panel B: ${colorMatch.note}` : "Match panel B's brightness and colour to panel A",
    })
  }
  if (shadingMatch) {
    steps.push({
      kind: 'shading', label: 'Match lighting',
      detail: shadingMatch.note || 'Even out lighting gradient across panel B',
    })
  }
  if (edits) steps.push({
    kind: 'paste', label: 'Edited regions',
    detail: edits === 1 ? '1 localized region differs on panel B' : `${edits} localized regions differ on panel B`,
  })
  if (editMask) steps.push({
    kind: 'retouch', label: 'Painted edits',
    detail: editMask.note || `${Math.round(editMask.edited_frac * 100)}% of panel B was altered over a shared base`,
  })
  steps.push({
    kind: 'compare', label: 'Slide to compare',
    detail: 'Drag the divider to check which structures line up and which differ',
  })
  return { align, decomposition, used, overlap, viewport: overlap.viewport, localWarp, blurMatch, sharedChannels, colorMatch, shadingMatch, editMask, steps }
}

export function buildTransformSteps(align: ImageCompareAlign): TransformStep[] {
  return buildTransformPlan(align).steps
}

/** Plain-English list of what was done to panel B, e.g. "rotated 8.9° clockwise, cropped to overlap". */
export function summarizeAlignment(plan: TransformPlan): string {
  const parts: string[] = []
  for (const s of plan.steps) {
    if (s.kind === 'flip') parts.push(plan.used.flip === 'horizontal' ? 'mirrored' : 'flipped')
    else if (s.kind === 'rotate') {
      const deg = plan.used.angleDeg
      const turn = deg > 0 ? 'clockwise' : 'counter-clockwise'
      if (Math.abs(Math.abs(deg) - 180) <= 1.5) parts.push('rotated 180°')
      else if (Math.abs(Math.abs(deg) - 90) <= 1.5) parts.push(`rotated 90° ${turn}`)
      else parts.push(`rotated ${fmtAngle(deg)}° ${turn}`)
    } else if (s.kind === 'scale') parts.push(s.label.startsWith('Stretch') ? 'stretched' : 'scaled')
    else if (s.kind === 'perspective') parts.push('perspective corrected')
    else if (s.kind === 'crop') parts.push(s.label === 'Crop overlap' ? 'cropped to overlap' : 'aligned')
    else if (s.kind === 'warp') parts.push('local warp reversed')
    else if (s.kind === 'blur') parts.push('blur matched')
    else if (s.kind === 'channels') parts.push('shared channels isolated')
    else if (s.kind === 'color') parts.push('tone matched')
    else if (s.kind === 'shading') parts.push('lighting matched')
    else if (s.kind === 'paste') parts.push('edited regions outlined in amber')
    else if (s.kind === 'retouch') parts.push('painted edits highlighted')
  }
  return parts.length ? parts.join(', ') : 'same framing'
}

// ── stage geometry ───────────────────────────────────────────────────────────

export interface StageLayout {
  width: number
  height: number
  a: Rect
  b: Rect
  full: Rect
}

export function stageLayout(width: number, height: number, opts: { top?: number; bottom?: number; side?: number; gap?: number } = {}): StageLayout {
  const { top = 0, bottom = 0, side = 0, gap = 20 } = opts
  const slotW = (width - 2 * side - gap) / 2
  const slotH = height - top - bottom
  return {
    width, height,
    a: { x: side, y: top, w: slotW, h: slotH },
    b: { x: side + slotW + gap, y: top, w: slotW, h: slotH },
    full: { x: side, y: top, w: width - 2 * side, h: slotH },
  }
}

/** Stage height giving the overlap framing and panel A comfortable room in a slot of the given width. */
export function suggestStageHeight(plan: TransformPlan, slotWidth: number) {
  const { align, viewport } = plan
  const need = Math.max(align.a_h / align.a_w, align.b_h / align.b_w, viewport.h / viewport.w)
  return Math.round(Math.max(0.5, Math.min(1.1, need)) * slotWidth)
}

export type CompareMode = 'wipe' | 'fade' | 'blink'

export interface PanelDraw {
  /** Panel native pixels → stage coordinates. */
  matrix: Mat6
  clip: Rect
  opacity: number
}
export interface Frame {
  pos: number
  activeIndex: number
  a: PanelDraw & { filterMatrix: number[] | null }
  b: PanelDraw & { channelMatrix: number[] | null; filterMatrix: number[] | null; gamma: Gamma | null; table?: ToneTable; homography?: number[] }
  /** Dashed overlap outlines in stage coordinates. */
  outlineA: Pt[]
  outlineB: Pt[]
  outlineOpacity: number
  /** 0 while the panels sit in separate slots, 1 once merged into the single wipe frame. */
  merge: number
  warpT: number
  blurT: number
  alignedB: Mat6
  channelT: number
  colorT: number
  shadingT: number
  pasteT: number
  showPasteOverlay: boolean
  retouchT: number
  showRetouchOverlay: boolean
  /** Stage x of the wipe divider (only meaningful when merge > 0). */
  splitX: number
  /** The merged frame (stage coordinates) the wipe divider travels across. */
  curtain: Rect
}

function stepIndex(plan: TransformPlan, kind: TransformStepKind) {
  return plan.steps.findIndex(s => s.kind === kind)
}
function stepT(plan: TransformPlan, kind: TransformStepKind, pos: number) {
  const i = stepIndex(plan, kind)
  return i < 0 ? 0 : ease(pos, i - 1, i)
}

function linear(plan: TransformPlan, tf: number, tr: number, ts: number): Mat6 {
  const { used } = plan
  const fx = used.flip === 'horizontal' ? 1 - 2 * tf : 1
  const fy = used.flip === 'vertical' ? 1 - 2 * tf : 1
  const th = (used.angleDeg * tr * Math.PI) / 180
  const cs = Math.cos(th), sn = Math.sin(th)
  // L = U · R · F, columns = images of the x and y axes.
  const sx = lerp(1, used.sx, ts), sy = lerp(1, used.sy, ts), h = used.h * ts
  const ca = cs * fx, cb = sn * fx   // F then R: first column (x axis)
  const cc = -sn * fy, cd = cs * fy  // second column
  return [sx * ca + h * cb, sy * cb, sx * cc + h * cd, sy * cd, 0, 0]
}

function boundsOfCorners(m: Mat6, w: number, h: number) {
  const cx = w / 2, cy = h / 2
  const pts = ([[0, 0], [w, 0], [w, h], [0, h]] as Pt[]).map(([x, y]) => apply(m, [x - cx, y - cy]))
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1])
  return { w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) }
}

function mapPoly(m: Mat6, poly: Pt[]): Pt[] { return poly.map(p => apply(m, p)) }

/**
 * Everything the stage draws at timeline position `pos` (0 = Original … steps.length − 1 = compare).
 * While pos ≤ crop, panel A and the transformed panel B sit in their own slots at one shared pixel
 * scale; the crop step glides both onto the same viewport; the panels merge before edits or comparison.
 */
export function computeFrame(
  plan: TransformPlan, rawPos: number, layout: StageLayout,
  opts: { wipe?: number; mode?: CompareMode; blinkB?: boolean } = {},
): Frame {
  const { align, viewport } = plan
  const { wipe = 0.5, mode = 'wipe', blinkB = true } = opts
  const last = plan.steps.length - 1
  const pos = Math.max(0, Math.min(last, rawPos))
  const M = align.matrix
  const cB: Pt = [align.b_w / 2, align.b_h / 2]

  // One pixel scale for both panels through all transform stages, small enough that B never leaves its slot.
  let k = Math.min(layout.a.w / align.a_w, layout.a.h / align.a_h)
  for (let i = 0; i <= 16; i++) {
    const t = i / 16
    for (const lin of [linear(plan, t, 0, 0), linear(plan, 1, t, 0), linear(plan, 1, 1, t)]) {
      const bb = boundsOfCorners(lin, align.b_w, align.b_h)
      k = Math.min(k, layout.b.w / bb.w, layout.b.h / bb.h)
    }
  }
  const tf = stepT(plan, 'flip', pos), tr = stepT(plan, 'rotate', pos), ts = stepT(plan, 'scale', pos)
  const lin = linear(plan, tf, tr, ts)
  const cSB: Pt = [layout.b.x + layout.b.w / 2, layout.b.y + layout.b.h / 2]
  const lc = apply(lin, cB)
  const B4: Mat6 = [k * lin[0], k * lin[1], k * lin[2], k * lin[3], cSB[0] - k * lc[0], cSB[1] - k * lc[1]]
  const aw = align.a_w * k, ah = align.a_h * k
  const A4: Mat6 = [k, 0, 0, k, layout.a.x + (layout.a.w - aw) / 2, layout.a.y + (layout.a.h - ah) / 2]
  const clipA4: Rect = { x: A4[4], y: A4[5], w: aw, h: ah }

  // Crop: both panels framed on the shared viewport inside their own slots.
  const frameA = fitRect(viewport.w, viewport.h, layout.a)
  const frameB = fitRect(viewport.w, viewport.h, layout.b)
  const toFrame = (f: Rect): Mat6 => {
    const r = f.w / viewport.w
    return [r, 0, 0, r, f.x - viewport.x * r, f.y - viewport.y * r]
  }
  const A5 = toFrame(frameA)
  const B5 = compose(toFrame(frameB), M)
  const tc = stepT(plan, 'crop', pos)
  let aM = lerpMat(A4, A5, tc)
  let bM = lerpMat(B4, B5, tc)
  let aClip = lerpRect(clipA4, frameA, tc)
  let bClip = lerpRect(layout.b, frameB, tc)

  // Merge into a single wipe frame.
  const paste = stepIndex(plan, 'paste')
  const retouch = stepIndex(plan, 'retouch')
  const preMerge = paste >= 0 ? paste : retouch
  const compareT = stepT(plan, 'compare', pos)
  const m = preMerge < 0
    ? compareT
    : paste >= 0
      ? ease(pos, paste - 1, paste - 0.5)
      : ease(pos, retouch - 1, retouch - 0.82)
  const showPasteOverlay = paste >= 0 && m === 1
  const pasteT = showPasteOverlay ? ease(pos, paste - 0.5, paste) : 1
  const showRetouchOverlay = retouch >= 0 && m === 1
  const retouchT = retouch < 0
    ? 1
    : !showRetouchOverlay
      ? 0
      : Math.max(0, Math.min(1, (pos - (retouch - 0.82)) / 0.82))
  const full = fitRect(viewport.w, viewport.h, layout.full)
  const A6 = toFrame(full)
  const B6 = compose(A6, M)
  aM = lerpMat(aM, A6, m)
  bM = lerpMat(bM, B6, m)
  aClip = lerpRect(aClip, full, m)
  bClip = lerpRect(bClip, full, m)
  const w = Math.max(0, Math.min(1, wipe))
  const splitFinal = full.x + w * full.w
  const splitX = lerp(preMerge < 0 ? frameB.x : full.x, splitFinal, compareT)
  let opacityB = 1
  if (retouch >= 0 && !showRetouchOverlay && pos > retouch - 1) {
    opacityB = 1 - m
  } else if (compareT > 0 && mode === 'wipe') {
    const right = bClip.x + bClip.w
    bClip = { x: Math.max(bClip.x, splitX), y: bClip.y, w: Math.max(0, right - Math.max(bClip.x, splitX)), h: bClip.h }
  } else if (compareT > 0 && mode === 'fade') opacityB = lerp(1, w, compareT)
  else if (compareT > 0 && mode === 'blink') opacityB = blinkB ? 1 : lerp(1, 0, compareT)

  const tchan = stepT(plan, 'channels', pos)
  const tcol = stepT(plan, 'color', pos)
  const blendMatrix = (target: number[] | undefined, t: number) =>
    target && t > 0 ? IDENTITY_COLOR.map((v, i) => lerp(v, target[i], t)) : null
  const filterMatrixA = blendMatrix(plan.sharedChannels?.fe_color_matrix_a, tchan)
  const channelMatrix = blendMatrix(plan.sharedChannels?.fe_color_matrix_b, tchan)
  const filterMatrix = blendMatrix(plan.colorMatch?.fe_color_matrix, tcol)
  const blendCurve = ([amp, exp, off]: GammaCurve): GammaCurve =>
    [lerp(1, amp, tcol), lerp(1, exp, tcol), off * tcol]
  const curves = plan.colorMatch?.gamma
  const gamma = curves && tcol > 0
    ? { r: blendCurve(curves.r), g: blendCurve(curves.g), b: blendCurve(curves.b) }
    : null

  const knots = plan.colorMatch?.table
  const blend = (values: number[]) => values.map((v, i) => lerp(i / (values.length - 1), v, tcol))
  const table = knots && tcol > 0 ? { r: blend(knots.r), g: blend(knots.g), b: blend(knots.b) } : undefined
  const H = perspective(align)
  const tilt = stepT(plan, 'perspective', pos)
  let homography: number[] | undefined
  if (H && tilt > 0) {
    const corners: Pt[] = [[0,0], [align.b_w,0], [0,align.b_h], [align.b_w,align.b_h]]
    const projected = corners.map(p => project(H, p))
    const xs = projected.map(p => p[0]), ys = projected.map(p => p[1])
    const x = Math.min(...xs), y = Math.min(...ys)
    const w = Math.max(...xs) - x, h = Math.max(...ys) - y
    const r = Math.min(k, layout.b.w / w, layout.b.h / h)
    const stage: Mat6 = [r,0,0,r,cSB[0]-r*(x+w/2),cSB[1]-r*(y+h/2)]
    const target = stageProjective(lerpMat(lerpMat(stage, toFrame(frameB), tc), A6, m), H)
    const start = [B4[0], B4[2], B4[4], B4[1], B4[3], B4[5], 0, 0, 1]
    homography = target.map((v, i) => lerp(start[i], v, tilt))
  }
  const overlap = plan.overlap
  return {
    pos,
    activeIndex: Math.min(last, Math.max(0, Math.round(pos))),
    a: { matrix: aM, clip: aClip, opacity: 1, filterMatrix: filterMatrixA },
    b: { matrix: bM, clip: bClip, opacity: opacityB, channelMatrix, filterMatrix, gamma, table, homography },
    outlineA: overlap ? mapPoly(aM, overlap.polyA) : [],
    outlineB: overlap ? overlap.polyB.map(p => homography ? project(homography, p) : apply(bM, p)) : [],
    outlineOpacity: (1 - tc) * (1 - m),
    merge: m,
    warpT: stepT(plan, 'warp', pos),
    blurT: stepT(plan, 'blur', pos),
    alignedB: lerpMat(toFrame(frameB), A6, m),
    channelT: tchan,
    colorT: tcol,
    shadingT: stepT(plan, 'shading', pos),
    pasteT,
    showPasteOverlay,
    retouchT,
    showRetouchOverlay,
    splitX,
    curtain: full,
  }
}

// ── shared timeline (interactive auto-play and video frames) ─────────────────

const moveDuration = (step: TransformStep) =>
  step.kind === 'retouch' ? 5.6 : step.kind === 'paste' ? 2.4 : 1
const HOLD = 0.55
const CROP_HOLD = 1.5
const INTRO_HOLD = 0.9
const SWEEP = 3.2

export interface TimelineState { pos: number; wipe: number }

/**
 * Maps 0..1 onto the whole narrative: hold on the originals, glide through each step with a short rest
 * (longer once both panels are framed identically), merge, then sweep the divider 50 → 15 → 85 → 50 %.
 */
export function timelineAt(plan: TransformPlan, progress: number): TimelineState {
  const last = plan.steps.length - 1
  if (last <= 0) return { pos: 0, wipe: 0.5 }
  const cropIdx = stepIndex(plan, 'crop')
  const segments: { dur: number; from: number; to: number }[] = [{ dur: INTRO_HOLD, from: 0, to: 0 }]
  for (let i = 1; i <= last; i++) {
    segments.push({ dur: moveDuration(plan.steps[i]), from: i - 1, to: i })
    if (i < last) segments.push({ dur: i === cropIdx ? CROP_HOLD : HOLD, from: i, to: i })
  }
  const total = segments.reduce((s, g) => s + g.dur, 0) + SWEEP
  let t = Math.max(0, Math.min(1, progress)) * total
  for (const seg of segments) {
    if (t <= seg.dur) {
      const e = seg.from === seg.to ? 0 : t / seg.dur
      return { pos: lerp(seg.from, seg.to, e), wipe: 0.5 }
    }
    t -= seg.dur
  }
  const u = Math.min(1, t / SWEEP)
  const wipe = u < 0.3 ? lerp(0.5, 0.15, ease(u, 0, 0.3)) : u < 0.7 ? lerp(0.15, 0.85, ease(u, 0.3, 0.7)) : lerp(0.85, 0.5, ease(u, 0.7, 1))
  return { pos: last, wipe }
}

/** Natural duration of the narrative at a comfortable reading pace. */
export function timelineDurationMs(plan: TransformPlan, unitMs = 520) {
  const last = plan.steps.length - 1
  if (last <= 0) return 0
  const cropIdx = stepIndex(plan, 'crop')
  let total = INTRO_HOLD + SWEEP
  for (let i = 1; i <= last; i++) total += moveDuration(plan.steps[i]) + (i < last ? (i === cropIdx ? CROP_HOLD : HOLD) : 0)
  return total * unitMs
}

export interface ChannelCorrelation {
  label: string
  r: number
  matched?: boolean
  color?: string
}

export interface SourceMarker {
  x: number
  y: number
  w: number
  h: number
  label?: string
}

export interface DerivedPanel {
  panel_b_url: string
  panel_b_label: string
  panel_b_note?: string
  metric?: string
  align?: ImageCompareAlign
  channel_scores?: ChannelCorrelation[]
  context_url?: string
  context_w?: number
  context_h?: number
  source_box?: SourceMarker
}

export interface ImageCompareData extends DerivedPanel {
  panel_a_url: string
  panel_a_label: string
  panel_a_note?: string
  caption?: string
  overlay_aligned?: boolean
  derived?: DerivedPanel[]
  context_markers?: {
    image_url: string
    image_w: number
    image_h: number
    boxes: (SourceMarker & { label: string; derived_index?: number })[]
  }
}

const nonempty = (v: unknown) => typeof v === 'string' && !!v.trim()
const positive = (v: unknown) => finite(v) && v > 0

function validBox(b: SourceMarker, w?: number, h?: number) {
  return b && finite(b.x) && finite(b.y) && b.x >= 0 && b.y >= 0 && positive(b.w) && positive(b.h)
    && (w === undefined || b.x + b.w <= w) && (h === undefined || b.y + b.h <= h)
    && (b.label === undefined || nonempty(b.label))
}

function validPanel(p: DerivedPanel) {
  return p && nonempty(p.panel_b_url) && nonempty(p.panel_b_label)
    && (p.align === undefined || !!parseImageCompareAlign(p.align))
    && [p.panel_b_note, p.metric].every(v => v === undefined || typeof v === 'string')
    && (p.context_url === undefined || nonempty(p.context_url))
    && [p.context_w, p.context_h].every(v => v === undefined || positive(v))
    && (p.source_box === undefined || validBox(p.source_box, p.context_w, p.context_h))
    && (p.channel_scores === undefined || (Array.isArray(p.channel_scores) && p.channel_scores.length > 0
      && p.channel_scores.every(s => s && nonempty(s.label) && finite(s.r) && Math.abs(s.r) <= 1
        && (s.matched === undefined || typeof s.matched === 'boolean')
        && (s.color === undefined || (typeof s.color === 'string' && /^#[\da-f]{6}$/i.test(s.color))))))
}

export function normalizeDerivedMatches(data: ImageCompareData): DerivedPanel[] {
  const { panel_b_url, panel_b_label, panel_b_note, align, metric, channel_scores, derived } = data
  const primary = { panel_b_url, panel_b_label, panel_b_note, align, metric, channel_scores }
  if (!derived?.length) return [primary]
  return derived.length === 1 ? [primary, ...derived] : derived
}

export function parseImageCompare(raw: unknown): ImageCompareData | null {
  const d = raw as ImageCompareData
  if (!d || !nonempty(d.panel_a_url) || !nonempty(d.panel_a_label) || !validPanel(d)) return null
  if (d.derived !== undefined && (!Array.isArray(d.derived) || !d.derived.length ||
    d.derived.length > 20 || !d.derived.every(validPanel))) return null
  const m = d.context_markers
  if (m !== undefined) {
    const count = normalizeDerivedMatches(d).length
    if (!m || !nonempty(m.image_url) || !positive(m.image_w) || !positive(m.image_h) ||
      !Array.isArray(m.boxes) || !m.boxes.length || !m.boxes.every((b, i) => {
        if (!validBox(b, m.image_w, m.image_h) || !nonempty(b.label)) return false
        const index = b.derived_index === undefined ? i : b.derived_index
        return Number.isInteger(index) && index >= 0 && index < count
      })) return null
  }
  return d
}
