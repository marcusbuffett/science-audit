import { useMemo } from 'react'
import type { Item } from '../../api'
import { DerivedScene, ImputedScene, MidpointScene, grouped } from './Averages'
import type { Derived, Imputed, Midpoint, Partition } from './Averages'
import { OffsetScene } from './Offsets'
import { PairedCrops } from './PairedCrops'
import { StreamScene } from './Streams'
import type { StreamExample } from './Streams'

// Data-driven Stage-4 explainers. A spec is stored in Postgres at
// findings.evidence_json -> reader_brief -> explainer_spec and rendered here
// without any code change. scripts/explainer_spec_builder.py builds and
// validates the same shapes; keep the two in step.

type Point = [x: number, y: number]
type PartitionColor = 'teal' | 'tealMid' | 'tealLight'

interface SpecPartition {
  label: string
  total: number
  segments: { label: string; count: number; color: PartitionColor }[]
  slots?: number[]
}

export interface OffsetsSpec {
  kind: 'offsets'
  title: string
  source: string
  colA: string
  colB: string
  shiftLabel: string
  rows: { label?: string; a: string; b: string; shift: string; tail: string }[]
  result: string
  detail: string
  matched?: number
  total?: number
}

interface AveragesBase {
  kind: 'averages'
  title: string
  source: string
  partition: SpecPartition
  result: string
}
export type AveragesSpec = AveragesBase & (
  | { variant: 'midpoint'; inputs: [string, string]; cells: [string, string, string]; value: string
      formula?: 'geometric'; note?: string }
  | { variant: 'imputed'; measured: { cell: string; value: number }[]; copies: string[]
      digits?: number; detail?: string }
  | { variant: 'derived'; rows: { label: string; rule: string; value: string }[]; detail?: string }
)

export interface StreamsSpec {
  kind: 'streams'
  generator: string
  source: string
  column: string
  cells?: [string, string, string, string]
  firstRow: number
  offset: number
  scale: number
  decimals: number
  draws: [number, number, number, number]
  published: [number, number, number, number]
  blocks: [matched: number, examined: number][]
  result: string
  scope: string
}

export interface PairedCropsSpec {
  kind: 'paired_crops'
  labelA: string
  labelB: string
  alignedFade?: boolean
}

export interface RecordingsData {
  title: string
  result: string
  marks?: 'lines' | 'dots'
  plots: { labels: [string, string]; points: Point[] }[]
}
export interface ScaledData {
  title: string; a: string; b: string; scaledLabel: string
  operation: string; result: string; tolerance: string
  plots: { label: string; zeroY: number; scale: number; lines: [Point[], Point[]] }[]
}
export interface OverlayData {
  title: string; a: string; b: string; left: string; right: string; result: string
  shift?: number; shiftLabel?: string; span?: number; points: Point[]
}
export interface CurveCheckData {
  title: string
  labels: [string, string]
  operation: string
  example: string
  result: string
  detail: string
  plots: {
    caption: string
    lines: [Point[], Point[]]
    shiftX?: number; scaleX?: number; scaleY?: number; rise?: number
    release?: Point[]
  }[]
}
export type SeriesSpec = { kind: 'series' } & (
  | { variant: 'recordings'; data: RecordingsData }
  | { variant: 'scaled'; data: ScaledData }
  | { variant: 'overlay'; data: OverlayData }
  | { variant: 'curve_check'; data: CurveCheckData }
)

export interface VolatileFormulaSpec {
  kind: 'volatile_formula'
  title: string
  source: string
  cellRange: string
  formula: string
  rows: { cell: string; saved: string; recalcs: [string, string, string] }[]
  affected: number
  total: number
  scopeLabel: string
  result: string
  detail: string
}

export interface CodeValueShiftRow {
  label: string
  before: number
  after: number
  beforeText: string
  afterText: string
}

export interface CodeValueShiftSpec {
  kind: 'code_proof'
  variant: 'value_shift'
  title: string
  source: string
  beforeLabel: string
  afterLabel: string
  maxValue: number
  rows: CodeValueShiftRow[]
  reference?: { label: string; value: number; text: string }
  window?: { label: string; items: string[]; kept: number }
  result: string
  detail: string
}

export interface CodeSplitLeakGroup {
  label: string
  claimed: 'train' | 'test'
  actual: (0 | 1)[]
}

export interface CodeSplitLeakSpec {
  kind: 'code_proof'
  variant: 'split_leak'
  title: string
  source: string
  beforeLabel: string
  afterLabel: string
  trainCode: string
  testCode: string
  groups: CodeSplitLeakGroup[]
  result: string
  detail: string
}

export type CodeProofSpec = CodeValueShiftSpec | CodeSplitLeakSpec

export interface BoundLimitRow {
  label: string
  bound: number
  actual: number
  boundText: string
  actualText: string
  direction: 'exceeds' | 'below'
}

export interface BoundLimitSpec {
  kind: 'bound_check'
  variant: 'limit'
  title: string
  source: string
  boundLabel: string
  actualLabel: string
  maxValue: number
  rows: BoundLimitRow[]
  result: string
  detail: string
}

export interface PairedBarsRow {
  label: string
  a: number
  b: number
  aText: string
  bText: string
}

export interface PairedBarsSpec {
  kind: 'bound_check'
  variant: 'paired_bars'
  title: string
  source: string
  seriesA: string
  seriesB: string
  note?: string
  maxValue: number
  rows: PairedBarsRow[]
  result: string
  detail: string
}

export type BoundCheckSpec = BoundLimitSpec | PairedBarsSpec

export interface ReagentTargetSpec {
  kind: 'reagent_target'
  title: string
  source: string
  reagent: string
  span?: string
  claimedGene: string
  claimedNote: string
  claimedMatch: string
  actualGene: string
  actualNote: string
  actualMatch: string
  result: string
  detail: string
}

export interface TableSwapSpec {
  kind: 'table_check'
  variant: 'swap'
  title: string
  source: string
  leftCol: string
  rightCol: string
  labelA: string
  leftA: string
  rightA: string
  labelB: string
  leftB: string
  rightB: string
  result: string
  detail: string
}

export interface TableBreakdownRow {
  c1: string
  c2: string
  c3: string
  tone?: 'crimson' | 'teal' | 'muted'
}

export interface TableBreakdownSpec {
  kind: 'table_check'
  variant: 'breakdown'
  title: string
  source: string
  headers: [string, string, string]
  rows: TableBreakdownRow[]
  scope?: {
    label: string
    affected: number
    total: number
    text: string
    tone?: 'crimson' | 'teal'
  }
  result: string
  detail: string
}

export type TableCheckSpec = TableSwapSpec | TableBreakdownSpec

export type DynamicExplainerSpec =
  | OffsetsSpec
  | AveragesSpec
  | StreamsSpec
  | PairedCropsSpec
  | SeriesSpec
  | VolatileFormulaSpec
  | CodeProofSpec
  | BoundCheckSpec
  | ReagentTargetSpec
  | TableCheckSpec

// ---------------------------------------------------------------------------
// Runtime validation. Anything malformed becomes null; nothing here throws.
// ---------------------------------------------------------------------------

const MAX_TEXT = 400
const MAX_POINTS = 400
const TOLERANCE = 0.01
const colors = ['teal', 'tealMid', 'tealLight']

type Obj = Record<string, unknown>
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v)
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const str = (v: unknown, empty = false): v is string =>
  typeof v === 'string' && v.length <= MAX_TEXT && (empty || v.trim() !== '')
const int = (v: unknown, low: number, high: number): v is number =>
  typeof v === 'number' && Number.isInteger(v) && v >= low && v <= high
const list = (v: unknown, low: number, high: number): v is unknown[] =>
  Array.isArray(v) && v.length >= low && v.length <= high
const strings = (v: unknown, n: number): v is string[] => list(v, n, n) && v.every(s => str(s))

function points(v: unknown, xs: [number, number], ys: [number, number], minimum = 2): v is Point[] {
  if (!list(v, minimum, MAX_POINTS)) return false
  let previous = -Infinity
  for (const p of v) {
    if (!Array.isArray(p) || p.length !== 2 || !finite(p[0]) || !finite(p[1])) return false
    if (p[0] < xs[0] - TOLERANCE || p[0] > xs[1] + TOLERANCE || p[1] < ys[0] - TOLERANCE || p[1] > ys[1] + TOLERANCE) return false
    if (p[0] < previous - 1e-6) return false
    previous = p[0]
  }
  return true
}

function partitionOk(v: unknown): v is SpecPartition {
  if (!isObj(v) || !str(v.label) || !int(v.total, 1, 240) || !list(v.segments, 1, 3)) return false
  const segments = v.segments
  if (!segments.every(s => isObj(s) && str(s.label) && int(s.count, 0, 240) && colors.includes(s.color as string))) return false
  if (v.slots !== undefined) {
    const slots = v.slots
    return list(slots, v.total, v.total) && slots.every(s => int(s, -1, segments.length - 1))
  }
  return true
}

function parseOffsets(s: Obj): OffsetsSpec | null {
  if (!['title', 'source', 'colA', 'colB', 'shiftLabel', 'result', 'detail'].every(k => str(s[k]))) return null
  if (!list(s.rows, 1, 4)) return null
  for (const r of s.rows) {
    if (!isObj(r) || !str(r.a) || !str(r.b) || !str(r.shift) || !str(r.tail, true)) return null
    if (r.tail && !(String(r.a).endsWith(r.tail as string) && String(r.b).endsWith(r.tail as string))) return null
  }
  if (s.matched !== undefined || s.total !== undefined) {
    if (!int(s.total, 1, 1e9) || !int(s.matched, 0, 1e9) || s.matched > s.total) return null
  }
  return s as unknown as OffsetsSpec
}

function parseAverages(s: Obj): AveragesSpec | null {
  if (!str(s.title) || !str(s.source) || !str(s.result) || !partitionOk(s.partition)) return null
  if (s.variant === 'midpoint') {
    if (!strings(s.inputs, 2) || !strings(s.cells, 3) || !str(s.value)) return null
    if (s.note !== undefined && !str(s.note)) return null
    if (s.formula !== undefined && s.formula !== 'geometric') return null
  } else if (s.variant === 'imputed') {
    if (!list(s.measured, 2, 8) || !s.measured.every(m => isObj(m) && str(m.cell) && finite(m.value))) return null
    const values = (s.measured as { value: number }[]).map(m => m.value)
    if (Math.max(...values) <= Math.min(...values)) return null
    if (!list(s.copies, 1, 6) || !s.copies.every(c => str(c))) return null
    if (s.digits !== undefined && !int(s.digits, 0, 8)) return null
    if (s.detail !== undefined && !str(s.detail)) return null
  } else if (s.variant === 'derived') {
    if (!list(s.rows, 2, 3) || !s.rows.every(r => isObj(r) && str(r.label) && str(r.rule) && str(r.value))) return null
    if (s.detail !== undefined && !str(s.detail)) return null
  } else return null
  return s as unknown as AveragesSpec
}

const four = (v: unknown): v is [number, number, number, number] => list(v, 4, 4) && v.every(finite)

function parseStreams(s: Obj): StreamsSpec | null {
  if (!str(s.generator) || !str(s.source) || !str(s.column, true) || !str(s.result) || !str(s.scope)) return null
  if (!int(s.firstRow, 0, 1e7) || !finite(s.offset) || !finite(s.scale) || s.scale === 0 || !int(s.decimals, 0, 12)) return null
  if (!four(s.draws) || !four(s.published)) return null
  if (s.cells !== undefined && !strings(s.cells, 4)) return null
  if (!list(s.blocks, 1, 40)) return null
  let total = 0
  for (const b of s.blocks) {
    if (!Array.isArray(b) || b.length !== 2 || !int(b[0], 0, 1e9) || !int(b[1], 1, 1e9) || b[0] > b[1]) return null
    total += b[1]
  }
  return total <= 200000 ? s as unknown as StreamsSpec : null
}

function parsePairedCrops(s: Obj): PairedCropsSpec | null {
  if (!str(s.labelA) || !str(s.labelB)) return null
  if (s.alignedFade !== undefined && typeof s.alignedFade !== 'boolean') return null
  return s as unknown as PairedCropsSpec
}

function parseSeries(s: Obj): SeriesSpec | null {
  const d = s.data
  if (!isObj(d)) return null
  if (s.variant === 'recordings') {
    if (!str(d.title) || !str(d.result) || (d.marks !== undefined && d.marks !== 'lines' && d.marks !== 'dots')) return null
    if (!list(d.plots, 1, 4)) return null
    for (const p of d.plots) {
      if (!isObj(p) || !strings(p.labels, 2) || !points(p.points, [0, 130], [0, 1])) return null
    }
  } else if (s.variant === 'scaled') {
    if (!['title', 'a', 'b', 'scaledLabel', 'operation', 'result', 'tolerance'].every(k => str(d[k]))) return null
    if (!list(d.plots, 1, 2)) return null
    for (const p of d.plots) {
      if (!isObj(p) || !str(p.label) || !finite(p.zeroY) || Math.abs(p.zeroY) > 1e5) return null
      if (!finite(p.scale) || p.scale < 0.01 || p.scale > 100) return null
      if (!list(p.lines, 2, 2) || !p.lines.every(l => points(l, [0, 148], [3, 84]))) return null
    }
  } else if (s.variant === 'overlay') {
    if (!['title', 'a', 'b', 'left', 'right', 'result'].every(k => str(d[k]))) return null
    if (!points(d.points, [20, 340], [0, 100])) return null
    if (d.shift !== undefined && (!finite(d.shift) || d.shift < 0)) return null
    if (d.shift && (!str(d.shiftLabel) || !finite(d.span) || d.span <= 0)) return null
  } else if (s.variant === 'curve_check') {
    if (!['title', 'operation', 'example', 'result', 'detail'].every(k => str(d[k])) || !strings(d.labels, 2)) return null
    if (!list(d.plots, 1, 2)) return null
    const width = d.plots.length === 1 ? 320 : 148
    for (const p of d.plots) {
      if (!isObj(p) || !str(p.caption) || !list(p.lines, 2, 2)) return null
      if (!p.lines.every(l => points(l, [0, width], [4, 78]))) return null
      if (p.release !== undefined && !points(p.release, [0, width], [4, 78])) return null
      for (const k of ['shiftX', 'scaleX', 'scaleY', 'rise']) {
        if (p[k] !== undefined && (!finite(p[k]) || Math.abs(p[k] as number) > 1000)) return null
      }
      if ((p.scaleX !== undefined && (p.scaleX as number) <= 0) || (p.scaleY !== undefined && (p.scaleY as number) <= 0)) return null
    }
  } else return null
  return s as unknown as SeriesSpec
}

function parseVolatileFormula(s: Obj): VolatileFormulaSpec | null {
  if (!['title', 'source', 'cellRange', 'formula', 'scopeLabel', 'result', 'detail'].every(k => str(s[k]))) return null
  if (!int(s.total, 1, 1e9) || !int(s.affected, 1, 1e9) || s.affected > s.total) return null
  if (!list(s.rows, 2, 3)) return null
  for (const r of s.rows) {
    if (!isObj(r) || !str(r.cell) || !str(r.saved) || !strings(r.recalcs, 3)) return null
  }
  return s as unknown as VolatileFormulaSpec
}

function parseCodeProof(s: Obj): CodeProofSpec | null {
  if (!['title', 'source', 'beforeLabel', 'afterLabel', 'result', 'detail'].every(k => str(s[k]))) return null
  if (s.variant === 'value_shift') {
    if (!finite(s.maxValue) || s.maxValue <= 0) return null
    if (!list(s.rows, 1, 4)) return null
    for (const r of s.rows) {
      if (!isObj(r) || !str(r.label) || !str(r.beforeText) || !str(r.afterText)) return null
      if (!finite(r.before) || !finite(r.after) || r.before < 0 || r.after < 0) return null
      if (r.before > s.maxValue * 1.01 || r.after > s.maxValue * 1.01) return null
    }
    if (s.reference !== undefined) {
      const ref = s.reference
      if (!isObj(ref) || !str(ref.label) || !str(ref.text) || !finite(ref.value) || ref.value < 0 || ref.value > s.maxValue * 1.01) return null
    }
    if (s.window !== undefined) {
      const w = s.window
      if (!isObj(w) || !str(w.label) || !list(w.items, 2, 6) || !w.items.every(x => str(x))) return null
      if (!int(w.kept, 0, w.items.length)) return null
    }
    return s as unknown as CodeValueShiftSpec
  }
  if (s.variant === 'split_leak') {
    if (!str(s.trainCode) || !str(s.testCode)) return null
    if (!list(s.groups, 3, 4)) return null
    for (const g of s.groups) {
      if (!isObj(g) || !str(g.label) || (g.claimed !== 'train' && g.claimed !== 'test')) return null
      if (!list(g.actual, 6, 10) || !g.actual.every(v => v === 0 || v === 1)) return null
    }
    return s as unknown as CodeSplitLeakSpec
  }
  return null
}

function parseBoundCheck(s: Obj): BoundCheckSpec | null {
  if (!['title', 'source', 'result', 'detail'].every(k => str(s[k]))) return null
  if (!finite(s.maxValue) || s.maxValue <= 0) return null
  if (s.variant === 'limit') {
    if (!str(s.boundLabel) || !str(s.actualLabel)) return null
    if (!list(s.rows, 1, 4)) return null
    for (const r of s.rows) {
      if (!isObj(r) || !str(r.label) || !str(r.boundText) || !str(r.actualText)) return null
      if (r.direction !== 'exceeds' && r.direction !== 'below') return null
      if (!finite(r.bound) || !finite(r.actual) || r.bound < 0 || r.actual < 0) return null
      if (r.bound > s.maxValue * 1.01 || r.actual > s.maxValue * 1.01) return null
    }
    return s as unknown as BoundLimitSpec
  }
  if (s.variant === 'paired_bars') {
    if (!str(s.seriesA) || !str(s.seriesB)) return null
    if (s.note !== undefined && !str(s.note)) return null
    if (!list(s.rows, 2, 4)) return null
    for (const r of s.rows) {
      if (!isObj(r) || !str(r.label) || !str(r.aText) || !str(r.bText)) return null
      if (!finite(r.a) || !finite(r.b) || r.a < 0 || r.b < 0) return null
      if (r.a > s.maxValue * 1.01 || r.b > s.maxValue * 1.01) return null
    }
    return s as unknown as PairedBarsSpec
  }
  return null
}

function parseReagentTarget(s: Obj): ReagentTargetSpec | null {
  const req = [
    'title', 'source', 'reagent', 'claimedGene', 'claimedNote', 'claimedMatch',
    'actualGene', 'actualNote', 'actualMatch', 'result', 'detail',
  ]
  if (!req.every(k => str(s[k]))) return null
  if (s.span !== undefined && !str(s.span)) return null
  return s as unknown as ReagentTargetSpec
}

function parseTableCheck(s: Obj): TableCheckSpec | null {
  if (!['title', 'source', 'result', 'detail'].every(k => str(s[k]))) return null
  if (s.variant === 'swap') {
    const req = ['leftCol', 'rightCol', 'labelA', 'leftA', 'rightA', 'labelB', 'leftB', 'rightB']
    if (!req.every(k => str(s[k]))) return null
    return s as unknown as TableSwapSpec
  }
  if (s.variant === 'breakdown') {
    if (!strings(s.headers, 3)) return null
    if (!list(s.rows, 2, 3)) return null
    for (const r of s.rows) {
      if (!isObj(r) || !str(r.c1) || !str(r.c2) || !str(r.c3)) return null
      if (r.tone !== undefined && r.tone !== 'crimson' && r.tone !== 'teal' && r.tone !== 'muted') return null
    }
    if (s.scope !== undefined) {
      const sc = s.scope
      if (!isObj(sc) || !str(sc.label) || !str(sc.text)) return null
      if (!int(sc.total, 1, 1e9) || !int(sc.affected, 0, 1e9) || sc.affected > sc.total) return null
      if (sc.tone !== undefined && sc.tone !== 'crimson' && sc.tone !== 'teal') return null
    }
    return s as unknown as TableBreakdownSpec
  }
  return null
}

// Returns the spec when it is safe to render, otherwise null.
export function parseExplainerSpec(raw: unknown): DynamicExplainerSpec | null {
  try {
    if (!isObj(raw)) return null
    switch (raw.kind) {
      case 'offsets': return parseOffsets(raw)
      case 'averages': return parseAverages(raw)
      case 'streams': return parseStreams(raw)
      case 'paired_crops': return parsePairedCrops(raw)
      case 'series': return parseSeries(raw)
      case 'volatile_formula': return parseVolatileFormula(raw)
      case 'code_proof': return parseCodeProof(raw)
      case 'bound_check': return parseBoundCheck(raw)
      case 'reagent_target': return parseReagentTarget(raw)
      case 'table_check': return parseTableCheck(raw)
      default: return null
    }
  } catch {
    return null
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

const teal = '#007267'
const orange = '#e74a23'
const muted = '#716878'
const partitionColors: Record<PartitionColor, string> = { teal, tealMid: '#229686', tealLight: '#64bfb0' }

function ease(p: number, start: number, end: number) {
  const t = Math.max(0, Math.min(1, (p - start) / (end - start)))
  return t * t * (3 - 2 * t)
}

const polyline = (pts: Point[]) => pts.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(' ')

function toPartition(p: SpecPartition): Partition {
  return {
    label: p.label, total: p.total, slots: p.slots,
    segments: p.segments.map(s => ({ label: s.label, count: s.count, color: partitionColors[s.color] })),
  }
}

function partitionText(p: SpecPartition) {
  return `${p.label}: ${p.segments.map(s => `${s.label} ${s.count}`).join(', ')} of ${p.total}`
}

function AveragesCard({ spec, progress }: { spec: AveragesSpec; progress: number }) {
  const partition = toPartition(spec.partition)
  const { title, source, result } = spec
  let label: string
  let scene: React.ReactNode
  if (spec.variant === 'midpoint') {
    const item: Midpoint = {
      title, source, inputs: spec.inputs, cells: spec.cells, value: spec.value, note: spec.note,
      formula: spec.formula, groups: [], partition, result,
    }
    label = [title, source,
      `${spec.inputs.join(' and ')} ${spec.formula === 'geometric' ? 'have geometric mean' : 'average to'} ${spec.value}, matching ${spec.cells[2]}`,
      spec.note, partitionText(spec.partition), result].filter(Boolean).join('. ') + '.'
    scene = <MidpointScene item={item} progress={progress} />
  } else if (spec.variant === 'imputed') {
    const item: Imputed = {
      title, source, measured: spec.measured.map(m => [m.cell, m.value]), copies: spec.copies, groups: [],
      partition, digits: spec.digits, detail: spec.detail, result,
    }
    const mean = spec.measured.reduce((sum, m) => sum + m.value, 0) / spec.measured.length
    label = [title, source,
      `${spec.copies.join(' and ')} ${spec.copies.length > 1 ? 'equal' : 'equals'} the mean of ${spec.measured.map(m => m.cell).join(', ')}, ${grouped(mean, spec.digits)}`,
      partitionText(spec.partition), spec.detail, result].filter(Boolean).join('. ') + '.'
    scene = <ImputedScene item={item} progress={progress} />
  } else {
    const item: Derived = {
      title, source, rows: spec.rows.map(r => [r.label, r.rule, r.value]), partition, detail: spec.detail, result,
    }
    label = [title, source, ...spec.rows.map(r => `${r.label} ${r.rule} ${r.value}`),
      partitionText(spec.partition), spec.detail, result].filter(Boolean).join('. ') + '.'
    scene = <DerivedScene item={item} progress={progress} />
  }
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fill="#21172a" fontFamily="DM Sans, sans-serif" fontSize="14">
      {scene}
    </svg>
  )
}

function Recordings({ data, progress }: { data: RecordingsData; progress: number }) {
  const { plots, title, result } = data
  const rowHeight = 164 / plots.length
  const common = plots.every(p => p.labels[0] === plots[0].labels[0] && p.labels[1] === plots[0].labels[1])
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${plots.map(p => p.labels.join(' and ')).join('. ')}. ${result}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="24" fontWeight="650">{title}</text>
      {plots.map(({ labels, points: pts }, i) => {
        const y = 34 + i * rowHeight
        const offset = 0.32 * i / plots.length
        const align = ease(progress, 0.1 + offset, 0.36 + offset) - ease(progress, 0.7, 0.91)
        const matched = progress >= 0.36 + offset
        const labelHeight = i === 0 || !common ? 18 : 0
        return (
          <g key={i} transform={`translate(0 ${y})`}>
            <path d="M18 0H342" stroke="#dfd8cd" />
            {labels.map((label, j) => {
              const color = j ? orange : teal
              const h = rowHeight - labelHeight - 10
              const x = j ? 209 - 94 * align : 21 + 94 * align
              return (
                <g key={j}>
                  {labelHeight > 0 && <text x={j ? 274 : 86} y="14" textAnchor="middle" fill={color}
                    fontWeight="600" fontSize="13">{label}</text>}
                  <g transform={`translate(${x} ${labelHeight + 4})`}>
                    {data.marks === 'dots' ? (
                      <path d={pts.map(([cx, cy]) => `M${cx.toFixed(2)} ${(cy * h).toFixed(2)}h0.01`).join('')}
                        stroke={color} strokeWidth={j ? 1.8 : 1.8 + 1.0 * align} strokeLinecap="round" />
                    ) : (
                      <polyline points={pts.map(([cx, cy]) => `${cx.toFixed(2)},${(cy * h).toFixed(2)}`).join(' ')}
                        stroke={color} strokeWidth={j ? 1.05 : 1.15 + 0.8 * align} fill="none" strokeLinejoin="round"
                        strokeLinecap="round" />
                    )}
                  </g>
                </g>
              )
            })}
            <text x="180" y={(rowHeight + labelHeight) / 2 + 5} fontWeight="700" fontSize="20"
              opacity={1 - ease(align, 0, 0.2)} textAnchor="middle" fill={matched ? teal : muted}>{matched ? '=' : '?'}</text>
          </g>
        )
      })}
      <path d="M18 199H342" stroke="#d4cdbc" />
      <text x="18" y="224" fill={teal} fontWeight="600">{progress < 0.65 ? 'Compare each pair of readings' : result}</text>
    </svg>
  )
}

function Scaled({ data, progress }: { data: ScaledData; progress: number }) {
  const align = ease(progress, 0.2, 0.64)
  const scan = ease(progress, 0.64, 0.85)
  const { title, a, b, operation, result, tolerance, plots } = data
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${a} and ${b}. ${operation}. ${plots.map(p => p.label).join(', ')}. ${result}. ${tolerance}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="24" fontSize="15" fontWeight="650">{title}</text>
      <path d="M20 45h18" stroke={teal} strokeWidth="3" />
      <text x="45" y="50" fontWeight="600">{a}</text>
      <path d="M158 45h18" stroke={orange} strokeWidth="3" />
      <text x="183" y="50" fontWeight="600">{align === 1 ? data.scaledLabel : b}</text>
      {plots.map(({ label, zeroY, scale, lines }, i) => (
        <g key={i} transform={`translate(${20 + i * 172} 65)`}>
          <path d="M0 0V86H148" stroke="#d4cdbc" fill="none" />
          <path d="M0 43H148" stroke="#dfd8cd" strokeDasharray="2 4" />
          {lines.map((pts, j) => {
            // The second line is multiplied by the factor about the source value zero.
            const factor = j ? 1 + align * (scale - 1) : 1
            return (
              <polyline key={j} points={polyline(pts)} fill="none" stroke={j ? orange : teal}
                transform={`translate(0 ${zeroY * (1 - factor)}) scale(1 ${factor})`}
                strokeWidth={j ? 1.05 : 1.25 + 0.85 * align} vectorEffect="non-scaling-stroke"
                strokeLinejoin="round" strokeLinecap="round" />
            )
          })}
          {scan > 0 && scan < 1 && <path d={`M${148 * scan} 0v86`} stroke="#21172a" />}
          <text x="74" y="106" textAnchor="middle" fontSize="13" fill={muted}>
            {label.includes('×') ? label : `${label} · ×${Number(scale.toPrecision(3))}`}
          </text>
        </g>
      ))}
      <path d="M20 183H340" stroke="#d4cdbc" />
      <path d="M20 183H340" stroke={teal} strokeWidth="2" pathLength="1"
        strokeDasharray="1" strokeDashoffset={1 - ease(progress, 0, 0.85)} />
      <text x="20" y="205" fontWeight="600" fill={scan === 1 ? teal : muted}>{scan === 1 ? result : operation}</text>
      <text x="20" y="225" fontSize="13" opacity={scan}>{tolerance}</text>
    </svg>
  )
}

function Overlay({ data, progress: p }: { data: OverlayData; progress: number }) {
  const { title, result } = data
  const shift = data.shift ?? 0
  const span = data.span ?? 1
  const align = ease(p, 0.22, 0.62)
  const scan = ease(p, 0.62, 0.88)
  const height = shift ? 100 * span / (span + shift) : 42
  const offset = (100 - height) * (1 - align)
  const points = polyline(data.points)
  const question = shift ? `${data.b} + ${data.shiftLabel} · compare each reading` : 'Align the two recordings'
  const done = p >= 0.88
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${data.a} and ${data.b}. ${result}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="26" fontSize="15" fontWeight="650">{title}</text>
      <g fontWeight="600">
        <path d="M20 47H38" stroke={teal} strokeWidth="3" />
        <text x="45" y="52">{data.a}</text>
        <path d="M182 47H200" stroke={orange} strokeWidth="3" />
        <text x="207" y="52">{data.b}{shift && align === 1 ? ' + ' + data.shiftLabel : ''}</text>
      </g>
      <g>
        {[20, 100, 180, 260, 340].map(x => (
          <path key={x} d={`M${x} 64V168`} stroke="#dfd8cd" strokeDasharray="2 4" />
        ))}
        <path d="M20 115H340" stroke="#d4cdbc" opacity={1 - align} />
        {[teal, orange].map((color, i) => (
          <polyline key={color} points={points}
            transform={`translate(0 ${66 + i * offset}) scale(1 ${shift ? height / 100 : 1 - offset / 100})`}
            fill="none" stroke={color} strokeWidth={i ? 1.1 : 1.25 + 0.85 * align}
            vectorEffect="non-scaling-stroke" strokeLinejoin="round" strokeLinecap="round"
            opacity={0.6 + 0.4 * ease(p, 0, 0.22)} />
        ))}
        {scan > 0 && scan < 1 && <path d={`M${20 + 320 * scan} 62v108`} stroke="#21172a" />}
      </g>
      <g fontSize="13" fill={muted}>
        <text x="20" y="186">{data.left}</text>
        <text x="340" y="186" textAnchor="end">{data.right}</text>
      </g>
      <path d="M20 199H340" stroke="#d4cdbc" />
      <path d="M20 199H340" stroke={teal} strokeWidth="2" pathLength="1"
        strokeDasharray="1" strokeDashoffset={1 - ease(p, 0, 0.88)} />
      <text x="20" y="224" fill={done ? teal : muted} fontWeight="600">{done ? result : question}</text>
    </svg>
  )
}

function CurveComparison({ data, progress }: { data: CurveCheckData; progress: number }) {
  const { title, labels, plots, operation, example, result, detail } = data
  const width = plots.length === 1 ? 320 : 148
  const align = ease(progress, 0.15, 0.48)
  const scan = ease(progress, 0.48, 0.78)
  const done = scan === 1
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${labels.join(' and ')}. ${plots.map(p => p.caption).join('. ')}. ${operation}. ${result}. ${detail}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="22" fontWeight="650" fontSize="15">{title}</text>
      <path d="M20 41h16" stroke={orange} strokeWidth="3" />
      <text x="42" y="46" fontWeight="600">{labels[0]}</text>
      <path d="M158 41h16" stroke={teal} strokeWidth="4" />
      <text x="180" y="46" fontWeight="600">{labels[1]}</text>
      {plots.map(({ lines, caption, shiftX = 0, scaleX = 1, scaleY = 1, rise = 0, release }, i) => {
        const releasePath = release && 'M' + release.map(([x, y]) => `${x},${y}`).join('L')
        return (
          <g key={i} transform={`translate(${20 + i * 172} 139)`}>
            <path d={`M0 -82V0H${width}`} stroke="#d4cdbc" fill="none" />
            <path d={`M0 -41H${width}`} stroke="#dfd8cd" strokeDasharray="2 4" />
            <g fill="none" strokeLinejoin="round" strokeLinecap="round" transform="scale(1 -1)">
              <polyline points={polyline(lines[1])} stroke={teal} strokeWidth={1.25 + 0.85 * align} />
              <polyline points={polyline(lines[0])} stroke={orange} strokeWidth="1.05"
                transform={`translate(${shiftX * align} ${rise * align}) scale(${1 + (scaleX - 1) * align} ${1 + (scaleY - 1) * align})`} />
              {releasePath && <g opacity={scan}>
                <path d={releasePath} stroke={teal} strokeWidth="3.2" />
                <path d={releasePath} stroke="#fffcf4" strokeWidth="1.3" />
              </g>}
            </g>
            {scan > 0 && scan < 1 && <path d={`M${width * scan} -84v87`} stroke="#21172a" />}
            <text x={width / 2} y="19" textAnchor="middle" fontSize="13" fill={muted}>{caption}</text>
          </g>
        )
      })}
      <text x="20" y="180" fontSize="13" fontWeight="600">{operation}</text>
      <path d="M20 190H340" stroke="#d4cdbc" />
      <path d="M20 190H340" stroke={teal} strokeWidth="2" pathLength="1"
        strokeDasharray="1" strokeDashoffset={1 - scan} />
      {done ? (
        <>
          <text x="20" y="209" fontWeight="650" fill={teal}>{result}</text>
          <text x="20" y="228" fontSize="13">{detail}</text>
        </>
      ) : (
        <text x="20" y="216" fontSize="13" fontFamily="IBM Plex Mono, monospace">{example}</text>
      )}
    </svg>
  )
}

function VolatileFormula({ spec, progress }: { spec: VolatileFormulaSpec; progress: number }) {
  const { title, source, cellRange, formula, rows, affected, total, scopeLabel, result, detail } = spec
  const formulaReveal = ease(progress, 0.04, 0.18)
  const recalcStarted = progress >= 0.20
  const step = progress < 0.42 ? 0 : progress < 0.64 ? 1 : 2
  const stepStart = step === 0 ? 0.20 : step === 1 ? 0.42 : 0.64
  const stepFade = ease(progress, stepStart, stepStart + 0.12)
  const barFill = ease(progress, 0.68, 0.88) * (affected / total)
  const done = ease(progress, 0.78, 0.92)

  // Fit range pill and formula string cleanly inside the 324-unit Excel formula bar.
  const rangeSize = cellRange.length > 13 ? 10 : 11
  const rangeW = Math.min(112, Math.max(58, cellRange.length * rangeSize * 0.62 + 24))
  const formulaAvail = 324 - rangeW - 14
  const formulaSize = Math.min(12, Math.max(8.5, Math.floor((formulaAvail / (formula.length * 0.6)) * 2) / 2))

  const valMaxLen = Math.max(
    ...rows.flatMap(r => [r.saved.length, ...r.recalcs.map(v => v.length)]),
  )
  const cellMaxLen = Math.max(...rows.map(r => r.cell.length))
  const monoSize = valMaxLen > 9 || cellMaxLen > 10 ? 11.5 : 13
  const cw = monoSize * 0.6
  const ratioText = `${affected.toLocaleString('en-US')} / ${total.toLocaleString('en-US')}`
  const headerRight = recalcStarted ? `Recalc #${step + 1}` : 'On reopen'
  const label = [
    `${title}, ${source}.`,
    `Cells ${cellRange} contain formula ${formula}.`,
    ...rows.map(r => `${r.cell} saved as ${r.saved}, changes on recalculation to ${r.recalcs.join(', ')}`),
    `${scopeLabel}: ${ratioText}. ${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="13">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      {/* Spreadsheet fx formula bar */}
      <g>
        <rect x="18" y="39" width="324" height="24" rx="4" fill="#f5f1e8" stroke="#d4cdbc" />
        <path d={`M${18 + rangeW} 39v24`} stroke="#d4cdbc" />
        <text x="24" y="55" fontStyle="italic" fontWeight="700" fontSize="11.5" fill={muted}>fx</text>
        <text x="41" y="55" fontFamily="IBM Plex Mono, monospace" fontSize={rangeSize} fill="#4c4352">{cellRange}</text>
        <text x={18 + rangeW + 7} y="55" fontFamily="IBM Plex Mono, monospace" fontSize={formulaSize}
          fontWeight="600" fill="#cb3916" opacity={0.35 + 0.65 * formulaReveal}>{formula}</text>
      </g>

      {/* Saved vs live recalculation columns */}
      <g fontSize="12" fontWeight="600" fill={muted}>
        <text x="18" y="81">Cell</text>
        <text x="148" y="81" textAnchor="middle">Saved in file</text>
        <text x="278" y="81" textAnchor="middle" fill={recalcStarted ? '#cb3916' : muted}>{headerRight}</text>
      </g>
      <g fontFamily="IBM Plex Mono, monospace" fontSize={monoSize}>
        {rows.map((r, i) => {
          const y = 102 + i * (rows.length === 2 ? 27 : 22)
          const live = r.recalcs[step]
          const changed = live !== r.saved
          const pillW = Math.min(108, Math.max(54, cw * Math.max(live.length, r.saved.length) + 12))
          return (
            <g key={r.cell}>
              <text x="18" y={y} fill={muted}>{r.cell}</text>
              <text x="148" y={y} textAnchor="middle">{r.saved}</text>
              {recalcStarted ? (
                <>
                  <text x="208" y={y} textAnchor="middle" fontWeight="700"
                    fill={changed ? '#cb3916' : teal} opacity={stepFade}>{changed ? '≠' : '='}</text>
                  <rect x={278 - pillW / 2} y={y - monoSize - 1} width={pillW} height={monoSize + 5} rx="3"
                    fill="#ffe5d0" opacity={0.45 + 0.55 * stepFade} />
                  <text x="278" y={y} textAnchor="middle" fontWeight="600" fill="#cb3916" opacity={stepFade}>{live}</text>
                </>
              ) : (
                <>
                  <text x="208" y={y} textAnchor="middle" fill="#b9b2a8">→</text>
                  <text x="278" y={y} textAnchor="middle" fill="#b9b2a8">?</text>
                </>
              )}
            </g>
          )
        })}
      </g>

      {/* True affected-rows scope bar */}
      <g fontSize="12.5">
        <text x="18" y="169" fill={muted}>{scopeLabel}</text>
        <text x="342" y="169" textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontWeight="700" fill={teal}>{ratioText}</text>
        <rect x="18" y="175" width="324" height="8" rx="3" fill="#e3dfd6" />
        <rect x="18" y="175" width={Math.max(0, 324 * barFill)} height="8" rx="3" fill={teal} />
      </g>

      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="206" fontWeight="700" fontSize="14.5" fill={teal}>{result}</text>
        <text x="18" y="226" fill={muted} fontSize="12.5">{detail}</text>
      </g>
    </svg>
  )
}

function CodeValueShift({ spec, progress }: { spec: CodeValueShiftSpec; progress: number }) {
  const shift = ease(progress, 0.24, 0.66)
  const done = ease(progress, 0.60, 0.84)
  const crimson = '#cb3916'
  const amber = '#c47a13'

  const { title, source, beforeLabel, afterLabel, maxValue, rows, reference, window: win, result, detail } = spec
  const barX = 104
  const barW = 164
  const valX = 342
  const totalSlots = rows.length + (reference ? 1 : 0)
  const rowStep = win ? (totalSlots <= 2 ? 28 : 22) : (totalSlots <= 2 ? 40 : totalSlots === 3 ? 32 : 26)
  const startY = !win && totalSlots <= 2 ? 78 : 68
  const afterActive = shift > 0.35

  const label = [
    `${title}, ${source}.`,
    `${beforeLabel} vs ${afterLabel}.`,
    ...rows.map(r => `${r.label}: ${r.beforeText} changes to ${r.afterText}`),
    ...(reference ? [`Reference ${reference.label}: ${reference.text}`] : []),
    ...(win ? [`${win.label}: ${win.kept} of ${win.items.length} kept`] : []),
    `${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      {/* Phase status strip (plain English, transitions published -> fixed) */}
      <g fontSize="11.5" fontWeight="600">
        <rect x="18" y="39" width="324" height="19" rx="4" fill="#f5f1e8" stroke="#d4cdbc" />
        <circle cx="28" cy="48.5" r="3.5" fill={afterActive ? teal : crimson} />
        <text x="37" y="52.5" fill={crimson} opacity={Math.max(0, 1 - shift * 3.2)}>{beforeLabel}</text>
        <text x="37" y="52.5" fill={teal} opacity={Math.max(0, Math.min(1, (shift - 0.35) * 3.2))}>{afterLabel}</text>
        <text x="334" y="52.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="10"
          fill={muted} opacity={Math.max(0, Math.min(1, (shift - 0.35) * 3.2))}>dashed = pub.</text>
      </g>

      {/* Main animated metric bars (start at full published value — no pointless grow-in) */}
      {rows.map((r, i) => {
        const y = startY + i * rowStep
        const bFrac = Math.min(1, r.before / maxValue)
        const aFrac = Math.min(1, r.after / maxValue)
        const curFrac = bFrac + (aFrac - bFrac) * shift
        const ghostX = barX + bFrac * barW
        const barH = rowStep <= 24 ? 12 : rowStep >= 38 ? 16 : 14
        return (
          <g key={r.label}>
            <text x="18" y={y + barH - 3} fontSize="12" fill="#21172a">{r.label}</text>
            <rect x={barX} y={y} width={barW} height={barH} rx="3" fill="#e6e1d7" />
            <rect x={barX} y={y} width={Math.max(0, curFrac * barW)} height={barH} rx="3"
              fill={afterActive ? teal : crimson} opacity={0.9} />
            {shift > 0.05 && (
              <line x1={ghostX} y1={y - 2} x2={ghostX} y2={y + barH + 2}
                stroke={crimson} strokeWidth="1.5" strokeDasharray="2.5,2" opacity={0.85 * shift} />
            )}
            <text x={valX} y={y + barH - 2.5} textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="12"
              fontWeight="700" fill={afterActive ? teal : crimson}>
              {shift < 0.45 ? r.beforeText : r.afterText}
            </text>
          </g>
        )
      })}

      {/* Optional amber reference benchmark bar */}
      {reference && (() => {
        const y = startY + rows.length * rowStep + 2
        const rFrac = Math.min(1, reference.value / maxValue)
        const barH = rowStep <= 24 ? 12 : rowStep >= 38 ? 16 : 14
        return (
          <g>
            <text x="18" y={y + barH - 3} fontSize="12" fontWeight="600" fill={amber}>{reference.label}</text>
            <rect x={barX} y={y} width={barW} height={barH} rx="3" fill="#e6e1d7" />
            <rect x={barX} y={y} width={Math.max(0, rFrac * barW)} height={barH} rx="3" fill={amber} opacity={0.85} />
            <text x={valX} y={y + barH - 2.5} textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="12"
              fontWeight="700" fill={amber}>{reference.text}</text>
          </g>
        )
      })()}

      {/* Optional dropped-window strip (e.g., 5 pre-sampling years with yr2..yr5 dropped) */}
      {win && (() => {
        const wy = 160
        const n = win.items.length
        const gap = 5
        const slotW = (324 - gap * (n - 1)) / n
        return (
          <g>
            <text x="18" y={wy - 4} fontSize="10.5" fontWeight="600" fill={muted}>{win.label}</text>
            <text x="342" y={wy - 4} textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="10.5"
              fontWeight="700" fill={shift > 0.35 ? crimson : teal}>
              {shift > 0.35 ? `${win.kept} / ${n} kept` : `${n} / ${n} intended`}
            </text>
            {win.items.map((item, idx) => {
              const x = 18 + idx * (slotW + gap)
              const dropped = idx >= win.kept && shift > 0.35
              return (
                <g key={`${item}-${idx}`}>
                  <rect x={x} y={wy} width={slotW} height="18" rx="4"
                    fill={dropped ? '#fbe8e3' : teal} stroke={dropped ? crimson : teal} strokeWidth="1"
                    opacity={dropped ? 0.95 : 0.9} />
                  <text x={x + slotW / 2} y={wy + 12.5} textAnchor="middle" fontFamily="IBM Plex Mono, monospace"
                    fontSize="10.5" fontWeight="700" fill={dropped ? crimson : '#ffffff'}>
                    {dropped ? `${item} ✗` : `${item} ✓`}
                  </text>
                </g>
              )
            })}
          </g>
        )
      })()}

      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="206" fontWeight="700" fontSize="14" fill={teal}>{result}</text>
        <text x="18" y="226" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

function CodeSplitLeak({ spec, progress }: { spec: CodeSplitLeakSpec; progress: number }) {
  const mix = ease(progress, 0.28, 0.68)
  const done = ease(progress, 0.64, 0.86)
  const crimson = '#cb3916'
  const amber = '#d48216'

  const { title, source, beforeLabel, afterLabel, trainCode, testCode, groups, result, detail } = spec
  const gridX = 86
  const cols = groups[0].actual.length
  const gap = 3
  const cellW = Math.floor((198 - gap * (cols - 1)) / cols)
  const rowStep = groups.length === 3 ? 34 : 26
  const startY = 72
  const leakedPhase = mix > 0.35

  const label = [
    `${title}, ${source}.`,
    `${beforeLabel} becomes ${afterLabel}.`,
    `${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      {/* Phase header strip */}
      <g fontSize="11.5" fontWeight="600">
        <rect x="18" y="39" width="324" height="20" rx="4" fill={leakedPhase ? '#fbe8e3' : '#edf6f4'}
          stroke={leakedPhase ? '#e8b4a6' : '#b7dad4'} />
        <circle cx="28" cy="49" r="3.5" fill={leakedPhase ? crimson : teal} />
        <text x="37" y="53" fill={teal} opacity={Math.max(0, 1 - mix * 3.2)}>{beforeLabel}</text>
        <text x="37" y="53" fill={crimson} opacity={Math.max(0, Math.min(1, (mix - 0.35) * 3.2))}>{afterLabel}</text>
      </g>

      {/* Visual slide-by-patch matrix */}
      {groups.map((g, rIdx) => {
        const y = startY + rIdx * rowStep
        const cellH = rowStep <= 28 ? 19 : 23
        const claimedTrain = g.claimed === 'train'
        const hasTrain = g.actual.includes(1)
        const hasTest = g.actual.includes(0)
        const isLeaked = leakedPhase && hasTrain && hasTest
        const statusText = isLeaked ? 'LEAKED' : (claimedTrain ? 'TRAIN' : 'TEST')
        const statusColor = isLeaked ? crimson : (claimedTrain ? teal : amber)

        return (
          <g key={g.label}>
            <text x="18" y={y + cellH - 5} fontSize="11.5" fontWeight="600" fill="#21172a">{g.label}</text>
            {g.actual.map((actVal, cIdx) => {
              const x = gridX + cIdx * (cellW + gap)
              const cellMix = ease(progress, 0.28 + cIdx * 0.03, 0.50 + cIdx * 0.03)
              const showTrain = cellMix < 0.5 ? claimedTrain : actVal === 1
              const fill = showTrain ? teal : amber
              const code = showTrain ? trainCode : testCode
              return (
                <g key={cIdx}>
                  <rect x={x} y={y} width={cellW} height={cellH} rx="3.5" fill={fill} opacity={0.9} />
                  <text x={x + cellW / 2} y={y + cellH / 2 + 3.5} textAnchor="middle"
                    fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fontWeight="700" fill="#ffffff">
                    {code}
                  </text>
                </g>
              )
            })}
            <text x="342" y={y + cellH - 5} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
              fontSize="10.5" fontWeight="700" fill={statusColor}>
              {statusText}
            </text>
          </g>
        )
      })}

      {/* Compact legend & result footer */}
      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="206" fontWeight="700" fontSize="14" fill={crimson}>{result}</text>
        <text x="18" y="226" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

function BoundLimit({ spec, progress }: { spec: BoundLimitSpec; progress: number }) {
  const reveal = ease(progress, 0.20, 0.64)
  const done = ease(progress, 0.60, 0.84)
  const crimson = '#cb3916'
  const { title, source, boundLabel, actualLabel, maxValue, rows, result, detail } = spec
  const barX = 112
  const barW = 144
  const valX = 342
  const n = rows.length
  const rowStep = n === 1 ? 52 : n === 2 ? 48 : n === 3 ? 36 : 29
  const startY = n === 1 ? 92 : n === 2 ? 75 : n === 3 ? 68 : 64
  const barH = n === 1 ? 22 : n === 2 ? 18 : n === 3 ? 15 : 12
  const active = reveal > 0.30
  const label = [
    `${title}, ${source}.`,
    `${boundLabel} vs ${actualLabel}.`,
    ...rows.map(r => `${r.label}: reported ${r.actualText}, limit ${r.boundText}`),
    `${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      <g fontSize="11.5" fontWeight="600">
        <rect x="18" y="39" width="324" height="19" rx="4"
          fill={active ? '#fbe8e3' : '#edf6f4'} stroke={active ? '#e8b4a6' : '#b7dad4'} />
        <circle cx="28" cy="48.5" r="3.5" fill={active ? crimson : teal} />
        <text x="37" y="52.5" fill={teal} opacity={Math.max(0, 1 - reveal * 3.2)}>{boundLabel}</text>
        <text x="37" y="52.5" fill={crimson} opacity={Math.max(0, Math.min(1, (reveal - 0.30) * 3.2))}>{actualLabel}</text>
        <text x="334" y="52.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fill={muted}>| limit</text>
      </g>

      {rows.map((r, i) => {
        const y = startY + i * rowStep
        const bFrac = Math.min(1, r.bound / maxValue)
        const aFrac = Math.min(1, r.actual / maxValue)
        const bx = barX + bFrac * barW
        const curFrac = bFrac + (aFrac - bFrac) * reveal
        const cx = barX + curFrac * barW
        const twoLine = n <= 3
        return (
          <g key={r.label}>
            <text x="18" y={y + barH - 2} fontSize="12" fontWeight="600" fill="#21172a">{r.label}</text>
            <rect x={barX} y={y} width={barW} height={barH} rx="3" fill="#e6e1d7" />
            {r.direction === 'exceeds' ? (
              <>
                <rect x={barX} y={y} width={Math.max(0, bFrac * barW)} height={barH} rx="3" fill={teal} opacity={0.85} />
                {cx > bx && (
                  <rect x={bx} y={y} width={Math.max(0, cx - bx)} height={barH} rx="2" fill={crimson} opacity={0.92} />
                )}
              </>
            ) : (
              <>
                <rect x={barX} y={y} width={Math.max(0, curFrac * barW)} height={barH} rx="3"
                  fill={active ? crimson : teal} opacity={0.88} />
                {bx > cx && (
                  <rect x={cx} y={y} width={Math.max(0, bx - cx)} height={barH} rx="2"
                    fill="#f8d4ca" stroke={crimson} strokeWidth="1" strokeDasharray="3 2" opacity={0.95 * reveal} />
                )}
              </>
            )}
            <line x1={bx} y1={y - 3} x2={bx} y2={y + barH + 3} stroke="#1d4d47" strokeWidth="2" />
            {twoLine ? (
              <>
                <text x={valX} y={y + (barH >= 18 ? 11 : 9.5)} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
                  fontSize="11.5" fontWeight="700" fill={active ? crimson : teal}>
                  {active ? r.actualText : r.boundText}
                </text>
                <text x={valX} y={y + (barH >= 18 ? 23 : 20.5)} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
                  fontSize="9.5" fill={muted} opacity={Math.max(0.2, reveal)}>
                  {`vs ${r.boundText}`}
                </text>
              </>
            ) : (
              <text x={valX} y={y + barH - 1.5} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
                fontSize="11" fontWeight="700" fill={active ? crimson : teal}>
                {active ? r.actualText : r.boundText}
              </text>
            )}
          </g>
        )
      })}

      <path d="M18 189H342" stroke="#d4cdbc" />
      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="208" fontWeight="700" fontSize="14" fill={crimson}>{result}</text>
        <text x="18" y="227" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

function PairedBars({ spec, progress }: { spec: PairedBarsSpec; progress: number }) {
  const bGrow = ease(progress, 0.08, 0.34)
  const aGrow = ease(progress, 0.30, 0.68)
  const done = ease(progress, 0.62, 0.86)
  const crimson = '#cb3916'
  const { title, source, seriesA, seriesB, note, maxValue, rows, result, detail } = spec
  const barX = 104
  const barW = 166
  const valX = 342
  const n = rows.length
  const rowStep = n === 2 ? 52 : n === 3 ? 38 : 29
  const startY = n === 2 ? 73 : n === 3 ? 67 : 64
  const subH = n === 2 ? 14 : n === 3 ? 11 : 9
  const subGap = n === 4 ? 2.5 : 3.5
  const showP05 =
    maxValue > 0.05 &&
    (/\bp\b|p-value|p value/i.test(`${seriesA} ${seriesB} ${title} ${result}`) ||
      /0\.05/.test(`${result} ${detail} ${note ?? ''}`))
  const p05X = showP05 ? barX + (0.05 / maxValue) * barW : null
  const p05Top = startY - 4
  const p05Bottom = startY + (n - 1) * rowStep + subH * 2 + subGap + 4
  const label = [
    `${title}, ${source}.`,
    `${seriesA} vs ${seriesB}.`,
    ...rows.map(r => `${r.label}: ${seriesA} ${r.aText}, ${seriesB} ${r.bText}`),
    `${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      <g fontSize="11" fontWeight="600">
        <rect x="18" y="38" width="324" height="19" rx="4" fill="#f5f1e8" stroke="#d4cdbc" />
        <rect x="25" y="43.5" width="8" height="8" rx="2" fill={crimson} />
        <text x="37" y="51.5" fill={crimson}>{seriesA}</text>
        {(() => {
          const bx = Math.max(116, Math.min(170, Math.round(37 + seriesA.length * 6.3 + 12)))
          return (
            <>
              <rect x={bx} y="43.5" width="8" height="8" rx="2" fill={teal} />
              <text x={bx + 12} y="51.5" fill={teal}>{seriesB}</text>
            </>
          )
        })()}
        {note && <text x="334" y="51.5" textAnchor="end" fontSize="10" fill={muted}>{note}</text>}
      </g>

      {rows.map((r, i) => {
        const y = startY + i * rowStep
        const aW = Math.min(1, r.a / maxValue) * barW * aGrow
        const bW = Math.min(1, r.b / maxValue) * barW * bGrow
        const y2 = y + subH + subGap
        const valSize = n === 4 ? 10 : 11
        return (
          <g key={r.label}>
            <text x="18" y={y + subH + subGap / 2 + 3} fontSize="12" fontWeight="600" fill="#21172a">{r.label}</text>
            <rect x={barX} y={y} width={barW} height={subH} rx="2.5" fill="#ece7dd" />
            <rect x={barX} y={y} width={Math.max(0, aW)} height={subH} rx="2.5" fill={crimson} opacity={0.9} />
            <text x={valX} y={y + subH - 1} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
              fontSize={valSize} fontWeight="700" fill={crimson} opacity={0.2 + 0.8 * aGrow}>{r.aText}</text>
            <rect x={barX} y={y2} width={barW} height={subH} rx="2.5" fill="#ece7dd" />
            <rect x={barX} y={y2} width={Math.max(0, bW)} height={subH} rx="2.5" fill={teal} opacity={0.85} />
            <text x={valX} y={y2 + subH - 1} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
              fontSize={valSize} fontWeight="600" fill={teal} opacity={0.2 + 0.8 * bGrow}>{r.bText}</text>
          </g>
        )
      })}

      {p05X !== null && (
        <g pointerEvents="none">
          <line x1={p05X} y1={p05Top} x2={p05X} y2={p05Bottom} stroke="#6e6576" strokeWidth="1.2" strokeDasharray="3 2.5" />
          <text x={Math.max(barX + 18, Math.min(barX + barW - 18, p05X))} y={Math.min(184, p05Bottom + 11)}
            textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="9.5" fontWeight="600" fill="#6e6576">
            p = 0.05
          </text>
        </g>
      )}

      <path d="M18 189H342" stroke="#d4cdbc" />
      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="208" fontWeight="700" fontSize="14" fill={crimson}>{result}</text>
        <text x="18" y="227" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

function ReagentTarget({ spec, progress }: { spec: ReagentTargetSpec; progress: number }) {
  const miss = ease(progress, 0.14, 0.36)
  const arrow = ease(progress, 0.36, 0.54)
  const hit = ease(progress, 0.52, 0.76)
  const done = ease(progress, 0.72, 0.90)
  const crimson = '#cb3916'
  const { title, source, reagent, span, claimedGene, claimedNote, claimedMatch, actualGene, actualNote, actualMatch, result, detail } = spec
  const label = [
    `${title}, ${source}.`,
    `${reagent}${span ? `, ${span}` : ''}.`,
    `Claimed ${claimedGene} (${claimedNote}): ${claimedMatch}.`,
    `Actually matches ${actualGene} (${actualNote}): ${actualMatch}.`,
    `${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      <g>
        <rect x="18" y="39" width="324" height="19" rx="4" fill="#f5f1e8" stroke="#d4cdbc" />
        <text x="26" y="52.5" fontSize="11.5" fontWeight="600" fill="#4c4352">{reagent}</text>
        {span && <text x="334" y="52.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace" fontSize="10.5" fill={muted}>{span}</text>}
      </g>

      {/* Claimed target box */}
      <g>
        <rect x="18" y="64" width="324" height="44" rx="5"
          fill={miss > 0.3 ? '#fdf3f0' : '#f8f5ee'} stroke={miss > 0.3 ? '#e4b3a6' : '#d8d2c6'} />
        <text x="28" y="79" fontSize="10" fontWeight="700" fill={muted}>CLAIMED · {claimedNote}</text>
        <text x="28" y="99" fontSize="15" fontWeight="700" fill="#21172a">{claimedGene}</text>
        <g opacity={0.15 + 0.85 * miss}>
          <rect x="252" y="73" width="80" height="26" rx="4" fill="#fbe2db" stroke={crimson} strokeWidth="1.2" />
          <text x="292" y="90.5" textAnchor="middle" fontFamily="IBM Plex Mono, monospace"
            fontSize="12" fontWeight="700" fill={crimson}>{claimedMatch}</text>
        </g>
      </g>

      {/* Arrow connector */}
      <g opacity={arrow}>
        <path d="M52 109v17m-4.5 -4.5L52 127l4.5 -5.5" fill="none" stroke={crimson} strokeWidth="1.8"
          strokeLinecap="round" strokeLinejoin="round" />
        <text x="66" y="123" fontSize="11.5" fontWeight="600" fill={crimson}>Sequence search instead matches</text>
      </g>

      {/* Actual match box */}
      <g opacity={0.2 + 0.8 * hit}>
        <rect x="18" y="131" width="324" height="44" rx="5" fill="#edf7f5" stroke="#8bc8bd" />
        <text x="28" y="146" fontSize="10" fontWeight="700" fill={teal}>ACTUAL · {actualNote}</text>
        <text x="28" y="166" fontSize="15" fontWeight="700" fill="#21172a">{actualGene}</text>
        <rect x="252" y="140" width="80" height="26" rx="4" fill="#d5eee9" stroke={teal} strokeWidth="1.2" />
        <text x="292" y="157.5" textAnchor="middle" fontFamily="IBM Plex Mono, monospace"
          fontSize="12" fontWeight="700" fill={teal}>{actualMatch}</text>
      </g>

      <path d="M18 186H342" stroke="#d4cdbc" />
      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="206" fontWeight="700" fontSize="14" fill={crimson}>{result}</text>
        <text x="18" y="226" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

function TableSwap({ spec, progress }: { spec: TableSwapSpec; progress: number }) {
  const cross = ease(progress, 0.22, 0.68)
  const done = ease(progress, 0.64, 0.86)
  const crimson = '#cb3916'
  const { title, source, leftCol, rightCol, labelA, leftA, rightA, labelB, leftB, rightB, result, detail } = spec
  const label = [
    `${title}, ${source}.`,
    `${leftCol}: ${labelA} ${leftA}, ${labelB} ${leftB}.`,
    `${rightCol}: ${labelA} ${rightA}, ${labelB} ${rightB}.`,
    `Values are swapped. ${result}. ${detail}.`,
  ].join(' ')
  const x1 = 160
  const x2 = 238
  const y1 = 86
  const y2 = 146
  const dx = (x2 - x1) * cross
  const dy = (y2 - y1) * cross

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      <g fontSize="12" fontWeight="600" fill={muted} textAnchor="middle">
        <text x="118" y="54">{leftCol}</text>
        <text x="284" y="54">{rightCol}</text>
      </g>

      {/* Row A */}
      <text x="18" y="91" fontSize="13" fontWeight="700" fill="#21172a">{labelA}</text>
      <rect x="76" y="70" width="84" height="32" rx="5"
        fill={cross > 0.5 ? '#fbe8e3' : '#f5f1e8'} stroke={cross > 0.5 ? crimson : '#d4cdbc'} strokeWidth="1.2" />
      <text x="118" y="91" textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="13" fontWeight="700"
        fill={cross > 0.5 ? crimson : '#21172a'}>{leftA}</text>
      <rect x="242" y="70" width="84" height="32" rx="5"
        fill={cross > 0.5 ? '#edf7f5' : '#f5f1e8'} stroke={cross > 0.5 ? teal : '#d4cdbc'} strokeWidth="1.2" />
      <text x="284" y="91" textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="13" fontWeight="700"
        fill={cross > 0.5 ? teal : '#21172a'}>{rightA}</text>

      {/* Row B */}
      <text x="18" y="151" fontSize="13" fontWeight="700" fill="#21172a">{labelB}</text>
      <rect x="76" y="130" width="84" height="32" rx="5"
        fill={cross > 0.5 ? '#edf7f5' : '#f5f1e8'} stroke={cross > 0.5 ? teal : '#d4cdbc'} strokeWidth="1.2" />
      <text x="118" y="151" textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="13" fontWeight="700"
        fill={cross > 0.5 ? teal : '#21172a'}>{leftB}</text>
      <rect x="242" y="130" width="84" height="32" rx="5"
        fill={cross > 0.5 ? '#fbe8e3' : '#f5f1e8'} stroke={cross > 0.5 ? crimson : '#d4cdbc'} strokeWidth="1.2" />
      <text x="284" y="151" textAnchor="middle" fontFamily="IBM Plex Mono, monospace" fontSize="13" fontWeight="700"
        fill={cross > 0.5 ? crimson : '#21172a'}>{rightB}</text>

      {/* Crossing swap arrows */}
      {cross > 0.02 && (
        <g fill="none" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
          <line x1={x1} y1={y1} x2={x1 + dx} y2={y1 + dy} stroke={crimson} />
          <line x1={x1} y1={y2} x2={x1 + dx} y2={y2 - dy} stroke={teal} />
          {cross > 0.85 && (
            <>
              <path d="M231 144l7 2l-2 -7" stroke={crimson} />
              <path d="M231 88l7 -2l-2 7" stroke={teal} />
            </>
          )}
        </g>
      )}
      <g opacity={ease(progress, 0.55, 0.78)}>
        <rect x="171" y="106" width="58" height="18" rx="9" fill="#fffcf4" stroke="#e4b3a6" />
        <text x="200" y="118.5" textAnchor="middle" fontSize="10" fontWeight="700" fill={crimson}>swapped</text>
      </g>

      <path d="M18 186H342" stroke="#d4cdbc" />
      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="206" fontWeight="700" fontSize="14" fill={crimson}>{result}</text>
        <text x="18" y="226" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

function TableBreakdown({ spec, progress }: { spec: TableBreakdownSpec; progress: number }) {
  const barFill = ease(progress, 0.45, 0.78)
  const done = ease(progress, 0.68, 0.88)
  const crimson = '#cb3916'
  const { title, source, headers, rows, scope, result, detail } = spec
  const hasScope = Boolean(scope)
  const rowStep = hasScope ? (rows.length === 2 ? 32 : 24) : (rows.length === 2 ? 44 : 32)
  const startY = hasScope ? 61 : 64
  const toneColor = (t?: 'crimson' | 'teal' | 'muted') =>
    t === 'crimson' ? crimson : t === 'teal' ? teal : t === 'muted' ? muted : '#21172a'
  const scopeTone = scope?.tone === 'teal' ? teal : crimson
  const label = [
    `${title}, ${source}.`,
    ...rows.map(r => `${r.c1}: ${r.c2}, ${r.c3}`),
    ...(scope ? [`${scope.label}: ${scope.text}`] : []),
    `${result}. ${detail}.`,
  ].join(' ')

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img" aria-label={label}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="23" fontWeight="700" fontSize="14.5">{title}</text>
      <text x="342" y="23" textAnchor="end" fill={muted} fontSize="12.5">{source}</text>
      <path d="M18 33H342" stroke="#d4cdbc" />

      <g fontSize="11" fontWeight="600" fill={muted}>
        <rect x="18" y="39" width="324" height="20" rx="3" fill="#f2ede2" />
        <text x="24" y="53">{headers[0]}</text>
        <text x="224" y="53" textAnchor="end">{headers[1]}</text>
        <text x="336" y="53" textAnchor="end">{headers[2]}</text>
      </g>

      {rows.map((r, i) => {
        const y = startY + i * rowStep
        const show = ease(progress, 0.08 + i * 0.14, 0.24 + i * 0.14)
        const textY = y + rowStep * 0.66
        return (
          <g key={`${r.c1}-${i}`}>
            {i > 0 && <path d={`M18 ${y}H342`} stroke="#e7e1d6" />}
            <text x="24" y={textY} fontSize="12.5" fontWeight="600" fill="#21172a">{r.c1}</text>
            <text x="224" y={textY} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
              fontSize="12" fill={muted} opacity={0.35 + 0.65 * show}>{r.c2}</text>
            <text x="336" y={textY} textAnchor="end" fontFamily="IBM Plex Mono, monospace"
              fontSize="12.5" fontWeight="700" fill={toneColor(r.tone)} opacity={0.15 + 0.85 * show}>{r.c3}</text>
          </g>
        )
      })}

      {scope && (
        <g>
          <text x="18" y="156" fontSize="12" fill={muted}>{scope.label}</text>
          <text x="342" y="156" textAnchor="end" fontFamily="IBM Plex Mono, monospace"
            fontSize="12" fontWeight="700" fill={scopeTone}>{scope.text}</text>
          <rect x="18" y="164" width="324" height="9" rx="4" fill="#e3dfd6" />
          <rect x="18" y="164" width={Math.max(0, 324 * (scope.affected / scope.total) * barFill)}
            height="9" rx="4" fill={scopeTone} />
        </g>
      )}

      <path d="M18 188H342" stroke="#d4cdbc" />
      <g opacity={0.25 + 0.75 * done}>
        <text x="18" y="207" fontWeight="700" fontSize="14" fill={scopeTone}>{result}</text>
        <text x="18" y="226" fill={muted} fontSize="12">{detail}</text>
      </g>
    </svg>
  )
}

export function DynamicExplainer({ spec: raw, item, progress, onError }: {
  spec: unknown
  item: Pick<Item, 'id' | 'image_compare'>
  progress: number
  onError?: () => void
}) {
  const spec = useMemo(() => parseExplainerSpec(raw), [raw])
  if (!spec) return null
  const p = Number.isFinite(progress) ? Math.max(0, Math.min(1, progress)) : 0
  switch (spec.kind) {
    case 'offsets': {
      const total = spec.total ?? 1
      return (
        <OffsetScene progress={p} frame={{
          title: spec.title, source: spec.source, colA: spec.colA, colB: spec.colB, shiftUnit: spec.shiftLabel,
          rows: spec.rows.map(r => [r.a, r.b, r.shift, r.tail, r.label]),
          caption: spec.result, fill: (spec.matched ?? total) / total, scope: spec.detail,
        }} />
      )
    }
    case 'averages':
      return <AveragesCard spec={spec} progress={p} />
    case 'streams': {
      const example: StreamExample = {
        generator: spec.generator, source: spec.source, column: spec.column, cells: spec.cells,
        firstRow: spec.firstRow, offset: spec.offset, scale: spec.scale, decimals: spec.decimals,
        draws: spec.draws, published: spec.published, blocks: spec.blocks, result: spec.result, scope: spec.scope,
      }
      return <StreamScene example={example} progress={p} />
    }
    case 'paired_crops': {
      const pair = item.image_compare
      if (!pair?.panel_a_url || !pair.panel_b_url) return null
      return <PairedCrops id={item.id} pair={pair} progress={p} onError={onError ?? (() => {})}
        labelA={spec.labelA} labelB={spec.labelB} alignedFade={spec.alignedFade} />
    }
    case 'series':
      switch (spec.variant) {
        case 'recordings': return <Recordings data={spec.data} progress={p} />
        case 'scaled': return <Scaled data={spec.data} progress={p} />
        case 'overlay': return <Overlay data={spec.data} progress={p} />
        case 'curve_check': return <CurveComparison data={spec.data} progress={p} />
      }
    case 'volatile_formula':
      return <VolatileFormula spec={spec} progress={p} />
    case 'code_proof':
      return spec.variant === 'split_leak'
        ? <CodeSplitLeak spec={spec} progress={p} />
        : <CodeValueShift spec={spec} progress={p} />
    case 'bound_check':
      return spec.variant === 'paired_bars'
        ? <PairedBars spec={spec} progress={p} />
        : <BoundLimit spec={spec} progress={p} />
    case 'reagent_target':
      return <ReagentTarget spec={spec} progress={p} />
    case 'table_check':
      return spec.variant === 'swap'
        ? <TableSwap spec={spec} progress={p} />
        : <TableBreakdown spec={spec} progress={p} />
  }
}
