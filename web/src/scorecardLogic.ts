import type { JournalScorecardRow, RuleStandardizedMetrics } from './api'

export function selectScorecardJournals(
  rows: JournalScorecardRow[],
  query = '',
): JournalScorecardRow[] {
  const q = query.trim().toLowerCase()
  return [...rows]
    .filter((row) => {
      const m = row.overall
      if (m.decided_hits <= 0 || m.observed_expected_ratio == null) return false
      if (!q && m.decided_hits < 20 && m.expected_hits < 3 && m.confirmed_hits < 3) return false
      if (q && !row.journal.toLowerCase().includes(q)) return false
      return true
    })
    .sort(
      (a, b) =>
        b.overall.decided_hits - a.overall.decided_hits ||
        b.overall.confirmed_hits - a.overall.confirmed_hits ||
        b.audited_papers - a.audited_papers ||
        a.journal.localeCompare(b.journal),
    )
}

export type OeTone = 'crimson' | 'amber' | 'teal' | 'neutral'

export function oeTone(metrics: RuleStandardizedMetrics): OeTone {
  const ratio = metrics.observed_expected_ratio
  if (ratio == null || metrics.low_sample) return 'neutral'
  if (metrics.oe_ci_low != null && metrics.oe_ci_low > 1.35) return 'crimson'
  if (metrics.oe_ci_low != null && metrics.oe_ci_low > 1.0) return 'amber'
  if (metrics.oe_ci_high != null && metrics.oe_ci_high < 0.85) return 'teal'
  return 'neutral'
}

export function formatOe(ratio: number | null): string {
  if (ratio == null) return '—'
  if (ratio === 0) return '0.0×'
  if (ratio >= 10) return ratio.toFixed(1) + '×'
  return ratio.toFixed(2) + '×'
}

export function formatPct(pct: number): string {
  if (pct >= 99.95) return '100%'
  if (pct > 0 && pct < 0.1) return '<0.1%'
  return pct.toFixed(1) + '%'
}

export function logScalePosition(ratio: number, minVal = 0.25, maxVal = 4.0): number {
  const clamped = Math.max(minVal, Math.min(maxVal, ratio))
  const lo = Math.log(minVal)
  const hi = Math.log(maxVal)
  return ((Math.log(clamped) - lo) / (hi - lo)) * 100
}
