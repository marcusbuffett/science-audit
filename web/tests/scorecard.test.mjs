import assert from 'node:assert/strict'
import test from 'node:test'
import {
  formatOe,
  formatPct,
  logScalePosition,
  oeTone,
  selectScorecardJournals,
} from '../src/scorecardLogic.ts'

function mod(overrides = {}) {
  return {
    total_hits: 100,
    decided_hits: 60,
    queue_audited_pct: 60,
    confirmed_hits: 10,
    expected_hits: 10.0,
    precision_pct: 16.7,
    expected_precision_pct: 16.7,
    observed_expected_ratio: 1.0,
    oe_ci_low: 0.48,
    oe_ci_high: 1.84,
    low_sample: false,
    ...overrides,
  }
}

function row(overrides = {}) {
  const baseMod = mod()
  return {
    journal: 'Test Journal',
    venue_tier: 'standard',
    filter_journal: 'Test Journal',
    audited_papers: 1000,
    open_full_papers: 1000,
    manuscript_pdf_papers: 0,
    tables_only_papers: 0,
    with_workbooks_papers: 0,
    open_share_pct: 100,
    rules_audited: 8,
    random_decided_hits: 0,
    random_confirmed_hits: 0,
    unbiased_confirmed_papers: 10,
    targeted_confirmed_papers: 0,
    total_confirmed_papers: 10,
    total_confirmed_findings: 10,
    outcome_changing_findings: 4,
    retracted_papers: 0,
    corrected_papers: 0,
    eoc_papers: 0,
    any_notice_papers: 0,
    notice_checked_papers: 10,
    overall: baseMod,
    image: baseMod,
    source_data: baseMod,
    text_stats: baseMod,
    ...overrides,
  }
}

test('selectScorecardJournals sorts by decided leads, applies search, and filters tiny rows by default', () => {
  const rows = [
    row({ journal: 'Nature', audited_papers: 13534, overall: mod({ decided_hits: 1722, confirmed_hits: 55, expected_hits: 109.8, observed_expected_ratio: 0.5 }) }),
    row({ journal: 'PLOS ONE', audited_papers: 335425, overall: mod({ decided_hits: 1450, confirmed_hits: 219, expected_hits: 188.9, observed_expected_ratio: 1.16 }) }),
    row({ journal: 'Tiny Journal', audited_papers: 300, overall: mod({ decided_hits: 4, confirmed_hits: 0, expected_hits: 0.4, observed_expected_ratio: 0, low_sample: true }) }),
  ]

  assert.deepEqual(
    selectScorecardJournals(rows).map((r) => r.journal),
    ['Nature', 'PLOS ONE'],
  )
  assert.deepEqual(
    selectScorecardJournals(rows, 'tiny').map((r) => r.journal),
    ['Tiny Journal'],
  )
  assert.deepEqual(
    selectScorecardJournals(rows, 'plos').map((r) => r.journal),
    ['PLOS ONE'],
  )
})

test('oeTone respects low_sample and CI thresholds', () => {
  assert.equal(oeTone(mod({ observed_expected_ratio: 2.41, oe_ci_low: 1.97, oe_ci_high: 2.9, low_sample: false })), 'crimson')
  assert.equal(oeTone(mod({ observed_expected_ratio: 2.41, oe_ci_low: 1.97, oe_ci_high: 2.9, low_sample: true })), 'neutral')
  assert.equal(oeTone(mod({ observed_expected_ratio: 1.16, oe_ci_low: 1.01, oe_ci_high: 1.32, low_sample: false })), 'amber')
  assert.equal(oeTone(mod({ observed_expected_ratio: 0.5, oe_ci_low: 0.38, oe_ci_high: 0.65, low_sample: false })), 'teal')
  assert.equal(oeTone(mod({ observed_expected_ratio: 0.96, oe_ci_low: 0.63, oe_ci_high: 1.39, low_sample: false })), 'neutral')
})

test('formatting and symmetric 0.25x-4x log scale helpers work cleanly', () => {
  assert.equal(formatOe(null), '—')
  assert.equal(formatOe(0), '0.0×')
  assert.equal(formatOe(15.47), '15.5×')
  assert.equal(formatPct(99.98), '100%')
  assert.ok(Math.abs(logScalePosition(1.0) - 50) < 1e-9)
  assert.ok(Math.abs(logScalePosition(0.25) - 0) < 1e-9)
  assert.ok(Math.abs(logScalePosition(4.0) - 100) < 1e-9)
})
