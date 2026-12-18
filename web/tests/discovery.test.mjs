import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { runnerImport } from 'vite'

const {
  module: { filterUnseenRelated, hasAnimatedExplainer, pickRandomFinding },
} = await runnerImport('./src/history.ts')
const {
  module: { DetailExplainer },
} = await runnerImport('./src/components/featured/DetailExplainer.tsx')

const makePoolEntry = (overrides) => ({
  id: 1,
  paper_id: 'PMC1',
  issue_type: 'synthetic_or_prng_data',
  effective_severity: 'critical',
  has_explainer_spec: false,
  has_visual_proof: false,
  has_image_compare: false,
  outcome_changing: false,
  is_eligible_for_scene: true,
  ...overrides,
})

test('filterUnseenRelated skips viewed studies, current study, and duplicate papers', () => {
  const candidates = [
    { id: 10, paper_id: 'PMC_CURRENT' },
    { id: 11, paper_id: 'PMC_SEEN' },
    { id: 12, paper_id: 'PMC_A' },
    { id: 13, paper_id: 'PMC_A' },
    { id: 14, paper_id: 'PMC_B' },
    { id: 15, paper_id: 'PMC_C' },
    { id: 16, paper_id: 'PMC_D' },
  ]
  const out = filterUnseenRelated(
    candidates,
    new Set(['PMC_SEEN']),
    new Set(['PMC_CURRENT']),
    3,
  )
  assert.deepEqual(
    out.map((x) => x.paper_id),
    ['PMC_A', 'PMC_B', 'PMC_C'],
  )
})

test('pickRandomFinding prioritizes unseen animated explainers and avoids loops', () => {
  const catalogIds = new Set([100])
  const pool = [
    makePoolEntry({ id: 100, paper_id: 'PMC_CAT', is_eligible_for_scene: true }),
    makePoolEntry({ id: 101, paper_id: 'PMC_SPEC', has_explainer_spec: true }),
    makePoolEntry({ id: 102, paper_id: 'PMC_INELIGIBLE', has_explainer_spec: true, is_eligible_for_scene: false }),
    makePoolEntry({ id: 103, paper_id: 'PMC_VISUAL', has_visual_proof: true }),
    makePoolEntry({ id: 104, paper_id: 'PMC_PLAIN' }),
  ]

  assert.equal(hasAnimatedExplainer(pool[0], catalogIds), true)
  assert.equal(hasAnimatedExplainer(pool[1], catalogIds), true)
  assert.equal(hasAnimatedExplainer(pool[2], catalogIds), false)

  // Tier 1: picks from unseen animated explainers (PMC_CAT or PMC_SPEC).
  const first = pickRandomFinding(pool, new Set(), null, catalogIds, () => 0.0)
  assert.equal(first?.paper_id, 'PMC_CAT')

  const second = pickRandomFinding(pool, new Set(['PMC_CAT']), 'PMC_CAT', catalogIds, () => 0.0)
  assert.equal(second?.paper_id, 'PMC_SPEC')

  // Tier 2: once animated explainers are viewed, prefers visual/outcome-changing unseen studies.
  const third = pickRandomFinding(
    pool,
    new Set(['PMC_CAT', 'PMC_SPEC']),
    'PMC_SPEC',
    catalogIds,
    () => 0.0,
  )
  assert.equal(third?.paper_id, 'PMC_VISUAL')

  // Tier 3: remaining unseen studies.
  const fourth = pickRandomFinding(
    pool,
    new Set(['PMC_CAT', 'PMC_SPEC', 'PMC_VISUAL']),
    'PMC_VISUAL',
    catalogIds,
    () => 0.99,
  )
  assert.equal(fourth?.paper_id, 'PMC_PLAIN')

  // Tier 4: all studies seen — never picks currentPaperId, prefers animated explainers.
  const wrap = pickRandomFinding(
    pool,
    new Set(pool.map((p) => p.paper_id)),
    'PMC_CAT',
    catalogIds,
    () => 0.0,
  )
  assert.equal(wrap?.paper_id, 'PMC_SPEC')
})

test('DetailExplainer renders video player for curated scenes and paired image crops', () => {
  const base = {
    id: 3761,
    paper_id: 'PMC10067939',
    effective_severity: 'critical',
    effective_verdict: 'confirmed',
    conclusion_impact: 'changes_or_invalidates_outcome',
    issue_type: 'vector_or_data_duplication',
    title: 'Midpoint',
    summary: 'Midpoint summary',
    lay_title: null,
    lay_summary: null,
    lay_what_happened: null,
    lay_why_it_matters: null,
    has_correction: false,
    has_expression_of_concern: false,
    visual_proofs: [],
    impact_grade: 'A',
    impact_score: 70,
    impact_clinical: 7,
    impact_industry: 7,
    impact_academic: 7,
    impact_public: 7,
    impact_summary: null,
    impact_evidence: {},
    impact_graded_at: null,
    journal_canonical: 'Nature Communications',
    field_canonical: 'biology',
    venue_tier: 'leading_specialty',
    citations: 50,
    year: 2023,
    is_on_pubpeer: false,
    pubpeer_comment_count: 0,
    is_retracted: false,
    pubpeer_url: null,
  }

  const midpointHtml = renderToStaticMarkup(createElement(DetailExplainer, { finding: base }))
  assert.match(midpointHtml, /Visual walkthrough/)
  assert.match(midpointHtml, /<svg[^>]+role="img"/)
  assert.match(midpointHtml, /type="range"/)

  const imageFinding = {
    ...base,
    id: 999999,
    paper_id: 'PMC9999999',
    image_compare: {
      panel_a_label: 'Control',
      panel_b_label: 'Treated',
      panel_a_url: 'https://example.com/a.png',
      panel_b_url: 'https://example.com/b.png',
    },
  }
  const cropsHtml = renderToStaticMarkup(createElement(DetailExplainer, { finding: imageFinding }))
  assert.match(cropsHtml, /Visual walkthrough/)
  assert.match(cropsHtml, /Control/)
  assert.match(cropsHtml, /Treated/)

  // Retracted or scene-less findings render empty.
  const retractedHtml = renderToStaticMarkup(
    createElement(DetailExplainer, { finding: { ...base, is_retracted: true } }),
  )
  assert.equal(retractedHtml, '')
})
