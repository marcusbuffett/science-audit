import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { runnerImport } from 'vite'

const { module: { features, resolveFeature } } = await runnerImport('./src/components/featured/FeaturedFindings.tsx')
const { module: { PairedCrops } } = await runnerImport('./src/components/featured/PairedCrops.tsx')
const { module: { buildTransformPlan } } = await runnerImport('./src/components/imageTransform.ts')

const align4943 = {
  a_w: 281,
  a_h: 280,
  b_w: 323,
  b_h: 319,
  matrix: [0.62546, 0.62614, -0.62614, 0.62546, 115.13, 41.7],
  note: 'Aligned for overlay (rot +45° · scale 0.89× · shift (+115, +42 px)) — original unaltered PNGs',
  color_match: {
    note: 'color tone matched',
    fe_color_matrix: [
      0.8467, 0, 0, 0, -0.0039,
      0, 0.5719, 0, 0, 0.0018,
      0, 0, 0.4952, 0, 0.0082,
      0, 0, 0, 1, 0,
    ],
  },
}

function mockRecord(feature, overrides = {}) {
  const isPair = feature.Scene === 'pair'
  return {
    paper: {
      pmcid: feature.pmcid,
      journal_canonical: isPair ? 'Nature Communications' : 'Nature',
      year: isPair ? 2015 : 2025,
      is_retracted: false,
      has_correction: false,
      has_expression_of_concern: false,
      ...(overrides.paper || {}),
    },
    finding: {
      id: feature.id,
      effective_verdict: 'confirmed',
      effective_severity: 'critical',
      cross_model_verified: true,
      issue_type: feature.issue,
      conclusion_impact: feature.impact,
      image_compare: isPair
        ? {
            panel_a_label: 'Fig. 8a K PBS',
            panel_b_label: 'Fig. 7c F Gd@C82(OH)22',
            panel_a_url: '/a.png',
            panel_b_url: '/b.png',
            align: align4943,
          }
        : undefined,
      ...(overrides.finding || {}),
    },
  }
}

test('refreshed featured lineup includes two major biomedical data findings and one multi-transform image finding', () => {
  assert.equal(features.length, 3)
  assert.deepEqual(features.map(f => f.id), [9290, 4266, 4943])
  assert.equal(features.filter(f => f.Scene === 'pair').length, 1)

  for (const feature of features) {
    const resolved = resolveFeature(feature, mockRecord(feature))
    assert.ok(resolved, `expected finding #${feature.id} to resolve`)
    if (feature.Scene === 'pair') {
      assert.ok(resolved.pair, 'image feature retains image_compare payload')
      assert.ok((resolved.durationMs ?? 0) >= 6600, 'multi-step image feature gets comfortable duration')
    }
  }
})

test('resolveFeature withdraws findings that fail verification, notice, impact, or alignment checks', () => {
  const [stemCells, , cells] = features
  assert.equal(resolveFeature(stemCells, undefined), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { paper: { pmcid: 'PMC000000' } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { paper: { is_retracted: true } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { paper: { has_correction: true } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { paper: { has_expression_of_concern: true } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { finding: { cross_model_verified: false } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { finding: { effective_verdict: 'under_review' } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { finding: { effective_severity: 'medium' } })), null)
  assert.equal(resolveFeature(stemCells, mockRecord(stemCells, { finding: { conclusion_impact: 'undermines_key_figure' } })), null)
  assert.equal(resolveFeature(cells, mockRecord(cells, { finding: { image_compare: null } })), null)
  assert.equal(
    resolveFeature(cells, mockRecord(cells, {
      finding: {
        image_compare: {
          panel_a_label: 'A', panel_b_label: 'B', panel_a_url: '/a.png', panel_b_url: '/b.png',
          align: { a_w: 100, a_h: 100, b_w: 100, b_h: 100, matrix: [1, 0, 0, 1, 0, 0] },
        },
      },
    })),
    null,
    'identity alignment without transformation steps is rejected for featured image card',
  )
})

test('all three featured scenes render accessible finite frames and #4943 steps through all transformations', () => {
  const plan = buildTransformPlan(align4943)
  assert.deepEqual(
    plan.steps.map(s => s.kind),
    ['original', 'rotate', 'scale', 'crop', 'color', 'compare'],
  )

  const pair = mockRecord(features[2]).finding.image_compare
  for (const feature of features) {
    const frames = [0, 0.45, 1].map(progress => {
      const markup = feature.Scene === 'pair'
        ? renderToStaticMarkup(createElement(PairedCrops, { id: feature.id, pair, progress, onError: () => {} }))
        : renderToStaticMarkup(createElement(feature.Scene, { id: feature.id, progress }))
      assert.match(markup, /<(?:svg|div)[^>]+role="img"/)
      assert.match(markup, /aria-label="[^"]+"/)
      assert.doesNotMatch(markup, /NaN|Infinity|undefined/)
      if (feature.Scene === 'pair') {
        assert.doesNotMatch(markup, /<image\b/, 'web PairedCrops must not emit inline SVG <image>')
      }
      return markup
    })
    assert.notEqual(frames[0], frames[2], `scene #${feature.id} animates from start to finish`)
  }
})

test('AlignedStage keeps merged labels apart when the shared overlap is narrow', () => {
  const narrowPair = {
    panel_a_label: 'ED 6e · Piezo^KO',
    panel_b_label: 'ED 1h · Piezo>mCh',
    panel_a_url: '/a.png',
    panel_b_url: '/b.png',
    align: {
      a_w: 291, a_h: 405, b_w: 367, b_h: 204,
      matrix: [0.03702, -1.08477, -1.17944, -0.0422, 255.72, 436.45],
    },
  }
  const merged = renderToStaticMarkup(createElement(PairedCrops, {
    id: 9432, pair: narrowPair, progress: 0.95, onError: () => {},
  }))
  // Merged labels should fall back to layout.full edges (x="14" and x="346") instead of colliding over a narrow curtain.
  assert.match(merged, /<text x="14" y="24">ED 6e · Piezo\^KO<\/text>/)
  assert.match(merged, /<text x="346" y="24" text-anchor="end" fill="#076e66">ED 1h · Piezo&gt;mCh<\/text>/)
})
