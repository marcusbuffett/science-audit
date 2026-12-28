import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { runnerImport } from 'vite'

const { module: { PairedCrops } } =
  await runnerImport('./src/components/featured/PairedCrops.tsx')
const { module: { buildTransformPlan, decompose } } =
  await runnerImport('./src/components/imageTransform.ts')

// Compatibility view of the plan for the geometry assertions below.
function decomposeAlign(align) {
  const plan = buildTransformPlan(align)
  const d = decompose(align.matrix)
  return {
    flip: d.flip !== 'none',
    rotation: (d.angleDeg * Math.PI) / 180,
    scale: (d.sx + d.sy) / 2,
    overlapPct: plan.overlap ? plan.overlap.fracA : 0,
    steps: plan.steps,
    plan,
  }
}

const { module: { planScene, isImagePlan, ListScene } } =
  await runnerImport('./src/components/featured/ListScene.tsx')

// Affine matrix for finding #9697: near-identity with small rotation and shift.
// Maps Panel B native pixels → Panel A native pixels.
const align9697 = {
  a_w: 128, a_h: 108,
  b_w: 128, b_h: 108,
  matrix: [1.00021, -0.0004, 0.0004, 1.00021, 21.57, -66.93],
}

const pairNoAlign = {
  panel_a_label: 'A', panel_b_label: 'B',
  panel_a_url: '/a.png', panel_b_url: '/b.png',
}

const pairWithAlign = {
  ...pairNoAlign,
  align: align9697,
}

// ── decomposeAlign ───────────────────────────────────────────────────────────

test('decomposeAlign: identity matrix', () => {
  const result = decomposeAlign({
    a_w: 100, a_h: 100, b_w: 100, b_h: 100,
    matrix: [1, 0, 0, 1, 0, 0],
  })
  assert.ok(Math.abs(result.rotation) < 1e-9, 'no rotation')
  assert.ok(Math.abs(result.scale - 1) < 1e-9, 'scale = 1')
  assert.equal(result.flip, false, 'no flip')
  assert.ok(result.overlapPct > 0.99, 'full overlap for identity')
})

test('decomposeAlign: 90-degree rotation', () => {
  const result = decomposeAlign({
    a_w: 100, a_h: 100, b_w: 100, b_h: 100,
    matrix: [0, 1, -1, 0, 100, 0],
  })
  assert.ok(Math.abs(result.rotation - Math.PI / 2) < 1e-6, '90° rotation')
  assert.ok(Math.abs(result.scale - 1) < 1e-6, 'scale = 1')
})

test('decomposeAlign: flip (negative determinant)', () => {
  const result = decomposeAlign({
    a_w: 100, a_h: 100, b_w: 100, b_h: 100,
    matrix: [-1, 0, 0, 1, 100, 0],
  })
  assert.equal(result.flip, true, 'flip detected when det < 0')
})

test('decomposeAlign: scale factor', () => {
  const result = decomposeAlign({
    a_w: 100, a_h: 100, b_w: 50, b_h: 50,
    matrix: [2, 0, 0, 2, 0, 0],
  })
  assert.ok(Math.abs(result.scale - 2) < 1e-9, 'scale = 2')
})

test('decomposeAlign: #9697 near-identity matrix', () => {
  const result = decomposeAlign(align9697)
  assert.ok(Math.abs(result.scale - 1) < 0.01, 'scale ≈ 1')
  assert.ok(Math.abs(result.rotation) < 0.01, 'rotation < 0.01 rad')
  assert.equal(result.flip, false)
  // With shift (-66.93 in y), overlap < 100%
  assert.ok(result.overlapPct < 1, 'partial overlap')
  assert.ok(result.overlapPct > 0, 'some overlap')
})

test('decomposeAlign: no overlap when B is entirely outside A', () => {
  const result = decomposeAlign({
    a_w: 100, a_h: 100, b_w: 10, b_h: 10,
    matrix: [1, 0, 0, 1, 200, 200], // shifted far outside
  })
  assert.equal(result.overlapPct, 0, 'no overlap')
})

// ── PairedCrops backward compatibility (no align) ────────────────────────────

test('PairedCrops without align: frames[0] === frames[3] (hold at rest)', () => {
  const frames = [0, 0.35, 0.65, 1].map(progress =>
    renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress, pair: pairNoAlign, onError: () => {} }))
  )
  assert.equal(frames[0], frames[3], 'holds original side-by-side at rest')
  const textCount = (frames[0].match(/<text /g) || []).length
  assert.equal(textCount, 2, 'exactly two labels')
})

test('PairedCrops without align: animates between frames', () => {
  const frames = [0, 0.35, 0.65, 1].map(progress =>
    renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress, pair: pairNoAlign, onError: () => {} }))
  )
  assert.notEqual(frames[0], frames[1], 'frame 0 ≠ frame 1')
  assert.notEqual(frames[1], frames[3], 'frame 1 ≠ frame 3')
})

// ── PairedCrops with align ───────────────────────────────────────────────────

test('PairedCrops with align: renders without NaN or Infinity', () => {
  for (const p of [0, 0.25, 0.5, 0.75, 1]) {
    const html = renderToStaticMarkup(
      createElement(PairedCrops, { id: 99999, progress: p, pair: pairWithAlign, onError: () => {} })
    )
    assert.doesNotMatch(html, /NaN|Infinity|undefined/, 'no bad values at p=' + p)
    assert.match(html, /<(?:div|svg)[^>]+role="img"/)
    assert.doesNotMatch(html, /<image\b/, 'web PairedCrops must not emit inline SVG <image>')
  }
})

test('PairedCrops with align: affine matrix appears in overlay phase', () => {
  const html = renderToStaticMarkup(
    createElement(PairedCrops, { id: 99999, progress: 0.5, pair: pairWithAlign, onError: () => {} })
  )
  // The matrix values should appear in the transform attribute
  assert.match(html, /matrix\(/, 'uses matrix transform')
})

test('PairedCrops with align: side-by-side at p=0, single-panel overlay at p=0.5', () => {
  const p0 = renderToStaticMarkup(
    createElement(PairedCrops, { id: 99999, progress: 0, pair: pairWithAlign, onError: () => {} })
  )
  const p5 = renderToStaticMarkup(
    createElement(PairedCrops, { id: 99999, progress: 0.5, pair: pairWithAlign, onError: () => {} })
  )
  assert.notEqual(p0, p5, 'p=0 and p=0.5 render differently')
  // At p=0 both /a.png and /b.png should appear
  assert.match(p0, /\/a\.png/)
  assert.match(p0, /\/b\.png/)
})

test('PairedCrops with align: interactive stepIndex drives rendering', () => {
  const step0 = renderToStaticMarkup(
    createElement(PairedCrops, {
      id: 99999, progress: 0, pair: pairWithAlign, onError: () => {},
      interactive: true, stepIndex: 0,
    })
  )
  const step1 = renderToStaticMarkup(
    createElement(PairedCrops, {
      id: 99999, progress: 0, pair: pairWithAlign, onError: () => {},
      interactive: true, stepIndex: 1,
    })
  )
  assert.notEqual(step0, step1, 'different steps render differently')
})

test('PairedCrops with align: clipPath is defined in the same SVG context as its use', () => {
  const html = renderToStaticMarkup(
    createElement(PairedCrops, { id: 99999, progress: 0.5, pair: pairWithAlign, onError: () => {} })
  )
  // clipPath id used in clipPath attribute
  const clipMatch = html.match(/clip-path="url\(#([^)]+)\)"/)
  if (clipMatch) {
    const id = clipMatch[1]
    assert.match(html, new RegExp('id="' + id + '"'), 'clipPath id is defined')
  }
})

// ── Stroke width audit ───────────────────────────────────────────────────────

// Verify the thick strokes (originally 4.3–5.0 px) have been reduced.
// Decorative elements (release outer ~3.2, checkmark ~2.5) are allowed up to 3.5.
test('no data-line stroke widths exceed 3.5 px in Series, Curves, Survival', async () => {
  const { module: { Series } } = await runnerImport('./src/components/featured/Series.tsx')
  const { module: { Curves } } = await runnerImport('./src/components/featured/Curves.tsx')
  const { module: { Survival } } = await runnerImport('./src/components/featured/Survival.tsx')

  const components = [
    ['Series', Series, { id: 3477 }],
    ['Curves', Curves, { id: 3477 }],
    ['Survival', Survival, { id: 2233 }],
  ]

  for (const [name, Component, props] of components) {
    for (const progress of [0, 0.5, 1]) {
      const html = renderToStaticMarkup(createElement(Component, { ...props, progress }))
      const matches = [...html.matchAll(/stroke-width="([^"]+)"/g)]
      for (const [, val] of matches) {
        const n = parseFloat(val)
        assert.ok(
          isNaN(n) || n <= 3.5,
          `${name} at p=${progress}: stroke-width="${val}" exceeds 3.5 — was not slimmed`
        )
      }
    }
  }
})

// ── Step-by-step transform decomposition & non-video ListScene ───────────────

test('buildTransformPlan builds ordered steps and frames partial overlaps like #9697', () => {
  const d9697 = decomposeAlign(align9697)
  assert.deepEqual(d9697.steps.map(s => s.kind), ['original', 'crop', 'compare'])
  assert.ok(d9697.plan.viewport.h < align9697.a_h, 'viewport zooms vertically onto the 29.3% shared strip')

  // Combined horizontal flip + 90° rotation + anisotropic scale (1.14x / 0.84x)
  const dFull = decomposeAlign({
    a_w: 200, a_h: 200, b_w: 200, b_h: 200,
    matrix: [0, -1.14, -0.84, 0, 180, 190],
  })
  const fullKinds = dFull.steps.map(s => s.kind)
  assert.deepEqual(fullKinds.filter(k => k !== 'rotate'), ['original', 'flip', 'scale', 'crop', 'compare'])
})

test('AlignedCrops clips on untransformed parent (overflow:hidden div interactively; <g clipPath> in video SVG)', () => {
  const interactiveHtml = renderToStaticMarkup(
    createElement(PairedCrops, {
      id: 9697, progress: 0, pair: pairWithAlign, onError: () => {},
      interactive: true, stepIndex: 2, compareSplit: 0.5, compareMode: 'split',
    })
  )
  assert.match(interactiveHtml, /overflow:hidden[^>]*><img[^>]+src="\/b\.png"[^>]*transform:matrix\(/)
  assert.doesNotMatch(interactiveHtml, /<image\b/, 'interactive feed must not use SVG <image>')
  assert.match(interactiveHtml, /<line /, 'renders crisp split-curtain divider line')

  const videoHtml = renderToStaticMarkup(
    createElement(PairedCrops, {
      id: 9697, progress: 0.9, pair: pairWithAlign, onError: () => {}, svgOnly: true,
    })
  )
  assert.match(videoHtml, /<g clip-path="url\(#[^)]+-b\)"[^>]*><image[^>]*transform="matrix\(/)
  assert.match(videoHtml, /<line /, 'video path renders crisp split-curtain divider line')
})

test('ListScene renders interactive steps for image plans and top-right Replay button for animated plans', () => {
  assert.equal(isImagePlan({ source: 'crops' }), true)
  assert.equal(isImagePlan({ source: 'catalog', scene: 'pair' }), true)
  assert.equal(isImagePlan({ source: 'spec', spec: { kind: 'paired_crops', labelA: 'A', labelB: 'B' } }), true)
  assert.equal(isImagePlan({ source: 'catalog', scene: () => null }), false)

  const imgItem = {
    id: 9697, paper_id: 'PMC5608916', effective_verdict: 'confirmed',
    is_retracted: false, has_expression_of_concern: false, has_correction: false,
    image_compare: pairWithAlign,
    explainer_spec: { kind: 'paired_crops', labelA: 'Fig. 8e · plenti', labelB: 'Fig. 8e · miR-34a', alignedFade: true },
  }
  const imgHtml = renderToStaticMarkup(
    createElement(MemoryRouter, null, createElement(ListScene, { item: imgItem, fallback: null }))
  )
  assert.match(imgHtml, /scene-controls/)
  assert.match(imgHtml, />Original</)
  assert.match(imgHtml, />Crop overlap</)
  assert.match(imgHtml, />Slide to compare</)
  assert.doesNotMatch(imgHtml, /scene-replay/, 'image comparison does not render video replay overlay')

  const seriesItem = {
    id: 3724, paper_id: 'PMC11297324', effective_verdict: 'confirmed',
    is_retracted: false, has_expression_of_concern: false, has_correction: false,
  }
  const seriesHtml = renderToStaticMarkup(
    createElement(MemoryRouter, null, createElement(ListScene, { item: seriesItem, fallback: null }))
  )
  assert.match(seriesHtml, /class="scene-replay"/)
  assert.match(seriesHtml, /aria-label="Replay animation"/)
})

test('reel restarts the transform at each boundary and holds the final match', () => {
  const derived = ['First', 'Second'].map(label => ({ panel_b_label: label, panel_b_url: '/' + label, align: align9697 }))
  const render = progress => renderToStaticMarkup(createElement(PairedCrops, {
    pair: { ...pairWithAlign, derived }, id: -1, progress, onError() {},
  }))
  assert.match(render(0.49), /Match 1\/2 · First/)
  assert.match(render(0.5), /Match 2\/2 · Second/)
  assert.match(render(1), /\/Second/)
  assert.doesNotMatch(render(1), /<image\b/)
})
