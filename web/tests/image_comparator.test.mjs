import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { runnerImport } from 'vite'

const { module: { ImageComparator } } = await runnerImport('./src/components/ImageComparator.tsx')
const { module: { PairedCrops } } = await runnerImport('./src/components/featured/PairedCrops.tsx')
const { module: { buildTransformPlan } } = await runnerImport('./src/components/imageTransform.ts')

const align10111 = {
  a_w: 948, a_h: 768, b_w: 954, b_h: 768,
  matrix: [0.98791, 0.1554, -0.1554, 0.98791, 137.74, -313.27],
  note: 'Aligned for overlay (rot +9°)',
}
const base = {
  panel_a_url: '/a.png', panel_a_label: 'Fig. 4A · OB IN 5d', panel_a_note: 'crop A',
  panel_b_url: '/b.png', panel_b_label: 'Fig. 4A · OB IN 20d', panel_b_note: 'crop B',
  caption: 'Looks alike.',
}
const html = data => renderToStaticMarkup(createElement(ImageComparator, { data }))

test('aligned comparator renders the step rail from the transform, starting on Original', () => {
  const out = html({ ...base, align: align10111 })
  for (const label of ['Original', 'Rotate 8.9° CW', 'Crop overlap', 'Slide to compare']) assert.ok(out.includes(label), label)
  assert.match(out, /aria-current="step"[^>]*>(?:<span[^>]*>1<\/span>)Original/)
  assert.match(out, /aria-label="Play walkthrough"/)
  assert.match(out, /aria-label="Next step"/)
  assert.match(out, /aria-label="Enlarge comparison"/)
  assert.match(out, /data-step="0"/)
  assert.doesNotMatch(out, /NaN|Infinity|undefined/)
  // Both panels appear raw, uncropped, with dashed outlines on each.
  assert.match(out, /\/a\.png/); assert.match(out, /\/b\.png/)
  assert.equal((out.match(/stroke-dasharray="6 4"/g) || []).length, 2, 'dashed overlap outline on both panels')
  // The wipe controls only exist on the last step.
  assert.doesNotMatch(out, /role="slider"/)
  assert.doesNotMatch(out, />Wipe</)
})

test('both panel headers are always present (equal-height header row)', () => {
  const out = html({ ...base, align: align10111 })
  assert.match(out, /class="ic-heads"/)
  assert.equal((out.match(/class="ic-head"/g) || []).length, 2)
})

test('color_match adds a tone step; invalid align falls back to the plain comparator', () => {
  const colored = html({ ...base, align: { ...align10111, color_match: { fe_color_matrix: [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0], note: 'brightness/contrast matched' } } })
  assert.ok(colored.includes('Match tone'))
  const broken = html({ ...base, align: { ...align10111, matrix: [1, 2, 3] } })
  assert.doesNotMatch(broken, /ic-steps/)
  assert.match(broken, /Side-by-side/)
})

test('without align the plain side-by-side keeps true proportions and equal headers', () => {
  const out = html(base)
  assert.match(out, /class="ic-grid"/)
  assert.doesNotMatch(out, /ic-steps/)
  assert.match(out, /Fade overlay/)
  assert.doesNotMatch(html({ ...base, overlay_aligned: false }), /Fade overlay/)
  const css = readFileSync('src/style.css', 'utf8')
  const rule = css.match(/\.ic-img-btn img \{[^}]*\}/)[0]
  assert.doesNotMatch(rule, /object-fit:\s*cover/, 'never crop comparison panels')
  assert.doesNotMatch(rule, /aspect-ratio/, 'never force panels square')
  assert.match(rule, /object-fit:\s*contain/)
})

test('PairedCrops video frames walk the same narrative as the interactive stepper', () => {
  const pair = { ...base, align: align10111 }
  const plan = buildTransformPlan(align10111)
  const frame = progress => renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress, pair, onError: () => {}, svgOnly: true }))
  const first = frame(0), mid = frame(0.4), last = frame(1)
  assert.match(first, /1\/4 · Both panels as published/)
  assert.equal((first.match(/stroke-dasharray="6 4"/g) || []).length, 2, 'beat 1: dashed overlap outlines')
  assert.match(last, /4\/4 · Drag the divider/)
  assert.doesNotMatch(last, /stroke-dasharray="6 4"/, 'outlines gone once framed')
  assert.notEqual(first, mid); assert.notEqual(mid, last)
  const captions = new Set()
  for (let i = 0; i <= 200; i++) {
    const out = frame(i / 200)
    assert.doesNotMatch(out, /NaN|Infinity|undefined/, 'p=' + i / 200)
    captions.add(out.match(/(\d)\/4 ·/)[1])
  }
  assert.deepEqual([...captions].sort(), ['1', '2', '3', '4'], 'every beat appears: ' + plan.steps.map(s => s.label))
  // Deterministic for frame-by-frame export.
  assert.equal(frame(0.37), frame(0.37))
})

test('PairedCrops final beat sweeps the wipe divider 50% → 15% → 85% → 50%', () => {
  const pair = { ...base, align: align10111 }
  const xs = []
  for (let i = 0; i <= 400; i++) {
    const out = renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress: i / 400, pair, onError: () => {}, svgOnly: true }))
    if (!out.includes('4/4 ·')) continue
    const line = out.match(/<line x1="([\d.]+)"/)
    if (line) xs.push(Number(line[1]))
  }
  const lo = Math.min(...xs), hi = Math.max(...xs)
  assert.ok(xs.length > 40)
  assert.ok(Math.abs(xs[xs.length - 1] - (lo + hi) / 2) < 3, 'settles back to the middle')
  assert.ok(hi - lo > 150, 'sweeps most of the frame width: ' + (hi - lo))
})

test('PairedCrops with color_match applies an feColorMatrix to panel B only', () => {
  const inv = [-1, 0, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0, -1, 0, 1, 0, 0, 0, 1, 0]
  const align = { ...align10111, color_match: { fe_color_matrix: inv } }
  const pair = { ...base, align }
  const out = renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress: 1, pair, onError: () => {}, svgOnly: true }))
  assert.match(out, /<feColorMatrix[^>]*values="-1 0 0 0 1 /)
  assert.match(out, /color-interpolation-filters="sRGB"/)
  assert.equal((out.match(/filter="url\(#/g) || []).length, 1)
  const early = renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress: 0, pair, onError: () => {}, svgOnly: true }))
  assert.doesNotMatch(early, /feColorMatrix/)
})

test('PairedCrops without align still takes the legacy path', () => {
  const out = renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress: 0.5, pair: base, onError: () => {} }))
  assert.doesNotMatch(out, /matrix\(/)
  assert.match(out, /object-fit:contain/)
  assert.doesNotMatch(out, /<image\b/, 'web legacy PairedCrops must not emit inline SVG <image>')
  const video = renderToStaticMarkup(createElement(PairedCrops, { id: 99999, progress: 0.5, pair: base, onError: () => {}, svgOnly: true }))
  assert.match(video, /preserveAspectRatio="xMidYMid meet"/)
})

test('all web image views (ImageComparator, DetailExplainer & feed PairedCrops) use HTML <img>, never SVG <image> (iOS Safari texture-swap guard)', () => {
  const pair = { ...base, align: align10111 }
  const detail = html(pair)
  assert.match(detail, /<img[^>]+src="\/a\.png"/)
  assert.match(detail, /<img[^>]+src="\/b\.png"/)
  assert.doesNotMatch(detail, /<image\b/, 'ImageComparator must not emit inline SVG <image>')

  const feed = renderToStaticMarkup(createElement(PairedCrops, {
    id: 9796, progress: 0, pair, onError: () => {}, interactive: true, stepIndex: 3, compareSplit: 0.5, compareMode: 'split',
  }))
  assert.match(feed, /<img[^>]+src="\/a\.png"/)
  assert.match(feed, /<img[^>]+src="\/b\.png"/)
  assert.doesNotMatch(feed, /<image\b/, 'interactive feed PairedCrops must not emit inline SVG <image>')
  assert.doesNotMatch(feed, /NaN|Infinity|undefined/)

  // DetailExplainer calls PairedCrops without interactive=true — must STILL use HTML <img>!
  const detailExplainer = renderToStaticMarkup(createElement(PairedCrops, {
    id: 9796, progress: 0.85, pair, onError: () => {},
  }))
  assert.match(detailExplainer, /<img[^>]+src="\/a\.png"/)
  assert.match(detailExplainer, /<img[^>]+src="\/b\.png"/)
  assert.doesNotMatch(detailExplainer, /<image\b/, 'DetailExplainer PairedCrops must not emit inline SVG <image>')
})

test('stage renders perspective, tone tables and final callouts in the appropriate layers', async () => {
  const { module: { AlignedStage } } = await runnerImport('./src/components/AlignedStage.tsx')
  const { module: T } = await runnerImport('./src/components/imageTransform.ts')
  const plan = buildTransformPlan({
    ...align10111, homography:[1,0,0,0,1,0,0.0001,0,1],
    color_match:{ fe_color_matrix:T.IDENTITY_COLOR, table:{r:[0,1,0],g:[1,0],b:[0,1]} },
    diff_boxes:[{x:0.1,y:0.2,w:0.3,h:0.4,label:'Patch'}],
  })
  const layout = T.stageLayout(800,400)
  const render = (nested,pos) => renderToStaticMarkup(createElement(AlignedStage, {
    plan, layout, nested, frame:T.computeFrame(plan,pos,layout), panelAUrl:'/a', panelBUrl:'/b', ariaLabel:'Panels',
  }))
  assert.doesNotMatch(render(false,0), /matrix3d|Patch/)
  const final = render(false,plan.steps.length-1)
  assert.match(final,/matrix3d\(/)
  assert.match(final,/stroke="#fbbf24"/)
  assert.match(final,/stroke-dasharray="4 3"/)
  assert.doesNotMatch(final,/<text[^>]*>Patch<\/text>/)
  const video = render(true,plan.steps.length-1)
  assert.match(video,/<feFuncR type="table" tableValues="0 1 0"/)
  assert.match(video,/Patch/)
  assert.doesNotMatch(video,/matrix3d/)
})

test('the comparison rail discloses local warp and blur', () => {
  const out = html({ ...base, align: { ...align10111,
    local_warp: { grid_w: 2, grid_h: 2, dx: [0,2,0,0], dy: [0,0,0,0], peak_px: 2 },
    blur_match: { target: 'a', sigma: 2.5 },
  } })
  assert.match(out, /Reverse local warp.*Match blur/s)
})

test('derived targets replace the legacy target, with shared scores and selectable markers', async () => {
  const { module: { parseImageCompare, normalizeDerivedMatches } } = await runnerImport('./src/components/imageTransform.ts')
  const match = { panel_b_url: '/first.png', panel_b_label: 'First', align: align10111 }
  const data = { ...base, derived: [match, { ...match, panel_b_label: 'Second', panel_b_url: '/second.png' }],
    channel_scores: [{ label: 'Blue', r: -0.07 }],
    context_markers: { image_url: '/map.png', image_w: 60, image_h: 40,
      boxes: [0, 1].map(i => ({ x: 30 * i, y: 0, w: 30, h: 30, label: String(i + 1) })) } }
  const out = html(data)
  assert.match(out, /2 stamped copies/)
  assert.match(out, /\/map.png/)
  assert.match(out, /\/first.png/)
  assert.doesNotMatch(out, /\/b.png/)
  assert.match(out, /Blue · Different/)
  assert.match(out, /r = −0.07/)
  assert.equal(normalizeDerivedMatches({ ...base, derived: [match] })[0].panel_b_url, '/b.png')
  assert.equal(parseImageCompare({ ...data, channel_scores: [{ label: 'Bad', r: 2 }] }), null)
  assert.equal(parseImageCompare({ ...data, derived: [{ ...match, align: {} }] }), null)
  assert.equal(parseImageCompare({ ...data, context_markers: { ...data.context_markers, image_w: 59 } }), null)
})

test('edit_mask adds Painted edits step, diagonal reveal animation, and Highlight edits toggle ONLY when present', async () => {
  const { module: { AlignedStage } } = await runnerImport('./src/components/AlignedStage.tsx')
  const { module: T } = await runnerImport('./src/components/imageTransform.ts')

  // Without edit_mask: toggle and Painted edits step must NOT appear.
  const withoutMask = html({ ...base, align: align10111 })
  assert.doesNotMatch(withoutMask, /Highlight edits/)
  assert.doesNotMatch(withoutMask, /Painted edits/)

  const bytes = new Uint8Array(32).fill(0xf0)
  const edit_mask = {
    grid_w: 16,
    grid_h: 16,
    bits: Buffer.from(bytes).toString('base64'),
    edited_frac: 0.5,
    note: '50% of the image was painted over; 50% stays pixel-identical',
  }
  const maskedAlign = { a_w: 629, a_h: 477, b_w: 629, b_h: 477, matrix: [1, 0, 0, 1, 0, 0], edit_mask }
  const withMask = html({ ...base, align: maskedAlign })
  assert.match(withMask, /Painted edits/)
  assert.match(withMask, /Highlight edits/)
  assert.doesNotMatch(withMask, /Shared base/, 'legend stays hidden while toggle is OFF')
  assert.doesNotMatch(withMask, /NaN|Infinity|undefined/)

  const plan = buildTransformPlan(maskedAlign)
  const layout = T.stageLayout(720, 420)
  const midFrame = T.computeFrame(plan, 0.55, layout)

  // Interactive HTML stage renders CORS-safe CSS mask diagonal reveal without SVG <image>.
  const htmlReveal = renderToStaticMarkup(createElement(AlignedStage, {
    plan, layout, frame: midFrame, panelAUrl: '/a.png', panelBUrl: '/b.png', ariaLabel: 'Reveal',
  }))
  assert.match(htmlReveal, /data-retouch-reveal="true"/)
  assert.match(htmlReveal, /rotate\(-45deg\)/)
  assert.match(htmlReveal, /data:image\/svg\+xml/)
  assert.doesNotMatch(htmlReveal, /<image\b/)
  assert.doesNotMatch(htmlReveal, /data-edit-highlight="true"/)
  assert.doesNotMatch(htmlReveal, /NaN|Infinity|undefined/)

  // Highlight overlay renders when highlightEdits is true.
  const highlighted = renderToStaticMarkup(createElement(AlignedStage, {
    plan, layout, frame: T.computeFrame(plan, 2, layout), panelAUrl: '/a.png', panelBUrl: '/b.png',
    ariaLabel: 'Highlighted', highlightEdits: true,
  }))
  assert.match(highlighted, /data-edit-highlight="true"/)
  assert.match(highlighted, /stroke="#0d9488"/)
  assert.doesNotMatch(highlighted, /data-retouch-reveal="true"/, 'brush reveal completes before compare step')

  // Nested SVG video mode renders SVG <mask> reveal cleanly.
  const nestedReveal = renderToStaticMarkup(createElement(AlignedStage, {
    plan, layout, nested: true, frame: midFrame, panelAUrl: '/a.png', panelBUrl: '/b.png', ariaLabel: 'Video',
  }))
  assert.match(nestedReveal, /retouch-mask/)
  assert.match(nestedReveal, /brush-mask/)
  assert.doesNotMatch(nestedReveal, /NaN|Infinity|undefined/)
})
