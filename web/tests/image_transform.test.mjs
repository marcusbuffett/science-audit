import assert from 'node:assert/strict'
import test from 'node:test'
import { runnerImport } from 'vite'

const { module: T } = await runnerImport('./src/components/imageTransform.ts')
const {
  parseImageCompareAlign, buildTransformPlan, buildTransformSteps, decompose, apply, invert, compose,
  clipToRect, polygonArea, largestInscribedRect, computeFrame, stageLayout, timelineAt, summarizeAlignment,
  suggestStageHeight, IDENTITY_COLOR,
} = T

const near = (a, b, eps = 1e-6, msg) => assert.ok(Math.abs(a - b) <= eps, `${msg ?? ''} ${a} ≉ ${b}`)
const rot = deg => {
  const t = (deg * Math.PI) / 180
  return [Math.cos(t), Math.sin(t), -Math.sin(t), Math.cos(t)]
}
const align = (matrix, extra = {}) => ({ a_w: 200, a_h: 150, b_w: 200, b_h: 150, matrix, ...extra })
const kinds = a => buildTransformSteps(a).map(s => s.kind)

// Real production payloads (finding → align.matrix), see scripts/backfill_image_compare_align.py.
const REAL = {
  10111: { a_w: 948, a_h: 768, b_w: 954, b_h: 768, matrix: [0.98791, 0.1554, -0.1554, 0.98791, 137.74, -313.27], note: 'Aligned for overlay (rot +9°)' },
  10246: { a_w: 227, a_h: 154, b_w: 227, b_h: 154, matrix: [0.01222, -0.98194, 0.95746, 0.0132, 14.66, 142.65] },
  10245: { a_w: 189, a_h: 160, b_w: 193, b_h: 161, matrix: [-0.9697, -0.00043, -0.00043, 0.9697, 188.82, 0.5] },
  10248: { a_w: 540, a_h: 355, b_w: 534, b_h: 355, matrix: [0.97544, -7e-5, 0.00024, 1.10829, 34.21, -25.63] },
  10240: { a_w: 742, a_h: 739, b_w: 742, b_h: 741, matrix: [0.99996, -2e-5, 2e-5, 0.99996, -1.81, -0.82] },
}

// ── validation ───────────────────────────────────────────────────────────────

test('parseImageCompareAlign accepts every real payload shape and optional color_match', () => {
  for (const a of Object.values(REAL)) assert.deepEqual(parseImageCompareAlign(a), a)
  const withColor = { ...REAL[10111], color_match: { fe_color_matrix: IDENTITY_COLOR, note: 'inverted polarity' } }
  assert.deepEqual(parseImageCompareAlign(withColor), withColor)
})

test('parseImageCompareAlign rejects malformed payloads', () => {
  const ok = REAL[10111]
  for (const bad of [
    null, 'x', [], {}, { ...ok, a_w: 0 }, { ...ok, b_h: -1 }, { ...ok, a_w: '10' },
    { ...ok, matrix: [1, 0, 0, 1, 0] }, { ...ok, matrix: [1, 0, 0, 1, 0, NaN] }, { ...ok, matrix: [1, 1, 1, 1, 0, 0] },
    { ...ok, note: 3 },
    { ...ok, color_match: { fe_color_matrix: IDENTITY_COLOR.slice(1) } },
    { ...ok, color_match: { fe_color_matrix: IDENTITY_COLOR.map((v, i) => (i === 3 ? NaN : v)) } },
    { ...ok, color_match: { fe_color_matrix: IDENTITY_COLOR.map((v, i) => (i === 3 ? 99 : v)) } },
    { ...ok, color_match: { fe_color_matrix: IDENTITY_COLOR, note: 5 } },
    { ...ok, color_match: [] },
  ]) assert.equal(parseImageCompareAlign(bad), null, JSON.stringify(bad)?.slice(0, 80))
})

// ── decomposition ────────────────────────────────────────────────────────────

test('decompose recovers each transform class and U·R·F reconstructs the linear part', () => {
  const cases = [
    ['identity', [1, 0, 0, 1], 'none', 0, 1, 1],
    ['slight rotation', rot(-8.9), 'none', -8.9, 1, 1],
    ['rotate 90', rot(90), 'none', 90, 1, 1],
    ['rotate 180', rot(180), 'none', 180, 1, 1],
    ['rotate 270 = -90', rot(270), 'none', -90, 1, 1],
    ['horizontal mirror', [-1, 0, 0, 1], 'horizontal', 0, 1, 1],
    ['vertical mirror', [1, 0, 0, -1], 'vertical', 0, 1, 1],
    ['mirror + rotation', (() => { const r = rot(30); return [-r[0], -r[1], r[2], r[3]] })(), 'horizontal', 30, 1, 1],
    ['anisotropic stretch', [1.11, 0, 0, 0.99], 'none', 0, 1.11, 0.99],
    ['uniform scale', [2, 0, 0, 2], 'none', 0, 2, 2],
  ]
  for (const [name, [a, b, c, d], flip, angle, sx, sy] of cases) {
    const dec = decompose([a, b, c, d, 5, -7])
    assert.equal(dec.flip, flip, name)
    near(dec.angleDeg, angle, 1e-6, name + ' angle')
    near(dec.sx, sx, 1e-9, name + ' sx')
    near(dec.sy, sy, 1e-9, name + ' sy')
    // Reconstruct: L = U · R(θ) · F
    const th = (dec.angleDeg * Math.PI) / 180
    const R = [[Math.cos(th), -Math.sin(th)], [Math.sin(th), Math.cos(th)]]
    const F = dec.flip === 'horizontal' ? [[-1, 0], [0, 1]] : dec.flip === 'vertical' ? [[1, 0], [0, -1]] : [[1, 0], [0, 1]]
    const U = [[dec.sx, dec.h], [0, dec.sy]]
    const mul = (X, Y) => X.map((row, i) => Y[0].map((_, j) => row[0] * Y[0][j] + row[1] * Y[1][j]))
    const L = mul(U, mul(R, F))
    near(L[0][0], a, 1e-9, name + ' a'); near(L[1][0], b, 1e-9, name + ' b')
    near(L[0][1], c, 1e-9, name + ' c'); near(L[1][1], d, 1e-9, name + ' d')
  }
})

test('decompose reconstructs arbitrary affine matrices (shear included)', () => {
  let seed = 7
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1
  for (let i = 0; i < 300; i++) {
    const m = [rnd() * 2, rnd() * 2, rnd() * 2, rnd() * 2, 0, 0]
    if (Math.abs(m[0] * m[3] - m[1] * m[2]) < 0.05) continue
    const dec = decompose(m)
    const th = (dec.angleDeg * Math.PI) / 180
    const fx = dec.flip === 'horizontal' ? -1 : 1, fy = dec.flip === 'vertical' ? -1 : 1
    const cs = Math.cos(th), sn = Math.sin(th)
    const col1 = [dec.sx * cs * fx + dec.h * sn * fx, dec.sy * sn * fx]
    const col2 = [dec.sx * -sn * fy + dec.h * cs * fy, dec.sy * cs * fy]
    near(col1[0], m[0], 1e-8); near(col1[1], m[1], 1e-8); near(col2[0], m[2], 1e-8); near(col2[1], m[3], 1e-8)
  }
})

// ── steps ────────────────────────────────────────────────────────────────────

test('steps include only the transforms a matrix actually needs, in order', () => {
  assert.deepEqual(kinds(align([1, 0, 0, 1, 40, 30])), ['original', 'crop', 'compare'], 'pure shift')
  assert.deepEqual(kinds(REAL[10111]), ['original', 'rotate', 'crop', 'compare'], '#10111')
  assert.deepEqual(kinds(REAL[10245]), ['original', 'flip', 'scale', 'compare'], '#10245 mirrored')
  assert.deepEqual(kinds(REAL[10248]), ['original', 'scale', 'crop', 'compare'], '#10248 stretched')
  assert.deepEqual(kinds(REAL[10246]), ['original', 'rotate', 'scale', 'crop', 'compare'], '#10246 rot90')
  assert.deepEqual(kinds(REAL[10240]), ['original', 'compare'], '#10240 near-exact skips tiny Align step')
  assert.deepEqual(kinds(align([-1, 0, 0, 1, 200, 0])), ['original', 'flip', 'compare'])
  assert.ok(kinds(align([0.9, 0.1, 0.1, -0.9, 100, 80])).includes('flip'), 'mirror with a slight skew')
})

test('step labels read like instructions', () => {
  const labels = a => buildTransformSteps(a).map(s => s.label)
  assert.deepEqual(labels(REAL[10111]), ['Original', 'Rotate 8.9° CW', 'Crop overlap', 'Slide to compare'])
  assert.deepEqual(labels(align([-1, 0, 0, 1, 200, 0])), ['Original', 'Mirror', 'Slide to compare'])
  assert.deepEqual(labels(align([...rot(180), 200, 150])), ['Original', 'Rotate 180°', 'Slide to compare'])
  assert.deepEqual(labels(align([...rot(90), 150, 0], { b_w: 150, b_h: 200 }))[1], 'Rotate 90° CW')
  assert.equal(labels(REAL[10248])[1], 'Stretch 0.98× × 1.11×')
  assert.equal(labels(align([2, 0, 0, 2, 0, 0], { b_w: 100, b_h: 75 }))[1], 'Scale 2×')
})

test('rotation and scale below their thresholds are folded into the compare step when overlap is near-complete', () => {
  const small = align([...rot(0.6).map(v => v * 1.02), 4, 3])
  assert.deepEqual(kinds(small), ['original', 'compare'])
  const plan = buildTransformPlan(small)
  assert.equal(plan.used.angleDeg, 0)
  assert.equal(plan.used.sx, 1)
})

test('crop step appears only when overlap trims meaningfully', () => {
  assert.deepEqual(buildTransformSteps(REAL[10240]).map(s => s.label), ['Original', 'Slide to compare'])
  assert.equal(buildTransformSteps(align([1, 0, 0, 1, 80, 0]))[1].label, 'Crop overlap')
})

test('color step appears only when color_match is present', () => {
  const plain = REAL[10111]
  assert.ok(!kinds(plain).includes('color'))
  const colored = { ...plain, color_match: { fe_color_matrix: IDENTITY_COLOR, note: 'inverted polarity' } }
  assert.deepEqual(kinds(colored), ['original', 'rotate', 'crop', 'color', 'compare'])
  assert.match(buildTransformSteps(colored)[3].detail, /inverted polarity/)
})

test('summarizeAlignment names what was done to panel B', () => {
  assert.equal(summarizeAlignment(buildTransformPlan(REAL[10111])), 'rotated 8.9° clockwise, cropped to overlap')
  assert.match(summarizeAlignment(buildTransformPlan(REAL[10245])), /^mirrored, scaled/)
  assert.equal(summarizeAlignment(buildTransformPlan({ ...REAL[10240], matrix: [1, 0, 0, 1, 0, 0] })), 'same framing')
  assert.equal(summarizeAlignment(buildTransformPlan(REAL[10246])), 'rotated 90° counter-clockwise, scaled, cropped to overlap', 'near-quarter turns read as 90°')
})

// ── overlap geometry ─────────────────────────────────────────────────────────

test('overlap polygon is the exact intersection and maps back inside panel B', () => {
  const a = align([1, 0, 0, 1, 50, 30]) // B shifted right/down: overlap is 150×120
  const { overlap } = buildTransformPlan(a)
  near(polygonArea(overlap.polyA), 150 * 120, 1e-6)
  near(overlap.fracA, (150 * 120) / (200 * 150), 1e-9)
  near(overlap.fracB, (150 * 120) / (200 * 150), 1e-9)
  assert.ok(overlap.rectangular)
  assert.deepEqual(overlap.viewport, { x: 50, y: 30, w: 150, h: 120 })
  // polyB is polyA pulled back through M⁻¹: starts at B's origin and stops at its far edges.
  const xs = overlap.polyB.map(p => p[0]), ys = overlap.polyB.map(p => p[1])
  near(Math.min(...xs), 0); near(Math.max(...xs), 150); near(Math.min(...ys), 0); near(Math.max(...ys), 120)
})

test('rotated overlap: viewport is a rectangle wholly inside both panels', () => {
  const { overlap, align: a } = buildTransformPlan(REAL[10111])
  assert.equal(overlap.rectangular, false)
  const v = overlap.viewport
  const inv = invert(a.matrix)
  for (const p of [[v.x, v.y], [v.x + v.w, v.y], [v.x, v.y + v.h], [v.x + v.w, v.y + v.h]]) {
    assert.ok(p[0] >= -1e-6 && p[0] <= a.a_w + 1e-6 && p[1] >= -1e-6 && p[1] <= a.a_h + 1e-6, 'inside A')
    const q = apply(inv, p)
    assert.ok(q[0] >= -1e-6 && q[0] <= a.b_w + 1e-6 && q[1] >= -1e-6 && q[1] <= a.b_h + 1e-6, 'inside B ' + q)
  }
  assert.ok(v.w * v.h > 0.7 * polygonArea(overlap.polyA), 'rectangle keeps most of the shared area')
})

test('every real transform class has a viewport covered by both panels', () => {
  for (const [id, a] of Object.entries(REAL)) {
    const { overlap } = buildTransformPlan(a)
    const v = overlap.viewport, inv = invert(a.matrix)
    for (const f of [0, 0.5, 1]) for (const g of [0, 0.5, 1]) {
      const q = apply(inv, [v.x + v.w * f, v.y + v.h * g])
      assert.ok(q[0] >= -0.01 && q[0] <= a.b_w + 0.01 && q[1] >= -0.01 && q[1] <= a.b_h + 0.01, `${id} B coverage ${q}`)
      assert.ok(v.x + v.w * f <= a.a_w + 0.01 && v.y + v.h * g <= a.a_h + 0.01 && v.x >= -0.01 && v.y >= -0.01, `${id} A coverage`)
    }
  }
})

test('rotations by 90/180/270 and mirrors keep a rectangular viewport', () => {
  for (const m of [[...rot(90), 150, 0], [...rot(180), 200, 150], [...rot(270), 0, 200], [-1, 0, 0, 1, 200, 0], [1, 0, 0, -1, 0, 150]]) {
    const a = align(m, m === undefined ? {} : (Math.abs(m[0]) < 0.5 ? { b_w: 150, b_h: 200 } : {}))
    const { overlap } = buildTransformPlan(a)
    assert.ok(overlap, JSON.stringify(m))
    assert.ok(overlap.rectangular, JSON.stringify(m))
  }
})

test('no overlap leaves a single "Original" step', () => {
  const a = { a_w: 100, a_h: 100, b_w: 10, b_h: 10, matrix: [1, 0, 0, 1, 500, 500] }
  const plan = buildTransformPlan(a)
  assert.equal(plan.overlap, null)
  assert.deepEqual(plan.steps.map(s => s.kind), ['original'])
})

test('clipToRect and largestInscribedRect behave on simple shapes', () => {
  const tri = clipToRect([[-10, -10], [20, -10], [-10, 20]], 0, 0, 10, 10)
  assert.ok(polygonArea(tri) > 0)
  const diamond = [[5, 0], [10, 5], [5, 10], [0, 5]]
  const r = largestInscribedRect(diamond)
  near(r.w * r.h, 25, 0.5, 'a diamond of area 50 holds a square of area 25')
  assert.equal(largestInscribedRect([[0, 0], [1, 1]]), null)
})

// ── frame invariants ─────────────────────────────────────────────────────────

const LAYOUT = stageLayout(720, 380)

test('at the crop step every landmark sits at the same stage pixel in both panels', () => {
  for (const [id, a] of Object.entries(REAL)) {
    const plan = buildTransformPlan(a)
    const cropIdx = plan.steps.findIndex(s => s.kind === 'crop')
    for (const pos of [...(cropIdx >= 0 ? [cropIdx] : []), plan.steps.length - 1]) {
      const f = computeFrame(plan, pos, LAYOUT)
      const v = plan.overlap.viewport
      for (const [fx, fy] of [[0.1, 0.1], [0.5, 0.5], [0.9, 0.3], [0.2, 0.8]]) {
        const pA = [v.x + v.w * fx, v.y + v.h * fy]
        const qB = apply(invert(a.matrix), pA)
        const sa = apply(f.a.matrix, pA), sb = apply(f.b.matrix, qB)
        const dx = pos === plan.steps.length - 1 ? 0 : LAYOUT.b.x - LAYOUT.a.x
        near(sb[0] - dx, sa[0], 1e-6, `${id} x@${pos}`)
        near(sb[1], sa[1], 1e-6, `${id} y@${pos}`)
      }
    }
  }
})

test('at the crop step both panels show the identical region, side by side', () => {
  const plan = buildTransformPlan(REAL[10111])
  const f = computeFrame(plan, plan.steps.findIndex(s => s.kind === 'crop'), LAYOUT)
  near(f.a.clip.w, f.b.clip.w); near(f.a.clip.h, f.b.clip.h)
  near(f.b.clip.x - f.a.clip.x, LAYOUT.b.x - LAYOUT.a.x)
  near(f.a.clip.y, f.b.clip.y)
  near(f.a.clip.w / f.a.clip.h, plan.viewport.w / plan.viewport.h, 1e-9, 'framing keeps the true aspect ratio')
})

test('Original shows both panels at their natural aspect ratio, uncropped, at one shared scale', () => {
  for (const a of Object.values(REAL)) {
    const plan = buildTransformPlan(a)
    const f = computeFrame(plan, 0, LAYOUT)
    near(f.a.matrix[0], f.a.matrix[3], 1e-9, 'A isotropic'); near(f.b.matrix[0], f.b.matrix[3], 1e-9, 'B isotropic')
    near(f.a.matrix[0], f.b.matrix[0], 1e-9, 'shared scale')
    near(f.a.matrix[1], 0); near(f.b.matrix[1], 0)
    near(f.a.clip.w / f.a.clip.h, a.a_w / a.a_h, 1e-9, 'A clip is the whole panel')
    assert.ok(f.a.clip.x >= LAYOUT.a.x - 1e-9 && f.a.clip.x + f.a.clip.w <= LAYOUT.a.x + LAYOUT.a.w + 1e-9)
    assert.ok(f.a.clip.y >= LAYOUT.a.y - 1e-9 && f.a.clip.y + f.a.clip.h <= LAYOUT.a.y + LAYOUT.a.h + 1e-9)
    assert.equal(f.outlineOpacity, 1)
    assert.equal(f.outlineA.length, plan.overlap.polyA.length)
    assert.equal(f.merge, 0)
  }
})

test('transformed panel B stays inside its slot through the flip/rotate/scale stages', () => {
  for (const a of [...Object.values(REAL), align([-0.9, 0.2, 0.2, 0.9, 190, 0]), align([...rot(45), 100, -20])]) {
    const plan = buildTransformPlan(a)
    const cropIdx = plan.steps.findIndex(s => s.kind === 'crop')
    for (let pos = 0; pos <= cropIdx - 1 + 1e-9; pos += 0.125) {
      const f = computeFrame(plan, pos, LAYOUT)
      for (const [x, y] of [[0, 0], [a.b_w, 0], [0, a.b_h], [a.b_w, a.b_h]]) {
        const [sx, sy] = apply(f.b.matrix, [x, y])
        assert.ok(sx >= LAYOUT.b.x - 1e-6 && sx <= LAYOUT.b.x + LAYOUT.b.w + 1e-6, `x ${sx} @${pos}`)
        assert.ok(sy >= LAYOUT.b.y - 1e-6 && sy <= LAYOUT.b.y + LAYOUT.b.h + 1e-6, `y ${sy} @${pos}`)
      }
    }
  }
})

test('rotation step really rotates panel B by the measured angle', () => {
  const plan = buildTransformPlan(REAL[10111])
  const f = computeFrame(plan, 1, LAYOUT)
  const ang = (Math.atan2(f.b.matrix[1], f.b.matrix[0]) * 180) / Math.PI
  near(ang, 8.939, 0.01)
  const half = computeFrame(plan, 0.5, LAYOUT)
  const mid = (Math.atan2(half.b.matrix[1], half.b.matrix[0]) * 180) / Math.PI
  assert.ok(mid > 0.5 && mid < 8.4, 'smooth interpolation, not a jump: ' + mid)
})

test('flip animates panel B through zero width and lands mirrored', () => {
  const plan = buildTransformPlan(align([-1, 0, 0, 1, 200, 0]))
  const mid = computeFrame(plan, 0.5, LAYOUT)
  const end = computeFrame(plan, 1, LAYOUT)
  assert.ok(Math.abs(mid.b.matrix[0]) < Math.abs(end.b.matrix[0]) * 0.2)
  assert.ok(end.b.matrix[0] < 0)
})

test('merge puts both panels in one frame; wipe clips B to the right of the divider', () => {
  const plan = buildTransformPlan(REAL[10245])
  const last = plan.steps.length - 1
  const f = computeFrame(plan, last, LAYOUT, { wipe: 0.25 })
  assert.equal(f.merge, 1)
  near(f.a.clip.x, f.curtain.x + (f.curtain.w - f.a.clip.w) / 2, 1e-6)
  near(f.splitX, f.a.clip.x + 0.25 * f.a.clip.w, 1e-6)
  near(f.b.clip.x, f.splitX, 1e-6)
  near(f.b.clip.x + f.b.clip.w, f.a.clip.x + f.a.clip.w, 1e-6)
  const fade = computeFrame(plan, last, LAYOUT, { wipe: 0.3, mode: 'fade' })
  near(fade.b.opacity, 0.3); near(fade.b.clip.w, fade.a.clip.w)
  assert.equal(computeFrame(plan, last, LAYOUT, { mode: 'blink', blinkB: false }).b.opacity, 0)
  assert.equal(computeFrame(plan, last, LAYOUT, { mode: 'blink', blinkB: true }).b.opacity, 1)
})

test('color matrix is blended in only during the color step', () => {
  const inv = [-1, 0, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0, -1, 0, 1, 0, 0, 0, 1, 0]
  const plan = buildTransformPlan({ ...REAL[10111], color_match: { fe_color_matrix: inv } })
  const colorIdx = plan.steps.findIndex(s => s.kind === 'color')
  assert.equal(computeFrame(plan, colorIdx - 1, LAYOUT).b.filterMatrix, null)
  assert.deepEqual(computeFrame(plan, colorIdx, LAYOUT).b.filterMatrix, inv)
  const half = computeFrame(plan, colorIdx - 0.5, LAYOUT).b.filterMatrix
  near(half[0], 0, 1e-9); near(half[4], 0.5, 1e-9)
  assert.deepEqual(computeFrame(plan, plan.steps.length - 1, LAYOUT).b.filterMatrix, inv)
})

test('frames are always finite', () => {
  for (const a of Object.values(REAL)) {
    const plan = buildTransformPlan(a)
    for (let pos = 0; pos <= plan.steps.length - 1; pos += 0.1) {
      const f = computeFrame(plan, pos, LAYOUT, { wipe: 0.5 })
      const nums = [...f.a.matrix, ...f.b.matrix, ...Object.values(f.a.clip), ...Object.values(f.b.clip), f.splitX, ...f.outlineA.flat(), ...f.outlineB.flat()]
      assert.ok(nums.every(Number.isFinite), JSON.stringify(a.matrix) + '@' + pos)
    }
  }
})

test('stage height follows the content so wide and tall panels both fit', () => {
  const wide = buildTransformPlan({ a_w: 800, a_h: 200, b_w: 800, b_h: 200, matrix: [1, 0, 0, 1, 0, 0] })
  const tall = buildTransformPlan({ a_w: 200, a_h: 800, b_w: 200, b_h: 800, matrix: [1, 0, 0, 1, 0, 0] })
  assert.ok(suggestStageHeight(wide, 350) < suggestStageHeight(tall, 350))
  assert.ok(suggestStageHeight(tall, 350) <= 385)
})

// ── timeline ─────────────────────────────────────────────────────────────────

test('timeline walks Original → … → Slide, holds when both panels match, then sweeps the divider', () => {
  const plan = buildTransformPlan(REAL[10111])
  const last = plan.steps.length - 1
  const cropIdx = plan.steps.findIndex(s => s.kind === 'crop')
  let prev = -1
  let holdSamples = 0
  const wipes = []
  for (let i = 0; i <= 600; i++) {
    const { pos, wipe } = timelineAt(plan, i / 600)
    assert.ok(pos >= prev - 1e-12, 'pos never goes backwards')
    prev = pos
    if (Math.abs(pos - cropIdx) < 1e-9) holdSamples++
    if (pos === last) wipes.push(wipe)
  }
  assert.ok(holdSamples > 20, 'pauses on the framed pair: ' + holdSamples)
  assert.deepEqual(timelineAt(plan, 0), { pos: 0, wipe: 0.5 })
  assert.deepEqual(timelineAt(plan, 1), { pos: last, wipe: 0.5 })
  near(Math.min(...wipes), 0.15, 2e-3); near(Math.max(...wipes), 0.85, 2e-3)
  assert.deepEqual(timelineAt(plan, 0.3), timelineAt(plan, 0.3), 'deterministic for frame export')
  assert.deepEqual(timelineAt(plan, -1), timelineAt(plan, 0))
  assert.deepEqual(timelineAt(plan, 5), timelineAt(plan, 1))
})

test('compose and invert are consistent', () => {
  const m = REAL[10111].matrix
  const id = compose(m, invert(m))
  near(id[0], 1, 1e-9); near(id[3], 1, 1e-9); near(id[4], 0, 1e-6); near(id[5], 0, 1e-6)
})

test('projective stage maps B onto A and rejects horizons and singular maps', () => {
  const homography = [1,0,5,0,1,7,0.001,0.002,1]
  const row = align([1,0,0,1,5,7], { homography })
  const plan = buildTransformPlan(parseImageCompareAlign(row))
  assert.deepEqual(kinds(row), ['original', 'perspective', 'crop', 'compare'])
  assert.equal(plan.steps[1].label, 'Tilt perspective')
  const layout = stageLayout(800, 400)
  const frame = computeFrame(plan, 3, layout)
  const H = frame.b.homography
  const [x,y] = apply(frame.a.matrix, [105/1.2,57/1.2])
  near((100*H[0]+50*H[1]+H[2])/1.2, x)
  near((100*H[3]+50*H[4]+H[5])/1.2, y)
  assert.equal(T.cssMatrix3d(homography), 'matrix3d(1, 0, 0, 0.001, 0, 1, 0, 0.002, 0, 0, 1, 0, 5, 7, 0, 1)')
  for (const H of [homography.slice(1), homography.with(6,-0.005), homography.with(8,2), Array(9).fill(1)]) {
    assert.equal(parseImageCompareAlign({ ...row, homography: H }), null)
  }
})

test('tone table interpolation and panel A callout bounds', () => {
  const table = { r:[0,1,0], g:[1,0], b:[0,1] }
  const box = { x:10, y:0, w:190, h:10, label:'Patch' }
  const row = align([1,0,0,1,0,0], { color_match:{ fe_color_matrix:IDENTITY_COLOR, table }, diff_boxes:[box] })
  assert.ok(parseImageCompareAlign(row))
  near(T.sampleTable(table.r, 0.625), 0.75)
  near(T.sampleTable(table.g, 1), 0)
  for (const r of [[0], [0,NaN], [0,1.01], Array(33).fill(1)]) {
    assert.equal(parseImageCompareAlign({...row, color_match:{...row.color_match, table:{...table,r}}}), null)
  }
  for (const diff_boxes of [[], Array(9).fill(box), [{...box,w:191}], [{...box,label:'a'.repeat(41)}]]) {
    assert.equal(parseImageCompareAlign({...row,diff_boxes}), null)
  }
})

test('local reversal precedes blur and rejects invalid measurements', () => {
  const warp = { grid_w: 2, grid_h: 2, dx: [0,2,0,0], dy: [0,0,0,0], peak_px: 2 }
  const blur = { target: 'b', sigma: 2.5 }
  const row = align([1,0,0,1,0,0], { local_warp: warp, blur_match: blur })
  const plan = buildTransformPlan(parseImageCompareAlign(row))
  assert.deepEqual(kinds(row), ['original','warp','blur','compare'])
  const frame = computeFrame(plan, 1.5, stageLayout(600,300))
  near(frame.warpT, 1)
  near(frame.blurT, 0.5)
  for (const field of [{ dx: [] }, { grid_h: 2.1 }, { peak_px: 41 }, { dy: [0, Infinity, 0, 0] }])
    assert.equal(parseImageCompareAlign({ ...row, local_warp: { ...warp, ...field } }), null)
  for (const field of [{ sigma: 0.29 }, { sigma: NaN }, { target: 'both' }, { note: 'x'.repeat(161) }])
    assert.equal(parseImageCompareAlign({ ...row, blur_match: { ...blur, ...field } }), null)
})

test('edit_mask validation, MSB-first bit decoding, retouch step generation, and finite reveal frames', () => {
  const bytes = new Uint8Array(32)
  bytes[0] = 0b10100000 // (0,0)=1, (1,0)=0, (2,0)=1
  bytes.fill(0xff, 8)
  const bits = Buffer.from(bytes).toString('base64')
  const edit_mask = {
    grid_w: 16,
    grid_h: 16,
    bits,
    edited_frac: 0.76,
    note: '76% of the image was painted over; 24% stays pixel-identical',
  }
  const row = align([1, 0, 0, 1, 0, 0], { edit_mask })
  const parsed = parseImageCompareAlign(row)
  assert.ok(parsed)

  const decoded = T.decodeEditMaskBits(edit_mask)
  assert.ok(decoded && decoded.length === 32)
  assert.equal(T.editMaskCell(decoded, 16, 0, 0), true)
  assert.equal(T.editMaskCell(decoded, 16, 1, 0), false)
  assert.equal(T.editMaskCell(decoded, 16, 2, 0), true)
  assert.equal(T.editMaskCell(decoded, 16, 0, 4), true)

  // Mutual exclusion with diff_boxes.
  assert.equal(parseImageCompareAlign({ ...row, diff_boxes: [{ x: 0, y: 0, w: 20, h: 20 }] }), null)
  for (const bad of [
    { ...edit_mask, grid_w: 15 },
    { ...edit_mask, grid_h: 129 },
    { ...edit_mask, grid_w: 16.5 },
    { ...edit_mask, edited_frac: 0.19 },
    { ...edit_mask, edited_frac: 0.91 },
    { ...edit_mask, edited_frac: NaN },
    { ...edit_mask, bits: '' },
    { ...edit_mask, bits: 'not-base64!' },
    { ...edit_mask, bits: Buffer.alloc(31).toString('base64') },
    { ...edit_mask, bits: Buffer.alloc(33).toString('base64') },
    { ...edit_mask, note: 'x'.repeat(161) },
  ]) {
    assert.equal(parseImageCompareAlign({ ...row, edit_mask: bad }), null, JSON.stringify(bad))
  }

  const plan = buildTransformPlan(parsed)
  assert.deepEqual(plan.steps.map(s => s.kind), ['original', 'retouch', 'compare'])
  assert.equal(plan.steps[1].label, 'Painted edits')
  assert.match(summarizeAlignment(plan), /painted edits highlighted/)

  const layout = stageLayout(720, 380)
  const fStart = computeFrame(plan, 0, layout)
  assert.equal(fStart.showRetouchOverlay, false)
  assert.equal(fStart.retouchT, 0)
  assert.equal(fStart.b.opacity, 1)

  const fMerge = computeFrame(plan, 0.09, layout)
  assert.equal(fMerge.showRetouchOverlay, false)
  assert.ok(fMerge.b.opacity > 0 && fMerge.b.opacity < 1, 'panel B fades cleanly during pre-retouch merge')

  const fMid = computeFrame(plan, 0.59, layout)
  assert.equal(fMid.showRetouchOverlay, true)
  assert.ok(fMid.retouchT > 0.4 && fMid.retouchT < 0.6, 'retouchT sweeps linearly during diagonal brush passes')

  const fEnd = computeFrame(plan, 2, layout)
  assert.equal(fEnd.retouchT, 1)
  assert.equal(fEnd.merge, 1)

  for (let pos = 0; pos <= plan.steps.length - 1; pos += 0.05) {
    const f = computeFrame(plan, pos, layout, { wipe: 0.5 })
    const nums = [...f.a.matrix, ...f.b.matrix, ...Object.values(f.a.clip), ...Object.values(f.b.clip), f.retouchT, f.merge, f.splitX]
    assert.ok(nums.every(Number.isFinite), 'finite at pos=' + pos)
  }

  assert.ok(T.timelineDurationMs(plan) > T.timelineDurationMs(buildTransformPlan(align([1, 0, 0, 1, 0, 0]))))
})
