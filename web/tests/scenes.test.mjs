import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { runnerImport } from 'vite'

const pair = {
  panel_a_label: 'A', panel_b_label: 'B',
  panel_a_url: '/a.png', panel_b_url: '/b.png',
}

const { module: { PairedCrops } } = await runnerImport('./src/components/featured/PairedCrops.tsx')
const { module: { catalog } } = await runnerImport('./src/components/featured/ListScene.tsx')
for (const [key, [, Scene]] of Object.entries(catalog)) {
  const id = Number(key)
  const Component = Scene === 'pair' ? PairedCrops : Scene
  test(Component.name + ' #' + id + ' renders accessible, finite frames and animates the evidence', () => {
    const frames = [0, 0.35, 0.65, 1].map(progress => {
      const svg = renderToStaticMarkup(createElement(Component, { id, progress, pair }))
      assert.match(svg, /<(?:svg|div)[^>]+role="img"/)
      assert.match(svg, /aria-label="[^"]+"/)
      assert.doesNotMatch(svg, /NaN|Infinity|undefined/)
      if (Scene === 'pair') {
        assert.doesNotMatch(svg, /<image\b/, 'web PairedCrops must not emit inline SVG <image>')
      }
      return svg
    })
    assert.notEqual(frames[0], frames[1])
    assert.notEqual(frames[1], frames[3])
    if (Scene === 'pair') {
      assert.equal(frames[0], frames[3], 'hold the original side-by-side comparison')
      assert.equal(frames[3].match(/<text /g).length, 2, 'only the two source labels')
    }
  })
}

test('the gut comparison includes all 18 groups and both time windows', async () => {
  const { gutGroups } = await import('../src/components/featured/SourceRows.ts')
  assert.deepEqual(gutGroups.map(row => row.length), [8, 9, 9, 6, 9, 9, 6, 9, 8, 7, 6, 6, 7, 7, 6, 5, 7, 5])
  const { module: { Gut } } = await runnerImport('./src/components/featured/Gut.tsx')
  const frame = progress => renderToStaticMarkup(createElement(Gut, { progress }))
  assert.match(frame(0), /1\.218873/)
  assert.match(frame(1), /129 identical measurements in 18 groups/)
  assert.match(frame(1), /1\.069311/)
  assert.match(frame(1), /24 h in culture.*7 days of dosing/)
})

test('the full source traces agree within the stated tolerances', async () => {
  const { sensor, survival, growth, neurons, oxygen, uptake } = await import('../src/components/featured/SourceRows.ts')
  for (const [a, b, c, n, tolerance] of [
    [...sensor.slice(0, 3), 301, 0.00003], [...sensor.slice(3), 301, 0.0000075],
    [...survival, 15, 0.000006],
  ]) {
    assert.deepEqual([a.length, b.length, c.length], [n, n, n])
    assert.ok(c.every((value, i) => Math.abs(value - (a[i] + b[i]) / 2) <= tolerance + 1e-12))
  }
  assert.deepEqual([...growth, ...neurons, ...oxygen, ...uptake].map(row => row.length),
    [49, 49, 49, 87, 87, 87, 68, 68, 32, 43, 34])
})

test('staining values use both scales and include all 15 people', async () => {
  const { module: { Staining, stainingBands } } = await runnerImport('./src/components/featured/Staining.tsx')
  assert.equal(stainingBands.length, 15)
  assert.deepEqual([0, 1].map(i => stainingBands.reduce((n, row) => n + row[i], 0)), [2648336, 146043])
  const frame = renderToStaticMarkup(createElement(Staining, { progress: 1 }))
  assert.equal(frame.match(/>815<|>54,894</g).length, 4)
  assert.match(frame, /2,794,379 of 2,794,379 values match/)
})

test('both eye-tracking phases show observed and fitted counts, including residuals', async () => {
  const { fixationPhases } = await import('../src/components/featured/FixationData.ts')
  assert.deepEqual(fixationPhases.map(rows => rows.length), [400, 400])
  const { module: { Fixations } } = await runnerImport('./src/components/featured/Fixations.tsx')
  const frame = renderToStaticMarkup(createElement(Fixations, { progress: 1 }))
  assert.match(frame, />13\.50%<.*>99\.04%<.*>9\.93%<.*>99\.19%</)
  assert.doesNotMatch(frame, /100% of/)
})

test('the neuron example uses four published cells and reports the five-panel scope', async () => {
  const { module: { Streams } } = await runnerImport('./src/components/featured/Streams.tsx')
  const frame = renderToStaticMarkup(createElement(Streams, { id: 3855, progress: 1 }))
  assert.match(frame, /A2.*98\.36270.*98\.36270.*A5.*98\.64879.*98\.64879/)
  assert.match(frame, /394 of 394 values match at five decimals/)
  assert.match(frame, /33 columns with separate scales and offsets/)
})

test('the midpoint example compares four readings across all 98 groups', async () => {
  const { module: { Midpoint } } = await runnerImport('./src/components/featured/Midpoint.tsx')
  const frame = p => renderToStaticMarkup(createElement(Midpoint, { progress: p }))
  assert.match(frame(0), /Reading 2.*4\.570.*Reading 3.*4\.588.*Reading 4.*4\.579/)
  assert.match(frame(0.65), /Treated · 32 of 70/)
  const held = frame(1)
  assert.equal(held.match(/>4\.579</g).length, 2)
  assert.match(held, /Treated · 70 of 70.*Control · 0 of 28/)
})

test('the first four knockout pairs retain the published digits and the result covers all nine rows', () => {
  const frame = progress => renderToStaticMarkup(createElement(catalog[4724][1], { id: 4724, progress }))
  const held = frame(1)
  const values = [...held.matchAll(/<text [^>]*>(\d+)<tspan [^>]*>(\.\d+)<\/tspan>/g)]
  assert.deepEqual(values.map(([, whole, tail]) => whole + tail), [
    '201.941748', '204.941748', '197.572816', '220.572816',
    '203.398058', '206.398058', '244.53125', '247.53125',
  ])
  assert.deepEqual([...held.matchAll(/>(\+\d+)<\/text>/g)].map(m => m[1]), ['+3', '+23', '+3', '+3'])
  assert.match(held, /9 of 9 rows share decimal endings.*Triple-ko matches in all 9 rows, control in none/)
  assert.equal(frame(0.9), held)
})
