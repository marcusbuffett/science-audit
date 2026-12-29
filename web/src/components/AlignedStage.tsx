import { useLayoutEffect, useEffect, useId, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import type { Frame, Gamma, ShadingMatch, ToneTable, Rect, StageLayout, TransformPlan } from './imageTransform'

import { inverseProjective, cssMatrix3d, sampleTable } from './imageTransform'

const f2 = (n: number) => String(Math.round(n * 100) / 100)
const f5 = (n: number) => Math.round(n * 1e5) / 1e5
const matrixAttr = (m: readonly number[]) => `matrix(${m.map(f5).join(' ')})`
const points = (poly: [number, number][]) => poly.map(([x, y]) => f2(x) + ',' + f2(y)).join(' ')

const BAKED_CACHE_LIMIT = 120
const bakedFilterCache = new Map<string, string>()

function clamp01(v: number) {
  return v <= 0 ? 0 : v >= 1 ? 1 : v
}

function applyMatrix(m: readonly number[], r: number, g: number, b: number, a: number): [number, number, number] {
  return [
    clamp01(m[0] * r + m[1] * g + m[2] * b + m[3] * a + m[4]),
    clamp01(m[5] * r + m[6] * g + m[7] * b + m[8] * a + m[9]),
    clamp01(m[10] * r + m[11] * g + m[12] * b + m[13] * a + m[14]),
  ]
}

function sampleShading(shading: ShadingMatch, u: number, v: number) {
  const gx = clamp01(u) * (shading.grid_w - 1)
  const gy = clamp01(v) * (shading.grid_h - 1)
  const ix = Math.min(Math.floor(gx), shading.grid_w - 2)
  const iy = Math.min(Math.floor(gy), shading.grid_h - 2)
  const fx = gx - ix
  const fy = gy - iy
  const k = iy * shading.grid_w + ix
  const g = shading.gain
  const top = g[k] * (1 - fx) + g[k + 1] * fx
  const bot = g[k + shading.grid_w] * (1 - fx) + g[k + shading.grid_w + 1] * fx
  return top * (1 - fy) + bot * fy
}

function renderFilteredCanvas(
  source: CanvasImageSource,
  w: number,
  h: number,
  channelMatrix: readonly number[] | null,
  colorMatrix: readonly number[] | null,
  gamma: Gamma | null,
  table?: ToneTable,
  shading?: ShadingMatch | null,
): string | null {
  if (!w || !h || typeof document === 'undefined') return null
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  ctx.drawImage(source, 0, 0, w, h)
  let imageData: ImageData
  try {
    imageData = ctx.getImageData(0, 0, w, h)
  } catch {
    return null
  }
  colorPixels(imageData, channelMatrix, colorMatrix, gamma, table, shading)
  ctx.putImageData(imageData, 0, 0)
  return canvas.toDataURL('image/png')
}

function colorPixels(imageData: ImageData, channelMatrix: readonly number[] | null,
  colorMatrix: readonly number[] | null, gamma: Gamma | null, table?: ToneTable,
  shading?: ShadingMatch | null, shadingT = 1) {
  const useShading = Boolean(shading && shadingT > 0.001)
  if (!channelMatrix && !colorMatrix && !gamma && !table && !useShading) return
  const d = imageData.data
  const w = imageData.width
  const h = imageData.height
  const invW = w > 1 ? 1 / (w - 1) : 0
  const invH = h > 1 ? 1 / (h - 1) : 0
  for (let i = 0, p = 0; i < d.length; i += 4, p++) {
    let r = d[i] / 255
    let g = d[i + 1] / 255
    let b = d[i + 2] / 255
    const a = d[i + 3] / 255
    if (channelMatrix) [r, g, b] = applyMatrix(channelMatrix, r, g, b, a)
    if (colorMatrix) [r, g, b] = applyMatrix(colorMatrix, r, g, b, a)
    if (gamma) {
      r = clamp01(gamma.r[0] * Math.pow(r, gamma.r[1]) + gamma.r[2])
      g = clamp01(gamma.g[0] * Math.pow(g, gamma.g[1]) + gamma.g[2])
      b = clamp01(gamma.b[0] * Math.pow(b, gamma.b[1]) + gamma.b[2])
    }
    if (table) {
      r = sampleTable(table.r, r)
      g = sampleTable(table.g, g)
      b = sampleTable(table.b, b)
    }
    if (useShading && shading) {
      const gain = 1 + (sampleShading(shading, (p % w) * invW, Math.floor(p / w) * invH) - 1) * shadingT
      r = clamp01(r * gain)
      g = clamp01(g * gain)
      b = clamp01(b * gain)
    }
    d[i] = Math.round(r * 255)
    d[i + 1] = Math.round(g * 255)
    d[i + 2] = Math.round(b * 255)
  }
}

function prepareWarp(plan: TransformPlan, img: HTMLImageElement) {
  const { align, viewport: v, localWarp: grid } = plan
  if (!grid) return
  const source = document.createElement('canvas')
  source.width = align.b_w
  source.height = align.b_h
  const ctx = source.getContext('2d')!
  ctx.drawImage(img, 0, 0, source.width, source.height)
  const pixels = ctx.getImageData(0, 0, source.width, source.height).data
  const [a,b,c,d,e,f] = align.matrix
  const [xx,xy,tx,yx,yy,ty,g,h,z] = inverseProjective(align.homography ?? [a,c,e,b,d,f,0,0,1])
  const w = Math.ceil(v.w), height = Math.ceil(v.h)
  const output = new ImageData(w, height)
  const map = new Float32Array(w * height * 4)
  const stride = grid.grid_w
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < w; x++, i += 4) {
      const ax = v.x + (x + 0.5) * v.w / w
      const ay = v.y + (y + 0.5) * v.h / height
      const u = ax * (stride - 1) / align.a_w, t = ay * (grid.grid_h - 1) / align.a_h
      const k = Math.floor(t) * stride + Math.floor(u)
      const fx = u % 1, fy = t % 1
      const sample = (p: number[]) => (1-fy) * ((1-fx)*p[k] + fx*p[k+1]) +
        fy * ((1-fx)*p[k+stride] + fx*p[k+stride+1])
      map[i] = ax
      map[i+1] = ay
      map[i+2] = sample(grid.dx)
      map[i+3] = sample(grid.dy)
    }
  }
  let finished = false
  return (frame: Frame) => {
    const final = frame.warpT === 1 && (!plan.sharedChannels || frame.channelT === 1) &&
      (!plan.colorMatch || frame.colorT === 1) && (!plan.shadingMatch || frame.shadingT === 1)
    if (finished && final) return output
    finished = final
    const dst = output.data
    const stride = source.width
    const shading = plan.shadingMatch
    const shadingT = shading ? frame.shadingT : 0
    const invBW = source.width > 1 ? 1 / (source.width - 1) : 0
    const invBH = source.height > 1 ? 1 / (source.height - 1) : 0
    const gainMap = shading && shadingT > 0.001 ? new Float32Array(w * height) : null
    for (let i = 0, p = 0; i < dst.length; i += 4, p++) {
      const x = map[i] + frame.warpT * map[i+2], y = map[i+1] + frame.warpT * map[i+3]
      const scale = 1 / (g*x + h*y + z)
      const u = (xx*x + xy*y + tx)*scale - 0.5, v = (yx*x + yy*y + ty)*scale - 0.5
      if (!(u >= 0 && v >= 0 && u < stride-1 && v < source.height-1)) {
        dst[i+3] = 0
        continue
      }
      if (gainMap && shading) gainMap[p] = 1 + (sampleShading(shading, u * invBW, v * invBH) - 1) * shadingT
      const ix = Math.floor(u), iy = Math.floor(v)
      const fx = u-ix, fy = v-iy
      const top = 4*(iy*stride+ix), bottom = top + 4*stride
      for (let k = 0; k < 4; k++) {
        dst[i+k] = (1-fy)*((1-fx)*pixels[top+k] + fx*pixels[top+k+4]) +
          fy*((1-fx)*pixels[bottom+k] + fx*pixels[bottom+k+4])
      }
    }
    const { channelMatrix, filterMatrix, gamma, table } = frame.b
    colorPixels(output, channelMatrix, filterMatrix, gamma, table)
    if (gainMap) {
      for (let i = 0, p = 0; i < dst.length; i += 4, p++) {
        if (!dst[i + 3]) continue
        const s = gainMap[p]
        dst[i] = Math.round(clamp01((dst[i] / 255) * s) * 255)
        dst[i + 1] = Math.round(clamp01((dst[i + 1] / 255) * s) * 255)
        dst[i + 2] = Math.round(clamp01((dst[i + 2] / 255) * s) * 255)
      }
    }
    return output
  }
}

function useWarpRenderer(plan: TransformPlan, url: string, frame: Frame, enabled: boolean, onError?: () => void) {
  const [cache, setCache] = useState<{ url: string; plan: TransformPlan; draw: ReturnType<typeof prepareWarp> }>()
  useEffect(() => {
    if (!enabled || !plan.localWarp) return
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      try {
        setCache({ url, plan, draw: prepareWarp(plan, img) })
      } catch {
        onError?.()
      }
    }
    img.onerror = () => onError?.()
    img.src = url
    return () => { img.onload = img.onerror = null }
  }, [enabled, plan, url])
  const draw = cache?.url === url && cache.plan === plan ? cache.draw : undefined
  return frame.warpT > 0.001 ? draw : undefined
}

function WarpCanvas({ draw, frame, style, viewport }: {
  draw: (frame: Frame) => ImageData
  frame: Frame
  style: CSSProperties
  viewport: Rect
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useLayoutEffect(() => {
    ref.current?.getContext('2d')?.putImageData(draw(frame), 0, 0)
  }, [draw, frame])
  return <canvas ref={ref} width={Math.ceil(viewport.w)} height={Math.ceil(viewport.h)} style={style} />
}

function editPatches({ align, viewport }: TransformPlan, frame: Frame) {
  const [s, , , , tx, ty] = frame.alignedB
  const lift = 1 - frame.pasteT
  const scale = 1 + 0.07 * lift
  const dy = -16 * lift
  return (align.diff_boxes ?? []).flatMap((box, i) => {
    const normalized = box.x + box.w <= 1 && box.y + box.h <= 1
    const sx = normalized ? align.a_w : 1
    const sy = normalized ? align.a_h : 1
    const left = Math.max(viewport.x, box.x * sx)
    const top = Math.max(viewport.y, box.y * sy)
    const w = s * (Math.min(viewport.x + viewport.w, (box.x + box.w) * sx) - left)
    const h = s * (Math.min(viewport.y + viewport.h, (box.y + box.h) * sy) - top)
    if (w <= 0 || h <= 0) return []
    const x = tx + left * s, y = ty + top * s
    const dx = (1 - scale) * (x + w / 2)
    const offsetY = dy + (1 - scale) * (y + h / 2)
    return [{
      x, y, w, h,
      label: box.label || `Edit ${i + 1}`,
      transform: `translate(${dx} ${offsetY}) scale(${scale})`,
      cssTransform: `translateY(${100 * dy / h}%) scale(${scale})`,
    }]
  })
}

function useBakedFilteredUrls(
  enabled: boolean,
  url: string,
  channelMatrix: readonly number[] | null,
  colorMatrix: readonly number[] | null,
  gamma: Gamma | null,
  table?: ToneTable,
  shading?: ShadingMatch | null,
): { isolatedUrl: string | null; finalUrl: string | null; shadedUrl: string | null } {
  const hasChannel = Boolean(channelMatrix)
  const hasColor = Boolean(colorMatrix || gamma || table)
  const isoKey = hasChannel ? `${url}|c:${channelMatrix!.join(',')}` : null
  const finKey = hasColor
    ? `${url}|c:${channelMatrix ? channelMatrix.join(',') : ''}|m:${colorMatrix ? colorMatrix.join(',') : ''}|t:${JSON.stringify(table)}|g:${gamma ? [...gamma.r, ...gamma.g, ...gamma.b].join(',') : ''}`
    : null
  const shKey = shading
    ? `${finKey || isoKey || url}|s:${shading.grid_w}x${shading.grid_h}:${shading.gain.join(',')}`
    : null

  const [baked, setBaked] = useState<{ iso: string | null; fin: string | null; sh: string | null }>(() => ({
    iso: isoKey ? (bakedFilterCache.get(isoKey) ?? null) : null,
    fin: finKey ? (bakedFilterCache.get(finKey) ?? null) : null,
    sh: shKey ? (bakedFilterCache.get(shKey) ?? null) : null,
  }))

  useEffect(() => {
    if (!enabled || (!isoKey && !finKey && !shKey) || typeof fetch === 'undefined' || typeof createImageBitmap === 'undefined') {
      setBaked({ iso: null, fin: null, sh: null })
      return
    }
    const cachedIso = isoKey ? (bakedFilterCache.get(isoKey) ?? null) : null
    const cachedFin = finKey ? (bakedFilterCache.get(finKey) ?? null) : null
    const cachedSh = shKey ? (bakedFilterCache.get(shKey) ?? null) : null
    if ((!isoKey || cachedIso) && (!finKey || cachedFin) && (!shKey || cachedSh)) {
      setBaked({ iso: cachedIso, fin: cachedFin, sh: cachedSh })
      return
    }
    const ac = new AbortController()
    let cancelled = false
    ;(async () => {
      try {
        const res = await fetch(url, { mode: 'cors', credentials: 'omit', signal: ac.signal })
        if (!res.ok) return
        const blob = await res.blob()
        const bitmap = await createImageBitmap(blob)
        try {
          if (cancelled) return
          const nextIso = isoKey
            ? (bakedFilterCache.get(isoKey) ?? renderFilteredCanvas(bitmap, bitmap.width, bitmap.height, channelMatrix, null, null))
            : null
          const nextFin = finKey
            ? (bakedFilterCache.get(finKey) ?? renderFilteredCanvas(bitmap, bitmap.width, bitmap.height, channelMatrix, colorMatrix, gamma, table))
            : null
          const nextSh = shKey
            ? (bakedFilterCache.get(shKey) ?? renderFilteredCanvas(bitmap, bitmap.width, bitmap.height, channelMatrix, colorMatrix, gamma, table, shading))
            : null
          for (const [k, v] of [[isoKey, nextIso], [finKey, nextFin], [shKey, nextSh]] as const) {
            if (k && v) {
              if (bakedFilterCache.size >= BAKED_CACHE_LIMIT) bakedFilterCache.clear()
              bakedFilterCache.set(k, v)
            }
          }
          setBaked({ iso: nextIso, fin: nextFin, sh: nextSh })
        } finally {
          bitmap.close()
        }
      } catch {
        if (!cancelled) setBaked({ iso: null, fin: null, sh: null })
      }
    })()
    return () => {
      cancelled = true
      ac.abort()
    }
  }, [enabled, url, isoKey, finKey, shKey])

  return { isolatedUrl: baked.iso, finalUrl: baked.fin, shadedUrl: baked.sh }
}

/**
 * Draws one `computeFrame` result: panel A, the transformed panel B, the dashed overlap outlines and the
 * wipe divider. Shared by the interactive comparator and the animated/video scene so both show the same
 * thing.
 *
 * Interactive web stages (`nested` falsy) render the two panels as plain HTML `<img>` elements inside
 * `overflow: hidden` clips instead of inline SVG `<image>` tags: WebKit/iOS Safari can reuse GPU backing
 * textures across sibling inline `<svg><image>` cards on a scrolling feed, displaying one finding's panel
 * inside another finding's SVG. Pure SVG (`nested`) is kept for frame-by-frame video export.
 */
export function AlignedStage({
  panelAUrl, panelBUrl, plan, frame, layout, labels, ariaLabel, onError, className, fontSize = 13.5, nested, overlay,
}: {
  panelAUrl: string
  panelBUrl: string
  plan: TransformPlan
  frame: Frame
  layout: StageLayout
  labels?: { a: string; b: string }
  ariaLabel: string
  onError?: () => void
  className?: string
  fontSize?: number
  /** Render a bare <g> to embed in a parent <svg> that already provides the viewBox and fonts. */
  nested?: boolean
  /** Optional SVG elements drawn above the images in the interactive HTML+SVG layout (e.g. feed caption). */
  overlay?: ReactNode
}) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '')
  const { align } = plan
  const { a, b, merge, pasteT, showPasteOverlay } = frame
  const patches = merge > 0 ? editPatches(plan, frame) : []
  const pasting = pasteT < 1
  const patchOpacity = Math.min(1, pasteT * 1.4)
  const shadow = `rgba(15, 23, 42, ${0.35 * (1 - pasteT)})`
  const warpCanvas = useWarpRenderer(plan, panelBUrl, frame, !nested, onError)
  const sigma = (plan.blurMatch?.sigma ?? 0) * frame.blurT
  const blurA = plan.blurMatch?.target === 'a' ? sigma : 0
  const blurB = plan.blurMatch?.target === 'b' ? sigma : 0
  const bakedA = useBakedFilteredUrls(!nested, panelAUrl, plan.sharedChannels?.fe_color_matrix_a ?? null, null, null)
  const bakedB = useBakedFilteredUrls(
    !nested && !plan.localWarp,
    panelBUrl,
    plan.sharedChannels?.fe_color_matrix_b ?? null,
    plan.colorMatch?.fe_color_matrix ?? null,
    plan.colorMatch?.gamma ?? null,
    plan.colorMatch?.table,
    plan.shadingMatch,
  )
  const filterA = a.filterMatrix || (nested && blurA) ? `url(#${uid}-a-tone)` : undefined
  const filterB = b.channelMatrix || b.filterMatrix || b.gamma || b.table || (nested && blurB) ? `url(#${uid}-b-tone)` : undefined
  const filters = (
    <>
      {filterA && (
        <filter id={`${uid}-a-tone`} x="0" y="0" width="1" height="1" colorInterpolationFilters="sRGB">
          {nested && blurA > 0 && <feGaussianBlur stdDeviation={blurA} />}
          {a.filterMatrix && <feColorMatrix type="matrix" values={a.filterMatrix.join(' ')} />}
        </filter>
      )}
      {filterB && (
        <filter id={`${uid}-b-tone`} x="0" y="0" width="1" height="1" colorInterpolationFilters="sRGB">
          {nested && blurB > 0 && <feGaussianBlur stdDeviation={blurB} />}
          {b.channelMatrix && <feColorMatrix type="matrix" values={b.channelMatrix.join(' ')} />}
          {b.filterMatrix && <feColorMatrix type="matrix" values={b.filterMatrix.join(' ')} />}
          {b.gamma && (
            <feComponentTransfer>
              <feFuncR type="gamma" amplitude={b.gamma.r[0]} exponent={b.gamma.r[1]} offset={b.gamma.r[2]} />
              <feFuncG type="gamma" amplitude={b.gamma.g[0]} exponent={b.gamma.g[1]} offset={b.gamma.g[2]} />
              <feFuncB type="gamma" amplitude={b.gamma.b[0]} exponent={b.gamma.b[1]} offset={b.gamma.b[2]} />
            </feComponentTransfer>
          )}
          {b.table && (
            <feComponentTransfer>
              <feFuncR type="table" tableValues={b.table.r.join(' ')} />
              <feFuncG type="table" tableValues={b.table.g.join(' ')} />
              <feFuncB type="table" tableValues={b.table.b.join(' ')} />
            </feComponentTransfer>
          )}
        </filter>
      )}
    </>
  )
  const outlineVisible = frame.outlineOpacity > 0.02
  const teal = '#076e66'
  const split = frame.pos > plan.steps.length - 2 && merge > 0.02 &&
    b.clip.x > a.clip.x + 0.01 && b.opacity > 0.99

  const wideCurtain = frame.curtain.w >= layout.full.w * 0.72
  const mergedLeftX = wideCurtain ? frame.curtain.x : layout.full.x
  const mergedRightX = wideCurtain ? frame.curtain.x + frame.curtain.w : layout.full.x + layout.full.w
  const labelNodes = labels && (
    <>
      <g opacity={Math.max(0, 1 - 2 * merge)}>
        <text x={layout.a.x + layout.a.w / 2} y={layout.a.y - 10} textAnchor="middle">{labels.a}</text>
        <text x={layout.b.x + layout.b.w / 2} y={layout.b.y - 10} textAnchor="middle"
          fill={frame.activeIndex > 0 ? teal : undefined}>{labels.b}</text>
      </g>
      <g opacity={Math.max(0, 2 * merge - 1)} fontSize={fontSize - 0.5}>
        <text x={mergedLeftX} y={layout.a.y - 10}>{labels.a}</text>
        <text x={mergedRightX} y={layout.b.y - 10} textAnchor="end" fill={teal}>{labels.b}</text>
      </g>
    </>
  )

  const frameBg = merge < 0.98 && (
    <g opacity={1 - merge} stroke="#d8d3c9" strokeWidth="1" fill="#f3eee1">
      <rect x={layout.a.x} y={layout.a.y} width={layout.a.w} height={layout.a.h} rx="2" />
      <rect x={layout.b.x} y={layout.b.y} width={layout.b.w} height={layout.b.h} rx="2" />
    </g>
  )

  const stage = useRef<HTMLDivElement>(null)
  const [stageWidth, setStageWidth] = useState(layout.width)
  useEffect(() => {
    if (!stage.current || (!align.homography && !plan.blurMatch) || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(([entry]) => setStageWidth(entry.contentRect.width))
    observer.observe(stage.current)
    return () => observer.disconnect()
  }, [align.homography, plan.blurMatch, nested])

  const vectorOverlay = (
    <>
      {warpCanvas && frame.warpT > 0.04 && frame.warpT < 0.96 && plan.localWarp && (
        <g pointerEvents="none" fill="none" stroke="#076e66" strokeWidth="1.8" strokeLinecap="round"
          opacity={Math.min(0.85, (frame.warpT-0.04)*5, (0.96-frame.warpT)*5)}>
          <clipPath id={`${uid}-flow`}><rect x={b.clip.x} y={b.clip.y} width={b.clip.w} height={b.clip.h} /></clipPath>
          <g clipPath={`url(#${uid}-flow)`}>
            {plan.localWarp.dx.map((dx, i) => {
              const { dy, grid_w, grid_h } = plan.localWarp!
              const length = Math.hypot(dx, dy[i])
              if (length < 2) return null
              const [s, , , , tx, ty] = frame.alignedB
              const x = tx + s * (i % grid_w) * align.a_w / (grid_w-1)
              const y = ty + s * Math.floor(i/grid_w) * align.a_h / (grid_h-1)
              const head = Math.min(5, length*s/2)
              const path = `M${length*s} 0H0 M${head} ${-head*.65}L0 0L${head} ${head*.65}`
              return <g key={i} transform={`translate(${x} ${y}) rotate(${Math.atan2(dy[i],dx)*180/Math.PI})`}>
                <path d={path} stroke="white" strokeWidth="3.6" opacity="0.7" />
                <path d={path} />
              </g>
            })}
          </g>
        </g>
      )}
      {showPasteOverlay && patches.map(({ x, y, w, h, label, transform }, i) => (
        <g key={i} transform={transform} pointerEvents="none" opacity={patchOpacity}>
          <rect x={x} y={y} width={w} height={h} stroke="#fbbf24" strokeWidth="1.15"
            strokeDasharray="4 3" fill="none" opacity={pasting ? 1 : 0.85}>
            <title>{label}</title>
          </rect>
        </g>
      ))}
      {outlineVisible && [frame.outlineA, frame.outlineB].map((poly, i) => poly.length > 2 && (
        <g key={i} opacity={frame.outlineOpacity} fill="none" pointerEvents="none" clipPath={`url(#${uid}-${i ? 'bo' : 'ao'})`}>
          <polygon points={points(poly)} stroke="#fffcf4" strokeWidth="3.4" strokeLinejoin="round" opacity="0.85" />
          <polygon points={points(poly)} stroke={teal} strokeWidth="1.7" strokeDasharray="6 4" strokeLinejoin="round" />
        </g>
      ))}

      {merge > 0.02 && (
        <rect x={frame.curtain.x} y={frame.curtain.y} width={frame.curtain.w} height={frame.curtain.h}
          fill="none" stroke="#21172a" strokeOpacity={0.35 * merge} strokeWidth="1" pointerEvents="none" />
      )}
      {split && (
        <g pointerEvents="none" opacity={merge}>
          <line x1={frame.splitX} y1={frame.curtain.y} x2={frame.splitX} y2={frame.curtain.y + frame.curtain.h}
            stroke="#fffcf4" strokeWidth="3" opacity="0.92" />
          <line x1={frame.splitX} y1={frame.curtain.y} x2={frame.splitX} y2={frame.curtain.y + frame.curtain.h}
            stroke={teal} strokeWidth="1.2" />
        </g>
      )}
    </>
  )

  const renderPanel = (side: 'a' | 'b', patchIndex?: number) => {
    const isB = side === 'b'
    const panel = isB ? b : a
    const patch = patchIndex === undefined ? undefined : patches[patchIndex]
    const clip = patch ?? panel.clip
    const matrix = patch && !isB ? frame.alignedB : panel.matrix
    const opacity = patch ? (isB ? patchOpacity : merge) : panel.opacity
    if (opacity <= 0.005 || clip.w <= 0.01 || clip.h <= 0.01) return null
    const url = isB ? panelBUrl : panelAUrl
    const natW = isB ? align.b_w : align.a_w
    const natH = isB ? align.b_h : align.a_h
    const filter = isB ? filterB : filterA
    const moving = isB && patch
    if (nested) {
      const id = patch ? `${uid}-${side}-${patchIndex}` : `${uid}-${side}`
      return (
        <g key={id} opacity={opacity} transform={moving ? patch.transform : undefined}>
          <clipPath id={id}><rect x={clip.x} y={clip.y} width={clip.w} height={clip.h} /></clipPath>
          {moving && <rect x={clip.x} y={clip.y + 5} width={clip.w} height={clip.h} fill={shadow} />}
          <g clipPath={`url(#${id})`}>
            <image href={url} x={0} y={0} width={natW} height={natH} transform={matrixAttr(matrix)}
              preserveAspectRatio="none" filter={filter} onError={onError} />
          </g>
        </g>
      )
    }
    const baked = isB ? bakedB : bakedA
    const channelT = plan.sharedChannels ? frame.channelT : 0
    const colorT = isB && plan.colorMatch ? frame.colorT : 0
    const shadingT = isB && plan.shadingMatch ? frame.shadingT : 0
    const H = isB ? b.homography : undefined
    const blur = side === 'a' ? blurA : blurB
    const displayScale = stageWidth / layout.width
    const cssBlur = blur ? `blur(${(blur * displayScale).toFixed(2)}px)` : undefined
    const imgStyle = (layerOpacity?: number) => ({
      position: 'absolute' as const,
      display: 'block',
      left: `${((matrix[4] - clip.x) / clip.w) * 100}%`,
      top: `${((matrix[5] - clip.y) / clip.h) * 100}%`,
      width: `${(natW / clip.w) * 100}%`,
      height: `${(natH / clip.h) * 100}%`,
      maxWidth: 'none',
      maxHeight: 'none',
      transformOrigin: '0 0',
      transform: `matrix(${f5(matrix[0])}, ${f5(matrix[1])}, ${f5(matrix[2])}, ${f5(matrix[3])}, 0, 0)`,
      ...(H && {
        left: `${-100 * clip.x / clip.w}%`,
        top: `${-100 * clip.y / clip.h}%`,
        width: natW,
        height: natH,
        transform: `scale(${stageWidth / layout.width}) ${cssMatrix3d(H)}`,
      }),
      filter: H && blur ? `blur(${blur}px)` : cssBlur,
      opacity: layerOpacity,
    })

    const needsChannel = channelT > 0.001
    const needsColor = colorT > 0.001
    const needsShading = shadingT > 0.001
    const useBaked =
      (!needsChannel || Boolean(baked.isolatedUrl)) &&
      (!needsColor || Boolean(baked.finalUrl)) &&
      (!needsShading || Boolean(baked.shadedUrl))

    let layers: Array<{ key: string; src: string; opacity?: number }>
    if (!useBaked) {
      layers = [{ key: url, src: url }]
    } else if (needsShading && baked.shadedUrl) {
      if (shadingT >= 0.999) {
        layers = [{ key: `${url}-sh`, src: baked.shadedUrl }]
      } else {
        const under = (needsColor && baked.finalUrl) || (needsChannel && baked.isolatedUrl) || url
        layers = [
          { key: `${url}-under`, src: under },
          { key: `${url}-sh`, src: baked.shadedUrl, opacity: shadingT },
        ]
      }
    } else if (needsColor && baked.finalUrl) {
      if (colorT >= 0.999) {
        layers = [{ key: `${url}-fin`, src: baked.finalUrl }]
      } else {
        const under = needsChannel && baked.isolatedUrl ? baked.isolatedUrl : url
        layers = [
          { key: `${url}-under`, src: under },
          { key: `${url}-fin`, src: baked.finalUrl, opacity: colorT },
        ]
      }
    } else if (needsChannel && baked.isolatedUrl) {
      if (channelT >= 0.999) {
        layers = [{ key: `${url}-iso`, src: baked.isolatedUrl }]
      } else {
        layers = [
          { key: url, src: url },
          { key: `${url}-iso`, src: baked.isolatedUrl, opacity: channelT },
        ]
      }
    } else {
      layers = [{ key: url, src: url }]
    }

    return (
      <div
        key={`${side}-${patchIndex ?? 'base'}`}
        style={{
          position: 'absolute',
          overflow: 'hidden',
          filter: !useBaked && !(isB && warpCanvas) ? filter : undefined,
          transform: moving ? patch.cssTransform : undefined,
          boxShadow: moving ? `0 5px 8px ${shadow}` : undefined,
          pointerEvents: 'none',
          left: `${(clip.x / layout.width) * 100}%`,
          top: `${(clip.y / layout.height) * 100}%`,
          width: `${(clip.w / layout.width) * 100}%`,
          height: `${(clip.h / layout.height) * 100}%`,
          opacity,
        }}
      >
        {side === 'b' && warpCanvas ? (
          <WarpCanvas draw={warpCanvas} frame={frame} viewport={plan.viewport} style={{
            position: 'absolute',
            left: `${100 * (frame.alignedB[4] + plan.viewport.x * frame.alignedB[0] - clip.x) / clip.w}%`,
            top: `${100 * (frame.alignedB[5] + plan.viewport.y * frame.alignedB[3] - clip.y) / clip.h}%`,
            width: `${100 * plan.viewport.w * frame.alignedB[0] / clip.w}%`,
            height: `${100 * plan.viewport.h * frame.alignedB[3] / clip.h}%`,
            filter: blurB ? `blur(${blurB * frame.alignedB[0] * displayScale}px)` : undefined,
          }} />
        ) : layers.map((layer) => (
          <img
            key={layer.key}
            src={layer.src}
            alt=""
            draggable={false}
            decoding="async"
            onError={layer.src === url ? onError : undefined}
            style={imgStyle(layer.opacity)}
          />
        ))}
      </div>
    )
  }

  const panels = (
    <>
      {renderPanel('a')}
      {renderPanel('b')}
      {(merge < 1 || pasting) && patches.map((_, i) => renderPanel('a', i))}
      {pasting && patches.map((_, i) => renderPanel('b', i))}
    </>
  )

  if (nested) {
    return (
      <g>
        <defs>
          <clipPath id={`${uid}-ao`}><rect x={layout.a.x} y={layout.a.y} width={layout.a.w} height={layout.a.h} /></clipPath>
          <clipPath id={`${uid}-bo`}><rect x={layout.b.x} y={layout.b.y} width={layout.b.w} height={layout.b.h} /></clipPath>
          {filters}
        </defs>
        {labelNodes}
        {frameBg}
        {panels}
        {vectorOverlay}
      </g>
    )
  }

  const layerSvgStyle = {
    position: 'absolute' as const,
    inset: 0,
    width: '100%',
    height: '100%',
    display: 'block',
    pointerEvents: 'none' as const,
  }

  return (
    <div
      ref={stage}
      role="img"
      aria-label={ariaLabel}
      className={className}
      style={{
        position: 'relative',
        width: '100%',
        aspectRatio: `${layout.width} / ${layout.height}`,
        overflow: 'hidden',
        display: 'block',
      }}
    >
      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        width="100%"
        height="100%"
        aria-hidden="true"
        style={layerSvgStyle}
        fontFamily="DM Sans, sans-serif"
        fill="#21172a"
        fontSize={fontSize}
        fontWeight={600}
      >
        <defs>{filters}</defs>
        {labelNodes}
        {frameBg}
      </svg>

      {panels}

      <svg
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        width="100%"
        height="100%"
        aria-hidden="true"
        style={layerSvgStyle}
        fontFamily="DM Sans, sans-serif"
        fill="#21172a"
        fontSize={fontSize}
        fontWeight={600}
      >
        {outlineVisible && (
          <defs>
            <clipPath id={`${uid}-ao`}><rect x={layout.a.x} y={layout.a.y} width={layout.a.w} height={layout.a.h} /></clipPath>
            <clipPath id={`${uid}-bo`}><rect x={layout.b.x} y={layout.b.y} width={layout.b.w} height={layout.b.h} /></clipPath>
          </defs>
        )}
        {vectorOverlay}
        {overlay}
      </svg>
    </div>
  )
}
