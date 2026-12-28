import { useEffect, useId, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import type { Frame, Gamma, ToneTable, Rect, StageLayout, TransformPlan } from './imageTransform'

import { cssMatrix3d, sampleTable } from './imageTransform'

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

function renderFilteredCanvas(
  source: CanvasImageSource,
  w: number,
  h: number,
  channelMatrix: readonly number[] | null,
  colorMatrix: readonly number[] | null,
  gamma: Gamma | null,
  table?: ToneTable,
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
  const d = imageData.data
  for (let i = 0; i < d.length; i += 4) {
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
    d[i] = Math.round(r * 255)
    d[i + 1] = Math.round(g * 255)
    d[i + 2] = Math.round(b * 255)
  }
  ctx.putImageData(imageData, 0, 0)
  return canvas.toDataURL('image/png')
}

function useBakedFilteredUrls(
  enabled: boolean,
  url: string,
  channelMatrix: readonly number[] | null,
  colorMatrix: readonly number[] | null,
  gamma: Gamma | null,
  table?: ToneTable,
): { isolatedUrl: string | null; finalUrl: string | null } {
  const hasChannel = Boolean(channelMatrix)
  const hasColor = Boolean(colorMatrix || gamma || table)
  const isoKey = hasChannel ? `${url}|c:${channelMatrix!.join(',')}` : null
  const finKey = hasColor
    ? `${url}|c:${channelMatrix ? channelMatrix.join(',') : ''}|m:${colorMatrix ? colorMatrix.join(',') : ''}|t:${JSON.stringify(table)}|g:${gamma ? [...gamma.r, ...gamma.g, ...gamma.b].join(',') : ''}`
    : null

  const [baked, setBaked] = useState<{ iso: string | null; fin: string | null }>(() => ({
    iso: isoKey ? (bakedFilterCache.get(isoKey) ?? null) : null,
    fin: finKey ? (bakedFilterCache.get(finKey) ?? null) : null,
  }))

  useEffect(() => {
    if (!enabled || (!isoKey && !finKey) || typeof fetch === 'undefined' || typeof createImageBitmap === 'undefined') {
      setBaked({ iso: null, fin: null })
      return
    }
    const cachedIso = isoKey ? (bakedFilterCache.get(isoKey) ?? null) : null
    const cachedFin = finKey ? (bakedFilterCache.get(finKey) ?? null) : null
    if ((!isoKey || cachedIso) && (!finKey || cachedFin)) {
      setBaked({ iso: cachedIso, fin: cachedFin })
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
          if (isoKey && nextIso) {
            if (bakedFilterCache.size >= BAKED_CACHE_LIMIT) bakedFilterCache.clear()
            bakedFilterCache.set(isoKey, nextIso)
          }
          if (finKey && nextFin) {
            if (bakedFilterCache.size >= BAKED_CACHE_LIMIT) bakedFilterCache.clear()
            bakedFilterCache.set(finKey, nextFin)
          }
          setBaked({ iso: nextIso, fin: nextFin })
        } finally {
          bitmap.close()
        }
      } catch {
        if (!cancelled) setBaked({ iso: null, fin: null })
      }
    })()
    return () => {
      cancelled = true
      ac.abort()
    }
  }, [enabled, url, isoKey, finKey])

  return { isolatedUrl: baked.iso, finalUrl: baked.fin }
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
  const { a, b, merge } = frame
  const bakedA = useBakedFilteredUrls(!nested, panelAUrl, plan.sharedChannels?.fe_color_matrix_a ?? null, null, null)
  const bakedB = useBakedFilteredUrls(
    !nested,
    panelBUrl,
    plan.sharedChannels?.fe_color_matrix_b ?? null,
    plan.colorMatch?.fe_color_matrix ?? null,
    plan.colorMatch?.gamma ?? null,
    plan.colorMatch?.table,
  )
  const filterA = a.filterMatrix ? `url(#${uid}-a-tone)` : undefined
  const filterB = b.channelMatrix || b.filterMatrix || b.gamma || b.table ? `url(#${uid}-b-tone)` : undefined
  const filters = (
    <>
      {a.filterMatrix && (
        <filter id={`${uid}-a-tone`} x="0" y="0" width="1" height="1" colorInterpolationFilters="sRGB">
          <feColorMatrix type="matrix" values={a.filterMatrix.join(' ')} />
        </filter>
      )}
      {filterB && (
        <filter id={`${uid}-b-tone`} x="0" y="0" width="1" height="1" colorInterpolationFilters="sRGB">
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
  const split = merge > 0.02 && frame.b.clip.x > frame.a.clip.x + 0.01 && frame.b.opacity > 0.99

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
    if (!stage.current || !align.homography || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(([entry]) => setStageWidth(entry.contentRect.width))
    observer.observe(stage.current)
    return () => observer.disconnect()
  }, [align.homography, nested])

  const vectorOverlay = (
    <>
      {merge === 1 && align.diff_boxes && (
        <g pointerEvents="none">
          <clipPath id={`${uid}-diff`}><rect x={a.clip.x} y={a.clip.y} width={a.clip.w} height={a.clip.h} /></clipPath>
          <g clipPath={`url(#${uid}-diff)`}>
            {align.diff_boxes.map(({ x, y, w, h, label }, i) => {
              const normalized = x+w <= 1 && y+h <= 1
              const sx = a.matrix[0] * (normalized ? align.a_w : 1)
              const sy = a.matrix[3] * (normalized ? align.a_h : 1)
              return <rect key={i} x={a.matrix[4]+sx*x} y={a.matrix[5]+sy*y} width={sx*w} height={sy*h}
                stroke="#d97706" strokeWidth="1.8" strokeDasharray="5 3" fill="none">
                {label && <title>{label}</title>}
              </rect>
            })}
          </g>
        </g>
      )}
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

  if (nested) {
    return (
      <g>
        <defs>
          <clipPath id={`${uid}-a`}><rect x={a.clip.x} y={a.clip.y} width={a.clip.w} height={a.clip.h} /></clipPath>
          <clipPath id={`${uid}-b`}><rect x={b.clip.x} y={b.clip.y} width={b.clip.w} height={b.clip.h} /></clipPath>
          <clipPath id={`${uid}-ao`}><rect x={layout.a.x} y={layout.a.y} width={layout.a.w} height={layout.a.h} /></clipPath>
          <clipPath id={`${uid}-bo`}><rect x={layout.b.x} y={layout.b.y} width={layout.b.w} height={layout.b.h} /></clipPath>
          {filters}
        </defs>

        {labelNodes}
        {frameBg}

        <g clipPath={`url(#${uid}-a)`}>
          <image href={panelAUrl} x={0} y={0} width={align.a_w} height={align.a_h}
            transform={matrixAttr(a.matrix)} preserveAspectRatio="none" filter={filterA} onError={onError} />
        </g>
        {b.opacity > 0.005 && b.clip.w > 0.01 && (
          <g clipPath={`url(#${uid}-b)`} opacity={b.opacity}>
            <image href={panelBUrl} x={0} y={0} width={align.b_w} height={align.b_h}
              transform={matrixAttr(b.matrix)} preserveAspectRatio="none"
              filter={filterB} onError={onError} />
          </g>
        )}

        {vectorOverlay}
      </g>
    )
  }

  const renderPanel = (
    url: string,
    natW: number,
    natH: number,
    clip: Rect,
    matrix: readonly number[],
    opacity: number,
    filter: string | undefined,
    baked: { isolatedUrl: string | null; finalUrl: string | null },
    channelT: number,
    colorT: number,
    H?: number[],
  ) => {
    if (opacity <= 0.005 || clip.w <= 0.01 || clip.h <= 0.01) return null
    const imgStyle = (extraFilter?: string, layerOpacity?: number) => ({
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
      filter: extraFilter,
      opacity: layerOpacity,
    })

    const needsChannel = channelT > 0.001
    const needsColor = colorT > 0.001
    const useBaked =
      (!needsChannel || Boolean(baked.isolatedUrl)) && (!needsColor || Boolean(baked.finalUrl))

    let layers: Array<{ key: string; src: string; opacity?: number; filter?: string }>
    if (!useBaked) {
      layers = [{ key: url, src: url, filter }]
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
        style={{
          position: 'absolute',
          overflow: 'hidden',
          pointerEvents: 'none',
          left: `${(clip.x / layout.width) * 100}%`,
          top: `${(clip.y / layout.height) * 100}%`,
          width: `${(clip.w / layout.width) * 100}%`,
          height: `${(clip.h / layout.height) * 100}%`,
          opacity,
        }}
      >
        {layers.map((layer) => (
          <img
            key={layer.key}
            src={layer.src}
            alt=""
            draggable={false}
            decoding="async"
            onError={layer.src === url ? onError : undefined}
            style={imgStyle(layer.filter, layer.opacity)}
          />
        ))}
      </div>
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

      {renderPanel(
        panelAUrl,
        align.a_w,
        align.a_h,
        a.clip,
        a.matrix,
        a.opacity,
        filterA,
        bakedA,
        plan.sharedChannels ? frame.channelT : 0,
        0,
      )}
      {renderPanel(
        panelBUrl,
        align.b_w,
        align.b_h,
        b.clip,
        b.matrix,
        b.opacity,
        filterB,
        bakedB,
        plan.sharedChannels ? frame.channelT : 0,
        plan.colorMatch ? frame.colorT : 0,
        b.homography,
      )}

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
