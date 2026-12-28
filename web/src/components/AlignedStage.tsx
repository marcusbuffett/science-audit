import { useId } from 'react'
import type { ReactNode } from 'react'
import type { Frame, Rect, StageLayout, TransformPlan } from './imageTransform'

const f2 = (n: number) => String(Math.round(n * 100) / 100)
const f5 = (n: number) => Math.round(n * 1e5) / 1e5
const matrixAttr = (m: readonly number[]) => `matrix(${m.map(f5).join(' ')})`
const points = (poly: [number, number][]) => poly.map(([x, y]) => f2(x) + ',' + f2(y)).join(' ')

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
  const filterA = a.filterMatrix ? `url(#${uid}-a-tone)` : undefined
  const filterB = b.channelMatrix || b.filterMatrix || b.gamma ? `url(#${uid}-b-tone)` : undefined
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

  const vectorOverlay = (
    <>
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
    filter?: string,
  ) => {
    if (opacity <= 0.005 || clip.w <= 0.01 || clip.h <= 0.01) return null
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
        <img
          key={url}
          src={url}
          alt=""
          draggable={false}
          decoding="async"
          onError={onError}
          style={{
            position: 'absolute',
            display: 'block',
            left: `${((matrix[4] - clip.x) / clip.w) * 100}%`,
            top: `${((matrix[5] - clip.y) / clip.h) * 100}%`,
            width: `${(natW / clip.w) * 100}%`,
            height: `${(natH / clip.h) * 100}%`,
            maxWidth: 'none',
            maxHeight: 'none',
            transformOrigin: '0 0',
            transform: `matrix(${f5(matrix[0])}, ${f5(matrix[1])}, ${f5(matrix[2])}, ${f5(matrix[3])}, 0, 0)`,
            filter,
          }}
        />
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

      {renderPanel(panelAUrl, align.a_w, align.a_h, a.clip, a.matrix, a.opacity, filterA)}
      {renderPanel(
        panelBUrl,
        align.b_w,
        align.b_h,
        b.clip,
        b.matrix,
        b.opacity,
        filterB,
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
