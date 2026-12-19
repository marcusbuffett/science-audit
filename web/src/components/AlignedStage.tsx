import { useId } from 'react'
import type { Frame, StageLayout, TransformPlan } from './imageTransform'

const f2 = (n: number) => String(Math.round(n * 100) / 100)
const matrixAttr = (m: readonly number[]) => `matrix(${m.map(v => Math.round(v * 1e5) / 1e5).join(' ')})`
const points = (poly: [number, number][]) => poly.map(([x, y]) => f2(x) + ',' + f2(y)).join(' ')

/**
 * Draws one `computeFrame` result: panel A, the transformed panel B, the dashed overlap outlines and the
 * wipe divider. Shared by the interactive comparator and the animated/video scene so both show the same
 * thing. Clip paths always sit on untransformed parent groups; only the inner <image> carries a matrix.
 */
export function AlignedStage({
  panelAUrl, panelBUrl, plan, frame, layout, labels, ariaLabel, onError, className, fontSize = 13.5, nested,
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
}) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, '')
  const { align } = plan
  const { a, b, merge } = frame
  const filterId = `${uid}-tone`
  const outlineVisible = frame.outlineOpacity > 0.02
  const teal = '#076e66'
  const split = merge > 0.02 && frame.b.clip.x > frame.a.clip.x + 0.01 && frame.b.opacity > 0.99

  const Root = nested ? 'g' : 'svg'
  const rootProps = nested ? {} : {
    viewBox: `0 0 ${layout.width} ${layout.height}`, width: '100%', display: 'block', role: 'img',
    'aria-label': ariaLabel, className,
    fontFamily: 'DM Sans, sans-serif', fill: '#21172a', fontSize, fontWeight: 600,
  }

  return (
    <Root {...rootProps}>
      <defs>
        <clipPath id={`${uid}-a`}><rect x={a.clip.x} y={a.clip.y} width={a.clip.w} height={a.clip.h} /></clipPath>
        <clipPath id={`${uid}-b`}><rect x={b.clip.x} y={b.clip.y} width={b.clip.w} height={b.clip.h} /></clipPath>
        <clipPath id={`${uid}-ao`}><rect x={layout.a.x} y={layout.a.y} width={layout.a.w} height={layout.a.h} /></clipPath>
        <clipPath id={`${uid}-bo`}><rect x={layout.b.x} y={layout.b.y} width={layout.b.w} height={layout.b.h} /></clipPath>
        {b.filterMatrix && (
          <filter id={filterId} x="0" y="0" width="1" height="1" colorInterpolationFilters="sRGB">
            <feColorMatrix type="matrix" values={b.filterMatrix.map(v => Math.round(v * 1e4) / 1e4).join(' ')} />
          </filter>
        )}
      </defs>

      {labels && (
        <>
          <g opacity={Math.max(0, 1 - 2 * merge)}>
            <text x={layout.a.x + layout.a.w / 2} y={layout.a.y - 10} textAnchor="middle">{labels.a}</text>
            <text x={layout.b.x + layout.b.w / 2} y={layout.b.y - 10} textAnchor="middle"
              fill={frame.activeIndex > 0 ? teal : undefined}>{labels.b}</text>
          </g>
          <g opacity={Math.max(0, 2 * merge - 1)} fontSize={fontSize - 0.5}>
            <text x={frame.curtain.x} y={layout.a.y - 10}>{labels.a}</text>
            <text x={frame.curtain.x + frame.curtain.w} y={layout.b.y - 10} textAnchor="end" fill={teal}>{labels.b}</text>
          </g>
        </>
      )}

      {merge < 0.98 && (
        <g opacity={1 - merge} stroke="#d8d3c9" strokeWidth="1" fill="#f3eee1">
          <rect x={layout.a.x} y={layout.a.y} width={layout.a.w} height={layout.a.h} rx="2" />
          <rect x={layout.b.x} y={layout.b.y} width={layout.b.w} height={layout.b.h} rx="2" />
        </g>
      )}

      <g clipPath={`url(#${uid}-a)`}>
        <image href={panelAUrl} x={0} y={0} width={align.a_w} height={align.a_h}
          transform={matrixAttr(a.matrix)} preserveAspectRatio="none" onError={onError} />
      </g>
      {b.opacity > 0.005 && b.clip.w > 0.01 && (
        <g clipPath={`url(#${uid}-b)`} opacity={b.opacity}>
          <image href={panelBUrl} x={0} y={0} width={align.b_w} height={align.b_h}
            transform={matrixAttr(b.matrix)} preserveAspectRatio="none"
            filter={b.filterMatrix ? `url(#${filterId})` : undefined} onError={onError} />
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
    </Root>
  )
}
