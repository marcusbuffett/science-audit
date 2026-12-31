import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode, RefObject } from 'react'
import { ZoomIn, X, Minus, Plus, Expand, Play, RotateCcw, ChevronLeft, ChevronRight } from 'lucide-react'
import { AlignedStage } from './AlignedStage'
import { useReducedMotion } from '../motion'
import {
  buildTransformPlan, computeFrame, parseImageCompareAlign, stageLayout, suggestStageHeight,
  summarizeAlignment, timelineAt, timelineDurationMs,
} from './imageTransform'
import type { CompareMode, TransformPlan } from './imageTransform'

import { normalizeDerivedMatches, parseImageCompare } from './imageTransform'
import type { ImageCompareData, DerivedPanel, ChannelCorrelation } from './imageTransform'
export type { ImageCompareAlign, ImageCompareData, DerivedPanel, ChannelCorrelation, SourceMarker } from './imageTransform'
export { normalizeDerivedMatches } from './imageTransform'

function ZoomDialog({
  dialogRef, label, footer, children, lazy, onClose,
}: {
  dialogRef: RefObject<HTMLDialogElement | null>
  label: string
  footer?: string
  children: (zoom: number) => ReactNode
  /** When set, `children` render only while true (keeps a second copy of a heavy stage out of the page). */
  lazy?: boolean
  onClose?: () => void
}) {
  const [zoom, setZoom] = useState(1)
  return (
    <dialog ref={dialogRef} aria-label={label} onClose={() => { setZoom(1); onClose?.() }}>
      <div className="lightbar">
        <button aria-label="Zoom out" disabled={zoom === 1} onClick={() => setZoom(zoom - 0.5)}>
          <Minus />
        </button>
        <span>{zoom * 100}%</span>
        <button aria-label="Zoom in" disabled={zoom >= 5} onClick={() => setZoom(zoom + 0.5)}>
          <Plus />
        </button>
        <button aria-label="Fit image" onClick={() => setZoom(1)}>
          <Expand />
        </button>
        <button className="ml-auto" aria-label="Close" onClick={() => dialogRef.current?.close()}>
          <X />
        </button>
      </div>
      <div className="viewport">{lazy === false ? null : children(zoom)}</div>
      {footer && <p>{footer}</p>}
    </dialog>
  )
}

function ZoomableCrop({
  src,
  alt,
  label,
  note,
}: {
  src: string
  alt: string
  label: string
  note?: string
}) {
  const dialog = useRef<HTMLDialogElement>(null)

  return (
    <figure className="ic-panel">
      <div className="ic-panel-head">
        <strong>{label}</strong>
        {note && <span>{note}</span>}
      </div>
      <button
        type="button"
        className="ic-img-btn"
        onClick={() => dialog.current?.showModal()}
        aria-label={'Enlarge ' + label}
      >
        <img src={src} alt={alt} loading="lazy" />
        <span className="ic-zoom-hint">
          <ZoomIn size={15} />
        </span>
      </button>
      <ZoomDialog dialogRef={dialog} label={label} footer={label + (note ? ' — ' + note : '')}>
        {zoom => (
          <img style={{ width: zoom * 100 + '%', height: zoom * 100 + '%' }} src={src} alt={alt} loading="lazy" />
        )}
      </ZoomDialog>
    </figure>
  )
}

const STAGE_W = 720
const STAGE_GAP = 20

function AlignedComparator({ data, plan }: { data: ImageCompareData; plan: TransformPlan }) {
  const reduced = useReducedMotion()
  const { steps } = plan
  const last = steps.length - 1
  const layout = useMemo(() => {
    const slot = (STAGE_W - STAGE_GAP) / 2
    return stageLayout(STAGE_W, suggestStageHeight(plan, slot), { gap: STAGE_GAP })
  }, [plan])

  const [pos, setPos] = useState(reduced ? last : 0)
  const [wipe, setWipe] = useState(0.5)
  const [mode, setMode] = useState<CompareMode>('wipe')
  const [blinkB, setBlinkB] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [played, setPlayed] = useState(false)
  const [zoomOpen, setZoomOpen] = useState(false)
  const [highlightEdits, setHighlightEdits] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  const raf = useRef(0)
  const posRef = useRef(pos)
  const autoStarted = useRef(false)

  const stop = useCallback(() => {
    cancelAnimationFrame(raf.current)
    setPlaying(false)
  }, [])

  const setPosition = useCallback((p: number) => {
    posRef.current = p
    setPos(p)
  }, [])

  const tweenTo = useCallback((target: number) => {
    cancelAnimationFrame(raf.current)
    setPlaying(false)
    let from = posRef.current
    const isRetouch = steps[target]?.kind === 'retouch'
    if (isRetouch && !reduced && Math.abs(target - from) < 1e-3) {
      from = Math.max(0, target - 0.82)
      setPosition(from)
    }
    const dist = Math.abs(target - from)
    if (reduced || dist < 1e-3) {
      setPosition(target)
      return
    }
    const duration = isRetouch && target > from
      ? 2800
      : steps[target]?.kind === 'paste' && target > from
        ? 1100
        : Math.min(1100, Math.max(380, dist * 460))
    const start = performance.now()
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration)
      const eased = isRetouch && target > from ? t : (t * t * (3 - 2 * t))
      setPosition(from + (target - from) * eased)
      if (t < 1) raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
  }, [reduced, setPosition, steps])

  const play = useCallback(() => {
    cancelAnimationFrame(raf.current)
    setPlayed(true)
    if (reduced) {
      setPosition(last)
      setWipe(0.5)
      setPlaying(false)
      return
    }
    const duration = timelineDurationMs(plan)
    const start = performance.now()
    setPlaying(true)
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration)
      const s = timelineAt(plan, p)
      setPosition(s.pos)
      setWipe(s.wipe)
      if (p < 1) raf.current = requestAnimationFrame(tick)
      else setPlaying(false)
    }
    raf.current = requestAnimationFrame(tick)
  }, [plan, reduced, last, setPosition])

  // Play the walkthrough once when the comparison scrolls into view; reduced motion starts on the final stage.
  useEffect(() => {
    const el = root.current
    if (reduced) {
      stop()
      setPosition(last)
      return
    }
    if (!el || autoStarted.current || typeof IntersectionObserver === 'undefined') return
    const io = new IntersectionObserver(entries => {
      if (entries.some(e => e.isIntersecting) && !autoStarted.current) {
        autoStarted.current = true
        io.disconnect()
        play()
      }
    }, { threshold: 0.6 })
    io.observe(el)
    return () => io.disconnect()
  }, [reduced, last, play, stop, setPosition])

  useEffect(() => () => cancelAnimationFrame(raf.current), [])

  const atEnd = pos >= last
  useEffect(() => {
    if (mode !== 'blink' || !atEnd || reduced) return
    const timer = window.setInterval(() => setBlinkB(v => !v), 800)
    return () => window.clearInterval(timer)
  }, [mode, atEnd, reduced])

  const frame = computeFrame(plan, pos, layout, { wipe, mode, blinkB })
  const active = steps[frame.activeIndex]
  const summary = summarizeAlignment(plan)

  const dragTo = (clientX: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect()
    const x = ((clientX - rect.left) / rect.width) * layout.width
    setWipe(Math.max(0, Math.min(1, (x - frame.curtain.x) / frame.curtain.w)))
  }

  const stage = (
    <AlignedStage
      panelAUrl={data.panel_a_url} panelBUrl={data.panel_b_url} plan={plan} frame={frame} layout={layout}
      highlightEdits={highlightEdits}
      ariaLabel={`${data.panel_a_label} compared with ${data.panel_b_label}. ${active.detail}.`}
    />
  )

  return (
    <div className="ic-box" ref={root}>
      <div className="ic-toolbar">
        <ol className="ic-steps" aria-label="Alignment steps">
          {steps.map((step, i) => (
            <li key={step.kind + i}>
              <button
                type="button"
                className={'ic-step' + (frame.activeIndex === i ? ' active' : '') + (i < frame.activeIndex ? ' done' : '')}
                aria-current={frame.activeIndex === i ? 'step' : undefined}
                title={step.detail}
                onClick={() => tweenTo(i)}
              >
                <span className="ic-step-n">{i + 1}</span>
                {step.label}
              </button>
            </li>
          ))}
        </ol>
        <div className="ic-transport" role="group" aria-label="Playback">
          <button type="button" aria-label="Previous step" disabled={frame.activeIndex === 0 && pos < 0.01}
            onClick={() => tweenTo(Math.max(0, Math.ceil(posRef.current - 1e-6) - 1))}>
            <ChevronLeft size={15} />
          </button>
          <button type="button" className="ic-play" onClick={play} aria-label={played ? 'Replay walkthrough' : 'Play walkthrough'}>
            {played ? <RotateCcw size={13} /> : <Play size={13} />}
            {played ? 'Replay' : 'Play'}
          </button>
          <button type="button" aria-label="Next step" disabled={pos > last - 0.01}
            onClick={() => tweenTo(Math.min(last, Math.floor(posRef.current + 1e-6) + 1))}>
            <ChevronRight size={15} />
          </button>
          <button type="button" aria-label="Enlarge comparison" onClick={() => { setZoomOpen(true); dialog.current?.showModal() }}>
            <ZoomIn size={15} />
          </button>
        </div>
      </div>

      {data.metric && <div className="ic-metric ic-metric-row">{data.metric}</div>}

      <div className="ic-heads">
        <div className="ic-head">
          <strong>{data.panel_a_label}</strong>
          {data.panel_a_note && <span>{data.panel_a_note}</span>}
        </div>
        <div className="ic-head">
          <strong>{data.panel_b_label}</strong>
          <span>{atEnd ? 'aligned to panel A' : data.panel_b_note}</span>
        </div>
      </div>

      <div
        className={'ic-stage' + (atEnd && mode === 'wipe' ? ' ic-stage-wipe' : '')}
        style={{ aspectRatio: `${layout.width} / ${layout.height}` }}
        data-step={frame.activeIndex}
        data-playing={playing || undefined}
      >
        {stage}
        {atEnd && (
          <>
            <span className="ic-tag" style={{
              left: `calc(${(frame.curtain.x / layout.width) * 100}% + 6px)`,
              top: `calc(${(frame.curtain.y / layout.height) * 100}% + 6px)`,
            }}>Panel A</span>
            <span className="ic-tag" style={{
              right: `calc(${((layout.width - frame.curtain.x - frame.curtain.w) / layout.width) * 100}% + 6px)`,
              top: `calc(${(frame.curtain.y / layout.height) * 100}% + 6px)`,
            }}>Panel B (aligned)</span>
          </>
        )}
        {atEnd && mode === 'wipe' && (
          <div
            className="ic-wipe-hit"
            onPointerDown={e => {
              stop()
              e.currentTarget.setPointerCapture(e.pointerId)
              dragTo(e.clientX, e.currentTarget)
            }}
            onPointerMove={e => {
              if (e.currentTarget.hasPointerCapture(e.pointerId)) dragTo(e.clientX, e.currentTarget)
            }}
          >
            <div
              className="ic-wipe-handle"
              role="slider"
              tabIndex={0}
              aria-label="Wipe position: panel A on the left, panel B on the right"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(wipe * 100)}
              aria-valuetext={`Divider at ${Math.round(wipe * 100)}%`}
              style={{
                left: `${(frame.splitX / layout.width) * 100}%`,
                top: `${(frame.curtain.y / layout.height) * 100}%`,
                height: `${(frame.curtain.h / layout.height) * 100}%`,
              }}
              onKeyDown={e => {
                const step = e.shiftKey ? 0.1 : 0.02
                const next = e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? wipe - step
                  : e.key === 'ArrowRight' || e.key === 'ArrowUp' ? wipe + step
                    : e.key === 'Home' ? 0 : e.key === 'End' ? 1 : null
                if (next === null) return
                e.preventDefault()
                stop()
                setWipe(Math.max(0, Math.min(1, next)))
              }}
            >
              <span className="ic-wipe-knob" aria-hidden="true">‹ ›</span>
            </div>
          </div>
        )}
      </div>
      <ChannelStrip scores={data.channel_scores} />

      {(atEnd || plan.editMask) && (
        <div className="ic-compare-bar">
          {atEnd && (
            <>
              <div className="ic-modes" role="group" aria-label="Comparison mode">
                {(['wipe', 'fade', 'blink'] as const).map(m => (
                  <button key={m} type="button" aria-pressed={mode === m}
                    className={mode === m ? 'active' : ''} onClick={() => { stop(); setMode(m) }}>
                    {m === 'wipe' ? 'Wipe' : m === 'fade' ? 'Fade' : 'Blink'}
                  </button>
                ))}
              </div>
              {mode === 'fade' && (
                <label className="ic-fade-row">
                  <span>A</span>
                  <input type="range" min={0} max={100} value={Math.round(wipe * 100)}
                    aria-label="Fade between panel A and panel B"
                    onChange={e => { stop(); setWipe(Number(e.target.value) / 100) }} />
                  <span>B</span>
                </label>
              )}
              {mode === 'blink' && (
                <button type="button" className="ic-blink-toggle" onClick={() => setBlinkB(v => !v)}>
                  Showing panel {blinkB ? 'B' : 'A'}{reduced ? ' · click to switch' : ''}
                </button>
              )}
              {mode === 'wipe' && <span className="ic-hint">Drag the divider or use ← →</span>}
            </>
          )}
          {plan.editMask && (
            <div className="ic-edit-controls">
              <button
                type="button"
                className={'ic-edit-toggle' + (highlightEdits ? ' active' : '')}
                aria-pressed={highlightEdits}
                onClick={() => setHighlightEdits(v => !v)}
              >
                {highlightEdits ? 'Hide edit mask' : 'Highlight edits'}
              </button>
              {highlightEdits && (
                <span className="ic-edit-legend" aria-label="Edit mask legend">
                  <span className="ic-edit-swatch ic-edit-swatch-base" aria-hidden="true" />
                  Shared base
                  <span className="ic-edit-sep" aria-hidden="true">·</span>
                  <span className="ic-edit-swatch ic-edit-swatch-edited" aria-hidden="true" />
                  Edited
                </span>
              )}
            </div>
          )}
        </div>
      )}

      <div className="ic-step-caption" aria-live={playing ? 'off' : 'polite'}>
        <span className="ic-step-caption-n">{frame.activeIndex + 1}/{steps.length}</span>
        {atEnd ? `Panel B ${summary}. Source images are unaltered.` : active.detail}
      </div>

      {data.caption && (
        <div className="ic-caption">
          <strong>What to look for:</strong> {data.caption}
        </div>
      )}

      <ZoomDialog dialogRef={dialog} label="Aligned comparison" lazy={zoomOpen} onClose={() => setZoomOpen(false)}
        footer={`${data.panel_a_label} · ${data.panel_b_label}`}>
        {zoom => <div style={{ width: zoom * 100 + '%' }}>{stage}</div>}
      </ZoomDialog>
    </div>
  )
}

function PlainComparator({ data }: { data: ImageCompareData }) {
  const canOverlay = data.overlay_aligned !== false
  const [mode, setMode] = useState<'side' | 'overlay'>('side')
  const [opacity, setOpacity] = useState(50)
  const activeMode = canOverlay ? mode : 'side'

  return (
    <div className="ic-box">
      <div className="ic-toolbar">
        <div className="ic-tabs" role="tablist" aria-label="Comparison view">
          <button
            type="button"
            role="tab"
            aria-selected={activeMode === 'side'}
            className={activeMode === 'side' ? 'active' : ''}
            onClick={() => setMode('side')}
          >
            Side-by-side
          </button>
          {canOverlay && (
            <button
              type="button"
              role="tab"
              aria-selected={activeMode === 'overlay'}
              className={activeMode === 'overlay' ? 'active' : ''}
              onClick={() => setMode('overlay')}
            >
              Fade overlay
            </button>
          )}
        </div>
        {data.metric && <div className="ic-metric">{data.metric}</div>}
      </div>

      {activeMode === 'side' ? (
        <div className="ic-grid">
          <ZoomableCrop
            src={data.panel_a_url}
            alt={data.panel_a_label}
            label={data.panel_a_label}
            note={data.panel_a_note}
          />
          <ZoomableCrop
            src={data.panel_b_url}
            alt={data.panel_b_label}
            label={data.panel_b_label}
            note={data.panel_b_note}
          />
        </div>
      ) : (
        <div className="ic-overlay-stage">
          <div className="ic-overlay-frame">
            <img src={data.panel_a_url} alt={data.panel_a_label} />
            <img
              src={data.panel_b_url}
              alt={data.panel_b_label}
              style={{ opacity: opacity / 100 }}
            />
          </div>
          <label className="ic-slider-row">
            <span>{data.panel_a_label.split(/[—·]/)[0].trim()}</span>
            <input
              type="range"
              min={0}
              max={100}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
            <span>{data.panel_b_label.split(/[—·]/)[0].trim()}</span>
          </label>
        </div>
      )}

      <ChannelStrip scores={data.channel_scores} />
      {data.caption && (
        <div className="ic-caption">
          <strong>What to look for:</strong> {data.caption}
        </div>
      )}
    </div>
  )
}

function SingleComparator({ data }: { data: ImageCompareData }) {
  const plan = useMemo(() => {
    const align = parseImageCompareAlign(data.align)
    return align ? buildTransformPlan(align) : null
  }, [data.align])
  return plan && plan.steps.length > 1
    ? <AlignedComparator data={data} plan={plan} />
    : <PlainComparator data={data} />
}

export function ChannelStrip({ scores }: { scores?: ChannelCorrelation[] }) {
  if (!scores?.length) return null
  return <div className="ic-channels" aria-label="Color channel match">
    {scores.map((s, i) => {
      const matched = s.matched ?? s.r >= 0.72
      const rStr = s.r.toFixed(2).replace('-', '−')
      return <span key={i} data-match={matched}
        title={`Pixel correlation r = ${rStr} (unrelated panels average near 0)`}
        style={{ borderColor: s.color }}>{s.label} · {matched ? 'Matches' : 'Different'}</span>
    })}
  </div>
}

export function ContextMap({ map, active, select }: {
  map: NonNullable<ImageCompareData['context_markers']>
  active: number
  select: (i: number) => void
}) {
  return <div className="ic-context" style={{ maxWidth: 240 * map.image_w / map.image_h }}>
    <img src={map.image_url} alt="Context map" />
    {map.boxes.map((b, i) => {
      const index = b.derived_index ?? i
      return <button key={i} type="button" aria-pressed={index === active} onClick={() => select(index)}
        style={{ left: b.x / map.image_w * 100 + '%', top: b.y / map.image_h * 100 + '%',
          width: b.w / map.image_w * 100 + '%', height: b.h / map.image_h * 100 + '%' }}>
        <span>{b.label}</span>
      </button>
    })}
  </div>
}

export function MatchPicker({ matches, active, select, stamped }: {
  matches: DerivedPanel[]
  active: number
  select: (i: number) => void
  stamped: boolean
}) {
  const row = useRef<HTMLDivElement>(null)
  const count = matches.length
  useEffect(() => {
    const strip = row.current
    const button = strip?.children[active] as HTMLElement | undefined
    if (strip && button) strip.scrollLeft = button.offsetLeft - (strip.clientWidth - button.offsetWidth) / 2
  }, [active])
  function move(delta: number) {
    const next = (active + delta + count) % count
    select(next)
    row.current?.querySelectorAll('button')[next].focus()
  }
  return <div className="ic-picker" onKeyDown={e => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
    e.preventDefault()
    move(e.key === 'ArrowLeft' ? -1 : 1)
  }}>
    <div><strong>1 source → {count} {stamped ? 'stamped copies' : 'derived panels'}</strong>
      <button type="button" onClick={() => move(-1)}>Prev</button>
      <button type="button" onClick={() => move(1)}>Next</button>
    </div>
    <div ref={row}>{matches.map((m, i) => {
      const plan = m.align && buildTransformPlan(m.align)
      const summary = plan && summarizeAlignment(plan).split(', ').filter(part => part !== 'aligned').slice(0, 2).join(', ')
      return <button type="button" key={i} aria-pressed={active === i} onClick={() => select(i)}>
        {i + 1} · {m.panel_b_label}
        {plan && <small>{summary || 'aligned'}</small>}
      </button>
    })}</div>
  </div>
}

export function ImageComparator({ data }: { data: ImageCompareData }) {
  const [selected, select] = useState(0)
  const parsed = useMemo(() => parseImageCompare(data), [data])
  if (!parsed) return <SingleComparator data={{ ...data, channel_scores: undefined }} />
  const matches = normalizeDerivedMatches(parsed)
  const active = selected < matches.length ? selected : 0
  const match = matches[active]
  const map = parsed.context_markers
  return <>
    {map && <ContextMap map={map} active={active} select={select} />}
    {matches.length > 1 && <MatchPicker matches={matches} active={active} select={select} stamped={!!map} />}
    <SingleComparator key={active} data={{ ...data, ...match, align: match.align,
      metric: match.metric, panel_b_note: match.panel_b_note, channel_scores: match.channel_scores ?? data.channel_scores }} />
  </>
}
