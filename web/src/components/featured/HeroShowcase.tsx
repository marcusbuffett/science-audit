import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { useRpc, type Methods } from '../../api'
import { cleanMarkup } from '../../common'
import { useReducedMotion } from '../../motion'
import { ForesightLink } from '../ForesightLink'
import { AlignedStage } from '../AlignedStage'
import type { ImageCompareData } from '../ImageComparator'
import {
  buildTransformPlan, computeFrame, parseImageCompareAlign, stageLayout, timelineDurationMs,
} from '../imageTransform'
import { HeroPrng } from './HeroPrng'
import { HeroSolarHours } from './HeroSolarHours'

type HeroDataScene = React.ComponentType<{ id?: number; progress: number }>

export interface HeroSlideSpec {
  id: number
  pmcid: string
  issue: string
  durationMs: number
  fallbackTitle: string
  fallbackJournal: string
  fallbackYear: number
  labels?: [string, string]
  Scene: HeroDataScene | 'aligned_pair'
}

export const HERO_FINDING_IDS = [9432, 9130, 11513] as const

export const heroSlides: HeroSlideSpec[] = [
  {
    id: 9432,
    pmcid: 'PMC6101000',
    issue: 'unexplained_image_duplication',
    durationMs: 13800,
    fallbackTitle: 'Mechanical regulation of stem-cell differentiation by the stretch-activated Piezo channel',
    fallbackJournal: 'Nature',
    fallbackYear: 2018,
    labels: ['Control', 'Piezo+'],
    Scene: 'aligned_pair',
  },
  {
    id: 9130,
    pmcid: 'PMID36352221',
    issue: 'vector_or_data_duplication',
    durationMs: 9600,
    fallbackTitle: 'Perovskite solar cells based on screen-printed thin films',
    fallbackJournal: 'Nature',
    fallbackYear: 2022,
    Scene: memo(HeroSolarHours),
  },
  {
    id: 11513,
    pmcid: 'PMC12745692',
    issue: 'synthetic_or_prng_data',
    durationMs: 11200,
    fallbackTitle: 'Warming substantially amplifies Antarctic coastal polynyas as key carbon sinks',
    fallbackJournal: 'PNAS',
    fallbackYear: 2025,
    Scene: memo(HeroPrng),
  },
]

export interface ResolvedHeroSlide extends HeroSlideSpec {
  paperTitle: string
  journal: string
  year: number | null
  pair?: ImageCompareData
}

function shortJournal(name: string): string {
  if (name === 'Proceedings of the National Academy of Sciences') return 'PNAS'
  if (name === 'Nature Communications') return 'Nat. Commun.'
  if (name === 'Communications Biology') return 'Commun. Biol.'
  return name
}

type EvidenceCheck = {
  reader_brief?: { correction_status?: string }
}

export function resolveHeroSlide(
  spec: HeroSlideSpec,
  data?: Methods['findings.get'][1],
): ResolvedHeroSlide | null {
  if (!data) {
    if (spec.Scene === 'aligned_pair') return null
    return {
      ...spec,
      paperTitle: spec.fallbackTitle,
      journal: spec.fallbackJournal,
      year: spec.fallbackYear,
    }
  }
  const { paper, finding } = data
  const corrStatus = (finding.evidence_json as EvidenceCheck | null)?.reader_brief?.correction_status
  if (
    paper.pmcid !== spec.pmcid ||
    paper.is_retracted ||
    paper.has_expression_of_concern ||
    (paper.has_correction && corrStatus !== 'separate_issue') ||
    finding.id !== spec.id ||
    finding.effective_verdict !== 'confirmed' ||
    !finding.cross_model_verified ||
    finding.issue_type !== spec.issue ||
    !['critical', 'high'].includes(finding.effective_severity)
  ) {
    return null
  }
  const paperTitle = cleanMarkup(paper.title || spec.fallbackTitle)
  const journal = shortJournal(paper.journal_canonical || spec.fallbackJournal)
  const year = paper.year ?? spec.fallbackYear

  if (spec.Scene === 'aligned_pair') {
    const pair = finding.image_compare
    const align = parseImageCompareAlign(pair?.align)
    const plan = align ? buildTransformPlan(align) : null
    if (!pair?.panel_a_url || !pair.panel_b_url || !plan || plan.steps.length < 2) return null
    return {
      ...spec,
      paperTitle,
      journal,
      year,
      pair,
      durationMs: Math.max(spec.durationMs, Math.round(timelineDurationMs(plan, 640)) + 2400),
    }
  }

  return { ...spec, paperTitle, journal, year }
}

const ease = (t: number) => {
  const c = Math.max(0, Math.min(1, t))
  return c * c * (3 - 2 * c)
}

function doubleWipeAt(u: number): number {
  if (u < 0.15) return 0.5 - 0.38 * ease(u / 0.15)
  if (u < 0.43) return 0.12 + 0.76 * ease((u - 0.15) / 0.28)
  if (u < 0.71) return 0.88 - 0.76 * ease((u - 0.43) / 0.28)
  if (u < 0.9) return 0.12 + 0.76 * ease((u - 0.71) / 0.19)
  return 0.88 - 0.38 * ease((u - 0.9) / 0.1)
}

function heroImageTimeline(stepCount: number, progress: number): { pos: number; wipe: number; inWipe: boolean } {
  const p = Math.max(0, Math.min(1, progress))
  const last = Math.max(1, stepCount - 1)
  const intro = 0.08
  const sweepStart = 0.68
  const sweepEnd = 0.94

  if (p <= intro) return { pos: 0, wipe: 0.5, inWipe: false }
  if (p >= sweepEnd) return { pos: last, wipe: 0.5, inWipe: true }
  if (p >= sweepStart) {
    return { pos: last, wipe: doubleWipeAt((p - sweepStart) / (sweepEnd - sweepStart)), inWipe: true }
  }

  const moveShare = 0.72
  const segLen = (sweepStart - intro) / last
  const elapsed = p - intro
  const idx = Math.min(last - 1, Math.floor(elapsed / segLen))
  const local = (elapsed - idx * segLen) / segLen
  const frac = ease(Math.min(1, local / moveShare))
  return { pos: idx + frac, wipe: 0.5, inWipe: false }
}

function HeroAlignedPair({
  pair,
  labels,
  progress,
  onError,
  onPauseChange,
}: {
  pair: ImageCompareData
  labels: [string, string]
  progress: number
  onError: () => void
  onPauseChange: (paused: boolean) => void
}) {
  const [hoverWipe, setHoverWipe] = useState<number | null>(null)
  const plan = useMemo(() => {
    const align = parseImageCompareAlign(pair.align)
    const built = align ? buildTransformPlan(align) : null
    return built && built.steps.length > 1 ? built : null
  }, [pair.align])

  if (!plan) return null

  const layout = stageLayout(360, 240, { top: 42, bottom: 14, side: 14, gap: 18 })
  const tl = heroImageTimeline(plan.steps.length, progress)
  const wipe = hoverWipe !== null && tl.inWipe ? hoverWipe : tl.wipe
  const frame = computeFrame(plan, tl.pos, layout, { wipe, mode: 'wipe' })
  const step = plan.steps[frame.activeIndex]

  const transformSteps = Math.max(1, plan.steps.length - 2)
  const leftLabel =
    step.kind === 'original'
      ? 'Published panels'
      : step.kind === 'compare'
        ? 'Compare'
        : step.kind === 'channels'
          ? 'Hide red channel'
          : step.label
  const rightLabel =
    step.kind === 'original'
      ? 'Shared region'
      : step.kind === 'compare'
        ? 'Hover to wipe'
        : `Step ${frame.activeIndex} of ${transformSteps}`

  const headerOverlay = (
    <g fontFamily='"IBM Plex Mono", monospace' fontSize="9.2">
      <text x="14" y="16" fontWeight="600" fill="#21172a">
        {leftLabel}
      </text>
      <text x="346" y="16" textAnchor="end" fill={step.kind === 'compare' ? '#007267' : '#b13216'}>
        {rightLabel}
      </text>
    </g>
  )

  return (
    <div
      className="hero-aligned-wrap"
      onPointerMove={e => {
        if (!tl.inWipe) return
        const r = e.currentTarget.getBoundingClientRect()
        const left = r.left + (frame.curtain.x / layout.width) * r.width
        const width = (frame.curtain.w / layout.width) * r.width
        if (width <= 0) return
        const rel = (e.clientX - left) / width
        if (rel >= -0.05 && rel <= 1.05) {
          setHoverWipe(Math.max(0.06, Math.min(0.94, rel)))
          onPauseChange(true)
        }
      }}
      onPointerLeave={() => {
        setHoverWipe(null)
        onPauseChange(false)
      }}
    >
      <AlignedStage
        panelAUrl={pair.panel_a_url}
        panelBUrl={pair.panel_b_url}
        plan={plan}
        frame={frame}
        layout={layout}
        labels={{ a: labels[0], b: labels[1] }}
        ariaLabel={`${labels[0]} and ${labels[1]}. ${step.detail}.`}
        onError={onError}
        overlay={headerOverlay}
      />
    </div>
  )
}

export function HeroShowcase() {
  const reduced = useReducedMotion()
  const [failedImages, setFailedImages] = useState<number[]>([])
  const [activeIndex, setActiveIndex] = useState(0)
  const [progress, setProgress] = useState(() => (reduced ? 1 : 0))
  const pausedRef = useRef(false)

  const results = [
    useRpc('findings.get', { id: heroSlides[0].id }),
    useRpc('findings.get', { id: heroSlides[1].id }),
    useRpc('findings.get', { id: heroSlides[2].id }),
  ]

  const waitingForPrimary =
    heroSlides[0].Scene === 'aligned_pair' &&
    !failedImages.includes(heroSlides[0].id) &&
    !results[0].data &&
    !results[0].error

  const slides = useMemo(() => {
    if (waitingForPrimary) return []
    return heroSlides.flatMap((spec, i) => {
      if (failedImages.includes(spec.id)) return []
      const resolved = resolveHeroSlide(spec, results[i].data)
      return resolved ? [resolved] : []
    })
  }, [waitingForPrimary, failedImages, results[0].data, results[1].data, results[2].data])

  const safeIndex = slides.length ? activeIndex % slides.length : 0
  const active = slides[safeIndex]

  useEffect(() => {
    for (const slide of slides) {
      if (!slide.pair) continue
      for (const url of [slide.pair.panel_a_url, slide.pair.panel_b_url]) {
        if (!url) continue
        const img = new Image()
        img.src = url
      }
    }
  }, [slides])

  useEffect(() => {
    if (reduced) {
      setProgress(1)
      return
    }
    if (!active) return
    let raf = 0
    let lastTs: number | null = null
    let cur = 0
    setProgress(0)

    const tick = (ts: number) => {
      if (lastTs === null) lastTs = ts
      const dt = Math.min(60, ts - lastTs)
      lastTs = ts

      if (!pausedRef.current) {
        cur += dt / active.durationMs
        if (cur >= 1) {
          setActiveIndex(prev => (prev + 1) % slides.length)
          return
        }
        setProgress(cur)
      }
      raf = requestAnimationFrame(tick)
    }

    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [active?.id, active?.durationMs, reduced, slides.length])

  const jumpTo = (i: number) => {
    pausedRef.current = false
    setActiveIndex(i)
    setProgress(reduced ? 1 : 0)
  }

  if (!active) {
    return (
      <div className="hero-plate" aria-busy="true">
        <div className="hero-plate-stage skel" />
        <div className="hero-plate-foot">
          <span className="skel skel-line-sm w-2/3" />
        </div>
      </div>
    )
  }

  const ActiveScene = active.Scene
  const isImage = ActiveScene === 'aligned_pair'

  return (
    <div className="hero-plate">
      <div className={`hero-plate-stage${isImage ? ' hero-plate-linen' : ''}`}>
        {isImage && active.pair ? (
          <HeroAlignedPair
            pair={active.pair}
            labels={active.labels ?? [active.pair.panel_a_label, active.pair.panel_b_label]}
            progress={progress}
            onError={() =>
              setFailedImages(prev => (prev.includes(active.id) ? prev : [...prev, active.id]))
            }
            onPauseChange={p => {
              pausedRef.current = p
            }}
          />
        ) : !isImage ? (
          <ActiveScene id={active.id} progress={progress} />
        ) : null}
      </div>

      <div className="hero-plate-foot">
        <ForesightLink className="hero-plate-link" to={'/finding/' + active.id}>
          <span className="hero-plate-title">{active.paperTitle}</span>
          <span className="hero-plate-journal">
            {' · '}
            {active.journal}
            {active.year ? `, ${active.year}` : ''}
          </span>
          <ArrowUpRight size={14} className="hero-plate-arrow" aria-hidden="true" />
        </ForesightLink>

        <div className="hero-plate-nav" role="tablist" aria-label="Featured verification examples">
          {slides.map((slide, i) => {
            const isActive = i === safeIndex
            return (
              <button
                key={slide.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`hero-plate-idx${isActive ? ' active' : ''}`}
                onClick={() => jumpTo(i)}
              >
                {String(i + 1).padStart(2, '0')}
                <span className="hero-plate-track" aria-hidden="true">
                  <span
                    className="hero-plate-fill"
                    style={{ width: isActive ? `${(progress * 100).toFixed(1)}%` : '0%' }}
                  />
                </span>
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}
