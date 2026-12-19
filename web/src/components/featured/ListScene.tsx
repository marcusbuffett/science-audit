import { Finding4628 } from './Finding4628'
import { Finding4669 } from './Finding4669'
import { Finding4698 } from './Finding4698'
import { Finding4701 } from './Finding4701'
import { Finding4702 } from './Finding4702'
import { Finding4740 } from './Finding4740'
import { Finding4751 } from './Finding4751'
import { Offsets, offsetsCatalog } from './Offsets'
import { Gut } from './Gut'
import { Tumors } from './Tumors'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Play, RotateCcw } from 'lucide-react'
import type { Item } from '../../api'
import { ForesightLink } from '../ForesightLink'
import { useReducedMotion } from '../../motion'
import { usePlayback } from './usePlayback'
import { Seed } from './Seed'
import { Formula } from './Formula'
import { Curves } from './Curves'
import { Series, seriesCatalog } from './Series'
import { Streams, streamsCatalog } from './Streams'
import { Staining } from './Staining'
import { Fixations } from './Fixations'
import { Midpoint } from './Midpoint'
import { Averages, averagesCatalog } from './Averages'
import { Survival } from './Survival'
import { PairedCrops, pairedCropsCatalog } from './PairedCrops'
import { buildTransformPlan, parseImageCompareAlign } from '../imageTransform'
import { DynamicExplainer, parseExplainerSpec } from './DynamicExplainer'
import type { DynamicExplainerSpec } from './DynamicExplainer'

// Pin curated demonstrations to the source finding and paper, never to rank.
type Scene = (props: { id: number; progress: number }) => React.ReactNode
type Entry = [string, Scene | 'pair']
export const bespokeCatalog: Record<number, Entry> = {
  2233: ['PMC6318225', Survival],
  3340: ['PMC6675628', Tumors],
  4042: ['PMC12095463', Fixations],
  3761: ['PMC10067939', Midpoint],
  3944: ['PMC11775347', Seed],
  4266: ['PMC10724067', Staining],
  3268: ['PMC6327034', Gut],
  1043: ['PMC12350153', Formula],
  3477: ['PMC11153544', Curves],
  4628: ['PMC12904247', Finding4628],
  4701: ['PMC6941981', Finding4701],
  4702: ['PMC10696095', Finding4702],
  4698: ['PMC8991263', Finding4698],
  4669: ['PMC12647648', Finding4669],
  4740: ['PMC12612160', Finding4740],
  4751: ['PMID30305731', Finding4751],
}

export const catalog = { ...bespokeCatalog }
function register(papers: Record<number, string>, scene: Entry[1]) {
  for (const [key, pmcid] of Object.entries(papers)) {
    const id = Number(key)
    if (catalog[id]) throw new Error('Duplicate scene for finding ' + id)
    catalog[id] = [pmcid, scene]
  }
}
register(averagesCatalog, Averages)
register(seriesCatalog, Series)
register(streamsCatalog, Streams)
register(pairedCropsCatalog, 'pair')
register(offsetsCatalog, Offsets)

export const catalogFindingIds = new Set<number>(Object.keys(catalog).map(Number))

export type ScenePlan =
  | { source: 'catalog'; scene: Scene | 'pair' }
  | { source: 'spec'; spec: DynamicExplainerSpec }
  | { source: 'crops' }

// Hand-built scenes win. Only findings without one fall through to database specs,
// then to the crops themselves. Returns null when the plain fallback should show.
export function planScene(item: Item): ScenePlan | null {
  if (item.effective_verdict !== 'confirmed' || item.is_retracted || item.has_expression_of_concern ||
      (item.has_correction && item.correction_status !== 'separate_issue')) return null
  const pair = item.image_compare
  const hasCrops = Boolean(pair?.panel_a_url && pair.panel_b_url)
  const entry = catalog[item.id]
  if (entry) {
    return entry[0] === item.paper_id && (entry[1] !== 'pair' || hasCrops) ? { source: 'catalog', scene: entry[1] } : null
  }
  const spec = parseExplainerSpec(item.explainer_spec)
  if (spec) return spec.kind !== 'paired_crops' || hasCrops ? { source: 'spec', spec } : null
  // Newly cropped image findings animate without a spec: the crops carry their own labels.
  return hasCrops && pair!.panel_a_label && pair!.panel_b_label ? { source: 'crops' } : null
}

export function isImagePlan(plan: ScenePlan): boolean {
  return plan.source === 'crops' ||
    (plan.source === 'spec' && plan.spec.kind === 'paired_crops') ||
    (plan.source === 'catalog' && plan.scene === 'pair')
}

export function renderScenePlan(
  plan: ScenePlan,
  item: Item,
  progress: number,
  onError: () => void,
): React.ReactNode {
  const pair = item.image_compare!
  if (plan.source === 'spec') {
    return <DynamicExplainer spec={plan.spec} item={item} progress={progress} onError={onError} />
  }
  if (plan.source === 'crops') {
    return (
      <PairedCrops
        id={item.id}
        pair={pair}
        progress={progress}
        onError={onError}
        labelA={shortLabel(pair.panel_a_label)}
        labelB={shortLabel(pair.panel_b_label)}
      />
    )
  }
  const Scene = plan.scene
  return Scene === 'pair'
    ? <PairedCrops id={item.id} pair={pair} progress={progress} onError={onError} />
    : <Scene id={item.id} progress={progress} />
}

export function ListScene({ item, fallback }: { item: Item; fallback: React.ReactNode }) {
  const [failed, setFailed] = useState(false)
  const plan = failed ? null : planScene(item)
  if (!plan) return fallback
  const onError = () => setFailed(true)
  const pair = item.image_compare!
  if (isImagePlan(plan)) {
    return <ImageStepPlayer item={item} plan={plan} pair={pair} onError={onError} />
  }
  return (
    <Player item={item}>
      {progress => renderScenePlan(plan, item, progress, onError)}
    </Player>
  )
}

// Panel titles are centred over 160 units at 14px.
const shortLabel = (label: string) => label.length > 18 ? label.slice(0, 17).trimEnd() + '…' : label

function ImageStepPlayer({
  item, plan, pair, onError,
}: {
  item: Item
  plan: ScenePlan
  pair: NonNullable<Item['image_compare']>
  onError: () => void
}) {
  const reduced = useReducedMotion()
  const align = pair.align
  const steps = useMemo(() => {
    const parsed = parseImageCompareAlign(align)
    const plan = parsed ? buildTransformPlan(parsed) : null
    return plan && plan.steps.length > 1 ? plan.steps : null
  }, [align])
  const lastStep = steps ? steps.length - 1 : 0

  const [targetStep, setTargetStep] = useState(0)
  const [displayPos, setDisplayPos] = useState(0)
  const [stepping, setStepping] = useState(false)
  const [compareMode, setCompareMode] = useState<'split' | 'fade'>('split')
  const [compareSplit, setCompareSplit] = useState(0.5)
  const [legacyFade, setLegacyFade] = useState(false)
  const posRef = useRef(0)

  // Smoothly ease displayPos toward targetStep whenever the user clicks a step pill.
  useEffect(() => {
    if (!steps) return
    if (reduced) {
      posRef.current = targetStep
      setDisplayPos(targetStep)
      return
    }
    const from = posRef.current
    if (Math.abs(from - targetStep) < 0.001) return
    const dist = Math.abs(targetStep - from)
    const duration = Math.min(900, Math.max(320, dist * 380))
    const start = performance.now()
    let frame = 0
    function tick(now: number) {
      const raw = Math.min(1, Math.max(0, (now - start) / duration))
      const eased = raw * raw * (3 - 2 * raw)
      const next = from + (targetStep - from) * eased
      posRef.current = next
      setDisplayPos(next)
      if (raw < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [targetStep, reduced, steps])

  // Optional click-triggered sequential walkthrough (never auto-plays on scroll).
  useEffect(() => {
    if (!stepping || !steps) return
    if (targetStep >= lastStep) {
      setStepping(false)
      return
    }
    const timer = window.setTimeout(() => {
      setTargetStep(s => Math.min(lastStep, s + 1))
    }, reduced ? 450 : 950)
    return () => window.clearTimeout(timer)
  }, [stepping, targetStep, lastStep, reduced, steps])

  const spec = plan.source === 'spec' && plan.spec.kind === 'paired_crops' ? plan.spec : null
  const labelA = spec ? spec.labelA : plan.source === 'crops' ? shortLabel(pair.panel_a_label) : undefined
  const labelB = spec ? spec.labelB : plan.source === 'crops' ? shortLabel(pair.panel_b_label) : undefined
  const alignedFade = spec ? spec.alignedFade : undefined
  const hasLegacyFade = !steps && Boolean(alignedFade || pair.overlay_aligned)
  const onCompare = Boolean(steps && steps[targetStep]?.kind === 'compare')

  function startWalkthrough() {
    if (!steps) return
    posRef.current = 0
    setDisplayPos(0)
    setTargetStep(0)
    setStepping(true)
    window.setTimeout(() => setTargetStep(1), 60)
  }

  return (
    <div className="record-media">
      <ForesightLink className={'scene' + (steps || hasLegacyFade ? ' scene-with-controls' : '')}
        to={'/finding/' + item.id}>
        <PairedCrops
          id={item.id}
          pair={pair}
          progress={hasLegacyFade ? (legacyFade ? 0.52 : 0) : 0}
          onError={onError}
          labelA={labelA}
          labelB={labelB}
          alignedFade={alignedFade}
          interactive={Boolean(steps)}
          stepIndex={displayPos}
          compareSplit={compareSplit}
          compareMode={compareMode}
        />
      </ForesightLink>
      {steps ? (
        <div className="scene-controls" role="group" aria-label="Image comparison steps">
          <div className="scene-steps-row">
            {steps.map((step, i) => (
              <button
                key={step.kind + '-' + i}
                type="button"
                aria-pressed={targetStep === i}
                className={'scene-step-btn' + (targetStep === i ? ' active' : '')}
                onClick={() => { setStepping(false); setTargetStep(i) }}
              >
                {step.label}
              </button>
            ))}
            <button
              type="button"
              className="scene-step-play"
              aria-label="Step through transformations"
              title="Step through transformations"
              onClick={startWalkthrough}
            >
              <Play size={11} aria-hidden="true" />
            </button>
          </div>
          {onCompare && (
            <div className="scene-compare-bar">
              <div className="scene-mode-tabs" role="group" aria-label="Compare mode">
                <button
                  type="button"
                  className={'scene-mode-btn' + (compareMode === 'split' ? ' active' : '')}
                  onClick={() => setCompareMode('split')}
                >
                  Split
                </button>
                <button
                  type="button"
                  className={'scene-mode-btn' + (compareMode === 'fade' ? ' active' : '')}
                  onClick={() => setCompareMode('fade')}
                >
                  Fade
                </button>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(compareSplit * 100)}
                aria-label={compareMode === 'split' ? 'Split wipe position' : 'Overlay opacity'}
                onChange={e => setCompareSplit(Number(e.target.value) / 100)}
              />
            </div>
          )}
        </div>
      ) : hasLegacyFade ? (
        <div className="scene-controls" role="group" aria-label="Image comparison view">
          <div className="scene-steps-row">
            <button type="button" className={'scene-step-btn' + (!legacyFade ? ' active' : '')}
              onClick={() => setLegacyFade(false)}>
              Side by side
            </button>
            <button type="button" className={'scene-step-btn' + (legacyFade ? ' active' : '')}
              onClick={() => setLegacyFade(true)}>
              Compare
            </button>
          </div>
        </div>
      ) : null}
    </div>
  )
}

function Player({ item, children }: { item: Item; children: (progress: number) => React.ReactNode }) {
  const { grid, progress, replay } = usePlayback(1)
  return (
    <div className="record-media" ref={grid}>
      <ForesightLink className="scene" to={'/finding/' + item.id}
        onPointerEnter={e => { if (e.pointerType === 'mouse') replay(0) }}
        onFocus={() => replay(0)}>
        {children(progress[0])}
      </ForesightLink>
      <button type="button" className="scene-replay"
        onClick={e => { e.preventDefault(); e.stopPropagation(); replay(0, true) }}
        aria-label="Replay animation" title="Replay">
        <RotateCcw size={13} aria-hidden="true" />
      </button>
    </div>
  )
}
