import { memo, useState } from 'react'
import { ArrowUpRight, RotateCcw } from 'lucide-react'
import { usePlayback } from './usePlayback'
import { useRpc, type Methods } from '../../api'
import { ForesightLink } from '../ForesightLink'
import { Tag } from '../Tag'
import { label } from '../../common'
import type { ImageCompareData } from '../ImageComparator'
import { buildTransformPlan, parseImageCompareAlign, timelineDurationMs } from '../imageTransform'
import { Offsets } from './Offsets'
import { Staining } from './Staining'
import { PairedCrops } from './PairedCrops'

type DataScene = React.ComponentType<{ id: number; progress: number }>

export interface FeaturedSpec {
  id: number
  pmcid: string
  issue: string
  impact: 'changes_or_invalidates_outcome' | 'undermines_key_figure'
  title: string
  summary: string
  Scene: DataScene | 'pair'
}

export const features: FeaturedSpec[] = [
  {
    id: 9290,
    pmcid: 'PMID36813966',
    issue: 'vector_or_data_duplication',
    impact: 'changes_or_invalidates_outcome',
    title: 'Human stem-cell readings repeat across proteins and species',
    summary: 'Single-cell signalling values in Figure 1b and Extended Data Fig. 1a share identical 8-decimal endings across different proteins and between human and mouse cells, shifted by exact hundreds.',
    Scene: memo(Offsets),
  },
  {
    id: 4266,
    pmcid: 'PMC10724067',
    issue: 'synthetic_or_prng_data',
    impact: 'changes_or_invalidates_outcome',
    title: '2.79 million brain-aging values match one random seed',
    summary: 'Every cell-staining intensity reported across 15 postmortem human brains in Extended Data Fig. 2c — 2,794,379 readings in all — matches a single default random stream (seed 5489).',
    Scene: memo(Staining),
  },
  {
    id: 4943,
    pmcid: 'PMC4354030',
    issue: 'unexplained_image_duplication',
    impact: 'undermines_key_figure',
    title: 'A 45° turn, resize and tone match align two cell panels',
    summary: 'Figure 8a (PBS, γ-catenin) and Figure 7c (Gd@C82(OH)22, E-cadherin) assign different breast-cancer treatments and proteins, yet rotating 45°, resizing 0.89×, cropping and matching tone locks every cell in place.',
    Scene: 'pair',
  },
]

export type EligibleFeature = FeaturedSpec & {
  journal: string
  year: number | null
  pair?: ImageCompareData
  durationMs?: number
}

// Withdraw a curated illustration if its source record changes status.
export function resolveFeature(
  feature: FeaturedSpec,
  data?: Methods['findings.get'][1],
): EligibleFeature | null {
  if (!data) return null
  const { paper, finding } = data
  if (
    paper.pmcid !== feature.pmcid ||
    paper.is_retracted ||
    paper.has_correction ||
    paper.has_expression_of_concern ||
    finding.id !== feature.id ||
    finding.effective_verdict !== 'confirmed' ||
    !finding.cross_model_verified ||
    finding.issue_type !== feature.issue ||
    finding.conclusion_impact !== feature.impact ||
    !['critical', 'high'].includes(finding.effective_severity)
  ) return null
  if (feature.Scene === 'pair') {
    const pair = finding.image_compare
    const align = parseImageCompareAlign(pair?.align)
    const plan = align ? buildTransformPlan(align) : null
    const hasTransform = Boolean(
      plan?.steps.some(s => s.kind === 'flip' || s.kind === 'rotate' || s.kind === 'scale' || s.kind === 'color'),
    )
    if (!pair?.panel_a_url || !pair.panel_b_url || !plan || !hasTransform) return null
    return {
      ...feature,
      journal: paper.journal_canonical,
      year: paper.year,
      pair,
      durationMs: Math.max(6600, Math.round(timelineDurationMs(plan, 600))),
    }
  }
  return { ...feature, journal: paper.journal_canonical, year: paper.year }
}

function Sequence({ items, onImageError }: { items: EligibleFeature[]; onImageError: (id: number) => void }) {
  const { grid, progress, replay } = usePlayback(
    items.length,
    items.map(item => item.durationMs ?? 5400),
  )
  return (
    <section className="featured" aria-labelledby="featured-title">
      <div className="heading">
        <h2 id="featured-title">Featured findings</h2>
      </div>
      <div className="feature-grid" ref={grid}>
        {items.map(({ id, title, summary, journal, year, impact, Scene, pair }, i) => (
          <article key={id} onPointerEnter={e => {
            if (e.pointerType === 'mouse') replay(i)
          }} onFocus={() => replay(i)}>
            <div className="scene">
              {Scene === 'pair' && pair
                ? <PairedCrops id={id} pair={pair} progress={progress[i]} onError={() => onImageError(id)} />
                : Scene !== 'pair'
                  ? <Scene id={id} progress={progress[i]} />
                  : null}
              <div className="scene-progress" style={{ transform: 'scaleX(' + progress[i] + ')' }} />
              <button type="button" className="scene-replay" onClick={() => replay(i, true)}
                aria-label="Replay animation" title="Replay">
                <RotateCcw size={13} aria-hidden="true" />
              </button>
            </div>
            <div className="feature-source">
              <span>{journal}{year && ' · ' + year}</span>
              <Tag>{label(impact)}</Tag>
            </div>
            <h3>
              <ForesightLink to={'/finding/' + id}>
                {title} <ArrowUpRight size={19} aria-hidden="true" />
              </ForesightLink>
            </h3>
            <p>{summary}</p>
          </article>
        ))}
      </div>
    </section>
  )
}

export function FeaturedFindings() {
  const [failedImages, setFailedImages] = useState<number[]>([])
  const results = [
    useRpc('findings.get', { id: features[0].id }),
    useRpc('findings.get', { id: features[1].id }),
    useRpc('findings.get', { id: features[2].id }),
  ]
  if (results.some(result => result.isFetching)) {
    return (
      <section className="featured" aria-busy="true">
        <div className="heading"><h2>Featured findings</h2></div>
        <div className="feature-grid" aria-hidden="true">
          {features.map(({ id }) => (
            <article key={id}>
              <div className="scene skel aspect-[3/2]" />
              <div className="feature-source"><span className="skel skel-line-sm w-2/3 my-3" /></div>
              <div className="skel skel-title" />
              <div className="skel h-16" />
            </article>
          ))}
        </div>
      </section>
    )
  }
  const items = features.flatMap((feature, i) => {
    if (failedImages.includes(feature.id)) return []
    const item = resolveFeature(feature, results[i].data)
    return item ? [item] : []
  })
  const onImageError = (id: number) =>
    setFailedImages(prev => prev.includes(id) ? prev : [...prev, id])
  return items.length ? <Sequence items={items} onImageError={onImageError} /> : null
}
