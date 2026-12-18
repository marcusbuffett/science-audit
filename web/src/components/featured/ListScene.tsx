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
import { useState } from 'react'
import type { Item } from '../../api'
import { ForesightLink } from '../ForesightLink'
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
  return (
    <Player item={item}>
      {progress => renderScenePlan(plan, item, progress, onError)}
    </Player>
  )
}

// Panel titles are centred over 160 units at 14px.
const shortLabel = (label: string) => label.length > 18 ? label.slice(0, 17).trimEnd() + '…' : label

function Player({ item, children }: { item: Item; children: (progress: number) => React.ReactNode }) {
  const { grid, progress, replay } = usePlayback(1)
  return (
    <div className="record-media" ref={grid}>
      <ForesightLink className="scene" to={'/finding/' + item.id}
        onPointerEnter={e => { if (e.pointerType === 'mouse') replay(0) }}
        onFocus={() => replay(0)}>
        {children(progress[0])}
      </ForesightLink>
    </div>
  )
}
