import { memo } from 'react'
import { ArrowUpRight, RotateCcw } from 'lucide-react'
import { usePlayback } from './usePlayback'
import { useRpc } from '../../api'
import { ForesightLink } from '../ForesightLink'
import { Tag } from '../Tag'
import { label } from '../../common'
import { Streams } from './Streams'
import { Midpoint } from './Midpoint'
import { Formula } from './Formula'

const outcome = 'changes_or_invalidates_outcome'
const features = [
  {
    id: 3761,
    pmcid: 'PMC10067939',
    issue: 'vector_or_data_duplication',
    title: 'The fourth reading is the average of two others',
    summary: 'In all 70 treated groups, reading 4 is the average of 2 and 3. Counting it changes seven results from non-significant to significant in our reanalysis.',
    Scene: memo(Midpoint),
  },
  {
    id: 1043,
    pmcid: 'PMC12350153',
    issue: 'synthetic_or_prng_data',
    title: 'A formula recreates 6,396 muscle fiber sizes',
    summary: 'A two-step calculation using data from aged mice reproduces every fiber size and all 2,144 blank cells in a separate experiment on younger mice.',
    Scene: memo(Formula),
  },
  {
    id: 3855,
    issue: 'synthetic_or_prng_data',
    pmcid: 'PMC10915158',
    title: '394 neuron readings match to five decimals',
    summary: 'Rescaling one random sequence reproduces 33 columns across five panels. Those readings underpin the study’s estimates of how reliably neurons responded to ultrasound.',
    Scene: memo(Streams),
  },
]

type Feature = (typeof features)[number] & { journal: string; year: number | null }
function Sequence({ items }: { items: Feature[] }) {
  const { grid, progress, replay } = usePlayback(items.length)
  return (
    <section className="featured" aria-labelledby="featured-title">
      <div className="heading">
        <h2 id="featured-title">Featured findings</h2>
      </div>
      <div className="feature-grid" ref={grid}>
        {items.map(({ id, title, summary, journal, year, Scene }, i) => (
          <article key={id} onPointerEnter={e => {
            if (e.pointerType === 'mouse') replay(i)
          }} onFocus={() => replay(i)}>
            <div className="scene">
              <Scene id={id} progress={progress[i]} />
              <div className="scene-progress" style={{ transform: 'scaleX(' + progress[i] + ')' }} />
              <button type="button" className="scene-replay" onClick={() => replay(i, true)}
                aria-label="Replay animation" title="Replay">
                <RotateCcw size={13} aria-hidden="true" />
              </button>
            </div>
            <div className="feature-source">
              <span>{journal}{year && ' · ' + year}</span>
              <Tag>{label(outcome)}</Tag>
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
  // Withdraw a curated illustration if its source record changes status.
  const items = features.flatMap((feature, i) => {
    const data = results[i].data
    if (!data) return []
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
      finding.conclusion_impact !== outcome ||
      !['critical', 'high'].includes(finding.effective_severity)
    ) return []
    return [{ ...feature, journal: paper.journal_canonical, year: paper.year }]
  })
  return items.length ? <Sequence items={items} /> : null
}
