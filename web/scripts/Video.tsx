import type { ComponentType } from 'react'
import type { Methods } from '../src/api'
import { label } from '../src/labels'
import { cleanMarkup } from '../src/common'
import { Mark } from '../src/components/Mark'
import { Tag } from '../src/components/Tag'
import { catalog } from '../src/components/featured/ListScene'
import { Averages } from '../src/components/featured/Averages'
import { Formula } from '../src/components/featured/Formula'
import { Midpoint } from '../src/components/featured/Midpoint'
import { PairedCrops } from '../src/components/featured/PairedCrops'
import { Seed } from '../src/components/featured/Seed'
import { Streams } from '../src/components/featured/Streams'

type Source = Methods['findings.get'][1]
type Clip = {
  id: number
  pmcid: string
  slug: string
  headline: string
  takeaway: string
  auto?: true
  correction?: string
  Scene: ComponentType<{ id: number; progress: number }> | 'pair'
}

export const clips: Clip[] = [
  {
    id: 3761, pmcid: 'PMC10067939', slug: '01-midpoint', Scene: Midpoint,
    headline: 'The fourth reading is an average',
    takeaway: 'Counting it takes one p-value from 0.064 to 0.032. Seven comparisons cross 0.05 in our reanalysis.',
  },
  {
    id: 1043, pmcid: 'PMC12350153', slug: '02-mouse-fibers', Scene: Formula,
    headline: 'Two age groups. One formula.',
    takeaway: 'A two-step calculation on older mice’s data reproduces all 6,396 fiber sizes and 2,144 blanks for younger mice.',
  },
  {
    id: 3944, pmcid: 'PMC11775347', slug: '03-seed-42', Scene: Seed,
    headline: '100 hours of ammonia readings',
    takeaway: 'One Python seed reproduces all 100 reported yields in order, down to the last reported decimal.',
  },
  {
    id: 3968, pmcid: 'PMC10778290', slug: '04-different-colors', Scene: 'pair',
    headline: 'Different colors. Same pattern.',
    takeaway: 'The labels say the cells grew in different media. Despite the color shift, 134 features match.',
  },
  {
    id: 3462, pmcid: 'PMC11286534', slug: '05-third-column', Scene: Averages,
    headline: '500 rows. Always halfway.',
    takeaway: 'Counting the average as a third reading cuts the standard error from 5,220 to 3,014 in this row.',
    correction: 'Correction covers Fig. 1f',
  },
  {
    id: 3855, pmcid: 'PMC10915158', slug: '06-neurons', Scene: Streams,
    headline: '394 readings. Five decimals.',
    takeaway: 'Rescale one random sequence by column and it matches all 394 neuron readings across five panels.',
  },
]

type Evidence = {
  reader_brief?: { plain_summary?: string; correction_note?: string; correction_status?: string }
}

function shorten(text: string, limit: number) {
  const clean = text.trim().replace(/\s+/g, ' ')
  if (clean.length <= limit) return clean
  const cut = clean.slice(0, limit - 1)
  return (cut.replace(/\s+\S*$/, '') || cut) + '…'
}

export function buildAutoClip(source: Source): Clip {
  const { finding, paper } = source
  const { id } = finding
  const entry = catalog[id]
  if (!entry) throw new Error('Unregistered finding ' + id)
  if (entry[0] !== paper.pmcid) throw new Error('Recheck registered paper for ' + id)
  const brief = (finding.evidence_json as Evidence | null)?.reader_brief
  // The live detail endpoint currently provides lay_summary.
  const { lay_what_was_found } = finding as Source['finding'] & { lay_what_was_found?: string }
  const headline = finding.lay_title?.trim() || finding.title
  const takeaway = brief?.plain_summary?.trim() || lay_what_was_found?.trim() ||
    finding.lay_summary?.trim() || finding.summary
  if (!headline?.trim() || !takeaway?.trim()) throw new Error('Missing copy for ' + id)
  const clip: Clip = {
    id, pmcid: paper.pmcid, Scene: entry[1], slug: 'finding-' + id, auto: true,
    headline: shorten(headline, 82),
    takeaway: shorten(takeaway, 165),
    correction: paper.has_correction
      ? shorten(brief?.correction_note?.trim() || 'Correction covers separate issue', 64)
      : undefined,
  }
  validate(clip, source)
  return clip
}

export function validate(clip: Clip, { finding: f, paper }: Source) {
  const evidence = f.evidence_json as Evidence | null
  if (clip.id !== f.id || clip.pmcid !== paper.pmcid || f.paper_id !== paper.pmcid ||
      f.effective_verdict !== 'confirmed' || !f.cross_model_verified ||
      (clip.Scene === 'pair' && (!f.image_compare?.panel_a_url || !f.image_compare.panel_b_url)) ||
      paper.is_retracted || paper.has_expression_of_concern ||
      !paper.title || !paper.year || !f.conclusion_impact || !f.effective_severity ||
      !!paper.has_correction !== !!clip.correction ||
      (paper.has_correction && evidence?.reader_brief?.correction_status !== 'separate_issue')) {
    throw new Error('Recheck finding and publication status for ' + clip.id)
  }
}

export function Frame({ clip, source, progress }: { clip: Clip; source: Source; progress: number }) {
  const { Scene, id } = clip
  if (Scene === 'pair') {
    const pair = source.finding.image_compare
    if (!pair) throw new Error('Missing comparison for ' + id)
    return <PairedCrops id={id} progress={progress} pair={pair} onError={() => {}} svgOnly />
  }
  return <Scene id={id} progress={progress} />
}

export function Layout({ clip, source, mode, link }: {
  clip: Clip
  source: Source
  mode: 'isolated' | 'integrated'
  link: string
}) {
  if (mode === 'integrated') return <main />
  const { finding, paper } = source
  const journal = paper.journal_canonical || paper.journal_raw
  if (!journal) throw new Error('Missing journal for ' + clip.id)
  return (
    <article className={clip.auto ? 'auto' : undefined}>
      <header>
        <strong><Mark />Audit Science</strong>
        <Tag className="severity">{label(finding.effective_severity)}</Tag>
        <Tag>{label(finding.conclusion_impact)}</Tag>
      </header>
      <h1>{clip.headline}</h1>
      <main />
      <p>{clip.takeaway}</p>
      <footer>
        <div>
          <b>{journal === 'Nat Commun' ? 'Nature Communications' : journal} · {paper.year}</b>
          <span>{link}</span>
        </div>
        <cite>{cleanMarkup(paper.title)}</cite>
        {clip.correction && <small>{clip.correction}</small>}
      </footer>
    </article>
  )
}
