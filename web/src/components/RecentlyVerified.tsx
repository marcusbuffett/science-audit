import { useState } from 'react'
import { ArrowLeft, ArrowRight } from 'lucide-react'
import { ForesightLink } from './ForesightLink'
import { label, title } from '../common'
import type { Item } from '../api'

const PAGE_SIZE = 3

function shortIssue(issueType: string): string {
  switch (issueType) {
    case 'vector_or_data_duplication':
      return 'Data duplication'
    case 'unexplained_image_duplication':
      return 'Image duplication'
    case 'cross_paper_image_reuse':
      return 'Cross-paper image'
    case 'synthetic_or_prng_data':
      return 'Synthetic data'
    case 'impossible_statistics':
      return 'Impossible statistics'
    case 'miscalculation_or_reporting':
      return 'Reporting error'
    case 'wrong_target_reagent':
      return 'Wrong reagent'
    default:
      return label(issueType)
  }
}

export function formatRelativeDate(iso?: string | null, nowMs = Date.now()): string {
  if (!iso) return ''
  const parsed = Date.parse(iso)
  if (Number.isNaN(parsed)) return ''
  const now = new Date(nowMs)
  const then = new Date(parsed)
  const startOfNow = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const startOfThen = new Date(then.getFullYear(), then.getMonth(), then.getDate()).getTime()
  const diffDays = Math.max(0, Math.round((startOfNow - startOfThen) / 86_400_000))
  if (diffDays === 0) return 'Today'
  if (diffDays === 1) return 'Yesterday'
  if (diffDays < 14) return `${diffDays} days ago`
  return then.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}

export function RecentlyVerified({
  items,
  onSeeAll,
}: {
  items?: Item[]
  onSeeAll: () => void
}) {
  const [page, setPage] = useState(0)
  if (!items || items.length === 0) return null

  const totalPages = Math.max(1, Math.ceil(items.length / PAGE_SIZE))
  const safePage = Math.min(page, totalPages - 1)
  const visible = items.slice(safePage * PAGE_SIZE, safePage * PAGE_SIZE + PAGE_SIZE)

  return (
    <section className="recent-verified" aria-labelledby="recent-verified-title">
      <div className="recent-verified-head">
        <h2 id="recent-verified-title">Recently verified</h2>
        <div className="recent-verified-nav">
          {totalPages > 1 && (
            <>
              <button
                type="button"
                className="recent-arrow"
                aria-label="Previous recently verified findings"
                disabled={safePage <= 0}
                onClick={() => setPage(p => Math.max(0, p - 1))}
              >
                <ArrowLeft size={14} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="recent-arrow"
                aria-label="Next recently verified findings"
                disabled={safePage >= totalPages - 1}
                onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
              >
                <ArrowRight size={14} aria-hidden="true" />
              </button>
            </>
          )}
          <button type="button" className="recent-see-all" onClick={onSeeAll}>
            See all <ArrowRight size={14} aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="recent-verified-grid">
        {visible.map(item => (
          <article key={item.id} className="recent-verified-item">
            <div className="recent-verified-meta">
              <b>{shortIssue(item.issue_type)}</b>
              <span>{formatRelativeDate(item.created_at)}</span>
            </div>
            <h3>
              <ForesightLink to={'/finding/' + item.id}>{title(item)}</ForesightLink>
            </h3>
            <div className="recent-verified-venue">
              {item.journal_canonical || item.paper_id}
              {item.year ? ` · ${item.year}` : ''}
            </div>
          </article>
        ))}
      </div>
    </section>
  )
}
