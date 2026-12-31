import { useEffect, useState } from 'react'
import { scrollToFindings, useReducedMotion } from './motion'
import { ArrowLeft, ArrowRight, ChevronDown, Search, X } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'
import { FeedSkeleton } from './components/Skeletons'
import { ForesightLink } from './components/ForesightLink'
import { RandomFindingButton } from './components/RandomFindingButton'
import { RecentlyVerified } from './components/RecentlyVerified'
import { HeroShowcase } from './components/featured/HeroShowcase'
import { useRpc, type Overview, type Result, type Filters } from './api'
import { number, label, Status, Card } from './common'
import { recordLastFeedUrl } from './history'

function AuditTotals({ overview }: { overview?: Overview }) {
  const reduced = useReducedMotion()
  const [progress, setProgress] = useState(0)
  const ready = Boolean(overview)
  useEffect(() => {
    if (!ready) return
    if (reduced) {
      setProgress(1)
      return
    }
    const start = performance.now()
    let frame: number
    function advance(now: number) {
      const t = Math.min(1, Math.max(0, now - start) / 1000)
      setProgress(1 - (1 - t) ** 3)
      if (t < 1) frame = requestAnimationFrame(advance)
    }
    frame = requestAnimationFrame(advance)
    return () => cancelAnimationFrame(frame)
  }, [ready, reduced])

  function count(value?: number) {
    if (value === undefined) return <strong>—</strong>
    return (
      <strong>
        <span aria-hidden="true">{number(Math.round(value * (reduced ? 1 : progress)))}</span>
        <span className="sr-only">{number(value)}</span>
      </strong>
    )
  }

  return (
    <div className="hero-totals">
      <div>
        {count(overview?.total_papers)}
        <span>Papers audited</span>
      </div>
      <ForesightLink to="/#findings">
        {count(overview?.confirmed_findings)}
        <span>Verified findings</span>
      </ForesightLink>
    </div>
  )
}

function Hero({ overview }: { overview?: Overview }) {
  return (
    <section className="hero">
      <div className="hero-copy">
        <h1>Automated forensics for the scientific record.</h1>
        <p>
          We independently recheck the images, raw spreadsheets, and statistics behind published
          research.
        </p>
        <AuditTotals overview={overview} />
      </div>
      <HeroShowcase />
    </section>
  )
}

function Feed({ overview }: { overview?: Overview }) {
  const [params, setParams] = useSearchParams()
  const get = (key: string) => params.get(key) || ''
  const on = (key: string) => get(key) === '1'
  const array = (key: string) => (get(key) ? [get(key)] : undefined)
  const qParam = get('q')
  const [searchInput, setSearchInput] = useState(qParam)
  useEffect(() => {
    setSearchInput(qParam)
  }, [qParam])
  useEffect(() => {
    recordLastFeedUrl(params.toString())
  }, [params])
  useEffect(() => {
    const trimmed = searchInput.trim()
    if (trimmed === qParam) return
    if (trimmed.length > 0 && trimmed.length < 3) return
    const timer = window.setTimeout(() => {
      const next = new URLSearchParams(params)
      next.delete('page')
      if (trimmed) {
        next.set('q', trimmed)
      } else {
        next.delete('q')
        if (next.get('sort') === 'relevance') next.delete('sort')
      }
      setParams(next, { replace: true })
    }, 400)
    return () => window.clearTimeout(timer)
  }, [searchInput, qParam, params, setParams])

  const sort = get('sort')
  const issue = get('issue') === 'legacy_cell_line' ? '' : get('issue')
  const effectiveSort: Filters['sort'] =
    sort === 'featured' ||
    sort === 'newest' ||
    sort === 'citations' ||
    sort === 'real_world_impact' ||
    sort === 'impact'
      ? sort
      : sort === 'relevance' || qParam
        ? 'relevance'
        : 'featured'

  const request: Filters = {
    page: Math.max(1, Math.min(1e7, parseInt(get('page'), 10) || 1)),
    q: qParam,
    sort: effectiveSort,
    exclude_legacy_cell_lines: true,
    impact_grades: on('impact') ? ['S', 'A'] : undefined,
    only_with_visuals: on('visuals'),
    only_outcome_changing: on('outcome'),
    venue_tiers: on('flagship') ? ['flagship'] : undefined,
    min_citations: on('cited') ? 200 : undefined,
    fields: array('field'),
    journals: array('journal'),
    issue_types: issue ? [issue] : undefined,
  }
  const { data, error, isFetching } = useRpc('findings.list', request, { keepPreviousData: true })

  const change = (key: string, value: string) => {
    const next = new URLSearchParams(params)
    next.delete('page')
    if (value) next.set(key, value)
    else next.delete(key)
    if (key === 'q' && !value && next.get('sort') === 'relevance') {
      next.delete('sort')
    }
    setParams(next)
    if (key === 'page') scrollToFindings()
  }

  const activeFilters: { key: string; text: string }[] = []
  if (get('field')) activeFilters.push({ key: 'field', text: `Field: ${get('field')}` })
  if (get('journal')) activeFilters.push({ key: 'journal', text: `Journal: ${get('journal')}` })
  if (issue) activeFilters.push({ key: 'issue', text: label(issue) })
  if (on('outcome')) activeFilters.push({ key: 'outcome', text: 'Outcome-changing' })
  if (on('impact')) activeFilters.push({ key: 'impact', text: 'Grade S or A' })
  if (on('visuals')) activeFilters.push({ key: 'visuals', text: 'Has proof image' })
  if (on('flagship')) activeFilters.push({ key: 'flagship', text: 'Flagship venues' })
  if (on('cited')) activeFilters.push({ key: 'cited', text: '≥200 citations' })
  const hasSecondaryFilters = activeFilters.length > 0

  const start = data && data.total ? (data.page - 1) * data.page_size + 1 : 0
  const first = data ? Math.max(1, Math.min(data.page - 2, data.total_pages - 4)) : 1

  const showAllRecent = () => {
    const next = new URLSearchParams()
    next.set('sort', 'newest')
    setParams(next)
    scrollToFindings()
  }

  return (
    <>
      <RecentlyVerified items={overview?.recent_findings} onSeeAll={showAllRecent} />
      <section id="findings">
        <div className="heading">
          <h2>Findings</h2>
          <RandomFindingButton labelText="See a random finding" className="fd-action-btn" />
        </div>

        <div className="feed-toolbar">
          <form
            className="search"
            onSubmit={(e) => {
              e.preventDefault()
              change('q', searchInput.trim())
            }}
          >
            <Search size={18} aria-hidden="true" />
            <input
              type="search"
              aria-label="Search findings"
              placeholder="Search findings, authors, journals, DOIs, or publicationDate<2016"
              name="q"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
            />
            {searchInput && (
              <button
                type="button"
                className="search-clear"
                aria-label="Clear search"
                onClick={() => {
                  setSearchInput('')
                  if (qParam) change('q', '')
                }}
              >
                <X size={15} />
              </button>
            )}
            <button type="submit">Search</button>
          </form>

          <label className="select feed-sort">
            <span className="feed-sort-label">Sort</span>
            <select
              aria-label="Sort findings"
              value={request.sort}
              onChange={(e) => change('sort', e.target.value === 'featured' ? '' : e.target.value)}
            >
              {qParam && <option value="relevance">Most relevant</option>}
              <option value="featured">Featured</option>
              <option value="impact">Most significant</option>
              <option value="newest">Newest</option>
              <option value="citations">Most cited</option>
              <option value="real_world_impact">Paper influence</option>
            </select>
            <ChevronDown size={15} />
          </label>
        </div>

        {hasSecondaryFilters && (
          <div className="active-filters">
            {activeFilters.map(({ key, text }) => (
              <button key={key} type="button" className="active-filter-chip" onClick={() => change(key, '')}>
                {text} <X size={13} aria-hidden="true" />
              </button>
            ))}
            <button type="button" className="reset" onClick={() => setParams(qParam ? { q: qParam } : {})}>
              Clear filters
            </button>
          </div>
        )}

        <div className="results">
          <span aria-live="polite">
            {data?.items.length ? (
              'Showing ' +
              number(start) +
              '–' +
              number(start + data.items.length - 1) +
              ' of ' +
              number(data.total) +
              (on('outcome') ? ' papers with outcome-changing findings' : ' papers with findings')
            ) : data ? (
              'No results'
            ) : (
              <span className="skel skel-line-sm inline-block align-middle" style={{ width: '180px' }} />
            )}
          </span>
        </div>

        {error ? (
          <Status error={error} />
        ) : !data ? (
          <FeedSkeleton count={6} />
        ) : (
          <div className={isFetching ? 'feed-updating' : undefined}>
            {data.items.length === 0 && (
              <div className="status">
                {qParam ? (
                  <>
                    No findings matched &ldquo;{qParam}&rdquo;
                    {hasSecondaryFilters ? ' with the current filters.' : '.'}{' '}
                    {hasSecondaryFilters && (
                      <>
                        <button
                          className="underline"
                          onClick={() => setParams({ q: qParam, sort: 'relevance' })}
                        >
                          Search all findings for &ldquo;{qParam}&rdquo;
                        </button>{' '}
                        or{' '}
                      </>
                    )}
                    <button
                      className="underline"
                      onClick={() => {
                        setSearchInput('')
                        setParams({})
                      }}
                    >
                      clear all filters
                    </button>
                    .
                  </>
                ) : (
                  <>
                    No findings on this page.{' '}
                    <button
                      className="underline"
                      onClick={() => {
                        setSearchInput('')
                        setParams({})
                      }}
                    >
                      Clear filters
                    </button>
                  </>
                )}
              </div>
            )}
            {data.items.map((f) => (
              <Card key={f.id} item={f} />
            ))}
            {data.total_pages > 1 && (
              <nav aria-label="Pages" className="pages">
                <button
                  aria-label="Previous page"
                  disabled={data.page <= 1}
                  onClick={() => change('page', String(data.page - 1))}
                >
                  <ArrowLeft /> <span>Previous</span>
                </button>
                {Array.from({ length: Math.min(5, data.total_pages) }, (_, i) => first + i).map((n) => (
                  <button
                    aria-current={n === data.page ? 'page' : undefined}
                    key={n}
                    onClick={() => change('page', String(n))}
                  >
                    {n}
                  </button>
                ))}
                <button
                  aria-label="Next page"
                  disabled={data.page >= data.total_pages}
                  onClick={() => change('page', String(data.page + 1))}
                >
                  <span>Next</span> <ArrowRight />
                </button>
              </nav>
            )}
          </div>
        )}
      </section>
    </>
  )
}

export function Home({ overview }: { overview: Result<Overview> }) {
  return (
    <>
      <Hero overview={overview.data} />
      {overview.error && <Status error={overview.error} />}
      <Feed overview={overview.data} />
    </>
  )
}
