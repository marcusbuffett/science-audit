import { Fragment, useMemo, useState } from 'react'
import { ArrowUpRight, ChevronDown, ChevronRight, Search, X } from 'lucide-react'
import { useRpc, type JournalScorecardRow, type ScorecardData } from './api'
import { Status, number } from './common'
import { ForesightLink } from './components/ForesightLink'
import {
  formatOe,
  formatPct,
  logScalePosition,
  oeTone,
  selectScorecardJournals,
} from './scorecardLogic'

const INITIAL_PAGE_SIZE = 15
const PAGE_STEP = 20

function NoticeInline({ row }: { row: JournalScorecardRow }) {
  if (row.any_notice_papers === 0) return null
  const bits: string[] = []
  if (row.retracted_papers > 0) bits.push(`${row.retracted_papers} retr.`)
  if (row.eoc_papers > 0) bits.push(`${row.eoc_papers} EoC`)
  if (row.corrected_papers > 0) bits.push(`${row.corrected_papers} corr.`)
  return <span className="sc-meta-notice">{bits.join(' · ')}</span>
}

function ExpandedJournalDetails({ row }: { row: JournalScorecardRow }) {
  const m = row.overall
  const modalities = [
    { name: 'Image forensics', data: row.image },
    { name: 'Source Data spreadsheets', data: row.source_data },
    { name: 'Text & statistics', data: row.text_stats },
  ]

  return (
    <div className="sc-row-drawer">
      <div className="sc-drawer-grid">
        <div>
          <h4>Rule-standardized confirmation by modality</h4>
          <div className="sc-drawer-list">
            {modalities.map(({ name, data }) => (
              <div key={name} className="sc-drawer-item">
                <div>
                  <strong>{name}</strong>
                  <span className="sc-muted">
                    {' '}
                    ·{' '}
                    {data.decided_hits > 0
                      ? `${number(data.decided_hits)} audited`
                      : 'no audited leads'}
                    {data.precision_pct != null &&
                      data.expected_precision_pct != null &&
                      ` · ${formatPct(data.precision_pct)} vs ${formatPct(data.expected_precision_pct)} exp.`}
                  </span>
                </div>
                <span className="sc-drawer-num">
                  {data.decided_hits > 0 ? (
                    <>
                      {number(data.confirmed_hits)} / {data.expected_hits.toFixed(1)}{' '}
                      <strong>({formatOe(data.observed_expected_ratio)})</strong>
                    </>
                  ) : (
                    '—'
                  )}
                </span>
              </div>
            ))}
          </div>
        </div>

        <div>
          <h4>Corpus access &amp; editorial record</h4>
          <div className="sc-drawer-list">
            <div className="sc-drawer-item">
              <span>Full Open Access</span>
              <span className="sc-drawer-num">{number(row.open_full_papers)}</span>
            </div>
            <div className="sc-drawer-item">
              <span>Manuscript / PDF-limited</span>
              <span className="sc-drawer-num">{number(row.manuscript_pdf_papers)}</span>
            </div>
            <div className="sc-drawer-item">
              <span>Source Data only</span>
              <span className="sc-drawer-num">
                {number(row.tables_only_papers)}
                {row.with_workbooks_papers > 0 &&
                  ` · ${number(row.with_workbooks_papers)} with workbooks`}
              </span>
            </div>
            <div className="sc-drawer-item">
              <span>Published notices</span>
              <span className="sc-drawer-num">
                {number(row.corrected_papers)} corr. · {number(row.eoc_papers)} EoC ·{' '}
                {number(row.retracted_papers)} retr.
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="sc-drawer-foot">
        <span className="sc-muted">
          95% Poisson CI:{' '}
          {m.oe_ci_low != null && m.oe_ci_high != null
            ? `${m.oe_ci_low.toFixed(2)}× – ${m.oe_ci_high.toFixed(2)}×`
            : '—'}
          {m.precision_pct != null &&
            m.expected_precision_pct != null &&
            ` · Confirmed ${formatPct(m.precision_pct)} of audited leads vs ${formatPct(m.expected_precision_pct)} expected across ${row.rules_audited} rules`}
          {row.random_decided_hits > 0 &&
            ` · Random calibration sample: ${number(row.random_confirmed_hits)} / ${number(row.random_decided_hits)}`}
          {m.low_sample && ' · Small audited sample (<25 leads or <3 expected).'}
          {row.targeted_confirmed_papers > 0 &&
            ` · ${number(row.targeted_confirmed_papers)} targeted co-author / pre-queue papers excluded.`}
        </span>
        {row.filter_journal && row.total_confirmed_papers > 0 && (
          <ForesightLink
            className="sc-cta-link"
            to={`/?journal=${encodeURIComponent(row.filter_journal)}#findings`}
          >
            Inspect findings in {row.journal}
            <ArrowUpRight size={15} aria-hidden="true" />
          </ForesightLink>
        )}
      </div>
    </div>
  )
}

function ScorecardView({ data }: { data: ScorecardData }) {
  const { journals } = data
  const [query, setQuery] = useState('')
  const [limit, setLimit] = useState(INITIAL_PAGE_SIZE)
  const [expanded, setExpanded] = useState<string | null>(null)

  const matched = useMemo(() => selectScorecardJournals(journals, query), [journals, query])
  const visible = matched.slice(0, limit)
  const remaining = matched.length - visible.length

  const baselineX = logScalePosition(1.0)
  const ticks = [0.25, 0.5, 1, 2, 4]

  return (
    <div className="scorecard tabular-nums">
      <section className="sc-hero">
        <span className="kicker">Journal Scorecard</span>
        <h1>How journals compare on the exact same detector checks</h1>
        <p className="lead">
          Each journal’s confirmed leads are compared against what we would expect given the exact
          detector rules audited on its papers. Controlling per rule removes distortions from
          Source Data mandates, open-access share, and Stage-2 queue backlog.
        </p>
      </section>

      <section className="sc-panel" aria-label="Rule-standardized confirmation ratio by journal">
        <div className="sc-panel-head">
          <div>
            <span className="kicker">Per-rule standardized comparison</span>
            <h2>Observed vs. expected confirmed leads</h2>
            <p className="sc-sub">
              When automated detectors flag a lead in a journal, how often does it confirm relative
              to the corpus average on those exact same rules? Bars show 95% Poisson confidence
              intervals around <strong>1.0×</strong> (corpus average). Click any journal to inspect
              modality details and notices.
            </p>
          </div>
          <div className="search sc-search">
            <Search size={16} aria-hidden="true" />
            <input
              type="search"
              aria-label="Filter journals"
              placeholder="Filter journals…"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value)
                setLimit(INITIAL_PAGE_SIZE)
              }}
            />
            {query && (
              <button
                type="button"
                className="search-clear"
                aria-label="Clear filter"
                onClick={() => {
                  setQuery('')
                  setLimit(INITIAL_PAGE_SIZE)
                }}
              >
                <X size={14} />
              </button>
            )}
          </div>
        </div>

        {visible.length === 0 ? (
          <p className="sc-empty">No journals matched “{query}”.</p>
        ) : (
          <div className="sc-chart">
            <div className="sc-chart-axis" aria-hidden="true">
              <div className="sc-chart-label-col">Journal</div>
              <div className="sc-chart-track-col">
                {ticks.map((t) => (
                  <span
                    key={t}
                    className={'sc-axis-tick' + (t === 1 ? ' is-ref' : '')}
                    style={{ left: `${logScalePosition(t)}%` }}
                  >
                    {t}×
                  </span>
                ))}
              </div>
              <div className="sc-chart-val-col">O/E · Obs / Exp</div>
            </div>

            <div className="sc-chart-rows">
              {visible.map((row) => {
                const m = row.overall
                const ratio = m.observed_expected_ratio ?? 0
                const tone = oeTone(m)
                const isOpen = expanded === row.journal
                const dotX = logScalePosition(ratio)
                const ciLowX = logScalePosition(m.oe_ci_low ?? ratio)
                const ciHighX = logScalePosition(m.oe_ci_high ?? ratio)
                return (
                  <Fragment key={row.journal}>
                    <button
                      type="button"
                      className={
                        'sc-chart-row' +
                        (m.low_sample ? ' is-low-cov' : '') +
                        (isOpen ? ' is-expanded' : '')
                      }
                      aria-expanded={isOpen}
                      onClick={() => setExpanded(isOpen ? null : row.journal)}
                      title={`${row.journal}: ${m.confirmed_hits} confirmed vs ${m.expected_hits.toFixed(1)} expected across ${m.decided_hits} audited leads (${formatOe(ratio)}, 95% CI ${m.oe_ci_low?.toFixed(2) ?? '—'}–${m.oe_ci_high?.toFixed(2) ?? '—'}×).`}
                    >
                      <span className="sc-chart-label-col">
                        <span className="sc-chart-journal-line">
                          {isOpen ? (
                            <ChevronDown size={14} className="sc-chevron" aria-hidden="true" />
                          ) : (
                            <ChevronRight size={14} className="sc-chevron" aria-hidden="true" />
                          )}
                          <span className="sc-chart-journal">{row.journal}</span>
                        </span>
                        <span className="sc-chart-meta">
                          {number(row.audited_papers)} audited · {formatPct(row.open_share_pct)}{' '}
                          open · {number(m.decided_hits)} leads across {row.rules_audited} rules
                          {m.low_sample && ' (small sample)'}
                          {row.any_notice_papers > 0 && (
                            <>
                              {' · '}
                              <NoticeInline row={row} />
                            </>
                          )}
                        </span>
                      </span>
                      <span className="sc-chart-track-col" aria-hidden="true">
                        <span className="sc-ref-line" style={{ left: `${baselineX}%` }} />
                        <span
                          className={`sc-ci-bar sc-tone-${tone}`}
                          style={{
                            left: `${ciLowX}%`,
                            width: `${Math.max(0.8, ciHighX - ciLowX)}%`,
                          }}
                        />
                        <span className={`sc-dot sc-tone-${tone}`} style={{ left: `${dotX}%` }} />
                      </span>
                      <span className="sc-chart-val-col">
                        <strong className={`sc-oe-text sc-tone-${tone}`}>
                          {formatOe(ratio)}
                        </strong>
                        <span className="sc-chart-subval">
                          {number(m.confirmed_hits)} / {m.expected_hits.toFixed(1)}
                        </span>
                      </span>
                    </button>
                    {isOpen && <ExpandedJournalDetails row={row} />}
                  </Fragment>
                )
              })}
            </div>
          </div>
        )}

        {remaining > 0 && (
          <div className="sc-more">
            <button type="button" onClick={() => setLimit((n) => n + PAGE_STEP)}>
              Load more ({number(Math.min(PAGE_STEP, remaining))} of {number(remaining)} remaining)
            </button>
          </div>
        )}
      </section>

      <section className="sc-method-note">
        <h3>How to read this scorecard</h3>
        <p>
          <strong>Exact per-rule standardization:</strong> For every active detector rule{' '}
          <code>s</code> (rules with at least 10 audited unbiased leads and at least 1 confirmation),
          we compute its corpus-wide confirmation rate{' '}
          <code>
            p&#772;<sub>s</sub>
          </code>
          . A journal’s expected confirmations are{' '}
          <code>
            E<sub>j</sub> = Σ<sub>s</sub> D<sub>j,s</sub> · p&#772;<sub>s</sub>
          </code>
          , where{' '}
          <code>
            D<sub>j,s</sub>
          </code>{' '}
          is the number of leads audited on rule <code>s</code> in that journal. Comparing observed
          confirmations against{' '}
          <code>
            E<sub>j</sub>
          </code>{' '}
          compares journals strictly on the same checks—eliminating bias from Excel Source Data
          mandates, open-access share, and unreviewed queue backlogs. Targeted co-author sweeps (
          <code>blast_radius_*</code>) are excluded.
        </p>
        <p>
          <strong>What it measures &amp; caveats:</strong> This ratio measures how often automated
          detector leads confirm once manually audited, relative to the corpus average on identical
          rules—not raw per-paper prevalence across unflagged papers. Within a single rule, priority
          triage may still review higher-scoring leads earlier; stratified uniform random sampling
          is tracked alongside routine audits to calibrate within-rule drift. Editorial notices are
          refreshed daily from Retraction Watch, OpenAlex, PubMed, and Crossref.
        </p>
      </section>
    </div>
  )
}

export function Scorecard() {
  const { data, error } = useRpc('analytics.scorecard', {})
  if (error) return <Status error={error} />
  if (!data) {
    return (
      <div className="scorecard py-10">
        <span className="kicker">Journal Scorecard</span>
        <h1>How journals compare on the exact same detector checks</h1>
        <Status />
      </div>
    )
  }
  return <ScorecardView data={data} />
}
