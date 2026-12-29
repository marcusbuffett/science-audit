import { useEffect, useState } from 'react'
import { fetchPipeline, type PipelineStats, type Scanner } from './api'

const number = (value: number) => value.toLocaleString('en-US')
const percent = (value: number | null) => value == null ? '—' : value.toFixed(1) + '%'
const minutes = (value: number | null) => value == null ? '—' : value.toFixed(1) + ' min'

const columns = [
  ['total_hits', 'Total hits'], ['unique_papers', 'Papers'], ['unreviewed', 'Unreviewed'],
  ['promoted', 'Promoted'], ['dismissed', 'Dismissed'], ['promo_rate_pct', 'Promotion %'],
  ['fp_rate_pct', 'FP %'],
] as const
type Metric = typeof columns[number][0]

function PipelineStages({ data }: { data: PipelineStats }) {
  const { totals: q, verdicts: v, timings: t, scanners } = data
  const confirmed = v.breakdown.filter(row => row.effective_verdict === 'confirmed')
  const confirmedTotal = confirmed.reduce((n, row) => n + row.n, 0)
  const criticalTotal = confirmed.find(row => row.effective_severity === 'critical')?.n ?? 0
  const highTotal = confirmed.find(row => row.effective_severity === 'high')?.n ?? 0
  const flaggedTotal = data.queue_by_source.reduce((n, row) => n + row.flagged, 0)
  const flagPct = q.scanned_total ? (100 * flaggedTotal) / q.scanned_total : null
  const totalHits = scanners.reduce((n, row) => n + row.total_hits, 0)
  const promotedHits = scanners.reduce((n, row) => n + row.promoted, 0)
  const dismissedHits = scanners.reduce((n, row) => n + row.dismissed, 0)
  const decidedHits = promotedHits + dismissedHits
  const promoPct = decidedHits ? (100 * promotedHits) / decidedHits : null

  const stages = [
    {
      step: 'Stage 0',
      name: 'Harvest & Queue',
      actor: 'Corpus ingestion',
      summary:
        'Collects open-access PMC/NIHMS papers, publisher Source Data (Nature Portfolio), and replication archives into the candidate queue ranked by impact tier (S, A, B).',
      metric: `${number(q.total_candidates)} papers`,
      detail: `${number(q.pending_total)} pending · ${number(q.claimed_total)} active · ${number(q.failed_total)} failed`,
      timing: 'Continuous',
    },
    {
      step: 'Stage 1',
      name: 'Automated Batch Scan',
      actor: 'Deterministic Rust & Python scanners (Spot VM)',
      summary:
        'Runs rule-based detectors over XML tables, Excel/CSV Source Data (PRNGs, shifted clones, fractional carryover, formulas), PDF vectors, and microscopy images (SIFT + VLM pre-triage).',
      metric: `${number(q.scanned_total)} scanned`,
      detail: `${number(flaggedTotal)} flagged (${percent(flagPct)}) · ${number(totalHits)} raw leads`,
      timing: '~2.8 s rescan · ~10 s full',
    },
    {
      step: 'Stage 2',
      name: 'Primary Forensic Audit',
      actor: 'Primary auditor agent (Codex)',
      summary:
        'Downloads fresh PMC and publisher copies, checks SHA-256 hashes and editorial notices, verifies numbers or image crops against published figures, and filters false positives.',
      metric: `${number(decidedHits)} leads audited`,
      detail: `${number(promotedHits)} promoted (${percent(promoPct)}) · ${number(dismissedHits)} dismissed`,
      timing: '~50 s / lead · ~5 m / 6-hit wave',
    },
    {
      step: 'Stage 3',
      name: 'Adversarial Review',
      actor: 'Independent adversarial agent',
      summary:
        'A fresh adversarial agent re-downloads primary files, writes independent verification scripts from scratch, tests every benign explanation, and confirms, downgrades, or dismisses each finding.',
      metric: `${percent(v.s2_confirm_pct)} confirmed`,
      detail: `${number(v.s2_confirmed)} of ${number(v.s2_reviewed)} checked · ${number(v.under_review)} in review`,
      timing: `Median ${minutes(t.s1_to_s2_median_min)}`,
    },
    {
      step: 'Stage 4',
      name: 'Grading & Publication',
      actor: 'Impact grader & PubPeer check',
      summary:
        'Fetches live citation counts, assigns Impact Grade (S–D), checks PubPeer for prior discussion to mark novel discoveries, verifies database invariants, and publishes to the live feed.',
      metric: `${number(confirmedTotal)} published`,
      detail: `${number(criticalTotal)} critical · ${number(highTotal)} high`,
      timing: '~2 m / batch',
    },
  ]

  return (
    <section className="stages-section">
      <h2>How the pipeline works</h2>
      <p>
        Every finding moves through five stages—from automated screening across hundreds of thousands of
        papers to independent two-model verification before publication.
      </p>
      <ol className="stage-flow">
        {stages.map((s) => (
          <li key={s.step} className="stage-card">
            <div className="stage-head">
              <span className="stage-badge">{s.step}</span>
              <span className="stage-time">{s.timing}</span>
            </div>
            <h3>{s.name}</h3>
            <div className="stage-actor">{s.actor}</div>
            <p className="stage-desc">{s.summary}</p>
            <div className="stage-foot">
              <div className="stage-metric">{s.metric}</div>
              <div className="stage-detail">{s.detail}</div>
            </div>
          </li>
        ))}
      </ol>
    </section>
  )
}

function Scanners({ rows }: { rows: Scanner[] }) {
  const [version, setVersion] = useState('All')
  const [sort, setSort] = useState<{ key: Metric | 'version'; descending: boolean }>({
    key: 'version', descending: true,
  })
  const versions = Array.from(new Set(rows.map(row => row.version)))
  const visible = rows.filter(row => version === 'All' || row.version === version)
    .sort((a, b) => {
      if (sort.key === 'version') {
        const difference = Number(a.version.slice(1)) - Number(b.version.slice(1))
        return (sort.descending ? -difference : difference) || b.total_hits - a.total_hits
      }
      const x = a[sort.key], y = b[sort.key]
      if (x == null || y == null) return Number(x == null) - Number(y == null)
      return sort.descending ? y - x : x - y
    })
  return <section>
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2>Stage 1 → 2 · Automated scanner hits & audit precision</h2>
      <label>Version <select value={version} onChange={e => setVersion(e.target.value)}>
        {['All', ...versions].map(v => <option key={v}>{v}</option>)}
      </select></label>
    </div>
    <p>Each automated detector (Stage 1) emits leads into the audit queue. Promotion % and FP % measure outcomes from Primary Forensic Audits (Stage 2) on decided leads only; a dash means no leads have been audited yet.</p>
    <div className="overflow-auto max-h-[65vh]">
      <table>
        <thead className="sticky top-0 bg-(--paper)"><tr>
          <th aria-sort={sort.key !== 'version' ? 'none' : sort.descending ? 'descending' : 'ascending'}>
            <button onClick={() => setSort({ key: 'version', descending: sort.key !== 'version' || !sort.descending })}>
              Scanner rule{sort.key === 'version' && (sort.descending ? ' ↓' : ' ↑')}
            </button>
          </th>
          {columns.map(([key, label]) => <th key={key}
            aria-sort={sort.key !== key ? 'none' : sort.descending ? 'descending' : 'ascending'}>
            <button onClick={() => setSort({ key, descending: key !== sort.key || !sort.descending })}>
              {label}{sort.key === key && (sort.descending ? ' ↓' : ' ↑')}
            </button>
          </th>)}
        </tr></thead>
        <tbody>{visible.map(row => <tr key={row.scanner_name}>
          <td className="font-mono text-xs">{row.scanner_name}</td>
          {columns.map(([key]) => {
            const value = row[key]
            const rate = key === 'promo_rate_pct' || key === 'fp_rate_pct'
            return <td key={key}>{value == null ? '—' : rate ? <>
              {percent(value)}
              <progress aria-label={key === 'fp_rate_pct' ? 'False positives' : 'Promotions'}
                className={key === 'fp_rate_pct' ? 'fp' : ''} max="100" value={value} />
            </> : number(value)}</td>
          })}
        </tr>)}</tbody>
      </table>
    </div>
  </section>
}

function Dashboard({ data }: { data: PipelineStats }) {
  const { totals: q, verdicts: v, timings: t } = data
  const confirmed = v.breakdown.filter(row => row.effective_verdict === 'confirmed')
  const progress = q.grade_s_total ? 100 * q.grade_s_v9_done / q.grade_s_total : null
  return <>
    <PipelineStages data={data} />
    <dl className="grid gap-px bg-(--line) sm:grid-cols-2 lg:grid-cols-3 border border-(--line) mt-8">
      <div><dt>Stage 1 · Total scanned</dt><dd>{number(q.scanned_total)}</dd>
        of {number(q.total_candidates)} queued candidates</div>
      <div><dt>Stage 0 · Pending queue</dt><dd>{number(q.pending_total)}</dd>
        {number(q.claimed_total)} active · {number(q.failed_total)} failed</div>
      <div><dt>Stage 1 · batch_v9 Grade S rescan</dt><dd>{percent(progress)}</dd>
        {number(q.grade_s_v9_done)} / {number(q.grade_s_total)} · ≈{number(t.v9_papers_per_hour_est)} papers/hr
        {progress != null && <progress aria-label="Grade S rescan" value={progress} max="100" />}</div>
      <div><dt>Stage 4 · Published findings</dt><dd>{number(confirmed.reduce((n, row) => n + row.n, 0))}</dd>
        {number(confirmed.find(row => row.effective_severity === 'critical')?.n ?? 0)} critical · {number(v.under_review)} awaiting adversarial review</div>
      <div><dt>Stage 3 · Adversarial confirmation</dt><dd>{percent(v.s2_confirm_pct)}</dd>
        {number(v.s2_confirmed)} of {number(v.s2_reviewed)} adversarial checks</div>
      <div><dt>Stage 2 → 3 · Median turnaround</dt><dd>{minutes(t.s1_to_s2_median_min)}</dd>
        Primary audit to adversarial review ({number(t.s1_to_s2_n)} reviews, 7d)</div>
    </dl>
    <section>
      <h2>Stage 0 & 1 · Corpus & queue sources</h2>
      <p>Candidate papers are prioritized by predicted impact tier (<strong>S</strong> = flagship journals &amp; top citations, <strong>A</strong> = high-priority, <strong>B</strong> = standard backlog). <strong>Flagged</strong> means automated scanners emitted at least one lead; <strong>Scanned clean</strong> means zero leads.</p>
      <div className="overflow-x-auto">
        <table>
          <thead><tr>{['Source', 'Tier', 'Pending', 'Active', 'Flagged', 'Scanned clean', 'Failed', 'Total']
            .map(label => <th key={label}>{label}</th>)}</tr></thead>
          <tbody>{data.queue_by_source.map(row => <tr key={row.corpus_source + ':' + row.predicted_grade}>
            <td className="font-mono text-xs">{row.corpus_source}</td><td>{row.predicted_grade}</td>
            {(['pending','claimed','flagged','scanned_clean','failed','total'] as const)
              .map(key => <td key={key}>{number(row[key])}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
      <h3 className="mt-6">Audited papers by source (Stages 2–4)</h3>
      <ul className="flex flex-wrap gap-x-8 gap-y-2 mt-2">
        {data.audited_sources.map(row => <li key={row.source}>{row.source} <strong>{number(row.papers)}</strong></li>)}
      </ul>
    </section>
    <Scanners rows={data.scanners} />
    <section>
      <h2>Timing & throughput across stages</h2>
      <p>Over the last 24 hours, automated scanners (Stage 1) processed {number(q.scanned_last_24h)} papers and emitted {number(t.hits_last_24h)} leads.
        Primary auditors (Stage 2) promoted {number(t.findings_last_24h)} findings, and adversarial reviewers (Stage 3) completed {number(t.reviews_last_24h)} independent checks.</p>
      <p>{number(q.scanned_last_1h)} papers scanned in the past hour. The live v9 hourly estimate uses {number(q.v9_last_10m)} v9-complete rows updated in the last ten minutes × 6.</p>
      <div className="grid gap-8 md:grid-cols-2 mt-6">
        <div>
          <h3>Primary audit → Adversarial review (last 7 days)</h3>
          <p>Live wall-clock elapsed time from Stage 2 promotion to Stage 3 independent review commit, including queue wait.</p>
          <table><tbody>
            <tr><td>Mean</td><td>{minutes(t.s1_to_s2_avg_min)}</td></tr>
            <tr><td>Median</td><td>{minutes(t.s1_to_s2_median_min)}</td></tr>
            <tr><td>90th percentile</td><td>{minutes(t.s1_to_s2_p90_min)}</td></tr>
          </tbody></table>
        </div>
        <div>
          <h3>Per-stage benchmark references</h3>
          <p>Measured per-paper and per-batch durations from production runs.</p>
          <table className="reference"><tbody>{t.benchmarks.map(([step,time]) =>
            <tr key={step}><td>{step}</td><td>{time}</td></tr>)}</tbody></table>
        </div>
      </div>
    </section>
  </>
}

export function Pipeline() {
  const [data, setData] = useState<PipelineStats>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function refresh() {
    setBusy(true)
    setError('')
    try {
      setData(await fetchPipeline())
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unable to load telemetry.')
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    void refresh()
    const timer = window.setInterval(() => {
      if (!document.hidden) void refresh()
    }, 60_000)
    return () => window.clearInterval(timer)
  }, [])
  return <div className="pipeline tabular-nums py-8">
    <h1>Pipeline telemetry</h1>
    <div className="flex flex-wrap items-center gap-4 mb-6">
      <button className="refresh" disabled={busy} onClick={refresh}>{busy ? 'Refreshing…' : 'Refresh'}</button>
      {data && <span>Updated <time dateTime={data.generated_at}>{new Date(data.generated_at).toUTCString()}</time> · Refreshes every minute</span>}
    </div>
    {error && <p role="alert">{error}</p>}
    {data && <Dashboard data={data} />}
  </div>
}
