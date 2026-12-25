export interface CodeDiffLine {
  line: string
  kind: 'context' | 'removed' | 'added'
  code: string
  highlight?: string
}

export interface CodeDiffMetric {
  label: string
  before: string
  after: string
  note?: string
}

export interface CodeDiffData {
  title?: string
  file: string
  commit?: string
  lines: CodeDiffLine[]
  explanation?: string
  metrics?: CodeDiffMetric[]
}

function renderCodeWithHighlight(code: string, highlight: string | undefined, kind: CodeDiffLine['kind']) {
  if (!highlight) return code
  const idx = code.indexOf(highlight)
  if (idx === -1) return code
  const cls = kind === 'added' ? 'cd-hl-good' : 'cd-hl-bad'
  return (
    <>
      {code.slice(0, idx)}
      <span className={cls}>{highlight}</span>
      {code.slice(idx + highlight.length)}
    </>
  )
}

export function CodeDiff({ data }: { data: CodeDiffData }) {
  if (!data || !Array.isArray(data.lines) || data.lines.length === 0) return null

  return (
    <div className="cd-box" role="region" aria-label={data.title || `Code diff in ${data.file}`}>
      {data.title && <div className="cd-kicker">{data.title}</div>}
      <div className="cd-frame">
        <div className="cd-head">
          <span className="cd-file">
            {data.file}
            {data.commit ? <span className="cd-commit"> · {data.commit}</span> : null}
          </span>
          <span className="cd-legend" aria-hidden="true">
            <span className="cd-leg-del">− published</span>
            <span className="cd-leg-add">+ fixed</span>
          </span>
        </div>
        <div className="cd-lines" role="list">
          {data.lines.map((row, idx) => {
            const sig = row.kind === 'removed' ? '−' : row.kind === 'added' ? '+' : ' '
            return (
              <div key={`${row.line}-${idx}`} className={`cd-line cd-line-${row.kind}`} role="listitem">
                <span className="cd-ln" aria-hidden="true">{row.line}</span>
                <span className="cd-sig" aria-hidden="true">{sig}</span>
                <span className="cd-code">{renderCodeWithHighlight(row.code, row.highlight, row.kind)}</span>
              </div>
            )
          })}
        </div>
      </div>

      {data.explanation && <p className="cd-why">{data.explanation}</p>}

      {data.metrics && data.metrics.length > 0 && (
        <div className="cd-metrics">
          {data.metrics.map((m, i) => (
            <div key={i} className="cd-metric">
              <div className="cd-metric-label">{m.label}</div>
              <div className="cd-metric-vals">
                <span className="cd-v-bad">{m.before}</span>
                <span className="cd-v-arrow" aria-hidden="true">→</span>
                <span className="cd-v-good">{m.after}</span>
              </div>
              {m.note && <div className="cd-metric-note">{m.note}</div>}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
