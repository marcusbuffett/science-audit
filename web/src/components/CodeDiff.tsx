import hljs from 'highlight.js/lib/core'
import rLang from 'highlight.js/lib/languages/r'
import pythonLang from 'highlight.js/lib/languages/python'
import matlabLang from 'highlight.js/lib/languages/matlab'
import jsLang from 'highlight.js/lib/languages/javascript'
import tsLang from 'highlight.js/lib/languages/typescript'
import sqlLang from 'highlight.js/lib/languages/sql'
import bashLang from 'highlight.js/lib/languages/bash'

hljs.registerLanguage('r', rLang)
hljs.registerLanguage('python', pythonLang)
hljs.registerLanguage('matlab', matlabLang)
hljs.registerLanguage('javascript', jsLang)
hljs.registerLanguage('typescript', tsLang)
hljs.registerLanguage('sql', sqlLang)
hljs.registerLanguage('bash', bashLang)

export interface CodeDiffLine {
  line: string | number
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
  language?: string
  lines: CodeDiffLine[]
  explanation?: string
  metrics?: CodeDiffMetric[]
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function inferLanguage(file: string, explicit?: string): string | null {
  if (explicit) {
    const norm = explicit.trim().toLowerCase()
    if (hljs.getLanguage(norm)) return norm
  }
  const f = (file || '').toLowerCase()
  if (/\.(r|rmd)\b/.test(f)) return 'r'
  if (/\.(py|ipynb)\b/.test(f)) return 'python'
  if (/\.m\b|\bmatlab\b/.test(f)) return 'matlab'
  if (/\.(ts|tsx)\b/.test(f)) return 'typescript'
  if (/\.(js|jsx|mjs)\b/.test(f)) return 'javascript'
  if (/\.sql\b/.test(f)) return 'sql'
  if (/\.(sh|bash|zsh)\b/.test(f)) return 'bash'
  return null
}

function highlightSegment(code: string, lang: string | null): string {
  if (!code) return ''
  if (!lang) return escapeHtml(code)
  try {
    return hljs.highlight(code, { language: lang, ignoreIllegals: true }).value
  } catch {
    return escapeHtml(code)
  }
}

function renderHighlightedHtml(
  code: string,
  highlight: string | undefined,
  kind: CodeDiffLine['kind'],
  lang: string | null,
): string {
  if (!highlight) return highlightSegment(code, lang)
  const idx = code.indexOf(highlight)
  if (idx === -1) return highlightSegment(code, lang)
  const cls = kind === 'added' ? 'cd-hl-good' : 'cd-hl-bad'
  return (
    highlightSegment(code.slice(0, idx), lang) +
    `<span class="${cls}">${highlightSegment(highlight, lang)}</span>` +
    highlightSegment(code.slice(idx + highlight.length), lang)
  )
}

export function CodeDiff({ data }: { data: CodeDiffData }) {
  if (!data || !Array.isArray(data.lines) || data.lines.length === 0) return null
  const lang = inferLanguage(data.file, data.language)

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
            const html = renderHighlightedHtml(row.code, row.highlight, row.kind, lang)
            return (
              <div key={`${row.line}-${idx}`} className={`cd-line cd-line-${row.kind}`} role="listitem">
                <span className="cd-ln" aria-hidden="true">{row.line}</span>
                <span className="cd-sig" aria-hidden="true">{sig}</span>
                <code className="cd-code hljs" dangerouslySetInnerHTML={{ __html: html }} />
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
