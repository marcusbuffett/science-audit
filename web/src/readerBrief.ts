import type { AxisNotes } from './components/ImpactBadge'
import type { StructuredVisualData } from './components/StructuredVisual'
import type { CodeDiffData } from './components/CodeDiff'
import type { ImageCompareData } from './components/ImageComparator'
import type { RichRef } from './components/impactEvidence'

interface ExperimentStep {
  step: string
  title: string
  detail: string
}

interface EvidenceMapItem {
  name: string
  detail?: string
  status: 'unaffected' | 'independent' | 'affected' | 'compromised'
  label: string
}

export interface ReaderBrief {
  study_type?: string
  paper_overview?: string
  experiment_context?: string
  experiment_steps?: ExperimentStep[]
  what_we_found_title?: string
  what_we_found?: string
  image_compare?: ImageCompareData
  code_diff?: CodeDiffData
  visual?: StructuredVisualData
  hide_static_proof?: boolean
  scope_verdict?: string
  scope_badge?: string
  scope_tone?: 'crimson' | 'amber' | 'teal' | 'neutral'
  scope_explanation?: string
  evidence_map?: EvidenceMapItem[]
  innocent_explanation?: string
  why_it_still_matters?: string
  changes_main_conclusion?: string
  rest_of_paper?: string
  what_would_resolve?: string
  correction_status?: 'separate_issue' | 'addresses_this_finding' | 'partial'
  correction_summary?: string
  correction_url?: string
  glossary?: Record<string, string>
  influence_notes?: AxisNotes
  key_references?: RichRef[]
}

function normalizeTable(
  headers: unknown,
  rows: unknown,
): StructuredVisualData['table'] | undefined {
  if (!Array.isArray(headers) || !headers.length || !Array.isArray(rows) || !rows.length) {
    return undefined
  }
  const cleanHeaders = headers.map((h) => String(h))
  const cleanRows = rows
    .filter((r): r is unknown[] => Array.isArray(r))
    .map((r) =>
      r.map((cell) => {
        if (cell && typeof cell === 'object' && !Array.isArray(cell) && 'text' in cell) {
          return cell as { text: string; tone?: 'crimson' | 'teal' | 'amber' | 'muted' | 'strong'; mono?: boolean }
        }
        return cell == null ? '' : String(cell)
      }),
    )
  if (!cleanRows.length) return undefined
  return { headers: cleanHeaders, rows: cleanRows }
}

function normalizeVisual(rb: Record<string, unknown>): StructuredVisualData | undefined {
  const rawVisual = rb.visual
  if (rawVisual && typeof rawVisual === 'object' && !Array.isArray(rawVisual)) {
    const v = rawVisual as Record<string, unknown>
    if (v.table && typeof v.table === 'object') {
      return v as unknown as StructuredVisualData
    }
    const table = normalizeTable(v.columns ?? v.headers, v.rows)
    if (table) {
      return {
        kicker: typeof v.kicker === 'string' ? v.kicker : undefined,
        title: typeof v.title === 'string' && v.title.trim() ? v.title : 'Key evidence',
        subtitle: typeof v.subtitle === 'string' ? v.subtitle : undefined,
        stats: Array.isArray(v.stats) ? (v.stats as StructuredVisualData['stats']) : undefined,
        table,
        caption: typeof v.caption === 'string' ? v.caption : undefined,
      }
    }
    // Keep non-table visuals (stats / graphic) intact; drop empty title-only shells.
    if (Array.isArray(v.stats) && v.stats.length > 0) return v as unknown as StructuredVisualData
    if (v.graphic && typeof v.graphic === 'object') return v as unknown as StructuredVisualData
    return undefined
  }

  // Fallback for briefs that placed table_headers / table_rows at top level.
  const topTable = normalizeTable(rb.table_headers ?? rb.columns, rb.table_rows ?? rb.rows)
  if (topTable) {
    const title =
      (typeof rb.visual_title === 'string' && rb.visual_title.trim()) ||
      (typeof rb.what_we_found_title === 'string' && rb.what_we_found_title.trim()) ||
      'Key evidence'
    return {
      title,
      table: topTable,
      caption: typeof rb.visual_caption === 'string' ? rb.visual_caption : undefined,
    }
  }
  return undefined
}

export function getReaderBrief(evidence: unknown): ReaderBrief | null {
  if (!evidence || typeof evidence !== 'object' || Array.isArray(evidence)) return null
  const raw = (evidence as Record<string, unknown>).reader_brief
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const rb = raw as Record<string, unknown>
  const normalized: ReaderBrief = { ...(rb as ReaderBrief) }
  if (!normalized.what_we_found && typeof rb.what_happened === 'string' && rb.what_happened.trim()) {
    normalized.what_we_found = rb.what_happened
  }
  if (!normalized.scope_explanation && typeof rb.why_it_matters === 'string' && rb.why_it_matters.trim()) {
    normalized.scope_explanation = rb.why_it_matters
  }
  normalized.visual = normalizeVisual(rb)
  return normalized
}
