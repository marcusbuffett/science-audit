import { useEffect, useState } from 'react'

export interface Proof {
  url: string
  caption: string
}
export type ImpactGrade = 'S' | 'A' | 'B' | 'C' | 'D'
export interface Impact {
  impact_grade: ImpactGrade | null
  impact_score: number | null
  impact_clinical: number | null
  impact_industry: number | null
  impact_academic: number | null
  impact_public: number | null
  impact_summary: string | null
}
interface Publication extends Impact {
  impact_evidence: unknown
  impact_graded_at: string | null
  journal_canonical: string
  field_canonical: string
  venue_tier: string
  citations: number
  year: number | null
  is_on_pubpeer: boolean | null
  pubpeer_comment_count: number | null
  is_retracted: boolean
  pubpeer_url: string | null
}
export interface Paper extends Publication {
  journal_raw?: string | null
  pmcid: string
  title: string
  doi: string | null
  authors: (string | { name?: string; given?: string; family?: string })[]
  has_correction: boolean
  has_expression_of_concern: boolean
  notice_details?: unknown
}
export interface LinkedPaper extends Paper {
  role: 'primary' | 'counterpart' | 'retracted_source'
  figure_ref: string
  notes: string
}
export interface Item extends Publication {
  id: number
  paper_id: string
  effective_severity: string
  effective_verdict: string
  conclusion_impact: string
  issue_type: string
  title: string
  summary: string
  lay_title: string | null
  lay_summary: string | null
  lay_what_happened: string | null
  lay_why_it_matters: string | null
  has_correction: boolean
  has_expression_of_concern: boolean
  correction_status?: string
  image_compare?: import('./components/ImageComparator').ImageCompareData
  // Stage-4 animated explainer stored with the finding; validated at render time.
  explainer_spec?: import('./components/featured/DynamicExplainer').DynamicExplainerSpec | null
  visual_proofs: Proof[]
  created_at?: string | null
}
interface Finding extends Item {
  cross_model_verified: boolean
  evidence_json: unknown
  verification_script: string | null
  verification_output: string | null
  verification_sha256: string | null
}
interface Review {
  id: number
  reviewer_model: string
  verdict: string
  final_severity: string
  rationale: string
  counter_checks_json: unknown
}
export interface Overview {
  total_papers: number
  grade_s_a_papers: number
  confirmed_findings: number
  recent_findings?: Item[]
}
export interface RelatedItem extends Item {
  match_reason:
    | 'same_issue_and_field'
    | 'same_issue'
    | 'same_field'
    | 'same_journal'
    | 'high_impact'
}
export interface PoolEntry {
  id: number
  paper_id: string
  issue_type: string
  effective_severity: string
  has_explainer_spec: boolean
  has_visual_proof: boolean
  has_image_compare: boolean
  outcome_changing: boolean
  is_eligible_for_scene: boolean
}
export interface Filters {
  page: number
  page_size?: number
  q: string
  sort: 'featured' | 'impact' | 'relevance' | 'real_world_impact' | 'citations' | 'newest'
  impact_grades?: ImpactGrade[]
  exclude_legacy_cell_lines: boolean
  only_with_visuals: boolean
  only_outcome_changing: boolean
  severities?: string[]
  min_citations?: number
  venue_tiers?: string[]
  fields?: string[]
  journals?: string[]
  issue_types?: string[]
}
export type Facet = { value: string; count: number }
export interface Methods {
  'stats.overview': [Record<string, never>, Overview]
  'stats.pipeline': [Record<string, never>, PipelineStats]
  'analytics.scorecard': [Record<string, never>, ScorecardData]
  'filters.options': [
    Record<string, never>,
    Record<'journals' | 'fields' | 'venue_tiers' | 'issue_types', Facet[]>,
  ]
  'findings.list': [
    Filters,
    { items: Item[]; total: number; page: number; page_size: number; total_pages: number },
  ]
  'findings.get': [
    { id: number },
    {
      finding: Finding
      paper: Paper
      linked_papers?: LinkedPaper[]
      reviews: Review[]
      sibling_findings: Item[]
    },
  ]
  'findings.related': [{ id: number }, { items: RelatedItem[] }]
  'findings.pool': [Record<string, never>, { items: PoolEntry[] }]
  'papers.get': [
    { pmcid: string },
    {
      paper: Paper
      headline_findings: Item[]
      author_diagnostics: Item[]
      inconsequential_findings: Item[]
    },
  ]
}
export type Result<T> =
  | { data: T; error?: never; isFetching?: boolean }
  | { data?: never; error: string; isFetching?: boolean }
  | { data?: never; error?: never; isFetching?: boolean }

const CACHE_TTL_MS = 5 * 60 * 1000
const MAX_CACHE_ENTRIES = 250

interface CacheEntry {
  data: unknown
  expires: number
}

interface InflightEntry {
  promise: Promise<unknown>
  controller: AbortController
  waiters: number
}

const cache = new Map<string, CacheEntry>()
const inflight = new Map<string, InflightEntry>()

function makeAbortError(): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException('The operation was aborted.', 'AbortError')
  }
  const err = new Error('The operation was aborted.')
  err.name = 'AbortError'
  return err
}

export function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError'
}

function isDefaultFilters(f: Filters): boolean {
  return (
    f.page === 1 &&
    (!f.page_size || f.page_size === 20) &&
    !f.q &&
    f.sort === 'featured' &&
    f.exclude_legacy_cell_lines &&
    !f.only_with_visuals &&
    !f.only_outcome_changing &&
    !f.impact_grades?.length &&
    !f.severities?.length &&
    !f.min_citations &&
    !f.venue_tiers?.length &&
    !f.fields?.length &&
    !f.journals?.length &&
    !f.issue_types?.length
  )
}

function cacheKey<K extends keyof Methods>(method: K, request: Methods[K][0]): string {
  if (method === 'stats.overview') return 'stats.overview'
  if (method === 'analytics.scorecard') return 'analytics.scorecard'
  if (method === 'filters.options') return 'filters.options'
  if (method === 'findings.pool') return 'findings.pool'
  if (method === 'findings.get') return `findings.get:${(request as { id: number }).id}`
  if (method === 'findings.related') return `findings.related:${(request as { id: number }).id}`
  if (method === 'papers.get') return `papers.get:${(request as { pmcid: string }).pmcid}`
  if (method === 'findings.list' && isDefaultFilters(request as Filters)) {
    return 'findings.list:default'
  }
  return method + ':' + JSON.stringify(request)
}

function readCache<T>(key: string): T | undefined {
  const entry = cache.get(key)
  if (!entry) return undefined
  if (entry.expires < Date.now()) {
    cache.delete(key)
    return undefined
  }
  return entry.data as T
}

function writeCache(key: string, data: unknown) {
  if (cache.size >= MAX_CACHE_ENTRIES) {
    const oldest = cache.keys().next().value
    if (oldest) cache.delete(oldest)
  }
  cache.set(key, { data, expires: Date.now() + CACHE_TTL_MS })
}

// Hydrate synchronously from server-injected initial data for zero-waterfall first paint.
function hydrateInitialData() {
  if (typeof document === 'undefined') return
  const el = document.getElementById('__INITIAL_DATA__')
  if (!el?.textContent) return
  try {
    const parsed = JSON.parse(el.textContent) as Record<string, unknown>
    for (const [key, value] of Object.entries(parsed)) {
      if (value != null) writeCache(key, value)
    }
  } catch {
    // Ignore malformed hydration script; normal RPC fetch will recover.
  }
}
hydrateInitialData()

function buildRpcUrl<K extends keyof Methods>(method: K, request: Methods[K][0]): string {
  const base = '/rpc/' + method
  if (
    method === 'stats.overview' ||
    method === 'analytics.scorecard' ||
    method === 'filters.options' ||
    method === 'findings.pool'
  ) {
    return base
  }
  const params = new URLSearchParams()
  if (method === 'findings.get' || method === 'findings.related') {
    params.set('id', String((request as { id: number }).id))
  } else if (method === 'papers.get') {
    params.set('pmcid', (request as { pmcid: string }).pmcid)
  } else if (method === 'findings.list') {
    const f = request as Filters
    const appendSorted = (key: string, values?: string[]) => {
      if (!values?.length) return
      for (const v of [...values].sort()) {
        if (v) params.append(key, v)
      }
    }
    if (!f.exclude_legacy_cell_lines) params.set('exclude_legacy_cell_lines', '0')
    appendSorted('fields', f.fields)
    appendSorted('impact_grades', f.impact_grades)
    appendSorted('issue_types', f.issue_types)
    appendSorted('journals', f.journals)
    if (f.min_citations) params.set('min_citations', String(f.min_citations))
    if (f.only_outcome_changing) params.set('only_outcome_changing', '1')
    if (f.only_with_visuals) params.set('only_with_visuals', '1')
    if (f.page > 1) params.set('page', String(f.page))
    if (f.page_size && f.page_size !== 20) params.set('page_size', String(f.page_size))
    const q = f.q?.trim()
    if (q) params.set('q', q)
    appendSorted('severities', f.severities)
    if (f.sort && f.sort !== 'featured') params.set('sort', f.sort)
    appendSorted('venue_tiers', f.venue_tiers)
  }
  const qs = params.toString()
  return qs ? `${base}?${qs}` : base
}

async function fetchRpc<K extends keyof Methods>(
  method: K,
  request: Methods[K][0],
  options?: { signal?: AbortSignal },
): Promise<Methods[K][1]> {
  const signal = options?.signal
  if (signal?.aborted) {
    throw makeAbortError()
  }

  const key = cacheKey(method, request)
  const cached = readCache<Methods[K][1]>(key)
  if (cached !== undefined) return cached

  let entry = inflight.get(key)
  if (!entry) {
    const controller = new AbortController()
    const url = buildRpcUrl(method, request)
    const promise = fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(
            response.status === 404
              ? 'We couldn’t find this record.'
              : response.status === 429
                ? 'Too many requests. Please wait a moment and try again.'
                : 'Couldn’t load the audit data. Please try again.',
          )
        }
        const data = (await response.json()) as Methods[K][1]
        if (method !== 'stats.pipeline') writeCache(key, data)
        return data
      })
      .finally(() => {
        if (inflight.get(key) === entry) {
          inflight.delete(key)
        }
      })

    entry = { promise, controller, waiters: 0 }
    inflight.set(key, entry)
  }

  entry.waiters += 1
  if (!signal) {
    return (entry.promise as Promise<Methods[K][1]>).finally(() => {
      entry!.waiters = Math.max(0, entry!.waiters - 1)
    })
  }

  return new Promise<Methods[K][1]>((resolve, reject) => {
    let settled = false
    const onAbort = () => {
      if (settled) return
      settled = true
      entry!.waiters = Math.max(0, entry!.waiters - 1)
      if (entry!.waiters === 0) {
        if (inflight.get(key) === entry) inflight.delete(key)
        entry!.controller.abort()
      }
      reject(makeAbortError())
    }
    signal.addEventListener('abort', onAbort, { once: true })
    ;(entry!.promise as Promise<Methods[K][1]>).then(
      (data) => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbort)
        entry!.waiters = Math.max(0, entry!.waiters - 1)
        resolve(data)
      },
      (err) => {
        if (settled) return
        settled = true
        signal.removeEventListener('abort', onAbort)
        entry!.waiters = Math.max(0, entry!.waiters - 1)
        reject(err)
      },
    )
  })
}

export interface DoiPaperMetadata {
  pmcid: string
  pmid?: string | null
  doi: string
  title: string
  authors: string[]
  journal: string
  venue_tier?: string | null
  field?: string | null
  year?: number | null
  citations: number
  impact_grade?: ImpactGrade | null
  impact_score?: number | null
  is_retracted: boolean
  has_correction: boolean
  has_expression_of_concern: boolean
  is_on_pubpeer?: boolean | null
  pubpeer_url?: string | null
  scanned_at?: string | null
}

export interface DoiPublicFinding {
  id: number
  severity: string
  outcome_impact: string
  modality: string
  category: string
  headline: string
  summary: string
  what_happened?: string | null
  why_it_matters?: string | null
  has_visual_proof: boolean
  cross_model_verified: boolean
  url: string
  zenodo_doi?: string | null
  created_at: string
}

export interface DoiLookupResponse {
  doi: string
  status: 'audited_with_findings' | 'audited_clean' | 'not_audited' | 'invalid_doi'
  audited: boolean
  audit_url: string
  doi_url: string
  paper: DoiPaperMetadata | null
  public_finding_count: number
  findings: DoiPublicFinding[]
}

export function getHydratedDoiLookup(normalizedDoi: string): DoiLookupResponse | undefined {
  return readCache<DoiLookupResponse>(`doi.lookup:${normalizedDoi.toLowerCase()}`)
}

export async function fetchDoiLookup(
  normalizedDoi: string,
  signal?: AbortSignal,
): Promise<DoiLookupResponse> {
  const key = `doi.lookup:${normalizedDoi.toLowerCase()}`
  const cached = readCache<DoiLookupResponse>(key)
  if (cached !== undefined) return cached
  const encodedPath = normalizedDoi
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/')
  const response = await fetch(`/api/v1/doi/${encodedPath}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!response.ok) {
    throw new Error(
      response.status === 400
        ? 'That does not look like a valid DOI.'
        : response.status === 429
          ? 'Too many requests. Please wait a moment and try again.'
          : 'Couldn’t check this DOI right now. Please try again.',
    )
  }
  const data = (await response.json()) as DoiLookupResponse
  writeCache(key, data)
  return data
}

export { fetchRpc }

export function prefetchRpc<K extends keyof Methods>(method: K, request: Methods[K][0]) {
  void fetchRpc(method, request).catch(() => {})
}

export function prefetchRoute(to: string) {
  if (!to || to.startsWith('http://') || to.startsWith('https://')) return
  const clean = to.split('#')[0]
  const path = clean.split('?')[0]
  const findingMatch = /^\/finding\/(\d+)$/.exec(path)
  if (findingMatch) {
    const id = Number(findingMatch[1])
    prefetchRpc('findings.get', { id })
    return
  }
  const paperMatch = /^\/paper\/([^/]+)$/.exec(path)
  if (paperMatch) {
    prefetchRpc('papers.get', { pmcid: decodeURIComponent(paperMatch[1]) })
    return
  }
  if (path === '/scorecard') {
    prefetchRpc('analytics.scorecard', {})
    return
  }
  if (path === '/') {
    prefetchRpc('stats.overview', {})
    prefetchRpc('filters.options', {})
  }
}

export function useRpc<K extends keyof Methods>(
  method: K,
  request: Methods[K][0],
  options?: { keepPreviousData?: boolean },
): Result<Methods[K][1]> {
  const key = cacheKey(method, request)
  const initialCached = readCache<Methods[K][1]>(key)
  const [state, setState] = useState<{ key: string; result: Result<Methods[K][1]> } | undefined>(
    () => (initialCached !== undefined ? { key, result: { data: initialCached } } : undefined),
  )

  useEffect(() => {
    const hit = readCache<Methods[K][1]>(key)
    if (hit !== undefined) {
      setState((prev) =>
        prev?.key === key && prev.result.data === hit ? prev : { key, result: { data: hit } },
      )
      return
    }
    let cancelled = false
    const controller = new AbortController()
    fetchRpc(method, request, { signal: controller.signal })
      .then((data) => {
        if (!cancelled) setState({ key, result: { data } })
      })
      .catch((e: unknown) => {
        if (!cancelled && !isAbortError(e)) {
          setState({
            key,
            result: { error: e instanceof Error ? e.message : 'Couldn’t load data.' },
          })
        }
      })
    return () => {
      cancelled = true
      controller.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  if (initialCached !== undefined) return { data: initialCached, isFetching: false }
  if (state?.key === key) return state.result
  if (options?.keepPreviousData && state?.result.data !== undefined) {
    return { data: state.result.data, isFetching: true }
  }
  return { isFetching: true }
}

export interface Scanner {
  scanner_name: string
  version: string
  total_hits: number
  unique_papers: number
  unreviewed: number
  promoted: number
  dismissed: number
  promo_rate_pct: number | null
  fp_rate_pct: number | null
}

export interface PipelineStats {
  generated_at: string
  totals: {
    total_candidates: number
    scanned_total: number
    pending_total: number
    claimed_total: number
    failed_total: number
    grade_s_total: number
    grade_s_v9_done: number
    v8_done: number
    v9_done: number
    scanned_last_1h: number
    scanned_last_24h: number
    v9_last_10m: number
  }
  queue_by_source: {
    corpus_source: string
    predicted_grade: string
    pending: number
    claimed: number
    flagged: number
    scanned_clean: number
    failed: number
    total: number
  }[]
  audited_sources: { source: string; papers: number }[]
  scanners: Scanner[]
  verdicts: {
    breakdown: { effective_verdict: string; effective_severity: string | null; n: number }[]
    under_review: number
    s2_reviewed: number
    s2_confirmed: number
    s2_downgraded: number
    s2_dismissed: number
    s2_confirm_pct: number | null
  }
  timings: {
    s1_to_s2_avg_min: number | null
    s1_to_s2_median_min: number | null
    s1_to_s2_p90_min: number | null
    s1_to_s2_n: number
    findings_last_24h: number
    reviews_last_24h: number
    hits_last_24h: number
    v9_papers_per_hour_est: number
    benchmarks: [string, string][]
  }
}

export interface RuleStandardizedMetrics {
  total_hits: number
  decided_hits: number
  queue_audited_pct: number
  confirmed_hits: number
  expected_hits: number
  precision_pct: number | null
  expected_precision_pct: number | null
  observed_expected_ratio: number | null
  oe_ci_low: number | null
  oe_ci_high: number | null
  low_sample: boolean
}

export interface JournalScorecardRow {
  journal: string
  venue_tier: 'flagship' | 'leading_specialty' | 'standard' | string
  filter_journal: string | null
  audited_papers: number
  open_full_papers: number
  manuscript_pdf_papers: number
  tables_only_papers: number
  with_workbooks_papers: number
  open_share_pct: number
  rules_audited: number
  random_decided_hits: number
  random_confirmed_hits: number
  unbiased_confirmed_papers: number
  targeted_confirmed_papers: number
  total_confirmed_papers: number
  total_confirmed_findings: number
  outcome_changing_findings: number
  retracted_papers: number
  corrected_papers: number
  eoc_papers: number
  any_notice_papers: number
  notice_checked_papers: number
  overall: RuleStandardizedMetrics
  image: RuleStandardizedMetrics
  source_data: RuleStandardizedMetrics
  text_stats: RuleStandardizedMetrics
}

export interface ScorecardData {
  generated_at: string
  summary: {
    total_audited_papers: number
    total_open_full_papers: number
    total_manuscript_pdf_papers: number
    total_tables_only_papers: number
    total_with_workbooks_papers: number
    open_share_pct: number
    active_rules_count: number
    total_active_hits: number
    total_decided_hits: number
    total_confirmed_hits: number
    overall_rule_precision_pct: number
    queue_audited_pct: number
    random_sample_decided_hits: number
    random_sample_confirmed_hits: number
    unbiased_confirmed_papers: number
    targeted_confirmed_papers: number
    total_confirmed_papers: number
    total_confirmed_findings: number
    total_retracted_papers: number
    total_corrected_papers: number
    total_eoc_papers: number
    total_any_notice_papers: number
    total_notice_checked_papers: number
    total_journals: number
    journals_shown: number
  }
  journals: JournalScorecardRow[]
}

export function fetchPipeline() {
  return fetchRpc('stats.pipeline', {})
}

export async function subscribeNewsletter(
  email: string,
  sourcePage?: string,
  website?: string,
): Promise<{ ok: boolean }> {
  const response = await fetch('/rpc/newsletter.subscribe', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify({
      email,
      source_page: sourcePage || '/',
      website: website || '',
    }),
  })
  const payload = (await response.json().catch(() => ({}))) as { ok?: boolean; error?: string }
  if (!response.ok) {
    throw new Error(
      response.status === 429
        ? 'Too many attempts. Please wait a minute and try again.'
        : payload.error || 'Couldn’t save your email. Please try again.',
    )
  }
  return { ok: Boolean(payload.ok) }
}
