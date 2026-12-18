import type { PoolEntry } from './api'

const SEEN_PAPERS_KEY = 'audit_science_seen_papers_v1'
const LAST_FEED_KEY = 'audit_science_last_feed_v1'
const MAX_SEEN_PAPERS = 200

function storage(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      return window.sessionStorage
    }
  } catch {
    // Private browsing or restricted storage context.
  }
  return null
}

export function getVisitedPapersList(): string[] {
  const s = storage()
  if (!s) return []
  try {
    const raw = s.getItem(SEEN_PAPERS_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter((v): v is string => typeof v === 'string' && v.length > 0)
  } catch {
    return []
  }
}

export function getVisitedPapers(): Set<string> {
  return new Set(getVisitedPapersList())
}

export function recordVisitedPaper(paperId: string) {
  const id = paperId.trim()
  if (!id) return
  const s = storage()
  if (!s) return
  try {
    const current = getVisitedPapersList().filter((p) => p !== id)
    current.push(id)
    if (current.length > MAX_SEEN_PAPERS) {
      current.splice(0, current.length - MAX_SEEN_PAPERS)
    }
    s.setItem(SEEN_PAPERS_KEY, JSON.stringify(current))
  } catch {
    // Ignore quota or privacy errors.
  }
}

export function recordLastFeedUrl(search: string) {
  const s = storage()
  if (!s) return
  try {
    const normalized = search.startsWith('?') ? search : search ? `?${search}` : ''
    s.setItem(LAST_FEED_KEY, normalized ? `/${normalized}#findings` : '/#findings')
  } catch {
    // Ignore storage errors.
  }
}

export function getLastFeedUrl(): string {
  const s = storage()
  if (!s) return '/#findings'
  try {
    const saved = s.getItem(LAST_FEED_KEY)
    if (saved && saved.startsWith('/')) return saved
  } catch {
    // Ignore storage errors.
  }
  return '/#findings'
}

export function hasAnimatedExplainer(entry: PoolEntry, catalogIds: Set<number>): boolean {
  if (!entry.is_eligible_for_scene) return false
  return catalogIds.has(entry.id) || entry.has_explainer_spec || entry.has_image_compare
}

export function filterUnseenRelated<T extends { paper_id: string }>(
  candidates: T[],
  seenPapers: Set<string>,
  excludePapers: Set<string>,
  limit = 3,
): T[] {
  const out: T[] = []
  const usedPapers = new Set<string>(excludePapers)
  for (const item of candidates) {
    if (out.length >= limit) break
    if (usedPapers.has(item.paper_id) || seenPapers.has(item.paper_id)) continue
    usedPapers.add(item.paper_id)
    out.push(item)
  }
  return out
}

export function pickRandomFinding(
  pool: PoolEntry[],
  seenPapers: Set<string>,
  currentPaperId: string | null,
  catalogIds: Set<number>,
  rng: () => number = Math.random,
): PoolEntry | null {
  if (!pool.length) return null
  const unseen = pool.filter(
    (entry) => entry.paper_id !== currentPaperId && !seenPapers.has(entry.paper_id),
  )

  const pickFrom = (list: PoolEntry[]): PoolEntry | null => {
    if (!list.length) return null
    const idx = Math.floor(Math.max(0, Math.min(0.9999999, rng())) * list.length)
    return list[idx] ?? list[0]
  }

  // Tier 1: Unseen studies with an animated explainer (curated catalog, Stage-4 spec, or paired crops).
  const unseenExplainers = unseen.filter((e) => hasAnimatedExplainer(e, catalogIds))
  if (unseenExplainers.length) return pickFrom(unseenExplainers)

  // Tier 2: Unseen studies with visual proof or outcome-changing findings.
  const unseenRich = unseen.filter((e) => e.has_visual_proof || e.outcome_changing)
  if (unseenRich.length) return pickFrom(unseenRich)

  // Tier 3: Any unseen study.
  if (unseen.length) return pickFrom(unseen)

  // Tier 4: User has seen every study in this session — allow revisiting anything except the current study.
  const notCurrent = pool.filter((entry) => entry.paper_id !== currentPaperId)
  const fallbackExplainers = notCurrent.filter((e) => hasAnimatedExplainer(e, catalogIds))
  if (fallbackExplainers.length) return pickFrom(fallbackExplainers)
  return pickFrom(notCurrent) ?? pool[0]
}
