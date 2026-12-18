import { useCallback, useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { Shuffle } from 'lucide-react'
import { fetchRpc, prefetchRpc, useRpc, type PoolEntry } from '../api'
import { getVisitedPapers, pickRandomFinding } from '../history'
import { catalogFindingIds } from './featured/ListScene'

export function useRandomFinding(currentPaperId: string | null = null) {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const { data } = useRpc('findings.pool', {})
  const [next, setNext] = useState<PoolEntry | null>(null)
  const [loading, setLoading] = useState(false)

  const chooseNext = useCallback(
    (pool: PoolEntry[], excludePaperId: string | null) => {
      const seen = getVisitedPapers()
      const candidate = pickRandomFinding(pool, seen, excludePaperId, catalogFindingIds)
      setNext(candidate)
      return candidate
    },
    [],
  )

  useEffect(() => {
    if (!data?.items.length) return
    chooseNext(data.items, currentPaperId)
  }, [data, currentPaperId, pathname, chooseNext])

  const prefetchNext = useCallback(() => {
    if (!next) return
    prefetchRpc('findings.get', { id: next.id })
    prefetchRpc('findings.related', { id: next.id })
  }, [next])

  const goRandom = useCallback(async () => {
    let pool = data?.items
    if (!pool?.length) {
      setLoading(true)
      try {
        const res = await fetchRpc('findings.pool', {})
        pool = res.items
      } catch {
        setLoading(false)
        return
      }
      setLoading(false)
    }
    const seen = getVisitedPapers()
    let target = next
    if (!target || target.paper_id === currentPaperId || seen.has(target.paper_id)) {
      target = pickRandomFinding(pool, seen, currentPaperId, catalogFindingIds)
    }
    if (!target) return
    navigate('/finding/' + target.id)
    // Pre-pick another candidate for the following click.
    const nextSeen = new Set(seen)
    nextSeen.add(target.paper_id)
    const upcoming = pickRandomFinding(pool, nextSeen, target.paper_id, catalogFindingIds)
    setNext(upcoming)
    if (upcoming) {
      prefetchRpc('findings.get', { id: upcoming.id })
    }
  }, [data, next, currentPaperId, navigate])

  return { goRandom, prefetchNext, loading, ready: Boolean(data?.items.length) }
}

export function RandomFindingButton({
  currentPaperId = null,
  labelText = 'Random',
  className = 'nav-action',
  onBeforeNavigate,
}: {
  currentPaperId?: string | null
  labelText?: string
  className?: string
  onBeforeNavigate?: () => void
}) {
  const { goRandom, prefetchNext, loading } = useRandomFinding(currentPaperId)
  return (
    <button
      type="button"
      className={className}
      disabled={loading}
      onMouseEnter={prefetchNext}
      onFocus={prefetchNext}
      onClick={() => {
        onBeforeNavigate?.()
        void goRandom()
      }}
      title="Jump to a random unseen finding"
    >
      <Shuffle size={15} aria-hidden="true" />
      <span>{labelText}</span>
    </button>
  )
}
