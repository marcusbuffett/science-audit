import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, ArrowUpRight, Search, X } from 'lucide-react'
import { fetchRpc, isAbortError, prefetchRoute, useRpc, type Item } from '../api'
import { label, number, title } from '../common'

type FacetSuggestion = {
  key: string
  display: string
  count: number
  to: string
}

export function SearchModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const navigate = useNavigate()
  const inputRef = useRef<HTMLInputElement>(null)
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<Item[]>([])
  const [total, setTotal] = useState(0)
  const [searching, setSearching] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeIndex, setActiveIndex] = useState(0)
  const facets = useRpc('filters.options', {})

  useEffect(() => {
    if (!open) return
    setActiveIndex(0)
    const id = requestAnimationFrame(() => inputRef.current?.focus())
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        onClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => {
      cancelAnimationFrame(id)
      window.removeEventListener('keydown', onKey)
    }
  }, [open, onClose])

  const trimmed = query.trim()

  useEffect(() => {
    if (!open) return
    if (trimmed.length < 3) {
      setResults([])
      setTotal(0)
      setError(null)
      setSearching(false)
      return
    }
    let cancelled = false
    const controller = new AbortController()
    setSearching(true)
    setError(null)
    const timer = window.setTimeout(() => {
      fetchRpc(
        'findings.list',
        {
          page: 1,
          page_size: 6,
          q: trimmed,
          sort: 'relevance',
          exclude_legacy_cell_lines: true,
          only_with_visuals: false,
          only_outcome_changing: false,
        },
        { signal: controller.signal },
      )
        .then((res) => {
          if (cancelled) return
          setResults(res.items)
          setTotal(res.total)
          setActiveIndex(0)
          setSearching(false)
        })
        .catch((e: unknown) => {
          if (cancelled || isAbortError(e)) return
          setError(e instanceof Error ? e.message : 'Search failed.')
          setSearching(false)
        })
    }, 350)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [open, trimmed])

  const suggestions = useMemo<FacetSuggestion[]>(() => {
    if (!facets.data) return []
    const needle = trimmed
      .replace(
        /\b(?:publication_?date|pub_?date|published|year|date)(?::?(?:<=|>=|<|>|=)|:)\S+/gi,
        '',
      )
      .trim()
      .toLowerCase()
    const out: FacetSuggestion[] = []
    if (!needle) {
      for (const issue of facets.data.issue_types
        .filter((i) => i.value !== 'legacy_cell_line')
        .slice(0, 5)) {
        out.push({
          key: `issue:${issue.value}`,
          display: label(issue.value),
          count: issue.count,
          to: `/?issue=${encodeURIComponent(issue.value)}#findings`,
        })
      }
      return out
    }
    for (const j of facets.data.journals) {
      if (j.value.toLowerCase().includes(needle)) {
        out.push({
          key: `journal:${j.value}`,
          display: j.value,
          count: j.count,
          to: `/?journal=${encodeURIComponent(j.value)}#findings`,
        })
        if (out.length >= 2) break
      }
    }
    for (const f of facets.data.fields) {
      const disp = label(f.value)
      if (disp.toLowerCase().includes(needle) || f.value.toLowerCase().includes(needle)) {
        out.push({
          key: `field:${f.value}`,
          display: disp,
          count: f.count,
          to: `/?field=${encodeURIComponent(f.value)}#findings`,
        })
        if (out.length >= 4) break
      }
    }
    for (const i of facets.data.issue_types) {
      if (i.value === 'legacy_cell_line') continue
      const disp = label(i.value)
      if (disp.toLowerCase().includes(needle) || i.value.toLowerCase().includes(needle)) {
        out.push({
          key: `issue:${i.value}`,
          display: disp,
          count: i.count,
          to: `/?issue=${encodeURIComponent(i.value)}#findings`,
        })
        if (out.length >= 5) break
      }
    }
    return out
  }, [facets.data, trimmed])

  if (!open) return null

  const openPath = (to: string) => {
    onClose()
    navigate(to)
  }

  const submitFullSearch = () => {
    if (!trimmed) return
    openPath(`/?q=${encodeURIComponent(trimmed)}&sort=relevance#findings`)
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (!results.length) {
      if (e.key === 'Enter' && trimmed) {
        e.preventDefault()
        submitFullSearch()
      }
      return
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setActiveIndex((i) => Math.min(results.length, i + 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setActiveIndex((i) => Math.max(0, i - 1))
    } else if (e.key === 'Enter') {
      e.preventDefault()
      if (activeIndex < results.length) {
        openPath('/finding/' + results[activeIndex].id)
      } else {
        submitFullSearch()
      }
    }
  }

  const hasBody = suggestions.length > 0 || Boolean(trimmed)

  return (
    <div
      className="search-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Search Audit Science"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="search-modal">
        <div className="search-modal-bar">
          <Search size={18} className="search-modal-icon" aria-hidden="true" />
          <input
            ref={inputRef}
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Search findings, authors, journals, DOIs, or publicationDate<2016…"
            aria-label="Search findings, authors, journals, DOIs, or URLs"
          />
          {query && (
            <button
              type="button"
              className="search-modal-clear"
              onClick={() => {
                setQuery('')
                inputRef.current?.focus()
              }}
              aria-label="Clear search"
            >
              <X size={15} />
            </button>
          )}
        </div>

        {hasBody && (
          <div className="search-modal-body">
            {suggestions.length > 0 && (
              <div className="search-modal-chips">
                {suggestions.map((m) => (
                  <button
                    key={m.key}
                    type="button"
                    className="search-chip"
                    onClick={() => openPath(m.to)}
                  >
                    <span>{m.display}</span>
                    <span className="search-chip-count">{number(m.count)}</span>
                  </button>
                ))}
              </div>
            )}

            {trimmed.length > 0 && trimmed.length < 3 && (
              <p className="search-modal-status">Type at least 3 characters to search…</p>
            )}

            {trimmed.length >= 3 && (
              <>
                {searching && results.length === 0 && (
                  <p className="search-modal-status">Searching…</p>
                )}

                {error && <p className="search-modal-status">{error}</p>}

                {!error && !searching && results.length === 0 && (
                  <p className="search-modal-status">No findings matched &ldquo;{trimmed}&rdquo;.</p>
                )}

                {results.length > 0 && (
                  <ul className="search-results-list" role="listbox">
                    {results.map((item, idx) => {
                      const selected = idx === activeIndex
                      const path = '/finding/' + item.id
                      return (
                        <li key={item.id} role="option" aria-selected={selected}>
                          <button
                            type="button"
                            className={'search-result-row' + (selected ? ' is-active' : '')}
                            onMouseEnter={() => {
                              setActiveIndex(idx)
                              prefetchRoute(path)
                            }}
                            onFocus={() => prefetchRoute(path)}
                            onClick={() => openPath(path)}
                          >
                            <div className="search-result-main">
                              <div className="search-result-title">{title(item)}</div>
                              <div className="search-result-meta">
                                <span>{item.journal_canonical || item.paper_id}</span>
                                {item.year && <span>· {item.year}</span>}
                                <span>· {label(item.issue_type)}</span>
                              </div>
                            </div>
                            <ArrowUpRight size={15} className="search-result-arrow" aria-hidden="true" />
                          </button>
                        </li>
                      )
                    })}
                  </ul>
                )}

                {total > 0 && (
                  <button
                    type="button"
                    className={
                      'search-see-all' + (activeIndex === results.length ? ' is-active' : '')
                    }
                    onMouseEnter={() => setActiveIndex(results.length)}
                    onClick={submitFullSearch}
                  >
                    <span>View all {number(total)} results</span>
                    <ArrowRight size={15} aria-hidden="true" />
                  </button>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
