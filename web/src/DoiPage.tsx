import { useEffect, useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { ArrowLeft, CheckCircle2, Clock } from 'lucide-react'
import {
  fetchDoiLookup,
  getHydratedDoiLookup,
  isAbortError,
  type DoiLookupResponse,
} from './api'
import { cleanMarkup, number, Status } from './common'
import { ExternalLink } from './components/ExternalLink'
import { ForesightLink } from './components/ForesightLink'

const DOI_RE = /^10\.\d{4,9}\/\S+$/

export function extractDoiFromPathname(pathname: string): string | null {
  let raw = pathname
  if (raw.startsWith('/doi/')) {
    raw = raw.slice('/doi/'.length)
  } else if (raw.startsWith('/')) {
    raw = raw.slice(1)
  }
  try {
    raw = decodeURIComponent(raw)
  } catch {
    // Keep raw path if percent encoding is malformed.
  }
  const trimmed = raw.trim().replace(/\/+$/, '')
  if (!DOI_RE.test(trimmed)) return null
  return trimmed
}

export function DoiPage() {
  const { pathname } = useLocation()
  const navigate = useNavigate()
  const rawDoi = useMemo(() => extractDoiFromPathname(pathname), [pathname])
  const normalized = rawDoi ? rawDoi.toLowerCase() : null

  const [data, setData] = useState<DoiLookupResponse | null>(() =>
    normalized ? (getHydratedDoiLookup(normalized) ?? null) : null,
  )
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState<boolean>(() => Boolean(normalized && !data))

  useEffect(() => {
    if (!normalized) {
      setData(null)
      setError('That does not look like a valid DOI.')
      setLoading(false)
      return
    }
    const hydrated = getHydratedDoiLookup(normalized)
    if (hydrated) {
      setData(hydrated)
      setError(null)
      setLoading(false)
      return
    }
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    fetchDoiLookup(normalized, controller.signal)
      .then((res) => {
        setData(res)
        setLoading(false)
      })
      .catch((err) => {
        if (isAbortError(err)) return
        setError(err instanceof Error ? err.message : 'Couldn’t check this DOI right now.')
        setLoading(false)
      })
    return () => controller.abort()
  }, [normalized])

  useEffect(() => {
    if (data?.status === 'audited_with_findings' && data.paper?.pmcid) {
      navigate(`/paper/${encodeURIComponent(data.paper.pmcid)}`, { replace: true })
    }
  }, [data, navigate])

  useEffect(() => {
    if (!data) return
    if (data.status === 'audited_clean') {
      const heading = data.paper?.title ? cleanMarkup(data.paper.title) : data.doi
      document.title = `${heading} (${data.doi}) — Audited · 0 Findings | Audit Science`
    } else if (data.status === 'not_audited') {
      document.title = `${data.doi} — Not Yet Audited | Audit Science`
    }
  }, [data])

  if (error) return <Status error={error} />
  if (loading || !data) {
    return (
      <div className="inner reading">
        <div className="status">Checking audit record for {rawDoi}…</div>
      </div>
    )
  }

  const paper = data.paper
  const apiUrl =
    '/api/v1/doi/' +
    data.doi
      .split('/')
      .map((s) => encodeURIComponent(s))
      .join('/')

  return (
    <div className="inner reading">
      <div className="fd-topbar mb-6">
        <ForesightLink className="text-link" to="/#findings">
          <ArrowLeft size={16} /> All findings
        </ForesightLink>
      </div>

      <section className="paper">
        <div className="kicker">DOI audit status</div>

        {data.status === 'audited_clean' ? (
          <>
            <h1>{paper?.title ? cleanMarkup(paper.title) : data.doi}</h1>
            {paper && paper.authors.length > 0 && (
              <p className="fd-authors">{paper.authors.join(', ')}</p>
            )}
            <div className="meta">
              {paper?.journal && <b>{paper.journal}</b>}
              {paper?.year && <span>{paper.year}</span>}
              {paper && paper.citations > 0 && <span>{number(paper.citations)} citations</span>}
              <span className="font-mono">{data.doi}</span>
              {paper?.pmcid && <span className="font-mono">{paper.pmcid}</span>}
            </div>

            <div className="notices-stack">
              <div className="notice notice-resolved">
                <strong className="inline-flex items-center gap-1.5">
                  <CheckCircle2 size={15} aria-hidden="true" />
                  Audited · 0 confirmed public findings.
                </strong>{' '}
                <span>
                  This paper has been screened by Audit Science’s automated forensic detectors and
                  currently has no confirmed public findings. Automated screening checks specific
                  reproducible patterns (images, source data spreadsheets, vectors, statistics, and
                  reagents) and does not guarantee that a study is free of errors.
                </span>
              </div>
            </div>
          </>
        ) : (
          <>
            <h1 className="font-mono text-2xl break-all">{data.doi}</h1>
            <div className="notices-stack">
              <div className="notice notice-separate">
                <strong className="inline-flex items-center gap-1.5">
                  <Clock size={15} aria-hidden="true" />
                  Not yet audited.
                </strong>{' '}
                <span>
                  This DOI is not yet in Audit Science’s public audited corpus. We continuously
                  expand open-access and publisher Source Data coverage, prioritizing high-citation
                  and recent flagship studies.
                </span>
              </div>
            </div>
          </>
        )}

        <div className="links">
          <ExternalLink href={'https://doi.org/' + data.doi}>Open at doi.org</ExternalLink>
          {paper?.pmcid && /^PMC\d+$/i.test(paper.pmcid) && (
            <ExternalLink
              href={'https://pmc.ncbi.nlm.nih.gov/articles/' + encodeURIComponent(paper.pmcid) + '/'}
            >
              PubMed Central
            </ExternalLink>
          )}
          <a href={apiUrl} target="_blank" rel="noopener noreferrer">
            JSON API
          </a>
          <ForesightLink to="/methodology">How we audit papers →</ForesightLink>
        </div>
      </section>
    </div>
  )
}
