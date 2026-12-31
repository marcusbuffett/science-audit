import { ImpactBadge, ImpactCard } from './components/ImpactBadge'
import { AnnotatedText } from './components/AnnotatedText'
import { CodeDiff } from './components/CodeDiff'
import { StructuredVisual } from './components/StructuredVisual'
import { ImageComparator } from './components/ImageComparator'
import { ForesightLink } from './components/ForesightLink'
import { FindingDetailSkeleton, PaperDetailSkeleton } from './components/Skeletons'
import { DetailExplainer } from './components/featured/DetailExplainer'
import { RandomFindingButton } from './components/RandomFindingButton'
import { ShareMenu } from './components/ShareMenu'
import { getReaderBrief, safeHttpsUrl, type AuthorResponse, type ReaderBrief } from './readerBrief'
import { ExternalLink } from './components/ExternalLink'
import { useEffect, useMemo, useState } from 'react'
import { useParams } from 'react-router-dom'
import { ArrowLeft, ArrowUpRight, Check, Copy, Link2 } from 'lucide-react'
import { useRpc, type LinkedPaper, type Paper } from './api'
import { Badges, Card, title, summary, label, number, Status, ProofImage, Related, cleanMarkup } from './common'
import { filterUnseenRelated, getLastFeedUrl, getVisitedPapers, recordVisitedPaper } from './history'

function parseCorrectionNotice(paper: Paper, brief: ReaderBrief | null) {
  if (!paper.has_correction && !brief?.correction_status) return null
  const nd =
    paper.notice_details && typeof paper.notice_details === 'object'
      ? (paper.notice_details as Record<string, unknown>)
      : {}
  const url =
    brief?.correction_url ||
    (typeof nd.url === 'string' && /^https?:\/\//.test(nd.url) ? nd.url : undefined)
  const rawDetail =
    brief?.correction_summary ||
    (typeof nd.pubmed === 'string' ? nd.pubmed : typeof nd.summary === 'string' ? nd.summary : '')

  // Detect separate-issue notices automatically if not explicitly tagged
  let status = brief?.correction_status
  if (!status && rawDetail) {
    if (/\bonly\b|unrelated|separate|other panel|authorship|affiliation|funding/i.test(rawDetail)) {
      status = 'separate_issue'
    }
  }

  return { status, detail: rawDetail, url }
}

function NoticeBanners({
  paper,
  brief,
  placement = 'all',
}: {
  paper: Paper
  brief: ReaderBrief | null
  placement?: 'all' | 'top' | 'source'
}) {
  const corr = parseCorrectionNotice(paper, brief)
  const corrAddressesFinding = corr?.status === 'addresses_this_finding'
  const showRetracted = paper.is_retracted && placement !== 'source'
  const showEoc = paper.has_expression_of_concern && placement !== 'source'
  const showCorr =
    Boolean(corr) &&
    (placement === 'all' ||
      (placement === 'top' && corrAddressesFinding) ||
      (placement === 'source' && !corrAddressesFinding))

  if (!showRetracted && !showEoc && !showCorr) return null

  return (
    <div className={placement === 'source' ? 'notices-stack notices-inline' : 'notices-stack'}>
      {showRetracted && (
        <div className="notice notice-retracted">
          <strong>Retracted paper.</strong> The journal has retracted this article.
        </div>
      )}
      {showEoc && (
        <div className="notice notice-separate">
          <strong>Expression of concern.</strong> The journal has issued an editorial expression of concern for this paper.
        </div>
      )}
      {showCorr && corr && (
        <div
          className={
            corrAddressesFinding ? 'notice notice-resolved' : 'notice notice-separate'
          }
        >
          <strong>
            {corrAddressesFinding
              ? 'Correction published — addresses this finding.'
              : corr.status === 'separate_issue'
                ? 'Correction published for a separate issue — does not address this finding.'
                : 'A correction has been published for this paper.'}
          </strong>{' '}
          {corr.detail && <span>{corr.detail}</span>}{' '}
          {corr.url && (
            <a href={corr.url} target="_blank" rel="noreferrer" className="notice-link">
              Read correction notice ↗
            </a>
          )}
        </div>
      )}
    </div>
  )
}

export function AuthorResponseBanner({ response }: { response?: AuthorResponse | null }) {
  const summaryText = response?.summary.trim()
  if (!response || !summaryText) return null

  const heading =
    response.status === 'correction_pending'
      ? 'Author response — Formal correction pending.'
      : response.status === 'disputed'
        ? 'Author response — Disputed.'
        : 'Author response.'

  const variantClass =
    response.status === 'correction_pending'
      ? 'notice-author-pending'
      : response.status === 'disputed'
        ? 'notice-author-disputed'
        : 'notice-author-responded'

  const attribution = [response.author?.trim(), response.date?.trim()].filter(Boolean).join(' · ')
  const linkUrl = safeHttpsUrl(response.link_url)
  const linkLabel = response.link_label?.trim() || 'View supporting document'

  return (
    <aside className={`notice notice-author ${variantClass}`} aria-label="Author response">
      <div className="notice-author-head">
        <strong>{heading}</strong>
        {attribution && <span className="notice-author-meta">{attribution}</span>}
      </div>
      <p className="notice-author-body">
        {summaryText}
        {linkUrl && (
          <>
            {' '}
            <a href={linkUrl} target="_blank" rel="noreferrer" className="notice-link">
              {linkLabel} ↗
            </a>
          </>
        )}
      </p>
    </aside>
  )
}

function PaperContext({
  paper: p,
  brief = null,
  dossier = false,
  kicker,
}: {
  paper: Paper | LinkedPaper
  brief?: ReaderBrief | null
  dossier?: boolean
  kicker?: string
}) {
  const authors = p.authors
    .map((a) => (typeof a === 'string' ? a : a.name || [a.given, a.family].filter(Boolean).join(' ')))
    .filter(Boolean)
  const linked = 'role' in p
  const Heading = dossier ? 'h1' : linked ? 'h3' : 'h2'
  return (
    <section className={dossier ? 'paper' : 'fd-card fd-source-card'}>
      <div className={dossier ? 'kicker' : 'fd-kicker'}>
        {linked ? (
          <>
            {p.role === 'retracted_source' ? 'Retracted source' : 'Counterpart study'}
            {p.figure_ref.trim() && <span className="normal-case"> · {p.figure_ref.trim()}</span>}
          </>
        ) : (
          kicker || (dossier ? 'Paper dossier' : 'Source paper')
        )}
      </div>
      <Heading>
        {dossier ? (
          cleanMarkup(p.title)
        ) : (
          <ForesightLink to={'/paper/' + p.pmcid}>
            {cleanMarkup(p.title)} <ArrowUpRight size={19} className="inline opacity-60" />
          </ForesightLink>
        )}
      </Heading>
      {authors.length > 0 && <p className="fd-authors">{authors.join(', ')}</p>}
      <div className="meta">
        <b>{p.journal_canonical}</b>
        {p.year && <span>{p.year}</span>}
        <span>{number(p.citations)} citations</span>
        <span className="font-mono">{p.pmcid}</span>
      </div>
      <NoticeBanners paper={p} brief={brief} placement={dossier || linked ? 'all' : 'source'} />
      <div className="links">
        {/^PMC\d+$/i.test(p.pmcid) ? (
          <ExternalLink href={'https://pmc.ncbi.nlm.nih.gov/articles/' + encodeURIComponent(p.pmcid) + '/'}>
            PubMed Central
          </ExternalLink>
        ) : /^PMID(\d+)$/i.test(p.pmcid) ? (
          <ExternalLink href={'https://pubmed.ncbi.nlm.nih.gov/' + p.pmcid.slice(4) + '/'}>
            PubMed
          </ExternalLink>
        ) : null}
        {p.doi && (
          <ExternalLink href={'https://doi.org/' + p.doi.replace(/^https?:\/\/(dx\.)?doi\.org\//, '')}>
            DOI
          </ExternalLink>
        )}
        {p.pubpeer_url && /^https?:\/\//.test(p.pubpeer_url) && (
          <ExternalLink href={p.pubpeer_url}>PubPeer</ExternalLink>
        )}
        {!dossier && <ForesightLink to={'/paper/' + p.pmcid}>Full dossier →</ForesightLink>}
      </div>
    </section>
  )
}

function Script({ script, hash }: { script: string; hash: string | null }) {
  const [message, setMessage] = useState('Copy script')
  async function copy() {
    try {
      await navigator.clipboard.writeText(script)
      setMessage('Copied')
    } catch {
      setMessage('Select the code to copy manually')
    }
  }
  return (
    <>
      <div className="heading">
        <h3>Verification script</h3>
        <button className="text-link" onClick={copy}>
          <Copy size={15} />
          {message}
        </button>
      </div>
      {hash && <p className="hash">SHA-256 · {hash}</p>}
      <pre>{script}</pre>
    </>
  )
}

function Back() {
  const target = getLastFeedUrl()
  const filtered = target.includes('?')
  return (
    <ForesightLink className="text-link" to={target}>
      <ArrowLeft size={16} /> {filtered ? 'Back to results' : 'All findings'}
    </ForesightLink>
  )
}

function CopyLinkButton() {
  const [copied, setCopied] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(window.location.href)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      setCopied(false)
    }
  }
  return (
    <button type="button" className="fd-action-btn" onClick={copy}>
      {copied ? <Check size={14} aria-hidden="true" /> : <Link2 size={14} aria-hidden="true" />}
      <span>{copied ? 'Copied link' : 'Copy link'}</span>
    </button>
  )
}

export function FindingDetail() {
  const { id } = useParams()
  const findingId = Number(id)
  const { data, error } = useRpc('findings.get', { id: findingId })
  const relatedRes = useRpc('findings.related', { id: findingId })
  // Snapshot visited studies once per finding navigation so the related list stays stable while reading.
  const seenBeforeVisit = useMemo(() => getVisitedPapers(), [findingId])

  useEffect(() => {
    if (data?.finding) {
      document.title = `${title(data.finding)} — Audit Science`
    }
  }, [data])

  useEffect(() => {
    if (data?.paper.pmcid) {
      recordVisitedPaper(data.paper.pmcid)
    }
  }, [data?.paper.pmcid])

  const unseenRelated = useMemo(() => {
    if (!relatedRes.data?.items.length || !data) return []
    const excludeCurrent = new Set<string>([
      data.paper.pmcid,
      ...(data.linked_papers?.map((lp) => lp.pmcid) ?? []),
    ])
    return filterUnseenRelated(relatedRes.data.items, seenBeforeVisit, excludeCurrent, 3)
  }, [relatedRes.data, data, seenBeforeVisit])

  if (error) return <Status error={error} />
  if (!data) return <FindingDetailSkeleton />
  const { finding: f, paper, reviews, sibling_findings: siblings } = data
  const linkedStudies = data.linked_papers?.filter((study) => study.pmcid !== f.paper_id) ?? []
  const brief = getReaderBrief(f.evidence_json)
  const glossary = brief?.glossary
  // Track annotated terms per reading flow so each term gets a tooltip on its first appearance
  const seenTerms = new Set<string>()
  const showStaticProofs =
    f.visual_proofs.length > 0 && !brief?.hide_static_proof && !brief?.image_compare
  const severityTone =
    f.effective_severity === 'critical'
      ? 'crimson'
      : f.effective_severity === 'high'
        ? 'amber'
        : 'neutral'
  const hasStudySection = Boolean(brief?.paper_overview)
  const foundText = brief?.what_we_found || f.lay_what_happened || summary(f)

  return (
    <div className="inner reading fd-stack">
      <div className="fd-topbar">
        <Back />
        <div className="fd-topbar-actions">
          <RandomFindingButton
            currentPaperId={paper.pmcid}
            labelText="Random finding"
            className="fd-action-btn"
          />
          <ShareMenu
            url={`https://audit.science/finding/${f.id}`}
            title={title(f)}
            findingId={f.id}
            text={`${title(f)}${
              paper.journal_canonical
                ? ` (${paper.journal_canonical}${paper.year ? ` ${paper.year}` : ''})`
                : ''
            }`}
          />
        </div>
      </div>

      {/* 0. UNIFIED HEADER CARD: Paper first, issue callout paired cleanly underneath */}
      <section className="fd-card fd-hero-card">
        <div className="fd-meta-row">
          {paper.journal_canonical && (
            <ForesightLink
              className="fd-meta-link"
              to={`/?journal=${encodeURIComponent(paper.journal_canonical)}#findings`}
            >
              <strong>{paper.journal_canonical}</strong>
            </ForesightLink>
          )}
          {paper.year && <span>{paper.year}</span>}
          <span>{number(paper.citations)} citations</span>
          {paper.field_canonical && paper.field_canonical !== 'other' ? (
            <ForesightLink
              className="fd-meta-link"
              to={`/?field=${encodeURIComponent(paper.field_canonical)}#findings`}
            >
              {brief?.study_type || label(paper.field_canonical)}
            </ForesightLink>
          ) : (
            brief?.study_type && <span>{brief.study_type}</span>
          )}
          <span className="font-mono">{paper.pmcid}</span>
        </div>
        <h1 className="fd-paper-title">
          <ForesightLink to={'/paper/' + paper.pmcid}>
            {cleanMarkup(paper.title)} <ArrowUpRight size={18} className="inline opacity-55" />
          </ForesightLink>
        </h1>

        <div className={'fd-issue-strip fd-issue-' + severityTone}>
          <Badges item={f}>
            <ImpactBadge grade={paper.impact_grade} />
          </Badges>
          <div className="fd-issue-headline">{title(f)}</div>
        </div>

        {f.effective_verdict !== 'confirmed' && (
          <div className="notice notice-separate mt-4 mb-0">
            <strong>Outside the verified feed.</strong> Review status — {label(f.effective_verdict)}.
          </div>
        )}

        {/* Top notices: only Retracted, Expression of Concern, or corrections addressing THIS finding */}
        <NoticeBanners paper={paper} brief={brief} placement="top" />
        <AuthorResponseBanner response={brief?.author_response} />
      </section>

      {/* Animated explainer video right below the hero card (including paired crops alongside interactive ImageComparator below) */}
      <DetailExplainer finding={f} />

      {/* 1. THE STUDY: What the paper tried to show + 3-step visual experiment map */}
      {hasStudySection && brief && (
        <section className="fd-card">
          <div className="fd-kicker">1 · The study</div>
          <h2>What the paper tried to show</h2>
          <p>
            <AnnotatedText text={brief.paper_overview!} glossary={glossary} seen={seenTerms} />
          </p>
          {!brief.experiment_steps?.length && brief.experiment_context && (
            <p className="mt-3">
              <AnnotatedText text={brief.experiment_context} glossary={glossary} seen={seenTerms} />
            </p>
          )}
          {brief.experiment_steps && brief.experiment_steps.length > 0 && (
            <div className="fd-steps">
              {brief.experiment_steps.map((s, i) => (
                <div key={i} className="fd-step-box">
                  <div className="fd-step-num">{s.step}</div>
                  <div className="fd-step-title">{s.title}</div>
                  <div className="fd-step-desc">
                    <AnnotatedText text={s.detail} glossary={glossary} seen={seenTerms} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* 2. WHAT WE FOUND + VISUAL EVIDENCE INSIDE THE EXACT SAME UNIFIED CARD */}
      <section className="fd-card">
        <div className="fd-kicker">{hasStudySection ? '2 · What we found' : '1 · What we found'}</div>
        <h2>{brief?.what_we_found_title || 'What we found'}</h2>
        <p>
          <AnnotatedText text={foundText} glossary={glossary} seen={seenTerms} />
        </p>

        {brief?.image_compare && <ImageComparator data={brief.image_compare} />}

        {brief?.code_diff && <CodeDiff data={brief.code_diff} />}

        {!brief?.code_diff && brief?.visual && <StructuredVisual data={brief.visual} embedded />}

        {showStaticProofs && (
          <div className="fd-static-proofs">
            {f.visual_proofs.map((proof, i) => (
              <figure key={i} className="ic-box">
                <div className="fd-static-img-wrap">
                  <ProofImage proof={proof} full />
                </div>
                {proof.caption && <figcaption className="ic-caption">{proof.caption}</figcaption>}
              </figure>
            ))}
          </div>
        )}
      </section>

      {/* 3. SCOPE & LIMITS: How much does this actually matter? */}
      <section className="fd-card">
        <div className="fd-kicker">{hasStudySection ? '3 · Scope & limits' : '2 · Scope & limits'}</div>
        <h2>How much does this actually matter?</h2>

        {brief?.scope_explanation ? (
          <div className="fd-scope-prose">
            {brief.scope_explanation.split(/\n\n+/).map((para, i) => (
              <p key={i}>
                <AnnotatedText text={para} glossary={glossary} seen={seenTerms} />
              </p>
            ))}
          </div>
        ) : brief?.innocent_explanation || brief?.why_it_still_matters || brief?.changes_main_conclusion ? (
          <div className="fd-scope-prose">
            {brief.scope_verdict && (
              <p>
                <strong>{brief.scope_verdict}</strong>
              </p>
            )}
            {brief.innocent_explanation && (
              <p>
                <AnnotatedText text={brief.innocent_explanation} glossary={glossary} seen={seenTerms} />
              </p>
            )}
            {brief.why_it_still_matters && (
              <p>
                <AnnotatedText text={brief.why_it_still_matters} glossary={glossary} seen={seenTerms} />
              </p>
            )}
            {!brief.innocent_explanation && brief.changes_main_conclusion && (
              <p>
                <AnnotatedText text={brief.changes_main_conclusion} glossary={glossary} seen={seenTerms} />
              </p>
            )}
            {!brief.why_it_still_matters && brief.rest_of_paper && (
              <p>
                <AnnotatedText text={brief.rest_of_paper} glossary={glossary} seen={seenTerms} />
              </p>
            )}
          </div>
        ) : (
          <div className="fd-scope-prose">
            <p>
              <strong>{label(f.conclusion_impact)}.</strong>{' '}
              <AnnotatedText
                text={
                  f.lay_why_it_matters ||
                  (f.conclusion_impact === 'unknown'
                    ? 'The effect on the overall conclusion has yet to be established.'
                    : '')
                }
                glossary={glossary}
                seen={seenTerms}
              />
            </p>
          </div>
        )}

        {brief?.evidence_map && brief.evidence_map.length > 0 && (
          <div className="fd-evidence-list">
            {brief.evidence_map.map((ev, i) => {
              const isProblem = ev.status === 'affected' || ev.status === 'compromised'
              const rawLabel = (ev.label || '').trim()
              const isShortBadge = rawLabel.length > 0 && rawLabel.length <= 36
              const badgeText = isShortBadge
                ? rawLabel
                : ev.status === 'compromised'
                  ? 'Compromised'
                  : ev.status === 'affected'
                    ? 'Affected'
                    : ev.status === 'unaffected'
                      ? 'Unaffected'
                      : ''
              const longLabel = !isShortBadge && rawLabel ? rawLabel : ''
              return (
                <div
                  key={i}
                  className={
                    'fd-ev-row ' +
                    (!badgeText ? 'fd-ev-row-single ' : '') +
                    (ev.status === 'compromised'
                      ? 'fd-ev-crimson'
                      : ev.status === 'affected'
                        ? 'fd-ev-amber'
                        : '')
                  }
                >
                  <div className="fd-ev-body">
                    <div className="fd-ev-name">{ev.name}</div>
                    {longLabel && <div className="fd-ev-summary">{longLabel}</div>}
                    {ev.detail && <div className="fd-ev-sub">{ev.detail}</div>}
                  </div>
                  {badgeText && (
                    <span
                      className={
                        'fd-ev-badge ' +
                        (ev.status === 'compromised'
                          ? 'fd-ev-badge-crimson'
                          : isProblem
                            ? 'fd-ev-badge-amber'
                            : 'fd-ev-badge-ok')
                      }
                    >
                      {badgeText}
                    </span>
                  )}
                </div>
              )
            })}
          </div>
        )}

        {brief?.what_would_resolve && (
          <div className="fd-settle-box">
            <strong>What would settle this:</strong>{' '}
            <AnnotatedText text={brief.what_would_resolve} glossary={glossary} seen={seenTerms} />
          </div>
        )}
      </section>

      {/* 4. PAPER REACH: How influential this paper is */}
      <ImpactCard
        paper={paper}
        extraRefs={brief?.key_references}
        axisNotes={brief?.influence_notes}
        kicker={hasStudySection ? '4 · Paper reach' : '3 · Paper reach'}
      />

      {/* 5. SOURCE PAPER (separate-issue correction notices live neatly inside here) */}
      <PaperContext
        paper={paper}
        brief={brief}
        kicker={hasStudySection ? '5 · Source paper' : '4 · Source paper'}
      />

      {linkedStudies.length > 0 && (
        <section className="fd-stack fd-linked-studies">
          <h2>Linked studies</h2>
          {linkedStudies.map((study) => (
            <PaperContext key={study.pmcid} paper={study} />
          ))}
        </section>
      )}

      {/* Technical & reproducibility appendix */}
      <details className="technical fd-technical">
        <summary>Technical &amp; reproducibility appendix</summary>
        <h3>{f.title}</h3>
        <p className="whitespace-pre-wrap">{f.summary}</p>
        <h3>Adversarial review</h3>
        {reviews.length === 0 && <p>No review recorded.</p>}
        {reviews.map((r) => (
          <section key={r.id}>
            <b>
              {r.reviewer_model} · {label(r.verdict)} · {label(r.final_severity)}
            </b>
            <p className="whitespace-pre-wrap">{r.rationale}</p>
            <details>
              <summary>Counter-checks</summary>
              <pre>{JSON.stringify(r.counter_checks_json, null, 2)}</pre>
            </details>
          </section>
        ))}
        {f.verification_script && <Script script={f.verification_script} hash={f.verification_sha256} />}
        {f.verification_output && (
          <>
            <h3>Verification output</h3>
            <pre>{f.verification_output}</pre>
          </>
        )}
        <h3>Raw evidence</h3>
        <pre>{JSON.stringify(f.evidence_json, null, 2)}</pre>
      </details>

      {/* 8. Other findings on this paper — ONLY shown when sibling findings exist */}
      {siblings.length > 0 && (
        <section className="fd-related-section" aria-label="Other findings on this paper">
          <div className="fd-related-head">
            <h2>Other findings on this paper</h2>
          </div>
          <div className="fd-related-list">
            {siblings.map((item) => (
              <Card key={item.id} item={item} />
            ))}
          </div>
        </section>
      )}

      {/* 9. Related findings from other studies, excluding papers viewed this session */}
      <section className="fd-related-section" aria-label="Related findings">
        <div className="fd-related-head">
          <div>
            <h2>Related findings</h2>
            <p className="fd-related-sub">
              Similar anomalies and fields across other audited papers — studies you’ve viewed this session are hidden.
            </p>
          </div>
          <RandomFindingButton
            currentPaperId={paper.pmcid}
            labelText="See a random finding"
            className="fd-action-btn"
          />
        </div>
        {unseenRelated.length > 0 ? (
          <div className="fd-related-list">
            {unseenRelated.map((item) => (
              <Card key={item.id} item={item} />
            ))}
          </div>
        ) : relatedRes.isFetching ? (
          <div className="status">Loading related findings…</div>
        ) : (
          <div className="fd-related-empty">
            <span>You’ve already explored the closest related studies in this session.</span>
            <RandomFindingButton
              currentPaperId={paper.pmcid}
              labelText="Jump to a random unseen finding"
              className="fd-action-btn"
            />
          </div>
        )}
      </section>
    </div>
  )
}

export function PaperDetail() {
  const { pmcid } = useParams()
  const { data, error } = useRpc('papers.get', { pmcid: pmcid || '' })
  useEffect(() => {
    if (data?.paper) {
      document.title = `${cleanMarkup(data.paper.title)} — Audit Science`
      recordVisitedPaper(data.paper.pmcid)
    }
  }, [data])
  if (error) return <Status error={error} />
  if (!data) return <PaperDetailSkeleton />
  return (
    <div className="inner reading">
      <div className="fd-topbar mb-6">
        <Back />
        <div className="fd-topbar-actions">
          <CopyLinkButton />
          <RandomFindingButton
            currentPaperId={data.paper.pmcid}
            labelText="Random finding"
            className="fd-action-btn"
          />
        </div>
      </div>
      <PaperContext paper={data.paper} dossier />
      <ImpactCard paper={data.paper} />
      <h2 className="mt-12">Findings</h2>
      <Related
        headline={data.headline_findings}
        diagnostics={[]}
        other={[]}
      />
    </div>
  )
}

export function Methodology() {
  return (
    <article className="inner reading method">
      <span className="kicker">Methodology</span>
      <h1>How we check a paper</h1>
      <p className="lead">
        Every audit starts with a question someone else can test. Do these two images show different
        samples? Can the reported average come from the numbers in the table? Were the values in a
        Source Data spreadsheet measured, copied, or generated?
      </p>
      <h2>From a signal to a finding</h2>
      <p>
        Deterministic scanners screen open-access papers across four areas: image regions within and
        across studies, published Source Data spreadsheets and plotted vectors (checking for
        duplicated, shifted, scaled, formula-driven, or synthetic series), reagent sequences against
        their stated targets, and reported statistics or dependencies on retracted sources. Repeating
        a check on the same inputs gives the same result. A signal alone can still have an ordinary
        explanation, such as a shared control or disclosed simulation.
      </p>
      <p>
        Flagged leads go through two-stage verification. First, an auditor agent downloads the primary
        files from PubMed Central or the publisher, verifies whether the discrepancy reaches the
        published figures or text, reproduces the result with a standalone script, and checks PubMed
        and Crossref for published corrections, expressions of concern, or retractions. Next, an
        independent adversarial reviewer in a fresh session re-checks the primary sources
        and tries to disprove the finding by testing alternative explanations.
      </p>
      <p>
        Only confirmed, high-severity findings are published on this site. Open any finding’s technical
        appendix to inspect the review rationale, counter-checks, available verification script,
        output, and raw evidence. The SHA-256 digest identifies the exact script version.
      </p>
      <h2>What counts as a finding</h2>
      <p>
        <strong>Findings</strong> published on Audit Science are confirmed, reproducible errors that
        either change a reported outcome or undermine a key figure or table. Lower-severity, minor,
        legacy cell-line, and unconfirmed diagnostic notes tracked internally in our database are
        excluded from the public site and counts.
      </p>
      <dl>
        <dt className="critical">Changes outcome</dt>
        <dd>
          The discrepancy directly invalidates a headline claim or central experimental proof—for example,
          undisclosed synthetic or random-number data supplying a primary figure, or an error that flips a
          headline statistical result.
        </dd>
        <dt className="high">Undermines a key figure</dt>
        <dd>
          A serious, verifiable discrepancy compromises a key published figure, table, or supporting panel,
          even where other experiments in the paper remain separate or the overall conclusion is not
          re-estimated.
        </dd>
      </dl>
      <h2>How to read paper influence grades</h2>
      <p>
        Grades run from S (highest) through A, B, C and D. They measure how influential and widely
        used the audited paper is—not the severity of the discrepancy—across clinical care, trials
        and industry R&amp;D, academic citations, and public visibility. Each area is scored out of 10
        based on verifiable references. Newly published findings may appear before their source paper
        has been graded.
      </p>
      <h2>What the numbers mean</h2>
      <p>
        <strong>Papers audited</strong> counts papers screened by our automated scanners across
        open-access corpora and publisher Source Data, not papers reviewed manually end to end. Each{' '}
        <strong>finding</strong> describes one confirmed discrepancy; a single paper can
        have more than one, and cross-paper findings link the counterpart or retracted studies
        involved.
      </p>
      <p>
        The homepage total counts all published findings across audited papers, while the
        feed lists the highest-ranked matching finding per paper. Because the audited
        collection is selective—favoring open-access papers, higher-citation studies, and journals
        that publish Source Data—these counts cannot estimate error rates across science.
      </p>
      <h2>Evidence and intent</h2>
      <p>
        We describe observable contradictions and their possible effect on results. We make no
        allegations about authors’ intent or conduct. Where available, we surface editorial notices
        (corrections, expressions of concern, and retractions) and link existing PubPeer discussions
        so readers can review the original paper and public record alongside each finding.
      </p>
      <Back />
    </article>
  )
}
