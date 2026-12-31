import { useState, type FormEvent } from 'react'
import { Check, Link2 } from 'lucide-react'
import { useLocation } from 'react-router-dom'
import { trackEvent } from '../analytics'
import { subscribeNewsletter } from '../api'
import { ExternalLink } from './ExternalLink'
import { ForesightLink } from './ForesightLink'
import { Mark } from './Mark'
import { BlueskyIcon, LinkedInIcon, XIcon, buildShareUrls } from './ShareMenu'

const SITE_SHARE_URL = 'https://audit.science'
const SITE_SHARE_TEXT = 'Audit Science — automated, reproducible checks on published research.'

export function Footer() {
  const { pathname } = useLocation()
  const [email, setEmail] = useState('')
  const [website, setWebsite] = useState('')
  const [status, setStatus] = useState<'idle' | 'submitting' | 'success' | 'error'>('idle')
  const [errorMsg, setErrorMsg] = useState('')
  const [copied, setCopied] = useState(false)

  const links = buildShareUrls(SITE_SHARE_URL, SITE_SHARE_TEXT)

  async function onSubmit(e: FormEvent) {
    e.preventDefault()
    const trimmed = email.trim()
    if (!trimmed) return
    setStatus('submitting')
    setErrorMsg('')
    try {
      await subscribeNewsletter(trimmed, pathname, website)
      trackEvent('newsletter_signup', { source_page: pathname })
      setStatus('success')
      setEmail('')
      setWebsite('')
    } catch (err) {
      setStatus('error')
      setErrorMsg(err instanceof Error ? err.message : 'Couldn’t save your email. Please try again.')
    }
  }

  async function copySiteLink() {
    try {
      await navigator.clipboard.writeText(SITE_SHARE_URL)
      trackEvent('share_click', { target: 'copy_link', placement: 'footer' })
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      setCopied(false)
    }
  }

  return (
    <footer className="wrap footer-colophon">
      <div className="footer-grid">
        <div className="footer-lead">
          <ForesightLink className="brand" to="/">
            <Mark />
            Audit Science
          </ForesightLink>
          <p className="footer-tagline">
            Get an occasional email when we publish notable verified findings or new detectors.
          </p>
          {status === 'success' ? (
            <p className="footer-success" role="status">
              <Check size={15} aria-hidden="true" />
              <span>You’re on the list. We’ll write when there’s something worth reading.</span>
            </p>
          ) : (
            <form className="footer-form" onSubmit={onSubmit} noValidate={false}>
              <label className="sr-only" htmlFor="newsletter-email">
                Email address
              </label>
              <input
                id="newsletter-email"
                className="footer-input"
                type="email"
                name="email"
                autoComplete="email"
                required
                placeholder="you@university.edu"
                value={email}
                onChange={(e) => {
                  setEmail(e.target.value)
                  if (status === 'error') setStatus('idle')
                }}
              />
              <input
                type="text"
                name="website"
                tabIndex={-1}
                autoComplete="off"
                aria-hidden="true"
                className="footer-hp"
                value={website}
                onChange={(e) => setWebsite(e.target.value)}
              />
              <button className="footer-submit" type="submit" disabled={status === 'submitting'}>
                {status === 'submitting' ? 'Saving…' : 'Sign up'}
              </button>
            </form>
          )}
          {status === 'error' && (
            <p className="footer-error" role="alert">
              {errorMsg}
            </p>
          )}
        </div>

        <div className="footer-cols">
          <div>
            <p className="footer-col-head">Explore</p>
            <div className="footer-col-list">
              <ForesightLink to="/#findings">Findings</ForesightLink>
              <ForesightLink to="/scorecard">Scorecard</ForesightLink>
              <ForesightLink to="/methodology">Methodology</ForesightLink>
            </div>
          </div>
          <div>
            <p className="footer-col-head">Project</p>
            <div className="footer-col-list">
              <ExternalLink href="https://github.com/marcusbuffett/science-audit">
                GitHub
              </ExternalLink>
              <a href="/llms.txt">API &amp; llms.txt</a>
              <a href="mailto:audit@audit.science">Report error</a>
            </div>
          </div>
          <div className="footer-col-share">
            <p className="footer-col-head">Share</p>
            <div className="footer-col-list">
              <a
                href={links.x}
                target="_blank"
                rel="noopener noreferrer"
                onClick={() => trackEvent('share_click', { target: 'x', placement: 'footer' })}
              >
                <XIcon />
                <span>Post on X</span>
              </a>
              <a
                href={links.bluesky}
                target="_blank"
                rel="noopener noreferrer"
                onClick={() => trackEvent('share_click', { target: 'bluesky', placement: 'footer' })}
              >
                <BlueskyIcon />
                <span>Bluesky</span>
              </a>
              <a
                href={links.linkedin}
                target="_blank"
                rel="noopener noreferrer"
                onClick={() => trackEvent('share_click', { target: 'linkedin', placement: 'footer' })}
              >
                <LinkedInIcon />
                <span>LinkedIn</span>
              </a>
              <button type="button" className="footer-link-btn" onClick={copySiteLink}>
                {copied ? <Check size={14} aria-hidden="true" /> : <Link2 size={14} aria-hidden="true" />}
                <span>{copied ? 'Copied' : 'Copy link'}</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="footer-bottom">
        <span>Reproducible automated post-publication review.</span>
        <span>audit.science · No spam, unsubscribe anytime</span>
      </div>
    </footer>
  )
}
