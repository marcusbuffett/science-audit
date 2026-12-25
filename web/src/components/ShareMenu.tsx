import { useEffect, useRef, useState } from 'react'
import { Check, Download, Link2, Mail, Share } from 'lucide-react'
import { trackEvent } from '../analytics'

const CLIP_BASE_URL = 'https://storage.googleapis.com/mbuffett-science-audit-public/clips'
const clipExistsCache = new Map<number, boolean>()
const clipChecksInflight = new Map<number, Promise<boolean>>()

function clipUrlForFinding(id: number): string {
  return `${CLIP_BASE_URL}/finding-${id}.mp4`
}

function checkClipAvailable(id: number): Promise<boolean> {
  const cached = clipExistsCache.get(id)
  if (cached !== undefined) return Promise.resolve(cached)
  const inflight = clipChecksInflight.get(id)
  if (inflight) return inflight
  const p = fetch(clipUrlForFinding(id), { method: 'HEAD' })
    .then((res) => {
      const ok = res.ok
      clipExistsCache.set(id, ok)
      return ok
    })
    .catch(() => false)
    .finally(() => {
      clipChecksInflight.delete(id)
    })
  clipChecksInflight.set(id, p)
  return p
}

export function XIcon() {
  return (
    <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true">
      <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
    </svg>
  )
}

export function BlueskyIcon() {
  return (
    <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true">
      <path d="M12 10.8c-1.087-2.114-4.046-6.053-6.798-7.995C2.566.944 1.561 1.266.902 1.565.139 1.908 0 3.08 0 3.768c0 .69.378 5.65.624 6.479.815 2.736 3.713 3.66 6.383 3.364.136-.02.275-.039.415-.056-.138.022-.276.04-.415.056-3.912.58-7.387 2.005-2.83 7.078 5.013 5.19 6.87-1.113 7.823-4.308.953 3.195 2.05 9.271 7.733 4.308 4.267-4.308 1.172-6.498-2.74-7.078a8.741 8.741 0 0 1-.415-.056c.14.017.279.036.415.056 2.67.297 5.568-.628 6.383-3.364.246-.828.624-5.79.624-6.478 0-.69-.139-1.861-.902-2.206-.659-.298-1.664-.62-4.3 1.24C16.046 4.748 13.087 8.687 12 10.8Z" />
    </svg>
  )
}

export function LinkedInIcon() {
  return (
    <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true">
      <path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77z" />
    </svg>
  )
}

export function buildShareUrls(url: string, text: string) {
  const u = encodeURIComponent(url)
  const t = encodeURIComponent(text)
  const bsky = encodeURIComponent(`${text}\n${url}`)
  const subject = encodeURIComponent(text)
  const body = encodeURIComponent(`${text}\n\n${url}`)
  return {
    x: `https://x.com/intent/tweet?text=${t}&url=${u}`,
    bluesky: `https://bsky.app/intent/compose?text=${bsky}`,
    linkedin: `https://www.linkedin.com/sharing/share-offsite/?url=${u}`,
    email: `mailto:?subject=${subject}&body=${body}`,
  }
}

export function ShareMenu({
  url,
  text,
  title,
  findingId,
}: {
  url: string
  text: string
  title: string
  findingId?: number
}) {
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const [hasClip, setHasClip] = useState(() =>
    findingId !== undefined ? clipExistsCache.get(findingId) === true : false,
  )
  const ref = useRef<HTMLDivElement>(null)

  function warmClip() {
    if (findingId === undefined || clipExistsCache.has(findingId)) return
    void checkClipAvailable(findingId).then((ok) => {
      if (ok) setHasClip(true)
    })
  }

  useEffect(() => {
    if (findingId === undefined) return
    setHasClip(clipExistsCache.get(findingId) === true)
  }, [findingId])

  useEffect(() => {
    if (!open) return
    warmClip()
    const onPointer = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onPointer)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onPointer)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  async function onToggle() {
    if (
      typeof window !== 'undefined' &&
      window.matchMedia('(max-width: 640px)').matches &&
      typeof navigator.share === 'function'
    ) {
      try {
        await navigator.share({ title, text, url })
        trackEvent('share_click', {
          target: 'native',
          placement: 'finding',
          ...(findingId !== undefined ? { finding_id: findingId } : {}),
        })
        return
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
      }
    }
    setOpen((prev) => !prev)
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(url)
      trackEvent('share_click', {
        target: 'copy_link',
        placement: 'finding',
        ...(findingId !== undefined ? { finding_id: findingId } : {}),
      })
      setCopied(true)
      window.setTimeout(() => {
        setCopied(false)
        setOpen(false)
      }, 1200)
    } catch {
      setCopied(false)
    }
  }

  const links = buildShareUrls(url, text)

  return (
    <div className="share-anchor" ref={ref}>
      <button
        type="button"
        className={'fd-action-btn' + (open ? ' share-open' : '')}
        aria-haspopup="menu"
        aria-expanded={open}
        onPointerEnter={warmClip}
        onFocus={warmClip}
        onClick={onToggle}
      >
        <Share size={14} aria-hidden="true" />
        <span>Share</span>
      </button>
      {open && (
        <div className="share-menu" role="menu" aria-label="Share this finding">
          <a
            className="share-item"
            role="menuitem"
            href={links.x}
            target="_blank"
            rel="noopener noreferrer"
            onClick={() => {
              trackEvent('share_click', {
                target: 'x',
                placement: 'finding',
                ...(findingId !== undefined ? { finding_id: findingId } : {}),
              })
              setOpen(false)
            }}
          >
            <XIcon />
            <span>Post on X</span>
          </a>
          <a
            className="share-item"
            role="menuitem"
            href={links.bluesky}
            target="_blank"
            rel="noopener noreferrer"
            onClick={() => {
              trackEvent('share_click', {
                target: 'bluesky',
                placement: 'finding',
                ...(findingId !== undefined ? { finding_id: findingId } : {}),
              })
              setOpen(false)
            }}
          >
            <BlueskyIcon />
            <span>Post on Bluesky</span>
          </a>
          <a
            className="share-item"
            role="menuitem"
            href={links.linkedin}
            target="_blank"
            rel="noopener noreferrer"
            onClick={() => {
              trackEvent('share_click', {
                target: 'linkedin',
                placement: 'finding',
                ...(findingId !== undefined ? { finding_id: findingId } : {}),
              })
              setOpen(false)
            }}
          >
            <LinkedInIcon />
            <span>LinkedIn</span>
          </a>
          <a
            className="share-item"
            role="menuitem"
            href={links.email}
            onClick={() => {
              trackEvent('share_click', {
                target: 'email',
                placement: 'finding',
                ...(findingId !== undefined ? { finding_id: findingId } : {}),
              })
              setOpen(false)
            }}
          >
            <Mail size={14} aria-hidden="true" />
            <span>Email</span>
          </a>
          <div className="share-sep" role="separator" />
          <button type="button" className="share-item" role="menuitem" onClick={copyLink}>
            {copied ? <Check size={14} aria-hidden="true" /> : <Link2 size={14} aria-hidden="true" />}
            <span>{copied ? 'Copied link' : 'Copy link'}</span>
          </button>
          {hasClip && findingId !== undefined && (
            <>
              <div className="share-sep" role="separator" />
              <a
                className="share-item"
                role="menuitem"
                href={clipUrlForFinding(findingId)}
                download={`audit-science-finding-${findingId}.mp4`}
                onClick={() => {
                  trackEvent('video_download', { finding_id: findingId })
                  setOpen(false)
                }}
              >
                <Download size={14} aria-hidden="true" />
                <span>Download video</span>
                <span className="share-hint">MP4</span>
              </a>
            </>
          )}
        </div>
      )}
    </div>
  )
}
