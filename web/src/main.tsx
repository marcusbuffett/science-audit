import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { Search } from 'lucide-react'
import { useRpc } from './api'
import { Home } from './Home'
import { Pipeline } from './Pipeline'
import { Scorecard } from './Scorecard'
import { FindingDetail, PaperDetail, Methodology } from './Details'
import { ExternalLink } from './components/ExternalLink'
import { ForesightLink, ForesightNavLink, initForesight } from './components/ForesightLink'
import { Mark } from './components/Mark'
import { SearchModal } from './components/SearchModal'
import { scrollToFindings } from './motion'
import './style.css'

initForesight()

function Brand() {
  return (
    <ForesightLink className="brand" to="/">
      <Mark />
      Audit Science
    </ForesightLink>
  )
}

function App() {
  const overview = useRpc('stats.overview', {})
  const { pathname, hash, key } = useLocation()
  const [searchOpen, setSearchOpen] = useState(false)
  useEffect(() => {
    if (pathname === '/') document.title = 'Audit Science — What peer review missed'
    else if (pathname === '/scorecard') document.title = 'Journal Scorecard — Audit Science'
    else if (pathname === '/methodology') document.title = 'Methodology — Audit Science'
  }, [pathname])
  useEffect(() => {
    if (hash === '#findings') scrollToFindings()
  }, [key, hash])
  useEffect(() => {
    if (!window.location.hash) window.scrollTo(0, 0)
  }, [pathname])
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const inField =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearchOpen((prev) => !prev)
        return
      }
      if (!inField && !e.metaKey && !e.ctrlKey && !e.altKey && e.key === '/') {
        e.preventDefault()
        setSearchOpen(true)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])
  return (
    <>
      <header>
        <div className="wrap mast">
          <Brand />
          <nav aria-label="Primary">
            <ForesightNavLink to="/#findings">Findings</ForesightNavLink>
            <ForesightNavLink to="/scorecard">Scorecard</ForesightNavLink>
            <ForesightNavLink to="/methodology">Methodology</ForesightNavLink>
            <button
              type="button"
              className="nav-search"
              onClick={() => setSearchOpen(true)}
              aria-label="Search findings (press / or Command+K)"
            >
              <Search size={15} aria-hidden="true" />
              <span className="nav-search-text">Search</span>
            </button>
          </nav>
        </div>
      </header>
      <SearchModal open={searchOpen} onClose={() => setSearchOpen(false)} />
      <main className="wrap">
        <Routes>
          <Route path="/" element={<Home overview={overview} />} />
          <Route path="/pipeline" element={<Pipeline />} />
          <Route path="/scorecard" element={<Scorecard />} />
          <Route path="/explore" element={<Navigate to="/#findings" replace />} />
          <Route path="/methodology" element={<Methodology />} />
          <Route path="/finding/:id" element={<FindingDetail />} />
          <Route path="/paper/:pmcid" element={<PaperDetail />} />
          <Route
            path="*"
            element={
              <div className="status">
                Page not found. <ForesightLink to="/">View findings</ForesightLink>
              </div>
            }
          />
        </Routes>
      </main>
      <footer className="wrap flex flex-col items-start gap-5 md:flex-row md:items-center md:justify-between">
        <Brand />
        <div className="flex flex-col gap-3 sm:flex-row sm:gap-6">
          <ForesightLink to="/scorecard">Journal scorecard</ForesightLink>
          <ForesightLink to="/methodology">How we verify findings ↗</ForesightLink>
          <ExternalLink href="https://github.com/marcusbuffett/science-audit">
            Open-source audit code on GitHub
          </ExternalLink>
        </div>
      </footer>
    </>
  )
}
createRoot(document.getElementById('root')!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
)
