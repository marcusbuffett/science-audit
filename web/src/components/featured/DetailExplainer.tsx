import { useEffect, useState } from 'react'
import { Pause, Play, RotateCcw } from 'lucide-react'
import type { Item } from '../../api'
import { useReducedMotion } from '../../motion'
import { planScene, renderScenePlan } from './ListScene'

const DURATION_MS = 5400

function formatTime(progress: number) {
  const secs = Math.min(DURATION_MS / 1000, Math.max(0, progress * (DURATION_MS / 1000)))
  return `${secs.toFixed(1)}s`
}

export function DetailExplainer({ finding }: { finding: Item }) {
  const reduced = useReducedMotion()
  const [failed, setFailed] = useState(false)
  const [progress, setProgress] = useState(() => (reduced ? 1 : 0))
  const [playing, setPlaying] = useState(() => !reduced)

  useEffect(() => {
    setFailed(false)
    setProgress(reduced ? 1 : 0)
    setPlaying(!reduced)
  }, [finding.id, reduced])

  useEffect(() => {
    if (!playing) return
    let frame: number
    let last = performance.now()
    function tick(now: number) {
      const delta = Math.max(0, Math.min(now - last, 100)) / DURATION_MS
      last = now
      setProgress((prev) => {
        const next = Math.min(1, prev + delta)
        if (next >= 1) {
          setPlaying(false)
        }
        return next
      })
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing])

  const plan = failed ? null : planScene(finding)
  if (!plan) return null

  const togglePlay = () => {
    if (playing) {
      setPlaying(false)
    } else {
      if (progress >= 0.995) setProgress(0)
      setPlaying(true)
    }
  }

  const replay = () => {
    setProgress(0)
    setPlaying(true)
  }

  const scrub = (value: number) => {
    setPlaying(false)
    setProgress(Math.max(0, Math.min(1, value / 1000)))
  }

  return (
    <section className="fd-card fd-explainer-card" aria-label="Animated finding explainer">
      <div className="fd-explainer-head">
        <div className="fd-kicker">Visual walkthrough</div>
        <span className="fd-explainer-hint">Play or scrub to inspect each step</span>
      </div>
      <div className="fd-explainer-stage">
        <div
          className="scene fd-explainer-scene"
          onClick={togglePlay}
          role="button"
          tabIndex={0}
          aria-label={playing ? 'Pause animated explainer' : 'Play animated explainer'}
          onKeyDown={(e) => {
            if (e.key === ' ' || e.key === 'Enter') {
              e.preventDefault()
              togglePlay()
            }
          }}
        >
          {renderScenePlan(plan, finding, progress, () => setFailed(true))}
          <div className="scene-progress" style={{ transform: `scaleX(${progress})` }} />
        </div>
        <div className="fd-player">
          <button
            type="button"
            className="fd-player-btn"
            onClick={togglePlay}
            aria-label={playing ? 'Pause animation' : progress >= 0.995 ? 'Replay animation' : 'Play animation'}
          >
            {playing ? <Pause size={15} /> : <Play size={15} />}
            <span>{playing ? 'Pause' : progress >= 0.995 ? 'Replay' : 'Play'}</span>
          </button>
          <button
            type="button"
            className="fd-player-icon"
            onClick={replay}
            aria-label="Restart animation from beginning"
            title="Restart"
          >
            <RotateCcw size={15} />
          </button>
          <input
            type="range"
            className="fd-scrubber"
            min={0}
            max={1000}
            value={Math.round(progress * 1000)}
            aria-label="Animation timeline"
            onChange={(e) => scrub(Number(e.target.value))}
          />
          <span className="fd-player-time" aria-hidden="true">
            {formatTime(progress)} / {(DURATION_MS / 1000).toFixed(1)}s
          </span>
        </div>
      </div>
    </section>
  )
}
