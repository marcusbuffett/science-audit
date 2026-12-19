import { useEffect, useRef, useState } from 'react'
import { useReducedMotion } from '../../motion'

const defaultDurationMs = 5400
const visibilityThreshold = 0.65

export function usePlayback(count: number, durations?: number[]) {
  const grid = useRef<HTMLDivElement>(null)
  const reduced = useReducedMotion()
  const [progress, setProgress] = useState<number[]>(() => Array(count).fill(reduced ? 1 : 0))
  const [visible, setVisible] = useState<boolean[]>([])
  const [priority, setPriority] = useState(0)

  useEffect(() => {
    setProgress(prev => prev.length === count ? prev : Array(count).fill(reduced ? 1 : 0))
  }, [count, reduced])

  useEffect(() => {
    if (reduced) setProgress(values => values.map(() => 1))
  }, [reduced])

  // On narrow screens wait for each illustration to scroll into view.
  useEffect(() => {
    const panels = Array.from(grid.current!.querySelectorAll('.scene'))
    const observer = new IntersectionObserver(entries => {
      setVisible(previous => {
        const next = previous.slice()
        for (const entry of entries) next[panels.indexOf(entry.target)] = entry.intersectionRatio >= visibilityThreshold
        return next
      })
    }, { threshold: visibilityThreshold })
    panels.forEach(panel => observer.observe(panel))
    return () => observer.disconnect()
  }, [count])

  const active = visible[priority] && progress[priority] < 1
    ? priority
    : progress.findIndex((value, i) => visible[i] && value < 1)
  const activeDuration = (active >= 0 && durations?.[active]) || defaultDurationMs
  useEffect(() => {
    if (reduced || active < 0) return
    let frame: number
    let last = performance.now()
    function advance(now: number) {
      // A backgrounded tab should resume where the reader left off.
      const delta = Math.max(0, Math.min(now - last, 100)) / activeDuration
      last = now
      setProgress(values => values.map((p, i) => i === active ? Math.min(1, p + delta) : p))
      frame = requestAnimationFrame(advance)
    }
    frame = requestAnimationFrame(advance)
    return () => cancelAnimationFrame(frame)
  }, [active, activeDuration, reduced])

  function replay(index: number, force = false) {
    if (reduced || (!force && progress[index] !== 1)) return
    setPriority(index)
    setProgress(values => values.map((p, i) => i === index ? 0 : p))
  }

  return { grid, progress, replay }
}
