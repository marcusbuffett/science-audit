import { useSyncExternalStore } from 'react'

// The video exporter imports the scene catalog in Node without mounting a player.
let query: MediaQueryList | undefined
function reduced() {
  return query ??= window.matchMedia('(prefers-reduced-motion: reduce)')
}

function subscribe(listener: () => void) {
  const media = reduced()
  media.addEventListener('change', listener)
  return () => media.removeEventListener('change', listener)
}

export function useReducedMotion() {
  return useSyncExternalStore(
    subscribe,
    () => reduced().matches,
    () => false,
  )
}

export function scrollToFindings() {
  document.getElementById('findings')?.scrollIntoView({ behavior: reduced().matches ? 'instant' : 'smooth' })
}
