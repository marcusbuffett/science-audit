type EventData = Record<string, string | number | boolean>

declare global {
  interface Window {
    umami?: {
      track: (event: string, data?: EventData) => void
    }
  }
}

export function trackEvent(event: string, data?: EventData) {
  try {
    window.umami?.track(event, data)
  } catch {
    // Analytics must never interrupt navigation or user actions.
  }
}
