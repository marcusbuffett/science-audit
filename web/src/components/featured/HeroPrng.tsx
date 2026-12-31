import { useEffect, useRef, useState } from 'react'

// Finding 11513 · PMC12745692 · PNAS 2025 · Dataset S3 (sd03-original-v1.xlsx).
// All 2,708 values in Fmar_sd and Fterr_sd match R's MT19937 set.seed(123), runif(n, 0.08, 0.18) to 8 d.p.

const TOTAL_ROWS = 2708
const DEFAULT_VISIBLE_ROWS = 8
const ROW_H = 27

function generateSeed123Values(n: number): string[] {
  let seed = 123 >>> 0
  for (let i = 0; i < 51; i++) seed = (Math.imul(69069, seed) + 1) >>> 0
  const mt = new Uint32Array(624)
  for (let i = 0; i < 624; i++) {
    seed = (Math.imul(69069, seed) + 1) >>> 0
    mt[i] = seed
  }
  let mti = 624
  const mag01 = [0, 0x9908b0df >>> 0]
  const nextU32 = () => {
    if (mti >= 624) {
      for (let kk = 0; kk < 227; kk++) {
        const y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7fffffff)
        mt[kk] = (mt[kk + 397] ^ (y >>> 1) ^ mag01[y & 1]) >>> 0
      }
      for (let kk = 227; kk < 623; kk++) {
        const y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7fffffff)
        mt[kk] = (mt[kk - 227] ^ (y >>> 1) ^ mag01[y & 1]) >>> 0
      }
      const y = (mt[623] & 0x80000000) | (mt[0] & 0x7fffffff)
      mt[623] = (mt[396] ^ (y >>> 1) ^ mag01[y & 1]) >>> 0
      mti = 0
    }
    let y = mt[mti++]
    y ^= y >>> 11
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= y >>> 18
    return y >>> 0
  }
  const out = new Array<string>(n)
  for (let i = 0; i < n; i++) {
    out[i] = (0.08 + 0.1 * (nextU32() / 4294967296)).toFixed(8)
  }
  return out
}

const ALL_VALUES = generateSeed123Values(TOTAL_ROWS)

const SLOW_SLOTS = [
  { show: 0.03, evalAt: 0.065 },
  { show: 0.11, evalAt: 0.145 },
  { show: 0.185, evalAt: 0.215 },
  { show: 0.255, evalAt: 0.28 },
  { show: 0.315, evalAt: 0.34 },
]

export function HeroPrng({ progress }: { id?: number; progress: number }) {
  const vpRef = useRef<HTMLDivElement>(null)
  const [visibleRows, setVisibleRows] = useState(DEFAULT_VISIBLE_ROWS)

  useEffect(() => {
    const el = vpRef.current
    if (!el) return
    const update = () => {
      const h = el.clientHeight
      if (h > 0) setVisibleRows(Math.max(4, Math.floor(h / ROW_H)))
    }
    update()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const p = Math.max(0, Math.min(1, progress))
  const maxTop = TOTAL_ROWS - visibleRows

  let scrollTopRow = 0
  let revealCursor = -1
  let evalCursor = -1

  if (p < 0.38) {
    scrollTopRow = 0
    for (let i = 0; i < SLOW_SLOTS.length; i++) {
      if (p >= SLOW_SLOTS[i].show) revealCursor = i
      if (p >= SLOW_SLOTS[i].evalAt) evalCursor = i
    }
  } else if (p < 0.78) {
    const u = (p - 0.38) / 0.4
    const frac = u < 0.8
      ? 0.005 * (u / 0.8) + 0.875 * Math.pow(u / 0.8, 3.4)
      : 0.88 + 0.12 * (1 - Math.pow(1 - (u - 0.8) / 0.2, 2.4))
    scrollTopRow = frac * maxTop
    revealCursor = Math.min(TOTAL_ROWS - 1, Math.floor(scrollTopRow + visibleRows + 0.5))
    evalCursor = Math.min(TOTAL_ROWS - 1, Math.floor(scrollTopRow + visibleRows - 1.7))
  } else {
    scrollTopRow = maxTop
    revealCursor = TOTAL_ROWS - 1
    evalCursor = TOTAL_ROWS - 1
  }

  const firstRow = Math.floor(scrollTopRow)
  const fracY = (scrollTopRow - firstRow) * ROW_H
  const matched = Math.max(0, Math.min(TOTAL_ROWS, evalCursor + 1))
  const done = matched >= TOTAL_ROWS

  const rows: { rowIdx: number; y: number; evaluated: boolean }[] = []
  for (let i = 0; i < visibleRows + 2; i++) {
    const rowIdx = firstRow + i
    if (rowIdx < 0 || rowIdx >= TOTAL_ROWS || rowIdx > revealCursor) continue
    rows.push({
      rowIdx,
      y: i * ROW_H - fracY,
      evaluated: rowIdx <= evalCursor,
    })
  }

  return (
    <div
      className="hero-prng"
      role="img"
      aria-label="Random seed 123 reproduces all 2,708 published uncertainty values to eight decimal places."
    >
      <div className="hero-prng-top">
        <span className="hero-prng-code">
          rand(<b>seed=123</b>)
        </span>
        <span className={`hero-prng-count${done ? ' done' : ''}`}>
          {matched.toLocaleString('en-US')} / {TOTAL_ROWS.toLocaleString('en-US')}
        </span>
      </div>

      <div className="hero-prng-cols" aria-hidden="true">
        <span>Row</span>
        <span>Published</span>
        <span>Generated</span>
        <span />
      </div>

      <div className="hero-prng-vp" ref={vpRef} aria-hidden="true">
        {rows.map(({ rowIdx, y, evaluated }) => (
          <div
            key={rowIdx}
            className="hero-prng-row"
            style={{ transform: `translateY(${y.toFixed(1)}px)` }}
          >
            <span className="hero-prng-idx">{(rowIdx + 1).toLocaleString('en-US')}</span>
            <span>{ALL_VALUES[rowIdx]}</span>
            <span className={evaluated ? 'hero-prng-val' : 'hero-prng-rand'}>
              {evaluated ? ALL_VALUES[rowIdx] : 'rand(seed=123)'}
            </span>
            <span className="hero-prng-chk">{evaluated ? '✓' : ''}</span>
          </div>
        ))}
      </div>

      <div className="hero-prng-foot">
        <span className={`hero-prng-status${done ? ' done' : ''}`}>
          {matched === 0
            ? 'Evaluating rand(seed=123)…'
            : done
              ? 'All 2,708 rows match to 8 decimals'
              : `Row ${matched.toLocaleString('en-US')} matches published value`}
        </span>
        <span className={`hero-prng-badge${done ? ' show' : ''}`}>100% match</span>
      </div>
    </div>
  )
}
