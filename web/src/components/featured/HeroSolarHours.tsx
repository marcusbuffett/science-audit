// Finding 9130 · PMID36352221 · Nature 2022 · Source Data 'Figure 4g' (Efficiency % over 310 h).
// Rows 85–119 (175.6–270.8 h) repeat rows 2–36 (0.4–38.4 h) bit-for-bit across all 35 readings,
// and all 49 readings from 175.6 h through 310.0 h repeat earlier hours verbatim.

const FIRST_RUN = [
  13.65168, 13.63052, 13.50028, 13.42984, 13.3665, 13.73618, 13.65878,
  13.44745, 13.3912, 13.37714, 13.35953, 13.33838, 13.32432, 13.31025,
  13.31366, 13.30315, 13.29264, 13.28554, 13.29264, 13.28554, 13.27858,
  13.27858, 13.27148, 13.25742, 13.25032, 13.24336, 13.24691, 13.23271,
  13.23271, 13.2293, 13.23626, 13.28909, 13.32787, 13.34889, 13.37005,
]

const LOW = Math.min(...FIRST_RUN)
const SPAN = Math.max(...FIRST_RUN) - LOW
const POINTS = FIRST_RUN.map((v, i) => {
  const x = 24 + (i / (FIRST_RUN.length - 1)) * 312
  const y = 60 - ((v - LOW) / SPAN) * 46
  return `${x.toFixed(1)},${y.toFixed(1)}`
}).join(' ')

const clamp = (n: number) => Math.max(0, Math.min(1, n))
const ease = (t: number) => t * t * (3 - 2 * t)
const seg = (p: number, a: number, b: number) => ease(clamp((p - a) / (b - a)))

export function HeroSolarHours({ progress }: { id?: number; progress: number }) {
  const p = clamp(progress)
  const drawT = seg(p, 0.02, 0.16)
  const mergeT = seg(p, 0.28, 0.43)
  const scanT = clamp((p - 0.47) / 0.31)

  const topY = 26 + 44 * mergeT
  const botY = 114 - 44 * mergeT
  const showCursor = p >= 0.47 && p <= 0.8
  const cursorX = 24 + 312 * scanT
  const matched = Math.round(FIRST_RUN.length * scanT)

  const summary = p < 0.28
    ? 'Two stretches of a 310-hour test'
    : p < 0.47
      ? 'Stacking both curves together'
      : matched < FIRST_RUN.length
        ? `${matched} / ${FIRST_RUN.length} readings identical`
        : '✓  All 49 late-hour readings copied verbatim'

  const sub = p < 0.28
    ? 'Separated by 175 hours'
    : p < 0.47
      ? 'Same efficiency scale'
      : matched < FIRST_RUN.length
        ? 'Exact to 5 decimal places'
        : 'Hours 176–310 repeat earlier hours exactly'

  const complete = matched >= FIRST_RUN.length && p >= 0.47

  return (
    <svg
      viewBox="0 0 360 240"
      width="100%"
      display="block"
      role="img"
      aria-label="In a 310-hour solar cell stability test, hours 176 to 271 repeat hours 0 to 38 verbatim, and all 49 late-hour readings are copied from earlier hours."
      fontFamily='"DM Sans", sans-serif'
      fill="#21172a"
    >
      <text x="24" y="28" fontSize="13" fontWeight="600" fill="#007267">
        Hours 0–38
        <tspan fill="#b13216" opacity={clamp((mergeT - 0.5) * 2)}>
          {' · Hours 176–271'}
        </tspan>
      </text>
      <text x="336" y="28" textAnchor="end" fontFamily='"IBM Plex Mono", monospace' fontSize="9.5" fill="#645f61">
        Solar cell
      </text>

      <line x1="24" y1="104" x2="336" y2="104" stroke="#dcd6c9" opacity={1 - mergeT} />

      <g transform={`translate(0 ${topY.toFixed(1)})`}>
        <polyline
          points={POINTS}
          fill="none"
          stroke="#007267"
          strokeWidth="2.3"
          strokeLinejoin="round"
          strokeLinecap="round"
          pathLength={100}
          strokeDasharray="100"
          strokeDashoffset={100 * (1 - drawT)}
        />
      </g>

      <g transform={`translate(0 ${botY.toFixed(1)})`}>
        <text x="24" y="8" fontSize="13" fontWeight="600" fill="#b13216" opacity={Math.max(0, 1 - mergeT * 1.4)}>
          Hours 176–271
        </text>
        <polyline
          points={POINTS}
          fill="none"
          stroke="#e74a23"
          strokeWidth="1.3"
          strokeLinejoin="round"
          strokeLinecap="round"
          pathLength={100}
          strokeDasharray="100"
          strokeDashoffset={100 * (1 - drawT)}
        />
      </g>

      {showCursor && (
        <line
          x1={cursorX.toFixed(1)}
          y1="68"
          x2={cursorX.toFixed(1)}
          y2="148"
          stroke="#21172a"
          strokeWidth="1"
          strokeDasharray="2 2"
          opacity="0.85"
        />
      )}

      <text x="24" y="198" fontSize="13.5" fontWeight="600" fill={complete ? '#007267' : '#21172a'}>
        {summary}
      </text>
      <text x="24" y="216" fontFamily='"IBM Plex Mono", monospace' fontSize="10.2" fill="#645f61">
        {sub}
      </text>
    </svg>
  )
}
