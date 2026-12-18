import { useId } from 'react'

// PMC6318225, supplement mmc1.pdf p.10. The standard and high-risk panels
// both place PDF object 1208. Preserve every vertical drop on a 300 × 125 grid.
const observation = 'M0 0H2.57V0.7H3.21V1.39H5.78V2.09H6.42V2.79H6.74V3.49H8.02V4.18H9.63V4.88H9.63V5.58H10.27V6.97H10.27V7.67H12.19V8.36H12.83V9.06H13.16V9.76H16.36V10.46H16.68V11.15H17.65V11.85H17.65V12.55H18.93V13.94H18.93V14.64H20.53V15.33H22.14V16.03H23.74V16.73H26.31V17.43H26.63V18.82H26.63V19.52H26.95V20.21H27.91V20.91H28.24V21.61H29.52V22.3H29.84V23.0H30.16V23.7H31.44V24.63H31.76V26.02H32.09V26.72H32.41V27.42H33.69V28.11H34.33V29.74H34.97V30.44H35.29V31.83H35.61V32.53H36.26V33.22H38.5V34.15H38.82V34.85H40.11V35.55H41.71V36.25H42.35V36.94H43.96V37.87H44.6V38.57H44.92V39.27H45.24V39.96H45.56V40.66H45.88V41.59H46.52V42.29H46.52V42.98H46.52V43.68H50.7V44.61H50.7V45.31H51.66V46.24H54.55V46.93H55.19V47.86H56.15V48.56H56.47V49.49H56.79V50.19H58.07V51.12H59.04V51.81H59.36V52.74H61.28V53.67H63.21V54.37H67.38V55.3H68.34V56.23H69.63V57.16H69.63V57.85H69.95V58.78H70.59V59.71H71.55V60.64H75.72V61.57H79.57V62.5H80.53V63.43H81.18V64.36H81.18V65.29H84.39V66.22H90.16V67.15H91.76V68.08H97.22V69.24H97.54V70.17H97.86V71.33H101.71V72.49H106.52V73.42H106.84V74.58H107.81V75.74H108.13V76.91H109.41V78.07H110.37V79.23H113.26V80.39H114.22V81.55H125.78V82.95H132.83V84.11H142.14V85.5H147.27V86.9H150.8V88.52H152.41V90.15H153.69V91.78H154.33V93.4H165.56V94.8H167.17V96.65H169.09V98.28H171.66V100.37H188.02V102.7H224.28V110.13H300.0'
const lenalidomide = 'M0 0H3.21V0.46H3.53V1.16H7.38V1.63H8.02V2.09H9.3V2.79H12.51V3.25H13.48V3.95H14.44V4.41H15.08V4.88H15.72V5.58H16.36V6.04H17.01V6.51H17.97V7.2H18.93V7.67H25.35V8.36H27.91V8.83H29.84V9.53H32.73V9.99H34.01V10.46H34.65V11.15H34.65V11.62H35.94V12.31H36.9V12.78H38.82V13.48H39.14V13.94H40.75V14.64H41.71V15.33H48.13V15.8H48.13V16.5H48.77V17.19H50.37V17.66H50.37V18.36H51.02V19.05H51.34V19.52H53.26V20.21H54.87V20.91H55.19V21.38H57.11V22.77H59.04V23.47H60.96V24.16H62.25V24.63H62.25V25.33H63.85V26.02H64.17V26.72H65.78V27.42H73.48V28.35H75.08V29.04H77.33V30.44H79.25V31.37H79.89V32.06H80.53V32.76H85.03V33.69H90.8V34.62H92.09V35.32H94.33V36.25H94.33V37.17H98.5V38.1H109.41V39.03H109.73V39.96H112.94V40.89H113.26V42.98H114.22V43.91H118.4V45.07H124.49V46.24H125.13V47.4H125.78V48.56H129.63V49.72H130.59V50.88H130.91V52.28H130.91V53.44H131.23V54.6H139.57V55.99H140.86V57.16H144.06V58.55H148.88V59.71H149.52V61.11H149.84V62.5H150.48V63.66H152.41V65.29H157.86V66.68H162.03V68.31H177.43V70.17H192.51V72.49H194.12V74.81H215.94V78.07H227.49V84.8H300.0'

export function Survival({ progress }: { progress: number }) {
  const clip = useId()
  const t = Math.min(1, Math.max(0, (progress - 0.16) / 0.42))
  const align = t * t * (3 - 2 * t)
  const scan = Math.min(1, Math.max(0, (progress - 0.58) / 0.34))
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Figure S4A. All 109 observation steps and 86 lenalidomide steps match between the standard and high risk groups."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <defs><clipPath id={clip}><rect x="0" y="-3" width={302 * scan} height="130" /></clipPath></defs>
      <text x="18" y="25" fontWeight="600">Progression-free survival</text>
      <text x="342" y="25" textAnchor="end" fill="#716878">Fig. S4A</text>
      {['Standard risk', 'High risk'].map((label, i) => {
        const scale = 0.48 + 0.52 * align
        const x = 180 + (i ? 84 : -84) * (1 - align)
        return (
          <g key={label}>
            <text x={i ? 264 : 96} y="52" textAnchor="middle" fontWeight="600">{label}</text>
            <g transform={`translate(${x - 150 * scale} ${121 - 62.5 * scale}) scale(${scale})`}>
              <path d="M0 0V125H300" stroke="#d8d3c9" fill="none" />
              {[observation, lenalidomide].map((d, j) => (
                <g key={j} fill="none" stroke={j ? '#007267' : '#cb3916'}>
                  <path d={d} strokeWidth={1.8 - 0.3 * align} />
                  <path d={d} strokeWidth="2.1" clipPath={`url(#${clip})`} />
                </g>
              ))}
            </g>
          </g>
        )
      })}
      {align === 1 && (
        <text x="180" y="52" textAnchor="middle" fill="#007267" fontWeight="700">=</text>
      )}
      {scan > 0 && scan < 1 && <path d={`M${30 + scan * 300} 58v126`} stroke="#21172a" />}
      <path d="M18 196H342" stroke="#d8d3c9"/>
      <text x="180" y="222" textAnchor="middle" fontWeight="600" fill={scan === 1 ? '#007267' : '#21172a'}>
        {scan === 1 ? 'All 195 steps match across the two groups' : 'Compare both treatments over 84 months'}
      </text>
    </svg>
  )
}
