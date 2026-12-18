import {
  conversionEnd, currentPairs, curveChecks, diffraction, durability, fiberRatios, filmLines, films, nerveRatios, oxygenSpectra,
  poplarBlocks, recordings, scaled, segments, series, stationary, switching, type Trace,
} from './SeriesData'
import { frontpageACurveChecks, frontpageARecordings, frontpageAScaled } from './SeriesDataFrontpageA'
import { frontpageBCurveChecks } from './SeriesDataFrontpageB'
import { frontpageCCurveChecks, frontpageCScaled } from './SeriesDataFrontpageC'
import { critW2ACurveChecks, critW2ARecordings, critW2AScaled } from './SeriesDataCritW2A'
import { critW2BCurveChecks, critW2BRecordings, critW2BSeries } from './SeriesDataCritW2B'
import { critW3ACurveChecks, critW3ARecordings, critW3AScaled } from './SeriesDataCritW3A'
import { critW3BCurveChecks, critW3BRecordings, critW3BScaled } from './SeriesDataCritW3B'
import { critW4ACurveChecks, critW4ARecordings } from './SeriesDataCritW4A'
import { critW4BCurveChecks, critW4BRecordings, critW4BScaled } from './SeriesDataCritW4B'
import { critW5ACurveChecks, critW5ARecordings, critW5AScaled } from './SeriesDataCritW5A'
import { critW5BCurveChecks, critW5BRecordings, critW5BScaled } from './SeriesDataCritW5B'
import { critW6CurveChecks, critW6Recordings, critW6Scaled, critW6Series } from './SeriesDataCritW6Final'
import { highW1CurveChecks, highW1Recordings, highW1Series } from './SeriesDataHighW1'
import { highW2CurveChecks, highW2Recordings, highW2Series } from './SeriesDataHighW2'
import { highW3CurveChecks, highW3Recordings } from './SeriesDataHighW3'
import { highW4CurveChecks, highW4Recordings, highW4Series } from './SeriesDataHighW4'
import { highW5CurveChecks, highW5Recordings, highW5Series } from './SeriesDataHighW5'
import { critBespoke7CurveChecks, critBespoke7Recordings } from './SeriesDataCritBespoke7'
import { critNatComm4CurveChecks, critNatComm4Recordings, critNatComm4Series } from './SeriesDataCritNatComm4'
import { highBespoke1CurveChecks, highBespoke1Recordings, highBespoke1Scaled } from './SeriesDataHighBespoke1'
import { highBespoke2CurveChecks, highBespoke2Recordings } from './SeriesDataHighBespoke2'
import { highBespoke3CurveChecks, highBespoke3Recordings } from './SeriesDataHighBespoke3'
import { highW6CurveChecks, highW6Recordings } from './SeriesDataHighW6'
import { highW7CurveChecks, highW7Recordings, highW7Series } from './SeriesDataHighW7'
import { highW8CurveChecks, highW8Recordings, highW8Series } from './SeriesDataHighW8'
import { highW9CurveChecks, highW9Recordings, highW9Scaled, highW9Series } from './SeriesDataHighW9'
import { highW10CurveChecks, highW10Recordings, highW10Series } from './SeriesDataHighW10'
import { highW11CurveChecks, highW11Recordings, highW11Series } from './SeriesDataHighW11'
import { highW12CurveChecks, highW12Recordings, highW12Series } from './SeriesDataHighW12'
import { highW13CurveChecks, highW13Recordings, highW13Series } from './SeriesDataHighW13'
import { highW14CurveChecks, highW14Recordings, highW14Series } from './SeriesDataHighW14'
import { highW15CurveChecks, highW15Recordings } from './SeriesDataHighW15'
import { highW16CurveChecks, highW16Recordings, highW16Scaled, highW16Series } from './SeriesDataHighW16'

export const seriesCatalog: Record<number, string> = {
  3724: 'PMC11297324',
  4617: 'PMC9489781',
  4705: 'PMC9992356',
  4169: 'PMC11101624',
  3867: 'PMC10776607',
  3773: 'PMC10776607',
  4650: 'PMC13087277',
  4689: 'PMC13002971',
  3913: 'PMC10923831',
  4688: 'PMC13287712',
  4682: 'PMC13272650',
  4618: 'PMC11528051',
  4391: 'PMC12475134',
  4659: 'PMC12695927',
  4638: 'PMC12868667',
  4749: 'PMC13381748',
  4748: 'PMC12089319',
  4641: 'PMC10356781',
  4573: 'PMC11696154',
  4739: 'PMC11081512',
  4660: 'PMC9259671',
  4708: 'PMC10322970',
  4742: 'PMC11911411',
  4725: 'PMC11126687',
  3415: 'PMC9361972',
  3261: 'PMC5826565',
  3316: 'PMC4297291',
  3305: 'PMC6883167',
  3356: 'PMC10066039',
  1162: 'PMC10086027',
  774: 'PMC9849227',
  3448: 'PMC6715656',
  3452: 'PMC10984943',
  3428: 'PMC7817668',
  3476: 'PMC7998027',
  4132: 'PMC11101624',
  4697: 'PMC8257765',
  4156: 'PMC11303686',
  4699: 'PMC7289805',
  9212: 'DOI_10.1038_s41560-021-00971-x',
  4870: 'PMID34616058',
  9130: 'PMID36352221',
  9138: 'DOI_10.1038_s41560-022-00988-w',
  5059: 'DOI_10.1038_s41560-020-0565-1',
  4869: 'PMID32541938',
  9134: 'PMID38867019',
  9248: 'PMID37198309',
  4639: 'PMC6610088',
  9296: 'DOI_10.1038_s41560-022-01176-6',
  7595: 'DOI_10.1038_s41560-023-01403-8',
  4807: 'DOI_10.1038_s41929-021-00606-0',
  8832: 'DOI_10.1038_s41893-024-01401-y',
  5573: 'PMC8113560',
  8829: 'PMC8828817',
  5030: 'PMC12297561',
  4928: 'PMC8921237',
  4978: 'PMC8192783',
  8389: 'DOI_10.1038_s41929-025-01301-0',
  4988: 'PMC8219694',
  7596: 'PMID33177714',
  5348: 'PMC7509831',
  4785: 'PMC6996924',
  7553: 'PMC11364784',
  4637: 'PMC5746208',
  4647: 'PMC7550609',
  4619: 'PMC12431851',
  8589: 'PMC11319355',
  4963: 'PMC9293904',
  7534: 'PMC11528051',
  4832: 'PMC5798932',
  6345: 'PMC11986044',
  6245: 'PMC12999485',
  4958: 'PMC9705309',
  5387: 'PMC11772831',
  5722: 'PMC12381273',
  5821: 'PMC11742023',
  9325: 'PMC12254486',
  8509: 'PMC12957315',
  4844: 'PMC12417547',
  4892: 'PMC13751312',
  4683: 'PMC13547411',
  4716: 'PMC13458083',
  4695: 'PMC13809208',
  4327: 'PMC12356938',
  9114: 'PMID37845320',
  7680: 'PMC11759686',
  7678: 'PMC12003179',
  7587: 'PMC8498883',
  4756: 'PMC9605972',
  5002: 'PMC7511948',
  4731: 'PMC10896730',
  5493: 'PMC9509359',
  4771: 'PMC12310937',
  4703: 'PMC9485117',
  5468: 'PMC11316083',
  8508: 'PMC12313900',
  4707: 'PMC7442819',
  4712: 'PMC8933005',
  4488: 'PMC11696636',
  9043: 'PMC12559224',
  4709: 'PMC9401628',
  7679: 'PMC11266571',
  4281: 'PMC11790879',
  8926: 'PMID38177680',
  5011: 'PMC11549467',
  8898: 'PMC10713589',
  8512: 'PMC12674167',
  4200: 'PMC11747176',
  4687: 'PMC13194961',
  8510: 'PMC12214956',
  6398: 'PMC12916914',
  4260: 'PMC12552683',
  4841: 'PMC12329784',
  4473: 'PMC12122787',
  6463: 'PMC11178898',
  7522: 'PMC11224242',
  6290: 'PMC11950370',
  4355: 'PMC12008198',
  4487: 'PMC12873140',
  9310: 'PMC11361704',
  4471: 'PMC12130220',
  4674: 'PMC13272650',
  4673: 'PMC13272786',
  7420: 'PMC13657314',
  8613: 'PMC12130461',
  7879: 'PMC7745050',
  8560: 'PMC7216429',
  4670: 'PMC12816756',
  9331: 'PMC10857789',
  9277: 'PMC13130636',
  9358: 'PMC11638888',
  3410: 'PMC12107836',
  5853: 'PMC13550139',
  4754: 'PMC13500827',
  4720: 'PMID31634899',
  6532: 'PMC4922311',
  8720: 'PMC5040167',
  7626: 'PMC6805223',
  8704: 'PMC5823944',
  8719: 'PMC3066567',
  8703: 'PMC7604136',
  3421: 'PMC10322706',
  5373: 'PMID29950726',
  3430: 'PMC7029019',
  9064: 'DOI_10.1038_s41560-021-00923-5',
  7687: 'PMC6710288',
  8708: 'PMC10940690',
  7281: 'PMC7203160',
  9376: 'PMC13375034',
  9375: 'PMC12768267',
  9101: 'PMID33116305',
  9067: 'PMID34290425',
  8724: 'PMC8926923',
  7598: 'DOI_10.1038_s41560-021-00925-3',
  8659: 'PMC10667311',
  7415: 'PMC7713230',
  3439: 'PMC7210277',
  3445: 'PMC6892915',
  8761: 'PMC5161617',
  8723: 'PMC8373821',
  9148: 'PMID29593331',
  8757: 'PMC7000784',
  8727: 'PMC7615267',
  3458: 'PMC9232843',
  4692: 'PMC13620170',
  5312: 'PMC10345109',
  5446: 'PMC10097419',
  5494: 'PMC9840614',
  6394: 'PMC12559222',
  7592: 'PMC4139111',
  9377: 'PMC11849865',
  9389: 'PMID39695208',
  9390: 'DOI_10.1038_s41560-023-01447-w',
  9378: 'PMID35650356',
  9391: 'PMID42951909',
  9257: 'PMID33398123',
  9258: 'PMID30559456',
  9259: 'PMID33053563',
  8755: 'PMC7324591',
  8826: 'PMC5241201',
  8673: 'PMID38326593',
  3446: 'PMC6437193',
  8759: 'PMC5500889',
  9225: 'DOI_10.1038_s41560-023-01438-x',
  8756: 'PMC7833686',
  7383: 'PMC5148611',
  9291: 'PMID32341550',
  8672: 'PMID40065091',
  3461: 'PMC7782846',
  3457: 'PMC11978515',
  5047: 'PMC7712890',
  8769: 'PMC4407272',
  9297: 'DOI_10.1038_s41560-024-01500-2',
  3475: 'PMC7248087',
  5016: 'PMID32541966',
  9402: 'PMC12151384',
  7624: 'PMC12479011',
  8549: 'PMID39548209',
  3414: 'PMC11782535',
  8226: 'PMC11271462',
  3391: 'PMC7232731',
  5574: 'PMC8642554',
  4154: 'PMC10771491',
  4633: 'PMC10220010',
  7501: 'PMC12015117',
  4747: 'PMC9576753',
  8735: 'PMID36329179',
  7966: 'PMC11686271',
  7446: 'PMC6458711',
  5439: 'PMC9763237',
  7503: 'PMC3996535',
  5729: 'PMC7085388',
  7890: 'PMC11408720',
  7520: 'PMC10798983',
  5141: 'PMC9107227',
  5064: 'PMC9107227',
  6287: 'PMC9519457',
  5890: 'PMC12698853',
  4901: 'PMC10036566',
  7519: 'PMC12650760',
  5228: 'PMC7089559',
  8334: 'PMID37735618',
  3393: 'PMC7004305',
  5445: 'PMC12463664',
  3740: 'PMC11476511',
  3401: 'PMC5822643',
  8565: 'PMC11685803',
  9417: 'PMC11623788',
  9411: 'PMC12677779',
  7835: 'PMC11059391',
  7502: 'PMC10226020',
  6326: 'PMC8222383',
  6281: 'PMC7181745',
  7590: 'PMC10978910',
  3721: 'PMC5408464',
  4835: 'PMID31110349',
  5294: 'PMC3175327',
  5889: 'PMID32025031',
  3453: 'PMC4856034',
  6280: 'PMID37037960',
  3387: 'PMC8230447',
  5399: 'PMC10011572',
  7389: 'PMC9935629',
  4700: 'PMC9681849',
  8920: 'PMC12511291',
  5215: 'PMC7904927',
  7427: 'PMC10394088',
  7414: 'PMC11618361',
  9118: 'PMC12589560',
  8857: 'DOI_10.1038_s44160-024-00679-2',
  7340: 'PMC11607078',
  9407: 'PMC6959317',
  9408: 'PMC6506600',
  9409: 'PMC6626051',
  9410: 'PMC7966365',
  9420: 'PMC10745144',
  7336: 'PMC12074999',
  5471: 'PMC7801460',
  4607: 'PMC7206014',
  4594: 'PMC7206014',
  9206: 'PMC11164907',
  7426: 'PMC8115334',
  3386: 'PMC11015607',
  7550: 'PMC10183012',
  4897: 'PMC7007551',
  3469: 'PMC10940965',
  4976: 'PMC9345862',
  3399: 'PMC7431437',
  7754: 'PMC5811339',
  3408: 'PMC7196145',
  7666: 'PMC9192689',
  6402: 'PMC9187746',
  4848: 'PMC11750723',
  7418: 'PMC11247100',
  3390: 'PMC5370374',
  3389: 'PMC5912002',
  5205: 'PMC6245514',
  7288: 'PMC11269190',
  3464: 'PMC9855428',
  3395: 'PMC6593451',
  3396: 'PMC6483579',
  8776: 'DOI_10.1038_s44160-024-00569-7',
  8622: 'PMC11695925',
  8571: 'PMC12049472',
  4651: 'PMC6560083',
  3758: 'PMC7248708',
  3404: 'PMC8714111',
  8236: 'PMC11543986',
  5475: 'PMC11570622',
}

const teal = '#007267'
const orange = '#e74a23'
const muted = '#716878'

function ease(p: number, start: number, end: number) {
  const t = Math.max(0, Math.min(1, (p - start) / (end - start)))
  return t * t * (3 - 2 * t)
}

// PMC6883167, Fig 4d B4:AN28 = Fig 4e B6:AN30. Three wells per dose.
// Show the example pair first, then reveal all 39 matched columns.
const wells = Array.from({ length: 39 }, (_, i) =>
  `M${22 + i * 8 + Math.floor(i / 3)} 151v39`)

function Overlay({ data, p, showWells }: { data: Trace; p: number; showWells: boolean }) {
  const align = ease(p, 0.22, 0.62)
  const scan = ease(p, 0.62, 0.88)
  const expand = showWells ? ease(p, 0.53, 0.68) : 0
  const count = Math.floor(ease(p, 0.67, 0.88) * wells.length)
  const height = data.shift ? 100 * data.span / (data.span + data.shift) : 42
  const offset = (100 - height) * (1 - align)
  return (
    <>
      <g fontWeight="600">
        <path d="M20 47H38" stroke={teal} strokeWidth="2" />
        <text x="45" y="52">{data.a}</text>
        <path d="M182 47H200" stroke={orange} strokeWidth="2" />
        <text x="207" y="52">{data.b}{data.shift && align === 1 ? ' + ' + data.shiftLabel : ''}</text>
      </g>
      <g transform={`translate(0 ${26 * expand}) scale(1 ${1 - 0.42 * expand})`}>
        {[20, 100, 180, 260, 340].map(x => (
          <path key={x} d={`M${x} 64V168`} stroke="#dfd8cd" strokeDasharray="2 4" />
        ))}
        <path d="M20 115H340" stroke="#d4cdbc" opacity={1 - align} />
        {[teal, orange].map((color, i) => (
          <polyline key={color} points={data.points}
            transform={`translate(0 ${66 + i * offset}) scale(1 ${data.shift ? height / 100 : 1 - offset / 100})`}
            fill="none" stroke={color} strokeWidth={i ? 1.1 : 1.25 + 0.85 * align}
            vectorEffect="non-scaling-stroke" strokeLinejoin="round" strokeLinecap="round"
            opacity={0.6 + 0.4 * ease(p, 0, 0.22)} />
        ))}
        {scan > 0 && scan < 1 && <path d={`M${20 + 320 * scan} 62v108`} stroke="#21172a" />}
      </g>
      {showWells && <g opacity={expand}>
        <text x="20" y="143" fill={muted} fontSize="13">39 wells × 25 time points</text>
        <text x="340" y="143" textAnchor="end" fontFamily="IBM Plex Mono, monospace" fill={teal}>{25 * count} / 975</text>
        <g strokeWidth="5.5" strokeDasharray="1.1 0.46">
          <path d={wells.join('')} stroke="#d4cdbc" />
          <path d={wells.slice(0, count).join('')} stroke={teal} />
        </g>
      </g>}
      <g fontSize="13" fill={muted} opacity={1 - expand}>
        <text x="20" y="186">{data.left}</text>
        <text x="340" y="186" textAnchor="end">{data.right}</text>
      </g>
    </>
  )
}

function Recordings({ data, progress }: { data: NonNullable<typeof recordings[number]>; progress: number }) {
  const { plots, title, result } = data
  const rowHeight = 164 / plots.length
  const common = plots.every(p => p.labels[0] === plots[0].labels[0] && p.labels[1] === plots[0].labels[1])
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${plots.map(p => p.labels.join(' and ')).join('. ')}. ${result}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="24" fontWeight="650">{title}</text>
      {plots.map(({ labels, points }, i) => {
        const y = 34 + i * rowHeight
        const offset = 0.32 * i / plots.length
        const align = ease(progress, 0.1 + offset, 0.36 + offset) - ease(progress, 0.7, 0.91)
        const matched = progress >= 0.36 + offset
        const labelHeight = i === 0 || !common ? 18 : 0
        return (
          <g key={i} transform={`translate(0 ${y})`}>
            <path d="M18 0H342" stroke="#dfd8cd" />
            {labels.map((label, j) => {
              const color = j ? orange : teal
              const h = rowHeight - labelHeight - 10
              const x = j ? 209 - 94 * align : 21 + 94 * align
              return (
                <g key={j}>
                  {labelHeight > 0 && <text x={j ? 274 : 86} y="14" textAnchor="middle" fill={color}
                    fontWeight="600" fontSize="13">{label}</text>}
                  <g transform={`translate(${x} ${labelHeight + 4})`}>
                    {data.marks === 'dots' ? (
                      <path d={points.map(([cx, cy]) => `M${cx.toFixed(2)} ${(cy * h).toFixed(2)}h0.01`).join('')}
                        stroke={color} strokeWidth={j ? 1.8 : 1.8 + 1.0 * align} strokeLinecap="round" />
                    ) : (
                      <polyline points={points.map(([cx, cy]) => `${cx.toFixed(2)},${(cy * h).toFixed(2)}`).join(' ')}
                        stroke={color} strokeWidth={j ? 1.05 : 1.15 + 0.8 * align} fill="none" strokeLinejoin="round"
                        strokeLinecap="round" />
                    )}
                  </g>
                </g>
              )
            })}
            <text x="180" y={(rowHeight + labelHeight) / 2 + 5} fontWeight="700" fontSize="20"
              opacity={1 - ease(align, 0, 0.2)} textAnchor="middle" fill={matched ? teal : muted}>{matched ? '=' : '?'}</text>
          </g>
        )
      })}
      <path d="M18 199H342" stroke="#d4cdbc" />
      <text x="18" y="224" fill={teal} fontWeight="600">{progress < 0.65 ? 'Compare each pair of readings' : result}</text>
    </svg>
  )
}

function ScaledLines({ lines, scales, last, low, high, align, width = 148, height = 86 }: {
  lines: string[]; scales: number[]; last: number; low: number; high: number; align: number
  width?: number; height?: number
}) {
  return lines.map((points, j) => {
    const factor = 1 + align * (scales[j] - 1)
    return (
      <polyline key={j} points={points} fill="none" stroke={j ? orange : teal}
        transform={`scale(${width / last} ${height / (high - low)}) translate(0 ${high}) scale(1 ${-factor})`}
        strokeWidth={j ? (height <= 45 ? 0.95 : 1.05) : (height <= 45 ? 1.15 + 0.65 * align : 1.25 + 0.85 * align)} vectorEffect="non-scaling-stroke"
        strokeLinejoin="round" strokeLinecap="round" />
    )
  })
}

function Scaled({ data, progress }: { data: NonNullable<typeof scaled[number]>; progress: number }) {
  const align = ease(progress, 0.2, 0.64)
  const scan = ease(progress, 0.64, 0.85)
  const { title, a, b, operation, result, tolerance, scales, plots } = data
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${a} and ${b}. ${operation}. ${plots.map(p => p.label).join(', ')}. ${result}. ${tolerance}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="24" fontSize="15" fontWeight="650">{title}</text>
      <path d="M20 45h18" stroke={teal} strokeWidth="2" />
      <text x="45" y="50" fontWeight="600">{a}</text>
      <path d="M158 45h18" stroke={orange} strokeWidth="2" />
      <text x="183" y="50" fontWeight="600">{align === 1 ? data.scaledLabel : b}</text>
      {plots.map(({ label, last, low, high, lines }, i) => (
        <g key={label} transform={`translate(${20 + i * 172} 65)`}>
          <path d="M0 0V86H148" stroke="#d4cdbc" fill="none" />
          <path d="M0 43H148" stroke="#dfd8cd" strokeDasharray="2 4" />
          <ScaledLines lines={lines} last={last} low={low} high={high} align={align}
            scales={typeof scales === 'function' ? scales(i) : scales} />
          {scan > 0 && scan < 1 && <path d={`M${148 * scan} 0v86`} stroke="#21172a" />}
          <text x="74" y="106" textAnchor="middle" fontSize="13" fill={muted}>{label}</text>
        </g>
      ))}
      <path d="M20 183H340" stroke="#d4cdbc" />
      <path d="M20 183H340" stroke={teal} strokeWidth="2" pathLength="1"
        strokeDasharray="1" strokeDashoffset={1 - ease(progress, 0, 0.85)} />
      <text x="20" y="205" fontWeight="600" fill={scan === 1 ? teal : muted}>{scan === 1 ? result : operation}</text>
      <text x="20" y="225" fontSize="13" opacity={scan}>{tolerance}</text>
    </svg>
  )
}

function CurrentPairs({ progress }: { progress: number }) {
  const summary = currentPairs.map(({ source, target, p, q, count }) =>
    `${source} times ${p}/${q} matches ${target} at all ${count} shared readings`).join('. ')
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`Current curves by figure and column, within rounding. ${summary}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="21" fontWeight="650" fontSize="15">Six pairs of current curves</text>
      <text x="342" y="21" textAnchor="end" fontSize="13" fill={muted}>Figure · column</text>
      <g fontSize="13" fontWeight="600">
        <text x="18" y="43" fill="#cb3916">Source × factor</text>
        <text x="232" y="43" fill={teal}>Target</text>
        <text x="342" y="43" textAnchor="end">Matches</text>
      </g>
      {currentPairs.map(({ source, target, p, q, count, low, high, lines }, i) => {
        const start = 0.07 + 0.09 * i
        const align = ease(progress, start, start + 0.22)
        // Zoom both curves together once aligned so small currents stay visible.
        const range = 1 + (Math.min(1, p / q) - 1) * ease(progress, start + 0.22, start + 0.34)
        return (
          <g key={source} transform={`translate(18 ${49 + 27 * i})`}>
            <path d="M0 0H324" stroke="#dfd8cd" />
            <text y="18" fill="#cb3916" fontWeight="600">{source}</text>
            <text x="47" y="18">× {p}/{q}</text>
            <g transform="translate(107 4)">
              <ScaledLines lines={lines} scales={[1, p / q]} last={count - 1}
                low={low * range} high={high * range} width={96} height={19} align={align} />
            </g>
            <text x="214" y="18" fill={teal} fontWeight="600">{target}</text>
            <text x="324" y="18" textAnchor="end" fill={teal} fontWeight="650"
              opacity={ease(progress, start + 0.22, start + 0.34)}>{count.toLocaleString('en-US')}</text>
          </g>
        )
      })}
      <path d="M18 211H342" stroke="#d4cdbc" />
      <text x="18" y="230" fontWeight="600" fill={progress >= 0.86 ? teal : muted}>
        {progress >= 0.86 ? 'All shared readings agree within rounding' : 'Scale each source to compare the curves'}
      </text>
    </svg>
  )
}

function OxygenSpectra({ progress }: { progress: number }) {
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="O 1s spectra. Fig. 1C e-CN times 1.05 and 1.02 matches dark e-FCN and dark e-CN. Fig. 1C e-FCN times 0.95 and 0.92 matches light e-FCN and light e-CN. Each matches at 667 energies within 0.000501."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="22" fontWeight="650">O 1s</text>
      <path d="M68 17h16" stroke={orange} strokeWidth="2" />
      <text x="90" y="22">Fig. 1C × factor</text>
      <path d="M198 17h16" stroke={teal} strokeWidth="2" />
      <text x="220" y="22">Dark or light test</text>
      <g textAnchor="middle" fontWeight="600">
        <text x="144" y="45">e-CN → dark</text>
        <text x="278" y="45">e-FCN → light</text>
      </g>
      {['e-FCN', 'e-CN'].map((label, i) => (
        <g key={label} transform={`translate(20 ${78 + 68 * i})`}>
          <text fontSize="13" fill={muted}>{i ? 'S20C' : 'Fig. 5E'}</text>
          <text y="18" fontWeight="600">{label}</text>
        </g>
      ))}
      {oxygenSpectra.map(({ factor, low, high, lines }, i) => {
        const start = 0.1 + i * 0.14
        const align = ease(progress, start, start + 0.28)
        return (
          <g key={factor} transform={`translate(${84 + 134 * (i % 2)} ${65 + 68 * Math.floor(i / 2)})`}>
            <path d="M0 44H120" stroke="#d4cdbc" />
            <ScaledLines lines={lines} scales={[1, factor]} last={666} low={low} high={high}
              width={120} height={44} align={align} />
            <text x="60" y="-4" textAnchor="middle" fontWeight="650" fill="#cb3916">× {factor}</text>
          </g>
        )
      })}
      <path d="M20 186H340" stroke="#d4cdbc" />
      <text x="20" y="206" fontWeight="600" fill={progress >= 0.8 ? teal : muted}>
        {progress >= 0.8 ? 'All four spectra match at each of 667 energies' : 'Scale the two Fig. 1C spectra for each test'}
      </text>
      <text x="20" y="225" fontSize="13" opacity={ease(progress, 0.76, 0.85)}>Raw intensities agree within 0.000501</text>
    </svg>
  )
}

function Diffraction({ progress }: { progress: number }) {
  const align = ease(progress, 0.18, 0.60)
  const scan = ease(progress, 0.60, 0.86)
  // S and O span one intensity unit each, with a two-unit stacking offset.
  // Remove that offset and the 0.045° angle difference, then expand both together.
  const height = 92 / (3 - 2 * scan)
  const width = 320 / (75 + 0.045)
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Fig. 1e. Bleached WO₃. All 3,751 intensities at 15 nm match 60 nm after removing the two-unit stacking offset. The 15 nm angles are 0.045° larger. Only 4 of 3,751 intensities at 30 nm match 60 nm."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="23" fontWeight="650">Fig. 1e · Bleached WO₃ diffraction</text>
      <path d="M20 42h18" stroke={teal} strokeWidth="2" />
      <text x="44" y="47">60 nm</text>
      <path d="M118 42h18" stroke={orange} strokeWidth="2" />
      <text x="142" y="47">15 nm · +2 units, +0.045°</text>
      {[teal, orange].map((color, i) => (
        <polyline key={color} points={diffraction} fill="none" stroke={color}
          transform={`translate(${20 + i * 0.045 * width * (1 - align)} ${151 - i * 2 * height * (1 - align)}) scale(${0.02 * width} ${-height})`}
          strokeWidth={i ? 1.05 : 1.2 + 0.85 * align} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      ))}
      {scan > 0 && scan < 1 && <path d={`M${20 + 320 * scan} 56v99`} stroke="#21172a" />}
      <g fill={muted} fontSize="13">
        <text x="20" y="173">3.738°</text>
        <text x="180" y="173" textAnchor="middle">60 nm angle scale</text>
        <text x="340" y="173" textAnchor="end">78.738°</text>
      </g>
      <path d="M20 184H340" stroke="#d4cdbc" />
      <text x="20" y="205" fontWeight="600" fill={scan === 1 ? teal : muted}>
        {scan === 1 ? 'All 3,751 intensities match after alignment' : 'Subtract 2 intensity units and 0.045° at 15 nm'}
      </text>
      <text x="20" y="225" fontSize="13" opacity={scan}>30 nm vs 60 nm · only 4 of 3,751 match</text>
    </svg>
  )
}

const shiftedCount = segments.reduce((sum, segment) => sum + segment.count, 0)

function Coherence({ progress }: { progress: number }) {
  const stage = progress < 0.33 ? 0 : progress < 0.59 ? 1 : progress < 0.82 ? 2 : 3
  const steps = [
    ['Female NCL0243 · add 0.10 to 14 values', 'Move the segment 11 frequency bins left'],
    ['Female NCL0246 · add 0.07 to 22 values', 'Move the segment 17 frequency bins right'],
    ['Four shorter segments · 14 more values', 'Add a constant to each at the same frequencies'],
    [`${shiftedCount} of 101 match within 10⁻¹⁵ after shifts`, '36 at different frequencies, 14 at the same ones'],
  ]
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Supp. Fig. 4Ai. Six stationary coherence segments from three female rats match 50 of the male rat’s 101 values within 10⁻¹⁵ after adding constants. Two segments also shift in frequency."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="22" fontWeight="650">Supp. Fig. 4Ai · Stationary coherence</text>
      <path d="M20 40h18" stroke={teal} strokeWidth="2" />
      <text x="45" y="45">Male NCL0248</text>
      <path d="M164 40h18" stroke={orange} strokeWidth="2" />
      <text x="189" y="45">Female rats’ traces</text>
      <g stroke="#dfd8cd" strokeDasharray="2 4">
        {[20, 100, 180, 260, 340].map(x => <path key={x} d={`M${x} 55v101`} />)}
      </g>
      <g fill="none" strokeLinejoin="round" strokeLinecap="round">
        <polyline points={stationary} stroke={teal} strokeWidth="2.1" />
        {segments.map(({ points, dx, dy }, i) => {
          const start = [0.09, 0.38, 0.63][Math.min(i, 2)]
          const align = ease(progress, start, start + 0.18)
          return <polyline key={i} points={points} stroke={orange} strokeWidth="1.1"
            opacity={ease(progress, start - 0.09, start)}
            transform={`translate(${dx * align} ${dy * align})`} />
        })}
      </g>
      <text x="180" y="142" textAnchor="middle" fontWeight="600" opacity={ease(progress, 0.81, 0.88)}>
        Six segments from three female rats
      </text>
      <g fontSize="13" fill={muted}>
        <text x="20" y="174">0.98 Hz</text>
        <text x="340" y="174" textAnchor="end">49.80 Hz</text>
      </g>
      <path d="M20 184H340" stroke="#d4cdbc" />
      <text x="20" y="205" fontWeight="600" fill={stage === 3 ? teal : undefined}>{steps[stage][0]}</text>
      <text x="20" y="225" fontSize="13">{steps[stage][1]}</text>
    </svg>
  )
}

const filmMatches = films.filter(row => row.match).length

function Resistance({ progress }: { progress: number }) {
  const index = Math.round(ease(progress, 0.08, 0.85) * (films.length - 1))
  const row = films[index]
  const done = index === films.length - 1
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Heating resistance on a log scale. The transferred 8-cycle film in Fig. 4d and the as-grown 10-cycle film in Supp. Fig. 17a match at 15 of 26 temperatures, including all nine from 82 to 120 °C. Eleven readings differ."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="22" fontWeight="650">Heating · Sheet resistance (Ω/□, log scale)</text>
      <g fontSize="13" fontWeight="600">
        <path d="M20 40h14" stroke={teal} strokeWidth="2" />
        <text x="40" y="45">4d · Transferred</text>
        <path d="M159 40h14" stroke={orange} strokeWidth="2" />
        <text x="179" y="45">S17a · As-grown, 10 cycles</text>
      </g>
      <path d="M20 61H340M20 103H340M20 145H340" stroke="#dfd8cd" strokeDasharray="2 4" />
      {filmLines.map((points, i) => (
        <polyline key={i} points={points} fill="none" stroke={i ? orange : teal} strokeWidth={i ? 1.1 : 2.1}
          strokeLinejoin="round" strokeLinecap="round" />
      ))}
      <path d={`M${row.x} 56V152`} stroke="#21172a" />
      {films.map(({ x, match }, i) => (
        <g key={i} transform={`translate(${x} 160)`}>
          {i > index ? <circle r="2" fill="#d4cdbc" /> : match ? <circle r="2.9" fill={teal} /> :
            <path d="M-2.5 -2.5L2.5 2.5M-2.5 2.5L2.5 -2.5" stroke="#21172a" strokeWidth="1.6" />}
        </g>
      ))}
      <g fontSize="13" fill={muted}>
        <text x="20" y="181">25 °C</text>
        <text x={films[17].x} y="181" textAnchor="middle">82 °C</text>
        <text x="340" y="181" textAnchor="end">120 °C</text>
      </g>
      <text x="20" y="204" fontFamily="IBM Plex Mono, monospace">
        {row.temperature} °C<tspan x="110" fill={teal}>{row.transferred}</tspan>
        <tspan x="196">{row.match ? '=' : '≠'}</tspan><tspan x="223">{row.grown}</tspan>
      </text>
      <g fontWeight="600">
        <text x="20" y="226" fill={teal}>● {done ? `${filmMatches} of ${films.length} match exactly` : 'Same reading'}</text>
        <text x="340" y="226" textAnchor="end">× {done ? `${films.length - filmMatches} differ` : 'Different readings'}</text>
      </g>
    </svg>
  )
}

function Durability({ progress }: { progress: number }) {
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Fig. 1d. In reading order, all 21 powder conversion readings at 779–919 h are one percentage point below those at 636–765 h. All 21 shaped catalyst selectivities at 5–63 h are two points below powder at 6–126 h. The last 12 conversion steps in the workbook each drop 0.0152 percentage points."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="21" fontWeight="650">Fig. 1d · Catalyst source data</text>
      <text x="340" y="21" textAnchor="end" fill={muted} fontSize="13">In reading order</text>
      {durability.map(({ title, labels, lines, firstY, rise, example, result }, i) => {
        const phase = progress - 0.34 * i
        const align = ease(phase, 0.16, 0.30) - ease(phase, 0.39, 0.50)
        const showFirst = phase >= 0 && phase < 0.30
        return (
          <g key={title} transform={`translate(0 ${42 + 88 * i})`}>
            <text x="20" fontWeight="600">{title}</text>
            {showFirst && <text x="340" textAnchor="end" fontSize="13" fontFamily="IBM Plex Mono, monospace">
              {example}
            </text>}
            {phase >= 0.30 && <text x="340" textAnchor="end" fill={teal} fontWeight="600">{result}</text>}
            {lines.map((points, j) => {
              const color = j ? orange : teal
              return (
                <g key={j}>
                  <g transform={`translate(${j ? 188 : 20} 14)`}>
                    <path d="M0 0h14" stroke={color} strokeWidth="2" />
                    <text x="20" y="4" fontSize="13">{labels[j]}</text>
                  </g>
                  <g transform={`translate(0 ${27 - j * rise * align})`}>
                    <polyline points={points} stroke={color} strokeWidth={j ? 1.1 : 1.25 + 0.85 * align}
                      fill="none" strokeLinejoin="round" strokeLinecap="round" />
                    {showFirst && <circle cx="20" cy={firstY[j]} r="3" fill={color} />}
                  </g>
                </g>
              )
            })}
          </g>
        )
      })}
      <path d="M20 211H340" stroke="#d4cdbc" />
      <text x="20" y="229" fontSize="13" opacity={ease(progress, 0.79, 0.87)}>
        Conversion ends with {conversionEnd.steps} drops of {conversionEnd.drop} points
      </text>
    </svg>
  )
}

function Switching({ progress }: { progress: number }) {
  const { points, cycles, cycleLag, pairs, lower, higher, other } = switching
  const last = cycles[0].values.length - 1
  const index = Math.round(last * ease(progress, 0.32, 0.77))
  const summary = ease(progress, 0.74, 0.86)
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Fig. 4c. Light transmission repeats for 76 consecutive readings across three switching cycles. Cycle 2 is 0.12 percentage points below cycle 1 and cycle 3 is 0.06 above cycle 2. Across all 298 pairs 203 rows apart, 185 drop by 0.12 and 79 rise by 0.06 within 10⁻¹³ points. The other 34 differ."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="22" fontWeight="650">Fig. 4c · Light transmission at 633 nm</text>
      <text x="340" y="22" textAnchor="end" fill={muted} fontSize="13">32.80 s</text>
      <polyline points={points} fill="none" stroke="#a09995" strokeWidth="1.15" strokeLinejoin="round" />
      {cycles.map((cycle, i) => {
        const x = 58 + 122 * i
        const reveal = i === 0 ? 1 : ease(progress, 0.04 + (i - 1) * 0.14, 0.17 + (i - 1) * 0.14)
        const [cx, cy] = cycle.points[index].split(',')
        return (
          <g key={i}>
            <text x={x} y="97" textAnchor="middle" fontWeight="600">Cycle {i + 1}</text>
            <g opacity={reveal}>
              <polyline points={cycle.points.slice(0, index + 1).join(' ')} stroke={teal} strokeWidth="2.0" fill="none" />
              <circle cx={cx} cy={cy} r="2.6" fill={orange} />
              <g fontFamily="IBM Plex Mono, monospace" textAnchor="middle">
                {i > 0 && <text x={x - 61} y="97" fill="#cb3916">{i === 1 ? '−0.12' : '+0.06'}</text>}
                <text x={x} y="119">{cycle.values[0].toFixed(5)}%</text>
                {index > 0 && <text x={x} y="140" fill={teal}>{cycle.values[index].toFixed(5)}%</text>}
              </g>
            </g>
          </g>
        )
      })}
      <text x="180" y="163" textAnchor="middle" fontWeight="600" fill={teal}>
        {index === last ? `${last + 1} consecutive readings with the same shifts` : `Reading ${index + 1} of ${last + 1} in each cycle`}
      </text>
      <path d="M20 174H340" stroke="#d4cdbc" />
      <g opacity={summary}>
        <text x="20" y="191" fill={muted} fontSize="13">All {pairs} pairs of readings {cycleLag} rows apart</text>
        <g fontWeight="650">
          <text x="20" y="211" fill={teal}>{lower} at −0.12</text>
          <text x="180" y="211" textAnchor="middle" fill={teal}>{higher} at +0.06</text>
          <text x="340" y="211" textAnchor="end">{other} other shifts</text>
        </g>
        <text x="20" y="229" fontSize="13" fill={muted}>Shifts match within 10⁻¹³ percentage points</text>
      </g>
    </svg>
  )
}

const fiberTotal = fiberRatios.reduce((sum, row) => sum + row.count, 0).toLocaleString('en-US')

function Fibers({ progress }: { progress: number }) {
  const rotate = ease(progress, 0.36, 0.60)
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="DNA fiber ratios. All 228 HU-treated HeLa and untreated HAP-1 values match in Figs. 1c and S4d. In Figs. 1g and S4e all 835 values match. Both Mirin groups put the last HeLa value first in HAP-1. Eight examples per pair."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="21" fontWeight="650">DNA fiber ratios · 8 examples per pair</text>
      <g fontSize="13" fontWeight="600">
        <text x="18" y="42">Treatment</text>
        <text x="155" y="42" textAnchor="middle" fill={teal}>HeLa · Fig. 1</text>
        <text x="248" y="42" textAnchor="middle" fill="#cb3916">HAP-1 · S4</text>
        <text x="342" y="42" textAnchor="end">Matches</text>
      </g>
      {fiberRatios.map(({ label, values, count, rotate: mirin }, i) => {
        const start = mirin ? 0.60 : 0.09 + 0.08 * i
        const align = ease(progress, start, start + 0.12) - ease(progress, start + 0.15, start + 0.25)
        return (
          <g key={label} transform={`translate(0 ${61 + i * 29})`}>
            <path d="M18 -14H342" stroke="#dfd8cd" />
            <text x="18" y="5" fontSize="13">{label}</text>
            {values.map((v, j) => {
              // Mirin samples are HeLa's first seven and last, in HAP-1 order.
              const from = mirin ? (j + values.length - 1) % values.length : j
              const y = (1 - v) * 13
              const wrap = mirin && j === 0
              return (
                <g key={j}>
                  <circle cx={120 + 10 * (from + (j - from) * rotate)}
                    cy={y - (wrap ? 9 * Math.sin(Math.PI * rotate) : 0)} r={wrap ? 4 : 2.6 + align} fill={teal} />
                  <circle cx={213 - 93 * align + 10 * j} cy={y}
                    r={wrap ? 3.1 : 2.2} fill={orange} />
                </g>
              )
            })}
            <text x="342" y="5" textAnchor="end" fill={teal} fontWeight="650"
              opacity={ease(progress, start + 0.12, start + 0.18)}>{count}</text>
          </g>
        )
      })}
      <path d="M18 192H342" stroke="#d4cdbc" />
      <text x="18" y="209" fontSize="13">
        {progress < 0.36 ? '1c vs S4d · Both lists start with 1.105, 1.033' : 'For Mirin, the last HeLa ratio comes first in HAP-1'}
      </text>
      <text x="18" y="229" fill={teal} fontWeight="650" opacity={ease(progress, 0.76, 0.86)}>
        All {fiberTotal} readings match across the five pairs
      </text>
    </svg>
  )
}

function Poplar({ progress }: { progress: number }) {
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Poplar source data. Example blocks in row order. Later values differ from earlier ones by −0.0292 for 13 wall thicknesses, +0.078 for 31 cell sizes and −0.0246 for 64 root lengths, within 10⁻¹³. Shifted runs occur in 5 of 6, 6 of 6 and 3 of 3 groups respectively."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="21" fontWeight="650">Poplar · One block per panel</text>
      <g fontSize="13" fontWeight="600">
        <text x="221" y="21" fill={teal}>● Earlier</text>
        <text x="289" y="21" fill="#cb3916">● Later</text>
      </g>
      {poplarBlocks.map(({ label, shift, matches, count, rise, dots }, i) => {
        const start = 0.1 + 0.19 * i
        const align = ease(progress, start, start + 0.20)
        return (
          <g key={label} transform={`translate(0 ${42 + 56 * i})`}>
            <text x="18" fontSize="13" fontWeight="600">{label}</text>
            <text x="265" textAnchor="end" fontFamily="IBM Plex Mono, monospace" fill="#cb3916">
              {shift > 0 ? '+' : '−'}{Math.abs(shift)}
            </text>
            <text x="342" textAnchor="end" fill={teal} fontWeight="650"
              opacity={ease(progress, start + 0.17, start + 0.23)}>{matches} / {count}</text>
            <g strokeLinecap="round" transform="translate(22 21) scale(1 -1)">
              <path d={dots[0]} stroke={teal} strokeWidth={2.2 + 0.9 * align} />
              <path d={dots[1]} stroke={orange} strokeWidth="1.7"
                transform={`translate(0 ${-18 * (1 - align) - rise * align})`} />
            </g>
          </g>
        )
      })}
      <path d="M18 199H342" stroke="#d4cdbc" />
      <g fontSize="13">
        <text x="18" y="213">Later minus earlier · shifts agree within 10⁻¹³</text>
        <text x="18" y="230" fill={teal} fontWeight="650" opacity={ease(progress, 0.7, 0.84)}>
          Groups with shifts · 2j 5/6 · 2k 6/6 · 6i 3/3
        </text>
      </g>
    </svg>
  )
}

function Nerves({ progress }: { progress: number }) {
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label="Fig. 3c. In two sciatic nerve G-ratio blocks, 7 of 10 wild-type values repeat exactly and three rise by 0.1, 0.2 and 0.1. Five of seven mutant values repeat exactly and two change by −0.2 and +0.3."
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="18" y="21" fontWeight="650">Fig. 3c · Sciatic nerve G-ratios</text>
      <text x="18" y="41" fill={teal}>● First block</text>
      <text x="125" y="41" fill="#cb3916">● Later block</text>
      <text x="342" y="41" textAnchor="end" fill={muted} fontSize="13">In row order</text>
      {nerveRatios.map(({ label, ranges, first, later }, i) => {
        const matches = first.filter((v, j) => v === later[j]).length
        const reveal = ease(progress, 0.10 + i * 0.36, 0.44 + i * 0.36)
        return (
          <g key={label} transform={`translate(0 ${65 + i * 92})`}>
            <path d="M18 -16H342" stroke="#dfd8cd" />
            <text x="18" fontWeight="650">{label}</text>
            <text x="186" textAnchor="middle" fontSize="13" fill={muted}>{ranges}</text>
            <text x="342" textAnchor="end" fontWeight="650" fill={teal} opacity={ease(reveal, 0.9, 1)}>
              {matches}/{first.length} exact
            </text>
            {first.map((value, j) => {
              const delta = later[j] - value
              const shown = ease(reveal * first.length - j, 0, 1)
              return (
                <g key={j} transform={`translate(${34 + j * 292 / (first.length - 1)} 0)`}>
                  <circle cy={84 - 80 * value} r="4.7" fill={teal} />
                  <g opacity={shown}>
                    <circle cy={84 - 80 * later[j]} r="2.8" fill={orange} />
                    <text y="70" fontSize="13" textAnchor="middle" fontWeight="600" fill={delta ? '#cb3916' : teal}>
                      {delta ? (delta > 0 ? '+' : '−') + Math.abs(delta).toFixed(1) : '='}
                    </text>
                  </g>
                </g>
              )
            })}
          </g>
        )
      })}
    </svg>
  )
}

function CurveComparison({ data, progress }: { data: NonNullable<typeof curveChecks[number]>; progress: number }) {
  const { title, labels, plots, operation, example, result, detail } = data
  const width = plots.length === 1 ? 320 : 148
  const align = ease(progress, 0.15, 0.48)
  const scan = ease(progress, 0.48, 0.78)
  const done = scan === 1
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${labels.join(' and ')}. ${plots.map(p => p.caption).join('. ')}. ${operation}. ${result}. ${detail}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="22" fontWeight="650" fontSize="15">{title}</text>
      <path d="M20 41h16" stroke={orange} strokeWidth="2" />
      <text x="42" y="46" fontWeight="600">{labels[0]}</text>
      <path d="M158 41h16" stroke={teal} strokeWidth="2" />
      <text x="180" y="46" fontWeight="600">{labels[1]}</text>
      {plots.map(({ lines, caption, shiftX = 0, scaleX = 1, scaleY = 1, rise = 0, release }, i) => (
        <g key={caption} transform={`translate(${20 + i * 172} 139)`}>
          <path d={`M0 -82V0H${width}`} stroke="#d4cdbc" fill="none" />
          <path d={`M0 -41H${width}`} stroke="#dfd8cd" strokeDasharray="2 4" />
          <g fill="none" strokeLinejoin="round" strokeLinecap="round" transform="scale(1 -1)">
            <polyline points={lines[1]} stroke={teal} strokeWidth={1.25 + 0.85 * align} />
            <polyline points={lines[0]} stroke={orange} strokeWidth="1.05"
              transform={`translate(${shiftX * align} ${rise * align}) scale(${1 + (scaleX - 1) * align} ${1 + (scaleY - 1) * align})`} />
            {release && <g opacity={scan}>
              <path d={release} stroke={teal} strokeWidth="3.2" />
              <path d={release} stroke="#fffcf4" strokeWidth="1.3" />
            </g>}
          </g>
          {scan > 0 && scan < 1 && <path d={`M${width * scan} -84v87`} stroke="#21172a" />}
          <text x={width / 2} y="19" textAnchor="middle" fontSize="13" fill={muted}>{caption}</text>
        </g>
      ))}
      <text x="20" y="180" fontSize="13" fontWeight="600">{operation}</text>
      <path d="M20 190H340" stroke="#d4cdbc" />
      <path d="M20 190H340" stroke={teal} strokeWidth="2" pathLength="1"
        strokeDasharray="1" strokeDashoffset={1 - scan} />
      {done ? (
        <>
          <text x="20" y="209" fontWeight="650" fill={teal}>{result}</text>
          <text x="20" y="228" fontSize="13">{detail}</text>
        </>
      ) : (
        <text x="20" y="216" fontSize="13" fontFamily="IBM Plex Mono, monospace">{example}</text>
      )}
    </svg>
  )
}

export function Series({ id, progress }: { id: number; progress: number }) {
  if (id === 4169) return <CurrentPairs progress={progress} />
  if (id === 3913) return <Fibers progress={progress} />
  if (id === 4688) return <Poplar progress={progress} />
  if (id === 4682) return <Nerves progress={progress} />
  if (id === 4659) return <OxygenSpectra progress={progress} />
  if (id === 4638) return <Diffraction progress={progress} />
  if (id === 4749) return <Switching progress={progress} />
  if (id === 4748) return <Durability progress={progress} />
  if (id === 4641) return <Coherence progress={progress} />
  if (id === 4573) return <Resistance progress={progress} />
  const check = curveChecks[id] ?? frontpageACurveChecks[id] ?? frontpageBCurveChecks[id] ?? frontpageCCurveChecks[id] ?? critW2ACurveChecks[id] ?? critW2BCurveChecks[id] ?? critW3ACurveChecks[id] ?? critW3BCurveChecks[id] ?? critW4ACurveChecks[id] ?? critW4BCurveChecks[id] ?? critW5ACurveChecks[id] ?? critW5BCurveChecks[id] ?? critW6CurveChecks[id] ?? highW1CurveChecks[id] ?? highW2CurveChecks[id] ?? highW3CurveChecks[id] ?? highW4CurveChecks[id] ?? highW5CurveChecks[id] ?? critBespoke7CurveChecks[id] ?? critNatComm4CurveChecks[id] ?? highBespoke1CurveChecks[id] ?? highBespoke2CurveChecks[id] ?? highBespoke3CurveChecks[id] ?? highW6CurveChecks[id] ?? highW7CurveChecks[id] ?? highW8CurveChecks[id] ?? highW9CurveChecks[id] ?? highW10CurveChecks[id] ?? highW11CurveChecks[id] ?? highW12CurveChecks[id] ?? highW13CurveChecks[id] ?? highW14CurveChecks[id] ?? highW15CurveChecks[id] ?? highW16CurveChecks[id]
  if (check) return <CurveComparison data={check} progress={progress} />
  const comparison = scaled[id] ?? frontpageAScaled[id] ?? frontpageCScaled[id] ?? critW2AScaled[id] ?? critW3AScaled[id] ?? critW3BScaled[id] ?? critW4BScaled[id] ?? critW5AScaled[id] ?? critW5BScaled[id] ?? critW6Scaled[id] ?? highW9Scaled[id] ?? highBespoke1Scaled[id] ?? highW16Scaled[id]
  if (comparison) return <Scaled data={comparison} progress={progress} />
  const paired = recordings[id] ?? frontpageARecordings[id] ?? critW2ARecordings[id] ?? critW2BRecordings[id] ?? critW3ARecordings[id] ?? critW3BRecordings[id] ?? critW4ARecordings[id] ?? critW4BRecordings[id] ?? critW5ARecordings[id] ?? critW5BRecordings[id] ?? critW6Recordings[id] ?? highW1Recordings[id] ?? highW2Recordings[id] ?? highW3Recordings[id] ?? highW4Recordings[id] ?? highW5Recordings[id] ?? critBespoke7Recordings[id] ?? critNatComm4Recordings[id] ?? highBespoke1Recordings[id] ?? highBespoke2Recordings[id] ?? highBespoke3Recordings[id] ?? highW6Recordings[id] ?? highW7Recordings[id] ?? highW8Recordings[id] ?? highW9Recordings[id] ?? highW10Recordings[id] ?? highW11Recordings[id] ?? highW12Recordings[id] ?? highW13Recordings[id] ?? highW14Recordings[id] ?? highW15Recordings[id] ?? highW16Recordings[id]
  if (paired) return <Recordings data={paired} progress={progress} />
  const data = series[id] ?? critW2BSeries[id] ?? critW6Series[id] ?? critNatComm4Series[id] ?? highW1Series[id] ?? highW2Series[id] ?? highW4Series[id] ?? highW5Series[id] ?? highW7Series[id] ?? highW8Series[id] ?? highW9Series[id] ?? highW10Series[id] ?? highW11Series[id] ?? highW12Series[id] ?? highW13Series[id] ?? highW14Series[id] ?? highW16Series[id]
  if (!data) return null
  const { title, result } = data
  const question = data.shift ? `${data.b} + ${data.shiftLabel} · compare each reading` : 'Align the two recordings'
  const done = progress >= 0.88
  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${title}. ${data.a} and ${data.b}. ${result}.`}
      fontFamily="DM Sans, sans-serif" fontSize="14" fill="#21172a">
      <text x="20" y="26" fontSize="15" fontWeight="650">{title}</text>
      <Overlay data={data} p={progress} showWells={id === 3305} />
      <path d="M20 199H340" stroke="#d4cdbc" />
      <path d="M20 199H340" stroke={teal} strokeWidth="2" pathLength="1"
        strokeDasharray="1" strokeDashoffset={1 - ease(progress, 0, 0.88)} />
      <text x="20" y="224" fill={done ? teal : muted} fontWeight="600">{done ? result : question}</text>
    </svg>
  )
}
