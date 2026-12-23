import type { PlotData } from './api'

// The chart of one query result, drawn as SVG. What to draw (line or bar, which columns) is decided
// by the SQL agent's code (sql_agent/plot.py); the numbers are the result's own.

const W = 560
const INNER_H = 204
const PAD = { top: 12, right: 16, left: 64 }
const CHAR_W = 6.2 // of an 11px axis label, about
const SLANTED_CHARS = 16
const COLORS = ['var(--cyan)', 'var(--magenta)', 'var(--violet)']

/** total_sales -> Total sales */
function readable(column: string): string {
  const words = column.replace(/_/g, ' ').replace(/\s+/g, ' ').trim()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

/** 38633120.01 -> 38.6M, for the axis; the hover shows the whole number. */
function short(n: number): string {
  const a = Math.abs(n)
  if (a >= 1e9) return `${+(n / 1e9).toFixed(1)}B`
  if (a >= 1e6) return `${+(n / 1e6).toFixed(1)}M`
  if (a >= 1e3) return `${+(n / 1e3).toFixed(1)}k`
  return `${+n.toFixed(2)}`
}

function whole(n: number): string {
  return n.toLocaleString(undefined, { maximumFractionDigits: 2 })
}

/** Dates of whole years or months are shown as 2023 or 2023-03. */
function xLabels(values: (string | number | null)[]): string[] {
  const texts = values.map((v) => (v === null ? '' : String(v)))
  if (texts.every((t) => /^\d{4}-01-01$/.test(t))) return texts.map((t) => t.slice(0, 4))
  if (texts.every((t) => /^\d{4}-\d{2}-01$/.test(t))) return texts.map((t) => t.slice(0, 7))
  return texts
}

/** 0 and about 5 round steps up to the largest value (or down to the smallest, if below 0). */
function ticks(min: number, max: number): number[] {
  const low = Math.min(0, min)
  const high = Math.max(0, max)
  const span = high - low || 1
  const raw = span / 5
  const power = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let t = Math.floor(low / step) * step; t <= high + step / 2; t += step) out.push(+t.toFixed(10))
  return out
}

export function Chart({ plot }: { plot: PlotData }) {
  const labels = xLabels(plot.rows.map((r) => r[0]))
  const series = plot.y.map((name, s) => ({
    name: readable(name),
    color: COLORS[s % COLORS.length],
    values: plot.rows.map((r) => (typeof r[s + 1] === 'number' ? (r[s + 1] as number) : null)),
  }))
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null))
  if (!all.length || labels.length < 2) return null
  const yTicks = ticks(Math.min(...all), Math.max(...all))
  const yMin = yTicks[0]
  const yMax = yTicks[yTicks.length - 1]
  const innerW = W - PAD.left - PAD.right
  const n = labels.length
  // Lines: points from edge to edge. Bars: one slot per row, the bars of a row side by side.
  const slot = innerW / n
  const longest = Math.max(...labels.map((l) => l.length))
  // Bar names that don't fit side by side are slanted, and the chart gets taller for them.
  const slanted = plot.kind === 'bar' && longest * CHAR_W > slot - 6
  const bottom = slanted ? 24 + Math.min(longest, SLANTED_CHARS) * CHAR_W * 0.58 : 28
  const H = PAD.top + INNER_H + bottom
  const y = (v: number) => PAD.top + INNER_H - ((v - yMin) / (yMax - yMin || 1)) * INNER_H
  const x = (i: number) => (plot.kind === 'line' ? PAD.left + (i * innerW) / (n - 1)
    : PAD.left + slot * (i + 0.5))
  // Lines: as many labels as fit, counted back from the latest point, which is always shown.
  const every = plot.kind === 'line' ? Math.max(1, Math.ceil((longest * CHAR_W + 10) / (innerW / (n - 1)))) : 1
  const shown = (i: number) => (n - 1 - i) % every === 0
  const fit = (label: string) => {
    const max = slanted ? SLANTED_CHARS : Math.max(4, Math.floor((plot.kind === 'bar' ? slot : innerW) / CHAR_W))
    return label.length > max ? `${label.slice(0, max - 1)}…` : label
  }
  const anchor = (i: number) => (slanted || (plot.kind === 'line' && i === n - 1) ? 'end' : 'middle')
  const barW = (slot * 0.7) / series.length
  const labelY = PAD.top + INNER_H + 14

  return (
    <figure className="chart">
      <figcaption>{plot.title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={plot.title}>
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={y(t)} y2={y(t)} />
            <text className="tick" x={PAD.left - 8} y={y(t)} textAnchor="end" dominantBaseline="middle">
              {short(t)}
            </text>
          </g>
        ))}
        {labels.map((label, i) => shown(i) && (
          <text key={i} className="tick" x={x(i)} y={labelY} textAnchor={anchor(i)}
            transform={slanted ? `rotate(-35 ${x(i)} ${labelY})` : undefined}>
            <title>{label}</title>
            {fit(label)}
          </text>
        ))}
        {plot.kind === 'line'
          ? series.map((s) => {
              // A missing value breaks the line instead of joining over it.
              const runs: string[] = []
              let run: string[] = []
              s.values.forEach((v, i) => {
                if (v === null) {
                  if (run.length) runs.push(run.join(' '))
                  run = []
                } else run.push(`${x(i)},${y(v)}`)
              })
              if (run.length) runs.push(run.join(' '))
              return (
                <g key={s.name}>
                  {runs.map((r, k) => (
                    <polyline key={k} points={r} fill="none" stroke={s.color} strokeWidth={2} />
                  ))}
                  {s.values.map((v, i) => v !== null && (
                    <circle key={i} cx={x(i)} cy={y(v)} r={3} fill={s.color}>
                      <title>{`${labels[i]}: ${s.name} ${whole(v)}`}</title>
                    </circle>
                  ))}
                </g>
              )
            })
          : series.map((s, k) => s.values.map((v, i) => v !== null && (
              <rect key={`${k}-${i}`} x={x(i) - (slot * 0.35) + k * barW} width={Math.max(barW - 1, 1)}
                y={Math.min(y(v), y(0))} height={Math.abs(y(0) - y(v))} fill={s.color} rx={2}>
                <title>{`${labels[i]}: ${s.name} ${whole(v)}`}</title>
              </rect>
            )))}
        <line className="axis" x1={PAD.left} x2={W - PAD.right} y1={y(Math.max(yMin, 0))} y2={y(Math.max(yMin, 0))} />
      </svg>
      <div className="chart-legend">
        <span className="muted">{readable(plot.x)}</span>
        {series.map((s) => (
          <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>
        ))}
      </div>
    </figure>
  )
}
