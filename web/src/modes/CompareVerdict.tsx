/**
 * The comparison's result, above the two maps: one sentence saying what strategy B changed,
 * the final figures side by side, and the metric that matters for this pair as it built up
 * over the run, with the playhead on it.
 *
 * Every figure is computed from the two runs' own summaries and event logs.
 */

import { useMemo } from 'react'

import type { ComparisonBundle } from '../api/types'
import './compare.css'
import { STRATEGY_LABELS } from '../components/format'
import type { Timeline } from '../replay/timeline'

export interface DiffRow {
  key: string
  label: string
  a: number
  b: number
  text: (v: number) => string
  better: 'lower' | 'higher' | 'neutral'
  hint?: string
}

export type Focus = 'deadhead' | 'trips' | 'candidates'

const A_COLOR = '#8b98a9'
const B_COLOR = '#4a8df0'

function change(r: DiffRow): number | null {
  return r.a === 0 ? null : ((r.b - r.a) / r.a) * 100
}

function tone(r: DiffRow): '' | 'good' | 'bad' {
  const c = change(r)
  if (c === null || r.better === 'neutral' || Math.abs(c) < 0.05) return ''
  return (r.better === 'lower' ? c < 0 : c > 0) ? 'good' : 'bad'
}

function name(strategy: string | null | undefined): string {
  return STRATEGY_LABELS[strategy ?? ''] ?? strategy ?? '?'
}

/** The sentence at the top: what B did differently, in the pair's own terms. */
function verdict(rows: DiffRow[], focus: Focus, identical: boolean, a: string, b: string): string {
  const get = (k: string) => rows.find((r) => r.key === k)
  const pct = (r: DiffRow | undefined) => Math.abs(r ? (change(r) ?? 0) : 0).toFixed(0)
  if (focus === 'candidates') {
    const c = get('candidates')
    const fewer = c && c.b < c.a
    return identical
      ? `${b} makes exactly the same assignments as ${a}, scanning ${pct(c)}% ${fewer ? 'fewer' : 'more'} dashers to find them.`
      : `${b} scans ${pct(c)}% ${fewer ? 'fewer' : 'more'} dashers than ${a}.`
  }
  if (focus === 'trips') {
    const t = get('trips')
    const w = get('p95wait')
    const fewer = t && t.b < t.a
    const waitBetter = w && w.b < w.a
    return `${b} needs ${pct(t)}% ${fewer ? 'fewer' : 'more'} trips per order than ${a}, and its slowest assignments come ${pct(w)}% ${waitBetter ? 'sooner' : 'later'}.`
  }
  const d = get('deadhead')
  const less = d && d.b < d.a
  return `${b} drives ${pct(d)}% ${less ? 'less' : 'more'} empty to each pickup than ${a}, on the same orders.`
}

export function CompareVerdict(p: {
  comparison: ComparisonBundle
  rows: DiffRow[]
  focus: Focus
  identical: boolean
  timelineA: Timeline
  timelineB: Timeline
  time: number
  onSeek: (t: number) => void
}): React.JSX.Element {
  const { a, b } = p.comparison
  const nameA = name(a.strategy)
  const nameB = name(b.strategy)
  return (
    <section className="cv">
      <div className="cv-top">
        <p className="cv-verdict">{verdict(p.rows, p.focus, p.identical, nameA, nameB)}</p>
        <div className="cv-who">
          <span>
            <i style={{ background: A_COLOR }} /> A · {nameA}
          </span>
          <span>
            <i style={{ background: B_COLOR }} /> B · {nameB}
          </span>
        </div>
      </div>
      <div className="cv-body">
        <div className="cv-rows" role="table" aria-label="Final figures, A against B">
          {p.rows.map((r) => {
            const c = change(r)
            const t = tone(r)
            const hi = Math.max(r.a, r.b) || 1
            return (
              <div
                key={r.key}
                className={`cv-row ${r.key === focusKey(p.focus) ? 'focus' : ''}`}
                role="row"
                title={r.hint}
              >
                <span className="cv-label" role="rowheader">
                  {r.label}
                </span>
                <span className="cv-pair" role="cell">
                  <span className="cv-bar" style={{ width: `${(r.a / hi) * 100}%`, background: A_COLOR }} />
                  <span className="cv-bar" style={{ width: `${(r.b / hi) * 100}%`, background: B_COLOR }} />
                </span>
                <span className="cv-vals" role="cell">
                  {r.text(r.a)} → <strong>{r.text(r.b)}</strong>
                </span>
                <span
                  className={`cv-change ${t}`}
                  role="cell"
                  title={t === 'good' ? 'Better for B' : t === 'bad' ? 'Worse for B' : undefined}
                >
                  {c === null
                    ? '—'
                    : `${Math.abs(c) < 0.05 ? '' : c < 0 ? '↓ ' : '↑ '}${c > 0 ? '+' : ''}${c.toFixed(1)}%`}
                </span>
              </div>
            )
          })}
          {p.identical && (
            <div className="cv-row" role="row">
              <span className="cv-label">Assignments</span>
              <span className="cv-same">every order went to the same dasher in both runs</span>
            </div>
          )}
        </div>
        <Race {...p} />
      </div>
    </section>
  )
}

function focusKey(focus: Focus): string {
  return focus === 'trips' ? 'trips' : focus === 'candidates' ? 'candidates' : 'deadhead'
}

/** The focus metric accumulating over the run, A against B, with the shared playhead. */
function Race(p: {
  focus: Focus
  timelineA: Timeline
  timelineB: Timeline
  time: number
  onSeek: (t: number) => void
}): React.JSX.Element {
  const trips = p.focus === 'trips'
  const pick = (t: Timeline) => t.checkpoints.map((c) => ({ t: c.time, v: trips ? c.trips : c.deadheadM / 1000 }))
  const sa = useMemo(() => pick(p.timelineA), [p.timelineA, trips]) // eslint-disable-line react-hooks/exhaustive-deps
  const sb = useMemo(() => pick(p.timelineB), [p.timelineB, trips]) // eslint-disable-line react-hooks/exhaustive-deps
  const horizon = Math.max(p.timelineA.horizon, 1)
  const maxV = Math.max(sa.at(-1)?.v ?? 0, sb.at(-1)?.v ?? 0, 1)
  const W = 400
  const H = 120
  const pad = { l: 6, r: 6, t: 18, b: 16 }
  const x = (t: number) => pad.l + (t / horizon) * (W - pad.l - pad.r)
  const y = (v: number) => H - pad.b - (v / maxV) * (H - pad.t - pad.b)
  const path = (s: Array<{ t: number; v: number }>) => {
    let d = `M${x(0)},${y(0)}`
    let last = 0
    for (const pt of s) {
      d += ` L${x(pt.t).toFixed(1)},${y(last).toFixed(1)} L${x(pt.t).toFixed(1)},${y(pt.v).toFixed(1)}`
      last = pt.v
    }
    return d + ` L${x(horizon)},${y(last)}`
  }
  const at = (s: Array<{ t: number; v: number }>) => {
    let lo = 0
    let hi = s.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (s[mid]!.t <= p.time) lo = mid + 1
      else hi = mid
    }
    return lo ? s[lo - 1]!.v : 0
  }
  const va = at(sa)
  const vb = at(sb)
  const unit = (v: number) => (trips ? `${Math.round(v)} trips` : `${v.toFixed(v < 100 ? 1 : 0)} km`)
  return (
    <div className="cv-race">
      <div className="cv-race-head">
        <span>{trips ? 'Trips dispatched' : 'Empty driving to pickups'}, so far</span>
        <span className="cv-race-now">
          <span style={{ color: '#c6ceda' }}>{unit(va)}</span> vs <strong>{unit(vb)}</strong>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${trips ? 'Trips' : 'Deadhead'} over the run, A against B; click to move the playhead`}
        onClick={(e) => {
          const box = e.currentTarget.getBoundingClientRect()
          const t = (((e.clientX - box.left) / box.width) * W - pad.l) / (W - pad.l - pad.r)
          p.onSeek(Math.max(0, Math.min(1, t)) * horizon)
        }}
      >
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} className="axis" />
        <path d={path(sa)} stroke={A_COLOR} strokeWidth={2} fill="none" />
        <path d={path(sb)} stroke={B_COLOR} strokeWidth={2} fill="none" />
        <line x1={x(p.time)} x2={x(p.time)} y1={pad.t - 6} y2={H - pad.b} className="playhead" />
        <circle cx={x(p.time)} cy={y(va)} r={3.5} fill={A_COLOR} stroke="#0f1419" strokeWidth={1.5} />
        <circle cx={x(p.time)} cy={y(vb)} r={3.5} fill={B_COLOR} stroke="#0f1419" strokeWidth={1.5} />
        <text x={pad.l} y={H - 3}>
          0:00
        </text>
        <text x={W - pad.r} y={H - 3} textAnchor="end">
          {Math.round(horizon / 60)}:00
        </text>
      </svg>
    </div>
  )
}
