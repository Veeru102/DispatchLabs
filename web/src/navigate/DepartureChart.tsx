/**
 * The time control: trip time by departure across the evening, which is also the slider.
 * Drag or click anywhere on it to pick the departure (leave at) or the deadline (arrive by);
 * arrow keys step five minutes. Before the profile is in, it is a plain time slider.
 */

import { useRef } from 'react'

import type { Profile, Trip } from './api'
import { clockLabel, tripLength } from './model'

interface Props {
  profile: Profile | null
  kind: Trip['kind']
  /** The departure (leave at) or the deadline (arrive by), seconds into the window. */
  at: number
  /** Arrive by: the recommended departure, drawn as the start of the trip. */
  departure: number | null
  startHour: number
  windowSeconds: number
  onAt: (seconds: number) => void
}

const W = 340
const H = 78
const PAD = { left: 8, right: 8, top: 22, bottom: 18 }
const STEP = 300

export function DepartureChart({ profile, kind, at, departure, startHour, windowSeconds, onAt }: Props): React.JSX.Element {
  const svg = useRef<SVGSVGElement | null>(null)
  const dragging = useRef(false)
  const x = (s: number) => PAD.left + (Math.max(0, Math.min(windowSeconds, s)) / windowSeconds) * (W - PAD.left - PAD.right)
  const points = profile?.points ?? []
  const durations = points.map((p) => p.duration_s)
  const top = durations.length ? Math.max(...durations) : 1
  const bottom = durations.length ? Math.min(...durations) * 0.8 : 0
  const y = (d: number) => PAD.top + (1 - (d - bottom) / Math.max(1, top - bottom)) * (H - PAD.top - PAD.bottom)
  const line = points.map((p, i) => `${i ? 'L' : 'M'}${x(p.depart_s).toFixed(1)},${y(p.duration_s).toFixed(1)}`).join('')
  const area = points.length ? `${line}L${x(points.at(-1)!.depart_s)},${H - PAD.bottom}L${x(points[0]!.depart_s)},${H - PAD.bottom}Z` : ''
  const hours = Array.from({ length: Math.floor(windowSeconds / 3600) + 1 }, (_, i) => i * 3600)

  // Trip time at the handle, interpolated between the profile's departures.
  const departAt = kind === 'arrive_by' && departure !== null ? departure : at
  let here: number | null = null
  for (let i = 0; i + 1 < points.length; i++) {
    const a = points[i]!
    const b = points[i + 1]!
    if (departAt >= a.depart_s && departAt <= b.depart_s) {
      const f = (departAt - a.depart_s) / Math.max(1, b.depart_s - a.depart_s)
      here = a.duration_s + f * (b.duration_s - a.duration_s)
    }
  }

  const fromEvent = (clientX: number): number => {
    const box = svg.current!.getBoundingClientRect()
    const fraction = ((clientX - box.left) / box.width) * (W / (W - PAD.left - PAD.right)) - PAD.left / (W - PAD.left - PAD.right)
    return Math.max(0, Math.min(windowSeconds, Math.round((fraction * windowSeconds) / STEP) * STEP))
  }

  const best = points.length ? points.reduce((m, p) => (p.duration_s < m.duration_s ? p : m)) : null
  const worst = points.length ? points.reduce((m, p) => (p.duration_s > m.duration_s ? p : m)) : null

  return (
    <div className="departure">
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="departure-chart"
        role="slider"
        tabIndex={0}
        aria-label={kind === 'leave_at' ? 'Departure time' : 'Arrival deadline'}
        aria-valuemin={0}
        aria-valuemax={windowSeconds}
        aria-valuenow={at}
        aria-valuetext={clockLabel(at, startHour)}
        onPointerDown={(e) => {
          dragging.current = true
          e.currentTarget.setPointerCapture(e.pointerId)
          onAt(fromEvent(e.clientX))
        }}
        onPointerMove={(e) => dragging.current && onAt(fromEvent(e.clientX))}
        onPointerUp={() => (dragging.current = false)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') onAt(Math.max(0, at - STEP))
          else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') onAt(Math.min(windowSeconds, at + STEP))
          else return
          e.preventDefault()
        }}
      >
        {hours.map((s) => (
          <g key={s}>
            <line x1={x(s)} x2={x(s)} y1={PAD.top - 4} y2={H - PAD.bottom} className="grid" />
            <text x={x(s)} y={H - 4} textAnchor={s === 0 ? 'start' : s === windowSeconds ? 'end' : 'middle'}>
              {clockLabel(s, startHour)}
            </text>
          </g>
        ))}
        {area && <path d={area} className="area" />}
        {line && <path d={line} className="line" />}
        {kind === 'arrive_by' && departure !== null && (
          <g className="span">
            <rect x={x(departure)} width={Math.max(2, x(at) - x(departure))} y={PAD.top - 14} height={6} rx={3} />
            <text x={x(departure)} y={PAD.top - 17} textAnchor="end">
              leave {clockLabel(departure, startHour)}
            </text>
          </g>
        )}
        <line x1={x(at)} x2={x(at)} y1={PAD.top - 6} y2={H - PAD.bottom} className="handle-line" />
        {here !== null && kind === 'leave_at' && <circle cx={x(at)} cy={y(here)} r={5} className="handle-dot" />}
        <g className="handle-label" transform={`translate(${Math.min(W - 44, Math.max(44, x(at)))},${PAD.top - 9})`}>
          <rect x={-40} y={-11} width={80} height={16} rx={8} />
          <text y={1} textAnchor="middle">
            {kind === 'leave_at' ? 'leave' : 'arrive by'} {clockLabel(at, startHour)}
          </text>
        </g>
      </svg>
      {best && worst && (
        <p className="departure-note">
          Trip time by departure: fastest leaving {clockLabel(best.depart_s, startHour)} ({tripLength(best.duration_s)}),
          slowest {clockLabel(worst.depart_s, startHour)} ({tripLength(worst.duration_s)}).
        </p>
      )}
    </div>
  )
}
