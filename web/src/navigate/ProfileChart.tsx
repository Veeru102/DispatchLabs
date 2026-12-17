/**
 * Trip time against departure time, from one time-dependent search per departure: what a
 * forecast buys that a snapshot cannot show. Click to leave at that time.
 */

import { useMemo, useState } from 'react'

import type { Profile } from './api'
import { clockLabel, tripLength } from './model'

interface Props {
  profile: Profile
  startHour: number
  windowSeconds: number
  /** The departure on show (leave-at, or the one arrive-by found). */
  depart_s: number | null
  onPick: (depart_s: number) => void
}

const W = 340
const H = 118
const PAD = { left: 34, right: 8, top: 8, bottom: 20 }

export function interpolate(profile: Profile, t: number): number | null {
  const pts = profile.points
  if (!pts.length) return null
  if (t <= pts[0]!.depart_s) return pts[0]!.duration_s
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1]!
    const b = pts[i]!
    if (t <= b.depart_s) {
      const f = (t - a.depart_s) / (b.depart_s - a.depart_s)
      return a.duration_s + f * (b.duration_s - a.duration_s)
    }
  }
  return pts[pts.length - 1]!.duration_s
}

export function ProfileChart({
  profile,
  startHour,
  windowSeconds,
  depart_s,
  onPick,
}: Props): React.JSX.Element {
  const [hover, setHover] = useState<number | null>(null)
  const scale = useMemo(() => {
    const minutes = profile.points.map((p) => p.duration_s / 60)
    const lo = Math.min(...minutes)
    const hi = Math.max(...minutes)
    const span = Math.max(hi - lo, 2)
    const y0 = Math.max(0, Math.floor(lo - span * 0.25))
    const y1 = Math.ceil(hi + span * 0.15)
    return {
      x: (s: number) => PAD.left + (s / windowSeconds) * (W - PAD.left - PAD.right),
      y: (m: number) => PAD.top + (1 - (m - y0) / (y1 - y0)) * (H - PAD.top - PAD.bottom),
      y0,
      y1,
    }
  }, [profile, windowSeconds])

  const line = profile.points
    .map((p, i) => `${i ? 'L' : 'M'}${scale.x(p.depart_s).toFixed(1)},${scale.y(p.duration_s / 60).toFixed(1)}`)
    .join('')
  const area = `${line}L${scale.x(windowSeconds)},${H - PAD.bottom}L${scale.x(0)},${H - PAD.bottom}Z`
  const hours = Array.from({ length: Math.floor(windowSeconds / 3600) + 1 }, (_, i) => i * 3600)
  const shown = hover ?? depart_s
  const shownDuration = shown === null ? null : interpolate(profile, shown)

  const toSeconds = (clientX: number, rect: DOMRect): number => {
    const x = ((clientX - rect.left) / rect.width) * W
    const s = ((x - PAD.left) / (W - PAD.left - PAD.right)) * windowSeconds
    return Math.min(windowSeconds, Math.max(0, Math.round(s / 300) * 300))
  }

  return (
    <div className="profile-chart">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Trip time by departure time"
        onMouseMove={(e) => setHover(toSeconds(e.clientX, e.currentTarget.getBoundingClientRect()))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => onPick(toSeconds(e.clientX, e.currentTarget.getBoundingClientRect()))}
      >
        {[scale.y0, Math.round((scale.y0 + scale.y1) / 2), scale.y1].map((m) => (
          <g key={m}>
            <line x1={PAD.left} x2={W - PAD.right} y1={scale.y(m)} y2={scale.y(m)} className="grid" />
            <text x={PAD.left - 4} y={scale.y(m) + 3} textAnchor="end" className="tick">
              {m}
            </text>
          </g>
        ))}
        {hours.map((s) => (
          <text key={s} x={scale.x(s)} y={H - 6} textAnchor="middle" className="tick">
            {clockLabel(s, startHour)}
          </text>
        ))}
        <path d={area} className="area" />
        <path d={line} className="line" />
        {shown !== null && shownDuration !== null && (
          <g>
            <line
              x1={scale.x(shown)}
              x2={scale.x(shown)}
              y1={PAD.top}
              y2={H - PAD.bottom}
              className={hover === null ? 'cursor' : 'cursor cursor-hover'}
            />
            <circle cx={scale.x(shown)} cy={scale.y(shownDuration / 60)} r={4} className="dot" />
          </g>
        )}
        <text x={4} y={(H - PAD.bottom + PAD.top) / 2} className="tick" transform={`rotate(-90 4 ${(H - PAD.bottom + PAD.top) / 2})`} textAnchor="middle" dominantBaseline="hanging">
          minutes
        </text>
      </svg>
      <div className="profile-readout">
        {shown !== null && shownDuration !== null ? (
          <>
            {hover === null ? 'Leaving' : 'Leave'} <strong>{clockLabel(shown, startHour)}</strong>
            {' → '}
            <strong>{tripLength(shownDuration)}</strong>
            {hover !== null && <span className="muted"> · click to pick</span>}
          </>
        ) : (
          <span className="muted">Hover to read, click to leave then</span>
        )}
      </div>
    </div>
  )
}
