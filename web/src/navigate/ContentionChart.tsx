/**
 * The live lock-against-snapshot run: per 10 ms, the slowest query to finish, on a log
 * scale, with each traffic write shaded from when it was asked for to when readers could
 * see it. Under the lock the readers wait out each write; under snapshots they do not.
 */

import type { Contention, ContentionRun } from './api'
import { micros } from './model'

const W = 340
const LANE = 62
const GAP = 22
const PAD = { left: 40, right: 6, top: 16, bottom: 16 }
const LO = 10 // µs
const HI = 100_000 // µs

function y(us: number, top: number): number {
  const v = Math.min(HI, Math.max(LO, us))
  const f = (Math.log10(v) - Math.log10(LO)) / (Math.log10(HI) - Math.log10(LO))
  return top + LANE - f * LANE
}

function Lane({
  run,
  name,
  top,
  durationMs,
  binMs,
}: {
  run: ContentionRun
  name: string
  top: number
  durationMs: number
  binMs: number
}): React.JSX.Element {
  const x = (ms: number): number => PAD.left + (ms / durationMs) * (W - PAD.left - PAD.right)
  const bw = Math.max(1, x(binMs) - x(0))
  return (
    <g>
      <text x={PAD.left} y={top - 5} className="lane-name">
        {name}
        <tspan className="tick" dx={6}>
          worst query {micros(run.max_us)} · {run.writes.length} writes
        </tspan>
      </text>
      {run.writes.map((w, i) => (
        <rect
          key={i}
          x={x(w.asked_ms)}
          y={top}
          width={Math.max(1.5, x(w.visible_ms) - x(w.asked_ms))}
          height={LANE}
          className="write"
        />
      ))}
      {[10, 1000, 100_000].map((us) => (
        <line key={us} x1={PAD.left} x2={W - PAD.right} y1={y(us, top)} y2={y(us, top)} className="grid" />
      ))}
      {run.worst_us.map((us, i) =>
        us > 0 ? (
          <rect
            key={i}
            x={x(i * binMs)}
            y={y(us, top)}
            width={bw * 0.8}
            height={top + LANE - y(us, top)}
            className={us > 1000 ? 'bar bar-stall' : 'bar'}
          />
        ) : null,
      )}
    </g>
  )
}

export function ContentionChart({ result }: { result: Contention }): React.JSX.Element {
  const durationMs = result.seconds * 1000
  const lanes: Array<[string, ContentionRun]> = [
    ['lock', result.modes.lock],
    ['snapshot', result.modes.snapshot],
  ]
  const height = PAD.top + lanes.length * (LANE + GAP) + PAD.bottom - GAP
  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="contention-chart" role="img" aria-label="Query latency over time, lock against snapshot">
      {lanes.map(([name, run], i) => {
        const top = PAD.top + i * (LANE + GAP)
        return (
          <g key={name}>
            <Lane run={run} name={name} top={top} durationMs={durationMs} binMs={result.bin_ms} />
            {[
              [10, '10µs'],
              [1000, '1ms'],
              [100_000, '100ms'],
            ].map(([us, label]) => (
              <text key={label} x={PAD.left - 3} y={y(Number(us), top) + 3} textAnchor="end" className="tick">
                {label}
              </text>
            ))}
          </g>
        )
      })}
      {[0, 0.5, 1].map((f) => (
        <text
          key={f}
          x={PAD.left + f * (W - PAD.left - PAD.right)}
          y={height - 3}
          textAnchor={f === 0 ? 'start' : f === 1 ? 'end' : 'middle'}
          className="tick"
        >
          {Math.round(f * durationMs)} ms
        </text>
      ))}
    </svg>
  )
}
