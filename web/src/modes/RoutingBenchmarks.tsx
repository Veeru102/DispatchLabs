/**
 * The routing engine's published results: queries, traffic updates, forecasts and concurrent
 * readers under writes. Every figure is read from a committed report in `docs/` through
 * `/api/benchmarks/routing`; none is measured here, and each panel names its report.
 */

import { useEffect, useState } from 'react'

import { micros } from '../navigate/model'
import { GRAPH_NAMES, publishedApi, type PublishedRouting } from '../navigate/published'

const OURS = '#4a8df0'
const LOCK = '#e07b1f'
const LIVE = '#a66ee8'

export function RoutingBenchmarks(): React.JSX.Element {
  const [data, setData] = useState<PublishedRouting | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    publishedApi
      .routing()
      .then(setData)
      .catch((caught: unknown) => setError(String(caught instanceof Error ? caught.message : caught)))
  }, [])

  if (error) return <p className="rb-note">Routing reports unavailable: {error}</p>
  if (!data) return <p className="rb-note">Loading the routing reports…</p>

  return (
    <div className="rb">
      <Queries data={data} />
      <Updates data={data} />
      <Concurrency data={data} />
      <Forecasts data={data} />
    </div>
  )
}

// -- shared pieces -------------------------------------------------------------------------

function Source({ doc, generated, machine }: { doc: string; generated: string; machine: string }) {
  return (
    <div className="rb-source">
      <span className="tag published">Published</span>
      <code>{doc}</code> · {generated} · {machine}
    </div>
  )
}

/** Position on a log scale from `lo` to `hi`, as a percentage. */
function logPct(v: number, lo: number, hi: number): number {
  const t = (Math.log10(Math.max(v, lo)) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))
  return Math.max(1.5, Math.min(100, t * 100))
}

interface Bar {
  label: string
  sub?: string
  value: number
  color: string
  strong?: boolean
}

/** Horizontal bars on a shared log scale of microseconds, each labelled with its value. */
function LogBars({ bars, lo, hi }: { bars: Bar[]; lo: number; hi: number }) {
  return (
    <div className="rb-bars" role="table">
      {bars.map((b) => (
        <div className={`rb-bar-row ${b.strong ? 'strong' : ''}`} role="row" key={b.label}>
          <div className="rb-bar-label" role="rowheader">
            {b.label}
            {b.sub && <small>{b.sub}</small>}
          </div>
          <div className="rb-bar-track" role="cell" title={`${b.label}: ${dur(b.value)}`}>
            <div
              className="rb-bar"
              style={{
                width: `${logPct(b.value, lo, hi)}%`,
                background: b.color,
              }}
            />
            <span className="rb-bar-value">{dur(b.value)}</span>
          </div>
        </div>
      ))}
    </div>
  )
}

function Scale({ lo, hi }: { lo: number; hi: number }) {
  const step = hi / lo > 1e4 ? 100 : 10
  const ticks: number[] = []
  for (let v = lo; v <= hi * 1.0001; v *= step) ticks.push(v)
  const short = (us: number) => (us >= 1e6 ? `${us / 1e6} s` : us >= 1000 ? `${us / 1000} ms` : `${us} µs`)
  return (
    <div className="rb-scale">
      <div />
      <div className="rb-scale-track">
        {ticks.map((t) => (
          <span key={t} style={{ left: `${logPct(t, lo, hi)}%` }}>
            {short(t)}
          </span>
        ))}
      </div>
    </div>
  )
}

function Segmented<T extends string | number>(p: {
  value: T
  options: Array<{ value: T; label: string }>
  onChange: (v: T) => void
  label: string
}) {
  return (
    <div className="rb-seg" role="tablist" aria-label={p.label}>
      {p.options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="tab"
          aria-selected={o.value === p.value}
          className={o.value === p.value ? 'on' : ''}
          onClick={() => p.onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** Microseconds as µs, ms or s. */
export function dur(us: number): string {
  return us >= 1e6 ? `${(us / 1e6).toFixed(us >= 1e7 ? 0 : 1)} s` : micros(us)
}

function qps(q: number): string {
  return q >= 1000 ? `${Math.round(q / 1000)}k` : `${Math.round(q)}`
}

function times(x: number): string {
  return `${x >= 100 ? Math.round(x).toLocaleString('en-US') : x.toFixed(x >= 10 ? 0 : 1)}×`
}

// -- 1. queries ----------------------------------------------------------------------------

function Queries({ data }: { data: PublishedRouting }) {
  const q = data.queries
  const metro = q.graphs.find((g) => g.graph === 'chicago_metro') ?? q.graphs[0]
  const ours = metro?.engines.find((e) => e.role === 'ours')
  const ref = metro?.engines.find((e) => e.role === 'reference')
  const name = (e: string) => (e === 'Contraction hierarchy (ours)' ? 'Ours (CH)' : e)
  return (
    <section className="rb-panel">
      <header>
        <h3>Shortest-path queries</h3>
        {metro && ours && ref && (
          <p className="rb-headline">
            <strong>{micros(ours.p50_us)}</strong> for a random trip across Chicago metro, {times(metro.speedup)} faster
            than Dijkstra in SciPy and within {Math.round((ours.p50_us / ref.p50_us - 1) * 100)}% of RoutingKit, the
            reference C++ implementation.
          </p>
        )}
      </header>
      <div className="rb-grid3">
        {q.graphs.map((g) => (
          <div key={g.graph}>
            <h4>
              {GRAPH_NAMES[g.graph] ?? g.graph} <small>{g.junctions.toLocaleString('en-US')} junctions</small>
            </h4>
            <LogBars
              lo={1}
              hi={1e6}
              bars={g.engines.map((e) => ({
                label: name(e.name),
                value: e.p50_us,
                color: e.role === 'ours' ? OURS : e.role === 'reference' ? '#8b98a9' : '#4b5563',
                strong: e.role === 'ours',
              }))}
            />
            <Scale lo={1} hi={1e6} />
          </div>
        ))}
      </div>
      <p className="rb-foot">Median over random point-to-point queries, log scale.</p>
      <Source {...q} />
    </section>
  )
}

// -- 2. traffic updates ---------------------------------------------------------------------

function Updates({ data }: { data: PublishedRouting }) {
  const u = data.updates
  const [graph, setGraph] = useState(u.graphs[0]?.graph ?? '')
  const g = u.graphs.find((x) => x.graph === graph) ?? u.graphs[0]
  if (!g) return null
  const closed = g.changes[0]
  const epoch = g.changes.find((c) => !c.partial)
  const hi = 1e7
  return (
    <section className="rb-panel">
      <header>
        <h3>Traffic updates without a rebuild</h3>
        {closed && epoch && (
          <p className="rb-headline">
            Closing a road takes <strong>{micros(closed.ours_us)}</strong>; re-timing all{' '}
            {epoch.arcs.toLocaleString('en-US')} roads takes <strong>{micros(epoch.ours_us)}</strong>. Rebuilding a
            static hierarchy for the new weights takes {dur(closed.rebuild_us)} either way.
          </p>
        )}
        <Segmented
          label="Graph"
          value={g.graph}
          onChange={setGraph}
          options={u.graphs.map((x) => ({ value: x.graph, label: x.graph }))}
        />
      </header>
      <div className="rb-legend">
        <span>
          <i style={{ background: OURS }} /> our CCH
        </span>
        <span>
          <i style={{ background: '#8b98a9' }} /> RoutingKit CCH
        </span>
        <span>
          <i className="rule" /> rebuilding a static hierarchy
        </span>
      </div>
      <div className="rb-updates">
        {g.changes.map((c) => (
          <div key={c.change} className="rb-urow">
            <div className="rb-bar-label">
              {c.change}
              <small>
                {c.arcs.toLocaleString('en-US')} arcs · {c.partial ? 'partial update' : 'full re-customize'}
              </small>
            </div>
            <div
              className="rb-utrack"
              title={`${c.change}: ours ${dur(c.ours_us)}, RoutingKit ${dur(c.routingkit_us)}, rebuild ${dur(c.rebuild_us)}`}
            >
              <div className="rb-bar" style={{ width: `${logPct(c.ours_us, 1, hi)}%`, background: OURS }} />
              <div
                className="rb-bar thin"
                style={{ width: `${logPct(c.routingkit_us, 1, hi)}%`, background: '#8b98a9' }}
              />
              <div className="rb-rule" style={{ left: `${logPct(c.rebuild_us, 1, hi)}%` }} />
              <span className="rb-uval" style={{ left: `calc(${logPct(c.ours_us, 1, hi)}% + 6px)` }}>
                {dur(c.ours_us)}
              </span>
            </div>
            <div className="rb-x">{times(c.speedup)} faster</div>
          </div>
        ))}
        <div className="rb-urow scale">
          <div />
          <Scale lo={1} hi={hi} />
          <div />
        </div>
      </div>
      <p className="rb-foot">
        A customizable hierarchy (CCH) keeps its structure when the weights change and re-computes only the shortcuts
        the changed roads feed. The Navigate tab publishes every simulated traffic epoch and closure this way.
      </p>
      <Source {...u} />
    </section>
  )
}

// -- 3. concurrency ------------------------------------------------------------------------

function Concurrency({ data }: { data: PublishedRouting }) {
  const c = data.concurrency
  const readerCounts = [...new Set(c.writes.map((w) => w.readers))].sort((a, b) => a - b)
  const [readers, setReaders] = useState(readerCounts.at(-1) ?? 10)
  const patterns = [...new Set(c.writes.map((w) => w.writes))]
  const row = (writes: string, mode: 'lock' | 'snapshot') =>
    c.writes.find((w) => w.writes === writes && w.readers === readers && w.mode === mode)
  const worst = patterns.at(-1) ?? ''
  const wl = row(worst, 'lock')
  const ws = row(worst, 'snapshot')
  const hi = Math.max(...c.writes.map((w) => w.p999_corrected_us)) * 2
  return (
    <section className="rb-panel">
      <header>
        <h3>Answering while traffic changes: lock against snapshots</h3>
        {wl && ws && (
          <p className="rb-headline">
            With traffic re-published back to back, a reader-writer lock lets {readers} readers through{' '}
            <strong className="lock">{Math.round(wl.qps).toLocaleString('en-US')} queries/s</strong>; snapshots keep{' '}
            <strong className="snap">{Math.round(ws.qps / 1000)}k queries/s</strong>, because a query never waits for a
            write.
          </p>
        )}
      </header>
      <div className="rb-two">
        <div>
          <h4>
            Worst-case latency (p99.9) under writes
            <Segmented
              label="Readers"
              value={readers}
              onChange={setReaders}
              options={readerCounts.map((r) => ({
                value: r,
                label: `${r} readers`,
              }))}
            />
          </h4>
          <div className="rb-legend">
            <span>
              <i style={{ background: LOCK }} /> lock
            </span>
            <span>
              <i style={{ background: OURS }} /> snapshot
            </span>
          </div>
          {patterns.map((p) => {
            const l = row(p, 'lock')
            const s = row(p, 'snapshot')
            if (!l || !s) return null
            return (
              <div key={p} className="rb-update">
                <div className="rb-update-head">
                  <span>{p}</span>
                  <span className="rb-x">
                    {qps(l.qps)} vs {qps(s.qps)} q/s
                  </span>
                </div>
                <LogBars
                  lo={10}
                  hi={hi}
                  bars={[
                    { label: 'Lock', value: l.p999_corrected_us, color: LOCK },
                    {
                      label: 'Snapshot',
                      value: s.p999_corrected_us,
                      color: OURS,
                      strong: true,
                    },
                  ]}
                />
              </div>
            )
          })}
          <Scale lo={10} hi={hi} />
          <p className="rb-foot">
            Corrected for coordinated omission: queries a stalled reader would have sent count as waiting out the stall.
          </p>
        </div>
        <div>
          <h4>Throughput with no writes</h4>
          <ScalingChart scaling={c.scaling} />
          <p className="rb-foot">
            With nothing to write the two are the same: pinning a version costs a query nothing either way. The
            difference is all in what a write does to the readers.
          </p>
        </div>
      </div>
      <Source {...c} />
    </section>
  )
}

function ScalingChart({ scaling }: { scaling: PublishedRouting['concurrency']['scaling'] }) {
  const [hover, setHover] = useState<number | null>(null)
  const W = 360
  const H = 200
  const pad = { l: 44, r: 74, t: 10, b: 26 }
  const maxR = Math.max(...scaling.map((s) => s.readers))
  const maxQ = Math.ceil(Math.max(...scaling.map((s) => Math.max(s.lock_qps, s.snapshot_qps))) / 50_000) * 50_000
  const x = (r: number) => pad.l + ((r - 1) / (maxR - 1)) * (W - pad.l - pad.r)
  const y = (q: number) => H - pad.b - (q / maxQ) * (H - pad.t - pad.b)
  const line = (key: 'lock_qps' | 'snapshot_qps') =>
    scaling.map((s, i) => `${i ? 'L' : 'M'}${x(s.readers).toFixed(1)},${y(s[key]).toFixed(1)}`).join(' ')
  const last = scaling.at(-1)
  const h = hover === null ? null : scaling[hover]
  const yTicks = [0, maxQ / 2, maxQ]
  return (
    <svg
      className="rb-chart"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label="Queries per second against reader threads, lock and snapshot"
      onMouseLeave={() => setHover(null)}
    >
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="grid" />
          <text x={pad.l - 6} y={y(t) + 4} textAnchor="end">
            {t ? `${t / 1000}k` : '0'}
          </text>
        </g>
      ))}
      {scaling.map((s) => (
        <text key={s.readers} x={x(s.readers)} y={H - 8} textAnchor="middle">
          {s.readers}
        </text>
      ))}
      <text x={W - pad.r + 10} y={H - 8}>
        readers
      </text>
      <path d={line('lock_qps')} stroke={LOCK} strokeWidth={2} fill="none" />
      <path d={line('snapshot_qps')} stroke={OURS} strokeWidth={2} fill="none" strokeDasharray="5 3" />
      {last && (
        <>
          <text x={W - pad.r + 6} y={y(last.lock_qps) - 4} className="end">
            lock
          </text>
          <text x={W - pad.r + 6} y={y(last.snapshot_qps) + 12} className="end">
            snapshot
          </text>
        </>
      )}
      {h && (
        <g>
          <line x1={x(h.readers)} x2={x(h.readers)} y1={pad.t} y2={H - pad.b} className="cross" />
          <circle cx={x(h.readers)} cy={y(h.lock_qps)} r={4} fill={LOCK} stroke="#171d26" strokeWidth={2} />
          <circle cx={x(h.readers)} cy={y(h.snapshot_qps)} r={4} fill={OURS} stroke="#171d26" strokeWidth={2} />
          <text
            x={x(h.readers) + (h.readers > maxR / 2 ? -8 : 8)}
            y={pad.t + 12}
            textAnchor={h.readers > maxR / 2 ? 'end' : 'start'}
            className="tip"
          >
            {h.readers} readers: lock {Math.round(h.lock_qps / 1000)}k, snapshot {Math.round(h.snapshot_qps / 1000)}k
            q/s
          </text>
        </g>
      )}
      {scaling.map((s, i) => (
        <rect
          key={s.readers}
          x={x(s.readers) - 14}
          y={pad.t}
          width={28}
          height={H - pad.t - pad.b}
          fill="transparent"
          onMouseEnter={() => setHover(i)}
        />
      ))}
    </svg>
  )
}

// -- 4. forecasts --------------------------------------------------------------------------

const PLANNER_NAMES: Record<string, { name: string; color: string }> = {
  'free flow': { name: 'No traffic', color: '#4b5563' },
  'snapshot (live)': { name: 'Current traffic', color: LIVE },
  profile: { name: 'Historical profile', color: '#8b98a9' },
  blend: { name: 'Blend (time-aware)', color: OURS },
}

function Forecasts({ data }: { data: PublishedRouting }) {
  const f = data.forecasts
  return (
    <section className="rb-panel">
      <header>
        <h3>Planning on the traffic ahead</h3>
        <p className="rb-headline">
          How far off each planner's arrival time is on long trips, against perfect foresight. On simulated traffic,
          planning ahead cuts the ETA error from{' '}
          {fmtMin(f.datasets.find((d) => !d.real)?.planners.find((p) => p.planner === 'snapshot (live)')?.eta_error_s)}{' '}
          to {fmtMin(f.datasets.find((d) => !d.real)?.planners.find((p) => p.planner === 'blend')?.eta_error_s)}; on
          recorded Chicago speeds, which cover a small share of each route, the gain is small.
        </p>
      </header>
      <div className="rb-two">
        {f.datasets.map((d) => {
          const planners = d.planners.filter((p) => PLANNER_NAMES[p.planner])
          const hi = Math.max(...planners.map((p) => p.eta_error_s))
          return (
            <div key={d.dataset}>
              <h4>
                {d.real ? 'Recorded Chicago traffic' : 'Simulated traffic'}{' '}
                <span className={`tag ${d.real ? 'real' : 'simulated'}`}>{d.real ? 'Recorded' : 'Simulated'}</span>
              </h4>
              <p className="rb-dataset">{d.trips.replace(/:$/, '')}</p>
              <div className="rb-bars">
                {planners.map((p) => {
                  const meta = PLANNER_NAMES[p.planner]!
                  return (
                    <div className={`rb-bar-row ${p.planner === 'blend' ? 'strong' : ''}`} key={p.planner}>
                      <div className="rb-bar-label">
                        {meta.name}
                        <small>
                          +{p.extra_mean_pct.toFixed(1)}% drive time · best route on {p.optimal_pct}%
                        </small>
                      </div>
                      <div className="rb-bar-track" title={`${meta.name}: mean ETA error ${fmtMin(p.eta_error_s)}`}>
                        <div
                          className="rb-bar"
                          style={{
                            width: `${Math.max(1.5, (p.eta_error_s / hi) * 100)}%`,
                            background: meta.color,
                          }}
                        />
                        <span className="rb-bar-value">{fmtMin(p.eta_error_s)}</span>
                      </div>
                    </div>
                  )
                })}
              </div>
              <p className="rb-foot">Bars: mean absolute ETA error, predicted against actual arrival. Under each planner: its extra drive time over perfect foresight, and the share of trips on which it found the best route.</p>
            </div>
          )
        })}
      </div>
      <Source {...f} />
    </section>
  )
}

function fmtMin(s: number | undefined): string {
  if (s === undefined) return '—'
  return s >= 60 ? `${(s / 60).toFixed(1)} min` : `${Math.round(s)} s`
}
