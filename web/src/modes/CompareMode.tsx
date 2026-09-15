/**
 * Two strategies, one scenario.
 *
 * The comparison is only worth anything if both sides face identical demand, which is why
 * the backend builds both configs from one `ScenarioConfig` with only `strategy` differing.
 * The two maps then share a clock and a camera, so a difference on screen is a difference in
 * dispatch behaviour rather than in what each side happened to be asked to do.
 *
 * Differences are computed from the two runs' actual summaries. Nothing here is a stored
 * claim about how strategies rank.
 */

import { useCallback, useMemo, useState } from 'react'

import { api, ApiError } from '../api/client'
import type {
  CityPreset,
  ComparisonBundle,
  LoadPreset,
  RunBundle,
  SimulationRequest,
  StrategyInfo,
  StrategyName,
} from '../api/types'
import { Legend } from '../components/Legend'
import { PlaybackBar } from '../components/PlaybackBar'
import { ScenarioForm } from '../components/ScenarioForm'
import { SimulationMap } from '../components/SimulationMap'
import { STRATEGY_LABELS, count, decimal, duration, km, millis, percent } from '../components/format'
import { stateAt, type ReplayState } from '../replay/state'
import { buildTimeline, type Timeline } from '../replay/timeline'
import { usePlayback } from '../replay/usePlayback'

interface Props {
  cities: CityPreset[]
  loads: LoadPreset[]
  strategies: StrategyInfo[]
  request: SimulationRequest
  onRequestChange: (next: SimulationRequest) => void
}

interface Camera {
  center: [number, number]
  zoom: number
}

export function CompareMode({
  cities,
  loads,
  strategies,
  request,
  onRequestChange,
}: Props): React.JSX.Element {
  const [pair, setPair] = useState<{ a: StrategyName; b: StrategyName }>({
    a: 'naive',
    b: 'h3_greedy',
  })
  const [comparison, setComparison] = useState<ComparisonBundle | null>(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [camera, setCamera] = useState<Camera | null>(null)

  const timelineA = useMemo(
    () => (comparison ? buildTimeline(comparison.a) : null),
    [comparison],
  )
  const timelineB = useMemo(
    () => (comparison ? buildTimeline(comparison.b) : null),
    [comparison],
  )
  // One clock drives both sides: the whole point is to watch the same instant twice.
  const horizon = timelineA?.horizon ?? 0
  const playback = usePlayback(horizon)

  const stateA = useMemo(
    () => (timelineA ? stateAt(timelineA, playback.time) : null),
    [timelineA, playback.time],
  )
  const stateB = useMemo(
    () => (timelineB ? stateAt(timelineB, playback.time) : null),
    [timelineB, playback.time],
  )

  const run = useCallback(async () => {
    if (pair.a === pair.b) {
      setError('Choose two different strategies.')
      return
    }
    setRunning(true)
    setError(null)
    try {
      const { strategy: _ignored, ...scenario } = request
      setComparison(await api.compare({ ...scenario, strategy_a: pair.a, strategy_b: pair.b }))
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : String(caught))
    } finally {
      setRunning(false)
    }
  }, [request, pair])

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="panel">
          <h2>Strategies</h2>
          <StrategyPicker
            label="A"
            value={pair.a}
            strategies={strategies}
            onChange={(a) => setPair((p) => ({ ...p, a }))}
          />
          <StrategyPicker
            label="B"
            value={pair.b}
            strategies={strategies}
            onChange={(b) => setPair((p) => ({ ...p, b }))}
          />
          <div className="preset-row">
            {SUGGESTED.map(({ a, b, load }) => (
              <button
                key={`${a}-${b}`}
                type="button"
                className={`chip ${pair.a === a && pair.b === b ? 'chip-active' : ''}`}
                title={SUGGESTED.find((c) => c.a === a && c.b === b)?.lookFor}
                onClick={() => {
                  setPair({ a, b })
                  // Each documented claim holds under a particular load; open on that one
                  // so the comparison shows what the report shows.
                  const preset = loads.find((l) => l.id === load)
                  if (preset) {
                    onRequestChange({
                      ...request,
                      num_dashers: preset.num_dashers,
                      arrival_rate_per_min: preset.arrival_rate_per_min,
                    })
                  }
                }}
              >
                {SHORT[a]} vs {SHORT[b]}
              </button>
            ))}
          </div>
          <p className="hint">
            {SUGGESTED.find((c) => c.a === pair.a && c.b === pair.b)?.lookFor ??
              'Both runs use the same city, seed, fleet and order stream — only the matching strategy differs.'}
          </p>
        </div>

        <ScenarioForm
          value={request}
          cities={cities}
          loads={loads}
          strategies={strategies}
          running={running}
          onChange={onRequestChange}
          onRun={run}
          showStrategy={false}
        />
        {error && <div className="error">{error}</div>}

        {comparison && <DifferenceTable comparison={comparison} />}
      </aside>

      <main className="stage">
        {comparison && stateA && stateB && timelineA && timelineB ? (
          <>
            <div className="compare-grid">
              <ComparePane
                bundle={comparison.a}
                state={stateA}
                timeline={timelineA}
                camera={camera}
                onCamera={setCamera}
                flashSeconds={playback.speed * 1.2}
              />
              <ComparePane
                bundle={comparison.b}
                state={stateB}
                timeline={timelineB}
                camera={camera}
                onCamera={setCamera}
                flashSeconds={playback.speed * 1.2}
              />
            </div>
            <PlaybackBar playback={playback} horizon={horizon} />
            <Legend className="legend-compare" isRoad={comparison.a.travel_model.kind === 'road'} />
          </>
        ) : (
          <div className="empty-stage">
            <h2>{running ? 'Running both strategies…' : 'No comparison yet'}</h2>
            <p>
              {running
                ? 'Each strategy is running the identical scenario in the Python engine.'
                : 'Pick two strategies and a scenario, then press Run simulation. Both runs share one seed, so any difference you see is the strategy.'}
            </p>
          </div>
        )}
      </main>
    </div>
  )
}

/** The three documented claims, each with the load it is claimed under. */
const SUGGESTED: Array<{ a: StrategyName; b: StrategyName; load: string; lookFor: string }> = [
  {
    a: 'naive',
    b: 'h3_greedy',
    load: 'loaded',
    lookFor: 'Identical assignments — the index changes how the nearest dasher is found, never which one. Look for "Assignments: identical" and the candidates-scanned row.',
  },
  {
    a: 'h3_greedy',
    b: 'hungarian_batch',
    load: 'loaded',
    lookFor: 'Optimal assignment cuts deadhead per order at capacity. Switch to the Light preset to see the benefit vanish.',
  },
  {
    a: 'hungarian_batch',
    b: 'batched',
    load: 'loaded',
    lookFor: 'Batching lowers trips per order and p95 assignment wait, for a little more distance per trip.',
  },
]

const SHORT: Record<StrategyName, string> = {
  naive: 'naive',
  h3_greedy: 'h3',
  hungarian_batch: 'optimal',
  batched: 'batched',
}

function StrategyPicker({
  label,
  value,
  strategies,
  onChange,
}: {
  label: string
  value: StrategyName
  strategies: StrategyInfo[]
  onChange: (value: StrategyName) => void
}): React.JSX.Element {
  return (
    <label className="field">
      <span>Strategy {label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value as StrategyName)}>
        {strategies.map((s) => (
          <option key={s.name} value={s.name}>
            {s.label}
          </option>
        ))}
      </select>
    </label>
  )
}

function ComparePane({
  bundle,
  state,
  timeline,
  camera,
  onCamera,
  flashSeconds,
}: {
  bundle: RunBundle
  state: ReplayState
  timeline: Timeline
  camera: Camera | null
  onCamera: (camera: Camera) => void
  flashSeconds: number
}): React.JSX.Element {
  return (
    <section className="compare-pane">
      <header className="compare-header">
        <h3>{STRATEGY_LABELS[bundle.strategy ?? ''] ?? bundle.strategy}</h3>
        <div className="compare-stats">
          <span title="Orders delivered so far">{count(state.metrics.delivered)} delivered</span>
          <span title="Trips dispatched so far">{count(state.metrics.trips)} trips</span>
          <span title="Cumulative deadhead distance">{km(state.metrics.cumulativeDeadheadM)}</span>
          <span title="Fleet utilization">{percent(state.metrics.utilization)}</span>
        </div>
      </header>
      <SimulationMap
        city={bundle.city}
        dashers={state.dashers}
        time={state.time}
        orders={state.orders}
        selectedTrip={null}
        selectedOrder={null}
        h3Overlay={null}
        showDelivered={false}
        flashSeconds={flashSeconds}
        onSelect={() => undefined}
        camera={camera}
        onCameraMove={onCamera}
      />
      <footer className="compare-footer">
        <span>
          {count(timeline.trips.length)} trips over the run · {count(bundle.orders.length)} orders
        </span>
      </footer>
    </section>
  )
}

/** Final differences, computed from the two runs' own summaries. */
function DifferenceTable({ comparison }: { comparison: ComparisonBundle }): React.JSX.Element {
  const { a, b } = comparison
  const rows = buildRows(a, b)

  return (
    <div className="panel">
      <h2>Final difference</h2>
      <p className="hint">
        {STRATEGY_LABELS[b.strategy ?? ''] ?? b.strategy} relative to{' '}
        {STRATEGY_LABELS[a.strategy ?? ''] ?? a.strategy}, from each run&apos;s summary.
      </p>
      <table className="diff-table">
        <thead>
          <tr>
            <th>Metric</th>
            <th>A</th>
            <th>B</th>
            <th>Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <td title={row.hint}>{row.label}</td>
              <td>{row.a}</td>
              <td>{row.b}</td>
              <td className={row.tone}>{row.change}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint">
        Compute time {millis(a.compute.wall_seconds)} vs {millis(b.compute.wall_seconds)}.
        <em>Wall-clock, machine-dependent — not part of the deterministic run output.</em>
      </p>
    </div>
  )
}

interface DiffRow {
  label: string
  a: string
  b: string
  change: string
  tone: string
  hint?: string
}

function buildRows(a: RunBundle, b: RunBundle): DiffRow[] {
  const rows: DiffRow[] = []
  const ma = a.stats.metrics ?? {}
  const mb = b.stats.metrics ?? {}

  const assignedA = Math.max(a.summary?.total_assigned ?? 0, 1)
  const assignedB = Math.max(b.summary?.total_assigned ?? 0, 1)

  rows.push(
    row(
      'Deadhead / order',
      (ma['total_deadhead'] ?? 0) / assignedA,
      (mb['total_deadhead'] ?? 0) / assignedB,
      km,
      'lower',
      'What the assignment strategies actually minimise',
    ),
  )
  rows.push(
    row(
      'Trips / order',
      (ma['total_trips'] ?? 0) / assignedA,
      (mb['total_trips'] ?? 0) / assignedB,
      (v) => decimal(v, 3),
      'lower',
      'What batching reduces',
    ),
  )
  rows.push(
    row(
      'Distance / delivered order',
      ma['distance_per_completed_order'] ?? 0,
      mb['distance_per_completed_order'] ?? 0,
      km,
      'lower',
      'Counts only trips that finished, so the horizon does not penalise longer trips',
    ),
  )
  rows.push(
    row(
      'p95 assign wait',
      a.summary?.p95_assignment_latency ?? 0,
      b.summary?.p95_assignment_latency ?? 0,
      duration,
      'lower',
    ),
  )
  rows.push(
    row(
      'Candidates scanned',
      a.stats.candidates_scanned ?? 0,
      b.stats.candidates_scanned ?? 0,
      count,
      'lower',
      'Lookup cost — a count, so it is deterministic rather than a flaky timing',
    ),
  )
  rows.push(
    row('Delivered', ma['total_delivered'] ?? 0, mb['total_delivered'] ?? 0, count, 'higher'),
  )
  rows.push(
    row(
      'Utilization',
      a.summary?.avg_dasher_utilization ?? 0,
      b.summary?.avg_dasher_utilization ?? 0,
      (v) => percent(v),
      'neutral',
    ),
  )

  // Identical assignments are the whole claim behind the H3 index: same decisions, cheaper
  // to reach. Worth saying outright when it holds.
  const sameDecisions =
    a.orders.length === b.orders.length &&
    a.orders.every((order, i) => order.dasher_id === b.orders[i]?.dasher_id)
  if (sameDecisions) {
    rows.push({
      label: 'Assignments',
      a: '—',
      b: '—',
      change: 'identical',
      tone: 'diff-good',
      hint: 'Every order went to the same dasher in both runs',
    })
  }
  return rows
}

function row(
  label: string,
  valueA: number,
  valueB: number,
  format: (value: number) => string,
  better: 'lower' | 'higher' | 'neutral',
  hint?: string,
): DiffRow {
  const change = valueA === 0 ? 0 : ((valueB - valueA) / valueA) * 100
  const improved = better === 'lower' ? change < 0 : change > 0
  const tone =
    better === 'neutral' || Math.abs(change) < 0.05 ? '' : improved ? 'diff-good' : 'diff-bad'
  return {
    label,
    a: format(valueA),
    b: format(valueB),
    change: valueA === 0 ? '—' : `${change > 0 ? '+' : ''}${change.toFixed(1)}%`,
    tone,
    hint,
  }
}
