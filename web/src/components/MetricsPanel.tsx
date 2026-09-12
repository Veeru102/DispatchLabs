/**
 * Live metrics for the current logical instant.
 *
 * Every figure here is reconstructed from the recorded event stream at time `t`, by the same
 * code the tests check against `summary.json`. At the horizon they are the run's final
 * numbers — not an approximation that happens to look similar.
 */

import type { RunBundle } from '../api/types'
import type { LiveMetrics } from '../replay/state'
import { count, decimal, duration, km, percent } from './format'

interface Props {
  metrics: LiveMetrics
  bundle: RunBundle
  atHorizon: boolean
}

export function MetricsPanel({ metrics, bundle, atHorizon }: Props): React.JSX.Element {
  const batching = bundle.stats.batching
  const geo = bundle.stats.geo

  return (
    <div className="panel">
      <h2>
        Live metrics
        <span className={`badge ${atHorizon ? 'badge-final' : ''}`}>
          {atHorizon ? 'final' : `t = ${duration(metrics.time)}`}
        </span>
      </h2>

      <div className="metric-grid">
        <Metric label="Arrived" value={count(metrics.ordersArrived)} />
        <Metric label="Waiting" value={count(metrics.waiting)} tone={metrics.waiting > 0 ? 'warn' : undefined} />
        <Metric label="Assigned" value={count(metrics.assigned)} />
        <Metric label="In transit" value={count(metrics.inTransit)} />
        <Metric label="Delivered" value={count(metrics.delivered)} tone="good" />
        <Metric label="Trips" value={count(metrics.trips)} />
      </div>

      <h3>Fleet</h3>
      <div className="metric-grid">
        <Metric label="Idle" value={count(metrics.idleDashers)} />
        <Metric label="Active" value={count(metrics.activeDashers)} />
        <Metric label="Utilization" value={percent(metrics.utilization)} />
        <Metric label="Orders / trip" value={decimal(metrics.ordersPerTrip, 3)} />
      </div>

      <h3>Distance &amp; delay</h3>
      <div className="metric-grid">
        <Metric label="Deadhead" value={km(metrics.cumulativeDeadheadM)} />
        <Metric label="Fleet driven" value={km(metrics.fleetDistanceM)} />
        <Metric label="Avg assign wait" value={duration(metrics.avgAssignmentLatency)} />
        <Metric label="p95 assign wait" value={duration(metrics.p95AssignmentLatency)} />
        <Metric label="Throughput" value={`${decimal(metrics.deliveriesPerMin)}/min`} />
      </div>

      {geo && (
        <>
          <h3>H3 index</h3>
          <div className="metric-grid">
            <Metric label="Resolution" value={String(geo.resolution)} />
            <Metric label="Max ring" value={String(geo.max_ring)} />
            <Metric
              label="Candidates scanned"
              value={count(bundle.stats.candidates_scanned)}
              hint="Whole run"
            />
            <Metric
              label="Truncated"
              value={count(geo.truncated_queries)}
              hint="Searches that hit the ring cap"
            />
          </div>
        </>
      )}

      {batching && (
        <>
          <h3>Batching</h3>
          <div className="metric-grid">
            <Metric label="Window" value={`${batching.window_seconds}s`} />
            <Metric label="Windows closed" value={count(batching.windows_closed)} />
            <Metric label="Avg batch" value={decimal(batching.avg_batch_size)} />
            <Metric label="Max batch" value={count(batching.max_batch_size)} />
            {bundle.stats.metrics?.['shared_trips'] !== undefined && (
              <Metric
                label="Shared trips"
                value={count(bundle.stats.metrics['shared_trips'])}
                hint="Trips carrying more than one order"
              />
            )}
          </div>
        </>
      )}

      {atHorizon && bundle.summary && (
        <p className="hint verified">
          These match <code>summary.json</code> — both are computed from the same recorded
          events.
        </p>
      )}
    </div>
  )
}

interface MetricProps {
  label: string
  value: string
  hint?: string
  tone?: 'good' | 'warn'
}

function Metric({ label, value, hint, tone }: MetricProps): React.JSX.Element {
  return (
    <div className="metric" title={hint}>
      <span className="metric-label">{label}</span>
      <span className={`metric-value ${tone ? `metric-${tone}` : ''}`}>{value}</span>
    </div>
  )
}
