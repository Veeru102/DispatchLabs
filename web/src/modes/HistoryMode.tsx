/**
 * Run history, straight off the filesystem.
 *
 * The `runs/` directory is the store — the same directory the CLI writes to, so a run made
 * in a terminal appears here and can be replayed like any other. No database, and nothing
 * cached: the listing is whatever is on disk right now.
 */

import { useCallback, useEffect, useState } from 'react'

import { api, ApiError } from '../api/client'
import type { RunBundle, RunListEntry } from '../api/types'
import { STRATEGY_LABELS, count, decimal, duration, millis, percent } from '../components/format'

interface Props {
  onOpen: (bundle: RunBundle) => void
}

export function HistoryMode({ onOpen }: Props): React.JSX.Element {
  const [runs, setRuns] = useState<RunListEntry[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [opening, setOpening] = useState<string | null>(null)

  const refresh = useCallback(() => {
    setError(null)
    api
      .runs()
      .then(setRuns)
      .catch((caught: unknown) =>
        setError(caught instanceof ApiError ? caught.message : String(caught)),
      )
  }, [])

  useEffect(refresh, [refresh])

  const open = useCallback(
    async (runId: string) => {
      setOpening(runId)
      setError(null)
      try {
        onOpen(await api.run(runId))
      } catch (caught) {
        setError(caught instanceof ApiError ? caught.message : String(caught))
      } finally {
        setOpening(null)
      }
    },
    [onOpen],
  )

  if (error && !runs) {
    return (
      <div className="empty-stage">
        <h2>Could not list runs</h2>
        <p>{error}</p>
      </div>
    )
  }
  if (!runs) return <div className="empty-stage"><h2>Loading runs…</h2></div>
  if (runs.length === 0) {
    return (
      <div className="empty-stage">
        <h2>No runs yet</h2>
        <p>
          Runs appear here once you run a simulation — from this app or from{' '}
          <code>python scripts/run_scenario.py</code>. Both write the same artifacts to{' '}
          <code>runs/</code>.
        </p>
      </div>
    )
  }

  return (
    <div className="history">
      <div className="history-header">
        <h2>
          Runs <small>{runs.length} on disk, newest first</small>
        </h2>
        <button type="button" className="chip" onClick={refresh}>
          Refresh
        </button>
      </div>
      {error && <div className="error">{error}</div>}
      <div className="table-scroll">
        <table className="run-table">
          <thead>
            <tr>
              <th>Run</th>
              <th>Strategy</th>
              <th>City</th>
              <th className="num">Dashers</th>
              <th className="num">Rate</th>
              <th className="num">Duration</th>
              <th className="num">Seed</th>
              <th className="num">Assigned</th>
              <th className="num">Utilization</th>
              <th className="num">p95 wait</th>
              <th className="num">Compute</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.run_id}>
                <td title={run.created_at}>
                  <code>{run.scenario_id}</code>
                </td>
                <td>{STRATEGY_LABELS[run.strategy ?? ''] ?? run.strategy ?? '—'}</td>
                <td>{cityName(run.city)}</td>
                <td className="num">{count(run.config?.num_dashers)}</td>
                <td className="num">{decimal(run.config?.arrival_rate_per_min, 0)}/min</td>
                <td className="num">{decimal(run.config?.duration_minutes, 0)} min</td>
                <td className="num">{run.config?.seed ?? '—'}</td>
                <td className="num">
                  {run.summary
                    ? `${count(run.summary.total_assigned)} / ${count(run.summary.total_orders)}`
                    : '—'}
                </td>
                <td className="num">{percent(run.summary?.avg_dasher_utilization)}</td>
                <td className="num">{duration(run.summary?.p95_assignment_latency)}</td>
                <td className="num" title="Wall-clock time the engine took">
                  {millis(run.wall_seconds)}
                </td>
                <td>
                  <button
                    type="button"
                    className="chip"
                    disabled={!run.has_events || opening === run.run_id}
                    title={run.has_events ? 'Replay this run' : 'This run has no event log'}
                    onClick={() => void open(run.run_id)}
                  >
                    {opening === run.run_id ? 'Opening…' : 'Replay'}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/** `san_francisco` as San Francisco. */
function cityName(id: string | null | undefined): string {
  if (!id) return '—'
  return id
    .split('_')
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ')
}
