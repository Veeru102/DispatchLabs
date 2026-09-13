/** Configure one scenario, run the real simulator, and replay the result. */

import { useCallback, useEffect, useMemo, useState } from 'react'

import { api, ApiError } from '../api/client'
import type { CityPreset, LoadPreset, RunBundle, SimulationRequest, StrategyInfo } from '../api/types'
import { Inspector, SolverTiming } from '../components/Inspector'
import { MetricsPanel } from '../components/MetricsPanel'
import { PlaybackBar } from '../components/PlaybackBar'
import { ScenarioForm } from '../components/ScenarioForm'
import { SimulationMap, type H3Overlay, type MapSelection } from '../components/SimulationMap'
import { millis } from '../components/format'
import { stateAt } from '../replay/state'
import { buildTimeline } from '../replay/timeline'
import { locationKey, overlayForTrace, traceIndex } from '../replay/h3overlay'
import { usePlayback } from '../replay/usePlayback'

interface Props {
  cities: CityPreset[]
  loads: LoadPreset[]
  strategies: StrategyInfo[]
  request: SimulationRequest
  onRequestChange: (next: SimulationRequest) => void
  bundle: RunBundle | null
  onBundle: (bundle: RunBundle | null) => void
}

export function SimulateMode({
  cities,
  loads,
  strategies,
  request,
  onRequestChange,
  bundle,
  onBundle,
}: Props): React.JSX.Element {
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [selection, setSelection] = useState<MapSelection | null>(null)
  const [showDelivered, setShowDelivered] = useState(false)
  const [showAllRoutes, setShowAllRoutes] = useState(false)
  const [showH3, setShowH3] = useState(true)
  const [showHotspots, setShowHotspots] = useState(true)

  const timeline = useMemo(() => (bundle ? buildTimeline(bundle) : null), [bundle])
  const playback = usePlayback(timeline?.horizon ?? 0)
  const state = useMemo(
    () => (timeline ? stateAt(timeline, playback.time) : null),
    [timeline, playback.time],
  )

  const traces = useMemo(() => traceIndex(bundle?.geo_traces ?? []), [bundle])

  // Clear the selection when a new run replaces the old one: the ids do not carry over.
  useEffect(() => {
    setSelection(null)
  }, [bundle?.run_id])

  const run = useCallback(async () => {
    setRunning(true)
    setError(null)
    try {
      onBundle(await api.simulate(request))
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : String(caught))
    } finally {
      setRunning(false)
    }
  }, [request, onBundle])

  const selectedOrder =
    selection?.kind === 'order' ? (state?.orders.find((o) => o.id === selection.id) ?? null) : null
  const selectedDasher =
    selection?.kind === 'dasher'
      ? (state?.dashers.find((d) => d.id === selection.id) ?? null)
      : null

  // The trip behind whatever is selected, so the map can draw its full route.
  const selectedTrip = useMemo(() => {
    if (selectedDasher?.trip) return selectedDasher.trip
    if (selectedOrder?.tripId && timeline) return timeline.tripsById.get(selectedOrder.tripId) ?? null
    return null
  }, [selectedDasher, selectedOrder, timeline])

  const selectedTrace = useMemo(() => {
    if (!selectedOrder) return null
    return traces.get(locationKey(selectedOrder.pickup[0], selectedOrder.pickup[1])) ?? null
  }, [selectedOrder, traces])

  const h3Overlay: H3Overlay | null = useMemo(() => {
    if (!showH3 || !selectedTrace) return null
    return overlayForTrace(selectedTrace)
  }, [showH3, selectedTrace])

  // Context the overlays depend on. The H3 toggle only exists when the run recorded
  // searches — which only an index-backed strategy can — and hotspots only when the demand
  // was clustered; neither is offered as an empty control.
  const hasTraces = (bundle?.geo_traces.length ?? 0) > 0
  const demand = bundle?.stats.demand ?? null
  const isRoad = bundle?.travel_model.kind === 'road'

  return (
    <div className="layout">
      <aside className="sidebar">
        <ScenarioForm
          value={request}
          cities={cities}
          loads={loads}
          strategies={strategies}
          running={running}
          onChange={onRequestChange}
          onRun={run}
        />
        {error && <div className="error">{error}</div>}
        {bundle && (
          <>
            <div className="panel compute">
              <h2>Run</h2>
              <div className="detail-row">
                <span>Scenario</span>
                <span className="detail-value">
                  <code>{bundle.scenario_id}</code>
                </span>
              </div>
              <div className="detail-row" title="Wall-clock time the Python engine took">
                <span>Compute time</span>
                <span className="detail-value">{millis(bundle.compute.wall_seconds)}</span>
              </div>
              <div className="detail-row">
                <span>Events</span>
                <span className="detail-value">
                  {bundle.stats.events_processed.toLocaleString()}
                </span>
              </div>
              <SolverTiming bundle={bundle} />
            </div>
            {state && (
              <MetricsPanel
                metrics={state.metrics}
                bundle={bundle}
                atHorizon={playback.time >= (timeline?.horizon ?? 0) - 1e-9}
              />
            )}
          </>
        )}
      </aside>

      <main className="stage">
        {bundle && state && timeline ? (
          <>
            <SimulationMap
              city={bundle.city}
              dashers={state.dashers}
              time={state.time}
              orders={state.orders}
              selectedTrip={selectedTrip}
              selectedOrder={selectedOrder}
              h3Overlay={h3Overlay}
              showDelivered={showDelivered}
              routeMode={showAllRoutes ? 'all' : 'selected'}
              demand={showHotspots ? demand : null}
              onSelect={setSelection}
            />
            <PlaybackBar playback={playback} horizon={timeline.horizon}>
              <label className="checkbox inline">
                <input
                  type="checkbox"
                  checked={showDelivered}
                  onChange={(e) => setShowDelivered(e.target.checked)}
                />
                <span>Delivered</span>
              </label>
              <label className="checkbox inline" title="Every active route at once; the selected trip is always drawn">
                <input
                  type="checkbox"
                  checked={showAllRoutes}
                  onChange={(e) => setShowAllRoutes(e.target.checked)}
                />
                <span>All routes</span>
              </label>
              {demand && (
                <label className="checkbox inline" title="One-sigma disks of the seeded demand hotspots">
                  <input
                    type="checkbox"
                    checked={showHotspots}
                    onChange={(e) => setShowHotspots(e.target.checked)}
                  />
                  <span>Hotspots</span>
                </label>
              )}
              {hasTraces && (
                <label className="checkbox inline">
                  <input
                    type="checkbox"
                    checked={showH3}
                    onChange={(e) => setShowH3(e.target.checked)}
                  />
                  <span>H3 cells</span>
                </label>
              )}
            </PlaybackBar>
            <Inspector
              timeline={timeline}
              bundle={bundle}
              order={selectedOrder}
              dasher={selectedDasher}
              trip={selectedTrip}
              trace={selectedTrace}
              onSelectOrder={(id) => setSelection({ kind: 'order', id })}
              onSelectDasher={(id) => setSelection({ kind: 'dasher', id })}
              onClear={() => setSelection(null)}
            />
            <Legend
              hasTraces={hasTraces && showH3}
              hasHotspots={demand !== null && showHotspots}
              isRoad={isRoad}
              selectionOnly={!showAllRoutes}
            />
          </>
        ) : (
          <EmptyStage running={running} />
        )}
      </main>
    </div>
  )
}

function EmptyStage({ running }: { running: boolean }): React.JSX.Element {
  return (
    <div className="empty-stage">
      <h2>{running ? 'Running the simulation…' : 'No run loaded'}</h2>
      <p>
        {running
          ? 'The Python engine is processing the event queue.'
          : 'Configure a scenario and press Run simulation. The run executes in the real discrete-event engine; what you see here is a replay of its recorded event log.'}
      </p>
    </div>
  )
}

interface LegendProps {
  hasTraces: boolean
  hasHotspots: boolean
  isRoad: boolean
  selectionOnly: boolean
}

function Legend({ hasTraces, hasHotspots, isRoad, selectionOnly }: LegendProps): React.JSX.Element {
  return (
    <div className="legend">
      <span className="legend-item">
        <i className="dot dot-idle" /> idle
      </span>
      <span className="legend-item">
        <i className="dot dot-pickup" /> to pickup
      </span>
      <span className="legend-item">
        <i className="dot dot-dropoff" /> delivering
      </span>
      <span className="legend-item">
        <i className="dot dot-batched" /> shared trip
      </span>
      <span className="legend-item">
        <i className="dot dot-assigned" /> assigned order
      </span>
      <span className="legend-item">
        <i className="dot dot-waiting" /> waiting order
      </span>
      {hasTraces && (
        <span className="legend-item">
          <i className="dot dot-cell" /> searched H3 cells (select an order)
        </span>
      )}
      {hasHotspots && (
        <span className="legend-item">
          <i className="dot dot-hotspot" /> demand hotspots
        </span>
      )}
      {isRoad && <span className="legend-item legend-note">routes follow the road network</span>}
      {selectionOnly && (
        <span className="legend-item legend-note">click a dasher or order to see its route</span>
      )}
    </div>
  )
}
