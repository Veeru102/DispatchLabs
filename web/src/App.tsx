/**
 * Application shell: the route planner, and four views over the dispatch simulation.
 *
 * State lives here because it is genuinely shared — the scenario the user has configured
 * carries between Simulate and Compare, and a run opened from history lands in Simulate.
 * That is a handful of values, so `useState` is enough; a store would be ceremony.
 */

import { useCallback, useEffect, useState } from 'react'

import { api, ApiError } from './api/client'
import type { CityPreset, LoadPreset, RunBundle, SimulationRequest, StrategyInfo } from './api/types'
import { Logo } from './components/Icons'
import { BenchmarksMode } from './modes/BenchmarksMode'
import { CompareMode } from './modes/CompareMode'
import { HistoryMode } from './modes/HistoryMode'
import { NavigateMode } from './navigate/NavigateMode'
import { SimulateMode } from './modes/SimulateMode'

type Mode = 'navigate' | 'simulate' | 'compare' | 'benchmarks' | 'history'

const MODES: Array<{ id: Mode; label: string }> = [
  { id: 'navigate', label: 'Navigate' },
  { id: 'simulate', label: 'Simulate' },
  { id: 'compare', label: 'Compare' },
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'history', label: 'Runs' },
]

/** Shown in the top bar. Kept short; the full note from the API is the tooltip. */
const TRAVEL_LABELS: Record<string, string> = {
  haversine: 'Straight-line travel',
  road: 'Road-network travel',
}
const TRAVEL_HINTS: Record<string, string> = {
  haversine:
    'The simulation measures great-circle distance and moves at a constant speed. No road network, routing, or traffic model.',
  road: "Shortest-path distance over the city's OpenStreetMap road network at a constant speed. One-way streets honoured; no traffic model.",
}

const DEFAULT_REQUEST: SimulationRequest = {
  city: 'madison',
  strategy: 'h3_greedy',
  seed: 42,
  // The Loaded preset: the measured knee, where strategy choice starts to matter.
  num_dashers: 400,
  arrival_rate_per_min: 35,
  duration_minutes: 20,
  batch_window_seconds: 5,
  travel_model: 'haversine',
  world: 'uniform_box',
  demand: 'uniform',
  trace_geo: true,
}

export function App(): React.JSX.Element {
  const [mode, setMode] = useState<Mode>('navigate')
  const [cities, setCities] = useState<CityPreset[]>([])
  const [loads, setLoads] = useState<LoadPreset[]>([])
  const [strategies, setStrategies] = useState<StrategyInfo[]>([])
  const [request, setRequest] = useState<SimulationRequest>(DEFAULT_REQUEST)
  const [bundle, setBundle] = useState<RunBundle | null>(null)
  const [bootError, setBootError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([api.presets(), api.strategies()])
      .then(([presets, strategyList]) => {
        setCities(presets.cities)
        setLoads(presets.loads)
        setStrategies(strategyList)
        setRequest((current) => ({ ...current, city: presets.default_city }))
      })
      .catch((caught: unknown) =>
        setBootError(caught instanceof ApiError ? caught.message : String(caught)),
      )
  }, [])

  const openFromHistory = useCallback((opened: RunBundle) => {
    setBundle(opened)
    // Reflect what was opened, so pressing Run again reproduces it rather than the old form.
    if (opened.config) {
      setRequest((current) => ({
        ...current,
        city: opened.city?.id ?? current.city,
        strategy: opened.config?.strategy ?? current.strategy,
        seed: opened.config?.seed ?? current.seed,
        num_dashers: opened.config?.num_dashers ?? current.num_dashers,
        arrival_rate_per_min: opened.config?.arrival_rate_per_min ?? current.arrival_rate_per_min,
        duration_minutes: opened.config?.duration_minutes ?? current.duration_minutes,
        batch_window_seconds:
          opened.config?.batch_window_seconds ?? current.batch_window_seconds,
        travel_model: opened.config?.travel_model ?? current.travel_model,
        world: opened.config?.world ?? current.world,
        dasher_speed_ms: opened.config?.dasher_speed_ms ?? current.dasher_speed_ms,
      }))
    }
    setMode('simulate')
  }, [])

  if (bootError) {
    return (
      <div className="boot-error">
        <h1>DispatchLab</h1>
        <p>{bootError}</p>
        <pre>
          source .venv/bin/activate{'\n'}
          uv pip install -e &quot;.[web]&quot;{'\n'}
          dispatch-api
        </pre>
      </div>
    )
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <Logo />
          <strong>DispatchLab</strong>
          <span>Routing engine · dispatch simulation</span>
        </div>
        <nav className="modes">
          {MODES.map((entry) => (
            <button
              key={entry.id}
              type="button"
              className={mode === entry.id ? 'mode mode-active' : 'mode'}
              onClick={() => setMode(entry.id)}
            >
              {entry.label}
            </button>
          ))}
        </nav>
        {(mode === 'simulate' || mode === 'compare') && (
          <span
            className="travel-note"
            title={bundle?.travel_model.note ?? TRAVEL_HINTS[request.travel_model ?? 'haversine']}
          >
            {TRAVEL_LABELS[bundle?.travel_model.kind ?? request.travel_model ?? 'haversine']}
          </span>
        )}
      </header>

      {mode === 'navigate' && <NavigateMode onOpenBenchmarks={() => setMode('benchmarks')} />}
      {mode === 'simulate' && (
        <SimulateMode
          cities={cities}
          loads={loads}
          strategies={strategies}
          request={request}
          onRequestChange={setRequest}
          bundle={bundle}
          onBundle={setBundle}
        />
      )}
      {mode === 'compare' && (
        <CompareMode
          cities={cities}
          loads={loads}
          strategies={strategies}
          request={request}
          onRequestChange={setRequest}
        />
      )}
      {mode === 'benchmarks' && <BenchmarksMode />}
      {mode === 'history' && <HistoryMode onOpen={openFromHistory} />}
    </div>
  )
}
