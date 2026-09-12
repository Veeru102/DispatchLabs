/**
 * Scenario configuration.
 *
 * The bounds here mirror the ones the API enforces. Duplicating them is deliberate: the
 * client's job is to make an impossible request hard to express, and the server's job is to
 * refuse one anyway. Neither trusts the other.
 */

import { useMemo } from 'react'

import type { CityPreset, LoadPreset, SimulationRequest, StrategyInfo, StrategyName } from '../api/types'

export const LIMITS = {
  dashers: { min: 0, max: 10000, step: 50 },
  rate: { min: 0, max: 300, step: 1 },
  duration: { min: 1, max: 60, step: 1 },
  batchWindow: { min: 0, max: 120, step: 1 },
} as const

interface Props {
  value: SimulationRequest
  cities: CityPreset[]
  loads: LoadPreset[]
  strategies: StrategyInfo[]
  running: boolean
  onChange: (next: SimulationRequest) => void
  onRun: () => void
  /** Omitted in Compare mode, where the strategy pair is chosen elsewhere. */
  showStrategy?: boolean
}

export function ScenarioForm({
  value,
  cities,
  loads,
  strategies,
  running,
  onChange,
  onRun,
  showStrategy = true,
}: Props): React.JSX.Element {
  const strategy = useMemo(
    () => strategies.find((s) => s.name === value.strategy),
    [strategies, value.strategy],
  )

  const set = <K extends keyof SimulationRequest>(key: K, next: SimulationRequest[K]): void => {
    onChange({ ...value, [key]: next })
  }

  const activeLoad = loads.find(
    (l) => l.num_dashers === value.num_dashers && l.arrival_rate_per_min === value.arrival_rate_per_min,
  )

  return (
    <div className="panel">
      <h2>Scenario</h2>

      <label className="field">
        <span>City</span>
        <select value={value.city} onChange={(e) => set('city', e.target.value)}>
          {cities.map((city) => (
            <option key={city.id} value={city.id}>
              {city.name}
            </option>
          ))}
        </select>
      </label>

      {showStrategy && (
        <label className="field">
          <span>Strategy</span>
          <select
            value={value.strategy}
            onChange={(e) => set('strategy', e.target.value as StrategyName)}
          >
            {strategies.map((s) => (
              <option key={s.name} value={s.name}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      )}
      {showStrategy && strategy && <p className="hint">{strategy.description}</p>}

      <div className="preset-row">
        {loads.map((load) => (
          <button
            key={load.id}
            type="button"
            className={`chip ${activeLoad?.id === load.id ? 'chip-active' : ''}`}
            title={load.description}
            onClick={() =>
              onChange({
                ...value,
                num_dashers: load.num_dashers,
                arrival_rate_per_min: load.arrival_rate_per_min,
              })
            }
          >
            {load.name}
          </button>
        ))}
      </div>

      <NumberField
        label="Dashers"
        value={value.num_dashers}
        limits={LIMITS.dashers}
        onChange={(n) => set('num_dashers', n)}
      />
      <NumberField
        label="Orders / min"
        value={value.arrival_rate_per_min}
        limits={LIMITS.rate}
        onChange={(n) => set('arrival_rate_per_min', n)}
      />
      <NumberField
        label="Duration (min)"
        value={value.duration_minutes}
        limits={LIMITS.duration}
        onChange={(n) => set('duration_minutes', n)}
      />

      {(!showStrategy || strategy?.uses_batch_window) && (
        <NumberField
          label="Batch window (s)"
          value={value.batch_window_seconds}
          limits={LIMITS.batchWindow}
          onChange={(n) => set('batch_window_seconds', n)}
        />
      )}

      <label className="field">
        <span>Seed</span>
        <div className="seed-row">
          <input
            type="number"
            min={0}
            value={value.seed}
            onChange={(e) => set('seed', clampInt(e.target.value, 0, 2 ** 31 - 1, value.seed))}
          />
          <button
            type="button"
            className="chip"
            title="A different seed means a different scenario"
            onClick={() => set('seed', Math.floor(Math.random() * 100000))}
          >
            Random
          </button>
        </div>
      </label>

      {(!showStrategy || strategy?.uses_geo_index) && (
        <label className="checkbox">
          <input
            type="checkbox"
            checked={value.trace_geo ?? false}
            onChange={(e) => set('trace_geo', e.target.checked)}
          />
          <span>
            Record H3 search detail
            <em>Needed for the index overlay. Observes only — results are unchanged.</em>
          </span>
        </label>
      )}

      <button type="button" className="run-button" onClick={onRun} disabled={running}>
        {running ? 'Running simulation…' : 'Run simulation'}
      </button>
    </div>
  )
}

function clampInt(raw: string, min: number, max: number, fallback: number): number {
  const parsed = Number.parseInt(raw, 10)
  if (Number.isNaN(parsed)) return fallback
  return Math.min(max, Math.max(min, parsed))
}

interface NumberFieldProps {
  label: string
  value: number
  limits: { min: number; max: number; step: number }
  onChange: (value: number) => void
}

function NumberField({ label, value, limits, onChange }: NumberFieldProps): React.JSX.Element {
  return (
    <label className="field">
      <span>
        {label}
        <strong>{value}</strong>
      </span>
      <div className="slider-row">
        <input
          type="range"
          min={limits.min}
          max={limits.max}
          step={limits.step}
          value={Math.min(value, limits.max)}
          onChange={(e) => onChange(Number(e.target.value))}
        />
        <input
          type="number"
          min={limits.min}
          max={limits.max}
          value={value}
          onChange={(e) => {
            const parsed = Number(e.target.value)
            if (Number.isFinite(parsed)) {
              onChange(Math.min(limits.max, Math.max(limits.min, parsed)))
            }
          }}
        />
      </div>
    </label>
  )
}
