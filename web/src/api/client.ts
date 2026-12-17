/** Thin wrapper over the control plane. No caching, no retries — runs are cheap and fast. */

import type {
  ComparisonBundle,
  ComparisonRequest,
  LoadPreset,
  RunBundle,
  RunListEntry,
  SimulationRequest,
  StrategyInfo,
  CityPreset,
} from './types'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      ...init,
      headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) },
    })
  } catch {
    throw new ApiError('Cannot reach the control plane. Is `dispatch-api` running?', 0)
  }
  if (!response.ok) {
    throw new ApiError(await describeFailure(response), response.status)
  }
  return (await response.json()) as T
}

/** Turn FastAPI's validation shape into one line a person can act on. */
async function describeFailure(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown }
    const detail = body.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          const entry = item as { loc?: unknown[]; msg?: string }
          const field = Array.isArray(entry.loc) ? entry.loc.at(-1) : undefined
          return field ? `${String(field)}: ${entry.msg ?? 'invalid'}` : (entry.msg ?? 'invalid')
        })
        .join('; ')
    }
  } catch {
    // Fall through to the status line.
  }
  return `${response.status} ${response.statusText}`
}

export interface PresetsResponse {
  cities: CityPreset[]
  default_city: string
  loads: LoadPreset[]
}

export interface BenchmarkResponse {
  available: boolean
  results: unknown
  report_markdown: string | null
  source: { results: string; report: string; command: string }
}

export const api = {
  strategies: () =>
    request<{ strategies: StrategyInfo[] }>('/api/strategies').then((r) => r.strategies),

  presets: () => request<PresetsResponse>('/api/presets'),

  simulate: (body: SimulationRequest) =>
    request<RunBundle>('/api/simulate', { method: 'POST', body: JSON.stringify(body) }),

  compare: (body: ComparisonRequest) =>
    request<ComparisonBundle>('/api/compare', { method: 'POST', body: JSON.stringify(body) }),

  runs: () => request<{ runs: RunListEntry[] }>('/api/runs').then((r) => r.runs),

  run: (runId: string) => request<RunBundle>(`/api/runs/${encodeURIComponent(runId)}`),

  benchmarks: () => request<BenchmarkResponse>('/api/benchmarks'),
}
