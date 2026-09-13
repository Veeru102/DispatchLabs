/**
 * The shapes the control plane returns.
 *
 * These mirror what the Python engine records. Nothing here is invented by the viewer: if a
 * field is not in this file, the simulation does not track it and the UI must not show it.
 */

/** `[lat, lon]` — the simulation's ordering. MapLibre wants `[lon, lat]`; convert at the edge. */
export type LatLon = [number, number]

export type OrderStatus = 'pending' | 'assigned' | 'in_transit' | 'delivered' | 'unfulfilled'

export type DasherStatus = 'idle' | 'en_route_pickup' | 'en_route_dropoff'

export type StrategyName = 'naive' | 'h3_greedy' | 'hungarian_batch' | 'batched'

export type EventKind =
  | 'order_arrived'
  | 'dasher_dispatched'
  | 'arrived_at_pickup'
  | 'delivery_completed'
  | 'dasher_idle'
  | 'batch_window_closed'
  | 'simulation_ended'

export interface SimEvent {
  seq: number
  time: number
  kind: EventKind
  order_id?: string
  dasher_id?: string
  extra_order_ids?: string[]
  /** Absent means `true`: a non-final stop is one a batched trip continues past. */
  final?: boolean
}

export interface OrderRecord {
  id: string
  created_at: number
  pickup_location: LatLon
  dropoff_location: LatLon
  status: OrderStatus
  dasher_id: string | null
  assigned_at: number | null
  delivered_at: number | null
}

export interface DasherRecord {
  id: string
  current_location: LatLon
  status: DasherStatus
  current_order_ids: string[]
}

export interface RunSummary {
  strategy_name: string
  scenario_id: string
  total_orders: number
  total_assigned: number
  unassigned_count: number
  avg_assignment_latency: number
  p95_assignment_latency: number
  avg_delivery_distance: number
  avg_dasher_utilization: number
  throughput_per_min: number
}

export interface GeoStats {
  kind: string
  resolution: number
  max_ring: number
  indexed_at_end: number
  occupied_cells: number
  truncated_queries: number
}

export interface BatchingStats {
  window_seconds: number
  windows_closed: number
  avg_batch_size: number
  max_batch_size: number
  solver_calls?: number
  pairs_proposed?: number
}

export interface RunStats {
  final_time: number
  horizon: number | null
  events_processed: number
  events_pushed: number
  orders_generated: number
  orders_total: number
  order_status_counts: Record<OrderStatus, number>
  dasher_count: number
  dasher_status_counts: Record<DasherStatus, number>
  dispatch_count: number
  delivery_count: number
  strategy: StrategyName | null
  candidates_scanned?: number
  trips?: number
  metrics?: Record<string, number>
  batching?: BatchingStats
  geo?: GeoStats
  /** Present only for clustered-demand runs. */
  demand?: DemandRecord
}

/** One recorded H3 ring search. Only present when the run was made with tracing on. */
export interface GeoTrace {
  location: LatLon
  cell: string
  resolution: number
  rings_searched: number
  candidates_examined: number
  chosen: string | null
  distance_m: number | null
  truncated: boolean
}

export interface CityPreset {
  id: string
  name: string
  /** Whether a road graph is built for this city, so road mode can be offered. */
  has_road_graph: boolean
  bounds: { min_lat: number; max_lat: number; min_lon: number; max_lon: number }
  center: { lon: number; lat: number }
  zoom: number
}

export interface LoadPreset {
  id: string
  name: string
  description: string
  /** The measured behaviour that defines the preset (see docs/presets.md). */
  regime: string
  num_dashers: number
  arrival_rate_per_min: number
}

/** Names match the API's registry, so `kind` equals `config.travel_model`. */
export type TravelModelName = 'haversine' | 'road'
export type WorldName = 'uniform_box' | 'road'
export type DemandName = 'uniform' | 'clustered'

/** One seeded hotspot, as recorded in `stats.demand` for a clustered run. */
export interface HotspotRecord {
  lat: number
  lon: number
  sigma_m: number
  weight: number
}

export interface DemandRecord {
  profile: Record<string, number>
  pickup_hotspots: HotspotRecord[]
  dropoff_clusters: HotspotRecord[]
}

export interface TravelModel {
  kind: TravelModelName
  speed_m_per_s: number
  note: string
}

export interface ScenarioConfigRecord {
  seed: number
  duration_minutes: number
  area_bounds: { min_lat: number; max_lat: number; min_lon: number; max_lon: number }
  num_dashers: number
  arrival_rate_per_min: number
  strategy: StrategyName
  batch_window_seconds: number
  travel_model: TravelModelName
  world: WorldName
  demand?: DemandName
  city: string | null
  dasher_speed_ms: number
}

/**
 * One travelled leg under a routed travel model, with the polyline the engine charged for.
 * Absent (empty list) under straight-line travel, where the route is the two stops.
 */
export interface RouteLeg {
  dasher_id: string
  order_id: string
  kind: 'pickup' | 'dropoff'
  start_time: number
  end_time: number
  distance_m: number
  /** Google encoded polyline, 5 decimals. */
  polyline: string
}

/** Everything needed to replay one run. */
export interface RunBundle {
  run_id: string
  scenario_id: string
  config: ScenarioConfigRecord | null
  strategy: StrategyName | null
  city: CityPreset | null
  created_at: string
  horizon_seconds: number
  final_time: number
  summary: RunSummary | null
  stats: RunStats
  orders: OrderRecord[]
  initial_dashers: DasherRecord[]
  events: SimEvent[]
  geo_traces: GeoTrace[]
  route_legs: RouteLeg[]
  travel_model: TravelModel
  compute: { wall_seconds: number | null; solve_seconds: number | null; note: string }
}

export interface ComparisonBundle {
  shared_scenario: Omit<ScenarioConfigRecord, 'strategy'>
  a: RunBundle
  b: RunBundle
}

export interface StrategyInfo {
  name: StrategyName
  label: string
  description: string
  uses_geo_index: boolean
  uses_batch_window: boolean
}

export interface RunListEntry {
  run_id: string
  scenario_id: string
  strategy: StrategyName | null
  city: string | null
  created_at: string
  wall_seconds: number | null
  config: ScenarioConfigRecord | null
  summary: RunSummary | null
  has_events: boolean
}

export interface SimulationRequest {
  city: string
  strategy: StrategyName
  seed: number
  num_dashers: number
  arrival_rate_per_min: number
  duration_minutes: number
  batch_window_seconds: number
  travel_model?: TravelModelName
  world?: WorldName
  demand?: DemandName
  dasher_speed_ms?: number
  trace_geo?: boolean
}

export interface ComparisonRequest extends Omit<SimulationRequest, 'strategy'> {
  strategy_a: StrategyName
  strategy_b: StrategyName
}
