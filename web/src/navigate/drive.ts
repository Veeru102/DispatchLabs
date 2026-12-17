/**
 * A simulated drive: where each car is at a moment of the simulated day, what it has
 * driven, and where it can plan again from. Pure, so it is unit-tested; the map and the
 * server calls live in `DriveMode`.
 *
 * A route carries `times[i]`, when its `i`-th arc is left as the day happens, so a car's
 * position is an interpolation, not a simulation: the server already drove the route. A car
 * re-planning while on arc `k` keeps that arc (it is already on it) and continues from its
 * head when it leaves it, at `times[k]`, which is exactly what the server is asked for.
 */

import type { RouteGeometry } from './api'
import { pairs } from './model'

type Position = [number, number]

export interface Leg {
  route: RouteGeometry
  depart_s: number
}

export interface Car {
  planner: 'forecast' | 'live'
  leg: Leg
  /** Points already driven on earlier legs. */
  driven: Position[]
  /** When the current plan says it will arrive. */
  predicted_arrive_s: number
  /** When the plan it set off on said it would arrive. */
  promised_s: number
  reroutes: number
}

/** Index of the arc in progress at `t`: the first not yet left; `-1` once arrived. */
export function arcAt(leg: Leg, t: number): number {
  const times = leg.route.times
  let lo = 0
  let hi = times.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (times[mid]! > t) hi = mid
    else lo = mid + 1
  }
  return lo < times.length ? lo : -1
}

function arcPoints(route: RouteGeometry, k: number): [number, number] {
  return [k > 0 ? route.ends[k - 1]! : 0, route.ends[k]!]
}

/** Interpolate `fraction` of the way along the points `from..to` of `line`, by length. */
function along(line: Position[], from: number, to: number, fraction: number): { at: Position; index: number } {
  if (to <= from) return { at: line[from]!, index: from }
  const cos = Math.cos((line[from]![1] * Math.PI) / 180)
  const lengths: number[] = []
  let total = 0
  for (let i = from; i < to; i++) {
    const dx = (line[i + 1]![0] - line[i]![0]) * cos
    const dy = line[i + 1]![1] - line[i]![1]
    const d = Math.hypot(dx, dy)
    lengths.push(d)
    total += d
  }
  let goal = Math.max(0, Math.min(1, fraction)) * total
  for (let i = 0; i < lengths.length; i++) {
    const d = lengths[i]!
    if (goal <= d || i === lengths.length - 1) {
      const f = d === 0 ? 0 : Math.min(1, goal / d)
      const a = line[from + i]!
      const b = line[from + i + 1]!
      return { at: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], index: from + i }
    }
    goal -= d
  }
  return { at: line[to]!, index: to }
}

export interface Where {
  at: Position
  /** The arc in progress (index into the leg), `-1` once arrived. */
  arc: number
  /** Index of the last shape point passed. */
  point: number
}

export function positionAt(leg: Leg, t: number): Where {
  const line = pairs(leg.route.line)
  const k = arcAt(leg, t)
  if (k === -1) return { at: line[line.length - 1]!, arc: -1, point: line.length - 1 }
  const entered = k > 0 ? leg.route.times[k - 1]! : leg.depart_s
  const left = leg.route.times[k]!
  const fraction = left > entered ? (t - entered) / (left - entered) : 1
  const [from, to] = arcPoints(leg.route, k)
  const { at, index } = along(line, from, to, t <= leg.depart_s ? 0 : fraction)
  return { at, arc: k, point: index }
}

/** What the car has driven by `t`, earlier legs included. */
export function trail(car: Car, t: number): Position[] {
  const line = pairs(car.leg.route.line)
  const where = positionAt(car.leg, t)
  return [...car.driven, ...line.slice(0, where.point + 1), where.at]
}

/** What is left of the current plan at `t`. */
export function ahead(car: Car, t: number): Position[] {
  const line = pairs(car.leg.route.line)
  const where = positionAt(car.leg, t)
  if (where.arc === -1) return []
  return [where.at, ...line.slice(where.point + 1)]
}

/** The arcs the car has yet to enter at `t`. */
export function arcsAhead(car: Car, t: number): number[] {
  const k = arcAt(car.leg, t)
  return k === -1 ? [] : car.leg.route.arcs.slice(k + 1)
}

/**
 * Where a car on its way at `t` can plan again from: the arc it is on, left at `at_s`.
 * `null` once it has arrived or is on its last arc.
 */
export function replanPoint(car: Car, t: number): { k: number; via: number; at_s: number } | null {
  const k = arcAt(car.leg, t)
  if (k === -1 || k >= car.leg.route.arcs.length - 1) return null
  return { k, via: car.leg.route.arcs[k]!, at_s: car.leg.route.times[k]! }
}

/** The car after switching, at arc `k` of its current leg, to `route` leaving at `at_s`. */
export function switchTo(car: Car, k: number, route: RouteGeometry, at_s: number, predicted: number): Car {
  const line = pairs(car.leg.route.line)
  const upTo = car.leg.route.ends[k]!
  return {
    ...car,
    driven: [...car.driven, ...line.slice(0, upTo + 1)],
    leg: { route, depart_s: at_s },
    predicted_arrive_s: predicted,
    reroutes: car.reroutes + 1,
  }
}

export function arrival(car: Car): number {
  const times = car.leg.route.times
  return times.length ? times[times.length - 1]! : car.leg.depart_s
}

const cumulative = new WeakMap<RouteGeometry, number[]>()

/** Distance along a route's line to each of its points, in the line's own (degree) units. */
function distances(route: RouteGeometry): number[] {
  let out = cumulative.get(route)
  if (out) return out
  const line = pairs(route.line)
  const cos = line.length ? Math.cos((line[0]![1] * Math.PI) / 180) : 1
  out = [0]
  for (let i = 1; i < line.length; i++) {
    const d = Math.hypot((line[i]![0] - line[i - 1]![0]) * cos, line[i]![1] - line[i - 1]![1])
    out.push(out[i - 1]! + d)
  }
  cumulative.set(route, out)
  return out
}

/** Kilometres left on the current plan at `t`. */
export function kmLeft(car: Car, t: number): number {
  const route = car.leg.route
  const where = positionAt(car.leg, t)
  if (where.arc === -1) return 0
  const d = distances(route)
  const total = d[d.length - 1] ?? 0
  if (!total) return 0
  const line = pairs(route.line)
  const p = line[where.point]!
  const cos = Math.cos((p[1] * Math.PI) / 180)
  const done = d[where.point]! + Math.hypot((where.at[0] - p[0]) * cos, where.at[1] - p[1])
  return route.km * Math.max(0, 1 - done / total)
}

/** Traffic updates the drive passes through: each epoch start after `from` and before `to`. */
export function updatesBetween(from: number, to: number, epochSeconds: number): number[] {
  const out: number[] = []
  for (let b = (Math.floor(from / epochSeconds) + 1) * epochSeconds; b < to; b += epochSeconds) out.push(b)
  return out
}

/** A playback speed (simulated seconds per real second) that drives `seconds` in about 30 s. */
/** Compass bearing from `a` to `b` in degrees (0 north, 90 east), or null if they coincide. */
export function bearing(a: Position, b: Position): number | null {
  const dx = (b[0] - a[0]) * Math.cos((((a[1] + b[1]) / 2) * Math.PI) / 180)
  const dy = b[1] - a[1]
  if (Math.abs(dx) < 1e-9 && Math.abs(dy) < 1e-9) return null
  return ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360
}

/** Which way the car faces at `t`: along its road a few seconds either side. */
export function headingAt(leg: Leg, t: number): number | null {
  return bearing(positionAt(leg, t - 8).at, positionAt(leg, t + 8).at)
}

export function niceSpeed(seconds: number): number {
  const options = [30, 60, 120, 240, 480]
  const wanted = seconds / 30
  return options.reduce((best, s) => (Math.abs(Math.log(s / wanted)) < Math.abs(Math.log(best / wanted)) ? s : best))
}
