/**
 * The planner's map: the traffic layer, closures, the planners' routes with their time
 * labels, the trip pins and, while driving, the cars. Like the simulation map, MapLibre owns
 * its canvas and React pushes data into GeoJSON sources; the traffic layer is uploaded once
 * per city and recoloured for another time of day by swapping one paint expression, not by
 * re-uploading 24,000 roads.
 *
 * A click opens a menu at the point (directions from or to it, close or reopen the road
 * under it) rather than acting at once, so one gesture does everything and nothing happens
 * by accident. Place names come from the basemap's own vector tiles, already downloaded:
 * no geocoding service is asked.
 */

import {
  GeoJSONSource,
  Map as MapLibreMap,
  Marker,
  NavigationControl,
  type LngLatBoundsLike,
  type GeoJSONFeature,
  type MapGeoJSONFeature,
  type MapMouseEvent,
} from 'maplibre-gl'
import { useCallback, useEffect, useRef, useState } from 'react'

import { BASEMAP_STYLE } from '../components/mapSetup'
import type { ClosedRoad, Layer, Planner, RouteGeometry } from './api'
import {
  closuresGeoJSON,
  layerGeoJSON,
  nearestArc,
  type PlaceCandidate,
  placeLabel,
  type Position,
  routeGeoJSON,
  slowColorExpression,
  slowOpacityExpression,
  slowProperty,
} from './model'

export interface Pin {
  lon: number
  lat: number
}

export interface RoadHover {
  band: number
  slow: number
  x: number
  y: number
}

/** What a click landed on, for the menu. */
export interface MapMenu {
  x: number
  y: number
  at: Pin
  /**
   * The road under the click: ways to close it, tried in turn (the server widens each to the
   * whole road between exits), and its class and slowdown if it is a drawn road.
   */
  road: { candidates: number[][]; band: number | null; slow: number | null } | null
  /** A closure under the click: its arcs. */
  closed: number[] | null
}

export const ROUTE_COLORS: Record<Planner, string> = {
  forecast: '#1a73e8',
  live: '#9334e6',
  free: '#5f6368',
}

export interface RouteLabel {
  id: Planner
  at: Position
  title: string
  sub: string
  best: boolean
}

export interface DriveView {
  cars: Array<{ planner: 'forecast' | 'live'; at: Position; heading: number | null }>
  trails: Array<{ planner: 'forecast' | 'live'; line: Position[] }>
  ahead: Array<{ planner: 'forecast' | 'live'; line: Position[] }>
  /** A plan just abandoned, shown fading. */
  ghost: Position[] | null
  /** The current plans, to find the road under a click. */
  routes: RouteGeometry[]
}

interface Props {
  bounds: [number, number, number, number] | null
  layer: Layer | null
  epoch: number
  closures: ClosedRoad[]
  routes: Partial<Record<Planner | 'before', RouteGeometry>>
  labels: RouteLabel[]
  highlight: Planner | null
  onHighlight: (planner: Planner | null) => void
  drive: DriveView | null
  source: Pin | null
  target: Pin | null
  /** Changes whenever the camera should frame `focus`. */
  focus: { key: number; bounds: [number, number, number, number] } | null
  /** Room the floating panels take, so framing keeps the subject clear of them. */
  insets: { left: number; right: number }
  onMenu: (menu: MapMenu | null) => void
  onPinMoved: (which: 'source' | 'target', pin: Pin) => void
  onHover: (hover: RoadHover | null) => void
  onPlace: (which: 'source' | 'target', label: string | null) => void
}

const EMPTY = { type: 'FeatureCollection', features: [] } as const
const PICKABLE_ROUTES = ['route-forecast', 'route-live', 'route-free', 'drive-ahead']

function pinElement(label: string, className: string): HTMLDivElement {
  // MapLibre positions a marker with a transform on its element: the teardrop's rotation
  // goes on a child.
  const el = document.createElement('div')
  el.className = `nav-pin ${className}`
  const shape = document.createElement('div')
  shape.className = 'nav-pin-shape'
  const text = document.createElement('span')
  text.textContent = label
  shape.append(text)
  el.append(shape)
  return el
}

/** A navigation arrow pointing north, rotated with the car's heading. */
const CAR_ARROW =
  '<svg viewBox="0 0 24 24" width="26" height="26"><circle cx="12" cy="12" r="11" fill="#ffffff"/>' +
  '<circle class="nav-car-disc" cx="12" cy="12" r="9"/>' +
  '<path d="M12 5.5 16.6 17a.5.5 0 0 1-.72.6L12 15.3l-3.88 2.3a.5.5 0 0 1-.72-.6Z" fill="#ffffff"/></svg>'

function lines(coords: Position[][], planner: string): unknown {
  return {
    type: 'FeatureCollection',
    features: coords
      .filter((c) => c.length > 1)
      .map((c) => ({ type: 'Feature', properties: { planner }, geometry: { type: 'LineString', coordinates: c } })),
  }
}

/** Candidates for naming `pin`: named roads and places in the basemap tiles loaded around it. */
function nearby(map: MapLibreMap, pin: Pin): PlaceCandidate[] {
  const cos = Math.cos((pin.lat * Math.PI) / 180)
  const metres = (lon: number, lat: number) => Math.hypot((lon - pin.lon) * cos, lat - pin.lat) * 111_320
  const segment = (a: number[], b: number[]) => {
    const ax = (a[0]! - pin.lon) * cos
    const ay = a[1]! - pin.lat
    const dx = (b[0]! - a[0]!) * cos
    const dy = b[1]! - a[1]!
    const len = dx * dx + dy * dy
    const t = len ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / len)) : 0
    return Math.hypot(ax + t * dx, ay + t * dy) * 111_320
  }
  const out: PlaceCandidate[] = []
  const name = (f: GeoJSONFeature) => String(f.properties.name_en ?? f.properties.name ?? '')
  for (const f of map.querySourceFeatures('openmaptiles', { sourceLayer: 'transportation_name' })) {
    const n = name(f)
    if (!n) continue
    const g = f.geometry
    const parts = g.type === 'LineString' ? [g.coordinates] : g.type === 'MultiLineString' ? g.coordinates : []
    let best = Infinity
    for (const part of parts) {
      if (Math.abs(part[0]![1]! - pin.lat) > 0.2) continue
      for (let i = 0; i + 1 < part.length; i++) best = Math.min(best, segment(part[i]!, part[i + 1]!))
    }
    if (best < 400) out.push({ name: n, kind: 'road', cls: String(f.properties.class ?? ''), metres: best })
  }
  for (const f of map.querySourceFeatures('openmaptiles', { sourceLayer: 'place' })) {
    const n = name(f)
    if (!n || f.geometry.type !== 'Point') continue
    const [lon, lat] = f.geometry.coordinates as [number, number]
    out.push({ name: n, kind: 'place', cls: String(f.properties.class ?? ''), metres: metres(lon, lat) })
  }
  return out
}

export function NavigateMap(props: Props): React.JSX.Element {
  const container = useRef<HTMLDivElement | null>(null)
  const map = useRef<MapLibreMap | null>(null)
  const [loaded, setLoaded] = useState(false)
  const pins = useRef<{ source: Marker | null; target: Marker | null }>({ source: null, target: null })
  const cars = useRef<Map<string, Marker>>(new Map())
  const labelMarkers = useRef<Marker[]>([])
  const named = useRef<{ source: string | null; target: string | null }>({ source: null, target: null })
  const hovered = useRef<number | null>(null)
  // Handlers read the latest props through a ref, so they are bound once.
  const live = useRef(props)
  live.current = props

  const setData = useCallback((id: string, data: unknown): void => {
    const source = map.current?.getSource(id)
    if (source && 'setData' in source) {
      ;(source as GeoJSONSource).setData(data as Parameters<GeoJSONSource['setData']>[0])
    }
  }, [])

  const name = useCallback((which: 'source' | 'target') => {
    const m = map.current
    const pin = live.current[which]
    if (!m || !pin) return
    const key = `${pin.lon},${pin.lat}`
    if (named.current[which] === key) return
    const label = placeLabel(nearby(m, pin))
    if (label === null && !m.areTilesLoaded()) return // try again when the tiles are in
    named.current[which] = key
    live.current.onPlace(which, label)
  }, [])

  useEffect(() => {
    if (!container.current || map.current) return
    const instance = new MapLibreMap({
      container: container.current,
      style: BASEMAP_STYLE,
      center: [-87.75, 41.88],
      zoom: 9,
      attributionControl: { compact: true },
    })
    map.current = instance
    instance.addControl(new NavigationControl({ showCompass: false }), 'bottom-right')
    instance.getCanvas().addEventListener('contextmenu', (e) => e.preventDefault())

    instance.on('load', () => {
      // Under the basemap's labels, so street names stay readable over the traffic.
      const firstLabel = instance.getStyle().layers.find((l) => l.type === 'symbol')?.id
      for (const id of ['traffic', 'closures', 'routes', 'drive-trail', 'drive-ahead', 'drive-ghost']) {
        instance.addSource(id, { type: 'geojson', data: EMPTY })
      }
      instance.addLayer(
        {
          id: 'traffic',
          type: 'line',
          source: 'traffic',
          layout: { 'line-cap': 'round', 'line-join': 'round' },
          paint: {
            'line-color': slowColorExpression(0) as never,
            'line-opacity': slowOpacityExpression(0) as never,
            'line-width': [
              'interpolate',
              ['linear'],
              ['zoom'],
              9,
              ['match', ['get', 'band'], 3, 1.8, 2, 1, 0.6],
              14,
              ['match', ['get', 'band'], 3, 5, 2, 3.5, 1, 2.5, 2],
            ],
          },
        },
        firstLabel,
      )
      instance.addLayer(
        {
          id: 'traffic-hover',
          type: 'line',
          source: 'traffic',
          paint: {
            'line-color': '#202124',
            'line-width': ['interpolate', ['linear'], ['zoom'], 9, 4, 14, 9],
            'line-opacity': ['case', ['boolean', ['feature-state', 'hover'], false], 0.3, 0],
          },
        },
        firstLabel,
      )
      const round = { 'line-cap': 'round', 'line-join': 'round' } as const
      const byPlanner = (planner: string) => ['==', ['get', 'planner'], planner] as never
      // Alternatives first, under the recommendation; each with a casing, as on a road map.
      for (const planner of ['before', 'free', 'live'] as const) {
        instance.addLayer({
          id: `route-${planner}-casing`,
          type: 'line',
          source: 'routes',
          filter: byPlanner(planner),
          layout: round,
          paint: { 'line-color': '#ffffff', 'line-width': planner === 'live' ? 9 : 7, 'line-opacity': planner === 'before' ? 0 : 0.9 },
        })
        instance.addLayer({
          id: `route-${planner}`,
          type: 'line',
          source: 'routes',
          filter: byPlanner(planner),
          layout: round,
          paint: {
            'line-color': planner === 'before' ? '#5f6368' : ROUTE_COLORS[planner],
            'line-width': planner === 'live' ? 5.5 : 4,
            'line-opacity': planner === 'before' ? 0.55 : planner === 'live' ? 0.75 : 0.8,
            ...(planner === 'live' ? {} : { 'line-dasharray': [1.2, 1.6] }),
          },
        })
      }
      instance.addLayer({
        id: 'route-forecast-casing',
        type: 'line',
        source: 'routes',
        filter: byPlanner('forecast'),
        layout: round,
        paint: { 'line-color': '#0b57d0', 'line-width': 11 },
      })
      instance.addLayer({
        id: 'route-forecast',
        type: 'line',
        source: 'routes',
        filter: byPlanner('forecast'),
        layout: round,
        paint: { 'line-color': ROUTE_COLORS.forecast, 'line-width': 7 },
      })
      // Driving: what is behind each car in grey, what is ahead in its planner's colour.
      instance.addLayer({
        id: 'drive-trail-casing',
        type: 'line',
        source: 'drive-trail',
        layout: round,
        paint: { 'line-color': '#ffffff', 'line-width': 8 },
      })
      instance.addLayer({
        id: 'drive-trail',
        type: 'line',
        source: 'drive-trail',
        layout: round,
        paint: { 'line-color': ['match', ['get', 'planner'], 'live', '#c5a3f0', '#8ab4f8'], 'line-width': 5 },
      })
      instance.addLayer({
        id: 'drive-ghost',
        type: 'line',
        source: 'drive-ghost',
        layout: round,
        paint: { 'line-color': '#d93025', 'line-width': 4, 'line-dasharray': [1, 1.4], 'line-opacity': 0.85 },
      })
      instance.addLayer({
        id: 'drive-ahead-casing',
        type: 'line',
        source: 'drive-ahead',
        layout: round,
        paint: { 'line-color': ['match', ['get', 'planner'], 'live', '#ffffff', '#0b57d0'], 'line-width': ['match', ['get', 'planner'], 'live', 8, 10] },
      })
      instance.addLayer({
        id: 'drive-ahead',
        type: 'line',
        source: 'drive-ahead',
        layout: round,
        paint: {
          'line-color': ['match', ['get', 'planner'], 'live', ROUTE_COLORS.live, ROUTE_COLORS.forecast],
          'line-width': ['match', ['get', 'planner'], 'live', 5, 6.5],
          'line-opacity': ['match', ['get', 'planner'], 'live', 0.8, 1],
        },
      })
      instance.addLayer({
        id: 'closures-casing',
        type: 'line',
        source: 'closures',
        layout: { 'line-cap': 'round' },
        paint: { 'line-color': '#ffffff', 'line-width': 9 },
      })
      instance.addLayer({
        id: 'closures',
        type: 'line',
        source: 'closures',
        layout: { 'line-cap': 'butt' },
        paint: { 'line-color': '#d93025', 'line-width': 5, 'line-dasharray': [0.8, 0.6] },
      })
      setLoaded(true)
    })

    const pick = (e: MapMouseEvent, layers: string[], pad = 6): MapGeoJSONFeature | undefined => {
      const { x, y } = e.point
      const present = layers.filter((l) => instance.getLayer(l))
      if (!present.length) return undefined
      return instance.queryRenderedFeatures(
        [
          [x - pad, y - pad],
          [x + pad, y + pad],
        ],
        { layers: present },
      )[0]
    }

    const openMenu = (e: MapMouseEvent): void => {
      const p = live.current
      const at = { lon: e.lngLat.lng, lat: e.lngLat.lat }
      const menu: MapMenu = { x: e.point.x, y: e.point.y, at, road: null, closed: null }
      const closed = pick(e, ['closures'])
      if (closed) menu.closed = String(closed.properties.arcs).split(',').map(Number)
      const road = pick(e, ['traffic'])
      const slow = road ? Number(road.properties[slowProperty(p.epoch)]) : null
      const band = road ? Number(road.properties.band) : null
      // A route's own arc if the click is on one (exact, and covers streets the traffic
      // layer leaves out), else the drawn road's.
      const routes = p.drive ? p.drive.routes : Object.values(p.routes).filter((r): r is RouteGeometry => !!r)
      if (pick(e, PICKABLE_ROUTES)) {
        for (const route of routes) {
          const arc = nearestArc(route, at.lon, at.lat)
          if (arc !== null) {
            menu.road = { candidates: [[arc]], band, slow }
            break
          }
        }
      }
      if (!menu.road && road && p.layer) {
        const arcs = p.layer.arcs[Number(road.properties.road)]
        if (arcs) menu.road = { candidates: [arcs], band, slow }
      }
      p.onMenu(menu)
    }
    instance.on('click', openMenu)
    instance.on('contextmenu', openMenu)
    instance.on('movestart', () => live.current.onMenu(null))
    instance.on('idle', () => {
      name('source')
      name('target')
    })
    instance.on('mousemove', (e) => {
      const p = live.current
      const road = p.layer ? pick(e, ['traffic'], 4) : undefined
      const id = road ? Number(road.id) : null
      if (id !== hovered.current) {
        if (hovered.current !== null) {
          instance.setFeatureState({ source: 'traffic', id: hovered.current }, { hover: false })
        }
        if (id !== null) instance.setFeatureState({ source: 'traffic', id }, { hover: true })
        hovered.current = id
      }
      const onSomething = id !== null || pick(e, [...PICKABLE_ROUTES, 'closures']) !== undefined
      instance.getCanvas().style.cursor = onSomething ? 'pointer' : ''
      if (road && id !== null) {
        p.onHover({
          band: Number(road.properties.band),
          slow: Number(road.properties[slowProperty(p.epoch)]),
          x: e.point.x,
          y: e.point.y,
        })
      } else {
        p.onHover(null)
      }
    })
    instance.on('mouseout', () => live.current.onHover(null))

    return () => {
      instance.remove()
      map.current = null
    }
  }, [name])

  // The traffic layer, once per city.
  useEffect(() => {
    if (!loaded) return
    setData('traffic', props.layer ? layerGeoJSON(props.layer) : EMPTY)
  }, [loaded, props.layer, setData])

  // Another time of day: one paint expression, not a re-upload.
  useEffect(() => {
    const m = map.current
    if (!loaded || !m) return
    m.setPaintProperty('traffic', 'line-color', slowColorExpression(props.epoch) as never)
    m.setPaintProperty('traffic', 'line-opacity', slowOpacityExpression(props.epoch) as never)
  }, [loaded, props.epoch])

  useEffect(() => {
    if (loaded) setData('closures', closuresGeoJSON(props.closures))
  }, [loaded, props.closures, setData])

  useEffect(() => {
    if (!loaded) return
    const order: Array<Planner | 'before'> = ['before', 'free', 'live', 'forecast']
    const shown = order.flatMap((planner) => {
      const route = props.routes[planner]
      return route ? [{ planner, route }] : []
    })
    setData('routes', routeGeoJSON(shown))
  }, [loaded, props.routes, setData])

  // Hovering a planner brings its route forward and fades the others.
  useEffect(() => {
    const m = map.current
    if (!loaded || !m) return
    const h = props.highlight
    for (const planner of ['forecast', 'live', 'free'] as Planner[]) {
      const faded = h !== null && h !== planner
      const base = planner === 'forecast' ? 1 : planner === 'live' ? 0.75 : 0.8
      m.setPaintProperty(`route-${planner}`, 'line-opacity', faded ? 0.2 : h === planner ? 1 : base)
      m.setPaintProperty(`route-${planner}-casing`, 'line-opacity', faded ? 0.2 : planner === 'forecast' ? 1 : 0.9)
    }
    if (h && h !== 'forecast') {
      m.moveLayer(`route-${h}-casing`, 'drive-trail-casing')
      m.moveLayer(`route-${h}`, 'drive-trail-casing')
    } else {
      for (const id of ['route-live-casing', 'route-live', 'route-forecast-casing', 'route-forecast']) {
        m.moveLayer(id, 'drive-trail-casing')
      }
    }
  }, [loaded, props.highlight])

  // Time labels on the routes, as a road map has them.
  useEffect(() => {
    const m = map.current
    if (!m) return
    for (const marker of labelMarkers.current) marker.remove()
    labelMarkers.current = props.labels.map((label) => {
      const el = document.createElement('div')
      el.className = `route-label route-label-${label.id}${label.best ? ' route-label-best' : ''}`
      const title = document.createElement('strong')
      title.textContent = label.title
      const sub = document.createElement('span')
      sub.textContent = label.sub
      el.append(title, sub)
      el.addEventListener('mouseenter', () => live.current.onHighlight(label.id))
      el.addEventListener('mouseleave', () => live.current.onHighlight(null))
      return new Marker({ element: el, anchor: 'bottom', offset: [0, -6] }).setLngLat(label.at).addTo(m)
    })
  }, [props.labels])

  // The cars, moved every frame while driving.
  useEffect(() => {
    const m = map.current
    if (!m) return
    const wanted = new Set((props.drive?.cars ?? []).map((c) => c.planner))
    for (const [planner, marker] of cars.current) {
      if (!wanted.has(planner as 'forecast' | 'live')) {
        marker.remove()
        cars.current.delete(planner)
      }
    }
    for (const car of props.drive?.cars ?? []) {
      let marker = cars.current.get(car.planner)
      if (!marker) {
        const el = document.createElement('div')
        el.className = `nav-car nav-car-${car.planner}`
        el.innerHTML = CAR_ARROW
        marker = new Marker({ element: el, rotationAlignment: 'map', pitchAlignment: 'map' }).setLngLat(car.at).addTo(m)
        cars.current.set(car.planner, marker)
      } else {
        marker.setLngLat(car.at)
      }
      if (car.heading !== null) marker.setRotation(car.heading)
    }
  }, [props.drive?.cars])

  useEffect(() => {
    if (!loaded) return
    const d = props.drive
    const trails = d ? d.trails.map((t) => lines([t.line], t.planner)) : null
    const merge = (collections: unknown[]): unknown => ({
      type: 'FeatureCollection',
      features: collections.flatMap((c) => (c as { features: unknown[] }).features),
    })
    setData('drive-trail', trails ? merge(trails) : EMPTY)
    // Live first, so the recommendation draws over it where they share roads.
    const ahead = d ? [...d.ahead].sort((a) => (a.planner === 'live' ? -1 : 1)).map((a) => lines([a.line], a.planner)) : null
    setData('drive-ahead', ahead ? merge(ahead) : EMPTY)
    setData('drive-ghost', d?.ghost ? lines([d.ghost], 'ghost') : EMPTY)
  }, [loaded, props.drive, setData])

  // The two pins, draggable.
  useEffect(() => {
    const m = map.current
    if (!m) return
    for (const which of ['source', 'target'] as const) {
      const pin = props[which]
      let marker = pins.current[which]
      if (!pin) {
        marker?.remove()
        pins.current[which] = null
        continue
      }
      if (!marker) {
        const el = pinElement(which === 'source' ? 'A' : 'B', `nav-pin-${which}`)
        marker = new Marker({ element: el, draggable: true, anchor: 'bottom' })
        marker.on('dragend', () => {
          const at = marker!.getLngLat()
          live.current.onPinMoved(which, { lon: at.lng, lat: at.lat })
        })
        marker.setLngLat([pin.lon, pin.lat]).addTo(m)
        pins.current[which] = marker
      } else {
        marker.setLngLat([pin.lon, pin.lat])
      }
      name(which)
    }
  }, [props.source, props.target, name])

  useEffect(() => {
    const m = map.current
    if (!m || !props.bounds) return
    m.fitBounds(props.bounds as LngLatBoundsLike, {
      padding: { left: live.current.insets.left + 20, right: 40, top: 40, bottom: 40 },
      duration: 0,
    })
  }, [props.bounds])

  useEffect(() => {
    const m = map.current
    if (!m || !props.focus) return
    const { left, right } = live.current.insets
    m.fitBounds(props.focus.bounds as LngLatBoundsLike, {
      padding: { left: left + 48, right: right + 48, top: 96, bottom: 72 },
      duration: 700,
      maxZoom: 14,
    })
  }, [props.focus])

  return <div ref={container} className="map-canvas" />
}
