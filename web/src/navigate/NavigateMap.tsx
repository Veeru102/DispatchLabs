/**
 * The playground's map: the traffic layer, closures, the three planners' routes and the two
 * trip pins. Like the simulation map, MapLibre owns its canvas and React pushes data into
 * GeoJSON sources; the traffic layer is uploaded once per city and recoloured for another
 * time of day by swapping one paint expression, not by re-uploading 24,000 roads.
 */

import {
  GeoJSONSource,
  Map as MapLibreMap,
  Marker,
  NavigationControl,
  type LngLatBoundsLike,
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
  routeGeoJSON,
  slowColorExpression,
  slowOpacityExpression,
  slowProperty,
} from './model'

export type Tool = 'route' | 'close'

export interface Pin {
  lon: number
  lat: number
}

export interface RoadHover {
  road: number
  band: number
  slow: number
  x: number
  y: number
}

export const ROUTE_COLORS: Record<Planner | 'before', string> = {
  forecast: '#1a73e8',
  live: '#a142f4',
  free: '#5f6368',
  before: '#1a73e8',
}

interface Props {
  bounds: [number, number, number, number] | null
  layer: Layer | null
  epoch: number
  closures: ClosedRoad[]
  routes: Partial<Record<Planner | 'before', RouteGeometry>>
  highlight: Planner | null
  source: Pin | null
  target: Pin | null
  tool: Tool
  /** Changes whenever the camera should frame `focus`. */
  focus: { key: number; bounds: [number, number, number, number] } | null
  onMapClick: (pin: Pin, button: 'left' | 'right') => void
  onPinMoved: (which: 'source' | 'target', pin: Pin) => void
  onCloseArcs: (arcs: number[]) => void
  onReopenArcs: (arcs: number[]) => void
  onHover: (hover: RoadHover | null) => void
}

const ROUTE_LAYERS: Array<Planner | 'before'> = ['before', 'free', 'live', 'forecast']
const LEFT_PANEL = 400
// The engine panel: 340 wide, 56 from the right edge (clear of the zoom buttons).
const ENGINE_PANEL = 396

function pinElement(label: string, className: string): HTMLDivElement {
  const el = document.createElement('div')
  el.className = `nav-pin ${className}`
  el.textContent = label
  return el
}

export function NavigateMap(props: Props): React.JSX.Element {
  const container = useRef<HTMLDivElement | null>(null)
  const map = useRef<MapLibreMap | null>(null)
  const [loaded, setLoaded] = useState(false)
  const pins = useRef<{ source: Marker | null; target: Marker | null }>({ source: null, target: null })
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
    instance.addControl(new NavigationControl({ showCompass: false }), 'top-right')
    instance.getCanvas().addEventListener('contextmenu', (e) => e.preventDefault())

    instance.on('load', () => {
      // Under the basemap's labels, so street names stay readable over the traffic.
      const firstLabel = instance.getStyle().layers.find((l) => l.type === 'symbol')?.id
      const empty = { type: 'FeatureCollection', features: [] } as const
      for (const id of ['traffic', 'closures', 'routes']) {
        instance.addSource(id, { type: 'geojson', data: empty })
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
              ['match', ['get', 'band'], 3, 2.2, 2, 1.1, 0.6],
              14,
              ['match', ['get', 'band'], 3, 6, 2, 4, 1, 3, 2],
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
            'line-color': '#111827',
            'line-width': ['interpolate', ['linear'], ['zoom'], 9, 4, 14, 9],
            'line-opacity': ['case', ['boolean', ['feature-state', 'hover'], false], 0.35, 0],
          },
        },
        firstLabel,
      )
      for (const planner of ROUTE_LAYERS) {
        const dashed = planner === 'live' || planner === 'free'
        if (planner === 'forecast') {
          instance.addLayer({
            id: 'route-forecast-casing',
            type: 'line',
            source: 'routes',
            filter: ['==', ['get', 'planner'], 'forecast'],
            layout: { 'line-cap': 'round', 'line-join': 'round' },
            paint: { 'line-color': '#ffffff', 'line-width': 9 },
          })
        }
        instance.addLayer({
          id: `route-${planner}`,
          type: 'line',
          source: 'routes',
          filter: ['==', ['get', 'planner'], planner],
          layout: { 'line-cap': 'round', 'line-join': 'round' },
          paint: {
            'line-color': ROUTE_COLORS[planner],
            'line-width': planner === 'forecast' ? 5.5 : planner === 'before' ? 5 : 3.5,
            'line-opacity': planner === 'before' ? 0.25 : 0.9,
            ...(dashed ? { 'line-dasharray': planner === 'live' ? [2, 1.2] : [0.6, 1.4] } : {}),
          },
        })
      }
      instance.addLayer({
        id: 'closures-casing',
        type: 'line',
        source: 'closures',
        layout: { 'line-cap': 'round' },
        paint: { 'line-color': '#ffffff', 'line-width': 8 },
      })
      instance.addLayer({
        id: 'closures',
        type: 'line',
        source: 'closures',
        layout: { 'line-cap': 'butt' },
        paint: { 'line-color': '#b3261e', 'line-width': 5, 'line-dasharray': [1, 0.6] },
      })
      setLoaded(true)
    })

    const pick = (e: MapMouseEvent, layers: string[]): MapGeoJSONFeature | undefined => {
      const { x, y } = e.point
      const box: [[number, number], [number, number]] = [
        [x - 5, y - 5],
        [x + 5, y + 5],
      ]
      return instance.queryRenderedFeatures(box, { layers })[0]
    }

    instance.on('click', (e) => {
      const p = live.current
      const at = { lon: e.lngLat.lng, lat: e.lngLat.lat }
      if (p.tool === 'route') {
        p.onMapClick(at, 'left')
        return
      }
      const closed = pick(e, ['closures'])
      if (closed) {
        p.onReopenArcs(String(closed.properties.arcs).split(',').map(Number))
        return
      }
      const road = pick(e, ['traffic'])
      if (road && p.layer) {
        const arcs = p.layer.arcs[Number(road.properties.road)]
        if (arcs) p.onCloseArcs(arcs)
        return
      }
      for (const planner of ['forecast', 'live', 'free'] as Planner[]) {
        const route = p.routes[planner]
        if (route && pick(e, [`route-${planner}`])) {
          const arc = nearestArc(route, at.lon, at.lat)
          if (arc !== null) p.onCloseArcs([arc])
          return
        }
      }
    })
    instance.on('contextmenu', (e) => {
      live.current.onMapClick({ lon: e.lngLat.lng, lat: e.lngLat.lat }, 'right')
    })
    instance.on('mousemove', (e) => {
      const p = live.current
      const road = p.layer ? pick(e, ['traffic']) : undefined
      const id = road ? Number(road.id) : null
      if (id !== hovered.current) {
        if (hovered.current !== null) {
          instance.setFeatureState({ source: 'traffic', id: hovered.current }, { hover: false })
        }
        if (id !== null && p.tool === 'close') {
          instance.setFeatureState({ source: 'traffic', id }, { hover: true })
        }
        hovered.current = id
      }
      const onRoute =
        p.tool === 'close' &&
        pick(e, ['route-forecast', 'route-live', 'route-free', 'closures']) !== undefined
      instance.getCanvas().style.cursor =
        p.tool === 'close' ? (id !== null || onRoute ? 'pointer' : '') : 'crosshair'
      if (road && id !== null) {
        const props = road.properties
        p.onHover({
          road: id,
          band: Number(props.band),
          slow: Number(props[slowProperty(p.epoch)]),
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
  }, [])

  // The traffic layer, once per city.
  useEffect(() => {
    if (!loaded) return
    setData('traffic', props.layer ? layerGeoJSON(props.layer) : { type: 'FeatureCollection', features: [] })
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
    const shown = ROUTE_LAYERS.flatMap((planner) => {
      const route = props.routes[planner]
      return route ? [{ planner, route }] : []
    })
    setData('routes', routeGeoJSON(shown))
  }, [loaded, props.routes, setData])

  // Hovering a planner's row brings its route forward and fades the others.
  useEffect(() => {
    const m = map.current
    if (!loaded || !m) return
    for (const planner of ['forecast', 'live', 'free'] as Planner[]) {
      const faded = props.highlight !== null && props.highlight !== planner
      m.setPaintProperty(`route-${planner}`, 'line-opacity', faded ? 0.15 : 0.9)
    }
    m.setPaintProperty('route-forecast-casing', 'line-opacity', props.highlight && props.highlight !== 'forecast' ? 0.15 : 1)
    if (props.highlight) m.moveLayer(`route-${props.highlight}`, 'closures-casing')
    else m.moveLayer('route-forecast', 'closures-casing')
  }, [loaded, props.highlight])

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
    }
  }, [props.source, props.target])

  useEffect(() => {
    const m = map.current
    if (!m || !props.bounds) return
    m.fitBounds(props.bounds as LngLatBoundsLike, {
      padding: { left: LEFT_PANEL + 20, right: 40, top: 40, bottom: 40 },
      duration: 0,
    })
  }, [props.bounds])

  useEffect(() => {
    const m = map.current
    if (!m || !props.focus) return
    m.fitBounds(props.focus.bounds as LngLatBoundsLike, {
      padding: { left: LEFT_PANEL + 40, right: ENGINE_PANEL + 40, top: 120, bottom: 60 },
      duration: 600,
      maxZoom: 14,
    })
  }, [props.focus])

  return <div ref={container} className="map-canvas" />
}
