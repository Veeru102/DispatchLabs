/**
 * The map.
 *
 * MapLibre owns its own canvas and is not a React-rendered tree, so this component keeps the
 * map in a ref and pushes data into it through `setData` on GeoJSON sources. React re-renders
 * do not rebuild the map; they update sources. That distinction is what keeps a 10,000-dasher
 * replay smooth — the per-frame cost is one `setData` per layer, not a reconciliation over
 * thousands of elements.
 */

import {
  GeoJSONSource,
  Map as MapLibreMap,
  NavigationControl,
  setWorkerUrl,
  type LngLatLike,
  type MapLayerMouseEvent,
  type MapMouseEvent,
} from 'maplibre-gl'
import { useCallback, useEffect, useRef, useState } from 'react'
import 'maplibre-gl/dist/maplibre-gl.css'
import mapWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'

// MapLibre 6 runs tile parsing in a worker it loads as a *sibling file* of its own module,
// resolved against `import.meta.url`. In a production bundle that URL is `assets/index-*.js`,
// so the sibling lookup 404s and the map renders nothing — no basemap, no layers, and no
// error beyond one failed request. Handing it a worker Vite has bundled (with the shared
// chunk the worker imports) makes the build self-contained. The dev-server side of the same
// problem is handled in vite.config.ts.
setWorkerUrl(mapWorkerUrl)

import type { CityPreset, DemandRecord } from '../api/types'
import type { DasherState, OrderState } from '../replay/state'
import type { Trip } from '../replay/timeline'
import {
  EMPTY_LINES,
  EMPTY_POINTS,
  activeRoutes,
  cellPolygons,
  dasherPoints,
  deliveredPoints,
  hotspotDisks,
  nextLegPaths,
  orderEndpoints,
  orderPoints,
  recentDeliveries,
  tripRoute,
  tripStops,
} from './geojson'

/**
 * OpenFreeMap: OpenStreetMap data, free to use, no API key or sign-up.
 * https://openfreemap.org
 */
const BASEMAP_STYLE = 'https://tiles.openfreemap.org/styles/positron'

const COLORS = {
  idle: '#64748b',
  enRoutePickup: '#f59e0b',
  enRouteDropoff: '#3b82f6',
  waiting: '#ef4444',
  assigned: '#a855f7',
  delivered: '#22c55e',
  batched: '#ec4899',
  selection: '#0ea5e9',
}

export interface H3Overlay {
  cells: Array<{ cell: string; boundary: Array<[number, number]>; ring: number }>
  center: [number, number]
}

export interface MapSelection {
  kind: 'dasher' | 'order'
  id: string
}

interface Props {
  city: CityPreset | null
  dashers: DasherState[]
  /** Simulated time the dasher states describe; routes are cut at it. */
  time: number
  orders: OrderState[]
  selectedTrip: Trip | null
  selectedOrder: OrderState | null
  h3Overlay: H3Overlay | null
  showDelivered: boolean
  /**
   * How long, in simulated seconds, a completed delivery flashes at its dropoff. Callers
   * scale this by playback speed so the flash lasts about a real second whatever the speed;
   * `0` disables it.
   */
  flashSeconds?: number
  /** Draw each busy dasher's path to its next stop. Ignored when `routeMode` is `all`. */
  showHeadings?: boolean
  /**
   * `selected` draws only the selected trip's route, which is the default: every active
   * route at once is unreadable past a few hundred dashers and says nothing the dasher
   * markers do not. `all` is the old behaviour, behind a toggle.
   */
  routeMode?: 'selected' | 'all'
  /** Seeded demand hotspots, drawn as one-sigma disks for clustered runs. */
  demand?: DemandRecord | null
  onSelect: (selection: MapSelection | null) => void
  /** Fires on every user-driven camera move, for the synchronized comparison maps. */
  onCameraMove?: (camera: { center: [number, number]; zoom: number }) => void
  /** Externally driven camera, applied without re-emitting a move. */
  camera?: { center: [number, number]; zoom: number } | null
  interactive?: boolean
}

const SOURCES = {
  dashers: 'dashers',
  orders: 'orders',
  delivered: 'delivered',
  flash: 'delivery-flash',
  headings: 'headings',
  routes: 'routes',
  selectedRoute: 'selected-route',
  selectedStops: 'selected-stops',
  selectedOrder: 'selected-order',
  h3: 'h3-cells',
  hotspots: 'hotspots',
} as const

export function SimulationMap({
  city,
  dashers,
  time,
  orders,
  selectedTrip,
  selectedOrder,
  h3Overlay,
  showDelivered,
  flashSeconds = 0,
  showHeadings = true,
  routeMode = 'selected',
  demand = null,
  onSelect,
  onCameraMove,
  camera,
  interactive = true,
}: Props): React.JSX.Element {
  const container = useRef<HTMLDivElement | null>(null)
  const map = useRef<MapLibreMap | null>(null)
  const ready = useRef(false)
  // Mirrors `ready` as state so the data effects re-run once the style has loaded: a prop
  // that never changes after mount (demand hotspots, say) would otherwise be set once
  // before the sources exist and never again.
  const [loaded, setLoaded] = useState(false)
  // Set while a camera update from outside is being applied, so the resulting `move` event
  // is not echoed back as a user gesture — which would make two synced maps fight.
  const applyingCamera = useRef(false)
  const onSelectRef = useRef(onSelect)
  onSelectRef.current = onSelect

  const setData = useCallback((id: string, data: unknown): void => {
    const source = map.current?.getSource(id)
    if (source && 'setData' in source) {
      ;(source as GeoJSONSource).setData(data as Parameters<GeoJSONSource['setData']>[0])
    }
  }, [])

  useEffect(() => {
    if (!container.current || map.current) return
    const center: LngLatLike = city ? [city.center.lon, city.center.lat] : [-89.405, 43.08]
    const instance = new MapLibreMap({
      container: container.current,
      style: BASEMAP_STYLE,
      center,
      zoom: city?.zoom ?? 11.5,
      interactive,
      attributionControl: { compact: true },
    })
    map.current = instance
    if (interactive) {
      instance.addControl(new NavigationControl({ showCompass: false }), 'top-right')
    }

    instance.on('load', () => {
      for (const id of Object.values(SOURCES)) {
        instance.addSource(id, {
          type: 'geojson',
          data:
            id === SOURCES.routes || id === SOURCES.selectedRoute || id === SOURCES.headings
              ? EMPTY_LINES
              : EMPTY_POINTS,
        })
      }

      // Under everything else: demand is context, not an entity.
      instance.addLayer({
        id: 'hotspot-fill',
        type: 'fill',
        source: SOURCES.hotspots,
        paint: {
          'fill-color': ['case', ['==', ['get', 'kind'], 'pickup'], COLORS.waiting, COLORS.enRouteDropoff],
          'fill-opacity': ['interpolate', ['linear'], ['get', 'weight'], 0, 0.04, 0.4, 0.3],
        },
      })
      instance.addLayer({
        id: 'hotspot-outline',
        type: 'line',
        source: SOURCES.hotspots,
        paint: {
          'line-color': ['case', ['==', ['get', 'kind'], 'pickup'], COLORS.waiting, COLORS.enRouteDropoff],
          'line-width': 1,
          'line-opacity': 0.5,
          'line-dasharray': [2, 2],
        },
      })

      instance.addLayer({
        id: 'h3-fill',
        type: 'fill',
        source: SOURCES.h3,
        paint: {
          'fill-color': COLORS.selection,
          // Inner rings sit darker, so the outward expansion of the search reads at a glance.
          'fill-opacity': ['interpolate', ['linear'], ['get', 'ring'], 0, 0.28, 6, 0.04],
        },
      })
      instance.addLayer({
        id: 'h3-outline',
        type: 'line',
        source: SOURCES.h3,
        paint: { 'line-color': COLORS.selection, 'line-width': 0.6, 'line-opacity': 0.5 },
      })

      // A thin line from each busy dasher to the stop it is driving toward, so the map
      // answers "where is that one going?" without a click. Kept faint: under load most of
      // the fleet is busy and every line crosses half the city.
      instance.addLayer({
        id: 'headings',
        type: 'line',
        source: SOURCES.headings,
        paint: {
          'line-color': [
            'case',
            ['get', 'batched'],
            COLORS.batched,
            ['==', ['get', 'status'], 'en_route_pickup'],
            COLORS.enRoutePickup,
            COLORS.enRouteDropoff,
          ],
          'line-width': 0.8,
          'line-opacity': 0.22,
        },
      })

      instance.addLayer({
        id: 'routes',
        type: 'line',
        source: SOURCES.routes,
        paint: {
          'line-color': [
            'case',
            ['get', 'batched'],
            COLORS.batched,
            ['==', ['get', 'status'], 'en_route_pickup'],
            COLORS.enRoutePickup,
            COLORS.enRouteDropoff,
          ],
          'line-width': 1,
          'line-opacity': 0.35,
        },
      })

      instance.addLayer({
        id: 'selected-route',
        type: 'line',
        source: SOURCES.selectedRoute,
        paint: { 'line-color': COLORS.selection, 'line-width': 3, 'line-opacity': 0.9 },
      })

      instance.addLayer({
        id: 'delivered',
        type: 'circle',
        source: SOURCES.delivered,
        paint: {
          'circle-radius': 2,
          'circle-color': COLORS.delivered,
          'circle-opacity': 0.35,
        },
      })

      // Waiting orders are solid red; an assigned one becomes a hollow purple ring, so
      // "claimed, someone is coming" reads differently from "nobody has taken this yet".
      instance.addLayer({
        id: 'orders',
        type: 'circle',
        source: SOURCES.orders,
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 9, 2.5, 14, 5],
          'circle-color': COLORS.waiting,
          'circle-opacity': ['case', ['==', ['get', 'status'], 'assigned'], 0, 0.85],
          'circle-stroke-width': ['case', ['==', ['get', 'status'], 'assigned'], 1.5, 0.5],
          'circle-stroke-color': [
            'case',
            ['==', ['get', 'status'], 'assigned'],
            COLORS.assigned,
            '#ffffff',
          ],
        },
      })

      instance.addLayer({
        id: 'dashers',
        type: 'circle',
        source: SOURCES.dashers,
        paint: {
          // Idle dashers stay small: in a healthy run they are most of the map, and at full
          // size they bury the activity that is actually worth watching.
          'circle-radius': [
            'interpolate',
            ['linear'],
            ['zoom'],
            9,
            ['case', ['==', ['get', 'status'], 'idle'], 1.6, 3],
            14,
            ['case', ['==', ['get', 'status'], 'idle'], 3, 6],
          ],
          'circle-color': [
            'case',
            ['get', 'batched'],
            COLORS.batched,
            ['match', ['get', 'status'], 'idle', COLORS.idle, 'en_route_pickup', COLORS.enRoutePickup, COLORS.enRouteDropoff],
          ],
          'circle-opacity': ['case', ['==', ['get', 'status'], 'idle'], 0.5, 0.95],
          'circle-stroke-width': ['case', ['==', ['get', 'status'], 'idle'], 0, 0.6],
          'circle-stroke-color': '#ffffff',
        },
      })

      // A delivery that just completed: a green pulse at the dropoff that grows and fades
      // over the flash window, then is gone. Sits above the dashers so it is not buried.
      instance.addLayer({
        id: 'delivery-flash',
        type: 'circle',
        source: SOURCES.flash,
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['get', 'age'], 0, 4, 1, 11],
          'circle-color': COLORS.delivered,
          'circle-opacity': ['interpolate', ['linear'], ['get', 'age'], 0, 0.85, 1, 0],
          'circle-stroke-width': 1,
          'circle-stroke-color': COLORS.delivered,
          'circle-stroke-opacity': ['interpolate', ['linear'], ['get', 'age'], 0, 0.9, 1, 0],
        },
      })

      instance.addLayer({
        id: 'selected-order',
        type: 'circle',
        source: SOURCES.selectedOrder,
        paint: {
          'circle-radius': 7,
          'circle-color': ['match', ['get', 'kind'], 'pickup', COLORS.waiting, COLORS.delivered],
          'circle-opacity': 0.9,
          'circle-stroke-width': 2,
          'circle-stroke-color': '#ffffff',
        },
      })

      instance.addLayer({
        id: 'selected-stops',
        type: 'circle',
        source: SOURCES.selectedStops,
        paint: {
          'circle-radius': 9,
          'circle-color': ['match', ['get', 'kind'], 'pickup', COLORS.enRoutePickup, COLORS.delivered],
          'circle-stroke-width': 2,
          'circle-stroke-color': '#ffffff',
        },
      })
      instance.addLayer({
        id: 'selected-stop-labels',
        type: 'symbol',
        source: SOURCES.selectedStops,
        layout: {
          'text-field': ['get', 'label'],
          'text-size': 11,
          'text-font': ['Noto Sans Bold'],
          'text-allow-overlap': true,
        },
        paint: { 'text-color': '#ffffff' },
      })

      ready.current = true
      setLoaded(true)
      instance.getCanvas().style.cursor = ''
    })

    if (interactive) {
      for (const layer of ['dashers', 'orders'] as const) {
        instance.on('click', layer, (event: MapLayerMouseEvent) => {
          const feature = event.features?.[0]
          const id = feature?.properties?.['id']
          if (typeof id === 'string') {
            onSelectRef.current({ kind: layer === 'dashers' ? 'dasher' : 'order', id })
          }
        })
        instance.on('mouseenter', layer, () => {
          instance.getCanvas().style.cursor = 'pointer'
        })
        instance.on('mouseleave', layer, () => {
          instance.getCanvas().style.cursor = ''
        })
      }
      // A click on empty map clears the selection. The layers are added on `load`, so a
      // click landing before the style settles would otherwise throw: querying a layer that
      // is not in the style yet is an error, not an empty result.
      instance.on('click', (event: MapMouseEvent) => {
        const layers = ['dashers', 'orders'].filter((id) => instance.getLayer(id))
        if (layers.length === 0) return
        if (instance.queryRenderedFeatures(event.point, { layers }).length === 0) {
          onSelectRef.current(null)
        }
      })
    }

    return () => {
      ready.current = false
      setLoaded(false)
      instance.remove()
      map.current = null
    }
    // Built once. City changes move the camera below rather than rebuilding the map.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [interactive])

  useEffect(() => {
    if (!onCameraMove) return
    const instance = map.current
    if (!instance) return
    const emit = (): void => {
      if (applyingCamera.current) return
      const c = instance.getCenter()
      onCameraMove({ center: [c.lng, c.lat], zoom: instance.getZoom() })
    }
    instance.on('move', emit)
    return () => {
      instance.off('move', emit)
    }
  }, [onCameraMove])

  useEffect(() => {
    const instance = map.current
    if (!instance || !camera) return
    const current = instance.getCenter()
    const same =
      Math.abs(current.lng - camera.center[0]) < 1e-9 &&
      Math.abs(current.lat - camera.center[1]) < 1e-9 &&
      Math.abs(instance.getZoom() - camera.zoom) < 1e-9
    if (same) return
    applyingCamera.current = true
    instance.jumpTo({ center: camera.center, zoom: camera.zoom })
    applyingCamera.current = false
  }, [camera])

  // Re-centre when the run's city changes.
  useEffect(() => {
    const instance = map.current
    if (!instance || !city) return
    instance.jumpTo({ center: [city.center.lon, city.center.lat], zoom: city.zoom })
  }, [city])

  useEffect(() => {
    if (!ready.current) return
    setData(SOURCES.dashers, dasherPoints(dashers))
    // Full routes already include the current leg, so the headings step aside for them.
    setData(SOURCES.routes, routeMode === 'all' ? activeRoutes(dashers, time) : EMPTY_LINES)
    setData(
      SOURCES.headings,
      showHeadings && routeMode !== 'all' ? nextLegPaths(dashers, time) : EMPTY_LINES,
    )
  }, [dashers, time, routeMode, showHeadings, setData, loaded])

  useEffect(() => {
    if (!ready.current) return
    const disks = demand
      ? {
          type: 'FeatureCollection' as const,
          features: [
            ...hotspotDisks(demand.pickup_hotspots, 'pickup').features,
            ...hotspotDisks(demand.dropoff_clusters, 'dropoff').features,
          ],
        }
      : EMPTY_POINTS
    setData(SOURCES.hotspots, disks)
  }, [demand, setData, loaded])

  useEffect(() => {
    if (!ready.current) return
    setData(SOURCES.orders, orderPoints(orders))
    setData(SOURCES.delivered, showDelivered ? deliveredPoints(orders) : EMPTY_POINTS)
    setData(SOURCES.flash, recentDeliveries(orders, time, flashSeconds))
  }, [orders, time, flashSeconds, showDelivered, setData, loaded])

  useEffect(() => {
    if (!ready.current) return
    setData(SOURCES.selectedRoute, selectedTrip ? tripRoute(selectedTrip) : EMPTY_LINES)
    setData(
      SOURCES.selectedStops,
      selectedTrip && selectedTrip.isBatched ? tripStops(selectedTrip) : EMPTY_POINTS,
    )
  }, [selectedTrip, setData, loaded])

  useEffect(() => {
    if (!ready.current) return
    setData(SOURCES.selectedOrder, selectedOrder ? orderEndpoints(selectedOrder) : EMPTY_POINTS)
  }, [selectedOrder, setData, loaded])

  useEffect(() => {
    if (!ready.current) return
    setData(SOURCES.h3, h3Overlay ? cellPolygons(h3Overlay.cells) : EMPTY_POINTS)
  }, [h3Overlay, setData, loaded])

  return <div ref={container} className="map-canvas" />
}
