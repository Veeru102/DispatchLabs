/** MapLibre setup shared by every map in the app. Importing this module applies it. */

import { setWorkerUrl } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import mapWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url'

// MapLibre 6 runs tile parsing in a worker it loads as a *sibling file* of its own module,
// resolved against `import.meta.url`. In a production bundle that URL is `assets/index-*.js`,
// so the sibling lookup 404s and the map renders nothing — no basemap, no layers, and no
// error beyond one failed request. Handing it a worker Vite has bundled (with the shared
// chunk the worker imports) makes the build self-contained. The dev-server side of the same
// problem is handled in vite.config.ts.
setWorkerUrl(mapWorkerUrl)

/**
 * OpenFreeMap: OpenStreetMap data, free to use, no API key or sign-up.
 * https://openfreemap.org
 */
export const BASEMAP_STYLE = 'https://tiles.openfreemap.org/styles/positron'
