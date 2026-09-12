import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  // MapLibre loads its tile worker as a sibling file at runtime. Vite's dependency
  // pre-bundling rewrites the package into .vite/deps/ but does not emit that worker, so the
  // worker request 404s and the map renders nothing at all — no basemap, no layers, and no
  // error beyond a single failed request. Serving the package unbundled keeps the worker
  // resolvable next to the module that asks for it.
  optimizeDeps: { exclude: ['maplibre-gl'] },
  server: {
    port: 5173,
    // The control plane runs separately. Proxying keeps the browser on one origin in dev,
    // so nothing depends on the CORS allowance the API also carries.
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
