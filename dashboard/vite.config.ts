import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The Basira server (FastAPI). Proxied so the dashboard needs no CORS setup and works from any host.
const SERVER = process.env.BASIRA_SERVER ?? 'http://localhost:8100'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: Object.fromEntries(['/frames', '/stream', '/ask', '/static'].map(path => [path, SERVER])),
  },
})
