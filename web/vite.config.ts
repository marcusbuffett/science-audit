import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/rpc': 'http://localhost:8080',
      '/api': 'http://localhost:8080',
      '/llms.txt': 'http://localhost:8080',
      '/openapi.json': 'http://localhost:8080',
      '/robots.txt': 'http://localhost:8080',
      '/sitemap.xml': 'http://localhost:8080',
      '/sitemaps': 'http://localhost:8080',
    },
  },
})
