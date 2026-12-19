import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [vue(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/v1': 'http://127.0.0.1:8086',
      '/api': 'http://127.0.0.1:8086',
      '/languages': 'http://127.0.0.1:8086',
      '/detect': 'http://127.0.0.1:8086',
      '/translate': 'http://127.0.0.1:8086',
      '/v2': 'http://127.0.0.1:8086',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
