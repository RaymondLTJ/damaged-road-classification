import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Local dev server only (docs/ARCHITECTURE.md section 9).
export default defineConfig({
  plugins: [react(), tailwindcss()],
})
