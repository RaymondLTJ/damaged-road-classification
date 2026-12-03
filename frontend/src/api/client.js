import axios from 'axios'

// One origin for everything: /health lives at the root, the API under /api/v1.
const API_ORIGIN = import.meta.env.VITE_API_ORIGIN || 'http://127.0.0.1:8000'

export const api = axios.create({
  baseURL: API_ORIGIN,
  timeout: 30000,
})

/** Prefix a backend-relative media path (e.g. /media/...) with the API origin. */
export function mediaUrl(path) {
  if (!path) return null
  return API_ORIGIN + path
}

/**
 * Extract the message from the backend error envelope
 * (docs/API_CONTRACT.md section 7) so pages can show a clear reason.
 */
export function apiErrorMessage(error, fallback = 'Something went wrong.') {
  const envelope = error?.response?.data?.error
  if (envelope?.message) return envelope.message
  if (error?.code === 'ECONNABORTED') return 'The request timed out. Is the backend running?'
  if (error?.message?.includes('Network Error')) {
    return 'Cannot reach the backend. Start it with: uvicorn app.main:app --port 8000'
  }
  return fallback
}
