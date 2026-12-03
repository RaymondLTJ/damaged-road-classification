import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  Loader2,
} from 'lucide-react'
import { api, apiErrorMessage } from '../api/client'

const POLL_MS = 1000

// Polls GET /api/v1/jobs/{id} until the worker finishes (docs/API_CONTRACT.md §3).
export default function Processing() {
  const { jobId } = useParams()
  const navigate = useNavigate()
  const [status, setStatus] = useState(null) // JobStatusOut
  const [error, setError] = useState(null) // fetch-level error only

  useEffect(() => {
    let cancelled = false
    let timer = null

    async function poll() {
      try {
        const response = await api.get(`/api/v1/jobs/${jobId}`, { timeout: 15000 })
        if (cancelled) return
        setStatus(response.data)
        setError(null)
        if (response.data.status === 'completed') {
          navigate(`/results/${jobId}`)
          return
        }
        if (response.data.status === 'failed') return // stay and show the error
        timer = setTimeout(poll, POLL_MS)
      } catch (err) {
        if (cancelled) return
        // Transient errors (server restart etc.) — report but keep trying.
        setError(apiErrorMessage(err, 'Could not read job status. Retrying…'))
        timer = setTimeout(poll, 3000)
      }
    }

    poll()
    return () => {
      cancelled = true
      if (timer) clearTimeout(timer)
    }
  }, [jobId, navigate])

  if (error && !status) {
    return (
      <div className="space-y-4">
        <BackLink />
        <p className="flex items-start gap-2 rounded-md bg-red-50 p-3 text-sm text-red-700">
          <AlertTriangle size={15} className="mt-0.5 shrink-0" />
          {error}
        </p>
      </div>
    )
  }

  if (!status) {
    return (
      <div className="space-y-4">
        <BackLink />
        <p className="flex items-center gap-2 text-sm text-slate-500">
          <Loader2 size={15} className="animate-spin" /> Connecting to job…
        </p>
      </div>
    )
  }

  const failed = status.status === 'failed'
  const { summary } = status
  const framesLabel =
    status.total_frames != null
      ? `${status.processed_frames} / ${status.total_frames} frames`
      : status.processed_frames > 0
        ? `${status.processed_frames} frames`
        : null

  return (
    <div className="space-y-4">
      <BackLink />

      <div className="rounded-lg border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center gap-3">
          <StatusPill status={status.status} />
          <h2 className="text-base font-semibold text-slate-800">Video processing</h2>
          <span className="text-xs text-slate-400">
            job <code className="rounded bg-slate-100 px-1">{status.job_id.slice(0, 8)}…</code>
          </span>
        </div>

        {error && (
          <p className="mt-3 rounded-md bg-amber-50 p-2 text-xs text-amber-800">{error}</p>
        )}

        {failed ? (
          <div className="mt-4 space-y-3">
            <p className="flex items-start gap-2 rounded-md bg-red-50 p-3 text-sm text-red-700">
              <AlertTriangle size={15} className="mt-0.5 shrink-0" />
              <span>
                <strong>{status.error?.code || 'JOB_PROCESSING_FAILED'}:</strong>{' '}
                {status.error?.message || 'Processing failed. Check the backend logs.'}
              </span>
            </p>
            <p className="text-sm text-slate-500">
              The file was kept in history — you can review it from the{' '}
              <Link to="/history" className="text-blue-600 hover:underline">
                History page
              </Link>
              .
            </p>
          </div>
        ) : (
          <div className="mt-4 space-y-3">
            {/* Progress bar */}
            <div>
              <div className="mb-1 flex items-center justify-between text-xs text-slate-500">
                <span>
                  {status.status === 'queued'
                    ? 'Waiting for a free worker…'
                    : 'Processing frames…'}
                </span>
                <span className="font-medium text-slate-700">
                  {status.progress_percent}%
                  {framesLabel ? ` · ${framesLabel}` : ''}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-2 rounded-full bg-blue-600 transition-all duration-500"
                  style={{ width: `${status.progress_percent}%` }}
                />
              </div>
            </div>

            {/* Live summary */}
            <div className="flex flex-wrap gap-3">
              <Chip label="Detections so far" value={summary.total_detections} tone="slate" />
              <Chip label="Crack" value={summary.crack} tone="amber" />
              <Chip label="Pothole" value={summary.pothole} tone="rose" />
            </div>

            <p className="flex items-center gap-1.5 text-xs text-slate-400">
              <Clock size={12} /> This page refreshes automatically; you can also close it and
              find the run later under History.
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

function BackLink() {
  return (
    <Link
      to="/upload"
      className="inline-flex items-center gap-1 text-sm text-blue-600 hover:underline"
    >
      <ArrowLeft size={14} /> Back to upload
    </Link>
  )
}

function StatusPill({ status }) {
  const tone =
    status === 'completed'
      ? 'bg-emerald-50 text-emerald-700'
      : status === 'failed'
        ? 'bg-red-50 text-red-700'
        : 'bg-amber-50 text-amber-700'
  const Icon = status === 'completed' ? CheckCircle2 : status === 'failed' ? AlertTriangle : Loader2
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium capitalize ${tone}`}
    >
      <Icon size={12} className={status === 'processing' ? 'animate-spin' : ''} />
      {status}
    </span>
  )
}

function Chip({ label, value, tone }) {
  const tones = {
    slate: 'bg-slate-100 text-slate-700',
    amber: 'bg-amber-50 text-amber-700',
    rose: 'bg-rose-50 text-rose-700',
  }
  return (
    <div className={`rounded-lg px-4 py-2 ${tones[tone]}`}>
      <p className="text-xl font-semibold">{value}</p>
      <p className="text-[11px] uppercase tracking-wide opacity-70">{label}</p>
    </div>
  )
}
