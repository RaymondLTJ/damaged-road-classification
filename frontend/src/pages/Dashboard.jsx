import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Cpu,
  Database,
  HardDrive,
  Image as ImageIcon,
  Loader2,
  Video,
} from 'lucide-react'
import { api, apiErrorMessage } from '../api/client'

// FR-015: totals for uploads, completed/failed jobs, and per-class detections.
const COUNTERS = [
  { key: 'uploads', label: 'Uploads', value: 'text-slate-700' },
  { key: 'jobs_completed', label: 'Completed jobs', value: 'text-emerald-600' },
  { key: 'jobs_failed', label: 'Failed jobs', value: 'text-red-600' },
  { key: 'crack_detections', label: 'Crack detections', value: 'text-amber-600' },
  { key: 'pothole_detections', label: 'Pothole detections', value: 'text-rose-600' },
]

export default function Dashboard() {
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState(null)
  const [stats, setStats] = useState(null)
  const [statsError, setStatsError] = useState(null)

  useEffect(() => {
    let cancelled = false
    api
      .get('/health', { timeout: 10000 })
      .then((res) => !cancelled && setHealth(res.data))
      .catch((err) => !cancelled && setHealthError(apiErrorMessage(err)))
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    api
      .get('/api/v1/dashboard', { timeout: 15000 })
      .then((res) => {
        if (!cancelled) {
          setStats(res.data)
          setStatsError(null)
        }
      })
      .catch((err) => !cancelled && setStatsError(apiErrorMessage(err, 'Could not load dashboard stats.')))
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="space-y-6">
      {/* Backend + model status */}
      <section className="rounded-lg border border-slate-200 bg-white p-4">
        <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
          <Activity size={16} /> System status
        </h2>
        {healthError && (
          <p className="rounded-md bg-red-50 p-3 text-sm text-red-700">{healthError}</p>
        )}
        {!healthError && !health && <p className="text-sm text-slate-500">Checking backend…</p>}
        {health && (
          <div className="flex flex-wrap gap-3 text-sm">
            <StatusBadge
              ok={health.status === 'ok'}
              icon={<Activity size={14} />}
              label={`API: ${health.status}`}
            />
            <StatusBadge
              ok={health.database === 'ok'}
              icon={<Database size={14} />}
              label={`Database: ${health.database}`}
            />
            <StatusBadge
              ok={health.model_available}
              icon={<Cpu size={14} />}
              label={
                health.model_available
                  ? `Model: ${health.model_name} loaded`
                  : 'Model unavailable (best.pt missing)'
              }
            />
            <StatusBadge ok icon={<HardDrive size={14} />} label="Storage: local" />
          </div>
        )}
        {health && !health.model_available && (
          <p className="mt-3 flex items-start gap-2 rounded-md bg-amber-50 p-3 text-sm text-amber-800">
            <AlertTriangle size={15} className="mt-0.5 shrink-0" />
            Inference will return MODEL_NOT_AVAILABLE until a model file is placed at
            <code className="mx-1 rounded bg-amber-100 px-1">backend/models/best.pt</code>.
          </p>
        )}
      </section>

      {/* Counters */}
      <section>
        <h2 className="mb-3 text-sm font-semibold text-slate-700">Overview</h2>
        {statsError && (
          <p className="mb-3 flex items-start gap-2 rounded-md bg-red-50 p-3 text-sm text-red-700">
            <AlertTriangle size={15} className="mt-0.5 shrink-0" />
            {statsError}
          </p>
        )}
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          {COUNTERS.map((c) => (
            <div key={c.label} className="rounded-lg border border-slate-200 bg-white p-4">
              <p className={`text-2xl font-semibold ${stats ? c.value : 'text-slate-300'}`}>
                {stats ? stats[c.key] : '—'}
              </p>
              <p className="mt-1 text-xs text-slate-600">{c.label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Latest runs */}
      <section>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-700">Latest runs</h2>
          {stats && stats.latest_jobs.length > 0 && (
            <Link
              to="/history"
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 hover:underline"
            >
              View all <ArrowRight size={12} />
            </Link>
          )}
        </div>

        {!stats && !statsError && (
          <p className="flex items-center gap-2 rounded-lg border border-slate-200 bg-white p-4 text-sm text-slate-500">
            <Loader2 size={15} className="animate-spin" /> Loading runs…
          </p>
        )}

        {stats && stats.latest_jobs.length === 0 && (
          <div className="rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center">
            <p className="text-sm text-slate-500">
              No runs yet — upload an image or video to get started.
            </p>
            <Link
              to="/upload"
              className="mt-3 inline-block rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700"
            >
              Go to Upload
            </Link>
          </div>
        )}

        {stats && stats.latest_jobs.length > 0 && (
          <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-400">
                  <th className="px-4 py-2.5">Uploaded</th>
                  <th className="px-4 py-2.5">File</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Detections</th>
                  <th className="px-4 py-2.5" aria-label="open" />
                </tr>
              </thead>
              <tbody>
                {stats.latest_jobs.map((item) => (
                  <tr
                    key={item.job_id}
                    className="border-b border-slate-100 last:border-0 hover:bg-slate-50"
                  >
                    <td className="whitespace-nowrap px-4 py-2.5 text-xs text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-2.5">
                      <Link
                        to={`/results/${item.job_id}`}
                        className="flex items-center gap-1.5 font-medium text-slate-700 hover:text-blue-600"
                      >
                        {item.upload.file_type === 'video' ? (
                          <Video size={14} className="shrink-0 text-slate-400" />
                        ) : (
                          <ImageIcon size={14} className="shrink-0 text-slate-400" />
                        )}
                        <span className="max-w-[220px] truncate">
                          {item.upload.original_filename}
                        </span>
                      </Link>
                    </td>
                    <td className="px-4 py-2.5">
                      <StatusPill status={item.status} />
                    </td>
                    <td className="px-4 py-2.5 text-xs">
                      <span className="font-medium text-slate-700">
                        {item.summary.total_detections}
                      </span>{' '}
                      <span className="text-slate-400">
                        ({item.summary.crack} crack / {item.summary.pothole} pothole)
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-right">
                      <Link
                        to={`/results/${item.job_id}`}
                        className="inline-flex items-center text-slate-400 hover:text-blue-600"
                        aria-label={`Open ${item.upload.original_filename}`}
                      >
                        <ArrowRight size={15} />
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="rounded-lg border border-dashed border-slate-300 bg-white p-4 text-sm text-slate-600">
        Ready to analyze?{' '}
        <Link to="/upload" className="font-medium text-blue-600 hover:underline">
          Upload an image or video
        </Link>{' '}
        or review past results in{' '}
        <Link to="/history" className="font-medium text-blue-600 hover:underline">
          History
        </Link>
        .
      </section>
    </div>
  )
}

// System status badge: accepts ok (boolean), icon, label
function StatusBadge({ ok, icon, label }) {
  const tone = ok ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${tone}`}>
      {icon}
      {label}
    </span>
  )
}

// Job status pill: accepts status string ('completed', 'failed', 'queued', 'processing')
function StatusPill({ status }) {
  const tone =
    status === 'completed'
      ? 'bg-emerald-50 text-emerald-700'
      : status === 'failed'
        ? 'bg-red-50 text-red-700'
        : 'bg-amber-50 text-amber-700'
  return (
    <span
      className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${tone}`}
    >
      {status}
    </span>
  )
}
