import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, Cpu, HardDrive, Database, AlertTriangle } from 'lucide-react'
import { api, apiErrorMessage } from '../api/client'

// Dashboard counters arrive in Phase 5; today it shows live health status.
const COUNTERS = [
  { label: 'Uploads', value: '—', hint: 'Phase 5' },
  { label: 'Completed jobs', value: '—', hint: 'Phase 5' },
  { label: 'Failed jobs', value: '—', hint: 'Phase 5' },
  { label: 'Crack detections', value: '—', hint: 'Phase 5' },
  { label: 'Pothole detections', value: '—', hint: 'Phase 5' },
]

export default function Dashboard() {
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false
    api
      .get('/health')
      .then((res) => !cancelled && setHealth(res.data))
      .catch((err) => !cancelled && setError(apiErrorMessage(err)))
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
        {error && (
          <p className="rounded-md bg-red-50 p-3 text-sm text-red-700">{error}</p>
        )}
        {!error && !health && <p className="text-sm text-slate-500">Checking backend…</p>}
        {health && (
          <div className="flex flex-wrap gap-3 text-sm">
            <StatusPill
              ok={health.status === 'ok'}
              icon={<Activity size={14} />}
              label={`API: ${health.status}`}
            />
            <StatusPill
              ok={health.database === 'ok'}
              icon={<Database size={14} />}
              label={`Database: ${health.database}`}
            />
            <StatusPill
              ok={health.model_available}
              icon={<Cpu size={14} />}
              label={
                health.model_available
                  ? `Model: ${health.model_name} loaded`
                  : 'Model unavailable (best.pt missing)'
              }
            />
            <StatusPill ok icon={<HardDrive size={14} />} label="Storage: local" />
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

      {/* Counters (filled in Phase 5) */}
      <section>
        <h2 className="mb-3 text-sm font-semibold text-slate-700">Overview</h2>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          {COUNTERS.map((c) => (
            <div key={c.label} className="rounded-lg border border-slate-200 bg-white p-4">
              <p className="text-2xl font-semibold text-slate-300">{c.value}</p>
              <p className="mt-1 text-xs text-slate-600">{c.label}</p>
              <p className="text-[10px] uppercase tracking-wide text-slate-400">{c.hint}</p>
            </div>
          ))}
        </div>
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

function StatusPill({ ok, icon, label }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ${
        ok ? 'bg-emerald-50 text-emerald-700' : 'bg-red-50 text-red-700'
      }`}
    >
      {icon}
      {label}
    </span>
  )
}
