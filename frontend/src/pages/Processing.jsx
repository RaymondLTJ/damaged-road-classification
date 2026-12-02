import { useParams } from 'react-router-dom'

// Job status/progress UI is built in Phase 3.
export default function Processing() {
  const { jobId } = useParams()
  return (
    <div className="space-y-3">
      <h2 className="text-base font-semibold">Processing</h2>
      <p className="text-sm text-slate-600">
        Job <code className="rounded bg-slate-100 px-1">{jobId}</code>
      </p>
      <p className="rounded-md bg-slate-100 p-3 text-sm text-slate-600">
        Progress polling arrives with the video slice (Phase 3).
      </p>
    </div>
  )
}
