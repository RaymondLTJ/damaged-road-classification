import { useParams } from 'react-router-dom'

// Annotated result view + detection table are built in Phase 2.
export default function ResultDetail() {
  const { jobId } = useParams()
  return (
    <div className="space-y-3">
      <h2 className="text-base font-semibold">Result detail</h2>
      <p className="text-sm text-slate-600">
        Job <code className="rounded bg-slate-100 px-1">{jobId}</code>
      </p>
      <p className="rounded-md bg-slate-100 p-3 text-sm text-slate-600">
        Annotated image and detection list arrive with the image slice (Phase 2).
      </p>
    </div>
  )
}
