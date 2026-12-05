import { useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  Image as ImageIcon,
  Video,
} from 'lucide-react'
import { api, apiErrorMessage, mediaUrl } from '../api/client'
import VideoOverlay from '../components/VideoOverlay'

// Result detail: loads GET /api/v1/history/{job_id} (docs/API_CONTRACT.md section 4).
export default function ResultDetail() {
  const { jobId } = useParams()
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState(null)
  const videoRef = useRef(null)

  // Clicking a detection row jumps the player to the sampled moment.
  function seekTo(seconds) {
    const video = videoRef.current
    if (!video || seconds == null) return
    video.currentTime = seconds
    video.play().catch(() => {})
  }

  useEffect(() => {
    let cancelled = false
    setDetail(null)
    setError(null)
    api
      .get(`/api/v1/history/${jobId}`)
      .then((res) => !cancelled && setDetail(res.data))
      .catch((err) =>
        !cancelled &&
        setError(
          apiErrorMessage(err, 'Could not load this result. It may not exist anymore.'),
        ),
      )
    return () => {
      cancelled = true
    }
  }, [jobId])

  if (error) {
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

  if (!detail) {
    return (
      <div className="space-y-4">
        <BackLink />
        <p className="text-sm text-slate-500">Loading result…</p>
      </div>
    )
  }

  const { upload, summary, detections, error: jobError, annotated_media_url } = detail
  const completed = detail.status === 'completed'
  const hasSnapshots = detections.some((d) => d.snapshot_path)

  return (
    <div className="space-y-4">
      <BackLink />

      {/* Header: status + job facts */}
      <div className="rounded-lg border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center gap-3">
          <StatusPill status={detail.status} />
          <h2 className="text-base font-semibold text-slate-800">
            {upload.original_filename}
          </h2>
          <span className="text-xs text-slate-400">
            job <code className="rounded bg-slate-100 px-1">{detail.job_id.slice(0, 8)}…</code>
          </span>
        </div>

        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-500">
          <span className="flex items-center gap-1">
            <Clock size={12} /> {new Date(detail.created_at).toLocaleString()}
          </span>
          {detail.model_name && <span>Model: {detail.model_name}</span>}
          <span>Threshold: {(detail.confidence_threshold * 100).toFixed(0)}%</span>
          <span className="capitalize">Type: {upload.file_type}</span>
        </div>

        {jobError && (
          <p className="mt-3 flex items-start gap-2 rounded-md bg-red-50 p-3 text-sm text-red-700">
            <AlertTriangle size={15} className="mt-0.5 shrink-0" />
            Processing failed: {jobError.message || jobError.code}
          </p>
        )}
      </div>

      {/* Media: video gets one player with a synced detection overlay; images
          show the original next to the annotated result. */}
      {upload.file_type === 'video' ? (
        <section className="rounded-lg border border-slate-200 bg-white p-4">
          <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <Video size={14} />
            Video with detections
          </p>
          <VideoOverlay
            src={mediaUrl(detail.original_media_url)}
            detections={detections}
            frameWidth={detail.frame_width}
            frameHeight={detail.frame_height}
            samplingInterval={detail.sampling_interval_seconds}
            videoRef={videoRef}
          />
        </section>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          <MediaPanel
            title="Original"
            url={mediaUrl(detail.original_media_url)}
            fileType="image"
            icon={<ImageIcon size={14} />}
          />
          {annotated_media_url ? (
            <MediaPanel
              title="Annotated result"
              url={mediaUrl(annotated_media_url)}
              fileType="image"
              icon={<CheckCircle2 size={14} />}
            />
          ) : (
            <div className="rounded-lg border border-dashed border-slate-300 bg-white p-4">
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
                Annotated result
              </p>
              <p className="text-sm text-slate-500">
                {completed
                  ? 'No annotated image was produced for this job.'
                  : 'Will appear when processing completes.'}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Summary chips */}
      <div className="flex flex-wrap gap-3">
        <Chip label="Total detections" value={summary.total_detections} tone="slate" />
        <Chip label="Crack" value={summary.crack} tone="amber" />
        <Chip label="Pothole" value={summary.pothole} tone="rose" />
      </div>

      {/* Detection table */}
      <section className="rounded-lg border border-slate-200 bg-white p-4">
        <h3 className="mb-3 text-sm font-semibold text-slate-700">Detections</h3>
        {detections.length === 0 ? (
          <p className="rounded-md bg-slate-50 p-3 text-sm text-slate-500">
            {completed
              ? `No detections at confidence ≥ ${(detail.confidence_threshold * 100).toFixed(0)}%.`
              : 'No detections yet.'}
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-400">
                  <th className="py-2 pr-3">#</th>
                  <th className="py-2 pr-3">Class</th>
                  <th className="py-2 pr-3">Confidence</th>
                  <th className="py-2 pr-3">Bounding box (px)</th>
                  {detail.upload.file_type === 'video' && (
                    <th className="py-2 pr-3">Frame / time</th>
                  )}
                  {hasSnapshots && <th className="py-2 pr-3">Snapshot</th>}
                </tr>
              </thead>
              <tbody>
                {detections.map((d, index) => (
                  <tr
                    key={d.id}
                    onClick={() =>
                      detail.upload.file_type === 'video' && seekTo(d.timestamp_seconds)
                    }
                    title={
                      detail.upload.file_type === 'video' && d.timestamp_seconds != null
                        ? 'Jump to this moment in the video'
                        : undefined
                    }
                    className={`border-b border-slate-100 last:border-0 ${
                      detail.upload.file_type === 'video' && d.timestamp_seconds != null
                        ? 'cursor-pointer hover:bg-slate-50'
                        : ''
                    }`}
                  >
                    <td className="py-2 pr-3 text-slate-400">{index + 1}</td>
                    <td className="py-2 pr-3">
                      <ClassBadge label={d.class_label} />
                    </td>
                    <td className="py-2 pr-3 font-medium text-slate-700">
                      {(d.confidence_score * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pr-3 font-mono text-xs text-slate-600">
                      {d.bbox.x1.toFixed(0)}, {d.bbox.y1.toFixed(0)} → {d.bbox.x2.toFixed(0)},{' '}
                      {d.bbox.y2.toFixed(0)}
                    </td>
                    {detail.upload.file_type === 'video' && (
                      <td className="py-2 pr-3 text-xs text-slate-500">
                        {d.frame_index ?? '—'}
                        {d.timestamp_seconds != null && ` · ${d.timestamp_seconds.toFixed(1)}s`}
                      </td>
                    )}
                    {hasSnapshots && (
                      <td className="py-2 pr-3 text-xs">
                        {d.snapshot_path ? (
                          <a
                            href={mediaUrl('/media/' + d.snapshot_path)}
                            target="_blank"
                            rel="noreferrer"
                            className="text-blue-600 hover:underline"
                          >
                            View
                          </a>
                        ) : (
                          '—'
                        )}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="mt-3 text-[11px] text-slate-400">
          Confidence is the model&apos;s prediction confidence, not a damage severity score.{' '}
          {detail.upload.file_type === 'video'
            ? 'Coordinates are pixels in the processed frame (video frames larger than 1280 px are resized first). Click a row to jump to that moment in the player.'
            : 'Coordinates are pixels in the source image (origin top-left).'}
        </p>
      </section>

      {/* Upload metadata */}
      {(upload.road_name || upload.city || upload.latitude != null || upload.notes) && (
        <section className="rounded-lg border border-slate-200 bg-white p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-700">Location &amp; notes</h3>
          <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
            {upload.road_name && <MetaItem label="Road" value={upload.road_name} />}
            {upload.city && <MetaItem label="City / area" value={upload.city} />}
            {upload.latitude != null && (
              <MetaItem
                label="Camera / scene reference"
                value={`${upload.latitude}, ${upload.longitude ?? '—'}`}
              />
            )}
            {upload.notes && <MetaItem label="Notes" value={upload.notes} />}
          </dl>
        </section>
      )}
    </div>
  )
}

function BackLink() {
  return (
    <Link
      to="/history"
      className="inline-flex items-center gap-1 text-sm text-blue-600 hover:underline"
    >
      <ArrowLeft size={14} /> Back to history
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
  return (
    <span className={`inline-flex items-center gap-1 rounded-full px-3 py-1 text-xs font-medium capitalize ${tone}`}>
      {status}
    </span>
  )
}

function MediaPanel({ title, url, fileType, icon }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
        {icon}
        {title}
      </p>
      {url ? (
        fileType === 'video' ? (
          // Original uploads can be MP4/WebM — an <img> would render broken.
          <video
            src={url}
            controls
            className="w-full rounded-md border border-slate-100"
          />
        ) : (
          <img src={url} alt={title} className="w-full rounded-md border border-slate-100" />
        )
      ) : (
        <p className="text-sm text-slate-500">Unavailable.</p>
      )}
    </div>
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

function ClassBadge({ label }) {
  const tone =
    label === 'crack' ? 'bg-amber-100 text-amber-700' : 'bg-rose-100 text-rose-700'
  return (
    <span className={`inline-block rounded px-2 py-0.5 text-xs font-medium ${tone}`}>
      {label}
    </span>
  )
}

function MetaItem({ label, value }) {
  return (
    <div className="flex gap-2">
      <dt className="text-slate-500">{label}:</dt>
      <dd className="font-medium text-slate-700">{value}</dd>
    </div>
  )
}
