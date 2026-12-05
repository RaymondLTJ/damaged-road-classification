import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  ChevronRight,
  Download,
  History as HistoryIcon,
  Image as ImageIcon,
  Loader2,
  Video,
} from 'lucide-react'
import { api, apiErrorMessage, mediaUrl } from '../api/client'

const CSV_URL = mediaUrl('/api/v1/reports/detections.csv')

// History list with the filters the API accepts (docs/API_CONTRACT.md §4):
// media type, job status, damage class, and an upload-date range.
export default function History() {
  const [items, setItems] = useState([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [fileType, setFileType] = useState('')
  const [status, setStatus] = useState('')
  const [classLabel, setClassLabel] = useState('')
  const [dateFrom, setDateFrom] = useState('')
  const [dateTo, setDateTo] = useState('')

  const hasFilters = Boolean(fileType || status || classLabel || dateFrom || dateTo)

  // The CSV endpoint supports the class/date filters but not file_type/status,
  // so only the supported ones are forwarded to the download link.
  const csvParams = new URLSearchParams()
  if (classLabel) csvParams.set('class_label', classLabel)
  if (dateFrom) csvParams.set('date_from', dateFrom)
  if (dateTo) csvParams.set('date_to', dateTo)
  const csvQuery = csvParams.toString()
  const csvHref = csvQuery ? `${CSV_URL}?${csvQuery}` : CSV_URL

  function clearFilters() {
    setFileType('')
    setStatus('')
    setClassLabel('')
    setDateFrom('')
    setDateTo('')
  }

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    const params = {}
    if (fileType) params.file_type = fileType
    if (status) params.status = status
    if (classLabel) params.class_label = classLabel
    if (dateFrom) params.date_from = dateFrom
    if (dateTo) params.date_to = dateTo
    api
      .get('/api/v1/history', { params, timeout: 15000 })
      .then((res) => {
        if (cancelled) return
        setItems(res.data.items)
        setTotal(res.data.total)
        setError(null)
      })
      .catch((err) => {
        if (!cancelled) setError(apiErrorMessage(err, 'Could not load history.'))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [fileType, status, classLabel, dateFrom, dateTo])

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-semibold">History</h2>
        {/* Plain link: the backend responds with Content-Disposition attachment. */}
        <a
          href={csvHref}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          title="Exports every detection matching the class and date filters"
        >
          <Download size={13} /> Download CSV
        </a>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 bg-white p-3">
        <label className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
          Media type
          <select
            value={fileType}
            onChange={(event) => setFileType(event.target.value)}
            className="rounded-md border border-slate-300 px-2 py-1 text-xs font-normal text-slate-700 focus:border-blue-500 focus:outline-none"
          >
            <option value="">All</option>
            <option value="image">Image</option>
            <option value="video">Video</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
          Status
          <select
            value={status}
            onChange={(event) => setStatus(event.target.value)}
            className="rounded-md border border-slate-300 px-2 py-1 text-xs font-normal text-slate-700 focus:border-blue-500 focus:outline-none"
          >
            <option value="">All</option>
            <option value="queued">Queued</option>
            <option value="processing">Processing</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
          Damage
          <select
            value={classLabel}
            onChange={(event) => setClassLabel(event.target.value)}
            className="rounded-md border border-slate-300 px-2 py-1 text-xs font-normal text-slate-700 focus:border-blue-500 focus:outline-none"
          >
            <option value="">All</option>
            <option value="crack">Crack</option>
            <option value="pothole">Pothole</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
          From
          <input
            type="date"
            value={dateFrom}
            max={dateTo || undefined}
            onChange={(event) => setDateFrom(event.target.value)}
            className="rounded-md border border-slate-300 px-2 py-1 text-xs font-normal text-slate-700 focus:border-blue-500 focus:outline-none"
          />
        </label>
        <label className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
          To
          <input
            type="date"
            value={dateTo}
            min={dateFrom || undefined}
            onChange={(event) => setDateTo(event.target.value)}
            className="rounded-md border border-slate-300 px-2 py-1 text-xs font-normal text-slate-700 focus:border-blue-500 focus:outline-none"
          />
        </label>
        {hasFilters && (
          <button
            type="button"
            onClick={clearFilters}
            className="rounded-md px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-700"
          >
            Clear
          </button>
        )}
        <span className="ml-auto text-xs text-slate-400">
          {loading ? 'Loading…' : `${total} run${total === 1 ? '' : 's'}`}
        </span>
      </div>

      {error && (
        <p className="flex items-start gap-2 rounded-md bg-red-50 p-3 text-sm text-red-700">
          <AlertTriangle size={15} className="mt-0.5 shrink-0" />
          {error}
        </p>
      )}

      {loading ? (
        <p className="flex items-center gap-2 text-sm text-slate-500">
          <Loader2 size={15} className="animate-spin" /> Loading history…
        </p>
      ) : items.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center">
          <HistoryIcon size={22} className="mx-auto text-slate-300" />
          <p className="mt-2 text-sm text-slate-500">
            {hasFilters
              ? 'No runs match the current filters.'
              : 'No runs yet — upload an image or video to get started.'}
          </p>
          {!hasFilters && (
            <Link
              to="/upload"
              className="mt-3 inline-block rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700"
            >
              Go to Upload
            </Link>
          )}
        </div>
      ) : (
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
              {items.map((item) => (
                <tr key={item.job_id} className="border-b border-slate-100 last:border-0 hover:bg-slate-50">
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
                      <span className="max-w-[220px] truncate">{item.upload.original_filename}</span>
                    </Link>
                    {item.upload.road_name && (
                      <p className="ml-6 text-[11px] text-slate-400">{item.upload.road_name}</p>
                    )}
                  </td>
                  <td className="px-4 py-2.5">
                    <StatusPill status={item.status} error={item.error} />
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
                      <ChevronRight size={16} />
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function StatusPill({ status, error }) {
  const tone =
    status === 'completed'
      ? 'bg-emerald-50 text-emerald-700'
      : status === 'failed'
        ? 'bg-red-50 text-red-700'
        : 'bg-amber-50 text-amber-700'
  return (
    <span
      className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-medium capitalize ${tone}`}
      title={error?.message || undefined}
    >
      {status}
    </span>
  )
}
