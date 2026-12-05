import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Image as ImageIcon,
  Upload as UploadIcon,
  AlertTriangle,
  Loader2,
  Video,
  Film,
} from 'lucide-react'
import { api, apiErrorMessage } from '../api/client'

// Mirror of backend defaults (docs/REQUIREMENTS.md section 3).
// The backend re-validates everything — these checks only give faster feedback.
const IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png']
const VIDEO_EXTENSIONS = ['.mp4', '.webm']
const MAX_IMAGE_MB = 15
const MAX_VIDEO_MB = 250

const EMPTY_META = {
  road_name: '',
  city: '',
  latitude: '',
  longitude: '',
  notes: '',
}

function detectType(filename) {
  const lower = filename.toLowerCase()
  if (IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext))) return 'image'
  if (VIDEO_EXTENSIONS.some((ext) => lower.endsWith(ext))) return 'video'
  return null
}

// One form for both media types: the extension decides which API is called.
export default function Upload() {
  const navigate = useNavigate()
  const [file, setFile] = useState(null)
  const [mediaType, setMediaType] = useState(null) // 'image' | 'video'
  const [previewUrl, setPreviewUrl] = useState(null)
  const [meta, setMeta] = useState(EMPTY_META)
  const [samplingInterval, setSamplingInterval] = useState('1')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null) // { message, code }

  // Revoke the object URL when the preview changes or the page unmounts.
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  function handleFileChange(event) {
    const chosen = event.target.files?.[0] ?? null
    setError(null)
    if (!chosen) {
      setFile(null)
      setMediaType(null)
      setPreviewUrl(null)
      return
    }
    const type = detectType(chosen.name)
    if (!type) {
      setError({
        message: 'Please choose a JPG, JPEG, PNG image or an MP4/WebM video.',
        code: null,
      })
      event.target.value = ''
      return
    }
    const maxMb = type === 'image' ? MAX_IMAGE_MB : MAX_VIDEO_MB
    if (chosen.size > maxMb * 1024 * 1024) {
      setError({
        message: `That ${type} is larger than ${maxMb} MB. Please pick a smaller file.`,
        code: null,
      })
      event.target.value = ''
      return
    }
    setFile(chosen)
    setMediaType(type)
    setPreviewUrl(URL.createObjectURL(chosen))
  }

  function handleMetaChange(key) {
    return (event) => setMeta((prev) => ({ ...prev, [key]: event.target.value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    if (!file || !mediaType) {
      setError({ message: 'Choose a file first.', code: null })
      return
    }
    const interval = parseFloat(samplingInterval)
    if (mediaType === 'video' && !(interval > 0)) {
      setError({ message: 'Sampling interval must be greater than 0 seconds.', code: null })
      return
    }
    setBusy(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      for (const [key, value] of Object.entries(meta)) {
        if (value !== '') form.append(key, value)
      }
      if (mediaType === 'image') {
        // CPU inference can take a while — allow a longer timeout for this call.
        const response = await api.post('/api/v1/uploads/image', form, {
          timeout: 180000,
        })
        navigate(`/results/${response.data.job_id}`)
      } else {
        form.append('sampling_interval_seconds', String(interval))
        // Video returns 202 immediately; a background worker does the work.
        const response = await api.post('/api/v1/uploads/video', form, {
          timeout: 60000,
        })
        navigate(`/processing/${response.data.job_id}`)
      }
    } catch (err) {
      const envelope = err?.response?.data?.error
      setError({
        message: apiErrorMessage(err, 'Upload failed. Check the backend logs.'),
        code: envelope?.code ?? null,
      })
    } finally {
      setBusy(false)
    }
  }

  const modelMissing = error?.code === 'MODEL_NOT_AVAILABLE'

  return (
    <div className="space-y-4">
      <h2 className="text-base font-semibold">Upload media</h2>

      {error && (
        <p
          className={`flex items-start gap-2 rounded-md p-3 text-sm ${
            modelMissing ? 'bg-amber-50 text-amber-800' : 'bg-red-50 text-red-700'
          }`}
        >
          <AlertTriangle size={15} className="mt-0.5 shrink-0" />
          <span>
            {error.message}
            {modelMissing && (
              <>
                {' '}
                Place the weights file at{' '}
                <code className="rounded bg-amber-100 px-1">backend/models/best.pt</code> and
                restart the backend.
              </>
            )}
          </span>
        </p>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        {/* Upload form */}
        <form onSubmit={handleSubmit} className="rounded-lg border border-slate-200 bg-white p-4">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
            <UploadIcon size={16} /> New detection run
          </h3>

          <label className="block text-xs font-medium text-slate-600">
            Media file{' '}
            <span className="text-slate-400">
              (JPG / JPEG / PNG max {MAX_IMAGE_MB} MB · MP4/WebM max {MAX_VIDEO_MB} MB)
            </span>
          </label>
          <input
            type="file"
            accept=".jpg,.jpeg,.png,.mp4,.webm,image/jpeg,image/png,video/mp4,video/webm"
            onChange={handleFileChange}
            className="mt-1 block w-full rounded-md border border-slate-300 text-sm text-slate-600 file:mr-3 file:rounded-md file:border-0 file:bg-slate-100 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-700 hover:file:bg-slate-200"
          />

          {file && (
            <div className="mt-3 flex items-center gap-3 rounded-md bg-slate-50 p-2">
              {mediaType === 'image' && previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Selected preview"
                  className="h-16 w-16 rounded object-cover"
                />
              ) : (
                <span className="flex h-16 w-16 items-center justify-center rounded bg-slate-200 text-slate-500">
                  <Film size={22} />
                </span>
              )}
              <div className="min-w-0">
                <p className="truncate text-xs font-medium text-slate-700">{file.name}</p>
                <p className="text-[11px] capitalize text-slate-500">
                  {mediaType} · {(file.size / (1024 * 1024)).toFixed(2)} MB
                </p>
              </div>
            </div>
          )}

          {mediaType === 'video' && (
            <label className="mt-3 block text-xs font-medium text-slate-600">
              Sampling interval in seconds{' '}
              <span className="text-slate-400">(process one frame per interval)</span>
              <input
                type="number"
                min="0.1"
                step="0.1"
                value={samplingInterval}
                onChange={(event) => setSamplingInterval(event.target.value)}
                className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm font-normal text-slate-700 focus:border-blue-500 focus:outline-none"
              />
            </label>
          )}

          {/* Optional metadata (docs/PRD.md section 9) */}
          <div className="mt-4 grid grid-cols-2 gap-3">
            <Field label="Road name" value={meta.road_name} onChange={handleMetaChange('road_name')} placeholder="Jl. Merdeka" />
            <Field label="City / area" value={meta.city} onChange={handleMetaChange('city')} placeholder="Jakarta" />
            <Field
              label="Latitude (optional)"
              value={meta.latitude}
              onChange={handleMetaChange('latitude')}
              placeholder="-6.2"
              type="number"
              step="any"
            />
            <Field
              label="Longitude (optional)"
              value={meta.longitude}
              onChange={handleMetaChange('longitude')}
              placeholder="106.8"
              type="number"
              step="any"
            />
            <div className="col-span-2">
              <Field label="Notes (optional)" value={meta.notes} onChange={handleMetaChange('notes')} placeholder="Anything worth remembering" />
            </div>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-md bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {busy ? (
              <>
                <Loader2 size={15} className="animate-spin" />
                {mediaType === 'video' ? 'Uploading…' : 'Detecting… (loading the model can take a moment on first use)'}
              </>
            ) : mediaType === 'video' ? (
              <>
                <Video size={15} /> Upload &amp; process video
              </>
            ) : (
              <>
                <ImageIcon size={15} /> Run detection
              </>
            )}
          </button>
        </form>

        {/* How it works / limits */}
        <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
          <h3 className="text-sm font-semibold text-slate-700">How it works</h3>
          <ul className="space-y-2 text-sm text-slate-600">
            <li className="flex gap-2">
              <ImageIcon size={15} className="mt-0.5 shrink-0 text-slate-400" />
              <span>
                <strong>Images</strong> are processed immediately — you land on the result page
                with the annotated picture.
              </span>
            </li>
            <li className="flex gap-2">
              <Video size={15} className="mt-0.5 shrink-0 text-slate-400" />
              <span>
                <strong>MP4/WebM videos</strong> (max 5 minutes) run as a background job: frames are
                sampled at your interval, with live progress you can watch or refresh.
              </span>
            </li>
            <li className="flex gap-2">
              <AlertTriangle size={15} className="mt-0.5 shrink-0 text-slate-400" />
              <span>
                Results are <em>indications for inspection assistance</em> — confidence is the
                model&apos;s prediction certainty, not damage severity.
              </span>
            </li>
          </ul>
        </div>
      </div>
    </div>
  )
}

function Field({ label, value, onChange, placeholder, type = 'text', step }) {
  return (
    <label className="block text-xs font-medium text-slate-600">
      {label}
      <input
        type={type}
        step={step}
        value={value}
        onChange={onChange}
        placeholder={placeholder}
        className="mt-1 block w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm font-normal text-slate-700 placeholder-slate-400 focus:border-blue-500 focus:outline-none"
      />
    </label>
  )
}
