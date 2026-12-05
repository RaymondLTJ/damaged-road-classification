import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { mediaUrl } from '../api/client'

const CLASS_COLORS = { crack: '#f59e0b', pothole: '#f43f5e' }

// Matches the backend VIDEO_MAX_SIDE default. Used only to reconstruct the
// processed size for video jobs recorded before frame_width/frame_height
// existed; new jobs carry the exact values.
const LEGACY_MAX_SIDE = 1280

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value))
}

/**
 * <video> with a canvas overlay that draws the detections stored for each
 * sampled frame, synced to the playhead.
 *
 * The backend precomputes boxes on sampled frames (every `samplingInterval`
 * seconds), not on every frame. The overlay shows the most recent sample for
 * its sampling window; it never runs inference in the browser and it is not
 * per-frame tracking.
 */
export default function VideoOverlay({
  src,
  detections,
  frameWidth,
  frameHeight,
  samplingInterval,
  videoRef,
}) {
  const canvasRef = useRef(null)
  const wrapperRef = useRef(null)
  const [legacyDims, setLegacyDims] = useState(null)
  const [nativeDims, setNativeDims] = useState(null)
  const [playError, setPlayError] = useState(false)

  // Group boxes by the sampled frame they belong to, in time order.
  const samples = useMemo(() => {
    const byTime = new Map()
    for (const detection of detections) {
      if (detection.timestamp_seconds == null) continue
      const key = Math.round(detection.timestamp_seconds * 1000) / 1000
      if (!byTime.has(key)) byTime.set(key, [])
      byTime.get(key).push(detection)
    }
    return [...byTime.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([time, boxes]) => ({ time, boxes }))
  }, [detections])

  const windowSeconds = clamp(Number(samplingInterval) || 1, 0.1, 10)

  const dims = useMemo(() => {
    if (frameWidth && frameHeight) return { width: frameWidth, height: frameHeight }
    if (legacyDims) return legacyDims
    if (nativeDims && Math.max(nativeDims.width, nativeDims.height) <= LEGACY_MAX_SIDE) {
      return nativeDims
    }
    return null
  }, [frameWidth, frameHeight, legacyDims, nativeDims])

  // Read the video's intrinsic size (needed to decide whether a resize
  // happened for legacy jobs that predate frame_width/frame_height).
  useEffect(() => {
    const video = videoRef.current
    if (!video) return undefined
    const onMetadata = () => {
      if (video.videoWidth && video.videoHeight) {
        setNativeDims({ width: video.videoWidth, height: video.videoHeight })
      }
    }
    if (video.readyState >= 1) onMetadata()
    video.addEventListener('loadedmetadata', onMetadata)
    return () => video.removeEventListener('loadedmetadata', onMetadata)
  }, [videoRef])

  // Legacy jobs: the saved snapshot has exactly the processed frame size.
  useEffect(() => {
    if (frameWidth && frameHeight) return undefined
    const snapshot = detections.find((detection) => detection.snapshot_path)
    if (!snapshot) return undefined
    const image = new Image()
    image.onload = () => {
      setLegacyDims({ width: image.naturalWidth, height: image.naturalHeight })
    }
    image.src = mediaUrl('/media/' + snapshot.snapshot_path)
    return () => {
      image.onload = null
    }
  }, [detections, frameWidth, frameHeight])

  const draw = useCallback(() => {
    const canvas = canvasRef.current
    const video = videoRef.current
    if (!canvas || !video || !dims) return

    const cssWidth = canvas.clientWidth
    const cssHeight = canvas.clientHeight
    if (!cssWidth || !cssHeight) return

    const ratio = window.devicePixelRatio || 1
    const pixelWidth = Math.round(cssWidth * ratio)
    const pixelHeight = Math.round(cssHeight * ratio)
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth
      canvas.height = pixelHeight
    }

    const ctx = canvas.getContext('2d')
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    ctx.clearRect(0, 0, cssWidth, cssHeight)

    const now = video.currentTime
    let active = null
    for (const sample of samples) {
      if (sample.time <= now + 0.02) active = sample
      else break
    }
    // Only keep a sample on screen for its sampling window, so an old box is
    // not shown minutes later on a frame where nothing was detected.
    if (!active || now - active.time > windowSeconds + 0.05) return

    const scaleX = cssWidth / dims.width
    const scaleY = cssHeight / dims.height

    ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif'
    ctx.textBaseline = 'middle'

    for (const detection of active.boxes) {
      const { x1, y1, x2, y2 } = detection.bbox
      const left = clamp(x1 * scaleX, 0, cssWidth)
      const top = clamp(y1 * scaleY, 0, cssHeight)
      const right = clamp(x2 * scaleX, 0, cssWidth)
      const bottom = clamp(y2 * scaleY, 0, cssHeight)
      const color = CLASS_COLORS[detection.class_label] || '#38bdf8'

      ctx.lineWidth = 2.5
      ctx.strokeStyle = color
      ctx.strokeRect(left, top, Math.max(1, right - left), Math.max(1, bottom - top))

      const label = `${detection.class_label} ${(detection.confidence_score * 100).toFixed(0)}%`
      const labelWidth = ctx.measureText(label).width + 10
      const labelHeight = 18
      const labelTop = top - labelHeight >= 0 ? top - labelHeight : top
      ctx.fillStyle = color
      ctx.fillRect(left, labelTop, labelWidth, labelHeight)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(label, left + 5, labelTop + labelHeight / 2)
    }
  }, [dims, samples, windowSeconds, videoRef])

  useEffect(() => {
    const video = videoRef.current
    if (!video) return undefined

    let frame = 0
    const loop = () => {
      draw()
      frame = requestAnimationFrame(loop)
    }
    const start = () => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(loop)
    }
    const stop = () => {
      cancelAnimationFrame(frame)
      frame = 0
      draw()
    }

    // A container/codec the browser cannot decode (e.g. MPEG-4 Part 2 in an
    // .mp4) is otherwise a silent black player. Say so, and keep the table.
    const onError = () => setPlayError(true)
    const onMetadata = () => {
      setPlayError(false)
      draw()
    }
    if (video.error) setPlayError(true)

    video.addEventListener('play', start)
    video.addEventListener('pause', stop)
    video.addEventListener('seeked', draw)
    video.addEventListener('timeupdate', draw)
    video.addEventListener('loadedmetadata', onMetadata)
    video.addEventListener('loadeddata', draw)
    video.addEventListener('error', onError)

    const observer = new ResizeObserver(draw)
    if (wrapperRef.current) observer.observe(wrapperRef.current)
    draw()

    return () => {
      cancelAnimationFrame(frame)
      video.removeEventListener('play', start)
      video.removeEventListener('pause', stop)
      video.removeEventListener('seeked', draw)
      video.removeEventListener('timeupdate', draw)
      video.removeEventListener('loadedmetadata', onMetadata)
      video.removeEventListener('loadeddata', draw)
      video.removeEventListener('error', onError)
      observer.disconnect()
    }
  }, [draw, videoRef])

  return (
    <div>
      <div ref={wrapperRef} className="relative w-full">
        <video
          ref={videoRef}
          src={src}
          controls
          playsInline
          preload="metadata"
          className="w-full rounded-md border border-slate-100 bg-black"
        />
        {/* pointer-events-none keeps the native video controls usable. */}
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full"
        />
      </div>
      {playError ? (
        <p className="mt-2 flex items-start gap-1.5 text-[11px] text-amber-700">
          <AlertTriangle size={13} className="mt-0.5 shrink-0" />
          This browser cannot play this file&apos;s video codec. The detection table and saved
          snapshots below are still available; re-export the video as H.264 MP4 or VP9 WebM to
          watch it here.
        </p>
      ) : (
        detections.length > 0 && (
          <p
            className={`mt-2 text-[11px] ${
              dims ? 'text-slate-400' : 'text-amber-700'
            }`}
          >
            {dims
              ? `Boxes update once per sampled frame (every ${windowSeconds}s of playback). They are model detections, not per-frame tracking.`
              : 'Playback overlay unavailable for this job: the processed frame size was not recorded. Re-process the video to enable it.'}
          </p>
        )
      )}
    </div>
  )
}
