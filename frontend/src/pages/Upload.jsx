import { Image as ImageIcon, Video, Construction } from 'lucide-react'

// Full upload flow is built in Phase 2 (image) and Phase 3 (video).
export default function Upload() {
  return (
    <div className="space-y-4">
      <h2 className="text-base font-semibold">Upload media</h2>
      <div className="grid gap-4 md:grid-cols-2">
        <Card
          icon={<ImageIcon size={20} />}
          title="Image"
          body="JPG / JPEG / PNG up to 15 MB. Runs YOLO detection and shows an annotated result."
        />
        <Card
          icon={<Video size={20} />}
          title="Video"
          body="MP4 up to 250 MB / 5 minutes. Frames are sampled every second and processed as a job."
        />
      </div>
      <p className="flex items-center gap-2 rounded-md bg-slate-100 p-3 text-sm text-slate-600">
        <Construction size={15} />
        Upload controls arrive with the image slice (Phase 2) — the backend contract is already
        specified in docs/API_CONTRACT.md.
      </p>
    </div>
  )
}

function Card({ icon, title, body }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-slate-700">
        {icon}
        {title}
      </div>
      <p className="text-sm text-slate-600">{body}</p>
    </div>
  )
}
