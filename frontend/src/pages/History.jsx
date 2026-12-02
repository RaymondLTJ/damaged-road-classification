import { Construction } from 'lucide-react'

// History list, filters, and CSV export are built in Phase 4.
export default function History() {
  return (
    <div className="space-y-3">
      <h2 className="text-base font-semibold">History</h2>
      <p className="flex items-center gap-2 rounded-md bg-slate-100 p-3 text-sm text-slate-600">
        <Construction size={15} />
        Filters, detail navigation, and CSV export arrive in Phase 4 — data model and API are
        already defined in docs/DATA_MODEL.md and docs/API_CONTRACT.md.
      </p>
    </div>
  )
}
