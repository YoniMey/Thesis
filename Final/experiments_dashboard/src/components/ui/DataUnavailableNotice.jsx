import { Database } from 'lucide-react'

export default function DataUnavailableNotice({ experiment }) {
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
      <div className="flex items-start gap-3">
        <Database className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
        <div>
          <p className="text-sm font-semibold text-amber-800">Data not available yet</p>
          <p className="mt-1 text-sm text-amber-700">
            Real results for {experiment} are not available in the synced experiment outputs yet.
          </p>
        </div>
      </div>
    </div>
  )
}
