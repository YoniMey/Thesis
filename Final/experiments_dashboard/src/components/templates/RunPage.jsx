import { useState, useMemo } from 'react'
import { useNavigate, useLocation } from 'react-router-dom'
import {
  FileText,
  Clock,
  Cpu,
  ArrowUpDown,
  Hash,
  Layers,
  ExternalLink,
} from 'lucide-react'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import ConfusionMatrix from '@/components/ui/ConfusionMatrix'
import PerClassMetricsTable from '@/components/ui/PerClassMetricsTable'
import ConfidenceChart from '@/components/charts/ConfidenceChart'
import DocumentPerformanceChart from '@/components/charts/DocumentPerformanceChart'
import { cn } from '@/lib/utils'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'

// ─── helpers ────────────────────────────────────────────────────────────────

function formatDuration(seconds) {
  if (seconds == null) return '—'
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  if (h > 0) return `${h}h ${m}m`
  return `${m}m ${Math.round(seconds % 60)}s`
}

function fmt4(v) {
  if (v == null || isNaN(v)) return '—'
  return Number(v).toFixed(4)
}

function fmtInt(v) {
  if (v == null) return '—'
  return Number(v).toLocaleString()
}

// Sortable document table
const DOC_COLS = [
  { key: 'name',         label: 'Document' },
  { key: 'accuracy',     label: 'Accuracy' },
  { key: 'f1Macro',      label: 'F1 Macro' },
  { key: 'f1Micro',      label: 'F1 Micro' },
  { key: 'pairsCorrect', label: 'Correct' },
  { key: 'pairsWrong',   label: 'Wrong' },
]

function DocumentTable({ documents, variant, detailFile, runIndex }) {
  const [sortKey, setSortKey] = useState('f1Macro')
  const [sortDir, setSortDir] = useState('desc')
  const navigate = useNavigate()
  const location = useLocation()

  if (!documents || documents.length === 0) {
    return <p className="text-sm text-muted-foreground">No document data.</p>
  }

  // Resolve documents with variant metrics applied
  const resolvedDocs = useMemo(() =>
    documents.map((doc) => {
      const m = getMetrics(doc, variant)
      return {
        ...doc,
        accuracy: m.accuracy ?? doc.accuracy,
        f1Macro: m.f1Macro ?? doc.f1Macro,
        f1Micro: m.f1Micro ?? doc.f1Micro,
      }
    }),
    [documents, variant],
  )

  function handleSort(key) {
    if (sortKey === key) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    } else {
      setSortKey(key)
      setSortDir('desc')
    }
  }

  const sorted = [...resolvedDocs].sort((a, b) => {
    const av = a[sortKey]
    const bv = b[sortKey]
    if (av == null) return 1
    if (bv == null) return -1
    const cmp = typeof av === 'string' ? av.localeCompare(bv) : av - bv
    return sortDir === 'asc' ? cmp : -cmp
  })

  function f1Color(v) {
    if (v > 0.7) return 'text-green-600'
    if (v > 0.5) return 'text-amber-600'
    return 'text-red-600'
  }

  const canNavigate = !!detailFile

  function handleRowClick(doc) {
    if (!canNavigate) return
    // Build deep-dive URL from current location: /<section>/<exp>/doc/<docName>?run=<idx>&detail=<file>
    const base = location.pathname.replace(/\/$/, '')
    navigate(`${base}/doc/${encodeURIComponent(doc.name)}?run=${runIndex ?? 0}&detail=${encodeURIComponent(detailFile)}`)
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs border-collapse">
        <thead>
          <tr className="border-b border-border">
            {DOC_COLS.map((col) => (
              <th
                key={col.key}
                className="py-2 px-3 text-left font-semibold text-muted-foreground cursor-pointer select-none hover:text-foreground"
                onClick={() => handleSort(col.key)}
              >
                <span className="inline-flex items-center gap-1">
                  {col.label}
                  <ArrowUpDown className="w-3 h-3 opacity-40" />
                </span>
              </th>
            ))}
            {canNavigate && <th className="py-2 px-3 w-8" />}
          </tr>
        </thead>
        <tbody>
          {sorted.map((doc, i) => (
            <tr
              key={doc.name ?? i}
              onClick={() => handleRowClick(doc)}
              className={cn(
                'border-b border-border/50',
                i % 2 === 0 ? 'bg-white' : 'bg-muted/30',
                canNavigate && 'cursor-pointer hover:bg-primary/5',
              )}
            >
              <td className="py-1.5 px-3 font-medium text-foreground max-w-[200px] truncate">
                {doc.name}
              </td>
              <td className="py-1.5 px-3 tabular-nums text-foreground">
                {fmt4(doc.accuracy)}
              </td>
              <td className={cn('py-1.5 px-3 tabular-nums font-semibold', f1Color(doc.f1Macro))}>
                {fmt4(doc.f1Macro)}
              </td>
              <td className={cn('py-1.5 px-3 tabular-nums font-semibold', f1Color(doc.f1Micro))}>
                {fmt4(doc.f1Micro)}
              </td>
              <td className="py-1.5 px-3 tabular-nums text-green-700">
                {fmtInt(doc.pairsCorrect)}
              </td>
              <td className="py-1.5 px-3 tabular-nums text-red-600">
                {fmtInt(doc.pairsWrong)}
              </td>
              {canNavigate && (
                <td className="py-1.5 px-1">
                  <ExternalLink className="w-3 h-3 text-muted-foreground" />
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ─── RunPage ────────────────────────────────────────────────────────────────

/**
 * RunPage — reusable template for individual experiment run pages.
 *
 * Props:
 *   run           - experiment run data object
 *   title         - page heading string
 *   extraMetadata - optional array of { label, value } for additional badges
 *   children      - optional extra content appended at the bottom
 */
export default function RunPage({ run, title, extraMetadata, runIndex, children }) {
  const { variant } = useMetricsVariant()

  if (!run) {
    return (
      <div className="text-muted-foreground text-sm p-8 text-center">
        No run data provided.
      </div>
    )
  }

  const meta = run.metadata ?? {}
  const rawGm = run.globalMetrics ?? {}
  const gm = getMetrics(rawGm, variant)
  const docs = run.documents ?? []
  const conf = run.confidence ?? {}

  // Pre-resolve per-document metrics for the current variant so charts and
  // table both reflect the include/exclude-UNKNOWN toggle consistently.
  const resolvedDocs = useMemo(
    () => docs.map((doc) => {
      const m = getMetrics(doc, variant)
      return {
        ...doc,
        accuracy: m.accuracy ?? doc.accuracy,
        f1Macro: m.f1Macro ?? doc.f1Macro,
        f1Micro: m.f1Micro ?? doc.f1Micro,
      }
    }),
    [docs, variant],
  )

  // ── metadata badges ──────────────────────────────────────────────────────
  const badges = [
    meta.model   && { label: 'Model',   value: meta.model },
    meta.dataset && { label: 'Dataset', value: meta.dataset },
    meta.split   && { label: 'Split',   value: meta.split },
    meta.mode    && { label: 'Mode',    value: meta.mode },
    ...(extraMetadata ?? []),
  ].filter(Boolean)

  // ── metadata KPIs ────────────────────────────────────────────────────────
  const metaKpis = [
    { label: 'Total Docs',  value: fmtInt(meta.totalDocs ?? docs.length), icon: FileText },
    { label: 'Time',        value: formatDuration(meta.durationSeconds), icon: Clock },
    { label: 'LLM Calls',   value: fmtInt(meta.llmCalls), icon: Cpu },
    { label: 'Tokens In',   value: fmtInt(meta.tokensIn), icon: Hash },
    { label: 'Tokens Out',  value: fmtInt(meta.tokensOut), icon: Hash },
    { label: 'Total Pairs', value: fmtInt(meta.totalPairs ?? gm.totalPairs), icon: Layers },
  ]

  // ── performance KPIs ─────────────────────────────────────────────────────
  const perfKpis = [
    { label: 'Accuracy',         value: fmt4(gm.accuracy) },
    { label: 'Precision Macro',  value: fmt4(gm.precisionMacro) },
    { label: 'Precision Micro',  value: fmt4(gm.precisionMicro) },
    { label: 'Recall Macro',     value: fmt4(gm.recallMacro) },
    { label: 'Recall Micro',     value: fmt4(gm.recallMicro) },
    { label: 'F1 Macro',         value: fmt4(gm.f1Macro) },
    { label: 'F1 Micro',         value: fmt4(gm.f1Micro) },
  ]

  return (
    <div className="space-y-6">
      {/* ── Header ── */}
      <div>
        <h1 className="text-xl font-bold text-foreground">{title ?? 'Experiment Run'}</h1>
        {badges.length > 0 && (
          <div className="flex flex-wrap gap-2 mt-2">
            {badges.map(({ label, value }) => (
              <span
                key={label}
                className="inline-flex items-center gap-1 text-xs bg-muted border border-border rounded-full px-2.5 py-0.5"
              >
                <span className="text-muted-foreground">{label}:</span>
                <span className="font-medium text-foreground">{value}</span>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* ── Metadata KPIs ── */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {metaKpis.map((kpi) => (
          <KpiCard key={kpi.label} label={kpi.label} value={kpi.value} icon={kpi.icon} />
        ))}
      </div>

      {/* ── Performance KPIs ── */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
        {perfKpis.map((kpi) => (
          <KpiCard key={kpi.label} label={kpi.label} value={kpi.value} />
        ))}
      </div>

      {/* ── Document performance chart ── */}
      <SectionCard title="Document Performance">
        <DocumentPerformanceChart documents={resolvedDocs} metric="f1Macro" />
      </SectionCard>

      {/* ── Per-class metrics + Confusion matrix ── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <SectionCard title="Per-Class Metrics">
          <PerClassMetricsTable metrics={gm.perClassMetrics} />
        </SectionCard>
        <SectionCard title="Confusion Matrix">
          <ConfusionMatrix
            matrix={gm.confusionMatrix}
            labels={gm.confusionLabels}
          />
        </SectionCard>
      </div>

      {/* ── Calibration charts ── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <SectionCard title="Raw Confidence Calibration">
          <ConfidenceChart
            bins={conf.raw?.bins}
            ece={conf.raw?.ece}
          />
        </SectionCard>
        <SectionCard title="Calibrated Confidence">
          <ConfidenceChart
            bins={conf.calibrated?.bins}
            ece={conf.calibrated?.ece}
          />
        </SectionCard>
      </div>

      {/* ── Document table ── */}
      <SectionCard title="Per-Document Results">
        <DocumentTable
          documents={resolvedDocs}
          variant={variant}
          detailFile={run.detailFile}
          runIndex={runIndex}
        />
      </SectionCard>

      {/* ── Slot for additional content ── */}
      {children}
    </div>
  )
}
