import { cn } from '@/lib/utils'
import SectionCard from '@/components/ui/SectionCard'
import ComparisonBarChart from '@/components/charts/ComparisonBarChart'
import { Trophy, Info } from 'lucide-react'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'

// ─── helpers ────────────────────────────────────────────────────────────────

/**
 * Safely read a dotted path from an object, e.g. 'globalMetrics.f1Macro'.
 * When the path starts with 'globalMetrics.', apply variant resolution first.
 */
function getNestedValue(obj, path, variant) {
  if (!obj || !path) return undefined
  // Apply variant resolution for globalMetrics paths
  if (variant && path.startsWith('globalMetrics.')) {
    const gm = getMetrics(obj.globalMetrics ?? {}, variant)
    const rest = path.slice('globalMetrics.'.length)
    return rest.split('.').reduce((acc, key) => (acc != null ? acc[key] : undefined), gm)
  }
  return path.split('.').reduce((acc, key) => (acc != null ? acc[key] : undefined), obj)
}

function fmt4(v) {
  if (v == null || isNaN(Number(v))) return '—'
  return Number(v).toFixed(4)
}

/**
 * For a given metric column, label each run's value as 'best' / 'second' / 'worst'.
 * - `direction` is 'higher' (default) or 'lower'.
 * - Ties share the same rank label.
 * - Returns null for a position when the value is missing or when fewer than 2
 *   distinct numeric values exist in the column (nothing meaningful to rank).
 */
function rankValues(values, direction = 'higher') {
  const numeric = values.map((v) =>
    v == null || isNaN(Number(v)) ? null : Number(v),
  )
  const unique = [...new Set(numeric.filter((v) => v !== null))]
  if (unique.length < 2) return numeric.map(() => null)
  unique.sort((a, b) => (direction === 'lower' ? a - b : b - a))
  const best = unique[0]
  const second = unique.length >= 3 ? unique[1] : null
  const worst = unique[unique.length - 1]
  return numeric.map((v) => {
    if (v === null) return null
    if (v === best) return 'best'
    if (v === worst) return 'worst'
    if (second !== null && v === second) return 'second'
    return null
  })
}

const RANK_CELL_CLASS = {
  best: 'bg-green-100 text-green-900 font-semibold',
  second: 'bg-yellow-100 text-yellow-900 font-semibold',
  worst: 'bg-red-100 text-red-900',
}

// ─── ComparisonPage ─────────────────────────────────────────────────────────

/**
 * ComparisonPage — reusable template for multi-run comparison pages.
 *
 * Props:
 *   title       - page heading
 *   description - optional sub-heading / summary paragraph
 *   runs        - Array of run objects (each has a unique `id` or `name` field)
 *   metricKeys  - Array of { key, label } — dotted key paths into a run object
 *   winner      - id/name of the winning run (optional)
 *   decisionNote - string explaining the selection decision (optional)
 *   children    - additional content appended at the bottom
 */
export default function ComparisonPage({
  title,
  description,
  runs,
  metricKeys,
  chartMetricKeys,
  winner,
  decisionNote,
  children,
}) {
  const { variant } = useMetricsVariant()
  const safeRuns = runs ?? []
  const safeMetrics = metricKeys ?? [{ key: 'globalMetrics.f1Macro', label: 'F1 Macro' }]
  // Chart-only subset: if omitted, fall back to the full table metric set
  const chartMetrics = chartMetricKeys ?? safeMetrics

  // Build bar chart data: one entry per run, with all chart metric values
  const chartData = safeRuns.map((run) => {
    const row = { name: run.name ?? run.id ?? 'Run' }
    chartMetrics.forEach(({ key, label }) => {
      row[label] = getNestedValue(run, key, variant) ?? 0
    })
    return row
  })

  // Assign a color palette to bars
  const PALETTE = [
    '#6366f1', '#22c55e', '#f59e0b', '#ef4444',
    '#0ea5e9', '#a855f7', '#ec4899', '#14b8a6',
  ]
  const bars = chartMetrics.map(({ label }, i) => ({
    dataKey: label,
    name: label,
    color: PALETTE[i % PALETTE.length],
  }))

  // Per-metric rank labels (best/second/worst) across runs — one array per metric key.
  const rankByMetric = {}
  safeMetrics.forEach(({ key, direction }) => {
    const values = safeRuns.map((run) => getNestedValue(run, key, variant))
    rankByMetric[key] = rankValues(values, direction ?? 'higher')
  })

  const winnerRun = winner
    ? safeRuns.find((r) => (r.id ?? r.name) === winner)
    : null

  return (
    <div className="space-y-6">
      {/* ── Header ── */}
      <div>
        <h1 className="text-xl font-bold text-foreground">{title ?? 'Comparison'}</h1>
        {description && (
          <p className="text-sm text-muted-foreground mt-1 max-w-3xl">{description}</p>
        )}
      </div>

      {/* ── Comparison table ── */}
      <SectionCard title="Metric Comparison">
        {safeRuns.length === 0 ? (
          <p className="text-sm text-muted-foreground">No runs to compare.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-border">
                  <th className="text-left py-2 px-3 font-semibold text-muted-foreground">Run</th>
                  {safeMetrics.map(({ label }) => (
                    <th key={label} className="text-right py-2 px-3 font-semibold text-muted-foreground">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {safeRuns.map((run, i) => {
                  const runId = run.id ?? run.name ?? `run-${i}`
                  const isWinner = winner && runId === winner
                  return (
                    <tr
                      key={runId}
                      className={cn(
                        'border-b border-border/50',
                        isWinner
                          ? 'bg-green-50'
                          : i % 2 === 0
                          ? 'bg-white'
                          : 'bg-muted/30',
                      )}
                    >
                      <td className={cn('py-1.5 px-3 font-medium', isWinner && 'text-green-700')}>
                        <span className="inline-flex items-center gap-1.5">
                          {isWinner && <Trophy className="w-3 h-3 text-green-600" />}
                          {run.name ?? run.id ?? runId}
                        </span>
                      </td>
                      {safeMetrics.map(({ key, label }) => {
                        const val = getNestedValue(run, key, variant)
                        const rank = rankByMetric[key]?.[i] ?? null
                        const rankClass = rank ? RANK_CELL_CLASS[rank] : null
                        return (
                          <td
                            key={label}
                            className={cn(
                              'py-1.5 px-3 text-right tabular-nums',
                              rankClass
                                ? rankClass
                                : isWinner
                                ? 'text-green-700 font-semibold'
                                : 'text-foreground',
                            )}
                          >
                            {fmt4(val)}
                          </td>
                        )
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>

      {/* ── Bar chart ── */}
      <SectionCard title="Visual Comparison">
        <ComparisonBarChart
          data={chartData}
          bars={bars}
          xKey="name"
        />
      </SectionCard>

      {/* ── Winner box ── */}
      {winnerRun && (
        <div className="border-2 border-green-500 bg-green-50 rounded-lg p-4 flex items-start gap-3">
          <Trophy className="w-5 h-5 text-green-600 mt-0.5 shrink-0" />
          <div>
            <p className="text-sm font-bold text-green-800">
              Selected: {winnerRun.name ?? winnerRun.id}
            </p>
            {safeMetrics.slice(0, 3).map(({ key, label }) => {
              const val = getNestedValue(winnerRun, key, variant)
              return val != null ? (
                <p key={label} className="text-xs text-green-700 mt-0.5">
                  {label}: <span className="font-mono font-semibold">{fmt4(val)}</span>
                </p>
              ) : null
            })}
          </div>
        </div>
      )}

      {/* ── Decision note ── */}
      {decisionNote && (
        <div className="border border-border rounded-lg bg-muted/40 p-4 flex items-start gap-3">
          <Info className="w-4 h-4 text-muted-foreground mt-0.5 shrink-0" />
          <p className="text-sm text-muted-foreground">{decisionNote}</p>
        </div>
      )}

      {/* ── Slot for additional content ── */}
      {children}
    </div>
  )
}
