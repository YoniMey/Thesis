import { useState, useMemo } from 'react'
import {
  ComposedChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Legend,
} from 'recharts'
import { Trophy, Info, SlidersHorizontal } from 'lucide-react'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import RunPage from '@/components/templates/RunPage'
import ComparisonPage from '@/components/templates/ComparisonPage'
import { exp7Data } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import { cn } from '@/lib/utils'

// ─── helpers ────────────────────────────────────────────────────────────────

function fmt4(v) {
  if (v == null || isNaN(Number(v))) return '—'
  return Number(v).toFixed(4)
}

function fmt2(v) {
  if (v == null || isNaN(Number(v))) return '—'
  return Number(v).toFixed(2)
}

function fmtPct(v) {
  if (v == null || isNaN(Number(v))) return '—'
  return `${Number(v).toFixed(1)}%`
}

// Find the run with the best F1 Macro
function getBestRunIndex(runs) {
  if (!runs || runs.length === 0) return -1
  let bestIdx = 0
  let bestF1 = -Infinity
  runs.forEach((run, i) => {
    const f1 = run.globalMetrics?.f1Macro ?? -Infinity
    if (f1 > bestF1) {
      bestF1 = f1
      bestIdx = i
    }
  })
  return bestIdx
}

// ─── Overview tab ────────────────────────────────────────────────────────────

function OverviewTab() {
  const { runs } = exp7Data
  const bestIdx = getBestRunIndex(runs)

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-foreground">
          Experiment 7 — Confidence Threshold Effect
        </h1>
        <p className="text-sm text-muted-foreground mt-1 max-w-3xl">
          Determine the optimal confidence threshold — the minimum calibrated confidence score
          required to accept a prediction. Predictions below the threshold are forced to{' '}
          <span className="font-mono font-medium">VAGUE</span>. A higher threshold yields more
          conservative but potentially higher-precision predictions at the cost of coverage.
        </p>
      </div>

      {/* Setup */}
      <SectionCard title="Experiment Setup">
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 text-sm">
          {[
            ['Pipeline', 'Closure'],
            ['Batch Ordering', 'Difficulty (Exp 6)'],
            ['Conflict Resolver', 'ILP + Confidence (Exp 3)'],
            ['Confidence', 'ON (calibrated)'],
            ['Model', 'GPT OSS 120B'],
          ].map(([label, value]) => (
            <div key={label}>
              <p className="text-muted-foreground text-xs uppercase tracking-wide">{label}</p>
              <p className="font-medium text-foreground mt-0.5">{value}</p>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* Threshold explanations */}
      <SectionCard title="Thresholds Evaluated">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {exp7Data.thresholds.map((thr, i) => {
            const run = runs[i]
            const isBest = i === bestIdx
            return (
              <div
                key={thr}
                className={cn(
                  'rounded-lg border p-3 text-center text-sm',
                  isBest
                    ? 'border-green-400 bg-green-50'
                    : 'border-border bg-muted/30',
                )}
              >
                <div className="flex items-center justify-center gap-1 mb-1">
                  {isBest && <Trophy className="w-3.5 h-3.5 text-green-600" />}
                  <span
                    className={cn(
                      'font-bold text-base font-mono',
                      isBest ? 'text-green-700' : 'text-foreground',
                    )}
                  >
                    {thr.toFixed(1)}
                  </span>
                </div>
                <p className={cn('text-xs font-semibold', isBest ? 'text-green-700' : 'text-foreground')}>
                  F1: {fmt4(run?.globalMetrics?.f1Macro)}
                </p>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Forced: {fmtPct(run?.forcedVaguePercent)}
                </p>
              </div>
            )
          })}
        </div>
        <div className="mt-4 flex items-start gap-2">
          <Info className="w-4 h-4 text-blue-400 mt-0.5 shrink-0" />
          <p className="text-xs text-muted-foreground">
            At threshold 0.0, no predictions are forced to VAGUE — equivalent to no threshold.
            As the threshold rises, more low-confidence predictions are replaced, trading recall for
            precision. The optimal threshold balances these forces.
          </p>
        </div>
      </SectionCard>

      {/* Quick KPI summary for best threshold */}
      {bestIdx >= 0 && (
        <SectionCard title={`Best Threshold: ${exp7Data.thresholds[bestIdx].toFixed(1)}`}>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <KpiCard label="F1 Macro" value={fmt4(runs[bestIdx]?.globalMetrics?.f1Macro)} className="ring-2 ring-green-400" />
            <KpiCard label="Accuracy" value={fmt4(runs[bestIdx]?.globalMetrics?.accuracy)} />
            <KpiCard label="F1 Micro" value={fmt4(runs[bestIdx]?.globalMetrics?.f1Micro)} />
            <KpiCard label="Forced VAGUE" value={fmtPct(runs[bestIdx]?.forcedVaguePercent)} />
          </div>
        </SectionCard>
      )}
    </div>
  )
}

// ─── Threshold Runs tab ──────────────────────────────────────────────────────

function ThresholdRunsTab() {
  const { runs, thresholds } = exp7Data
  const bestIdx = getBestRunIndex(runs)

  const tableRows = runs.map((run, i) => ({
    threshold: thresholds[i],
    f1Macro: run.globalMetrics?.f1Macro,
    accuracy: run.globalMetrics?.accuracy,
    f1Micro: run.globalMetrics?.f1Micro,
    precisionMacro: run.globalMetrics?.precisionMacro,
    recallMacro: run.globalMetrics?.recallMacro,
    forcedVaguePercent: run.forcedVaguePercent,
    isBest: i === bestIdx,
  }))

  const chartData = tableRows.map((row) => ({
    threshold: row.threshold.toFixed(1),
    'F1 Macro': row.f1Macro,
    'Forced VAGUE %': row.forcedVaguePercent,
  }))

  const bestThreshold = thresholds[bestIdx]

  return (
    <div className="space-y-6">
      {/* Summary table */}
      <SectionCard title="All Threshold Runs">
        <div className="overflow-x-auto">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="border-b border-border">
                {[
                  'Threshold',
                  'F1 Macro',
                  'Accuracy',
                  'F1 Micro',
                  'Precision Macro',
                  'Recall Macro',
                  'Forced VAGUE %',
                ].map((col) => (
                  <th
                    key={col}
                    className="py-2 px-3 text-left font-semibold text-muted-foreground whitespace-nowrap"
                  >
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tableRows.map((row, i) => (
                <tr
                  key={row.threshold}
                  className={cn(
                    'border-b border-border/50',
                    row.isBest
                      ? 'bg-green-50'
                      : i % 2 === 0
                      ? 'bg-white'
                      : 'bg-muted/30',
                  )}
                >
                  <td className="py-2 px-3 font-mono font-bold text-sm">
                    <span className="inline-flex items-center gap-1.5">
                      {row.isBest && <Trophy className="w-3 h-3 text-green-600" />}
                      <span className={row.isBest ? 'text-green-700' : 'text-foreground'}>
                        {row.threshold.toFixed(1)}
                      </span>
                    </span>
                  </td>
                  <td
                    className={cn(
                      'py-2 px-3 tabular-nums font-semibold',
                      row.isBest ? 'text-green-700' : 'text-foreground',
                    )}
                  >
                    {fmt4(row.f1Macro)}
                  </td>
                  <td className="py-2 px-3 tabular-nums text-foreground">{fmt4(row.accuracy)}</td>
                  <td className="py-2 px-3 tabular-nums text-foreground">{fmt4(row.f1Micro)}</td>
                  <td className="py-2 px-3 tabular-nums text-foreground">{fmt4(row.precisionMacro)}</td>
                  <td className="py-2 px-3 tabular-nums text-foreground">{fmt4(row.recallMacro)}</td>
                  <td className="py-2 px-3 tabular-nums">
                    <span
                      className={cn(
                        'inline-block px-2 py-0.5 rounded-full text-xs font-medium',
                        row.forcedVaguePercent > 25
                          ? 'bg-red-100 text-red-700'
                          : row.forcedVaguePercent > 10
                          ? 'bg-amber-100 text-amber-700'
                          : 'bg-muted text-muted-foreground',
                      )}
                    >
                      {fmtPct(row.forcedVaguePercent)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      {/* Trend chart */}
      <SectionCard title="F1 Macro vs Forced VAGUE % Across Thresholds">
        <ResponsiveContainer width="100%" height={280}>
          <ComposedChart data={chartData} margin={{ top: 8, right: 32, left: 0, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis
              dataKey="threshold"
              label={{ value: 'Threshold', position: 'insideBottom', offset: -4, fontSize: 12 }}
              tick={{ fontSize: 11 }}
            />
            {/* Left Y — F1 */}
            <YAxis
              yAxisId="f1"
              orientation="left"
              domain={[0.60, 0.70]}
              tick={{ fontSize: 11 }}
              tickFormatter={(v) => v.toFixed(3)}
              label={{ value: 'F1 Macro', angle: -90, position: 'insideLeft', offset: 12, fontSize: 11 }}
            />
            {/* Right Y — Forced VAGUE % */}
            <YAxis
              yAxisId="vague"
              orientation="right"
              domain={[0, 45]}
              tick={{ fontSize: 11 }}
              tickFormatter={(v) => `${v}%`}
              label={{ value: 'Forced VAGUE %', angle: 90, position: 'insideRight', offset: 12, fontSize: 11 }}
            />
            <Tooltip
              contentStyle={{ fontSize: 12 }}
              formatter={(v, name) =>
                name === 'F1 Macro' ? [fmt4(v), name] : [`${fmt2(v)}%`, name]
              }
            />
            <Legend verticalAlign="top" />
            <ReferenceLine
              yAxisId="f1"
              x={bestThreshold?.toFixed(1)}
              stroke="#22c55e"
              strokeDasharray="4 4"
              label={{ value: 'Best', position: 'top', fontSize: 11, fill: '#22c55e' }}
            />
            <Line
              yAxisId="f1"
              type="monotone"
              dataKey="F1 Macro"
              stroke="#6366f1"
              strokeWidth={2.5}
              dot={{ r: 4, fill: '#6366f1' }}
              activeDot={{ r: 6 }}
            />
            <Line
              yAxisId="vague"
              type="monotone"
              dataKey="Forced VAGUE %"
              stroke="#ef4444"
              strokeWidth={2}
              strokeDasharray="5 4"
              dot={{ r: 3, fill: '#ef4444' }}
            />
          </ComposedChart>
        </ResponsiveContainer>
        <p className="text-xs text-muted-foreground mt-2">
          F1 Macro peaks around threshold 0.3 before degrading as too many predictions are forced
          to VAGUE. Forced VAGUE % increases monotonically with the threshold.
        </p>
      </SectionCard>
    </div>
  )
}

// ─── Comparison tab ──────────────────────────────────────────────────────────

function ComparisonTab() {
  const { runs, thresholds } = exp7Data
  const bestIdx = getBestRunIndex(runs)
  const bestThreshold = thresholds[bestIdx]

  const namedRuns = runs.map((run, i) => ({
    ...run,
    name: `thr=${thresholds[i].toFixed(1)}`,
    id: `thr=${thresholds[i].toFixed(1)}`,
  }))

  const winnerId = `thr=${bestThreshold?.toFixed(1)}`

  return (
    <ComparisonPage
      title="Threshold Sweep — All Runs Compared"
      description="Each run uses the same pipeline configuration with only the confidence threshold changed. Lower threshold = more predictions accepted; higher threshold = more forced to VAGUE."
      runs={namedRuns}
      metricKeys={[
        { key: 'globalMetrics.f1Macro',       label: 'F1 Macro' },
        { key: 'globalMetrics.accuracy',      label: 'Accuracy' },
        { key: 'globalMetrics.f1Micro',       label: 'F1 Micro' },
        { key: 'forcedVaguePercent',          label: 'Forced VAGUE %' },
        { key: 'globalMetrics.precisionMacro', label: 'Precision Macro' },
        { key: 'globalMetrics.recallMacro',   label: 'Recall Macro' },
      ]}
      winner={winnerId}
      decisionNote={`Threshold 0.3 achieves the best F1 Macro (${fmt4(runs[bestIdx]?.globalMetrics?.f1Macro)}) while forcing only ${fmtPct(runs[bestIdx]?.forcedVaguePercent)} of predictions to VAGUE. Below 0.3 the threshold is too permissive and low-confidence errors reduce precision; above 0.3 excessive VAGUE forcing hurts recall. Threshold 0.3 is selected as the default for all downstream experiments.`}
    />
  )
}

// ─── Individual threshold run tab ───────────────────────────────────────────

function SingleThresholdTab({ runIndex }) {
  const { runs, thresholds } = exp7Data
  const run = runs[runIndex]
  const thr = thresholds[runIndex]
  const bestIdx = getBestRunIndex(runs)
  const isBest = runIndex === bestIdx

  if (!run) return <p className="text-sm text-muted-foreground">No data.</p>

  return (
    <RunPage
      run={run}
      title={`Threshold ${thr.toFixed(1)}${isBest ? ' — Best' : ''}`}
      extraMetadata={[
        { label: 'Threshold', value: thr.toFixed(1) },
        { label: 'Forced VAGUE', value: fmtPct(run.forcedVaguePercent) },
        ...(isBest ? [{ label: 'Status', value: 'Selected' }] : []),
      ]}
    >
      <SectionCard title="Threshold Stats">
        <div className="grid grid-cols-2 gap-4">
          <div
            className={cn(
              'rounded-lg border p-4 text-center',
              isBest ? 'border-green-300 bg-green-50' : 'border-border bg-muted/30',
            )}
          >
            <div className="flex items-center justify-center gap-1.5 mb-1">
              <SlidersHorizontal className="w-4 h-4 text-muted-foreground" />
              <p className="text-xs text-muted-foreground">Confidence Threshold</p>
            </div>
            <p
              className={cn(
                'text-3xl font-bold font-mono',
                isBest ? 'text-green-700' : 'text-foreground',
              )}
            >
              {thr.toFixed(1)}
            </p>
            {isBest && (
              <span className="inline-flex items-center gap-1 text-xs text-green-600 mt-1">
                <Trophy className="w-3 h-3" /> Best
              </span>
            )}
          </div>
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-center">
            <p className="text-xs text-muted-foreground mb-1">Forced VAGUE</p>
            <p className="text-3xl font-bold font-mono text-amber-700">
              {fmtPct(run.forcedVaguePercent)}
            </p>
            <p className="text-xs text-muted-foreground mt-1">of predictions</p>
          </div>
        </div>
      </SectionCard>
    </RunPage>
  )
}

// ─── Main page ───────────────────────────────────────────────────────────────

const BASE_TABS = [
  { id: 'overview',   label: 'Overview' },
  { id: 'runs',       label: 'Threshold Runs' },
  { id: 'comparison', label: 'Comparison' },
]

const THRESHOLD_TABS = (exp7Data?.thresholds ?? []).map((t, i) => ({
  id: `thr-${i}`,
  label: `thr=${t.toFixed(1)}`,
}))

const ALL_TABS = [...BASE_TABS, ...THRESHOLD_TABS]

export default function Exp7Page() {
  const [activeTab, setActiveTab] = useState('overview')

  if (!exp7Data || !Array.isArray(exp7Data.runs) || exp7Data.runs.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 7" />
  }

  const thrIndex = useMemo(() => {
    if (!activeTab.startsWith('thr-')) return -1
    return parseInt(activeTab.replace('thr-', ''), 10)
  }, [activeTab])

  return (
    <div className="space-y-4">
      <TabBar tabs={ALL_TABS} activeTab={activeTab} onTabChange={setActiveTab} />

      {activeTab === 'overview'   && <OverviewTab />}
      {activeTab === 'runs'       && <ThresholdRunsTab />}
      {activeTab === 'comparison' && <ComparisonTab />}
      {thrIndex >= 0              && <SingleThresholdTab runIndex={thrIndex} />}
    </div>
  )
}
