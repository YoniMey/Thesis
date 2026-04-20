import { useState, useMemo } from 'react'
import { exp4Runs } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import RunPage from '@/components/templates/RunPage'
import ComparisonPage from '@/components/templates/ComparisonPage'
import { cn } from '@/lib/utils'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'run', label: 'Runs' },
  { id: 'comparison', label: 'Comparison' },
]

function getRunFolder(run) {
  const sp = run.sourcePath || run.detailFile || ''
  const parts = sp.split(/[\\/]/).filter(Boolean)
  return parts.length >= 2 ? parts[parts.length - 2] : ''
}

function humanizeFolder(folder) {
  return folder.replace(/[_-]+/g, ' ').trim()
}

function buildRunLabel(run, idx) {
  const folder = humanizeFolder(getRunFolder(run))
  const variant = run.variant === 'post-hoc' ? 'post-hoc' : 'raw'
  const base = folder || `run ${idx + 1}`
  return `${base} ${variant}`
}

function buildRunLabels(runs) {
  const labels = runs.map(buildRunLabel)
  const counts = labels.reduce((acc, l) => ({ ...acc, [l]: (acc[l] || 0) + 1 }), {})
  const seen = {}
  return labels.map((l) => {
    if (counts[l] === 1) return l
    seen[l] = (seen[l] || 0) + 1
    return `${l} #${seen[l]}`
  })
}

function ConflictStats({ run }) {
  return (
    <SectionCard title="Conflict Resolution Stats">
      <div className="grid grid-cols-2 gap-4">
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-center">
          <div className="text-2xl font-bold text-amber-700">{run.contradictions ?? '—'}</div>
          <div className="text-xs text-amber-600 mt-1">Contradictions Detected</div>
        </div>
        <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 text-center">
          <div className="text-2xl font-bold text-blue-700">{run.changedRelations ?? 'N/A'}</div>
          <div className="text-xs text-blue-600 mt-1">Relations Changed</div>
        </div>
      </div>
    </SectionCard>
  )
}

export default function Exp4Page() {
  const [tab, setTab] = useState('overview')
  const [runIdx, setRunIdx] = useState(0)

  if (!Array.isArray(exp4Runs) || exp4Runs.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 4" />
  }

  const runLabels = useMemo(() => buildRunLabels(exp4Runs), [])
  const tabs = TABS

  const { variant } = useMetricsVariant()

  const summaryRows = useMemo(() => exp4Runs.map((r, i) => {
    const gm = getMetrics(r.globalMetrics, variant)
    return {
      label: runLabels[i],
      model: r.model,
      variant: r.variant,
      dataset: r.dataset,
      f1Macro: gm.f1Macro,
      accuracy: gm.accuracy,
      contradictions: r.contradictions,
      changed: r.changedRelations,
    }
  }), [variant])

  if (tab === 'overview') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={tabs} activeTab={tab} onTabChange={setTab} />
        <div>
          <h1 className="text-xl font-bold text-foreground">Experiment 4 — Baseline: Pairs Classification</h1>
          <p className="text-sm text-muted-foreground mt-1">Direct pairwise LLM classification baseline — no closure, no iterative inference.</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <SectionCard title="4a — Raw Pairs Prediction">
            <p className="text-sm text-muted-foreground">Run pairs classification with apply_closure=False. Each entity pair is classified independently by the LLM. Post-hoc contradiction count measured but not resolved.</p>
          </SectionCard>
          <SectionCard title="4b — Pairs + Post-hoc Conflict Resolution">
            <p className="text-sm text-muted-foreground">Take the raw pairs results and apply closure + conflict resolution (best from Exp 3) on the complete prediction set. Measures how many contradictions are detected and resolved.</p>
          </SectionCard>
        </div>

        <SectionCard title="Summary">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left">
                  <th className="py-2 px-3 font-medium">Run</th>
                  <th className="py-2 px-3 font-medium">Model</th>
                  <th className="py-2 px-3 font-medium">Variant</th>
                  <th className="py-2 px-3 font-medium text-right">F1 Macro</th>
                  <th className="py-2 px-3 font-medium text-right">Accuracy</th>
                  <th className="py-2 px-3 font-medium text-right">Contradictions</th>
                  <th className="py-2 px-3 font-medium text-right">Changed</th>
                </tr>
              </thead>
              <tbody>
                {summaryRows.map((r, i) => (
                  <tr key={i} className="border-b hover:bg-muted/50">
                    <td className="py-2 px-3">{r.label}</td>
                    <td className="py-2 px-3 text-muted-foreground">{r.model}</td>
                    <td className="py-2 px-3">
                      <span className={cn('px-2 py-0.5 rounded-full text-xs font-medium',
                        r.variant === 'raw' ? 'bg-gray-100 text-gray-700' : 'bg-blue-100 text-blue-700'
                      )}>{r.variant}</span>
                    </td>
                    <td className="py-2 px-3 text-right font-mono">{fmt4(r.f1Macro)}</td>
                    <td className="py-2 px-3 text-right font-mono">{fmt4(r.accuracy)}</td>
                    <td className="py-2 px-3 text-right">{r.contradictions}</td>
                    <td className="py-2 px-3 text-right">{r.changed ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    )
  }

  if (tab === 'comparison') {
    const runs = exp4Runs.map((r, i) => ({ ...r, name: runLabels[i] }))
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={tabs} activeTab={tab} onTabChange={setTab} />
        <ComparisonPage
          title="Baseline Pairs — Comparison"
          description="Compare raw vs post-hoc conflict resolution across both models."
          runs={runs}
          metricKeys={[
            { key: 'globalMetrics.f1Macro', label: 'F1 Macro' },
            { key: 'globalMetrics.accuracy', label: 'Accuracy' },
            { key: 'globalMetrics.f1Micro', label: 'F1 Micro' },
            { key: 'contradictions', label: 'Contradictions', direction: 'lower' },
            { key: 'changedRelations', label: 'Changed Rels', direction: 'lower' },
          ]}
          chartMetricKeys={[
            { key: 'globalMetrics.f1Macro', label: 'F1 Macro' },
            { key: 'globalMetrics.accuracy', label: 'Accuracy' },
            { key: 'globalMetrics.f1Micro', label: 'F1 Micro' },
          ]}
          winner="Post-hoc — GPT OSS 120B"
          decisionNote="Post-hoc conflict resolution consistently improves F1 over raw predictions for both models. GPT OSS 120B achieves the highest baseline F1."
        />
      </div>
    )
  }

  // Single Runs tab — pick run via dropdown
  const safeIdx = Math.min(runIdx, exp4Runs.length - 1)
  const run = exp4Runs[safeIdx]
  return (
    <div className="space-y-6 animate-fade-in">
      <TabBar tabs={tabs} activeTab={tab} onTabChange={setTab} />
      <SectionCard title="Select Run">
        <div className="flex items-center gap-3">
          <label htmlFor="exp4-run-select" className="text-sm text-muted-foreground whitespace-nowrap">
            Run ({exp4Runs.length}):
          </label>
          <select
            id="exp4-run-select"
            value={safeIdx}
            onChange={(e) => setRunIdx(parseInt(e.target.value, 10))}
            className="flex-1 max-w-xl border border-input bg-background rounded-md px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-ring"
          >
            {runLabels.map((label, i) => (
              <option key={i} value={i}>{label}</option>
            ))}
          </select>
        </div>
      </SectionCard>
      <RunPage run={run} title={runLabels[safeIdx]}>
        <ConflictStats run={run} />
      </RunPage>
    </div>
  )
}
