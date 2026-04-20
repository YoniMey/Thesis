import { useState, useMemo } from 'react'
import { exp8Runs } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import RunPage from '@/components/templates/RunPage'
import ComparisonPage from '@/components/templates/ComparisonPage'
import { cn } from '@/lib/utils'
import { Layers, RotateCw, AlertTriangle, ArrowRightLeft } from 'lucide-react'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')

const RUN_LABELS = ['GPT OSS 120B', 'DeepSeek V3.2']

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'run-0', label: 'GPT OSS 120B' },
  { id: 'run-1', label: 'DeepSeek V3.2' },
  { id: 'comparison', label: 'Comparison' },
]

function PipelineStats({ run }) {
  return (
    <SectionCard title="Pipeline Execution Stats">
      <div className="grid grid-cols-3 gap-4">
        <div className="bg-indigo-50 border border-indigo-200 rounded-lg p-4 text-center">
          <div className="text-2xl font-bold text-indigo-700">{run.iterations ?? '—'}</div>
          <div className="text-xs text-indigo-600 mt-1">Closure Iterations</div>
        </div>
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 text-center">
          <div className="text-2xl font-bold text-amber-700">{run.contradictions ?? '—'}</div>
          <div className="text-xs text-amber-600 mt-1">Contradictions</div>
        </div>
        <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 text-center">
          <div className="text-2xl font-bold text-blue-700">{run.changedRelations ?? '—'}</div>
          <div className="text-xs text-blue-600 mt-1">Relations Changed</div>
        </div>
      </div>
    </SectionCard>
  )
}

export default function Exp8Page() {
  const [tab, setTab] = useState('overview')
  const { variant } = useMetricsVariant()

  if (!Array.isArray(exp8Runs) || exp8Runs.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 8" />
  }

  if (tab === 'overview') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <div>
          <h1 className="text-xl font-bold text-foreground">Experiment 8 — Full Pipeline (Iterative Closure)</h1>
          <p className="text-sm text-muted-foreground mt-1">End-to-end pipeline with all best configurations from Experiments 3, 6, and 7.</p>
        </div>

        <SectionCard title="Pipeline Configuration">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
            <div className="bg-muted/50 rounded-lg p-3">
              <div className="text-muted-foreground text-xs">Batch Ordering</div>
              <div className="font-medium mt-0.5">Difficulty (Best from Exp 6)</div>
            </div>
            <div className="bg-muted/50 rounded-lg p-3">
              <div className="text-muted-foreground text-xs">Conflict Resolution</div>
              <div className="font-medium mt-0.5">ILP + Confidence (Best from Exp 3)</div>
            </div>
            <div className="bg-muted/50 rounded-lg p-3">
              <div className="text-muted-foreground text-xs">Confidence Threshold</div>
              <div className="font-medium mt-0.5">0.3 (Best from Exp 7)</div>
            </div>
            <div className="bg-muted/50 rounded-lg p-3">
              <div className="text-muted-foreground text-xs">Calibration</div>
              <div className="font-medium mt-0.5">Isotonic (Batch calibrator)</div>
            </div>
          </div>
        </SectionCard>

        <SectionCard title="Model Summary">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left">
                  <th className="py-2 px-3 font-medium">Model</th>
                  <th className="py-2 px-3 font-medium text-right">F1 Macro</th>
                  <th className="py-2 px-3 font-medium text-right">Accuracy</th>
                  <th className="py-2 px-3 font-medium text-right">Iterations</th>
                  <th className="py-2 px-3 font-medium text-right">Contradictions</th>
                  <th className="py-2 px-3 font-medium text-right">Changed Rels</th>
                </tr>
              </thead>
              <tbody>
                {exp8Runs.map((r, i) => {
                  const gm = getMetrics(r.globalMetrics, variant)
                  return (
                  <tr key={i} className="border-b hover:bg-muted/50">
                    <td className="py-2 px-3 font-medium">{RUN_LABELS[i]}</td>
                    <td className="py-2 px-3 text-right font-mono">{fmt4(gm.f1Macro)}</td>
                    <td className="py-2 px-3 text-right font-mono">{fmt4(gm.accuracy)}</td>
                    <td className="py-2 px-3 text-right">{r.iterations}</td>
                    <td className="py-2 px-3 text-right">{r.contradictions}</td>
                    <td className="py-2 px-3 text-right">{r.changedRelations}</td>
                  </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    )
  }

  if (tab === 'comparison') {
    const runs = exp8Runs.map((r, i) => ({ ...r, name: RUN_LABELS[i] }))
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <ComparisonPage
          title="Full Pipeline — Model Comparison"
          description="Compare both models running the full optimized pipeline."
          runs={runs}
          metricKeys={[
            { key: 'globalMetrics.f1Macro', label: 'F1 Macro' },
            { key: 'globalMetrics.accuracy', label: 'Accuracy' },
            { key: 'globalMetrics.f1Micro', label: 'F1 Micro' },
            { key: 'iterations', label: 'Iterations' },
            { key: 'contradictions', label: 'Contradictions' },
            { key: 'changedRelations', label: 'Changed Rels' },
          ]}
          winner="GPT OSS 120B"
          decisionNote="GPT OSS 120B achieves higher F1 Macro with fewer contradictions in the full pipeline configuration."
        />
      </div>
    )
  }

  const runIdx = parseInt(tab.split('-')[1], 10)
  const run = exp8Runs[runIdx]
  return (
    <div className="space-y-6 animate-fade-in">
      <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
      <RunPage run={run} title={`Full Pipeline — ${RUN_LABELS[runIdx]}`}>
        <PipelineStats run={run} />
      </RunPage>
    </div>
  )
}
