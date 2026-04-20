import { useMemo } from 'react'
import { exp4Runs, exp8Runs } from '@/data/experimentsData'
import SectionCard from '@/components/ui/SectionCard'
import KpiCard from '@/components/ui/KpiCard'
import ComparisonBarChart from '@/components/charts/ComparisonBarChart'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import { cn } from '@/lib/utils'
import { Trophy, ArrowUp, TrendingUp } from 'lucide-react'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')

export default function InferenceComparisonPage() {
  const { variant } = useMetricsVariant()
  const gm = (r) => getMetrics(r.globalMetrics, variant)
  const hasData = Array.isArray(exp4Runs) && exp4Runs.length > 0 && Array.isArray(exp8Runs) && exp8Runs.length > 0

  if (!hasData) {
    return <DataUnavailableNotice experiment="Inference comparison (Exp 4 vs Exp 8)" />
  }

  const allRuns = useMemo(() => {
    const labels4 = ['Raw — GPT', 'Post-hoc — GPT', 'Raw — DeepSeek', 'Post-hoc — DeepSeek']
    const labels8 = ['Pipeline — GPT', 'Pipeline — DeepSeek']
    return [
      ...exp4Runs.map((r, i) => ({ ...r, name: labels4[i], family: 'Baseline (Exp 4)' })),
      ...exp8Runs.map((r, i) => ({ ...r, name: labels8[i], family: 'Full Pipeline (Exp 8)' })),
    ]
  }, [])

  const best = useMemo(() =>
    allRuns.reduce((a, b) => (gm(b).f1Macro > gm(a).f1Macro ? b : a)),
  [allRuns, variant])

  const chartData = useMemo(() =>
    allRuns.map(r => ({ name: r.name, f1Macro: gm(r).f1Macro, accuracy: gm(r).accuracy })),
  [allRuns, variant])

  const gptDelta = useMemo(() => {
    const rawGpt = exp4Runs.find(r => r.variant === 'raw' && r.model === 'GPT OSS 120B')
    const pipGpt = exp8Runs.find(r => r.model === 'GPT OSS 120B')
    if (!rawGpt || !pipGpt) return null
    return (gm(pipGpt).f1Macro - gm(rawGpt).f1Macro)
  }, [variant])

  const dsDelta = useMemo(() => {
    const rawDs = exp4Runs.find(r => r.variant === 'raw' && r.model === 'DeepSeek V3.2')
    const pipDs = exp8Runs.find(r => r.model === 'DeepSeek V3.2')
    if (!rawDs || !pipDs) return null
    return (gm(pipDs).f1Macro - gm(rawDs).f1Macro)
  }, [variant])

  return (
    <div className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-xl font-bold text-foreground">Inference Unified Comparison</h1>
        <p className="text-sm text-muted-foreground mt-1">Compare all inference families: baseline raw, baseline + post-hoc, and full pipeline.</p>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <KpiCard label="Best Run" value={best.name} icon={Trophy} />
        <KpiCard label="Best F1 Macro" value={fmt4(gm(best).f1Macro)} icon={TrendingUp} />
        {gptDelta != null && (
          <KpiCard label="GPT: Raw → Pipeline" value={`+${(gptDelta * 100).toFixed(1)}%`} icon={ArrowUp} className="border-green-200 bg-green-50" />
        )}
        {dsDelta != null && (
          <KpiCard label="DeepSeek: Raw → Pipeline" value={`+${(dsDelta * 100).toFixed(1)}%`} icon={ArrowUp} className="border-green-200 bg-green-50" />
        )}
      </div>

      <SectionCard title="F1 Macro Comparison">
        <ComparisonBarChart
          data={chartData}
          bars={[
            { dataKey: 'f1Macro', name: 'F1 Macro', color: '#3b82f6' },
            { dataKey: 'accuracy', name: 'Accuracy', color: '#8b5cf6' },
          ]}
          xKey="name"
          title=""
        />
      </SectionCard>

      <SectionCard title="All Runs">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left">
                <th className="py-2 px-3 font-medium">Run</th>
                <th className="py-2 px-3 font-medium">Family</th>
                <th className="py-2 px-3 font-medium">Model</th>
                <th className="py-2 px-3 font-medium text-right">F1 Macro</th>
                <th className="py-2 px-3 font-medium text-right">Accuracy</th>
                <th className="py-2 px-3 font-medium text-right">F1 Micro</th>
              </tr>
            </thead>
            <tbody>
              {allRuns.map((r, i) => (
                <tr key={i} className={cn('border-b hover:bg-muted/50', r === best && 'bg-green-50')}>
                  <td className="py-2 px-3 font-medium">{r.name}</td>
                  <td className="py-2 px-3">
                    <span className={cn('px-2 py-0.5 rounded-full text-xs font-medium',
                      r.family.includes('Pipeline') ? 'bg-green-100 text-green-700' : 'bg-gray-100 text-gray-700'
                    )}>{r.family}</span>
                  </td>
                  <td className="py-2 px-3 text-muted-foreground">{r.model}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt4(gm(r).f1Macro)}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt4(gm(r).accuracy)}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt4(gm(r).f1Micro)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <div className="bg-green-50 border border-green-200 rounded-lg p-4">
        <div className="flex items-center gap-2 mb-2">
          <Trophy className="w-5 h-5 text-green-600" />
          <span className="font-semibold text-green-800">Winner: {best.name}</span>
        </div>
        <p className="text-sm text-green-700">
          The full pipeline with iterative closure achieves the highest F1 across all configurations,
          demonstrating that difficulty ordering, calibrated confidence, and ILP-based conflict resolution
          provide meaningful improvement over the direct pairwise baseline.
        </p>
      </div>
    </div>
  )
}
