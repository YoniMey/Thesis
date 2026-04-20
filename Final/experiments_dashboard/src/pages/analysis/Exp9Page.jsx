import { useState, useMemo } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, ReferenceLine } from 'recharts'
import { exp9Data, RELATION_LABELS } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import RunPage from '@/components/templates/RunPage'
import ComparisonPage from '@/components/templates/ComparisonPage'
import { cn } from '@/lib/utils'
import { Scissors, TrendingDown } from 'lucide-react'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')
const fmtPct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : '—')

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'runs', label: 'Ablation Results' },
  { id: 'comparison', label: 'Comparison' },
]

const VARIANT_DESCRIPTIONS = {
  'Batch ordering': 'Replace difficulty-based ordering with random pair selection',
  'Conflict solver': 'Replace ILP with naive fallback (reset to last known relation)',
  'Calibration': 'Use raw LLM confidence scores without isotonic calibration',
  'Threshold': 'Set threshold=0.0, accept all predictions regardless of confidence',
  'None': 'Full pipeline — all components active (reference)',
}

export default function Exp9Page() {
  const [tab, setTab] = useState('overview')
  const { variant } = useMetricsVariant()
  const variants = exp9Data?.variants ?? []

  if (variants.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 9" />
  }

  const gm = (v) => getMetrics(v.globalMetrics, variant)

  const fullPipeline = useMemo(() => variants.find(v => v.ablated === 'None'), [variants])
  const fullF1 = gm(fullPipeline ?? {}).f1Macro ?? 0

  const chartData = useMemo(() =>
    variants.map(v => ({
      label: v.label,
      f1Macro: gm(v).f1Macro,
      delta: gm(v).f1Macro - fullF1,
      isFull: v.ablated === 'None',
    })),
  [variants, fullF1, variant])

  if (tab === 'overview') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <div>
          <h1 className="text-xl font-bold text-foreground">Experiment 9 — Ablation Study</h1>
          <p className="text-sm text-muted-foreground mt-1">Systematically ablate each pipeline component to quantify its individual contribution.</p>
        </div>

        <SectionCard title="Ablation Design">
          <p className="text-sm text-muted-foreground mb-4">
            Each variant degrades one component to its simplest form while keeping others at their best configuration.
            Component contribution = Full pipeline F1 - Ablated variant F1.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left">
                  <th className="py-2 px-3 font-medium">Variant</th>
                  <th className="py-2 px-3 font-medium">Component Ablated</th>
                  <th className="py-2 px-3 font-medium">Replacement</th>
                </tr>
              </thead>
              <tbody>
                {variants.map((v, i) => (
                  <tr key={i} className={cn('border-b', v.ablated === 'None' && 'bg-green-50')}>
                    <td className="py-2 px-3 font-medium">{v.label}</td>
                    <td className="py-2 px-3">
                      <span className={cn('px-2 py-0.5 rounded-full text-xs font-medium',
                        v.ablated === 'None' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'
                      )}>{v.ablated}</span>
                    </td>
                    <td className="py-2 px-3 text-muted-foreground text-xs">{VARIANT_DESCRIPTIONS[v.ablated]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>

        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
          {variants.map((v, i) => {
            const delta = gm(v).f1Macro - fullF1
            return (
              <KpiCard
                key={i}
                label={v.label}
                value={fmt4(gm(v).f1Macro)}
                tooltip={`Ablated: ${v.ablated}`}
                trend={v.ablated === 'None' ? undefined : parseFloat((delta * 100).toFixed(1))}
              />
            )
          })}
        </div>
      </div>
    )
  }

  if (tab === 'runs') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">Ablation Results</h2>

        <SectionCard title="F1 Macro by Variant">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left">
                  <th className="py-2 px-3 font-medium">Variant</th>
                  <th className="py-2 px-3 font-medium">Ablated</th>
                  <th className="py-2 px-3 font-medium text-right">F1 Macro</th>
                  <th className="py-2 px-3 font-medium text-right">Accuracy</th>
                  <th className="py-2 px-3 font-medium text-right">Delta from Full</th>
                  <th className="py-2 px-3 font-medium text-right">Contribution</th>
                </tr>
              </thead>
              <tbody>
                {variants.map((v, i) => {
                  const delta = gm(v).f1Macro - fullF1
                  const contribution = -delta
                  return (
                    <tr key={i} className={cn('border-b hover:bg-muted/50', v.ablated === 'None' && 'bg-green-50 font-medium')}>
                      <td className="py-2 px-3">{v.label}</td>
                      <td className="py-2 px-3 text-muted-foreground">{v.ablated}</td>
                      <td className="py-2 px-3 text-right font-mono">{fmt4(gm(v).f1Macro)}</td>
                      <td className="py-2 px-3 text-right font-mono">{fmt4(gm(v).accuracy)}</td>
                      <td className={cn('py-2 px-3 text-right font-mono',
                        delta < -0.03 ? 'text-red-600' : delta < -0.01 ? 'text-amber-600' : 'text-green-600'
                      )}>
                        {v.ablated === 'None' ? '—' : `${(delta * 100).toFixed(1)}%`}
                      </td>
                      <td className={cn('py-2 px-3 text-right font-mono',
                        contribution > 0.03 ? 'text-red-600 font-semibold' : contribution > 0.01 ? 'text-amber-600' : 'text-green-600'
                      )}>
                        {v.ablated === 'None' ? '—' : `+${(contribution * 100).toFixed(1)}%`}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </SectionCard>

        <SectionCard title="F1 Macro — Horizontal Bar Chart">
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={chartData} layout="vertical" margin={{ left: 160, right: 20, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" domain={[0, 'auto']} tickFormatter={v => v.toFixed(2)} />
              <YAxis type="category" dataKey="label" width={150} tick={{ fontSize: 12 }} />
              <Tooltip formatter={v => v.toFixed(4)} />
              <ReferenceLine x={fullF1} stroke="#16a34a" strokeDasharray="4 4" label={{ value: 'Full', fill: '#16a34a', fontSize: 11 }} />
              <Bar dataKey="f1Macro" radius={[0, 4, 4, 0]}>
                {chartData.map((d, i) => (
                  <Cell key={i} fill={d.isFull ? '#16a34a' : '#3b82f6'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>
    )
  }

  // Comparison tab
  const runs = variants.map(v => ({ ...v, name: v.label }))
  return (
    <div className="space-y-6 animate-fade-in">
      <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
      <ComparisonPage
        title="Ablation — Comparison"
        description="Compare all ablation variants against the full pipeline."
        runs={runs}
        metricKeys={[
          { key: 'globalMetrics.f1Macro', label: 'F1 Macro' },
          { key: 'globalMetrics.accuracy', label: 'Accuracy' },
          { key: 'globalMetrics.f1Micro', label: 'F1 Micro' },
          { key: 'ablated', label: 'Ablated Component' },
        ]}
        winner="E. Full Pipeline"
        decisionNote="Batch ordering contributes the most to pipeline performance. Removing it causes the largest F1 drop, followed by conflict resolution quality."
      />
    </div>
  )
}
