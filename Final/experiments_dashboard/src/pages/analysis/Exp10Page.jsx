import { useState, useMemo } from 'react'
import { exp10Data } from '@/data/experimentsData'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import ScatterPlot from '@/components/charts/ScatterPlot'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import { cn } from '@/lib/utils'
import { TrendingUp, Target } from 'lucide-react'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')
const fmt2 = (v) => (v != null ? Number(v).toFixed(2) : '—')

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'baseline', label: 'Baseline Correlation' },
  { id: 'pipeline', label: 'Pipeline Correlation' },
  { id: 'documents', label: 'Per-Document Analysis' },
]

export default function Exp10Page() {
  const [tab, setTab] = useState('overview')
  const { baselineCorrelation, pipelineCorrelation, documents } = exp10Data ?? {
    baselineCorrelation: {},
    pipelineCorrelation: {},
    documents: [],
  }

  const [sortKey, setSortKey] = useState('predictedDifficulty')
  const [sortAsc, setSortAsc] = useState(false)

  const sortedDocs = useMemo(() => {
    return [...documents].sort((a, b) => {
      const va = a[sortKey] ?? 0
      const vb = b[sortKey] ?? 0
      return sortAsc ? va - vb : vb - va
    })
  }, [documents, sortKey, sortAsc])

  const handleSort = (key) => {
    if (sortKey === key) setSortAsc(!sortAsc)
    else { setSortKey(key); setSortAsc(false) }
  }

  if (!exp10Data || documents.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 10" />
  }

  if (tab === 'overview') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <div>
          <h1 className="text-xl font-bold text-foreground">Experiment 10 — Document Difficulty Evaluation</h1>
          <p className="text-sm text-muted-foreground mt-1">Evaluate the document difficulty model by comparing predicted difficulty against actual performance.</p>
        </div>

        <SectionCard title="Goal">
          <p className="text-sm text-muted-foreground">
            Correlate predicted document difficulty scores (from Exp 1b) with actual difficulty computed from
            Exp 4 (baseline) and Exp 8 (full pipeline) results. A strong negative correlation indicates
            the model correctly identifies harder documents.
          </p>
        </SectionCard>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <KpiCard label="Baseline Pearson r" value={fmt4(baselineCorrelation.pearsonR)} icon={TrendingUp} />
          <KpiCard label="Pipeline Pearson r" value={fmt4(pipelineCorrelation.pearsonR)} icon={TrendingUp} />
          <KpiCard label="Baseline MAE" value={fmt4(baselineCorrelation.mae)} icon={Target} />
          <KpiCard label="Pipeline MAE" value={fmt4(pipelineCorrelation.mae)} icon={Target} />
        </div>
      </div>
    )
  }

  if (tab === 'baseline') {
    const { pearsonR, spearmanR, pValue, mae, rmse } = baselineCorrelation
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">Baseline Correlation (Exp 4)</h2>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <KpiCard label="Pearson r" value={fmt4(pearsonR)} />
          <KpiCard label="Spearman r" value={fmt4(spearmanR)} />
          <KpiCard label="p-value" value={pValue < 0.001 ? pValue.toExponential(2) : fmt4(pValue)} />
          <KpiCard label="MAE" value={fmt4(mae)} />
          <KpiCard label="RMSE" value={fmt4(rmse)} />
        </div>
        <SectionCard title="Predicted vs Actual Difficulty (Baseline)">
          <ScatterPlot
            data={documents}
            xKey="predictedDifficulty"
            yKey="baselineDifficulty"
            xLabel="Predicted Difficulty"
            yLabel="Actual Difficulty (Baseline)"
            title=""
          />
        </SectionCard>
        <SectionCard title="Interpretation">
          <p className="text-sm text-muted-foreground">
            Pearson r = {fmt4(pearsonR)} indicates a {Math.abs(pearsonR) > 0.6 ? 'moderate-to-strong' : 'weak'} negative
            correlation between predicted difficulty and actual baseline F1. Documents the model predicts as harder
            tend to have lower F1 scores.
          </p>
        </SectionCard>
      </div>
    )
  }

  if (tab === 'pipeline') {
    const { pearsonR, spearmanR, pValue, mae, rmse } = pipelineCorrelation
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">Pipeline Correlation (Exp 8)</h2>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <KpiCard label="Pearson r" value={fmt4(pearsonR)} />
          <KpiCard label="Spearman r" value={fmt4(spearmanR)} />
          <KpiCard label="p-value" value={pValue < 0.001 ? pValue.toExponential(2) : fmt4(pValue)} />
          <KpiCard label="MAE" value={fmt4(mae)} />
          <KpiCard label="RMSE" value={fmt4(rmse)} />
        </div>
        <SectionCard title="Predicted vs Actual Difficulty (Pipeline)">
          <ScatterPlot
            data={documents}
            xKey="predictedDifficulty"
            yKey="pipelineDifficulty"
            xLabel="Predicted Difficulty"
            yLabel="Actual Difficulty (Pipeline)"
            title=""
          />
        </SectionCard>
        <SectionCard title="Interpretation">
          <p className="text-sm text-muted-foreground">
            Pearson r = {fmt4(pearsonR)} — the correlation is stronger for the full pipeline, suggesting
            predicted difficulty scores better align with the pipeline&apos;s actual performance variance.
          </p>
        </SectionCard>
      </div>
    )
  }

  // Per-Document Analysis tab
  const colDef = [
    { key: 'name', label: 'Document', align: 'left' },
    { key: 'predictedDifficulty', label: 'Predicted' },
    { key: 'baselineDifficulty', label: 'Baseline Diff.' },
    { key: 'pipelineDifficulty', label: 'Pipeline Diff.' },
    { key: 'baselineF1', label: 'Baseline F1' },
    { key: 'pipelineF1', label: 'Pipeline F1' },
  ]

  return (
    <div className="space-y-6 animate-fade-in">
      <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
      <h2 className="text-lg font-bold">Per-Document Analysis</h2>
      <SectionCard>
        <div className="overflow-x-auto max-h-[500px] overflow-y-auto">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-white">
              <tr className="border-b text-left">
                {colDef.map(c => (
                  <th key={c.key}
                    className={cn('py-2 px-3 font-medium cursor-pointer hover:text-primary', c.align !== 'left' && 'text-right')}
                    onClick={() => handleSort(c.key)}
                  >
                    {c.label} {sortKey === c.key ? (sortAsc ? '▲' : '▼') : ''}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sortedDocs.map((d, i) => (
                <tr key={i} className={cn('border-b hover:bg-muted/50',
                  d.predictedDifficulty > 0.6 ? 'bg-red-50/50' : d.predictedDifficulty < 0.3 ? 'bg-green-50/50' : ''
                )}>
                  <td className="py-2 px-3 font-mono text-xs">{d.name}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt2(d.predictedDifficulty)}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt2(d.baselineDifficulty)}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt2(d.pipelineDifficulty)}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt4(d.baselineF1)}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmt4(d.pipelineF1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  )
}
