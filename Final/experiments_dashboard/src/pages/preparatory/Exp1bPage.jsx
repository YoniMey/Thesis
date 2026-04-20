import { useState, useMemo } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts'
import { exp1bData } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import ScatterPlot from '@/components/charts/ScatterPlot'
import { cn } from '@/lib/utils'
import {
  FlaskConical,
  CheckCircle2,
  XCircle,
  BarChart2,
  TrendingUp,
  Info,
} from 'lucide-react'

// ─── helpers ────────────────────────────────────────────────────────────────

const fmt4 = (v) => (typeof v === 'number' ? v.toFixed(4) : String(v ?? '—'))
const fmtE = (v) =>
  typeof v === 'number' && v < 0.001 ? v.toExponential(2) : fmt4(v)

// ─── sub-components ─────────────────────────────────────────────────────────

function PassBadge({ pass }) {
  return pass ? (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
      <CheckCircle2 size={11} />
      Pass
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-red-50 text-red-600 border border-red-200">
      <XCircle size={11} />
      Fail
    </span>
  )
}

function SelectedIndicator({ selected }) {
  return selected ? (
    <span className="inline-flex items-center gap-1 text-xs font-medium text-blue-700">
      <CheckCircle2 size={12} /> Yes
    </span>
  ) : (
    <span className="text-xs text-slate-400">—</span>
  )
}

function InfoCard({ title, value, note }) {
  return (
    <div className="flex gap-3 p-4 rounded-lg bg-slate-50 border border-slate-200">
      <Info size={16} className="text-blue-500 mt-0.5 shrink-0" />
      <div>
        <p className="text-xs font-semibold text-slate-700">{title}</p>
        <p className="text-sm text-slate-800 mt-0.5">{value}</p>
        {note && <p className="text-xs text-slate-500 mt-1">{note}</p>}
      </div>
    </div>
  )
}

// ─── tabs ────────────────────────────────────────────────────────────────────

function OverviewTab({ data }) {
  const { features } = data
  const totalFeatures = features.length
  const significantCount = useMemo(() => features.filter((f) => f.passed).length, [features])
  const selectedCount = useMemo(() => features.filter((f) => f.selected).length, [features])

  return (
    <div className="space-y-5">
      {/* Goal */}
      <SectionCard title="Goal">
        <p className="text-sm text-slate-600 leading-relaxed">
          Train a regression model predicting <strong>document-level labelling difficulty</strong>{' '}
          from document statistics (token count, event density, unknown ratio, etc.), enabling
          document-level analysis and ordering in evaluation pipelines.
        </p>
      </SectionCard>

      {/* Method */}
      <SectionCard title="Method">
        <p className="text-sm text-slate-600 leading-relaxed">
          Difficulty is defined as{' '}
          <code className="bg-slate-100 px-1.5 py-0.5 rounded text-xs font-mono">
            −Z_score(F1_macro)
          </code>
          , so documents where models perform worst have the highest difficulty score. Feature
          significance is assessed using <strong>Kendall Tau correlation</strong> with{' '}
          <strong>Bonferroni correction</strong> across all features. Final regression uses{' '}
          <strong>OLS / GradientBoosting (GBR)</strong> on the selected feature subset.
        </p>
      </SectionCard>

      {/* KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <KpiCard
          label="Total Features"
          value={String(totalFeatures)}
          icon={BarChart2}
          tooltip="Number of candidate document-level features evaluated"
        />
        <KpiCard
          label="Significant Features"
          value={String(significantCount)}
          icon={CheckCircle2}
          tooltip="Features whose Kendall Tau p-value survived Bonferroni correction"
        />
        <KpiCard
          label="Selected Features"
          value={String(selectedCount)}
          icon={TrendingUp}
          tooltip="Final features used in the regression model after threshold filtering"
        />
        <KpiCard
          label="Model Type"
          value="GBR"
          icon={FlaskConical}
          tooltip="Gradient Boosting Regressor used as the final regression model"
        />
      </div>

      {/* Info cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <InfoCard
          title="Training Data"
          value="Val split, 10 docs"
          note="Documents from the validation split used for feature correlation and model fitting"
        />
        <InfoCard
          title="Difficulty Metric"
          value="-Z_score of per-document F1"
          note="Negative z-score so higher values = harder documents"
        />
        <InfoCard
          title="Expected Top Features"
          value="unknown_ratio, tlink_density, tlink_count"
          note="Document statistics most correlated with labelling difficulty"
        />
      </div>
    </div>
  )
}

function CorrelationTab({ data }) {
  const { features } = data
  const [sortDir, setSortDir] = useState('desc')

  const sortedFeatures = useMemo(
    () =>
      [...features].sort((a, b) =>
        sortDir === 'desc'
          ? Math.abs(b.kendallTau) - Math.abs(a.kendallTau)
          : Math.abs(a.kendallTau) - Math.abs(b.kendallTau),
      ),
    [features, sortDir],
  )

  const chartData = useMemo(
    () =>
      [...features]
        .sort((a, b) => Math.abs(b.kendallTau) - Math.abs(a.kendallTau))
        .map((f) => ({ name: f.name, tau: Math.abs(f.kendallTau), passed: f.passed })),
    [features],
  )

  const thClass =
    'px-3 py-2 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide whitespace-nowrap select-none'
  const tdClass = 'px-3 py-2 text-sm text-slate-700'

  return (
    <div className="space-y-6">
      {/* Feature table */}
      <SectionCard title="Kendall Tau Correlation with Bonferroni Correction">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200">
                <th className={thClass}>Feature Name</th>
                <th
                  className={cn(thClass, 'cursor-pointer hover:text-slate-700')}
                  onClick={() => setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))}
                >
                  Kendall Tau{' '}
                  <span className="text-blue-500 ml-1">
                    {sortDir === 'desc' ? '↓' : '↑'}
                  </span>
                </th>
                <th className={thClass}>p-value</th>
                <th className={thClass}>Bonferroni Threshold</th>
                <th className={thClass}>Passed</th>
                <th className={thClass}>Selected</th>
              </tr>
            </thead>
            <tbody>
              {sortedFeatures.map((f, i) => (
                <tr
                  key={f.name}
                  className={cn(
                    i % 2 === 0 ? 'bg-white' : 'bg-slate-50',
                    f.selected ? 'bg-emerald-50/60' : '',
                    !f.passed ? 'opacity-60' : '',
                  )}
                >
                  <td className={cn(tdClass, 'font-mono text-xs', f.selected && 'font-semibold text-emerald-800')}>
                    {f.name}
                  </td>
                  <td className={cn(tdClass, 'tabular-nums')}>
                    {fmt4(f.kendallTau)}
                  </td>
                  <td className={cn(tdClass, 'tabular-nums')}>{fmtE(f.pValue)}</td>
                  <td className={cn(tdClass, 'tabular-nums')}>
                    {fmtE(f.bonferroniThreshold)}
                  </td>
                  <td className={tdClass}>
                    <PassBadge pass={f.passed} />
                  </td>
                  <td className={tdClass}>
                    <SelectedIndicator selected={f.selected} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      {/* Bar chart */}
      <SectionCard title="Kendall Tau per Feature">
        <p className="text-xs text-slate-500 mb-4">
          Bars colored green passed Bonferroni correction; gray bars did not. Sorted by absolute
          Kendall Tau descending.
        </p>
        <ResponsiveContainer width="100%" height={280}>
          <BarChart
            data={chartData}
            margin={{ top: 4, right: 16, left: 0, bottom: 90 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis
              dataKey="name"
              tick={{ fontSize: 10, fill: '#64748b' }}
              angle={-45}
              textAnchor="end"
              interval={0}
            />
            <YAxis
              tick={{ fontSize: 11, fill: '#64748b' }}
              width={46}
              domain={[0, 0.7]}
            />
            <Tooltip
              formatter={(v) => [v.toFixed(4), 'Kendall Tau']}
              contentStyle={{ fontSize: 12 }}
            />
            <Bar dataKey="tau" radius={[3, 3, 0, 0]}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.name}
                  fill={entry.passed ? '#059669' : '#94a3b8'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </SectionCard>
    </div>
  )
}

function TestResultsTab({ data }) {
  const { testResults } = data
  const { mae, rmse, pearsonR, spearmanR, documents } = testResults

  const scatterData = useMemo(
    () =>
      documents.map((d) => ({
        name: d.name,
        actualDifficulty: d.actualDifficulty,
        predictedDifficulty: d.predictedDifficulty,
      })),
    [documents],
  )

  const tableData = useMemo(
    () =>
      [...documents]
        .map((d) => ({
          ...d,
          absError: Math.abs(d.predictedDifficulty - d.actualDifficulty),
        }))
        .sort((a, b) => b.absError - a.absError),
    [documents],
  )

  const tdClass = 'px-3 py-2 text-sm text-slate-700 tabular-nums'
  const thClass =
    'px-3 py-2 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide whitespace-nowrap'

  return (
    <div className="space-y-5">
      {/* KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <KpiCard
          label="MAE"
          value={mae.toFixed(3)}
          tooltip="Mean Absolute Error on held-out test documents"
        />
        <KpiCard
          label="RMSE"
          value={rmse.toFixed(3)}
          tooltip="Root Mean Squared Error on held-out test documents"
        />
        <KpiCard
          label="Pearson r"
          value={pearsonR.toFixed(2)}
          icon={TrendingUp}
          tooltip="Pearson correlation between predicted and actual document difficulty"
        />
        <KpiCard
          label="Spearman r"
          value={spearmanR.toFixed(2)}
          icon={TrendingUp}
          tooltip="Spearman rank correlation between predicted and actual document difficulty"
        />
      </div>

      {/* Scatter plot */}
      <SectionCard title="Predicted vs Actual Difficulty (test documents)">
        <p className="text-xs text-slate-500 mb-4">
          Each point is a test document. The dashed diagonal shows perfect prediction. Points
          closer to the diagonal indicate better model calibration.
        </p>
        <ScatterPlot
          data={scatterData}
          xKey="actualDifficulty"
          yKey="predictedDifficulty"
          xLabel="Actual Difficulty"
          yLabel="Predicted Difficulty"
        />
      </SectionCard>

      {/* Per-document table */}
      <SectionCard title="Per-Document Results (sorted by absolute error)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200">
                <th className={thClass}>Document Name</th>
                <th className={thClass}>Predicted Difficulty</th>
                <th className={thClass}>Actual Difficulty</th>
                <th className={thClass}>Absolute Error</th>
              </tr>
            </thead>
            <tbody>
              {tableData.map((d, i) => (
                <tr
                  key={d.name}
                  className={cn(i % 2 === 0 ? 'bg-white' : 'bg-slate-50')}
                >
                  <td className={cn(tdClass, 'font-mono text-xs text-slate-600')}>
                    {d.name}
                  </td>
                  <td className={tdClass}>{d.predictedDifficulty.toFixed(3)}</td>
                  <td className={tdClass}>{d.actualDifficulty.toFixed(3)}</td>
                  <td className={tdClass}>
                    <span
                      className={cn(
                        'font-medium',
                        d.absError > 0.12
                          ? 'text-red-600'
                          : d.absError > 0.07
                          ? 'text-amber-600'
                          : 'text-emerald-600',
                      )}
                    >
                      {d.absError.toFixed(3)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  )
}

// ─── page ────────────────────────────────────────────────────────────────────

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'correlation', label: 'Correlation & Feature Selection' },
  { id: 'results', label: 'Test Results' },
]

export default function Exp1bPage() {
  const [activeTab, setActiveTab] = useState('overview')

  if (!exp1bData) {
    return (
      <div className="max-w-5xl mx-auto space-y-6 p-6">
        <DataUnavailableNotice experiment="Experiment 1b" />
      </div>
    )
  }

  return (
    <div className="max-w-5xl mx-auto space-y-6 p-6">
      {/* Page header */}
      <div className="flex items-start gap-3">
        <div className="mt-0.5 p-2 rounded-lg bg-blue-50 text-blue-600">
          <FlaskConical size={20} />
        </div>
        <div>
          <h1 className="text-xl font-bold text-slate-800">
            Experiment 1b — Document Difficulty Scorer Training
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Preparatory · Kendall Tau feature selection + GBR regression for document-level
            difficulty prediction
          </p>
        </div>
      </div>

      {/* Tab bar */}
      <TabBar tabs={TABS} activeTab={activeTab} onTabChange={setActiveTab} />

      {/* Tab content */}
      {activeTab === 'overview' && <OverviewTab data={exp1bData} />}
      {activeTab === 'correlation' && <CorrelationTab data={exp1bData} />}
      {activeTab === 'results' && <TestResultsTab data={exp1bData} />}
    </div>
  )
}
