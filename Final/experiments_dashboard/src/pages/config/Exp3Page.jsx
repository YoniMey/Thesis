import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { GitMerge, AlertTriangle, RefreshCw } from 'lucide-react'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import RunPage from '@/components/templates/RunPage'
import ComparisonPage from '@/components/templates/ComparisonPage'
import { exp3Runs } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'

// ─── helpers ────────────────────────────────────────────────────────────────

function fmt4(v) {
  if (v == null || isNaN(Number(v))) return '—'
  return Number(v).toFixed(4)
}

// ─── Strategy descriptions ───────────────────────────────────────────────────

const STRATEGIES = [
  {
    id: 'ilp',
    label: 'ILP',
    color: '#6366f1',
    description:
      'Integer Linear Programming finds the minimal set of relation changes needed to make the full set of transitive closure constraints globally consistent. Treats each conflict as a binary decision variable.',
  },
  {
    id: 'ilp-confidence',
    label: 'ILP + Confidence',
    color: '#22c55e',
    description:
      'Same ILP formulation but each decision variable is weighted by the calibrated confidence score of the predicted relation. Higher-confidence predictions are penalised more for being changed.',
  },
  {
    id: 'confidence-merge',
    label: 'Confidence Merge',
    color: '#f59e0b',
    description:
      'When two relations conflict during transitive closure propagation, the relation with the higher calibrated confidence score wins. Greedy, local resolution without global optimisation.',
  },
]

// ─── Overview tab ────────────────────────────────────────────────────────────

function OverviewTab() {
  const comparisonData = exp3Runs.map((run, i) => ({
    name: run.strategyLabel,
    f1Macro: run.globalMetrics?.f1Macro ?? 0,
    contradictions: run.contradictions ?? 0,
    changedRelations: run.changedRelations ?? 0,
    color: STRATEGIES[i]?.color ?? '#6366f1',
  }))

  return (
    <div className="space-y-6">
      {/* Title block */}
      <div>
        <h1 className="text-xl font-bold text-foreground">
          Experiment 3 — Best Conflict Resolution Mode
        </h1>
        <p className="text-sm text-muted-foreground mt-1 max-w-3xl">
          Determine the best method for resolving contradictions that arise from transitive closure
          inference. When closure propagation creates a cycle (A BEFORE B, B BEFORE C, C BEFORE A),
          a conflict resolution strategy must decide which relation(s) to change.
        </p>
      </div>

      {/* Setup info */}
      <SectionCard title="Experiment Setup">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
          {[
            ['Pipeline', 'Closure'],
            ['Batch Ordering', 'Random'],
            ['Model', 'GPT OSS 120B'],
            ['Data Split', 'Val (10 docs)'],
          ].map(([label, value]) => (
            <div key={label}>
              <p className="text-muted-foreground text-xs uppercase tracking-wide">{label}</p>
              <p className="font-medium text-foreground mt-0.5">{value}</p>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* Strategy descriptions */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {STRATEGIES.map((s, i) => {
          const run = exp3Runs[i]
          return (
            <SectionCard key={s.id} className="border-l-4" style={{ borderLeftColor: s.color }}>
              <div className="flex items-start gap-2 mb-2">
                <GitMerge className="w-4 h-4 mt-0.5 shrink-0" style={{ color: s.color }} />
                <h4 className="text-sm font-semibold text-foreground">{s.label}</h4>
              </div>
              <p className="text-xs text-muted-foreground leading-relaxed">{s.description}</p>
              {run && (
                <div className="mt-3 pt-3 border-t border-border/60 grid grid-cols-3 gap-2 text-center text-xs">
                  <div>
                    <p className="text-muted-foreground">F1 Macro</p>
                    <p className="font-bold" style={{ color: s.color }}>
                      {fmt4(run.globalMetrics?.f1Macro)}
                    </p>
                  </div>
                  <div>
                    <p className="text-muted-foreground">Conflicts</p>
                    <p className="font-bold text-foreground">{run.contradictions}</p>
                  </div>
                  <div>
                    <p className="text-muted-foreground">Changed</p>
                    <p className="font-bold text-foreground">{run.changedRelations}</p>
                  </div>
                </div>
              )}
            </SectionCard>
          )
        })}
      </div>

      {/* Quick KPI comparison */}
      <SectionCard title="F1 Macro at a Glance">
        <div className="grid grid-cols-3 gap-4 mb-6">
          {exp3Runs.map((run, i) => (
            <KpiCard
              key={run.id}
              label={run.strategyLabel}
              value={fmt4(run.globalMetrics?.f1Macro)}
              className={i === 1 ? 'ring-2 ring-green-400' : ''}
            />
          ))}
        </div>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={comparisonData} barSize={48}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="name" tick={{ fontSize: 12 }} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
            <Tooltip
              formatter={(v) => [fmt4(v), 'F1 Macro']}
              contentStyle={{ fontSize: 12 }}
            />
            <Bar dataKey="f1Macro" radius={[4, 4, 0, 0]}>
              {comparisonData.map((entry, i) => (
                <Cell key={i} fill={entry.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </SectionCard>
    </div>
  )
}

// ─── ConflictStatsBlock ──────────────────────────────────────────────────────

function ConflictStatsBlock({ run, color }) {
  return (
    <SectionCard title="Conflict Resolution Stats">
      <div className="grid grid-cols-2 gap-4">
        <div className="flex items-center gap-3 p-3 bg-red-50 rounded-lg border border-red-100">
          <AlertTriangle className="w-5 h-5 text-red-500 shrink-0" />
          <div>
            <p className="text-xs text-muted-foreground">Contradictions detected</p>
            <p className="text-2xl font-bold" style={{ color: color ?? '#ef4444' }}>
              {run.contradictions ?? '—'}
            </p>
            <p className="text-xs text-muted-foreground mt-0.5">
              Closure cycles requiring resolution
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 p-3 bg-amber-50 rounded-lg border border-amber-100">
          <RefreshCw className="w-5 h-5 text-amber-500 shrink-0" />
          <div>
            <p className="text-xs text-muted-foreground">Relations changed</p>
            <p className="text-2xl font-bold text-amber-600">
              {run.changedRelations ?? '—'}
            </p>
            <p className="text-xs text-muted-foreground mt-0.5">
              Predictions overridden by resolver
            </p>
          </div>
        </div>
      </div>
    </SectionCard>
  )
}

// ─── Comparison tab ──────────────────────────────────────────────────────────

function ComparisonTab() {
  const namedRuns = exp3Runs.map((run) => ({
    ...run,
    name: run.strategyLabel ?? run.id,
  }))

  const metricCols = [
    { key: 'globalMetrics.f1Macro',   label: 'F1 Macro' },
    { key: 'globalMetrics.accuracy',  label: 'Accuracy' },
    { key: 'globalMetrics.f1Micro',   label: 'F1 Micro' },
  ]

  return (
    <ComparisonPage
      title="Conflict Resolution Strategy Comparison"
      description="All three strategies were evaluated on the validation split using the same upstream closure run. The winner is used in all downstream experiments."
      runs={namedRuns}
      metricKeys={[
        ...metricCols,
        { key: 'contradictions',          label: 'Contradictions',     direction: 'lower' },
        { key: 'changedRelations',        label: 'Changed Relations',  direction: 'lower' },
      ]}
      chartMetricKeys={metricCols}
      winner="ILP + Confidence"
      decisionNote="ILP + Confidence achieves the best F1 Macro (0.6210) while changing fewer relations than Confidence Merge (274 vs 301). The confidence weighting prevents high-confidence predictions from being needlessly overridden, making the resolution more conservative and accurate."
    />
  )
}

// ─── Main page ───────────────────────────────────────────────────────────────

const TABS = [
  { id: 'overview',         label: 'Overview' },
  { id: 'ilp',              label: 'ILP' },
  { id: 'ilp-confidence',   label: 'ILP + Confidence' },
  { id: 'confidence-merge', label: 'Confidence Merge' },
  { id: 'comparison',       label: 'Comparison' },
]

export default function Exp3Page() {
  const [activeTab, setActiveTab] = useState('overview')

  if (!Array.isArray(exp3Runs) || exp3Runs.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 3" />
  }

  return (
    <div className="space-y-4">
      <TabBar tabs={TABS} activeTab={activeTab} onTabChange={setActiveTab} />

      {activeTab === 'overview' && <OverviewTab />}

      {activeTab === 'ilp' && (
        <RunPage
          run={exp3Runs[0]}
          title="ILP — Integer Linear Programming"
          extraMetadata={[{ label: 'Strategy', value: exp3Runs[0]?.strategyLabel }]}
        >
          <ConflictStatsBlock run={exp3Runs[0]} color={STRATEGIES[0].color} />
        </RunPage>
      )}

      {activeTab === 'ilp-confidence' && (
        <RunPage
          run={exp3Runs[1]}
          title="ILP + Confidence — Confidence-Weighted ILP"
          extraMetadata={[{ label: 'Strategy', value: exp3Runs[1]?.strategyLabel }]}
        >
          <ConflictStatsBlock run={exp3Runs[1]} color={STRATEGIES[1].color} />
        </RunPage>
      )}

      {activeTab === 'confidence-merge' && (
        <RunPage
          run={exp3Runs[2]}
          title="Confidence Merge — Greedy Confidence-Based Resolution"
          extraMetadata={[{ label: 'Strategy', value: exp3Runs[2]?.strategyLabel }]}
        >
          <ConflictStatsBlock run={exp3Runs[2]} color={STRATEGIES[2].color} />
        </RunPage>
      )}

      {activeTab === 'comparison' && <ComparisonTab />}
    </div>
  )
}
