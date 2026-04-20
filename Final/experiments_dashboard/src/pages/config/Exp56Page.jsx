import { useState } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { Info, Shuffle, Brain, MapPin, Sparkles, Network } from 'lucide-react'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import RunPage from '@/components/templates/RunPage'
import ComparisonPage from '@/components/templates/ComparisonPage'
import { exp56Data } from '@/data/experimentsData'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'

// ─── helpers ────────────────────────────────────────────────────────────────

function fmt4(v) {
  if (v == null || isNaN(Number(v))) return '—'
  return Number(v).toFixed(4)
}

// A run is usable if it has at least one document with scored pairs.
function hasRealData(run) {
  if (!run) return false
  const docs = run?.metadata?.totalDocs ?? 0
  const f1 = run?.globalMetrics?.f1Macro
  return docs > 0 && typeof f1 === 'number' && f1 > 0
}

// ─── Strategy meta ───────────────────────────────────────────────────────────

const STRATEGY_META = {
  random: {
    id: 'random',
    label: 'Random',
    icon: Shuffle,
    color: '#94a3b8',
    source: 'Exp 5',
    description:
      'Baseline — pairs are selected and processed in random order within each batch. No structural information is used to determine order. Shared baseline for both Exp 5 and Exp 6.',
  },
  oracle: {
    id: 'oracle',
    label: 'Oracle',
    icon: Sparkles,
    color: '#a855f7',
    source: 'Exp 5',
    description:
      'Upper bound — pairs ordered by the gold difficulty ranking. Not deployable (requires gold labels), used only to test whether ordering can matter at all.',
  },
  proximity: {
    id: 'proximity',
    label: 'Proximity',
    icon: MapPin,
    color: '#0ea5e9',
    source: 'Exp 6',
    description:
      'Pairs are ordered by textual proximity — pairs whose two entities appear close together in the document text are processed first. Closer pairs tend to be easier to label.',
  },
  difficulty: {
    id: 'difficulty',
    label: 'Difficulty',
    icon: Brain,
    color: '#6366f1',
    source: 'Exp 6',
    description:
      'The trained pair-difficulty regressor (Exp 1a) scores each pair before batching. Easy pairs (low predicted difficulty) are processed first, allowing closure inference to establish confident anchors.',
  },
  connectivity: {
    id: 'connectivity',
    label: 'Connectivity',
    icon: Network,
    color: '#f59e0b',
    source: 'Exp 6',
    description:
      'Pairs are ordered by graph connectivity — entities with more incident pairs are resolved earlier so that closure propagation has maximum leverage on subsequent batches.',
  },
}

const STRATEGY_ORDER = ['random', 'oracle', 'proximity', 'difficulty', 'connectivity']

// Resolve the run object for a given strategy id.
function getStrategyRun(id) {
  if (!exp56Data) return null
  if (id === 'random') return exp56Data.randomRun
  if (id === 'oracle') return exp56Data.oracleRun
  const runs = Array.isArray(exp56Data.runs) ? exp56Data.runs : []
  return runs.find((r) => r?.orderingMode === id) ?? null
}

// ─── Overview tab ────────────────────────────────────────────────────────────

function OverviewTab() {
  const comparisonData = STRATEGY_ORDER.map((id) => {
    const meta = STRATEGY_META[id]
    const run = getStrategyRun(id)
    return {
      name: meta.label,
      f1Macro: run?.globalMetrics?.f1Macro ?? 0,
      color: meta.color,
    }
  })

  return (
    <div className="space-y-6">
      {/* Title */}
      <div>
        <h1 className="text-xl font-bold text-foreground">
          Experiments 5 &amp; 6 — Batch Ordering
        </h1>
        <p className="text-sm text-muted-foreground mt-1 max-w-3xl">
          <strong>Exp 5</strong> validates that batch ordering matters by comparing Oracle ordering
          (ideal easy-first sequence, requires gold labels) against Random ordering.
          <strong> Exp 6</strong> then compares three practical ordering strategies
          (Proximity, Difficulty, Connectivity) to find the best deployable approach.
        </p>
      </div>

      {/* Hypothesis */}
      <SectionCard title="Hypothesis">
        <div className="flex items-start gap-3">
          <Info className="w-4 h-4 text-blue-500 mt-0.5 shrink-0" />
          <div className="text-sm text-muted-foreground leading-relaxed">
            If <strong className="text-foreground">Oracle ordering significantly outperforms Random</strong>,
            then the order in which pairs are labeled matters — confident early predictions propagate
            via closure and condition later predictions. If confirmed, practical ordering strategies
            (Exp 6) may capture some of that gain without requiring gold labels.
          </div>
        </div>
      </SectionCard>

      {/* Setup */}
      <SectionCard title="Experiment Setup">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
          {[
            ['Pipeline', 'Closure'],
            ['Conflict Resolver', 'ILP + Confidence'],
            ['Confidence', 'OFF'],
            ['Model', 'GPT OSS 120B'],
          ].map(([label, value]) => (
            <div key={label}>
              <p className="text-muted-foreground text-xs uppercase tracking-wide">{label}</p>
              <p className="font-medium text-foreground mt-0.5">{value}</p>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* Strategy cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {STRATEGY_ORDER.map((id) => {
          const meta = STRATEGY_META[id]
          const run = getStrategyRun(id)
          const Icon = meta.icon
          const available = hasRealData(run)
          return (
            <SectionCard key={id} className="border-l-4" style={{ borderLeftColor: meta.color }}>
              <div className="flex items-start justify-between gap-2 mb-2">
                <div className="flex items-start gap-2">
                  <Icon className="w-4 h-4 mt-0.5 shrink-0" style={{ color: meta.color }} />
                  <h4 className="text-sm font-semibold text-foreground">{meta.label}</h4>
                </div>
                <span className="text-[10px] uppercase tracking-wide text-muted-foreground">
                  {meta.source}
                </span>
              </div>
              <p className="text-xs text-muted-foreground leading-relaxed">{meta.description}</p>
              <div className="mt-3 pt-3 border-t border-border/60 grid grid-cols-2 gap-2 text-center text-xs">
                <div>
                  <p className="text-muted-foreground">F1 Macro</p>
                  <p className="font-bold" style={{ color: meta.color }}>
                    {available ? fmt4(run.globalMetrics?.f1Macro) : '—'}
                  </p>
                </div>
                <div>
                  <p className="text-muted-foreground">Accuracy</p>
                  <p className="font-bold text-foreground">
                    {available ? fmt4(run.globalMetrics?.accuracy) : '—'}
                  </p>
                </div>
              </div>
            </SectionCard>
          )
        })}
      </div>

      {/* F1 at a glance */}
      <SectionCard title="F1 Macro at a Glance">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3 mb-6">
          {STRATEGY_ORDER.map((id) => {
            const meta = STRATEGY_META[id]
            const run = getStrategyRun(id)
            return (
              <KpiCard
                key={id}
                label={meta.label}
                value={hasRealData(run) ? fmt4(run.globalMetrics?.f1Macro) : '—'}
              />
            )
          })}
        </div>
        <ResponsiveContainer width="100%" height={220}>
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

// ─── Run tab helper ──────────────────────────────────────────────────────────

function StrategyRunTab({ id }) {
  const meta = STRATEGY_META[id]
  const run = getStrategyRun(id)

  if (!hasRealData(run)) {
    return <DataUnavailableNotice experiment={`Experiments 5 & 6 — ${meta.label} run (missing or empty results file)`} />
  }

  return (
    <RunPage
      run={run}
      title={`${meta.label} Ordering — ${meta.source}`}
      extraMetadata={[
        { label: 'Ordering', value: meta.label },
        { label: 'Source', value: meta.source },
      ]}
    />
  )
}

// ─── Comparison tab ──────────────────────────────────────────────────────────

function ComparisonTab() {
  const comparisonRuns = STRATEGY_ORDER
    .map((id) => {
      const meta = STRATEGY_META[id]
      const run = getStrategyRun(id)
      if (!hasRealData(run)) return null
      return { ...run, name: meta.label }
    })
    .filter(Boolean)

  const metricCols = [
    { key: 'globalMetrics.f1Macro',        label: 'F1 Macro' },
    { key: 'globalMetrics.accuracy',       label: 'Accuracy' },
    { key: 'globalMetrics.f1Micro',        label: 'F1 Micro' },
    { key: 'globalMetrics.precisionMacro', label: 'Precision Macro' },
    { key: 'globalMetrics.recallMacro',    label: 'Recall Macro' },
  ]

  return (
    <ComparisonPage
      title="Batch Ordering Strategy Comparison"
      description="All ordering strategies evaluated on the same split with identical upstream pipeline settings. Oracle is an upper bound (requires gold labels); Random is the shared baseline; Proximity, Difficulty, and Connectivity are the deployable strategies tested in Exp 6."
      runs={comparisonRuns}
      metricKeys={metricCols}
      chartMetricKeys={metricCols}
    />
  )
}

// ─── Main page ───────────────────────────────────────────────────────────────

const TABS = [
  { id: 'overview',     label: 'Overview' },
  { id: 'random',       label: 'Random' },
  { id: 'oracle',       label: 'Oracle' },
  { id: 'proximity',    label: 'Proximity' },
  { id: 'difficulty',   label: 'Difficulty' },
  { id: 'connectivity', label: 'Connectivity' },
  { id: 'comparison',   label: 'Comparison' },
]

export default function Exp56Page() {
  const [activeTab, setActiveTab] = useState('overview')

  const exp5Available = !!(exp56Data?.oracleRun || exp56Data?.randomRun)
  const exp6Runs = Array.isArray(exp56Data?.runs) ? exp56Data.runs : []
  const exp6Available = exp6Runs.length > 0

  if (!exp56Data || (!exp5Available && !exp6Available)) {
    return <DataUnavailableNotice experiment="Experiments 5 & 6" />
  }

  return (
    <div className="space-y-4">
      <TabBar tabs={TABS} activeTab={activeTab} onTabChange={setActiveTab} />

      {activeTab === 'overview'     && <OverviewTab />}
      {activeTab === 'random'       && <StrategyRunTab id="random" />}
      {activeTab === 'oracle'       && <StrategyRunTab id="oracle" />}
      {activeTab === 'proximity'    && <StrategyRunTab id="proximity" />}
      {activeTab === 'difficulty'   && <StrategyRunTab id="difficulty" />}
      {activeTab === 'connectivity' && <StrategyRunTab id="connectivity" />}
      {activeTab === 'comparison'   && <ComparisonTab />}
    </div>
  )
}
