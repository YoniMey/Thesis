import { useState, useMemo } from 'react'
import {
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts'
import { exp2Data } from '@/data/experimentsData'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import { cn } from '@/lib/utils'
import { FlaskConical, TrendingDown, Info } from 'lucide-react'

// ─── helpers ────────────────────────────────────────────────────────────────

const fmt3 = (v) => (typeof v === 'number' ? v.toFixed(3) : '—')
const fmtPct = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : '—')

/** Map bin index 0–9 to "0–10%", "10–20%", etc. */
const binLabel = (b) => `${b * 10}–${(b + 1) * 10}%`

// ─── sub-components ─────────────────────────────────────────────────────────

function ModeBadge({ mode }) {
  return mode === 'batch' ? (
    <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200">
      batch
    </span>
  ) : (
    <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-600 border border-slate-200">
      closure
    </span>
  )
}

function EceChange({ before, after }) {
  const reduction = ((before - after) / before) * 100
  return (
    <span className="text-sm font-semibold text-emerald-600">
      −{reduction.toFixed(1)}%
    </span>
  )
}

/**
 * A single reliability diagram (Before or After calibration).
 * Uses ComposedChart: Bar for avgAccuracy, Line for the ideal diagonal.
 */
function ReliabilityDiagram({ title, data, color = '#3b82f6' }) {
  // Build diagonal reference points: one per bin at (midpoint, midpoint)
  const diagonalData = data.map((d) => ({
    bin: d.bin,
    ideal: (d.bin + 0.5) / 10,
  }))

  // Merge diagonal into chart data
  const chartData = data.map((d, i) => ({
    label: binLabel(d.bin),
    avgAccuracy: d.avgAccuracy,
    ideal: diagonalData[i].ideal,
    avgConfidence: d.avgConfidence,
    count: d.count,
  }))

  const CustomTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null
    const entry = payload.find((p) => p.dataKey === 'avgAccuracy')
    const conf = payload.find((p) => p.dataKey === 'avgConfidence')
    const countVal = entry?.payload?.count
    return (
      <div className="bg-white border border-slate-200 rounded-md px-3 py-2 text-xs shadow-md">
        <p className="font-semibold mb-1">{label}</p>
        <p>Avg accuracy: <span className="font-mono">{entry ? entry.value.toFixed(3) : '—'}</span></p>
        {conf && <p>Avg confidence: <span className="font-mono">{conf.value.toFixed(3)}</span></p>}
        {countVal !== undefined && <p>Count: <span className="font-mono">{countVal}</span></p>}
      </div>
    )
  }

  return (
    <div>
      <p className="text-xs font-medium text-slate-600 mb-2">{title}</p>
      <ResponsiveContainer width="100%" height={180}>
        <ComposedChart data={chartData} margin={{ top: 4, right: 8, left: 0, bottom: 32 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="label"
            tick={{ fontSize: 9, fill: '#64748b' }}
            angle={-45}
            textAnchor="end"
            interval={0}
          />
          <YAxis
            domain={[0, 1]}
            tick={{ fontSize: 10, fill: '#64748b' }}
            width={32}
          />
          <Tooltip content={<CustomTooltip />} />
          <Bar dataKey="avgAccuracy" fill={color} radius={[2, 2, 0, 0]} opacity={0.85} />
          <Line
            dataKey="ideal"
            dot={false}
            stroke="#94a3b8"
            strokeDasharray="4 3"
            strokeWidth={1.5}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Card for a single calibrator showing ECE mini-stats + before/after diagrams */
function CalibratorCard({ calibrator }) {
  const { model, mode, eceBefore, eceAfter, reliabilityBefore, reliabilityAfter } = calibrator

  return (
    <SectionCard className="space-y-4">
      {/* Header */}
      <div className="flex items-center gap-3">
        <span className="text-sm font-semibold text-slate-800">{model}</span>
        <ModeBadge mode={mode} />
      </div>

      {/* Mini KPI row */}
      <div className="grid grid-cols-3 gap-3">
        <div className="text-center p-2 rounded-lg bg-slate-50 border border-slate-200">
          <p className="text-xs text-slate-500">ECE Before</p>
          <p className="text-base font-bold text-red-600 mt-0.5">{fmt3(eceBefore)}</p>
        </div>
        <div className="text-center p-2 rounded-lg bg-slate-50 border border-slate-200">
          <p className="text-xs text-slate-500">ECE After</p>
          <p className="text-base font-bold text-emerald-600 mt-0.5">{fmt3(eceAfter)}</p>
        </div>
        <div className="text-center p-2 rounded-lg bg-slate-50 border border-slate-200">
          <p className="text-xs text-slate-500">Reduction</p>
          <div className="mt-0.5">
            <EceChange before={eceBefore} after={eceAfter} />
          </div>
        </div>
      </div>

      {/* Side-by-side reliability diagrams */}
      <div className="grid grid-cols-2 gap-4">
        <ReliabilityDiagram
          title="Before Calibration"
          data={reliabilityBefore}
          color="#f87171"
        />
        <ReliabilityDiagram
          title="After Calibration"
          data={reliabilityAfter}
          color="#34d399"
        />
      </div>
      <p className="text-xs text-slate-400">
        Bars show average accuracy per confidence bin. Dashed line = perfect calibration (ideal
        diagonal). After calibration, bars should align more closely with the diagonal.
      </p>
    </SectionCard>
  )
}

// ─── tabs ────────────────────────────────────────────────────────────────────

function OverviewTab({ data }) {
  const { calibrators } = data

  const avgEceBefore = useMemo(
    () => calibrators.reduce((s, c) => s + c.eceBefore, 0) / calibrators.length,
    [calibrators],
  )
  const avgEceAfter = useMemo(
    () => calibrators.reduce((s, c) => s + c.eceAfter, 0) / calibrators.length,
    [calibrators],
  )
  const avgReductionPct = useMemo(
    () => ((avgEceBefore - avgEceAfter) / avgEceBefore) * 100,
    [avgEceBefore, avgEceAfter],
  )

  return (
    <div className="space-y-5">
      {/* Goal */}
      <SectionCard title="Goal">
        <p className="text-sm text-slate-600 leading-relaxed">
          Apply <strong>isotonic regression</strong> to map raw LLM confidence scores to calibrated
          probabilities, reducing Expected Calibration Error (ECE) so that a confidence of{' '}
          <em>p</em> corresponds to roughly <em>p</em> accuracy across held-out pairs.
        </p>
      </SectionCard>

      {/* Setup */}
      <SectionCard title="Experimental Setup">
        <dl className="grid grid-cols-1 sm:grid-cols-2 gap-y-2 gap-x-8 text-sm">
          {[
            ['Calibrators trained', '4 total: {GPT OSS 120B, DeepSeek V3.2} × {batch, closure}'],
            ['Train split', 'First 7 val documents'],
            ['Test split', 'Last 3 val documents'],
            ['Method', 'Isotonic regression (sklearn)'],
            ['ECE definition', 'Weighted mean |accuracy − confidence| per bin'],
            ['Usage in pipeline', 'Batch calibrators only — closure calibrators trained but not used'],
          ].map(([k, v]) => (
            <div key={k} className="flex flex-col">
              <dt className="font-medium text-slate-700">{k}</dt>
              <dd className="text-slate-500">{v}</dd>
            </div>
          ))}
        </dl>
      </SectionCard>

      {/* KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <KpiCard
          label="Avg ECE Before"
          value={fmt3(avgEceBefore)}
          tooltip="Average Expected Calibration Error across all 4 calibrators before isotonic regression"
        />
        <KpiCard
          label="Avg ECE After"
          value={fmt3(avgEceAfter)}
          tooltip="Average Expected Calibration Error across all 4 calibrators after isotonic regression"
        />
        <KpiCard
          label="Avg ECE Reduction"
          value={`${avgReductionPct.toFixed(1)}%`}
          icon={TrendingDown}
          tooltip="Percentage reduction in average ECE after applying isotonic regression calibration"
        />
      </div>

      {/* Note */}
      <div className="flex gap-3 p-4 rounded-lg bg-amber-50 border border-amber-200">
        <Info size={16} className="text-amber-600 mt-0.5 shrink-0" />
        <p className="text-sm text-amber-800">
          <strong>Note:</strong> All final experiments use the <em>batch</em> calibrators only.
          Closure calibrators are trained and evaluated here for completeness, but are not applied
          downstream.
        </p>
      </div>
    </div>
  )
}

function CalibrationResultsTab({ data }) {
  const { calibrators } = data

  return (
    <div className="space-y-5">
      <p className="text-sm text-slate-600">
        Each card shows ECE before and after isotonic regression, with reliability diagrams
        comparing the confidence–accuracy alignment. The dashed diagonal represents perfect
        calibration.
      </p>
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {calibrators.map((cal) => (
          <CalibratorCard key={`${cal.model}-${cal.mode}`} calibrator={cal} />
        ))}
      </div>
    </div>
  )
}

function TestCorrelationTab({ data }) {
  const { testCorrelation } = data
  const { confidenceVsCorrectness, calibrationGain } = testCorrelation

  return (
    <div className="space-y-5">
      {/* KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <KpiCard
          label="Confidence vs Correctness Correlation"
          value={confidenceVsCorrectness.toFixed(2)}
          icon={TrendingDown}
          tooltip="Spearman correlation between calibrated confidence scores and whether predictions were correct on the test split"
        />
        <KpiCard
          label="Calibration Gain"
          value={calibrationGain.toFixed(2)}
          icon={TrendingDown}
          tooltip="Average ECE reduction ratio (eceAfter / eceBefore) across all calibrators on the test split"
        />
      </div>

      {/* Interpretation */}
      <SectionCard title="Findings">
        <div className="space-y-3 text-sm text-slate-600 leading-relaxed">
          <p>
            Post-calibration confidence scores show a{' '}
            <strong>Spearman correlation of {confidenceVsCorrectness.toFixed(2)}</strong> with
            binary correctness on the held-out test documents, confirming that calibrated scores
            meaningfully rank the model's certainty.
          </p>
          <p>
            The calibration gain of{' '}
            <strong className="text-emerald-700">{calibrationGain.toFixed(2)}</strong> indicates
            that isotonic regression roughly halves the ECE, with larger improvements observed on
            the batch extractors (which are used downstream).
          </p>
          <p>
            Closure-mode calibrators achieve slightly lower absolute ECE because closure inference
            aggregates confidence across chains, naturally smoothing extreme scores before
            calibration is applied.
          </p>
        </div>
      </SectionCard>

      {/* Conclusion */}
      <div className="flex gap-3 p-4 rounded-lg bg-emerald-50 border border-emerald-200">
        <Info size={16} className="text-emerald-700 mt-0.5 shrink-0" />
        <div className="text-sm text-emerald-800 space-y-1">
          <p className="font-semibold">Conclusion</p>
          <p>
            Isotonic regression calibration is effective for both models and both extraction modes.
            The calibrated batch extractors are carried forward into all downstream experiments.
            Confidence scores post-calibration are reliable enough to be used as weights in
            conflict resolution (Exp 3) and as VAGUE-threshold signals (Exp 7).
          </p>
        </div>
      </div>
    </div>
  )
}

// ─── page ────────────────────────────────────────────────────────────────────

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'calibration', label: 'Calibration Results' },
  { id: 'correlation', label: 'Test Correlation' },
]

export default function Exp2Page() {
  const [activeTab, setActiveTab] = useState('overview')

  if (!exp2Data) {
    return (
      <div className="max-w-5xl mx-auto space-y-6 p-6">
        <DataUnavailableNotice experiment="Experiment 2" />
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
            Experiment 2 — Confidence Calibration Training
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Preparatory · Isotonic regression calibration for raw LLM confidence scores (4
            calibrators)
          </p>
        </div>
      </div>

      {/* Tab bar */}
      <TabBar tabs={TABS} activeTab={activeTab} onTabChange={setActiveTab} />

      {/* Tab content */}
      {activeTab === 'overview' && <OverviewTab data={exp2Data} />}
      {activeTab === 'calibration' && <CalibrationResultsTab data={exp2Data} />}
      {activeTab === 'correlation' && <TestCorrelationTab data={exp2Data} />}
    </div>
  )
}
