import { useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
  ResponsiveContainer,
} from 'recharts'
import { cn } from '@/lib/utils'

const METRIC_OPTIONS = [
  { key: 'f1Macro',  label: 'F1 Macro' },
  { key: 'f1Micro',  label: 'F1 Micro' },
  { key: 'accuracy', label: 'Accuracy' },
]

/**
 * DocumentPerformanceChart
 *
 * Props:
 *   documents - Array of { name, f1Macro, f1Micro, accuracy, ... }
 *   metric    - initial metric; defaults to 'f1Macro'
 */
export default function DocumentPerformanceChart({ documents, metric = 'f1Macro' }) {
  const [activeMetric, setActiveMetric] = useState(metric)

  if (!documents || documents.length === 0) {
    return (
      <div className="text-sm text-muted-foreground text-center py-8">
        No document performance data available.
      </div>
    )
  }

  const activeLabel = METRIC_OPTIONS.find((o) => o.key === activeMetric)?.label ?? activeMetric
  const sorted = [...documents].sort((a, b) => (b[activeMetric] ?? 0) - (a[activeMetric] ?? 0))

  const values = sorted.map((d) => d[activeMetric] ?? 0).filter(Number.isFinite)
  const mean = values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0

  function barColor(value) {
    if (value > 0.7) return '#22c55e'
    if (value >= 0.5) return '#f59e0b'
    return '#ef4444'
  }

  const CustomTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null
    const d = payload[0].payload
    return (
      <div className="bg-white border border-border rounded-md px-3 py-2 text-xs shadow-md">
        <p className="font-semibold mb-1">{d.name}</p>
        <p>{activeLabel}: <span className="font-mono">{d[activeMetric] != null ? Number(d[activeMetric]).toFixed(4) : '—'}</span></p>
      </div>
    )
  }

  return (
    <div>
      <div className="flex justify-end mb-3">
        <div className="inline-flex items-center rounded-full border border-border bg-muted/40 p-0.5 text-xs">
          {METRIC_OPTIONS.map((opt) => (
            <button
              key={opt.key}
              type="button"
              onClick={() => setActiveMetric(opt.key)}
              className={cn(
                'px-3 py-1 rounded-full transition-colors',
                activeMetric === opt.key
                  ? 'bg-white text-foreground shadow-sm font-medium'
                  : 'text-muted-foreground hover:text-foreground',
              )}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <ResponsiveContainer width="100%" height={280}>
        <BarChart
          data={sorted}
          margin={{ top: 8, right: 16, bottom: 60, left: 0 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="name"
            tick={{ fontSize: 9 }}
            angle={-45}
            textAnchor="end"
            interval={0}
          />
          <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
          <Tooltip content={<CustomTooltip />} />

          <ReferenceLine
            y={mean}
            stroke="#6366f1"
            strokeDasharray="5 3"
            label={{
              value: `Mean: ${mean.toFixed(3)}`,
              position: 'insideTopRight',
              fontSize: 10,
              fill: '#6366f1',
            }}
          />

          <Bar dataKey={activeMetric} isAnimationActive={false} radius={[3, 3, 0, 0]}>
            {sorted.map((entry, index) => (
              <Cell key={index} fill={barColor(entry[activeMetric] ?? 0)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
