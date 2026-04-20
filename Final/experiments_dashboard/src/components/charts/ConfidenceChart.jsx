import {
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
} from 'recharts'

/**
 * ConfidenceChart — calibration reliability diagram.
 *
 * Props:
 *   bins  - Array of { binLabel, correct, wrong, accuracy }
 *   ece   - Expected Calibration Error (number 0-1)
 *   title - optional string
 */
export default function ConfidenceChart({ bins, ece, title }) {
  const hasData = Array.isArray(bins) && bins.length > 0 && bins.some((b) => b.count > 0)
  if (!hasData) {
    return (
      <div className="text-sm text-muted-foreground text-center py-8">
        No calibration data available.
      </div>
    )
  }

  return (
    <div>
      {title && (
        <h4 className="text-sm font-semibold text-foreground mb-1">{title}</h4>
      )}
      {ece !== undefined && ece !== null && (
        <p className="text-xs text-muted-foreground mb-3">
          ECE: <span className="font-mono font-semibold text-foreground">{Number(ece).toFixed(4)}</span>
        </p>
      )}

      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={bins} margin={{ top: 8, right: 40, bottom: 40, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />

          <XAxis
            dataKey="range"
            tick={{ fontSize: 10 }}
            label={{ value: 'Confidence Bin', position: 'insideBottom', offset: -8, fontSize: 11 }}
          />

          {/* Left Y-axis: counts */}
          <YAxis
            yAxisId="left"
            tick={{ fontSize: 10 }}
            label={{ value: 'Count', angle: -90, position: 'insideLeft', offset: 10, fontSize: 11 }}
          />

          {/* Right Y-axis: accuracy 0-1 */}
          <YAxis
            yAxisId="right"
            orientation="right"
            domain={[0, 1]}
            tick={{ fontSize: 10 }}
            label={{ value: 'Accuracy', angle: 90, position: 'insideRight', offset: 10, fontSize: 11 }}
          />

          <Tooltip
            formatter={(value, name) => {
              if (name === 'Accuracy') return [Number(value).toFixed(3), name]
              return [value, name]
            }}
          />
          <Legend wrapperStyle={{ fontSize: 11, paddingTop: 16 }} />

          {/* Stacked bars */}
          <Bar yAxisId="left" dataKey="correct" name="Correct" stackId="a" fill="#22c55e" />
          <Bar yAxisId="left" dataKey="wrong"   name="Wrong"   stackId="a" fill="#f87171" />

          {/* Accuracy line */}
          <Line
            yAxisId="right"
            type="monotone"
            dataKey="accuracy"
            name="Accuracy"
            stroke="#2563eb"
            strokeWidth={2}
            dot={{ r: 3 }}
            activeDot={{ r: 5 }}
          />

          {/* Perfect calibration diagonal reference — approximate using a fixed line at y=midpoint of each bin.
              Since recharts ReferenceLine can't draw a diagonal across both axes easily, we add a static
              reference line at 0.5 to indicate the midpoint, and describe the diagonal in the legend. */}
          <ReferenceLine
            yAxisId="right"
            stroke="#94a3b8"
            strokeDasharray="4 4"
            segment={[
              { x: bins[0]?.range, y: 0 },
              { x: bins[bins.length - 1]?.range, y: 1 },
            ]}
            label={{ value: 'Perfect', position: 'insideTopRight', fontSize: 10, fill: '#94a3b8' }}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  )
}
