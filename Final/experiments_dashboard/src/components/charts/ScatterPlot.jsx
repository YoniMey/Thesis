import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
  Label,
} from 'recharts'

/**
 * ScatterPlot
 *
 * Props:
 *   data   - Array of objects containing xKey and yKey values
 *   xKey   - key for x-axis values
 *   yKey   - key for y-axis values
 *   xLabel - label string for x-axis
 *   yLabel - label string for y-axis
 *   title  - optional heading
 */
export default function ScatterPlot({ data, xKey, yKey, xLabel, yLabel, title }) {
  if (!data || data.length === 0) {
    return (
      <div className="text-sm text-muted-foreground text-center py-8">
        No scatter data available.
      </div>
    )
  }

  const CustomTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null
    const point = payload[0]?.payload ?? {}
    return (
      <div className="bg-white border border-border rounded-md px-3 py-2 text-xs shadow-md">
        {point.name && <p className="font-semibold mb-1">{point.name}</p>}
        <p>{xLabel ?? xKey}: <span className="font-mono">{Number(point[xKey]).toFixed(4)}</span></p>
        <p>{yLabel ?? yKey}: <span className="font-mono">{Number(point[yKey]).toFixed(4)}</span></p>
      </div>
    )
  }

  return (
    <div>
      {title && (
        <h4 className="text-sm font-semibold text-foreground mb-3">{title}</h4>
      )}
      <ResponsiveContainer width="100%" height={280}>
        <ScatterChart margin={{ top: 8, right: 16, bottom: 32, left: 16 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />

          <XAxis
            type="number"
            dataKey={xKey}
            domain={[0, 1]}
            tick={{ fontSize: 10 }}
            name={xLabel ?? xKey}
          >
            <Label value={xLabel ?? xKey} offset={-16} position="insideBottom" fontSize={11} />
          </XAxis>

          <YAxis
            type="number"
            dataKey={yKey}
            domain={[0, 1]}
            tick={{ fontSize: 10 }}
            name={yLabel ?? yKey}
          >
            <Label
              value={yLabel ?? yKey}
              angle={-90}
              position="insideLeft"
              offset={16}
              fontSize={11}
            />
          </YAxis>

          <Tooltip content={<CustomTooltip />} cursor={{ strokeDasharray: '3 3' }} />

          {/* Diagonal reference line y=x (perfect prediction) */}
          <ReferenceLine
            segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
            stroke="#94a3b8"
            strokeDasharray="5 3"
          />

          <Scatter data={data} fill="#6366f1" opacity={0.75} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}
