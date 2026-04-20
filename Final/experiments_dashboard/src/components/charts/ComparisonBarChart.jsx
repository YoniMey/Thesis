import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'

/**
 * ComparisonBarChart — grouped bar chart comparing multiple metrics across runs.
 *
 * Props:
 *   data  - Array of row objects, each with an xKey property and one property per bar dataKey
 *   bars  - Array of { dataKey, name, color }
 *   xKey  - key to use for X-axis categories
 *   title - optional heading
 */
export default function ComparisonBarChart({ data, bars, xKey, title }) {
  if (!data || data.length === 0 || !bars || bars.length === 0) {
    return (
      <div className="text-sm text-muted-foreground text-center py-8">
        No comparison data available.
      </div>
    )
  }

  return (
    <div>
      {title && (
        <h4 className="text-sm font-semibold text-foreground mb-3">{title}</h4>
      )}
      <ResponsiveContainer width="100%" height={280}>
        <BarChart
          data={data}
          margin={{ top: 8, right: 16, bottom: 60, left: 0 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey={xKey}
            tick={{ fontSize: 10 }}
            angle={-20}
            textAnchor="end"
            interval={0}
            tickMargin={8}
          />
          <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
          <Tooltip
            formatter={(value, name) => [Number(value).toFixed(4), name]}
          />
          <Legend wrapperStyle={{ fontSize: 11, paddingTop: 12 }} />
          {bars.map((bar) => (
            <Bar
              key={bar.dataKey}
              dataKey={bar.dataKey}
              name={bar.name ?? bar.dataKey}
              fill={bar.color ?? '#6366f1'}
              radius={[3, 3, 0, 0]}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
