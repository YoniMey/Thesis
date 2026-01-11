import { useMemo } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  Cell
} from 'recharts';

const STATUS_COLORS = {
  TP: '#22c55e', // green
  TN: '#3b82f6', // blue
  FP: '#f97316', // orange
  FN: '#ef4444', // red
};

export default function IsolatedConfidenceChart({ entities, title = "Confidence by Status" }) {
  const chartData = useMemo(() => {
    if (!entities || entities.length === 0) return [];

    // Group by status and calculate average confidence
    const statusGroups = { TP: [], TN: [], FP: [], FN: [] };

    entities.forEach(entity => {
      const status = entity.status;
      const confidence = entity.confidence_score || entity.confidenceScore || 0;
      if (statusGroups[status] !== undefined) {
        statusGroups[status].push(confidence);
      }
    });

    return Object.entries(statusGroups).map(([status, confidences]) => ({
      status,
      count: confidences.length,
      avgConfidence: confidences.length > 0
        ? (confidences.reduce((a, b) => a + b, 0) / confidences.length * 100).toFixed(1)
        : 0,
      label: status === 'TP' ? 'True Positive'
        : status === 'TN' ? 'True Negative'
        : status === 'FP' ? 'False Positive'
        : 'False Negative'
    }));
  }, [entities]);

  if (!chartData || chartData.length === 0) {
    return (
      <div className="bg-card rounded-lg shadow p-4">
        <h3 className="text-sm font-medium text-muted-foreground mb-4">{title}</h3>
        <div className="h-64 flex items-center justify-center text-muted-foreground">
          No confidence data available
        </div>
      </div>
    );
  }

  return (
    <div className="bg-card rounded-lg shadow p-4">
      <h3 className="text-sm font-medium text-muted-foreground mb-4">{title}</h3>
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis
            dataKey="status"
            tick={{ fill: 'var(--muted-foreground)', fontSize: 12 }}
          />
          <YAxis
            tick={{ fill: 'var(--muted-foreground)', fontSize: 12 }}
            label={{ value: 'Count', angle: -90, position: 'insideLeft', fill: 'var(--muted-foreground)' }}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: 'var(--popover)',
              border: '1px solid var(--border)',
              borderRadius: '6px'
            }}
            formatter={(value, name, props) => {
              if (name === 'count') {
                return [`${value} entities`, 'Count'];
              }
              return [value, name];
            }}
            labelFormatter={(label) => {
              const item = chartData.find(d => d.status === label);
              return `${item?.label || label} (Avg Conf: ${item?.avgConfidence}%)`;
            }}
          />
          <Legend />
          <Bar dataKey="count" name="Entity Count">
            {chartData.map((entry, index) => (
              <Cell key={`cell-${index}`} fill={STATUS_COLORS[entry.status] || '#888'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="mt-4 grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
        {chartData.map(item => (
          <div key={item.status} className="flex items-center gap-2">
            <div
              className="w-3 h-3 rounded"
              style={{ backgroundColor: STATUS_COLORS[item.status] }}
            />
            <span className="text-muted-foreground">
              {item.status}: {item.count} ({item.avgConfidence}%)
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
