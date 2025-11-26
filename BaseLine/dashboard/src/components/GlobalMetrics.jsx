import React from 'react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  Cell
} from 'recharts';

const HEATMAP_COLORS = [
  '#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#08519c', '#08306b'
];

const getColor = (val, max) => {
  if (val === 0) return '#ffffff';
  const index = Math.min(Math.floor((val / max) * (HEATMAP_COLORS.length - 1)), HEATMAP_COLORS.length - 1);
  return HEATMAP_COLORS[index];
};

export default function GlobalMetrics({ experiment }) {
  if (!experiment) return null;

  const { globalMetrics, documents } = experiment;
  
  // Prepare chart data (Doc-wise F1 and Acc)
  const chartData = documents.map(doc => ({
    name: doc.name.replace('.tml', ''),
    accuracy: doc.metrics.accuracy,
    f1: doc.metrics.f1Macro,
  })).sort((a, b) => b.f1 - a.f1); // Sort by F1 descending

  // Prepare Per-Class Table Data
  const perClassRows = Object.entries(globalMetrics.perClassMetrics || {}).map(([rel, m]) => ({
    relation: rel,
    ...m
  }));

  // Calculate missing metrics
  const totalPairs = globalMetrics.totalPairs || perClassRows.reduce((sum, row) => sum + (row.support || 0), 0);
  
  const precisionMacro = perClassRows.length > 0 
    ? perClassRows.reduce((sum, row) => sum + (row.p || 0), 0) / perClassRows.length 
    : 0;

  const recallMacro = perClassRows.length > 0 
    ? perClassRows.reduce((sum, row) => sum + (row.r || 0), 0) / perClassRows.length 
    : 0;

  // Confusion Matrix Data
  const labels = globalMetrics.relationLabels || ["BEFORE", "AFTER", "SIMULTANEOUS", "INCLUDES", "IS_INCLUDED", "VAGUE"];
  const matrix = globalMetrics.confusionMatrix || [];
  const flatMatrix = [];
  let maxVal = 0;
  
  matrix.forEach((row, i) => {
    row.forEach((val, j) => {
      if (val > maxVal) maxVal = val;
      flatMatrix.push({ x: j, y: i, val });
    });
  });

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-4">
        <KpiCard label="Accuracy" value={(globalMetrics.accuracy * 100).toFixed(1) + '%'} />
        <KpiCard label="Precision Macro" value={(precisionMacro * 100).toFixed(1) + '%'} />
        <KpiCard label="Recall Macro" value={(recallMacro * 100).toFixed(1) + '%'} />
        <KpiCard label="F1 Macro" value={(globalMetrics.f1Macro * 100).toFixed(1) + '%'} />
        <KpiCard label="F1 Micro" value={(globalMetrics.f1Micro * 100).toFixed(1) + '%'} />
        <KpiCard label="Total Docs" value={globalMetrics.totalDocs} />
        <KpiCard label="Total Pairs" value={totalPairs} />
        <KpiCard label="Avg Time" value={globalMetrics.totalTime ? `${(globalMetrics.totalTime / globalMetrics.totalDocs).toFixed(2)}s` : 'N/A'} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Global Performance Chart */}
        <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
            <h3 className="text-lg font-semibold mb-4">Document Performance</h3>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" hide />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="f1" fill="#8884d8" name="F1 Score" />
                  <Bar dataKey="accuracy" fill="#82ca9d" name="Accuracy" />
                </BarChart>
              </ResponsiveContainer>
            </div>
        </div>

        {/* Per Class Metrics Table */}
        <div className="bg-white p-4 rounded-lg border border-border shadow-sm overflow-auto">
            <h3 className="text-lg font-semibold mb-4">Per-Class Metrics</h3>
            <table className="w-full text-sm text-left">
              <thead className="bg-secondary text-secondary-foreground">
                <tr>
                  <th className="p-2 rounded-l">Relation</th>
                  <th className="p-2">Precision</th>
                  <th className="p-2">Recall</th>
                  <th className="p-2">F1</th>
                  <th className="p-2 rounded-r">Support</th>
                </tr>
              </thead>
              <tbody>
                {perClassRows.map((row) => (
                  <tr key={row.relation} className="border-b last:border-0">
                    <td className="p-2 font-medium">{row.relation}</td>
                    <td className="p-2">{(row.p * 100).toFixed(1)}%</td>
                    <td className="p-2">{(row.r * 100).toFixed(1)}%</td>
                    <td className="p-2">{(row.f1 * 100).toFixed(1)}%</td>
                    <td className="p-2">{row.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
        </div>
      </div>

      {/* Global Confusion Matrix */}
      <div className="bg-white p-6 rounded-lg border border-border shadow-sm">
        <h3 className="text-lg font-semibold mb-4">Aggregate Confusion Matrix (Rows: Gold, Cols: Pred)</h3>
        <div className="overflow-auto flex justify-center">
            <div className="grid gap-1" style={{ gridTemplateColumns: `auto repeat(${labels.length}, minmax(60px, 1fr))` }}>
                {/* Header Row */}
                <div className="font-bold"></div>
                {labels.map((l, i) => (
                    <div key={i} className="text-xs font-bold text-center p-1 truncate" title={l}>{l.substring(0, 4)}</div>
                ))}
                
                {/* Rows */}
                {labels.map((goldLabel, i) => (
                    <React.Fragment key={i}>
                        <div className="text-xs font-bold flex items-center justify-end pr-2 truncate" title={goldLabel}>{goldLabel.substring(0, 7)}</div>
                        {labels.map((predLabel, j) => {
                             const val = matrix[i] ? matrix[i][j] : 0;
                             return (
                                <div 
                                    key={`${i}-${j}`} 
                                    className="h-10 flex items-center justify-center text-xs border rounded"
                                    style={{ backgroundColor: getColor(val, maxVal), color: val > maxVal/2 ? 'white' : 'black' }}
                                    title={`Gold: ${goldLabel}, Pred: ${predLabel}, Count: ${val}`}
                                >
                                    {val}
                                </div>
                             )
                        })}
                    </React.Fragment>
                ))}
            </div>
        </div>
      </div>
    </div>
  );
}

function KpiCard({ label, value }) {
    return (
        <div className="bg-white p-4 rounded-lg border border-border shadow-sm flex flex-col items-center justify-center text-center">
            <span className="text-2xl font-bold text-primary">{value}</span>
            <span className="text-xs text-muted-foreground uppercase tracking-wider mt-1">{label}</span>
        </div>
    )
}

