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
  
  // Helper to safely get metric from globalMetrics
  const getMetric = (key, altKeys = []) => {
    if (globalMetrics[key] !== undefined) return globalMetrics[key];
    for (const k of altKeys) {
        if (globalMetrics[k] !== undefined) return globalMetrics[k];
    }
    return 0;
  };
  
  // Extract Distance Metrics
  const distanceMetrics = globalMetrics.distanceAnalysis || {};
  const pointBiserial = distanceMetrics.pointBiserial;
  const hasDistanceMetrics = pointBiserial !== undefined;

  // Extract Correlation Metrics
  const correlationAnalysis = globalMetrics.correlationAnalysis || {};
  const tlinkCorrelation = correlationAnalysis.tlinkCount || [];
  const wordCorrelation = correlationAnalysis.wordCount || [];

  // Regular metrics
  const metrics = {
    accuracy: getMetric('accuracy'),
    f1Micro: getMetric('f1Micro', ['micro_f1']),
    f1Macro: getMetric('f1Macro', ['macro_f1']),
    precisionMacro: getMetric('precisionMacro', ['macro_precision']),
    recallMacro: getMetric('recallMacro', ['macro_recall']),
    precisionMicro: getMetric('precisionMicro', ['micro_precision']),
    recallMicro: getMetric('recallMicro', ['micro_recall']),
    perClassMetrics: getMetric('perClassMetrics', ['per_relation']) || {},
    confusionMatrix: globalMetrics.confusionMatrix || [] 
  };
  
  // @2 metrics (if available)
  const topKMetrics = globalMetrics.topKMetrics;
  const hasTopKMetrics = topKMetrics && 
    (topKMetrics.accuracy !== undefined || 
     (topKMetrics.perClassMetrics && Object.keys(topKMetrics.perClassMetrics).length > 0));
  
  // Prepare chart data (Doc-wise F1 and Acc)
  const chartData = documents.map(doc => ({
    name: doc.name.replace('.tml', ''),
    accuracy: doc.metrics.accuracy,
    f1: doc.metrics.f1Macro,
  })).sort((a, b) => b.f1 - a.f1); // Sort by F1 descending

  // Normalize per-class metrics (handles both {p,r,f1} and {precision,recall,f1})
  const normalizePerClass = (m = {}) => {
    const precision = m.p ?? m.precision ?? 0;
    const recall = m.r ?? m.recall ?? 0;
    const f1 = m.f1 ?? m.F1 ?? 0;
    const support = m.support ?? 0;
    return { precision, recall, f1, support };
  };

  // Prepare Per-Class Table Data (regular)
  const perClassRows = Object.entries(metrics.perClassMetrics || {}).map(([rel, m]) => {
    const norm = normalizePerClass(m);
    return {
      relation: rel,
      p: norm.precision,
      r: norm.recall,
      f1: norm.f1,
      support: norm.support
    };
  });

  // Prepare Per-Class Table Data (@2)
  const topKPerClassRows = topKMetrics?.perClassMetrics 
    ? Object.entries(topKMetrics.perClassMetrics).map(([rel, m]) => ({
        relation: rel,
        ...m
      }))
    : [];

  // Calculate missing metrics
  const totalPairs = globalMetrics.totalPairs || perClassRows.reduce((sum, row) => sum + (row.support || 0), 0);
  
  const precisionMacro = metrics.precisionMacro || (perClassRows.length > 0 
    ? perClassRows.reduce((sum, row) => sum + (row.p || 0), 0) / perClassRows.length 
    : 0);

  const recallMacro = metrics.recallMacro || (perClassRows.length > 0 
    ? perClassRows.reduce((sum, row) => sum + (row.r || 0), 0) / perClassRows.length 
    : 0);

  // Confusion Matrix Data (regular only)
  const labels = globalMetrics.relationLabels || ["BEFORE", "AFTER", "SIMULTANEOUS", "INCLUDES", "IS_INCLUDED", "VAGUE"];
  const matrix = metrics.confusionMatrix;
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
        <KpiCard label="Accuracy" value={(metrics.accuracy * 100).toFixed(1) + '%'} />
        <KpiCard label="Precision Macro" value={(metrics.precisionMacro * 100).toFixed(1) + '%'} />
        <KpiCard label="Recall Macro" value={(metrics.recallMacro * 100).toFixed(1) + '%'} />
        <KpiCard label="F1 Macro" value={(metrics.f1Macro * 100).toFixed(1) + '%'} />
        <KpiCard label="F1 Micro" value={(metrics.f1Micro * 100).toFixed(1) + '%'} />
        
        {/* New Micro Metrics */}
        <KpiCard label="Precision Micro" value={(metrics.precisionMicro * 100).toFixed(1) + '%'} />
        <KpiCard label="Recall Micro" value={(metrics.recallMicro * 100).toFixed(1) + '%'} />

        <KpiCard label="Total Docs" value={globalMetrics.totalDocs} />
        {/* <KpiCard label="Total Pairs" value={totalPairs} /> */}
        <KpiCard label="Total LLM Calls" value={globalMetrics.totalLLMCalls || "N/A"} />
        <KpiCard label="Total Time" value={globalMetrics.totalTime ? `${(globalMetrics.totalTime / 60).toFixed(1)}m` : 'N/A'} />
        {/* <KpiCard label="Avg Time" value={globalMetrics.totalTime ? `${(globalMetrics.totalTime / globalMetrics.totalDocs).toFixed(2)}s` : 'N/A'} /> */}
      </div>

      {/* New Distance Analysis Section */}
      {hasDistanceMetrics && (
        <div className="mt-4">
           <h3 className="text-lg font-semibold mb-2 text-primary/80">Distance & Correlation Analysis</h3>
           <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <KpiCard 
                label="Point-Biserial Correlation (r_pb)" 
                value={pointBiserial.toFixed(3)} 
                // tooltip="Correlation between distance and prediction correctness. Positive values mean correct predictions tend to be further apart (unlikely)."
              />
              <KpiCard 
                label="Avg Distance (Correct)" 
                value={distanceMetrics.avgDistCorrect.toFixed(1)} 
                // tooltip="Average character distance between entities for correct predictions."
              />
              <KpiCard 
                label="Avg Distance (Incorrect)" 
                value={distanceMetrics.avgDistIncorrect.toFixed(1)} 
                // tooltip="Average character distance between entities for incorrect predictions."
              />
           </div>
        </div>
      )}

      {/* Correlation Histograms */}
      {(tlinkCorrelation.length > 0 || wordCorrelation.length > 0) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-6">
            {tlinkCorrelation.length > 0 && (
                <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
                    <h3 className="text-lg font-semibold mb-4">Performance vs. # TLinks</h3>
                    <div className="h-80">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={tlinkCorrelation}>
                                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                                <XAxis dataKey="binName" />
                                <YAxis />
                                <Tooltip />
                                <Legend />
                                <Bar dataKey="f1Macro" fill="#8884d8" name="F1 Macro" />
                                <Bar dataKey="accuracy" fill="#82ca9d" name="Accuracy" />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            )}
            
            {wordCorrelation.length > 0 && (
                <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
                    <h3 className="text-lg font-semibold mb-4">Performance vs. Word Count</h3>
                    <div className="h-80">
                         <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={wordCorrelation}>
                                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                                <XAxis dataKey="binName" />
                                <YAxis />
                                <Tooltip />
                                <Legend />
                                <Bar dataKey="f1Macro" fill="#8884d8" name="F1 Macro" />
                                <Bar dataKey="accuracy" fill="#82ca9d" name="Accuracy" />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            )}
        </div>
      )}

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

      {/* @2 Metrics Section */}
      <div className="space-y-6 mt-8">
        <h2 className="text-2xl font-bold text-primary/80">@2 Metrics</h2>
        
        {hasTopKMetrics ? (
          <>
            {/* @2 KPI Cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-5 gap-4">
              <KpiCard label="Accuracy @2" value={((topKMetrics.accuracy || 0) * 100).toFixed(1) + '%'} />
              <KpiCard label="Precision Macro @2" value={((topKMetrics.precisionMacro || 0) * 100).toFixed(1) + '%'} />
              <KpiCard label="Recall Macro @2" value={((topKMetrics.recallMacro || 0) * 100).toFixed(1) + '%'} />
              <KpiCard label="F1 Macro @2" value={((topKMetrics.f1Macro || 0) * 100).toFixed(1) + '%'} />
              <KpiCard label="F1 Micro @2" value={((topKMetrics.f1Micro || 0) * 100).toFixed(1) + '%'} />
            </div>

            {/* @2 Per-Class Metrics Table */}
            {topKPerClassRows.length > 0 && (
              <div className="bg-white p-4 rounded-lg border border-border shadow-sm overflow-auto">
                <h3 className="text-lg font-semibold mb-4">Per-Class Metrics @2</h3>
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
                    {topKPerClassRows.map((row) => (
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
            )}
          </>
        ) : (
          <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4 text-yellow-800">
            <p>@2 metrics are not available yet. Run the migration script to compute them.</p>
          </div>
        )}
      </div>
    </div>
  );
}

function KpiCard({ label, value, tooltip }) {
    return (
        <div className="bg-white p-4 rounded-lg border border-border shadow-sm flex flex-col items-center justify-center text-center">
            <span className="text-2xl font-bold text-primary">{value}</span>
            <span className="text-xs text-muted-foreground uppercase tracking-wider mt-1">{label}</span>
            {tooltip && <span className="text-xs text-muted-foreground mt-1">{tooltip}</span>}
        </div>
    )
}

