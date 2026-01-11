import React from 'react';
import { normalizePerClass } from '@/lib/metrics';

export default function PerClassMetricsTable({ perClassMetrics, title = "Per-Class Metrics" }) {
  if (!perClassMetrics || Object.keys(perClassMetrics).length === 0) {
    return (
      <div className="text-muted-foreground text-sm p-4 text-center">
        No per-class metrics available.
      </div>
    );
  }

  const rows = Object.entries(perClassMetrics).map(([relation, m]) => {
    const norm = normalizePerClass(m);
    return {
      relation,
      precision: norm.precision,
      recall: norm.recall,
      f1: norm.f1,
      support: norm.support
    };
  }).sort((a, b) => b.support - a.support);

  return (
    <div className="bg-white p-4 rounded-lg border border-border shadow-sm overflow-auto">
      <h3 className="text-lg font-semibold mb-4">{title}</h3>
      <table className="w-full text-sm text-left">
        <thead className="bg-secondary text-secondary-foreground">
          <tr>
            <th className="p-2 rounded-l">Relation</th>
            <th className="p-2 text-center">Precision</th>
            <th className="p-2 text-center">Recall</th>
            <th className="p-2 text-center">F1</th>
            <th className="p-2 text-center rounded-r">Support</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.relation} className="border-b last:border-0 hover:bg-muted/50">
              <td className="p-2 font-medium">{row.relation}</td>
              <td className="p-2 text-center">{(row.precision * 100).toFixed(1)}%</td>
              <td className="p-2 text-center">{(row.recall * 100).toFixed(1)}%</td>
              <td className="p-2 text-center font-semibold">{(row.f1 * 100).toFixed(1)}%</td>
              <td className="p-2 text-center text-muted-foreground">{row.support}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
