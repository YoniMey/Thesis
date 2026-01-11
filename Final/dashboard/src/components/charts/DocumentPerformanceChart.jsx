import React, { useState, useMemo } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import { getMetrics } from '@/lib/metrics';

export default function DocumentPerformanceChart({ documents, metricsVariant, isIsolated = false }) {
  const [sortType, setSortType] = useState('f1');
  const [visibleMetrics, setVisibleMetrics] = useState(
    isIsolated
      ? { f1: true, accuracy: true, precision: false, recall: false }
      : { f1: true, accuracy: true, unknownPct: true, timexPct: false }
  );

  const chartData = useMemo(() => {
    if (!documents || !Array.isArray(documents) || documents.length === 0) {
      return [];
    }

    if (isIsolated) {
      // Isolated mode: use binary classification metrics
      return documents.map(doc => {
        const metrics = doc.metrics || {};
        const docName = doc.name || doc.id || 'Unknown';
        return {
          name: docName.replace('.tml', ''),
          accuracy: metrics.accuracy || 0,
          f1: metrics.f1 || 0,
          precision: metrics.precision || 0,
          recall: metrics.recall || 0,
          numEntities: doc.num_entities || 0
        };
      }).sort((a, b) => {
        if (sortType === 'f1') return b.f1 - a.f1;
        if (sortType === 'accuracy') return b.accuracy - a.accuracy;
        if (sortType === 'precision') return b.precision - a.precision;
        if (sortType === 'recall') return b.recall - a.recall;
        return 0;
      });
    }

    // Standard closure/pairs mode
    return documents.map(doc => {
      const docM = getMetrics(doc.metrics, metricsVariant);
      const pairs = doc.pairs || [];
      const totalPairs = pairs.length;

      const unknownPairs = pairs.filter(p =>
        p.goldRelation === 'UNKNOWN' || p.goldRelation === 'UNKNOWN_START_POINT'
      ).length;
      const unknownPct = totalPairs > 0 ? (unknownPairs / totalPairs) * 100 : 0;

      const numEvents = doc.metadata?.numEvents || 0;
      const numTimexes = doc.metadata?.numTimexes || 0;
      const totalEntities = numEvents + numTimexes;
      const timexPct = totalEntities > 0 ? (numTimexes / totalEntities) * 100 : 0;

      const docName = doc.name || doc.id || 'Unknown';
      return {
        name: docName.replace('.tml', ''),
        accuracy: docM.accuracy || 0,
        f1: docM.f1Macro || 0,
        unknownPct,
        timexPct,
        totalPairs
      };
    }).sort((a, b) => {
      if (sortType === 'f1') return b.f1 - a.f1;
      if (sortType === 'accuracy') return b.accuracy - a.accuracy;
      if (sortType === 'unknown_pct') return b.unknownPct - a.unknownPct;
      if (sortType === 'timex_pct') return b.timexPct - a.timexPct;
      return 0;
    });
  }, [documents, metricsVariant, sortType, isIsolated]);

  // Handle empty data
  if (!chartData || chartData.length === 0) {
    return (
      <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
        <h3 className="text-lg font-semibold mb-4">Document Performance</h3>
        <div className="h-80 flex items-center justify-center text-muted-foreground">
          No document data available
        </div>
      </div>
    );
  }

  // Render isolated mode chart
  if (isIsolated) {
    return (
      <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
        <div className="flex justify-between items-center mb-4 flex-wrap gap-2">
          <h3 className="text-lg font-semibold">Document Performance (Isolation)</h3>
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2 text-xs">
              <label className="flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={visibleMetrics.f1}
                  onChange={(e) => setVisibleMetrics({ ...visibleMetrics, f1: e.target.checked })}
                /> F1
              </label>
              <label className="flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={visibleMetrics.accuracy}
                  onChange={(e) => setVisibleMetrics({ ...visibleMetrics, accuracy: e.target.checked })}
                /> Acc
              </label>
              <label className="flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={visibleMetrics.precision}
                  onChange={(e) => setVisibleMetrics({ ...visibleMetrics, precision: e.target.checked })}
                /> Prec
              </label>
              <label className="flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={visibleMetrics.recall}
                  onChange={(e) => setVisibleMetrics({ ...visibleMetrics, recall: e.target.checked })}
                /> Recall
              </label>
            </div>

            <div className="flex items-center gap-2">
              <span className="text-xs text-muted-foreground">Sort by:</span>
              <select
                value={sortType}
                onChange={(e) => setSortType(e.target.value)}
                className="text-xs border rounded px-2 py-1 bg-white"
              >
                <option value="f1">F1 Score</option>
                <option value="accuracy">Accuracy</option>
                <option value="precision">Precision</option>
                <option value="recall">Recall</option>
              </select>
            </div>
          </div>
        </div>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="name" hide />
              <YAxis yAxisId="left" orientation="left" stroke="#8884d8" domain={[0, 1]} tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
              <Tooltip
                formatter={(value, name) => `${(value * 100).toFixed(1)}%`}
                labelFormatter={(label) => `Doc: ${label}`}
              />
              <Legend />
              {visibleMetrics.f1 && <Bar yAxisId="left" dataKey="f1" fill="#8884d8" name="F1 Score" />}
              {visibleMetrics.accuracy && <Bar yAxisId="left" dataKey="accuracy" fill="#82ca9d" name="Accuracy" />}
              {visibleMetrics.precision && <Bar yAxisId="left" dataKey="precision" fill="#f59e0b" name="Precision" />}
              {visibleMetrics.recall && <Bar yAxisId="left" dataKey="recall" fill="#ec4899" name="Recall" />}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    );
  }

  // Standard closure/pairs mode chart
  return (
    <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
      <div className="flex justify-between items-center mb-4 flex-wrap gap-2">
        <h3 className="text-lg font-semibold">Document Performance</h3>
        <div className="flex items-center gap-4">
          {/* Checkboxes for visibility */}
          <div className="flex items-center gap-2 text-xs">
            <label className="flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={visibleMetrics.f1}
                onChange={(e) => setVisibleMetrics({ ...visibleMetrics, f1: e.target.checked })}
              /> F1
            </label>
            <label className="flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={visibleMetrics.accuracy}
                onChange={(e) => setVisibleMetrics({ ...visibleMetrics, accuracy: e.target.checked })}
              /> Acc
            </label>
            <label className="flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={visibleMetrics.unknownPct}
                onChange={(e) => setVisibleMetrics({ ...visibleMetrics, unknownPct: e.target.checked })}
              /> %UNK
            </label>
            <label className="flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={visibleMetrics.timexPct}
                onChange={(e) => setVisibleMetrics({ ...visibleMetrics, timexPct: e.target.checked })}
              /> %Timex
            </label>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs text-muted-foreground">Sort by:</span>
            <select
              value={sortType}
              onChange={(e) => setSortType(e.target.value)}
              className="text-xs border rounded px-2 py-1 bg-white"
            >
              <option value="f1">F1 Score</option>
              <option value="accuracy">Accuracy</option>
              <option value="unknown_pct">% UNKNOWN</option>
              <option value="timex_pct">% Timex</option>
            </select>
          </div>
        </div>
      </div>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" hide />
            <YAxis yAxisId="left" orientation="left" stroke="#8884d8" />
            <YAxis yAxisId="right" orientation="right" stroke="#ff7300" tickFormatter={v => `${v.toFixed(0)}%`} />
            <Tooltip
              formatter={(value, name) => {
                if (name === '% UNKNOWN' || name === '% Timex') return `${value.toFixed(1)}%`;
                if (name === 'Accuracy' || name === 'F1 Score') return `${(value * 100).toFixed(1)}%`;
                return value;
              }}
              labelFormatter={(label) => `Doc: ${label}`}
            />
            <Legend />
            {visibleMetrics.f1 && <Bar yAxisId="left" dataKey="f1" fill="#8884d8" name="F1 Score" />}
            {visibleMetrics.accuracy && <Bar yAxisId="left" dataKey="accuracy" fill="#82ca9d" name="Accuracy" />}
            {visibleMetrics.unknownPct && <Bar yAxisId="right" dataKey="unknownPct" fill="#ff7300" name="% UNKNOWN" opacity={0.6} />}
            {visibleMetrics.timexPct && <Bar yAxisId="right" dataKey="timexPct" fill="#3b82f6" name="% Timex" opacity={0.6} />}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
