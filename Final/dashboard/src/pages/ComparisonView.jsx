import React, { useState, useMemo } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import { AlertTriangle } from 'lucide-react';
import { useAppContext } from '../App';
import { getMetrics } from '@/lib/metrics';
import { cn } from '@/lib/utils';

export default function ComparisonView() {
  const { experiments, metricsVariant } = useAppContext();
  const [drillDownState, setDrillDownState] = useState(null);

  // Compute consistency analysis
  const consistencyData = useMemo(() => {
    if (experiments.length < 2) return null;

    // Get all unique pair keys across all experiments
    const pairResults = new Map(); // pairKey -> { expResults: Map<expId, correct/wrong>, gold, pred[] }

    experiments.forEach(exp => {
      exp.documents?.forEach(doc => {
        doc.pairs?.forEach(pair => {
          const pairKey = `${doc.name}|${pair.entity1?.id}|${pair.entity2?.id}`;
          const isCorrect = pair.goldRelation === pair.predRelation;

          if (!pairResults.has(pairKey)) {
            pairResults.set(pairKey, {
              docName: doc.name,
              entity1: pair.entity1,
              entity2: pair.entity2,
              gold: pair.goldRelation,
              expResults: new Map()
            });
          }

          pairResults.get(pairKey).expResults.set(exp.id, {
            correct: isCorrect,
            pred: pair.predRelation
          });
        });
      });
    });

    // Build histogram: how many pairs are correct in X out of N experiments
    const histogram = new Array(experiments.length + 1).fill(0);
    const pairsAtLevel = new Array(experiments.length + 1).fill(null).map(() => []);

    pairResults.forEach((data, pairKey) => {
      const correctCount = Array.from(data.expResults.values()).filter(r => r.correct).length;
      histogram[correctCount]++;
      pairsAtLevel[correctCount].push({ pairKey, ...data });
    });

    return {
      histogram: histogram.map((count, level) => ({
        level: `${level}/${experiments.length}`,
        count,
        pairs: pairsAtLevel[level]
      })),
      totalPairs: pairResults.size
    };
  }, [experiments]);

  // Document comparison table
  const documentComparison = useMemo(() => {
    const docMap = new Map(); // docName -> { metrics per experiment }

    experiments.forEach(exp => {
      exp.documents?.forEach(doc => {
        if (!docMap.has(doc.name)) {
          docMap.set(doc.name, { name: doc.name, experiments: {} });
        }
        const metrics = getMetrics(doc.metrics, metricsVariant);
        docMap.get(doc.name).experiments[exp.id] = {
          accuracy: metrics.accuracy,
          f1Macro: metrics.f1Macro,
          modelName: exp.modelName
        };
      });
    });

    // Calculate average metrics and difficulty score (variance)
    return Array.from(docMap.values()).map(doc => {
      const accValues = Object.values(doc.experiments).map(e => e.accuracy).filter(v => v != null);
      const f1Values = Object.values(doc.experiments).map(e => e.f1Macro).filter(v => v != null);

      const avgAcc = accValues.length > 0 ? accValues.reduce((a, b) => a + b, 0) / accValues.length : 0;
      const avgF1 = f1Values.length > 0 ? f1Values.reduce((a, b) => a + b, 0) / f1Values.length : 0;

      // Calculate variance as difficulty indicator
      const accVariance = accValues.length > 1
        ? accValues.reduce((sum, val) => sum + Math.pow(val - avgAcc, 2), 0) / accValues.length
        : 0;

      return {
        ...doc,
        avgAccuracy: avgAcc,
        avgF1: avgF1,
        variance: accVariance,
        difficulty: accVariance // Higher variance = more difficult
      };
    }).sort((a, b) => b.difficulty - a.difficulty);
  }, [experiments, metricsVariant]);

  if (!experiments || experiments.length < 2) {
    return (
      <div className="flex flex-col items-center justify-center p-12 text-center min-h-[400px]">
        <AlertTriangle className="w-16 h-16 text-muted-foreground mb-4" />
        <p className="text-lg font-medium text-foreground mb-2">
          Need at least 2 experiments for comparison
        </p>
        <p className="text-sm text-muted-foreground">
          Currently loaded: {experiments?.length || 0} experiment(s)
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-fade-in">
      <section>
        <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Cross-Experiment Consistency</h2>

        {consistencyData && (
          <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
            <h3 className="text-lg font-semibold mb-4">
              Pairs Correct in X out of {experiments.length} Experiments
            </h3>
            <p className="text-sm text-muted-foreground mb-4">
              Total unique pairs: {consistencyData.totalPairs}
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={consistencyData.histogram}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="level" />
                  <YAxis />
                  <Tooltip
                    formatter={(value) => [value, 'Pairs']}
                    labelFormatter={(label) => `Correct in ${label} experiments`}
                  />
                  <Bar
                    dataKey="count"
                    fill="#8884d8"
                    cursor="pointer"
                    onClick={(data) => setDrillDownState(data)}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </section>

      {/* Drill-down panel */}
      {drillDownState && drillDownState.pairs && (
        <section className="bg-white p-4 rounded-lg border border-border shadow-sm">
          <div className="flex justify-between items-center mb-4">
            <h3 className="text-lg font-semibold">
              Pairs Correct in {drillDownState.level} Experiments ({drillDownState.count} pairs)
            </h3>
            <button
              onClick={() => setDrillDownState(null)}
              className="text-sm text-muted-foreground hover:text-foreground"
            >
              Close
            </button>
          </div>
          <div className="max-h-64 overflow-y-auto">
            <table className="w-full text-sm">
              <thead className="bg-secondary sticky top-0">
                <tr>
                  <th className="p-2 text-left">Document</th>
                  <th className="p-2 text-left">Entity 1</th>
                  <th className="p-2 text-left">Entity 2</th>
                  <th className="p-2 text-left">Gold</th>
                  {experiments.map(exp => (
                    <th key={exp.id} className="p-2 text-center text-xs" title={exp.modelName || 'Unknown'}>
                      {(exp.modelName || 'Unknown').substring(0, 10)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {drillDownState.pairs.slice(0, 50).map((pair, idx) => (
                  <tr key={idx} className="border-b hover:bg-muted/50">
                    <td className="p-2 text-xs">{pair.docName}</td>
                    <td className="p-2 text-xs">{pair.entity1?.text}</td>
                    <td className="p-2 text-xs">{pair.entity2?.text}</td>
                    <td className="p-2 text-xs font-medium">{pair.gold}</td>
                    {experiments.map(exp => {
                      const result = pair.expResults.get(exp.id);
                      return (
                        <td key={exp.id} className="p-2 text-center">
                          {result ? (
                            <span className={cn(
                              "px-1 py-0.5 rounded text-xs",
                              result.correct ? "bg-green-100 text-green-700" : "bg-red-100 text-red-700"
                            )}>
                              {result.pred}
                            </span>
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            {drillDownState.pairs.length > 50 && (
              <p className="text-sm text-muted-foreground mt-2">
                Showing first 50 of {drillDownState.pairs.length} pairs
              </p>
            )}
          </div>
        </section>
      )}

      {/* Document Comparison Table */}
      <section className="bg-white p-4 rounded-lg border border-border shadow-sm">
        <h3 className="text-lg font-semibold mb-4">Document Difficulty Comparison</h3>
        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-sm">
            <thead className="bg-secondary sticky top-0">
              <tr>
                <th className="p-2 text-left">Document</th>
                <th className="p-2 text-center">Avg Accuracy</th>
                <th className="p-2 text-center">Avg F1</th>
                <th className="p-2 text-center">Variance (Difficulty)</th>
                {experiments.map(exp => (
                  <th key={exp.id} className="p-2 text-center text-xs" title={exp.modelName || 'Unknown'}>
                    {(exp.modelName || 'Unknown').substring(0, 12)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {documentComparison.map(doc => (
                <tr key={doc.name} className="border-b hover:bg-muted/50">
                  <td className="p-2 font-medium">{doc.name}</td>
                  <td className="p-2 text-center">
                    <span className={cn(
                      "px-2 py-0.5 rounded-full text-xs",
                      doc.avgAccuracy >= 0.8 ? "bg-green-100 text-green-700" :
                      doc.avgAccuracy >= 0.6 ? "bg-yellow-100 text-yellow-700" :
                      "bg-red-100 text-red-700"
                    )}>
                      {(doc.avgAccuracy * 100).toFixed(1)}%
                    </span>
                  </td>
                  <td className="p-2 text-center">{(doc.avgF1 * 100).toFixed(1)}%</td>
                  <td className="p-2 text-center text-muted-foreground">
                    {(doc.variance * 100).toFixed(2)}
                  </td>
                  {experiments.map(exp => {
                    const expData = doc.experiments[exp.id];
                    return (
                      <td key={exp.id} className="p-2 text-center">
                        {expData ? `${(expData.accuracy * 100).toFixed(1)}%` : '-'}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
