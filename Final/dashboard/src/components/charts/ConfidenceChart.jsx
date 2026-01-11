import React, { useMemo } from 'react';
import {
  ComposedChart, Bar, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import { binScore, calculateECE } from '@/lib/metrics';

export default function ConfidenceChart({ pairs, title = "Confidence vs Outcomes", scoreKey = "confidenceScore" }) {
  const { data, ece } = useMemo(() => {
    const bins = new Map();

    pairs.forEach(pair => {
      const isUnknown = pair.goldRelation === 'UNKNOWN' || pair.goldRelation === 'UNKNOWN_START_POINT';
      const status = pair.predRelation === pair.goldRelation ? 'correct' : 'wrong';

      let score = pair[scoreKey];
      if (score === undefined || score === null || Number.isNaN(score)) return;

      score = Number(score);
      // Convert 0-1 range to 0-100
      if (score >= 0 && score <= 1) {
        score = score * 100;
      }

      const binLabel = binScore(score);

      if (!bins.has(binLabel)) {
        bins.set(binLabel, {
          bin: binLabel,
          correct: 0,
          wrong: 0,
          correctUnknowns: 0,
          wrongUnknowns: 0
        });
      }

      const bucket = bins.get(binLabel);
      bucket[status] += 1;
      if (isUnknown) {
        bucket[status === 'correct' ? 'correctUnknowns' : 'wrongUnknowns'] += 1;
      }
    });

    // Sort bins and calculate ECE
    const binsArray = Array.from(bins.values()).sort((a, b) => {
      const aStart = a.bin === '100' ? 100 : parseInt(a.bin.split('-')[0], 10);
      const bStart = b.bin === '100' ? 100 : parseInt(b.bin.split('-')[0], 10);
      return aStart - bStart;
    });

    // Calculate accuracy and perfect calibration line
    const maxCount = Math.max(...binsArray.map(b => b.correct + b.wrong), 1);
    binsArray.forEach(bin => {
      const total = bin.correct + bin.wrong;
      const accuracy = total > 0 ? bin.correct / total : 0;
      const binStart = bin.bin === '100' ? 100 : parseInt(bin.bin.split('-')[0], 10);
      const binCenter = bin.bin === '100' ? 100 : binStart + 2.5;

      bin.accuracy = accuracy;
      bin.total = total;
      bin.binCenter = binCenter;
      bin.accuracyRight = accuracy;
      bin.perfectRight = binCenter / 100;
    });

    const ece = calculateECE(binsArray);

    return { data: binsArray, ece };
  }, [pairs, scoreKey]);

  if (data.length === 0) {
    return (
      <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
        <h3 className="text-lg font-semibold mb-2">{title}</h3>
        <div className="text-muted-foreground text-sm text-center py-8">
          No confidence data available.
        </div>
      </div>
    );
  }

  const CustomTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
      const dataItem = data.find(d => d.bin === label);
      return (
        <div className="bg-white p-3 border border-gray-200 shadow-md rounded text-sm">
          <p className="font-bold mb-2">{`Confidence: ${label}%`}</p>
          <div className="text-green-600 mb-1">
            <span className="font-semibold">Correct:</span> {dataItem?.correct || 0}
            {dataItem?.correctUnknowns > 0 && (
              <span className="text-xs text-gray-500 ml-1">({dataItem.correctUnknowns} unknown)</span>
            )}
          </div>
          <div className="text-red-600 mb-1">
            <span className="font-semibold">Wrong:</span> {dataItem?.wrong || 0}
            {dataItem?.wrongUnknowns > 0 && (
              <span className="text-xs text-gray-500 ml-1">({dataItem.wrongUnknowns} unknown)</span>
            )}
          </div>
          <div className="text-blue-600 border-t pt-1 mt-1">
            <span className="font-semibold">Accuracy:</span> {((dataItem?.accuracy || 0) * 100).toFixed(1)}%
          </div>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
      <h3 className="text-lg font-semibold mb-2">
        {title}
        <span className="text-sm font-normal text-gray-600 ml-2">ECE: {ece.toFixed(4)}</span>
      </h3>
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="bin" type="category" />
            <YAxis
              yAxisId="left"
              allowDecimals={false}
              domain={[0, 'dataMax']}
              label={{ value: 'Count', angle: -90, position: 'insideLeft' }}
            />
            <YAxis
              yAxisId="right"
              orientation="right"
              domain={[0, 1]}
              tickFormatter={(value) => `${(value * 100).toFixed(0)}%`}
              label={{ value: 'Accuracy', angle: 90, position: 'insideRight' }}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend />
            <Bar yAxisId="left" dataKey="correct" stackId="a" fill="#22c55e" name="Correct" />
            <Bar yAxisId="left" dataKey="wrong" stackId="a" fill="#ef4444" name="Wrong" />
            <Line
              yAxisId="right"
              type="monotone"
              dataKey="accuracyRight"
              stroke="#3b82f6"
              strokeWidth={2}
              dot={{ fill: '#3b82f6', r: 3 }}
              name="Actual Accuracy"
              connectNulls
              isAnimationActive={false}
            />
            <Line
              yAxisId="right"
              type="monotone"
              dataKey="perfectRight"
              stroke="#888888"
              strokeWidth={2}
              strokeDasharray="5 5"
              dot={false}
              name="Perfect Calibration"
              connectNulls
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
