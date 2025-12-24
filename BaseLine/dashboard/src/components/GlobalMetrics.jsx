import React, { useState } from 'react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  Cell, ComposedChart, Line
} from 'recharts';
import { getMetrics } from '../lib/metrics';

const HEATMAP_COLORS = [
  '#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#08519c', '#08306b'
];

const getColor = (val, max) => {
  if (val === 0) return '#ffffff';
  const index = Math.min(Math.floor((val / max) * (HEATMAP_COLORS.length - 1)), HEATMAP_COLORS.length - 1);
  return HEATMAP_COLORS[index];
};

export default function GlobalMetrics({ experiment, metricsVariant }) {
  if (!experiment) return null;

  const [sortType, setSortType] = useState('f1'); // 'f1' | 'accuracy' | 'unknown_pct' | 'timex_pct'
  const [visibleMetrics, setVisibleMetrics] = useState({
      f1: true,
      accuracy: true,
      unknownPct: true,
      timexPct: true
  });

  const { globalMetrics, documents } = experiment;
  const activeMetrics = getMetrics(globalMetrics, metricsVariant);
  
  // Helper to safely get metric from activeMetrics
  const getMetric = (key, altKeys = []) => {
    if (activeMetrics[key] !== undefined) return activeMetrics[key];
    for (const k of altKeys) {
        if (activeMetrics[k] !== undefined) return activeMetrics[k];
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
    confusionMatrix: activeMetrics.confusionMatrix || globalMetrics.confusionMatrix || [] 
  };
  
  // @2 metrics (if available)
  const topKMetrics = globalMetrics.topKMetrics;
  const hasTopKMetrics = topKMetrics && 
    (topKMetrics.accuracy !== undefined || 
     (topKMetrics.perClassMetrics && Object.keys(topKMetrics.perClassMetrics).length > 0));
  
  // Prepare chart data (Doc-wise F1 and Acc)
  const chartData = documents.map(doc => {
    const docM = getMetrics(doc.metrics, metricsVariant);
    const pairs = doc.pairs || [];
    const totalPairs = pairs.length;
    
    // Calculate UNKNOWN percentage based on gold labels
    const unknownPairs = pairs.filter(p => p.goldRelation === 'UNKNOWN').length;
    const unknownPct = totalPairs > 0 ? (unknownPairs / totalPairs) * 100 : 0;

    // Calculate TIMEX percentage from entity counts (if available from metadata)
    const numEvents = doc.metadata?.numEvents || 0;
    const numTimexes = doc.metadata?.numTimexes || 0;
    const totalEntities = numEvents + numTimexes;
    const timexPct = totalEntities > 0 ? (numTimexes / totalEntities) * 100 : 0;

    return {
      name: doc.name.replace('.tml', ''),
      accuracy: docM.accuracy,
      f1: docM.f1Macro,
      unknownPct: unknownPct,
      unknownCount: unknownPairs,
      timexPct: timexPct,
      timexCount: numTimexes,
      totalPairs: totalPairs,
      totalEntities: totalEntities
    };
  }).sort((a, b) => {
      if (sortType === 'f1') return b.f1 - a.f1;
      if (sortType === 'accuracy') return b.accuracy - a.accuracy;
      if (sortType === 'unknown_pct') return b.unknownPct - a.unknownPct;
      if (sortType === 'timex_pct') return b.timexPct - a.timexPct;
      return 0;
  });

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

  // Confidence vs correctness - process both raw and calibrated scores
  const rawConfidenceBins = new Map();
  const calibratedConfidenceBins = new Map();
  const allPairs = documents.flatMap(doc => doc.pairs || []);
  
  // Helper function to bin a score
  const binScore = (score) => {
    score = Math.max(0, Math.min(100, score));
    const binStart = score === 100 ? 100 : Math.floor(score / 5) * 5;
    const binEnd = binStart === 100 ? 100 : binStart + 4;
    return binStart === 100 ? '100' : `${binStart}-${binEnd}`;
  };
  
  allPairs.forEach((pair, idx) => {
    const isUnknown = pair.goldRelation === 'UNKNOWN';
    let status = 'wrong';
    if (pair.predRelation === pair.goldRelation) {
        status = 'correct';
    }
    
    // Process raw confidence score
    const rawConf = pair.confidenceScore;
    if (rawConf !== undefined && rawConf !== null && !Number.isNaN(rawConf)) {
      let rawScore = Number(rawConf);
      // Convert 0-1 range to 0-100 for display
      if (rawScore >= 0 && rawScore <= 1) {
        rawScore = rawScore * 100;
      }
      const rawBinLabel = binScore(rawScore);
      
      if (!rawConfidenceBins.has(rawBinLabel)) {
        rawConfidenceBins.set(rawBinLabel, { bin: rawBinLabel, correct: 0, wrong: 0, correctUnknowns: 0, wrongUnknowns: 0 });
      }
      const rawBucket = rawConfidenceBins.get(rawBinLabel);
      rawBucket[status] += 1;
      if (isUnknown) {
        if (status === 'correct') {
          rawBucket.correctUnknowns += 1;
        } else {
          rawBucket.wrongUnknowns += 1;
        }
      }
    }
    
    // Process calibrated confidence score
    const calibratedConf = pair.calibratedConfidenceScore;
    if (calibratedConf !== undefined && calibratedConf !== null && !Number.isNaN(calibratedConf)) {
      let calibratedScore = Number(calibratedConf);
      // Calibrated scores are in 0-1 range, convert to 0-100
      if (calibratedScore >= 0 && calibratedScore <= 1) {
        calibratedScore = calibratedScore * 100;
      }
      const calibratedBinLabel = binScore(calibratedScore);
      
      if (!calibratedConfidenceBins.has(calibratedBinLabel)) {
        calibratedConfidenceBins.set(calibratedBinLabel, { bin: calibratedBinLabel, correct: 0, wrong: 0, correctUnknowns: 0, wrongUnknowns: 0 });
      }
      const calibratedBucket = calibratedConfidenceBins.get(calibratedBinLabel);
      calibratedBucket[status] += 1;
      if (isUnknown) {
        if (status === 'correct') {
          calibratedBucket.correctUnknowns += 1;
        } else {
          calibratedBucket.wrongUnknowns += 1;
        }
      }
    }
  });

  // Helper function to calculate ECE and enrich bin data
  const calculateECEAndEnrich = (binsMap, allPairs, scoreKey) => {
    const binsArray = Array.from(binsMap.values()).sort((a, b) => {
      const aStart = a.bin === '100' ? 100 : parseInt(a.bin.split('-')[0], 10);
      const bStart = b.bin === '100' ? 100 : parseInt(b.bin.split('-')[0], 10);
      return aStart - bStart;
    });
    
    // Calculate accuracy per bin and prepare for ECE
    let totalSamples = 0;
    const binStats = [];
    
    binsArray.forEach(bin => {
      const total = bin.correct + bin.wrong;
      const accuracy = total > 0 ? bin.correct / total : 0;
      const binStart = bin.bin === '100' ? 100 : parseInt(bin.bin.split('-')[0], 10);
      const binCenter = bin.bin === '100' ? 100 : binStart + 2.5; // Center of 5-point bin
      const binConfidence = binCenter / 100; // Convert to 0-1 range
      
      bin.accuracy = accuracy;
      bin.total = total;
      bin.binCenter = binCenter;
      bin.binConfidence = binConfidence;
      
      totalSamples += total;
      binStats.push({ confidence: binConfidence, accuracy, weight: total });
    });
    
    // Calculate ECE
    let ece = 0;
    if (totalSamples > 0) {
      binStats.forEach(stat => {
        const weight = stat.weight / totalSamples;
        ece += weight * Math.abs(stat.accuracy - stat.confidence);
      });
    }
    
    return { data: binsArray, ece };
  };
  
  // Calculate ECE and enrich data for raw and calibrated
  const rawResult = calculateECEAndEnrich(rawConfidenceBins, allPairs, 'confidenceScore');
  const calibratedResult = calculateECEAndEnrich(calibratedConfidenceBins, allPairs, 'calibratedConfidenceScore');
  
  const rawConfidenceData = rawResult.data;
  const rawECE = rawResult.ece;
  
  const calibratedConfidenceData = calibratedResult.data;
  const calibratedECE = calibratedResult.ece;
  
  // Create perfect calibration reference line data (accuracy = confidence)
  // For perfect calibration, accuracy should equal confidence
  const createPerfectCalibrationLine = (data) => {
    if (data.length === 0) return [];
    const maxCount = Math.max(...data.map(bin => bin.correct + bin.wrong));
    // Perfect calibration: accuracy = confidence, so we need to scale it to match the count scale
    // We'll create a line that represents the ideal relationship
    return data.map(bin => ({
      bin: bin.bin,
      binCenter: bin.binCenter,
      perfect: (bin.binCenter / 100) * maxCount // Scale confidence to count scale for reference
    }));
  };
  
  const rawPerfectLine = createPerfectCalibrationLine(rawConfidenceData);
  const calibratedPerfectLine = createPerfectCalibrationLine(calibratedConfidenceData);
  
  // Add accuracy data and perfect calibration line data to bins for overlay
  const rawMaxCount = rawConfidenceData.length > 0 ? Math.max(...rawConfidenceData.map(b => b.correct + b.wrong)) : 0;
  rawConfidenceData.forEach(bin => {
    bin.accuracyScaled = bin.total > 0 ? (bin.accuracy * rawMaxCount) : 0;
    bin.perfect = (bin.binCenter / 100) * rawMaxCount; // Perfect calibration line (scaled to counts)
    // For right axis: accuracy and perfect calibration in 0-1 range
    bin.accuracyRight = bin.accuracy; // Already in 0-1 range
    bin.perfectRight = bin.binCenter / 100; // Perfect calibration in 0-1 range
  });
  
  const calibratedMaxCount = calibratedConfidenceData.length > 0 ? Math.max(...calibratedConfidenceData.map(b => b.correct + b.wrong)) : 0;
  calibratedConfidenceData.forEach(bin => {
    bin.accuracyScaled = bin.total > 0 ? (bin.accuracy * calibratedMaxCount) : 0;
    bin.perfect = (bin.binCenter / 100) * calibratedMaxCount; // Perfect calibration line (scaled to counts)
    // For right axis: accuracy and perfect calibration in 0-1 range
    bin.accuracyRight = bin.accuracy; // Already in 0-1 range
    bin.perfectRight = bin.binCenter / 100; // Perfect calibration in 0-1 range
  });
  
  // Use calibrated data if available, otherwise fall back to raw
  const confidenceData = calibratedConfidenceData.length > 0 ? calibratedConfidenceData : rawConfidenceData;

  const CustomTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
        // payload order matches the bars: Correct, Wrong
        const correctData = payload.find(p => p.dataKey === 'correct' || p.dataKey === 'rawCorrect' || p.dataKey === 'calibratedCorrect');
        const wrongData = payload.find(p => p.dataKey === 'wrong' || p.dataKey === 'rawWrong' || p.dataKey === 'calibratedWrong');
        
        const correctVal = correctData ? correctData.value : 0;
        const wrongVal = wrongData ? wrongData.value : 0;
        
        // Find the original data object for extra fields
        const dataItem = confidenceData.find(d => d.bin === label);
        const correctUnknowns = dataItem ? dataItem.correctUnknowns : 0;
        const wrongUnknowns = dataItem ? dataItem.wrongUnknowns : 0;

        return (
            <div className="bg-white p-3 border border-gray-200 shadow-md rounded text-sm">
                <p className="font-bold mb-2">{`Confidence: ${label}%`}</p>
                <div className="text-green-600 mb-1">
                    <span className="font-semibold">Correct:</span> {correctVal}
                    {correctUnknowns > 0 && <span className="text-xs text-gray-500 ml-1">({correctUnknowns} gold unknown)</span>}
                </div>
                <div className="text-red-600">
                    <span className="font-semibold">Wrong:</span> {wrongVal}
                    {wrongUnknowns > 0 && <span className="text-xs text-gray-500 ml-1">({wrongUnknowns} gold unknown)</span>}
                </div>
            </div>
        );
    }
    return null;
  };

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

      {/* Confidence vs correctness - Raw and Calibrated */}
      {(rawConfidenceData.length > 0 || calibratedConfidenceData.length > 0) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Raw Confidence */}
          {rawConfidenceData.length > 0 && (
            <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
              <h3 className="text-lg font-semibold mb-2">
                Raw Confidence vs Outcomes
                <span className="text-sm font-normal text-gray-600 ml-2">ECE: {rawECE.toFixed(4)}</span>
              </h3>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={rawConfidenceData}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis 
                      dataKey="bin" 
                      type="category"
                    />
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
                    {/* Actual accuracy line */}
                    <Line 
                      yAxisId="right"
                      type="monotone" 
                      dataKey="accuracyRight" 
                      stroke="#3b82f6" 
                      strokeWidth={2}
                      dot={{ fill: '#3b82f6', r: 3 }}
                      name="Actual Accuracy"
                      connectNulls={true}
                      isAnimationActive={false}
                    />
                    {/* Perfect calibration reference line (diagonal: accuracy = confidence) */}
                    <Line 
                      yAxisId="right"
                      type="monotone" 
                      dataKey="perfectRight" 
                      stroke="#888888" 
                      strokeWidth={2}
                      strokeDasharray="5 5"
                      dot={false}
                      name="Perfect Calibration"
                      connectNulls={true}
                      isAnimationActive={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
          
          {/* Calibrated Confidence */}
          {calibratedConfidenceData.length > 0 && (
            <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
              <h3 className="text-lg font-semibold mb-2">
                Calibrated Confidence vs Outcomes
                <span className="text-sm font-normal text-gray-600 ml-2">ECE: {calibratedECE.toFixed(4)}</span>
              </h3>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={calibratedConfidenceData}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis 
                      dataKey="bin" 
                      type="category"
                    />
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
                    {/* Actual accuracy line */}
                    <Line 
                      yAxisId="right"
                      type="monotone" 
                      dataKey="accuracyRight" 
                      stroke="#3b82f6" 
                      strokeWidth={2}
                      dot={{ fill: '#3b82f6', r: 3 }}
                      name="Actual Accuracy"
                      connectNulls={true}
                      isAnimationActive={false}
                    />
                    {/* Perfect calibration reference line (diagonal: accuracy = confidence) */}
                    <Line 
                      yAxisId="right"
                      type="monotone" 
                      dataKey="perfectRight" 
                      stroke="#888888" 
                      strokeWidth={2}
                      strokeDasharray="5 5"
                      dot={false}
                      name="Perfect Calibration"
                      connectNulls={true}
                      isAnimationActive={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Global Performance Chart */}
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
                                onChange={(e) => setVisibleMetrics({...visibleMetrics, f1: e.target.checked})}
                            /> F1
                        </label>
                        <label className="flex items-center gap-1 cursor-pointer">
                            <input 
                                type="checkbox" 
                                checked={visibleMetrics.accuracy} 
                                onChange={(e) => setVisibleMetrics({...visibleMetrics, accuracy: e.target.checked})}
                            /> Acc
                        </label>
                        <label className="flex items-center gap-1 cursor-pointer">
                            <input 
                                type="checkbox" 
                                checked={visibleMetrics.unknownPct} 
                                onChange={(e) => setVisibleMetrics({...visibleMetrics, unknownPct: e.target.checked})}
                            /> %UNK
                        </label>
                        <label className="flex items-center gap-1 cursor-pointer">
                            <input 
                                type="checkbox" 
                                checked={visibleMetrics.timexPct} 
                                onChange={(e) => setVisibleMetrics({...visibleMetrics, timexPct: e.target.checked})}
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
                            <option value="timex_pct">% Timex Entities</option>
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
                        if (name === '% UNKNOWN') return `${value.toFixed(1)}%`;
                        if (name === '% Timex Entities') return `${value.toFixed(1)}%`;
                        if (name === 'Accuracy' || name === 'F1 Score') return `${(value * 100).toFixed(1)}%`;
                        return value;
                    }}
                    labelFormatter={(label) => `Doc: ${label}`}
                  />
                  <Legend />
                  {visibleMetrics.f1 && <Bar yAxisId="left" dataKey="f1" fill="#8884d8" name="F1 Score" />}
                  {visibleMetrics.accuracy && <Bar yAxisId="left" dataKey="accuracy" fill="#82ca9d" name="Accuracy" />}
                  {visibleMetrics.unknownPct && <Bar yAxisId="right" dataKey="unknownPct" fill="#ff7300" name="% UNKNOWN" opacity={0.6} />}
                  {visibleMetrics.timexPct && <Bar yAxisId="right" dataKey="timexPct" fill="#3b82f6" name="% Timex Entities" opacity={0.6} />}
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
            
            {/* @2 Confusion Matrix */}
            {topKMetrics.confusionMatrix && topKMetrics.confusionMatrix.length > 0 && (
              <div className="bg-white p-6 rounded-lg border border-border shadow-sm">
                <h3 className="text-lg font-semibold mb-4">Confusion Matrix @2 (Rows: Gold, Cols: Pred)</h3>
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
                                     // topKMetrics.confusionMatrix is a 2D array, accessing [i][j]
                                     const val = topKMetrics.confusionMatrix[i] ? topKMetrics.confusionMatrix[i][j] : 0;
                                     // Calculate max for @2 matrix coloring locally
                                     const maxVal2 = Math.max(...(topKMetrics.confusionMatrix.flat()));
                                     
                                     return (
                                        <div 
                                            key={`${i}-${j}`} 
                                            className="h-10 flex items-center justify-center text-xs border rounded"
                                            style={{ backgroundColor: getColor(val, maxVal2), color: val > maxVal2/2 ? 'white' : 'black' }}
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
            )}
          </>
        ) : (
          <div className="text-muted-foreground italic">No Top-K metrics available for this experiment.</div>
        )}
      </div>
    </div>
  );
}

function KpiCard({ label, value, tooltip }) {
    return (
        <div className="bg-white p-4 rounded-lg border border-border shadow-sm" title={tooltip}>
            <div className="text-sm text-muted-foreground">{label}</div>
            <div className="text-2xl font-bold text-primary">{value}</div>
        </div>
    );
}
