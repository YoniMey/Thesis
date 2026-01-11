/**
 * Normalize metrics data based on variant selection (included/excluded unknown)
 */
export function getMetrics(data, variant) {
  if (!data) return {};

  // Start with base data (for top-level fields like confusionMatrix, relationLabels)
  const base = data;

  // Get variant-specific metrics if available
  let metrics = data;
  if (data.variants && data.variants[variant]) {
    metrics = data.variants[variant];
  }

  // Normalize keys to camelCase if needed
  // Merge: variant metrics override base, but use base for fields not in variant
  return {
    ...base,
    ...metrics,
    accuracy: metrics.accuracy ?? base.accuracy ?? 0,
    f1Macro: metrics.f1Macro ?? metrics.f1_macro ?? base.f1Macro ?? 0,
    f1Micro: metrics.f1Micro ?? metrics.f1_micro ?? base.f1Micro ?? 0,
    precisionMacro: metrics.precisionMacro ?? metrics.precision_macro ?? base.precisionMacro ?? 0,
    precisionMicro: metrics.precisionMicro ?? metrics.precision_micro ?? base.precisionMicro ?? 0,
    recallMacro: metrics.recallMacro ?? metrics.recall_macro ?? base.recallMacro ?? 0,
    recallMicro: metrics.recallMicro ?? metrics.recall_micro ?? base.recallMicro ?? 0,
    perClassMetrics: metrics.perClassMetrics ?? metrics.per_relation ?? base.perClassMetrics ?? {},
    // confusionMatrix and relationLabels are typically at top level, not in variants
    confusionMatrix: metrics.confusionMatrix ?? metrics.confusion_matrix ?? base.confusionMatrix ?? base.confusion_matrix ?? [],
    relationLabels: metrics.relationLabels ?? metrics.relation_labels ?? base.relationLabels ?? base.relation_labels ?? null
  };
}

/**
 * Normalize per-class metrics shape
 */
export function normalizePerClass(m = {}) {
  return {
    precision: m.p ?? m.precision ?? 0,
    recall: m.r ?? m.recall ?? 0,
    f1: m.f1 ?? m.F1 ?? 0,
    support: m.support ?? 0
  };
}

/**
 * Get heatmap color based on value
 */
const HEATMAP_COLORS = [
  '#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#08519c', '#08306b'
];

export function getHeatmapColor(val, max) {
  if (val === 0) return '#ffffff';
  const index = Math.min(Math.floor((val / max) * (HEATMAP_COLORS.length - 1)), HEATMAP_COLORS.length - 1);
  return HEATMAP_COLORS[index];
}

/**
 * Bin confidence score into ranges
 */
export function binScore(score) {
  score = Math.max(0, Math.min(100, score));
  const binStart = score === 100 ? 100 : Math.floor(score / 5) * 5;
  const binEnd = binStart === 100 ? 100 : binStart + 4;
  return binStart === 100 ? '100' : `${binStart}-${binEnd}`;
}

/**
 * Calculate Expected Calibration Error
 */
export function calculateECE(binsArray) {
  let totalSamples = 0;
  const binStats = [];

  binsArray.forEach(bin => {
    const total = bin.correct + bin.wrong;
    const accuracy = total > 0 ? bin.correct / total : 0;
    const binStart = bin.bin === '100' ? 100 : parseInt(bin.bin.split('-')[0], 10);
    const binCenter = bin.bin === '100' ? 100 : binStart + 2.5;
    const binConfidence = binCenter / 100;

    totalSamples += total;
    binStats.push({ confidence: binConfidence, accuracy, weight: total });
  });

  let ece = 0;
  if (totalSamples > 0) {
    binStats.forEach(stat => {
      const weight = stat.weight / totalSamples;
      ece += weight * Math.abs(stat.accuracy - stat.confidence);
    });
  }

  return ece;
}
