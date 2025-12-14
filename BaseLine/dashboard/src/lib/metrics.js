export function getMetrics(data, variant) {
  if (!data) return {};
  
  let metrics = data;
  if (data.variants && data.variants[variant]) {
    metrics = data.variants[variant];
  }

  // Normalize keys to camelCase if needed
  return {
    ...metrics,
    f1Macro: metrics.f1Macro ?? metrics.f1_macro,
    f1Micro: metrics.f1Micro ?? metrics.f1_micro,
    precisionMacro: metrics.precisionMacro ?? metrics.precision_macro,
    precisionMicro: metrics.precisionMicro ?? metrics.precision_micro,
    recallMacro: metrics.recallMacro ?? metrics.recall_macro,
    recallMicro: metrics.recallMicro ?? metrics.recall_micro,
    perClassMetrics: metrics.perClassMetrics ?? metrics.per_relation ?? metrics.per_relation_metrics,
    // Add confusionMatrix if needed, though it seems consistent usually
    confusionMatrix: metrics.confusionMatrix ?? metrics.confusion_matrix
  };
}

