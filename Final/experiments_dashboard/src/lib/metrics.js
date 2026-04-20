/**
 * Resolve metric values based on variant selection (included/excluded UNKNOWN).
 *
 * Data shape expected:
 *   { accuracy, f1Macro, ..., variants: { included: {...}, excluded: {...} } }
 *
 * When a variant block exists, its values override the top-level ones.
 */
export function getMetrics(data, variant) {
  if (!data) return {}

  const v = data.variants?.[variant]
  if (!v) return data

  return {
    ...data,
    accuracy: v.accuracy ?? data.accuracy,
    f1Macro: v.f1Macro ?? data.f1Macro,
    f1Micro: v.f1Micro ?? data.f1Micro,
    precisionMacro: v.precisionMacro ?? data.precisionMacro,
    precisionMicro: v.precisionMicro ?? data.precisionMicro,
    recallMacro: v.recallMacro ?? data.recallMacro,
    recallMicro: v.recallMicro ?? data.recallMicro,
    perClassMetrics: v.perClassMetrics ?? data.perClassMetrics,
  }
}

/**
 * Check whether a data object has both included/excluded variants.
 */
export function hasVariants(data) {
  return !!(data?.variants?.included && data?.variants?.excluded)
}
