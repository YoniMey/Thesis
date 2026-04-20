import { createContext, useContext, useState } from 'react'

const MetricsVariantContext = createContext()

export function MetricsVariantProvider({ children }) {
  const [variant, setVariant] = useState('included') // 'included' | 'excluded'

  return (
    <MetricsVariantContext.Provider value={{ variant, setVariant }}>
      {children}
    </MetricsVariantContext.Provider>
  )
}

export function useMetricsVariant() {
  const ctx = useContext(MetricsVariantContext)
  if (!ctx) throw new Error('useMetricsVariant must be used within MetricsVariantProvider')
  return ctx
}
