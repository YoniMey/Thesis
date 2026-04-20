import { Routes, Route, Navigate, Outlet } from 'react-router-dom'
import Sidebar from '@/components/layout/Sidebar'
import { MetricsVariantProvider } from '@/context/MetricsVariantContext'

import Exp1aPage from '@/pages/preparatory/Exp1aPage'
import Exp1bPage from '@/pages/preparatory/Exp1bPage'
import Exp2Page from '@/pages/preparatory/Exp2Page'
import Exp3Page from '@/pages/config/Exp3Page'
import Exp56Page from '@/pages/config/Exp56Page'
import Exp7Page from '@/pages/config/Exp7Page'
import Exp4Page from '@/pages/inference/Exp4Page'
import Exp8Page from '@/pages/inference/Exp8Page'
import InferenceComparisonPage from '@/pages/inference/InferenceComparisonPage'
import Exp9Page from '@/pages/analysis/Exp9Page'
import Exp10Page from '@/pages/analysis/Exp10Page'
import Exp11Page from '@/pages/analysis/Exp11Page'
import Exp12Page from '@/pages/analysis/Exp12Page'
import DocumentDeepDive from '@/pages/DocumentDeepDive'

function Layout() {
  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar />
      <main className="flex-1 overflow-y-auto">
        <div className="p-6 max-w-[1400px] mx-auto">
          <Outlet />
        </div>
      </main>
    </div>
  )
}

export default function App() {
  return (
    <MetricsVariantProvider>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Navigate to="/preparatory/exp-1a" replace />} />

          {/* Preparatory */}
          <Route path="preparatory/exp-1a" element={<Exp1aPage />} />
          <Route path="preparatory/exp-1b" element={<Exp1bPage />} />
          <Route path="preparatory/exp-2" element={<Exp2Page />} />

          {/* Config Selection */}
          <Route path="config/exp-3" element={<Exp3Page />} />
          <Route path="config/exp-56" element={<Exp56Page />} />
          <Route path="config/exp-7" element={<Exp7Page />} />

          {/* Inference */}
          <Route path="inference/exp-4" element={<Exp4Page />} />
          <Route path="inference/exp-8" element={<Exp8Page />} />
          <Route path="inference/comparison" element={<InferenceComparisonPage />} />

          {/* Analysis */}
          <Route path="analysis/exp-9" element={<Exp9Page />} />
          <Route path="analysis/exp-10" element={<Exp10Page />} />
          <Route path="analysis/exp-11" element={<Exp11Page />} />
          <Route path="analysis/exp-12" element={<Exp12Page />} />

          {/* Document deep-dive (shared across all experiments) */}
          <Route path=":section/:exp/doc/:docName" element={<DocumentDeepDive />} />
        </Route>
      </Routes>
    </MetricsVariantProvider>
  )
}
