import React, { useState, useEffect, createContext, useContext } from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import Sidebar from './components/layout/Sidebar';
import Header from './components/layout/Header';
import ExperimentDashboard from './pages/ExperimentDashboard';
import DocumentDeepDive from './pages/DocumentDeepDive';
import ComparisonView from './pages/ComparisonView';
import DataOverview from './pages/DataOverview';
import DatasetDeepDive from './pages/DatasetDeepDive';
import ErrorBoundary from './components/ErrorBoundary';
import { experiments as loadedExperiments, datasets as loadedDatasets } from './data';

// Global context for app state
export const AppContext = createContext();

export function useAppContext() {
  return useContext(AppContext);
}

function App() {
  // Experiment data
  const [experiments, setExperiments] = useState([]);
  const [datasets, setDatasets] = useState([]);

  // Selection state
  const [selectedExperimentId, setSelectedExperimentId] = useState(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState(null);

  // UI state
  const [metricsVariant, setMetricsVariant] = useState('included'); // 'included' | 'excluded'
  const [dataSourceFilter, setDataSourceFilter] = useState('all_pairs'); // 'all_pairs' | 'direct_predictions' | 'inferred_tlinks'
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  // Load data on mount
  useEffect(() => {
    setExperiments(loadedExperiments || []);
    setDatasets(loadedDatasets || []);

    if (loadedExperiments?.length > 0) {
      setSelectedExperimentId(loadedExperiments[0].id);
    }
    if (loadedDatasets?.length > 0) {
      setSelectedDatasetId(loadedDatasets[0].id);
    }
  }, []);

  // Group experiments by mode (handle various mode naming conventions)
  const experimentsByMode = {
    closure: experiments.filter(e =>
      e.mode === 'closure' ||
      e.mode === 'closure_start_point' ||
      e.mode === 'start_point_closure' ||
      e.mode?.includes('closure')
    ),
    pairs: experiments.filter(e =>
      e.mode === 'pairs' ||
      e.mode === 'pairs_start_point' ||
      e.mode === 'start_point_pairs' ||
      e.mode?.includes('pairs')
    ),
    isolated: experiments.filter(e =>
      e.mode === 'isolated' ||
      e.mode?.includes('isolated') ||
      e.mode?.includes('isolation')
    )
  };

  const activeExperiment = experiments.find(e => e.id === selectedExperimentId);
  const activeDataset = datasets.find(d => d.id === selectedDatasetId);

  const contextValue = {
    experiments,
    datasets,
    experimentsByMode,
    selectedExperimentId,
    setSelectedExperimentId,
    selectedDatasetId,
    setSelectedDatasetId,
    activeExperiment,
    activeDataset,
    metricsVariant,
    setMetricsVariant,
    dataSourceFilter,
    setDataSourceFilter,
    sidebarCollapsed,
    setSidebarCollapsed
  };

  return (
    <AppContext.Provider value={contextValue}>
      <div className="min-h-screen bg-gray-50 flex">
        {/* Sidebar Navigation */}
        <Sidebar />

        {/* Main Content */}
        <div className={`flex-1 flex flex-col transition-all duration-300 ${sidebarCollapsed ? 'ml-16' : 'ml-64'}`}>
          {/* Header */}
          <Header />

          {/* Page Content */}
          <main className="flex-1 p-6 overflow-auto">
            <ErrorBoundary>
              <Routes>
                {/* Experiments Section */}
                <Route path="/" element={<Navigate to="/experiments/closure" replace />} />
                <Route path="/experiments/:mode" element={<ExperimentDashboard />} />
                <Route path="/experiments/:mode/document/:docId" element={<DocumentDeepDive />} />
                <Route path="/experiments/comparison" element={<ComparisonView />} />

                {/* Data Overview Section */}
                <Route path="/data" element={<DataOverview />} />
                <Route path="/data/document/:docId" element={<DatasetDeepDive />} />
                <Route path="/data/difficulty" element={<DataOverview showDifficulty />} />
              </Routes>
            </ErrorBoundary>
          </main>
        </div>
      </div>
    </AppContext.Provider>
  );
}

export default App;
