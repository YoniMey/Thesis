import React, { useState, useEffect } from 'react';
import ControlTower from './components/ControlTower';
import GlobalMetrics from './components/GlobalMetrics';
import DocumentList from './components/DocumentList';
import DocumentView from './components/DocumentView';
import ComparisonView from './components/ComparisonView';
import { experiments as loadedExperiments } from './data'; // Load real data from index.js

function App() {
  const [experiments, setExperiments] = useState([]);
  const [selectedExperimentId, setSelectedExperimentId] = useState(null);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [view, setView] = useState('dashboard'); // 'dashboard' | 'document' | 'comparison'
  const [metricsVariant, setMetricsVariant] = useState('included'); // 'included' | 'excluded'

  // Load Data (simulating API fetch or just local load)
  useEffect(() => {
    // Use real loaded experiments
    setExperiments(loadedExperiments);
    if (loadedExperiments.length > 0) {
      setSelectedExperimentId(loadedExperiments[0].id);
    }
  }, []);

  const activeExperiment = experiments.find(e => e.id === selectedExperimentId);

  const handleSelectDoc = (docId) => {
    setSelectedDocId(docId);
    setView('document');
  };

  const handleBackToDashboard = () => {
    setSelectedDocId(null);
    setView('dashboard');
  };
  
  const handleViewChange = (newView) => {
    setView(newView);
    if (newView === 'dashboard') {
        setSelectedDocId(null);
    }
  };

  if (!activeExperiment) return <div className="flex items-center justify-center h-screen">Loading...</div>;

  return (
    <div className="min-h-screen bg-gray-50 text-foreground flex flex-col font-sans">
      
      {/* Top Bar */}
      <ControlTower 
        experiments={experiments}
        selectedExperimentId={selectedExperimentId}
        onExperimentChange={setSelectedExperimentId}
        view={view}
        onViewChange={handleViewChange}
        metricsVariant={metricsVariant}
        onMetricsVariantChange={setMetricsVariant}
      />

      <main className="flex-1 p-6 max-w-[1600px] mx-auto w-full">
        {view === 'comparison' ? (
            <ComparisonView 
              experiments={experiments} 
              metricsVariant={metricsVariant}
            />
        ) : view === 'dashboard' ? (
          <div className="space-y-8 animate-in fade-in duration-500">
            {/* Global Analytics Section */}
            <section>
               <h2 className="text-2xl font-bold mb-6 text-primary/80">Global Performance</h2>
               <GlobalMetrics 
                 experiment={activeExperiment} 
                 metricsVariant={metricsVariant}
               />
            </section>

            {/* Document List Section */}
            <section>
               <DocumentList 
                  documents={activeExperiment.documents} 
                  onSelectDoc={handleSelectDoc}
                  mode={activeExperiment.mode}
                  metricsVariant={metricsVariant}
               />
            </section>
          </div>
        ) : (
          <div className="h-[calc(100vh-100px)] animate-in slide-in-from-right-10 duration-300">
             <DocumentView 
                doc={activeExperiment.documents.find(d => d.id === selectedDocId)}
                onBack={handleBackToDashboard}
                metricsVariant={metricsVariant}
             />
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
