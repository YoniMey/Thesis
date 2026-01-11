import React from 'react';
import { useLocation } from 'react-router-dom';
import { ChevronDown, Settings } from 'lucide-react';
import { cn } from '@/lib/utils';
import { useAppContext } from '../../App';

export default function Header() {
  const {
    experiments,
    selectedExperimentId,
    setSelectedExperimentId,
    activeExperiment,
    metricsVariant,
    setMetricsVariant,
    dataSourceFilter,
    setDataSourceFilter,
    datasets,
    selectedDatasetId,
    setSelectedDatasetId
  } = useAppContext();

  const location = useLocation();
  const isExperimentsPage = location.pathname.startsWith('/experiments');
  const isDataPage = location.pathname.startsWith('/data');

  // Get current mode from URL
  const currentMode = location.pathname.split('/')[2] || 'closure';

  // Filter experiments by current mode (handle various naming conventions)
  const modeExperiments = experiments.filter(e => {
    if (currentMode === 'closure') {
      return e.mode === 'closure' || e.mode === 'closure_start_point' ||
             e.mode === 'start_point_closure' || e.mode?.includes('closure');
    }
    if (currentMode === 'pairs') {
      return e.mode === 'pairs' || e.mode === 'pairs_start_point' ||
             e.mode === 'start_point_pairs' || e.mode?.includes('pairs');
    }
    if (currentMode === 'isolated') {
      return e.mode === 'isolated' || e.mode?.includes('isolated') || e.mode?.includes('isolation');
    }
    return true;
  });

  // Get page title
  const getPageTitle = () => {
    if (location.pathname.includes('/experiments/closure')) return 'Closure Run Experiments';
    if (location.pathname.includes('/experiments/pairs')) return 'Pairs Batches Experiments';
    if (location.pathname.includes('/experiments/isolated')) return 'Isolated Classifications';
    if (location.pathname.includes('/experiments/comparison')) return 'Experiment Comparison';
    if (location.pathname.includes('/data/difficulty')) return 'Difficulty Regression Analysis';
    if (location.pathname.includes('/data')) return 'Data Overview';
    return 'Dashboard';
  };

  return (
    <header className="sticky top-0 z-10 bg-white border-b border-border shadow-sm">
      <div className="flex items-center justify-between px-6 py-3">
        {/* Left: Page Title */}
        <div>
          <h1 className="text-xl font-bold text-foreground">{getPageTitle()}</h1>
          {activeExperiment && isExperimentsPage && !location.pathname.includes('comparison') && (
            <p className="text-sm text-muted-foreground">
              {activeExperiment.modelName} - {activeExperiment.isOptimized ? 'Optimized' : 'Unoptimized'}
              {activeExperiment.nameTag && <span className="ml-2 text-primary">[{activeExperiment.nameTag}]</span>}
            </p>
          )}
        </div>

        {/* Right: Controls */}
        <div className="flex items-center gap-4">
          {/* Experiment Selector - for experiment pages */}
          {isExperimentsPage && !location.pathname.includes('comparison') && modeExperiments.length > 0 && (
            <div className="flex items-center gap-2">
              <label className="text-sm font-medium text-muted-foreground">Experiment:</label>
              <div className="relative">
                <select
                  className="appearance-none bg-secondary text-sm font-medium px-4 py-2 pr-8 rounded-md cursor-pointer border border-transparent focus:border-primary focus:outline-none min-w-[250px]"
                  value={selectedExperimentId || ''}
                  onChange={(e) => setSelectedExperimentId(e.target.value)}
                >
                  {modeExperiments.map(exp => {
                    const isStartPoint = exp.mode?.includes('start_point');
                    const tagLabel = exp.nameTag ? ` [${exp.nameTag}]` : '';
                    return (
                      <option key={exp.id} value={exp.id}>
                        {exp.modelName} (BS: {exp.batchSize}, {exp.isOptimized ? 'Opt' : 'Unopt'}){isStartPoint ? ' SP' : ''}{tagLabel}
                      </option>
                    );
                  })}
                </select>
                <ChevronDown className="absolute right-2 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
              </div>
            </div>
          )}

          {/* Dataset Selector - for data pages */}
          {isDataPage && datasets?.length > 0 && (
            <div className="flex items-center gap-2">
              <label className="text-sm font-medium text-muted-foreground">Dataset:</label>
              <div className="relative">
                <select
                  className="appearance-none bg-secondary text-sm font-medium px-4 py-2 pr-8 rounded-md cursor-pointer border border-transparent focus:border-primary focus:outline-none"
                  value={selectedDatasetId || ''}
                  onChange={(e) => setSelectedDatasetId(e.target.value)}
                >
                  {datasets.map(ds => (
                    <option key={ds.id} value={ds.id}>{ds.name}</option>
                  ))}
                </select>
                <ChevronDown className="absolute right-2 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
              </div>
            </div>
          )}

          {/* Data Source Filter - for closure/pairs experiments */}
          {isExperimentsPage && (currentMode === 'closure' || currentMode === 'pairs') && !location.pathname.includes('comparison') && (
            <div className="flex items-center gap-2">
              <label className="text-sm font-medium text-muted-foreground">Data Source:</label>
              <div className="relative">
                <select
                  className="appearance-none bg-secondary text-sm font-medium px-3 py-2 pr-8 rounded-md cursor-pointer border border-transparent focus:border-primary focus:outline-none"
                  value={dataSourceFilter}
                  onChange={(e) => setDataSourceFilter(e.target.value)}
                >
                  <option value="all_pairs">All Pairs</option>
                  <option value="direct_predictions">Direct Predictions</option>
                  <option value="inferred_tlinks">Inferred TLinks</option>
                  <option value="corrected_tlinks">Corrected TLinks</option>
                </select>
                <ChevronDown className="absolute right-2 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
              </div>
            </div>
          )}

          {/* Metrics Variant Toggle */}
          {isExperimentsPage && (
            <div className="flex items-center gap-2 bg-secondary/50 rounded-lg p-1 px-3 border border-border">
              <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">Unknown:</span>
              <div className="flex rounded-md overflow-hidden border border-border">
                <button
                  onClick={() => setMetricsVariant('included')}
                  className={cn(
                    "px-3 py-1 text-xs font-medium transition-colors",
                    metricsVariant === 'included'
                      ? "bg-primary text-primary-foreground"
                      : "bg-white text-muted-foreground hover:bg-secondary"
                  )}
                >
                  Include
                </button>
                <button
                  onClick={() => setMetricsVariant('excluded')}
                  className={cn(
                    "px-3 py-1 text-xs font-medium transition-colors",
                    metricsVariant === 'excluded'
                      ? "bg-primary text-primary-foreground"
                      : "bg-white text-muted-foreground hover:bg-secondary"
                  )}
                >
                  Exclude
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
