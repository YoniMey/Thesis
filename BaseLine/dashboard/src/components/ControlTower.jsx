import React from 'react';
import { ChevronDown } from 'lucide-react';

export default function ControlTower({ 
  experiments, 
  selectedExperimentId, 
  onExperimentChange,
  view,
  onViewChange,
  metricsVariant,
  onMetricsVariantChange
}) {
  const currentExp = experiments.find(e => e.id === selectedExperimentId) || experiments[0];

  return (
    <div className="sticky top-0 z-10 bg-white border-b border-border shadow-sm p-4 flex items-center justify-between">
      <div className="flex items-center gap-4">
        <h1 className="text-xl font-bold text-primary">NLP T-Link Dashboard</h1>
        
        <div className="relative">
          <select 
            className="appearance-none bg-secondary text-sm font-medium px-4 py-2 pr-8 rounded-md cursor-pointer border border-transparent focus:border-primary focus:outline-none"
            value={selectedExperimentId}
            onChange={(e) => onExperimentChange(e.target.value)}
          >
            {experiments.map(exp => {
              const isStartPoint = exp.mode && exp.mode.includes('start_point');
              const modeLabel = isStartPoint ? 'Starting Points' : (exp.mode === 'pairs' ? 'Pairs' : 'Closure');
              const tagLabel = exp.nameTag ? ` [${exp.nameTag}]` : '';
              
              return (
                <option key={exp.id} value={exp.id}>
                  {exp.modelName} ({modeLabel}, BS: {exp.batchSize}, {exp.isOptimized ? 'Opt' : 'Unopt'}){tagLabel}
                </option>
              );
            })}
          </select>
          <ChevronDown className="absolute right-2 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
        </div>
      </div>

      <div className="flex items-center gap-6">
        {/* View Switcher */}
        <div className="flex bg-secondary rounded-lg p-1 border border-border">
              <button 
                  onClick={() => onViewChange('dashboard')}
                  className={`px-3 py-1.5 text-sm font-medium rounded-md transition-colors ${view === 'dashboard' || view === 'document' ? 'bg-white text-primary shadow-sm' : 'text-muted-foreground hover:text-foreground'}`}
              >
                  Single Experiment
              </button>
              <button 
                  onClick={() => onViewChange('comparison')}
                  className={`px-3 py-1.5 text-sm font-medium rounded-md transition-colors ${view === 'comparison' ? 'bg-white text-primary shadow-sm' : 'text-muted-foreground hover:text-foreground'}`}
              >
                  Comparison
              </button>
        </div>

        {/* Metrics Variant Switcher */}
        <div className="flex items-center gap-2 bg-secondary/50 rounded-lg p-1 px-2 border border-border">
            <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">Metrics:</span>
            <select 
                className="bg-transparent text-sm font-medium cursor-pointer focus:outline-none text-foreground"
                value={metricsVariant}
                onChange={(e) => onMetricsVariantChange(e.target.value)}
            >
                <option value="included">Included</option>
                <option value="excluded">Excluded</option>
            </select>
        </div>

        <div className="flex flex-col items-end text-sm text-muted-foreground border-l pl-4">
           <span className="font-semibold text-foreground">
             {currentExp.modelName}
             {currentExp.nameTag && <span className="ml-2 px-1.5 py-0.5 rounded-full bg-blue-100 text-blue-800 text-xs">{currentExp.nameTag}</span>}
           </span>
           <span className="text-xs">ID: {currentExp.id}</span>
        </div>
      </div>
    </div>
  );
}
