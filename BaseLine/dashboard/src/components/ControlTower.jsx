import React from 'react';
import { ChevronDown } from 'lucide-react';

export default function ControlTower({ 
  experiments, 
  selectedExperimentId, 
  onExperimentChange 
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
            {experiments.map(exp => (
              <option key={exp.id} value={exp.id}>
                {exp.modelName} ({exp.mode === 'pairs' ? 'Pairs' : 'Closure'}, BS: {exp.batchSize}, {exp.isOptimized ? 'Opt' : 'Unopt'})
              </option>
            ))}
          </select>
          <ChevronDown className="absolute right-2 top-1/2 transform -translate-y-1/2 w-4 h-4 text-muted-foreground pointer-events-none" />
        </div>
      </div>

      <div className="flex gap-4 text-sm text-muted-foreground">
        <div className="flex flex-col items-end">
           <span className="font-semibold text-foreground">{currentExp.modelName}</span>
           <span className="text-xs">ID: {currentExp.id}</span>
        </div>
      </div>
    </div>
  );
}

