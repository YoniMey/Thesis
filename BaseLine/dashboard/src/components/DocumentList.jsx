import React from 'react';
import { Eye, GitCompare } from 'lucide-react';
import { cn } from '@/lib/utils';
import { getMetrics } from '../lib/metrics';

export default function DocumentList({ documents, onSelectDoc, selectedDocs, onToggleCompare, mode, metricsVariant }) {
  
  return (
    <div className="bg-white rounded-lg border border-border shadow-sm">
      <div className="p-4 border-b border-border flex justify-between items-center">
        <h3 className="text-lg font-semibold">Document Analysis</h3>
        <div className="flex gap-2">
             {/* Placeholder for future features like bulk actions */}
        </div>
      </div>
      
      <div className="overflow-x-auto">
        <table className="w-full text-sm text-left">
            <thead className="bg-secondary text-secondary-foreground">
                <tr>
                    <th className="p-3">Doc Name</th>
                    <th className="p-3 text-center">Accuracy</th>
                    <th className="p-3 text-center">F1 Score</th>
                    <th className="p-3 text-center">% UNKNOWN</th>
                    <th className="p-3 text-center">% Timex Entities</th>
                    {mode !== 'pairs' && <th className="p-3 text-center">Contradictions</th>}
                    <th className="p-3 text-right">Actions</th>
                </tr>
            </thead>
            <tbody>
                {documents.map((doc) => {
                    const metrics = getMetrics(doc.metrics, metricsVariant);
                    const pairs = doc.pairs || [];
                    const totalPairs = pairs.length;
                    
                    const unknownPairs = pairs.filter(p => p.goldRelation === 'UNKNOWN').length;
                    const unknownPct = totalPairs > 0 ? (unknownPairs / totalPairs) * 100 : 0;
                    
                    // Calculate Timex percentage from entity counts (if available from metadata)
                    const numEvents = doc.metadata?.numEvents || 0;
                    const numTimexes = doc.metadata?.numTimexes || 0;
                    const totalEntities = numEvents + numTimexes;
                    const timexPct = totalEntities > 0 ? (numTimexes / totalEntities) * 100 : 0;

                    return (
                        <tr key={doc.id} className="border-b hover:bg-muted/50 transition-colors">
                            <td className="p-3 font-medium max-w-[200px] truncate" title={doc.name}>
                                {doc.name}
                            </td>
                            <td className="p-3 text-center">{(metrics.accuracy * 100).toFixed(1)}%</td>
                            <td className="p-3 text-center">{(metrics.f1Macro * 100).toFixed(1)}%</td>
                            <td className="p-3 text-center" title={`${unknownPairs}/${totalPairs} pairs`}>
                                {unknownPct.toFixed(1)}%
                            </td>
                            <td className="p-3 text-center" title={`${numTimexes}/${totalEntities} entities are Timex`}>
                                {timexPct.toFixed(1)}%
                            </td>
                            {mode !== 'pairs' && <td className="p-3 text-center">{doc.run_data.contradiction_counter}</td>}
                            <td className="p-3 text-right">
                                <button 
                                    onClick={() => onSelectDoc(doc.id)}
                                    className="inline-flex items-center gap-1 px-3 py-1.5 bg-primary text-primary-foreground rounded-md text-xs hover:bg-primary/90"
                                >
                                    <Eye className="w-3 h-3" />
                                    Deep Dive
                                </button>
                            </td>
                        </tr>
                    );
                })}
            </tbody>
        </table>
      </div>
    </div>
  );
}

