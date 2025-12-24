import React from 'react';
import { Eye, GitCompare, ChevronDown, ChevronRight } from 'lucide-react';
import { cn } from '@/lib/utils';
import { getMetrics } from '../lib/metrics';

export default function DocumentList({ documents, onSelectDoc, selectedDocs, onToggleCompare, mode, metricsVariant }) {

    // State to track expanded rows
    const [expandedRows, setExpandedRows] = React.useState(new Set());

    const toggleRow = (docId) => {
        const newExpanded = new Set(expandedRows);
        if (newExpanded.has(docId)) {
            newExpanded.delete(docId);
        } else {
            newExpanded.add(docId);
        }
        setExpandedRows(newExpanded);
    };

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
                            <th className="p-3 w-8"></th>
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

                            // Calculate Timex percentage from entity counts
                            const numEvents = doc.metadata?.numEvents || 0;
                            const numTimexes = doc.metadata?.numTimexes || 0;
                            const totalEntities = numEvents + numTimexes;
                            const timexPct = totalEntities > 0 ? (numTimexes / totalEntities) * 100 : 0;

                            const isExpanded = expandedRows.has(doc.id);

                            // Get Per-Relation Metrics
                            const perClass = metrics.perClassMetrics || {};
                            const relations = Object.keys(perClass).sort();

                            return (
                                <React.Fragment key={doc.id}>
                                    <tr className={cn("border-b hover:bg-muted/50 transition-colors", isExpanded && "bg-muted/30 border-b-0")}>
                                        <td className="p-3">
                                            <button
                                                onClick={() => toggleRow(doc.id)}
                                                className="p-1 hover:bg-gray-200 rounded transition-colors"
                                            >
                                                {isExpanded ? <ChevronDown className="w-4 h-4 text-gray-500" /> : <ChevronRight className="w-4 h-4 text-gray-500" />}
                                            </button>
                                        </td>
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
                                    {isExpanded && (
                                        <tr className="bg-muted/30 border-b">
                                            <td colSpan="8" className="p-4 pt-0">
                                                <div className="bg-white rounded border overflow-hidden ml-8">
                                                    <table className="w-full text-xs">
                                                        <thead className="bg-gray-50 text-gray-700">
                                                            <tr>
                                                                <th className="p-2 text-left">Relation</th>
                                                                <th className="p-2 text-center">Accuracy</th>
                                                                <th className="p-2 text-center">F1</th>
                                                                <th className="p-2 text-center">Precision</th>
                                                                <th className="p-2 text-center">Recall</th>
                                                                <th className="p-2 text-center">Support</th>
                                                            </tr>
                                                        </thead>
                                                        <tbody>
                                                            {relations.map(rel => {
                                                                const m = perClass[rel];
                                                                // Fallback for accuracy if not present (calculate from confusion matrix if available, or just show N/A for now)
                                                                // Note: We don't have the per-doc confusion matrix easily accessible here in this view without prop drilling or heavy logic.
                                                                // If accuracy is missing, we will just show '-'
                                                                const acc = m.accuracy !== undefined ? (m.accuracy * 100).toFixed(1) + '%' : '-';

                                                                return (
                                                                    <tr key={rel} className="border-b last:border-0 hover:bg-gray-50">
                                                                        <td className="p-2 font-medium">{rel}</td>
                                                                        <td className="p-2 text-center text-blue-600 font-semibold">{acc}</td>
                                                                        <td className="p-2 text-center">{((m.f1 || 0) * 100).toFixed(1)}%</td>
                                                                        <td className="p-2 text-center">{((m.p || m.precision || 0) * 100).toFixed(1)}%</td>
                                                                        <td className="p-2 text-center">{((m.r || m.recall || 0) * 100).toFixed(1)}%</td>
                                                                        <td className="p-2 text-center">{m.support}</td>
                                                                    </tr>
                                                                );
                                                            })}
                                                        </tbody>
                                                    </table>
                                                </div>
                                            </td>
                                        </tr>
                                    )}
                                </React.Fragment>
                            );
                        })}
                    </tbody>
                </table>
            </div>
        </div>
    );
}

