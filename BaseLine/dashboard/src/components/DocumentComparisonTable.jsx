import React, { useState, useMemo } from 'react';
import { ArrowUpDown, ArrowUp, ArrowDown } from 'lucide-react';
import { getMetrics } from '../lib/metrics';
import { cn } from '@/lib/utils';

export default function DocumentComparisonTable({ experiments, metricsVariant }) {
    const [sortConfig, setSortConfig] = useState({ key: 'avgF1', direction: 'desc' }); // 'asc' | 'desc'

    if (!experiments || experiments.length === 0) return null;

    // Process data
    const tableData = useMemo(() => {
        const docMap = new Map();

        // 1. Gather all documents and their metrics per experiment
        experiments.forEach(exp => {
            if (!exp.documents) return;

            exp.documents.forEach(doc => {
                if (!docMap.has(doc.name)) {
                    docMap.set(doc.name, {
                        name: doc.name,
                        exps: {},
                        totalAcc: 0,
                        totalF1: 0,
                        totalZ: 0,
                        zCount: 0,
                        count: 0
                    });
                }
                const entry = docMap.get(doc.name);
                const metrics = getMetrics(doc.metrics, metricsVariant);

                entry.exps[exp.id] = {
                    accuracy: metrics.accuracy || 0,
                    f1Macro: metrics.f1Macro || 0,
                    zScore: doc.z_score || 0,
                    present: true
                };

                entry.totalAcc += (metrics.accuracy || 0);
                entry.totalF1 += (metrics.f1Macro || 0);
                if (doc.z_score !== undefined && doc.z_score !== null) {
                    entry.totalZ += doc.z_score;
                    entry.zCount += 1;
                }
                entry.count += 1;
            });
        });

        // 2. Calculate averages and format as array
        const rows = Array.from(docMap.values()).map(entry => ({
            name: entry.name,
            avgAcc: entry.count > 0 ? entry.totalAcc / entry.count : 0,
            avgF1: entry.count > 0 ? entry.totalF1 / entry.count : 0,
            difficultyScore: entry.zCount > 0 ? -1 * (entry.totalZ / entry.zCount) : 0,
            experiments: entry.exps,
            count: entry.count
        }));

        // 3. Sort
        return rows.sort((a, b) => {
            const { key, direction } = sortConfig;
            let valA = a[key];
            let valB = b[key];

            // Handle string vs number
            if (typeof valA === 'string') {
                valA = valA.toLowerCase();
                valB = valB.toLowerCase();
            }

            if (valA < valB) return direction === 'asc' ? -1 : 1;
            if (valA > valB) return direction === 'asc' ? 1 : -1;
            return 0;
        });

    }, [experiments, metricsVariant, sortConfig]);

    const handleSort = (key) => {
        setSortConfig(current => ({
            key,
            direction: current.key === key && current.direction === 'desc' ? 'asc' : 'desc'
        }));
    };

    const SortIcon = ({ columnKey }) => {
        if (sortConfig.key !== columnKey) return <ArrowUpDown className="w-3 h-3 opacity-30 ml-1" />;
        return sortConfig.direction === 'asc'
            ? <ArrowUp className="w-3 h-3 ml-1 text-primary" />
            : <ArrowDown className="w-3 h-3 ml-1 text-primary" />;
    };

    return (
        <div className="bg-white rounded-lg border border-border shadow-sm overflow-hidden mt-8">
            <div className="p-4 border-b border-border flex justify-between items-center">
                <h3 className="text-lg font-semibold text-primary/80">Document Comparison</h3>
                <div className="text-xs text-muted-foreground">
                    Sorted by {sortConfig.key === 'name' ? 'Name' : sortConfig.key === 'avgAcc' ? 'Avg Accuracy' : sortConfig.key === 'difficultyScore' ? 'Difficulty' : 'Avg F1 Macro'} ({sortConfig.direction})
                </div>
            </div>

            <div className="overflow-x-auto">
                <table className="w-full text-sm text-left">
                    <thead className="bg-secondary text-secondary-foreground text-xs font-medium">
                        <tr>
                            <th
                                className="p-3 cursor-pointer hover:bg-secondary/80 transition-colors whitespace-nowrap sticky left-0 bg-secondary z-10"
                                onClick={() => handleSort('name')}
                            >
                                <div className="flex items-center">Document Name <SortIcon columnKey="name" /></div>
                            </th>
                            <th
                                className="p-3 cursor-pointer hover:bg-secondary/80 transition-colors text-center border-l border-border/50"
                                onClick={() => handleSort('avgF1')}
                                title="Average F1 Macro across experiments"
                            >
                                <div className="flex items-center justify-center">Avg F1 <SortIcon columnKey="avgF1" /></div>
                            </th>
                            <th
                                className="p-3 cursor-pointer hover:bg-secondary/80 transition-colors text-center"
                                onClick={() => handleSort('avgAcc')}
                                title="Average Accuracy across experiments"
                            >
                                <div className="flex items-center justify-center">Avg Acc <SortIcon columnKey="avgAcc" /></div>
                            </th>
                            <th
                                className="p-3 cursor-pointer hover:bg-secondary/80 transition-colors text-center border-l border-border/50"
                                onClick={() => handleSort('difficultyScore')}
                                title="Document Difficulty Score (Z-Score based)"
                            >
                                <div className="flex items-center justify-center">Diff. (Z) <SortIcon columnKey="difficultyScore" /></div>
                            </th>
                            {/* Experiment Headers */}
                            {experiments.map(exp => (
                                <th key={exp.id} className="p-3 text-center border-l border-border/50 min-w-[100px]">
                                    <div className="flex flex-col items-center">
                                        <span className="truncate max-w-[120px]" title={exp.modelName}>{exp.modelName}</span>
                                        <span className="text-[10px] font-normal opacity-70 truncate max-w-[120px]">{exp.mode}</span>
                                    </div>
                                </th>
                            ))}
                        </tr>
                    </thead>
                    <tbody>
                        {tableData.map((row) => (
                            <tr key={row.name} className="border-b last:border-0 hover:bg-muted/50 transition-colors">
                                <td className="p-3 font-medium max-w-[250px] truncate sticky left-0 bg-white shadow-[2px_0_5px_-2px_rgba(0,0,0,0.1)] z-10" title={row.name}>
                                    {row.name}
                                </td>
                                <td className="p-3 text-center font-bold text-primary border-l border-border/50 bg-secondary/5">
                                    {(row.avgF1 * 100).toFixed(1)}%
                                </td>
                                <td className="p-3 text-center border-border/50 bg-secondary/5">
                                    {(row.avgAcc * 100).toFixed(1)}%
                                </td>
                                <td className="p-3 text-center border-l border-border/50 bg-secondary/5 font-mono text-xs">
                                    {row.difficultyScore.toFixed(3)}
                                </td>
                                {experiments.map(exp => {
                                    const metrics = row.experiments[exp.id];
                                    if (!metrics || !metrics.present) {
                                        return <td key={exp.id} className="p-3 text-center text-muted-foreground text-xs border-l border-border/50">—</td>;
                                    }
                                    return (
                                        <td key={exp.id} className="p-3 text-center border-l border-border/50">
                                            <div className="flex flex-col">
                                                <span className="font-medium text-xs">F1: {(metrics.f1Macro * 100).toFixed(1)}%</span>
                                                <span className="text-[10px] text-muted-foreground">Acc: {(metrics.accuracy * 100).toFixed(1)}%</span>
                                            </div>
                                        </td>
                                    );
                                })}
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
            <div className="p-2 text-xs text-muted-foreground bg-gray-50 border-t">
                Showing {tableData.length} documents. Averages are calculated based on available data for each document.
            </div>
        </div>
    );
}
