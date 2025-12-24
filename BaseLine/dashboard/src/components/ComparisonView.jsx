import React, { useState, useMemo } from 'react';
import {
    BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import { ArrowLeft, ChevronDown, ChevronRight } from 'lucide-react';
import { getMetrics } from '../lib/metrics';
import DocumentComparisonTable from './DocumentComparisonTable';

// Helper to calculate consistency metrics for a set of experiments
const computeConsistency = (experiments) => {
    const pairMap = new Map(); // Key: docName|pairID -> { meta, correctCount, predictions: { expId: rel } }
    const docPairCounts = new Map(); // Key: docName -> total pairs count
    const docTextMap = new Map(); // Key: docName -> text content

    experiments.forEach(exp => {
        exp.documents.forEach(doc => {
            // Store document text if not present
            if (!docTextMap.has(doc.name) && doc.text_content) {
                docTextMap.set(doc.name, doc.text_content);
            }

            // Count total pairs per document (using the first experiment as reference)
            if (!docPairCounts.has(doc.name)) {
                docPairCounts.set(doc.name, doc.pairs.length);
            }

            doc.pairs.forEach(pair => {
                const key = `${doc.name}|${pair.id}`;
                if (!pairMap.has(key)) {
                    pairMap.set(key, {
                        key,
                        docName: doc.name,
                        entity1: pair.entity1,
                        entity2: pair.entity2,
                        goldRelation: pair.goldRelation, // Initial assumption, might need adjustment if gold varies
                        correctCount: 0,
                        predictions: {}
                    });
                }
                const entry = pairMap.get(key);

                // Record prediction and correctness based on this experiment's gold
                const pred = pair.predRelation;
                const isCorrect = pred === pair.goldRelation;

                entry.predictions[exp.id] = {
                    relation: pred,
                    isCorrect: isCorrect
                };

                // Check correctness
                if (isCorrect) {
                    entry.correctCount++;
                }
            });
        });
    });

    // Group by correctCount
    const counts = {}; // 0 -> [], 1 -> [], ...
    // Initialize buckets
    for (let i = 0; i <= experiments.length; i++) {
        counts[i] = [];
    }

    pairMap.forEach(value => {
        if (counts[value.correctCount]) {
            counts[value.correctCount].push(value);
        }
    });

    const histData = Object.keys(counts).map(k => ({
        correctCount: parseInt(k),
        numPairs: counts[k].length
    }));

    return { histogramData: histData, pairsByCount: counts, docPairCounts, docTextMap };
};

// Component for a Single Document's Collapsible Section
function DocumentGroup({ docName, pairs, experiments, totalDocPairs, textContent }) {
    const [isOpen, setIsOpen] = useState(false);
    const [selectedPair, setSelectedPair] = useState(null);

    // Helper to render text with highlights
    const renderHighlightedText = () => {
        if (!textContent || !selectedPair) return null;

        const e1 = selectedPair.entity1;
        const e2 = selectedPair.entity2;

        if (!e1 || !e2 || e1.start === -1 || e2.start === -1) {
            return <div className="p-4 text-sm text-gray-700 whitespace-pre-wrap">{textContent}</div>;
        }

        // Sort entities by start position
        const sortedEnts = [
            { ...e1, color: 'bg-blue-200', label: 'E1' },
            { ...e2, color: 'bg-green-200', label: 'E2' }
        ].sort((a, b) => a.start - b.start);

        const first = sortedEnts[0];
        const second = sortedEnts[1];

        // Ensure no overlap logic for simplicity (assuming entities don't overlap for now or handled simply)
        // Split text: [Before] [E1] [Between] [E2] [After]
        // Note: Nested/Overlapping entities require more complex logic.

        let before, mid, after, p1, p2;

        // Check for simple non-overlapping case
        if (first.end <= second.start) {
            before = textContent.substring(0, first.start);
            p1 = textContent.substring(first.start, first.end);
            mid = textContent.substring(first.end, second.start);
            p2 = textContent.substring(second.start, second.end);
            after = textContent.substring(second.end);

            return (
                <div className="p-4 text-sm text-gray-700 whitespace-pre-wrap border-b bg-gray-50 mb-4 rounded leading-relaxed">
                    {before}
                    <span className={`${first.color} px-1 rounded font-medium border border-blue-300 relative group`}>
                        {p1}
                        <span className="absolute -top-4 left-0 text-[10px] text-blue-700 font-bold">{first.label}</span>
                    </span>
                    {mid}
                    <span className={`${second.color} px-1 rounded font-medium border border-green-300 relative group`}>
                        {p2}
                        <span className="absolute -top-4 left-0 text-green-700 font-bold">{second.label}</span>
                    </span>
                    {after}
                </div>
            );
        } else {
            // Overlapping case fallback - just highlight whole range or raw text
            return <div className="p-4 text-sm text-gray-700 whitespace-pre-wrap">{textContent} (Entities overlap, highlighting disabled)</div>;
        }
    };

    return (
        <div className="border rounded-md mb-2 bg-white">
            <button
                onClick={() => setIsOpen(!isOpen)}
                className="w-full flex items-center justify-between p-3 bg-gray-50 hover:bg-gray-100 transition-colors rounded-t-md text-left"
            >
                <div className="flex items-center gap-2">
                    {isOpen ? <ChevronDown className="w-4 h-4 text-gray-500" /> : <ChevronRight className="w-4 h-4 text-gray-500" />}
                    <span className="font-medium text-sm">{docName}</span>
                    <span className="text-xs text-muted-foreground ml-2">({pairs.length}/{totalDocPairs} pairs)</span>
                </div>
            </button>

            {isOpen && (
                <div className="border-t">
                    {/* Text Viewer Area */}
                    {selectedPair && (
                        <div className="relative">
                            <button
                                onClick={() => setSelectedPair(null)}
                                className="absolute top-2 right-2 text-xs text-gray-500 hover:text-gray-700 bg-white border rounded px-2 py-1"
                            >
                                Close Text
                            </button>
                            {renderHighlightedText()}
                        </div>
                    )}

                    <div className="overflow-x-auto p-2">
                        <table className="w-full text-sm text-left">
                            <thead className="bg-secondary text-secondary-foreground text-xs">
                                <tr>
                                    <th className="p-2">Entity 1</th>
                                    <th className="p-2">Entity 2</th>
                                    <th className="p-2">Gold</th>
                                    {experiments.map(exp => (
                                        <th key={exp.id} className="p-2 truncate max-w-[80px]" title={exp.modelName}>
                                            {exp.modelName.substring(0, 10)}...
                                        </th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {pairs.map((pair) => (
                                    <tr
                                        key={pair.key}
                                        className={`border-b last:border-0 hover:bg-blue-50 cursor-pointer ${selectedPair === pair ? 'bg-blue-100' : ''}`}
                                        onClick={() => setSelectedPair(pair === selectedPair ? null : pair)}
                                    >
                                        <td className="p-2 truncate max-w-[120px]" title={pair.entity1.text}>{pair.entity1.text}</td>
                                        <td className="p-2 truncate max-w-[120px]" title={pair.entity2.text}>{pair.entity2.text}</td>
                                        <td className="p-2 font-bold text-xs text-primary">{pair.goldRelation}</td>
                                        {experiments.map(exp => {
                                            const predObj = pair.predictions[exp.id] || { relation: "N/A", isCorrect: false };
                                            const isCorrect = predObj.isCorrect;
                                            const pred = predObj.relation;
                                            return (
                                                <td key={exp.id} className={`p-2 text-xs ${isCorrect ? 'text-green-600 font-medium' : 'text-red-500'}`}>
                                                    {pred}
                                                </td>
                                            );
                                        })}
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>
            )}
        </div>
    );
}

export default function ComparisonView({ experiments, metricsVariant }) {
    // State for Deep Dive
    // We need to track which group (Standard/StartPoint) and which bucket (correct count) is selected
    const [drillDownState, setDrillDownState] = useState(null); // { type: 'standard'|'startPoint', count: number }

    if (!experiments || experiments.length === 0) return <div>No experiments to compare.</div>;

    // Split experiments by type
    const { standardExperiments, startPointExperiments } = useMemo(() => {
        const std = [];
        const sp = [];
        experiments.forEach(exp => {
            if (exp.mode && exp.mode.includes('start_point')) {
                sp.push(exp);
            } else {
                std.push(exp);
            }
        });
        return { standardExperiments: std, startPointExperiments: sp };
    }, [experiments]);

    // Compute Consistency for each group
    const standardConsistency = useMemo(() =>
        standardExperiments.length > 0 ? computeConsistency(standardExperiments) : null
        , [standardExperiments]);

    const startPointConsistency = useMemo(() =>
        startPointExperiments.length > 0 ? computeConsistency(startPointExperiments) : null
        , [startPointExperiments]);


    // Prepare main table data (all combined)
    const data = useMemo(() => experiments.map(exp => {
        const gm = getMetrics(exp.globalMetrics, metricsVariant);
        const topK = exp.globalMetrics.topKMetrics || {};
        const dist = exp.globalMetrics.distanceAnalysis || {};
        return {
            id: exp.id,
            name: `${exp.modelName} (${exp.mode}, BS:${exp.batchSize}, ${exp.isOptimized ? 'Opt' : 'Unopt'})`,
            batchSize: exp.batchSize,
            isOptimized: exp.isOptimized,
            mode: exp.mode,
            accuracy: gm.accuracy,
            f1Macro: gm.f1Macro,
            f1Micro: gm.f1Micro,
            precisionMacro: gm.precisionMacro,
            recallMacro: gm.recallMacro,
            accuracyAt2: topK.accuracy || 0,
            f1MacroAt2: topK.f1Macro || 0,
            totalDocs: exp.globalMetrics.totalDocs,
            totalTime: exp.globalMetrics.totalTime,
            totalLLMCalls: exp.globalMetrics.totalLLMCalls,
            pointBiserial: dist.pointBiserial || 0,
        };
    }).sort((a, b) => b.f1Macro - a.f1Macro), [experiments, metricsVariant]);


    // --- Drill Down View ---
    if (drillDownState) {
        const isStandard = drillDownState.type === 'standard';
        const activeConsistency = isStandard ? standardConsistency : startPointConsistency;
        const activeExperiments = isStandard ? standardExperiments : startPointExperiments;
        const selectedPairs = activeConsistency ? activeConsistency.pairsByCount[drillDownState.count] : [];

        // Group selected pairs by document
        const pairsByDoc = {};
        selectedPairs.forEach(p => {
            if (!pairsByDoc[p.docName]) {
                pairsByDoc[p.docName] = [];
            }
            pairsByDoc[p.docName].push(p);
        });
        const sortedDocNames = Object.keys(pairsByDoc).sort();

        return (
            <div className="space-y-6 animate-in fade-in duration-500">
                <div className="flex items-center gap-4">
                    <button
                        onClick={() => setDrillDownState(null)}
                        className="p-2 hover:bg-gray-100 rounded-full transition-colors"
                    >
                        <ArrowLeft className="w-6 h-6" />
                    </button>
                    <h2 className="text-2xl font-bold text-primary/80">
                        Deep Dive: {isStandard ? "Standard" : "Start-Point"} Pairs Correct in {drillDownState.count} / {activeExperiments.length} Experiments
                    </h2>
                </div>

                <div className="bg-white rounded-lg border border-border shadow-sm p-4">
                    <div className="mb-4">
                        <span className="font-medium">Total Pairs: {selectedPairs.length} | Documents: {sortedDocNames.length}</span>
                    </div>

                    <div className="space-y-2">
                        {sortedDocNames.map(docName => (
                            <DocumentGroup
                                key={docName}
                                docName={docName}
                                pairs={pairsByDoc[docName]}
                                experiments={activeExperiments}
                                totalDocPairs={activeConsistency.docPairCounts.get(docName) || 0}
                                textContent={activeConsistency.docTextMap.get(docName)}
                            />
                        ))}
                    </div>
                </div>
            </div>
        );
    }

    // --- Main View ---
    return (
        <div className="space-y-8 animate-in fade-in duration-500">
            <h2 className="text-2xl font-bold mb-6 text-primary/80">Experiments Comparison</h2>

            {/* Chart Section */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
                    <h3 className="text-lg font-semibold mb-4">F1 Macro Comparison</h3>
                    <div className="h-96">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={data} layout="vertical" margin={{ left: 10, right: 10, top: 10, bottom: 10 }}>
                                <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={true} />
                                <XAxis type="number" domain={[0, 1]} tickFormatter={(val) => (val * 100).toFixed(0) + '%'} />
                                <YAxis dataKey="name" type="category" width={150} tick={{ fontSize: 10 }} interval={0} />
                                <Tooltip formatter={(value) => (value * 100).toFixed(1) + '%'} />
                                <Legend />
                                <Bar dataKey="f1Macro" fill="#8884d8" name="F1 Macro" barSize={20} label={{ position: 'right', formatter: (v) => (v * 100).toFixed(1) + '%' }} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                {/* Consistency Charts */}
                <div className="space-y-6">
                    {/* Standard Experiments Consistency */}
                    {standardConsistency && (
                        <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
                            <h3 className="text-lg font-semibold mb-4">Consistency (Standard Experiments)</h3>
                            <p className="text-xs text-muted-foreground mb-2">Pairs correct in X of {standardExperiments.length} experiments</p>
                            <div className="h-40">
                                <ResponsiveContainer width="100%" height="100%">
                                    <BarChart data={standardConsistency.histogramData} onClick={(data) => {
                                        if (data && data.activePayload && data.activePayload.length > 0) {
                                            setDrillDownState({
                                                type: 'standard',
                                                count: data.activePayload[0].payload.correctCount
                                            });
                                        }
                                    }}>
                                        <CartesianGrid strokeDasharray="3 3" vertical={false} />
                                        <XAxis dataKey="correctCount" />
                                        <YAxis />
                                        <Tooltip cursor={{ fill: 'transparent' }} />
                                        <Bar dataKey="numPairs" fill="#ffc658" name="Pairs" className="cursor-pointer hover:opacity-80" />
                                    </BarChart>
                                </ResponsiveContainer>
                            </div>
                        </div>
                    )}

                    {/* Start-Point Experiments Consistency */}
                    {startPointConsistency && (
                        <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
                            <h3 className="text-lg font-semibold mb-4">Consistency (Start-Point Experiments)</h3>
                            <p className="text-xs text-muted-foreground mb-2">Pairs correct in X of {startPointExperiments.length} experiments</p>
                            <div className="h-40">
                                <ResponsiveContainer width="100%" height="100%">
                                    <BarChart data={startPointConsistency.histogramData} onClick={(data) => {
                                        if (data && data.activePayload && data.activePayload.length > 0) {
                                            setDrillDownState({
                                                type: 'startPoint',
                                                count: data.activePayload[0].payload.correctCount
                                            });
                                        }
                                    }}>
                                        <CartesianGrid strokeDasharray="3 3" vertical={false} />
                                        <XAxis dataKey="correctCount" />
                                        <YAxis />
                                        <Tooltip cursor={{ fill: 'transparent' }} />
                                        <Bar dataKey="numPairs" fill="#82ca9d" name="Pairs" className="cursor-pointer hover:opacity-80" />
                                    </BarChart>
                                </ResponsiveContainer>
                            </div>
                        </div>
                    )}
                </div>
            </div>

            {/* Table Section */}
            <div className="bg-white rounded-lg border border-border shadow-sm overflow-hidden">
                <div className="overflow-x-auto">
                    <table className="w-full text-sm text-left">
                        <thead className="bg-secondary text-secondary-foreground">
                            <tr>
                                <th className="p-3 font-medium">Model Name</th>
                                <th className="p-3 font-medium text-center">Mode</th>
                                <th className="p-3 font-medium text-center">BS</th>
                                <th className="p-3 font-medium text-center">Opt</th>
                                <th className="p-3 font-medium text-center">Acc</th>
                                <th className="p-3 font-medium text-center">F1 Macro</th>
                                <th className="p-3 font-medium text-center">F1 Micro</th>
                                <th className="p-3 font-medium text-center">Prec Macro</th>
                                <th className="p-3 font-medium text-center">Rec Macro</th>
                                <th className="p-3 font-medium text-center">R_pb</th>
                                <th className="p-3 font-medium text-center">Total Time</th>
                                <th className="p-3 font-medium text-center">Total Calls</th>
                                <th className="p-3 font-medium text-center border-l">Acc @2</th>
                                <th className="p-3 font-medium text-center">F1 Macro @2</th>
                            </tr>
                        </thead>
                        <tbody>
                            {data.map((row) => (
                                <tr key={row.id} className="border-b last:border-0 hover:bg-gray-50">
                                    <td className="p-3 font-medium text-foreground max-w-[200px] truncate" title={row.name}>{row.name}</td>
                                    <td className="p-3 text-center">{row.mode}</td>
                                    <td className="p-3 text-center">{row.batchSize}</td>
                                    <td className="p-3 text-center">
                                        {row.isOptimized ? (
                                            <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-green-100 text-green-800">Yes</span>
                                        ) : (
                                            <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-gray-100 text-gray-800">No</span>
                                        )}
                                    </td>
                                    <td className="p-3 text-center">{(row.accuracy * 100).toFixed(1)}%</td>
                                    <td className="p-3 text-center font-bold text-primary">{(row.f1Macro * 100).toFixed(1)}%</td>
                                    <td className="p-3 text-center">{(row.f1Micro * 100).toFixed(1)}%</td>
                                    <td className="p-3 text-center">{(row.precisionMacro * 100).toFixed(1)}%</td>
                                    <td className="p-3 text-center">{(row.recallMacro * 100).toFixed(1)}%</td>
                                    <td className="p-3 text-center">{row.pointBiserial.toFixed(3)}</td>
                                    <td className="p-3 text-center">{row.totalTime ? `${(row.totalTime / 60).toFixed(1)}m` : '-'}</td>
                                    <td className="p-3 text-center">{row.totalLLMCalls || '-'}</td>
                                    <td className="p-3 text-center border-l">{(row.accuracyAt2 * 100).toFixed(1)}%</td>
                                    <td className="p-3 text-center">{(row.f1MacroAt2 * 100).toFixed(1)}%</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>

            {/* Document Comparison Table */}
            <DocumentComparisonTable experiments={experiments} metricsVariant={metricsVariant} />
        </div>
    );
}
