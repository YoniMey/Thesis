import React, { useState, useMemo } from 'react';
import { ArrowLeft, Check, X, AlertTriangle, RefreshCw, Database, BarChart3, Eye, HelpCircle } from 'lucide-react';
import { cn } from '@/lib/utils';
import { getMetrics } from '../lib/metrics';

// Color map for entity highlighting
const ENTITY_COLORS = {
    event: "bg-blue-100 border-blue-300 text-blue-800",
    timex: "bg-green-100 border-green-300 text-green-800",
    default: "bg-gray-100 border-gray-300 text-gray-800"
};

const HIGHLIGHT_COLORS = {
    source: "bg-yellow-200 border-yellow-400",
    target: "bg-purple-200 border-purple-400"
};

export default function DocumentView({ doc, onBack, metricsVariant }) {
    // 1. Identify mode
    const isPairsMode = doc.mode === 'pairs';

    const [activeTab, setActiveTab] = useState(isPairsMode ? 'all_pairs' : 'direct_predictions');
    const [selectedEntityIds, setSelectedEntityIds] = useState(null);
    const [responseModalContent, setResponseModalContent] = useState(null);
    const [explanationModalContent, setExplanationModalContent] = useState(null);
    const [filterGold, setFilterGold] = useState('ALL');
    const [filterPred, setFilterPred] = useState('ALL');
    const [filterCorrectness, setFilterCorrectness] = useState('ALL');

    // Resolve header metrics from base metrics
    const m = getMetrics(doc.metrics, metricsVariant) || {};
    const getM = (keys) => {
        for (const k of keys) {
            if (m[k] !== undefined) return m[k];
        }
        return 0;
    };
    
    const accuracy = getM(['accuracy']);
    const pMacro = getM(['precisionMacro', 'macro_precision']);
    const rMacro = getM(['recallMacro', 'macro_recall']);
    const f1Macro = getM(['f1Macro', 'macro_f1']);
    const f1Micro = getM(['f1Micro', 'micro_f1']);
    const pMicro = getM(['precisionMicro', 'micro_precision']);
    const rMicro = getM(['recallMicro', 'micro_recall']);

    // Calculate Unknown stats
    const pairs = doc.pairs || [];
    const totalPairs = pairs.length;
    const unknownPairs = pairs.filter(p => p.goldRelation === 'UNKNOWN').length;
    const unknownPct = totalPairs > 0 ? (unknownPairs / totalPairs) * 100 : 0;

    // 2. Handle Responses (New Optimized Format vs Old Format)
    const uniqueResponses = doc.run_data.unique_responses;
    const oldPredictionsResponses = useMemo(() => {
        const raw = doc.run_data.predictions_responses;
        if (!raw) return null;
        if (typeof raw === 'object') return raw;
        try {
            return JSON.parse(raw);
        } catch (e) {
            console.error("Failed to parse predictions_responses", e);
            return {};
        }
    }, [doc.run_data.predictions_responses]);

    // Get unique relation types for filter dropdowns
    const relationTypes = useMemo(() => {
        const gold = new Set();
        const pred = new Set();
        doc.pairs.forEach(p => {
            gold.add(p.goldRelation);
            pred.add(p.predRelation);
        });
        return {
            gold: Array.from(gold).sort(),
            pred: Array.from(pred).sort()
        };
    }, [doc]);

    // Filter pairs based on active tab, exclusion rule, and relation filters
    const displayedPairs = useMemo(() => {
        return doc.pairs
            .filter(p => activeTab === 'all_pairs' || (p.sourceGroups && p.sourceGroups.includes(activeTab)))
            .filter(p => p.entity1.id !== p.entity2.id) // Exclude reflexive pairs
            .filter(p => filterGold === 'ALL' || p.goldRelation === filterGold)
            .filter(p => filterPred === 'ALL' || p.predRelation === filterPred)
            .filter(p => {
                if (filterCorrectness === 'ALL') return true;
                const isCorrect = p.goldRelation === p.predRelation;
                return filterCorrectness === 'CORRECT' ? isCorrect : !isCorrect;
            });
    }, [doc, activeTab, filterGold, filterPred, filterCorrectness]);

    // Find the selected pair based on entity IDs
    const selectedPair = useMemo(() => {
        if (!selectedEntityIds) return null;
        const [e1Id, e2Id] = selectedEntityIds.split('|');
        return doc.pairs.find(p => p.entity1.id === e1Id && p.entity2.id === e2Id);
    }, [doc, selectedEntityIds]);

    // Text Rendering with Highlights
    const renderText = () => {
        if (!doc.text_content) return null;
        
        let text = doc.text_content;
        let segments = [];
        let lastIndex = 0;

        // Highlight selected entities across all tabs
        const entitiesToHighlight = [];
        if (selectedEntityIds) {
            const [e1Id, e2Id] = selectedEntityIds.split('|');
            const pair = doc.pairs.find(p => p.entity1.id === e1Id && p.entity2.id === e2Id);
            if (pair) {
                entitiesToHighlight.push({ ...pair.entity1, type: 'source' });
                entitiesToHighlight.push({ ...pair.entity2, type: 'target' });
            }
        }
        
        // Sort entities by start index
        entitiesToHighlight.sort((a, b) => a.start - b.start);

        entitiesToHighlight.forEach(ent => {
            if (ent.start < 0 || ent.end < 0) return; // Invalid offsets

            // Text before entity
            if (ent.start > lastIndex) {
                segments.push(<span key={`text-${lastIndex}`}>{text.substring(lastIndex, ent.start)}</span>);
            }

            // Entity text
            const colorClass = ent.type === 'source' ? HIGHLIGHT_COLORS.source : HIGHLIGHT_COLORS.target;
            segments.push(
                <span 
                    key={`ent-${ent.id}-${ent.start}`} 
                    className={cn("px-0.5 border-b-2 rounded cursor-pointer", colorClass)}
                    title={`${ent.type.toUpperCase()}: ${ent.text} (${ent.id})`}
                >
                    {text.substring(ent.start, ent.end)}
                </span>
            );

            lastIndex = ent.end;
        });

        // Remaining text
        if (lastIndex < text.length) {
            segments.push(<span key={`text-end`}>{text.substring(lastIndex)}</span>);
        }

        return (
            <div className="whitespace-pre-wrap font-mono text-sm leading-relaxed p-4 bg-gray-50 rounded-md border border-border h-full overflow-auto">
                {segments.length > 0 ? segments : text}
            </div>
        );
    };

    return (
        <div className="h-full flex flex-col gap-4">
            {/* Header */}
            <div className="flex items-center gap-4 border-b border-border pb-4">
                <button onClick={onBack} className="p-2 hover:bg-secondary rounded-full">
                    <ArrowLeft className="w-5 h-5" />
                </button>
                <div>
                    <h2 className="text-xl font-bold">{doc.name}</h2>
                    <div className="flex gap-4 text-sm text-muted-foreground mt-1 flex-wrap">
                        <span className="flex items-center gap-1"><Check className="w-4 h-4 text-green-500" /> Acc: {(accuracy * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1"><BarChart3 className="w-4 h-4 text-indigo-500" /> P Mac: {(pMacro * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1"><BarChart3 className="w-4 h-4 text-purple-500" /> R Mac: {(rMacro * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1"><Database className="w-4 h-4 text-blue-500" /> F1 Mac: {(f1Macro * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1"><Database className="w-4 h-4 text-cyan-500" /> F1 Mic: {(f1Micro * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1"><BarChart3 className="w-4 h-4 text-pink-500" /> P Mic: {(pMicro * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1"><BarChart3 className="w-4 h-4 text-teal-500" /> R Mic: {(rMicro * 100).toFixed(1)}%</span>
                        <span className="flex items-center gap-1" title={`${unknownPairs} / ${totalPairs} pairs`}><HelpCircle className="w-4 h-4 text-orange-500" /> Unk: {unknownPct.toFixed(1)}%</span>
                        {!isPairsMode && (
                            <>
                                <span className="flex items-center gap-1"><AlertTriangle className="w-4 h-4 text-orange-500" /> Contra: {doc.run_data.contradiction_counter}</span>
                                <span className="flex items-center gap-1"><RefreshCw className="w-4 h-4 text-gray-500" /> Iters: {doc.run_data.number_of_iterations}</span>
                            </>
                        )}
                    </div>
                </div>
            </div>

            {/* Main Content Area (Scrollable) */}
            <div className="flex-1 min-h-0 overflow-y-auto">
                <div className="flex flex-col gap-6 pb-6">
                    {/* Content Grid */}
                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 min-h-[500px]">
                        {/* Left: Text Viewer */}
                        <div className="flex flex-col min-h-[400px]">
                            <h3 className="text-sm font-semibold mb-2 uppercase text-muted-foreground">Document Text</h3>
                            {renderText()}
                        </div>

                        {/* Right: Pairs */}
                        <div className="flex flex-col h-[600px] border border-border rounded-lg bg-white overflow-hidden">
                            {/* Tabs */}
                            {!isPairsMode ? (
                                <div className="flex border-b border-border overflow-x-auto">
                                    {['all_pairs', 'direct_predictions', 'inferred_tlinks', 'corrected_tlinks'].map(tab => (
                                        <button
                                            key={tab}
                                            onClick={() => setActiveTab(tab)}
                                            className={cn(
                                                "flex-1 py-3 text-xs font-medium uppercase tracking-wider border-b-2 transition-colors whitespace-nowrap px-4",
                                                activeTab === tab 
                                                    ? "border-primary text-primary bg-secondary/30" 
                                                    : "border-transparent text-muted-foreground hover:text-foreground"
                                            )}
                                        >
                                            {tab.replace('_', ' ')} <span className="ml-1 opacity-60">
                                                ({doc.pairs.filter(p => p.entity1.id !== p.entity2.id && (tab === 'all_pairs' || (p.sourceGroups && p.sourceGroups.includes(tab)))).length})
                                            </span>
                                        </button>
                                    ))}
                                </div>
                            ) : (
                                <div className="p-3 border-b border-border bg-secondary/20 font-medium text-sm text-foreground">
                                    All Classified Pairs ({doc.pairs.length})
                                </div>
                            )}

                            {/* Filters */}
                            <div className="flex gap-4 p-3 border-b border-border bg-secondary/20 overflow-x-auto">
                                <div className="flex items-center gap-2">
                                    <label className="text-xs font-medium whitespace-nowrap">Gold:</label>
                                    <select 
                                        value={filterGold} 
                                        onChange={(e) => setFilterGold(e.target.value)}
                                        className="text-xs border rounded px-2 py-1"
                                    >
                                        <option value="ALL">All</option>
                                        {relationTypes.gold.map(rel => (
                                            <option key={rel} value={rel}>{rel}</option>
                                        ))}
                                    </select>
                                </div>
                                <div className="flex items-center gap-2">
                                    <label className="text-xs font-medium whitespace-nowrap">Pred:</label>
                                    <select 
                                        value={filterPred} 
                                        onChange={(e) => setFilterPred(e.target.value)}
                                        className="text-xs border rounded px-2 py-1"
                                    >
                                        <option value="ALL">All</option>
                                        {relationTypes.pred.map(rel => (
                                            <option key={rel} value={rel}>{rel}</option>
                                        ))}
                                    </select>
                                </div>
                                <div className="flex items-center gap-2">
                                    <label className="text-xs font-medium whitespace-nowrap">Status:</label>
                                    <select 
                                        value={filterCorrectness} 
                                        onChange={(e) => setFilterCorrectness(e.target.value)}
                                        className="text-xs border rounded px-2 py-1"
                                    >
                                        <option value="ALL">All</option>
                                        <option value="CORRECT">Correct</option>
                                        <option value="WRONG">Wrong</option>
                                    </select>
                                </div>
                            </div>

                            {/* Pairs List */}
                            <div className="flex-1 overflow-y-auto p-0">
                                {displayedPairs.length === 0 ? (
                                    <div className="p-8 text-center text-muted-foreground text-sm">
                                        No pairs in this category.
                                    </div>
                                ) : (
                                    <table className="w-full text-sm">
                                        <thead className="bg-secondary sticky top-0">
                                            <tr>
                                                <th className="p-2 text-left pl-4">Entity Pair</th>
                                                <th className="p-2 text-left">Gold</th>
                                                <th className="p-2 text-left">Pred</th>
                                                <th className="p-2 text-left">Confidence<br/><span className="text-xs text-gray-500">Raw / Calibrated</span></th>
                                                <th className="p-2 text-left">Explanation</th>
                                                <th className="p-2 text-center w-10"></th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {displayedPairs.map(pair => {
                                                // Determine which relation to show based on the active tab
                                                let effectivePred = pair.predRelation;

                                                if (activeTab === 'corrected_tlinks' && pair.correctedRelation && pair.correctedRelation !== "NONE") {
                                                    effectivePred = pair.correctedRelation;
                                                } else if (activeTab === 'direct_predictions' && pair.directRelation && pair.directRelation !== "NONE") {
                                                    effectivePred = pair.directRelation;
                                                }
                                                
                                                const isCorrect = pair.goldRelation === effectivePred;
                                                const pairEntityIds = `${pair.entity1.id}|${pair.entity2.id}`;
                                                const isSelected = selectedEntityIds === pairEntityIds;
                                                const pairKey = `${pair.entity1.text} -- ${pair.entity2.text}`;
                                                const pairKeyParens = `(${pairKey})`;
                                                
                                                let responseContent = null;
                                                if (uniqueResponses && typeof pair.responseIdx === 'number') {
                                                    responseContent = uniqueResponses[pair.responseIdx];
                                                } else if (oldPredictionsResponses) {
                                                    responseContent = oldPredictionsResponses[pairKey] || oldPredictionsResponses[pairKeyParens];
                                                }

                                                const hasResponse = !!responseContent;

                                                return (
                                                    <tr 
                                                        key={pair.id} 
                                                        onClick={() => setSelectedEntityIds(pairEntityIds)}
                                                        className={cn(
                                                            "cursor-pointer border-b last:border-0 transition-colors hover:bg-muted/50",
                                                            isSelected ? "bg-blue-50 hover:bg-blue-100" : ""
                                                        )}
                                                    >
                                                        <td className="p-3 pl-4">
                                                            <div className="flex items-center gap-2">
                                                                <span className="px-1.5 py-0.5 bg-yellow-100 text-yellow-800 rounded text-xs max-w-[80px] truncate" title={pair.entity1.text}>{pair.entity1.text}</span>
                                                                <span className="text-muted-foreground">→</span>
                                                                <span className="px-1.5 py-0.5 bg-purple-100 text-purple-800 rounded text-xs max-w-[80px] truncate" title={pair.entity2.text}>{pair.entity2.text}</span>
                                                            </div>
                                                        </td>
                                                        <td className="p-3">
                                                            <span className="px-2 py-0.5 rounded-full bg-gray-100 text-gray-600 text-xs font-medium border border-gray-200">
                                                                {pair.goldRelation}
                                                            </span>
                                                        </td>
                                                        <td className="p-3">
                                                            <span className={cn(
                                                                "px-2 py-0.5 rounded-full text-xs font-medium border",
                                                                isCorrect 
                                                                    ? "bg-green-100 text-green-700 border-green-200" 
                                                                    : "bg-red-100 text-red-700 border-red-200"
                                                            )}>
                                                                {effectivePred}
                                                            </span>
                                                        </td>
                                                    <td className="p-3">
                                                        <div className="flex flex-col gap-1">
                                                            {pair.confidenceScore !== undefined && pair.confidenceScore !== null ? (
                                                                (() => {
                                                                    // Convert 0-1 range to 0-100 for display
                                                                    let rawScore = Number(pair.confidenceScore);
                                                                    if (rawScore >= 0 && rawScore <= 1) {
                                                                        rawScore = rawScore * 100; // Convert probability to percentage
                                                                    }
                                                                    return <span className="text-xs">Raw: {rawScore.toFixed(1)}</span>;
                                                                })()
                                                            ) : (
                                                                <span className="text-xs text-muted-foreground">Raw: —</span>
                                                            )}
                                                            {pair.calibratedConfidenceScore !== undefined && pair.calibratedConfidenceScore !== null ? (
                                                                (() => {
                                                                    // Calibrated scores are in 0-1 range, convert to 0-100
                                                                    let calibratedScore = Number(pair.calibratedConfidenceScore);
                                                                    if (calibratedScore >= 0 && calibratedScore <= 1) {
                                                                        calibratedScore = calibratedScore * 100;
                                                                    }
                                                                    return <span className="text-xs font-semibold text-blue-600">Cal: {calibratedScore.toFixed(1)}</span>;
                                                                })()
                                                            ) : (
                                                                <span className="text-xs text-muted-foreground">Cal: —</span>
                                                            )}
                                                        </div>
                                                    </td>
                                                    <td className="p-3">
                                                        {pair.explanation ? (
                                                            <button
                                                                onClick={(e) => {
                                                                    e.stopPropagation();
                                                                    setExplanationModalContent({ title: pairKey, content: pair.explanation });
                                                                }}
                                                                className="px-2 py-0.5 text-xs border rounded hover:bg-secondary"
                                                                title="View explanation"
                                                            >
                                                                View
                                                            </button>
                                                        ) : (
                                                            <span className="text-xs text-muted-foreground">—</span>
                                                        )}
                                                    </td>
                                                        <td className="p-3 text-center">
                                                            {hasResponse && (
                                                                <button
                                                                    onClick={(e) => {
                                                                        e.stopPropagation();
                                                                        setResponseModalContent({ title: pairKey, content: responseContent });
                                                                    }}
                                                                    className="p-1 hover:bg-gray-200 rounded text-gray-500"
                                                                    title="View Response"
                                                                >
                                                                    <Eye className="w-4 h-4" />
                                                                </button>
                                                            )}
                                                        </td>
                                                    </tr>
                                                );
                                            })}
                                        </tbody>
                                    </table>
                                )}
                            </div>
                        </div>
                    </div>

                    {/* Document Analytics Section (Now at Bottom) */}
                    <DocumentAnalyticsSection doc={doc} activeTab={activeTab} metricsVariant={metricsVariant} />
                </div>
            </div>

            {/* Raw Response Modal/Panel */}
            {responseModalContent && (
                <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-8 backdrop-blur-sm" onClick={() => setResponseModalContent(null)}>
                    <div className="bg-white rounded-lg shadow-xl w-full max-w-4xl h-[80vh] flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
                        <div className="p-4 border-b flex justify-between items-center">
                            <h3 className="font-bold">Raw Model Response: {responseModalContent.title}</h3>
                            <button onClick={() => setResponseModalContent(null)}><X className="w-5 h-5" /></button>
                        </div>
                        <div className="flex-1 overflow-auto p-4 bg-slate-900 text-slate-200 font-mono text-xs">
                             <pre>{formatRawResponse(responseModalContent.content)}</pre>
                        </div>
                    </div>
                </div>
            )}
            {explanationModalContent && (
                <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-8 backdrop-blur-sm" onClick={() => setExplanationModalContent(null)}>
                    <div className="bg-white rounded-lg shadow-xl w-full max-w-3xl max-h-[70vh] flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
                        <div className="p-4 border-b flex justify-between items-center">
                            <h3 className="font-bold">Explanation: {explanationModalContent.title}</h3>
                            <button onClick={() => setExplanationModalContent(null)}><X className="w-5 h-5" /></button>
                        </div>
                        <div className="flex-1 overflow-auto p-4 bg-slate-50 text-slate-900 font-mono text-sm whitespace-pre-wrap">
                            {explanationModalContent.content}
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}

// Helper to robustly format raw response
function formatRawResponse(data) {
    if (data === null || data === undefined) return "No response data available.";
    
    if (typeof data === 'object') {
        return JSON.stringify(data, null, 2);
    }
    
    if (typeof data === 'string') {
        try {
            const parsed = JSON.parse(data);
            return JSON.stringify(parsed, null, 2);
        } catch (e) {
            // Not valid JSON, return as is
            return data;
        }
    }
    
    return String(data);
}

// Document Analytics Section Component
function DocumentAnalyticsSection({ doc, activeTab, metricsVariant }) {
    // Simply retrieve the pre-calculated view data for the current tab
    // Fallback to 'all_pairs' or empty object if missing (safety check)
    const viewData = doc.view_data && doc.view_data[activeTab] 
        ? doc.view_data[activeTab] 
        : (doc.view_data?.['all_pairs'] || {});

    const activeMetrics = getMetrics(viewData, metricsVariant);

    // Extract data from the view object
    // Note: Python backend sends 'confusionMatrix' and 'perClassMetrics'
    const matrix = activeMetrics.confusionMatrix || viewData.confusionMatrix || [];
    
    // Resolve per-class metrics (base)
    const perClassData = activeMetrics.perClassMetrics || {};

    // Normalize metrics shape to avoid NaN/0 display issues
    const normalizePerClass = (m = {}) => {
        const precision = m.p ?? m.precision ?? 0;
        const recall = m.r ?? m.recall ?? 0;
        const f1 = m.f1 ?? m.F1 ?? 0;
        const support = m.support ?? 0;
        return { precision, recall, f1, support };
    };

    // Convert perClassData object to array for the table
    const perClassRows = Object.entries(perClassData).map(([relation, metrics]) => {
        const norm = normalizePerClass(metrics);
        return {
            relation,
            precision: norm.precision,
            recall: norm.recall,
            f1: norm.f1,
            support: norm.support
        };
    });
    
    const labels = doc.relationLabels || []; // Use global labels from doc metadata

    // Calculate max value for heatmap coloring
    const maxVal = matrix.length > 0 ? Math.max(...matrix.flat(), 1) : 1;

    // Heatmap colors
    const getColor = (val, max) => {
        if (val === 0) return '#ffffff';
        const intensity = Math.min(val / max, 1);
        const r = Math.floor(255 - (intensity * 155));
        const g = Math.floor(255 - (intensity * 155));
        const b = 255;
        return `rgb(${r}, ${g}, ${b})`;
    };

    return (
        <div className="mt-6 border-t pt-6">
            <h3 className="text-lg font-bold mb-4">Document Analytics - {activeTab.replace('_', ' ')}</h3>
            
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Per-Class Metrics */}
                <div className="border rounded-lg overflow-hidden bg-white">
                    <div className="bg-secondary px-4 py-2 border-b font-semibold text-sm">Per-Class Metrics</div>
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm text-left border">
                            <thead className="bg-secondary text-secondary-foreground">
                                <tr>
                                    <th className="p-2 rounded-l">Relation</th>
                                    <th className="p-2">Precision</th>
                                    <th className="p-2">Recall</th>
                                    <th className="p-2">F1</th>
                                    <th className="p-2 rounded-r">Support</th>
                                </tr>
                            </thead>
                            <tbody>
                                {perClassRows.map((row) => (
                                    <tr key={row.relation} className="border-b last:border-0">
                                        <td className="p-2 font-medium">{row.relation}</td>
                                        <td className="p-2">{(row.precision * 100).toFixed(1)}%</td>
                                        <td className="p-2">{(row.recall * 100).toFixed(1)}%</td>
                                        <td className="p-2">{(row.f1 * 100).toFixed(1)}%</td>
                                        <td className="p-2">{row.support}</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>

                {/* Confusion Matrix */}
                <div className="border rounded-lg overflow-hidden bg-white p-4">
                     <div className="font-semibold text-sm mb-4">Confusion Matrix (Rows: Gold, Cols: Pred)</div>
                    <div className="overflow-auto flex justify-center">
                        {labels.length > 0 ? (
                            <div className="grid gap-1" style={{ gridTemplateColumns: `auto repeat(${labels.length}, minmax(60px, 1fr))` }}>
                                {/* Header Row */}
                                <div className="font-bold"></div>
                                {labels.map((l, i) => (
                                    <div key={i} className="text-xs font-bold text-center p-1 truncate" title={l}>{l.substring(0, 4)}</div>
                                ))}
                                
                                {/* Rows */}
                                {labels.map((goldLabel, i) => (
                                    <React.Fragment key={i}>
                                        <div className="text-xs font-bold flex items-center justify-end pr-2 truncate" title={goldLabel}>{goldLabel.substring(0, 7)}</div>
                                        {labels.map((predLabel, j) => {
                                            const val = matrix[i]?.[j] || 0;
                                            return (
                                                <div 
                                                    key={`${i}-${j}`} 
                                                    className="h-10 flex items-center justify-center text-xs border rounded"
                                                    style={{ 
                                                        backgroundColor: getColor(val, maxVal), 
                                                        color: val > maxVal/2 ? 'white' : 'black',
                                                        minWidth: '40px'
                                                    }}
                                                    title={`Gold: ${goldLabel}, Pred: ${predLabel}, Count: ${val}`}
                                                >
                                                    {val}
                                                </div>
                                            )
                                        })}
                                    </React.Fragment>
                                ))}
                            </div>
                        ) : (
                            <div className="text-muted-foreground text-sm">No data available for this tab.</div>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
}
