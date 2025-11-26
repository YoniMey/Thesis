import json
import os
from pathlib import Path
import glob

# Input/Output Paths
RESULTS_DIR = Path("BaseLine/results")
OUTPUT_HTML = Path("BaseLine/dashboard.html")

def generate_dashboard():
    """
    Generates a single-file HTML dashboard with embedded React components and Data.
    """
    
    # 1. Load Experiment Data
    experiments = []
    if RESULTS_DIR.exists():
        json_files = list(RESULTS_DIR.glob("tlinks_extraction_result_*.json"))
        print(f"Found {len(json_files)} experiment files.")
        for jf in json_files:
            try:
                with open(jf, 'r') as f:
                    data = json.load(f)
                    experiments.append(data)
            except Exception as e:
                print(f"Error loading {jf}: {e}")
    else:
        print(f"Results directory {RESULTS_DIR} not found. Dashboard will be empty.")

    # Serialize data for JS embedding
    experiments_json = json.dumps(experiments)

    # 2. Define the HTML Template
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NLP T-Link Dashboard</title>
    
    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>
    
    <!-- React & ReactDOM -->
    <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
    <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
    
    <!-- Babel (for JSX) -->
    <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
    
    <!-- Recharts -->
    <script src="https://unpkg.com/recharts/umd/Recharts.js"></script>

    <style>
        body {{ font-family: system-ui, -apple-system, sans-serif; }}
        /* Custom scrollbar for cleanliness */
        ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        ::-webkit-scrollbar-thumb {{ background: #cbd5e1; border-radius: 4px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: #94a3b8; }}
    </style>
</head>
<body class="bg-slate-50 text-slate-900">
    <div id="root"></div>

    <script type="text/babel">
        // --- GLOBALS & UTILS ---
        const {{ useState, useEffect, useMemo }} = React;
        const {{ 
            BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell 
        }} = Recharts;

        const experiments = {experiments_json};

        function cn(...inputs) {{
            return inputs.filter(Boolean).join(" ");
        }}

        // --- ICONS (Inline SVGs to avoid dependencies) ---
        const Icons = {{
            ChevronDown: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="m6 9 6 6 6-6"/></svg>,
            ArrowLeft: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="m12 19-7-7 7-7"/><path d="M19 12H5"/></svg>,
            Check: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="M20 6 9 17l-5-5"/></svg>,
            X: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>,
            AlertTriangle: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>,
            RefreshCw: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>,
            Database: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>,
            Eye: (props) => <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" {{...props}}><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
        }};

        // --- COMPONENTS ---

        // 1. ControlTower
        function ControlTower({{ experiments, selectedExperimentId, onExperimentChange }}) {{
            const currentExp = experiments.find(e => e.id === selectedExperimentId) || experiments[0] || {{ modelName: "No Data", id: "-" }};

            return (
                <div className="sticky top-0 z-10 bg-white border-b border-slate-200 shadow-sm p-4 flex items-center justify-between">
                    <div className="flex items-center gap-4">
                        <h1 className="text-xl font-bold text-slate-900">NLP T-Link Dashboard</h1>
                        
                        <div className="relative">
                            <select 
                                className="appearance-none bg-slate-100 text-sm font-medium px-4 py-2 pr-8 rounded-md cursor-pointer border border-transparent focus:border-slate-900 focus:outline-none"
                                value={selectedExperimentId || ""}
                                onChange={{(e) => onExperimentChange(e.target.value)}}
                            >
                                {{experiments.map(exp => (
                                    <option key={{exp.id}} value={{exp.id}}>
                                        {{exp.modelName}} (BS: {{exp.batchSize}}, {{exp.isOptimized ? 'Opt' : 'Unopt'}})
                                    </option>
                                ))}}
                            </select>
                            <Icons.ChevronDown className="absolute right-2 top-1/2 transform -translate-y-1/2 w-4 h-4 text-slate-500 pointer-events-none" />
                        </div>
                    </div>

                    <div className="flex gap-4 text-sm text-slate-500">
                        <div className="flex flex-col items-end">
                           <span className="font-semibold text-slate-900">{{currentExp.modelName}}</span>
                           <span className="text-xs">ID: {{currentExp.id}}</span>
                        </div>
                    </div>
                </div>
            );
        }}

        // 2. GlobalMetrics
        const HEATMAP_COLORS = [
          '#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6', '#4292c6', '#2171b5', '#08519c', '#08306b'
        ];

        const getColor = (val, max) => {{
          if (val === 0) return '#ffffff';
          const index = Math.min(Math.floor((val / max) * (HEATMAP_COLORS.length - 1)), HEATMAP_COLORS.length - 1);
          return HEATMAP_COLORS[index];
        }};

        function GlobalMetrics({{ experiment }}) {{
            if (!experiment) return null;

            const {{ globalMetrics, documents }} = experiment;
            
            const chartData = documents.map(doc => ({{
                name: doc.name.replace('.tml', ''),
                accuracy: doc.metrics.accuracy,
                f1: doc.metrics.f1,
            }})).sort((a, b) => b.f1 - a.f1);

            const perClassRows = Object.entries(globalMetrics.perClassMetrics || {{}}).map(([rel, m]) => ({{
                relation: rel,
                ...m
            }}));

            const labels = globalMetrics.relationLabels || ["BEFORE", "AFTER", "SIMULTANEOUS", "INCLUDES", "IS_INCLUDED", "VAGUE"];
            const matrix = globalMetrics.confusionMatrix || [];
            let maxVal = 0;
            matrix.forEach(row => row.forEach(val => {{ if(val > maxVal) maxVal = val; }}));

            return (
                <div className="space-y-6">
                    <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
                        <KpiCard label="Accuracy" value={{(globalMetrics.accuracy * 100).toFixed(1) + '%'}} />
                        <KpiCard label="F1 Macro" value={{(globalMetrics.f1Macro * 100).toFixed(1) + '%'}} />
                        <KpiCard label="Total Docs" value={{globalMetrics.totalDocs}} />
                        <KpiCard label="Total Pairs" value={{globalMetrics.totalPairs}} />
                        <KpiCard label="Avg Time" value={{globalMetrics.totalTime ? `${{(globalMetrics.totalTime / globalMetrics.totalDocs).toFixed(2)}}s` : 'N/A'}} />
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                        <div className="bg-white p-4 rounded-lg border border-slate-200 shadow-sm">
                            <h3 className="text-lg font-semibold mb-4">Document Performance</h3>
                            <div className="h-80">
                                <ResponsiveContainer width="100%" height="100%">
                                    <BarChart data={{chartData}}>
                                        <CartesianGrid strokeDasharray="3 3" vertical={{false}} />
                                        <XAxis dataKey="name" hide />
                                        <YAxis />
                                        <Tooltip />
                                        <Legend />
                                        <Bar dataKey="f1" fill="#8884d8" name="F1 Score" />
                                        <Bar dataKey="accuracy" fill="#82ca9d" name="Accuracy" />
                                    </BarChart>
                                </ResponsiveContainer>
                            </div>
                        </div>

                        <div className="bg-white p-4 rounded-lg border border-slate-200 shadow-sm overflow-auto">
                            <h3 className="text-lg font-semibold mb-4">Per-Class Metrics</h3>
                            <table className="w-full text-sm text-left">
                                <thead className="bg-slate-100 text-slate-700">
                                    <tr>
                                        <th className="p-2 rounded-l">Relation</th>
                                        <th className="p-2">Precision</th>
                                        <th className="p-2">Recall</th>
                                        <th className="p-2 rounded-r">F1</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {{perClassRows.map((row) => (
                                        <tr key={{row.relation}} className="border-b last:border-0">
                                            <td className="p-2 font-medium">{{row.relation}}</td>
                                            <td className="p-2">{{(row.p * 100).toFixed(1)}}%</td>
                                            <td className="p-2">{{(row.r * 100).toFixed(1)}}%</td>
                                            <td className="p-2">{{(row.f1 * 100).toFixed(1)}}%</td>
                                        </tr>
                                    ))}}
                                </tbody>
                            </table>
                        </div>
                    </div>

                    <div className="bg-white p-6 rounded-lg border border-slate-200 shadow-sm">
                        <h3 className="text-lg font-semibold mb-4">Aggregate Confusion Matrix (Rows: Gold, Cols: Pred)</h3>
                        <div className="overflow-auto flex justify-center">
                            <div className="grid gap-1" style={{{{ gridTemplateColumns: `auto repeat(${{labels.length}}, minmax(60px, 1fr))` }}}}>
                                <div className="font-bold"></div>
                                {{labels.map((l, i) => (
                                    <div key={{i}} className="text-xs font-bold text-center p-1 truncate" title={{l}}>{{l.substring(0, 4)}}</div>
                                ))}}
                                
                                {{labels.map((goldLabel, i) => (
                                    <React.Fragment key={{i}}>
                                        <div className="text-xs font-bold flex items-center justify-end pr-2 truncate" title={{goldLabel}}>{{goldLabel.substring(0, 7)}}</div>
                                        {{labels.map((predLabel, j) => {{
                                             const val = matrix[i] ? matrix[i][j] : 0;
                                             return (
                                                <div 
                                                    key={{`${{i}}-${{j}}`}} 
                                                    className="h-10 flex items-center justify-center text-xs border rounded"
                                                    style={{{{ backgroundColor: getColor(val, maxVal), color: val > maxVal/2 ? 'white' : 'black' }}}}
                                                    title={{`Gold: ${{goldLabel}}, Pred: ${{predLabel}}, Count: ${{val}}`}}
                                                >
                                                    {{val}}
                                                </div>
                                             )
                                        }})}}
                                    </React.Fragment>
                                ))}}
                            </div>
                        </div>
                    </div>
                </div>
            );
        }}

        function KpiCard({{ label, value }}) {{
            return (
                <div className="bg-white p-4 rounded-lg border border-slate-200 shadow-sm flex flex-col items-center justify-center text-center">
                    <span className="text-2xl font-bold text-slate-900">{{value}}</span>
                    <span className="text-xs text-slate-500 uppercase tracking-wider mt-1">{{label}}</span>
                </div>
            )
        }}

        // 3. DocumentList
        function DocumentList({{ documents, onSelectDoc }}) {{
            return (
                <div className="bg-white rounded-lg border border-slate-200 shadow-sm">
                    <div className="p-4 border-b border-slate-200 flex justify-between items-center">
                        <h3 className="text-lg font-semibold">Document Analysis</h3>
                    </div>
                    <div className="overflow-x-auto">
                        <table className="w-full text-sm text-left">
                            <thead className="bg-slate-100 text-slate-700">
                                <tr>
                                    <th className="p-3">Doc Name</th>
                                    <th className="p-3 text-center">Accuracy</th>
                                    <th className="p-3 text-center">F1 Score</th>
                                    <th className="p-3 text-center">Contradictions</th>
                                    <th className="p-3 text-right">Actions</th>
                                </tr>
                            </thead>
                            <tbody>
                                {{documents.map((doc) => (
                                    <tr key={{doc.id}} className="border-b hover:bg-slate-50 transition-colors">
                                        <td className="p-3 font-medium max-w-[200px] truncate" title={{doc.name}}>
                                            {{doc.name}}
                                        </td>
                                        <td className="p-3 text-center">{{(doc.metrics.accuracy * 100).toFixed(1)}}%</td>
                                        <td className="p-3 text-center">{{(doc.metrics.f1 * 100).toFixed(1)}}%</td>
                                        <td className="p-3 text-center">{{doc.run_data.contradiction_counter}}</td>
                                        <td className="p-3 text-right">
                                            <button 
                                                onClick={{() => onSelectDoc(doc.id)}}
                                                className="inline-flex items-center gap-1 px-3 py-1.5 bg-slate-900 text-white rounded-md text-xs hover:bg-slate-800"
                                            >
                                                <Icons.Eye className="w-3 h-3" />
                                                Deep Dive
                                            </button>
                                        </td>
                                    </tr>
                                ))}}
                            </tbody>
                        </table>
                    </div>
                </div>
            );
        }}

        // 4. DocumentView
        const HIGHLIGHT_COLORS = {{
            source: "bg-yellow-200 border-yellow-400",
            target: "bg-purple-200 border-purple-400"
        }};

        function DocumentView({{ doc, onBack }}) {{
            const [activeTab, setActiveTab] = useState('direct_predictions');
            const [selectedPairId, setSelectedPairId] = useState(null);
            const [showRawResponse, setShowRawResponse] = useState(false);

            const displayedPairs = useMemo(() => {{
                if (!doc.run_data.groups || !doc.run_data.groups[activeTab]) return [];
                return doc.pairs.filter(p => p.source_group === activeTab);
            }}, [doc, activeTab]);

            const selectedPair = useMemo(() => 
                doc.pairs.find(p => p.id === selectedPairId), 
            [doc, selectedPairId]);

            const renderText = () => {{
                if (!doc.text_content) return null;
                
                let text = doc.text_content;
                let segments = [];
                let lastIndex = 0;
                
                const entitiesToHighlight = [];
                if (selectedPair) {{
                    entitiesToHighlight.push({{ ...selectedPair.entity1, type: 'source' }});
                    entitiesToHighlight.push({{ ...selectedPair.entity2, type: 'target' }});
                }}
                
                entitiesToHighlight.sort((a, b) => a.start - b.start);

                entitiesToHighlight.forEach(ent => {{
                    if (ent.start < 0 || ent.end < 0) return;

                    if (ent.start > lastIndex) {{
                        segments.push(<span key={{`text-${{lastIndex}}`}}>{{text.substring(lastIndex, ent.start)}}</span>);
                    }}

                    const colorClass = ent.type === 'source' ? HIGHLIGHT_COLORS.source : HIGHLIGHT_COLORS.target;
                    segments.push(
                        <span 
                            key={{`ent-${{ent.id}}-${{ent.start}}`}} 
                            className={{cn("px-0.5 border-b-2 rounded cursor-pointer", colorClass)}}
                            title={{`${{ent.type.toUpperCase()}}: ${{ent.text}} (${{ent.id}})`}}
                        >
                            {{text.substring(ent.start, ent.end)}}
                        </span>
                    );

                    lastIndex = ent.end;
                }});

                if (lastIndex < text.length) {{
                    segments.push(<span key={{`text-end`}}>{{text.substring(lastIndex)}}</span>);
                }}

                return (
                    <div className="whitespace-pre-wrap font-mono text-sm leading-relaxed p-4 bg-slate-50 rounded-md border border-slate-200 h-full overflow-auto">
                        {{segments.length > 0 ? segments : text}}
                    </div>
                );
            }};

            return (
                <div className="h-full flex flex-col gap-4">
                    <div className="flex items-center gap-4 border-b border-slate-200 pb-4">
                        <button onClick={{onBack}} className="p-2 hover:bg-slate-100 rounded-full">
                            <Icons.ArrowLeft className="w-5 h-5" />
                        </button>
                        <div>
                            <h2 className="text-xl font-bold">{{doc.name}}</h2>
                            <div className="flex gap-4 text-sm text-slate-500 mt-1">
                                <span className="flex items-center gap-1"><Icons.Check className="w-4 h-4 text-green-500" /> Acc: {{(doc.metrics.accuracy * 100).toFixed(1)}}%</span>
                                <span className="flex items-center gap-1"><Icons.Database className="w-4 h-4 text-blue-500" /> F1: {{(doc.metrics.f1 * 100).toFixed(1)}}%</span>
                                <span className="flex items-center gap-1"><Icons.AlertTriangle className="w-4 h-4 text-orange-500" /> Contradictions: {{doc.run_data.contradiction_counter}}</span>
                                <span className="flex items-center gap-1"><Icons.RefreshCw className="w-4 h-4 text-slate-500" /> Iterations: {{doc.run_data.number_of_iterations}}</span>
                            </div>
                        </div>
                        <div className="ml-auto">
                             <button 
                                onClick={{() => setShowRawResponse(!showRawResponse)}}
                                className="text-xs bg-slate-100 px-3 py-1 rounded border border-slate-200 hover:bg-slate-200"
                            >
                                {{showRawResponse ? "Hide Raw Response" : "View Raw Response"}}
                             </button>
                        </div>
                    </div>

                    <div className="flex-1 grid grid-cols-1 lg:grid-cols-2 gap-6 min-h-0">
                        <div className="flex flex-col min-h-[400px]">
                            <h3 className="text-sm font-semibold mb-2 uppercase text-slate-500">Document Text</h3>
                            {{renderText()}}
                        </div>

                        <div className="flex flex-col min-h-[400px] border border-slate-200 rounded-lg bg-white overflow-hidden">
                             <div className="flex border-b border-slate-200">
                                {{['direct_predictions', 'inferred_tlinks', 'corrected_tlinks'].map(tab => (
                                    <button
                                        key={{tab}}
                                        onClick={{() => setActiveTab(tab)}}
                                        className={{cn(
                                            "flex-1 py-3 text-xs font-medium uppercase tracking-wider border-b-2 transition-colors",
                                            activeTab === tab 
                                                ? "border-slate-900 text-slate-900 bg-slate-100" 
                                                : "border-transparent text-slate-500 hover:text-slate-900"
                                        )}}
                                    >
                                        {{tab.replace('_', ' ')}} <span className="ml-1 opacity-60">({{doc.run_data.groups?.[tab]?.length || 0}})</span>
                                    </button>
                                ))}}
                             </div>

                             <div className="flex-1 overflow-y-auto p-0">
                                {{displayedPairs.length === 0 ? (
                                    <div className="p-8 text-center text-slate-500 text-sm">
                                        No pairs in this category.
                                    </div>
                                ) : (
                                    <table className="w-full text-sm">
                                        <thead className="bg-slate-100 sticky top-0">
                                            <tr>
                                                <th className="p-2 text-left pl-4">Entity Pair</th>
                                                <th className="p-2 text-left">Gold</th>
                                                <th className="p-2 text-left">Pred</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {{displayedPairs.map(pair => {{
                                                const isCorrect = pair.gold_relation === pair.pred_relation;
                                                const isSelected = selectedPairId === pair.id;
                                                
                                                return (
                                                    <tr 
                                                        key={{pair.id}} 
                                                        onClick={{() => setSelectedPairId(pair.id)}}
                                                        className={{cn(
                                                            "cursor-pointer border-b last:border-0 transition-colors hover:bg-slate-50",
                                                            isSelected ? "bg-blue-50 hover:bg-blue-100" : ""
                                                        )}}
                                                    >
                                                        <td className="p-3 pl-4">
                                                            <div className="flex items-center gap-2">
                                                                <span className="px-1.5 py-0.5 bg-yellow-100 text-yellow-800 rounded text-xs max-w-[80px] truncate" title={{pair.entity1.text}}>{{pair.entity1.text}}</span>
                                                                <span className="text-slate-500">→</span>
                                                                <span className="px-1.5 py-0.5 bg-purple-100 text-purple-800 rounded text-xs max-w-[80px] truncate" title={{pair.entity2.text}}>{{pair.entity2.text}}</span>
                                                            </div>
                                                        </td>
                                                        <td className="p-3">
                                                            <span className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 text-xs font-medium border border-slate-200">
                                                                {{pair.gold_relation}}
                                                            </span>
                                                        </td>
                                                        <td className="p-3">
                                                            <span className={{cn(
                                                                "px-2 py-0.5 rounded-full text-xs font-medium border",
                                                                isCorrect 
                                                                    ? "bg-green-100 text-green-700 border-green-200" 
                                                                    : "bg-red-100 text-red-700 border-red-200"
                                                            )}}>
                                                                {{pair.pred_relation}}
                                                            </span>
                                                        </td>
                                                    </tr>
                                                );
                                            }})}}
                                        </tbody>
                                    </table>
                                )}}
                             </div>
                        </div>
                    </div>

                    {{showRawResponse && (
                        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-8 backdrop-blur-sm" onClick={{() => setShowRawResponse(false)}}>
                            <div className="bg-white rounded-lg shadow-xl w-full max-w-4xl h-[80vh] flex flex-col overflow-hidden" onClick={{e => e.stopPropagation()}}>
                                <div className="p-4 border-b flex justify-between items-center">
                                    <h3 className="font-bold">Raw Model Response</h3>
                                    <button onClick={{() => setShowRawResponse(false)}}><Icons.X className="w-5 h-5" /></button>
                                </div>
                                <div className="flex-1 overflow-auto p-4 bg-slate-900 text-slate-200 font-mono text-xs">
                                     <pre>{{
                                         typeof doc.run_data.predictions_responses === 'string' 
                                            ? doc.run_data.predictions_responses 
                                            : JSON.stringify(JSON.parse(doc.run_data.predictions_responses || "{{}}"), null, 2)
                                     }}</pre>
                                </div>
                            </div>
                        </div>
                    )}}
                </div>
            );
        }}

        // 5. App
        function App() {{
            const [selectedExperimentId, setSelectedExperimentId] = useState(null);
            const [selectedDocId, setSelectedDocId] = useState(null);
            const [view, setView] = useState('dashboard');

            useEffect(() => {{
                if (experiments.length > 0) {{
                    setSelectedExperimentId(experiments[0].id);
                }}
            }}, []);

            const activeExperiment = experiments.find(e => e.id === selectedExperimentId);

            const handleSelectDoc = (docId) => {{
                setSelectedDocId(docId);
                setView('document');
            }};

            const handleBackToDashboard = () => {{
                setSelectedDocId(null);
                setView('dashboard');
            }};

            if (experiments.length === 0) {{
                return (
                    <div className="min-h-screen flex flex-col items-center justify-center text-slate-500">
                        <h1 className="text-2xl font-bold text-slate-900 mb-2">No Experiments Found</h1>
                        <p>Run your python script to generate results in BaseLine/results/.</p>
                    </div>
                );
            }}

            if (!activeExperiment) return <div className="flex items-center justify-center h-screen">Loading...</div>;

            return (
                <div className="min-h-screen flex flex-col font-sans">
                    <ControlTower 
                        experiments={{experiments}}
                        selectedExperimentId={{selectedExperimentId}}
                        onExperimentChange={{setSelectedExperimentId}}
                    />

                    <main className="flex-1 p-6 max-w-[1600px] mx-auto w-full">
                        {{view === 'dashboard' ? (
                            <div className="space-y-8 animate-in fade-in duration-500">
                                <section>
                                   <h2 className="text-2xl font-bold mb-6 text-slate-800">Global Performance</h2>
                                   <GlobalMetrics experiment={{activeExperiment}} />
                                </section>
                                <section>
                                   <DocumentList 
                                      documents={{activeExperiment.documents}} 
                                      onSelectDoc={{handleSelectDoc}}
                                   />
                                </section>
                            </div>
                        ) : (
                            <div className="h-[calc(100vh-100px)]">
                                <DocumentView 
                                    doc={{activeExperiment.documents.find(d => d.id === selectedDocId)}}
                                    onBack={{handleBackToDashboard}}
                                />
                            </div>
                        )}}
                    </main>
                </div>
            );
        }}

        const root = ReactDOM.createRoot(document.getElementById('root'));
        root.render(<App />);
    </script>
</body>
</html>
    """

    with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)
    
    print(f"✅ Dashboard generated at: {OUTPUT_HTML.absolute()}")
    print("👉 Open this file in your browser to view results.")

if __name__ == "__main__":
    generate_dashboard()

