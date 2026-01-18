import { useState, useMemo } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, Check, X, AlertTriangle, RefreshCw, HelpCircle, Database, MessageSquare, CheckCircle, XCircle, Users } from 'lucide-react';
import { cn } from '@/lib/utils';
import { useAppContext } from '../App';
import { getMetrics } from '@/lib/metrics';
import RelationMatrix from '../components/ui/RelationMatrix';
import IsolatedEntitiesMatrix from '../components/ui/IsolatedEntitiesMatrix';
import PerClassMetricsTable from '../components/ui/PerClassMetricsTable';
import ConfusionMatrix from '../components/ui/ConfusionMatrix';

// NT Type badge styles - bounded vs unbounded
const NT_TYPE_STYLES = {
  bounded: "bg-purple-100 text-purple-700 border-purple-300",
  unbounded: "bg-orange-100 text-orange-700 border-orange-300",
  unknown: "bg-gray-100 text-gray-500 border-gray-300"
};

/**
 * Parse NT type string to determine if bounded or unbounded
 */
function parseNtType(ntType) {
  if (!ntType) return null;
  const upper = ntType.toUpperCase();
  if (upper.includes('B')) return 'bounded';
  if (upper.includes('U')) return 'unbounded';
  return 'unknown';
}

/**
 * NtTypeBadge - Visual indicator for bounded/unbounded events
 */
function NtTypeBadge({ ntType }) {
  const parsed = parseNtType(ntType);
  if (!parsed) return null;

  const label = parsed === 'bounded' ? 'B' : parsed === 'unbounded' ? 'U' : '?';
  const title = parsed === 'bounded' ? 'Bounded event' : parsed === 'unbounded' ? 'Unbounded event' : 'Unknown type';

  return (
    <span
      className={cn(
        "inline-flex items-center justify-center w-4 h-4 text-[10px] font-bold rounded border",
        NT_TYPE_STYLES[parsed]
      )}
      title={`${title} (${ntType})`}
    >
      {label}
    </span>
  );
}

/**
 * NtBranchBadge - Shows branch information when present
 */
function NtBranchBadge({ branch }) {
  if (!branch || branch.trim() === '') return <span className="text-muted-foreground">-</span>;

  return (
    <span
      className="inline-flex items-center px-1 py-0.5 text-[10px] font-mono bg-amber-50 text-amber-700 border border-amber-200 rounded"
      title={`Branch: ${branch}`}
    >
      ⑂{branch}
    </span>
  );
}

const HIGHLIGHT_COLORS = {
  source: "bg-yellow-200 border-yellow-400",
  target: "bg-purple-200 border-purple-400",
  // Isolation status colors
  TP: "bg-green-200 border-green-400",
  TN: "bg-blue-200 border-blue-400",
  FP: "bg-orange-200 border-orange-400",
  FN: "bg-red-200 border-red-400"
};

const STATUS_COLORS = {
  TP: { bg: "bg-green-100", text: "text-green-700", label: "True Positive" },
  TN: { bg: "bg-blue-100", text: "text-blue-700", label: "True Negative" },
  FP: { bg: "bg-orange-100", text: "text-orange-700", label: "False Positive" },
  FN: { bg: "bg-red-100", text: "text-red-700", label: "False Negative" }
};

export default function DocumentDeepDive() {
  const { mode, docId } = useParams();
  const navigate = useNavigate();
  const { activeExperiment, metricsVariant, dataSourceFilter, setDataSourceFilter, datasets } = useAppContext();

  // Check if this is isolated mode
  const isIsolatedMode = mode === 'isolated';

  // Use global dataSourceFilter as the active tab (synced with header dropdown)
  const activeTab = dataSourceFilter;
  const setActiveTab = setDataSourceFilter;

  const [selectedEntityIds, setSelectedEntityIds] = useState(null);
  const [selectedEntityId, setSelectedEntityId] = useState(null);
  const [responseModalContent, setResponseModalContent] = useState(null);
  const [explanationModalContent, setExplanationModalContent] = useState(null);
  const [filterGold, setFilterGold] = useState('ALL');
  const [filterPred, setFilterPred] = useState('ALL');
  const [filterCorrectness, setFilterCorrectness] = useState('ALL');
  const [filterStatus, setFilterStatus] = useState('ALL');

  // Get the experiment for current mode (same logic as ExperimentDashboard)
  const { experimentsByMode } = useAppContext();

  const modeExperiments = useMemo(() => {
    if (mode === 'closure') return experimentsByMode.closure || [];
    if (mode === 'pairs') return experimentsByMode.pairs || [];
    if (mode === 'isolated') return experimentsByMode.isolated || [];
    return [];
  }, [mode, experimentsByMode]);

  // Use activeExperiment if it matches the mode, otherwise use first of mode
  const experiment = useMemo(() => {
    if (activeExperiment && modeExperiments.some(e => e.id === activeExperiment.id)) {
      return activeExperiment;
    }
    return modeExperiments[0] || null;
  }, [activeExperiment, modeExperiments]);

  // Find the document (handle both documents and docs array names)
  const doc = useMemo(() => {
    if (!experiment) return null;
    const docs = experiment.documents || experiment.docs || [];
    return docs.find(d => d.id === docId);
  }, [experiment, docId]);

  // Build NT annotations lookup from dataset
  // Uses doc.name to find matching document in dataset (since experiment doc IDs have prefixes)
  // Maps entityId (or eiid) -> { ntType, ntBranch, ntTime }
  const ntAnnotationsMap = useMemo(() => {
    const map = new Map();
    if (!doc) return map;

    // The doc.name contains the clean document ID (e.g., "CNN19980126.1600.1104")
    const docName = doc.name || doc.id;

    // Find the matching document in datasets
    for (const dataset of (datasets || [])) {
      // Try to match by name or id - also handle if docId ends with the dataset doc id
      const datasetDoc = dataset.documents?.find(d =>
        d.id === docName ||
        d.name === docName ||
        d.id === docId ||
        docId?.endsWith(d.id) ||
        docId?.endsWith(d.name)
      );
      if (datasetDoc) {
        // Index events by id and eiid (as strings for consistent matching)
        for (const event of (datasetDoc.events || [])) {
          if (event.ntType) {
            // Store with string keys for consistent lookup
            map.set(String(event.id), { ntType: event.ntType, ntBranch: event.ntBranch, ntTime: event.ntTime });
            if (event.eiid) {
              map.set(String(event.eiid), { ntType: event.ntType, ntBranch: event.ntBranch, ntTime: event.ntTime });
            }
          }
        }
        // Index timexes as well
        for (const timex of (datasetDoc.timexes || [])) {
          if (timex.ntType) {
            map.set(String(timex.id), { ntType: timex.ntType, ntBranch: timex.ntBranch, ntTime: timex.ntTime });
          }
        }
        break;
      }
    }
    return map;
  }, [datasets, doc, docId]);

  // Extract tlinks, events, and timexes for the current document from dataset (for isolated mode matrix)
  const { documentTlinks, documentEvents, documentTimexes } = useMemo(() => {
    if (!doc || !isIsolatedMode) return { documentTlinks: [], documentEvents: [], documentTimexes: [] };

    const docName = doc.name || doc.id;

    for (const dataset of (datasets || [])) {
      const datasetDoc = dataset.documents?.find(d =>
        d.id === docName ||
        d.name === docName ||
        d.id === docId ||
        docId?.endsWith(d.id) ||
        docId?.endsWith(d.name)
      );
      if (datasetDoc) {
        return {
          documentTlinks: datasetDoc.tlinks || [],
          documentEvents: datasetDoc.events || [],
          documentTimexes: datasetDoc.timexes || []
        };
      }
    }
    return { documentTlinks: [], documentEvents: [], documentTimexes: [] };
  }, [datasets, doc, docId, isIsolatedMode]);

  // Helper to get NT type for an entity
  // Handles different entity ID formats:
  // - Direct numeric IDs: "0", "1", "15"
  // - Isolated mode format: "released(0)", "went(10)" -> extracts "0", "10"
  const getNtType = (entityId) => {
    if (!entityId) return null;
    const idStr = String(entityId);

    // First try direct lookup
    let result = ntAnnotationsMap.get(idStr)?.ntType;
    if (result) return result;

    // For isolated mode: extract numeric ID from "text(number)" format
    const match = idStr.match(/\((\d+)\)$/);
    if (match) {
      result = ntAnnotationsMap.get(match[1])?.ntType;
      if (result) return result;
    }

    return null;
  };

  // Helper to get NT branch for an entity
  // Same logic as getNtType but retrieves ntBranch field
  const getNtBranch = (entityId) => {
    if (!entityId) return null;
    const idStr = String(entityId);

    // First try direct lookup
    let result = ntAnnotationsMap.get(idStr)?.ntBranch;
    if (result) return result;

    // For isolated mode: extract numeric ID from "text(number)" format
    const match = idStr.match(/\((\d+)\)$/);
    if (match) {
      result = ntAnnotationsMap.get(match[1])?.ntBranch;
      if (result) return result;
    }

    return null;
  };

  if (!doc) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <p className="text-lg text-muted-foreground">Document not found.</p>
          <button
            onClick={() => navigate(`/experiments/${mode}`)}
            className="mt-4 px-4 py-2 bg-primary text-primary-foreground rounded-md"
          >
            Back to Experiments
          </button>
        </div>
      </div>
    );
  }

  const isPairsMode = doc.mode === 'pairs';

  // Get metrics for the selected data source (synced with header and tabs)
  const metrics = useMemo(() => {
    if (isIsolatedMode) {
      // For isolated mode, metrics are directly on doc.metrics
      return doc.metrics || {};
    }
    const viewData = doc.view_data?.[activeTab] || doc.view_data?.['all_pairs'] || doc.metrics || {};
    return getMetrics(viewData, metricsVariant);
  }, [doc.view_data, doc.metrics, activeTab, metricsVariant, isIsolatedMode]);

  // Extract entity predictions for isolated mode
  const entityPredictions = useMemo(() => {
    if (!isIsolatedMode || !doc.entity_predictions) return [];
    return Object.entries(doc.entity_predictions).map(([entityId, pred]) => ({
      id: entityId,
      ...pred
    }));
  }, [isIsolatedMode, doc.entity_predictions]);

  // Filter entity predictions based on status filter
  const filteredEntityPredictions = useMemo(() => {
    if (filterStatus === 'ALL') return entityPredictions;
    return entityPredictions.filter(e => e.status === filterStatus);
  }, [entityPredictions, filterStatus]);

  // Extract entities from pairs (for non-isolated mode)
  const entities = useMemo(() => {
    if (isIsolatedMode) return [];
    const entityMap = new Map();
    doc.pairs?.forEach(pair => {
      if (pair.entity1) entityMap.set(pair.entity1.id, pair.entity1);
      if (pair.entity2) entityMap.set(pair.entity2.id, pair.entity2);
    });
    return Array.from(entityMap.values());
  }, [doc.pairs, isIsolatedMode]);

  // Get unique relation types for filters
  const relationTypes = useMemo(() => {
    const gold = new Set();
    const pred = new Set();
    doc.pairs?.forEach(p => {
      gold.add(p.goldRelation);
      pred.add(p.predRelation);
    });
    return {
      gold: Array.from(gold).sort(),
      pred: Array.from(pred).sort()
    };
  }, [doc.pairs]);

  // Filter pairs
  const displayedPairs = useMemo(() => {
    return (doc.pairs || [])
      .filter(p => activeTab === 'all_pairs' || (p.sourceGroups?.includes(activeTab)))
      .filter(p => p.entity1?.id !== p.entity2?.id)
      .filter(p => {
        let effectivePred = p.predRelation;
        if (activeTab === 'corrected_tlinks' && p.correctedRelation && p.correctedRelation !== "NONE") {
          effectivePred = p.correctedRelation;
        } else if (activeTab === 'direct_predictions' && p.directRelation && p.directRelation !== "NONE") {
          effectivePred = p.directRelation;
        }

        if (filterGold !== 'ALL' && p.goldRelation !== filterGold) return false;
        if (filterPred !== 'ALL' && effectivePred !== filterPred) return false;
        if (filterCorrectness !== 'ALL') {
          const isCorrect = p.goldRelation === effectivePred;
          return filterCorrectness === 'CORRECT' ? isCorrect : !isCorrect;
        }
        return true;
      });
  }, [doc.pairs, activeTab, filterGold, filterPred, filterCorrectness]);

  // Handle entity/cell selection sync
  const handleEntityClick = (entityId) => {
    setSelectedEntityIds(entityId === selectedEntityIds?.split('|')[0] ? null : `${entityId}|`);
  };

  const handleCellClick = (e1Id, e2Id) => {
    setSelectedEntityIds(`${e1Id}|${e2Id}`);
  };

  const handlePairClick = (pair) => {
    setSelectedEntityIds(`${pair.entity1.id}|${pair.entity2.id}`);
  };

  // Render text with highlights
  const renderText = () => {
    if (!doc.text_content) {
      return (
        <div className="text-muted-foreground p-4 bg-gray-50 rounded-md border border-border">
          {isIsolatedMode
            ? "Text content not available for isolated experiments. Entity predictions are shown in the table on the right."
            : "No text content available for this document."}
        </div>
      );
    }

    let text = doc.text_content;
    let segments = [];
    let lastIndex = 0;

    const entitiesToHighlight = [];

    if (isIsolatedMode) {
      // For isolated mode, highlight selected entity or all entities based on status
      if (selectedEntityId) {
        const entity = entityPredictions.find(e => e.id === selectedEntityId || e.entity_id === selectedEntityId);
        if (entity) {
          const offsets = entity.offsets || [-1, -1];
          entitiesToHighlight.push({
            id: entity.id || entity.entity_id,
            text: entity.entity_text,
            start: offsets[0],
            end: offsets[1],
            status: entity.status,
            type: entity.status // Use status as type for color
          });
        }
      } else {
        // Highlight all visible entities
        filteredEntityPredictions.forEach(entity => {
          const offsets = entity.offsets || [-1, -1];
          if (offsets[0] >= 0 && offsets[1] >= 0) {
            entitiesToHighlight.push({
              id: entity.id || entity.entity_id,
              text: entity.entity_text,
              start: offsets[0],
              end: offsets[1],
              status: entity.status,
              type: entity.status
            });
          }
        });
      }
    } else {
      // Standard pairs mode
      if (selectedEntityIds) {
        const [e1Id, e2Id] = selectedEntityIds.split('|');
        const pair = doc.pairs?.find(p => p.entity1?.id === e1Id && p.entity2?.id === e2Id);
        if (pair) {
          entitiesToHighlight.push({ ...pair.entity1, type: 'source' });
          entitiesToHighlight.push({ ...pair.entity2, type: 'target' });
        } else {
          // Single entity selection
          const entity = entities.find(e => e.id === e1Id);
          if (entity) {
            entitiesToHighlight.push({ ...entity, type: 'source' });
          }
        }
      }
    }

    entitiesToHighlight.sort((a, b) => a.start - b.start);

    entitiesToHighlight.forEach(ent => {
      if (ent.start < 0 || ent.end < 0) return;

      if (ent.start > lastIndex) {
        segments.push(<span key={`text-${lastIndex}`}>{text.substring(lastIndex, ent.start)}</span>);
      }

      // Get color class based on type (status for isolated, source/target for pairs)
      const colorClass = HIGHLIGHT_COLORS[ent.type] || HIGHLIGHT_COLORS.source;
      const title = isIsolatedMode
        ? `${ent.status}: ${ent.text} (${ent.id})`
        : `${ent.type.toUpperCase()}: ${ent.text} (${ent.id})`;

      segments.push(
        <span
          key={`ent-${ent.id}-${ent.start}`}
          className={cn("px-0.5 border-b-2 rounded cursor-pointer", colorClass)}
          title={title}
          onClick={() => isIsolatedMode && setSelectedEntityId(ent.id === selectedEntityId ? null : ent.id)}
        >
          {text.substring(ent.start, ent.end)}
        </span>
      );

      lastIndex = ent.end;
    });

    if (lastIndex < text.length) {
      segments.push(<span key="text-end">{text.substring(lastIndex)}</span>);
    }

    return (
      <div className="whitespace-pre-wrap font-mono text-sm leading-relaxed p-4 bg-gray-50 rounded-md border border-border h-full overflow-auto">
        {segments.length > 0 ? segments : text}
      </div>
    );
  };

  // Calculate stats based on filtered pairs for current data source
  const filteredPairsForStats = useMemo(() => {
    if (activeTab === 'all_pairs') return doc.pairs || [];
    return (doc.pairs || []).filter(p => p.sourceGroups?.includes(activeTab));
  }, [doc.pairs, activeTab]);

  const unknownPairs = filteredPairsForStats.filter(p => p.goldRelation === 'UNKNOWN' || p.goldRelation === 'UNKNOWN_START_POINT').length || 0;
  const totalPairs = filteredPairsForStats.length || 0;
  const unknownPct = totalPairs > 0 ? (unknownPairs / totalPairs) * 100 : 0;

  // Render isolated mode header stats
  const renderIsolatedHeader = () => (
    <div className="flex gap-4 text-sm text-muted-foreground mt-1 flex-wrap">
      <span className="flex items-center gap-1"><Users className="w-4 h-4 text-gray-500" /> Entities: {entityPredictions.length}</span>
      <span className="flex items-center gap-1"><Check className="w-4 h-4 text-green-500" /> Acc: {((metrics.accuracy || 0) * 100).toFixed(1)}%</span>
      <span className="flex items-center gap-1"><Database className="w-4 h-4 text-blue-500" /> F1: {((metrics.f1 || 0) * 100).toFixed(1)}%</span>
      <span className="flex items-center gap-1 text-green-600"><CheckCircle className="w-4 h-4" /> TP: {metrics.tp || 0}</span>
      <span className="flex items-center gap-1 text-orange-600"><XCircle className="w-4 h-4" /> FP: {metrics.fp || 0}</span>
      <span className="flex items-center gap-1 text-blue-600"><CheckCircle className="w-4 h-4" /> TN: {metrics.tn || 0}</span>
      <span className="flex items-center gap-1 text-red-600"><XCircle className="w-4 h-4" /> FN: {metrics.fn || 0}</span>
    </div>
  );

  // Render standard pairs mode header stats
  const renderPairsHeader = () => (
    <div className="flex gap-4 text-sm text-muted-foreground mt-1 flex-wrap">
      <span className="flex items-center gap-1"><Check className="w-4 h-4 text-green-500" /> Acc: {((metrics.accuracy || 0) * 100).toFixed(1)}%</span>
      <span className="flex items-center gap-1"><Database className="w-4 h-4 text-blue-500" /> F1 Mac: {((metrics.f1Macro || 0) * 100).toFixed(1)}%</span>
      <span className="flex items-center gap-1"><Database className="w-4 h-4 text-cyan-500" /> F1 Mic: {((metrics.f1Micro || 0) * 100).toFixed(1)}%</span>
      <span className="flex items-center gap-1" title={`${unknownPairs} / ${totalPairs} pairs`}><HelpCircle className="w-4 h-4 text-orange-500" /> Unk: {unknownPct.toFixed(1)}%</span>
      {!isPairsMode && (
        <>
          <span className="flex items-center gap-1"><AlertTriangle className="w-4 h-4 text-orange-500" /> Contra: {doc.run_data?.contradiction_counter || 0}</span>
          <span className="flex items-center gap-1"><RefreshCw className="w-4 h-4 text-gray-500" /> Iters: {doc.run_data?.number_of_iterations || 0}</span>
        </>
      )}
    </div>
  );

  return (
    <div className="h-full flex flex-col gap-4">
      {/* Header */}
      <div className="flex items-center gap-4 border-b border-border pb-4">
        <button onClick={() => navigate(`/experiments/${mode}`)} className="p-2 hover:bg-secondary rounded-full">
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <h2 className="text-xl font-bold">{doc.name}</h2>
          {isIsolatedMode ? renderIsolatedHeader() : renderPairsHeader()}
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 min-h-0 overflow-y-auto">
        {isIsolatedMode ? (
          /* ===== ISOLATED MODE CONTENT ===== */
          <>
            {/* Row 1: Text Viewer and Entity Predictions Table */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
              {/* Left: Text Viewer */}
              <div className="flex flex-col min-h-[350px]">
                <h3 className="text-sm font-semibold mb-2 uppercase text-muted-foreground">Document Text</h3>
                <div className="flex-1 overflow-auto">
                  {renderText()}
                </div>
                {/* Legend for highlight colors */}
                <div className="mt-2 flex flex-wrap gap-2 text-xs">
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-green-200 border border-green-400"></span> TP</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-blue-200 border border-blue-400"></span> TN</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-orange-200 border border-orange-400"></span> FP</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-red-200 border border-red-400"></span> FN</span>
                </div>
              </div>

              {/* Right: Entity Predictions Table */}
              <div className="flex flex-col border border-border rounded-lg bg-white overflow-hidden">
                <div className="p-3 border-b border-border bg-secondary/20 font-medium text-sm flex justify-between items-center">
                  <span>Entity Predictions ({filteredEntityPredictions.length})</span>
                </div>

                {/* Status Filter */}
                <div className="flex gap-2 p-2 border-b border-border bg-secondary/20 flex-wrap">
                  <select
                    value={filterStatus}
                    onChange={(e) => setFilterStatus(e.target.value)}
                    className="text-xs border rounded px-2 py-1"
                  >
                    <option value="ALL">Status: All</option>
                    <option value="TP">True Positive (TP)</option>
                    <option value="TN">True Negative (TN)</option>
                    <option value="FP">False Positive (FP)</option>
                    <option value="FN">False Negative (FN)</option>
                  </select>
                </div>

                {/* Entity List */}
                <div className="flex-1 overflow-y-auto max-h-[350px]">
                  {filteredEntityPredictions.length === 0 ? (
                    <div className="p-8 text-center text-muted-foreground text-sm">No entities match the filter.</div>
                  ) : (
                    <table className="w-full text-xs">
                      <thead className="bg-secondary sticky top-0">
                        <tr>
                          <th className="p-2 text-left">Entity</th>
                          <th className="p-2 text-left">Type</th>
                          <th className="p-2 text-left">NT Type</th>
                          <th className="p-2 text-left">NT Branch</th>
                          <th className="p-2 text-center">GT</th>
                          <th className="p-2 text-center">Pred</th>
                          <th className="p-2 text-center">Status</th>
                          <th className="p-2 text-center">Conf</th>
                          <th className="p-2 text-center">Expl</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredEntityPredictions.map(entity => {
                          const statusColor = STATUS_COLORS[entity.status] || {};
                          const isSelected = selectedEntityId === entity.id || selectedEntityId === entity.entity_id;
                          const confidence = entity.confidence_score || entity.confidenceScore || 0;

                          return (
                            <tr
                              key={entity.id || entity.entity_id}
                              onClick={() => setSelectedEntityId(isSelected ? null : (entity.id || entity.entity_id))}
                              className={cn(
                                "cursor-pointer border-b hover:bg-muted/50",
                                isSelected && "bg-blue-50"
                              )}
                            >
                              <td className="p-2 font-medium max-w-[120px] truncate" title={entity.entity_text}>
                                <span className="inline-flex items-center gap-1">
                                  <NtTypeBadge ntType={entity.nt_type || getNtType(entity.id || entity.entity_id)} />
                                  {entity.entity_text}
                                </span>
                              </td>
                              <td className="p-2 text-muted-foreground">
                                {entity.entity_type}
                              </td>
                              <td className="p-2 text-muted-foreground font-mono text-center">
                                {entity.nt_type || getNtType(entity.id || entity.entity_id) || '-'}
                              </td>
                              <td className="p-2 text-center">
                                <NtBranchBadge branch={entity.nt_branch || getNtBranch(entity.id || entity.entity_id)} />
                              </td>
                              <td className="p-2 text-center">
                                <span className={cn(
                                  "px-1.5 py-0.5 rounded text-xs",
                                  entity.gt_isolated ? "bg-green-100 text-green-700" : "bg-gray-100 text-gray-700"
                                )}>
                                  {entity.gt_isolated ? 'Yes' : 'No'}
                                </span>
                              </td>
                              <td className="p-2 text-center">
                                <span className={cn(
                                  "px-1.5 py-0.5 rounded text-xs",
                                  entity.pred_isolated ? "bg-blue-100 text-blue-700" : "bg-gray-100 text-gray-700"
                                )}>
                                  {entity.pred_isolated ? 'Yes' : 'No'}
                                </span>
                              </td>
                              <td className="p-2 text-center">
                                <span className={cn(
                                  "px-1.5 py-0.5 rounded text-xs font-medium",
                                  statusColor.bg, statusColor.text
                                )}>
                                  {entity.status}
                                </span>
                              </td>
                              <td className="p-2 text-center text-muted-foreground">
                                {(confidence * 100).toFixed(0)}%
                              </td>
                              <td className="p-2 text-center">
                                {entity.explanation && (
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setExplanationModalContent({
                                        title: entity.entity_text,
                                        content: entity.explanation
                                      });
                                    }}
                                    className="p-1 hover:bg-gray-200 rounded text-gray-500 hover:text-gray-900"
                                    title="View Explanation"
                                  >
                                    <MessageSquare className="w-3 h-3" />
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

            {/* Row 2: Entity Relations Matrix */}
            <div className="mb-6">
              <IsolatedEntitiesMatrix
                entityPredictions={entityPredictions}
                tlinks={documentTlinks}
                events={documentEvents}
                timexes={documentTimexes}
                selectedEntityId={selectedEntityId}
                onEntityClick={(id) => setSelectedEntityId(id === selectedEntityId ? null : id)}
                onCellClick={(e1Id, e2Id, cell) => {
                  // Could show pair details in a modal or highlight both entities
                  setSelectedEntityId(e1Id);
                }}
                fullWidth={true}
              />
            </div>

            {/* Row 3: Isolation Analytics */}
            <div className="border-t pt-6">
              <h3 className="text-lg font-bold mb-4">Isolation Analytics</h3>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Confusion Matrix (2x2) */}
                <ConfusionMatrix
                  matrix={doc.confusion_matrix || metrics.confusion_matrix || metrics.confusionMatrix}
                  labels={['Isolated', 'Not Isolated']}
                  title="Isolation Confusion Matrix"
                />

                {/* Status Summary */}
                <div className="bg-white rounded-lg border border-border p-4">
                  <h4 className="text-sm font-semibold mb-4 uppercase text-muted-foreground">Status Summary</h4>
                  <div className="grid grid-cols-2 gap-4">
                    <div className="text-center p-4 bg-green-500/10 rounded-lg">
                      <div className="text-2xl font-bold text-green-600">{metrics.tp || 0}</div>
                      <div className="text-sm text-muted-foreground">True Positives</div>
                      <div className="text-xs text-muted-foreground mt-1">
                        Correctly identified as isolated
                      </div>
                    </div>
                    <div className="text-center p-4 bg-orange-500/10 rounded-lg">
                      <div className="text-2xl font-bold text-orange-600">{metrics.fp || 0}</div>
                      <div className="text-sm text-muted-foreground">False Positives</div>
                      <div className="text-xs text-muted-foreground mt-1">
                        Incorrectly predicted as isolated
                      </div>
                    </div>
                    <div className="text-center p-4 bg-blue-500/10 rounded-lg">
                      <div className="text-2xl font-bold text-blue-600">{metrics.tn || 0}</div>
                      <div className="text-sm text-muted-foreground">True Negatives</div>
                      <div className="text-xs text-muted-foreground mt-1">
                        Correctly identified as not isolated
                      </div>
                    </div>
                    <div className="text-center p-4 bg-red-500/10 rounded-lg">
                      <div className="text-2xl font-bold text-red-600">{metrics.fn || 0}</div>
                      <div className="text-sm text-muted-foreground">False Negatives</div>
                      <div className="text-xs text-muted-foreground mt-1">
                        Missed isolated entities
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </>
        ) : (
          /* ===== STANDARD PAIRS/CLOSURE MODE CONTENT ===== */
          <>
            {/* Row 1: Text Viewer and Pairs Table */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
              {/* Left: Text Viewer */}
              <div className="flex flex-col min-h-[350px]">
                <h3 className="text-sm font-semibold mb-2 uppercase text-muted-foreground">Document Text</h3>
                <div className="flex-1 overflow-auto">
                  {renderText()}
                </div>
              </div>

              {/* Right: Pairs Table */}
              <div className="flex flex-col border border-border rounded-lg bg-white overflow-hidden">
                {/* Tabs */}
                {!isPairsMode ? (
                  <div className="flex border-b border-border overflow-x-auto">
                    {['all_pairs', 'direct_predictions', 'inferred_tlinks', 'corrected_tlinks'].map(tab => (
                      <button
                        key={tab}
                        onClick={() => setActiveTab(tab)}
                        className={cn(
                          "flex-1 py-3 text-xs font-medium uppercase tracking-wider border-b-2 transition-colors whitespace-nowrap px-2",
                          activeTab === tab
                            ? "border-primary text-primary bg-secondary/30"
                            : "border-transparent text-muted-foreground hover:text-foreground"
                        )}
                      >
                        {tab.replace(/_/g, ' ')}
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="p-3 border-b border-border bg-secondary/20 font-medium text-sm">
                    All Pairs ({totalPairs})
                  </div>
                )}

                {/* Filters */}
                <div className="flex gap-2 p-2 border-b border-border bg-secondary/20 flex-wrap">
                  <select
                    value={filterGold}
                    onChange={(e) => setFilterGold(e.target.value)}
                    className="text-xs border rounded px-2 py-1"
                  >
                    <option value="ALL">Gold: All</option>
                    {relationTypes.gold.map(rel => <option key={rel} value={rel}>{rel}</option>)}
                  </select>
                  <select
                    value={filterPred}
                    onChange={(e) => setFilterPred(e.target.value)}
                    className="text-xs border rounded px-2 py-1"
                  >
                    <option value="ALL">Pred: All</option>
                    {relationTypes.pred.map(rel => <option key={rel} value={rel}>{rel}</option>)}
                  </select>
                  <select
                    value={filterCorrectness}
                    onChange={(e) => setFilterCorrectness(e.target.value)}
                    className="text-xs border rounded px-2 py-1"
                  >
                    <option value="ALL">Status: All</option>
                    <option value="CORRECT">Correct</option>
                    <option value="WRONG">Wrong</option>
                  </select>
                </div>

                {/* Pairs List */}
                <div className="flex-1 overflow-y-auto max-h-[350px]">
                  {displayedPairs.length === 0 ? (
                    <div className="p-8 text-center text-muted-foreground text-sm">No pairs in this category.</div>
                  ) : (
                    <table className="w-full text-xs">
                      <thead className="bg-secondary sticky top-0">
                        <tr>
                          <th className="p-2 text-left">Pair</th>
                          <th className="p-2 text-left">Gold</th>
                          <th className="p-2 text-left">Pred</th>
                          <th className="p-2 text-left" title="Raw Confidence">Raw</th>
                          <th className="p-2 text-left" title="Calibrated Confidence">Cal</th>
                          <th className="p-2 text-left" title="Explanation">Expl</th>
                        </tr>
                      </thead>
                      <tbody>
                        {displayedPairs.map(pair => {
                          let effectivePred = pair.predRelation;
                          if (activeTab === 'corrected_tlinks' && pair.correctedRelation) effectivePred = pair.correctedRelation;
                          else if (activeTab === 'direct_predictions' && pair.directRelation) effectivePred = pair.directRelation;

                          const isCorrect = pair.goldRelation === effectivePred;
                          const pairKey = `${pair.entity1?.id}|${pair.entity2?.id}`;
                          const isSelected = selectedEntityIds === pairKey;

                          // Format confidence scores
                          // Raw confidence is already 0-100, calibrated is 0-1
                          const rawConf = pair.confidenceScore != null ? pair.confidenceScore.toFixed(0) : '-';
                          const calConf = pair.calibratedConfidenceScore != null ? (pair.calibratedConfidenceScore * 100).toFixed(0) : '-';

                          return (
                            <tr
                              key={pair.id}
                              onClick={() => handlePairClick(pair)}
                              className={cn(
                                "cursor-pointer border-b hover:bg-muted/50",
                                isSelected && "bg-blue-50"
                              )}
                            >
                              <td className="p-2">
                                <span className="inline-flex items-center gap-0.5">
                                  <NtTypeBadge ntType={getNtType(pair.entity1?.id)} />
                                  <span className="px-1 py-0.5 bg-yellow-100 text-yellow-800 rounded text-xs truncate max-w-[60px] inline-block" title={pair.entity1?.text}>
                                    {pair.entity1?.text?.substring(0, 8)}
                                  </span>
                                </span>
                                <span className="mx-1">→</span>
                                <span className="inline-flex items-center gap-0.5">
                                  <NtTypeBadge ntType={getNtType(pair.entity2?.id)} />
                                  <span className="px-1 py-0.5 bg-purple-100 text-purple-800 rounded text-xs truncate max-w-[60px] inline-block" title={pair.entity2?.text}>
                                    {pair.entity2?.text?.substring(0, 8)}
                                  </span>
                                </span>
                              </td>
                              <td className="p-2">
                                <span className="text-xs">{pair.goldRelation}</span>
                              </td>
                              <td className="p-2">
                                <span className={cn(
                                  "px-1 py-0.5 rounded text-xs",
                                  isCorrect ? "bg-green-100 text-green-700" : "bg-red-100 text-red-700"
                                )}>
                                  {effectivePred}
                                </span>
                              </td>
                              <td className="p-2 text-xs text-muted-foreground" title="Raw Confidence">
                                {rawConf}
                              </td>
                              <td className="p-2 text-xs text-blue-600" title="Calibrated Confidence">
                                {calConf}
                              </td>
                              <td className="p-2">
                                {pair.explanation && (
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setExplanationModalContent({
                                        title: `${pair.entity1?.text} → ${pair.entity2?.text}`,
                                        content: pair.explanation
                                      });
                                    }}
                                    className="p-1 hover:bg-gray-200 rounded text-gray-500 hover:text-gray-900"
                                    title="View Explanation"
                                  >
                                    <MessageSquare className="w-3 h-3" />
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

            {/* Row 2: Relation Matrix (Full Width) */}
            <div className="mb-6">
              <RelationMatrix
                entities={entities}
                pairs={doc.pairs}
                selectedEntityId={selectedEntityIds?.split('|')[0]}
                selectedPairIds={selectedEntityIds?.includes('|') && selectedEntityIds.split('|')[1] ? {
                  source: selectedEntityIds.split('|')[0],
                  target: selectedEntityIds.split('|')[1]
                } : null}
                onEntityClick={handleEntityClick}
                onCellClick={handleCellClick}
                fullWidth={true}
              />
            </div>

            {/* Row 3: Analytics Section */}
            <div className="border-t pt-6">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-bold">
                  Document Analytics - {activeTab.replace(/_/g, ' ')}
                  <span className="text-sm font-normal text-muted-foreground ml-2">
                    (Unknown: {metricsVariant === 'included' ? 'Included' : 'Excluded'})
                  </span>
                </h3>
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <PerClassMetricsTable
                  perClassMetrics={metrics.perClassMetrics}
                  title="Per-Class Metrics"
                />
                <ConfusionMatrix
                  matrix={metrics.confusionMatrix}
                  labels={doc.relationLabels || []}
                  title="Confusion Matrix"
                />
              </div>
            </div>
          </>
        )}
      </div>

      {/* Modals */}
      {responseModalContent && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-8 backdrop-blur-sm" onClick={() => setResponseModalContent(null)}>
          <div className="bg-white rounded-lg shadow-xl w-full max-w-4xl h-[80vh] flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
            <div className="p-4 border-b flex justify-between items-center">
              <h3 className="font-bold">Raw Response: {responseModalContent.title}</h3>
              <button onClick={() => setResponseModalContent(null)}><X className="w-5 h-5" /></button>
            </div>
            <div className="flex-1 overflow-auto p-4 bg-slate-900 text-slate-200 font-mono text-xs">
              <pre>{JSON.stringify(responseModalContent.content, null, 2)}</pre>
            </div>
          </div>
        </div>
      )}

      {explanationModalContent && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-8 backdrop-blur-sm" onClick={() => setExplanationModalContent(null)}>
          <div className="bg-white rounded-lg shadow-xl w-full max-w-xl flex flex-col overflow-hidden" onClick={e => e.stopPropagation()}>
            <div className="p-4 border-b flex justify-between items-center">
              <h3 className="font-bold">Explanation: {explanationModalContent.title}</h3>
              <button onClick={() => setExplanationModalContent(null)}><X className="w-5 h-5" /></button>
            </div>
            <div className="p-6 overflow-auto max-h-[60vh] text-sm leading-relaxed whitespace-pre-wrap">
              {explanationModalContent.content}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
