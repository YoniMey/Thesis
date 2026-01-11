import React, { useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { Eye, ChevronDown, ChevronRight } from 'lucide-react';
import { cn } from '@/lib/utils';
import { getMetrics, normalizePerClass } from '@/lib/metrics';

export default function DocumentList({ documents, metricsVariant, mode, basePath, isIsolated = false }) {
  const navigate = useNavigate();
  const [expandedRows, setExpandedRows] = useState(new Set());
  const [sortBy, setSortBy] = useState('accuracy');
  const [sortOrder, setSortOrder] = useState('desc');

  const toggleRow = (docId) => {
    const newExpanded = new Set(expandedRows);
    if (newExpanded.has(docId)) {
      newExpanded.delete(docId);
    } else {
      newExpanded.add(docId);
    }
    setExpandedRows(newExpanded);
  };

  const handleSort = (column) => {
    if (sortBy === column) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(column);
      setSortOrder('desc');
    }
  };

  // Process and sort documents
  const processedDocs = documents.map(doc => {
    // For isolated mode, metrics are structured differently
    const metrics = isIsolated ? doc.metrics : getMetrics(doc.metrics, metricsVariant);
    const pairs = doc.pairs || [];
    const totalPairs = pairs.length;

    const unknownPairs = pairs.filter(p =>
      p.goldRelation === 'UNKNOWN' || p.goldRelation === 'UNKNOWN_START_POINT'
    ).length;
    const unknownPct = totalPairs > 0 ? (unknownPairs / totalPairs) * 100 : 0;

    const numEvents = doc.metadata?.numEvents || doc.num_events || 0;
    const numTimexes = doc.metadata?.numTimexes || doc.num_timexes || 0;
    const numEntities = doc.num_entities || (numEvents + numTimexes);
    const totalEntities = numEvents + numTimexes;
    const timexPct = totalEntities > 0 ? (numTimexes / totalEntities) * 100 : 0;

    // For isolated mode, extract TP/FP/TN/FN from metrics
    const tp = metrics?.tp || 0;
    const fp = metrics?.fp || 0;
    const tn = metrics?.tn || 0;
    const fn = metrics?.fn || 0;

    return {
      ...doc,
      processedMetrics: metrics,
      unknownPct,
      timexPct,
      totalPairs,
      numEvents,
      numTimexes,
      numEntities,
      tp, fp, tn, fn
    };
  }).sort((a, b) => {
    let aVal, bVal;
    switch(sortBy) {
      case 'accuracy':
        aVal = a.processedMetrics?.accuracy || 0;
        bVal = b.processedMetrics?.accuracy || 0;
        break;
      case 'f1':
        aVal = isIsolated ? (a.processedMetrics?.f1 || 0) : (a.processedMetrics?.f1Macro || 0);
        bVal = isIsolated ? (b.processedMetrics?.f1 || 0) : (b.processedMetrics?.f1Macro || 0);
        break;
      case 'unknown':
        aVal = a.unknownPct;
        bVal = b.unknownPct;
        break;
      case 'timex':
        aVal = a.timexPct;
        bVal = b.timexPct;
        break;
      case 'entities':
        aVal = a.numEntities || 0;
        bVal = b.numEntities || 0;
        break;
      case 'name':
        aVal = a.name;
        bVal = b.name;
        return sortOrder === 'asc' ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal);
      default:
        aVal = 0;
        bVal = 0;
    }
    return sortOrder === 'asc' ? aVal - bVal : bVal - aVal;
  });

  const SortableHeader = ({ column, children }) => (
    <th
      className="p-3 cursor-pointer hover:bg-secondary/70 transition-colors select-none"
      onClick={() => handleSort(column)}
    >
      <div className="flex items-center gap-1">
        {children}
        {sortBy === column && (
          <span className="text-xs">{sortOrder === 'asc' ? '↑' : '↓'}</span>
        )}
      </div>
    </th>
  );

  // Render isolated mode table
  if (isIsolated) {
    return (
      <div className="bg-white rounded-lg border border-border shadow-sm">
        <div className="p-4 border-b border-border flex justify-between items-center">
          <h3 className="text-lg font-semibold">Document Analysis (Isolation)</h3>
          <div className="text-sm text-muted-foreground">
            {processedDocs.length} documents
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-secondary text-secondary-foreground">
              <tr>
                <th className="p-3 w-8"></th>
                <SortableHeader column="name">Doc Name</SortableHeader>
                <SortableHeader column="entities">Entities</SortableHeader>
                <SortableHeader column="accuracy">Accuracy</SortableHeader>
                <SortableHeader column="f1">F1</SortableHeader>
                <th className="p-3 text-center">TP</th>
                <th className="p-3 text-center">FP</th>
                <th className="p-3 text-center">TN</th>
                <th className="p-3 text-center">FN</th>
                <th className="p-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {processedDocs.map((doc) => {
                const isExpanded = expandedRows.has(doc.id);

                return (
                  <React.Fragment key={doc.id}>
                    <tr className={cn(
                      "border-b hover:bg-muted/50 transition-colors",
                      isExpanded && "bg-muted/30 border-b-0"
                    )}>
                      <td className="p-3">
                        <button
                          onClick={() => toggleRow(doc.id)}
                          className="p-1 hover:bg-gray-200 rounded transition-colors"
                        >
                          {isExpanded ? (
                            <ChevronDown className="w-4 h-4 text-gray-500" />
                          ) : (
                            <ChevronRight className="w-4 h-4 text-gray-500" />
                          )}
                        </button>
                      </td>
                      <td className="p-3 font-medium max-w-[200px] truncate" title={doc.name}>
                        {doc.name}
                      </td>
                      <td className="p-3 text-center">
                        {doc.numEntities}
                      </td>
                      <td className="p-3 text-center">
                        <span className={cn(
                          "px-2 py-0.5 rounded-full text-xs font-medium",
                          (doc.processedMetrics?.accuracy || 0) >= 0.8 ? "bg-green-100 text-green-700" :
                          (doc.processedMetrics?.accuracy || 0) >= 0.6 ? "bg-yellow-100 text-yellow-700" :
                          "bg-red-100 text-red-700"
                        )}>
                          {((doc.processedMetrics?.accuracy || 0) * 100).toFixed(1)}%
                        </span>
                      </td>
                      <td className="p-3 text-center">
                        {((doc.processedMetrics?.f1 || 0) * 100).toFixed(1)}%
                      </td>
                      <td className="p-3 text-center text-green-600 font-medium">{doc.tp}</td>
                      <td className="p-3 text-center text-orange-600 font-medium">{doc.fp}</td>
                      <td className="p-3 text-center text-blue-600 font-medium">{doc.tn}</td>
                      <td className="p-3 text-center text-red-600 font-medium">{doc.fn}</td>
                      <td className="p-3 text-right">
                        <button
                          onClick={() => navigate(`${basePath}/document/${doc.id}`)}
                          className="inline-flex items-center gap-1 px-3 py-1.5 bg-primary text-primary-foreground rounded-md text-xs hover:bg-primary/90 transition-colors"
                        >
                          <Eye className="w-3 h-3" />
                          Deep Dive
                        </button>
                      </td>
                    </tr>
                    {isExpanded && (
                      <tr className="bg-muted/30 border-b">
                        <td colSpan="10" className="p-4 pt-0">
                          <div className="bg-white rounded border overflow-hidden ml-8 p-4">
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                              <div>
                                <span className="text-muted-foreground">Precision:</span>
                                <span className="ml-2 font-medium">
                                  {((doc.processedMetrics?.precision || 0) * 100).toFixed(1)}%
                                </span>
                              </div>
                              <div>
                                <span className="text-muted-foreground">Recall:</span>
                                <span className="ml-2 font-medium">
                                  {((doc.processedMetrics?.recall || 0) * 100).toFixed(1)}%
                                </span>
                              </div>
                              <div>
                                <span className="text-muted-foreground">Events:</span>
                                <span className="ml-2 font-medium">{doc.numEvents}</span>
                              </div>
                              <div>
                                <span className="text-muted-foreground">Timexes:</span>
                                <span className="ml-2 font-medium">{doc.numTimexes}</span>
                              </div>
                            </div>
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

  // Standard closure/pairs mode table
  return (
    <div className="bg-white rounded-lg border border-border shadow-sm">
      <div className="p-4 border-b border-border flex justify-between items-center">
        <h3 className="text-lg font-semibold">Document Analysis</h3>
        <div className="text-sm text-muted-foreground">
          {processedDocs.length} documents
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-sm text-left">
          <thead className="bg-secondary text-secondary-foreground">
            <tr>
              <th className="p-3 w-8"></th>
              <SortableHeader column="name">Doc Name</SortableHeader>
              <SortableHeader column="accuracy">Accuracy</SortableHeader>
              <SortableHeader column="f1">F1 Macro</SortableHeader>
              <SortableHeader column="unknown">% Unknown</SortableHeader>
              <SortableHeader column="timex">% Timex</SortableHeader>
              {mode !== 'pairs' && <th className="p-3 text-center">Contradictions</th>}
              <th className="p-3 text-right">Actions</th>
            </tr>
          </thead>
          <tbody>
            {processedDocs.map((doc) => {
              const isExpanded = expandedRows.has(doc.id);
              const perClass = doc.processedMetrics?.perClassMetrics || {};
              const relations = Object.keys(perClass).sort();

              return (
                <React.Fragment key={doc.id}>
                  <tr className={cn(
                    "border-b hover:bg-muted/50 transition-colors",
                    isExpanded && "bg-muted/30 border-b-0"
                  )}>
                    <td className="p-3">
                      <button
                        onClick={() => toggleRow(doc.id)}
                        className="p-1 hover:bg-gray-200 rounded transition-colors"
                      >
                        {isExpanded ? (
                          <ChevronDown className="w-4 h-4 text-gray-500" />
                        ) : (
                          <ChevronRight className="w-4 h-4 text-gray-500" />
                        )}
                      </button>
                    </td>
                    <td className="p-3 font-medium max-w-[200px] truncate" title={doc.name}>
                      {doc.name}
                    </td>
                    <td className="p-3 text-center">
                      <span className={cn(
                        "px-2 py-0.5 rounded-full text-xs font-medium",
                        (doc.processedMetrics?.accuracy || 0) >= 0.8 ? "bg-green-100 text-green-700" :
                        (doc.processedMetrics?.accuracy || 0) >= 0.6 ? "bg-yellow-100 text-yellow-700" :
                        "bg-red-100 text-red-700"
                      )}>
                        {((doc.processedMetrics?.accuracy || 0) * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="p-3 text-center">
                      {((doc.processedMetrics?.f1Macro || 0) * 100).toFixed(1)}%
                    </td>
                    <td className="p-3 text-center" title={`${doc.unknownPct.toFixed(0)} of ${doc.totalPairs} pairs`}>
                      {doc.unknownPct.toFixed(1)}%
                    </td>
                    <td className="p-3 text-center" title={`${doc.numTimexes} of ${doc.numEvents + doc.numTimexes} entities`}>
                      {doc.timexPct.toFixed(1)}%
                    </td>
                    {mode !== 'pairs' && (
                      <td className="p-3 text-center">
                        {doc.run_data?.contradiction_counter || 0}
                      </td>
                    )}
                    <td className="p-3 text-right">
                      <button
                        onClick={() => navigate(`${basePath}/document/${doc.id}`)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 bg-primary text-primary-foreground rounded-md text-xs hover:bg-primary/90 transition-colors"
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
                                <th className="p-2 text-center">F1</th>
                                <th className="p-2 text-center">Precision</th>
                                <th className="p-2 text-center">Recall</th>
                                <th className="p-2 text-center">Support</th>
                              </tr>
                            </thead>
                            <tbody>
                              {relations.map(rel => {
                                const m = normalizePerClass(perClass[rel]);
                                return (
                                  <tr key={rel} className="border-b last:border-0 hover:bg-gray-50">
                                    <td className="p-2 font-medium">{rel}</td>
                                    <td className="p-2 text-center font-semibold">{(m.f1 * 100).toFixed(1)}%</td>
                                    <td className="p-2 text-center">{(m.precision * 100).toFixed(1)}%</td>
                                    <td className="p-2 text-center">{(m.recall * 100).toFixed(1)}%</td>
                                    <td className="p-2 text-center text-muted-foreground">{m.support}</td>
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
