import { useMemo } from 'react';
import { cn } from '@/lib/utils';

/**
 * IsolatedEntitiesMatrix Component
 * Displays an N_entities x N_entities matrix for isolated experiment visualization.
 *
 * Cell colors based on gold pair relation:
 * - Blue: UNKNOWN relation (no temporal ordering known)
 * - Purple: Known relation (BEFORE, AFTER, SIMULTANEOUS, etc.)
 * - Gray: No tlink data available for this pair
 *
 * Entity highlighting based on isolation status:
 * - Row/column headers show TP/TN/FP/FN status
 */
export default function IsolatedEntitiesMatrix({
  entityPredictions,   // Array of entity predictions from isolated experiment
  tlinks,              // Array of tlinks from dataset with gold relations
  events,              // Array of events from dataset (to map id -> eiid)
  timexes,             // Array of timexes from dataset (for timex entities)
  selectedEntityId,
  onEntityClick,
  onCellClick,
  fullWidth = false
}) {
  // Build matrix data
  const matrixData = useMemo(() => {
    if (!entityPredictions || entityPredictions.length === 0) {
      return { matrix: [], entityList: [], tlinkMap: new Map() };
    }

    // Sort entities by their offsets (document order)
    const entityList = [...entityPredictions].sort((a, b) => {
      const aStart = a.offsets?.[0] ?? 0;
      const bStart = b.offsets?.[0] ?? 0;
      return aStart - bStart;
    });

    // Build mapping from event id -> eiid (e.g., "10" -> "ei63")
    // Events in dataset have: { id: "10", eiid: "ei63", ... }
    const idToEiidMap = new Map();
    if (events && events.length > 0) {
      events.forEach(event => {
        if (event.id && event.eiid) {
          idToEiidMap.set(String(event.id), event.eiid);
        }
      });
    }
    // Also map timex ids (e.g., "t0" -> "t0", they stay the same)
    if (timexes && timexes.length > 0) {
      timexes.forEach(timex => {
        if (timex.id) {
          idToEiidMap.set(String(timex.id), timex.id);
        }
      });
    }

    // Helper to get eiid from isolated entity ID format like "went(10)" or "today(t1)"
    const getEiid = (entityId) => {
      if (!entityId) return null;
      const match = entityId.match(/\(([^)]+)\)$/);
      if (match) {
        const innerIdOrEiid = match[1];
        // Check if it's a timex (starts with 't')
        if (innerIdOrEiid.startsWith('t')) {
          return innerIdOrEiid; // Timex IDs are used directly
        }
        // For events, look up the eiid mapping
        return idToEiidMap.get(innerIdOrEiid) || `ei${innerIdOrEiid}`;
      }
      return null;
    };

    // Build tlink lookup map: "eiX_eiY" -> relationType
    const tlinkMap = new Map();
    if (tlinks && tlinks.length > 0) {
      tlinks.forEach(tlink => {
        // Parse tlink ID format: "tl_ei{id1}_ei{id2}_RELATION" or "tl_t{id1}_ei{id2}_RELATION"
        const parts = tlink.id?.split('_');
        if (parts && parts.length >= 3) {
          const e1 = parts[1]; // ei{id} or t{id}
          const e2 = parts[2]; // ei{id} or t{id}

          // Store both directions for easy lookup
          tlinkMap.set(`${e1}_${e2}`, tlink.relationType);

          // Also compute inverse relation
          const inverseRelation = getInverseRelation(tlink.relationType);
          tlinkMap.set(`${e2}_${e1}`, inverseRelation);
        }
      });
    }

    // Initialize matrix
    const size = entityList.length;
    const matrix = Array(size).fill(null).map(() =>
      Array(size).fill(null).map(() => ({
        goldRelation: null,
        isUnknown: null,
        entity1: null,
        entity2: null
      }))
    );

    // Fill matrix with tlink data
    entityList.forEach((rowEntity, i) => {
      const rowId = rowEntity.id || rowEntity.entity_id;
      const rowEiid = getEiid(rowId);

      entityList.forEach((colEntity, j) => {
        if (i === j) return; // Skip diagonal

        const colId = colEntity.id || colEntity.entity_id;
        const colEiid = getEiid(colId);

        if (rowEiid && colEiid) {
          const key = `${rowEiid}_${colEiid}`;
          const relation = tlinkMap.get(key);

          if (relation) {
            const isUnknown = relation.includes('UNKNOWN');
            matrix[i][j] = {
              goldRelation: cleanRelationType(relation),
              isUnknown,
              entity1: rowEntity,
              entity2: colEntity
            };
          }
        }
      });
    });

    return { matrix, entityList, tlinkMap };
  }, [entityPredictions, tlinks, events, timexes]);

  const { matrix, entityList } = matrixData;

  if (entityList.length === 0) {
    return (
      <div className="text-muted-foreground text-sm p-4 text-center">
        No entities available for matrix visualization.
      </div>
    );
  }

  const getCellColor = (cell) => {
    if (!cell || cell.goldRelation === null) return 'bg-gray-100';

    if (cell.isUnknown) {
      // UNKNOWN relation - blue color
      return 'bg-blue-300';
    } else {
      // Known relation (BEFORE, AFTER, SIMULTANEOUS, etc.) - purple color
      return 'bg-purple-400';
    }
  };

  const getCellTitle = (cell, rowEntity, colEntity) => {
    const rowText = rowEntity.entity_text || rowEntity.text || rowEntity.id;
    const colText = colEntity.entity_text || colEntity.text || colEntity.id;

    if (!cell || cell.goldRelation === null) {
      return `${rowText} -> ${colText}: No tlink data`;
    }

    const relType = cell.isUnknown ? 'Unknown' : 'Known';
    return `${rowText} -> ${colText}\nGold: ${cell.goldRelation}\nType: ${relType}`;
  };

  const getEntityStatusColor = (entity) => {
    const status = entity.status;
    switch (status) {
      case 'TP': return 'bg-green-100 text-green-700';
      case 'TN': return 'bg-blue-100 text-blue-700';
      case 'FP': return 'bg-orange-100 text-orange-700';
      case 'FN': return 'bg-red-100 text-red-700';
      default: return '';
    }
  };

  // Cell size based on fullWidth mode
  const cellSize = fullWidth ? 'w-8 h-8' : 'w-6 h-6';
  const cellPadding = fullWidth ? 'p-1' : 'p-0.5';
  const headerMinWidth = fullWidth ? 'min-w-[40px]' : 'min-w-[30px]';
  const rowLabelWidth = fullWidth ? 'max-w-[120px]' : 'max-w-[80px]';
  const textSize = fullWidth ? 'text-sm' : 'text-xs';

  return (
    <div className={cn(
      "bg-white p-4 rounded-lg border border-border shadow-sm",
      fullWidth && "w-full"
    )}>
      <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
        <h3 className={cn("font-semibold", fullWidth ? "text-xl" : "text-lg")}>Entity Relations Matrix</h3>
        <div className={cn("flex items-center gap-4", textSize)}>
          <div className="flex items-center gap-1">
            <div className={cn("bg-purple-400 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>Known Relation</span>
          </div>
          <div className="flex items-center gap-1">
            <div className={cn("bg-blue-300 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>Unknown Relation</span>
          </div>
          <div className="flex items-center gap-1">
            <div className={cn("bg-gray-100 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>No Data</span>
          </div>
        </div>
      </div>

      <div className={cn("overflow-auto", fullWidth ? "max-h-[800px]" : "max-h-[600px]")}>
        <table className="border-collapse">
          <thead>
            <tr>
              <th className={cn("font-medium sticky left-0 bg-white z-10", cellPadding, textSize)}></th>
              {entityList.map((entity, idx) => {
                const entityId = entity.id || entity.entity_id;
                return (
                  <th
                    key={entityId}
                    className={cn(
                      "font-medium cursor-pointer hover:bg-secondary transition-colors",
                      cellPadding, textSize, headerMinWidth,
                      selectedEntityId === entityId && "bg-yellow-100"
                    )}
                    title={`${entity.entity_text || entity.text} (${entity.status})`}
                    onClick={() => onEntityClick?.(entityId)}
                  >
                    {idx + 1}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {entityList.map((rowEntity, i) => {
              const rowEntityId = rowEntity.id || rowEntity.entity_id;
              return (
                <tr key={rowEntityId}>
                  <td
                    className={cn(
                      "font-medium cursor-pointer hover:bg-secondary transition-colors sticky left-0 bg-white z-10 truncate",
                      cellPadding, textSize, rowLabelWidth,
                      selectedEntityId === rowEntityId && "bg-yellow-100"
                    )}
                    title={`${rowEntity.entity_text || rowEntity.text} (${rowEntity.status})`}
                    onClick={() => onEntityClick?.(rowEntityId)}
                  >
                    {i + 1}. {(rowEntity.entity_text || rowEntity.text || '').substring(0, fullWidth ? 12 : 8)}
                  </td>
                  {entityList.map((colEntity, j) => {
                    const colEntityId = colEntity.id || colEntity.entity_id;
                    const cell = matrix[i]?.[j];
                    const isDiagonal = i === j;

                    if (isDiagonal) {
                      return (
                        <td key={colEntityId} className={cellPadding}>
                          <div className={cn(cellSize, "bg-gray-200 rounded-sm")}></div>
                        </td>
                      );
                    }

                    return (
                      <td key={colEntityId} className={cellPadding}>
                        <div
                          className={cn(
                            cellSize, "rounded-sm cursor-pointer hover:ring-2 hover:ring-primary transition-all",
                            getCellColor(cell)
                          )}
                          title={getCellTitle(cell, rowEntity, colEntity)}
                          onClick={() => onCellClick?.(rowEntityId, colEntityId, cell)}
                        />
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Entity Legend with status colors */}
      <div className="mt-4 pt-4 border-t border-border">
        <h4 className={cn("font-medium mb-2", fullWidth ? "text-base" : "text-sm")}>Entity Legend</h4>
        <div className={cn("flex flex-wrap gap-2", textSize)}>
          {entityList.map((entity, idx) => {
            const entityId = entity.id || entity.entity_id;
            const entityText = entity.entity_text || entity.text || entityId;
            return (
              <span
                key={entityId}
                className={cn(
                  "px-2 py-1 rounded cursor-pointer hover:opacity-80 transition-opacity border",
                  getEntityStatusColor(entity),
                  selectedEntityId === entityId && "ring-2 ring-primary"
                )}
                onClick={() => onEntityClick?.(entityId)}
                title={`${entityText} - ${entity.status}`}
              >
                {idx + 1}. {entityText.substring(0, fullWidth ? 20 : 15)}
              </span>
            );
          })}
        </div>
        {/* Status legend */}
        <div className="mt-2 flex flex-wrap gap-3 text-xs text-muted-foreground">
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-green-100 border border-green-300"></span> TP</span>
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-blue-100 border border-blue-300"></span> TN</span>
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-orange-100 border border-orange-300"></span> FP</span>
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-red-100 border border-red-300"></span> FN</span>
        </div>
      </div>
    </div>
  );
}

/**
 * Get the inverse of a temporal relation
 */
function getInverseRelation(relation) {
  if (!relation) return null;

  if (relation.includes('BEFORE')) return relation.replace('BEFORE', 'AFTER');
  if (relation.includes('AFTER')) return relation.replace('AFTER', 'BEFORE');
  if (relation.includes('INCLUDES')) return relation.replace('INCLUDES', 'IS_INCLUDED');
  if (relation.includes('IS_INCLUDED')) return relation.replace('IS_INCLUDED', 'INCLUDES');
  // SIMULTANEOUS and UNKNOWN are symmetric
  return relation;
}

/**
 * Clean up relation type string for display
 */
function cleanRelationType(relation) {
  if (!relation) return null;
  // Remove "Relations." prefix if present
  return relation.replace('Relations.', '');
}
