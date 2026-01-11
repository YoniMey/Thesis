import React, { useMemo } from 'react';
import { cn } from '@/lib/utils';

/**
 * RelationMatrix Component
 * Displays an N_entities x N_entities matrix showing:
 * - Whether each relation is Unknown or Not
 * - Whether the prediction was Correct or Not
 *
 * Cell colors:
 * - Green: Known & Correct
 * - Red: Known & Incorrect
 * - Gray: Unknown & Correct
 * - Orange: Unknown & Incorrect
 */
export default function RelationMatrix({
  entities,
  pairs,
  selectedEntityId,
  selectedPairIds,  // { source: id, target: id } for highlighting a specific cell
  onEntityClick,
  onCellClick,
  showUnknownOnly = false,
  fullWidth = false
}) {
  // Build matrix data
  const matrixData = useMemo(() => {
    if (!entities || !pairs) return { matrix: [], entityList: [] };

    const entityList = [...entities].sort((a, b) => a.start - b.start);
    const entityMap = new Map(entityList.map((e, idx) => [e.id, idx]));

    // Initialize matrix
    const size = entityList.length;
    const matrix = Array(size).fill(null).map(() =>
      Array(size).fill(null).map(() => ({
        isUnknown: null,
        isCorrect: null,
        pair: null
      }))
    );

    // Fill matrix with pair data
    pairs.forEach(pair => {
      const i = entityMap.get(pair.entity1?.id);
      const j = entityMap.get(pair.entity2?.id);

      if (i !== undefined && j !== undefined && i !== j) {
        const isUnknown = pair.goldRelation === 'UNKNOWN' || pair.goldRelation === 'UNKNOWN_START_POINT';
        const isCorrect = pair.predRelation === pair.goldRelation;

        matrix[i][j] = { isUnknown, isCorrect, pair };
      }
    });

    return { matrix, entityList };
  }, [entities, pairs]);

  const { matrix, entityList } = matrixData;

  if (entityList.length === 0) {
    return (
      <div className="text-muted-foreground text-sm p-4 text-center">
        No entities available for matrix visualization.
      </div>
    );
  }

  const getCellColor = (cell) => {
    if (!cell || cell.isUnknown === null) return 'bg-gray-100';

    if (cell.isUnknown) {
      // Unknown relations
      return cell.isCorrect ? 'bg-blue-300' : 'bg-orange-300';
    } else {
      // Known relations
      return cell.isCorrect ? 'bg-green-400' : 'bg-red-400';
    }
  };

  const getCellTitle = (cell, rowEntity, colEntity) => {
    if (!cell || !cell.pair) return `${rowEntity.text} -> ${colEntity.text}: No data`;

    const { pair } = cell;
    const status = cell.isUnknown ? 'Unknown' : 'Known';
    const correctness = cell.isCorrect ? 'Correct' : 'Incorrect';

    return `${rowEntity.text} -> ${colEntity.text}\nGold: ${pair.goldRelation}\nPred: ${pair.predRelation}\n${status}, ${correctness}`;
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
        <h3 className={cn("font-semibold", fullWidth ? "text-xl" : "text-lg")}>Relation Matrix</h3>
        <div className={cn("flex items-center gap-4", textSize)}>
          <div className="flex items-center gap-1">
            <div className={cn("bg-green-400 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>Known & Correct</span>
          </div>
          <div className="flex items-center gap-1">
            <div className={cn("bg-red-400 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>Known & Incorrect</span>
          </div>
          <div className="flex items-center gap-1">
            <div className={cn("bg-blue-300 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>Unknown & Correct</span>
          </div>
          <div className="flex items-center gap-1">
            <div className={cn("bg-orange-300 rounded", fullWidth ? "w-4 h-4" : "w-3 h-3")}></div>
            <span>Unknown & Incorrect</span>
          </div>
        </div>
      </div>

      <div className={cn("overflow-auto", fullWidth ? "max-h-[800px]" : "max-h-[600px]")}>
        <table className="border-collapse">
          <thead>
            <tr>
              <th className={cn("font-medium sticky left-0 bg-white z-10", cellPadding, textSize)}></th>
              {entityList.map((entity, idx) => (
                <th
                  key={entity.id}
                  className={cn(
                    "font-medium cursor-pointer hover:bg-secondary transition-colors",
                    cellPadding, textSize, headerMinWidth,
                    selectedEntityId === entity.id && "bg-yellow-100"
                  )}
                  title={entity.text}
                  onClick={() => onEntityClick?.(entity.id)}
                >
                  {idx + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {entityList.map((rowEntity, i) => (
              <tr key={rowEntity.id}>
                <td
                  className={cn(
                    "font-medium cursor-pointer hover:bg-secondary transition-colors sticky left-0 bg-white z-10 truncate",
                    cellPadding, textSize, rowLabelWidth,
                    selectedEntityId === rowEntity.id && "bg-yellow-100"
                  )}
                  title={rowEntity.text}
                  onClick={() => onEntityClick?.(rowEntity.id)}
                >
                  {i + 1}. {rowEntity.text.substring(0, fullWidth ? 12 : 8)}
                </td>
                {entityList.map((colEntity, j) => {
                  const cell = matrix[i]?.[j];
                  const isDiagonal = i === j;

                  if (isDiagonal) {
                    return (
                      <td key={colEntity.id} className={cellPadding}>
                        <div className={cn(cellSize, "bg-gray-200 rounded-sm")}></div>
                      </td>
                    );
                  }

                  if (showUnknownOnly && cell && !cell.isUnknown) {
                    return (
                      <td key={colEntity.id} className={cellPadding}>
                        <div className={cn(cellSize, "bg-gray-100 rounded-sm")}></div>
                      </td>
                    );
                  }

                  // Check if this cell is the selected pair
                  const isSelectedPair = selectedPairIds &&
                    selectedPairIds.source === rowEntity.id &&
                    selectedPairIds.target === colEntity.id;

                  return (
                    <td key={colEntity.id} className={cellPadding}>
                      <div
                        className={cn(
                          cellSize, "rounded-sm cursor-pointer hover:ring-2 hover:ring-primary transition-all",
                          getCellColor(cell),
                          isSelectedPair && "ring-4 ring-primary ring-offset-1 scale-125 z-10"
                        )}
                        title={getCellTitle(cell, rowEntity, colEntity)}
                        onClick={() => onCellClick?.(rowEntity.id, colEntity.id, cell?.pair)}
                      />
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Entity Legend */}
      <div className="mt-4 pt-4 border-t border-border">
        <h4 className={cn("font-medium mb-2", fullWidth ? "text-base" : "text-sm")}>Entity Legend</h4>
        <div className={cn("flex flex-wrap gap-2", textSize)}>
          {entityList.map((entity, idx) => (
            <span
              key={entity.id}
              className={cn(
                "px-2 py-1 rounded cursor-pointer hover:bg-secondary transition-colors",
                entity.entityType === 'EVENT' ? "bg-blue-100 text-blue-800" : "bg-green-100 text-green-800",
                selectedEntityId === entity.id && "ring-2 ring-primary"
              )}
              onClick={() => onEntityClick?.(entity.id)}
              title={entity.text}
            >
              {idx + 1}. {entity.text.substring(0, fullWidth ? 20 : 15)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
