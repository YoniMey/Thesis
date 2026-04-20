import { useMemo } from 'react'
import { cn } from '@/lib/utils'

/**
 * RelationMatrix — N×N entity matrix showing prediction correctness.
 *
 * Cell colors:
 *   Green  — Known & Correct
 *   Red    — Known & Incorrect
 *   Blue   — Unknown & Correct
 *   Orange — Unknown & Incorrect
 */
export default function RelationMatrix({
  entities,
  pairs,
  selectedEntityId,
  selectedPairIds,
  onEntityClick,
  onCellClick,
}) {
  const { matrix, entityList } = useMemo(() => {
    if (!entities || !pairs) return { matrix: [], entityList: [] }

    const entityList = [...entities].sort((a, b) => (a.start ?? 0) - (b.start ?? 0))
    const idxMap = new Map(entityList.map((e, i) => [e.id, i]))
    const size = entityList.length
    const matrix = Array.from({ length: size }, () =>
      Array.from({ length: size }, () => null),
    )

    pairs.forEach((pair) => {
      const i = idxMap.get(pair.entity1?.id)
      const j = idxMap.get(pair.entity2?.id)
      if (i != null && j != null && i !== j) {
        const isUnknown =
          pair.goldRelation === 'UNKNOWN' ||
          pair.goldRelation === 'UNKNOWN_START_POINT'
        const isCorrect = pair.predRelation === pair.goldRelation
        matrix[i][j] = { isUnknown, isCorrect, pair }
      }
    })

    return { matrix, entityList }
  }, [entities, pairs])

  if (entityList.length === 0) {
    return <p className="text-sm text-muted-foreground text-center p-4">No entities for matrix.</p>
  }

  function cellColor(cell) {
    if (!cell) return 'bg-gray-100'
    if (cell.isUnknown) return cell.isCorrect ? 'bg-blue-300' : 'bg-orange-300'
    return cell.isCorrect ? 'bg-green-400' : 'bg-red-400'
  }

  function cellTitle(cell, row, col) {
    if (!cell?.pair) return `${row.text} → ${col.text}: No data`
    return `${row.text} → ${col.text}\nGold: ${cell.pair.goldRelation}\nPred: ${cell.pair.predRelation}\n${cell.isUnknown ? 'Unknown' : 'Known'}, ${cell.isCorrect ? 'Correct' : 'Incorrect'}`
  }

  return (
    <div className="bg-white p-4 rounded-lg border border-border">
      {/* Legend */}
      <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
        <h3 className="font-semibold text-base">Relation Matrix</h3>
        <div className="flex items-center gap-3 text-xs">
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-green-400" /> Known Correct</span>
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-red-400" /> Known Incorrect</span>
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-blue-300" /> Unknown Correct</span>
          <span className="flex items-center gap-1"><span className="w-3 h-3 rounded bg-orange-300" /> Unknown Incorrect</span>
        </div>
      </div>

      {/* Matrix */}
      <div className="overflow-auto max-h-[600px]">
        <table className="border-collapse">
          <thead>
            <tr>
              <th className="p-0.5 text-xs sticky left-0 bg-white z-10" />
              {entityList.map((e, i) => (
                <th
                  key={e.id}
                  className={cn(
                    'p-0.5 text-xs min-w-[24px] cursor-pointer hover:bg-secondary',
                    selectedEntityId === e.id && 'bg-yellow-100',
                  )}
                  title={e.text}
                  onClick={() => onEntityClick?.(e.id)}
                >
                  {i + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {entityList.map((row, i) => (
              <tr key={row.id}>
                <td
                  className={cn(
                    'p-0.5 text-xs font-medium max-w-[80px] truncate sticky left-0 bg-white z-10 cursor-pointer hover:bg-secondary',
                    selectedEntityId === row.id && 'bg-yellow-100',
                  )}
                  title={row.text}
                  onClick={() => onEntityClick?.(row.id)}
                >
                  {i + 1}. {row.text?.substring(0, 8)}
                </td>
                {entityList.map((col, j) => {
                  if (i === j) {
                    return (
                      <td key={col.id} className="p-0.5">
                        <div className="w-5 h-5 bg-gray-200 rounded-sm" />
                      </td>
                    )
                  }
                  const cell = matrix[i]?.[j]
                  const isSelected =
                    selectedPairIds?.source === row.id &&
                    selectedPairIds?.target === col.id
                  return (
                    <td key={col.id} className="p-0.5">
                      <div
                        className={cn(
                          'w-5 h-5 rounded-sm cursor-pointer hover:ring-2 hover:ring-primary',
                          cellColor(cell),
                          isSelected && 'ring-3 ring-primary scale-125 z-10',
                        )}
                        title={cellTitle(cell, row, col)}
                        onClick={() => onCellClick?.(row.id, col.id, cell?.pair)}
                      />
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Entity legend */}
      <div className="mt-3 pt-3 border-t border-border">
        <h4 className="text-xs font-medium mb-1">Entities</h4>
        <div className="flex flex-wrap gap-1 text-xs">
          {entityList.map((e, i) => (
            <span
              key={e.id}
              className={cn(
                'px-1.5 py-0.5 rounded cursor-pointer hover:bg-secondary',
                selectedEntityId === e.id && 'ring-2 ring-primary',
              )}
              onClick={() => onEntityClick?.(e.id)}
              title={e.text}
            >
              {i + 1}. {e.text?.substring(0, 12)}
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}
