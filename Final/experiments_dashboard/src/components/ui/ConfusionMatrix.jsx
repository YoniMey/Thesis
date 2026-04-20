/**
 * ConfusionMatrix
 * Props:
 *   matrix  - 2-D array of numbers, e.g. [[10,2],[1,8]]
 *   labels  - array of label strings, e.g. ['BEFORE','AFTER',…]
 *   title   - optional heading string
 */
export default function ConfusionMatrix({ matrix, labels, title }) {
  if (!matrix || !labels || matrix.length === 0) {
    return (
      <div className="text-sm text-muted-foreground text-center py-6">
        No confusion matrix data available.
      </div>
    )
  }

  // Find the maximum value in the matrix for heatmap normalisation
  const maxValue = Math.max(...matrix.flat().filter(Number.isFinite), 1)

  function cellBackground(value, rowIdx, colIdx) {
    const intensity = value / maxValue
    const lightness = 100 - intensity * 50
    return `hsl(220, 70%, ${lightness}%)`
  }

  function cellTextColor(value) {
    const intensity = value / maxValue
    return intensity > 0.55 ? '#ffffff' : '#1e293b'
  }

  return (
    <div>
      {title && (
        <h4 className="text-sm font-semibold text-foreground mb-3">{title}</h4>
      )}

      {/* Axis labels */}
      <div className="flex">
        {/* Spacer for row-header column */}
        <div className="w-24 shrink-0" />

        {/* "Predicted" label spans all columns */}
        <div className="flex-1 text-center text-xs font-semibold text-muted-foreground mb-1">
          Predicted
        </div>
      </div>

      <div className="flex">
        {/* "Gold / Actual" rotated label */}
        <div className="w-6 shrink-0 flex items-center justify-center">
          <span
            className="text-xs font-semibold text-muted-foreground"
            style={{ writingMode: 'vertical-rl', transform: 'rotate(180deg)' }}
          >
            Gold / Actual
          </span>
        </div>

        {/* Table body */}
        <div className="overflow-x-auto flex-1">
          <table className="border-collapse text-xs">
            <thead>
              <tr>
                {/* Empty corner */}
                <th className="w-20" />
                {labels.map((lbl) => (
                  <th
                    key={lbl}
                    className="px-2 py-1 font-semibold text-muted-foreground text-center whitespace-nowrap"
                  >
                    {lbl}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {matrix.map((row, rowIdx) => (
                <tr key={rowIdx}>
                  {/* Row label */}
                  <td className="px-2 py-1 font-semibold text-muted-foreground text-right whitespace-nowrap pr-3">
                    {labels[rowIdx]}
                  </td>
                  {row.map((value, colIdx) => {
                    const isDiag = rowIdx === colIdx
                    return (
                      <td
                        key={colIdx}
                        className="text-center font-mono"
                        style={{
                          backgroundColor: cellBackground(value, rowIdx, colIdx),
                          color: cellTextColor(value),
                          padding: '6px 10px',
                          border: isDiag
                            ? '2px solid rgba(99,102,241,0.6)'
                            : '1px solid rgba(203,213,225,0.4)',
                          minWidth: 44,
                        }}
                        title={`Gold: ${labels[rowIdx]} → Predicted: ${labels[colIdx]}: ${value}`}
                      >
                        {value}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
