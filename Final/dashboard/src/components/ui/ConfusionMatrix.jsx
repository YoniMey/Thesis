import React from 'react';
import { getHeatmapColor } from '@/lib/metrics';

export default function ConfusionMatrix({ matrix, labels, title = "Confusion Matrix (Rows: Gold, Cols: Pred)" }) {
  if (!matrix || matrix.length === 0 || !labels || labels.length === 0) {
    return (
      <div className="text-muted-foreground text-sm p-4 text-center">
        No confusion matrix data available.
      </div>
    );
  }

  const maxVal = Math.max(...matrix.flat(), 1);

  return (
    <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
      <h3 className="text-lg font-semibold mb-4">{title}</h3>
      <div className="overflow-auto">
        <div className="flex justify-center">
          <div
            className="grid gap-1"
            style={{ gridTemplateColumns: `auto repeat(${labels.length}, minmax(50px, 1fr))` }}
          >
            {/* Header Row */}
            <div className="font-bold"></div>
            {labels.map((l, i) => (
              <div
                key={i}
                className="text-xs font-bold text-center p-1 truncate"
                title={l}
              >
                {l.substring(0, 4)}
              </div>
            ))}

            {/* Data Rows */}
            {labels.map((goldLabel, i) => (
              <React.Fragment key={i}>
                <div
                  className="text-xs font-bold flex items-center justify-end pr-2 truncate"
                  title={goldLabel}
                >
                  {goldLabel.substring(0, 7)}
                </div>
                {labels.map((predLabel, j) => {
                  const val = matrix[i]?.[j] || 0;
                  const isDiagonal = i === j;
                  return (
                    <div
                      key={`${i}-${j}`}
                      className={`h-10 flex items-center justify-center text-xs border rounded ${isDiagonal ? 'ring-2 ring-primary/30' : ''}`}
                      style={{
                        backgroundColor: getHeatmapColor(val, maxVal),
                        color: val > maxVal / 2 ? 'white' : 'black'
                      }}
                      title={`Gold: ${goldLabel}, Pred: ${predLabel}, Count: ${val}`}
                    >
                      {val}
                    </div>
                  );
                })}
              </React.Fragment>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
