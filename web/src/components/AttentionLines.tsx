import type { Matrix } from "../lib/types";

interface Props {
  rows: string[];
  cols: string[];
  matrix: Matrix;
  hoverRow: number | null;
  onHoverRow: (i: number | null) => void;
  label: string;
}

const LINE_H = 26;

/** Token-to-token view: queries on the left, keys on the right, line width = weight. */
export function AttentionLines({ rows, cols, matrix, hoverRow, onHoverRow, label }: Props) {
  const n = Math.max(rows.length, cols.length);
  const height = n * LINE_H + 8;
  const width = 420;
  const lx = 128;
  const rx = width - 128;
  const ly = (i: number) => 4 + LINE_H * (i + 0.5) + ((n - rows.length) * LINE_H) / 2;
  const ry = (j: number) => 4 + LINE_H * (j + 0.5) + ((n - cols.length) * LINE_H) / 2;

  return (
    <svg className="lines" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      {matrix.map((row, i) =>
        row.map((w, j) =>
          w < 0.03 ? null : (
            <line
              key={`${i}-${j}`}
              x1={lx + 8}
              y1={ly(i)}
              x2={rx - 8}
              y2={ry(j)}
              className="lines__edge"
              style={{
                strokeWidth: 0.5 + w * 5,
                opacity: hoverRow == null ? 0.15 + w * 0.75 : hoverRow === i ? 0.3 + w * 0.7 : 0.04,
              }}
            />
          ),
        ),
      )}
      {rows.map((t, i) => (
        <text
          key={`r${i}`}
          x={lx}
          y={ly(i)}
          textAnchor="end"
          dominantBaseline="middle"
          className={`lines__tok${hoverRow === i ? " is-focus" : ""}`}
          onMouseEnter={() => onHoverRow(i)}
          onMouseLeave={() => onHoverRow(null)}
        >
          {t}
        </text>
      ))}
      {cols.map((t, j) => {
        const w = hoverRow != null ? matrix[hoverRow]?.[j] ?? 0 : null;
        return (
          <text key={`c${j}`} x={rx} y={ry(j)} dominantBaseline="middle" className="lines__tok lines__tok--key">
            {t}
            {w != null && w >= 0.05 ? <tspan className="lines__w"> {w.toFixed(2)}</tspan> : null}
          </text>
        );
      })}
    </svg>
  );
}
