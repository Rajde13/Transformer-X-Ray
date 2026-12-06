import { useEffect, useRef } from "react";
import { getPalette } from "../lib/color";
import type { Matrix } from "../lib/types";

interface Props {
  matrix: Matrix;
  /** Rendered width in CSS px; height follows the matrix's shape. */
  width: number;
  highlightRow?: number | null;
  highlightCol?: number | null;
  onHover?: (cell: { row: number; col: number } | null) => void;
  label: string;
  className?: string;
}

/** An attention matrix drawn on canvas: rows are queries, columns are keys. */
export function Heatmap({ matrix, width, highlightRow, highlightCol, onHover, label, className }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rows = matrix.length;
  const cols = matrix[0]?.length ?? 0;
  const cell = cols ? width / cols : 0;
  const height = Math.max(1, Math.round(cell * rows));

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !rows || !cols) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pal = getPalette();
    const gap = cell > 10 ? 1 : 0;
    ctx.fillStyle = pal.paper;
    ctx.fillRect(0, 0, width, height);
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        ctx.fillStyle = pal.rampAt(matrix[i][j]);
        ctx.fillRect(j * cell, i * cell, cell - gap, cell - gap);
      }
    }
    ctx.lineWidth = Math.max(1, Math.min(2, cell / 8));
    ctx.strokeStyle = pal.ink;
    if (highlightRow != null && highlightRow < rows) {
      ctx.strokeRect(0.5, highlightRow * cell + 0.5, width - 1, cell - 1);
    }
    if (highlightCol != null && highlightCol < cols) {
      ctx.strokeRect(highlightCol * cell + 0.5, 0.5, cell - 1, height - 1);
    }
  }, [matrix, width, height, cell, rows, cols, highlightRow, highlightCol]);

  return (
    <canvas
      ref={ref}
      className={className}
      style={{ width, height }}
      role="img"
      aria-label={label}
      onMouseMove={
        onHover
          ? (e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const col = Math.floor(((e.clientX - r.left) / r.width) * cols);
              const row = Math.floor(((e.clientY - r.top) / r.height) * rows);
              onHover(row >= 0 && row < rows && col >= 0 && col < cols ? { row, col } : null);
            }
          : undefined
      }
      onMouseLeave={onHover ? () => onHover(null) : undefined}
    />
  );
}
