import { useMemo } from "react";
import type { Matrix } from "../lib/types";

interface Props {
  src: string[];
  tgt: string[];
  /** cross attention, rows = target tokens, cols = source tokens */
  matrix: Matrix;
  /** show curves only for target tokens up to this index (decoding progress) */
  upTo?: number;
  /** a single target token to light; others dim */
  focus?: number | null;
  onFocus?: (i: number | null) => void;
  threshold?: number;
  compact?: boolean;
  label: string;
}

const ROW_GAP = 168;

/** The signature: source above, translation below, cross-attention drawn as curves between them. */
export function AlignmentCurves({ src, tgt, matrix, upTo, focus, onFocus, threshold = 0.08, compact, label }: Props) {
  const step = compact ? 64 : 84;
  const width = Math.max(src.length, tgt.length) * step;
  const height = compact ? 150 : Math.max(ROW_GAP + 56, Math.round(width * 0.4));
  const font = Math.max(15, Math.round(width / 42));
  const top = font + 6;
  const bottom = height - 10;
  const sx = (j: number) => (width - src.length * step) / 2 + step * (j + 0.5);
  const tx = (i: number) => (width - tgt.length * step) / 2 + step * (i + 0.5);
  const last = upTo ?? tgt.length - 1;

  const curves = useMemo(() => {
    const out: { i: number; j: number; w: number }[] = [];
    matrix.forEach((row, i) => row.forEach((w, j) => w >= threshold && out.push({ i, j, w })));
    return out.sort((a, b) => a.w - b.w);
  }, [matrix, threshold]);

  return (
    <svg className="align" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} preserveAspectRatio="xMidYMid meet">
      <g className="align__curves">
        {curves.map(({ i, j, w }) => {
          const shown = i <= last;
          const lit = focus == null || focus === i;
          const y1 = top + 8;
          const y2 = bottom - font - 4;
          const mid = (y1 + y2) / 2;
          return (
            <path
              key={`${i}-${j}`}
              d={`M${sx(j)},${y1} C${sx(j)},${mid} ${tx(i)},${mid} ${tx(i)},${y2}`}
              className="align__curve"
              style={{
                strokeWidth: 0.75 + w * (compact ? 4 : 6),
                opacity: shown ? (lit ? 0.25 + w * 0.75 : 0.06) : 0,
              }}
            />
          );
        })}
      </g>
      <g>
        {src.map((t, j) => (
          <text key={j} x={sx(j)} y={top} className="align__tok align__tok--src" textAnchor="middle" style={{ fontSize: font }}>
            {t}
          </text>
        ))}
        {tgt.map((t, i) => (
          <text
            key={i}
            x={tx(i)}
            y={bottom}
            textAnchor="middle"
            style={{ fontSize: font }}
            className={`align__tok align__tok--tgt${focus === i ? " is-focus" : ""}${i > last ? " is-future" : ""}`}
            onMouseEnter={onFocus ? () => onFocus(i) : undefined}
            onMouseLeave={onFocus ? () => onFocus(null) : undefined}
          >
            {t}
          </text>
        ))}
      </g>
    </svg>
  );
}
