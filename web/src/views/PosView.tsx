import { extent, line, scaleLinear } from "d3";
import { useMemo, useState } from "react";
import { Heatmap } from "../components/Heatmap";
import { MatrixSkeleton, ErrorState } from "../components/States";
import { loadPositional, useLoad } from "../lib/data";
import { useWidth } from "../lib/hooks";
import type { Positional } from "../lib/types";

function Chart({ values, width, height, marker, label, domain }: { values: number[]; width: number; height: number; marker?: number; label: string; domain?: [number, number] }) {
  const x = scaleLinear().domain([0, values.length - 1]).range([36, width - 8]);
  const y = scaleLinear()
    .domain(domain ?? (extent(values) as [number, number]))
    .nice()
    .range([height - 22, 8]);
  const d = line<number>()
    .x((_, i) => x(i))
    .y((v) => y(v))(values);
  const ticks = y.ticks(3);
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
      {ticks.map((t) => (
        <g key={t}>
          <line className="chart__grid" x1={36} x2={width - 8} y1={y(t)} y2={y(t)} />
          <text className="chart__tick num" x={30} y={y(t)} dy="0.32em" textAnchor="end">
            {t}
          </text>
        </g>
      ))}
      {[0, Math.floor((values.length - 1) / 2), values.length - 1].map((t) => (
        <text key={t} className="chart__tick num" x={x(t)} y={height - 4} textAnchor="middle">
          {t}
        </text>
      ))}
      <path className="chart__line" d={d ?? ""} />
      {marker != null ? <rect className="chart__marker" x={x(marker) - 3} y={y(values[marker]) - 3} width={6} height={6} /> : null}
    </svg>
  );
}

function Body({ pe }: { pe: Positional }) {
  const [dim, setDim] = useState(4);
  const [pos, setPos] = useState(10);
  const [hoverDim, setHoverDim] = useState<number | null>(null);
  const [ref, w] = useWidth<HTMLDivElement>();
  const shown = pe.values.map((row) => row.map((v) => (v + 1) / 2));
  const wave = pe.values.map((row) => row[dim]);
  const sim = useMemo(() => {
    const p = pe.values[pos];
    const self = p.reduce((s, v) => s + v * v, 0);
    return pe.values.map((q) => q.reduce((s, v, k) => s + v * p[k], 0) / self);
  }, [pe, pos]);
  const period = 2 * Math.PI * Math.pow(10000, (2 * Math.floor(dim / 2)) / pe.d_model);
  const cw = Math.max(280, w);

  return (
    <div className="posview" ref={ref}>
      <div className="toolbar">
        <p className="toolbar__note">
          {pe.learned
            ? "This run learned its own position table instead of using sine waves."
            : "Every position gets a fingerprint of sine and cosine waves. Low dimensions wave fast, high ones slowly."}
        </p>
      </div>
      <div className="posview__map">
        <div className="posview__axis">
          <span>Position 0 to {pe.positions - 1}, down</span>
          <span>Dimension 0 to {pe.d_model - 1}, across. Click a column.</span>
        </div>
        <div
          className="posview__canvas"
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            setDim(Math.max(0, Math.min(pe.d_model - 1, Math.floor(((e.clientX - r.left) / r.width) * pe.d_model))));
          }}
        >
          <Heatmap
            matrix={shown}
            width={cw}
            highlightCol={hoverDim ?? dim}
            highlightRow={pos}
            onHover={(c) => setHoverDim(c ? c.col : null)}
            label="Positional encoding table: positions down, dimensions across"
          />
        </div>
        <label className="posview__dim">
          <span>Dimension</span>
          <input type="number" min={0} max={pe.d_model - 1} value={dim} onChange={(e) => setDim(Math.max(0, Math.min(pe.d_model - 1, Number(e.target.value) || 0)))} />
        </label>
      </div>

      <div className="posview__charts">
        <section>
          <h3 className="sub">
            Dimension {dim}, a {dim % 2 === 0 ? "sine" : "cosine"} with a period of <span className="num">{period < 1000 ? period.toFixed(1) : Math.round(period).toLocaleString()}</span> positions
          </h3>
          <Chart values={wave} width={cw / 2 - 16} height={180} marker={pos} label={`Value of dimension ${dim} at each position`} domain={[-1, 1]} />
        </section>
        <section>
          <h3 className="sub">
            How alike position <span className="num">{pos}</span> is to every other
          </h3>
          <Chart values={sim} width={cw / 2 - 16} height={180} marker={pos} label={`Dot-product similarity of position ${pos} with each position`} />
          <label className="scrub__range">
            <span className="visually-hidden">Position</span>
            <input type="range" min={0} max={pe.positions - 1} value={pos} onChange={(e) => setPos(Number(e.target.value))} />
          </label>
        </section>
      </div>
    </div>
  );
}

export function PosView() {
  const [state, retry] = useLoad(loadPositional, []);
  if (state.status === "loading") return <MatrixSkeleton cells={16} label="Loading the position table" />;
  if (state.status === "error") return <ErrorState error={state.error} onRetry={retry} />;
  return <Body pe={state.data} />;
}
