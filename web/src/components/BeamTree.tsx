import { hierarchy, tree } from "d3";
import { useMemo } from "react";
import { tokenLabel } from "../lib/data";
import type { BeamNode } from "../lib/types";

interface Props {
  nodes: BeamNode[];
  /** show nodes with step <= this */
  step: number;
  /** drop pruned candidates to keep a small view readable */
  keptOnly?: boolean;
  compact?: boolean;
  label: string;
}

interface TNode extends BeamNode {
  children: TNode[];
}

/** The beam search tree, left to right by decoding step. */
export function BeamTree({ nodes, step, keptOnly, compact, label }: Props) {
  const layout = useMemo(() => {
    const visible = nodes.filter((n) => !keptOnly || n.kept);
    const byId = new Map<number, TNode>(visible.map((n) => [n.id, { ...n, children: [] }]));
    let root: TNode | undefined;
    for (const n of byId.values()) {
      if (n.parent === -1) root = n;
      else byId.get(n.parent)?.children.push(n);
    }
    if (!root) return null;
    // Winning path first, then kept beams, then pruned candidates, best score first.
    const rank = (n: TNode) => (n.winner ? 0 : n.kept ? 1 : 2);
    for (const n of byId.values()) n.children.sort((a, b) => rank(a) - rank(b) || b.score - a.score);
    const h = hierarchy<TNode>(root, (d) => d.children);
    const dy = compact ? 84 : 112;
    const dx = compact ? 22 : 26;
    tree<TNode>().nodeSize([dx, dy])(h);
    const all = h.descendants();
    const minX = Math.min(...all.map((d) => d.x!));
    const maxX = Math.max(...all.map((d) => d.x!));
    const maxY = Math.max(...all.map((d) => d.y!));
    return { all, links: h.links(), minX, maxX, maxY, dy };
  }, [nodes, keptOnly, compact]);

  if (!layout) return null;
  const pad = 24;
  const width = layout.maxY + layout.dy + pad * 2;
  const height = layout.maxX - layout.minX + pad * 2;
  const X = (y: number) => y + pad;
  const Y = (x: number) => x - layout.minX + pad;

  return (
    <svg className="beam" viewBox={`0 0 ${width} ${height}`} width={compact ? "100%" : width} height={compact ? undefined : height} role="img" aria-label={label}>
      <g>
        {layout.links.map((l) => {
          const t = l.target.data;
          const shown = t.step <= step;
          const cls = t.winner && t.step <= step ? "is-winner" : t.kept ? "is-kept" : "is-pruned";
          const mx = (X(l.source.y!) + X(l.target.y!)) / 2;
          return (
            <path
              key={t.id}
              className={`beam__link ${cls}`}
              d={`M${X(l.source.y!) + 4},${Y(l.source.x!)} C${mx},${Y(l.source.x!)} ${mx},${Y(l.target.x!)} ${X(l.target.y!) - 4},${Y(l.target.x!)}`}
              style={{ opacity: shown ? 1 : 0 }}
            />
          );
        })}
      </g>
      <g>
        {layout.all.map((d) => {
          const n = d.data;
          const shown = n.step <= step;
          const cls = n.winner && n.step <= step ? "is-winner" : n.kept ? "is-kept" : "is-pruned";
          return (
            <g key={n.id} className={`beam__node ${cls}`} transform={`translate(${X(d.y!)},${Y(d.x!)})`} style={{ opacity: shown ? 1 : 0 }}>
              <rect x={-3} y={-3} width={6} height={6} />
              <text x={8} dy="0.32em">
                {n.parent === -1 ? "start" : tokenLabel(n.label)}
                {!compact && n.parent !== -1 ? <tspan className="beam__score"> {n.logp.toFixed(2)}</tspan> : null}
              </text>
              <title>{`${tokenLabel(n.label)}: log p ${n.logp.toFixed(3)}, path score ${n.score.toFixed(3)}${n.kept ? "" : ", pruned"}`}</title>
            </g>
          );
        })}
      </g>
    </svg>
  );
}

export function maxStep(nodes: BeamNode[]): number {
  return nodes.reduce((m, n) => Math.max(m, n.step), 0);
}
