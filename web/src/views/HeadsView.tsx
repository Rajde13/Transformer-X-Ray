import { useMemo } from "react";
import { AttentionLines } from "../components/AttentionLines";
import { Heatmap } from "../components/Heatmap";
import { axisLabels } from "../lib/data";
import { useWidth } from "../lib/hooks";
import type { Kind, Trace } from "../lib/types";
import { KIND_NAMES } from "../lib/types";

export interface Hover {
  row: number;
  col: number | null;
}

interface Props {
  trace: Trace;
  kind: Kind;
  layer: number;
  head: number;
  mode: "matrix" | "lines";
  pinned: { layer: number; head: number } | null;
  hover: Hover | null;
  setHover: (h: Hover | null) => void;
  setKind: (k: Kind) => void;
  select: (layer: number, head: number) => void;
  setMode: (m: "matrix" | "lines") => void;
  setPinned: (p: { layer: number; head: number } | null) => void;
}

const KINDS: Kind[] = ["enc_self", "dec_self", "cross"];
const SHORT: Record<Kind, string> = { enc_self: "Encoder self", dec_self: "Decoder self", cross: "Encoder-decoder" };

function Matrix({ trace, kind, layer, head, hover, setHover, width }: Pick<Props, "trace" | "kind" | "layer" | "head" | "hover" | "setHover"> & { width: number }) {
  const { rows, cols } = axisLabels(trace, kind);
  const m = trace.attention[kind][layer][head];
  const labelW = 92;
  const size = Math.max(120, Math.min(width - labelW - 8, 560, cols.length * 36, (cols.length * 520) / rows.length));
  const cell = size / cols.length;
  return (
    <div className="matrix" style={{ gridTemplateColumns: `${labelW}px ${size}px` }}>
      <span />
      <div className="matrix__cols" style={{ height: 76 }}>
        {cols.map((c, j) => (
          <span key={j} className={hover?.col === j ? "is-focus" : ""} style={{ left: cell * (j + 0.5) }}>
            {c}
          </span>
        ))}
      </div>
      <div className="matrix__rows">
        {rows.map((r, i) => (
          <span key={i} className={hover?.row === i ? "is-focus" : ""} style={{ height: cell }} onMouseEnter={() => setHover({ row: i, col: null })}>
            {r}
          </span>
        ))}
      </div>
      <Heatmap
        matrix={m}
        width={size}
        highlightRow={hover?.row}
        highlightCol={hover?.col}
        onHover={(c) => setHover(c)}
        label={`${KIND_NAMES[kind]}, layer ${layer + 1}, head ${head + 1}. Rows are queries, columns are keys.`}
      />
    </div>
  );
}

export function HeadsView(p: Props) {
  const { trace, kind, layer, head, hover } = p;
  const [gridRef, gridW] = useWidth<HTMLDivElement>();
  const [focusRef, focusW] = useWidth<HTMLDivElement>();
  const tag = trace.tags[kind][layer][head];
  const { rows, cols } = axisLabels(trace, kind);
  const thumb = Math.max(40, Math.min(80, Math.floor((gridW - 72 - trace.heads * 18) / trace.heads)));
  const nRows = trace.attention[kind][0][0].length;
  const nCols = trace.attention[kind][0][0][0].length;
  const thumbW = Math.round((thumb * nCols) / Math.max(nRows, nCols));
  const pin = p.pinned && (p.pinned.layer !== layer || p.pinned.head !== head) ? p.pinned : null;

  const kindNote = useMemo(
    () =>
      ({
        enc_self: "Each German token looks at the whole German sentence.",
        dec_self: "Each English token looks back at the English so far; the future is masked.",
        cross: "Each English token looks at the German. This is where translation happens.",
      })[kind],
    [kind],
  );

  return (
    <div className="heads">
      <div className="toolbar">
        <div className="seg" role="group" aria-label="Attention type">
          {KINDS.map((k) => (
            <button key={k} type="button" aria-pressed={k === kind} onClick={() => p.setKind(k)}>
              {SHORT[k]}
            </button>
          ))}
        </div>
        <p className="toolbar__note">{kindNote}</p>
      </div>

      <div className="heads__grid" ref={gridRef}>
        {trace.attention[kind].map((heads, l) => (
          <div className="heads__row" key={l}>
            <span className="heads__layer">Layer {l + 1}</span>
            {heads.map((m, h) => {
              const t = trace.tags[kind][l][h];
              const selected = l === layer && h === head;
              return (
                <button
                  type="button"
                  key={h}
                  className="thumb"
                  aria-pressed={selected}
                  aria-label={`Layer ${l + 1}, head ${h + 1}: ${t.tag}`}
                  onClick={() => p.select(l, h)}
                >
                  <span className="thumb__box" style={{ width: thumb, height: thumb }}>
                    <Heatmap matrix={m} width={thumbW} highlightRow={hover?.row} label="" />
                  </span>
                  <span className="thumb__tag">{t.tag}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>

      <div className={`heads__focus${pin ? " is-split" : ""}`} ref={focusRef}>
        <section className="focus">
          <header className="focus__head">
            <h3>
              Layer {layer + 1}, head {head + 1}
            </h3>
            <p className="focus__tag">
              Measured as {tag.tag}
              {tag.tag === "broad" || tag.tag === "focused" || tag.tag === "mixed" ? `, breadth ${tag.breadth.toFixed(2)}` : `, ${tag.score.toFixed(2)} of its weight`}
            </p>
            <div className="focus__tools">
              <div className="seg seg--small" role="group" aria-label="Display">
                <button type="button" aria-pressed={p.mode === "matrix"} onClick={() => p.setMode("matrix")}>
                  Matrix
                </button>
                <button type="button" aria-pressed={p.mode === "lines"} onClick={() => p.setMode("lines")}>
                  Lines
                </button>
              </div>
              <button
                type="button"
                className="btn btn--secondary btn--small"
                aria-pressed={!!p.pinned && p.pinned.layer === layer && p.pinned.head === head}
                onClick={() => p.setPinned(p.pinned && p.pinned.layer === layer && p.pinned.head === head ? null : { layer, head })}
              >
                {p.pinned && p.pinned.layer === layer && p.pinned.head === head ? "Unpin" : "Pin to compare"}
              </button>
            </div>
          </header>
          {p.mode === "matrix" ? (
            <Matrix {...p} width={pin ? focusW / 2 - 16 : focusW} />
          ) : (
            <AttentionLines
              rows={rows}
              cols={cols}
              matrix={trace.attention[kind][layer][head]}
              hoverRow={hover?.row ?? null}
              onHoverRow={(i) => p.setHover(i == null ? null : { row: i, col: null })}
              label={`Token lines for layer ${layer + 1}, head ${head + 1}`}
            />
          )}
        </section>
        {pin ? (
          <section className="focus focus--pinned">
            <header className="focus__head">
              <h3>
                Layer {pin.layer + 1}, head {pin.head + 1}
              </h3>
              <p className="focus__tag">Pinned, measured as {trace.tags[kind][pin.layer][pin.head].tag}</p>
            </header>
            {p.mode === "matrix" ? (
              <Matrix {...p} layer={pin.layer} head={pin.head} width={focusW / 2 - 16} />
            ) : (
              <AttentionLines
                rows={rows}
                cols={cols}
                matrix={trace.attention[kind][pin.layer][pin.head]}
                hoverRow={hover?.row ?? null}
                onHoverRow={(i) => p.setHover(i == null ? null : { row: i, col: null })}
                label="Token lines for the pinned head"
              />
            )}
          </section>
        ) : null}
      </div>
    </div>
  );
}
