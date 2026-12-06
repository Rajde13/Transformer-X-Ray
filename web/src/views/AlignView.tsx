import { useCallback, useMemo, useState } from "react";
import { AlignmentCurves } from "../components/AlignmentCurves";
import { Heatmap } from "../components/Heatmap";
import { axisLabels, fitWidth, mean } from "../lib/data";
import { useKeys, useStepper, useWidth } from "../lib/hooks";
import type { Trace } from "../lib/types";

export type AlignMode = "layer" | "head" | "all";

interface Props {
  trace: Trace;
  layer: number;
  head: number;
  mode: AlignMode;
  setMode: (m: AlignMode) => void;
  step: number | null;
  setStep: (s: number) => void;
}

export function alignMatrix(trace: Trace, mode: AlignMode, layer: number, head: number) {
  const c = trace.attention.cross;
  if (mode === "head") return c[layer][head];
  if (mode === "layer") return mean(c[layer]);
  return mean(c.map(mean));
}

export function AlignView({ trace, layer, head, mode, setMode, step, setStep }: Props) {
  const { rows, cols } = axisLabels(trace, "cross");
  const last = rows.length - 1;
  const cur = step == null ? last : Math.min(step, last);
  const [focus, setFocus] = useState<number | null>(null);
  const m = useMemo(() => alignMatrix(trace, mode, layer, head), [trace, mode, layer, head]);
  const set = useCallback((v: number) => setStep(Math.max(0, Math.min(last, v))), [setStep, last]);
  const stepper = useStepper(cur, last, set, 560);
  const [ref, w] = useWidth<HTMLDivElement>();

  useKeys({
    " ": (e) => {
      e.preventDefault();
      stepper.toggle();
    },
    ArrowRight: () => set(cur + 1),
    ArrowLeft: () => set(cur - 1),
  });

  const lit = focus ?? cur;
  const top = m[lit]
    .map((w, j) => ({ w, j }))
    .sort((a, b) => b.w - a.w)
    .slice(0, 3);

  return (
    <div className="alignview">
      <div className="toolbar">
        <div className="seg" role="group" aria-label="Which attention">
          <button type="button" aria-pressed={mode === "all"} onClick={() => setMode("all")}>
            All layers
          </button>
          <button type="button" aria-pressed={mode === "layer"} onClick={() => setMode("layer")}>
            Layer {layer + 1}
          </button>
          <button type="button" aria-pressed={mode === "head"} onClick={() => setMode("head")}>
            Layer {layer + 1}, head {head + 1}
          </button>
        </div>
        <p className="toolbar__note">Nobody told the model which words match. It learned to look.</p>
      </div>

      <div className="well alignview__stage">
        <AlignmentCurves
          src={cols}
          tgt={rows}
          matrix={m}
          upTo={cur}
          focus={focus ?? cur}
          onFocus={setFocus}
          label={`Cross-attention from the translation to the German sentence, up to "${rows[cur]}"`}
        />
      </div>

      <div className="scrub">
        <button type="button" className="btn btn--primary btn--small" onClick={stepper.toggle}>
          {stepper.playing ? "Pause" : cur >= last ? "Replay" : "Play"}
        </button>
        <label className="scrub__range">
          <span className="visually-hidden">Decoding step</span>
          <input type="range" min={0} max={last} value={cur} onChange={(e) => set(Number(e.target.value))} />
        </label>
        <span className="scrub__meta num">
          Step {cur + 1} of {last + 1}, writing <strong>{rows[cur]}</strong>
        </span>
      </div>

      <div className="alignview__lower" ref={ref}>
        <div>
          <h3 className="sub">The same weights as a matrix</h3>
          <Heatmap matrix={m} width={fitWidth(m, Math.min(360, Math.max(200, w / 2 - 24)))} highlightRow={lit} label="Cross-attention matrix" />
        </div>
        <div>
          <h3 className="sub">
            Writing <q>{rows[lit]}</q>, it looks at
          </h3>
          <ol className="toplist">
            {top.map(({ w, j }) => (
              <li key={j}>
                <span className="toplist__tok">{cols[j]}</span>
                <span className="bar" aria-hidden="true">
                  <span style={{ transform: `scaleX(${w})` }} />
                </span>
                <span className="num">{w.toFixed(2)}</span>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </div>
  );
}
