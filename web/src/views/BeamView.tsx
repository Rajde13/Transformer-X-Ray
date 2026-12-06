import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BeamTree, maxStep } from "../components/BeamTree";
import { tokenLabel } from "../lib/data";
import { useKeys, useStepper } from "../lib/hooks";
import type { BeamNode, Trace } from "../lib/types";

interface Props {
  trace: Trace;
  step: number | null;
  setStep: (s: number) => void;
}

function pathTo(nodes: BeamNode[], id: number): string {
  const out: string[] = [];
  let n: BeamNode | undefined = nodes[id];
  while (n && n.parent !== -1) {
    out.unshift(tokenLabel(n.label));
    n = nodes[n.parent];
  }
  return out.join(" ");
}

export function BeamView({ trace, step, setStep }: Props) {
  const nodes = trace.beam.nodes;
  const last = maxStep(nodes);
  const cur = step == null ? last : Math.min(step, last);
  const [keptOnly, setKeptOnly] = useState(true);
  const box = useRef<HTMLDivElement>(null);
  // Keep the root of the tree in view when the tree changes shape.
  useEffect(() => {
    const el = box.current;
    const root = el?.querySelector(".beam__node.is-winner") ?? el?.querySelector(".beam__node");
    if (!el || !root) return;
    const r = root.getBoundingClientRect();
    const b = el.getBoundingClientRect();
    el.scrollTop += r.top - b.top - b.height / 2;
  }, [trace, keptOnly]);
  const set = useCallback((v: number) => setStep(Math.max(0, Math.min(last, v))), [setStep, last]);
  const stepper = useStepper(cur, last, set, 620);

  useKeys({
    " ": (e) => {
      e.preventDefault();
      stepper.toggle();
    },
    ArrowRight: () => set(cur + 1),
    ArrowLeft: () => set(cur - 1),
  });

  const beams = useMemo(
    () =>
      nodes
        .filter((n) => n.kept && (n.step === cur || (n.finished && n.step <= cur)))
        .sort((a, b) => b.score - a.score)
        .map((n) => ({ id: n.id, text: pathTo(nodes, n.id), score: n.score, finished: n.finished, winner: n.winner })),
    [nodes, cur],
  );
  const considered = nodes.filter((n) => n.step === cur).length;

  return (
    <div className="beamview">
      <div className="toolbar">
        <div className="seg" role="group" aria-label="Candidates shown">
          <button type="button" aria-pressed={!keptOnly} onClick={() => setKeptOnly(false)}>
            Every candidate
          </button>
          <button type="button" aria-pressed={keptOnly} onClick={() => setKeptOnly(true)}>
            Kept beams only
          </button>
        </div>
        <p className="toolbar__note">
          Beam size {trace.beam.size}. At each step every beam proposes its {trace.beam.size} likeliest next tokens, and only the best {trace.beam.size} paths survive.
        </p>
      </div>

      <div className="scrub">
        <button type="button" className="btn btn--primary btn--small" onClick={stepper.toggle}>
          {stepper.playing ? "Pause" : cur >= last ? "Replay" : "Play"}
        </button>
        <label className="scrub__range">
          <span className="visually-hidden">Search step</span>
          <input type="range" min={0} max={last} value={cur} onChange={(e) => set(Number(e.target.value))} />
        </label>
        <span className="scrub__meta num">
          Step {cur} of {last}, {considered} candidates weighed
        </span>
      </div>

      <div className="well beamview__tree" ref={box}>
        <BeamTree nodes={nodes} step={cur} keptOnly={keptOnly} label={`Beam search tree up to step ${cur}`} />
      </div>

      <table className="table">
        <caption className="sub">Beams alive at step {cur}</caption>
        <thead>
          <tr>
            <th scope="col">Path so far</th>
            <th scope="col" className="num">
              Log probability
            </th>
            <th scope="col">State</th>
          </tr>
        </thead>
        <tbody>
          {beams.map((b) => (
            <tr key={b.id} className={b.winner && cur === last ? "is-winner" : ""}>
              <td>{b.text || "start"}</td>
              <td className="num">{b.score.toFixed(2)}</td>
              <td>{b.finished ? (b.winner && cur === last ? "Chosen" : "Finished") : "Searching"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
