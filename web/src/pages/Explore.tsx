import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Figure1, type View } from "../components/Figure1";
import { EmptyState, ErrorState, MatrixSkeleton } from "../components/States";
import { axisLabels, loadExamples, loadTrace, useLoad } from "../lib/data";
import { useKeys } from "../lib/hooks";
import type { Example, Kind, Trace } from "../lib/types";
import { KIND_NAMES } from "../lib/types";
import { AlignView, alignMatrix, type AlignMode } from "../views/AlignView";
import { BeamView } from "../views/BeamView";
import { HeadsView, type Hover } from "../views/HeadsView";
import { PosView } from "../views/PosView";

const VIEWS: { id: View; label: string }[] = [
  { id: "heads", label: "Heads" },
  { id: "align", label: "Alignment" },
  { id: "beam", label: "Beam search" },
  { id: "pos", label: "Positions" },
];
const BEAMS = [1, 4, 8];
const KINDS: Kind[] = ["enc_self", "dec_self", "cross"];

function int(v: string | null, d: number) {
  const n = Number(v);
  return v != null && Number.isFinite(n) ? n : d;
}

function useExploreState() {
  const [params, setParams] = useSearchParams();
  const patch = useCallback(
    (next: Record<string, string | number | null>, replace = true) => {
      setParams(
        (prev) => {
          const p = new URLSearchParams(prev);
          for (const [k, v] of Object.entries(next)) {
            if (v == null) p.delete(k);
            else p.set(k, String(v));
          }
          return p;
        },
        { replace },
      );
    },
    [setParams],
  );
  const kind = (KINDS.includes(params.get("kind") as Kind) ? params.get("kind") : "cross") as Kind;
  const view = (VIEWS.some((v) => v.id === params.get("view")) ? params.get("view") : "heads") as View;
  return {
    s: params.get("s") ?? "",
    beam: BEAMS.includes(int(params.get("beam"), 4)) ? int(params.get("beam"), 4) : 4,
    view,
    kind,
    layer: int(params.get("layer"), 0),
    head: int(params.get("head"), 0),
    step: params.get("step") == null ? null : int(params.get("step"), 0),
    mode: (params.get("mode") === "lines" ? "lines" : "matrix") as "matrix" | "lines",
    align: (["layer", "head", "all"].includes(params.get("align") ?? "") ? params.get("align") : "all") as AlignMode,
    pin: params.get("pin"),
    patch,
  };
}

/** Shown when the model was unsure of its translation: the input probably looks unlike its training captions. */
function UnsureNotice({ trace, onTry }: { trace: Trace; onTry: (s: string) => void }) {
  if (trace.confidence == null || trace.confidence >= (trace.confidence_floor ?? 0.45)) return null;
  const example = "Ein Hund läuft am Strand.";
  return (
    <div className="notice" role="status">
      <p>
        <strong>The model is unsure of this one</strong> (confidence <span className="num">{trace.confidence.toFixed(2)}</span>
        , where captions usually score above <span className="num">{(trace.confidence_floor ?? 0.45).toFixed(2)}</span>).
        It learned from 29,000 photo captions, so conversation like this often comes out wrong. The attention below is
        still what the model really did.
      </p>
      <button type="button" className="btn btn--secondary btn--small" onClick={() => onTry(example)}>
        Try a scene: {example}
      </button>
    </div>
  );
}

function Inspector({ trace, kind, layer, head, view, align, step, hover }: { trace: Trace; kind: Kind; layer: number; head: number; view: View; align: AlignMode; step: number | null; hover: Hover | null }) {
  if (view === "beam" || view === "pos") {
    return (
      <aside className="inspector" aria-label="Notes">
        <h2 className="inspector__title">{view === "beam" ? "Reading the tree" : "The formula"}</h2>
        {view === "beam" ? (
          <ul className="legend">
            <li>
              <span className="swatch swatch--winner" aria-hidden="true" />
              The chosen translation
            </li>
            <li>
              <span className="swatch swatch--kept" aria-hidden="true" />A beam kept at its step
            </li>
            <li>
              <span className="swatch swatch--pruned" aria-hidden="true" />A candidate pruned away
            </li>
          </ul>
        ) : (
          <p className="formula">
            PE(pos, 2i) = sin(pos / 10000<sup>2i/d</sup>)
            <br />
            PE(pos, 2i+1) = cos(pos / 10000<sup>2i/d</sup>)
          </p>
        )}
        <p className="inspector__note">
          {view === "beam"
            ? "Scores are summed log probabilities. Closer to zero is more likely. Longer paths are scored with the paper’s length penalty."
            : "The paper picked sine waves so the model could read relative positions: any fixed offset is a linear function of the encoding."}
        </p>
      </aside>
    );
  }
  const k: Kind = view === "align" ? "cross" : kind;
  const { rows, cols } = axisLabels(trace, k);
  const m = view === "align" ? alignMatrix(trace, align, layer, head) : trace.attention[k][layer][head];
  const row = hover?.row ?? (view === "align" ? (step ?? rows.length - 1) : null);
  if (row == null || row >= rows.length) {
    return (
      <aside className="inspector" aria-label="Token details">
        <h2 className="inspector__title">Token details</h2>
        <p className="inspector__note">Hover a row of the matrix, or a token, to see where it looks.</p>
        <dl className="facts">
          <div>
            <dt>Translation</dt>
            <dd>{trace.translation}</dd>
          </div>
          {trace.confidence != null ? (
            <div>
              <dt>Confidence</dt>
              <dd className="num">{trace.confidence.toFixed(2)}</dd>
            </div>
          ) : null}
          <div>
            <dt>Source tokens</dt>
            <dd className="num">{trace.src.ids.length}</dd>
          </div>
          <div>
            <dt>Output tokens</dt>
            <dd className="num">{trace.tgt.ids.length}</dd>
          </div>
        </dl>
      </aside>
    );
  }
  const isTgt = k !== "enc_self";
  const tokens = isTgt ? trace.tgt : trace.src;
  const top = m[row]
    .map((w, j) => ({ w, j }))
    .sort((a, b) => b.w - a.w)
    .slice(0, 5);
  return (
    <aside className="inspector" aria-label="Token details" aria-live="polite">
      <h2 className="inspector__title">{rows[row]}</h2>
      <dl className="facts">
        <div>
          <dt>Piece</dt>
          <dd>{tokens.pieces[row]}</dd>
        </div>
        <div>
          <dt>Token id</dt>
          <dd className="num">{tokens.ids[row]}</dd>
        </div>
        <div>
          <dt>Attention</dt>
          <dd>{KIND_NAMES[k]}</dd>
        </div>
        {isTgt && trace.tgt.probs?.[row] != null ? (
          <div>
            <dt>Model’s probability</dt>
            <dd className="num">{trace.tgt.probs[row].toFixed(2)}</dd>
          </div>
        ) : null}
      </dl>
      <h3 className="sub">Looks at</h3>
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
    </aside>
  );
}

function Shortcuts({ onClose }: { onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog ref={ref} className="sheet" onClose={onClose} aria-label="Keyboard shortcuts">
      <h2 className="inspector__title">Keyboard</h2>
      <dl className="keys">
        {[
          ["/", "Type a sentence"],
          ["1 to 4", "Switch view"],
          ["j and k", "Previous and next layer"],
          ["h and l", "Previous and next head"],
          ["Space", "Play or pause a search"],
          ["Left and right", "Step back and forward"],
          ["?", "This sheet"],
        ].map(([k, v]) => (
          <div key={k}>
            <dt>
              <kbd>{k}</kbd>
            </dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      <form method="dialog">
        <button className="btn btn--secondary">Close</button>
      </form>
    </dialog>
  );
}

export function Explore() {
  const st = useExploreState();
  const { patch } = st;
  const [examples] = useLoad<Example[]>(loadExamples, []);
  const [trace, retry] = useLoad<Trace | null>(() => (st.s ? loadTrace(st.s, st.beam) : Promise.resolve(null)), [st.s, st.beam]);
  const [draft, setDraft] = useState(st.s);
  const [hover, setHover] = useState<Hover | null>(null);
  const [sheet, setSheet] = useState(false);
  const [wide, setWide] = useState(() => window.matchMedia("(min-width: 60rem)").matches);
  useEffect(() => {
    const mq = window.matchMedia("(min-width: 60rem)");
    const on = () => setWide(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  const input = useRef<HTMLInputElement>(null);
  const t = trace.status === "ready" ? trace.data : null;
  const layers = t?.layers ?? 3;
  const heads = t?.heads ?? 8;
  const layer = Math.min(st.layer, layers - 1);
  const head = Math.min(st.head, heads - 1);

  useEffect(() => setDraft(st.s), [st.s]);
  useEffect(() => setHover(null), [st.s, st.kind, st.view, layer, head]);

  const pinned = st.pin ? { layer: int(st.pin.split(".")[0], 0), head: int(st.pin.split(".")[1], 0) } : null;
  const setStep = useCallback((v: number) => patch({ step: v }), [patch]);

  useKeys({
    "/": (e) => {
      e.preventDefault();
      input.current?.focus();
      input.current?.select();
    },
    "?": () => setSheet(true),
    j: () => patch({ layer: Math.max(0, layer - 1) }),
    k: () => patch({ layer: Math.min(layers - 1, layer + 1) }),
    h: () => patch({ head: Math.max(0, head - 1) }),
    l: () => patch({ head: Math.min(heads - 1, head + 1) }),
    "1": () => patch({ view: "heads", step: null }),
    "2": () => patch({ view: "align", step: null }),
    "3": () => patch({ view: "beam", step: null }),
    "4": () => patch({ view: "pos", step: null }),
    Escape: () => {
      setHover(null);
      if (document.activeElement === input.current) input.current?.blur();
    },
  });

  const exampleChips =
    examples.status === "ready" ? (
      <div className="chips" role="group" aria-label="Example sentences">
        {examples.data.map((e) => (
          <button key={e.id} type="button" className="chip" aria-pressed={st.s === e.text} onClick={() => patch({ s: e.text, step: null }, false)}>
            {e.text}
          </button>
        ))}
      </div>
    ) : null;

  let main: React.ReactNode;
  if (st.view === "pos") main = <PosView />;
  else if (!st.s) main = <EmptyState>{exampleChips}</EmptyState>;
  else if (trace.status === "loading") main = <MatrixSkeleton />;
  else if (trace.status === "error")
    main = (
      <ErrorState error={trace.error} onRetry={retry}>
        {examples.status === "ready" ? (
          <button type="button" className="btn btn--primary" onClick={() => patch({ s: examples.data[0].text, beam: 4, step: null }, false)}>
            Open an example
          </button>
        ) : null}
      </ErrorState>
    );
  else if (t) {
    if (st.view === "heads")
      main = (
        <HeadsView
          trace={t}
          kind={st.kind}
          layer={layer}
          head={head}
          mode={st.mode}
          pinned={pinned}
          hover={hover}
          setHover={setHover}
          setKind={(k) => patch({ kind: k })}
          select={(l, h) => patch({ layer: l, head: h })}
          setMode={(m) => patch({ mode: m })}
          setPinned={(p) => patch({ pin: p ? `${p.layer}.${p.head}` : null })}
        />
      );
    else if (st.view === "align")
      main = <AlignView trace={t} layer={layer} head={head} mode={st.align} setMode={(m) => patch({ align: m })} step={st.step} setStep={setStep} />;
    else main = <BeamView trace={t} step={st.step} setStep={setStep} />;
  }

  return (
    <div className="app">
      <header className="appbar">
        <Link to="/" className="wordmark">
          Transformer X-Ray
        </Link>
        <form
          className="sentence"
          role="search"
          onSubmit={(e) => {
            e.preventDefault();
            const s = draft.trim();
            if (s) patch({ s, step: null, view: st.view === "pos" ? "heads" : st.view }, false);
          }}
        >
          <label htmlFor="sentence" className="visually-hidden">
            German sentence
          </label>
          <input
            id="sentence"
            ref={input}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            placeholder="Type a German sentence, for example: Ein Hund läuft am Strand."
            autoComplete="off"
            spellCheck={false}
            maxLength={300}
          />
          <button type="submit" className="btn btn--primary" disabled={!draft.trim()}>
            Translate
          </button>
        </form>
        <div className="seg seg--small" role="group" aria-label="Beam size">
          {BEAMS.map((b) => (
            <button key={b} type="button" aria-pressed={st.beam === b} onClick={() => patch({ beam: b, step: null })}>
              Beam {b}
            </button>
          ))}
        </div>
        <button type="button" className="btn btn--secondary btn--small" onClick={() => setSheet(true)} aria-label="Keyboard shortcuts">
          Keys
        </button>
      </header>

      <div className="appbar__sub">
        <div className="tabs" role="tablist" aria-label="View">
          {VIEWS.map((v, i) => (
            <button key={v.id} role="tab" type="button" aria-selected={st.view === v.id} onClick={() => patch({ view: v.id, step: null })}>
              {v.label}
              <kbd>{i + 1}</kbd>
            </button>
          ))}
        </div>
        {t && st.view !== "pos" ? (
          <p className="appbar__out">
            <span className="appbar__src">{t.text}</span>
            <span className="appbar__arrow" aria-hidden="true">
              to
            </span>
            <span>{t.translation}</span>
          </p>
        ) : null}
      </div>

      <div className="workspace">
        <details className="rail" key={wide ? "wide" : "narrow"} open={wide}>
          <summary>Model map</summary>
          <Figure1
            view={st.view}
            kind={st.kind}
            layer={layer}
            layers={layers}
            onSelect={(view, kind) => patch({ view, ...(kind ? { kind } : {}), step: null })}
            onLayer={(l) => patch({ layer: l })}
          />
        </details>
        <main className="canvas" id="main">
          {t && st.view !== "pos" ? (
            <UnsureNotice
              trace={t}
              onTry={(s) => {
                setDraft(s);
                patch({ s, step: null }, false);
              }}
            />
          ) : null}
          {main}
        </main>
        {t ? <Inspector trace={t} kind={st.kind} layer={layer} head={head} view={st.view} align={st.align} step={st.step} hover={hover} /> : <aside className="inspector" aria-hidden="true" />}
      </div>
      {sheet ? <Shortcuts onClose={() => setSheet(false)} /> : null}
    </div>
  );
}
