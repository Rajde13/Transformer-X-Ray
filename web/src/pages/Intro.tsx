import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { AlignmentCurves } from "../components/AlignmentCurves";
import { BeamTree, maxStep } from "../components/BeamTree";
import { SiteFooter, SiteNav } from "../components/Chrome";
import { Heatmap } from "../components/Heatmap";
import { MatrixSkeleton } from "../components/States";
import { prefersReducedMotion } from "../lib/color";
import { axisLabels, fitWidth, loadBeforeTrace, loadExamples, loadExampleTrace, loadModel, mean, useLoad } from "../lib/data";
import { useWidth } from "../lib/hooks";
import type { Example, Trace } from "../lib/types";

const explore = (s: string, extra = "") => `/explore?s=${encodeURIComponent(s)}${extra}`;

function Hero({ examples }: { examples: Example[] }) {
  const [id, setId] = useState(0);
  const [trace] = useLoad(() => loadExampleTrace(id), [id]);
  const [step, setStep] = useState(0);
  const t = trace.status === "ready" ? trace.data : null;
  const labels = t ? axisLabels(t, "cross") : null;
  const m = useMemo(() => (t ? mean(t.attention.cross.map(mean)) : null), [t]);

  // The signature draws itself once, token by token, whenever the sentence changes.
  useEffect(() => {
    if (!labels) return;
    const last = labels.rows.length - 1;
    if (prefersReducedMotion()) {
      setStep(last);
      return;
    }
    setStep(0);
    let i = 0;
    const timer = window.setInterval(() => {
      i += 1;
      setStep(i);
      if (i >= last) window.clearInterval(timer);
    }, 260);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t]);

  const current = examples[id];
  return (
    <section className="hero container" aria-labelledby="hero-title">
      <div className="hero__text settle">
        <h1 id="hero-title">Watch a Transformer read.</h1>
        <p className="lead">A translation model built from scratch, with every attention head open.</p>
        <div className="hero__actions">
          <Link className="btn btn--primary" to={explore(current?.text ?? "Ein Mann fährt Fahrrad.", "&view=align")}>
            Open the X-Ray
          </Link>
          <a className="btn btn--secondary" href="#built">
            How it’s built
          </a>
        </div>
      </div>
      <figure className="hero__stage well settle settle--late">
        {t && labels && m ? (
          <AlignmentCurves src={labels.cols} tgt={labels.rows} matrix={m} upTo={step} label={`The model translating "${t.text}" as "${t.translation}", drawn as attention between the two sentences`} />
        ) : (
          <MatrixSkeleton cells={6} label="Loading the model’s attention" />
        )}
        <figcaption className="hero__caption">
          <div className="chips" role="group" aria-label="Choose a sentence">
            {examples.slice(0, 4).map((e) => (
              <button key={e.id} type="button" className="chip" aria-pressed={e.id === id} onClick={() => setId(e.id)}>
                {e.text}
              </button>
            ))}
          </div>
          <span className="hero__note">Encoder-decoder attention, averaged over every layer and head.</span>
        </figcaption>
      </figure>
    </section>
  );
}

type Moment = "heads" | "align" | "beam";

function Moments({ trace }: { trace: Trace }) {
  const [tab, setTab] = useState<Moment>("heads");
  const [ref, w] = useWidth<HTMLDivElement>();
  const labels = axisLabels(trace, "cross");
  const lastLayer = trace.layers - 1;
  const thumb = Math.max(48, Math.min(104, Math.floor((w - 48 - 7 * 12) / Math.min(trace.heads, 8))));
  const copy: Record<Moment, { title: string; line: string; href: string }> = {
    heads: {
      title: "Every head, side by side",
      line: `All ${trace.heads} heads of layer ${trace.layers}. Each one learned its own way to look.`,
      href: explore(trace.text, `&view=heads&kind=cross&layer=${lastLayer}`),
    },
    align: {
      title: "Words finding their match",
      line: "The weights as a matrix: each English row lights the German it reads.",
      href: explore(trace.text, "&view=align"),
    },
    beam: {
      title: "The search for a sentence",
      line: `Beam search keeps the ${trace.beam.size} best partial translations at every step.`,
      href: explore(trace.text, "&view=beam"),
    },
  };
  return (
    <section className="moments container" aria-labelledby="moments-title">
      <div className="split">
        <div className="split__text">
          <h2 id="moments-title">Three ways in.</h2>
          <div className="tabs tabs--stack" role="tablist" aria-label="Views">
            {(Object.keys(copy) as Moment[]).map((k) => (
              <button key={k} role="tab" type="button" aria-selected={tab === k} aria-controls="moment-panel" onClick={() => setTab(k)}>
                <span className="tabs__title">{copy[k].title}</span>
                <span className="tabs__line">{copy[k].line}</span>
              </button>
            ))}
          </div>
          <Link className="btn btn--secondary" to={copy[tab].href}>
            Open this view
          </Link>
        </div>
        <div className="split__proof well" id="moment-panel" role="tabpanel" ref={ref}>
          {tab === "heads" ? (
            <div className="moments__grid">
              {trace.attention.cross[lastLayer].map((m, h) => (
                <figure key={h}>
                  <span className="thumb__box" style={{ width: thumb, height: thumb }}>
                    <Heatmap matrix={m} width={fitWidth(m, thumb)} label={`Head ${h + 1}`} />
                  </span>
                  <figcaption>Head {h + 1}</figcaption>
                </figure>
              ))}
            </div>
          ) : tab === "align" ? (
            <div className="moments__matrix">
              <Heatmap matrix={mean(trace.attention.cross.map(mean))} width={fitWidth(trace.attention.cross[0][0], Math.min(400, w - 48))} label="Cross-attention matrix, averaged" />
              <p className="moments__axes">
                Rows: {labels.rows.join(" ")}
                <br />
                Columns: {labels.cols.join(" ")}
              </p>
            </div>
          ) : (
            <div className="moments__tree">
              <BeamTree nodes={trace.beam.nodes} step={maxStep(trace.beam.nodes)} keptOnly compact label="Beam search tree, kept beams" />
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

function BeforeAfter({ after, before }: { after: Trace; before: Trace }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const size = Math.max(180, Math.min(380, w / 2 - 40));
  const a = mean(after.attention.cross.map(mean));
  const b = mean(before.attention.cross.map(mean));
  return (
    <section className="before container" aria-labelledby="before-title">
      <div className="split">
        <div className="split__text">
          <h2 id="before-title">Attention is learned.</h2>
          <p className="lead">The same sentence through the same network, before training and after. Only the weights changed.</p>
        </div>
        <div className="split__proof before__pair" ref={ref}>
          <figure>
            <Heatmap matrix={b} width={fitWidth(b, size)} label="Cross-attention before training" />
            <figcaption>Step 0, random weights</figcaption>
          </figure>
          <figure>
            <Heatmap matrix={a} width={fitWidth(a, size)} label="Cross-attention after training" />
            <figcaption>After training</figcaption>
          </figure>
        </div>
      </div>
    </section>
  );
}

function ModelSheet() {
  const [state] = useLoad(loadModel, []);
  const m = state.status === "ready" ? state.data.metrics : null;
  const has = !!m && m.run !== "smoke" && typeof m.test_bleu === "number";
  const rows: [string, string | null][] = m
    ? [
        ["Layers, encoder and decoder", m.config ? `${m.config.n_layers} each` : null],
        ["Attention heads per layer", m.config ? String(m.config.n_heads) : null],
        ["Model width", m.config ? `${m.config.d_model}` : null],
        ["Feed-forward width", m.config ? `${m.config.d_ff}` : null],
        ["Parameters", m.params ? `${(m.params / 1e6).toFixed(1)} million` : null],
        ["Training data", "Multi30k, 29,000 sentence pairs"],
        ["Training time", has && m.train_seconds ? `${Math.round(m.train_seconds / 60)} minutes on ${!m.device || m.device === "cpu" ? "a laptop CPU" : `an ${m.device.replace(/^Tesla /, "NVIDIA ")} GPU`}` : null],
      ]
    : [];
  return (
    <>
      <section className="sheet-section container" id="built" aria-labelledby="built-title">
        <div className="split">
          <div className="split__text">
            <h2 id="built-title">The model.</h2>
            <p className="lead">Every layer written by hand from the paper: attention, positions, the learning-rate warmup, label smoothing, beam search.</p>
          </div>
          <div className="split__proof">
            {state.status === "loading" ? (
              <MatrixSkeleton cells={4} label="Loading the model sheet" />
            ) : (
              <table className="table table--sheet">
                <tbody>
                  {rows.map(([k, v]) => (
                    <tr key={k}>
                      <th scope="row">{k}</th>
                      <td className="num">{v ?? <span className="pending">Pending the training run</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </section>
      {has ? (
        <section className="statement container" aria-labelledby="bleu-title">
          <p className="fig num" aria-hidden="true">
            {m!.test_bleu!.toFixed(1)}
          </p>
          <div>
            <h2 id="bleu-title">BLEU on the test set.</h2>
            <p className="lead">Scored with sacreBLEU on Multi30k’s held-out sentences, beam size 4.</p>
          </div>
        </section>
      ) : null}
    </>
  );
}

function Close({ trace }: { trace: Trace }) {
  return (
    <section className="close container" aria-labelledby="close-title">
      <div className="split">
        <div className="split__text">
          <h2 id="close-title">Open it up.</h2>
          <p className="lead">Type your own German sentence and follow it through every layer.</p>
          <Link className="btn btn--primary" to={explore(trace.text)}>
            Open the X-Ray
          </Link>
        </div>
        <div className="split__proof well close__proof">
          <BeamTree nodes={trace.beam.nodes} step={maxStep(trace.beam.nodes)} keptOnly compact label="The beams the search kept, and the path it chose" />
        </div>
      </div>
    </section>
  );
}

export function Intro() {
  const [examples] = useLoad(loadExamples, []);
  const [first] = useLoad(() => loadExampleTrace(0), []);
  const [before] = useLoad(() => loadBeforeTrace(0), []);
  const ex = examples.status === "ready" ? examples.data : [];
  const t = first.status === "ready" ? first.data : null;
  return (
    <>
      <SiteNav />
      <main id="main">
        <Hero examples={ex} />
        {t ? <Moments trace={t} /> : null}
        {t && before.status === "ready" ? <BeforeAfter after={t} before={before.data} /> : null}
        <ModelSheet />
        {t ? <Close trace={t} /> : null}
      </main>
      <SiteFooter />
    </>
  );
}
