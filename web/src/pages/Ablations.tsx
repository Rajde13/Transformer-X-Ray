import { line, max, scaleLinear } from "d3";
import { SiteFooter, SiteNav } from "../components/Chrome";
import { ErrorState, MatrixSkeleton } from "../components/States";
import { loadAblations, useLoad } from "../lib/data";
import { useWidth } from "../lib/hooks";
import type { RunRecord } from "../lib/types";

/** Name a run by what it changes from the base model. */
function describe(r: RunRecord, base?: RunRecord): string {
  const c = r.metrics.config;
  if (r.metrics.run === "base") return `Base model, ${c.n_heads} heads`;
  const b = base?.metrics.config;
  const parts: string[] = [];
  if (!b || c.n_heads !== b.n_heads)
    parts.push(`${c.n_heads} ${c.n_heads === 1 ? "head" : "heads"}`);
  if (c.learned_pos && !b?.learned_pos) parts.push("learned positions");
  if (r.metrics.label_smoothing === 0) parts.push("no label smoothing");
  const text = parts.join(", ") || r.metrics.run;
  return text[0].toUpperCase() + text.slice(1);
}

const byBleu = (runs: RunRecord[]) =>
  [...runs].sort((a, b) => b.metrics.test_bleu - a.metrics.test_bleu);
const signed = (v: number) => `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;

function Bars({ runs, base }: { runs: RunRecord[]; base?: RunRecord }) {
  const [ref, measured] = useWidth<HTMLDivElement>();
  // Draw at the real pixel width so labels keep their size on a phone.
  const width = Math.min(720, measured || 720);
  // Narrow screens: label above each bar instead of beside it.
  const stacked = width < 480;
  const rowH = stacked ? 52 : 40;
  const labelW = stacked ? 6 : 220; // room for the "0" tick when stacked
  const barY = stacked ? 24 : rowH / 2 - 10;
  const top = max(runs, (r) => r.metrics.test_bleu) ?? 1;
  const x = scaleLinear()
    .domain([0, Math.ceil(top / 5) * 5])
    .range([labelW, width - (stacked ? 84 : 110)]);
  const ticks = x.ticks(4);
  const sorted = byBleu(runs);
  const height = sorted.length * rowH + 28;
  return (
    <div ref={ref}>
      <svg
        className="chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Test BLEU for each training run"
      >
        {(stacked ? x.ticks(2) : ticks).map((t) => (
          <g key={t}>
            <line
              className="chart__grid"
              x1={x(t)}
              x2={x(t)}
              y1={0}
              y2={height - 24}
            />
            <text
              className="chart__tick num"
              x={x(t)}
              y={height - 6}
              textAnchor="middle"
            >
              {t}
            </text>
          </g>
        ))}
        {sorted.map((r, i) => (
          <g key={r.metrics.run} transform={`translate(0,${i * rowH})`}>
            <text
              className="chart__label"
              x={stacked ? labelW : labelW - 12}
              y={stacked ? 10 : rowH / 2}
              dy="0.32em"
              textAnchor={stacked ? "start" : "end"}
            >
              {describe(r, base)}
            </text>
            <rect
              className={`chart__bar${r.metrics.run === "base" ? " is-lead" : ""}`}
              x={x(0)}
              y={barY}
              width={x(r.metrics.test_bleu) - x(0)}
              height={20}
            />
            <text
              className="chart__value num"
              x={x(r.metrics.test_bleu) + 8}
              y={barY + 10}
              dy="0.32em"
            >
              {r.metrics.test_bleu.toFixed(1)}
              {base && r !== base ? (
                <tspan className="chart__delta">
                  {" "}
                  {signed(r.metrics.test_bleu - base.metrics.test_bleu)}
                </tspan>
              ) : null}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

function Curve({
  run,
  base,
  yMax,
}: {
  run: RunRecord;
  base?: RunRecord;
  yMax: number;
}) {
  const w = 280;
  const h = 150;
  const x = scaleLinear()
    .domain([1, Math.max(2, run.history.length)])
    .range([32, w - 44]);
  const lastPoint = run.history[run.history.length - 1];
  const y = scaleLinear()
    .domain([0, yMax])
    .nice()
    .range([h - 20, 8]);
  const d = line<{ epoch: number; val_loss: number }>()
    .x((p) => x(p.epoch))
    .y((p) => y(p.val_loss))(run.history);
  return (
    <figure className="curve">
      <svg
        className="chart"
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label={`Validation loss by epoch for ${run.metrics.run}`}
      >
        {y.ticks(3).map((t) => (
          <g key={t}>
            <line
              className="chart__grid"
              x1={32}
              x2={w - 44}
              y1={y(t)}
              y2={y(t)}
            />
            <text
              className="chart__tick num"
              x={26}
              y={y(t)}
              dy="0.32em"
              textAnchor="end"
            >
              {t}
            </text>
          </g>
        ))}
        <path className="chart__line" d={d ?? ""} />
        {lastPoint ? (
          <text
            className="chart__value num"
            x={x(lastPoint.epoch) + 6}
            y={y(lastPoint.val_loss)}
            dy="0.32em"
          >
            {lastPoint.val_loss.toFixed(2)}
          </text>
        ) : null}
      </svg>
      <figcaption>{describe(run, base)}</figcaption>
    </figure>
  );
}

export function Ablations() {
  const [state, retry] = useLoad(loadAblations, []);
  const base =
    state.status === "ready"
      ? state.data.find((r) => r.metrics.run === "base")
      : undefined;
  return (
    <>
      <SiteNav />
      <main id="main" className="container ablations">
        <h1>What each part is worth.</h1>
        <p className="lead">
          Small versions of the paper’s table 3: the same model trained again
          with one choice changed.
        </p>
        {state.status === "loading" ? (
          <MatrixSkeleton cells={6} label="Loading results" />
        ) : null}
        {state.status === "error" ? (
          <ErrorState error={state.error} onRetry={retry} />
        ) : null}
        {state.status === "ready" && state.data.length === 0 ? (
          <div className="state">
            <h3>No ablation runs yet.</h3>
            <p>
              Train them with the commands in the README, then export the
              results. Each run adds one bar here.
            </p>
          </div>
        ) : null}
        {state.status === "ready" && state.data.length > 0 ? (
          <>
            <section className="ablations__block" aria-labelledby="bleu-h">
              <h2 id="bleu-h">Test BLEU, higher is better</h2>
              <Bars runs={state.data} base={base} />
              <p className="ablations__note">
                Each run is the base model trained again from scratch with one
                choice changed, on the same data, seed and GPU. One seed per
                run, so gaps under half a point are ties.
              </p>
            </section>
            <section className="ablations__block" aria-labelledby="loss-h">
              <h2 id="loss-h">Validation loss by epoch</h2>
              <div className="curves">
                {byBleu(state.data).map((r) => (
                  <Curve
                    key={r.metrics.run}
                    run={r}
                    base={base}
                    yMax={
                      max(
                        state.data.flatMap((d) =>
                          d.history.map((p) => p.val_loss),
                        ),
                      ) ?? 1
                    }
                  />
                ))}
              </div>
            </section>
          </>
        ) : null}
      </main>
      <SiteFooter />
    </>
  );
}
