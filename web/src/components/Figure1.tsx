import type { Kind } from "../lib/types";

export type View = "heads" | "align" | "beam" | "pos";

interface Props {
  view: View;
  kind: Kind;
  layer: number;
  layers: number;
  onSelect: (view: View, kind?: Kind) => void;
  onLayer: (layer: number) => void;
}

interface BlockProps {
  label: string;
  active?: boolean;
  onClick?: () => void;
  tone?: "attn" | "ffn" | "norm" | "embed" | "out";
}

function Block({ label, active, onClick, tone = "norm" }: BlockProps) {
  if (!onClick) return <div className={`fig1__block fig1__block--${tone}`}>{label}</div>;
  return (
    <button type="button" className={`fig1__block fig1__block--${tone} is-link`} aria-pressed={active} onClick={onClick}>
      {label}
    </button>
  );
}

/** The paper's Figure 1, redrawn as the tool's navigation. Data flows bottom to top, as in the paper. */
export function Figure1({ view, kind, layer, layers, onSelect, onLayer }: Props) {
  const heads = (k: Kind) => view === "heads" && kind === k;
  const layerPicker = (
    <div className="fig1__layers" role="group" aria-label="Layer">
      {Array.from({ length: layers }, (_, i) => (
        <button key={i} type="button" className="fig1__layer" aria-pressed={layer === i} onClick={() => onLayer(i)}>
          {i + 1}
        </button>
      ))}
    </div>
  );

  return (
    <nav className="fig1" aria-label="Model map, after figure 1 of the paper">
      <div className="fig1__col">
        <span className="fig1__io">Inputs</span>
        <Block label="Input embedding" tone="embed" />
        <Block label="Positional encoding" tone="embed" active={view === "pos"} onClick={() => onSelect("pos")} />
        <div className="fig1__stack">
          <Block label="Multi-head attention" tone="attn" active={heads("enc_self")} onClick={() => onSelect("heads", "enc_self")} />
          <Block label="Add and norm" />
          <Block label="Feed forward" tone="ffn" />
          <Block label="Add and norm" />
          <span className="fig1__n">{layers} layers</span>
        </div>
        <span className="fig1__name">Encoder</span>
      </div>

      <div className="fig1__col">
        <span className="fig1__io">Outputs, shifted right</span>
        <Block label="Output embedding" tone="embed" />
        <Block label="Positional encoding" tone="embed" active={view === "pos"} onClick={() => onSelect("pos")} />
        <div className="fig1__stack">
          <Block label="Masked multi-head attention" tone="attn" active={heads("dec_self")} onClick={() => onSelect("heads", "dec_self")} />
          <Block label="Add and norm" />
          <Block
            label="Multi-head attention"
            tone="attn"
            active={heads("cross") || view === "align"}
            onClick={() => onSelect(view === "heads" ? "heads" : "align", "cross")}
          />
          <Block label="Add and norm" />
          <Block label="Feed forward" tone="ffn" />
          <Block label="Add and norm" />
          <span className="fig1__n">{layers} layers</span>
        </div>
        <Block label="Linear and softmax" tone="out" active={view === "beam"} onClick={() => onSelect("beam")} />
        <span className="fig1__io">Output probabilities</span>
        <span className="fig1__name">Decoder</span>
      </div>
      <div className="fig1__foot">
        <span className="fig1__label">Layer</span>
        {layerPicker}
      </div>
    </nav>
  );
}
