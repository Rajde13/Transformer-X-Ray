export type Matrix = number[][];
export type Kind = "enc_self" | "dec_self" | "cross";

export interface Tokens {
  ids: number[];
  pieces: string[];
  labels: string[];
}

export interface HeadTag {
  tag: string;
  score: number;
  breadth: number;
}

export interface BeamNode {
  id: number;
  parent: number;
  token: number;
  step: number;
  logp: number;
  score: number;
  kept: boolean;
  finished: boolean;
  winner: boolean;
  label: string;
}

export interface Trace {
  text: string;
  translation: string;
  /** geometric-mean probability per output token of the chosen translation */
  confidence?: number;
  /** below this the input most likely looks unlike the training captions */
  confidence_floor?: number;
  src: Tokens;
  tgt: Tokens & { probs?: number[] };
  layers: number;
  heads: number;
  attention: Record<Kind, Matrix[][]>; // [layer][head][query][key]
  tags: Record<Kind, HeadTag[][]>;
  norms: { encoder: Matrix; decoder: Matrix };
  beam: { size: number; nodes: BeamNode[] };
}

export interface Example {
  id: number;
  text: string;
  translation: string;
}

export interface Positional {
  positions: number;
  d_model: number;
  learned: boolean;
  values: Matrix;
}

export interface RunMetrics {
  run: string;
  config: { d_model: number; n_heads: number; n_layers: number; d_ff: number; learned_pos: boolean; vocab_size: number };
  params: number;
  best_val_loss: number;
  test_bleu: number;
  train_seconds: number;
  device: string;
  label_smoothing: number;
}

export interface HistoryPoint {
  epoch: number;
  step: number;
  train_loss: number;
  val_loss: number;
}

export interface RunRecord {
  metrics: RunMetrics;
  history: HistoryPoint[];
}

export const KIND_NAMES: Record<Kind, string> = {
  enc_self: "Encoder self-attention",
  dec_self: "Decoder self-attention",
  cross: "Encoder-decoder attention",
};
