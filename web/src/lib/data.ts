import { useEffect, useState } from "react";
import type { Example, Kind, Positional, RunMetrics, RunRecord, Trace, HistoryPoint } from "./types";

const DATA = "/data";
/** Where the model API lives. Empty means the same site (local dev, single-server mode);
 *  a hosted build sets VITE_API_BASE to the API's own URL. */
const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/$/, "");

const cache = new Map<string, Promise<unknown>>();

function getJson<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    const p = fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${r.status} ${url}`);
      return r.json();
    });
    p.catch(() => cache.delete(url));
    cache.set(url, p);
  }
  return cache.get(url) as Promise<T>;
}

export const loadExamples = () => getJson<Example[]>(`${DATA}/examples.json`);
export const loadExampleTrace = (id: number) => getJson<Trace>(`${DATA}/traces/${id}.json`);
export const loadBeforeTrace = (id: number) => getJson<Trace>(`${DATA}/before/${id}.json`);
export const loadPositional = () => getJson<Positional>(`${DATA}/positional.json`);
export const loadModel = () => getJson<{ metrics: Partial<RunMetrics>; history: HistoryPoint[] }>(`${DATA}/model.json`);
export const loadAblations = () => getJson<RunRecord[]>(`${DATA}/ablations.json`);

export class ServerAsleep extends Error {}

/** A bundled example when the sentence is one (instant, works offline); the live model otherwise. */
export async function loadTrace(text: string, beam: number): Promise<Trace> {
  const examples = await loadExamples().catch(() => [] as Example[]);
  const ex = examples.find((e) => e.text.trim() === text.trim());
  if (ex && beam === 4) return loadExampleTrace(ex.id);
  const key = `live:${beam}:${text}`;
  if (!cache.has(key)) {
    const p = fetch(`${API_BASE}/api/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, beam_size: beam }),
    })
      .then(async (r) => {
        if (r.status === 422) throw new Error("That sentence could not be read. Try a shorter German sentence.");
        if (!r.ok) throw new ServerAsleep(`Server answered ${r.status}`);
        return r.json();
      })
      .catch((e) => {
        cache.delete(key);
        if (e instanceof TypeError) throw new ServerAsleep(e.message);
        throw e;
      });
    cache.set(key, p);
  }
  return cache.get(key) as Promise<Trace>;
}

export type Load<T> = { status: "loading" } | { status: "error"; error: Error } | { status: "ready"; data: T };

export function useLoad<T>(fn: () => Promise<T>, deps: unknown[]): [Load<T>, () => void] {
  const [state, setState] = useState<Load<T>>({ status: "loading" });
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    let alive = true;
    setState({ status: "loading" });
    fn().then(
      (data) => alive && setState({ status: "ready", data }),
      (error) => alive && setState({ status: "error", error }),
    );
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce]);
  return [state, () => setNonce((n) => n + 1)];
}

/** Display text for a token: special tokens get words. */
export function tokenLabel(label: string): string {
  if (label === "</s>") return "end";
  if (label === "<s>") return "start";
  return label;
}

/** Query and key labels for an attention kind. Decoder rows are labelled by the token being produced. */
export function axisLabels(trace: Trace, kind: Kind): { rows: string[]; cols: string[] } {
  const src = trace.src.labels.map(tokenLabel);
  const tgt = trace.tgt.labels.map(tokenLabel);
  const tgtIn = ["start", ...tgt.slice(0, -1)];
  if (kind === "enc_self") return { rows: src, cols: src };
  if (kind === "dec_self") return { rows: tgt, cols: tgtIn };
  return { rows: tgt, cols: src };
}

/** Average a stack of matrices (heads or layers). */
export function mean(ms: number[][][]): number[][] {
  const out = ms[0].map((row) => row.map(() => 0));
  for (const m of ms) m.forEach((row, i) => row.forEach((v, j) => (out[i][j] += v / ms.length)));
  return out;
}

/** Width that keeps a matrix inside a square box of side `box`. */
export function fitWidth(m: number[][], box: number): number {
  const rows = m.length;
  const cols = m[0]?.length ?? 1;
  return Math.round((box * cols) / Math.max(rows, cols));
}
