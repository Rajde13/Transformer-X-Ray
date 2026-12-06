import { interpolateLab, rgb } from "d3";

/** Read a theme token from :root. Every colour on canvas comes from here (Hallmark Floor 1). */
export function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

let probe: CanvasRenderingContext2D | null = null;

/** Resolve any CSS colour (oklch included) to rgb through a 1x1 canvas. */
export function resolveColor(color: string): string {
  if (!probe) {
    const c = document.createElement("canvas");
    c.width = c.height = 1;
    probe = c.getContext("2d", { willReadFrequently: true });
  }
  const ctx = probe!;
  ctx.clearRect(0, 0, 1, 1);
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 1, 1);
  const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
  return `rgb(${r}, ${g}, ${b})`;
}

export interface Palette {
  ramp: string[]; // 256 steps from the well to azure
  rampAt: (v: number) => string;
  paper: string;
  paper2: string;
  paper3: string;
  ink: string;
  muted: string;
  rule: string;
  rule2: string;
  accent: string;
  focus: string;
}

let palette: Palette | null = null;

/** One sequential ramp on the accent hue: low weight sits on the ground, high weight is azure. */
export function getPalette(): Palette {
  if (palette) return palette;
  const c = (n: string) => resolveColor(cssVar(n));
  const paper2 = c("--color-paper-2");
  const accent = c("--color-accent");
  const lerp = interpolateLab(paper2, accent);
  const ramp = Array.from({ length: 256 }, (_, i) => rgb(lerp(Math.pow(i / 255, 0.65))).formatRgb());
  palette = {
    ramp,
    rampAt: (v: number) => ramp[Math.max(0, Math.min(255, Math.round(v * 255)))],
    paper: c("--color-paper"),
    paper2,
    paper3: c("--color-paper-3"),
    ink: c("--color-ink"),
    muted: c("--color-muted"),
    rule: c("--color-rule"),
    rule2: c("--color-rule-2"),
    accent,
    focus: c("--color-focus"),
  };
  return palette;
}

export function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
