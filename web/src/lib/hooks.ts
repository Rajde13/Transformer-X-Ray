import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { prefersReducedMotion } from "./color";

/** Step a value from 0 to max on a timer; the caller owns the value (it lives in the URL). */
export function useStepper(value: number, max: number, set: (v: number) => void, ms = 520) {
  const [playing, setPlaying] = useState(false);
  const ref = useRef(value);
  ref.current = value;
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(
      () => {
        if (ref.current >= max) {
          setPlaying(false);
          return;
        }
        set(ref.current + 1);
      },
      prefersReducedMotion() ? Math.max(ms, 700) : ms,
    );
    return () => window.clearInterval(id);
  }, [playing, max, set, ms]);
  const toggle = useCallback(() => {
    if (!playing && ref.current >= max) set(0);
    setPlaying((p) => !p);
  }, [playing, max, set]);
  return { playing, toggle, stop: () => setPlaying(false) };
}

/** Width of an element, kept current on resize. */
export function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    ro.observe(ref.current);
    setW(Math.floor(ref.current.getBoundingClientRect().width));
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

/** Keyboard shortcuts that ignore typing in a field. */
export function useKeys(map: Record<string, (e: KeyboardEvent) => void>) {
  const ref = useRef(map);
  ref.current = map;
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (t.closest("input, textarea, select, [contenteditable]") && e.key !== "Escape") return;
      const fn = ref.current[e.key];
      if (fn) {
        fn(e);
      }
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);
}
