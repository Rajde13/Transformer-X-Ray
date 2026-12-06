"""Train the base model and the ablation set one after another, then pack the results.

    python scripts/run_ablations.py                 # all six runs, 12 epochs each
    python scripts/run_ablations.py --epochs 1 --limit 512 --bleu-limit 20   # quick check

Every run uses the same data, tokenizer, seed and schedule; only one choice changes.
A failed run is reported and skipped so the others still finish.
Writes ablation-results.zip next to the project (or into --out).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNS = [
    ("base", []),
    ("heads-1", ["--n-heads", "1"]),
    ("heads-4", ["--n-heads", "4"]),
    ("heads-16", ["--n-heads", "16"]),
    ("learned-pos", ["--learned-pos"]),
    ("no-ls", ["--label-smoothing", "0"]),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bleu-limit", type=int, default=None)
    p.add_argument("--only", nargs="*", help="run names to include")
    p.add_argument("--out", type=Path, default=ROOT / "ablation-results.zip")
    args = p.parse_args()

    extra = ["--epochs", str(args.epochs), "--fresh"]
    if args.limit:
        extra += ["--limit", str(args.limit)]
    if args.bleu_limit:
        extra += ["--bleu-limit", str(args.bleu_limit)]

    done, failed = [], []
    t0 = time.time()
    for name, flags in RUNS:
        if args.only and name not in args.only:
            continue
        print(f"\n===== {name} ({time.time() - t0:.0f}s elapsed) =====", flush=True)
        code = subprocess.call([sys.executable, "-u", "train.py", "--run", name, *flags, *extra], cwd=ROOT)
        (done if code == 0 else failed).append(name)

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in done:
            for f in ("metrics.json", "history.json"):
                path = ROOT / "runs" / name / f
                if path.exists():
                    z.write(path, f"runs/{name}/{f}")
        for f in ("best.pt", "step0.pt"):  # the visualizer's checkpoints
            path = ROOT / "runs" / "base" / f
            if "base" in done and path.exists():
                z.write(path, f"runs/base/{f}")

    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Done: {done}. Failed: {failed or 'none'}.")
    print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
