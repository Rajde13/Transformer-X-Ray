"""Build the two files you upload to Kaggle (or Colab) to run the ablations on a free GPU.

    python scripts/make_kaggle_bundle.py

Writes kaggle/transformer-xray-kaggle.zip (code, tokenizer and the Multi30k data, so the
GPU machine needs nothing from Hugging Face) and kaggle/ablations.ipynb.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "kaggle"

FILES = ["train.py", "requirements.txt", "scripts/run_ablations.py", "artifacts/spm.model", "artifacts/spm.vocab"]

SETUP = r'''# 1. Find the uploaded project and copy it somewhere writable.
import glob, os, shutil, subprocess, sys, zipfile
from pathlib import Path

WORK = Path("/tmp/xray")
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()

if not (WORK / "train.py").exists():
    found = glob.glob("/kaggle/input/**/train.py", recursive=True)
    zips = glob.glob("/kaggle/input/**/transformer-xray-kaggle.zip", recursive=True) + glob.glob("transformer-xray-kaggle.zip") + glob.glob("/content/transformer-xray-kaggle.zip")
    if found:
        shutil.copytree(Path(found[0]).parent, WORK)
    elif zips:
        zipfile.ZipFile(zips[0]).extractall(WORK)
    else:
        raise SystemExit("Could not find the project. Attach the transformer-xray dataset (Kaggle) or upload transformer-xray-kaggle.zip (Colab).")
print("project:", WORK, sorted(os.listdir(WORK)))

import torch
assert torch.cuda.is_available(), "No GPU. In Kaggle: Settings > Accelerator > GPU T4 x2 (or P100). In Colab: Runtime > Change runtime type > T4 GPU."
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "sacrebleu"], check=True)
'''

CHECK = r'''# 2. A one-minute check that everything runs before the long job.
!cd /tmp/xray && python -u scripts/run_ablations.py --only base --epochs 1 --limit 512 --bleu-limit 10 --out /tmp/check.zip
'''

RUN = r'''# 3. The real thing: base + 5 ablations, 12 epochs each (about 1 to 1.5 hours on a T4).
!cd /tmp/xray && python -u scripts/run_ablations.py --epochs 12 --out {OUT_DIR}/ablation-results.zip
'''

SHOW = r'''# 4. Results. Download ablation-results.zip from the Output panel (Kaggle) or the Files pane (Colab).
import json
rows = []
for m in sorted(glob.glob("/tmp/xray/runs/*/metrics.json")):
    d = json.load(open(m))
    rows.append((d["test_bleu"], d["run"], d["best_val_loss"], d["train_seconds"]))
for bleu, run, val, sec in sorted(rows, reverse=True):
    print(f"{run:12s}  BLEU {bleu:5.2f}   val loss {val:.3f}   {sec / 60:4.1f} min")
print("\nSaved:", OUT_DIR / "ablation-results.zip")
'''

INTRO = """# Transformer X-Ray: ablations on a free GPU

Trains the base model and five ablations (1, 4 and 16 heads; learned positions; no label smoothing),
each for 12 epochs on Multi30k De→En, then packs `ablation-results.zip`.

**Before running:** turn on a GPU (Kaggle: *Settings → Accelerator → GPU*; Colab: *Runtime → Change runtime type → T4 GPU*)
and Internet (Kaggle: *Settings → Internet → On*; needed for `pip install`). Then *Save Version → Save & Run All* on Kaggle,
or *Runtime → Run all* on Colab."""


def cell(kind: str, src: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    from model.data import load_multi30k

    OUT.mkdir(exist_ok=True)
    data = load_multi30k()
    print({k: len(v) for k, v in data.items()})

    bundle = OUT / "transformer-xray-kaggle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(ROOT / f, f)
        for f in sorted((ROOT / "model").glob("*.py")):
            z.write(f, f"model/{f.name}")
        z.writestr("artifacts/multi30k.json", json.dumps(data, ensure_ascii=False))

    nb = {
        "cells": [cell("markdown", INTRO), cell("code", SETUP), cell("code", CHECK), cell("code", RUN), cell("code", SHOW)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (OUT / "ablations.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {bundle} ({bundle.stat().st_size / 1e6:.1f} MB) and {OUT / 'ablations.ipynb'}")


if __name__ == "__main__":
    main()
