"""Bundle traces for example sentences into the web app, so the demo works with no server.

    python scripts/export_traces.py --run base
Writes web/public/data/{examples.json, traces/<n>.json, before/<n>.json, positional.json,
model.json, ablations.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.data import Tokenizer  # noqa: E402
from model.xray import load_model, positional_table, trace_sentence  # noqa: E402

EXAMPLES = [
    "Ein Mann fährt Fahrrad.",
    "Zwei Hunde spielen im Schnee.",
    "Eine Frau liest ein Buch im Park.",
    "Ein kleines Mädchen klettert auf einen Baum.",
    "Drei Männer stehen vor einem roten Gebäude.",
    "Ein Junge springt in den See.",
]


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="base")
    args = p.parse_args()
    run = ROOT / "runs" / args.run
    out = ROOT / "web" / "public" / "data"
    tok = Tokenizer(ROOT / "artifacts" / "spm.model")
    model = load_model(run / "best.pt")
    untrained = load_model(run / "step0.pt")

    index = []
    for i, text in enumerate(EXAMPLES):
        t = trace_sentence(model, tok, text, beam_size=4)
        dump(out / "traces" / f"{i}.json", t)
        # The same sentence through the untrained model, forced to the trained translation's
        # length, for the before/after view.
        b = trace_sentence(untrained, tok, text, beam_size=1, max_len=len(t["tgt"]["ids"]) + 1)
        dump(out / "before" / f"{i}.json", b)
        index.append({"id": i, "text": text, "translation": t["translation"]})
        print(f"{text}  ->  {t['translation']}")
    dump(out / "examples.json", index)
    dump(out / "positional.json", positional_table(model, 64))

    metrics = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
    history = json.loads((run / "history.json").read_text()) if (run / "history.json").exists() else []
    dump(out / "model.json", {"metrics": metrics, "history": history})

    ablations = []
    for d in sorted((ROOT / "runs").iterdir()):
        m, h = d / "metrics.json", d / "history.json"
        if d.is_dir() and m.exists() and d.name != "smoke":
            ablations.append({"metrics": json.loads(m.read_text()), "history": json.loads(h.read_text()) if h.exists() else []})
    dump(out / "ablations.json", ablations)


if __name__ == "__main__":
    main()
