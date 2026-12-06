"""Train the Transformer on Multi30k De->En.

    python train.py --run base                       # the main model
    python train.py --run heads1 --n-heads 1         # ablations
    python train.py --run learned-pos --learned-pos
    python train.py --run no-ls --label-smoothing 0
    python train.py --run smoke --epochs 1 --limit 2000   # quick local check

Writes runs/<name>/{step0.pt, best.pt, metrics.json, history.json}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import Config, Transformer, beam_search
from model.data import PAD, PairDataset, Tokenizer, collate, load_multi30k, train_tokenizer

ROOT = Path(__file__).resolve().parent


def noam(step: int, d_model: int, warmup: int) -> float:
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)   (paper, eq. 3)."""
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def save(model: Transformer, path: Path, extra: dict | None = None) -> None:
    torch.save({"config": model.cfg.to_dict(), "state": model.state_dict(), **(extra or {})}, path)


@torch.no_grad()
def evaluate_loss(model, loader, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum")
        total += loss.item()
        n += (tgt[:, 1:] != PAD).sum().item()
    return total / max(n, 1)


@torch.no_grad()
def bleu(model, pairs, tok, device, beam: int = 4, limit: int | None = None) -> float:
    import sacrebleu

    model.eval()
    hyps, refs = [], []
    for de, en in pairs[:limit]:
        src = torch.tensor([tok.encode(de)], device=device)
        hyps.append(tok.decode(beam_search(model, src, beam_size=beam, max_len=80).tokens))
        refs.append(en)
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="base")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--learned-pos", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=800, help="the paper used 4000 for 100k steps; ~800 suits Multi30k")
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--limit", type=int, default=None, help="use only N training pairs")
    p.add_argument("--bleu-limit", type=int, default=None)
    p.add_argument("--fresh", action="store_true", help="ignore runs/<name>/last.pt and start over")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    data = load_multi30k()
    tok_path = ROOT / "artifacts" / "spm.model"
    if not tok_path.exists():
        train_tokenizer(data["train"], tok_path.parent, args.vocab)
    tok = Tokenizer(tok_path)

    train_pairs = data["train"][: args.limit]
    train_ds = PairDataset(train_pairs, tok)
    val_ds = PairDataset(data["validation"], tok)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate)

    cfg = Config(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        learned_pos=args.learned_pos,
    )
    model = Transformer(cfg).to(device)
    print(f"{args.run}: {model.n_params() / 1e6:.1f}M parameters on {device}")
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: args.lr_scale * noam(s + 1, cfg.d_model, args.warmup))

    # Resume after an interruption (a restart, a closed terminal) from the last finished epoch.
    last_path = run_dir / "last.pt"
    history, best_val, step, start, elapsed = [], math.inf, 0, 1, 0.0
    if last_path.exists() and not args.fresh:
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"])
        history, best_val, step, elapsed = ck["history"], ck["best_val"], ck["step"], ck["elapsed"]
        start = ck["epoch"] + 1
        print(f"resuming after epoch {ck['epoch']} (step {step})")
    else:
        for old in ("best.pt", "history.json", "metrics.json"):
            (run_dir / old).unlink(missing_ok=True)
        save(model, run_dir / "step0.pt", {"step": 0})  # the untrained model, for the before/after view

    t0 = time.time() - elapsed
    for epoch in range(start, args.epochs + 1):
        model.train()
        running, count = 0.0, 0
        for src, tgt in train_dl:
            src, tgt = src.to(device), tgt.to(device)
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt[:, 1:].reshape(-1),
                ignore_index=PAD,
                label_smoothing=args.label_smoothing,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running += loss.item()
            count += 1
        val = evaluate_loss(model, val_dl, device)
        history.append({"epoch": epoch, "step": step, "train_loss": running / count, "val_loss": val, "lr": sched.get_last_lr()[0]})
        print(f"epoch {epoch:2d}  train {running / count:.3f}  val {val:.3f}  ({time.time() - t0:.0f}s)")
        if val < best_val:
            best_val = val
            save(model, run_dir / "best.pt", {"step": step, "epoch": epoch})
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        tmp = run_dir / "last.pt.tmp"
        torch.save(
            {"config": cfg.to_dict(), "state": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
             "rng": torch.get_rng_state(), "history": history, "best_val": best_val, "step": step, "epoch": epoch,
             "elapsed": time.time() - t0},
            tmp,
        )
        tmp.replace(last_path)  # atomic, so a crash mid-save never leaves a broken checkpoint

    best = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best["state"])
    test_bleu = bleu(model, data["test"], tok, device, limit=args.bleu_limit)
    metrics = {
        "run": args.run,
        "config": cfg.to_dict(),
        "params": model.n_params(),
        "best_val_loss": best_val,
        "test_bleu": test_bleu,
        "train_seconds": round(time.time() - t0),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "label_smoothing": args.label_smoothing,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
