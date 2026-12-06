"""Build the full "X-Ray" trace for one sentence: every attention map, the beam search
tree, residual-stream norms, and a measured tag for every head."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from .data import Tokenizer
from .decode import beam_search
from .transformer import Config, Transformer, new_trace


def load_model(ckpt: str | Path, device: str = "cpu") -> Transformer:
    state = torch.load(ckpt, map_location=device)
    model = Transformer(Config(**state["config"])).to(device)
    model.load_state_dict(state["state"])
    return model.eval()


def _r(x: torch.Tensor, nd: int = 3) -> list:
    return torch.round(x * 10**nd).div(10**nd).tolist()


def _piece(p: str) -> str:
    return p.replace("▁", " ").strip() or p


def head_tag(w: torch.Tensor, causal: bool = False) -> dict:
    """Describe one head from its attention matrix w (T_q, T_k), with the numbers behind it."""
    tq, tk = w.shape
    eps = 1e-9
    ent = -(w * (w + eps).log()).sum(-1).mean().item()
    max_ent = torch.log(torch.arange(1, tq + 1).clamp(max=tk).float()).mean().item() if causal else float(torch.log(torch.tensor(float(tk))))
    breadth = ent / max(max_ent, eps)

    def offset(k: int) -> float:
        vals = [w[i, i + k].item() for i in range(tq) if 0 <= i + k < tk]
        return sum(vals) / len(vals) if vals else 0.0

    scores = {
        "previous token": offset(-1),
        "next token": 0.0 if causal else offset(1),
        "same token": offset(0),
        "end of sentence": w[:, tk - 1].mean().item(),
        "first token": w[:, 0].mean().item() if tq > 2 else 0.0,
    }
    name, val = max(scores.items(), key=lambda kv: kv[1])
    if val < 0.4:
        name = "broad" if breadth > 0.7 else "focused" if breadth < 0.3 else "mixed"
    return {"tag": name, "score": round(val, 3), "breadth": round(breadth, 3)}


# Below this, the input most likely looks unlike Multi30k's photo captions. Measured on the base
# model: 95% of test captions score above 0.45; everyday conversation scored 0.24-0.44.
CONFIDENCE_FLOOR = 0.45


@torch.no_grad()
def trace_sentence(model: Transformer, tok: Tokenizer, text: str, beam_size: int = 4, max_len: int = 64) -> dict:
    device = next(model.parameters()).device
    src_ids = tok.encode(text)[: model.cfg.max_len]
    src = torch.tensor([src_ids], device=device)
    beam = beam_search(model, src, beam_size=beam_size, max_len=max_len)
    out_ids = beam.tokens  # BOS ... EOS
    tgt_in = torch.tensor([out_ids[:-1]], device=device)

    trace = new_trace()
    model(src, tgt_in, trace)
    L, H = model.cfg.n_layers, model.cfg.n_heads

    def stack(name: str) -> list:
        return [_r(trace[name][layer][0]) for layer in range(L)]

    def tags(name: str, causal: bool) -> list:
        return [[head_tag(trace[name][layer][0, h], causal) for h in range(H)] for layer in range(L)]

    src_pieces = tok.pieces(src_ids)
    out_pieces = tok.pieces(out_ids[1:])
    # How sure the model was of each word it wrote, and overall (geometric mean per token).
    path = sorted((n for n in beam.nodes if n.winner and n.parent != -1), key=lambda n: n.step)
    probs = [round(math.exp(n.logp), 3) for n in path]
    confidence = math.exp(sum(n.logp for n in path) / max(len(path), 1))
    return {
        "text": text,
        "translation": tok.decode(out_ids),
        "confidence": round(confidence, 3),
        "confidence_floor": CONFIDENCE_FLOOR,
        "src": {"ids": src_ids, "pieces": src_pieces, "labels": [_piece(p) for p in src_pieces]},
        "tgt": {"ids": out_ids[1:], "pieces": out_pieces, "labels": [_piece(p) for p in out_pieces], "probs": probs},
        "layers": L,
        "heads": H,
        "attention": {"enc_self": stack("enc_self"), "dec_self": stack("dec_self"), "cross": stack("cross")},
        "tags": {"enc_self": tags("enc_self", False), "dec_self": tags("dec_self", True), "cross": tags("cross", False)},
        "norms": {
            "encoder": [_r(n[0], 2) for n in trace["enc_norms"]],
            "decoder": [_r(n[0], 2) for n in trace["dec_norms"]],
        },
        "beam": {
            "size": beam_size,
            "nodes": [
                {**n.to_dict(), "label": _piece(tok.pieces([n.token])[0]), "logp": round(n.logp, 3), "score": round(n.score, 3)}
                for n in beam.nodes
            ],
        },
    }


def positional_table(model: Transformer, positions: int = 64) -> dict:
    table = model.pos.table_values()[:positions].detach().cpu()
    return {"positions": positions, "d_model": table.size(1), "learned": model.cfg.learned_pos, "values": _r(table)}
