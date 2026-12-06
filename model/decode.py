"""Greedy and beam search decoding. Beam search records its whole search tree so the
visualizer can replay it step by step."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .transformer import Transformer


@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, max_len: int = 64) -> torch.Tensor:
    """src: (B, S). Returns (B, <=max_len) target ids starting with BOS."""
    cfg = model.cfg
    memory = model.encode(src)
    ys = torch.full((src.size(0), 1), cfg.bos_id, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len - 1):
        logits = model.decode(ys, memory, src)[:, -1]
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, cfg.pad_id), nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        done |= nxt == cfg.eos_id
        if done.all():
            break
    return ys


@dataclass
class BeamNode:
    id: int
    parent: int  # -1 for the root
    token: int
    step: int
    logp: float  # log-probability of this token given its parent
    score: float  # cumulative log-probability
    kept: bool = False  # survived the prune at its step
    finished: bool = False  # ended with EOS
    winner: bool = False  # on the chosen path

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class BeamResult:
    tokens: list[int]
    nodes: list[BeamNode] = field(default_factory=list)


def _length_penalty(length: int, alpha: float) -> float:
    # GNMT length penalty, as used by the paper's beam search (alpha = 0.6).
    return ((5 + length) / 6) ** alpha


@torch.no_grad()
def beam_search(
    model: Transformer, src: torch.Tensor, beam_size: int = 4, max_len: int = 64, alpha: float = 0.6
) -> BeamResult:
    """Beam search for a single sentence. src: (1, S)."""
    assert src.size(0) == 1, "beam_search decodes one sentence at a time"
    cfg = model.cfg
    memory = model.encode(src)
    nodes = [BeamNode(id=0, parent=-1, token=cfg.bos_id, step=0, logp=0.0, score=0.0, kept=True)]
    alive = [(0, [cfg.bos_id], 0.0)]  # (node id, tokens, score)
    finished: list[tuple[int, list[int], float]] = []

    for step in range(1, max_len):
        if not alive:
            break
        ys = torch.tensor([a[1] for a in alive], dtype=torch.long, device=src.device)
        mem = memory.expand(len(alive), -1, -1)
        logp = torch.log_softmax(model.decode(ys, mem, src.expand(len(alive), -1))[:, -1], dim=-1)
        candidates = []
        for i, (nid, toks, score) in enumerate(alive):
            top_lp, top_ix = logp[i].topk(beam_size)
            for lp, ix in zip(top_lp.tolist(), top_ix.tolist()):
                node = BeamNode(id=len(nodes), parent=nid, token=ix, step=step, logp=lp, score=score + lp)
                nodes.append(node)
                candidates.append((node, toks + [ix]))
        candidates.sort(key=lambda c: c[0].score / _length_penalty(len(c[1]) - 1, alpha), reverse=True)
        # Keep the best `beam_size - finished` candidates; those ending in EOS retire.
        alive = []
        for node, toks in candidates[: beam_size - len(finished)]:
            node.kept = True
            if node.token == cfg.eos_id:
                node.finished = True
                finished.append((node.id, toks, node.score))
            else:
                alive.append((node.id, toks, node.score))
        if len(finished) >= beam_size:
            break

    pool = finished or alive
    best = max(pool, key=lambda f: f[2] / _length_penalty(len(f[1]) - 1, alpha))
    nid = best[0]
    while nid != -1:
        nodes[nid].winner = True
        nid = nodes[nid].parent
    return BeamResult(tokens=best[1], nodes=nodes)
