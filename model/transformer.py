"""The encoder-decoder Transformer (paper, figure 1)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import torch
from torch import nn

from .layers import DecoderLayer, EncoderLayer, PositionalEncoding


@dataclass
class Config:
    vocab_size: int = 8000
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 3
    d_ff: int = 1024
    dropout: float = 0.1
    max_len: int = 256
    learned_pos: bool = False
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


def causal_mask(t: int, device=None) -> torch.Tensor:
    """(1, T, T) lower-triangular: position i may attend to positions <= i."""
    return torch.tril(torch.ones(t, t, dtype=torch.bool, device=device)).unsqueeze(0)


def new_trace() -> dict:
    return {"enc_self": [], "dec_self": [], "cross": [], "enc_norms": [], "dec_norms": []}


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        # One shared embedding for source, target and the output projection (paper, 3.4).
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len, cfg.dropout, cfg.learned_pos)
        self.encoder = nn.ModuleList(
            [EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.out = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.out.weight = self.embed.weight
        self._init()

    def _init(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embed" not in name:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[self.cfg.pad_id].zero_()

    def src_mask(self, src: torch.Tensor) -> torch.Tensor:
        return (src != self.cfg.pad_id).unsqueeze(1)  # (B, 1, S)

    def tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        pad = (tgt != self.cfg.pad_id).unsqueeze(1)  # (B, 1, T)
        return pad & causal_mask(tgt.size(1), tgt.device)  # (B, T, T)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.pos(self.embed(ids) * math.sqrt(self.cfg.d_model))

    def encode(self, src: torch.Tensor, trace: Optional[dict] = None) -> torch.Tensor:
        mask = self.src_mask(src)
        x = self._embed(src)
        if trace is not None:
            trace["enc_norms"].append(x.norm(dim=-1).detach())
        for layer in self.encoder:
            x = layer(x, mask, trace)
            if trace is not None:
                trace["enc_norms"].append(x.norm(dim=-1).detach())
        return x

    def decode(
        self, tgt: torch.Tensor, memory: torch.Tensor, src: torch.Tensor, trace: Optional[dict] = None
    ) -> torch.Tensor:
        src_mask = self.src_mask(src)
        tgt_mask = self.tgt_mask(tgt)
        x = self._embed(tgt)
        if trace is not None:
            trace["dec_norms"].append(x.norm(dim=-1).detach())
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask, trace)
            if trace is not None:
                trace["dec_norms"].append(x.norm(dim=-1).detach())
        return self.out(x)  # logits (B, T, V)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, trace: Optional[dict] = None) -> torch.Tensor:
        return self.decode(tgt_in, self.encode(src, trace), src, trace)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
