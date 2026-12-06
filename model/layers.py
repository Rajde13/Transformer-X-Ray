"""Positional encoding, feed-forward, encoder and decoder layers (paper, sections 3.1, 3.3, 3.5).

Post-LayerNorm, as in the original paper: x = LayerNorm(x + Dropout(Sublayer(x))).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn

from .attention import MultiHeadAttention


def sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class PositionalEncoding(nn.Module):
    """Adds position information. `learned=True` swaps in a learned table (an ablation)."""

    def __init__(self, d_model: int, max_len: int = 256, dropout: float = 0.1, learned: bool = False):
        super().__init__()
        self.learned = learned
        if learned:
            self.table = nn.Embedding(max_len, d_model)
        else:
            self.register_buffer("pe", sinusoidal_table(max_len, d_model), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def table_values(self) -> torch.Tensor:
        return self.table.weight if self.learned else self.pe

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        t = x.size(1)
        pe = self.table_values()[offset : offset + t]
        return self.dropout(x + pe.unsqueeze(0))


class FeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor, trace: Optional[dict] = None) -> torch.Tensor:
        t = trace["enc_self"] if trace is not None else None
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, src_mask, t)))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
        trace: Optional[dict] = None,
    ) -> torch.Tensor:
        ts = trace["dec_self"] if trace is not None else None
        tc = trace["cross"] if trace is not None else None
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, tgt_mask, ts)))
        x = self.norm2(x + self.drop(self.cross_attn(x, memory, memory, src_mask, tc)))
        x = self.norm3(x + self.drop(self.ffn(x)))
        return x
