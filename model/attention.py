"""Scaled dot-product and multi-head attention, written from the paper (section 3.2).

Every attention call can record its weights into a `trace` list, which is what the
X-Ray visualizer draws.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V   (paper, eq. 1).

    q: (..., T_q, d_k), k: (..., T_k, d_k), v: (..., T_k, d_v)
    mask: broadcastable to (..., T_q, T_k); True means "may attend".
    Returns (output, weights).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    # A fully masked row (padding query) gives NaN; make it zero instead.
    weights = torch.nan_to_num(weights, nan=0.0)
    attn = dropout(weights) if dropout is not None else weights
    return attn @ v, weights


class MultiHeadAttention(nn.Module):
    """MultiHead(Q, K, V) = Concat(head_1..head_h) W^O,
    head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)   (paper, section 3.2.2)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must divide evenly by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T, d_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        trace: Optional[list] = None,
    ) -> torch.Tensor:
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key))
        v = self._split(self.w_v(value))
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)  # broadcast over heads
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        if trace is not None:
            trace.append(weights.detach())  # (B, H, T_q, T_k)
        b, _, t, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.w_o(out)
