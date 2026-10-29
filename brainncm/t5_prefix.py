"""Predicted-ADA continuous prefixes for a direct T5 text generator."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ADAT5Prefix(nn.Module):
    """Map one 1,536-D predicted-ADA vector to ordered T5 encoder tokens."""

    def __init__(
        self,
        ada_dim: int = 1536,
        hidden_dim: int = 1536,
        prefix_tokens: int = 16,
        model_dim: int = 512,
    ) -> None:
        super().__init__()
        self.ada_dim = int(ada_dim)
        self.prefix_tokens = int(prefix_tokens)
        self.model_dim = int(model_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(ada_dim),
            nn.Linear(ada_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, prefix_tokens * model_dim),
        )
        self.null_tokens = nn.Parameter(torch.empty(1, prefix_tokens, model_dim))
        nn.init.normal_(self.null_tokens, std=0.02)

    def forward(
        self,
        ada: torch.Tensor,
        *,
        force_null: bool = False,
        dropout_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ada.ndim != 2 or ada.shape[-1] != self.ada_dim:
            raise ValueError(f"expected [B, {self.ada_dim}] ADA, got {tuple(ada.shape)}")
        normalized = F.normalize(ada.float(), dim=-1).to(ada.dtype)
        active = self.net(normalized).view(-1, self.prefix_tokens, self.model_dim)
        null = self.null_tokens.expand(len(ada), -1, -1).to(active)
        if force_null:
            active = null
        elif dropout_mask is not None:
            if dropout_mask.shape != (len(ada),):
                raise ValueError("dropout_mask must have shape [B]")
            active = torch.where(dropout_mask[:, None, None], null, active)
        mask = torch.ones(
            len(ada), self.prefix_tokens, dtype=torch.long, device=ada.device
        )
        return active, mask
