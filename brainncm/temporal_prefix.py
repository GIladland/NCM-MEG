"""Mask-aware temporal MEG resampling into NCM's native soft-prefix space.

The generated prefix is the only row-specific generator input. References,
target ADA, target VQ codes, target length, and retrieval are not accepted.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from brainncm.temporal_memory import ResampleLayer


class TemporalMEGPrefix(nn.Module):
    """Compress a masked MEG sequence to active NCM prefix tokens."""

    def __init__(
        self,
        input_dim: int = 192,
        resampler_dim: int = 256,
        prefix_dim: int = 384,
        active_tokens: int = 32,
        prefix_len: int = 512,
    ) -> None:
        super().__init__()
        if not 0 < active_tokens <= prefix_len:
            raise ValueError("active_tokens must be in [1, prefix_len]")
        if input_dim % 2:
            raise ValueError("input_dim must be even for sinusoidal positions")
        self.input_dim = int(input_dim)
        self.active_tokens = int(active_tokens)
        self.prefix_dim = int(prefix_dim)
        self.prefix_len = int(prefix_len)
        self.project = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, resampler_dim)
        )
        self.queries = nn.Parameter(
            torch.randn(1, active_tokens, resampler_dim) * 0.02
        )
        self.layers = nn.ModuleList(
            [ResampleLayer(resampler_dim) for _ in range(2)]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(resampler_dim), nn.Linear(resampler_dim, prefix_dim)
        )
        self.null_tokens = nn.Parameter(
            torch.randn(1, active_tokens, prefix_dim) * 0.02
        )

    def resample(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3 or sequence.shape[-1] != self.input_dim:
            raise ValueError("expected temporal MEG [B,T,input_dim]")
        if mask.shape != sequence.shape[:2] or mask.dtype is not torch.bool:
            raise ValueError("temporal mask must be boolean [B,T]")
        if mask.all(dim=1).any():
            raise ValueError("temporal prefix requires nonempty MEG memory")
        positions = torch.arange(
            sequence.shape[1], device=sequence.device, dtype=sequence.dtype
        )[:, None]
        rates = torch.exp(
            torch.arange(
                0, self.input_dim, 2,
                device=sequence.device,
                dtype=sequence.dtype,
            )
            * (-math.log(10000.0) / self.input_dim)
        )
        positional = sequence.new_zeros(sequence.shape[1], self.input_dim)
        positional[:, 0::2] = torch.sin(positions * rates)
        positional[:, 1::2] = torch.cos(positions * rates)
        source = self.project(sequence + positional[None])
        queries = self.queries.expand(sequence.shape[0], -1, -1)
        for layer in self.layers:
            queries = layer(queries, source, mask)
        return self.output(queries)

    def condition(
        self,
        active: torch.Tensor,
        *,
        force_null: bool = False,
        dropout_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        expected = (self.active_tokens, self.prefix_dim)
        if active.ndim != 3 or tuple(active.shape[1:]) != expected:
            raise ValueError("active prefix has the wrong shape")
        null = self.null_tokens.expand(active.shape[0], -1, -1).to(active.dtype)
        if force_null:
            return null
        if dropout_mask is None:
            return active
        if dropout_mask.shape != (active.shape[0],):
            raise ValueError("dropout_mask must have shape [B]")
        return torch.where(dropout_mask[:, None, None], null, active)

    def pad(self, active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (self.active_tokens, self.prefix_dim)
        if active.ndim != 3 or tuple(active.shape[1:]) != expected:
            raise ValueError("active prefix has the wrong shape")
        padding = active.new_zeros(
            active.shape[0], self.prefix_len - self.active_tokens, self.prefix_dim
        )
        mask = torch.ones(
            active.shape[0], self.prefix_len, dtype=torch.bool, device=active.device
        )
        mask[:, : self.active_tokens] = False
        return torch.cat([active, padding], dim=1), mask

    def forward(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor,
        *,
        force_null: bool = False,
        dropout_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        active = self.resample(sequence, mask)
        active = self.condition(
            active, force_null=force_null, dropout_mask=dropout_mask
        )
        return self.pad(active)
