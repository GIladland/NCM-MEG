"""Minimal linear LoRA adapters for the frozen NCM transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        # The base NCM is already placed on its runtime device before adapters
        # are attached.  Allocate the new parameters from the base weight so
        # device and dtype are preserved.
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        self.scale = float(alpha) / rank
        self.dropout = nn.Dropout(float(dropout))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(self.dropout(values), self.lora_a), self.lora_b)
        return self.base(values) + update * self.scale


def add_transformer_lora(net: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    """Attach LoRA to attention and MLP linears in every NCM transformer block."""

    replaced: list[str] = []
    for block_index, block in enumerate(net.transformer.blocks):
        for parent_name, parent in (("attn", block.attn), ("mlp", block.mlp)):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                    replaced.append(f"transformer.blocks.{block_index}.{parent_name}.{child_name}")
    if not replaced:
        raise RuntimeError("no NCM transformer linears received LoRA adapters")
    return replaced
