"""A two-domain indicator added to the existing predicted-MEG soft prefix."""
from __future__ import annotations

import torch
from torch import nn


def append_domain(prediction: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
    if prediction.ndim != 2 or domain_ids.shape != (len(prediction),):
        raise ValueError('domain IDs must contain one entry per predicted MEG row')
    if not torch.all((domain_ids == 0) | (domain_ids == 1)):
        raise ValueError('only Sherlock=0 and MOTH=1 are permitted')
    return torch.cat([prediction, domain_ids.to(prediction)[:, None]], dim=1)


def fixed_domain_routes(val: torch.Tensor, mean: torch.Tensor, circular, shuffled):
    """Reassign MEG alone; preserve the scored row's dataset in every route."""
    if val.ndim != 2 or val.shape[1] != 1537 or mean.shape != (1, 1537):
        raise ValueError('expected predicted ADA plus one domain field')
    ids = val[:, -1]
    return {
        'matched': (val, False),
        'circular': (append_domain(val[circular, :-1], ids), False),
        'shuffled': (append_domain(val[shuffled, :-1], ids), False),
        'absent': (val, True),
        'mean_prediction': (append_domain(mean[:, :-1].expand(len(val), -1), ids), False),
    }


class DatasetIndicatorPrefix(nn.Module):
    """Zero-initialized 2x16x384 dataset bias; no extra prefix positions."""
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.dataset_bias = nn.Parameter(torch.zeros(2, base.prefix_tokens, base.vq_dim))

    def forward(self, condition, *, force_null=False, dropout_mask=None):
        if condition.ndim != 2 or condition.shape[1] != 1537:
            raise ValueError('expected [B,1537]: MEG prediction and binary dataset ID')
        ids = condition[:, -1]
        if not torch.all((ids == 0) | (ids == 1)):
            raise ValueError('invalid dataset ID')
        prefix, mask = self.base(condition[:, :-1], force_null=force_null,
                                 dropout_mask=dropout_mask)
        bias = self.dataset_bias[ids.long()].to(prefix.dtype)
        # Keep ID conditioning even when MEG is absent or dropped during training.
        active = prefix[:, :self.base.prefix_tokens] + bias
        return torch.cat([active, prefix[:, self.base.prefix_tokens:]], dim=1), mask
