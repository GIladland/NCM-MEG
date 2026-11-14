"""Direct code/semantic training for a fresh-XSum, leak-free local lineage.

Target VQ codes and exact ADA are training labels only.  Free generation still
receives raw-MEG-derived predictions through the learned prefix.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def training_step(
    *,
    conformer,
    net,
    bridge,
    head,
    signals,
    target_ada,
    positions,
    lengths,
    train_codes,
    targets,
    domain_ids,
    condition,
    tk,
    optimizer_spec,
    objective,
    inputs_from_codes,
    forward,
    contrastive,
    device,
):
    """Accumulate one optimizer update over every selected capacity row."""

    del head, targets, objective
    size = len(signals)
    totals = {key: 0.0 for key in ("total", "code", "cosine", "contrastive")}
    for start in range(0, size, 8):
        stop = min(size, start + 8)
        scale = (stop - start) / size
        signal = signals[start:stop].to(device, non_blocking=True)
        ada = target_ada[start:stop].to(device, non_blocking=True)
        index = positions[start:stop].long()
        subjects = torch.zeros(len(signal), dtype=torch.long, device=device)
        predicted = F.normalize(
            conformer(
                signal,
                subjects=subjects,
                functional=False,
                segments_length=lengths[start:stop],
            ).float(),
            dim=-1,
        )
        codes = train_codes[index].to(device)
        ncm_inputs, labels = inputs_from_codes(tk.vqvae, codes, net)
        drop = torch.rand(len(signal), device=device) < float(
            optimizer_spec["condition_dropout"]
        )
        prefix, mask = bridge(condition(predicted, domain_ids[index]), dropout_mask=drop)
        logits = forward(net, ncm_inputs, prefix, mask)
        code = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        cosine = (
            1 - F.cosine_similarity(predicted, F.normalize(ada.float(), dim=-1), dim=-1)
        ).mean()
        contrastive_loss = contrastive(
            predicted, ada, float(optimizer_spec["contrastive_temperature"])
        )
        loss = (
            code
            + float(optimizer_spec["semantic_cosine_weight"]) * cosine
            + float(optimizer_spec["semantic_contrastive_weight"]) * contrastive_loss
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite clean-direct objective")
        (scale * loss).backward()
        for key, value in zip(
            totals, (loss, code, cosine, contrastive_loss), strict=True
        ):
            totals[key] += scale * float(value.detach())
    if any(not math.isfinite(value) for value in totals.values()):
        raise FloatingPointError(totals)
    return tuple(
        torch.tensor(totals[key], device=device)
        for key in ("total", "code", "cosine", "contrastive")
    ) + (torch.tensor(0.0, device=device),)
