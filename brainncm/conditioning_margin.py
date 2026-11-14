"""Teacher-forced conditioning contrast; references never enter generation."""

import torch
from torch.nn import functional as F


def roll_active_prefix(prefix, pad_mask, dropped):
    """Derange only non-dropped conditions in the current training batch."""
    active = torch.nonzero(~dropped.bool(), as_tuple=False).flatten()
    if active.numel() < 2:
        return active[:0], prefix[:0], pad_mask[:0]
    source = torch.roll(active, shifts=1, dims=0)
    return active, prefix[source], pad_mask[source]


def likelihood_margin_loss(positive_logits, negative_logits, labels, margin=.20):
    """Require correct-MEG target-code NLL to beat shifted-MEG NLL."""
    if positive_logits.shape != negative_logits.shape:
        raise ValueError("positive and negative logits differ in shape")
    if positive_logits.shape[:2] != labels.shape:
        raise ValueError("target-code labels have the wrong shape")
    if positive_logits.shape[0] == 0:
        return positive_logits.sum() * 0
    positive = F.cross_entropy(
        positive_logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view(len(labels), -1).mean(1)
    negative = F.cross_entropy(
        negative_logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view(len(labels), -1).mean(1)
    return F.relu(float(margin) + positive - negative).mean()


def soft_prefix_margin(net, inputs, prefix, pad_mask, labels, dropped, forward):
    """Use the same deterministic decoder path for both differentiable branches."""
    active, negative, negative_mask = roll_active_prefix(prefix, pad_mask, dropped)
    if len(active) < 2:
        return prefix.sum() * 0
    modes = [(module, module.training) for module in net.modules()]
    try:
        net.eval()
        positive_logits = forward(net, inputs[active], prefix[active], pad_mask[active])
        negative_logits = forward(net, inputs[active], negative, negative_mask)
        return likelihood_margin_loss(positive_logits, negative_logits, labels[active])
    finally:
        for module, mode in modes:
            module.training = mode
