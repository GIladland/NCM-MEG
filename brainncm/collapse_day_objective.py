"""Registered coarse-level supervision; references are training labels only."""
import math
import torch
from torch.nn import functional as F
from .conditioning_margin import roll_active_prefix, likelihood_margin_loss
from .joint_lexical_objective import paired_presence_loss

LEVELS = (4, 6, 10, 14, 20, 26, 32, 40, 48)


def code_loss(logits, labels, *, reduction):
    if logits.shape[:2] != labels.shape or labels.shape[1] != sum(LEVELS):
        raise ValueError('Expected all 200 code labels, including four coarse queries')
    losses = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction='none').view_as(labels)
    level_losses = torch.stack([x.mean() for x in losses.split(LEVELS, dim=1)])
    if reduction == 'per_level':
        value = level_losses.mean()
    elif reduction == 'per_position':
        # Preserve the baseline reduction kernel, including its rounding.
        value = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    else:
        raise ValueError('Unregistered code loss reduction')
    return value, level_losses


def coarse_margin(net, inputs, prefix, mask, labels, dropped, forward, gap):
    active, negative, negative_mask = roll_active_prefix(prefix, mask, dropped)
    if len(active) < 2:
        return prefix.sum() * 0
    modes = [(module, module.training) for module in net.modules()]
    try:
        net.eval()
        positive = forward(net, inputs[active], prefix[active], mask[active])[:, :LEVELS[0]]
        wrong = forward(net, inputs[active], negative, negative_mask)[:, :LEVELS[0]]
        return likelihood_margin_loss(positive, wrong, labels[active, :LEVELS[0]], margin=gap)
    finally:
        for module, mode in modes:
            module.training = mode


def training_step(*, conformer, net, bridge, head, signals, target_ada, positions, lengths,
                  train_codes, targets, domain_ids, condition, tk, optimizer_spec,
                  objective, inputs_from_codes, forward, contrastive, device):
    if tuple(net.levels) != LEVELS:
        raise ValueError('Released code hierarchy changed')
    size = len(signals)
    totals = {k: 0. for k in ['total', 'code', 'cosine', 'contrastive', 'auxiliary',
                              'strict_presence', 'all_word_presence', 'coarse_margin']}
    level_totals = [0.] * len(LEVELS)
    for start in range(0, size, 8):
        stop = min(size, start + 8)
        scale = (stop - start) / size
        signal = signals[start:stop].to(device, non_blocking=True)
        ada = target_ada[start:stop].to(device, non_blocking=True)
        idx = positions[start:stop].long()
        subjects = torch.zeros(len(signal), dtype=torch.long, device=device)
        predicted = F.normalize(conformer(signal, subjects=subjects, functional=False,
            segments_length=lengths[start:stop]).float(), dim=-1)
        codes = train_codes[idx].to(device)
        inputs, labels = inputs_from_codes(tk.vqvae, codes, net)
        dropped = torch.rand(len(signal), device=device) < float(optimizer_spec['condition_dropout'])
        prefix, mask = bridge(condition(predicted, domain_ids[idx]), dropout_mask=dropped)
        logits = forward(net, inputs, prefix, mask)
        code, levels = code_loss(logits, labels, reduction=objective['code_reduction'])
        cosine = (1 - F.cosine_similarity(predicted, F.normalize(ada.float(), dim=-1), dim=-1)).mean()
        cont = contrastive(predicted, ada, float(optimizer_spec['contrastive_temperature']))
        auxiliary, strict, allword = paired_presence_loss(head(prefix), targets[idx].to(device),
            ~dropped, head.strict_size, objective['all_word_weight'])
        margin = coarse_margin(net, inputs, prefix, mask, labels, dropped, forward,
            objective['margin_nll_gap']) if objective['margin_weight'] else logits.sum() * 0
        loss = (code + float(optimizer_spec['semantic_cosine_weight']) * cosine
            + float(optimizer_spec['semantic_contrastive_weight']) * cont + auxiliary
            + float(objective['margin_weight']) * margin)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite collapse-day objective')
        (scale * loss).backward()
        for name, value in zip(totals, [loss, code, cosine, cont, auxiliary, strict, allword, margin]):
            totals[name] += scale * float(value.detach())
        for j, value in enumerate(levels):
            level_totals[j] += scale * float(value.detach())
    if any(not math.isfinite(x) for x in [*totals.values(), *level_totals]):
        raise FloatingPointError(totals)
    head.last_losses = {f'train/{k}': v for k, v in totals.items()}
    head.last_losses.update({f'train/code_level_{j}': v for j, v in enumerate(level_totals)})
    return tuple(torch.tensor(totals[k], device=device) for k in ['total', 'code', 'cosine', 'contrastive', 'auxiliary'])
