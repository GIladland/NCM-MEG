"""Use the frozen late CFG ramp in NCM's teacher-forced code objective."""

import torch

from .conditioning_code_corruption import corrupt_conditioning_codes
from .soft_prefix import forward_with_soft_prefix
from .soft_prefix_cfg import generate_with_soft_prefix_cfg


LATE_RAMP = tuple(i / 8 for i in range(9))


def combine_training_logits(conditional, null, dropped, widths):
    """Keep the original null-row objective and detach the guidance reference."""
    if conditional.shape != null.shape or conditional.shape[1] != sum(widths) or len(widths) != len(LATE_RAMP):
        raise ValueError('Expected paired NCM logits with nine refinement levels')
    if dropped.shape != (len(conditional),) or dropped.dtype != torch.bool:
        raise ValueError('Expected one boolean prefix-dropout value per row')
    parts = [cond if weight == 0 else torch.where(
        dropped[:, None, None], cond, (1 + weight) * cond - weight * absent.detach())
        for cond, absent, weight in zip(conditional.split(widths, dim=1),
                                        null.split(widths, dim=1), LATE_RAMP, strict=True)]
    return torch.cat(parts, dim=1)


def late_ramp_logits(model, prediction, teacher, dropped):
    from train_validation_pilot import inputs_from_codes

    if not model.decoder.training or not torch.is_grad_enabled():
        raise ValueError('The guided objective is only used on training forwards')
    if any(p.requires_grad for p in model.vq.parameters()):
        raise ValueError('VQ/codebook weights must remain frozen')
    widths = tuple(model.decoder.levels)
    prefix, mask = model.bridge(prediction, dropout_mask=dropped)
    conditioning, model.corruption_telemetry = corrupt_conditioning_codes(
        teacher.to(model.device), [book.num_embeddings for book in model.vq.vq.embeddings], probability=.05)
    inputs, _ = inputs_from_codes(model.vq, conditioning, model.decoder)
    # The comparison uses the same code inputs and the same decoder dropout masks.
    # Replaying the RNG in the null pass leaves the original training stream intact.
    device = prediction.device
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        null_prefix, null_mask = model.bridge(prediction, force_null=True)
        null = forward_with_soft_prefix(model.decoder, inputs, null_prefix, null_mask)
    logits = forward_with_soft_prefix(model.decoder, inputs, prefix, mask)
    return combine_training_logits(logits, null, dropped, widths)


@torch.no_grad()
def decode_late_ramp(model, values, *, force_null=False):
    from train_capacity import decode_codes

    if force_null:
        return model.generate(values, force_null=True)
    prediction = values.to(model.device)
    prefix, mask = model.bridge(prediction)
    null, null_mask = model.bridge(prediction, force_null=True)
    codes = generate_with_soft_prefix_cfg(model.decoder, prefix, mask, null, null_mask, guidance_scale=1.)
    return decode_codes(model.tk, codes)
