"""Worker proof of the existing ordered-bin equal12 recipe."""

import torch

from .direct_equal12_20261201 import verify_initial_capacity
from .future_o768_equal_12_20261125 import Models
from .ordered_prefix import ordered_bins
from .principled_runtime import evaluation
from .qwen8b_11k_runtime_20261130 import prepare_training


def verify_ordered_route(models, signals, lengths):
    if models.encoder.mode != 'ordered' or not len(signals):
        raise ValueError('Expected original ordered model and nonempty training fixture')
    captured = []

    def observe(_module, args, kwargs):
        captured.append((args[1].detach().clone(), kwargs['key_padding_mask'].detach().clone()))

    encoder = models.encoder
    with evaluation(models.modules):
        handle = encoder.encoder.pool_attn.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            prediction = models.predict(signals, lengths)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise ValueError('Expected one actual pre-pooling encoder capture')
        sequence, frame_mask = captured[0]
        ordered = ordered_bins(sequence, frame_mask, bins=8).flatten(1).float()
        if prediction.shape != (len(signals), 3072) or not torch.equal(prediction[:, 1536:], ordered):
            raise ValueError('Side inputs differ from original chronological bin means')
        try:
            encoder.mode = 'pooled'
            pooled = models.predict(signals, lengths)
        finally:
            encoder.mode = 'ordered'
        prefix, mask = models.bridge(prediction)
        pooled_prefix, pooled_mask = models.bridge(pooled)
        absent, absent_mask = models.bridge(prediction, force_null=True)
        pooled_absent, _ = models.bridge(pooled, force_null=True)
        dropped, dropout_mask = models.bridge(
            prediction, dropout_mask=torch.ones(len(signals), dtype=torch.bool, device=prediction.device))
        expected_mask = (torch.arange(512, device=prediction.device)[None] >= 24).expand(len(signals), -1)
        if torch.equal(prediction[:, 1536:], pooled[:, 1536:]):
            raise ValueError('Worker fixture fails to distinguish ordered and pooled inputs')
        if not torch.equal(prediction[:, :1536], pooled[:, :1536]) or not torch.equal(prefix[:, :12], pooled_prefix[:, :12]):
            raise ValueError('The comparison changes the semantic route')
        if (prefix.shape != (len(signals), 512, 384) or torch.count_nonzero(prefix[:, 24:])
                or any(not torch.equal(m, expected_mask) for m in (mask, pooled_mask, absent_mask, dropout_mask))
                or not torch.equal(absent, pooled_absent) or not torch.equal(absent, dropped)):
            raise ValueError('Prefix size, mask or null control differs')
    counts = {name: sum(p.numel() for p in parameters if p.requires_grad)
              for name, parameters in models.groups.items()}
    return {
        'eight_ordered_masked_means_exact': True,
        'ordered_side_inputs_distinct': True,
        'semantic_predictions_and_tokens_exact': True,
        'same_24_active_prefix_positions_and_null': True,
        'trainable_parameter_counts': counts,
    }
