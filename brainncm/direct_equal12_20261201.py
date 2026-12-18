"""Pooled side-input control for the original 24-slot NCM-408 architecture."""

import torch

from .future_o768_equal_12_20261125 import Models as Equal12Models
from .principled_runtime import evaluation, tensor_hash
from .qwen8b_11k_runtime_20261130 import prepare_training


FAMILY = 'DIRECT_EQUAL12_POOLED_P05_38'
ROUTE_MODULES = ('encoder', 'bridge', 'decoder')


class Models(Equal12Models):
    """Keep both bridges and replace the ordered side input with one pooled vector."""

    def __init__(self, family, seed, root, vocabulary, device):
        if family != FAMILY or seed != 82:
            raise ValueError('Unregistered pooled equal12 family or seed')
        super().__init__('O768_EQUAL12_CC05_NOAUX', seed, root, vocabulary, device)
        if self.encoder.mode != 'ordered':
            raise ValueError('Original equal12 input route changed')
        self.encoder.mode = 'pooled'
        self.family = family


def _parameter_counts(models):
    return {name: sum(p.numel() for p in params if p.requires_grad)
            for name, params in models.groups.items()}


def verify_initial_capacity(initial_hashes, reference, *, parameter_counts):
    """Compare against an independently constructed fresh original equal12 model."""
    hashes = {name: tensor_hash(getattr(reference, name)) for name in ROUTE_MODULES}
    if reference.encoder.mode != 'ordered' or initial_hashes != hashes:
        raise ValueError('Fresh pooled and ordered module tensors differ')
    if parameter_counts != _parameter_counts(reference):
        raise ValueError('Pooled and ordered optimizer groups differ in trainable size')
    return {'fresh_core_state_hashes_exact': True, 'trainable_group_counts_exact': True}


def verify_pooled_route(models, signals, lengths):
    """Observe the real MEG attention pool on a training-only worker fixture."""
    encoder = models.encoder
    if models.family != FAMILY or encoder.mode != 'pooled' or len(signals) == 0:
        raise ValueError('Expected a nonempty pooled equal12 model fixture')
    captured = []

    def capture_pool(_module, _inputs, result):
        captured.append(result[0].detach().clone())

    with evaluation(models.modules), torch.no_grad():
        handle = encoder.encoder.pool_attn.register_forward_hook(capture_pool)
        try:
            pooled = models.predict(signals, lengths)
        finally:
            handle.remove()
        batch = len(signals)
        if len(captured) != 1 or captured[0].shape != (batch, 1, 192):
            raise ValueError('Unexpected MEG attention pool shape or multiplicity')
        if pooled.shape != (batch, 3072) or not torch.equal(
                pooled[:, 1536:].reshape(batch, 8, 192),
                captured[0].float().expand(-1, 8, -1)):
            raise ValueError('The side input must be eight exact copies of the MEG pool')

        try:
            encoder.mode = 'ordered'
            ordered = models.predict(signals, lengths)
        finally:
            encoder.mode = 'pooled'
        if not torch.equal(pooled[:, :1536], ordered[:, :1536]):
            raise ValueError('Switching the side input altered semantic predictions')
        if torch.equal(pooled[:, 1536:], ordered[:, 1536:]):
            raise ValueError('The real fixture did not distinguish pooled and ordered side inputs')

        pooled_prefix, mask = models.bridge(pooled)
        ordered_prefix, ordered_mask = models.bridge(ordered)
        null, null_mask = models.bridge(pooled, force_null=True)
        ordered_null, _ = models.bridge(ordered, force_null=True)
        dropped, drop_mask = models.bridge(
            pooled, dropout_mask=torch.ones(batch, dtype=torch.bool, device=pooled.device))
        expected_mask = (torch.arange(512, device=pooled.device)[None] >= 24).expand(batch, -1)
        if (pooled_prefix.shape != (batch, 512, 384)
                or any(not torch.equal(m, expected_mask) for m in (mask, ordered_mask, null_mask, drop_mask))
                or torch.count_nonzero(pooled_prefix[:, 24:])
                or not torch.equal(pooled_prefix[:, :12], ordered_prefix[:, :12])
                or not torch.equal(null, ordered_null) or not torch.equal(null, dropped)):
            raise ValueError('Pooled mode altered semantic tokens, prefix masks or null controls')

    return {
        'pool_capture_exact_repeat8': True,
        'ordered_side_inputs_distinct': True,
        'semantic_predictions_and_tokens_exact': True,
        'same_24_active_prefix_positions_and_null': True,
        'trainable_parameter_counts': _parameter_counts(models),
    }
