"""Independent semantic/temporal MEG encoders for contrastive-only O768."""
import copy
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from .ordered_prefix import ordered_bins
from .principled_runtime import Models as OriginalModels, evaluation, tensor_hash


def assert_independent(semantic, temporal):
    def storage(module):
        return {v.untyped_storage().data_ptr() for v in
                list(module.parameters()) + list(module.buffers()) if v.numel()}
    if storage(semantic) & storage(temporal):
        raise ValueError('Semantic and temporal parameters/buffers share storage')


class DualEncoder(nn.Module):
    def __init__(self, semantic):
        super().__init__()
        self.semantic = semantic
        self.temporal = copy.deepcopy(semantic)
        # These modules are intentionally absent from the temporal forward path.
        for name in ('pool_attn', 'output_norm', 'output', 'projection_head'):
            getattr(self.temporal, name).requires_grad_(False)
        self.temporal.query.requires_grad_(False)
        assert_independent(self.semantic, self.temporal)

    def forward(self, signals, *, subjects, functional=False, segments_length):
        semantic = F.normalize(self.semantic(signals, subjects=subjects,
            functional=functional, segments_length=segments_length).float(), dim=-1)
        encoder = self.temporal
        x = encoder.project(signals.transpose(1, 2)).transpose(1, 2)
        x = encoder.subject_layer(x, subjects)
        x = encoder.frontend(x).transpose(1, 2)
        mask = encoder._downsample_mask(segments_length, input_len=signals.shape[-1],
            output_len=x.shape[1], stride=encoder.frontend[0].stride[0], device=x.device)
        for layer in encoder.layers:
            x = layer(x, key_padding_mask=mask)
        temporal = ordered_bins(x, mask).flatten(1).float()
        return torch.cat([semantic, temporal], dim=-1)


class Models(OriginalModels):
    def __init__(self, family, seed, root, vocabulary, device):
        if family != 'DUAL_CONTRASTIVE':
            raise ValueError('Only the registered dual-encoder contrastive arm')
        super().__init__('O768', seed, root, vocabulary, device)
        packed = self.encoder
        packed.capture.pre.remove()
        packed.capture.post.remove()
        self.encoder = DualEncoder(packed.encoder).to(device)
        self.family = family
        self.initial_temporal_encoder_sha256 = tensor_hash(self.encoder.temporal)
        if self.initial_temporal_encoder_sha256 != self.initial_encoder_sha256:
            raise ValueError('Temporal fresh initialization differs from reference')
        self.groups = {
            'conformer_semantic': [p for p in self.encoder.semantic.parameters() if p.requires_grad],
            'conformer_temporal': [p for p in self.encoder.temporal.parameters() if p.requires_grad],
            'bridge': list(self.bridge.parameters()), 'decoder': list(self.decoder.parameters()),
            'head': list(self.head.parameters()),
        }
        parameters = [p for group in self.groups.values() for p in group]
        if len(parameters) != len({id(p) for p in parameters}):
            raise ValueError('Optimizer parameter groups overlap')
        self.modules = [self.encoder, self.bridge, self.decoder, self.head]


def audit_training_routes(models, train, labels, out, manifest_identity):
    """Worker-start, training-only backward checks; no fitting or generation."""
    assert_independent(models.encoder.semantic, models.encoder.temporal)
    count = min(2, len(train))
    if count < 2:
        raise ValueError('Contrastive gradient audit requires two training rows')
    rows = [train[i] for i in range(count)]
    signals = torch.stack([r[0] for r in rows])
    ada = torch.stack([r[1] for r in rows]).to(models.device)
    lengths = [r[3] for r in rows]
    semantic = models.groups['conformer_semantic']
    temporal = models.groups['conformer_temporal']
    before = tensor_hash(models.encoder)
    from train_dataset_indicator import contrastive
    with evaluation(models.modules), torch.enable_grad():
        prediction = models.predict(signals, lengths)
        ada_loss = contrastive(prediction[:, :1536], ada, .07)
        ada_grads = torch.autograd.grad(ada_loss, semantic + temporal,
                                       retain_graph=True, allow_unused=True)
        logits, _ = models.logits(prediction, labels[:count])
        nll, denominators = models.nll(logits, labels[:count])
        ce = models.aggregate_nll(nll, denominators)
        ce_grads = torch.autograd.grad(ce, semantic + temporal, allow_unused=True)
    def norm(values):
        return math.sqrt(sum(float(g.detach().float().square().sum()) for g in values if g is not None))
    split = len(semantic)
    values = {
        'ADA_semantic_gradient_norm': norm(ada_grads[:split]),
        'ADA_temporal_gradient_norm': norm(ada_grads[split:]),
        'CE_semantic_gradient_norm': norm(ce_grads[:split]),
        'CE_temporal_gradient_norm': norm(ce_grads[split:]),
    }
    if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError('Nonfinite route-audit gradients')
    if values['ADA_temporal_gradient_norm'] != 0:
        raise ValueError('ADA loss reaches the temporal encoder')
    if any(values[k] <= 0 for k in values if k != 'ADA_temporal_gradient_norm'):
        raise ValueError('An intended encoder gradient route is absent')
    if tensor_hash(models.encoder) != before:
        raise ValueError('Gradient audit mutated fresh encoder weights or buffers')
    from train_principled import save
    save(out / f'gradient_route_audit_{os.environ.get("SLURM_JOB_ID", "local")}.json', {
        'status': 'PASSED', 'manifest_sha256': manifest_identity, 'training_rows': count,
        'scientific_optimizer_updates': 0, 'new_generations': 0,
        'parameters_and_normalization_buffers_independent': True,
        'fresh_semantic_encoder_sha256': models.initial_encoder_sha256,
        'fresh_temporal_encoder_sha256': models.initial_temporal_encoder_sha256,
        'encoder_state_unchanged': True, **values,
    })
