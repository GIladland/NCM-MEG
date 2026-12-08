"""MEG-only 8 ADA / 12 contextual-T5 / 16 temporal candidate.

T5 supervision preserves relative token order, not audio-time alignment.
This module does not register, admit or launch scientific training.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .future_o768_equal_12_20261125 import Models as EqualModels
from .ordered_prefix import ordered_bins
from .soft_prefix import ADASoftPrefix
from .ada_t5_sequence36_20261204 import SequencePrefix as OriginalSequencePrefix
from .dual_semantic36_runtime_20261203 import (
    _row_ids, sha, calibrate_semantic_weights,
)

FAMILY = 'ADA8_T5SEQ12_TEMP16_CC05_NOAUX'
FAMILIES = {'ada_t5': FAMILY}
TOKENS, T5_WIDTH = 12, 512
PRIMARY_END = 1536
SECONDARY_END = PRIMARY_END + TOKENS * T5_WIDTH
PREDICTION_WIDTH = SECONDARY_END + 8 * 192
TEACHER = {'repo': 'google-t5/t5-small',
           'revision': 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4'}
PREFIX = {'primary_semantic_tokens': 8, 'secondary_semantic_tokens': 12,
          'temporal_tokens': 16, 'total_tokens': 36,
          'input_temporal_bins': 8, 'secondary_input_bins': 12,
          'secondary_target_width': 512, 'prefix_length': 512, 'width': 384,
          'secondary_alignment': 'relative_token_progress_not_audio_time'}


def token_sequence_targets(hidden, attention_mask, special_tokens_mask):
    """Exclude padding/specials, average consecutive contextual tokens, L2/slot.

    Twelve relative-progress intervals use the same floor/ceil convention as
    ordered_bins. Short sentences consequently repeat/overlap intervals; no
    target-length mask is passed to the MEG predictor or generator.
    """
    if (hidden.ndim != 3 or hidden.shape[-1] != T5_WIDTH
            or attention_mask.shape != hidden.shape[:2]
            or special_tokens_mask.shape != hidden.shape[:2]):
        raise ValueError('Expected contextual T5-small states and aligned masks')
    if not torch.isfinite(hidden).all():
        raise ValueError('Nonfinite teacher states')
    keep = attention_mask.bool() & ~special_tokens_mask.bool()
    targets = []
    for row, selected in zip(hidden, keep):
        values = row[selected].float()
        if len(values) == 0:
            raise ValueError('Empty non-special teacher sequence; preserve failed row')
        n = len(values)
        bins = torch.stack([values[(i*n)//TOKENS:
            max((i*n)//TOKENS + 1, ((i+1)*n + TOKENS-1)//TOKENS)].mean(0)
            for i in range(TOKENS)])
        if (bins.norm(dim=-1) < 1e-8).any():
            raise ValueError('Degenerate teacher slot')
        targets.append(F.normalize(bins, dim=-1))
    return torch.stack(targets)


class SharedADASequence(nn.Module):
    def __init__(self, packed, seed):
        super().__init__()
        if packed.mode != 'ordered':
            raise ValueError('Expected original ordered shared trunk')
        self.encoder, self.capture, self.mode = packed.encoder, packed.capture, packed.mode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21000 + seed)
            self.secondary = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, T5_WIDTH))

    def forward(self, signals, **kwargs):
        primary = F.normalize(self.encoder(signals, **kwargs).float(), dim=-1)
        sequence, _pooled, mask = self.capture.take()
        local = ordered_bins(sequence, mask, bins=TOKENS)
        secondary = F.normalize(self.secondary(local).float(), dim=-1)
        temporal = ordered_bins(sequence, mask, bins=8).flatten(1).float()
        return torch.cat((primary, secondary.flatten(1), temporal), dim=1)

    def primary_head_parameters(self):
        return [p for name in ('output_norm', 'output', 'projection_head')
                for p in getattr(self.encoder, name).parameters() if p.requires_grad]

    def secondary_head_parameters(self):
        return [p for p in self.secondary.parameters() if p.requires_grad]

    def shared_trunk_parameters(self):
        excluded = {id(p) for p in self.primary_head_parameters()}
        return [p for p in self.encoder.parameters() if p.requires_grad and id(p) not in excluded]


class SequencePrefix(nn.Module):
    """One shared adapter per predicted T5 slot; no sentence-vector pooling."""
    def __init__(self, original, seed):
        super().__init__()
        self.ordered, self.width, self.prefix_len = True, 384, 512
        # Same seeded branch construction conventions, new output allocation.
        # Never truncate an old12-slot bridge or load fitted predecessor weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12000 + seed)
            self.semantic = ADASoftPrefix(prefix_tokens=8, vq_dim=384, prefix_len=512)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13000 + seed)
            self.side = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 768),
                                      nn.GELU(), nn.Linear(768, 16 * 384))
            self.null_side = nn.Parameter(torch.randn(1, 16, 384) * .02)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(14000 + seed)
            self.secondary = nn.Sequential(nn.LayerNorm(T5_WIDTH),
                                           nn.Linear(T5_WIDTH, 768), nn.GELU(),
                                           nn.Linear(768, 384))
            self.secondary_position = nn.Parameter(torch.randn(1, TOKENS, 384) * .02)
            self.secondary_null = nn.Parameter(torch.randn(1, TOKENS, 384) * .02)

    def forward(self, prediction, *, force_null=False, dropout_mask=None):
        if prediction.ndim != 2 or prediction.shape[1] != PREDICTION_WIDTH:
            raise ValueError('Expected MEG-predicted ADA1536 + T5(12x512) + temporal1536')
        if dropout_mask is not None and (dropout_mask.shape != (len(prediction),)
                or dropout_mask.dtype != torch.bool or dropout_mask.device != prediction.device):
            raise ValueError('Expected boolean full-condition row mask on prediction device')
        first, _ = self.semantic(prediction[:, :PRIMARY_END], force_null=force_null,
                                 dropout_mask=dropout_mask)
        sequence = prediction[:, PRIMARY_END:SECONDARY_END].reshape(-1, TOKENS, T5_WIDTH)
        second = self.secondary(F.normalize(sequence.float(), dim=-1)) + self.secondary_position
        side = self.side(prediction[:, SECONDARY_END:]).reshape(-1, 16, 384)
        null_second = self.secondary_null.expand(len(prediction), -1, -1).to(second.dtype)
        null_side = self.null_side.expand(len(prediction), -1, -1).to(side.dtype)
        if force_null:
            second, side = null_second, null_side
        elif dropout_mask is not None:
            second = torch.where(dropout_mask[:, None, None], null_second, second)
            side = torch.where(dropout_mask[:, None, None], null_side, side)
        prefix = F.pad(torch.cat((first[:, :8], second, side), dim=1), (0, 0, 0, 512-36))
        mask = (torch.arange(512, device=prediction.device)[None] >= 36).expand(len(prediction), -1)
        return prefix, mask


class Models(EqualModels):
    def __init__(self, family, seed, root, vocabulary, device):
        if family != FAMILY:
            raise ValueError('Wrong ADA/contextual-T5 family')
        super().__init__('O768_EQUAL12_CC05_NOAUX', seed, root, vocabulary, device)
        self.family = family
        self.recipe_seed = int(seed)
        self.arm = 'ada_t5'
        self.encoder = SharedADASequence(self.encoder, seed).to(device)
        self.bridge = SequencePrefix(self.bridge, seed).to(device)
        self.groups = {'conformer': list(self.encoder.parameters()),
                       'bridge': list(self.bridge.parameters()), 'decoder': list(self.decoder.parameters())}
        ids = [id(p) for group in self.groups.values() for p in group]
        if len(ids) != len(set(ids)) or self.head is not None or self.t5:
            raise ValueError('Overlapping groups or wrong generation architecture')
        self.modules = [self.encoder, self.bridge, self.decoder]
        from .principled_runtime import tensor_hash
        self.initial_secondary_head_sha256 = tensor_hash(self.encoder.secondary)

    @staticmethod
    def semantic_predictions(prediction):
        if prediction.ndim != 2 or prediction.shape[1] != PREDICTION_WIDTH:
            raise ValueError('Wrong predicted sequence shape')
        return prediction[:, :PRIMARY_END], prediction[:, PRIMARY_END:SECONDARY_END].reshape(-1, TOKENS, T5_WIDTH)

    @staticmethod
    def semantic_losses(prediction, primary_targets, secondary_targets):
        from train_dataset_indicator import contrastive
        primary, secondary = Models.semantic_predictions(prediction)
        if secondary_targets.shape != secondary.shape:
            raise ValueError('Expected all twelve ordered T5 supervision slots')
        first = contrastive(primary, primary_targets.to(primary.device), .07)
        target = secondary_targets.to(secondary.device)
        second = torch.stack([contrastive(secondary[:, i], target[:, i], .07)
                              for i in range(TOKENS)]).mean()
        return first, second


def load_target_cache(descriptor):
    for field, digest in [('path', 'sha256'), ('row_ids_path', 'row_ids_sha256'),
                          ('base_row_ids_path', 'base_row_ids_sha256')]:
        if sha(descriptor[field]) != descriptor[digest]:
            raise ValueError('T5 supervision payload/row identity changed: ' + field)
    ids, original = _row_ids(descriptor['row_ids_path']), _row_ids(descriptor['base_row_ids_path'])
    array = np.load(descriptor['path'], mmap_mode='r', allow_pickle=False)
    if (set(ids) != set(original) or array.shape != (len(ids), TOKENS, T5_WIDTH)
            or not np.isfinite(array).all()
            or not np.allclose(np.linalg.norm(array, axis=-1), 1., atol=1e-5)):
        raise ValueError('Invalid/incomplete contextual sequence targets')
    positions = {value: i for i, value in enumerate(ids)}
    return array, np.asarray([positions[value] for value in original], dtype=np.int64)


def targets_for_rows(models, rows, positions, *, role='training'):
    array, mapping = models.secondary_target_caches[role]
    if torch.is_tensor(positions):
        positions = positions.detach().cpu().numpy()
    indices = np.asarray(rows.indices, dtype=np.int64)[np.asarray(positions)]
    if (indices < 0).any() or (indices >= len(mapping)).any():
        raise ValueError('Foreign T5 target row')
    return torch.from_numpy(np.asarray(array[mapping[indices]], dtype=np.float32).copy()).to(models.device)


def prepare_training(models, train, manifest, out, identity):
    from .qwen8b_11k_runtime_20261130 import prepare_training as original_prepare
    if (manifest['family'] != FAMILY or manifest['dual_semantic_prefix'] != PREFIX
            or manifest['semantic_targets'].get('role') != 'labels_only'):
        raise ValueError('Unregistered sequence model/target contract')
    binding = manifest['semantic_calibration']
    if sha(binding['path']) != binding['sha256']:
        raise ValueError('Static calibration receipt changed')
    receipt = json.loads(Path(binding['path']).read_text())
    receipt = receipt.get('arms', {}).get('ada_t5', receipt)
    coefficients = manifest['semantic_coefficients']
    if receipt['coefficients'] != coefficients or any(
            not np.isfinite(v) or v <= 0 for v in coefficients.values()) or set(coefficients) != {'primary', 'secondary'}:
        raise ValueError('Unbound/invalid static semantic coefficients')
    for flag in ('equal_head_shared_trunk_gradient_norms',
                 'joint_shared_trunk_gradient_matches_baseline',
                 'encoder_state_unchanged', 'training_RNG_unchanged'):
        if receipt.get(flag) is not True:
            raise ValueError('Unproved training-only semantic gradient budget: ' + flag)
    if receipt.get('scientific_optimizer_updates') != 0 or receipt.get('rows') != 32:
        raise ValueError('Calibration must be unfitted original training32')
    models.semantic_coefficients = dict(coefficients)
    models.dual_training_phase = manifest['phase']
    models.secondary_target_caches = {'training': load_target_cache(manifest['semantic_targets']['training'])}
    if manifest['phase'] == 'full':
        models.secondary_target_caches['development'] = load_target_cache(manifest['semantic_targets']['development'])
    return original_prepare(models, train, manifest, out, identity)


def verify_prefix_route(models, signals, lengths, *, reference):
    from .principled_runtime import evaluation, tensor_hash
    if (models.family != FAMILY or models.head is not None or models.t5
            or tensor_hash(models.encoder.encoder) != tensor_hash(reference.encoder.encoder)
            or tensor_hash(models.decoder) != tensor_hash(reference.decoder)
            or tensor_hash(models.vq) != tensor_hash(reference.vq)):
        raise ValueError('Original primary/temporal/shared/generator identities changed')
    with evaluation([*models.modules, *reference.modules]):
        values = models.predict(signals, lengths)
        baseline_values = reference.predict(signals, lengths)
        if not torch.equal(torch.cat((values[:, :PRIMARY_END], values[:, SECONDARY_END:]), 1), baseline_values):
            raise ValueError('Original ADA/temporal MEG predictions differ')
        prefix, mask = models.bridge(values)
        original_bridge = OriginalSequencePrefix(reference.bridge, models.recipe_seed).to(models.device)
        original, _ = original_bridge(values)
        expected_bridge = SequencePrefix(reference.bridge, models.recipe_seed).to(models.device)
        expected, expected_mask = expected_bridge(values)
        if (prefix.shape != (len(signals), 512, 384) or not (~mask).sum(1).eq(36).all()
                or prefix[:, 36:].count_nonzero() or not torch.equal(mask, expected_mask)
                or not torch.equal(prefix, expected)
                or not torch.equal(prefix[:, 8:20], original[:, 12:24])):
            raise ValueError('Allocation8/12/16 or unchanged T5 route differs')
        # Both encoder heads are still the exact original unfitted construction.
        expected_heads = SharedADASequence(reference.encoder, models.recipe_seed).to(models.device)
        if tensor_hash(models.encoder.secondary) != tensor_hash(expected_heads.secondary):
            raise ValueError('Original twelve-slot contextual T5 predictor changed')
        for a, b, c, d in [(0, PRIMARY_END, 0, 8), (PRIMARY_END, SECONDARY_END, 8, 20),
                            (SECONDARY_END, PREDICTION_WIDTH, 20, 36)]:
            altered = values.clone(); altered[:, a:b] = altered[:, a:b].flip(1)
            changed, other_mask = models.bridge(altered)
            if (not torch.equal(mask, other_mask) or torch.equal(prefix[:, c:d], changed[:, c:d])
                    or not torch.equal(prefix[:, :c], changed[:, :c])
                    or not torch.equal(prefix[:, d:], changed[:, d:])):
                raise ValueError('Three MEG prediction routes are not isolated')
        null, _ = models.bridge(values, force_null=True)
        other, _ = models.bridge(torch.randn_like(values), force_null=True)
        dropped, _ = models.bridge(values, dropout_mask=torch.ones(len(values), dtype=torch.bool, device=values.device))
        if not torch.equal(null, other) or not torch.equal(null, dropped):
            raise ValueError('Full-condition null/dropout mismatch')
    return {'prefix_shape': [len(signals), 512, 384], 'active_tokens': 36,
            'allocation8_12_16_and_T5_route_exact': True,
            'eight_ordered_masked_means_exact': True, 'three_prefix_routes_isolated': True,
            'null_equals_complete_condition_dropout': True,
            'secondary_head_sha256': models.initial_secondary_head_sha256,
            'trainable_parameter_counts': {k: sum(p.numel() for p in ps if p.requires_grad) for k, ps in models.groups.items()}}


def secondary_route_shuffled_values(prediction, donor_map):
    if prediction.ndim != 2 or prediction.shape[1] != PREDICTION_WIDTH:
        raise ValueError('Wrong sequence prediction shape')
    donors = torch.as_tensor(donor_map, device=prediction.device, dtype=torch.long)
    if donors.shape != (len(prediction),) or sorted(donors.cpu().tolist()) != list(range(len(prediction))):
        raise ValueError('Expected complete donor permutation')
    changed = prediction.clone()
    changed[:, PRIMARY_END:SECONDARY_END] = prediction[donors, PRIMARY_END:SECONDARY_END]
    return changed
