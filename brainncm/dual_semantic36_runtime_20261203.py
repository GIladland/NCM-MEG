"""Fresh shared-MEG ADA/ADA or ADA/Qwen prediction with a 12+12+12 prefix.

The frozen text embeddings are supervised labels only.  Neither target cache
is accepted by the prediction, prefix or generation interface.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .future_o768_equal_12_20261125 import Models as EqualModels
from .ordered_prefix import ordered_bins
from .principled_runtime import evaluation, tensor_hash
from .soft_prefix import ADASoftPrefix


FAMILIES = {'ada_ada': 'DUAL_SEMANTIC36_ADA_ADA',
            'ada_qwen': 'DUAL_SEMANTIC36_ADA_QWEN'}
PREFIX = {'primary_semantic_tokens': 12, 'secondary_semantic_tokens': 12,
          'temporal_tokens': 12, 'total_tokens': 36, 'input_temporal_bins': 8,
          'prefix_length': 512, 'width': 384, 'temporal_hidden': 768,
          'temporal_mode': 'mixed'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


class SharedDualSemantic(nn.Module):
    """Keep the original semantic forward; branch independently at pooled192."""
    def __init__(self, packed, seed):
        super().__init__()
        if packed.mode != 'ordered':
            raise ValueError('Original ordered shared trunk required')
        self.encoder, self.capture, self.mode = packed.encoder, packed.capture, packed.mode
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21000 + seed)
            self.secondary = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 1536))

    def forward(self, signals, **kwargs):
        primary = F.normalize(self.encoder(signals, **kwargs).float(), dim=-1)
        sequence, pooled, mask = self.capture.take()
        if pooled.ndim != 3 or pooled.shape[1:] != (1, 192):
            raise ValueError('Original attention-pooled shared192 route changed')
        secondary = F.normalize(self.secondary(pooled[:, 0]).float(), dim=-1)
        temporal = ordered_bins(sequence, mask, bins=8).flatten(1).float()
        return torch.cat((primary, secondary, temporal), dim=-1)

    def primary_head_parameters(self):
        names = ('output_norm', 'output', 'projection_head')
        return [p for name in names for p in getattr(self.encoder, name).parameters()
                if p.requires_grad]

    def secondary_head_parameters(self):
        return [p for p in self.secondary.parameters() if p.requires_grad]

    def shared_trunk_parameters(self):
        excluded = {id(p) for p in self.primary_head_parameters()}
        return [p for p in self.encoder.parameters() if p.requires_grad and id(p) not in excluded]


class DualSemanticPrefix(nn.Module):
    def __init__(self, original, seed):
        super().__init__()
        self.ordered, self.width, self.prefix_len = True, 384, 512
        self.semantic, self.side, self.null_side = original.semantic, original.side, original.null_side
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(14000 + seed)
            self.secondary = ADASoftPrefix(prefix_tokens=12, vq_dim=384, prefix_len=512)

    def forward(self, prediction, *, force_null=False, dropout_mask=None):
        if prediction.ndim != 2 or prediction.shape[1] != 4608:
            raise ValueError('Expected MEG-predicted ADA1536+secondary1536+eight temporal192 bins')
        if dropout_mask is not None and (dropout_mask.shape != (len(prediction),)
                                         or dropout_mask.dtype != torch.bool):
            raise ValueError('Invalid full-condition row dropout mask')
        first, _ = self.semantic(prediction[:, :1536], force_null=force_null, dropout_mask=dropout_mask)
        second, _ = self.secondary(prediction[:, 1536:3072], force_null=force_null, dropout_mask=dropout_mask)
        side = self.side(prediction[:, 3072:]).reshape(-1, 12, 384)
        null = self.null_side.expand(len(prediction), -1, -1).to(side.dtype)
        if force_null:
            side = null
        elif dropout_mask is not None:
            side = torch.where(dropout_mask[:, None, None], null, side)
        active = torch.cat((first[:, :12], second[:, :12], side), dim=1)
        prefix = F.pad(active, (0, 0, 0, 512 - 36))
        mask = (torch.arange(512, device=prediction.device)[None] >= 36).expand(len(prediction), -1)
        return prefix, mask


class Models(EqualModels):
    def __init__(self, family, seed, root, vocabulary, device):
        if family not in FAMILIES.values():
            raise ValueError('Wrong dual-semantic family')
        super().__init__('O768_EQUAL12_CC05_NOAUX', seed, root, vocabulary, device)
        self.family = family
        self.arm = next(key for key, value in FAMILIES.items() if value == family)
        self.encoder = SharedDualSemantic(self.encoder, seed).to(device)
        self.bridge = DualSemanticPrefix(self.bridge, seed).to(device)
        self.groups = {'conformer': list(self.encoder.parameters()),
                       'bridge': list(self.bridge.parameters()), 'decoder': list(self.decoder.parameters())}
        ids = [id(p) for params in self.groups.values() for p in params]
        if len(ids) != len(set(ids)):
            raise ValueError('Dual-semantic trainable groups overlap')
        self.modules = [self.encoder, self.bridge, self.decoder]
        self.initial_secondary_head_sha256 = tensor_hash(self.encoder.secondary)
        self.dual_training_phase = None
        self.secondary_target_caches = {}

    @staticmethod
    def semantic_predictions(prediction):
        if prediction.ndim != 2 or prediction.shape[1] != 4608:
            raise ValueError('Wrong dual-semantic prediction shape')
        return prediction[:, :1536], prediction[:, 1536:3072]

    def semantic_outputs(self, signals, lengths):
        return self.semantic_predictions(self.predict(signals, lengths))

    @staticmethod
    def semantic_losses(prediction, primary_targets, secondary_targets):
        from train_dataset_indicator import contrastive
        primary, secondary = Models.semantic_predictions(prediction)
        return (contrastive(primary, primary_targets.to(primary.device), .07),
                contrastive(secondary, secondary_targets.to(secondary.device), .07))


def _row_ids(path):
    path = Path(path)
    if path.suffix == '.npy':
        value = np.load(path, allow_pickle=False).tolist()
    else:
        value = json.loads(path.read_text())
        if isinstance(value, dict):
            value = value['row_ids']
    if not isinstance(value, list) or not value or any(not isinstance(v, (str, int)) for v in value):
        raise ValueError('Invalid original semantic-target row identity inventory')
    identities = [str(v) for v in value]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate semantic-target row identity')
    return identities


def load_target_cache(descriptor):
    """Read only a hash-bound role and join it to original row identities."""
    required = ('path', 'sha256', 'row_ids_path', 'row_ids_sha256',
                'base_row_ids_path', 'base_row_ids_sha256')
    if any(key not in descriptor for key in required):
        raise ValueError('Incomplete semantic-target cache/row lineage')
    for path_key, digest_key in [('path', 'sha256'), ('row_ids_path', 'row_ids_sha256'),
                                  ('base_row_ids_path', 'base_row_ids_sha256')]:
        if sha(descriptor[path_key]) != descriptor[digest_key]:
            raise ValueError('Semantic-target payload or identity digest changed: ' + path_key)
    ids, original = _row_ids(descriptor['row_ids_path']), _row_ids(descriptor['base_row_ids_path'])
    array = np.load(descriptor['path'], mmap_mode='r', allow_pickle=False)
    if array.shape != (len(ids), 1536) or not np.isfinite(array).all() or set(ids) != set(original):
        raise ValueError('Incomplete/nonfinite or foreign semantic-target rows')
    positions = {identity: i for i, identity in enumerate(ids)}
    mapping = np.asarray([positions[identity] for identity in original], dtype=np.int64)
    return array, mapping


def configure_training(models, train, manifest):
    """Bind static calibrated coefficients and training-only secondary labels."""
    if manifest['dual_semantic_arm'] != models.arm or manifest['family'] != models.family:
        raise ValueError('Dual-semantic arm changed')
    if manifest['dual_semantic_prefix'] != PREFIX:
        raise ValueError('Dual-semantic prefix allocation changed')
    coefficients = manifest['semantic_coefficients']
    if set(coefficients) != {'primary', 'secondary'} or any(
            not math.isfinite(float(v)) or float(v) <= 0 for v in coefficients.values()):
        raise ValueError('Both semantic coefficients must be finite and positive')
    calibration = manifest['semantic_calibration']
    if sha(calibration['path']) != calibration['sha256']:
        raise ValueError('Semantic calibration receipt changed')
    receipt = json.loads(Path(calibration['path']).read_text())
    # A campaign receipt may wrap both arms; do not infer coefficients.
    arm_receipt = receipt.get('arms', {}).get(models.arm, receipt)
    if arm_receipt.get('coefficients') != coefficients:
        raise ValueError('Registered semantic coefficients differ from completed calibration')
    models.semantic_coefficients = {k: float(v) for k, v in coefficients.items()}
    models.dual_training_phase = manifest['phase']
    targets = manifest['semantic_targets']
    if targets.get('role') != 'labels_only':
        raise ValueError('Semantic-target boundary missing')
    models.secondary_target_caches = {'training': load_target_cache(targets['training'])}
    if manifest['phase'] == 'full':
        models.secondary_target_caches['development'] = load_target_cache(targets['development'])
    if len(train.indices) and (min(train.indices) < 0 or max(train.indices) >= len(models.secondary_target_caches['training'][1])):
        raise ValueError('Training subset is outside original semantic-target identity inventory')


def targets_for_rows(models, rows, positions, *, role='training'):
    array, mapping = models.secondary_target_caches[role]
    positions = positions.detach().cpu().numpy() if torch.is_tensor(positions) else np.asarray(positions)
    original_indices = np.asarray(rows.indices, dtype=np.int64)[positions]
    if (original_indices < 0).any() or (original_indices >= len(mapping)).any():
        raise ValueError('Target lookup left original registered row inventory')
    values = np.asarray(array[mapping[original_indices]], dtype=np.float32).copy()
    return torch.from_numpy(values).to(models.device)


def prepare_training(models, train, manifest, out, identity):
    from .qwen8b_11k_runtime_20261130 import prepare_training as prepare_original
    configure_training(models, train, manifest)
    return prepare_original(models, train, manifest, out, identity)


def secondary_route_shuffled_values(prediction, donor_map):
    """Registered same-recording donors alter only the secondary MEG prediction."""
    if prediction.ndim != 2 or prediction.shape[1] != 4608:
        raise ValueError('Expected dual-semantic predicted representations')
    donors = torch.as_tensor(donor_map, device=prediction.device, dtype=torch.long)
    if donors.shape != (len(prediction),) or sorted(donors.cpu().tolist()) != list(range(len(prediction))):
        raise ValueError('Secondary route donors must be the complete registered permutation')
    changed = prediction.clone()
    changed[:, 1536:3072] = prediction[donors, 1536:3072]
    return changed


def calibrate_semantic_weights(models, signals, lengths, primary_targets, secondary_targets, baseline_weight=2.0):
    """Equal branch norms, then match their actual joint shared-trunk gradient.

    The fixed training32 probe uses original ordered microbatches8 in eval mode.
    No optimizer update, normalization mutation or RNG advance is permitted.
    """
    if len(signals) != 32 or len(primary_targets) != 32 or len(secondary_targets) != 32 or baseline_weight != 2.0:
        raise ValueError('Original fixed training32 calibration and ADA2 budget required')
    shared = models.encoder.shared_trunk_parameters()
    if not shared:
        raise ValueError('Missing shared-trunk calibration parameters')
    def rng_digest():
        value = (random.getstate(), np.random.get_state(), bytes(torch.get_rng_state().tolist()),
                 [bytes(state.cpu().tolist()) for state in torch.cuda.get_rng_state_all()])
        return hashlib.sha256(pickle.dumps(value)).hexdigest()
    before, before_rng = tensor_hash(models.encoder), rng_digest()
    with evaluation(models.modules), torch.enable_grad():
        first_value, second_value = 0., 0.
        for start in range(0, 32, 8):
            prediction = models.predict(signals[start:start + 8], lengths[start:start + 8])
            first, second = models.semantic_losses(prediction, primary_targets[start:start + 8], secondary_targets[start:start + 8])
            first_loss, second_loss = first / 4, second / 4
            first_value += float(first_loss.detach())
            second_value += float(second_loss.detach())
            first_grad = torch.autograd.grad(first_loss, shared, retain_graph=True, allow_unused=True)
            second_grad = torch.autograd.grad(second_loss, shared, allow_unused=True)
            # Accumulate detached gradients, releasing each microbatch graph.
            # This is the same mean objective without retaining four graphs.
            if start == 0:
                first_accum, second_accum = [None] * len(shared), [None] * len(shared)
            for accumulator, gradients in [(first_accum, first_grad), (second_accum, second_grad)]:
                for index, gradient in enumerate(gradients):
                    if gradient is not None:
                        if accumulator[index] is None:
                            accumulator[index] = gradient.detach().clone()
                        else:
                            accumulator[index].add_(gradient.detach())
        first, second = first_accum, second_accum
        square = lambda gradients: sum(float(g.detach().double().square().sum()) for g in gradients if g is not None)
        first_norm, second_norm = math.sqrt(square(first)), math.sqrt(square(second))
        dot = sum(float((a.detach().double() * b.detach().double()).sum())
                  for a, b in zip(first, second) if a is not None and b is not None)
        if min(first_norm, second_norm) <= 0 or not all(math.isfinite(v) for v in [first_norm, second_norm, dot]):
            raise ValueError('Finite nonzero semantic shared-trunk gradients required')
        ratio = first_norm / second_norm
        joint_before = math.sqrt(max(0., first_norm ** 2 + ratio ** 2 * second_norm ** 2 + 2 * ratio * dot))
        if joint_before <= 0 or not math.isfinite(joint_before):
            raise ValueError('Semantic gradients cancel; calibration cannot match baseline')
        cancellation_ratio = joint_before / (2 * first_norm)
        if cancellation_ratio < .1:
            raise ValueError('Predeclared semantic near-cancellation ratio below0.1')
        scale = baseline_weight * first_norm / joint_before
        coefficients = {'primary': scale, 'secondary': scale * ratio}
        joint_after = scale * joint_before
    if tensor_hash(models.encoder) != before:
        raise ValueError('Calibration mutated model or normalization state')
    if rng_digest() != before_rng:
        raise ValueError('Calibration advanced training RNG')
    return {'coefficients': coefficients, 'rows': 32, 'microbatch_size': 8,
            'mode': 'eval', 'temperature': .07, 'baseline_weight': baseline_weight,
            'primary_raw_loss': first_value, 'secondary_raw_loss': second_value,
            'primary_raw_shared_trunk_gradient_norm': first_norm,
            'secondary_raw_shared_trunk_gradient_norm': second_norm,
            'raw_shared_trunk_gradient_cosine': dot / (first_norm * second_norm),
            'equalized_joint_to_sum_norm_ratio': cancellation_ratio,
            'near_cancellation_minimum_ratio': .1,
            'weighted_primary_shared_trunk_gradient_norm': scale * first_norm,
            'weighted_secondary_shared_trunk_gradient_norm': scale * ratio * second_norm,
            'baseline_ADA2_shared_trunk_gradient_norm': baseline_weight * first_norm,
            'joint_weighted_shared_trunk_gradient_norm': joint_after,
            'equal_head_shared_trunk_gradient_norms': math.isclose(scale * first_norm, scale * ratio * second_norm, rel_tol=1e-10),
            'joint_shared_trunk_gradient_matches_baseline': math.isclose(joint_after, baseline_weight * first_norm, rel_tol=1e-10),
            'encoder_state_unchanged': True, 'training_RNG_unchanged': True,
            'scientific_optimizer_updates': 0, 'new_generations': 0}


def verify_prefix_route(models, signals, lengths, *, reference):
    """Read-only proof that preserved primary/temporal paths and all36 slots work."""
    if (models.family not in FAMILIES.values() or models.head is not None or models.t5
            or tensor_hash(models.encoder.encoder) != tensor_hash(reference.encoder.encoder)
            or tensor_hash(models.bridge.semantic) != tensor_hash(reference.bridge.semantic)
            or tensor_hash(models.bridge.side) != tensor_hash(reference.bridge.side)
            or tensor_hash(models.decoder) != tensor_hash(reference.decoder)
            or tensor_hash(models.vq) != tensor_hash(reference.vq)):
        raise ValueError('Original fresh12+12 preserved module identity differs')
    with evaluation([*models.modules, *reference.modules]):
        prediction = models.predict(signals, lengths)
        baseline_prediction = reference.predict(signals, lengths)
        if not torch.equal(torch.cat((prediction[:, :1536], prediction[:, 3072:]), 1), baseline_prediction):
            raise ValueError('Preserved original semantic or ordered temporal prediction differs')
        prefix, mask = models.bridge(prediction)
        baseline, _ = reference.bridge(baseline_prediction)
        expected = (torch.arange(512, device=prediction.device)[None] >= 36).expand(len(signals), -1)
        if (prefix.shape != (len(signals), 512, 384) or not torch.equal(mask, expected)
                or torch.count_nonzero(prefix[:, 36:])
                or not torch.equal(prefix[:, :12], baseline[:, :12])
                or not torch.equal(prefix[:, 24:36], baseline[:, 12:24])):
            raise ValueError('Preserved prefix routes or36 active positions differ')
        for start, stop, slot_start, slot_stop in [(0, 1536, 0, 12), (1536, 3072, 12, 24), (3072, 4608, 24, 36)]:
            altered = prediction.clone()
            altered[:, start:stop] = altered[:, start:stop].flip(1)
            changed, changed_mask = models.bridge(altered)
            if (not torch.equal(changed_mask, expected) or torch.equal(changed[:, slot_start:slot_stop], prefix[:, slot_start:slot_stop])
                    or not torch.equal(changed[:, :slot_start], prefix[:, :slot_start])
                    or not torch.equal(changed[:, slot_stop:], prefix[:, slot_stop:])):
                raise ValueError('Dual-semantic prefix branch routing differs')
        null, null_mask = models.bridge(prediction, force_null=True)
        altered_null, _ = models.bridge(torch.randn_like(prediction), force_null=True)
        dropped, dropped_mask = models.bridge(prediction, dropout_mask=torch.ones(len(prediction), device=prediction.device, dtype=torch.bool))
        if not torch.equal(null, altered_null) or not torch.equal(null, dropped) or not torch.equal(null_mask, dropped_mask):
            raise ValueError('Complete-condition null/dropout boundary differs')
    return {'prefix_shape': [len(signals), 512, 384], 'active_tokens': 36,
            'original_primary12_and_temporal12_exact': True, 'eight_ordered_masked_means_exact': True,
            'three_prefix_routes_isolated': True, 'null_equals_complete_condition_dropout': True,
            'secondary_head_sha256': models.initial_secondary_head_sha256,
            'trainable_parameter_counts': {key: sum(p.numel() for p in ps if p.requires_grad) for key, ps in models.groups.items()}}
