"""Matched interventions for the canonical (native-training) 66k T5-NCM recipe."""

import functools
import inspect

import torch

from .ada8_t5seq12_temp16_20261205 import Models as FullModels, load_target_cache
from .t5_scaling_runtime_20261207 import compile_function


ARMS = {
    'no-t5-family': ((8, 20), False, True),
    'no-ada-family': ((0, 8), True, False),
    'no-temporal-family': ((20, 36), False, False),
    'no-ada-loss': (None, True, False),
    'no-t5-loss': (None, False, True),
}
COEFFICIENTS = {'primary': 1.4838960193373398, 'secondary': 0.8755527502646543}


def coefficients(arm):
    _, no_ada, no_t5 = ARMS[arm]
    return {'primary': 0.0 if no_ada else COEFFICIENTS['primary'],
            'secondary': 0.0 if no_t5 else COEFFICIENTS['secondary']}


def hide_slots(prefix, mask, slots):
    if slots is None:
        return prefix, mask
    lo, hi = slots
    masked_prefix, masked_padding = prefix.clone(), mask.clone()
    masked_prefix[:, lo:hi] = 0
    masked_padding[:, lo:hi] = True
    return masked_prefix, masked_padding


def model_class(arm):
    slots, no_ada, no_t5 = ARMS[arm]

    class AblatedModels(FullModels):
        def __init__(self, family, seed, root, vocabulary, device):
            super().__init__(family, seed, root, vocabulary, device)
            if slots == (0, 8):
                self.bridge.semantic.requires_grad_(False)
                for parameter in self.encoder.primary_head_parameters():
                    parameter.requires_grad_(False)
            elif slots == (8, 20):
                self.encoder.secondary.requires_grad_(False)
                self.bridge.secondary.requires_grad_(False)
                self.bridge.secondary_position.requires_grad_(False)
                self.bridge.secondary_null.requires_grad_(False)
            elif slots == (20, 36):
                self.bridge.side.requires_grad_(False)
                self.bridge.null_side.requires_grad_(False)
            if slots is not None:
                self.bridge.register_forward_hook(lambda _module, _args, output: hide_slots(*output, slots))

        @staticmethod
        def semantic_losses(prediction, primary_targets, secondary_targets):
            from train_dataset_indicator import contrastive

            primary, secondary = FullModels.semantic_predictions(prediction)
            zero = prediction.new_zeros(())
            first = zero if no_ada else contrastive(primary, primary_targets.to(primary.device), .07)
            if no_t5:
                if secondary_targets is not None:
                    raise ValueError('A disabled T5 loss cannot consume T5 labels')
                return first, zero
            if secondary_targets.shape != secondary.shape:
                raise ValueError('Expected all twelve ordered T5 supervision slots')
            targets = secondary_targets.to(secondary.device)
            second = torch.stack([contrastive(secondary[:, i], targets[:, i], .07)
                                  for i in range(secondary.shape[1])]).mean()
            return first, second

    return AblatedModels


def prepare_training(models, train, manifest, out, identity, *, arm):
    from .qwen8b_11k_runtime_20261130 import prepare_training as cache

    if manifest['ablation_arm'] != arm or manifest['semantic_coefficients'] != coefficients(arm):
        raise ValueError('Ablation training coefficients changed')
    models.semantic_coefficients = coefficients(arm)
    models.dual_training_phase = manifest['phase']
    if not ARMS[arm][2]:
        roles = ('training', 'development') if manifest['phase'] == 'full' else ('training',)
        models.secondary_target_caches = {role: load_target_cache(manifest['semantic_targets'][role]) for role in roles}
    return cache(models, train, manifest, out, identity)


def no_secondary_targets(_models, _rows, _positions, *, role='training'):
    return None


def ablated_namespace(namespace, arm):
    bound = {**namespace, 'Models': model_class(arm),
             'prepare_training': functools.partial(prepare_training, arm=arm)}
    if ARMS[arm][2]:
        dev = namespace['calculate_dev_objective']
        source = inspect.getsource(dev)
        target_import = '    from .ada8_t5seq12_temp16_20261205 import targets_for_rows\n'
        if source.count(target_import) != 1:
            raise ValueError('Unexpected development T5 target binding')
        scope = {**dev.__globals__, 'targets_for_rows': no_secondary_targets}
        bound.update(targets_for_rows=no_secondary_targets,
                     calculate_dev_objective=compile_function(
                         source.replace(target_import, ''), scope, 'canonical-66k-development-no-t5-targets'))
    return bound
