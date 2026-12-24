"""Matched 66k late-ramp training with the lexical T5 route and loss disabled."""

import inspect

from .ada8_t5seq12_temp16_20261205 import Models as FullModels, PRIMARY_END
from .final_varsity_routes import ROUTES
from .t5_scaling_runtime_20261207 import compile_function

PARENT_PRIMARY = 1.4838960193373398
RUN_ID = 't5-scaling-66842-boilerplate-cleandev1026-s84-late-ramp-cfg-no-lexical-t5-v1'


def without_t5_slots(prefix, padding):
    lo, hi = ROUTES['Contextual T5']
    hidden, mask = prefix.clone(), padding.clone()
    hidden[:, lo:hi] = 0
    mask[:, lo:hi] = True
    return hidden, mask


def suppress_t5_slots(_module, _args, output):
    return without_t5_slots(*output)


class Models(FullModels):
    def __init__(self, family, seed, root, vocabulary, device):
        super().__init__(family, seed, root, vocabulary, device)
        # Preserve the original parameter initialization and positional indices.
        # The secondary branch remains inert in forward, backward and optimizer steps.
        self.encoder.secondary.requires_grad_(False)
        self.bridge.secondary.requires_grad_(False)
        self.bridge.secondary_position.requires_grad_(False)
        self.bridge.secondary_null.requires_grad_(False)
        self.bridge.register_forward_hook(suppress_t5_slots)

    @staticmethod
    def semantic_losses(prediction, primary_targets, secondary_targets):
        from train_dataset_indicator import contrastive

        if secondary_targets is not None:
            raise ValueError('The lexical T5 ablation cannot consume secondary labels')
        primary = prediction[:, :PRIMARY_END]
        first = contrastive(primary, primary_targets.to(primary.device), .07)
        return first, first.new_zeros(())


def no_secondary_targets(_models, _rows, _positions, *, role='training'):
    return None


def prepare_training(models, train, manifest, out, identity):
    from .qwen8b_11k_runtime_20261130 import prepare_training as cache

    if (manifest['semantic_coefficients'] != {'primary': PARENT_PRIMARY, 'secondary': 0.0}
            or manifest['wandb']['run_id'] != RUN_ID or manifest['seed'] != 84):
        raise ValueError('Wrong no-T5 training registration')
    models.semantic_coefficients = dict(manifest['semantic_coefficients'])
    models.dual_training_phase = manifest['phase']
    return cache(models, train, manifest, out, identity)


def disable_t5(namespace):
    """Bind only the training and validation sites that used the T5 targets."""
    dev = namespace['calculate_dev_objective']
    source = inspect.getsource(dev)
    original = '    from .ada8_t5seq12_temp16_20261205 import targets_for_rows\n'
    if source.count(original) != 1:
        raise ValueError('Unexpected original development T5 target binding')
    scope = {**dev.__globals__, 'targets_for_rows': no_secondary_targets}
    dev = compile_function(source.replace(original, ''), scope, 'no-t5-validation1026')
    return {
        **namespace, 'Models': Models, 'prepare_training': prepare_training,
        'targets_for_rows': no_secondary_targets, 'calculate_dev_objective': dev,
    }
