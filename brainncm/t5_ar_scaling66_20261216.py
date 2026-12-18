"""Autoregressive T5 on the shared seed-84, 36-slot MEG recipe."""
from .balanced16_40_training_source_20261203 import replace_once
from .clean_development1026_20261211 import production_source

FAMILY = 'T5_AR_ADA8_T5SEQ12_TEMP16'
EPOCH_UPDATES = 8356
EPOCHS = 50
END = EPOCH_UPDATES * EPOCHS


def training_source(*, proof=False):
    source = production_source(1026)
    changes = [
        ('COMPLETED_FIXED40', 'COMPLETED_FIXED50'),
        ("                    for key,value in models.corruption_telemetry.items():components[key]+=weight*value\n", ''),
        ("            loss_record['conditioning_code_corruption']=m['conditioning_code_corruption']\n", ''),
        ('all200_code_positions', 'nonpadding_T5_text_tokens'),
        ('Clean VQ IDs at all9levels; p05 conditioning corruption only', 'T5 text token IDs with padding ignored'),
        ('all200_code_position_mean', 'nonpadding_token_mean'),
        ("'NCM_level_positions':LEVELS,", "'NCM_level_positions':None,"),
        ('all-control nine-level code-loss reload', 'all-control text-token loss reload'),
        ("'all_control_code_CE':loss_after", "'all_control_token_CE':loss_after"),
    ]
    for before, after in changes:
        if before in {'all200_code_positions', 'all200_code_position_mean'}:
            if before not in source:
                raise ValueError('Missing loss provenance: ' + before)
            source = source.replace(before, after)
        else:
            source = replace_once(source, before, after)
    # The inherited trainer already selects text-token NLL with models.t5.
    # Keep the internal CE key expected by loss_dynamics_v2.
    assert "run.define_metric('validation1026/*',step_metric='epoch')" in source
    assert "horizon=int(m['optimizer']['cosine_horizon']) if full else total" in source
    if proof:
        from proof_ada8_t5seq12_temp16_20261205 import technical_source
        source = technical_source(source.replace('1026', '278').replace('COMPLETED_FIXED50', 'COMPLETED_FIXED40'))
        source = replace_once(source, '    import wandb', '    wandb=types.SimpleNamespace(init=lambda **kwargs:NullRun())')
        source = source.replace('validation278', 'validation32').replace('loss278', 'loss32')
    compile(source, '<t5-ar-66k-production>', 'exec')
    return source


def model_class():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from .ada8_t5seq12_temp16_20261205 import SharedADASequence, SequencePrefix, Models as NCM
    from .principled_runtime import Models as BaseModels, tensor_hash

    class T5Prefix(nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.native = SequencePrefix(None, seed)

        def forward(self, prediction, *, force_null=False, dropout_mask=None):
            values, masks = self.native(prediction, force_null=force_null, dropout_mask=dropout_mask)
            return F.pad(values[:, :36], (0, 128)), masks[:, :36]

    class Models(BaseModels):
        semantic_predictions = staticmethod(NCM.semantic_predictions)
        semantic_losses = staticmethod(NCM.semantic_losses)

        def __init__(self, family, seed, root, vocabulary, device):
            if family != FAMILY:
                raise ValueError('Wrong matched autoregressive T5 family')
            super().__init__('T5O768', seed, root, vocabulary, device)
            self.family = family
            self.recipe_seed = int(seed)
            self.arm = 'ada_t5'
            self.encoder = SharedADASequence(self.encoder, seed).to(device)
            self.bridge = T5Prefix(seed).to(device)
            self.head = None
            self.modules = [self.encoder, self.bridge, self.decoder]
            self.groups = dict(zip(('conformer', 'bridge', 'decoder'),
                                   (list(module.parameters()) for module in self.modules)))
            parameters = [id(p) for group in self.groups.values() for p in group]
            if len(parameters) != len(set(parameters)) or self.decoder.config.d_model != 512:
                raise ValueError('T5 width or optimizer group identity changed')
            self.initial_secondary_head_sha256 = tensor_hash(self.encoder.secondary)

    return Models


def namespace(*, proof=False):
    import inspect
    from .ada8_t5seq12_temp16_20261205 import FAMILY as NCM_FAMILY, prepare_training
    from .clean_development1026_20261211 import namespace as shared_namespace
    from .resume_loader_rng_20261210 import loader_factory
    from .t5_scaling_runtime_20261207 import compile_function, composed_function

    n = shared_namespace(1026)
    n['Models'] = model_class()
    n['DataLoader'] = loader_factory(n['DataLoader'], False)
    n['prepare_training'] = lambda models, train, m, out, identity: prepare_training(
        models, train, {**m, 'family': NCM_FAMILY}, out, identity)
    n['calculate_dev_objective'] = composed_function(
        n['calculate_dev_objective'],
        [('code_CE_', 'token_CE_'), ('code_ce', 'token_ce'),
         ('all200_code_positions', 'nonpadding_T5_text_tokens'),
         ('all200 code position mean; all9levels', 'nonpadding text token mean'),
         ('code_reduction', 'token_reduction'), *([('1026', '32')] if proof else [])],
        'ar-t5-scaling-dev-objective')
    n['calculate_secondary_route_diagnostic'] = composed_function(
        n['calculate_secondary_route_diagnostic'],
        [('code CE', 'token CE'), ("'NCM_level_positions': LEVELS", "'NCM_level_positions': None"),
         ('all200_code_positions', 'nonpadding_T5_text_tokens'),
         ('all200_code_position_mean', 'nonpadding_token_mean')],
        'ar-t5-scaling-route-diagnostic')
    if proof:
        from proof_ada8_t5seq12_temp16_20261205 import NullRun
        import types
        telemetry = n['telemetry_row']
        legacy = telemetry.__globals__['legacy_telemetry']
        legacy = composed_function(legacy, [('1026', '32')], 'ar-t5-proof-legacy-telemetry')
        n['telemetry_row'] = compile_function(inspect.getsource(telemetry).replace('1026', '32'),
                                             {**telemetry.__globals__, 'legacy_telemetry': legacy},
                                             'ar-t5-proof-telemetry')
        n.update(types=types, NullRun=NullRun)
    return n
