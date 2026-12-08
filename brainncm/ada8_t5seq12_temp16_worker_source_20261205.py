"""Additive two-teacher fixed40 trainer with loss_dynamics_v2 instrumentation.

The original instrument_main composition, p05 code conditioning, all nine clean
code-label losses and immutable every-epoch retention stay intact. Only this
new entry point installs two calibrated semantic losses.
"""
from .balanced16_40_training_source_20261203 import (
    training_main as balanced_main, replace_once, retain_model_checkpoint,
)


def training_main():
    source = balanced_main()
    changes = [
        ('calculate_dev_objective(prediction,val,held_loss,device)',
         'calculate_dev_objective(models,prediction,val,held_loss,device)'),
        ("if profile=='native':run.log(telemetry_row(r,state['epoch'],state['update']))",
         "if profile=='native':\n                    native_panel=r\n                    run.log(telemetry_row(r,state['epoch'],state['update']))"),
        ("held_loss=losses(val,prediction,val_labels,mean,mapping)",
         """held_loss=losses(val,prediction,val_labels,mean,mapping)
            route_diagnostic=calculate_secondary_route_diagnostic(models,prediction,val_labels,val,native_panel,held_loss,mapping['shuffled'])
            route_diagnostic.update(primary_panel_sha256=sha(out/f'validation278_native_epoch_{state["epoch"]:03d}.json'),checkpoint_path=str(out/f'model_epoch_{state["epoch"]:03d}.pt'),checkpoint_identity_sha256=sha(out/f'model_epoch_{state["epoch"]:03d}.identity.json'))
            save(out/f'secondary_route_shuffled_epoch_{state["epoch"]:03d}.json',route_diagnostic)
            route_scores=route_diagnostic['generated_panel']
            run.log({'epoch':state['epoch'],'secondary_route/f1_content':route_scores['strict_f1']['secondary_route_shuffled'],'secondary_route/f1_all_words':route_scores['secondary_metrics']['secondary_route_shuffled']['all_word_macro_f1'],'secondary_route/content_matched_minus_route_shuffled':route_scores['strict_f1']['matched']-route_scores['strict_f1']['secondary_route_shuffled'],'secondary_route/all_word_matched_minus_route_shuffled':route_scores['secondary_metrics']['matched']['all_word_macro_f1']-route_scores['secondary_metrics']['secondary_route_shuffled']['all_word_macro_f1']})"""),
        ("run.define_metric('validation_objective/*',step_metric='epoch')",
         "run.define_metric('validation_objective/*',step_metric='epoch');run.define_metric('secondary_route/*',step_metric='epoch')"),
        ("out/f'model_epoch_{epoch:03d}.pt']",
         "out/f'model_epoch_{epoch:03d}.pt',out/f'secondary_route_shuffled_epoch_{epoch:03d}.json']"),
        ('cont=contrastive(semantic,target,.07)',
         "secondary_target=targets_for_rows(models,train,positions[start:stop],role='training')\n                cont,secondary_cont=models.semantic_losses(prediction,target,secondary_target)"),
        ("loss=ce_weight*ce+weight*(2*cont+m['strict_weight']*strict)",
         "loss=ce_weight*ce+weight*(models.semantic_coefficients['primary']*cont+models.semantic_coefficients['secondary']*secondary_cont+m['strict_weight']*strict)"),
        ("('contrastive',cont),('strict_presence',strict)",
         "('contrastive',cont),('secondary_contrastive',secondary_cont),('strict_presence',strict)"),
        ("components.update(weighted_code_CE=components['code_CE'],weighted_cosine=3*components['cosine'],weighted_contrastive=2*components['contrastive'],weighted_strict_presence=m['strict_weight']*components['strict_presence'])",
         "components.update(weighted_code_CE=components['code_CE'],weighted_cosine=0*components['cosine'],weighted_contrastive=models.semantic_coefficients['primary']*components['contrastive'],weighted_secondary_contrastive=models.semantic_coefficients['secondary']*components['secondary_contrastive'],weighted_strict_presence=m['strict_weight']*components['strict_presence'])"),
        ("'optimizer_group_lrs':dict(zip(models.groups,[g['lr'] for g in optimizer.param_groups]))",
         "'semantic_coefficients':models.semantic_coefficients,'semantic_calibration':m['semantic_calibration'],'secondary_targets_role':'supervision_labels_only','optimizer_group_lrs':dict(zip(models.groups,[g['lr'] for g in optimizer.param_groups]))"),
        ("'model_state_sha256':current_model_identity,'mode':'eval','loss_mask':'all200_code_positions',",
         "'model_state_sha256':current_model_identity,'semantic_coefficients':models.semantic_coefficients,'mode':'eval','loss_mask':'all200_code_positions',"),
    ]
    for before, after in changes:
        source = replace_once(source, before, after)
    total_fields = "['weighted_code_CE','weighted_cosine','weighted_contrastive','weighted_strict_presence']"
    if source.count(total_fields) != 2:
        raise ValueError('Two total-objective reconstruction sites changed')
    source = source.replace(total_fields, "['weighted_code_CE','weighted_cosine','weighted_contrastive','weighted_secondary_contrastive','weighted_strict_presence']")
    compile(source, '<registered-dual-semantic36-fixed40>', 'exec')
    return source


def calculate_dev_objective(models, predictions, rows, held_loss, device):
    """Both labels scored on fixed ordered8 batches; no label enters generation."""
    import math
    import numpy as np
    import torch
    from .ada8_t5seq12_temp16_20261205 import targets_for_rows

    if len(rows) != 278 or len(predictions) != 278:
        raise ValueError('Expected complete278-row development objective')
    role = 'training' if models.dual_training_phase == 'technical_training32' else 'development'
    primary_total, secondary_total, count = 0., 0., 0
    with torch.inference_mode():
        for start in range(0, 278, 8):
            end = min(start + 8, 278)
            primary = torch.from_numpy(np.asarray(rows.ada[rows.indices[start:end]]).copy()).to(device)
            secondary = targets_for_rows(models, rows, np.arange(start, end), role=role)
            first, second = models.semantic_losses(predictions[start:end].to(device), primary, secondary)
            if not torch.isfinite(first) or not torch.isfinite(second):
                raise FloatingPointError('Nonfinite development semantic objective')
            primary_total += float(first) * (end - start)
            secondary_total += float(second) * (end - start)
            count += end - start
    first, second = primary_total / count, secondary_total / count
    code_ce = float(held_loss['pooled']['absolute_NLL']['matched']['aggregate'])
    if count != 278 or not math.isfinite(code_ce):
        raise ValueError('Incomplete/nonfinite dual-semantic objective')
    a, b = models.semantic_coefficients['primary'], models.semantic_coefficients['secondary']
    return {'code_CE_raw': code_ce, 'code_CE_weighted': code_ce,
            'contrastive_raw': first, 'contrastive_weighted': a * first,
            'secondary_contrastive_raw': second, 'secondary_contrastive_weighted': b * second,
            'cosine_raw': 0., 'cosine_weighted': 0.,
            'strict_presence_raw': 0., 'strict_presence_weighted': 0.,
            'total': code_ce + a * first + b * second,
            'primary_coefficient': a, 'secondary_coefficient': b,
            'rows': count, 'batch_size': 8, 'temperature': .07, 'mode': 'eval',
            'semantic_target_role': role, 'targets_never_generation_inputs': True,
            'loss_mask': 'all200_code_positions',
            'contrastive_reduction': 'fixed ordered8 batches; row-count-weighted mean',
            'code_reduction': 'all200 code position mean; all9levels', 'auxiliary': 'disabled'}


def calculate_secondary_route_diagnostic(models, predictions, teacher, rows, primary_panel, matched_loss, donor_map):
    """Additional MEG-route control; never changes original seven-control gates."""
    import torch
    from .ada8_t5seq12_temp16_20261205 import secondary_route_shuffled_values
    from .qwen8b_11k_metrics_20261130 import score_outputs
    from .principled_runtime import LEVELS

    if len(predictions) != len(rows) or len(teacher) != len(rows):
        raise ValueError('Complete same-checkpoint secondary-route diagnostic required')
    mixed = secondary_route_shuffled_values(predictions, donor_map)
    outputs, all_nll, all_counts = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            prediction = mixed[start:start + 8].to(models.device)
            outputs.extend(models.generate(prediction, profile='native'))
            logits, _ = models.logits(prediction, teacher[start:start + 8])
            nll, counts = models.nll(logits, teacher[start:start + 8])
            if not torch.isfinite(nll).all():
                raise FloatingPointError('Nonfinite secondary-route diagnostic code CE')
            all_nll.append(nll.cpu())
            all_counts.append(counts.cpu())
    nll, counts = torch.cat(all_nll), torch.cat(all_counts)
    ordered = {c: primary_panel['outputs'][c] for c in ['matched','circular','shuffled','duration_matched','absent','mean_prediction','frequency_prior']}
    scored = score_outputs({**ordered, 'secondary_route_shuffled': outputs}, rows.sentences, rows.groups)
    coordinates = {key: primary_panel[key] for key in ['manifest_sha256', 'model_state_sha256', 'epoch', 'update']}
    scored.update(coordinates)
    losses = {}
    for group in ['pooled', *sorted(set(rows.groups))]:
        indices = list(range(len(rows))) if group == 'pooled' else [i for i, value in enumerate(rows.groups) if value == group]
        absolute = {'aggregate': float(models.aggregate_nll(nll[indices], counts[indices])),
                    'levels_or_token_row_mean': nll[indices].mean(0).tolist(),
                    'denominator_positions_or_tokens': int(counts[indices].sum())}
        matched = matched_loss[group]['absolute_NLL']['matched']
        losses[group] = {'rows': len(indices),
                         'absolute_NLL': {'matched': matched, 'secondary_route_shuffled': absolute},
                         'control_minus_matched': {'secondary_route_shuffled': {
                             'aggregate': absolute['aggregate'] - matched['aggregate'],
                             'levels_or_token_row_mean': [a - b for a, b in zip(absolute['levels_or_token_row_mean'], matched['levels_or_token_row_mean'])]}}}
    return {**coordinates, 'schema': 'ada_t5_sequence36_secondary_route_diagnostic_v1',
            'diagnostic_only': True, 'changes_primary_gate_or_original_controls': False,
            'donor_source': 'original_registered_same_recording_shuffled_map',
            'donor_map': list(donor_map), 'permuted_prediction_slice': [1536, 7680],
            'primary_semantic_and_temporal_unchanged': True,
            'generated_panel': scored, 'teacher_forced_losses': losses,
            'NCM_level_positions': LEVELS, 'mode': 'eval',
            'loss_mask': 'all200_code_positions', 'reduction': 'all200_code_position_mean',
            'labels_never_generation_inputs': True}
