#!/usr/bin/env python3
"""ADA contrastive2/cosine0 with CC10 and forward loss_dynamics_v2 telemetry."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import train_principled as original
from brainncm.contrastive_code_corruption_runtime import Models
from brainncm.contrastive_code_corruption_source import transformed_main
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import (
    define_run_metrics as define_loss_dynamics_metrics,
    epoch_loss_dynamics_row, sampled_loss_dynamics_row, validate_future_manifest,
)


def score_outputs(outputs, targets, groups):
    result = original.score_outputs(outputs, targets, groups)
    if len(targets) == 278:
        result['legacy_frequency_inclusive_margin'] = result['margin']
        result['legacy_frequency_inclusive_worst_control'] = result['worst_control']
        controls = ['shuffled', 'circular', 'duration_matched', 'absent', 'mean_prediction']
        worst = max(controls, key=lambda c: result['strict_f1'][c])
        result.update(worst_control=worst, worst_control_f1=result['strict_f1'][worst],
                      margin=result['strict_f1']['matched']-result['strict_f1'][worst],
                      primary_control_policy='capability_matched_epoch_selection_v2',
                      frequency_prior_role='PRIVILEGED_TRAINING_CORPUS_STATISTICS_LEXICAL_REFERENCE')
    return result


def verify(path):
    manifest = original.verify(path)
    plan = json.loads((ROOT / 'experiment-plans/contrastive_code_corruption_v1.json').read_text())
    if manifest.get('arm_set') != plan['campaign'] or manifest['family'] != 'CONTRASTIVE_CC10':
        raise ValueError('Wrong contrastive conditioning-code corruption arm')
    if manifest.get('ADA_supervision') != plan['ADA_supervision']:
        raise ValueError('Registered ADA objective changed')
    if manifest.get('conditioning_code_corruption') != plan['conditioning_code_corruption']:
        raise ValueError('Registered corruption policy changed')
    if manifest.get('transformed_main_sha256') != hashlib.sha256(transformed_main().encode()).hexdigest():
        raise ValueError('Transformed training implementation changed')
    if manifest['seed'] != 82 or manifest['strict_weight'] != .2:
        raise ValueError('Seed focus or objective changed')
    if manifest.get('frozen_T5_comparator') != plan['T5_comparator_policy']:
        raise ValueError('T5 epoch32 comparator changed')
    validate_future_manifest(manifest, ROOT)
    return manifest


def main():
    namespace = dict(vars(original))
    namespace.update(Models=Models, verify=verify, score_outputs=score_outputs,
        define_loss_dynamics_metrics=define_loss_dynamics_metrics,
        epoch_loss_dynamics_row=epoch_loss_dynamics_row,
        sampled_loss_dynamics_row=sampled_loss_dynamics_row)
    exec(compile(transformed_main(), __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
