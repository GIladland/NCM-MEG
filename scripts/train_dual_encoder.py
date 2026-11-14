#!/usr/bin/env python3
"""Separate MEG encoders, semantic-only ADA contrastive, loss_dynamics_v2."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import train_principled as original
from brainncm.dual_encoder_runtime import Models, audit_training_routes
from brainncm.dual_encoder_source import transformed_main
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import (
    define_run_metrics as define_loss_dynamics_metrics,
    epoch_loss_dynamics_row, sampled_loss_dynamics_row, validate_future_manifest,
)


def verify(path):
    manifest = original.verify(path)
    if manifest.get('arm_set') != 'principled_dual_encoder_contrastive_v1':
        raise ValueError('Wrong dual-encoder registration')
    if manifest.get('family') != 'DUAL_CONTRASTIVE':
        raise ValueError('Wrong model family')
    if manifest.get('ADA_supervision') != {
        'cosine_weight': 0, 'contrastive_weight': 2,
        'load_target_ADA': True, 'fitted_ADA_encoder_ancestor': False,
    }:
        raise ValueError('Registered objective changed')
    if hashlib.sha256(transformed_main().encode()).hexdigest() != manifest['transformed_main_sha256']:
        raise ValueError('Transformed dual-encoder training source changed')
    validate_future_manifest(manifest, ROOT)
    return manifest


def main():
    namespace = dict(vars(original))
    namespace.update(Models=Models, verify=verify, audit_training_routes=audit_training_routes,
        define_loss_dynamics_metrics=define_loss_dynamics_metrics,
        epoch_loss_dynamics_row=epoch_loss_dynamics_row,
        sampled_loss_dynamics_row=sampled_loss_dynamics_row)
    # transformed_main applies instrument_main after the objective adaptation.
    exec(compile(transformed_main(), __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
