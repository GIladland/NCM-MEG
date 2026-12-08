"""Manifest-bound dual-semantic36 fixed40, loss_dynamics_v2 instrument_main.

New entry point only; no protected-data route and no existing scientific source
is modified. Static semantic coefficients are frozen before independent gates.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import train_principled as original
from ada8_t5seq12_temp16_campaign_20261205 import verify_stage
from brainncm.ada8_t5seq12_temp16_20261205 import Models, FAMILIES, PREFIX, prepare_training, targets_for_rows
from brainncm.ada8_t5seq12_temp16_worker_source_20261205 import training_main, calculate_dev_objective, calculate_secondary_route_diagnostic, retain_model_checkpoint
from brainncm.checkpoint_metadata_20261128 import read_metadata as read_checkpoint_metadata
from brainncm.qwen8b_11k_metrics_20261130 import score_outputs, telemetry_row, legacy_gate_pass
from brainncm.loss_dynamics_v2 import define_run_metrics, epoch_loss_dynamics_row, sampled_loss_dynamics_row


def verify(path):
    manifest = original.verify(path)
    verify_stage(manifest)
    if (manifest.get('family') != FAMILIES[manifest['dual_semantic_arm']]
            or manifest.get('dual_semantic_prefix') != PREFIX
            or manifest.get('conditioning_code_corruption', {}).get('probability') != .05
            or manifest.get('strict_weight') != 0):
        raise ValueError('Dual-semantic architecture, p05 or no-aux contract changed')
    return manifest


def proof_namespace():
    return dict(Models=Models, verify=verify, prepare_training=prepare_training,
                targets_for_rows=targets_for_rows,
                score_outputs=score_outputs, telemetry_row=telemetry_row,
                legacy_gate_pass=legacy_gate_pass,
                calculate_dev_objective=calculate_dev_objective,
                calculate_secondary_route_diagnostic=calculate_secondary_route_diagnostic,
                retain_model_checkpoint=retain_model_checkpoint,
                read_checkpoint_metadata=read_checkpoint_metadata,
                define_loss_dynamics_metrics=define_run_metrics,
                epoch_loss_dynamics_row=epoch_loss_dynamics_row,
                sampled_loss_dynamics_row=sampled_loss_dynamics_row)


def main():
    namespace = dict(vars(original))
    namespace.update(proof_namespace())
    exec(compile(training_main(), __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
