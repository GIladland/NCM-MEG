"""Actual production training for the independent ordered seed-83 lane."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import train_principled as original
from ordered_equal12_seed83_20261202 import OUT, training_main, verify_stage
from brainncm.capacity_early_pass_20261130 import CapacityChecker
from brainncm.ordered_equal12_replay_20261201 import Models, prepare_training
from brainncm.qwen8b_11k_metrics_20261130 import score_outputs, telemetry_row, legacy_gate_pass
from brainncm.equal12_validation_objective_20261125 import calculate
# The inherited training_main applies instrument_main before the capacity rule.
from brainncm.loss_dynamics_v2 import define_run_metrics, epoch_loss_dynamics_row, sampled_loss_dynamics_row


def verify(path):
    manifest = original.verify(path)
    verify_stage(manifest)
    return manifest


def make_early_checker(*args):
    return CapacityChecker(*args, registration=OUT / "registration.json")


def main():
    namespace = dict(vars(original))
    namespace.update(
        Models=Models, verify=verify, prepare_training=prepare_training, score_outputs=score_outputs,
        telemetry_row=telemetry_row, legacy_gate_pass=legacy_gate_pass, calculate_dev_objective=calculate,
        define_loss_dynamics_metrics=define_run_metrics, epoch_loss_dynamics_row=epoch_loss_dynamics_row,
        sampled_loss_dynamics_row=sampled_loss_dynamics_row, make_early_checker=make_early_checker,
    )
    exec(compile(training_main(), __file__, "exec"), namespace)
    namespace["main"]()
