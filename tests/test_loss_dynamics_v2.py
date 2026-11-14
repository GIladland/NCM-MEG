import ast
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from brainncm.contrastive_only_source import transformed_main as contrastive_main
from brainncm.loss_dynamics_source import instrument_main
from brainncm.loss_dynamics_v2 import (
    COMPONENTS,
    CONTRACT_SOURCE,
    SCHEMA,
    define_run_metrics,
    epoch_loss_dynamics_row,
    sampled_loss_dynamics_row,
    validate_future_manifest,
)
from brainncm.no_ada_source import transformed_main as noada_main


def original_main_source():
    raw = (ROOT / "scripts" / "train_principled.py").read_text()
    nodes = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    if len(nodes) != 1:
        raise ValueError("Expected one frozen PrincipledNCM main function")
    return ast.get_source_segment(raw, nodes[0]) + "\n"


def losses():
    absolute = {}
    gaps = {}
    for index, condition in enumerate(("matched", "circular", "shuffled", "duration_matched", "absent", "mean_prediction")):
        value = 2.0 + index / 10
        absolute[condition] = {
            "aggregate": value,
            "levels_or_token_row_mean": [value + level / 100 for level in range(9)],
        }
        if condition != "matched":
            gaps[condition] = {
                "aggregate": value - 2.0,
                "levels_or_token_row_mean": [index / 10] * 9,
            }
    return {"pooled": {"absolute_NLL": absolute, "control_minus_matched": gaps}}


class FakeRun:
    def __init__(self):
        self.calls = []

    def define_metric(self, *args, **kwargs):
        self.calls.append((args, kwargs))


class LossDynamicsV2Tests(unittest.TestCase):
    def setUp(self):
        self.weights = {"prediction_CE": 1, "cosine": 3, "contrastive": 2, "strict_presence": .2}
        self.means = {
            "code_CE": 1.5,
            "cosine": .1,
            "contrastive": .2,
            "strict_presence": .5,
            "weighted_code_CE": 1.5,
            "weighted_cosine": .3,
            "weighted_contrastive": .4,
            "weighted_strict_presence": .1,
            "total": 2.3,
        }

    def test_epoch_row_places_all_components_beside_validation_ce(self):
        row = epoch_loss_dynamics_row(
            epoch=3,
            optimizer_update=4161,
            epoch_means=self.means,
            validation_loss=losses(),
            training_probe_loss=losses(),
            component_weights=self.weights,
            model_kind="ncm",
            registered_model_kind="ncm",
        )
        self.assertEqual(row["loss_dynamics/train_total"], 2.3)
        self.assertEqual(row["loss_dynamics/train_cosine_raw"], .1)
        self.assertEqual(row["loss_dynamics/train_cosine_weighted"], .3)
        self.assertEqual(row["loss_dynamics/train_contrastive_weighted"], .4)
        self.assertEqual(row["loss_dynamics/validation_CE_matched"], 2.0)
        self.assertIn("loss_dynamics/validation_level8_gap_shuffled", row)

    def test_sampled_rows_use_a_separate_update_namespace(self):
        row = sampled_loss_dynamics_row(
            epoch=2,
            optimizer_update=50,
            sample_rows=8,
            sample_tokens_or_positions=1600,
            components=self.means,
            component_weights=self.weights,
        )
        self.assertIn("loss_sampled/train_contrastive_raw", row)
        self.assertNotIn("epoch", row)
        self.assertEqual(row["optimizer_update"], 50)

    def test_total_or_component_weight_drift_fails_closed(self):
        changed = dict(self.means, weighted_contrastive=.41)
        with self.assertRaisesRegex(ValueError, "registered weight"):
            sampled_loss_dynamics_row(
                epoch=1,
                optimizer_update=50,
                sample_rows=8,
                sample_tokens_or_positions=1600,
                components=changed,
                component_weights=self.weights,
            )

    def test_wandb_axes_distinguish_epochs_from_samples(self):
        run = FakeRun()
        define_run_metrics(run)
        self.assertIn((("loss_dynamics/*",), {"step_metric": "epoch"}), run.calls)
        self.assertIn((("loss_sampled/*",), {"step_metric": "optimizer_update"}), run.calls)

    def test_instrumentation_compiles_after_scientific_variants(self):
        for source in (original_main_source(), noada_main(), contrastive_main()):
            instrumented = instrument_main(source)
            compile(instrumented, "<instrumented>", "exec")
            self.assertIn("epoch_loss_dynamics_row", instrumented)
            self.assertIn("sampled_loss_dynamics_row", instrumented)

    def test_future_training_manifest_requires_hash_bound_v2(self):
        trainer = "scripts/train_principled_loss_v2.py"
        manifest = {
            "experiment_id": "NCM-335",
            "phase": "full",
            "updates": 83220,
            "sources": {CONTRACT_SOURCE: "hash", trainer: "hash"},
            "loss_telemetry": {
                "schema": SCHEMA,
                "sample_every_updates": 50,
                "sample_namespace": "loss_sampled",
                "epoch_namespace": "loss_dynamics",
                "epoch_scope": "complete_training_epoch",
                "validation_scope": "complete_registered_development_population",
                "source": CONTRACT_SOURCE,
                "trainer_source": trainer,
                "component_weights": self.weights,
                "raw_and_weighted_components": list(COMPONENTS),
                "model_kind": "ncm",
                "ncm_level_count": 9,
                "wandb_epoch_aliases": True,
            },
        }
        validate_future_manifest(manifest, ROOT)
        bad = json.loads(json.dumps(manifest))
        del bad["loss_telemetry"]["component_weights"]["contrastive"]
        with self.assertRaisesRegex(ValueError, "component weights"):
            validate_future_manifest(bad, ROOT)

    def test_additional_registered_objective_component_is_not_hidden(self):
        weights = dict(self.weights, conditioning_margin=.1)
        means = dict(
            self.means,
            conditioning_margin=.5,
            weighted_conditioning_margin=.05,
            total=2.35,
        )
        row = sampled_loss_dynamics_row(
            epoch=1,
            optimizer_update=50,
            sample_rows=8,
            sample_tokens_or_positions=1600,
            components=means,
            component_weights=weights,
        )
        self.assertEqual(row["loss_sampled/train_conditioning_margin_raw"], .5)
        self.assertEqual(row["loss_sampled/train_conditioning_margin_weighted"], .05)

    def test_all_future_training_manifests_obey_contract(self):
        for path in sorted((ROOT / "experiment-manifests").glob("NCM-*.json")):
            number = int(path.stem.split("-")[1])
            if number >= 335:
                validate_future_manifest(json.loads(path.read_text()), ROOT)


if __name__ == "__main__":
    unittest.main()

