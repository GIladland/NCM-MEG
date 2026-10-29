import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from validate_experiment import PreflightError
from validate_legacy56_contrastive import validate_policy as validate_contrastive
from validate_legacy56_t5 import validate_policy as validate_t5


def audit():
    return {"train_rows": 32602, "validation_rows": 3403,
            "excluded_recordings_opened": False, "test_session12_opened": False}


def common(campaign, stage):
    return {
        "campaign": campaign, "stage": stage,
        "representation_source": "56xy56zr epoch152 MEG-predicted ADA only",
        "no_exact_generation": True, "test_lock_state": "LOCKED_UNAVAILABLE",
        "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
        "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
        "data": {"train_rows": 32602, "validation_rows": 3403,
                 "excluded_sherlock1_sessions": [11, 12]},
        "completion_gate": {"optimizer_updates": 2, "early_stopping": False},
        "success_gate": {"formal_stage3_pass": False},
        "prerequisites": {}, "checkpoint_interval_updates": 500,
        "collapse_diagnostics": {"required_each_evaluation": True},
    }


class NewBranchPolicyTests(unittest.TestCase):
    def test_t5_smoke_and_rejections(self):
        manifest = common("legacy56_t5_v1", "1-legacy56-t5")
        manifest.update({
            "model": {"name": "t5-small", "revision": "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
                      "prefix_tokens": 16, "model_dim": 512, "maximum_target_tokens": 128,
                      "maximum_generation_tokens": 128, "decoding": "greedy"},
            "trainable_parameters": ["all ADAT5Prefix parameters", "all T5-small parameters"],
            "frozen_parameters": ["56xy56zr MEG encoder"],
            "optimizer": {"name": "AdamW", "batch_size": 8, "eval_batch_size": 16,
                          "bridge_learning_rate": 3e-4, "t5_learning_rate": 1e-5,
                          "weight_decay": .01, "condition_dropout": .1,
                          "gradient_clip_norm": 1.0, "amp": False,
                          "capacity_accumulation": "full panel per optimizer update via microbatches of 8"},
        })
        validate_t5(manifest, audit())
        for mutate in (
            lambda value: value["model"].update(decoding="beam4"),
            lambda value: value["data"].update(excluded_sherlock1_sessions=[12]),
            lambda value: value["controls"].remove("absent"),
        ):
            changed = copy.deepcopy(manifest); mutate(changed)
            with self.assertRaises(PreflightError): validate_t5(changed, audit())

    def test_contrastive_smoke_and_rejections(self):
        manifest = common("legacy56_contrastive_v1", "1-legacy56-contrastive")
        manifest.update({
            "trainable_parameters": ["all ADASoftPrefix parameters", "all NCM next-concept transformer parameters"],
            "frozen_parameters": ["56xy56zr MEG encoder", "GPT-2 pre-tokenizer", "entire VQ text autoencoder and codebooks"],
            "contrastive_objective": {"negative": "fixed seed-82 within-recording shuffled predicted ADA",
                "loss": "relu(0.20 + matched_token_nll - shuffled_token_nll)",
                "loss_margin": .20, "weight": .20, "apply_to_condition_dropped_rows": False},
            "optimizer": {"name": "AdamW", "inference_batch_size": 45, "batch_size": 8,
                "eval_batch_size": 16, "bridge_learning_rate": 3e-4, "ncm_learning_rate": 1e-5,
                "weight_decay": .01, "condition_dropout": .1, "gradient_clip_norm": 1.0,
                "amp": False, "capacity_accumulation": "full panel per optimizer update via microbatches of 8"},
        })
        validate_contrastive(manifest, audit())
        for mutate in (
            lambda value: value["contrastive_objective"].update(weight=.5),
            lambda value: value["trainable_parameters"].append("VQ-VAE"),
            lambda value: value["completion_gate"].update(optimizer_updates=3),
        ):
            changed = copy.deepcopy(manifest); mutate(changed)
            with self.assertRaises(PreflightError): validate_contrastive(changed, audit())


if __name__ == "__main__":
    unittest.main()
