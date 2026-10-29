import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_legacy56_one_epoch import PreflightError, validate_policy


class OneEpochPolicyTests(unittest.TestCase):
    def setUp(self):
        self.audit = {"excluded_recordings_opened": False, "export_complete": True,
                      "train_rows": 32602, "validation_rows": 3403, "files": {"rows.json": "abc"}}
        self.m = {
            "experiment_id": "NCM-033", "campaign": "legacy56_one_epoch_v1",
            "stage": "3-pilot-legacy56-one-epoch", "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
            "no_exact_generation": True, "test_lock_state": "LOCKED_UNAVAILABLE",
            "user_override": {"pending_32_row_gate": "explicitly waived for this pilot only",
                              "budget": "exactly one epoch", "request": "user request"},
            "data": {"test_path": None, "excluded_sherlock1_sessions": [11, 12],
                     "train_rows": 32602, "validation_rows": 3403, "rows_fingerprint": "abc",
                     "prediction_provenance": "legacy_encoder_in_sample_training_recordings"},
            "completion_gate": {"minimum_epochs": 1, "maximum_epochs": 1,
                                "evaluation_every_completed_epoch": True,
                                "expected_optimizer_updates": 4076, "early_stopping": False},
            "adaptation": {"mode": "transformer"},
            "trainable_parameters": ["all ADASoftPrefix parameters", "all NCM next-concept transformer parameters"],
            "frozen_parameters": ["entire VQ text autoencoder and codebooks"],
            "success_gate": {"formal_stage3_pass": False},
            "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"],
            "prerequisites": {name: {"required": True} for name in ("export", "smoke", "capacity4")},
            "optimizer": {"batch_size": 8, "eval_batch_size": 16, "bridge_learning_rate": 3e-4,
                          "ncm_learning_rate": 1e-5, "vqvae_learning_rate": 1e-6,
                          "weight_decay": .01, "condition_dropout": .1, "gradient_clip_norm": 1., "amp": False},
            "seeds": {"parameter_seed": 82, "permutation_seed": 82, "decoding": "greedy, CFG off"},
        }

    def test_scoped_request_is_accepted(self):
        validate_policy(self.m, self.audit)

    def test_protected_data_and_conditioning_stay_blocked(self):
        for section, key, value in (("data", "test_path", "/protected"),
                                    ("data", "excluded_sherlock1_sessions", [12]),
                                    ("data", "prediction_provenance", "exact_ada")):
            with self.subTest(key=key):
                m = copy.deepcopy(self.m)
                m[section][key] = value
                with self.assertRaises(PreflightError):
                    validate_policy(m, self.audit)

    def test_budget_subset_and_missing_control_rejected(self):
        mutations = [lambda m: m["completion_gate"].update(maximum_epochs=2),
                     lambda m: m["data"].update(train_rows=4),
                     lambda m: m["data"].update(capacity_rows_path="four.npy"),
                     lambda m: m["controls"].remove("absent")]
        for mutate in mutations:
            m = copy.deepcopy(self.m)
            mutate(m)
            with self.assertRaises(PreflightError):
                validate_policy(m, self.audit)

    def test_exception_and_completed_prerequisites_required(self):
        for field in ("user_override", "prerequisites"):
            m = copy.deepcopy(self.m)
            m[field] = {}
            with self.assertRaises(PreflightError):
                validate_policy(m, self.audit)

    def test_cannot_promote_or_change_model(self):
        for section, key, value in (("success_gate", "formal_stage3_pass", True),
                                    ("adaptation", "mode", "full_stack"),
                                    ("optimizer", "batch_size", 32)):
            m = copy.deepcopy(self.m)
            m[section][key] = value
            with self.assertRaises(PreflightError):
                validate_policy(m, self.audit)


if __name__ == "__main__":
    unittest.main()
