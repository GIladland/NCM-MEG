import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("validator", Path(__file__).resolve().parents[1] / "scripts/validate_experiment.py")
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class Legacy56PreflightTests(unittest.TestCase):
    def setUp(self):
        self.audit = {"excluded_recordings_opened": False, "files": {"rows.json": "abc"},
                      "train_rows": 200, "validation_rows": 20, "export_complete": True}
        self.manifest = {"campaign": "legacy56_full_corpus_v1", "stage": "2a-legacy56",
                         "evidence_label": "LEGACY_EXPOSURE_AFFECTED_DIAGNOSTIC",
                         "data": {"excluded_sherlock1_sessions": [11, 12], "rows_fingerprint": "abc", "train_rows": 200, "validation_rows": 20},
                         "completion_gate": {"optimizer_updates": 5000, "early_stopping": False},
                         "success_gate": {"matched_strict_f1_min": .8, "worst_control_margin_min": .5},
                         "prerequisites": {"previous_gate": {"required": True}},
                         "controls": ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]}

    def test_registered_gate_is_accepted(self):
        validator.validate_legacy56_campaign(self.manifest, self.audit)

    def test_cannot_lower_budget_threshold_or_omit_controls(self):
        edits = [("completion_gate", "optimizer_updates", 100),
                 ("success_gate", "matched_strict_f1_min", .1),
                 ("data", "excluded_sherlock1_sessions", [12])]
        for section, field, value in edits:
            m = copy.deepcopy(self.manifest)
            m[section][field] = value
            with self.assertRaises(validator.PreflightError):
                validator.validate_legacy56_campaign(m, self.audit)
        m = copy.deepcopy(self.manifest)
        m["controls"].remove("frequency_prior")
        with self.assertRaises(validator.PreflightError):
            validator.validate_legacy56_campaign(m, self.audit)

    def test_no_full_training_with_unexported_data_or_missing_gate(self):
        a = copy.deepcopy(self.audit)
        a["export_complete"] = False
        with self.assertRaises(validator.PreflightError):
            validator.validate_legacy56_campaign(self.manifest, a)
        m = copy.deepcopy(self.manifest)
        m["prerequisites"] = {}
        with self.assertRaises(validator.PreflightError):
            validator.validate_legacy56_campaign(m, self.audit)


if __name__ == "__main__":
    unittest.main()
