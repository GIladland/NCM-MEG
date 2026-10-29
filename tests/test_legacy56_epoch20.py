import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import test_legacy56_one_epoch as parent_tests
from validate_legacy56_epoch20 import BUDGET, PreflightError, validate_policy, validate_resume_payload
from submit_legacy56_epoch20 import should_resume


class Epoch20PolicyTests(unittest.TestCase):
    def setUp(self):
        fixture = parent_tests.OneEpochPolicyTests()
        fixture.setUp()
        self.parent, self.audit = fixture.m, fixture.audit
        self.m = copy.deepcopy(self.parent)
        self.m.update(experiment_id="NCM-034", campaign="legacy56_epoch20_v1",
                      stage="3-pilot-legacy56-epoch20", completion_gate=copy.deepcopy(BUDGET),
                      checkpoint_interval_updates=500,
                      selection_rule="Fixed epoch-20 endpoint; intermediate evaluations are descriptive only.",
                      continuation={"experiment_id": "NCM-033", "start_epoch": 1, "start_global_step": 4076,
                                    "mode": "full_model_optimizer_rng_sampler_cursor",
                                    "checkpoint": "resume.pt", "manifest_sha256": "abc"},
                      parents={"parent_resume": {"path": "resume.pt"}, "parent_manifest": {"sha256": "abc"}},
                      user_override={"request": "user request", "budget": "20 total epochs",
                                     "pending_32_row_gate": "explicit exploratory extension of NCM-033 only"},
                      scheduler_budget={"maximum_segments": 4, "hours_per_segment": 12,
                                        "retry_states": ["TIMEOUT", "NODE_FAIL", "PREEMPTED"]})
        self.m["prerequisites"]["parent_completed"] = {"required": True}

    def test_registered_extension_accepted(self):
        validate_policy(self.m, self.audit, self.parent)

    def test_cannot_change_recipe_or_select_earlier_epoch(self):
        mutations = [lambda m: m["optimizer"].update(ncm_learning_rate=1e-4),
                     lambda m: m["data"].update(test_path="protected"),
                     lambda m: m["controls"].remove("frequency_prior"),
                     lambda m: m["completion_gate"].update(maximum_epochs=21),
                     lambda m: m.update(selection_rule="best epoch"),
                     lambda m: m["continuation"].update(mode="weights_only")]
        for mutate in mutations:
            m = copy.deepcopy(self.m)
            mutate(m)
            with self.assertRaises(PreflightError):
                validate_policy(m, self.audit, self.parent)

    def payload(self):
        return {"models": {}, "optimizer": {"state": {1: {}}}, "epoch": 1,
                "completed": 1, "global_step": 4076, "python_rng": (), "numpy_rng": (),
                "torch_rng": (), "cuda_rng": (), "order": None, "next_batch": 0,
                "totals": None, "seen": 0}

    def test_full_state_required_and_cursor_must_match_parent(self):
        value = self.payload()
        validate_resume_payload(value, initial=True)
        for key in ("optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "order", "next_batch"):
            invalid = copy.deepcopy(value)
            invalid.pop(key)
            with self.assertRaises(PreflightError):
                validate_resume_payload(invalid, initial=True)
        value["global_step"] = 0
        with self.assertRaises(PreflightError):
            validate_resume_payload(value, initial=True)

    def test_mid_epoch_resume_does_not_require_parent_cursor(self):
        value = self.payload()
        value.update(epoch=2, completed=2, global_step=10000, order=[1, 0], next_batch=2)
        validate_resume_payload(value, initial=False)
        with self.assertRaises(PreflightError):
            validate_resume_payload(value, initial=True)

    def test_only_bounded_infrastructure_recovery_is_allowed(self):
        for state in ("TIMEOUT", "NODE_FAIL", "PREEMPTED"):
            self.assertTrue(should_resume(state, True, False, 1))
        for state in ("FAILED", "COMPLETED", "CANCELLED", "RUNNING"):
            self.assertFalse(should_resume(state, True, False, 1))
        self.assertFalse(should_resume("TIMEOUT", False, False, 1))
        self.assertFalse(should_resume("TIMEOUT", True, True, 1))
        self.assertFalse(should_resume("TIMEOUT", True, False, 4))


if __name__ == "__main__":
    unittest.main()
