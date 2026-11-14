import unittest
from unittest.mock import patch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import dispatch_ada_priority as priority


class ADAPriorityTests(unittest.TestCase):
    def test_transformations_compile_and_raise_ablation_limit_to_two(self):
        gpu_source = priority.transformed_gpu_queue()
        self.assertIn("> 2", gpu_source)
        self.assertNotIn("> 1:", gpu_source)
        compile(gpu_source, "gpu_queue", "exec")
        dispatch_source = priority.transformed_dispatch()
        self.assertIn(">= 2", dispatch_source)
        self.assertIn("NAD_COMBINED", dispatch_source)
        compile(dispatch_source, "dispatcher", "exec")

    def test_original_registration_omits_only_t5(self):
        value = {"arms": {"O768": {}, "O3072": {}, "DIRECT": {}, "T5O768": {}}}
        with patch.object(priority.ada_v2, "read", return_value=value):
            filtered = priority.read(priority.base.OLD / "model_registration.json")
        self.assertEqual(set(filtered["arms"]), {"O768", "O3072", "DIRECT"})


if __name__ == "__main__":
    unittest.main()
