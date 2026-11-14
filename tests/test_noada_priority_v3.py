import unittest
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import dispatch_noada_priority_v3 as v3


class NoADAPriorityV3Tests(unittest.TestCase):
    def test_transforms_compile_and_raise_limit_to_three(self):
        gpu = v3.transformed_gpu_queue()
        self.assertIn("> 3", gpu)
        compile(gpu, "gpu", "exec")
        dispatcher = v3.transformed_dispatch()
        self.assertIn(">= 3", dispatcher)
        self.assertIn("NAD_TEMPORAL", dispatcher)
        compile(dispatcher, "dispatcher", "exec")

    def test_original_registration_pauses_only_t5_and_o3072(self):
        value = {"arms": {"O768": {}, "O3072": {}, "DIRECT": {}, "T5O768": {}}}
        with patch.object(v3.ada_v2, "read", return_value=value):
            filtered = v3.read(v3.base.OLD / "model_registration.json")
        self.assertEqual(set(filtered["arms"]), {"O768", "DIRECT"})


if __name__ == "__main__":
    unittest.main()
