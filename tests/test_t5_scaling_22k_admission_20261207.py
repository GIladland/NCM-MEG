import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
import t5_scaling_22k_admission_20261207 as m

class Cell(unittest.TestCase):
    def test_exact_cell_only(self):
        cell = dict(key=m.KEY, kind='scaling', training_rows=22184, validation_rows=1027,
                    seed=84, host_GiB=64, updates=110920, experiment_id='NCM-528')
        m.validate_cell(cell)
        for key, value in [('key','scaling_33276_s84'), ('training_rows',33276),
                           ('validation_rows',278), ('seed',85), ('host_GiB',48),
                           ('updates',55480), ('experiment_id','NCM-529')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.validate_cell({**cell, key:value})

    def test_worker_reuses_bound_profile_without_patching_science(self):
        import inspect
        source = inspect.getsource(m.worker)
        self.assertIn('native.worker()', source)
        self.assertNotIn('optimizer', source)
        self.assertNotIn('torch.load', source)

if __name__ == '__main__': unittest.main()
