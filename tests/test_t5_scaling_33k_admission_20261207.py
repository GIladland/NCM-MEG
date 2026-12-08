import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
import t5_scaling_33k_admission_20261207 as m

class Cell(unittest.TestCase):
    def test_dispatch_retains_existing22k_driver(self):
        from unittest.mock import patch
        old_cpu,old_floor=m.c.CPU,m.c.FLOOR
        prior=lambda s,cell,action:'existing'
        try:
            with patch.object(m,'verify'),patch.object(m.previous,'install') as install,patch.object(m.c,'submit_gpu',prior),patch.object(m,'submit',return_value='33k'):
                m.install();install.assert_called_once()
                self.assertEqual(m.c.submit_gpu({}, {'key':'scaling_22184_s84'},'train'),'existing')
                self.assertEqual(m.c.submit_gpu({}, {'key':m.KEY},'proof'),'33k')
        finally:m.c.CPU,m.c.FLOOR=old_cpu,old_floor

    def test_exact_cell_only(self):
        cell = dict(key=m.KEY, kind='scaling', training_rows=33276, validation_rows=1027,
                    seed=84, host_GiB=96, updates=166400, experiment_id='NCM-529')
        m.validate_cell(cell)
        for key, value in [('key','scaling_22184_s84'), ('training_rows',22184),
                           ('validation_rows',278), ('seed',85), ('host_GiB',48),
                           ('updates',55480), ('experiment_id','NCM-528')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                m.validate_cell({**cell, key:value})

    def test_worker_reuses_bound_profile_without_patching_science(self):
        import inspect
        source = inspect.getsource(m.worker)
        self.assertIn('native.worker()', source)
        self.assertNotIn('optimizer', source)
        self.assertNotIn('torch.load', source)

if __name__ == '__main__': unittest.main()
