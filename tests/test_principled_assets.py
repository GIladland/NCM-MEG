import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location('pnt_assets', Path(__file__).resolve().parents[1]/'scripts/prepare_principled_assets.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PrincipledAssetTests(unittest.TestCase):
    def test_purge_removes_exact_and_substantial_text_overlap(self):
        text = 'The detective opened the wooden cabinet and examined the stolen silver carefully'
        def row(text, sid): return {'group': 'train', 'sentence_id': sid, 'sentence': text}
        kept, removed = MODULE.purge([row(text.upper(), 'a'),
            row(text+' yesterday', 'b'), row('A fisherman repaired his boat before dawn', 'c')], [row(text, 'held')])
        self.assertEqual([r['sentence_id'] for r in kept], ['c'])
        self.assertEqual(len(removed), 2)

    def test_controls_preserve_recording_and_have_no_fixed_points(self):
        rows = [{'group': g, 'start_sample': 0, 'end_sample': 250+i}
                for g in ['A','B'] for i in range(3)]
        maps = MODULE.controls(rows)
        for key in ['circular','shuffled','duration_matched']:
            mapping = maps[key]
            self.assertEqual(sorted(mapping), list(range(6)))
            self.assertTrue(all(i != j for i,j in enumerate(mapping)))
            self.assertTrue(all(rows[i]['group']==rows[j]['group'] for i,j in enumerate(mapping)))
        self.assertEqual(maps, MODULE.controls(rows))

    def test_normalization_ignores_cached_fitted_statistics(self):
        import h5py
        data = np.arange(306*17, dtype=np.float32).reshape(306,17)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'training.h5'
            with h5py.File(path,'w') as f:
                ds = f.create_dataset('data',data=data)
                ds.attrs['channel_means'] = np.full(306,-9999.)
                ds.attrs['channel_stds'] = np.ones(306)
            n, sums, squares, _ = MODULE.moments(str(path))
            self.assertEqual(n,17)
            np.testing.assert_allclose(sums,data.astype(np.float64).sum(1))
            np.testing.assert_allclose(squares,np.square(data.astype(np.float64)).sum(1))


if __name__ == '__main__':
    unittest.main()
