import ast
import inspect
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.no_ada_runtime import TemporalPrefix, Rows
from brainncm.principled_runtime import Prefix
from train_no_ada import transformed_main


class NoADATests(unittest.TestCase):
    def test_training_objective_has_no_ada_dependency(self):
        tree = ast.parse(transformed_main())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.assertFalse({'target_ada', 'target', 'semantic', 'contrastive'} & names)
        source = inspect.getsource(Rows)
        self.assertNotIn('np.load(folder / \'embeddings_ada.npy\'', source)
        self.assertNotIn('self.ada', source)

    def test_temporal_bridge_matches_combined_side_weights_and_backpropagates(self):
        combined = Prefix('O768', 82)
        temporal = TemporalPrefix(82)
        for p, q in zip(combined.side.parameters(), temporal.side.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        x = torch.randn(2, 1536, requires_grad=True)
        out, mask = temporal(x)
        self.assertEqual(out.shape, (2, 512, 384))
        self.assertEqual((~mask).sum(1).tolist(), [8, 8])
        out[:, :8].square().mean().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0)
        null, _ = temporal(x.detach(), force_null=True)
        dropped, _ = temporal(x.detach(), dropout_mask=torch.ones(2, dtype=torch.bool))
        torch.testing.assert_close(null, dropped, rtol=0, atol=0)
        torch.testing.assert_close(null[0], null[1], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
