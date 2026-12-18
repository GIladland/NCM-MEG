"""Two semantic teachers: cache identity, gradient budget, routing and retention."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from brainncm.dual_semantic36_runtime_20261203 import (
    DualSemanticPrefix, calibrate_semantic_weights, load_target_cache,
    secondary_route_shuffled_values, sha,
)
from brainncm.dual_semantic36_training_source_20261203 import training_main
from brainncm.future_o768_equal_12_20261125 import EqualMixedPrefix


def portable_hash(module):
    # The local system torch/NumPy ABI can be incompatible. This unit fixture
    # tests calibration invariants without relying on a NumPy tensor bridge.
    return hashlib.sha256(json.dumps({k: v.detach().tolist() for k, v in module.state_dict().items()}, sort_keys=True).encode()).hexdigest()


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Linear(3, 5)
        self.primary = nn.Linear(5, 7)
        self.secondary = nn.Linear(5, 7)

    def shared_trunk_parameters(self):
        return list(self.trunk.parameters())

    def forward(self, inputs):
        shared = self.trunk(inputs)
        return self.primary(shared), self.secondary(shared)


class ToyModels:
    def __init__(self):
        self.encoder = ToyEncoder()
        self.modules = [self.encoder]

    def predict(self, signals, lengths):
        return self.encoder(signals)

    def semantic_losses(self, prediction, primary, secondary):
        first, second = prediction
        return (first - primary).square().mean(), (second - secondary).square().mean()


class DualSemanticTests(unittest.TestCase):
    def test_compiled_source_has_two_static_objectives_and_complete_telemetry(self):
        source = training_main()
        ast.parse(source)
        self.assertIn("models.semantic_coefficients['primary']*cont", source)
        self.assertIn("models.semantic_coefficients['secondary']*secondary_cont", source)
        self.assertIn("('secondary_contrastive',secondary_cont)", source)
        self.assertIn("'weighted_secondary_contrastive'", source)
        self.assertIn('epoch_loss_dynamics_row(', source)
        self.assertIn('sampled_loss_dynamics_row(', source)
        self.assertIn("models.semantic_losses(prediction,target,secondary_target)", source)
        self.assertIn("for level,value in enumerate(nll.mean(0).tolist())", source)
        self.assertIn('loss_before!=loss_after', source)
        self.assertNotIn('2*cont+', source)

    def test_every_epoch_snapshot_precedes_generation_and_extra_control_is_retained(self):
        source = training_main()
        score = source[source.index('    def score_epoch():'):]
        self.assertLess(score.index('retain_model_checkpoint('), score.index('train_prediction=predict(train)'))
        self.assertIn("out/f'secondary_route_shuffled_epoch_{epoch:03d}.json'", source)
        self.assertIn("out/f'model_epoch_{epoch:03d}.pt'", source)
        self.assertIn('COMPLETED_FIXED40', source)
        self.assertIn('passed=gradients and legacy_gate_pass(after,m)', source)
        self.assertNotIn('early_checker', source)

    def test_full_condition_null_and_three_independent_prefix_routes(self):
        torch.manual_seed(1)
        bridge = DualSemanticPrefix(EqualMixedPrefix(82), 82).eval()
        values = torch.randn(2, 4608)
        baseline, mask = bridge(values)
        self.assertEqual(tuple(baseline.shape), (2, 512, 384))
        self.assertTrue((~mask).sum(1).eq(36).all())
        self.assertEqual(int(baseline[:, 36:].count_nonzero()), 0)
        for begin, end, slot in [(0, 1536, 0), (1536, 3072, 12), (3072, 4608, 24)]:
            changed = values.clone()
            changed[:, begin:end] = changed[:, begin:end].flip(1)
            result, same_mask = bridge(changed)
            self.assertTrue(torch.equal(mask, same_mask))
            self.assertFalse(torch.equal(baseline[:, slot:slot + 12], result[:, slot:slot + 12]))
            self.assertTrue(torch.equal(baseline[:, :slot], result[:, :slot]))
            self.assertTrue(torch.equal(baseline[:, slot + 12:], result[:, slot + 12:]))
        null, _ = bridge(values, force_null=True)
        other, _ = bridge(torch.randn_like(values), force_null=True)
        dropped, _ = bridge(values, dropout_mask=torch.ones(2, dtype=torch.bool))
        self.assertTrue(torch.equal(null, other))
        self.assertTrue(torch.equal(null, dropped))

    def test_secondary_route_shuffle_preserves_primary_and_temporal(self):
        prediction = torch.randn(4, 4608)
        original = prediction.clone()
        donors = [1, 0, 3, 2]
        mixed = secondary_route_shuffled_values(prediction, donors)
        self.assertTrue(torch.equal(prediction, original))
        self.assertTrue(torch.equal(mixed[:, :1536], prediction[:, :1536]))
        self.assertTrue(torch.equal(mixed[:, 3072:], prediction[:, 3072:]))
        self.assertTrue(torch.equal(mixed[:, 1536:3072], prediction[donors, 1536:3072]))
        with self.assertRaises(ValueError):
            secondary_route_shuffled_values(prediction, [0, 0, 1, 2])

    def test_original_row_identity_join_and_changed_payload_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            ids = folder / 'ids.npy'
            base = folder / 'base.npy'
            vectors = folder / 'targets.npy'
            np.save(ids, np.asarray([2, 0, 1], dtype=np.int64))
            np.save(base, np.arange(3))
            np.save(vectors, np.repeat(np.asarray([[20.], [0.], [10.]], dtype=np.float32), 1536, axis=1))
            descriptor = {'path': str(vectors), 'sha256': sha(vectors),
                          'row_ids_path': str(ids), 'row_ids_sha256': sha(ids),
                          'base_row_ids_path': str(base), 'base_row_ids_sha256': sha(base)}
            array, mapping = load_target_cache(descriptor)
            self.assertEqual(mapping.tolist(), [1, 2, 0])
            self.assertEqual(array[mapping, 0].tolist(), [0., 10., 20.])
            with vectors.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                load_target_cache(descriptor)

    def test_gradient_calibration_matches_actual_joint_norm_and_restores_rng(self):
        torch.manual_seed(7)
        model = ToyModels()
        signals, first, second = torch.randn(32, 3), torch.randn(32, 7), torch.randn(32, 7)
        before = torch.get_rng_state().clone()
        before_model = portable_hash(model.encoder)
        with patch('brainncm.dual_semantic36_runtime_20261203.tensor_hash', portable_hash):
            receipt = calibrate_semantic_weights(model, signals, [1] * 32, first, second)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(before_model, portable_hash(model.encoder))
        self.assertTrue(receipt['equal_head_shared_trunk_gradient_norms'])
        self.assertTrue(receipt['joint_shared_trunk_gradient_matches_baseline'])
        losses = [model.semantic_losses(model.predict(signals[i:i + 8], [1] * 8), first[i:i + 8], second[i:i + 8]) for i in range(0, 32, 8)]
        primary = sum(a for a, b in losses) / 4
        secondary = sum(b for a, b in losses) / 4
        parameters = model.encoder.shared_trunk_parameters()
        original = torch.autograd.grad(2 * primary, parameters, retain_graph=True)
        weights = receipt['coefficients']
        combined = torch.autograd.grad(weights['primary'] * primary + weights['secondary'] * secondary, parameters)
        norm = lambda values: sum(float(x.double().square().sum()) for x in values) ** .5
        self.assertAlmostEqual(norm(original), norm(combined), places=6)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

    def test_wrong_probe_size_is_rejected(self):
        with self.assertRaises(ValueError):
            calibrate_semantic_weights(ToyModels(), torch.randn(8, 3), [1] * 8, torch.randn(8, 7), torch.randn(8, 7))


if __name__ == '__main__':
    unittest.main()
