"""Adversarial proof guards on synthetic data; no model/signal/cache loading."""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

from brainncm.dual_semantic36_runtime_20261203 import (
    SharedDualSemantic, DualSemanticPrefix, Models, calibrate_semantic_weights)
from brainncm.future_o768_equal_12_20261125 import EqualMixedPrefix
from brainncm.principled_runtime import tensor_hash

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'isolated_dual_semantic_proof', ROOT / 'scripts/proof_dual_semantic36_20261203.py')
PROOF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROOF)


class Capture:
    def take(self):
        return self.value


class Encoder(nn.Module):
    def __init__(self, capture):
        super().__init__()
        self.capture = capture
        self.trunk = nn.Linear(192, 192)
        self.output_norm = nn.LayerNorm(192)
        self.output = nn.Linear(192, 1536)
        self.projection_head = nn.Linear(1536, 1536)

    def forward(self, values, **kwargs):
        sequence = self.trunk(values)
        pooled = sequence.mean(1, keepdim=True)
        mask = torch.zeros(sequence.shape[:2], dtype=torch.bool)
        self.capture.value = sequence, pooled, mask
        return self.projection_head(self.output(self.output_norm(pooled[:, 0])))


class Model:
    def __init__(self, *, leaky=False):
        torch.manual_seed(82)
        capture = Capture()
        packed = types.SimpleNamespace(encoder=Encoder(capture), capture=capture, mode='ordered')
        self.encoder = SharedDualSemantic(packed, 82)
        self.bridge = DualSemanticPrefix(EqualMixedPrefix(82), 82)
        self.decoder = nn.Linear(4, 4)
        self.device = torch.device('cpu')
        self.modules = [self.encoder, self.bridge, self.decoder]
        self.leaky = leaky
        self.label_state = 0

    def predict(self, signals, lengths):
        return self.encoder(signals)

    def semantic_losses(self, prediction, primary, secondary):
        if self.leaky:
            self.label_state = float(secondary.sum())
        return Models.semantic_losses(prediction, primary, secondary)

    def generate(self, prediction):
        return [str(float(row[:3].sum()) + self.label_state) for row in prediction]


class DualSemanticProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        # Compile the exact production loss function without importing unrelated
        # model/download dependencies into a synthetic CPU fixture.
        raw = (ROOT / 'scripts/train_dataset_indicator.py').read_text()
        node = next(n for n in ast.parse(raw).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'contrastive')
        namespace = {'torch': torch, 'F': torch.nn.functional}
        exec(compile(ast.get_source_segment(raw, node), '<production-contrastive>', 'exec'), namespace)
        loss_module = types.ModuleType('train_dataset_indicator')
        loss_module.contrastive = namespace['contrastive']
        self.loss_patch = patch.dict(sys.modules, {'train_dataset_indicator': loss_module})
        self.loss_patch.start()
        self.addCleanup(self.loss_patch.stop)
        self.model = Model()
        self.signals = torch.randn(2, 8, 192)
        self.primary = torch.randn(2, 1536)
        self.secondary = torch.randn(2, 1536)

    def test_both_auxiliaries_reach_shared_trunk_and_own_head_only(self):
        receipt = PROOF.verify_semantic_gradient_routes(
            self.model, self.signals, [8, 8], self.primary, self.secondary)
        self.assertTrue(receipt['trunk_and_own_head_nonzero'])
        self.assertTrue(receipt['other_head_bridge_decoder_gradient_zero'])

    def test_actual_three_prefix_routes_have36_active_positions(self):
        prediction = self.model.predict(self.signals, [8, 8])
        self.assertEqual(tuple(prediction.shape), (2, 4608))
        prefix, mask = self.model.bridge(prediction)
        self.assertEqual(tuple(prefix.shape), (2, 512, 384))
        self.assertEqual((~mask).sum(1).tolist(), [36, 36])
        self.assertEqual(int(torch.count_nonzero(prefix[:, 36:])), 0)
        changed = PROOF.secondary_only_shuffle(prediction, [1, 0])
        other, other_mask = self.model.bridge(changed)
        self.assertTrue(torch.equal(prefix[:, :12], other[:, :12]))
        self.assertFalse(torch.equal(prefix[:, 12:24], other[:, 12:24]))
        self.assertTrue(torch.equal(prefix[:, 24:], other[:, 24:]))
        self.assertTrue(torch.equal(mask, other_mask))

    def test_secondary_control_rejects_nonpermutation_and_target_only_vectors(self):
        with self.assertRaisesRegex(ValueError, 'permutation'):
            PROOF.secondary_only_shuffle(torch.randn(2, 4608), [0, 0])
        with self.assertRaisesRegex(ValueError, 'primary1536'):
            PROOF.secondary_only_shuffle(self.secondary, [1, 0])

    def test_text_derived_labels_cannot_change_free_generation(self):
        receipt = PROOF.verify_target_free_generation(
            self.model, self.signals, [8, 8], self.primary, self.secondary)
        self.assertTrue(receipt['primary_and_secondary_target_perturbation_exact'])

    def test_adversarial_secondary_label_to_generation_leak_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'targets reached'):
            PROOF.verify_target_free_generation(
                Model(leaky=True), self.signals, [8, 8], self.primary, self.secondary)

    def test_identical_architecture_initialization_has_identical_complete_state(self):
        second = Model()
        for key in ['encoder', 'bridge', 'decoder']:
            self.assertEqual(tensor_hash(getattr(self.model, key)), tensor_hash(getattr(second, key)))
            self.assertEqual(sum(p.numel() for p in getattr(self.model, key).parameters()),
                             sum(p.numel() for p in getattr(second, key).parameters()))

    def test_calibration_equalizes_actual_vector_budget_and_preserves_state_rng(self):
        signals = torch.randn(32, 8, 192)
        first, second = torch.randn(32, 1536), torch.randn(32, 1536)
        before = tensor_hash(self.model.encoder)
        rng = torch.get_rng_state().clone()
        receipt = calibrate_semantic_weights(self.model, signals, [8] * 32, first, second)
        self.assertTrue(receipt['equal_head_shared_trunk_gradient_norms'])
        self.assertTrue(receipt['joint_shared_trunk_gradient_matches_baseline'])
        self.assertEqual(before, tensor_hash(self.model.encoder))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(receipt['rows'], 32)
        self.assertEqual(receipt['microbatch_size'], 8)

    def test_proof_fixture_drift_is_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'site changed'):
            PROOF.technical_source('def main(): pass')
        with self.assertRaisesRegex(ValueError, 'site changed'):
            PROOF.replace_once('same same', 'same', 'different')

    def test_actual_production_body_compiles_with_training32_only_fixture(self):
        from brainncm.dual_semantic36_training_source_20261203 import training_main
        original = training_main()
        source = PROOF.technical_source(original)
        compile(source, '<dual-semantic-training32>', 'exec')
        self.assertIn("full=phase=='technical_training32'", source)
        self.assertIn('COMPLETED_TECHNICAL4', source)
        self.assertNotIn('COMPLETED_FIXED40', source)
        self.assertIn('secondary_route_shuffled_epoch_', source)
        self.assertIn('models.semantic_coefficients', source)

    def test_no_implicit_submission_or_proof_weight_promotion(self):
        source = (ROOT / 'scripts/proof_dual_semantic36_20261203.py').read_text()
        self.assertNotIn('sbatch', source)
        self.assertIn('"weights_promoted": False', source)
        self.assertIn('"development_opened": False', source)
        self.assertIn('"protected_opened": False', source)
        self.assertIn('model_epoch_001.pt', source)
        self.assertIn('nll.shape != (ROWS, 9)', source)
        self.assertEqual(PROOF.BOUNDARIES, (2, 4))


if __name__ == '__main__':
    unittest.main()
