import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from brainncm.ada8_t5seq12_temp16_20261205 import (
    TOKENS, T5_WIDTH, PRIMARY_END, SECONDARY_END, PREDICTION_WIDTH,
    SequencePrefix, token_sequence_targets, load_target_cache, sha,
    secondary_route_shuffled_values,
)
from brainncm.future_o768_equal_12_20261125 import EqualMixedPrefix
from brainncm.ada_t5_sequence36_20261204 import SequencePrefix as OriginalSequencePrefix


class SequenceTests(unittest.TestCase):
    def test_production_body_preserves_losses_controls_and_retention(self):
        import ast
        import inspect
        from brainncm.ada8_t5seq12_temp16_worker_source_20261205 import (
            training_main, calculate_dev_objective, calculate_secondary_route_diagnostic,
        )
        source = training_main(); ast.parse(source)
        for required in ["models.semantic_losses(prediction,target,secondary_target)",
                         "models.semantic_coefficients['secondary']*secondary_cont",
                         "'weighted_secondary_contrastive'", 'retain_model_checkpoint(',
                         'COMPLETED_FIXED40', 'legacy_gate_pass(after,m)']:
            self.assertIn(required, source)
        # The helpers resolve the sequence cache and donor slice, not old Qwen.
        self.assertEqual(calculate_dev_objective.__globals__['__package__'], 'brainncm')
        self.assertIn(7680, [x for x in calculate_secondary_route_diagnostic.__code__.co_consts if isinstance(x, int)])

    def test_contextual_order_and_special_padding_invariance(self):
        hidden = torch.randn(2, 17, T5_WIDTH)
        attention = torch.ones(2, 17, dtype=torch.long)
        special = torch.zeros_like(attention)
        special[:, [0, 15]] = 1
        attention[:, 16] = 0
        targets = token_sequence_targets(hidden, attention, special)
        changed = hidden.clone(); changed[:, [0, 15, 16]] = 1e5
        self.assertTrue(torch.equal(targets, token_sequence_targets(changed, attention, special)))
        self.assertEqual(tuple(targets.shape), (2, TOKENS, T5_WIDTH))
        self.assertTrue(torch.allclose(targets.norm(dim=-1), torch.ones(2, TOKENS)))
        reversed_states = hidden.clone(); reversed_states[:, 1:15] = hidden[:, 1:15].flip(1)
        reversed_targets = token_sequence_targets(reversed_states, attention, special)
        self.assertTrue(torch.allclose(targets.flip(1), reversed_targets, atol=1e-6))

    def test_short_and_empty_sequences_are_explicit(self):
        hidden = torch.randn(1, 2, T5_WIDTH)
        target = token_sequence_targets(hidden, torch.ones(1, 2), torch.tensor([[0, 1]]))
        self.assertTrue(torch.equal(target[:, 0], target[:, -1]))
        with self.assertRaises(ValueError):
            token_sequence_targets(hidden, torch.ones(1, 2), torch.ones(1, 2))

    def test_allocation8_12_16_preserves_original_t5_and_isolates_routes(self):
        original = EqualMixedPrefix(82).eval()
        bridge = SequencePrefix(original, 82).eval()
        prediction = torch.randn(2, PREDICTION_WIDTH)
        full, mask = bridge(prediction)
        baseline, _ = OriginalSequencePrefix(original, 82).eval()(prediction)
        self.assertEqual(bridge.semantic.prefix_tokens, 8)
        self.assertEqual(bridge.side[-1].out_features, 16 * 384)
        self.assertTrue(torch.equal(full[:, 8:20], baseline[:, 12:24]))
        self.assertTrue((~mask).sum(1).eq(36).all())
        self.assertEqual(int(full[:, 36:].count_nonzero()), 0)
        changed = prediction.clone(); changed[:, PRIMARY_END+3*T5_WIDTH:PRIMARY_END+4*T5_WIDTH] += torch.randn(2, T5_WIDTH)
        other, _ = bridge(changed)
        self.assertFalse(torch.equal(full[:, 11], other[:, 11]))
        unchanged = [i for i in range(512) if i != 11]
        self.assertTrue(torch.equal(full[:, unchanged], other[:, unchanged]))
        null, _ = bridge(prediction, force_null=True)
        other_null, _ = bridge(torch.randn_like(prediction), force_null=True)
        dropout, _ = bridge(prediction, dropout_mask=torch.ones(2, dtype=torch.bool))
        self.assertTrue(torch.equal(null, other_null))
        self.assertTrue(torch.equal(null, dropout))
        with self.assertRaises(ValueError):
            bridge(prediction, dropout_mask=torch.ones(2))

    def test_generation_gradient_reaches_every_sequence_slot(self):
        bridge = SequencePrefix(EqualMixedPrefix(82), 82)
        prediction = torch.randn(2, PREDICTION_WIDTH, requires_grad=True)
        prefix, _ = bridge(prediction)
        prefix[:, 8:20].square().mean().backward()
        grad = prediction.grad[:, PRIMARY_END:SECONDARY_END].reshape(2, TOKENS, T5_WIDTH)
        self.assertTrue((grad.norm(dim=-1) > 0).all())
        self.assertEqual(int(prediction.grad[:, :PRIMARY_END].count_nonzero()), 0)
        self.assertEqual(int(prediction.grad[:, SECONDARY_END:].count_nonzero()), 0)

    def test_route_donor_changes_only_meg_predicted_sequence(self):
        prediction = torch.randn(4, PREDICTION_WIDTH)
        mixed = secondary_route_shuffled_values(prediction, [1, 0, 3, 2])
        self.assertTrue(torch.equal(mixed[:, :PRIMARY_END], prediction[:, :PRIMARY_END]))
        self.assertTrue(torch.equal(mixed[:, SECONDARY_END:], prediction[:, SECONDARY_END:]))
        self.assertTrue(torch.equal(mixed[:, PRIMARY_END:SECONDARY_END], prediction[[1, 0, 3, 2], PRIMARY_END:SECONDARY_END]))
        with self.assertRaises(ValueError):
            secondary_route_shuffled_values(prediction, [0, 0, 1, 2])

    def test_identity_join_and_cache_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            values = np.random.default_rng(82).normal(size=(3, TOKENS, T5_WIDTH)).astype(np.float32)
            values /= np.linalg.norm(values, axis=-1, keepdims=True)
            np.save(folder/'values.npy', values); np.save(folder/'ids.npy', [2, 0, 1]); np.save(folder/'base.npy', [0, 1, 2])
            descriptor = {}
            for field, name in [('path', 'values.npy'), ('row_ids_path', 'ids.npy'), ('base_row_ids_path', 'base.npy')]:
                descriptor[field] = str(folder/name)
                descriptor[{'path': 'sha256', 'row_ids_path': 'row_ids_sha256', 'base_row_ids_path': 'base_row_ids_sha256'}[field]] = sha(folder/name)
            array, mapping = load_target_cache(descriptor)
            self.assertEqual(mapping.tolist(), [1, 2, 0])
            with (folder/'values.npy').open('ab') as stream:
                stream.write(b'tamper')
            with self.assertRaises(ValueError):
                load_target_cache(descriptor)


if __name__ == '__main__':
    unittest.main()
