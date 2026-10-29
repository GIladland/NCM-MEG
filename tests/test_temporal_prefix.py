import unittest

import torch

from brainncm.temporal_prefix import TemporalMEGPrefix


class TemporalMEGPrefixTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(82)
        self.model = TemporalMEGPrefix(
            input_dim=8, resampler_dim=16, prefix_dim=6,
            active_tokens=4, prefix_len=10,
        ).eval()
        self.sequence = torch.randn(2, 7, 8)
        self.mask = torch.tensor(
            [[False, False, False, False, True, True, True],
             [False, False, False, False, False, True, True]]
        )

    def test_shape_mask_and_padding(self):
        prefix, mask = self.model(self.sequence, self.mask)
        self.assertEqual(prefix.shape, (2, 10, 6))
        self.assertEqual(mask.shape, (2, 10))
        self.assertFalse(mask[:, :4].any())
        self.assertTrue(mask[:, 4:].all())
        self.assertTrue(torch.equal(prefix[:, 4:], torch.zeros_like(prefix[:, 4:])))

    def test_padding_values_do_not_change_prefix(self):
        changed = self.sequence.clone()
        changed[self.mask] = torch.randn_like(changed[self.mask]) * 1000
        first, _ = self.model(self.sequence, self.mask)
        second, _ = self.model(changed, self.mask)
        torch.testing.assert_close(first, second)

    def test_temporal_order_changes_prefix(self):
        changed = self.sequence.clone()
        changed[0, :4] = changed[0, :4].flip(0)
        first, _ = self.model(self.sequence, self.mask)
        second, _ = self.model(changed, self.mask)
        self.assertFalse(torch.allclose(first[0], second[0]))

    def test_null_route_is_input_independent(self):
        first, _ = self.model(self.sequence, self.mask, force_null=True)
        second, _ = self.model(self.sequence * 17, self.mask, force_null=True)
        torch.testing.assert_close(first, second)

    def test_condition_dropout_and_gradients(self):
        active = self.model.resample(self.sequence, self.mask)
        conditioned = self.model.condition(
            active, dropout_mask=torch.tensor([True, False])
        )
        torch.testing.assert_close(conditioned[0], self.model.null_tokens[0])
        loss = conditioned[1].square().mean()
        loss.backward()
        self.assertTrue(any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for name, parameter in self.model.named_parameters()
            if name != "null_tokens"
        ))

    def test_empty_memory_rejected(self):
        bad = self.mask.clone()
        bad[0] = True
        with self.assertRaises(ValueError):
            self.model(self.sequence, bad)


if __name__ == "__main__":
    unittest.main()
