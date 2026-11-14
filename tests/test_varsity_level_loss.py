import unittest
import torch
import torch.nn.functional as F
from scripts.diagnose_varsity_level_loss import LEVELS, level_row_nll


class LevelLossTests(unittest.TestCase):
    def test_position_weighted_reconstruction(self):
        torch.manual_seed(82)
        logits = torch.randn(3, 200, 7)
        labels = torch.randint(7, (3, 200))
        levels = level_row_nll(logits, labels)
        reconstructed = (levels * torch.tensor(LEVELS) / 200).sum(1).mean()
        expected = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        torch.testing.assert_close(reconstructed, expected)

    def test_meg_assignment_effect_with_fixed_labels(self):
        labels = torch.tensor([[0] * 200, [1] * 200])
        before = labels.clone()
        logits = torch.zeros(2, 200, 2)
        logits[0, :, 0] = 3
        logits[1, :, 1] = 3
        matched = level_row_nll(logits, labels)
        shuffled = level_row_nll(logits.flip(0), labels)
        torch.testing.assert_close(shuffled - matched, torch.full((2, 9), 3.))
        torch.testing.assert_close(level_row_nll(logits.clone(), labels), matched)
        self.assertTrue(torch.equal(labels, before))

    def test_missing_first_level_is_rejected(self):
        with self.assertRaises(ValueError):
            level_row_nll(torch.zeros(2, 196, 3), torch.zeros(2, 196, dtype=torch.long))


if __name__ == '__main__':
    unittest.main()
