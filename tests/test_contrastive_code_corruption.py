import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.conditioning_code_corruption import corrupt_conditioning_codes
from brainncm.contrastive_code_corruption_runtime import Models
from brainncm.contrastive_code_corruption_source import transformed_main
from brainncm.principled_runtime import Models as PrincipledModels
from dispatch_contrastive_code_corruption import has_capacity


class FrozenVQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1), requires_grad=False)
        self.vq = SimpleNamespace(embeddings=[SimpleNamespace(num_embeddings=17)] * 9)


def fake_model():
    model = object.__new__(Models)
    model.device = torch.device('cpu')
    model.decoder = SimpleNamespace(training=True)
    model.vq = FrozenVQ()
    model.bridge = lambda prediction, **kwargs: (
        torch.ones(len(prediction), 24, 3), torch.zeros(len(prediction), 24).bool())
    return model


class ContrastiveCorruptionTests(unittest.TestCase):
    def test_objective_retains_ADA_contrastive_and_clean_teacher_labels(self):
        source = transformed_main()
        compile(source, '<contrastive-cc10>', 'exec')
        calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr == 'cosine_similarity' for n in calls))
        self.assertEqual(sum(isinstance(n.func, ast.Name) and n.func.id == 'contrastive' for n in calls), 1)
        self.assertIn("loss=ce_weight*ce+weight*(2*cont+m['strict_weight']*strict)", source)
        self.assertIn('target=ada[start:stop].to(device)', source)
        self.assertIn('nll,ns=models.nll(logits,teacher)', source)
        self.assertIn('epoch_loss_dynamics_row(', source)
        self.assertIn('sampled_loss_dynamics_row(', source)
        self.assertIn('models.corruption_telemetry.items()', source)

    def test_corruption_changes_conditioning_only_including_null_rows(self):
        model = fake_model()
        labels = torch.zeros(2, 200, dtype=torch.long)
        original = labels.clone()
        captured = {}
        def bridge(prediction, **kwargs):
            captured.update(kwargs)
            return torch.ones(2, 24, 3), torch.zeros(2, 24).bool()
        model.bridge = bridge
        helper = SimpleNamespace(inputs_from_codes=lambda vq, codes, net: (codes.float(), codes))
        with patch.dict(sys.modules, {'train_validation_pilot': helper}), \
             patch('brainncm.contrastive_code_corruption_runtime.corrupt_conditioning_codes',
                   side_effect=lambda labels, sizes: corrupt_conditioning_codes(labels, sizes, 1)), \
             patch('brainncm.contrastive_code_corruption_runtime.forward_with_soft_prefix',
                   side_effect=lambda net, inputs, *args: inputs):
            logits, _ = model.logits(torch.zeros(2, 3072), labels, force_null=True)
        self.assertTrue(torch.equal(labels, original))
        self.assertTrue((logits[:, :152] != 0).all())
        self.assertTrue((logits[:, 152:] == 0).all())
        self.assertTrue(captured['force_null'])
        self.assertEqual(model.corruption_telemetry['conditioning_code_corruption_fraction'], 1)
        self.assertFalse(model.vq.weight.requires_grad)

    def test_eval_and_no_grad_are_clean_and_rng_neutral(self):
        model = fake_model()
        before = torch.get_rng_state().clone()
        with patch.object(PrincipledModels, 'logits', return_value='clean') as base, \
             patch('brainncm.contrastive_code_corruption_runtime.corrupt_conditioning_codes') as corrupt:
            model.decoder.training = False
            self.assertEqual(model.logits(None, None), 'clean')
            model.decoder.training = True
            with torch.no_grad():
                self.assertEqual(model.logits(None, None), 'clean')
            corrupt.assert_not_called()
            self.assertEqual(base.call_count, 2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_accidental_codebook_unfreeze_fails_before_training_forward(self):
        model = fake_model()
        model.vq.weight.requires_grad_(True)
        helper = SimpleNamespace(inputs_from_codes=lambda *args: None)
        with patch.dict(sys.modules, {'train_validation_pilot': helper}):
            with self.assertRaisesRegex(ValueError, 'frozen'):
                model.logits(torch.zeros(2, 3072), torch.zeros(2, 200).long())

    def test_generation_and_clean_loss_reduction_are_inherited_unchanged(self):
        self.assertIs(Models.generate, PrincipledModels.generate)
        self.assertIs(Models.nll, PrincipledModels.nll)
        self.assertIs(Models.aggregate_nll, PrincipledModels.aggregate_nll)

    def test_capacity_gates_keep_frequency_control_while_development_uses_capability_policy(self):
        import train_contrastive_code_corruption as trainer
        def original(*args):
            return {'strict_f1': {'matched': .02, 'frequency_prior': .08,
                'shuffled': .01, 'circular': .005, 'duration_matched': .003,
                'absent': 0., 'mean_prediction': .004},
                'margin': -.06, 'worst_control': 'frequency_prior', 'worst_control_f1': .08}
        with patch.object(trainer.original, 'score_outputs', side_effect=original):
            full = trainer.score_outputs({}, [''] * 278, [])
            fitted = trainer.score_outputs({}, [''] * 32, [])
        self.assertEqual(full['worst_control'], 'shuffled')
        self.assertEqual(full['margin'], .01)
        self.assertEqual(full['legacy_frequency_inclusive_margin'], -.06)
        self.assertEqual(fitted['worst_control'], 'frequency_prior')

    def test_global_admission_counts_the_existing_lanes(self):
        self.assertTrue(has_capacity([('1', 'NAD_existing'), ('2', 'NAD_dual')]))
        self.assertFalse(has_capacity([(str(i), 'NAD_arm') for i in range(3)]))
        self.assertFalse(has_capacity([(str(i), 'PNT_arm') for i in range(4)]))
        self.assertTrue(has_capacity([('1', 'PNT_existing'), ('2', 'NAD_dual'), ('3', 'NAD_existing')]))


if __name__ == '__main__':
    unittest.main()
