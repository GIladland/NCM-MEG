import ast
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.conditioning_code_corruption import LEVELS, corrupt_conditioning_codes
from brainncm.code_corruption_runtime import Models
from brainncm.no_ada_runtime import Models as NoADAModels, Rows
from brainncm.code_corruption_source import transformed_main


class CorruptionTests(unittest.TestCase):
    def test_zero_probability_is_bitwise_baseline_and_rng_neutral(self):
        labels = torch.arange(200).remainder(17)[None].long()
        before = torch.get_rng_state().clone()
        result, rates = corrupt_conditioning_codes(labels, [17]*9, 0)
        self.assertTrue(torch.equal(result, labels))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(all(v == 0 for v in rates.values()))

    def test_full_probability_changes_only_conditioning_levels_and_keeps_labels(self):
        labels = torch.zeros(4, 200, dtype=torch.long)
        original = labels.clone()
        sizes = list(range(2, 11))
        result, rates = corrupt_conditioning_codes(labels, sizes, 1)
        self.assertTrue(torch.equal(labels, original))
        self.assertTrue((result[:, :152] != labels[:, :152]).all())
        self.assertTrue(torch.equal(result[:, 152:], labels[:, 152:]))
        self.assertEqual(rates['conditioning_code_corruption_fraction'], 1)
        offset = 0
        for level, length in enumerate(LEVELS):
            self.assertTrue((result[:, offset:offset+length] < sizes[level]).all())
            self.assertEqual(rates[f'conditioning_code_corruption_level{level}_fraction'], float(level < 8))
            offset += length

    def test_realized_probability_and_exact_checkpoint_rng_replay(self):
        labels = torch.zeros(2048, 200, dtype=torch.long)
        state = torch.get_rng_state().clone()
        first, rates = corrupt_conditioning_codes(labels, [4096]*9)
        after = torch.get_rng_state().clone()
        torch.set_rng_state(state)
        second, again = corrupt_conditioning_codes(labels, [4096]*9)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(after, torch.get_rng_state()))
        self.assertEqual(rates, again)
        self.assertLess(abs(rates['conditioning_code_corruption_fraction']-.1), .003)

    def test_wrong_shape_dtype_and_codebook_id_fail_closed(self):
        for labels, sizes in [(torch.zeros(2, 199).long(), [4]*9),
                              (torch.zeros(2, 200), [4]*9),
                              (torch.full((2, 200), 4).long(), [4]*9)]:
            with self.assertRaises(ValueError):
                corrupt_conditioning_codes(labels, sizes)

    def test_eval_and_no_grad_diagnostics_use_clean_baseline_path(self):
        model = object.__new__(Models)
        model.decoder = SimpleNamespace(training=False)
        with patch.object(NoADAModels, 'logits', return_value='clean') as base:
            self.assertEqual(model.logits(None, None), 'clean')
            model.decoder.training = True
            with torch.no_grad():
                self.assertEqual(model.logits(None, None), 'clean')
            self.assertEqual(base.call_count, 2)

    def test_training_forward_consumes_corruption_but_never_replaces_labels(self):
        model = object.__new__(Models)
        model.no_ada_family = 'NAD_COMBINED'
        model.device = torch.device('cpu')
        model.decoder = SimpleNamespace(training=True)
        model.vq = SimpleNamespace(vq=SimpleNamespace(embeddings=[SimpleNamespace(num_embeddings=17)]*9))
        model.bridge = lambda prediction, **kwargs: (torch.ones(2, 24, 3), torch.zeros(2, 24).bool())
        helper = SimpleNamespace(inputs_from_codes=lambda vq, codes, net: (codes.float(), codes))
        labels = torch.zeros(2, 200, dtype=torch.long)
        with patch.dict(sys.modules, {'train_validation_pilot': helper}), \
             patch('brainncm.code_corruption_runtime.corrupt_conditioning_codes',
                   side_effect=lambda labels,sizes: corrupt_conditioning_codes(labels,sizes,1)), \
             patch('brainncm.code_corruption_runtime.forward_with_soft_prefix', side_effect=lambda net,inputs,*args: inputs):
            logits, _ = model.logits(torch.zeros(2, 3072), labels)
        self.assertTrue((logits[:, :152] != 0).all())
        self.assertEqual(int(labels.sum()), 0)
        self.assertEqual(int(logits[:, 152:].sum()), 0)

    def test_no_ada_and_no_teacher_input_generation_interfaces_preserved(self):
        source = transformed_main()
        ast.parse(source)
        names = {n.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Name)}
        self.assertFalse({'semantic', 'target_ada', 'contrastive'} & names)
        self.assertIn('nll,ns=models.nll(logits,teacher)', source)
        self.assertIn('conditioning_code_corruption', source)
        self.assertNotIn('self.ada', inspect.getsource(Rows))
        self.assertIs(Models.generate, NoADAModels.generate)

    def test_capability_control_override_is_full_development_only(self):
        import train_code_corruption as trainer
        def original(*args):
            return {'strict_f1': {'matched': .02, 'frequency_prior': .08,
                'shuffled': .01, 'circular': .005, 'duration_matched': .003,
                'absent': 0., 'mean_prediction': .004},
                'margin': -.06, 'worst_control': 'frequency_prior', 'worst_control_f1': .08}
        with patch.object(trainer.original, 'score_outputs', side_effect=original):
            full = trainer.score_outputs({}, ['']*278, [])
            fitted = trainer.score_outputs({}, ['']*32, [])
        self.assertEqual(full['worst_control'], 'shuffled')
        self.assertEqual(full['margin'], .01)
        self.assertEqual(full['strict_f1']['frequency_prior'], .08)
        self.assertEqual(full['legacy_frequency_inclusive_margin'], -.06)
        self.assertEqual(fitted['worst_control'], 'frequency_prior')


if __name__ == '__main__':
    unittest.main()
