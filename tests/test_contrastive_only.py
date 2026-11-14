import ast
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from brainncm.contrastive_only_source import transformed_main
from dispatch_ada_ablation_v2 import transformed_dispatch


class ContrastiveOnlyTests(unittest.TestCase):
    def test_cosine_removed_and_ADA_contrastive_retained(self):
        source = transformed_main()
        compile(source, '<contrastive-only>', 'exec')
        calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr=='cosine_similarity' for n in calls))
        self.assertEqual(sum(isinstance(n.func, ast.Name) and n.func.id=='contrastive' for n in calls),1)
        self.assertIn('target=ada[start:stop].to(device)',source)
        self.assertIn("loss=ce_weight*ce+weight*(2*cont+m['strict_weight']*strict)",source)

    def test_additional_trainer_keeps_original_budget_and_retry_transition(self):
        source = transformed_dispatch()
        compile(source,'<dispatcher-v2>','exec')
        self.assertIn("m['family']=='NAD_CONTRASTIVE'",source)
        self.assertIn('len(jobs) < 4',source)
        self.assertIn('request, record = next_request',source)
        self.assertIn("'submit-jobs/principled_model.sbatch'",source)


if __name__ == '__main__':
    unittest.main()
