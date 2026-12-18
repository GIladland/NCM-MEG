import ast
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import varsity_campaign_20261205 as c

class VarsityBoundaries(unittest.TestCase):
    def test_only_three_frozen_recipes_and_three_fresh_paired_seeds(self):
        p=json.loads((ROOT/c.PLAN).read_text())
        self.assertEqual(set(p['recipes']),set(c.RECIPES))
        self.assertEqual(tuple(p['seeds']),c.SEEDS)
        self.assertEqual(len(c.RECIPES)*len(c.SEEDS),9)
        self.assertEqual(c.END,40*1387)

    def test_production_compositions_and_isolated_technical_fixture(self):
        from proof_ada8_t5seq12_temp16_20261205 import technical_source
        for recipe in c.RECIPES:
            source=c.source_for(recipe);compile(source,'<production>','exec')
            fixture=technical_source(source);compile(fixture,'<fixture>','exec')
            self.assertIn("full=phase=='technical_training32'",fixture)
            self.assertIn('COMPLETED_TECHNICAL4',fixture)
            self.assertIn('retain_model_checkpoint',source)
            self.assertIn("group=m['varsity_recipe']",source)
            self.assertNotIn('COMPLETED_TECHNICAL4',source)

    def test_production_numeric_ast_unchanged_except_wandb_group(self):
        from brainncm.balanced16_40_training_source_20261203 import training_main as ada
        from brainncm.dual_semantic36_training_source_20261203 import training_main as qwen
        from brainncm.ada8_t5seq12_temp16_worker_source_20261205 import training_main as t5
        for recipe,parent in zip(c.RECIPES,[ada,qwen,t5]):
            restored=c.source_for(recipe).replace("group=m['varsity_recipe']","group='principledNCMtests_v1'")
            self.assertEqual(ast.dump(ast.parse(restored)),ast.dump(ast.parse(parent())))

    def test_storage_reserves_all_epochs_resume_proof_atomic_and_headroom(self):
        size=500*2**20
        self.assertGreater(c.storage_need(size),size*(40+6))
        self.assertEqual(c.FLOOR,32*2**30)
        self.assertEqual(len(c.ENDS),12)
        self.assertEqual(c.ENDS[-1],55480)

    def test_unknown_recipe_fails_closed(self):
        with self.assertRaises(ValueError):c.source_for('new_recipe')

    def test_no_protected_or_scaling_scope(self):
        p=json.loads((ROOT/c.PLAN).read_text())
        self.assertFalse(p['protected_opened'])
        self.assertIn('Closed',p['selection']['test'])
        self.assertEqual(p['resources']['hard_project_GPU_requests_including_pending_held'],4)

if __name__=='__main__':unittest.main()
