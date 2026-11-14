import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_clean_sentence_night import build_source


def test_new_pool_cannot_read_references_and_retains_training_replay_gate():
    source=build_source()
    tree=ast.parse(source)
    pool=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='pool')
    names={n.id for n in ast.walk(pool) if isinstance(n,ast.Name)}
    assert not names & {'targets','references','held','target_ada','train_codes','held_codes'}
    assert source.index("save(output/'TRAIN_ONLY_REPLAY_PASSED.json'")<source.index('held=MEGOnlyRows')
    assert source.index('assert_native(native,archived)')<source.index('route,maps=routes(prediction')
    assert source.index('assert_original_pool(route,maps)')<source.index('run=wandb.init')
    assert 'ids=[227,228]' in source
    assert "for strength in [.5,1.]" in source


def check_original_pool_gate(tmp_path):
    import clean_sentence_night as module
    candidates=[{'text':str(i),'proposal':{'i':i},'generated_codes':[i],'code_mean_logp':-.5} for i in range(12)]
    old={'control_text':'0','control_index':0,'candidates':candidates}
    current={**old,'baseline_text':'0','baseline_index':0,'candidates':candidates+copy.deepcopy(candidates[:2])}
    path=tmp_path/'pool.json'
    path.write_text(json.dumps({'routes':{'matched':[old]*400},'maps':{'order':[0,1]}}))
    original=module.POOL
    module.POOL=path
    routes={'matched':[copy.deepcopy(current) for _ in range(400)]}
    module.assert_original_pool(routes,{'order':[0,1]})
    with unittest.TestCase().assertRaises(ValueError):module.assert_original_pool(routes,{'order':[1,0]})
    routes['matched'][1]['candidates'][0]['generated_codes']=[99]
    with unittest.TestCase().assertRaises(ValueError):module.assert_original_pool(routes,{'order':[0,1]})
    routes['matched'][1]=copy.deepcopy(current)
    routes['matched'][1]['baseline_index']=3
    with unittest.TestCase().assertRaises(ValueError):module.assert_original_pool(routes,{'order':[0,1]})
    routes['matched'][1]=copy.deepcopy(current)
    routes['matched'][1]['candidates'][0]['code_mean_logp']=-.7
    with unittest.TestCase().assertRaises(ValueError):module.assert_original_pool(routes,{'order':[0,1]})
    module.POOL=original


def test_frozen_metric_report_distinguishes_generated_and_recovered_vocabulary():
    from report_clean_sentence_night import measures
    result=measures({'matched':['letter door']*400,'shuffled':['letter door']*400},['letter window']*400)
    r=result['matched']
    assert r['distinct_generated_content_words']==2
    assert r['different_words_hit']==1
    assert r['words_hit']==400
    assert r['collapse']['unique_outputs']==1
    assert r['matched_minus_this_control']['f1_content']==0


class CleanSentenceNightTests(unittest.TestCase):
    def test_reference_boundary(self):
        test_new_pool_cannot_read_references_and_retains_training_replay_gate()

    def test_replay_mutation_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            check_original_pool_gate(Path(folder))

    def test_recovered_vocabulary(self):
        test_frozen_metric_report_distinguishes_generated_and_recovered_vocabulary()

    def test_guidance_zero_and_equal_conditions_cancel(self):
        import torch
        from brainncm.coarse_followup import first_level_logits
        cond=torch.tensor([[[1.,2.,3.]]]);null=torch.tensor([[[0.,2.,4.]]])
        self.assertTrue(torch.equal(first_level_logits(cond,null,strength=0.),cond))
        self.assertTrue(torch.equal(first_level_logits(cond,cond,strength=1.),cond))
        self.assertTrue(torch.equal(first_level_logits(cond,null,strength=1.),torch.tensor([[[2.,2.,2.]]])))
        with self.assertRaises(ValueError):first_level_logits(cond,null,strength=2.)

    def test_contrastive_score_prefers_input_specific_candidate(self):
        from brainncm.coarse_followup import rank_conditional_codes
        texts=['clear','letter']+['room']*10
        conditional=[-.1,-.4]+[-2.]*10
        background=[-.1,-1.4]+[-2.]*10
        r=rank_conditional_codes(texts,conditional,background,[],[],list(range(12)))
        self.assertEqual(r['control_index'],1)
        self.assertAlmostEqual(r['candidates'][1]['code_evidence_delta'],1.)
        same=rank_conditional_codes(texts,conditional,conditional,[],[],list(range(12)))
        self.assertEqual(same['control_index'],0)
        self.assertTrue(all(c['code_evidence_delta']==0. for c in same['candidates']))


if __name__=='__main__':
    unittest.main()
