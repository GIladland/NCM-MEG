import ast
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


class RepairTests(unittest.TestCase):
    def test_identical_values_reuse_prefix_despite_layout(self):
        import torch
        from brainncm.condition_identity import training_mean_prefix
        mean=torch.tensor([[1.,2.,3.]])
        values=mean.expand(16,-1).contiguous()
        prefix=torch.zeros(16,4,2);mask=torch.zeros(16,4,dtype=torch.bool)
        def forbidden(x):raise AssertionError('Identical condition was recomputed')
        p,m,same=training_mean_prefix(forbidden,values,mean,prefix,mask)
        self.assertIs(p,prefix);self.assertIs(m,mask);self.assertTrue(same)
        from brainncm.coarse_followup import rank_conditional_codes
        scores=[-.3-i/10 for i in range(12)]
        ranked=rank_conditional_codes(['letter']*12,scores,scores,[],[],list(range(12)))
        self.assertTrue(all(c['code_evidence_delta']==0 for c in ranked['candidates']))

    def test_null_and_changed_input_do_not_collapse_to_mean(self):
        import torch
        from brainncm.condition_identity import training_mean_prefix
        mean=torch.ones(1,3);values=mean.expand(16,-1).clone()
        prefix=torch.zeros(16,4,2);mask=torch.zeros(16,4,dtype=torch.bool)
        other=prefix+1;calls=[]
        def bridge(x):calls.append(x);return other,mask
        p,_,same=training_mean_prefix(bridge,values,mean,prefix,mask,force_null=True)
        self.assertFalse(same);self.assertIs(p,other)
        values[0,0]+=1e-5
        p,_,same=training_mean_prefix(bridge,values,mean,prefix,mask)
        self.assertFalse(same);self.assertIs(p,other);self.assertEqual(len(calls),2)

    def test_science_and_replay_boundaries_unchanged(self):
        from run_clean_sentence_repair import build_source
        s=build_source();pool=next(x for x in ast.walk(ast.parse(s)) if isinstance(x,ast.FunctionDef) and x.name=='pool')
        names={x.id for x in ast.walk(pool) if isinstance(x,ast.Name)}
        self.assertFalse(names & {'targets','references','held','target_codes','target_ada'})
        self.assertIn("if any(c['code_evidence_delta']!=0.",s)
        self.assertIn('assert_original_pool(route,maps)',s)
        self.assertIn('assert_native(native,archived)',s)
        self.assertLess(s.index("save(output/'TRAIN_ONLY_REPLAY_PASSED.json'"),s.index('held=MEGOnlyRows'))
        self.assertIn('for strength in [.5,1.]',s)


if __name__=='__main__':unittest.main()
