import pytest
import torch
from brainncm.coarse_code_branching import choose_coarse_code,rank_pool
from brainncm.lexical_candidate_ranking import rank_candidates


def test_only_prescribed_first_level_position_changes_and_zero_is_identity():
    logits=torch.tensor([[[4.,3.,2.,1.]]*4])
    base=logits.argmax(-1)
    assert torch.equal(choose_coarse_code(logits,2,0),base)
    branch=choose_coarse_code(logits,2,2)
    assert branch.tolist()==[[0,0,2,0]]
    ties=torch.ones(1,4,5)
    assert choose_coarse_code(ties,0,1).tolist()==[[1,0,0,0]]
    with pytest.raises(ValueError):choose_coarse_code(logits,4,1)


def test_original_anchor_scores_and_ties_are_preserved():
    texts=['apple apple','table','letter','clear']
    logps=[-1.,-2.,-2.,-2.];evidence=[.1,.3,.2,.0];vocab=['apple','table','letter','clear']
    old=rank_candidates(texts,logps,evidence,vocab)
    new=rank_pool(texts,logps,evidence,vocab,list(range(4)))
    assert (new['control_index'],new['lexical_index'])==(old['control_index'],old['lexical_index'])
    for a,b in zip(old['candidates'],new['candidates']):
        assert a['control_score']==b['control_score'] and a['lexical_score']==b['lexical_score']
    tied=rank_pool(['apple']*12,[-1.]*12,[0.],['apple'],list(range(12)))
    assert tied['control_index']==tied['lexical_index']==0
