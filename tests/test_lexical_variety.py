import pytest
import torch
from brainncm.lexical_variety import training_idf,rank_weighted_pool,choose_extended_coarse
from brainncm.coarse_code_branching import rank_pool,choose_coarse_code

def test_document_frequency_counts_sentences_and_balances_common_words():
    d=training_idf(['common rare rare','common rare','common','common'],['common','rare'])
    assert d['document_frequencies']==[4,2]
    assert d['weights']==[0.,2.]
    with pytest.raises(ValueError):training_idf(['common rare','common rare'],['common'])

def test_uniform_weights_reproduce_original_and_zero_evidence_cannot_reward_length():
    texts=['common','rare','common rare','rare rare'];logps=[-1.]*4;evidence=[.4,.3];vocab=['common','rare'];proposals=list(range(4))
    old=rank_pool(texts,logps,evidence,vocab,proposals)
    same=rank_weighted_pool(texts,logps,evidence,vocab,proposals,[1.,1.])
    assert same['lexical_index']==old['lexical_index']
    assert [r['lexical_score'] for r in same['candidates']]==[r['lexical_score'] for r in old['candidates']]
    balanced=rank_weighted_pool(texts,logps,evidence,vocab,proposals,[0.,2.])
    assert balanced['lexical_index']==1
    null=rank_weighted_pool(texts,logps,[0.,0.],vocab,proposals,[0.,2.])
    assert null['lexical_index']==null['control_index']==0
    assert all(c['lexical_idf_mean_delta']==0. for c in null['candidates'])

def test_top5_extension_preserves_old_branches_and_changes_one_position():
    logits=torch.tensor([[[9.,8.,7.,6.,5.,4.]]*4])
    for rank in range(3):
        for p in range(4):assert torch.equal(choose_extended_coarse(logits,p,rank),choose_coarse_code(logits,p,rank))
    assert choose_extended_coarse(logits,2,4).tolist()==[[0,0,4,0]]
    assert choose_extended_coarse(torch.ones(1,4,6),0,3).tolist()==[[3,0,0,0]]
    with pytest.raises(ValueError):choose_extended_coarse(logits,0,5)
