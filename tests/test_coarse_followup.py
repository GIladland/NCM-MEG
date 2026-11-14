import pytest
import torch
from brainncm.coarse_followup import first_level_logits, rank_conditional_codes


def test_coarse_guidance_changes_only_input_difference_and_zero_is_identity():
    cond=torch.tensor([[[1.,2.,3.]]]);null=torch.tensor([[[0.,2.,4.]]])
    assert torch.equal(first_level_logits(cond,null,strength=0.),cond)
    assert torch.equal(first_level_logits(cond,cond,strength=1.),cond)
    assert torch.equal(first_level_logits(cond,null,strength=1.),torch.tensor([[[2.,2.,2.]]]))
    with pytest.raises(ValueError):first_level_logits(cond,null,strength=2.)


def test_conditional_code_evidence_prefers_input_specific_over_generic_likelihood():
    texts=['clear','letter']+['room']*10
    conditional=[-.1,-.4]+[-2.]*10
    background=[-.1,-1.4]+[-2.]*10
    result=rank_conditional_codes(texts,conditional,background,[0.,0.,0.],
                                  ['clear','letter','room'],list(range(12)))
    assert result['lexical_index']==1
    assert result['candidates'][0]['code_evidence_delta']==0.
    assert result['candidates'][1]['code_evidence_delta']==pytest.approx(1.)
    same=rank_conditional_codes(['letter']*12,conditional,conditional,[0.],['letter'],list(range(12)))
    assert same['lexical_index']==0
    assert all(c['code_evidence_delta']==0. for c in same['candidates'])
    with pytest.raises(ValueError):rank_conditional_codes(texts[:4],conditional[:4],background[:4],[0.],['letter'],list(range(4)))
