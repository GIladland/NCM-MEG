import inspect
import pytest
from brainncm.lexical_candidate_ranking import rank_candidates


def test_lexical_evidence_changes_selection_without_reference_or_added_words():
    candidates=['the window','the murder','the window','the murder']
    selected=rank_candidates(candidates,[-1.,-1.,-1.,-1.],[-2.,3.],['window','murder'])
    assert selected['control_index']==0
    assert selected['lexical_index']==1
    assert selected['lexical_text'] in candidates
    assert set(inspect.signature(rank_candidates).parameters)=={'texts','code_log_probabilities','lexical_delta','vocabulary'}


def test_zero_evidence_matches_control_and_repeats_cannot_earn_more_lexical_reward():
    candidates=['murder murder','murder','the window','the window']
    selected=rank_candidates(candidates,[-1.]*4,[0.,0.],['window','murder'])
    assert selected['control_index']==selected['lexical_index']==1
    nonzero=rank_candidates(candidates,[-1.]*4,[0.,2.],['window','murder'])
    assert nonzero['candidates'][0]['lexical_mean_delta']==nonzero['candidates'][1]['lexical_mean_delta']
    assert nonzero['lexical_index']==1


def test_ties_are_stable_and_invalid_evidence_fails_closed():
    result=rank_candidates(['murder']*4,[-1.]*4,[1.],['murder'])
    assert result['control_index']==result['lexical_index']==0
    with pytest.raises(ValueError,match='nonfinite'):
        rank_candidates(['murder']*4,[-1.]*4,[float('nan')],['murder'])
    with pytest.raises(ValueError,match='four'):
        rank_candidates(['murder'],[-1.],[1.],['murder'])


def test_shuffled_meg_moves_the_pool_and_prediction_together():
    texts=['the murder','the window','the murder','the window']
    rows=[rank_candidates(texts,[-1.]*4,d,['murder','window']) for d in [[4.,-4.],[-4.,4.]]]
    shuffled=[rows[i] for i in [1,0]]
    assert [x['lexical_text'] for x in shuffled]==['the window','the murder']
