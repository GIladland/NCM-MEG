import math
import pytest
from brainncm.duration_matched_control import duration_derangement
from brainncm.frozen_text_metrics import row_metrics, aggregate


def test_duration_map_is_deranged_stable_and_preserves_recordings():
    durations=[100.,1.,101.,2.,102.,7.,7.]
    groups=['a']*5+['b']*2
    mapping,mode=duration_derangement(durations,groups)
    assert sorted(mapping)==list(range(7))
    assert all(i!=j and groups[i]==groups[j] for i,j in enumerate(mapping))
    assert mapping==duration_derangement(durations,groups)[0]
    assert mode=='within_recording'
    with pytest.raises(ValueError):duration_derangement([1.,2.],['a','b'])
    assert duration_derangement([1.,2.],['a','b'],allow_global=True)==([1,0],'training_only_global')


def test_bleu_brevity_rouge_and_word_f1_have_explicit_tokenization():
    x=row_metrics('apple','apple table')
    assert x['bleu1_sentence']==pytest.approx(math.exp(-1))
    assert x['rouge1_f1']==pytest.approx(2/3)
    x=row_metrics("it's",'it')
    assert x['f1_words']==0 and x['rouge1_f1']==pytest.approx(2/3)
    assert row_metrics('','apple')['bleu1_sentence']==0


def test_zero_content_references_remain_in_the_denominator():
    rows=[row_metrics('apple','apple'),row_metrics('it is','it is')]
    x=aggregate(rows,[0,1])
    assert x['rows']==2 and x['f1_content']==.5 and x['rows_hit']==1
