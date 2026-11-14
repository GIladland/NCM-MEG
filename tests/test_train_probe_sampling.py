import numpy as np
import pytest
from brainncm.train_probe_sampling import select_probe


def test_probe_is_repeatable_recording_balanced_and_without_replacement():
    groups=['a']*20+['b']*10+['c']*2
    selected=select_probe(groups,rows=12)
    assert np.array_equal(selected,select_probe(groups,rows=12))
    assert len(set(selected))==12 and selected.tolist()==sorted(selected.tolist())
    assert all(sum(groups[i]==g for i in selected)>=2 for g in set(groups))


def test_probe_does_not_silently_change_budget_or_recording_rules():
    with pytest.raises(ValueError,match='cannot derange'):select_probe(['a']*4+['b'],rows=4)
    with pytest.raises(ValueError,match='too many'):select_probe(['a']*4+['b']*4,rows=3)
