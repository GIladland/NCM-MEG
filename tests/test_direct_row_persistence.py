from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_direct_row_persistence import summarize_flags, permutation_summary


def test_persistence_is_by_input_row_not_global_epoch_rate():
    fixed=np.zeros((8,12),dtype=bool);fixed[:,:3]=True
    rotating=np.zeros_like(fixed)
    for epoch in range(8):rotating[epoch,np.arange(3)+3*(epoch%4)]=True
    assert fixed.sum()==rotating.sum()
    assert summarize_flags(fixed)['always']==3
    assert summarize_flags(rotating)['always']==0


def test_recording_null_does_not_mistake_group_effect_for_row_persistence():
    flags=np.array([[True,True,False,False]]*8)
    result=permutation_summary({'flag':flags},['a','a','b','b'],draws=40)
    assert result['flag']['always']['observed']==2
    assert result['flag']['always']['null_mean']==2
    assert result['flag']['always']['descriptive_upper_tail_fraction']==1
