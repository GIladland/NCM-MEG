from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_cross_run_persistence import overlap_null,project_common_rows,event_flags


def test_all_row_collapse_does_not_overflow_or_create_spurious_overlap():
    flags=np.zeros((2,400),dtype=bool);flags[0]=True;flags[1,:71]=True
    observed,expected,_=overlap_null(flags,['group']*400,draws=10)
    assert observed[0,0]==400
    assert observed[0,1]==71
    assert expected[0,1]==71


def test_overlap_null_preserves_recording_effects():
    flags=np.array([[True,True,False,False],[True,True,False,False]])
    observed,expected,bounds=overlap_null(flags,['a','a','b','b'],draws=30)
    assert observed[0,1]==expected[0,1]==2
    assert bounds[:,0,1].tolist()==[2.,2.]


def test_exact_common_row_projection_uses_recording_and_rejects_ambiguity():
    p={'epoch':50,'targets':['same','same'],'groups':['g1','g2'],'outputs':{'matched':['one','two']}}
    assert project_common_rows(p,[('g2','same')])['outputs']['matched']==['two']
    with pytest.raises(ValueError,match='missing'):project_common_rows(p,[('g3','same')])
    p['groups']=['g1','g1']
    with pytest.raises(ValueError,match='ambiguous'):project_common_rows(p,[('g1','same')])


def test_no_hit_does_not_mean_mode_collapse():
    p={'targets':['the window broke']*3,'outputs':{'matched':['the garden','the murder','the window']}}
    flags=event_flags(p,2)
    assert flags['mode'].tolist()==[False]*3
    assert flags['hit'].tolist()==[False,False,True]
