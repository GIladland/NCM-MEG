from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_persistent_row_rescue import slice_summary


def test_unique_but_wrong_is_not_a_content_rescue():
    panel={'targets':['the window broke','the window broke'],
           'outputs':{'matched':['murder murder','the garden']}}
    result=slice_summary(panel,[0,1])
    assert result['rows_hit']==0
    assert result['escaped_collision_without_hit']==2
    assert result['hit_and_no_collision_or_repetition']==0


def test_mode_counts_are_from_the_full_panel_not_only_the_error_slice():
    panel={'targets':['the window broke']*6,'outputs':{'matched':['the window']*5+['the garden']}}
    result=slice_summary(panel,[0])
    assert result['rows_hit']==1
    assert result['mode_collision_rows']==1
    assert result['hit_and_no_collision_or_repetition']==0
