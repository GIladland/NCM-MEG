import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rescue_tracker',ROOT/'scripts/monitor_persistent_content_rescue.py')
tracker=importlib.util.module_from_spec(spec);spec.loader.exec_module(tracker)


def panel():
    texts=['That is very clear']*400
    texts[0]='apple'
    texts[1]='apple apple'
    texts[3]='orange knife'
    texts[100]='apple'
    return {'update':60000,'epoch':43,'targets':['apple table']*400,'groups':['recording']*400,
        'outputs':{c:list(texts) for c in ['matched','circular','shuffled','absent','mean_prediction','frequency_prior']}}


def test_content_free_diversity_escape_is_not_a_rescue():
    d=tracker.summarize(panel(),list(range(71)),{399})
    assert d['frozen71']['rows_hit']==2
    assert d['frozen71']['clean_content_hit_rows']==1
    assert d['frozen71']['adjacent_repetitive_rows']==1
    assert d['frozen71']['escaped_modes_without_content']==1
    assert d['frozen71_hit_row_ids']==[0,1]


def test_complement_reports_regressions_and_no_partial_panel():
    p=panel();d=tracker.summarize(p,list(range(71)),{399})
    assert d['other329']['new_hit_rows_vs_direct44']==[100]
    assert d['other329']['lost_hit_rows_vs_direct44']==[399]
    p['outputs']['matched']=p['outputs']['matched'][:399]
    try:tracker.summarize(p,list(range(71)),set())
    except ValueError:return
    raise AssertionError('partial400 panel accepted')
