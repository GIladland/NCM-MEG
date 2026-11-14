import copy
import math
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from clean_direct_extension_support import (original_schedule_ratio,previous_endpoint,
    seal_parent_checkpoint,validate_resume_payload)
from run_clean_direct_extension import build_source
from brainncm.checkpoint_io import atomic_checkpoint


def test_original_lr_path_preserved_and_no_warm_restart_after60k():
    for step in [0,1,30000,59999,60000,60001,80000,84900]:
        original=.1+.9*.5*(1+math.cos(math.pi*min(step,60000)/60000))
        assert original_schedule_ratio(step)==original
    assert original_schedule_ratio(60000)==original_schedule_ratio(84900)==.1


def test_exact_epoch_target_and_last_partial_segment():
    assert math.ceil(11315/8)*60==84900
    assert previous_endpoint(65000)==60000
    assert previous_endpoint(84900)==80000
    with pytest.raises(ValueError):previous_endpoint(85000)


def payload():
    import random,numpy as np
    return {'manifest_sha256':'parent','update':60000,'epoch':43,'cursor':4560,
        'order':[2,1,0],'conformer':{'weight':torch.randn(2,3)},'bridge':{},'ncm':{},
        'optimizer':{'state':{0:{'exp_avg':torch.randn(2,3)}}},'scheduler':{'last_epoch':60000},
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
        'torch_rng':torch.get_rng_state(),'cuda_rng':[]}


def test_handoff_keeps_exact_parent_bytes_and_atomic_child_saves_preserve_parent(tmp_path):
    parent=tmp_path/'parent.pt';state=payload();atomic_checkpoint(state,parent)
    before=parent.read_bytes();out=tmp_path/'extension'
    seal_parent_checkpoint(parent,out,'parent','extension')
    assert (out/'resume.pt').read_bytes()==before
    loaded=torch.load(out/'resume.pt',weights_only=False)
    validate_resume_payload(loaded,'extension',{'lineage_parent':{'manifest_sha256':'parent'}})
    for key in ['conformer','optimizer','scheduler','order','cursor','update']:
        if key in ['conformer','optimizer']:continue
        assert loaded[key]==state[key]
    assert torch.equal(loaded['conformer']['weight'],state['conformer']['weight'])
    assert torch.equal(loaded['optimizer']['state'][0]['exp_avg'],state['optimizer']['state'][0]['exp_avg'])
    (out/'SEGMENT_060000.json').unlink()  # Interrupted metadata write is recoverable.
    seal_parent_checkpoint(parent,out,'parent','extension')
    assert (out/'SEGMENT_060000.json').exists()
    loaded.update(manifest_sha256='extension',update=60250)
    atomic_checkpoint(loaded,out/'resume.pt')
    seal_parent_checkpoint(parent,out,'parent','extension')
    assert parent.read_bytes()==before


@pytest.mark.parametrize('hash_value,update',[('other',60000),('parent',59999),('parent',60250),('extension',84901)])
def test_unrelated_or_incomplete_states_cannot_start_extension(hash_value,update):
    state=payload();state.update(manifest_sha256=hash_value,update=update)
    with pytest.raises(ValueError):validate_resume_payload(state,'extension',{'lineage_parent':{'manifest_sha256':'parent'}})


def test_kernel_has_no_fitted_ancestor_reload_or_changed_training_objective():
    source=build_source()
    assert 'ncm034_epoch20' not in source and 'saved_parent' not in source
    assert 'validate_resume_payload(state,manifest_hash,m)' in source
    assert 'original_schedule_ratio(step,min_ratio)' in source
    assert 'previous_endpoint(segment_end_update)' in source
    compile(source,'extension','exec')


def test_continuation_observer_follows_correct_manifest_and_absolute_endpoint():
    from watch_clean_direct_extension import build_source as observer_source
    source=observer_source()
    assert 'artifacts/NCM-205' in source
    assert "result.get('updates_completed') == 84900" in source
    assert 'original_equal_update' in source
    compile(source,'observer','exec')
