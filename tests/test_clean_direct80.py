import math
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from clean_direct80_support import START, TARGET, ENDS, original_schedule_ratio, previous_endpoint, seal_parent_checkpoint, validate_resume_payload
from brainncm.checkpoint_io import atomic_checkpoint


def state():
    import random, numpy as np
    return {'manifest_sha256': 'parent', 'update': START, 'epoch': 60, 'cursor': 0, 'order': [],
        'conformer': {'weight': torch.randn(2, 3)}, 'bridge': {}, 'ncm': {},
        'optimizer': {'state': {0: {'exp_avg': torch.randn(2, 3)}}}, 'scheduler': {'last_epoch': START},
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': []}


def test_fixed80_epoch_budget_and_original_lr_floor():
    assert math.ceil(11315 / 8) * 80 == TARGET == 113200
    assert TARGET - START == 28300
    assert sum(b - a for a, b in zip(ENDS, ENDS[1:])) == 28300
    assert previous_endpoint(90000) == START and previous_endpoint(TARGET) == 110000
    for step in [60000, START, 90000, TARGET]:
        assert original_schedule_ratio(step) == .1
    with pytest.raises(ValueError): previous_endpoint(115000)


def test_exact_handoff_resume_and_frozen60_epoch_parent(tmp_path):
    parent = tmp_path / 'parent.pt'; payload = state(); atomic_checkpoint(payload, parent)
    before = parent.read_bytes(); output = tmp_path / '80epochs'
    seal_parent_checkpoint(parent, output, 'parent', 'child')
    assert (output / 'resume.pt').read_bytes() == before
    loaded = torch.load(output / 'resume.pt', weights_only=False)
    validate_resume_payload(loaded, 'child', {'lineage_parent': {'manifest_sha256': 'parent'}})
    assert loaded['epoch'] == 60 and loaded['cursor'] == 0 and loaded['order'] == []
    assert torch.equal(loaded['optimizer']['state'][0]['exp_avg'], payload['optimizer']['state'][0]['exp_avg'])
    assert torch.equal(loaded['torch_rng'], payload['torch_rng'])
    # Epoch61 starts next, with no replay or reset of the first60 epochs.
    loaded.update(manifest_sha256='child', update=90000, epoch=64, cursor=0)
    atomic_checkpoint(loaded, output / 'resume.pt')
    seal_parent_checkpoint(parent, output, 'parent', 'child')
    assert parent.read_bytes() == before


@pytest.mark.parametrize('digest,update,epoch,cursor', [('other', START, 60, 0), ('parent', START-1, 60, 0),
    ('parent', START, 59, 0), ('parent', START, 60, 8), ('child', TARGET+1, 81, 0)])
def test_reject_wrong_lineage_incomplete_epoch_or_unregistered_extension(digest, update, epoch, cursor):
    p = state(); p.update(manifest_sha256=digest, update=update, epoch=epoch, cursor=cursor)
    with pytest.raises(ValueError):
        validate_resume_payload(p, 'child', {'lineage_parent': {'manifest_sha256': 'parent'}})


def test_kernel_changes_only_duration_validator_and_stage():
    from run_clean_direct_extension import build_source as old
    from run_clean_direct80 import build_source
    expected = old().replace('from clean_direct_extension_support import validate,', 'from clean_direct80_support import validate,')
    expected = expected.replace('"3-direct-extension60epochs"', '"3-direct-extension80epochs"')
    assert build_source() == expected
    assert 'original_schedule_ratio(step,min_ratio)' in expected
    assert 'saved_parent' not in expected and 'ncm034_epoch20' not in expected
