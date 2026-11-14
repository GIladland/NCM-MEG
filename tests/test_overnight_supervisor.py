import pickle
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from supervise_registered_overnight import checkpoint_cursor, replace_dependency


def make_checkpoint(path, manifest='registered', update=12):
    data={'manifest_sha256':manifest,'optimizer':{},'scheduler':{},'python_rng':0,
          'numpy_rng':0,'torch_rng':0,'cuda_rng':0,'order':[],'cursor':3,
          'update':update,'epoch':2}
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('resume/data.pkl',pickle.dumps(data,protocol=2))


def test_recovery_checks_manifest_and_endpoint_without_unpickling(tmp_path):
    p=tmp_path/'resume.pt';make_checkpoint(p)
    assert checkpoint_cursor(p,'registered',20,'updates')['update']==12
    with pytest.raises(ValueError,match='wrong checkpoint manifest'):
        checkpoint_cursor(p,'different',20,'updates')
    with pytest.raises(ValueError,match='beyond registered endpoint'):
        checkpoint_cursor(p,'registered',10,'updates')


def test_dependency_repair_preserves_unrelated_edges():
    assert replace_dependency('afterok:123(failed),afterany:124(unfulfilled)',123,456)==\
        'afterok:456,afterany:124'
    assert replace_dependency('afterok:123:1234(unfulfilled)',123,456)==\
        'afterok:456:1234'
    assert replace_dependency('afterok:1234(unfulfilled)',123,456)=='afterok:1234'


def test_incomplete_archive_is_rejected(tmp_path):
    path=tmp_path/'broken.pt'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('resume/data.pkl',pickle.dumps({'manifest_sha256':'registered'}))
    with pytest.raises(ValueError,match='complete optimization state'):
        checkpoint_cursor(path,'registered',20,'updates')
