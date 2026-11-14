import copy
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_meg_lexical_rerank import validate


@pytest.mark.parametrize('change',[
    {'trainable_parameters':['ncm']}, {'no_exact_generation':False},
    {'test_lock_state':'OPEN'}, {'optimizer':{'optimizer_updates':1}},
])
def test_frozen_generation_and_test_boundaries_fail_closed(tmp_path,change):
    m=json.loads((ROOT/'experiment-manifests/NCM-137.json').read_text());m.update(change)
    path=tmp_path/'manifest.json';path.write_text(json.dumps(m))
    with pytest.raises(ValueError):validate(path,local_sources_only=True)


def test_cannot_select_a_favorable_checkpoint_or_publish_gate_points(tmp_path):
    source=json.loads((ROOT/'experiment-manifests/NCM-137.json').read_text())
    for update in ['checkpoint','logging']:
        m=copy.deepcopy(source)
        if update=='checkpoint':m['decoding']['checkpoint_updates']=[30000]
        else:m['wandb']['publish_gate_trajectory']=True
        path=tmp_path/(update+'.json');path.write_text(json.dumps(m))
        with pytest.raises(ValueError):validate(path,local_sources_only=True)
