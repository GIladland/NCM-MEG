import json
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_moth_content import build_trainer,build_ranker
from validate_moth_content import validate,validate_ranking
from brainncm.moth_meg_only import MothMEGOnlyRows

def test_isolated_sources_match_guarded_templates():
    assert build_trainer()==(ROOT/'scripts/train_moth_content.py').read_text()
    assert build_ranker()==(ROOT/'scripts/evaluate_moth_content_ranking.py').read_text()

@pytest.mark.parametrize('field,value',[('train_rows',11315),('moth_rows',0),('sampling','50/50 replacement'),('vocabulary_policy','fit on validation')])
def test_training_registration_rejects_data_drift(tmp_path,field,value):
    m=json.loads((ROOT/'experiment-manifests/NCM-151.json').read_text());m['data'][field]=value
    p=tmp_path/'bad.json';p.write_text(json.dumps(m))
    with pytest.raises(ValueError):validate(p,local_sources_only=True)

@pytest.mark.parametrize('field,value',[('lexical_weight',2.),('target_inputs',True),('checkpoint_updates',[30000])])
def test_ranking_recipe_and_required_endpoints_cannot_drift(tmp_path,field,value):
    m=json.loads((ROOT/'experiment-manifests/NCM-156.json').read_text());m['decoding'][field]=value
    p=tmp_path/'bad.json';p.write_text(json.dumps(m))
    with pytest.raises(ValueError):validate_ranking(p,local_sources_only=True)

def test_meg_only_moth_view_never_loads_labels(tmp_path,monkeypatch):
    from brainncm import moth_meg_only
    arrays={'moth_train_meg_fp16.npy':np.ones((2,3,4),dtype=np.float16),
            'moth_train_lengths_int32.npy':np.asarray([3,4]),
            'moth_train_metadata.npz':{'sentence':np.asarray(['training one','training two']),
                'subject':np.asarray(['0','0']),'session':np.asarray(['1','1']),
                'task':np.asarray(['moth','moth']),'run':np.asarray(['1','1'])}}
    class Archive(dict):
        def __enter__(self):return self
        def __exit__(self,*args):return False
    observed=[]
    def load(path,**kwargs):
        observed.append(Path(path).name)
        value=arrays[Path(path).name]
        return Archive(value) if isinstance(value,dict) else value
    monkeypatch.setattr(moth_meg_only.np,'load',load)
    dataset=MothMEGOnlyRows(tmp_path,np.asarray([1,0]))
    assert dataset.sentences==['training two','training one']
    assert dataset.groups.tolist()==['moth:0:1:moth:1']*2
    assert set(observed)==set(arrays)

def test_all_registered_stages_validate_local_sources():
    for n in range(151,157):
        f=validate_ranking if n>=155 else validate
        assert f(ROOT/f'experiment-manifests/NCM-{n}.json',local_sources_only=True)['experiment_id']==f'NCM-{n}'
