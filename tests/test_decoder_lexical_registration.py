import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_decoder_lexical import validate
from prepare_decoder_lexical import build_trainer


def test_registered_trainer_matches_guarded_template():
    assert build_trainer()==(ROOT/'scripts/train_decoder_lexical.py').read_text()


@pytest.mark.parametrize('field,value',[
    ('head_width',384),('freeze_ncm',True),('feature_pool','mean_teacher_forced_target_positions'),
    ('weight',.5),('label_invariance_tolerance',.01),
])
def test_new_loss_cannot_drift_or_read_teacher_labels(tmp_path,field,value):
    m=json.loads((ROOT/'experiment-manifests/NCM-142.json').read_text());m['objective'][field]=value
    path=tmp_path/'manifest.json';path.write_text(json.dumps(m))
    with pytest.raises(ValueError):validate(path,local_sources_only=True)
