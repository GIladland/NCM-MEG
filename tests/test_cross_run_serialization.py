import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from recover_cross_run_persistence_serialization import numpy_scalar_default


def test_numpy_scalars_export_without_changing_values_or_types():
    original=json.JSONEncoder.default
    def default(value):return numpy_scalar_default(original,json.JSONEncoder(),value)
    value={'count':np.int64(400),'flag':np.bool_(True),'f1':np.float64(.015)}
    restored=json.loads(json.dumps(value,default=default))
    assert restored=={'count':400,'flag':True,'f1':.015}
    assert type(restored['count']) is int
    with pytest.raises(TypeError):json.dumps({'unexpected':object()},default=default)
