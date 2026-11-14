import ast
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from complete_prefix20_endpoint import completion_source


def test_completion_uses_sealed_held_outputs_and_refuses_further_updates():
    root=Path(__file__).resolve().parents[1]
    original=(root/'scripts/train_overnight_content20.py').read_text()
    derived=completion_source(original)
    ast.parse(derived)
    assert "last=json.loads((out/'held_full400_epoch_020.json').read_text())" in derived
    assert "if update != budget:" in derived
    assert "if m['stage']=='full20' and (epoch!=segment_end or cursor!=len(train))" in derived
    assert "if replay['outputs']!=before:raise AssertionError" in derived
    # Keep the historical source untouched and reject upstream template drift.
    with pytest.raises(ValueError,match='template changed'):
        completion_source(original.replace('        last=None\n','        last = None\n'))
