import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ordered3072_extension_support import ENDS, original_schedule_ratio, previous_endpoint


def test_registered_budget_and_lr_floor():
    assert ENDS[0] == 60000
    assert ENDS[-1] == 130180
    assert previous_endpoint(130180) == 130000
    assert original_schedule_ratio(60000) == 0.1
    assert original_schedule_ratio(130180) == 0.1


def test_complete_epoch_target():
    assert 92 * 1415 == 130180
    assert 130180 - 60000 == 70180
