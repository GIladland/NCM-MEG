import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ordered768_extension_support import ENDS, original_schedule_ratio, previous_endpoint


def test_budget_and_lr_floor():
    assert ENDS == [60000, 65000, 70000, 75000, 80000, 84900]
    assert previous_endpoint(84900) == 80000
    assert original_schedule_ratio(60000) == original_schedule_ratio(84900) == 0.1
    assert 60 * 1415 == 84900
    assert 84900 - 60000 == 24900
