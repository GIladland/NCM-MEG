from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from decoder_lexical_pacing import optional_afterany


def test_optional_pacing_never_weakens_another_scientific_gate():
    assert optional_afterany('afterok:123(failed),afterok:456(unfulfilled)',123)=='afterany:123,afterok:456'
    assert optional_afterany('afterok:123:456(unfulfilled),afterany:7',123)=='afterok:456,afterany:123,afterany:7'
    assert optional_afterany('afterok:1234(unfulfilled)',123)=='afterok:1234'
