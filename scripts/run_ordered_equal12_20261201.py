"""Run the original proof/fitting worker against the ordered campaign."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.ordered_equal12_source_20261201 import replace_once

source = (ROOT / 'scripts/run_direct_equal12_20261201.py').read_text()
for before, after in (
    ('import direct_equal12_campaign_20261201 as campaign', 'import ordered_equal12_campaign_20261201 as campaign'),
    ('import train_direct_equal12_20261201 as trainer', 'import train_ordered_equal12_20261201 as trainer'),
    ('brainncm.direct_equal12_source_20261201 import', 'brainncm.ordered_equal12_source_20261201 import'),
    ('DIRECT_EQUAL12_ACTION', 'ORDERED_EQUAL12_ACTION'),
):
    source = replace_once(source, before, after)
exec(compile(source, __file__, 'exec'), globals())
