"""Use the same verified campaign machinery for the fresh ordered-bin reference."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.ordered_equal12_source_20261201 import campaign_main

exec(compile(campaign_main(ROOT), __file__, 'exec'), globals())
