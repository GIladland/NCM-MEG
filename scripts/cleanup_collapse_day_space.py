#!/usr/bin/env python3
"""Narrow application of the standing obsolete-capacity checkpoint policy."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

if __name__ == '__main__':
    import cleanup_completed_capacity_weights as cleanup
    cleanup.CAPACITY = [113, 114, 115, 117, 119, 128]
    cleanup.OUT = ROOT / 'campaign-status/collapse_day_20261107/storage_cleanup'
    cleanup.OUT.parent.mkdir(parents=True, exist_ok=True)
    cleanup.main()
