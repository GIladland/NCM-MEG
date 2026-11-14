#!/usr/bin/env python3
"""Standing policy: five obsolete, completed nonbaseline full-stage weights."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def main():
    # The frozen day registration pins the inherited cleanup source too.
    from validate_collapse_day import registration
    registration()
    source = (ROOT / 'scripts/cleanup_completed_capacity_weights.py').read_text()
    old = "if d.get('status') not in {'SMOKE_PASSED', 'PASSED_FITTED'}:"
    new = "if d.get('status') != 'COMPLETED_HISTORICAL_DIAGNOSTIC':"
    if source.count(old) != 1:
        raise ValueError('Completed-result cleanup guard changed')
    source = source.replace(old, new)
    old = 'if p.resolve() != p or p in protected or p.stat().st_ino in protected_inodes:'
    new = 'if p.resolve() != p or p in protected or p.stat().st_ino in protected_inodes or p.stat().st_nlink != 1:'
    if source.count(old) != 1:
        raise ValueError('Fitted-parent/inode cleanup guard changed')
    source = source.replace(old, new)
    source = source.replace('Completed smoke/capacity stage; fresh full training does not promote fitted weights',
        'Obsolete completed nonbaseline full-stage weights; standing user cleanup policy; all results and required fitted parents retained')
    ns = {'__name__': 'obsolete_full_cleanup_runtime', '__file__': str(__file__)}
    exec(compile(source, 'obsolete_full_cleanup_runtime', 'exec'), ns)
    ns['CAPACITY'] = [116, 120, 145, 149, 154]
    ns['OUT'] = ROOT / 'campaign-status/clean_direct80_20261107/storage_cleanup'
    ns['OUT'].parent.mkdir(parents=True, exist_ok=True)
    ns['main']()


if __name__ == '__main__':
    main()
