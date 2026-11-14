#!/usr/bin/env python3
"""Execution-only wrapper: explicitly exclude the stalled node on CPU successors."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import monitor_epoch30_code_corruption as base


def guarded_arguments(args):
    args = list(args)
    if args and args[0] == 'sbatch':
        if not any(arg.startswith('--exclude=') for arg in args):
            args.insert(1, '--exclude=htc-g010')
        if args[-1] == 'submit-jobs/epoch30_corruption_monitor.sbatch':
            args[-1] = 'submit-jobs/epoch30_corruption_nodeguard.sbatch'
    return args


def main():
    amendment = json.loads((base.OUT / 'explicit_nodeguard.json').read_text())
    for rel, expected in amendment['sources'].items():
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Operational node-guard source changed: ' + rel)
    original_run = base.run
    base.run = lambda args: original_run(guarded_arguments(args))
    base.main()


if __name__ == '__main__':
    main()
