#!/usr/bin/env python3
"""Apply the existing two-seed validation policy to the additional arms."""
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import select_principled_epochs as original


def main():
    source = inspect.getsource(original.main)
    before = "out=ROOT/'campaign-status/principled_start_20261110'"
    if source.count(before) != 1:
        raise ValueError('Frozen selection implementation changed')
    source = source.replace(before, "out=ROOT/'campaign-status/no_ada_20261111'")
    namespace = dict(vars(original))
    exec(compile(source, __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
