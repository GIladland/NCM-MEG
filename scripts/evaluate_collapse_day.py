#!/usr/bin/env python3
"""Identical fixed NCM206 decoding on each completed new clean parent."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def build_source():
    source = (ROOT / 'scripts/evaluate_clean_coarse.py').read_text()
    replacements = {
        "choices=['direct','content']": "choices=['212','216','220']",
        'from clean_contender_support import validate_decoder,registration':
            'from validate_collapse_day import validate_decoder,registration',
        "ids=[206] if a.pair=='direct' else [207,208]":
            "ids=[{'212':221,'216':222,'220':223}[a.pair]]",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Frozen decoder integration site changed: ' + old)
        source = source.replace(old, new)
    # These pairs always use code/repetition selection, exactly as NCM206.
    # No trained or untrained lexical head participates in this comparator.
    compile(source, 'collapse_day_frozen_decoder', 'exec')
    return source


if __name__ == '__main__':
    ns = {'__name__': 'collapse_day_frozen_decoder', '__file__': str(__file__)}
    exec(compile(build_source(), 'collapse_day_frozen_decoder', 'exec'), ns)
    ns['main']()
