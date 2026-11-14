#!/usr/bin/env python3
"""Reuse the frozen PNT trainer with an explicit, hash-bound ADA-loss removal.

Only the registered main-function substitutions below are compiled. The legacy
file is never rewritten; every capacity gate, control, checkpoint, epoch budget,
loss reduction and evaluation schedule remains its registered implementation.
"""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import train_principled as original
from brainncm.no_ada_runtime import Models, Rows
from brainncm.no_ada_source import transformed_main


def verify(path):
    manifest = original.verify(path)
    if manifest.get('arm_set') != 'principled_no_ada_v1':
        raise ValueError('Wrong no-ADA registration')
    if manifest.get('ADA_supervision') != {
            'cosine_weight': 0, 'contrastive_weight': 0,
            'load_target_ADA': False, 'fitted_ADA_encoder_ancestor': False}:
        raise ValueError('ADA policy drift')
    source = transformed_main()
    if hashlib.sha256(source.encode()).hexdigest() != manifest['transformed_main_sha256']:
        raise ValueError('No-ADA training implementation changed')
    return manifest


def main():
    namespace = dict(vars(original))
    namespace.update(Models=Models, Rows=Rows, verify=verify)
    exec(compile(transformed_main(), str(ROOT / 'scripts/train_no_ada.py'), 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
