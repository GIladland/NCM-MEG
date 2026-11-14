#!/usr/bin/env python3
"""Fresh ordered768 with ADA contrastive2, cosine0 and strict auxiliary.2."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import train_principled as original
from brainncm.contrastive_only_source import transformed_main


def models(family, seed, root, vocabulary, device):
    if family != 'NAD_CONTRASTIVE':
        raise ValueError('Only registered ordered768 contrastive-only arm')
    return original.Models('O768', seed, root, vocabulary, device)


def verify(path):
    m = original.verify(path)
    if m.get('arm_set') != 'principled_contrastive_only_v1':
        raise ValueError('Wrong contrastive-only registration')
    if m.get('ADA_supervision') != {'cosine_weight': 0, 'contrastive_weight': 2,
            'load_target_ADA': True, 'fitted_ADA_encoder_ancestor': False}:
        raise ValueError('Contrastive-only objective changed')
    if hashlib.sha256(transformed_main().encode()).hexdigest() != m['transformed_main_sha256']:
        raise ValueError('Cosine-removal implementation changed')
    return m


def main():
    namespace = dict(vars(original))
    namespace.update(Models=models, verify=verify)
    exec(compile(transformed_main(), __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
