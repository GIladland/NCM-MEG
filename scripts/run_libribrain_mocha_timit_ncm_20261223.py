"""Bind the verified PODCAST training recipe to the MOCHA-TIMIT release."""

import argparse
import math
import os
from pathlib import Path
from types import FunctionType

from release_libribrain_mocha_timit_ncm_20261223 import DEST as ASSET, EXPECTED, ROOT, WORK as INPUTS
import run_podcast_t5_ncm_20261221 as original

WORK = INPUTS / 'training'
DEST = ROOT / 'artifacts/libribrain-mocha-timit-t5-ncm-s84'
RUN_ID = 'libribrain-mocha-timit-t5-ncm-native-s84-v1'
DATASET = 'LibriBrain MOCHA-TIMIT'
TRAIN, DEV = EXPECTED['training'], EXPECTED['development']
STEPS = math.ceil(TRAIN / 8)
TOTAL = STEPS * original.EPOCHS
ENDS = [STEPS, *range(4 * STEPS, TOTAL, 4 * STEPS), TOTAL]
MANIFEST = WORK / 'manifest.json'
FLOOR = original.FLOOR


def bind(function, scope):
    return FunctionType(function.__code__, scope, function.__name__, function.__defaults__)


def configured_worker():
    scope = {
        **vars(original), '__file__': str(Path(__file__).resolve()), 'ASSET': ASSET,
        'WORK': WORK, 'DEST': DEST, 'MANIFEST': MANIFEST, 'TRAIN': TRAIN, 'DEV': DEV,
        'STEPS': STEPS, 'TOTAL': TOTAL, 'ENDS': ENDS, 'RUN_ID': RUN_ID,
    }
    for name in ('sources', 'namespace', 'bound_parent', 'checked_data', 'proof',
                 'train', 'verify_wandb', 'storage_needed', 'initial_manifest'):
        scope[name] = bind(getattr(original, name), scope)
    common_manifest = scope['initial_manifest']

    def initial_manifest(calibration):
        base = common_manifest(calibration)
        return {**base, 'experiment_id': RUN_ID, 'experiment_group': DATASET,
                'wandb': {**base['wandb'], 'run_name': DATASET + ' | T5 NCM | seed84'}}

    scope['initial_manifest'] = initial_manifest
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'proof', 'train', 'verify-wandb'))
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    os.umask(0o077)
    worker = configured_worker()
    if args.action == 'check':
        worker['bound_parent']()
        full, proof = worker['sources']()
        compile(full, '<mocha-full-train>', 'exec')
        compile(proof, '<mocha-proof>', 'exec')
        namespace = worker['namespace'](DEV)
        assert namespace['score_outputs'] and namespace['telemetry_row']
        print(f'Verified source and validation{DEV} telemetry for {len(ENDS)} segments and {TOTAL} updates',
              flush=True)
    elif args.action == 'proof':
        WORK.mkdir(exist_ok=True, mode=0o700)
        worker['proof']()
    elif args.action == 'train':
        worker['train'](args.start)
    else:
        worker['verify_wandb']()


if __name__ == '__main__':
    main()
