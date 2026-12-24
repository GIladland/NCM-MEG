"""Register and run the paired no-lexical-T5 arm without changing its parent."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import FunctionType

import torch

import run_final_varsity_66k_late_ramp as parent
from brainncm.no_t5_66k_ablation_20261222 import PARENT_PRIMARY, RUN_ID, disable_t5, without_t5_slots

ALLOCATION_ROOT = Path('/data/engs-asr/jesu4761/BrainNCM')
PARENT_WORK = ALLOCATION_ROOT / 'runs/final_varsity_66k_late_ramp_training'
PARENT_MANIFEST_SHA256 = '27c6cea553ea367cb1754e1f3a0bb0cddde43f5b4d62e20526acd50abebe0201'
WORK = ALLOCATION_ROOT / 'runs/final_varsity_66k_no_lexical_t5_training'
FILES = ('brainncm/no_t5_66k_ablation_20261222.py', 'scripts/run_66k_no_t5_training_20261222.py')


def bind(function, **scope):
    return FunctionType(function.__code__, {**function.__globals__, **scope}, function.__name__,
                        function.__defaults__, function.__closure__)


def public_config(manifest, identity):
    return {**parent.additions()['public_config'](manifest, identity),
            'comparison_run_id': parent.RUN_ID, 'lexical_t5_enabled': False,
            'secondary_objective_enabled': False}


def make_namespace(manifest):
    namespace = disable_t5(parent.make_namespace(manifest))
    namespace['public_config'] = public_config
    return namespace


def verify_mask():
    values = torch.ones(2, 512, 384, requires_grad=True)
    padding = (torch.arange(512)[None, :] >= 36).expand(2, -1)
    tokens, mask = without_t5_slots(values, padding)
    if (not torch.equal(tokens[:, :8], values[:, :8]) or not torch.equal(tokens[:, 20:], values[:, 20:])
            or bool(mask[:, :8].any()) or bool(mask[:, 20:36].any()) or not bool(mask[:, 8:20].all())
            or bool(tokens[:, 8:20].any())):
        raise ValueError('The T5 mask changed a retained conditioning route')
    tokens.sum().backward()
    if torch.count_nonzero(values.grad[:, 8:20]) or not torch.all(values.grad[:, :8] == 1):
        raise ValueError('The lexical T5 slot gradients did not stop')


def register():
    bound_manifest = PARENT_WORK / 'manifest.json'
    baseline = parent.read(bound_manifest, PARENT_MANIFEST_SHA256)
    if parent.verify(PARENT_WORK) != baseline:
        raise ValueError('The already registered late-ramp source changed')
    if baseline['semantic_coefficients']['primary'] != PARENT_PRIMARY or baseline['updates'] != 334240:
        raise ValueError('Wrong paired 66k baseline')
    verify_mask()
    new = {**baseline, 'experiment_id': 'final-varsity-66k-late-ramp-no-lexical-t5',
           'principal_change': 'Mask lexical T5 token slots in both CFG branches and disable secondary loss.',
           'paired_training_manifest_sha256': PARENT_MANIFEST_SHA256,
           'artifact_root': str(WORK / 'training'),
           'semantic_coefficients': {'primary': PARENT_PRIMARY, 'secondary': 0.0},
           'wandb': {**baseline['wandb'], 'run_id': RUN_ID,
                     'run_name': 'T5 scaling | 66,842 | seed84 | late-ramp CFG | no lexical T5'},
           'sources': {**baseline['sources'], **{name: parent.sha(parent.ROOT / name) for name in FILES}}}
    new.pop('semantic_targets', None)
    make_namespace(new)
    WORK.mkdir(mode=0o700, exist_ok=True)
    path = WORK / 'manifest.json'
    if path.exists() or (WORK / 'writer_owner.json').exists():
        raise FileExistsError('Preserve the existing ablation registration')
    parent.save(path, new)
    parent.save(WORK / 'writer_owner.json', {'allocation': 'engs-asr', 'run_id': RUN_ID})
    print(f'Registered paired training ablation {parent.sha(path)}', flush=True)


def verify():
    manifest = parent.read(WORK / 'manifest.json')
    if (manifest['paired_training_manifest_sha256'], manifest['wandb']['run_id'],
            manifest['transformed_main_sha256']) != (
            PARENT_MANIFEST_SHA256, RUN_ID, parent.source_sha(parent.source_for())):
        raise ValueError('Changed paired ablation registration')
    if parent.sha(PARENT_WORK / 'manifest.json') != PARENT_MANIFEST_SHA256:
        raise ValueError('Original late-ramp registration changed')
    parent.verify(PARENT_WORK)
    for name in FILES:
        if parent.sha(parent.ROOT / name) != manifest['sources'][name]:
            raise ValueError('Ablation implementation changed since registration')
    return manifest


def prove(manifest):
    if not torch.cuda.is_available():
        raise ValueError('The real replay proof requires a GPU allocation')
    verify_mask()
    scratch = Path(os.environ.get('SLURM_TMPDIR') or os.environ.get('TMPDIR') or '/tmp')
    if shutil.disk_usage(scratch).free < 4 * 2**30:
        raise ValueError('Node scratch cannot hold both replay checkpoints')
    with TemporaryDirectory(prefix='66k-no-t5-', dir=scratch) as temp:
        work = Path(temp)
        shutil.copy2(WORK / 'manifest.json', work / 'manifest.json')
        bind(parent.prove, make_namespace=make_namespace)(work, manifest)
        receipt = parent.read(work / 'proof_pass.json')
        candidate = make_namespace(manifest)['Models'](
            manifest['family'], 84, parent.ROOT,
            parent.read(Path(manifest['data_root']) / 'vocabulary.json')['words'], torch.device('cpu'))
        for mode in ('split', 'uninterrupted'):
            run = work / 'proof' / mode
            if parent.read(run / 'result.json')['update'] != 4:
                raise ValueError('Missing four-update optimizer receipt')
            weights = torch.load(run / 'resume.pt', map_location='cpu', weights_only=False)
            for module, section in ((candidate.encoder, 'encoder'), (candidate.bridge, 'bridge')):
                initial = module.state_dict()
                saved = weights['models'][section]
                for key in initial:
                    if key.startswith('secondary') and not torch.equal(initial[key], saved[key]):
                        raise ValueError('A disabled T5 parameter changed during the replay')
        parent.save(WORK / 'proof_pass.json', {**receipt, 'ablation_verified': True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'prove', 'train', 'verify-wandb'))
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    os.umask(0o077)
    if args.action == 'register':
        register()
        return
    manifest = verify()
    if args.action == 'prove':
        prove(manifest)
        return
    if not parent.read(WORK / 'proof_pass.json').get('ablation_verified'):
        raise ValueError('The lexical T5 removal still needs its own replay proof')
    if args.action == 'train':
        bind(parent.train, make_namespace=make_namespace, RUN_ID=RUN_ID)(WORK, manifest, args.start)
    else:
        bind(parent.verify_history, RUN_ID=RUN_ID)(WORK)


if __name__ == '__main__':
    main()
