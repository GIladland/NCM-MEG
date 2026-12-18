#!/usr/bin/env python3
"""Run an exact scientific lineage with user-amended native-only decoding."""
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.native_only_execution import verify_registration, effective_manifest, annotate, amendment

TRAINERS = {'NAD_CONTRASTIVE': 'train_contrastive_only',
    'DUAL_CONTRASTIVE': 'train_dual_encoder',
    'CONTRASTIVE_CC10': 'train_contrastive_code_corruption'}


def main():
    registration = verify_registration()
    manifest_arg = sys.argv[sys.argv.index('--manifest') + 1]
    original_manifest = json.loads(Path(manifest_arg).read_text())
    name = TRAINERS.get(original_manifest['family'])
    if name is None:
        raise ValueError('No authorization to start this model family')
    trainer = importlib.import_module(name)
    base = trainer.original
    original_verify, original_save = trainer.verify, base.save
    original_checkpoint = base.atomic_checkpoint
    artifact_root = Path(original_manifest['artifact_root'])

    def verify(path):
        manifest = original_verify(path)
        result = effective_manifest(manifest, registration)
        artifact_root.mkdir(parents=True, exist_ok=True)
        original_save(artifact_root / f'native_only_policy_{os.environ.get("SLURM_JOB_ID", "local")}.json', {
            'status': 'ACTIVE_NATIVE_ONLY', 'experiment_id': manifest['experiment_id'],
            'original_profiles': manifest['profiles'], **amendment(registration)})
        return result

    def save(path, payload):
        return original_save(path, annotate(payload, path, artifact_root, registration))

    def checkpoint(payload, path, *args, **kwargs):
        return original_checkpoint(annotate(payload, path, artifact_root, registration), path, *args, **kwargs)

    trainer.verify = verify
    base.save = save
    base.atomic_checkpoint = checkpoint
    # Preserve the historical W&B configuration while publishing the separately
    # registered decode-policy amendment on the same native run identity.
    import wandb
    original_init = wandb.init
    def init(*args, **kwargs):
        if kwargs.get('id') == original_manifest.get('coarse_wandb', {}).get('run_id'):
            raise ValueError('Coarse12 W&B activity is deferred by the user')
        if 'config' in kwargs:
            kwargs['config'] = original_manifest
        run = original_init(*args, **kwargs)
        run.summary['execution/native_only_policy_sha256'] = registration['sources']['experiment-plans/native_only_decoding_v1.json']
        return run
    wandb.init = init
    trainer.main()


if __name__ == '__main__':
    main()
