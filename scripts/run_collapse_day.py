#!/usr/bin/env python3
"""Fresh initialization per gate, exact within-stage resumes, bounded execution."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]


def build_source():
    from run_clean_loss_guarded import build_source as parent
    source = parent()
    old = 'from validate_joint_lexical import validate'
    if source.count(old) != 1:
        raise ValueError('Parent validator site changed')
    source = source.replace(old, 'from validate_collapse_day import validate')
    # The complete resume contains all trainable weights/optimizer/RNG state;
    # VQ is immutable and hash-pinned. Avoid the redundant VQ-inclusive export
    # prospectively, rather than writing/deleting a second model at every gate.
    lines = [line for line in source.splitlines() if not (
        line.startswith('    torch.save(') and 'a.output_dir/"last.pt"' in line)]
    if len(lines) != len(source.splitlines()) - 1:
        raise ValueError('Redundant export site changed')
    source = '\n'.join(lines) + '\n'
    compile(source, 'collapse_day_runtime', 'exec')
    return source


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', required=True)
    p.add_argument('--end-update', type=int, required=True)
    p.add_argument('--previous-attempt', type=int)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    from validate_collapse_day import audit, OUT
    from validate_clean_direct import sha
    from submit_joint_lexical import save
    from supervise_registered_overnight import checkpoint_cursor, job_states
    path = ROOT / f'experiment-manifests/{a.experiment}.json'
    m = json.loads(path.read_text())
    if a.previous_attempt:
        state = job_states([a.previous_attempt]).get(a.previous_attempt, {}).get('state')
        if state not in {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}:
            print(json.dumps({'status': 'RETRY_SKIPPED', 'previous_state': state})); return
    proof = audit(path, pending=True)
    source = build_source()
    if a.preflight_only:
        print(json.dumps(proof)); return
    if not Path(m['runtime_prerequisite']['marker']).is_file():
        print(json.dumps({'status': 'SKIPPED_UNPASSED_PREREQUISITE', 'experiment': a.experiment})); return
    audit(path, pending=False)
    out = Path(m['artifact_root'])
    total = m['completion_gate']['optimizer_updates']
    full = m['stage'].startswith('3-')
    if a.end_update != total and (not full or a.end_update not in range(5000, 60001, 5000)):
        raise ValueError('Unregistered endpoint')
    if (out / 'result.json').exists():
        result = json.loads((out / 'result.json').read_text())
        if result['manifest_sha256'] != sha(path):
            raise ValueError('Completed result lineage differs')
        print(json.dumps({'status': 'ALREADY_COMPLETED', 'result_status': result['status']})); return
    if shutil.disk_usage(ROOT / 'artifacts').free < 5 * 1024**3:
        raise RuntimeError('Infrastructure storage floor: less than5GiB for atomic state writes')
    setup = OUT / 'workers' / os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    setup.mkdir(parents=True, exist_ok=True)
    save(setup / 'no_meg_leak_audit.json', proof)
    ns = {'__name__': 'collapse_day_runtime', '__file__': str(ROOT / 'scripts/run_collapse_day.py')}
    exec(compile(source, 'collapse_day_runtime', 'exec'), ns)
    from brainncm.collapse_day_objective import training_step
    ns['training_step'] = training_step
    original_init = None
    if not full:
        import numpy as np
        import torch
        from brainncm.capacity_cache import warm_capacity_cache, rng_state, same_rng
        from brainncm.checkpoint_cadence import CapacityCheckpointWriter
        from train_dataset_indicator import RawRows
        resume = out / 'resume.pt'
        initial = checkpoint_cursor(resume, sha(path), total, 'updates')['update'] if resume.exists() else 0
        torch.cuda.init()
        before = rng_state()
        ns['atomic_checkpoint']({'probe': torch.zeros(4, device='cuda')}, setup / 'rng_probe.pt')
        if not same_rng(before, rng_state()):
            raise ValueError('Serializer changes RNG')
        if initial < total:
            ns['atomic_checkpoint'] = CapacityCheckpointWriter(ns['atomic_checkpoint'], manifest_sha256=sha(path),
                initial_update=initial, target=total, interval=m['checkpoint_interval_updates'],
                evaluation_updates=m['completion_gate']['evaluation_updates'], progress_path=setup / 'checkpoint_progress.json')
        if m['stage'].startswith('2b-'):
            original_init = RawRows.__init__
            def initialize(self, assets, indices):
                original_init(self, assets, indices)
                cache = warm_capacity_cache(self, np.load(Path(m['data']['selection_root']) / 'capacity32_indices.npy'))
                save(setup / 'training_cache_warmup.json', cache)
            RawRows.__init__ = initialize
        save(setup / 'execution_proof.json', {'initial_update': initial, 'serializer_rng_neutral': True,
            'capacity_weights_promoted': False, 'fresh_initialization_every_stage': True})
    sys.argv = ['collapse_day', '--manifest', str(path), '--assets-dir', m['data']['assets'],
        '--stage0-dir', m['data']['selection_root'], '--xsum-dir', str(ROOT / 'artifacts/xsum'),
        '--meg2sem-root', '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
        '--elf-scripts', '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts',
        '--output-dir', str(out), '--segment-end-update', str(a.end_update)]
    if (out / 'resume.pt').exists():
        sys.argv.append('--resume')
    try:
        ns['main']()
    finally:
        if original_init is not None:
            RawRows.__init__ = original_init


if __name__ == '__main__':
    main()
