#!/usr/bin/env python3
"""Registered execution wrapper: leakage preflight and capacity checkpoint I/O."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]
from validate_no_meg_leak import audit
from validate_clean_direct import sha


def check_registration():
    path = ROOT / 'campaign-status/clean_direct_overnight_20261106/registration.json'
    r = json.loads(path.read_text())
    for rel, expected in r['execution_source_sha256'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Execution guard changed: ' + rel)
    for eid, expected in r['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != expected:
            raise ValueError('Scientific manifest changed: ' + eid)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--end-update', type=int, required=True)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--previous-attempt', type=int)
    a = p.parse_args()
    check_registration()
    m = json.loads(a.manifest.read_text())
    if a.previous_attempt:
        from supervise_registered_overnight import job_states
        state = job_states([a.previous_attempt]).get(a.previous_attempt, {}).get('state')
        if state not in {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}:
            print(json.dumps({'status': 'RETRY_SKIPPED', 'previous_state': state})); return
    receipt = audit(a.manifest, pending=True)
    if a.preflight_only:
        print(json.dumps(receipt, indent=2)); return
    if not Path(m['runtime_prerequisite']['marker']).is_file():
        print(json.dumps({'status': 'SKIPPED_UNPASSED_PREREQUISITE', 'experiment': m['experiment_id']})); return
    audit(a.manifest, pending=False)
    out = Path(m['artifact_root'])
    total = m['completion_gate']['optimizer_updates']
    full = m['stage'].startswith('3-')
    if a.end_update != total and (not full or a.end_update not in range(5000, 60001, 5000)):
        raise ValueError('Unregistered endpoint')
    if (out / 'result.json').exists():
        result = json.loads((out / 'result.json').read_text())
        if result['manifest_sha256'] != sha(a.manifest):
            raise ValueError('Completed result lineage differs')
        print(json.dumps({'status': 'ALREADY_COMPLETED', 'result_status': result['status']})); return
    setup = ROOT / 'campaign-status/clean_direct_overnight_20261106/workers' / os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    setup.mkdir(parents=True, exist_ok=True)
    (setup / 'no_meg_leak_audit.json').write_text(json.dumps(receipt, indent=2) + '\n')
    from run_clean_direct import build_source
    ns = {'__name__': 'clean_direct_runtime', '__file__': str(ROOT / 'scripts/run_clean_direct.py')}
    exec(compile(build_source(), str(ROOT / 'scripts/train_content_word_auxiliary.py'), 'exec'), ns)
    resume = out / 'resume.pt'
    if not full:
        import pickle
        import random
        import numpy as np
        import torch
        from brainncm.checkpoint_cadence import CapacityCheckpointWriter
        from supervise_registered_overnight import checkpoint_cursor
        initial = checkpoint_cursor(resume, sha(a.manifest), total, 'updates')['update'] if resume.exists() else 0
        torch.cuda.init()
        def rng():
            return (pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state()),
                    torch.get_rng_state(), torch.cuda.get_rng_state_all())
        before = rng()
        ns['atomic_checkpoint']({'probe': torch.zeros(4, device='cuda')}, setup / 'rng_probe.pt')
        after = rng()
        if (before[:2] != after[:2] or not torch.equal(before[2], after[2])
                or any(not torch.equal(x, y) for x, y in zip(before[3], after[3]))):
            raise ValueError('Serializer RNG neutrality check failed')
        ns['atomic_checkpoint'] = CapacityCheckpointWriter(
            ns['atomic_checkpoint'], manifest_sha256=sha(a.manifest),
            initial_update=initial, target=total, interval=m['checkpoint_interval_updates'],
            evaluation_updates=m['completion_gate']['evaluation_updates'],
            progress_path=setup / 'checkpoint_progress.json')
        (setup / 'cadence_runtime.json').write_text(json.dumps({
            'initial_update': initial, 'serializer_rng_neutral': True,
            'scientific_source_changed': False, 'gpu': torch.cuda.get_device_name(),
        }, indent=2) + '\n')
    sys.argv = ['run_clean_direct.py', '--manifest', str(a.manifest),
        '--assets-dir', m['data']['assets'], '--stage0-dir', m['data']['selection_root'],
        '--xsum-dir', str(ROOT / 'artifacts/xsum'),
        '--meg2sem-root', '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
        '--elf-scripts', '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts',
        '--output-dir', str(out), '--segment-end-update', str(a.end_update)]
    if resume.exists(): sys.argv.append('--resume')
    ns['main']()


if __name__ == '__main__':
    main()
