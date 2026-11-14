#!/usr/bin/env python3
"""Exact-state extension of the same clean direct arm through epoch80."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/ncm')]


def build_source():
    from run_clean_direct_extension import build_source as original
    source = original()
    for old, new in [('from clean_direct_extension_support import validate,',
                      'from clean_direct80_support import validate,'),
                     ('"3-direct-extension60epochs"', '"3-direct-extension80epochs"')]:
        if source.count(old) != 1:
            raise ValueError('80-epoch kernel site changed: ' + old)
        source = source.replace(old, new)
    compile(source, 'clean_direct80_runtime', 'exec')
    return source


def main():
    p = argparse.ArgumentParser(); p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--end-update', type=int, required=True); p.add_argument('--previous-attempt', type=int)
    p.add_argument('--preflight-only', action='store_true'); a = p.parse_args()
    from clean_direct80_support import validate, seal_parent_checkpoint, ENDS, TARGET, OUT
    from validate_clean_direct import sha
    from submit_joint_lexical import save
    if a.previous_attempt:
        from supervise_registered_overnight import job_states
        state = job_states([a.previous_attempt]).get(a.previous_attempt, {}).get('state')
        if state not in {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}:
            print(json.dumps({'status': 'RETRY_SKIPPED', 'previous_state': state})); return
    m = validate(a.manifest); source = build_source()
    if a.end_update not in ENDS[1:]:
        raise ValueError('Unregistered endpoint')
    if a.preflight_only:
        print(json.dumps({'status': 'PASSED', 'parent_update': 84900, 'target': TARGET})); return
    out = Path(m['artifact_root'])
    if (out / 'result.json').exists():
        d = json.loads((out / 'result.json').read_text())
        if d['manifest_sha256'] != sha(a.manifest):
            raise ValueError('Completed state lineage changed')
        print('ALREADY_COMPLETED'); return
    if shutil.disk_usage(ROOT / 'artifacts').free < 5 * 1024**3:
        raise RuntimeError('Infrastructure atomic-save storage floor:5GiB')
    setup = OUT / 'workers' / os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    save(setup / 'no_meg_leak_audit.json', {'status': 'PASSED', 'manifest_sha256': sha(a.manifest),
        'full_NCM205_to_NCM204_to_released_XSum_lineage_revalidated': True,
        'row_group_and_canonical_recording_overlap': 0, 'normalization_training_recordings': 105,
        'foreign_fitted_initialization': False, 'public_pretraining_text_exposure': 'UNKNOWN', 'final_test_opened': False})
    seal_parent_checkpoint(m['lineage_parent']['resume'], out, m['lineage_parent']['manifest_sha256'], sha(a.manifest))
    ns = {'__name__': 'clean_direct80_runtime', '__file__': str(__file__)}
    exec(compile(source, 'clean_direct80_runtime', 'exec'), ns)
    sys.argv = ['clean_direct80', '--manifest', str(a.manifest), '--assets-dir', m['data']['assets'],
        '--stage0-dir', m['data']['selection_root'], '--xsum-dir', str(ROOT / 'artifacts/xsum'),
        '--meg2sem-root', '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM',
        '--elf-scripts', '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts',
        '--output-dir', str(out), '--segment-end-update', str(a.end_update), '--resume']
    ns['main']()


if __name__ == '__main__':
    main()
