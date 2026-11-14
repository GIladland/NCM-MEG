#!/usr/bin/env python3
"""Register then execute an auditable, exact-state clean-direct GPU migration."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import graph_audit, live, run, save
from validate_clean_direct import sha
from supervise_registered_overnight import checkpoint_cursor

OUT = ROOT / 'campaign-status/clean_direct_overnight_20261106'
PYTHON = '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
SOURCES = [
    'NO_MEG_LEAK_POLICY.md', 'scripts/validate_no_meg_leak.py',
    'scripts/run_clean_direct_guarded.py', 'submit-jobs/clean_direct_guarded.sbatch',
    'scripts/expedite_clean_direct_overnight.py',
    'brainncm/checkpoint_cadence.py', 'brainncm/checkpoint_io.py',
    'scripts/supervise_registered_overnight.py', 'scripts/submit_joint_lexical.py',
]


def register():
    path = OUT / 'registration.json'
    if path.exists(): raise FileExistsError(path)
    scientific = {f'NCM-{n}': sha(ROOT / f'experiment-manifests/NCM-{n}.json') for n in range(201, 205)}
    receipt = {
        'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'User: add no MEG leaks to harness and everywhere; ensure NCM-204 advances overnight; navigate GPUs.',
        'scientific_change': False, 'final_test_opened': False,
        'manifest_sha256': scientific,
        'execution_source_sha256': {rel: sha(ROOT / rel) for rel in SOURCES},
        'scope': 'Preserve immutable science; wrap additional leakage preflight and proven capacity checkpoint cadence; resume exact NCM202 state on fast standard-QoS GPU.',
        'retired_running_job': 9269564,
        'retired_pending_jobs': list(range(9269565, 9269592)),
        'capacity_cadence': '250 updates, all original evaluation points, post-evaluation saves and endpoint; GPU RNG-neutrality proof required.',
        'hardware': 'short partition, Ampere/Hopper/Lovelace; 12h allocations, original 4 CPUs/32GiB/1 GPU.',
        'retry_policy': 'NCM202 migration consumes remaining attempt; NCM203 and each NCM204 segment retain one infrastructure-only retry/skip.',
        'legacy_pacing': {'9224146': 'after new NCM202 allocation', '9226395': 'after terminal legacy masked/ranking job9243401'},
        'campaign_gpu_cap': 4,
        'success_goal': 'At least two complete NCM204 development epochs overnight, conditional on original fitted gates passing and scheduler capacity.',
    }
    save(path, receipt)
    print(json.dumps({'registration': str(path), 'status': 'REGISTERED'}, indent=2))


def execute():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM': raise ValueError('ARC only')
    reg = json.loads((OUT / 'registration.json').read_text())
    for rel, digest in reg['execution_source_sha256'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Operator source changed: ' + rel)
    path = OUT / 'execution.json'
    if path.exists(): raise FileExistsError('Inspect prior migration; never duplicate')
    from validate_no_meg_leak import audit
    preflights = {eid: audit(ROOT / f'experiment-manifests/{eid}.json', pending=True) for eid in reg['manifest_sha256']}
    before = graph_audit()
    old = live(reg['retired_running_job'])
    if old['JobName'] != 'NCM202_clean_5000_a1' or old['JobState'] not in {'RUNNING', 'COMPLETING'}:
        raise ValueError('Running capacity allocation changed; inspect first')
    pending = reg['retired_pending_jobs']
    for jid in [*pending, 9224146, 9226395]:
        if live(jid)['JobState'] != 'PENDING': raise ValueError('Pending job started: ' + str(jid))
    receipt = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'graph_before': before, 'preflights': preflights, 'new_jobs': [], 'held_old_jobs': [],
        'scientific_change': False, 'final_test_opened': False, 'released': False}
    save(path, receipt)
    try:
        for jid in [*pending, 9224146, 9226395]:
            run(['scontrol', '--clusters=htc', 'hold', str(jid)])
            receipt['held_old_jobs'].append(jid); save(path, receipt)
        # The primary already ran; the replacement consumes its remaining attempt.
        plan = [('NCM-202', 5000, 1), ('NCM-203', 10000, 2)]
        plan += [('NCM-204', end, 2) for end in range(5000, 60001, 5000)]
        predecessor = None
        for eid, end, attempts in plan:
            primary = None
            for attempt in range(attempts):
                env = f'ALL,NCM_GUARDED_ID={eid},NCM_GUARDED_END={end}'
                if attempt: env += ',NCM_GUARDED_PREVIOUS=' + str(primary)
                cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=12:00:00',
                    '--job-name=' + eid.replace('-', '') + f'_fast_{end}_a{attempt+1}', '--export=' + env]
                if predecessor: cmd += ['--dependency=afterany:' + str(predecessor)]
                cmd += ['submit-jobs/clean_direct_guarded.sbatch']
                jid = int(run(cmd).split(';')[0])
                entry = {'job_id': jid, 'experiment_id': eid, 'end_update': end,
                         'attempt': attempt + 1, 'predecessor': predecessor}
                receipt['new_jobs'].append(entry); save(path, receipt)
                state = live(jid)
                if state['JobState'] != 'PENDING' or state['RunTime'] != '00:00:00':
                    raise ValueError('Held replacement audit failed')
                if attempt == 0: primary = jid
                predecessor = jid
        first = receipt['new_jobs'][0]['job_id']
        # Pending legacy families share one residual lane; original own-arm edges remain.
        for jid, barrier in [(9224146, first), (9226395, 9243401)]:
            state = live(jid)
            import re
            dep = re.sub(r'\([^)]*\)', '', state.get('Dependency', ''))
            dep = '' if dep in {'', '(null)'} else dep
            dep = (dep + ',' if dep else '') + 'afterany:' + str(barrier)
            run(['scontrol', '--clusters=htc', 'update', f'JobId={jid}', 'Dependency=' + dep])
        # Stop only the clean-direct writer being migrated. Preserve all science.
        run(['scancel', '--clusters=htc', str(reg['retired_running_job'])])
        for _ in range(60):
            active = run(['squeue', '--clusters=htc', '-h', '-j', str(reg['retired_running_job']), '-o', '%T'])
            if not active: break
            time.sleep(2)
        else: raise RuntimeError('Old writer still active; replacements remain held')
        checkpoint = ROOT / 'artifacts/NCM-202/resume.pt'
        cursor = checkpoint_cursor(checkpoint, reg['manifest_sha256']['NCM-202'], 5000, 'updates')
        import os
        sealed = OUT / 'NCM202_migration_resume.pt'
        os.link(checkpoint, sealed)  # Atomic trainer replacement keeps this snapshot immutable.
        receipt['checkpoint'] = {'path': str(sealed), 'sha256': sha(sealed), 'cursor': cursor}
        save(path, receipt)
        # Preserve terminal/zero-work accounting and every original log.
        for jid in pending: run(['scancel', '--clusters=htc', str(jid)])
        after = graph_audit()
        receipt['graph_after'] = after; save(path, receipt)
        if after['maximum_gpu_antichain'] > 4: raise ValueError('GPU graph exceeds four lanes')
        for jid in [*(j['job_id'] for j in receipt['new_jobs']), 9224146, 9226395]:
            run(['scontrol', '--clusters=htc', 'release', str(jid)])
        receipt['released'] = True
        receipt['first_job'] = first; receipt['last_job'] = predecessor
        save(path, receipt)
        print(json.dumps({'status': 'RELEASED_FAST_EXACT_CHAIN', 'first': first,
                          'last': predecessor, 'cursor': cursor,
                          'graph_width': after['maximum_gpu_antichain']}, indent=2))
    except Exception as exc:
        receipt['operator_failure'] = repr(exc); save(path, receipt); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--register', action='store_true')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if a.register == a.execute: p.error('Choose --register or --execute')
    register() if a.register else execute()
