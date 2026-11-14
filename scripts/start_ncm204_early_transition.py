#!/usr/bin/env python3
"""Execute the explicitly authorized, registered early transition to full training."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import live, run, save
from validate_clean_direct import sha
from supervise_registered_overnight import checkpoint_cursor, replace_dependency

BASE = ROOT / 'campaign-status/clean_direct_overnight_20261106'
OUT = BASE / 'early_transition_20261106'
OLD = 9275086
OLD_RETRY = 9275087
SUCCESSORS = [9274879, 9224146]
BROAD = 'gpu_mem:40GB|gpu_mem:48GB|gpu_mem:80GB|gpu_mem:94GB&os:redhat9&os_version:9.4&os_flavour:AlmaLinux'


def graph():
    """Use the original proof with a parallel, read-only scheduler snapshot."""
    import submit_joint_lexical as helper
    for attempt in range(3):
        queue = run(['squeue', '--clusters=htc', '-u', 'glandau', '-h', '-o', '%i|%j|%T|%R'])
        ids = [int(row.split('|')[0]) for row in queue.splitlines()
               if row.split('|')[1].startswith('NCM') and row.split('|')[3] != '(DependencyNeverSatisfied)']
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            states = dict(zip(ids, pool.map(live, ids)))
        original = helper.live
        helper.live = lambda jid: states[jid]
        try:
            return helper.graph_audit()
        except KeyError:
            if attempt == 2: raise
        finally:
            helper.live = original


def main():
    if str(ROOT) != '/data/engs-pnpl/glandau/BrainNCM': raise ValueError('ARC only')
    reg = json.loads((OUT / 'registration.json').read_text())
    for relative, digest in reg['source_sha256'].items():
        if sha(ROOT / relative) != digest: raise ValueError('Amendment source drift: ' + relative)
    for relative, digest in reg['manifest_and_guard_sha256'].items():
        if sha(ROOT / relative) != digest: raise ValueError('Amendment manifest drift: ' + relative)
    receipt_path = OUT / 'execution.json'
    if receipt_path.exists(): raise FileExistsError('Inspect prior transition; never duplicate')
    if (ROOT / 'artifacts/NCM-204').exists(): raise ValueError('Full-training artifact root already exists')
    if (ROOT / 'artifacts/NCM-203/PASSED_FITTED.json').exists(): raise ValueError('Capacity completed; inspect original gate')
    old = live(OLD)
    if old['JobState'] != 'RUNNING' or old['JobName'] != 'NCM203_204_relay_a1':
        raise ValueError('Original capacity writer changed')
    for jid in [OLD_RETRY, *SUCCESSORS]:
        if live(jid)['JobState'] != 'PENDING': raise ValueError('Pending successor changed')
    from run_clean_direct_guarded import check_registration
    from validate_no_meg_leak import audit
    check_registration()
    preflight = audit(ROOT / 'experiment-manifests/NCM-204.json', pending=False)
    receipt = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': reg['authorization'], 'preflight': preflight,
        'protocol_prerequisite_changed': True, 'training_recipe_changed': False,
        'new_jobs': [], 'released': False, 'final_test_opened': False, 'old_running': old}
    save(receipt_path, receipt)
    try:
        for jid in [OLD_RETRY, *SUCCESSORS]:
            run(['scontrol', '--clusters=htc', 'hold', str(jid)])
        predecessor = OLD
        for attempt in (1, 2):
            env = 'ALL,NCM_GUARDED_ID=NCM-204,NCM_GUARDED_END=5000'
            if attempt == 2: env += ',NCM_GUARDED_PREVIOUS=' + str(receipt['new_jobs'][0]['job_id'])
            command = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--time=06:00:00',
                '--partition=interactive,short', '--constraint=' + BROAD,
                '--job-name=NCM204_early_5000_a' + str(attempt), '--export=' + env,
                '--dependency=afterany:' + str(predecessor), 'submit-jobs/clean_direct_guarded.sbatch']
            jid = int(run(command).split(';')[0])
            entry = {'job_id': jid, 'experiment_id': 'NCM-204', 'end_update': 5000,
                'attempt': attempt, 'predecessor': predecessor, 'released': False}
            receipt['new_jobs'].append(entry); save(receipt_path, receipt)
            state = live(jid)
            if state['JobState'] != 'PENDING' or state['RunTime'] != '00:00:00' or 'gres/gpu=1' not in state.get('TRES', ''):
                raise ValueError('Held allocation verification failed')
            entry['held_state'] = state; predecessor = jid
        receipt['rewired'] = []
        for jid in SUCCESSORS:
            before = live(jid)
            if f':{OLD_RETRY}' not in before['Dependency']:
                raise ValueError('Expected relay dependency absent')
            dependency = replace_dependency(before['Dependency'], OLD_RETRY, predecessor)
            if dependency == before['Dependency']: raise ValueError('Expected relay dependency absent')
            run(['scontrol', '--clusters=htc', 'update', f'JobId={jid}', 'Dependency=' + dependency])
            receipt['rewired'].append({'job_id': jid, 'before': before['Dependency'], 'after': dependency})
            save(receipt_path, receipt)
        progress = BASE / f'workers/{OLD}/checkpoint_progress.json'
        receipt['capacity_last_progress'] = json.loads(progress.read_text())
        save(receipt_path, receipt)
        # Cancel only this allocation and its unstarted retry. Other model writers stay intact.
        run(['scancel', '--clusters=htc', str(OLD_RETRY)])
        run(['scancel', '--clusters=htc', str(OLD)])
        for _ in range(60):
            if not run(['squeue', '--clusters=htc', '-h', '-j', str(OLD), '-o', '%T']): break
            time.sleep(2)
        else: raise RuntimeError('Old writer still active; new jobs remain held')
        source = ROOT / 'artifacts/NCM-203/resume.pt'
        cursor = checkpoint_cursor(source, reg['capacity_manifest_sha256'], 10000, 'updates')
        sealed = OUT / 'NCM203_incomplete_resume.pt'
        os.link(source, sealed)
        partial = {'status': 'INCOMPLETE_USER_EARLY_TRANSITION', 'experiment_id': 'NCM-203',
            'manifest_sha256': reg['capacity_manifest_sha256'], 'registered_updates': 10000,
            'saved_cursor': cursor, 'last_observed_progress': receipt['capacity_last_progress'],
            'checkpoint_sha256': sha(sealed), 'checkpoint': str(sealed),
            'capacity_gate_passed': False, 'capacity_weights_promoted': False,
            'reason': reg['authorization'], 'final_test_opened': False}
        save(ROOT / 'artifacts/NCM-203/INCOMPLETE_USER_EARLY_TRANSITION.json', partial)
        receipt['capacity_preservation'] = partial; save(receipt_path, receipt)
        proof = graph()
        receipt['graph_held'] = proof; save(receipt_path, receipt)
        if proof['maximum_gpu_antichain'] > 4: raise ValueError('Campaign exceeds four GPU lanes')
        prior = BASE / 'execution.json'
        old_execution = json.loads(prior.read_text())
        save(OUT / 'execution_before_transition.json', old_execution)
        old_execution['new_jobs'].extend(receipt['new_jobs'])
        old_execution['early_transition_registration'] = str(OUT / 'registration.json')
        old_execution['retired_relay_for_user_transition'] = [OLD, OLD_RETRY]
        save(prior, old_execution)
        for jid in [*(entry['job_id'] for entry in receipt['new_jobs']), *SUCCESSORS]:
            run(['scontrol', '--clusters=htc', 'release', str(jid)])
        for entry in receipt['new_jobs']: entry['released'] = True
        receipt['released'] = True; save(receipt_path, receipt)
        print(json.dumps({'status': 'RELEASED_NCM204_EARLY_FULL_TRAINING',
            'jobs': [entry['job_id'] for entry in receipt['new_jobs']],
            'capacity_saved_update': cursor['update'], 'maximum_gpu_antichain': proof['maximum_gpu_antichain'],
            'leakage_audit': preflight['status'], 'final_test_opened': False}), flush=True)
    except Exception as exc:
        receipt['operator_failure'] = repr(exc); save(receipt_path, receipt); raise


if __name__ == '__main__': main()
