#!/usr/bin/env python3
"""Apply the explicit noADA COMBINED stop; preserve contrastive-only training."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')
OUT = ROOT / 'campaign-status/noada_combined_stop_20261113'
LANES = ROOT / 'campaign-status/no_ada_20261111'
CC = ROOT / 'campaign-status/epoch30_code_corruption_20261113'
MODEL = 9357994
CALLBACK = 9357995
CONTINUING_MODEL = 9359258
CONTINUING_CALLBACK = 9359259


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def detail(job_id, name, command):
    value = run(['scontrol', '--clusters=htc', 'show', 'job', '-o', str(job_id)])
    for expected in [f'JobName={name} ', f'WorkDir={ROOT} ', f'Command={ROOT / command} ']:
        if expected not in value:
            raise ValueError(f'Unexpected job identity {job_id}: {expected}')
    return value


def queue():
    return run(['squeue', '--clusters=htc', '-u', 'glandau', '-o', '%.18i %.12T %.46j %.10M %.25R'])


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'execution.json').exists():
        raise ValueError('Operation already has an execution receipt; inspect before repeating')
    manifest = read(ROOT / 'experiment-manifests/NCM-322.json')
    assert manifest['ADA_supervision']['contrastive_weight'] == 2
    assert manifest['ADA_supervision']['cosine_weight'] == 0
    before = queue()
    model_detail = detail(MODEL, 'NAD_NAD_COMBINED_s82_full_25000_a1', 'submit-jobs/no_ada_model.sbatch')
    callback_detail = detail(CALLBACK, 'PNT_noada_priority_v3', 'submit-jobs/noada_priority_v3.sbatch')
    assert f'afterany:{MODEL}' in callback_detail
    continuing_detail = detail(CONTINUING_MODEL, 'NAD_NAD_CONTRASTIVE_s82_full_5000_a1', 'submit-jobs/contrastive_only_model.sbatch')
    continuing_callback = detail(CONTINUING_CALLBACK, 'PNT_noada_priority_v3', 'submit-jobs/noada_priority_v3.sbatch')
    assert f'afterany:{CONTINUING_MODEL}' in continuing_callback
    assert 'JobState=RUNNING ' in continuing_detail

    windows = read(CC / 'windows.json')
    allowed_monitors = {int(x['job_id']) for x in windows.values()}
    monitor_jobs = []
    for line in run(['squeue', '--clusters=htc', '-h', '-u', 'glandau', '-o', '%i|%j|%T|%Z']).splitlines():
        job_id, name, state, workdir = line.split('|')
        if name == 'NAD_epoch30_CC10_monitor' and workdir == str(ROOT):
            if int(job_id) not in allowed_monitors:
                raise ValueError('Monitor not recorded in the bounded window ledger')
            value = detail(int(job_id), name, 'submit-jobs/epoch30_corruption_nodeguard.sbatch')
            monitor_jobs.append({'job_id': int(job_id), 'state': state, 'detail': value})

    registration = {
        'status': 'REGISTERED_BEFORE_SCHEDULER_CHANGE',
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'user_authorization': 'ok, kill it, and continue to the new expriemnt please - with contrastive only',
        'stop_experiment': 'NCM-298', 'stop_model_job_id': MODEL,
        'stop_controller_job_id': CALLBACK,
        'reason': 'Severe persistent whole-sentence collapse on development validation278.',
        'scientific_status': 'USER_STOPPED_COLLAPSED_DEVELOPMENT_INCOMPLETE',
        'supersedes_prior_epoch30_minimum': True,
        'continue_experiment': 'NCM-322',
        'continue_model_job_id': CONTINUING_MODEL,
        'continue_controller_job_id': CONTINUING_CALLBACK,
        'contrastive_weight': 2, 'cosine_weight': 0,
        'stale_epoch30_monitor_jobs_to_cancel': monitor_jobs,
        'code_corruption': 'REGISTERED_DEFERRED_PREREQUISITE_UNMET; no epoch30 gate waiver or new launch.',
        'checkpoints_results_and_all_prior_records_preserved': True,
        'scientific_sources_and_manifests_changed': False,
        'new_model_jobs': 0, 'remote_scientific_asset_transfers': 0,
        'confirmation_opened': False, 'final_test_opened': False,
        'manifest_sha256': {eid: hashlib.sha256((ROOT / f'experiment-manifests/{eid}.json').read_bytes()).hexdigest()
                            for eid in ['NCM-298', 'NCM-322', 'NCM-330']},
    }
    save(OUT / 'registration.json', registration)

    # Cancel the queued monitor before its predecessor; no successor should wake.
    for item in sorted(monitor_jobs, key=lambda x: x['state'] == 'RUNNING'):
        run(['scancel', '--clusters=htc', str(item['job_id'])])

    with (LANES / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = LANES / 'lane_NAD_COMBINED.json'
        ledger = read(path)
        latest = ledger['jobs'][-1]
        assert ledger['family'] == 'NAD_COMBINED'
        assert latest['experiment_id'] == 'NCM-298' and latest['job_id'] == MODEL
        assert latest['controller_job_id'] == CALLBACK
        assert ledger.get('next_request') is None
        save(OUT / 'lane_NAD_COMBINED_before.json', ledger)
        # Mark processed under the same lock as every dispatcher before scancel.
        ledger['processed_job_id'] = MODEL
        ledger['next_request'] = None
        ledger['status'] = registration['scientific_status']
        ledger['user_stop_20261113'] = {
            'at_utc': registration['at_utc'], 'registration': str(OUT / 'registration.json'),
            'continue_seed82': False, 'start_seed83': False,
            'supersedes_prior_epoch30_minimum': True, 'preserve_all_artifacts': True,
        }
        ledger.setdefault('events', []).append({
            'job_id': MODEL, 'experiment_id': 'NCM-298', 'state': 'CANCELLED_BY_USER',
            'record_status': registration['scientific_status'], 'at_utc': registration['at_utc'],
            'budget_completed': False,
        })
        save(path, ledger)
        cc_path = CC / 'lane_CC10.json'
        cc = read(cc_path)
        assert not cc['jobs'], 'CC10 already started: inspect before altering it'
        save(OUT / 'lane_CC10_before.json', cc)
        cc.update(status='TERMINAL', next_request=None,
                  scientific_status='REGISTERED_DEFERRED_PREREQUISITE_UNMET',
                  terminal_record={'status': 'BASELINE_USER_STOPPED_BEFORE_EPOCH30',
                                   'registration': str(OUT / 'registration.json'),
                                   'gate_waived': False})
        save(cc_path, cc)
        run(['scancel', '--clusters=htc', str(CALLBACK)])
        run(['scancel', '--clusters=htc', str(MODEL)])

    preserved = detail(CONTINUING_MODEL, 'NAD_NAD_CONTRASTIVE_s82_full_5000_a1', 'submit-jobs/contrastive_only_model.sbatch')
    assert 'JobState=RUNNING ' in preserved
    continuation = detail(CONTINUING_CALLBACK, 'PNT_noada_priority_v3', 'submit-jobs/noada_priority_v3.sbatch')
    assert f'afterany:{CONTINUING_MODEL}' in continuation
    resume = ROOT / 'artifacts/NCM-298/resume.pt'
    assert resume.is_file() and resume.stat().st_size > 0
    native = sorted((ROOT / 'artifacts/NCM-298').glob('validation278_native_epoch_*.json'))
    last_panel = read(native[-1])
    receipt = {
        'status': 'APPLIED', 'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'registration_sha256': hashlib.sha256((OUT / 'registration.json').read_bytes()).hexdigest(),
        'queue_before': before, 'queue_after': queue(),
        'stopped_model_before': model_detail, 'stopped_controller_before': callback_detail,
        'continuing_model_before': continuing_detail,
        'continuing_model_after': preserved, 'continuing_controller_after': continuation,
        'noada_lane_after': read(LANES / 'lane_NAD_COMBINED.json'),
        'CC10_lane_after': read(CC / 'lane_CC10.json'),
        'preserved_resume_path': str(resume), 'preserved_resume_bytes': resume.stat().st_size,
        'last_complete_noada_epoch': last_panel['epoch'], 'last_complete_noada_update': last_panel['update'],
        'scientific_sources_and_manifests_changed': False,
        'confirmation_opened': False, 'final_test_opened': False,
    }
    save(OUT / 'execution.json', receipt)
    print(json.dumps({key: receipt[key] for key in [
        'status', 'at_utc', 'queue_after', 'preserved_resume_path',
        'preserved_resume_bytes', 'last_complete_noada_epoch', 'last_complete_noada_update'
    ]}, indent=2))


if __name__ == '__main__':
    main()
