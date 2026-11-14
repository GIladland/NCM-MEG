#!/usr/bin/env python3
"""Bounded epoch30 monitoring and a gated, serial noADA CC10 experiment lane."""
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'campaign-status/epoch30_code_corruption_20261113'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'PREEMPTED',
            'BOOT_FAIL', 'OUT_OF_MEMORY', 'REVOKED', 'DEADLINE'}
RETRY = {'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def run(args):
    return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def verify_registration():
    reg = read(OUT / 'registration.json')
    for rel, expected in reg['sources'].items():
        if sha(ROOT / rel) != expected:
            raise ValueError('Registered source changed: ' + rel)
    for eid, expected in reg['manifest_sha256'].items():
        if sha(ROOT / f'experiment-manifests/{eid}.json') != expected:
            raise ValueError('Registered manifest changed: ' + eid)
    if sha(ROOT / 'experiment-manifests/NCM-298.json') != reg['baseline_manifest_sha256']:
        raise ValueError('Baseline manifest changed')
    return reg


def milestone_ready(reg, root=ROOT):
    spec = reg['delay_until']
    eid = spec['experiment_id']
    folder = root / 'artifacts' / eid
    expected = sha(root / f'experiment-manifests/{eid}.json')
    records = []
    for filename in ('validation278_native_epoch_030.json',
                     'validation278_coarse12_epoch_030.json', 'loss_epoch_030.json'):
        path = folder / filename
        if not path.exists():
            return False
        item = read(path)
        if item.get('epoch') != 30 or item.get('update') != 41610 or item.get('manifest_sha256') != expected:
            raise ValueError('Epoch30 artifact identity mismatch: ' + filename)
        if filename.startswith('validation') and item.get('rows') != 278:
            raise ValueError('Incomplete epoch30 validation panel')
        records.append(item)
    identities = {item.get('model_state_sha256') for item in records}
    if len(identities) != 1 or None in identities:
        raise ValueError('Epoch30 profiles/loss do not share one checkpoint')
    checkpoint = folder / 'model_epoch_030.pt'
    if not checkpoint.exists():
        return False
    if not zipfile.is_zipfile(checkpoint):
        raise ValueError('Incomplete epoch30 checkpoint archive')
    if not (OUT / 'epoch30_trigger.json').exists() and root == ROOT:
        import torch
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state.get('epoch') != 30 or state.get('update') != 41610 or state.get('manifest_sha256') != expected:
            raise ValueError('Epoch30 retained checkpoint header mismatch')
        hashes = []
        for name in ('encoder', 'bridge', 'decoder', 'head'):
            if name not in state['models']:
                continue
            digest = hashlib.sha256()
            for key, value in sorted(state['models'][name].items()):
                digest.update(key.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            hashes.append(digest.hexdigest())
        if hashlib.sha256(':'.join(hashes).encode()).hexdigest() != next(iter(identities)):
            raise ValueError('Retained epoch30 weights do not match evaluated model')
        del state
        save(OUT / 'epoch30_trigger.json', {'experiment_id': eid, 'epoch': 30, 'update': 41610,
            'model_state_sha256': next(iter(identities)), 'checkpoint_sha256': sha(checkpoint),
            'artifact_sha256': {name: sha(folder / name) for name in (
                'validation278_native_epoch_030.json', 'validation278_coarse12_epoch_030.json', 'loss_epoch_030.json')},
            'at_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
    return True


def account(job_id):
    raw = run(['sacct', '--clusters=htc', '-n', '-X', '-P', '-j', str(job_id),
               '--format=JobIDRaw,State,ExitCode'])
    rows = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(job_id)]
    if len(rows) != 1:
        return 'UNKNOWN', ''
    return rows[0][1].split()[0].rstrip('+'), rows[0][2]


def next_request(prior, state, exitcode, reg, root=ROOT):
    """One own-arm gate/segment transition; seed83 never starts automatically."""
    eid, end = prior['experiment_id'], prior['end_update']
    manifest_path = root / f'experiment-manifests/{eid}.json'
    m = read(manifest_path)
    folder = Path(m['artifact_root'])
    marker = folder / ('result.json' if end == m['updates'] else f'SEGMENT_{end:06d}.json')
    record = read(marker) if marker.exists() else None
    if record:
        if record.get('manifest_sha256') != sha(manifest_path) or record.get('update') != end:
            raise ValueError('Foreign/mismatched completion receipt')
    passed = state == 'COMPLETED' and exitcode == '0:0' and record is not None and record['status'] in {
        'PASSED', 'SEGMENT_COMPLETE', 'COMPLETED_FIXED60'}
    if passed:
        if end < m['updates']:
            return {'experiment_id': eid, 'end_update': m['segment_ends'][m['segment_ends'].index(end)+1], 'attempt': 1}, record
        sequence = reg['arms']['82']
        index = sequence.index(eid)
        if index < 3:
            following = read(root / f'experiment-manifests/{sequence[index+1]}.json')
            return {'experiment_id': sequence[index+1], 'end_update': following['segment_ends'][0], 'attempt': 1}, record
        return None, record
    if state in RETRY and prior['attempt'] == 1 and (folder / 'resume.pt').exists():
        return {'experiment_id': eid, 'end_update': end, 'attempt': 2}, record
    return None, record


def gpu_jobs():
    jobs = []
    raw = run(['squeue', '--clusters=htc', '-h', '-u', 'glandau', '-o', '%i|%j|%Z'])
    for line in raw.splitlines():
        jid, name, workdir = line.split('|')
        if workdir != str(ROOT):
            continue
        detail = run(['scontrol', '--clusters=htc', 'show', 'job', jid, '-o'])
        if 'gres/gpu' in detail or 'TresPerNode=gpu:' in detail:
            if not name.startswith(('PNT_', 'NAD_')):
                raise ValueError('Unregistered competing project GPU: ' + name)
            jobs.append((jid, name))
    return jobs


def route(reg, ready):
    with (ROOT / reg['resource_policy']['shared_dispatcher_lock']).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = OUT / 'lane_CC10.json'
        ledger = read(path) if path.exists() else {'jobs': [], 'events': [], 'status': 'WAITING_FOR_EPOCH30'}
        if ledger.get('status') == 'TERMINAL':
            return ledger
        if ledger['jobs']:
            prior = ledger['jobs'][-1]
            state, exitcode = account(prior['job_id'])
            if state not in TERMINAL:
                ledger['active_job_state'] = state
                return ledger
            if ledger.get('processed_job_id') != prior['job_id']:
                request, record = next_request(prior, state, exitcode, reg)
                ledger['next_request'] = request
                ledger['processed_job_id'] = prior['job_id']
                ledger['events'].append({'job_id': prior['job_id'], 'state': state,
                    'exitcode': exitcode, 'record_status': (record or {}).get('status'),
                    'at_utc': dt.datetime.now(dt.timezone.utc).isoformat()})
                if request is None:
                    ledger['status'] = 'TERMINAL'
                    ledger['terminal_record'] = record
                    save(path, ledger)
                    return ledger
        elif ready:
            m = read(ROOT / f'experiment-manifests/{reg["arms"]["82"][0]}.json')
            ledger['next_request'] = {'experiment_id': m['experiment_id'], 'end_update': 2, 'attempt': 1}
        if not ready or not ledger.get('next_request'):
            save(path, ledger)
            return ledger
        jobs = gpu_jobs()
        if len(jobs) >= 4 or sum(name.startswith('NAD_') for _, name in jobs) >= 3:
            ledger['status'] = 'WAITING_FOR_GLOBAL_GPU_SLOT'
            save(path, ledger)
            return ledger
        request = ledger['next_request']
        manifest = ROOT / f'experiment-manifests/{request["experiment_id"]}.json'
        # Full submission audit repeats the exact ancestry/derivative/alias checks.
        from register_code_corruption import provenance_verify
        m = provenance_verify(manifest)
        if m['seed'] != 82:
            raise ValueError('Deferred replication cannot be submitted')
        wall = '00:45:00' if m['phase'] == 'smoke' else '12:00:00' if m['phase'] == 'capacity32' else '08:00:00'
        name = f'NAD_CC10_s82_{m["phase"]}_{request["end_update"]}_a{request["attempt"]}'
        cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--job-name='+name, '--time='+wall,
            f'--export=ALL,PNT_MANIFEST=experiment-manifests/{m["experiment_id"]}.json,PNT_END={request["end_update"]}',
            'submit-jobs/code_corruption_model.sbatch']
        job_id = int(run(cmd).split(';')[0])
        entry = {**request, 'job_id': job_id, 'command': cmd, 'released': False}
        ledger['jobs'].append(entry)
        ledger['next_request'] = None
        ledger['status'] = 'HELD_FOR_RESOURCE_PROOF'
        save(path, ledger)
        proof = gpu_jobs()
        if len(proof) > 4 or sum(n.startswith('NAD_') for _, n in proof) > 3:
            raise ValueError('New CC10 job remains held: resource proof failed')
        entry['global_GPU_jobs_at_submission'] = proof
        save(path, ledger)
        run(['scontrol', '--clusters=htc', 'release', str(job_id)])
        entry['released'] = True
        ledger['status'] = 'SCHEDULED'
        save(path, ledger)
        return ledger


def jsonlines(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines)-1:
                raise
    return rows


def snapshot(eid):
    folder = ROOT / 'artifacts' / eid
    panels = sorted(folder.glob('validation278_native_epoch_*.json'))
    train = jsonlines(folder / 'training_epoch_means.jsonl')
    row = {'experiment_id': eid, 'latest_training_complete_epoch': train[-1] if train else None,
           'latest_generation_complete_epoch': None, 'epoch30_reached': False}
    row['training_finite'] = all(math.isfinite(float(v)) for r in train for v in r['complete_epoch_means'].values())
    if panels:
        p = read(panels[-1])
        row.update(latest_generation_complete_epoch=p['epoch'], update=p['update'],
            epoch30_reached=p['epoch'] >= 30, model_state_sha256=p['model_state_sha256'],
            strict_f1=p['strict_f1'], all_word_f1={c: v['all_word_macro_f1'] for c,v in p['secondary_metrics'].items()},
            strict_uplift=p['strict_f1']['matched']-p['strict_f1']['shuffled'],
            all_word_uplift=p['secondary_metrics']['matched']['all_word_macro_f1']-p['secondary_metrics']['shuffled']['all_word_macro_f1'],
            whole_sentence_concentration=p['whole_sentence_concentration']['matched'],
            collapse=p['collapse_diagnostics']['matched'], vocabulary=p['vocabulary'])
        loss = folder / f'loss_epoch_{p["epoch"]:03d}.json'
        row['loss'] = read(loss) if loss.exists() else {'status': 'EPOCH_EVALUATION_STILL_WRITING'}
    return row


def run_preflight(reg):
    receipt = OUT / 'preflight.json'
    if receipt.exists():
        if read(receipt).get('registration_sha256') != sha(OUT / 'registration.json'):
            raise ValueError('Foreign preflight receipt')
        return
    completed = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_conditioning_code_corruption',
        'tests.test_epoch30_code_corruption', 'tests.test_no_ada_runtime', 'tests.test_principled_runtime'],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    save(OUT / 'test_result.json', {'returncode': completed.returncode, 'output': completed.stdout})
    if completed.returncode or 'skipped=' in completed.stdout:
        raise ValueError('CPU implementation/protocol tests failed or skipped')
    from train_code_corruption import verify
    verify(ROOT / f'experiment-manifests/{reg["arms"]["82"][0]}.json')
    save(receipt, {'status': 'PASSED', 'registration_sha256': sha(OUT / 'registration.json'),
                   'tests': completed.stdout, 'model_updates': 0, 'generations': 0,
                   'confirmation_opened': False, 'final_test_opened': False})


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT / 'monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = verify_registration()
        window = int(os.environ.get('CC_WINDOW', '0'))
        if window >= reg['monitor_policy']['maximum_windows'] or dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(reg['expires_at_utc']):
            save(OUT / 'expiry.json', {'status': 'BOUNDED_MONITOR_EXPIRED', 'window': window})
            return
        run_preflight(reg)
        # Queue the successor before polling so a scheduler interruption preserves observation.
        windows_path = OUT / 'windows.json'
        windows = read(windows_path) if windows_path.exists() else {}
        key = str(window+1)
        if key not in windows:
            cmd = ['sbatch', '--clusters=htc', '--hold', '--parsable',
                '--dependency=afterany:'+os.environ['SLURM_JOB_ID'],
                f'--export=ALL,CC_WINDOW={window+1}', 'submit-jobs/epoch30_corruption_monitor.sbatch']
            job_id = int(run(cmd).split(';')[0])
            windows[key] = {'job_id': job_id, 'predecessor': int(os.environ['SLURM_JOB_ID']), 'released': False}
            save(windows_path, windows)
            run(['scontrol', '--clusters=htc', 'release', str(job_id)])
            windows[key]['released'] = True
            save(windows_path, windows)
        for poll in range(reg['monitor_policy']['polls_per_window']):
            verify_registration()
            ready = milestone_ready(reg)
            lane = route(reg, ready)
            ids = list(dict.fromkeys(reg['monitor_experiments'] + ([lane['jobs'][-1]['experiment_id']] if lane['jobs'] else [])))
            report = {'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'window': window,
                'corruption_launch_epoch30_gate_satisfied': ready, 'new_arm_lane': lane,
                'experiments': {eid: snapshot(eid) for eid in ids},
                'confirmation_opened': False, 'final_test_opened': False}
            report['alerts'] = [eid+': nonfinite training telemetry' for eid,r in report['experiments'].items() if not r['training_finite']]
            save(OUT / 'status.json', report)
            save(OUT / f'observation_{window:03d}_{poll}.json', report)
            print(json.dumps({'at_utc': report['at_utc'], 'ready': ready, 'lane': lane['status'],
                'epochs': {eid:r['latest_generation_complete_epoch'] for eid,r in report['experiments'].items()}, 'alerts': report['alerts']}), flush=True)
            if lane.get('status') == 'TERMINAL' and all(report['experiments'][eid]['epoch30_reached'] for eid in reg['monitor_experiments']):
                run(['scancel', '--clusters=htc', str(windows[key]['job_id'])])
                save(OUT / 'completion.json', {'status': 'MONITORING_AND_CC10_LANE_COMPLETE', 'at_utc': report['at_utc']})
                return
            if poll+1 < reg['monitor_policy']['polls_per_window']:
                time.sleep(reg['monitor_policy']['poll_seconds'])


if __name__ == '__main__':
    main()
