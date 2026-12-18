"""Read-only ARC observer for the two autoregressive T5 epoch-40 milestones."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

OUT = Path(__file__).resolve().parents[1] / 'campaign-status/t5_epoch40_watch_20261216'
POLL_SECONDS = 180

REMOTE = r"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

root = Path('/data/engs-pnpl/glandau/BrainNCM')
def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def last_sample(path):
    if not path.is_file():
        return {}
    with path.open('rb') as handle:
        handle.seek(max(0, path.stat().st_size - 16384))
        lines = handle.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
            return {key: row[key] for key in ('epoch', 'optimizer_update')}
        except (ValueError, KeyError):
            continue
    return {}

def observe(status_folder, manifest, artifact, panel_tag, rows, steps):
    registration = read(status_folder / 'registration.json')
    identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert registration['manifest_sha256'] == identity
    state = read(status_folder / 'state.json')
    jid = state['gpu']
    if jid is None:
        admission = read(status_folder.parent / 'armeni_loso_t5_ar_proof003_20261216/admission.json')
        if panel_tag == 'armeni' and state['status'].startswith('WAITING_SOURCE_PROOF'):
            jid = admission.get('job_id')
    accounting = None
    if jid:
        raw = subprocess.check_output(['sacct', '-M', 'htc', '-X', '-j', str(jid),
                '-nP', '-o', 'JobIDRaw,State,ExitCode,Elapsed'], text=True, timeout=15)
        accounting = next((line.split('|')[1:] for line in raw.splitlines()
                           if line.split('|')[0] == str(jid)), None)
    allocation = read(status_folder / f'allocation_{jid}.json') if jid else {}
    committed = max(state['update'], allocation.get('update', 0))
    complete = 0
    for epoch in range(1, 41):
        p = artifact / f'validation{panel_tag}_native_epoch_{epoch:03d}.json'
        c = artifact / f'model_epoch_{epoch:03d}.identity.json'
        weights = c.with_name(f'model_epoch_{epoch:03d}.pt')
        if not (p.is_file() and c.is_file() and weights.is_file()):
            break
        checkpoint = read(c)
        assert checkpoint['manifest_sha256'] == identity
        assert (checkpoint['epoch'], checkpoint['update'], checkpoint['bytes']) == (
            epoch, steps * epoch, weights.stat().st_size)
        complete = epoch
    verified = complete == 40 and committed >= steps * 40
    result = dict(status=state['status'], gpu_job=jid, accounting=accounting, committed_update=committed,
                  last_training_sample=last_sample(artifact / 'training_samples.jsonl'),
                  saved_epochs_through_40=complete, target_update=steps * 40, epoch40_verified=verified,
                  manifest_sha256=identity)
    for key in ('error', 'required_bytes'):
        if key in state:
            result[key] = state[key]
    if verified:
        for epoch in range(1, 41):
            panel_path = artifact / f'validation{panel_tag}_native_epoch_{epoch:03d}.json'
            panel = read(panel_path)
            checkpoint = read(artifact / f'model_epoch_{epoch:03d}.identity.json')
            assert (panel['rows'], panel['epoch'], panel['update'], panel['manifest_sha256'],
                    panel['model_state_sha256']) == (rows, epoch, epoch * steps, identity,
                                                    checkpoint['model_state_sha256'])
        result['epoch40_checkpoint_sha256'] = checkpoint['checkpoint_sha256']
        result['epoch40_panel_sha256'] = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    return result

status = root / 'campaign-status'
artifacts = root / 'artifacts'
armeni = status / 'armeni_loso_t5_ar_train003_20261216'
cases = {
    'scaling_66k_t5_ar': (status / 't5_ar_scaling66_20261216',
                        root / 'experiment-manifests/t5-ar-scaling66842-s84.json',
                        artifacts / 't5-ar-scaling66842-s84', '1026', 1026, 8356),
    'armeni_held003_t5_ar': (armeni, armeni / 'manifest.json',
                           artifacts / 'armeni-loso-t5-ar-held003-s84', '_armeni', 946, 713),
}
report = {'shared_free_bytes': shutil.disk_usage(root).free, 'runs': {}}
for key, config in cases.items():
    try:
        report['runs'][key] = observe(*config)
    except (AssertionError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        report['runs'][key] = {'observer_error': type(error).__name__, 'detail': str(error)}
print(json.dumps(report))
"""


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(name, payload):
    path = OUT / name
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def watch():
    OUT.mkdir(exist_ok=True, mode=0o700)
    with (OUT / 'observer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save('observer_receipt.json', {'pid': os.getpid(), 'started_utc': utc(),
                                      'poll_seconds': POLL_SECONDS, 'mode': 'read_only'})
        milestones = {}
        end = time.monotonic() + 8 * 24 * 60 * 60
        while time.monotonic() < end:
            try:
                observed = json.loads(subprocess.check_output(
                    ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'arc', 'python3 -'],
                    input=REMOTE, text=True, timeout=45, stderr=subprocess.PIPE))
                observed['observed_utc'] = utc()
                save('latest.json', observed)
                for name, result in observed['runs'].items():
                    if result.get('epoch40_verified') and name not in milestones:
                        milestones[name] = {**result, 'observed_utc': observed['observed_utc']}
                        save('epoch40_milestones.json', milestones)
                    if result.get('status', '').startswith('STOPPED') and not result.get('epoch40_verified'):
                        save(f'{name}_blocked.json', {**result, 'observed_utc': observed['observed_utc']})
                if len(milestones) == len(observed['runs']):
                    return
            except (subprocess.SubprocessError, ValueError, OSError) as error:
                save('access_error.json', {'observed_utc': utc(), 'error': str(error)})
            time.sleep(POLL_SECONDS)
        save('observer_expired.json', {'observed_utc': utc(), 'completed_runs': sorted(milestones)})


if __name__ == '__main__':
    watch()
