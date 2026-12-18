"""Admit the existing registered GLANCE GPU proof under the shared ARC lock."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from brainncm.slurm_inventory_20261201 import gpu_inventory

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')
IB2T = ROOT.parent / 'IB2T'
ARTIFACTS = IB2T / 'artifacts'
REGISTRATION = 'artifacts/glance_sherlock_training32_registered_20261212.json'
IDENTITY = '2f19773e1b4f7edd3fe751267a6758e57aaa9acf8d5dbe231bc43a6258c47fa0'
BATCH = 'submit-jobs/ib2t_glance_sherlock_training32_held_20261212.sbatch'
STEM = f'glance_sherlock_training32_{IDENTITY[:12]}'
NAME = 'PNT_IB2T_glance_sherlock_proof'
RESERVE_BYTES = 512 * 2**20
OUT = ROOT / 'campaign-status/glance_sherlock_proof_20261217'
STATUS = ROOT / 'campaign-status'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as stream:
        stream.write(json.dumps(data, indent=2, sort_keys=True) + '\n')


def run(args):
    return subprocess.check_output(args, text=True, timeout=25).strip()


def required_space():
    names = (
        't5_scaling_20261207/training_state.json',
        't5_scaling_44k_20261208/training_state.json',
        'scaling_armeni_admission_20261210/state.json',
        'boilerplate_train_clean_dev_20261211/binding_v2/scale_55750/training_state.json',
        'boilerplate_train_clean_dev_20261211/binding_v2/scale_66842/training_state.json',
        'new_contenders_full_report_20261211/contribution_state.json',
    )
    optional = ('t5_scaling_55k66k_20261211/scale_55460/training_state.json',
                't5_scaling_55k66k_20261211/scale_66552/training_state.json')
    amounts = [read(STATUS / name)['outstanding_bytes'] for name in
               (*names, *(name for name in optional if (STATUS / name).is_file()))]
    assert all(type(value) is int and value >= 0 for value in amounts)
    existing_glance_floor = 34 * 2**30 + sum(amounts) + 8 * 2**20
    t5 = read(STATUS / 't5_ar_scaling66_20261216/state.json')
    assert t5['status'] == 'SUBMITTED_TRAIN' and type(t5['required_bytes']) is int
    return max(existing_glance_floor, t5['required_bytes'])


def main():
    assert Path.cwd() == ROOT
    os.umask(0o077)
    reg = IB2T / REGISTRATION
    assert sha(reg) == IDENTITY
    contract = read(reg)
    assert contract['status'] == 'REGISTERED_GLANCE_SHERLOCK_TRAINING32'
    for name, digest in contract['source_sha256'].items():
        assert sha(IB2T / name) == digest, name
    for name in ('text_cache', 'signal_audit'):
        ref = contract[name]
        assert sha(IB2T / ref['path']) == ref['sha256'], name
    cache = read(IB2T / contract['text_cache']['path'])
    assert sha(IB2T / cache['tensors']['path']) == cache['tensors']['sha256']
    with (STATUS / 'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inventory = gpu_inventory(ROOT, runner=run)
        reserve = ARTIFACTS / f'{STEM}.reserve'
        assert not OUT.exists() and not reserve.exists() and not (ARTIFACTS / STEM).exists()
        assert len(inventory) < 4 and all(name != NAME for _, name in inventory)
        required = required_space()
        free = shutil.disk_usage(ROOT).free
        assert free >= required + RESERVE_BYTES, (free, required, RESERVE_BYTES)
        with reserve.open('xb') as stream:
            os.posix_fallocate(stream.fileno(), 0, RESERVE_BYTES)
            os.fsync(stream.fileno())
            assert os.fstat(stream.fileno()).st_blocks * 512 >= RESERVE_BYTES
        assert shutil.disk_usage(ROOT).free >= required
        job = run(['sbatch', '-M', 'htc', '--hold', '--parsable', f'--job-name={NAME}',
                   str(IB2T / BATCH), REGISTRATION, IDENTITY]).split(';')[0]
        assert job.isdecimal()
        try:
            detail = run(['scontrol', '-M', 'htc', 'show', 'job', job, '-o'])
            fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
            expected = {'JobName': NAME, 'Reason': 'JobHeldUser', 'QOS': 'standard',
                        'WorkDir': str(ROOT), 'TresPerNode': 'gpu:l40s:1', 'Requeue': '0'}
            assert all(fields.get(key) == value for key, value in expected.items()), fields
            assert len(gpu_inventory(ROOT, runner=run)) <= 4
            admission = {'status': 'ADMITTED_GLANCE_SHERLOCK_TRAINING32',
                         'registration_sha256': IDENTITY, 'job_id': job,
                         'physical_reserve': str(reserve.relative_to(IB2T)), 'reserve_bytes': RESERVE_BYTES}
            target = ARTIFACTS / f'{STEM}_{job}.admission.json'
            write(target, admission)
            with target.with_suffix('.json.sha256').open('x') as stream:
                stream.write(sha(target) + '\n')
            OUT.mkdir()
            receipt = {**admission, 'admission_sha256': sha(target), 'free_bytes_after_reserve': shutil.disk_usage(ROOT).free,
                       'protected_floor_and_obligations': required, 'shared_gpu_jobs_before': inventory}
            write(OUT / 'admission.json', receipt)
            assert shutil.disk_usage(ROOT).free >= required_space()
            run(['scontrol', '-M', 'htc', 'release', job])
        except Exception:
            detail = run(['squeue', '-M', 'htc', '-h', '-j', job, '-o', '%i|%j|%T|%R'])
            if detail == f'{job}|{NAME}|PENDING|(JobHeldUser)':
                run(['scancel', '-M', 'htc', '-t', 'PENDING', '-n', NAME, job])
            raise
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
