"""Authorize a fixed eight-epoch GLANCE baseline after the batch-64 GPU profile."""
import fcntl
import json
import os
import shlex
import shutil
import time

from admit_glance_sherlock_proof_20261217 import (
    ARTIFACTS, IB2T, OUT, ROOT, STATUS, read, required_space, run, sha, write,
)
from admit_glance_sherlock_profile_20261217 import PROOF_JOB, PYTHON, WORKER
from brainncm.slurm_inventory_20261201 import gpu_inventory

PROFILE_JOB = '9701505'
NAME = 'PNT_IB2T_glance_sherlock_full'
EPOCHS = 8
BANKS = {
    'standard': '4bf2a457cc03b319f23d5ad1ce3ecca27e5cfdad4620db4517ff3948e8a06d6d',
    'duration_matched': '593a4a839fc5b5f85b7323e2d9d9db05caf1bfd68d59148543a212eed4c52124',
}
DEV_CACHE = 'artifacts/glance_sherlock_text_cache_20261212/development.json'
DEV_CACHE_SHA = 'ae6196d7b097dede2be589dda0f0505387052b759477338332e7ab9a2d949bf7'
NTRAIN = 11014
BATCH = 64


def verify_job(job):
    acct = run(['sacct', '-M', 'htc', '-X', '-j', job, '-nP', '-o', 'JobIDRaw,State,ExitCode'])
    assert f'{job}|COMPLETED|0:0' in acct.splitlines()


def release_unused(admission):
    path = IB2T / admission['physical_reserve']
    assert path.parent == ARTIFACTS and path.suffix == '.reserve' and path.name.startswith('glance_sherlock_')
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    with os.fdopen(fd, 'r+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(stream.fileno())
        assert info.st_uid == os.getuid() and info.st_nlink == 1
        assert 0 <= info.st_size <= 512 * 2**20
        stream.truncate(0)
        stream.flush()
        os.fsync(stream.fileno())
        return info.st_blocks * 512


def main():
    assert ROOT.cwd() == ROOT
    os.umask(0o077)
    for job in (PROOF_JOB, PROFILE_JOB):
        verify_job(job)
    engineering = read(OUT / 'admission.json')
    profile_admission = read(OUT / 'profile_admission.json')
    assert (engineering['job_id'], profile_admission['job_id']) == (PROOF_JOB, PROFILE_JOB)
    recipe_path = IB2T / profile_admission['recipe_path']
    recipe_hash = profile_admission['contract_sha256']
    assert sha(recipe_path) == recipe_hash
    recipe = read(recipe_path)
    profile_path = IB2T / profile_admission['profile_receipt_path']
    profile = read(profile_path)
    assert profile['status'] == 'PASSED_GLANCE_FIXED_PRODUCTION_PROFILE'
    assert (profile['job_id'], profile['recipe_sha256']) == (PROFILE_JOB, recipe_hash)
    assert recipe['batch_size'] == BATCH and profile['batch_sizes'] == [64, 6, 64, 6]
    assert not profile['development_opened'] and profile['uninterrupted4_vs_2_plus_2_exact']
    assert sha(IB2T / DEV_CACHE) == DEV_CACHE_SHA
    plan = {'status': 'REGISTERED_GLANCE_SHERLOCK_FIXED_FULL',
            'recipe_sha256': recipe_hash, 'protected_opened': False, 'epochs': EPOCHS,
            'training_mean_control': True, 'expected_updates': ((NTRAIN + BATCH - 1) // BATCH) * EPOCHS,
            'production_profile': {'path': str(profile_path.relative_to(IB2T)), 'sha256': sha(profile_path)},
            'development_cache': {'path': DEV_CACHE, 'sha256': DEV_CACHE_SHA},
            'candidate_panel_sha256': BANKS}
    block = os.statvfs(ARTIFACTS).f_frsize
    def budget(payload):
        return ((payload + 8 * 2**20 + block - 1) // block) * block
    reserve_bytes = EPOCHS * (budget(profile['model_tensor_bytes']) +
                              budget(profile['midpoint']['bytes']) + 3 * budget(2**20))
    with (STATUS / 'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inventory = gpu_inventory(ROOT, runner=run)
        assert len(inventory) < 4 and all(name != NAME for _, name in inventory)
        assert not (OUT / 'full_admission.json').exists()
        released = {a['job_id']: release_unused(a) for a in (engineering, profile_admission)}
        minimum = required_space()
        free = shutil.disk_usage(ROOT).free
        for _ in range(6):
            if free >= minimum + reserve_bytes:
                break
            time.sleep(5)
            free = shutil.disk_usage(ROOT).free
        availability = {'fixed_epochs': EPOCHS, 'required_reserve_bytes': reserve_bytes,
                        'proof_reserve_blocks_released': released, 'free_bytes': free,
                        'protected_floor_and_obligations': minimum}
        write(OUT / 'full_storage_check.json', availability)
        assert free >= minimum + reserve_bytes, availability
        plan_rel = 'artifacts/glance_sherlock_fixed8_plan_20261217.json'
        write(IB2T / plan_rel, plan)
        identity = sha(IB2T / plan_rel)
        stem = f'glance_sherlock_fixed_full_{identity[:12]}'
        reserve = ARTIFACTS / f'{stem}.reserve'
        with reserve.open('xb') as stream:
            os.posix_fallocate(stream.fileno(), 0, reserve_bytes)
            os.fsync(stream.fileno())
            assert os.fstat(stream.fileno()).st_blocks * 512 >= reserve_bytes
        assert shutil.disk_usage(ROOT).free >= required_space()
        admission_rel = f'artifacts/{stem}.admission.json'
        cmd = shlex.join([PYTHON, WORKER, 'full', '--recipe', profile_admission['recipe_path'],
                          '--recipe-sha256', recipe_hash, '--full-plan', plan_rel,
                          '--full-plan-sha256', identity, '--admission', admission_rel])
        wrapper = (
            f'cd {shlex.quote(str(IB2T))} && '
            'export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
            'CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; '
            f'read -r digest < {shlex.quote(admission_rel + ".sha256")} || exit 2; '
            f'exec {cmd} --admission-sha256 "$digest"')
        job = run(['sbatch','-M','htc','--hold','--parsable','--partition=short',
                   '--account=engs-pnpl','--qos=standard','--gres=gpu:l40s:1',
                   '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
                   '--mem=32G','--cpus-per-task=4','--time=04:00:00','--no-requeue',
                   f'--job-name={NAME}','--output=submit-jobs/%x-%j.out',
                   '--error=submit-jobs/%x-%j.err','--wrap='+wrapper]).split(';')[0]
        assert job.isdecimal()
        try:
            detail = run(['scontrol','-M','htc','show','job',job,'-o'])
            fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
            assert fields['Reason'] == 'JobHeldUser' and fields['WorkDir'] == str(ROOT)
            assert fields['QOS'] == 'standard' and fields['TresPerNode'] == 'gpu:l40s:1'
            assert len(gpu_inventory(ROOT, runner=run)) <= 4
            admission = {'status': 'ADMITTED_GLANCE_SHERLOCK_FIXED_FULL', 'contract_sha256': identity,
                         'shared_four_gpu_cap_verified': True, 'qos': 'standard', 'job_id': job,
                         'first_epoch': 1, 'last_epoch': EPOCHS, 'reserve_bytes_at_entry': reserve_bytes,
                         'physical_reserve': str(reserve.relative_to(IB2T))}
            path = IB2T / admission_rel
            write(path, admission)
            with path.with_suffix('.json.sha256').open('x') as stream:
                stream.write(sha(path) + '\n')
            assert shutil.disk_usage(ROOT).free >= required_space()
            run(['scontrol','-M','htc','release',job])
            receipt = {**admission, 'full_plan_path': plan_rel, 'artifact_path': f'artifacts/{stem}'}
            write(OUT / 'full_admission.json', receipt)
            print(json.dumps(receipt), flush=True)
        except Exception:
            status = run(['squeue','-M','htc','-h','-j',job,'-o','%i|%j|%T|%R'])
            if status == f'{job}|{NAME}|PENDING|(JobHeldUser)':
                run(['scancel','-M','htc','-t','PENDING','-n',NAME,job])
            raise


if __name__ == '__main__':
    main()
