"""Hand the registered GLANCE proof off to its fixed batch-64 training profile."""
import fcntl
import json
import os
import shlex
import shutil

from admit_glance_sherlock_proof_20261217 import (
    ARTIFACTS, IB2T, IDENTITY, OUT, REGISTRATION, RESERVE_BYTES, ROOT, STATUS, STEM,
    read, required_space, run, sha, write,
)
from brainncm.slurm_inventory_20261201 import gpu_inventory

WORKER = 'scripts/glance_sherlock_full_20261212.py'
WORKER_SHA = '6c838584cc4eea474801630c4769f99030557f04e4b1e709190c5c9ca2eb0ea8'
NAME = 'PNT_IB2T_glance_sherlock_profile'
PROOF_JOB = '9701494'
PYTHON = '/data/engs-pnpl/glandau/IB2T/.venv/bin/python'


def main():
    assert ROOT == ROOT.cwd()
    os.umask(0o077)
    account = run(['sacct', '-M', 'htc', '-X', '-j', PROOF_JOB, '-nP', '-o', 'JobIDRaw,State,ExitCode'])
    assert f'{PROOF_JOB}|COMPLETED|0:0' in account.splitlines()
    assert read(OUT / 'admission.json')['job_id'] == PROOF_JOB
    proof_rel = f'artifacts/{STEM}/proof.json'
    proof = read(IB2T / proof_rel)
    assert proof['status'] == 'PASSED_GLANCE_SHERLOCK_TRAINING32_ENGINEERING'
    assert (proof['job_id'], proof['registration_sha256']) == (PROOF_JOB, IDENTITY)
    assert proof['uninterrupted4_vs_2_plus_2_exact'] and not proof['development_opened']
    assert sha(IB2T / REGISTRATION) == IDENTITY and sha(IB2T / WORKER) == WORKER_SHA
    reg = read(IB2T / REGISTRATION)
    sources = dict(reg['source_sha256'])
    for rel in (WORKER, 'src/ib2t/glance_evaluation.py', 'src/ib2t/controls.py'):
        sources[rel] = sha(IB2T / rel)
    recipe = {'status': 'REGISTERED_GLANCE_SHERLOCK_FIXED_RECIPE', 'worker': WORKER,
              'manifest_sha256': reg['manifest_sha256'], 'fixed_samples': reg['fixed_samples'],
              'seed': reg['seed'], 'variant': 'combined_masked', 'protected_opened': False,
              'source_sha256': sources, 'batch_size': 64,
              'row_policy': 'all_fixed_training_rows_once_per_epoch_no_drop',
              'engineering_registration': {'path': REGISTRATION, 'sha256': IDENTITY},
              'engineering_proof': {'path': proof_rel, 'sha256': sha(IB2T / proof_rel)},
              'training_cache': reg['text_cache']}
    with (STATUS / 'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inventory = gpu_inventory(ROOT, runner=run)
        assert len(inventory) < 4 and all(name != NAME for _, name in inventory)
        minimum = required_space()
        assert shutil.disk_usage(ROOT).free >= minimum + RESERVE_BYTES
        recipe_rel = 'artifacts/glance_sherlock_fixed_batch64_recipe_20261217.json'
        write(IB2T / recipe_rel, recipe)
        identity = sha(IB2T / recipe_rel)
        stem = f'glance_sherlock_fixed_profile_{identity[:12]}'
        reserve = ARTIFACTS / f'{stem}.reserve'
        with reserve.open('xb') as stream:
            os.posix_fallocate(stream.fileno(), 0, RESERVE_BYTES)
            os.fsync(stream.fileno())
            assert os.fstat(stream.fileno()).st_blocks * 512 >= RESERVE_BYTES
        admission_rel = f'artifacts/{stem}.admission.json'
        base = shlex.join([PYTHON, WORKER, 'profile', '--recipe', recipe_rel,
                           '--recipe-sha256', identity, '--admission', admission_rel])
        wrapper = (
            f'cd {shlex.quote(str(IB2T))} && '
            'export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
            'CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; '
            f'read -r digest < {shlex.quote(admission_rel + ".sha256")} || exit 2; '
            f'exec {base} --admission-sha256 "$digest"')
        job = run(['sbatch', '-M', 'htc', '--hold', '--parsable', '--partition=short',
                   '--account=engs-pnpl', '--qos=standard', '--gres=gpu:l40s:1',
                   '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
                   '--mem=32G', '--cpus-per-task=4', '--time=01:00:00', '--no-requeue',
                   f'--job-name={NAME}', '--output=submit-jobs/%x-%j.out',
                   '--error=submit-jobs/%x-%j.err', '--wrap=' + wrapper]).split(';')[0]
        assert job.isdecimal()
        try:
            detail = run(['scontrol','-M','htc','show','job',job,'-o'])
            fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
            assert fields['Reason'] == 'JobHeldUser' and fields['WorkDir'] == str(ROOT)
            assert fields['QOS'] == 'standard' and fields['TresPerNode'] == 'gpu:l40s:1'
            assert len(gpu_inventory(ROOT, runner=run)) <= 4
            admission = {'status': 'ADMITTED_GLANCE_SHERLOCK_FIXED_PROFILE',
                         'contract_sha256': identity, 'shared_four_gpu_cap_verified': True,
                         'qos': 'standard', 'job_id': job, 'reserve_bytes_at_entry': RESERVE_BYTES,
                         'physical_reserve': str(reserve.relative_to(IB2T))}
            path = IB2T / admission_rel
            write(path, admission)
            with path.with_suffix('.json.sha256').open('x') as stream:
                stream.write(sha(path) + '\n')
            assert shutil.disk_usage(ROOT).free >= required_space()
            run(['scontrol','-M','htc','release',job])
            receipt = {**admission, 'proof_job_id': PROOF_JOB, 'recipe_path': recipe_rel,
                       'profile_receipt_path': f'artifacts/{stem}/proof.json'}
            write(OUT / 'profile_admission.json', receipt)
            print(json.dumps(receipt), flush=True)
        except Exception:
            status = run(['squeue','-M','htc','-h','-j',job,'-o','%i|%j|%T|%R'])
            if status == f'{job}|{NAME}|PENDING|(JobHeldUser)':
                run(['scancel','-M','htc','-t','PENDING','-n',NAME,job])
            raise


if __name__ == '__main__':
    main()
