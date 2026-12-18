"""Admit the remaining epochs of the existing, committed GLANCE run."""
import fcntl
import os
import re
import shlex
import shutil

from admit_glance_sherlock_full_20261217 import BATCH, EPOCHS, NAME, NTRAIN
from admit_glance_sherlock_profile_20261217 import PYTHON, WORKER, WORKER_SHA
from admit_glance_sherlock_proof_20261217 import ARTIFACTS, IB2T, OUT, ROOT, STATUS, read, run, sha, write
from brainncm.slurm_inventory_20261201 import gpu_inventory


def main():
    os.umask(0o077)
    assert ROOT.cwd() == ROOT
    previous = read(OUT / 'full_admission.json')
    job = previous['job_id']
    assert job == '9701822'
    acct = run(['sacct', '-M', 'htc', '-X', '-j', job, '-nP', '-o', 'JobIDRaw,State'])
    assert f'{job}|TIMEOUT' in acct.splitlines()
    identity = previous['contract_sha256']
    plan_path = IB2T / previous['full_plan_path']
    assert sha(plan_path) == identity and sha(IB2T / WORKER) == WORKER_SHA
    plan = read(plan_path)
    assert plan['epochs'] == EPOCHS and not plan['protected_opened']
    profile_admission = read(OUT / 'profile_admission.json')
    recipe = IB2T / profile_admission['recipe_path']
    assert sha(recipe) == plan['recipe_sha256'] == profile_admission['contract_sha256']
    profile_path = IB2T / plan['production_profile']['path']
    assert sha(profile_path) == plan['production_profile']['sha256']
    profile = read(profile_path)
    folder = IB2T / previous['artifact_path']
    first = 5
    expected = set()
    for epoch in range(1, first):
        tag = f'{epoch:04d}'
        commit_path = folder / f'epoch_{tag}.commit.json'
        commit = read(commit_path)
        assert (commit['epoch'], commit['updates'], commit['plan_sha256']) == (
            epoch, epoch * ((NTRAIN + BATCH - 1) // BATCH), identity)
        for kind, filename in [('model', f'model_epoch_{tag}.pt'),
                               ('resume', f'resume_epoch_{tag}.pt'),
                               ('development', f'development_epoch_{tag}.json')]:
            path = folder / filename
            assert not path.is_symlink() and commit[kind] == {
                'file': filename, 'sha256': sha(path), 'bytes': path.stat().st_size}
            expected.add(filename)
        expected.add(commit_path.name)
    reserve = IB2T / previous['physical_reserve']
    assert reserve == folder.with_suffix('.reserve') and reserve.parent == ARTIFACTS
    block = os.statvfs(reserve).f_frsize

    def allowance(payload):
        return ((payload + 8 * 2**20 + block - 1) // block) * block

    needed = (EPOCHS - first + 1) * (allowance(profile['model_tensor_bytes']) +
                                     allowance(profile['midpoint']['bytes']) + 3 * allowance(2**20))
    # Use the same floor logic as the frozen worker and reuse the physical reserve.
    floor_source = IB2T / 'scripts/classic_elf_proof_entry_20261212.py'
    recipe_data = read(recipe)
    if 'source_sha256' in recipe_data and str(floor_source.relative_to(IB2T)) in recipe_data['source_sha256']:
        assert sha(floor_source) == recipe_data['source_sha256'][str(floor_source.relative_to(IB2T))]
    floor_code = run([PYTHON, '-c',
                      'import sys; from pathlib import Path; sys.path.insert(0, str(Path(sys.argv[1]) / "scripts")); '
                      'from classic_elf_proof_entry_20261212 import required_free_bytes; '
                      'print(required_free_bytes(Path(sys.argv[1]))[0])', str(IB2T)])
    receipt = OUT / 'resume_epochs05_08_20261218.json'
    with (STATUS / 'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not receipt.exists()
        inventory = gpu_inventory(ROOT, runner=run)
        assert len(inventory) < 4 and all(name != NAME for _, name in inventory)
        assert {p.name for p in folder.iterdir() if not re.fullmatch(r'attempt_\d+\.json', p.name)} == expected
        assert not reserve.is_symlink()
        info = reserve.stat()
        assert info.st_uid == os.getuid() and info.st_nlink == 1 and info.st_blocks * 512 >= info.st_size >= needed
        assert shutil.disk_usage(ROOT).free >= int(floor_code)
        admission_prefix = f'artifacts/{folder.name}.resume'
        cmd = shlex.join([PYTHON, WORKER, 'full', '--recipe', str(recipe.relative_to(IB2T)),
                          '--recipe-sha256', plan['recipe_sha256'], '--full-plan', previous['full_plan_path'],
                          '--full-plan-sha256', identity])
        wrapper = (
            f'cd {shlex.quote(str(IB2T))} && '
            'export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
            'CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; '
            f'admission="{admission_prefix}.${{SLURM_JOB_ID}}.json"; '
            'read -r digest < "$admission.sha256" || exit 2; '
            f'exec {cmd} --admission "$admission" --admission-sha256 "$digest"')
        new_job = run(['sbatch', '-M', 'htc', '--hold', '--parsable', '--partition=short',
                       '--account=engs-pnpl', '--qos=standard', '--gres=gpu:l40s:1',
                       '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
                       '--mem=32G', '--cpus-per-task=4', '--time=05:30:00', '--no-requeue',
                       f'--job-name={NAME}', '--output=submit-jobs/%x-%j.out',
                       '--error=submit-jobs/%x-%j.err', '--wrap='+wrapper]).split(';')[0]
        assert new_job.isdecimal()
        try:
            detail = run(['scontrol', '-M', 'htc', 'show', 'job', new_job, '-o'])
            fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
            assert (fields['Reason'], fields['WorkDir'], fields['QOS'], fields['TresPerNode']) == (
                'JobHeldUser', str(ROOT), 'standard', 'gpu:l40s:1')
            assert len(gpu_inventory(ROOT, runner=run)) <= 4
            admission = {**previous, 'job_id': new_job, 'first_epoch': first, 'last_epoch': EPOCHS,
                         'reserve_bytes_at_entry': info.st_size}
            path = IB2T / f'{admission_prefix}.{new_job}.json'
            write(path, admission)
            with path.with_suffix('.json.sha256').open('x') as stream:
                stream.write(sha(path) + '\n')
            run(['scontrol', '-M', 'htc', 'release', new_job])
        except Exception:
            current = run(['squeue', '-M', 'htc', '-h', '-j', new_job, '-o', '%i|%j|%T|%R'])
            if current == f'{new_job}|{NAME}|PENDING|(JobHeldUser)':
                run(['scancel', '-M', 'htc', '-t', 'PENDING', '-n', NAME, new_job])
            raise
        result = {**admission, 'prior_job': job, 'committed_update': commit['updates'],
                  'additional_storage_reserved': 0, 'minimum_free_bytes': int(floor_code)}
        write(receipt, result)
        print(result, flush=True)


if __name__ == '__main__':
    main()
