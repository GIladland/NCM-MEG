"""Continue the registered GLANCE run in bounded segments and check its train-loss plateau."""
import fcntl
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import time

from admit_glance_sherlock_full_20261217 import BATCH, NAME, NTRAIN
from admit_glance_sherlock_profile_20261217 import PYTHON, WORKER, WORKER_SHA
from admit_glance_sherlock_proof_20261217 import IB2T, OUT, ROOT, STATUS, read, run, sha, write
from brainncm.slurm_inventory_20261201 import gpu_inventory

FIRST_JOB = '9706660'
PATIENCE = 3
MIN_DELTA = .001
LIMIT = 24
OBSERVER = OUT/'loss_plateau_20261218'
SCRIPT = Path(__file__).resolve()


def original_plan():
    admission = read(OUT/'full_admission.json')
    profile = read(OUT/'profile_admission.json')
    plan_path = IB2T/admission['full_plan_path']
    assert sha(plan_path) == admission['contract_sha256'] and sha(IB2T/WORKER) == WORKER_SHA
    plan = read(plan_path)
    assert plan['epochs'] == 8 and not plan['protected_opened']
    assert sha(IB2T/profile['recipe_path']) == plan['recipe_sha256']
    return admission, profile, plan


def launch_watcher(prior_job):
    wrapper = 'export PYTHONPATH=.:scripts; exec ' + shlex.join(
        ['python3', str(SCRIPT), 'watch', prior_job])
    job = run(['sbatch', '-M', 'htc', '--parsable', '--partition=short', '--account=engs-pnpl',
               '--qos=standard', '--time=04:00:00', '--mem=1G', f'--dependency=afterany:{prior_job}',
               '--job-name=PNT_GLANCE_plateau_ctl', '--output=submit-jobs/%x-%j.out',
               '--error=submit-jobs/%x-%j.err', '--wrap='+wrapper]).split(';')[0]
    assert job.isdecimal()
    return job


def read_commits(folder, identity):
    history = []
    valid = set()
    for path in sorted(folder.glob('epoch_*.commit.json')):
        epoch = len(history) + 1
        tag = f'{epoch:04d}'
        assert path.name == f'epoch_{tag}.commit.json'
        commit = read(path)
        assert (commit['epoch'], commit['updates'], commit['plan_sha256']) == (
            epoch, epoch * math.ceil(NTRAIN / BATCH), identity)
        for key, filename in [('model', f'model_epoch_{tag}.pt'),
                              ('resume', f'resume_epoch_{tag}.pt'),
                              ('development', f'development_epoch_{tag}.json')]:
            binding = commit[key]
            artifact = folder/filename
            assert not artifact.is_symlink() and binding['file'] == filename
            assert artifact.stat().st_size == binding['bytes'] and sha(artifact) == binding['sha256']
            valid.add(filename)
        report = read(folder/commit['development']['file'])
        loss = report['training_mean_loss']
        assert math.isfinite(loss) and report['epoch'] == epoch and not report['held_out_final_opened']
        history.append({'epoch': epoch, 'mean_train_loss': loss})
        valid.add(path.name)
    assert len(history) >= 4
    assert {p.name for p in folder.iterdir() if not re.fullmatch(r'attempt_\d+\.json', p.name)} == valid
    return history


def train(extension, digest, worker_args):
    # Bind the execution extension without changing the frozen plan or checkpoint ancestry.
    import importlib
    sys.path.insert(0, str(IB2T/'scripts'))
    module = importlib.import_module(Path(WORKER).stem)
    assert sha(Path(module.__file__)) == WORKER_SHA
    record = read(extension)
    assert sha(extension) == digest and record['extension_worker_sha256'] == sha(SCRIPT)
    assert record['job_id'] == os.environ['SLURM_JOB_ID']
    original_verify = module.verify_full_plan

    def verify(reference, recipe, recipe_identity):
        plan, profile = original_verify(reference, recipe, recipe_identity)
        assert reference['sha256'] == record['contract_sha256']
        assert plan['epochs'] == 8 and 5 <= record['first_epoch'] <= record['last_epoch'] <= LIMIT
        return {**plan, 'epochs': record['last_epoch']}, profile

    module.verify_full_plan = verify
    sys.argv = [module.__file__, *worker_args]
    module.main()


def required_floor():
    return int(run([PYTHON, '-c',
                    'import sys; from pathlib import Path; sys.path.insert(0,str(Path(sys.argv[1])/"scripts")); '
                    'from classic_elf_proof_entry_20261212 import required_free_bytes; '
                    'print(required_free_bytes(Path(sys.argv[1]))[0])', str(IB2T)]))


def submit(admission, profile_admission, plan, first, last, root_floor):
    identity = admission['contract_sha256']
    inventory = gpu_inventory(ROOT, runner=run)
    if len(inventory) >= 4 or any(name == NAME for _, name in inventory):
        return None
    profile_path = IB2T/plan['production_profile']['path']
    assert sha(profile_path) == plan['production_profile']['sha256']
    profile = read(profile_path)
    reserve = IB2T/admission['physical_reserve']
    block = os.statvfs(reserve).f_frsize

    def budget(size):
        return ((size + 8*2**20 + block - 1) // block) * block

    minimum = (last-first+1) * (budget(profile['model_tensor_bytes']) +
                              budget(profile['midpoint']['bytes']) + 3*budget(2**20))
    with os.fdopen(os.open(reserve, os.O_RDWR | os.O_NOFOLLOW), 'r+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(stream.fileno())
        assert info.st_uid == os.getuid() and info.st_nlink == 1 and info.st_blocks*512 >= info.st_size
        increase = max(0, minimum - info.st_size)
        if shutil.disk_usage(ROOT).free < root_floor + increase:
            return None
        if increase:
            os.posix_fallocate(stream.fileno(), info.st_size, increase)
            os.fsync(stream.fileno())
        size = os.fstat(stream.fileno()).st_size
        assert size >= minimum and shutil.disk_usage(ROOT).free >= root_floor
    prefix = f'{admission["artifact_path"]}.plateau'
    before = shlex.join([PYTHON, str(SCRIPT), 'train'])
    after = shlex.join(['full', '--recipe', profile_admission['recipe_path'],
                        '--recipe-sha256', plan['recipe_sha256'], '--full-plan', admission['full_plan_path'],
                        '--full-plan-sha256', identity])
    wrapper = (f'cd {shlex.quote(str(IB2T))} && '
               'export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 '
               'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/data/engs-pnpl/glandau/BrainNCM; '
               f'lease="{prefix}.${{SLURM_JOB_ID}}.json"; '
               'read -r digest < "$lease.sha256" || exit 2; '
               f'exec {before} "$lease" "$digest" {after} --admission "$lease" --admission-sha256 "$digest"')
    job = run(['sbatch', '-M', 'htc', '--hold', '--parsable', '--partition=short', '--account=engs-pnpl',
               '--qos=standard', '--gres=gpu:l40s:1',
               '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
               '--mem=32G', '--cpus-per-task=4', '--time=05:30:00', '--no-requeue',
               f'--job-name={NAME}', '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err',
               '--wrap='+wrapper]).split(';')[0]
    assert job.isdecimal()
    try:
        detail = run(['scontrol', '-M', 'htc', 'show', 'job', job, '-o'])
        assert all(x in detail for x in ('Reason=JobHeldUser', f'WorkDir={ROOT}', 'QOS=standard', 'TresPerNode=gpu:l40s:1'))
        assert len(gpu_inventory(ROOT, runner=run)) <= 4
        lease = {**admission, 'job_id': job, 'first_epoch': first, 'last_epoch': last,
                 'extension_worker_sha256': sha(SCRIPT), 'reserve_bytes_at_entry': size}
        path = IB2T/f'{prefix}.{job}.json'
        write(path, lease)
        with path.with_suffix('.json.sha256').open('x') as stream:
            stream.write(sha(path)+'\n')
        watcher = launch_watcher(job)
        run(['scontrol', '-M', 'htc', 'release', job])
        result = {'gpu_job': job, 'observer_job': watcher, 'first_epoch': first, 'last_epoch': last}
        return result
    except Exception:
        current = run(['squeue', '-M', 'htc', '-h', '-j', job, '-o', '%i|%j|%T|%R'])
        if current == f'{job}|{NAME}|PENDING|(JobHeldUser)':
            run(['scancel', '-M', 'htc', '-t', 'PENDING', '-n', NAME, job])
        raise


def observe(job):
    assert job.isdecimal()
    admission, profile_admission, plan = original_plan()
    acct = run(['sacct', '-M', 'htc', '-X', '-j', job, '-nP', '-o', 'JobIDRaw,State,ExitCode'])
    terminal = next(row.split('|')[1:] for row in acct.splitlines() if row.startswith(job+'|'))
    folder = IB2T/admission['artifact_path']
    history = read_commits(folder, admission['contract_sha256'])
    best = min(history, key=lambda row: row['mean_train_loss'])
    last = history[-1]['epoch']
    stable = last >= 8 and min(row['mean_train_loss'] for row in history[:-PATIENCE]) - best['mean_train_loss'] < MIN_DELTA
    report = {'prior_gpu': job, 'accounting': terminal, 'history': history, 'minimum': best,
              'patience_epochs': PATIENCE, 'minimum_improvement': MIN_DELTA, 'budget_cap': LIMIT}
    receipt = OBSERVER/f'after_{job}.json'
    progress = last > (4 if job == FIRST_JOB else
                       read(folder.with_name(folder.name+f'.plateau.{job}.json'))['first_epoch']-1)
    if terminal[0] not in ('TIMEOUT', 'COMPLETED') or terminal[0]=='COMPLETED' and terminal[1]!='0:0' or not progress:
        report['status'] = 'NEEDS_REVIEW'
    elif stable or last >= LIMIT:
        report['status'] = 'LOSS_PLATEAU' if stable else 'BUDGET_REACHED_WITHOUT_PLATEAU'
    else:
        floor = required_floor()
        deadline = time.monotonic() + 3.75*3600
        while time.monotonic() < deadline:
            with (STATUS/'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                assert not receipt.exists()
                result = submit(admission, profile_admission, plan, last+1, min(LIMIT,last+4), floor)
                if result:
                    report.update(result, status='CONTINUATION_SUBMITTED')
                    write(receipt, report)
            if result:
                from publish_glance_sherlock_wandb_20261218 import submit as watch_in_wandb
                publication = watch_in_wandb(result['gpu_job'])
                print(report, publication, flush=True)
                return
            time.sleep(60)
        report['status'] = 'WAITING_FOR_SPACE_OR_GPU_SLOT'
    write(receipt, report)
    print(report, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    action = sys.argv[1]
    if action == 'train':
        train(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    elif action == 'watch':
        observe(sys.argv[2])
    else:
        assert action == 'schedule' and ROOT.cwd() == ROOT
        OBSERVER.mkdir(mode=0o700, exist_ok=True)
        with (OBSERVER/'schedule.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            initial = OBSERVER/'first_watcher.json'
            if not initial.exists():
                original_plan()
                write(initial, {'after_job': FIRST_JOB, 'observer_job': launch_watcher(FIRST_JOB),
                                'min_delta': MIN_DELTA, 'patience': PATIENCE, 'epoch_cap': LIMIT})
            print(read(initial), flush=True)
