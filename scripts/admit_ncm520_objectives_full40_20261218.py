"""Admit one fresh 11k recipe at a time under the existing project GPU cap."""
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

from admit_glance_sherlock_proof_20261217 import ROOT, STATUS, read, run, sha, write
from brainncm.slurm_inventory_20261201 import gpu_inventory

OUT = STATUS/'ncm520_objectives_full40_20261218'
PLAN = ROOT/'experiment-plans/ncm520_objectives_full40_20261218.json'
WORKER = ROOT/'scripts/train_ncm520_objectives_full40_20261218.py'
PYTHON = '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
ARMS = ('lower_lexical', 'duration_negatives', 'late_code_margin')
NAME = 'PNT_NCM520_full40'


def submit(index, plan):
    arm = ARMS[index]
    receipt = OUT/f'{arm}_admission.json'
    if receipt.exists():
        return read(receipt)
    assert not (OUT/arm).exists()
    inventory = gpu_inventory(ROOT, runner=run)
    if len(inventory) >= 4 or any(name == NAME for _, name in inventory):
        return None
    if shutil.disk_usage(ROOT).free < plan['minimum_free_bytes'] + 32*2**20:
        return None
    identity = sha(PLAN)
    wrapper = ('export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 '
               'CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.:scripts:vendor/ncm '
               'HF_HOME=artifacts/huggingface-cache XDG_CACHE_HOME=artifacts/runtime-cache '
               'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; exec ' +
               shlex.join([PYTHON, str(Path(__file__).with_name('finalize_ncm520_full40_20261218.py')),
                           'train', str(PLAN), identity, arm]))
    job = run(['sbatch', '-M', 'htc', '--hold', '--parsable', '--partition=short',
               '--account=engs-pnpl', '--qos=standard', '--gres=gpu:l40s:1',
               '--constraint=gpu_sku:L40S&os:redhat9&os_version:9.4&os_flavour:AlmaLinux',
               '--cpus-per-task=4', '--mem=48G', '--time=09:00:00', '--no-requeue',
               f'--job-name={NAME}', '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err',
               '--wrap='+wrapper]).split(';')[0]
    assert job.isdecimal()
    try:
        detail = run(['scontrol', '-M', 'htc', 'show', 'job', job, '-o'])
        assert all(value in detail for value in ('Reason=JobHeldUser', f'WorkDir={ROOT}',
                                                 'QOS=standard', 'TresPerNode=gpu:l40s:1'))
        assert len(gpu_inventory(ROOT, runner=run)) <= 4
        if index + 1 <= len(ARMS):
            driver = 'export PYTHONPATH=.:scripts; exec ' + shlex.join(
                ['python3', str(Path(__file__)), str(index + 1)])
            callback = run(['sbatch', '-M', 'htc', '--parsable', '--partition=short',
                            '--account=engs-pnpl', '--qos=standard', '--time=04:00:00', '--mem=1G',
                            f'--dependency=afterany:{job}', '--job-name=PNT_NCM520_full40_admit',
                            '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err',
                            '--wrap='+driver]).split(';')[0]
            assert callback.isdecimal()
        run(['scontrol', '-M', 'htc', 'release', job])
        result = {'job_id': job, 'next_callback': callback, 'recipe': arm, 'epochs': 40,
                  'seed': 84, 'plan_sha256': identity, 'project_GPU_requests_before': inventory}
        write(receipt, result)
        return result
    except Exception:
        current = run(['squeue', '-M', 'htc', '-h', '-j', job, '-o', '%i|%j|%T|%R'])
        if current == f'{job}|{NAME}|PENDING|(JobHeldUser)':
            run(['scancel', '-M', 'htc', '-t', 'PENDING', '-n', NAME, job])
        raise



def metric_row(epoch, content, all_word, wer, margin):
    return {'epoch': epoch, 'content_f1': content['matched'], 'all_word_f1': all_word,
            'wer': wer, 'duration_content_uplift': content['matched'] - content['duration_matched'],
            'strongest_control_margin': margin}


def rank(row):
    return (row['strongest_control_margin'], row['content_f1'], row['all_word_f1'], -row['epoch'])


def comparison(rows):
    common = [rows[e-1] for e in (36, 38, 40)]
    return {'epoch40': rows[-1], 'selected_by_control_margin': max(rows, key=rank),
            'highest_content_f1': max(rows, key=lambda r: (r['content_f1'], -r['epoch'])),
            'mean_epochs36_38_40': {key: sum(row[key] for row in common)/len(common)
                                    for key in common[0] if key != 'epoch'}}


def summarize(plan):
    baseline = ROOT/'artifacts/NCM-520'
    baseline_rows = []
    identity = sha(PLAN)
    for epoch in range(1, 41):
        row = read(baseline/f'validation278_native_epoch_{epoch:03d}.json')
        assert (row['epoch'], row['rows'], row['manifest_sha256']) == (epoch, 278, plan['baseline_sha256'])
        secondary = row['secondary_metrics']['matched']
        baseline_rows.append(metric_row(epoch, row['strict_f1'], secondary['all_word_macro_f1'],
                                        secondary['wer'], row['margin']))
    report = {'seed': 84, 'development_rows': 278, 'plan_sha256': identity,
              'baseline': comparison(baseline_rows), 'arms': {}}
    for arm in ARMS:
        folder = OUT/arm
        admission = read(OUT/f'{arm}_admission.json')
        job = admission['job_id']
        terminal = run(['sacct','-M','htc','-X','-j',job,'-nP','-o','JobIDRaw,State,ExitCode'])
        if not (folder/'completion.json').is_file():
            report['arms'][arm] = {'job': job, 'accounting': terminal, 'status': 'INCOMPLETE',
                                   'committed_epochs': len(list(folder.glob('epoch_*.json')))}
            continue
        completion = read(folder/'completion.json')
        assert (completion['epochs'], completion['updates'], completion['plan_sha256']) == (40, 55480, identity)
        rows = []
        for epoch in range(1, 41):
            row = read(folder/f'epoch_{epoch:03d}.json')
            assert (row['epoch'], row['panel']['rows'], row['plan_sha256']) == (epoch, 278, identity)
            panel = row['panel']
            rows.append(metric_row(epoch, panel['content_f1'], panel['all_word_f1']['matched'],
                                   panel['wer']['matched'], row['content_margin']))
        report['arms'][arm] = {'job': job, 'accounting': terminal, 'status': 'COMPLETED_FIXED40',
                               **comparison(rows)}
    write(OUT/'comparison.json', report)
    print(report, flush=True)


def main():
    assert ROOT.cwd() == ROOT
    os.umask(0o077)
    index = int(sys.argv[1])
    plan = read(PLAN)
    assert sha(WORKER) == plan['worker_sha256'] and list(plan['arms']) == list(ARMS)
    if index == len(ARMS):
        summarize(plan)
        return
    OUT.mkdir(exist_ok=True, mode=0o700)
    deadline = time.monotonic() + (3.75*3600 if 'SLURM_JOB_ID' in os.environ else 0)
    while True:
        with (STATUS/'no_ada_20261111/dispatcher.lock').open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = submit(index, plan)
        if result:
            print(result, flush=True)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('No eligible project GPU slot or metrics storage in the admission window')
        time.sleep(60)


if __name__ == '__main__':
    main()
