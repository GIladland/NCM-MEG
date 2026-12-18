"""Publish numeric GLANCE metrics only after a verified epoch commit."""
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time

from admit_glance_sherlock_proof_20261217 import IB2T, OUT, ROOT, read, run, sha, write
from publish_scaling_validation1026_wandb_20261212 import scan, settings

ENTITY = 'giladland-university-of-oxford'
PROJECT = 'GLANCE_Sherlock_20261218'
RUN_ID = 'glance-sherlock-fixed-window-s84-v1'
URL = f'https://wandb.ai/{ENTITY}/{PROJECT}/runs/{RUN_ID}'
FOLDER = OUT/'wandb_20261218'
PYTHON = '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python'
SCRIPT = Path(__file__).resolve()
METRICS = ('recall_at_1', 'recall_at_10', 'mrr')
FIRST_GPU = '9706660'


def expected():
    admission = read(OUT/'full_admission.json')
    identity = admission['contract_sha256']
    plan = IB2T/admission['full_plan_path']
    assert sha(plan) == identity
    data = read(plan)
    assert not data['protected_opened']
    folder = IB2T/admission['artifact_path']
    rows = {}
    best = math.inf
    for path in sorted(folder.glob('epoch_*.commit.json')):
        epoch = len(rows) + 1
        tag = f'{epoch:04d}'
        commit = read(path)
        assert path.name == f'epoch_{tag}.commit.json'
        assert (commit['epoch'], commit['updates'], commit['plan_sha256']) == (epoch, 173*epoch, identity)
        reference = commit['development']
        report_path = folder/f'development_epoch_{tag}.json'
        assert reference['file'] == report_path.name and not report_path.is_symlink()
        assert sha(report_path) == reference['sha256'] and report_path.stat().st_size == reference['bytes']
        report = read(report_path)
        assert (report['epoch'], report['update'], report['development_queries'],
                report['training_rows_seen_this_epoch'], report['plan_sha256']) == (
                    epoch, 173*epoch, 276, 11014, identity)
        assert report['held_out_final_opened'] is False
        loss = report['training_mean_loss']
        best = min(best, loss)
        row = {'epoch': epoch, 'optimizer_update': 173*epoch, 'train/mean_loss': loss, 'train/best_loss': best}
        for bank, panel in report['candidate_panels'].items():
            assert bank in ('standard', 'duration_matched')
            assert (panel['panel_sha256'], panel['queries'], panel['candidates']) == (
                data['candidate_panel_sha256'][bank], 276, 50)
            route = panel['score_routes']['combined']
            for condition in ('matched', 'duration_matched_meg_swap', 'shuffled_meg_swap',
                              'absent_meg', 'training_mean_meg'):
                for metric in METRICS:
                    row[f'dev_{bank}/{condition}_{metric}'] = route['conditions'][condition]['all_queries'][metric]
            for metric in METRICS:
                row[f'dev_{bank}/duration_swap_uplift_{metric}'] = route['matched_minus_duration_matched_meg_swap']['all_queries'][metric]
                row[f'dev_{bank}/chance_{metric}'] = panel['random_ranking'][metric]
        assert all(type(v) in (int, float) and math.isfinite(v) for v in row.values())
        rows[epoch] = row
    assert rows
    return identity, rows


def lookup(wandb, identity, pending=False):
    try:
        found = wandb.Api(timeout=40).run(f'{ENTITY}/{PROJECT}/{RUN_ID}')
    except (wandb.errors.CommError, ValueError) as error:
        if 'could not find' in str(error).lower() or 'not found' in str(error).lower():
            return None
        raise
    assert list(found.path) == [ENTITY, PROJECT, RUN_ID]
    if pending and 'glance_plan_sha256' not in found.config:
        return None
    assert found.config['glance_plan_sha256'] == identity
    return found


def missing(found, rows):
    if found is None:
        return list(rows.values())
    view = scan(found, keys=list(rows[1]))
    epochs = [int(row['epoch']) for row in view]
    assert epochs == list(range(1, len(view)+1)) and len(view) <= len(rows)
    for epoch, actual in zip(epochs, view):
        assert all(math.isclose(actual[key], value, rel_tol=1e-9, abs_tol=1e-11)
                   for key, value in rows[epoch].items())
    return list(rows.values())[len(view):]


def sync():
    import wandb

    with (FOLDER/'publisher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity, rows = expected()
        found = lookup(wandb, identity)
        remaining = missing(found, rows)
        if remaining:
            config = {'glance_plan_sha256': identity, 'training_rows': 11014, 'development_queries': 276,
                      'candidate_count': 50, 'stopping_rule': '0.001 train mean loss improvement over three epochs'}
            with tempfile.TemporaryDirectory(prefix='glance-wb-', dir='/tmp') as scratch:
                with wandb.init(entity=ENTITY, project=PROJECT, id=RUN_ID,
                                name='GLANCE | Sherlock fixed-window retrieval', resume='allow', mode='online',
                                dir=scratch, config=config, settings=settings(wandb)) as session:
                    assert (session.entity, session.project, session.id) == (ENTITY, PROJECT, RUN_ID)
                    session.define_metric('epoch')
                    for namespace in ('train', 'dev_standard', 'dev_duration_matched'):
                        session.define_metric(f'{namespace}/*', step_metric='epoch')
                    for row in remaining:
                        session.log(row, step=row['epoch'])
            for _ in range(15):
                time.sleep(6)
                found = lookup(wandb, identity, pending=True)
                if found is not None and not missing(found, rows):
                    break
            else:
                raise RuntimeError('W&B epoch rows did not become visible')
        data = {'url': URL, 'run_id': RUN_ID, 'project': PROJECT, 'epochs_verified': list(rows),
                'lowest_train_loss': min((row['train/mean_loss'], epoch) for epoch, row in rows.items())[0],
                'publisher_job': os.environ.get('SLURM_JOB_ID')}
        tmp = FOLDER/'publication.tmp'
        tmp.write_text(json.dumps(data, indent=2)+'\n')
        tmp.replace(FOLDER/'publication.json')
        print(data, flush=True)
        return len(rows)


def submit(gpu=None):
    assert ROOT.cwd() == ROOT
    os.umask(0o077)
    FOLDER.mkdir(mode=0o700, exist_ok=True)
    if gpu is not None:
        assert gpu.isdecimal()
    receipt = FOLDER/(f'watch_{gpu}.json' if gpu else 'bootstrap.json')
    with (FOLDER/'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            return read(receipt)
        argv = [PYTHON, str(SCRIPT), 'watch', gpu] if gpu else [PYTHON, str(SCRIPT), 'publish']
        wrapper = 'export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH=.:scripts; exec ' + shlex.join(argv)
        job = run(['sbatch', '-M', 'htc', '--parsable', '--partition=short', '--account=engs-pnpl',
                   '--qos=standard', '--mem=2G', '--time='+('06:15:00' if gpu else '00:15:00'),
                   *([f'--dependency=after:{gpu}', '--kill-on-invalid-dep=yes'] if gpu else []),
                   '--job-name=PNT_GLANCE_WB_live', '--output=submit-jobs/%x-%j.out',
                   '--error=submit-jobs/%x-%j.err', '--wrap='+wrapper]).split(';')[0]
        assert job.isdecimal()
        result = {'job_id': job, 'training_job': gpu, 'url': URL}
        write(receipt, result)
        return result


def watch(job):
    assert job.isdecimal()
    end = time.monotonic() + 6*3600
    published = 0
    while time.monotonic() < end:
        _, rows = expected()
        if len(rows) != published:
            published = sync()
        acct = run(['sacct', '-M', 'htc', '-X', '-j', job, '-nP', '-o', 'JobIDRaw,State'])
        state = next((line.split('|')[1] for line in acct.splitlines() if line.startswith(job+'|')), '')
        if state.split(' ')[0] in {'COMPLETED', 'TIMEOUT', 'FAILED', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL'}:
            sync()
            return
        time.sleep(120)
    raise TimeoutError('GLANCE allocation publication window elapsed')


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1] == 'schedule':
        print(submit(), submit(FIRST_GPU), flush=True)
    elif sys.argv[1] == 'watch':
        watch(sys.argv[2])
    else:
        sync()
