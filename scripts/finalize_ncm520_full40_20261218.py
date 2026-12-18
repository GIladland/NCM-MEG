"""Recover verified full-epoch metrics and fix the NFS finalization lock for future allocations."""
import fcntl
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from admit_glance_sherlock_proof_20261217 import read, run, sha, write
from admit_ncm520_objectives_full40_20261218 import ARMS, OUT, PLAN, ROOT, WORKER, metric_row, rank
from publish_scaling_validation1026_wandb_20261212 import scan, settings

ENTITY = 'giladland-university-of-oxford'
PROJECT = 'Principled_BrainNCM'


def train(args):
    # The registered training program is unchanged; NFS requires a writable
    # descriptor for the exclusive finalization lock.
    plan_path, identity, _ = args
    assert Path(plan_path) == PLAN and sha(PLAN) == identity
    assert sha(WORKER) == read(PLAN)['worker_sha256']
    old = "(ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('rb')"
    source = WORKER.read_text()
    assert source.count(old) == 1
    sys.argv = [str(WORKER), *args]
    exec(compile(source.replace(old, old.replace("'rb'", "'r+b'")), str(WORKER), 'exec'),
         {'__name__': '__main__', '__file__': str(WORKER)})


def verified_rows(folder, identity):
    observed = sorted(folder.glob('epoch_*.json'))
    assert len(observed) == 40
    rows = []
    for epoch, path in enumerate(observed, 1):
        record = read(path)
        assert path.name == f'epoch_{epoch:03d}.json'
        assert (record['epoch'], record['update'], record['plan_sha256'], record['panel']['rows']) == (
            epoch, 1387*epoch, identity, 278)
        panel = record['panel']
        metrics = record['metrics']
        assert metrics['epoch'] == epoch and metrics['optimizer_update'] == 1387*epoch
        assert metrics['validation278/f1_content'] == panel['content_f1']['matched']
        assert all(type(x) in (int, float) and math.isfinite(x) for x in metrics.values())
        rows.append(record)
    return rows


def recover(arm, publish_metrics=True):
    assert arm in ARMS and ROOT.cwd() == ROOT
    identity = sha(PLAN)
    folder = OUT/arm
    with (folder/'finalize.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        admission = read(OUT/f'{arm}_admission.json')
        job = admission['job_id']
        assert admission['plan_sha256'] == identity and read(folder/'start.json')['job_id'] == job
        accounting = run(['sacct','-M','htc','-X','-j',job,'-nP','-o','JobIDRaw,State,ExitCode'])
        completion_path = folder/'completion.json'
        if not completion_path.exists():
            assert f'{job}|FAILED|1:0' in accounting.splitlines()
            latter = (ROOT/f'submit-jobs/PNT_NCM520_full40-{job}.err').read_text().splitlines()[-12:]
            assert any('fcntl.flock(lock, fcntl.LOCK_EX)' in line for line in latter)
            assert any('OSError: [Errno 9] Bad file descriptor' in line for line in latter)
            rows = verified_rows(folder, identity)
            scores = [metric_row(r['epoch'], r['panel']['content_f1'], r['panel']['all_word_f1']['matched'],
                                 r['panel']['wer']['matched'], r['content_margin']) for r in rows]
            write(completion_path, {'status': 'COMPLETED_FIXED40', 'epochs': 40, 'updates': 55480,
                  'selected_epoch': max(scores, key=rank)['epoch'], 'plan_sha256': identity,
                  'selected_weights_sha256': None, 'recovered_from_committed_epoch_metrics': True,
                  'training_job': job, 'terminal_accounting': accounting,
                  'finalization_error': 'Exclusive NFS lock used a read-only descriptor'})
        completion = read(completion_path)
        assert (completion['plan_sha256'], completion['epochs'], completion['updates']) == (identity, 40, 55480)
        rows = verified_rows(folder, identity)
        if publish_metrics:
            publish(arm, folder, identity, [row['metrics'] for row in rows])
        else:
            print(completion, flush=True)


def publish(arm, folder, identity, rows):
    import wandb

    run_id = f'ncm520-full40-{arm.replace("_", "-")}-s84-v1'
    path = f'{ENTITY}/{PROJECT}/{run_id}'

    def lookup(waiting=False):
        try:
            found = wandb.Api(timeout=40).run(path)
        except (wandb.errors.CommError, ValueError) as error:
            if 'could not find' in str(error).lower() or 'not found' in str(error).lower():
                return None
            raise
        if waiting and 'plan_sha256' not in found.config:
            return None
        assert found.config['plan_sha256'] == identity
        return found

    def remaining(found):
        seen = scan(found, keys=list(rows[0])) if found is not None else []
        for actual, wanted in zip(seen, rows):
            assert all(math.isclose(actual[k], v, rel_tol=1e-9, abs_tol=1e-11) for k, v in wanted.items())
        assert len(seen) <= len(rows)
        return rows[len(seen):]

    missing = remaining(lookup())
    if missing:
        with tempfile.TemporaryDirectory(prefix='ncm520-recover-wb-', dir='/tmp') as scratch:
            with wandb.init(entity=ENTITY, project=PROJECT, id=run_id, resume='allow', dir=scratch,
                            group='11k NCM full 40 from scratch | seed84', name=f'11k NCM | {arm} | fresh seed84',
                            config={'plan_sha256': identity, 'seed': 84, 'epochs': 40, 'training_rows': 11092,
                                    'validation_rows': 278, 'baseline': 'NCM-520'},
                            settings=settings(wandb), mode='online') as session:
                session.define_metric('epoch')
                session.define_metric('validation278/*', step_metric='epoch')
                for row in missing:
                    session.log(row)
        for _ in range(15):
            time.sleep(6)
            found = lookup(waiting=True)
            if found is not None and not remaining(found):
                break
        else:
            raise RuntimeError('W&B did not return every epoch after publication')
    result = {'epochs_verified': len(rows), 'url': f'https://wandb.ai/{path}'}
    file = folder/'publication.json'
    if not file.exists():
        write(file, result)
    print(result, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    if sys.argv[1] == 'train':
        train(sys.argv[2:])
    else:
        recover(sys.argv[2], publish_metrics=sys.argv[1] != 'verify-only')
