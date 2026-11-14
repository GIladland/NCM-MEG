#!/usr/bin/env python3
"""Append frozen baseline comparisons to the verified new resource lane."""
import datetime
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from balanced_loss_coarse import OUT, registration, validate_decoder, build_source
from submit_joint_lexical import live, run, save
from validate_clean_direct import sha
from start_ncm204_early_transition import graph, BROAD


def main():
    reg = registration(); build_source()
    core = json.loads((OUT / 'execution.json').read_text())
    if not core['released'] or not core['graph_verified']:
        raise ValueError('Core study must be verified/released first')
    path = OUT / 'balanced_coarse_execution.json'
    if path.exists():
        raise FileExistsError('Inspect existing frozen-comparison jobs; never duplicate')
    for n in [224, 225]:
        validate_decoder(ROOT / f'experiment-manifests/NCM-{n}.json', pending=True)
    receipt = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'operator_sha256': sha(__file__), 'registration_sha256': sha(OUT / 'balanced_coarse_registration.json'),
        'resource_policy': 'Serially after core new lane; also wait for each original parent full-training terminal. No existing job mutation.',
        'new_jobs': [], 'released': False, 'scientific_updates': 0, 'final_test_opened': False}
    save(path, receipt)
    predecessor = core['new_jobs'][-1]['job_id']
    try:
        for number, parent, parent_tail in [(224, 196, 9291417), (225, 200, 9291444)]:
            first = None
            for attempt in range(2):
                deps = [predecessor, parent_tail] if attempt == 0 else [predecessor]
                command = ('cd /data/engs-pnpl/glandau/BrainNCM && '
                    'PYTHONNOUSERSITE=1 PYTHONPATH=.:scripts OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 '
                    'WANDB_DIR=/data/engs-pnpl/glandau/BrainNCM/wandb '
                    'WANDB_CACHE_DIR=/data/engs-pnpl/glandau/BrainNCM/.wandb-cache '
                    '/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python '
                    f'scripts/balanced_loss_coarse.py --pair {parent}')
                if attempt:
                    command += f' --previous-attempt {first}'
                args = ['sbatch', '--clusters=htc', '--hold', '--parsable', '--partition=short,interactive',
                    '--qos=standard', '--account=engs-pnpl', '--gres=gpu:1', '--constraint=' + BROAD,
                    '--exclude=htc-g010', '--cpus-per-task=4', '--mem=32G', '--time=04:00:00',
                    f'--job-name=NCM{number}_clean_coarse_a{attempt+1}',
                    '--output=submit-jobs/%x-%j.out', '--error=submit-jobs/%x-%j.err',
                    '--dependency=afterany:' + ':'.join(map(str, deps)), '--wrap', command]
                jid = int(run(args).split(';')[0])
                row = {'job_id': jid, 'experiment_id': f'NCM-{number}', 'parent': parent,
                    'dependencies': deps, 'retry_of': first if attempt else None, 'released': False,
                    'command': command}
                receipt['new_jobs'].append(row); save(path, receipt)
                state = live(jid)
                if state['JobState'] != 'PENDING' or state['RunTime'] != '00:00:00' or 'gres/gpu=1' not in state.get('TRES', ''):
                    raise ValueError('Frozen held resource verification failed')
                row['held_state'] = state; predecessor = jid
                if attempt == 0:
                    first = jid
                save(path, receipt)
        proof = graph()
        if proof['maximum_gpu_antichain'] > 4:
            raise ValueError('Frozen comparisons exceed four-GPU graph')
        receipt['graph_held'] = proof; save(path, receipt)
        for row in receipt['new_jobs']:
            run(['scontrol', '--clusters=htc', 'release', str(row['job_id'])])
            row['released'] = True; save(path, receipt)
        receipt['released'] = True; save(path, receipt)
        print(json.dumps({'status': 'RELEASED', 'frozen_comparators': [224, 225],
            'jobs': [x['job_id'] for x in receipt['new_jobs']], 'gpu_width': proof['maximum_gpu_antichain']}))
    except Exception as exc:
        receipt['operator_failure'] = repr(exc); save(path, receipt); raise


if __name__ == '__main__':
    if '--wait-for-core' in sys.argv:
        for attempt in range(60):
            p = OUT / 'execution.json'
            if p.exists():
                core = json.loads(p.read_text())
                if core.get('operator_failure'):
                    raise RuntimeError('Core submission failed closed; inspect before adding jobs')
                if core.get('released'):
                    break
            time.sleep(30)
        else:
            raise TimeoutError('Bounded30min wait for core release expired; no extra jobs submitted')
    main()
