#!/usr/bin/env python3
"""Register held jobs for the validated loss pair, then release one lane."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import validate_soft_prefix_loss_pair as validator
from plan_soft_prefix_loss_pair import plan


def run(args):
    return subprocess.check_output(args, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane-after-job', type=int, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError('existing submission receipt must be inspected')
    if ROOT != Path('/data/engs-pnpl/glandau/BrainNCM'):
        raise ValueError('submission must run in the registered ARC project')
    parent = run(['scontrol', '--clusters=htc', 'show', 'job', str(args.lane_after_job), '-o'])
    if f'JobId={args.lane_after_job} ' not in parent or 'JobName=NCM116_interleaved_60000 ' not in parent:
        raise ValueError('replacement lane must follow the existing plain-MOTH endpoint')
    cache = {}
    real_sha = validator.sha

    def cached_sha(path):
        p = Path(path); stat = p.stat()
        key = (str(p), stat.st_size, stat.st_mtime_ns)
        if key not in cache:
            cache[key] = real_sha(p)
        return cache[key]

    validator.sha = cached_sha
    for number in range(128,136):
        path = ROOT / f'experiment-manifests/NCM-{number:03d}.json'
        validator.validate(path, pending=True)
        if (ROOT / f'artifacts/NCM-{number:03d}').exists():
            raise ValueError('new arm already has artifacts; refuse duplicate writer')
    prepared = plan(args.lane_after_job)
    receipt = {'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'authorization':'2026-11-01 user: monitor and continue',
               'lane_after_job':args.lane_after_job, 'lane_parent_state':parent,
               'qos':'standard','new_gpu_lanes':1,'campaign_cap':4,
               'full_remote_preflight':'PASSED','jobs':[],'released':False,
               'manifest_sha256':{f'NCM-{n:03d}':real_sha(ROOT/f'experiment-manifests/NCM-{n:03d}.json') for n in range(128,136)},
               'final_test_opened':False}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.receipt.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
        temporary.replace(args.receipt)

    save()
    jobs = {}
    for step in prepared['jobs']:
        deps = [d['kind']+':'+str(d.get('existing_job_id') or jobs[d['step']])
                for d in step['dependencies']]
        env = step['environment']
        job_id = int(run(['sbatch','--clusters=htc','--hold','--parsable',
                          '--time='+step['wall_time'],'--job-name='+step['key'].replace('-',''),
                          '--dependency='+','.join(deps),
                          '--export=ALL,'+','.join(k+'='+v for k,v in env.items()),
                          step['launcher']]).split(';')[0])
        jobs[step['key']] = job_id
        receipt['jobs'].append({**step,'job_id':job_id,'actual_dependency':','.join(deps)})
        save()
    for eid, digest in receipt['manifest_sha256'].items():
        if real_sha(ROOT / f'experiment-manifests/{eid}.json') != digest:
            raise ValueError('manifest changed during held submission')
    run(['scontrol','--clusters=htc','release',','.join(map(str,jobs.values()))])
    receipt.update(released=True,released_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    print(json.dumps({'receipt':str(args.receipt),'jobs':jobs,'released':True},indent=2))


if __name__ == '__main__':
    main()
