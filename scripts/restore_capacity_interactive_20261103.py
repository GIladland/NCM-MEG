#!/usr/bin/env python3
"""Restore original partition eligibility and four independent campaign lanes."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def run(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def live(job):
    return dict(re.findall(r'(\S+?)=(\S+)', run(['scontrol', '--clusters=htc', 'show', 'job', str(job), '-o'])))


def main():
    if ROOT != Path('/data/engs-pnpl/glandau/BrainNCM'):
        raise ValueError('ARC required')
    out = ROOT / 'campaign-status/status_decisions_20261103'
    if (out / 'pool_restore_registration.json').exists():
        raise FileExistsError('preserve prior operational attempt')
    config = read(ROOT / 'campaign-status/overnight_20261102/supervision/active_config.json')
    wanted = {'NCM-143': 5000, 'NCM-152': 5000, 'NCM-131': 20000}
    specs = {}
    for eid, target in wanted.items():
        matches = [s for s in config['jobs'] if s['experiment_id'] == eid and s['target'] == target]
        if len(matches) != 1:
            raise ValueError('ambiguous scientific continuation')
        spec = matches[0]
        if hashlib.sha256((ROOT / f'experiment-manifests/{eid}.json').read_bytes()).hexdigest() != spec['manifest_sha256']:
            raise ValueError('manifest drift')
        specs[eid] = spec
    before = {eid: live(s['job_id']) for eid, s in specs.items()}
    if any(v['JobState'] != 'PENDING' for v in before.values()):
        raise ValueError('do not change a started job')
    for relative, key, target in [
        ('artifacts/NCM-124/result.json', 'updates_completed', 60000),
        ('artifacts/meg_lexical_rerank_v1/update_060000/paired_decoding/COMPLETED.json', 'update', 60000),
        ('artifacts/NCM-131/SEGMENT_015000.json', 'updates_completed', 15000),
    ]:
        value = read(ROOT / relative)
        if value.get(key) != target or value['status'] not in {'COMPLETED_HISTORICAL_DIAGNOSTIC', 'SEGMENT_COMPLETE'}:
            raise ValueError('required completed boundary absent: ' + relative)
    margin = specs['NCM-131']['job_id']
    decoder = specs['NCM-143']['job_id']
    if re.sub(r'\([^)]*\)', '', before['NCM-131']['Dependency']) != f'afterok:{decoder}':
        raise ValueError('unexpected margin dependency; preserve all scientific edges')
    pacing_path = ROOT / 'campaign-status/decoder_lexical_v1/jobs.json'
    pacing = read(pacing_path)
    old = [e for e in pacing['pacing_edges'] if e['from_job_id'] == 9237789 and e['to_job_id'] == margin]
    if len(old) != 1:
        raise ValueError('declared optional edge absent')
    watch = read(ROOT / 'campaign-status/capacity_checkpoint_cadence_v1/allocation_watch_registration.json')
    rows = run(['squeue', '--clusters=htc', '-h', '-j', ','.join(map(str, watch['jobs'])), '-o', '%i|%j|%T'])
    stop = []
    for line in rows.splitlines():
        fields = line.split('|')
        if len(fields) != 3 or not fields[0].isdigit() or not fields[1].startswith('NCM_capacity_backfill_'):
            raise ValueError('unexpected housekeeping allocation')
        if fields[2] not in {'RUNNING', 'PENDING', 'COMPLETING'}:
            raise ValueError('unexpected housekeeping state')
        stop.append(int(fields[0]))
    registration = {'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'reason': 'Short-only housekeeping excluded interactive-only RTX8000 node; original interactive,short eligibility must be restored. Content60k and ranking now complete, so unrelated margin pacing is obsolete.',
        'before': before, 'scientific_specs': specs, 'stop_cpu_housekeeping_only': stop,
        'new_jobs_created': 0, 'active_gpu_writers_interrupted': False, 'campaign_gpu_cap': 4,
        'four_lanes': ['decoder-word gates/full145+149 serialized', 'margin131', 'margin+content135', 'MOTH+content gates/full154+ranking'],
        'scientific_sources_models_budgets_gates_unchanged': True, 'final_test_opened': False}
    write(out / 'pool_restore_registration.json', registration)
    write(out / 'decoder_pacing_before_restore.json', pacing)
    if stop:
        run(['scancel', '--clusters=htc', ','.join(map(str, stop))])
        for _ in range(10):
            remaining = run(['squeue', '--clusters=htc', '-h', '-j', ','.join(map(str, stop)), '-o', '%i'])
            if not remaining:
                break
            time.sleep(1)
        else:
            raise ValueError('old partition watcher still active; no scientific queue mutation')
    for s in specs.values():
        if live(s['job_id'])['JobState'] != 'PENDING':
            raise ValueError('job started before reversible hold')
        run(['scontrol', '--clusters=htc', 'hold', str(s['job_id'])])
    for eid in ('NCM-143', 'NCM-152'):
        run(['scontrol', '--clusters=htc', 'update', f'JobId={specs[eid]["job_id"]}', 'Partition=interactive,short'])
    # Original completed own-arm segment remains a prerequisite; only optional
    # decoder pacing is removed after the content lane's terminal barrier.
    run(['scontrol', '--clusters=htc', 'update', f'JobId={margin}', 'Dependency=afterok:9224127'])
    pacing['pacing_edges'] = [e for e in pacing['pacing_edges'] if e not in old]
    pacing['pool_restore_20261103'] = str(out / 'pool_restore_registration.json')
    write(pacing_path, pacing)
    held = {eid: live(s['job_id']) for eid, s in specs.items()}
    for eid in ('NCM-143', 'NCM-152'):
        for key in ('Features', 'TimeLimit', 'TimeMin', 'QOS', 'TresPerNode', 'ExcNodeList'):
            if held[eid].get(key) != before[eid].get(key):
                raise ValueError('unexpected resource change: ' + key)
        if held[eid]['Partition'] != 'interactive,short':
            raise ValueError('original partition pool not restored')
    for s in specs.values():
        run(['scontrol', '--clusters=htc', 'release', str(s['job_id'])])
    write(out / 'pool_restore_completed.json', {'registration_sha256': hashlib.sha256((out / 'pool_restore_registration.json').read_bytes()).hexdigest(),
        'released': True, 'after': {eid: live(s['job_id']) for eid, s in specs.items()},
        'cpu_housekeeping_cancelled': stop, 'normal_exact_recovery_supervisor_unchanged': True,
        'scientific_gates_bypassed': False, 'final_test_opened': False})
    print('Restored original partition pool; four independent registered lanes; active GPU writers untouched.')


if __name__ == '__main__':
    main()
