#!/usr/bin/env python3
"""Read existing PNT artifacts and scheduler state; no fitting or inference.

Run on ARC from the project root, or stream this file to `python -` over SSH.
Writes a JSON observation to stdout. It does not submit or alter any job.
"""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def last_jsonl(path):
    if not path.exists():
        return None
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 65536))
        lines = f.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except (ValueError, UnicodeDecodeError):
            pass
    return None


def main():
    registration = read(ROOT/'campaign-status/principled_start_20261110/model_registration.json')
    result = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'read_only_observation': True, 'new_inference': False,
              'confirmation_opened_by_observer': False, 'families': {}}
    job_ids = set()
    for family, seeds in registration['arms'].items():
        lane = read(ROOT/f'campaign-status/principled_start_20261110/lane_{family}.json')
        record = {'lane': lane, 'seeds': {}}
        for job in (lane or {}).get('jobs', []):
            job_ids.add(job['job_id'])
            if job.get('controller_job_id'):
                job_ids.add(job['controller_job_id'])
        for seed, ids in seeds.items():
            stages = []
            for eid in ids:
                manifest_path = ROOT/f'experiment-manifests/{eid}.json'
                manifest = read(manifest_path)
                folder = Path(manifest['artifact_root'])
                stage = {'experiment': eid, 'phase': manifest['phase'],
                         'updates_budget': manifest['updates'],
                         'result': read(folder/'result.json'),
                         'runtime': read(folder/'runtime.json'),
                         'training_sample': last_jsonl(folder/'training_samples.jsonl'),
                         'training_epoch': last_jsonl(folder/'training_epoch_means.jsonl'),
                         'manifest_hash_matches_registration': hashlib.sha256(manifest_path.read_bytes()).hexdigest() == registration['manifest_sha256'][eid]}
                if manifest['phase'] == 'full':
                    stage['validation'] = {}
                    for profile in manifest['profiles']:
                        paths = sorted(folder.glob(f'validation278_{profile}_epoch_*.json'))
                        if not paths:
                            continue
                        path = paths[-1]
                        panel = read(path)
                        if panel['rows'] != 278 or len(panel['targets']) != 278 or any(len(v) != 278 for v in panel['outputs'].values()):
                            raise ValueError('Incomplete validation panel: ' + str(path))
                        keys = ['epoch', 'update', 'rows', 'manifest_sha256', 'model_state_sha256',
                                'strict_f1', 'secondary_metrics', 'collapse_diagnostics',
                                'whole_sentence_concentration', 'vocabulary', 'per_group']
                        stage['validation'][profile] = {'path': str(path),
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            **{k: panel[k] for k in keys}}
                    losses = sorted(folder.glob('loss_epoch_*.json'))
                    stage['latest_loss'] = read(losses[-1]) if losses else None
                    segments = sorted(folder.glob('SEGMENT_*.json'))
                    stage['latest_committed_segment'] = read(segments[-1]) if segments else None
                stages.append(stage)
            record['seeds'][seed] = stages
        result['families'][family] = record
    result['queue'] = subprocess.check_output(['squeue', '--clusters=htc', '-h', '-u', 'glandau',
        '-o', '%i|%j|%T|%r|%M|%Z'], text=True)
    if job_ids:
        result['accounting'] = subprocess.check_output(['sacct', '--clusters=htc', '-n', '-X', '-P',
            '-j', ','.join(map(str, sorted(job_ids))),
            '--format=JobIDRaw,JobName%50,State,ExitCode,Elapsed,Start,End'], text=True)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
