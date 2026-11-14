#!/usr/bin/env python3
"""Bounded, read-only clean-direct observations; never creates scientific work."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save
OUT = ROOT / 'campaign-status/clean_direct_overnight_20261106'


def snapshot():
    execution = json.loads((OUT / 'execution.json').read_text())
    ids = [str(j['job_id']) for j in execution['new_jobs']]
    raw = subprocess.check_output(['sacct', '--clusters=htc', '-n', '-X', '-P',
        '-j', ','.join(ids), '--format=JobIDRaw,State,ExitCode,Elapsed'], text=True)
    stages = {}
    for n in (202, 203, 204):
        root = ROOT / f'artifacts/NCM-{n}'
        record = {}
        for name in ('runtime.json', 'result.json'):
            if (root / name).is_file(): record[name] = json.loads((root / name).read_text())
        files = sorted(root.glob('eval_*.json'))
        files += sorted(root.glob('held_full_400_epoch_*.json'))
        if files:
            p = max(files, key=lambda v: v.stat().st_mtime)
            d = json.loads(p.read_text())
            record['latest'] = {'file': str(p), 'epoch': d.get('epoch'), 'update': d.get('update'),
                'f1_content': d.get('strict_f1'), 'margin': d.get('margin'),
                'f1_all_words': {c: v['all_word_macro_f1'] for c, v in d.get('secondary_metrics', {}).items()}}
        stages[f'NCM-{n}'] = record
    return {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'accounting': raw, 'stages': stages, 'final_test_opened': False,
        'new_generations': 0, 'optimizer_updates': 0, 'scheduler_mutations': 0}


if __name__ == '__main__':
    registration = json.loads((OUT / 'observer_registration.json').read_text())
    if sha(__file__) != registration['source_sha256']:
        raise ValueError('Observer source drift')
    window = os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    for i in range(registration['observations_per_window']):
        try:
            d = snapshot()
            save(OUT / f'observations/{window}_{i:02d}.json', d)
            save(OUT / 'observations/latest.json', d)
            print(json.dumps({'observed_at_utc': d['observed_at_utc'], 'index': i}), flush=True)
        except Exception as exc:
            print(json.dumps({'observation_error': repr(exc), 'index': i}), flush=True)
        if i + 1 < registration['observations_per_window']:
            time.sleep(registration['interval_seconds'])
