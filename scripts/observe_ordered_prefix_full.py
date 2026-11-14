#!/usr/bin/env python3
"""Bounded read-only saved-artifact observations for the three hybrid arms."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts')]
from submit_joint_lexical import save
from validate_clean_direct import sha

OUT = ROOT / 'campaign-status/ordered_prefix_20261108/full_activation_20261108'


def main():
    config_path = OUT / 'observation_registration.json'
    config = json.loads(config_path.read_text())
    if sha(__file__) != config['source_sha256']:
        raise ValueError('Observer source drift')
    expiry = datetime.datetime.fromisoformat(config['expires_at_utc'])
    for index in range(6):
        now = datetime.datetime.now(datetime.timezone.utc)
        if now >= expiry:
            return
        snapshot = {'observed_at_utc': now.isoformat(), 'registration_sha256': sha(config_path),
            'read_only': True, 'final_test_opened': False, 'stages': {}}
        completed = []
        for cap, full in [(232, 233), (236, 237), (240, 241)]:
            terminal = False
            for number in [cap, full]:
                base = ROOT / f'artifacts/NCM-{number}'
                result_path = base / 'result.json'
                data = {'exists': base.is_dir(), 'result': None, 'latest_panel': None}
                if result_path.is_file():
                    data['result'] = json.loads(result_path.read_text())
                    data['result_sha256'] = sha(result_path)
                    if number == full or data['result']['status'] not in ['PASSED_FITTED']:
                        terminal = True
                panels = sorted(base.glob('held_full_400_epoch_*.json')) if number == full else sorted(base.glob('eval_*.json'))
                if panels:
                    path = panels[-1]
                    panel = json.loads(path.read_text())
                    data['latest_panel'] = {'path': str(path), 'sha256': sha(path),
                        'epoch': panel.get('epoch'), 'update': panel.get('update'),
                        'rows': len(panel['targets']), 'strict_f1': panel['strict_f1'],
                        'secondary_metrics': panel.get('secondary_metrics'),
                        'collapse_diagnostics': panel['collapse_diagnostics']}
                snapshot['stages'][f'NCM-{number}'] = data
            completed.append(terminal)
        queue = subprocess.run(['squeue', '--clusters=htc', '-u', 'glandau', '-h', '-o', '%i|%j|%T|%M|%R'],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        snapshot['queue'] = queue.stdout.splitlines()
        snapshot['queue_stderr'] = queue.stderr
        name = 'observation_' + now.strftime('%Y%m%dT%H%M%SZ') + '_' + os.environ.get('SLURM_ARRAY_TASK_ID', 'local') + '.json'
        save(OUT / 'observations' / name, snapshot)
        save(OUT / 'observations/latest.json', snapshot)
        if all(completed):
            return
        if index < 5:
            time.sleep(600)


if __name__ == '__main__':
    main()
