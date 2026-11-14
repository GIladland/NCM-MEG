#!/usr/bin/env python3
"""Bounded saved-artifact observation; no model, generation or scheduler mutation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from submit_joint_lexical import save
from supervise_registered_overnight import checkpoint_cursor
from brainncm.frozen_text_metrics import aggregate, row_metrics

OUT = ROOT / 'campaign-status/ncm204_tracking_20261106'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(panel, mapping):
    scores = {c: {'content_f1': panel['strict_f1'][c],
        'all_word_f1': panel['secondary_metrics'][c]['all_word_macro_f1']}
        for c in panel['outputs']}
    texts = [panel['outputs']['matched'][int(i)] for i in mapping]
    duration = aggregate([row_metrics(g, r) for g, r in zip(texts, panel['targets'])], range(400))
    scores['duration_matched'] = {'content_f1': duration['f1_content'], 'all_word_f1': duration['f1_words']}
    for value in scores.values():
        value['content_uplift'] = scores['matched']['content_f1'] - value['content_f1']
        value['all_word_uplift'] = scores['matched']['all_word_f1'] - value['all_word_f1']
    return {'scores': scores,
        'margin_over_all_registered_controls': scores['matched']['content_f1'] - max(
            s['content_f1'] for c, s in scores.items() if c != 'matched'),
        'collapse': {k: v for k, v in panel['collapse_diagnostics']['matched'].items() if k != 'most_common'}}


def snapshot(reg):
    for rel, digest in reg['source_sha256'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Tracking source drift: ' + rel)
    for rel, digest in reg['manifest_sha256'].items():
        if sha(ROOT / rel) != digest: raise ValueError('Scientific manifest drift: ' + rel)
    mapping = json.loads((ROOT / 'artifacts/NCM-172/result.json').read_text())['map']
    if len(mapping) != 400 or sorted(mapping) != list(range(400)):
        raise ValueError('Registered duration mapping changed')
    if sha(ROOT / 'artifacts/NCM-172/result.json') != reg['duration_control_sha256']:
        raise ValueError('Duration control hash drift')
    root = ROOT / 'artifacts/NCM-204'
    manifest_hash = reg['manifest_sha256']['experiment-manifests/NCM-204.json']
    runtime_path = root / 'runtime.json'
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else None
    if runtime and runtime['manifest_sha256'] != manifest_hash: raise ValueError('Runtime lineage changed')
    checkpoint = root / 'resume.pt'
    cursor = checkpoint_cursor(checkpoint, manifest_hash, 60000, 'updates') if checkpoint.exists() else None
    ledger = json.loads((ROOT / 'campaign-status/clean_direct_overnight_20261106/execution.json').read_text())
    ids = [str(j['job_id']) for j in ledger['new_jobs'] if j['experiment_id'] == 'NCM-204']
    accounting = subprocess.check_output(['sacct', '--clusters=htc', '-n', '-X', '-P',
        '-j', ','.join(ids), '--format=JobIDRaw,State,ExitCode,Elapsed'], text=True)
    cache_path = OUT / 'trajectory.json'
    records = json.loads(cache_path.read_text())['epochs'] if cache_path.exists() else []
    cache = {r['file']: r for r in records}
    files = sorted(root.glob('held_full_400_epoch_*.json'))
    if (root / 'held_full_400.json').exists(): files.append(root / 'held_full_400.json')
    records = []
    for p in files:
        digest = sha(p)
        old_path = ROOT / 'artifacts/NCM-055' / p.name
        old_digest = sha(old_path) if old_path.exists() else None
        previous = cache.get(p.name)
        if previous and previous['sha256'] == digest and previous.get('original_sha256') == old_digest:
            records.append(previous); continue
        panel = json.loads(p.read_text())
        if panel['manifest_sha256'] != manifest_hash or len(panel['targets']) != 400:
            raise ValueError('Generation lineage/population changed')
        row = {'file': p.name, 'sha256': digest, 'epoch': panel['epoch'], 'update': panel['update'],
            'NCM-204': metrics(panel, mapping), 'original_sha256': old_digest}
        if old_path.exists():
            old = json.loads(old_path.read_text())
            if (old['targets'] != panel['targets'] or old['groups'] != panel['groups']
                    or old['update'] != panel['update']):
                raise ValueError('Original comparator rows/update mismatch')
            row['NCM-055_archived_dropout'] = metrics(old, mapping)
            row['comparison_caveats'] = reg['comparison_caveats']
        records.append(row)
    records.sort(key=lambda r: r['update'])
    result_path = root / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    if result and result['manifest_sha256'] != manifest_hash: raise ValueError('Result lineage changed')
    complete = bool(result and result.get('updates_completed') == 60000)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(cache_path, {'observed_at_utc': now, 'epochs': records,
        'comparison_caveats': reg['comparison_caveats'], 'new_generations': 0, 'final_test_opened': False})
    return {'observed_at_utc': now, 'saved_cursor': cursor, 'runtime': runtime,
        'accounting': accounting, 'completed_validation_epochs': sum('epoch_' in p.name for p in files),
        'latest': records[-1] if records else None, 'result': result, 'endpoint_complete': complete,
        'protocol_status': reg['protocol_status'], 'new_generations': 0,
        'optimizer_updates_performed_by_observer': 0, 'scheduler_mutations': 0, 'final_test_opened': False}


def main():
    reg = json.loads((OUT / 'registration.json').read_text())
    expires = datetime.datetime.fromisoformat(reg['expires_at_utc'])
    window = os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    for i in range(reg['observations_per_window']):
        if datetime.datetime.now(datetime.timezone.utc) >= expires: return
        try:
            d = snapshot(reg)
            save(OUT / f'observations/{window}_{i:02d}.json', d)
            save(OUT / 'latest.json', d)
            print(json.dumps({'observed_at_utc': d['observed_at_utc'],
                'saved_cursor': d['saved_cursor'], 'validation_epochs': d['completed_validation_epochs'],
                'endpoint_complete': d['endpoint_complete']}), flush=True)
            if d['endpoint_complete']: return
        except Exception as exc:
            d = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'observation_error': repr(exc), 'new_generations': 0, 'scheduler_mutations': 0,
                'final_test_opened': False}
            save(OUT / f'observations/{window}_{i:02d}_error.json', d)
            print(json.dumps(d), flush=True)
        if i + 1 < reg['observations_per_window']: time.sleep(reg['interval_seconds'])


if __name__ == '__main__': main()
