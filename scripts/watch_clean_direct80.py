#!/usr/bin/env python3
"""Read-only epoch61--80 trajectory and joint progress from preserved epoch60."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from clean_direct80_support import OUT, START, TARGET
from validate_clean_direct import sha
from submit_joint_lexical import save
from supervise_registered_overnight import checkpoint_cursor, job_states


def observe():
    from brainncm.wandb_validation_contract import panel_metrics
    from brainncm.frozen_text_metrics import row_metrics, aggregate
    mpath = ROOT / 'experiment-manifests/NCM-226.json'; digest = sha(mpath)
    m = json.loads(mpath.read_text()); folder = Path(m['artifact_root'])
    baseline = json.loads((ROOT / 'artifacts/NCM-205/held_full_400.json').read_text())
    base_scores = {c: aggregate([row_metrics(g, r) for g, r in zip(gs, baseline['targets'])], range(400))
        for c, gs in baseline['outputs'].items()}
    duration = json.loads((ROOT / 'artifacts/NCM-172/result.json').read_text())['map']
    execution = json.loads((OUT / 'jobs.json').read_text())
    snapshot = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'target_epochs': 80, 'target_updates': TARGET, 'jobs': job_states([x['job_id'] for x in execution['new_jobs']]),
        'baseline60_scores': base_scores, 'baseline60_collapse': baseline['collapse_diagnostics']['matched'],
        'completed_epochs': [], 'final_test_opened': False}
    resume = folder / 'resume.pt'
    if resume.exists():
        try:
            snapshot['checkpoint'] = checkpoint_cursor(resume, digest, TARGET, 'updates')
        except ValueError:
            d = checkpoint_cursor(resume, m['lineage_parent']['manifest_sha256'], START, 'updates')
            if d['update'] != START:
                raise ValueError('Observer handoff changed')
            snapshot['checkpoint'] = {**d, 'exact_parent_handoff': True}
    paths = sorted(folder.glob('held_full_400_epoch_*.json'))
    if (folder / 'held_full_400.json').exists():
        paths.append(folder / 'held_full_400.json')
    for p in paths:
        panel = json.loads(p.read_text())
        if panel['manifest_sha256'] != digest or panel['targets'] != baseline['targets'] or panel['groups'] != baseline['groups']:
            raise ValueError('Trajectory data/lineage changed')
        row = {'epoch': panel['epoch'], 'update': panel['update'], 'artifact_sha256': sha(p),
            **panel_metrics(panel, 'validation400', expected_rows=400)}
        scores = {c: aggregate([row_metrics(g, r) for g, r in zip(gs, panel['targets'])], range(400))
            for c, gs in panel['outputs'].items()}
        scores['duration_matched'] = aggregate([row_metrics(panel['outputs']['matched'][int(j)], r)
            for j, r in zip(duration, panel['targets'])], range(400))
        row['all_condition_scores'] = scores
        row['uplifts'] = {c: {k: scores['matched'][k] - v[k] for k in ['f1_content', 'f1_words']}
            for c, v in scores.items() if c != 'matched'}
        row['collapse_all_conditions'] = panel['collapse_diagnostics']
        deltas = {k: scores['matched'][k] - base_scores['matched'][k] for k in ['f1_content', 'f1_words']}
        row['relative_to_epoch60'] = {'f1_deltas': deltas, 'both_f1s_at_least_epoch60': all(v >= 0 for v in deltas.values()),
            'collapse_deltas': {k: panel['collapse_diagnostics']['matched'][k] - baseline['collapse_diagnostics']['matched'][k]
                for k in ['unique_outputs', 'effective_modes', 'top1_fraction', 'adjacent_repeat_row_fraction']}}
        dest = OUT / 'trajectory' / p.name
        if dest.exists() and json.loads(dest.read_text())['artifact_sha256'] != row['artifact_sha256']:
            raise ValueError('Published complete epoch mutated')
        if not dest.exists(): save(dest, row)
        snapshot['completed_epochs'].append({'epoch': row['epoch'], 'update': row['update']})
        snapshot['latest_development'] = row
    result = folder / 'result.json'
    if result.exists():
        d = json.loads(result.read_text())
        if d['manifest_sha256'] != digest: raise ValueError('Completed extension lineage changed')
        snapshot['result'] = {k: d[k] for k in ['status', 'updates_completed', 'manifest_sha256']}
    save(OUT / 'latest.json', snapshot)
    return snapshot


def main():
    p = argparse.ArgumentParser(); p.add_argument('--window', type=int, required=True)
    p.add_argument('--once', action='store_true'); a = p.parse_args()
    r = json.loads((OUT / 'registration.json').read_text()); spec = r['observer']
    for rel, h in r['source_sha256'].items():
        if sha(ROOT / rel) != h: raise ValueError('Observer source drift: ' + rel)
    if a.window not in range(spec['windows']): raise ValueError('Unregistered observation window')
    for i in range(1 if a.once else spec['observations_per_window']):
        if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(spec['expires_at_utc']): return
        d = observe(); save(OUT / 'observations' / f'window{a.window:02d}_{i}.json', d)
        if d.get('result', {}).get('updates_completed') == TARGET: return
        if not a.once and i + 1 < spec['observations_per_window']: time.sleep(spec['interval_seconds'])


if __name__ == '__main__':
    main()
