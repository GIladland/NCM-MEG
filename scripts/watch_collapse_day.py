#!/usr/bin/env python3
"""Bounded, read-only observation of saved checkpoints and complete generations."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_collapse_day import OUT, registration, CONTRACT
from submit_joint_lexical import save
from validate_clean_direct import sha
from supervise_registered_overnight import checkpoint_cursor, job_states


def compare_native(panel, baseline):
    from brainncm.frozen_text_metrics import row_metrics, aggregate
    if (panel['targets'] != baseline['targets'] or panel['groups'] != baseline['groups']
            or panel['update'] != baseline['update']):
        raise ValueError('Comparison requires identical rows and update')
    def score(p):
        return {c: aggregate([row_metrics(g, r) for g, r in zip(gs, p['targets'])], range(400))
                for c, gs in p['outputs'].items()}
    current, original = score(panel), score(baseline)
    deltas = {k: current['matched'][k] - original['matched'][k] for k in ['f1_content', 'f1_words']}
    gap = lambda s: s['matched']['f1_content'] - max(s[c]['f1_content'] for c in ['circular', 'shuffled'])
    a, b = panel['collapse_diagnostics']['matched'], baseline['collapse_diagnostics']['matched']
    return {'matched_f1_deltas': deltas, 'both_f1s_at_least_baseline': all(v >= 0 for v in deltas.values()),
            'content_permutation_gap_delta': gap(current) - gap(original),
            'collapse_deltas': {k: a[k] - b[k] for k in ['unique_outputs', 'effective_modes', 'top1_fraction', 'adjacent_repeat_row_fraction']},
            'baseline_update': baseline['update'], 'baseline_panel_sha256_role': 'scorer_only',
            'no_model_or_generation_input': True}


def observe():
    registration()
    execution = json.loads((OUT / 'execution.json').read_text())
    from brainncm.wandb_validation_contract import panel_metrics
    from brainncm.frozen_text_metrics import row_metrics, aggregate
    snapshot = {'observed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'jobs': job_states([x['job_id'] for x in execution['new_jobs']]), 'experiments': {},
        'final_test_opened': False}
    duration = json.loads((ROOT / 'artifacts/NCM-172/result.json').read_text())['map']
    for n in range(209, 224):
        eid = f'NCM-{n}'; folder = ROOT / 'artifacts' / eid
        item = {'exists': folder.exists()}; snapshot['experiments'][eid] = item
        manifest = ROOT / f'experiment-manifests/{eid}.json'; digest = sha(manifest)
        m = json.loads(manifest.read_text())
        if (folder / 'resume.pt').exists():
            try:
                item['checkpoint'] = checkpoint_cursor(folder / 'resume.pt', digest,
                    m['completion_gate']['optimizer_updates'], 'updates')
            except (ValueError, FileNotFoundError) as exc:
                item['checkpoint_observation_error'] = str(exc)
        if (folder / 'result.json').exists():
            result = json.loads((folder / 'result.json').read_text())
            item['result'] = {k: result[k] for k in ['status', 'updates_completed', 'update', 'checkpoint_reload_identical', 'wandb_url'] if k in result}
        fitted = sorted(folder.glob('eval_*.json'))
        if fitted:
            p = json.loads(fitted[-1].read_text())
            item['latest_fitted'] = {k: p[k] for k in ['update', 'strict_f1', 'margin', 'secondary_metrics', 'collapse_diagnostics'] if k in p}
        paths = sorted(folder.glob('held_full_400_epoch_*.json'))
        paths += [p for p in [folder / 'held_full_400.json', folder / 'validation400.json'] if p.exists()]
        for path in paths:
            panel = json.loads(path.read_text())
            if panel['manifest_sha256'] != digest or len(panel['targets']) != 400:
                raise ValueError('Incomplete/wrong-lineage development panel')
            row = {'artifact_sha256': sha(path), 'update': panel['update'], 'epoch': panel.get('epoch'),
                   **panel_metrics(panel, 'validation400', expected_rows=400)}
            scores = {c: aggregate([row_metrics(g, r) for g, r in zip(gs, panel['targets'])], range(400))
                      for c, gs in panel['outputs'].items()}
            scores['duration_matched'] = aggregate([row_metrics(panel['outputs']['matched'][int(j)], r)
                for j, r in zip(duration, panel['targets'])], range(400))
            row['all_condition_scores'] = scores
            row['collapse_all_conditions'] = panel['collapse_diagnostics']
            row['uplifts'] = {c: {k: scores['matched'][k] - s[k] for k in ['f1_content', 'f1_words']}
                for c, s in scores.items() if c != 'matched'}
            dest = OUT / 'trajectory' / eid / (path.stem + '.json')
            if dest.exists() and json.loads(dest.read_text())['artifact_sha256'] != row['artifact_sha256']:
                raise ValueError('A published complete panel changed')
            if not dest.exists():
                save(dest, row)
            # Derive comparisons only when the same completed update exists;
            # never mix peaks or present unequal training budgets as a win.
            if n in [212, 216, 220]:
                for other in [196, 204]:
                    basepath = ROOT / f'artifacts/NCM-{other}' / path.name
                    if not basepath.exists():
                        continue
                    baseline = json.loads(basepath.read_text())
                    if baseline['update'] != panel['update']:
                        continue
                    comparison = {**compare_native(panel, baseline), 'baseline_panel_sha256': sha(basepath),
                                  'current_panel_sha256': sha(path)}
                    save(OUT / 'comparisons' / eid / f'{path.stem}_vs_NCM-{other}.json', comparison)
            item['latest_development'] = row
    save(OUT / 'latest.json', snapshot)
    return snapshot


def main():
    p = argparse.ArgumentParser(); p.add_argument('--window', type=int, required=True)
    p.add_argument('--once', action='store_true'); a = p.parse_args()
    spec = json.loads((ROOT / CONTRACT).read_text())['observer']
    if a.window not in range(spec['windows']):
        raise ValueError('Unregistered observer window')
    for i in range(1 if a.once else spec['observations_per_window']):
        if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(spec['expires_at_utc']):
            return
        value = observe(); save(OUT / 'observations' / f'window{a.window:02d}_{i}.json', value)
        if all(value['experiments'][f'NCM-{n}'].get('result') for n in [212, 216, 220, 221, 222, 223]):
            return
        if not a.once and i + 1 < spec['observations_per_window']:
            time.sleep(spec['interval_seconds'])


if __name__ == '__main__':
    main()
