#!/usr/bin/env python3
"""Posthoc review of frozen, already-generated development outputs only."""
import datetime
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/candidate_epoch_review_20261107'
CHOICES = [
    ('NCM206/eNone/u60000', 'NCM-206 at60k', 'Best available code/repetition decoding compromise'),
    ('NCM192/e31/u43865', 'NCM-192 epoch31', 'Balanced native result; positive both-F1 uplift over every input control'),
    ('NCM192/e30/u42450', 'NCM-192 epoch30', 'Numerical content-F1 and permutation-content-uplift peak; severe generic-output collapse'),
    ('NCM192/e23/u32545', 'NCM-192 epoch23', 'High all-word F1 with substantial content uplift; severe generic-output collapse'),
    ('NCM226/e72/u101880', 'Direct epoch72', 'Highest effective mode count and lowest top-output concentration among observed clean points'),
]


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from brainncm.frozen_text_metrics import row_metrics, aggregate
    report = json.loads((OUT / 'scored_points.json').read_text())
    selection = []
    for key, label, reason in CHOICES:
        r = next(x for x in report['points'] if x['id'] == key)
        p = ROOT / r['source']
        if hashlib.sha256(p.read_bytes()).hexdigest() != r['sha256']:
            raise ValueError('Frozen development artifact changed')
        panel = json.loads(p.read_text())
        scored = {c: [row_metrics(g, t) for g, t in zip(gs, panel['targets'])]
                  for c, gs in panel['outputs'].items()}
        for c, rows in scored.items():
            actual = aggregate(rows, range(400))
            if abs(actual['f1_content'] - r['scores'][c]['content']) > 1e-12 or abs(actual['f1_words'] - r['scores'][c]['all_words']) > 1e-12:
                raise ValueError('Stored versus recomputed scorer mismatch')
        hits = aggregate(scored['matched'], range(400))
        groups = {}
        for group in sorted(set(panel['groups'])):
            indices = [i for i, value in enumerate(panel['groups']) if value == group]
            values = {c: aggregate(rows, indices) for c, rows in scored.items()}
            groups[group] = {'rows': len(indices), 'content_permutation_uplift': values['matched']['f1_content'] - max(values[c]['f1_content'] for c in ['circular', 'shuffled']),
                'all_word_permutation_uplift': values['matched']['f1_words'] - max(values[c]['f1_words'] for c in ['circular', 'shuffled'])}
        selection.append({**r, 'label': label, 'reason': reason, 'content_hit_rows': hits['rows_hit'],
            'credited_content_tokens': hits['words_hit'], 'credited_content_types': hits['different_words_hit'],
            'per_recording': groups, 'epoch_weights_retained': r['experiment'] == 206,
            'checkpoint_availability': 'Preserved NCM20460000 parent' if r['experiment'] == 206 else 'Generation/scorer outputs retained; separate intermediate epoch weights not retained'})
    historical = json.loads((ROOT / 'campaign-status/paired_f1_comparison_20261105/summary.json').read_text())
    historical_collapse = json.loads((ROOT / 'artifacts/NCM-186/result.json').read_text())['panels']
    old = [{**p, 'collapse': historical_collapse[p['point']]['subsets']['all400']['collapse']['matched'],
            'exposure': 'INHERITED_NCM034_TRAINING_CONTAMINATION_EXCLUDED_FROM_CLEAN_SELECTION'} for p in historical['points']]
    final = {'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'snapshot_observed_at_utc': report['observed_at_utc'], 'unique_clean_points': len(report['points']),
        'rows_per_point': 400, 'recording_groups': 3, 'role': 'POSTHOC_DEVELOPMENT_SHORTLIST_NOT_FINAL_TEST_OR_SCIENTIFIC_PROMOTION',
        'selection': selection, 'all_clean_points': report['points'], 'historical_published_reference_points': old,
        'definitions': report['definitions'], 'all_condition_metrics_recomputed_and_verified_for_shortlist': True,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'weight_inventory': {'NCM192_resume': {'update': 50750, 'epoch': 36, 'cursor': 9800},
            'NCM204_resume': {'update': 60000, 'epoch': 43, 'cursor': 4560},
            'NCM205_resume': {'update': 84900, 'epoch': 60, 'cursor': 0},
            'NCM226_resume': {'update': 104500, 'epoch': 74, 'cursor': 9640},
            'notes': 'Remote scalar archive inspection; active resume cursors may advance. No epoch23/30/31/41/72 weight exports in these directories.'},
        'new_generations': 0, 'optimizer_updates': 0, 'wandb_mutations': 0, 'final_test_opened': False}
    (OUT / 'review.json').write_text(json.dumps(final, indent=2) + '\n')
    esc = html.escape
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+esc(str(h))+'</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+esc(str(c))+'</td>' for c in row)+'</tr>' for row in rows) + '</tbody></table></div>'
    headers = ['Candidate', 'Update', 'ContentF1', 'All-wordF1', 'Content permutation uplift', 'All-word permutation uplift', 'Unique', 'Effective modes', 'Top1', 'Adjacent repeats']
    def summary(r):
        return [r.get('label', r['id']), r['update'], f"{r['content']:.6f}", f"{r['all_words']:.6f}",
            f"{r['content_perm_uplift']:+.6f}", f"{r['words_perm_uplift']:+.6f}", r['unique'], f"{r['effective']:.2f}",
            f"{r['top1']:.2%}", f"{r['repeat']:.2%}"]
    body = '<h1>Clean candidate epoch review</h1><p>Same ordered400 development-exposed rows; three recording groups.110 distinct clean points. Snapshot '+esc(report['observed_at_utc'])+'. No new training/generation/test access.</p>'
    body += '<p>Content/all-word F1 are fixed row-macro scores. Permutation uplift = matched minus the larger circular/shuffled score, separately for each metric. Every selected condition was recomputed from the saved generations and verified. Budgets differ across selected epochs.</p>'
    body += table(headers, [summary(r) for r in selection])
    for r in selection:
        body += '<h2>'+esc(r['label'])+'</h2><p>'+esc(r['reason'])+'. '+esc(r['checkpoint_availability'])+'.</p>'
        body += table(['Condition', 'ContentF1', 'All-wordF1', 'Matched-minus-control content', 'Matched-minus-control all words'],
            [[c, f"{s['content']:.6f}", f"{s['all_words']:.6f}", f"{r['content']-s['content']:+.6f}", f"{r['all_words']-s['all_words']:+.6f}"] for c, s in r['scores'].items()])
        body += table(['Recording', 'Rows', 'Content permutation uplift', 'All-word permutation uplift'],
            [[g, v['rows'], f"{v['content_permutation_uplift']:+.6f}", f"{v['all_word_permutation_uplift']:+.6f}"] for g, v in r['per_recording'].items()])
    body += '<h2>All clean points</h2>'+table(headers, [summary(r) for r in sorted(report['points'], key=lambda x: (x['experiment'], x['update']))])
    body += '<h2>Published historical references — inherited training contamination</h2><p>Excluded from clean candidate selection. Scores/controls preserved, not repaired by current-split disjointness. Public-pretraining text exposure remains unknown for released-only models too.</p>'
    body += table(['Point', 'ContentF1', 'All-wordF1', 'Unique', 'Effective modes', 'Top1', 'Adjacent repeats'],
        [[p['point'], f"{p['matched']['f1_content']:.6f}", f"{p['matched']['f1_all_words']:.6f}", p['collapse']['unique_outputs'],
          f"{p['collapse']['effective_modes']:.2f}", f"{p['collapse']['top1_fraction']:.2%}", f"{p['collapse']['adjacent_repeat_row_fraction']:.2%}"] for p in old])
    document = '<!doctype html><meta charset="utf-8"><title>NCM candidate epochs</title><style>body{font:15px/1.5 system-ui;max-width:1250px;margin:40px auto;padding:0 20px;color:#18202b}h1,h2{line-height:1.2}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px;width:100%}th,td{padding:8px 10px;border-bottom:1px solid #dce2e8;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#edf2f7}.scroll{overflow-x:auto;margin:20px 0}h2{margin-top:34px}</style>'+body
    (OUT / 'report.html').write_text(document)
    print(json.dumps({'status': 'VERIFIED', 'selected': [x['label'] for x in selection], 'clean_points': len(report['points']), 'final_test_opened': False}))


if __name__ == '__main__':
    main()
