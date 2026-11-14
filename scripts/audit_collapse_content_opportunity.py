#!/usr/bin/env python3
"""Scorer-only conditioning of the exposed duration association on word opportunity."""
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brainncm.strict_content_words import strict_content_tokens, strict_content_overlap_metrics


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def word_bin(count):
    return '0' if count == 0 else '1' if count == 1 else '2-3' if count <= 3 else '4-7' if count <= 7 else '8+'


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = int(position)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (position - lo)


def contrast(rows, flags, fields, permutations):
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[tuple(row[key] for key in fields)].append(i)
    ranks = [0.] * len(rows)
    counts = []
    for key, ids in sorted(strata.items()):
        values = [rows[i]['duration_seconds'] for i in ids]
        for i in ids:
            value = rows[i]['duration_seconds']
            ranks[i] = (sum(x < value for x in values) + .5 * sum(x == value for x in values)) / len(ids)
        c = sum(flags[i] for i in ids)
        counts.append({'stratum': list(key), 'rows': len(ids), 'persistent71': c,
                       'other329': len(ids) - c, 'mixed': 0 < c < len(ids)})
    n1 = sum(flags)
    n0 = len(flags) - n1
    total = sum(ranks)

    def statistic(selected_sum):
        return selected_sum / n1 - (total - selected_sum) / n0

    observed = statistic(sum(ranks[i] for i, flag in enumerate(flags) if flag))
    rng = random.Random(82)
    null = []
    for _ in range(permutations):
        selected_sum = 0.
        for ids in strata.values():
            c = sum(flags[i] for i in ids)
            selected_sum += sum(ranks[i] for i in rng.sample(ids, c))
        null.append(statistic(selected_sum))
    return {'fields': fields, 'rank_difference': observed, 'permutations': permutations,
            'descriptive_null_95_range': [quantile(null, .025), quantile(null, .975)],
            'mixed_strata_rows': sum(x['rows'] for x in counts if x['mixed']),
            'all_rows_retained': len(rows), 'strata': counts}


def main():
    m = read(ROOT / 'experiment-manifests/NCM-171.json')
    for path, expected in {**m['sources'], **m['inputs']}.items():
        if sha(ROOT / path) != expected:
            raise ValueError('Registered input/source changed: ' + path)
    audit = read(ROOT / 'artifacts/NCM-138/result.json')['rows']
    meta = read(ROOT / 'artifacts/NCM-157/window_metadata.json')['rows']
    panel = read(ROOT / 'artifacts/NCM-138/inputs/held_full_400_epoch_044.json')
    if len(audit) != 400 or len(meta) != 400 or set(panel['outputs']) != set(m['controls']):
        raise ValueError('Complete400/all-control boundary differs')
    rows = []
    for i, (a, b) in enumerate(zip(audit, meta)):
        if a['row'] != i or b['row'] != i or a['group'] != b['group'] or panel['groups'][i] != a['group'] or panel['targets'][i] != a['reference']:
            raise ValueError('Frozen row/reference/group alignment differs')
        tokens = strict_content_tokens(a['reference'])
        prior_words = set(strict_content_tokens(panel['outputs']['frequency_prior'][i]))
        rows.append({'row': i, 'group': a['group'], 'duration_seconds': b['duration_seconds'],
                     'reference_content_count': len(tokens), 'reference_content_types': len(set(tokens)),
                     'content_bin': word_bin(len(tokens)), 'prior_hit': bool(set(tokens) & prior_words),
                     'persistent71': a['mode_collision_epochs'] >= 6})
    flags = [r['persistent71'] for r in rows]
    if sum(flags) != 71:
        raise ValueError('Frozen membership differs')
    summary = {}
    scored = {c: strict_content_overlap_metrics(outputs, panel['targets']) for c, outputs in panel['outputs'].items()}
    for name, selected in [('persistent71', [i for i, f in enumerate(flags) if f]),
                           ('other329', [i for i, f in enumerate(flags) if not f])]:
        summary[name] = {'rows': len(selected),
                         'median_duration_seconds': statistics.median(rows[i]['duration_seconds'] for i in selected),
                         'median_reference_content_count': statistics.median(rows[i]['reference_content_count'] for i in selected),
                         'mean_reference_content_count': statistics.mean(rows[i]['reference_content_count'] for i in selected),
                         'empty_strict_reference_rows': [i for i in selected if rows[i]['reference_content_count'] == 0],
                         'controls': {c: {'rows_hit': sum(v['per_sample'][i]['f1'] > 0 for i in selected),
                                          'f1': statistics.mean(v['per_sample'][i]['f1'] for i in selected)} for c, v in scored.items()}}
    analyses = [contrast(rows, flags, fields, m['permutations']) for fields in
                [['group'], ['group', 'content_bin'], ['group', 'content_bin', 'prior_hit']]]
    result = {'experiment_id': 'NCM-171', 'status': 'COMPLETED_SCORER_ONLY_DIAGNOSTIC',
              'manifest_sha256': sha(ROOT / 'experiment-manifests/NCM-171.json'), 'summary': summary,
              'duration_conditioning': analyses, 'rows': rows, 'optimizer_updates': 0,
              'new_generations': 0, 'new_wandb_entries': 0, 'final_test_opened': False,
              'interpretation': 'All conditioning variants are reported. Descriptive exposed-row association only; conditioning does not identify a MEG cause. Reference counts never enter fitting, prompts, filtering, sampling or model selection.'}
    out = ROOT / 'artifacts/NCM-171'
    out.mkdir(exist_ok=False)
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    e = lambda value: html.escape(str(value))
    body = '<!doctype html><meta charset="utf-8"><title>Content opportunity and collapse</title><style>body{max-width:1150px;margin:35px auto;padding:0 20px;font:16px/1.5 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ccc;text-align:left}</style><h1>Does content opportunity explain the short-window association?</h1><p>Same400 exposed development rows; frozen71 versus329. References are scorer-only. The bins0/1/2–3/4–7/8+ reuse the earlier NCM138 definition. Every row remains in the denominator.</p><table><tr><th>Subset</th><th>Rows</th><th>Median duration</th><th>Median strict reference words</th><th>Frequency-prior hits</th></tr>'
    for name, x in summary.items():
        body += '<tr>' + ''.join('<td>' + e(v) + '</td>' for v in [name, x['rows'], x['median_duration_seconds'], x['median_reference_content_count'], x['controls']['frequency_prior']['rows_hit']]) + '</tr>'
    body += '</table><table><tr><th>Conditioning</th><th>Duration rank difference</th><th>Descriptive null95% range</th><th>Rows in mixed strata</th></tr>'
    for x in analyses:
        body += '<tr>' + ''.join('<td>' + e(v) + '</td>' for v in [' + '.join(x['fields']), round(x['rank_difference'], 6), x['descriptive_null_95_range'], x['mixed_strata_rows']]) + '</tr>'
    body += '</table><p>' + e(result['interpretation']) + '</p><p>All six original control scores, every stratum and all400 row counts are in <a href="result.json">result.json</a>. No optimizer step, new generation or W&B entry.</p>'
    (out / 'report.html').write_text(body)
    print(json.dumps({'summary': summary, 'duration_conditioning': [{k:v for k,v in x.items() if k != 'strata'} for x in analyses]}))


if __name__ == '__main__':
    main()
