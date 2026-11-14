"""Scorer-only paired content and whole-sentence concentration report."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from brainncm.collapse_diagnostics import collapse_diagnostics
from brainncm.frozen_text_metrics import words, row_metrics, aggregate
from brainncm.strict_content_words import strict_content_tokens
from submit_joint_lexical import save
from validate_clean_direct import sha

OUT = ROOT / 'campaign-status/clean_sentence_night_20261107'


def measures(outputs, targets):
    result = {}
    collapse = collapse_diagnostics(outputs)
    for c, texts in outputs.items():
        if len(texts) != 400 or len(targets) != 400:
            raise ValueError('Require complete400')
        rows = [row_metrics(g,t) for g,t in zip(texts,targets)]
        content = Counter()
        all_hits = Counter()
        for row,g,t in zip(rows,texts,targets):
            content.update(row['content_overlap'])
            all_hits.update(Counter(words(g)) & Counter(words(t)))
        result[c] = {**aggregate(rows, range(400)), 'collapse': collapse[c],
            'distinct_generated_words': len({w for g in texts for w in words(g)}),
            'distinct_generated_content_words': len({w for g in texts for w in strict_content_tokens(g)}),
            'correct_content_overlap_counts': dict(content),
            'correct_all_word_tokens': sum(all_hits.values()),
            'distinct_correct_all_word_types': len(all_hits)}
    for c, row in result.items():
        row['matched_minus_this_control'] = {k: result['matched'][k]-row[k] for k in ['f1_content','f1_words']}
    return result


def availability(routes, targets, *, key='candidates', count=12):
    """Reference-informed upper bound; never returned to generation/ranking."""
    result = {}
    for condition, rows in routes.items():
        if len(rows) != 400:
            raise ValueError('Incomplete availability audit')
        hit_rows = 0
        union_types = set()
        oracle_f1 = 0.
        for row, target in zip(rows, targets):
            candidates = row[key][:count]
            if len(candidates) != count:
                raise ValueError('Missing proposal')
            scores = [row_metrics(c['text'],target) for c in candidates]
            hit_rows += any(s['content_hit'] for s in scores)
            union_types.update(w for s in scores for w in s['content_overlap'])
            oracle_f1 += max(s['f1_content'] for s in scores)/400
        result[condition] = {'rows_with_any_candidate_content_hit': hit_rows,
            'union_distinct_correct_content_types': len(union_types),
            'reference_oracle_max_f1_NOT_MODEL_PERFORMANCE': oracle_f1}
    return {'scorer_only_not_a_generation_or_selection_method': True, 'candidate_count': count, 'conditions': result}


def report(baseline_only=False):
    baseline_path = ROOT / 'artifacts/NCM-206/validation400.json'
    baseline = json.loads(baseline_path.read_text())
    old_path = ROOT / 'artifacts/clean_coarse_direct_v1/candidate_pools.json'
    old = json.loads(old_path.read_text())
    from clean_sentence_night import POOL_SHA
    if sha(old_path) != POOL_SHA:
        raise ValueError('Baseline pool changed')
    duration = json.loads((ROOT / 'artifacts/NCM-172/result.json').read_text())['map']
    if sorted(duration) != list(range(400)):
        raise ValueError('Duration map differs')
    def complete_outputs(outputs):
        return {**outputs, 'duration_matched': [outputs['matched'][i] for i in duration]}
    base = measures(complete_outputs(baseline['outputs']),baseline['targets'])
    result = {'checkpoint_update': 60000, 'completed_epochs':42, 'current_epoch':43,
        'rows':400, 'development_exposed':True, 'final_test_opened':False,
        'baseline_sha256':sha(baseline_path), 'NCM-206':base,
        'baseline_pool_availability':availability(old['routes'],baseline['targets']),
        'frequency_prior_role':'lexical_reference_only', 'arms':{},
        'conclusion_policy':'Report all tradeoffs; no statistical significance or formal promotion claim.'}
    if baseline_only:
        save(OUT / 'baseline_availability.json', result)
        return result
    pool = json.loads((ROOT / 'artifacts/clean_sentence_night_v1/candidate_pools.json').read_text())
    result['expanded_pool_availability'] = availability(pool['routes'],baseline['targets'],count=14)
    for n in [227,228]:
        path = ROOT / f'artifacts/NCM-{n}/validation400.json'
        panel = json.loads(path.read_text())
        if panel['targets'] != baseline['targets'] or panel['groups'] != baseline['groups'] or panel['update'] != 60000:
            raise ValueError('Unpaired candidate comparison')
        current = measures(complete_outputs(panel['outputs']),panel['targets'])
        cm,bm = current['matched'],base['matched']
        def gap(s,k): return s['matched'][k]-s['shuffled'][k]
        guards = {'content_matched_preserved': cm['f1_content']>=bm['f1_content'],
            'content_uplift_preserved':gap(current,'f1_content')>=gap(base,'f1_content'),
            'all_word_matched_preserved':cm['f1_words']>=bm['f1_words'],
            'all_word_uplift_preserved':gap(current,'f1_words')>=gap(base,'f1_words'),
            'effective_modes_increased':cm['collapse']['effective_modes']>bm['collapse']['effective_modes'],
            'sentence_concentration_not_increased': all(cm['collapse'][k]<=bm['collapse'][k] for k in ['top1_fraction','top5_fraction','top10_fraction'])}
        result['arms'][f'NCM-{n}'] = {'panel_sha256':sha(path),'scores':current,'guards':guards,
            'joint_descriptive_candidate':all(guards.values()),
            'generative_control_margin':cm['f1_content']-max(s['f1_content'] for c,s in current.items() if c not in {'matched','frequency_prior'})}
    result['standalone_first_level_cfg'] = {}
    for index,strength in [(12,.5),(13,1.)]:
        outputs = {c:[r['candidates'][index]['text'] for r in rows] for c,rows in pool['routes'].items()}
        outputs['frequency_prior'] = baseline['outputs']['frequency_prior']
        result['standalone_first_level_cfg'][str(strength)] = measures(complete_outputs(outputs),baseline['targets'])
    save(OUT / 'comparison.json',result)
    return result


if __name__ == '__main__':
    r = report('--baseline-only' in sys.argv)
    print(json.dumps({'saved':str(OUT),'arms':list(r['arms']),
        'baseline_availability':r['baseline_pool_availability']['conditions']['matched']}))
