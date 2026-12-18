"""Restricted permutations of fixed held-out predictions, with shared maps across seeds."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from brainncm.content_words_relational_v2 import content_tokens
from brainncm.ncm_t5_failure_metrics_20261203 import words
from brainncm.permutation_diagnostic import exact_circular, holm, random_null

ROOT = Path.cwd()
SOURCE = ROOT / 'campaign-status/t5_held_recordings_20261215'
EXPERIMENTS = ('NCM-520', 'NCM-523', 'NCM-526')
METRICS = ('content_f1', 'all_word_f1')
CONTROLS = ('matched', 'shuffled', 'duration_matched', 'circular')
DRAWS = 10_000
SEED = 83


def read(path):
    return json.loads(path.read_bytes())


def load_panels():
    lock = read(ROOT / 'experiment-plans/t5_held_recordings_20261215.json')
    aggregate = read(SOURCE / 'aggregate.json')
    assert aggregate['status'] == 'COMPLETED_RETROSPECTIVE_RECORDING_TRANSFER'
    panels = []
    for exp in EXPERIMENTS:
        p = read(SOURCE / f'{exp}_private_panel.json')
        original = next(c for c in lock['checkpoints'] if c['experiment'] == exp)
        assert p['rows'] == 345 and p['cell'] == original and p['development_replays'] == 16
        for c in CONTROLS[1:]:
            assert [p['outputs']['matched'][j] for j in p['control_maps'][c]] == p['outputs'][c]
        if panels:
            assert all(p[k] == panels[0][k] for k in ('targets', 'groups', 'control_maps'))
        panels.append(p)
    specs = [read(SOURCE / f'{exp}_signals.json')['rows'] for exp in EXPERIMENTS]
    assert all(rows == specs[0] for rows in specs)
    assert [row['group'] for row in specs[0]] == panels[0]['groups']
    assert all(row['end_sample'] > row['start_sample'] for row in specs[0])
    return aggregate, panels, specs[0]


def score_matrix(panel):
    matrices = []
    for tokenize in (content_tokens, words):
        refs, gens = [[tokenize(s) for s in texts]
                      for texts in (panel['targets'], panel['outputs']['matched'])]
        ref_counts = [Counter(tokens) for tokens in refs]
        gen_counts = [Counter(tokens) for tokens in gens]
        hits = np.array([[sum((ref & gen).values()) for gen in gen_counts]
                         for ref in ref_counts])
        lengths = np.add.outer(list(map(len, refs)), list(map(len, gens)))
        matrices.append(2 * hits / np.maximum(lengths, 1))
    return np.stack(matrices)


def replay(panels, matrices, aggregate):
    groups = np.array(panels[0]['groups'])
    for panel, matrix in zip(panels, matrices):
        exp = panel['cell']['experiment']
        for group in ('pooled', *sorted(set(groups))):
            ix = np.arange(len(groups)) if group == 'pooled' else np.flatnonzero(groups == group)
            report = aggregate['report'][exp]
            expected = report['pooled'] if group == 'pooled' else report['per_recording'][group]
            for control in CONTROLS:
                donors = ix if control == 'matched' else np.array(panel['control_maps'][control])[ix]
                assert set(donors) == set(ix)
                actual = matrix[:, ix, donors].mean(1)
                np.testing.assert_allclose(actual, [expected[m][control] for m in METRICS],
                                           atol=1e-12, rtol=0)


def summarize(observed, null, exact):
    hits = (null >= (observed - 1e-12)).sum(axis=0)
    p = hits / len(null) if exact else (hits + 1) / (len(null) + 1)
    adj = holm(p)
    return {
        metric: {
            'matched': float(observed[k]),
            'null_mean': float(null[:, k].mean()),
            'gain_over_null': float(observed[k] - null[:, k].mean()),
            'p_one_sided': float(p[k]),
            'p_holm_two_endpoints': float(adj[k]),
            'extreme': int(hits[k]),
            'tests': len(null),
        } for k, metric in enumerate(METRICS)
    }


def main():
    aggregate, panels, rows = load_panels()
    matrices = [score_matrix(panel) for panel in panels]
    replay(panels, matrices, aggregate)
    matrix = np.mean(matrices, axis=0)
    groups = np.array(panels[0]['groups'])
    starts = [r['start_sample'] for r in rows]
    durations = [r['end_sample'] - r['start_sample'] for r in rows]
    maps = panels[0]['control_maps']
    results = {}
    group_names = sorted(set(groups))
    for scope in ('pooled', *group_names):
        ix = np.arange(len(groups)) if scope == 'pooled' else np.flatnonzero(groups == scope)
        chronological = [np.array(sorted((i for i, v in enumerate(groups[ix]) if v == group),
                                         key=lambda i: (starts[ix[i]], ix[i])))
                         for group in (group_names if scope == 'pooled' else [scope])]
        length_blocks = [b for ordered in chronological for b in np.array_split(
            sorted(ordered, key=lambda i: (durations[ix[i]], starts[ix[i]], ix[i])), 5)]
        local = matrix[:, ix[:, None], ix[None, :]]
        observed = matrix[:, ix, ix].mean(1)
        denominator = np.full(2, len(ix))
        duration_null = random_null(local, length_blocks, denominator, DRAWS, SEED)
        exact_null, _ = exact_circular(local, chronological, denominator)
        results[scope] = {
            'rows': len(ix),
            'control_means': {c: {m: float(value) for m, value in zip(METRICS, matrix[:, ix,
                ix if c == 'matched' else np.array(maps[c])[ix]].mean(1))} for c in CONTROLS},
            'duration_quintile_permutation': summarize(observed, duration_null, exact=False),
            'chronological_circular_sensitivity': summarize(observed, exact_null, exact=True),
        }
    print(json.dumps({
        'status': 'COMPLETED_HELD_OUT_LEXICAL_ALIGNMENT_TEST',
        'scope': 'Equal-weight mean over the original three contextual-T5 NCM seeds; same donor maps applied to all seeds.',
        'primary': 'Pooled 345 rows; upper-tail permutation among duration quintiles within each recording, Holm across two F1 metrics.',
        'sensitivity': 'Exact independent chronological circular offsets within the same recordings; per-recording analyses are exploratory.',
        'seed': SEED,
        'seed_checkpoints': [p['cell'] for p in panels],
        'aggregate_sha256': hashlib.sha256((SOURCE / 'aggregate.json').read_bytes()).hexdigest(),
        'all_matched_and_reassignment_scores_replayed': True,
        'new_inference': False,
        'results': results,
    }))


if __name__ == '__main__':
    main()
