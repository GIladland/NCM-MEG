#!/usr/bin/env python3
"""Synthetic checks for enumeration, null sampling and metric orientation."""
import itertools
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def check():
    import numpy as np
    from brainncm.permutation_diagnostic import exact_circular, random_null, summarize_null, holm
    blocks = [np.array([2, 0]), np.array([4, 1, 3])]
    rng = np.random.default_rng(4)
    matrices = rng.normal(size=(3, 5, 5))
    denominators = np.array([9., 5., 5.])
    null, _ = exact_circular(matrices, blocks, denominators)
    brute = []
    for shifts in itertools.product(range(2), range(3)):
        mapping = np.arange(5)
        for b, shift in zip(blocks, shifts):
            mapping[b] = np.roll(b, shift)
        brute.append(matrices[:, np.arange(5), mapping].sum(axis=1) / denominators)
    assert np.allclose(null, brute, atol=1e-14) and len(null) == 6
    observed = matrices[:, np.arange(5), np.arange(5)].sum(axis=1) / denominators
    assert np.allclose(null[0], observed)
    ones = np.ones((3, 5, 5))
    tie_null, _ = exact_circular(ones, blocks, np.ones(3) * 5)
    assert all(v['one_sided_p'] == 1 for v in summarize_null(np.ones(3), tie_null, exact=True).values())
    extreme = summarize_null(np.array([0., 2., 2.]), np.ones((99, 3)), exact=False)
    assert all(v['one_sided_p'] == .01 for v in extreme.values())
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    blocked = matrices.copy()
    allowed = np.zeros((5, 5), bool)
    for b in blocks:
        allowed[np.ix_(b, b)] = True
    blocked[:, ~allowed] = np.nan
    a = random_null(blocked, blocks, denominators, 1000, 82)
    b = random_null(blocked, blocks, denominators, 1000, 82)
    assert np.isfinite(a).all() and np.array_equal(a, b)
    # Matrix orientation: lower edits, higher similarity must favor identity.
    diag = np.eye(5)
    perfect = np.stack([1-diag, diag, diag])
    exact, _ = exact_circular(perfect, blocks, np.ones(3) * 5)
    scores = summarize_null(np.array([0., 1., 1.]), exact, exact=True)
    assert all(abs(v['one_sided_p'] - 1/6) < 1e-12 for v in scores.values())
    return {'status': 'PASSED', 'synthetic_only': True, 'exhaustive_cartesian_agrees_with_brute_force': True,
        'identity_and_ties_included': True, 'lower_WER_higher_similarity': True,
        'monte_carlo_plus_one': True, 'holm_checked': True,
        'no_cross_block_pairings': True, 'seed_replay_identical': True}


if __name__ == '__main__':
    import json
    print(json.dumps(check()))
