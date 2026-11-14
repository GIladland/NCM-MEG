"""Restricted randomization of fixed saved outputs; no model/generation input."""
import numpy as np

METRICS = ('wer', 'bertscore_f1', 'rouge1_f1')
DIRECTIONS = np.array([-1., 1., 1.])


def holm(pvalues):
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Invalid p values')
    order = np.argsort(values, kind='stable')
    adjusted = np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values))))
    result = np.empty_like(values)
    result[order] = np.minimum(adjusted, 1.)
    return result


def validate_blocks(blocks, n):
    if not blocks or any(len(b) == 0 for b in blocks):
        raise ValueError('Empty blocks')
    flat = np.concatenate(blocks)
    if sorted(flat.tolist()) != list(range(n)):
        raise ValueError('Blocks must partition every row exactly once')


def exact_circular(matrices, blocks, denominators):
    """Exhaust every independent within-recording circular offset, identity included."""
    n = matrices.shape[1]
    validate_blocks(blocks, n)
    contributions = []
    for block in blocks:
        block = np.asarray(block)
        contributions.append(np.stack([matrices[:, block, np.roll(block, k)].sum(axis=1)
                                       for k in range(len(block))]))
    sums = np.zeros((1, len(matrices)), dtype=np.float64)
    for component in contributions:
        sums = (sums[:, None, :] + component[None, :, :]).reshape(-1, len(matrices))
    return sums / denominators, contributions


def random_null(matrices, blocks, denominators, draws, seed, batch_size=1000):
    """Uniform unrestricted permutations inside prespecified blocks, with fixed points allowed."""
    n = matrices.shape[1]
    validate_blocks(blocks, n)
    rng = np.random.default_rng(seed)
    null = np.empty((draws, len(matrices)), dtype=np.float64)
    for start in range(0, draws, batch_size):
        count = min(batch_size, draws - start)
        mapping = np.empty((count, n), dtype=np.int64)
        for b in blocks:
            block = np.asarray(b)
            # Fisher-Yates permutations independently along each row.
            mapping[:, block] = rng.permuted(np.broadcast_to(block, (count, len(block))), axis=1)
        for k, matrix in enumerate(matrices):
            null[start:start + count, k] = matrix[np.arange(n)[None, :], mapping].sum(axis=1) / denominators[k]
    return null


def summarize_null(observed, null, *, exact, tolerance=1e-12):
    if not np.isfinite(null).all() or not np.isfinite(observed).all():
        raise ValueError('Nonfinite scores')
    hits = ((null * DIRECTIONS) >= (observed * DIRECTIONS - tolerance)).sum(axis=0)
    p = hits / len(null) if exact else (hits + 1) / (len(null) + 1)
    adjusted = holm(p)
    result = {}
    for k, name in enumerate(METRICS):
        result[name] = {'observed': float(observed[k]), 'null_mean': float(null[:, k].mean()),
            'beneficial_effect_vs_null_mean': float(DIRECTIONS[k] * (observed[k] - null[:, k].mean())),
            'null_95_percent_range_NOT_CI': np.quantile(null[:, k], [.025, .975]).tolist(),
            'as_or_more_extreme': int(hits[k]), 'null_draws_or_exact_transformations': len(null),
            'one_sided_p': float(p[k]), 'holm_p_within_three_metrics': float(adjusted[k]),
            'exact_enumeration': exact}
    return result
