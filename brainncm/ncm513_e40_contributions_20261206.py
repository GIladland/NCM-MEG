"""Frozen513 plumbing: exact production evaluators and explicit 8/12/16 routes.

Nothing here trains, selects a checkpoint, reads a protected panel or launches.
References enter only the teacher-loss/scoring APIs, never free generation.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import textwrap

EPOCH = 40
UPDATE = 55480
ROWS = 278
LEVELS = (4, 6, 10, 14, 20, 26, 32, 40, 48)
PARENT_SHA = 'bccd5a43295e255157fb56b7ebdbd21d1537c86227b56524a0e5c39e85ee977c'
MODEL_SHA = 'beec70bdb82ba56c89a027ce7f4be007ff322d489125f48a75f0276710ab34a2'
PANEL_SHA = '752a8e5165d7df4e27fe4bea6f0c6cb9f9fc21b41c54ba29f3a362e054cd5a2d'
LOSS_SHA = None  # No archived e40 loss exists; newly measured reload proof only.
CONDITIONS = ('matched', 'circular', 'shuffled', 'duration_matched', 'absent', 'mean_prediction', 'frequency_prior')
ROUTES = ('ADA', 'contextual_T5', 'temporal', 'joint')


def intervention_specs():
    """The existing hierarchy's three whole-route plus 36 single-level controls."""
    return [(route, None) for route in ROUTES[:-1]] + [(route, level) for route in ROUTES for level in range(9)]


def production_evaluation_source(training_source):
    """Extract unchanged nested evaluators; execute no production training body."""
    tree = ast.parse(training_source)
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    requested = ('predict', 'generate', 'panel', 'losses')
    definitions = {node.name: node for node in main.body if isinstance(node, ast.FunctionDef) and node.name in requested}
    if set(definitions) != set(requested):
        raise ValueError('Exact production evaluation definitions missing')
    pieces = [textwrap.dedent(ast.get_source_segment(training_source, definitions[name])) for name in requested]
    result = '\n\n'.join(pieces) + '\n'
    compile(result, '<unchanged513-production-evaluators>', 'exec')
    return result


def production_evaluators(training_source, namespace):
    namespace = dict(namespace)
    source = production_evaluation_source(training_source)
    exec(compile(source, '<unchanged513-production-evaluators>', 'exec'), namespace)
    return {name: namespace[name] for name in ('predict', 'generate', 'panel', 'losses')}, hashlib.sha256(source.encode()).hexdigest()


def exact_diff(expected, actual, path='$'):
    """Every differing field; exact finite numbers, no rounding/tolerance waiver."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                differences.append({'path': f'{path}.{key}', 'expected_present': key in expected, 'actual_present': key in actual})
            else:
                differences.extend(exact_diff(expected[key], actual[key], f'{path}.{key}'))
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [{'path': path, 'expected_length': len(expected), 'actual_length': len(actual)}]
        return [difference for index, (a, b) in enumerate(zip(expected, actual)) for difference in exact_diff(a, b, f'{path}[{index}]')]
    finite = all(not isinstance(value, float) or math.isfinite(value) for value in (expected, actual))
    if not finite or type(expected) is not type(actual) or expected != actual:
        return [{'path': path, 'expected': expected, 'actual': actual}]
    return []


def validate_checkpoint(checkpoint, *, manifest_sha=PARENT_SHA, model_hash):
    if (checkpoint.get('epoch'), checkpoint.get('update'), checkpoint.get('manifest_sha256')) != (EPOCH, UPDATE, manifest_sha):
        raise ValueError('Only exact retained513 epoch40/update55480 is permitted')
    if set(checkpoint.get('models', {})) != {'encoder', 'bridge', 'decoder'} or model_hash(checkpoint['models']) != MODEL_SHA:
        raise ValueError('Retained generation model identity differs from pinned e39')


def validate_panel(panel):
    if (panel.get('epoch'), panel.get('update'), panel.get('rows'), panel.get('manifest_sha256'), panel.get('model_state_sha256')) != (EPOCH, UPDATE, ROWS, PARENT_SHA, MODEL_SHA):
        raise ValueError('Pinned513 development panel identity changed')
    if set(panel['outputs']) != set(CONDITIONS) or any(len(panel['outputs'][name]) != ROWS for name in CONDITIONS):
        raise ValueError('All original seven278-row controls required')
    if len(panel['targets']) != ROWS or len(panel['groups']) != ROWS:
        raise ValueError('Ordered278 references/groups required')
    for name in ('circular', 'shuffled', 'duration_matched'):
        mapping = panel['control_maps'][name]
        if sorted(mapping) != list(range(ROWS)) or any(i == donor or panel['groups'][i] != panel['groups'][donor] for i, donor in enumerate(mapping)):
            raise ValueError('Registered within-recording derangement changed: ' + name)


SLICES = {'ADA': (0, 8), 'contextual_T5': (8, 20), 'temporal': (20, 36), 'joint': (0, 36)}

def swap12(matched, donor, route):
    if matched.shape != donor.shape or matched.ndim != 3 or tuple(matched.shape[1:]) != (512, 384):
        raise ValueError('Exact512x384 ADA8/contextualT5seq12/temporal16 prefix required')
    if route not in SLICES:
        raise ValueError('Unknown prefix route')
    result = matched.clone()
    lo, hi = SLICES[route]
    result[:, lo:hi] = donor[:, lo:hi]
    return result


def prefix_distances(matched, donor):
    from torch.nn import functional as F
    result = {}
    for route, (lo, hi) in SLICES.items():
        a, b = matched[:, lo:hi].flatten(1).float(), donor[:, lo:hi].flatten(1).float()
        result[route] = {'normalized_l2_distance': ((b-a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)).cpu().tolist(),
                         'cosine_distance': (1-F.cosine_similarity(a, b, dim=1, eps=1e-12)).cpu().tolist()}
    return result


def direct_metrics(matched_logits, intervention_logits):
    """Same earlier MEG-generated codes; mean over positions of nominated level."""
    import torch
    if not torch.isfinite(matched_logits).all() or not torch.isfinite(intervention_logits).all():
        raise FloatingPointError('Nonfinite generated-history intervention logits')
    logp, logq = matched_logits.float().log_softmax(-1), intervention_logits.float().log_softmax(-1)
    chosen = matched_logits.argmax(-1)
    return {'KL_matched_to_intervention': (logp.exp()*(logp-logq)).sum(-1).mean(-1).cpu().tolist(),
            'matched_chosen_code_logprob_drop': (logp.gather(-1, chosen[..., None])-logq.gather(-1, chosen[..., None])).squeeze(-1).mean(-1).cpu().tolist(),
            'direct_code_flip_fraction': (chosen != intervention_logits.argmax(-1)).float().mean(-1).cpu().tolist()}


def hit_counts(generated, reference, *, legacy=False):
    if legacy:
        from .strict_content_words import strict_content_tokens as tokenize
    else:
        from .content_words_relational_v2 import content_tokens as tokenize
    return Counter(tokenize(generated)) & Counter(tokenize(reference))


def row_f1(generated, reference, *, content=True):
    from .content_words_relational_v2 import content_tokens
    from .strict_content_words import WORD_RE
    tokenize = content_tokens if content else lambda text: WORD_RE.findall(text.lower())
    g, r = tokenize(generated), tokenize(reference)
    n = sum((Counter(g) & Counter(r)).values())
    if not content:
        return 2*n/max(1, len(g)+len(r))
    p, recall = n/max(1, len(g)), n/max(1, len(r))
    return 2*p*recall/(p+recall) if p+recall else 0.

