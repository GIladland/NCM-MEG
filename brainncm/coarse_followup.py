"""Frozen, reference-free coarse proposal and conditional-code score changes."""
import inspect
import math
import torch
from . import soft_prefix_cfg
from .coarse_code_branching import rank_pool

COARSE_STRENGTHS = (0.5, 1.0)
SCORE_TOLERANCE = 1e-4
_guided_generator = None


def first_level_logits(conditional, unconditional, *, strength):
    if conditional.shape != unconditional.shape or strength not in (0., *COARSE_STRENGTHS):
        raise ValueError('Unregistered coarse guidance')
    # Equal conditions cancel exactly, including the absent-condition route.
    return conditional + strength * (conditional - unconditional)


def generate_coarse_guided(net, prefix, mask, null, null_mask, *, strength):
    global _guided_generator
    if strength not in (0., *COARSE_STRENGTHS):
        raise ValueError('Unregistered coarse strength')
    if _guided_generator is None:
        source = inspect.getsource(soft_prefix_cfg.generate_with_soft_prefix_cfg)
        source = source.replace('def generate_with_soft_prefix_cfg(', 'def registered_guided(', 1)
        source = source.replace('guidance_scale: float,', 'guidance_scale: float,\n    coarse_strength: float,', 1)
        site = '''    guided = classifier_free_logits(
        logits[:batch], logits[batch:], guidance_scale=guidance_scale,
        level_index=0, number_of_levels=levels,
    )'''
        if source.count(site) != 1:
            raise ValueError('Original first-level guidance site changed')
        source = source.replace(site, '''    guided = first_level_logits(
        logits[:batch], logits[batch:], strength=coarse_strength,
    )''')
        namespace = dict(vars(soft_prefix_cfg)); namespace['first_level_logits'] = first_level_logits
        exec(compile(source, 'registered_first_level_guidance_only', 'exec'), namespace)
        _guided_generator = namespace['registered_guided']
    return _guided_generator(net, prefix, mask, null, null_mask,
                             guidance_scale=1., coarse_strength=strength)


def rank_conditional_codes(texts, conditional, mean_condition, evidence, vocabulary, proposals):
    if len(conditional) != len(mean_condition) or len(conditional) != 12:
        raise ValueError('Conditional selector requires the unchanged twelve candidates')
    if not all(math.isfinite(float(x)) for x in [*conditional, *mean_condition]):
        raise ValueError('Nonfinite code evidence')
    result = rank_pool(texts, [a-b for a,b in zip(conditional, mean_condition)],
                       evidence, vocabulary, proposals)
    for record, c, m in zip(result['candidates'], conditional, mean_condition):
        record.update(code_conditional_mean_logp=float(c), code_background_mean_logp=float(m),
                      code_evidence_delta=float(c-m))
    return result
