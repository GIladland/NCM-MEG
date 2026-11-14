"""Reference-free ranking of model-generated candidates using predicted MEG.

The vocabulary is training-derived. No target text or target codes are accepted.
The frozen content head is used at inference only by the separately registered
candidate-ranking experiment; the original content-training arm is unchanged.
"""
from __future__ import annotations

import math
from .strict_content_words import strict_content_tokens


SCALES = (0.0, 0.5, 1.0, 2.0)
CODE_WEIGHT = 0.25
REPEAT_WEIGHT = 1.0
LEXICAL_WEIGHT = 1.0


def rank_candidates(texts, code_log_probabilities, lexical_delta, vocabulary):
    """Return both paired decisions from one identical, reference-free pool.

    lexical_delta is this condition's predicted word logit minus the logit
    predicted from the training-mean MEG condition. Words outside the training
    vocabulary contribute zero, and duplicate content words earn no extra reward.
    """
    if len(texts) != 4 or len(code_log_probabilities) != 4:
        raise ValueError('the registered pool has exactly four CFG candidates')
    if len(lexical_delta) != len(vocabulary) or len(set(vocabulary)) != len(vocabulary):
        raise ValueError('lexical vocabulary shape/identity changed')
    if not all(math.isfinite(float(v)) for v in lexical_delta):
        raise ValueError('nonfinite lexical evidence')
    lookup = {word: i for i, word in enumerate(vocabulary)}
    records = []
    for scale, text, logp in zip(SCALES, texts, code_log_probabilities):
        if not math.isfinite(float(logp)):
            raise ValueError('nonfinite generated-code likelihood')
        words = text.split()
        repetition = sum(a == b for a, b in zip(words, words[1:])) / max(1, len(words) - 1)
        content = set(strict_content_tokens(text))
        lexical = sum(float(lexical_delta[lookup[w]]) for w in content if w in lookup) / max(1, len(content))
        common = CODE_WEIGHT * float(logp) - REPEAT_WEIGHT * repetition
        records.append({'cfg_scale': scale, 'text': text, 'code_mean_logp': float(logp),
                        'adjacent_repeat_fraction': repetition,
                        'lexical_mean_delta': lexical, 'control_score': common,
                        'lexical_score': common + LEXICAL_WEIGHT * lexical})
    # Python's first-max rule fixes ties by the original scale order.
    control = max(range(4), key=lambda i: records[i]['control_score'])
    lexical = max(range(4), key=lambda i: records[i]['lexical_score'])
    return {'control_index': control, 'lexical_index': lexical,
            'control_text': texts[control], 'lexical_text': texts[lexical],
            'candidates': records}
