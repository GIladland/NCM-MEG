"""Content metric v2: retain lexical relational words, preserving frozen v1.

Requested 2026-11-29 after inspecting development examples. This is an explicit
post-hoc reporting revision, not a silent change to existing registered gates.
Tokenization, minimum length, contractions, other exclusions and macro/multiset
reduction match core_lexical_v1. All 17 entries in its RELATIONAL_WORDS inventory
are eligible; no context tagger, fitted assets or outcome-dependent exceptions.
"""
from . import strict_content_words as legacy

CONTENT_WORD_VERSION = 'core_lexical_relational_v2'
RELATIONAL_WORDS = legacy.RELATIONAL_WORDS
CONTENT_EXCLUDED_WORDS = legacy.STRICT_EXCLUDED_WORDS - RELATIONAL_WORDS


def content_tokens(text: str) -> list[str]:
    return [word.lower() for word in legacy.WORD_RE.findall(text)
            if len(word) >= 3 and "'" not in word
            and word.lower() not in CONTENT_EXCLUDED_WORDS]


def content_set(text: str) -> set[str]:
    return set(content_tokens(text))


def content_overlap_metrics(generated, targets):
    """Same row-macro F1, multiset overlap and empty-row rules as frozen v1."""
    from collections import Counter
    if len(generated) != len(targets):
        raise ValueError('generated and targets must have equal length')
    rows = []
    for g, t in zip(generated, targets):
        gt, tt = content_tokens(g), content_tokens(t)
        gc, tc = Counter(gt), Counter(tt)
        overlap = gc & tc
        n = sum(overlap.values())
        precision, recall = n/max(1, len(gt)), n/max(1, len(tt))
        rows.append({'precision': precision, 'recall': recall,
                     'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.,
                     'jaccard': n/max(1, sum((gc | tc).values())),
                     'target_words': tt, 'generated_words': gt,
                     'overlap_counts': dict(sorted(overlap.items()))})
    def mean(key): return sum(r[key] for r in rows)/len(rows) if rows else 0.
    return {'version': CONTENT_WORD_VERSION, 'f1': mean('f1'),
            'precision': mean('precision'), 'recall': mean('recall'),
            'jaccard': mean('jaccard'), 'per_sample': rows}
