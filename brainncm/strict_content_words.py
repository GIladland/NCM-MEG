#!/usr/bin/env python3
"""Versioned, dependency-free lexical-content definition for Stage 2.

This deliberately conservative definition is for literal-word claims.  It
keeps open-class lexical items while rejecting contractions, possessives,
closed-class words, relational particles, quantifiers, pronoun-like
placeholders, and discourse/stance markers.  The exclusion inventory is
frozen in source so an evaluation never changes with a library update.

The historical PBD-001--039 "content" values used a broader stoplist and must
not be silently relabelled with this definition.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence


STRICT_CONTENT_VERSION = "core_lexical_v1"
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Closed-class English words.  This includes the historical project lists and
# the NLTK English-stopword inventory as frozen on 2026-10-23.
CLOSED_CLASS_WORDS = frozenset(
    """
    a about above after again against ain all am an and any are aren't as at be
    because been before being below between both but by can can't cannot could
    couldn't d did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here hers herself him himself his how i i'd i'll i'm i've if in into is
    isn't it it'd it'll it's its itself just ll m ma may me might more most must
    mustn't my myself needn't no nor not now o of off on once only or other our
    ours ourselves out over own re same shan shan't she she'd she'll she's
    should shouldn't so some such t than that that'll that's the their theirs
    them themselves then there there's these they they'd they'll they're
    they've this those through to too under until up ve very was wasn't we we'd
    we'll we're were weren't what when where which while who whom why will with
    won won't would wouldn't y you you'd you'll you're you've your yours
    yourself yourselves
    """.split()
)

# Relational particles are excluded even when a word can also be used
# adverbially.  The conservative choice avoids credit for sentence scaffolding.
RELATIONAL_WORDS = frozenset(
    """
    across along among around behind beneath beside beyond inside near onto
    outside toward towards upon within without
    """.split()
)

# These tokens commonly express discourse status, speaker stance, or degree
# in Sherlock rather than the entities, predicates, or properties we want the
# brain decoder to distinguish.  In particular, ``yet`` is intentionally
# excluded even though it is absent from several standard stopword lists.
DISCOURSE_AND_STANCE_WORDS = frozenset(
    """
    also certainly else evidently however indeed perhaps possibly quite rather
    really sure surely therefore well yet
    """.split()
)

# Indefinite placeholders and bare quantifiers are not accepted as literal
# content hits.  Concrete nouns such as ``letter`` and ``detective`` remain.
PLACEHOLDER_WORDS = frozenset(
    """
    all another anything both either enough every everything least less many
    mine much none nothing several someone something whatever
    """.split()
)

STRICT_EXCLUDED_WORDS = (
    CLOSED_CLASS_WORDS
    | RELATIONAL_WORDS
    | DISCOURSE_AND_STANCE_WORDS
    | PLACEHOLDER_WORDS
)


def strict_content_tokens(text: str) -> list[str]:
    """Return the ordered ``core_lexical_v1`` tokens in *text*.

    Apostrophe-bearing forms are rejected as a class.  This guarantees that
    contractions such as ``I'll`` cannot become positive labels and also
    avoids an ambiguous possessive-normalization rule inside the metric.
    """

    tokens: list[str] = []
    for raw in WORD_RE.findall(text):
        token = raw.lower()
        if "'" in token:
            continue
        if len(token) < 3 or token in STRICT_EXCLUDED_WORDS:
            continue
        tokens.append(token)
    return tokens


def strict_content_set(text: str) -> set[str]:
    """Return unique strict lexical tokens for binary-relevance metrics."""

    return set(strict_content_tokens(text))


def strict_content_overlap_metrics(
    generated: Sequence[str], targets: Sequence[str]
) -> dict[str, object]:
    """Return macro exact-token overlap under ``core_lexical_v1``.

    Counts are multiset-aware, matching the project's historical generated-text
    F1 convention while changing only the lexical relevance definition.
    """

    if len(generated) != len(targets):
        raise ValueError("generated and targets must have equal length")
    per_sample: list[dict[str, object]] = []
    for generated_text, target_text in zip(generated, targets):
        generated_tokens = strict_content_tokens(generated_text)
        target_tokens = strict_content_tokens(target_text)
        generated_counts = Counter(generated_tokens)
        target_counts = Counter(target_tokens)
        overlap = generated_counts & target_counts
        overlap_count = sum(overlap.values())
        precision = overlap_count / max(1, len(generated_tokens))
        recall = overlap_count / max(1, len(target_tokens))
        f1 = (
            0.0
            if precision + recall == 0.0
            else 2.0 * precision * recall / (precision + recall)
        )
        union_count = sum((generated_counts | target_counts).values())
        per_sample.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "jaccard": overlap_count / max(1, union_count),
                "target_words": target_tokens,
                "generated_words": generated_tokens,
                "overlap_counts": dict(sorted(overlap.items())),
            }
        )

    def mean(key: str) -> float:
        return (
            sum(float(row[key]) for row in per_sample) / len(per_sample)
            if per_sample
            else 0.0
        )

    return {
        "version": STRICT_CONTENT_VERSION,
        "f1": mean("f1"),
        "precision": mean("precision"),
        "recall": mean("recall"),
        "jaccard": mean("jaccard"),
        "per_sample": per_sample,
    }
