"""Pure saved-text diagnostics; no fitting, generation or pinned-score changes.

WER/BLEU1 retain the project's ASCII-letter/apostrophe word tokenizer. Headline
ROUGE1 retains frozen_text_metrics' lower-alphanumeric tokenizer; the common
word-token companion equals historical all-word macro F1. All similarities use
paired-row multiset clipping before pooling. These are literal overlap scores,
not factuality judgements or independent evidence of semantic correctness.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Mapping, Sequence

from .strict_content_words import WORD_RE
from .content_words_relational_v2 import CONTENT_WORD_VERSION, content_tokens
from .generation_diagnostics import edit_counts
from .t5_collapse import raw_and_normalized_sentence_concentration, sentence_concentration


VERSION = 'saved_text_failure_metrics_v1_20261203'
CONTROL_ORDER = ('matched', 'circular', 'shuffled', 'duration_matched', 'absent',
                 'mean_prediction', 'frequency_prior')
NUMERIC_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+")
ROUGE_RE = re.compile(r'[a-z0-9]+')
SPECIAL_RE = re.compile(r'</?s>|<pad>|<eos>|<bos>|<unk>|<\|endoftext\|>|<\|eot_id\|>|<\|end\|>|\[(?:EOS|BOS|PAD|UNK)\]', re.I)
SOURCES = {
    'WER': {'title': 'NIST ASR Metrics', 'url': 'https://trec.nist.gov/pubs/trec9/sdrt9_slides/tsld017.htm'},
    'BLEU': {'title': 'Papineni et al. (2002), BLEU', 'url': 'https://aclanthology.org/P02-1040/'},
    'ROUGE': {'title': 'Lin (2004), ROUGE', 'url': 'https://aclanthology.org/W04-1013/'},
}
DEFINITIONS = {
    'word_tokenizer': "lowercase [A-Za-z]+(?:'[A-Za-z]+)?; ASCII letters, ASCII-apostrophe contractions retained; digits omitted; no stemming",
    'numeric_companion_tokenizer': "lowercase ASCII-letter/apostrophe words OR digit runs; punctuation separates decimal/thousands groups; no numeric-value equivalence",
    'rouge1_tokenizer': 'legacy frozen_text_metrics: lowercase [a-z0-9]+; contractions split and digits retained; no stemming',
    'rouge1_common_tokenizer': 'same as project word_tokenizer; macro F1 equals all_word_macro_f1',
    'WER': 'sum(S+D+I)/sum(reference tokens); edit-distance ties prefer substitution, deletion, insertion, matching generation_diagnostics.edit_counts',
    'WER_macro': 'mean per-row WER over nonempty-token references only; empty-reference insertions still count in corpus numerator; all-zero-reference corpus is undefined(None)',
    'ROUGE1': 'one reference per row; clipped unigram overlap; per-row P/R/F1 then row macro mean; empty denominator yields0, including both-empty overlap',
    'BLEU1': 'single-reference, unsmoothed corpus BLEU with unigram weight1; sum paired-row clipped counts / total generated tokens, times one corpus brevity penalty',
    'BLEU1_BP': '0 for empty generated corpus; otherwise exp(min(0,1-reference_length/generated_length)); sentence mean reported separately',
    'within_repetition': 'mechanical token/phrase recurrence, not a grammaticality verdict; duplicate article occurrences may be legitimate',
    'across_phrase_repetition': 'n-grams ranked by number of distinct output rows, then occurrences, then lexical order; top-k coverage is union of rows, not sum of overlapping shares',
    'unsupported_lexical_tokens': 'generated tokens exceeding same-row reference multiplicity; lexical nonmatch is not proof of factual hallucination; synonyms receive no exact-token credit',
    'copy_and_order': 'exact normalized token sequence, reference-contiguous full-output copy, and exact bags with different order are distinct diagnostics',
    'EOS': 'only literal marker strings/formatting observable in saved text; actual EOS events or truncation are unavailable without token traces',
    'content_version': CONTENT_WORD_VERSION,
    'directions': {'WER_gain': 'control_minus_matched; positive is better matched',
                   'overlap_uplift': 'matched_minus_control; positive is better matched'},
}


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def numeric_words(text: str) -> list[str]:
    return NUMERIC_RE.findall(text.lower())


def rouge_words(text: str) -> list[str]:
    return ROUGE_RE.findall(text.lower())


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.


def _quantile(values, fraction):
    values = sorted(values)
    if not values:
        return 0.
    position = fraction * (len(values) - 1)
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def _overlap(generated, reference):
    overlap = Counter(generated) & Counter(reference)
    hit = sum(overlap.values())
    precision, recall = hit / max(1, len(generated)), hit / max(1, len(reference))
    return {'overlap': hit, 'overlap_counts': dict(sorted(overlap.items())),
            'precision': precision, 'recall': recall,
            'f1': 2 * hit / max(1, len(generated) + len(reference)),
            'generated_tokens': len(generated), 'reference_tokens': len(reference)}


def _bleu1(hit, generated_length, reference_length):
    precision = hit / generated_length if generated_length else 0.
    penalty = math.exp(min(0., 1 - reference_length / generated_length)) if generated_length else 0.
    return {'score': precision * penalty, 'modified_precision': precision, 'brevity_penalty': penalty,
            'length_ratio': generated_length / reference_length if reference_length else None}


def _ngrams(tokens, size):
    return Counter(tuple(tokens[index:index + size]) for index in range(max(0, len(tokens) - size + 1)))


def within_repetition(tokens):
    """Token runs and adjacent tandem phrase loops with explicit units/counts."""
    counts = Counter(tokens)
    adjacent = sum(tokens[index] == tokens[index - 1] for index in range(1, len(tokens)))
    max_run, run = 0, 0
    previous = None
    for token in tokens:
        run = run + 1 if token == previous else 1
        max_run = max(max_run, run)
        previous = token
    duplicates = {str(size): sum(value - 1 for value in _ngrams(tokens, size).values() if value > 1)
                  for size in range(2, 6)}
    loops = []
    for size in range(1, 6):
        for start in range(max(0, len(tokens) - 2 * size + 1)):
            unit = tuple(tokens[start:start + size])
            if tuple(tokens[start + size:start + 2 * size]) != unit:
                continue
            # Only start of a run of this exact unit; no repeated interior copy.
            if start >= size and tuple(tokens[start - size:start]) == unit:
                continue
            copies = 2
            while tuple(tokens[start + copies * size:start + (copies + 1) * size]) == unit:
                copies += 1
            loops.append({'start_word': start, 'unit_words': list(unit), 'unit_length': size,
                          'copies': copies, 'span_words': copies * size})
    loops.sort(key=lambda value: (-value['span_words'], value['unit_length'], value['start_word']))
    return {'adjacent_word_repeat_pairs': adjacent, 'max_identical_word_run': max_run,
            'duplicate_word_tokens': len(tokens) - len(counts),
            'duplicate_word_fraction': (len(tokens) - len(counts)) / max(1, len(tokens)),
            'duplicate_ngram_occurrences': duplicates,
            'adjacent_phrase_loop': any(value['unit_length'] >= 2 and len(set(value['unit_words'])) >= 2 for value in loops),
            'adjacent_ngram_loop_2plus': any(value['unit_length'] >= 2 for value in loops),
            'max_tandem_copies': max((value['copies'] for value in loops), default=1 if tokens else 0),
            'tandem_loops': loops}


def row_metrics(hypothesis: str, reference: str, *, row_index=0):
    generated, target = words(hypothesis), words(reference)
    common = _overlap(generated, target)
    lexical = _overlap(content_tokens(hypothesis), content_tokens(reference))
    # Preserve the versioned content scorer's precise P/R->F1 arithmetic.
    p, r = lexical['precision'], lexical['recall']
    lexical['f1'] = 2 * p * r / (p + r) if p + r else 0.
    rouge = _overlap(rouge_words(hypothesis), rouge_words(reference))
    distance, substitutions, deletions, insertions = edit_counts(target, generated)
    num_g, num_r = numeric_words(hypothesis), numeric_words(reference)
    num_distance, num_s, num_d, num_i = edit_counts(num_r, num_g)
    normalized_exact = generated == target
    same_bag = Counter(generated) == Counter(target)
    contiguous = bool(generated) and any(target[start:start + len(generated)] == generated
                                            for start in range(max(0, len(target) - len(generated) + 1)))
    markers = SPECIAL_RE.findall(hypothesis)
    return {'row_index': row_index, 'hypothesis': hypothesis, 'reference': reference,
            'generated_words': generated, 'reference_words': target,
            'all_word': common, 'content_v2': lexical, 'rouge1': rouge,
            'wer': {'edits': distance, 'substitutions': substitutions, 'deletions': deletions,
                    'insertions': insertions, 'correct': len(target) - substitutions - deletions,
                    'reference_tokens': len(target), 'generated_tokens': len(generated),
                    'row_wer': distance / len(target) if target else None},
            'wer_numeric': {'edits': num_distance, 'substitutions': num_s, 'deletions': num_d,
                            'insertions': num_i, 'correct': len(num_r) - num_s - num_d,
                            'reference_tokens': len(num_r), 'generated_tokens': len(num_g),
                            'row_wer': num_distance / len(num_r) if num_r else None},
            'bleu1': _bleu1(common['overlap'], len(generated), len(target)),
            'within_repetition': within_repetition(generated),
            'raw_empty': not hypothesis.strip(), 'token_empty': not generated,
            'token_exact_match': normalized_exact,
            'nonempty_exact_match': bool(generated) and normalized_exact,
            'bag_exact_but_word_order_different': bool(generated) and same_bag and not normalized_exact,
            'full_output_is_reference_contiguous_span': contiguous,
            'all_word_hit_without_content_hit': common['overlap'] > 0 and lexical['overlap'] == 0,
            'no_all_word_hit_nonempty_output': bool(generated) and common['overlap'] == 0,
            'no_content_hit_nonempty_output': bool(generated) and lexical['overlap'] == 0,
            'reference_unmatched_word_tokens': len(generated) - common['overlap'],
            'reference_unmatched_content_tokens': lexical['generated_tokens'] - lexical['overlap'],
            'textual_special_markers': markers, 'replacement_character': '\ufffd' in hypothesis,
            'missing_terminal_sentence_punctuation': bool(hypothesis.strip()) and hypothesis.rstrip()[-1] not in '.!?'}


def _wer_summary(rows, name):
    values = [row[name] for row in rows]
    totals = {key: sum(value[key] for value in values) for key in
              ['edits', 'substitutions', 'deletions', 'insertions', 'correct', 'reference_tokens', 'generated_tokens']}
    valid = [value['row_wer'] for value in values if value['row_wer'] is not None]
    n = totals['reference_tokens']
    return {**totals, 'corpus': totals['edits'] / n if n else None,
            'macro': _mean(valid) if valid else None, 'macro_rows': len(valid),
            'macro_excluded_empty_reference_rows': len(values) - len(valid),
            'substitution_rate': totals['substitutions'] / n if n else None,
            'deletion_rate': totals['deletions'] / n if n else None,
            'insertion_rate': totals['insertions'] / n if n else None,
            'empty_reference_insertion_tokens': sum(value['insertions'] for value in values if not value['reference_tokens'])}


def _overlap_summary(rows, name):
    fields = [row[name] for row in rows]
    generated = sum(value['generated_tokens'] for value in fields)
    reference = sum(value['reference_tokens'] for value in fields)
    overlap = sum(value['overlap'] for value in fields)
    return {'macro_precision': _mean(value['precision'] for value in fields),
            'macro_recall': _mean(value['recall'] for value in fields),
            'macro_f1': _mean(value['f1'] for value in fields),
            'micro_precision': overlap / max(1, generated), 'micro_recall': overlap / max(1, reference),
            'micro_f1': 2 * overlap / max(1, generated + reference),
            'correct_token_count': overlap, 'generated_token_count': generated,
            'reference_token_count': reference, 'hit_rows': sum(value['overlap'] > 0 for value in fields)}


def _word_table(rows):
    generated, reference, correct = Counter(), Counter(), Counter()
    generated_rows, reference_rows, correct_rows = Counter(), Counter(), Counter()
    for row in rows:
        g, r = Counter(row['generated_words']), Counter(row['reference_words'])
        c = g & r
        generated.update(g); reference.update(r); correct.update(c)
        generated_rows.update(g.keys()); reference_rows.update(r.keys()); correct_rows.update(c.keys())
    return {word: {'generated_tokens': generated[word], 'generated_rows': generated_rows[word],
                   'reference_tokens': reference[word], 'reference_rows': reference_rows[word],
                   'correct_tokens': correct[word], 'correct_rows': correct_rows[word],
                   'content_v2': bool(content_tokens(word))}
            for word in sorted(set(generated) | set(reference))}


def _across_phrases(rows, size, top_k):
    occurrences, reference_occurrences, correct, correct_rows = Counter(), Counter(), Counter(), Counter()
    documents, reference_documents = defaultdict(set), defaultdict(set)
    for index, row in enumerate(rows):
        g, r = _ngrams(row['generated_words'], size), _ngrams(row['reference_words'], size)
        occurrences.update(g); reference_occurrences.update(r)
        overlap = g & r
        correct.update(overlap); correct_rows.update(overlap.keys())
        for phrase in g:
            documents[phrase].add(index)
        for phrase in r:
            reference_documents[phrase].add(index)
    ranked = sorted(occurrences, key=lambda value: (-len(documents[value]), -occurrences[value], value))
    shared_rows = set().union(*(value for value in documents.values() if len(value) > 1)) if documents else set()
    def union_share(count):
        selected = [documents[value] for value in ranked[:count]]
        return len(set().union(*selected)) / max(1, len(rows)) if selected else 0.
    return {'ngram_words': size, 'distinct_types': len(occurrences), 'total_occurrences': sum(occurrences.values()),
            'types_shared_across_outputs': sum(len(value) > 1 for value in documents.values()),
            'rows_containing_shared_phrase': len(shared_rows), 'shared_phrase_row_fraction': len(shared_rows) / max(1, len(rows)),
            'top1_row_share': union_share(1), 'top5_union_row_share': union_share(5), 'top10_union_row_share': union_share(10),
            'most_common': [{'phrase': ' '.join(phrase), 'occurrences': occurrences[phrase],
                             'output_rows': len(documents[phrase]), 'output_row_indices': sorted(documents[phrase]),
                             'reference_occurrences': reference_occurrences[phrase],
                             'reference_rows_anywhere': len(reference_documents[phrase]),
                             'correct_same_row_occurrences': correct[phrase], 'correct_same_row_rows': correct_rows[phrase],
                             'contains_content_v2': any(content_tokens(word) for word in phrase)}
                            for phrase in ranked[:top_k]]}


def score_condition(hypotheses: Sequence[str], references: Sequence[str], *, top_k=10):
    """One frozen condition, returning aggregates plus aligned per-row evidence."""
    hypotheses, references = list(hypotheses), list(references)
    if len(hypotheses) != len(references) or any(not isinstance(text, str) for text in hypotheses + references):
        raise ValueError('Aligned, equally sized string hypotheses and references required')
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError('top_k must be a positive integer')
    rows = [row_metrics(g, r, row_index=index) for index, (g, r) in enumerate(zip(hypotheses, references))]
    all_word, content, rouge = (_overlap_summary(rows, name) for name in ['all_word', 'content_v2', 'rouge1'])
    bleu = _bleu1(all_word['correct_token_count'], all_word['generated_token_count'], all_word['reference_token_count'])
    # Match frozen_text_metrics.aggregate's operation order, including its
    # floating-point representation, rather than multiplying predivided p1.
    bleu['score'] = bleu['brevity_penalty'] * all_word['correct_token_count'] / max(1, all_word['generated_token_count'])
    bleu.update(macro_sentence_score=_mean(row['bleu1']['score'] for row in rows),
                generated_length=all_word['generated_token_count'], reference_length=all_word['reference_token_count'],
                paired_row_clipped_matches=all_word['correct_token_count'], smoothing='none', ngram_order=1)
    table = _word_table(rows)
    correct_types = [word for word, value in table.items() if value['correct_tokens']]
    correct_content_types = [word for word in correct_types if table[word]['content_v2']]
    collapse = raw_and_normalized_sentence_concentration({'condition': hypotheses})['condition']
    collapse['word_token_normalized'] = sentence_concentration([' '.join(row['generated_words']) for row in rows])
    flags = ['raw_empty', 'token_empty', 'token_exact_match', 'nonempty_exact_match',
             'bag_exact_but_word_order_different', 'full_output_is_reference_contiguous_span',
             'all_word_hit_without_content_hit', 'no_all_word_hit_nonempty_output',
             'no_content_hit_nonempty_output', 'replacement_character', 'missing_terminal_sentence_punctuation']
    failure_counts = {key + '_rows': sum(bool(row[key]) for row in rows) for key in flags}
    failure_counts.update(reference_unmatched_word_tokens=sum(row['reference_unmatched_word_tokens'] for row in rows),
                          reference_unmatched_content_tokens=sum(row['reference_unmatched_content_tokens'] for row in rows))
    generated_lengths = [len(row['generated_words']) for row in rows]
    reference_lengths = [len(row['reference_words']) for row in rows]
    repetition = {'within': {
        'adjacent_word_repeat_rows': sum(row['within_repetition']['adjacent_word_repeat_pairs'] > 0 for row in rows),
        'adjacent_word_repeat_pairs': sum(row['within_repetition']['adjacent_word_repeat_pairs'] for row in rows),
        'duplicate_word_rows': sum(row['within_repetition']['duplicate_word_tokens'] > 0 for row in rows),
        'duplicate_word_tokens': sum(row['within_repetition']['duplicate_word_tokens'] for row in rows),
        'mean_duplicate_word_fraction': _mean(row['within_repetition']['duplicate_word_fraction'] for row in rows),
        'adjacent_phrase_loop_rows': sum(row['within_repetition']['adjacent_phrase_loop'] for row in rows),
        'adjacent_ngram_loop_2plus_rows': sum(row['within_repetition']['adjacent_ngram_loop_2plus'] for row in rows),
        'duplicate_ngram_occurrences': {str(n): sum(row['within_repetition']['duplicate_ngram_occurrences'][str(n)] for row in rows) for n in range(2, 6)},
        'largest_tandem_examples': [{'row_index': row['row_index'], 'hypothesis': row['hypothesis'],
                                    'loops': row['within_repetition']['tandem_loops']}
                                   for row in sorted(rows, key=lambda value: (-max((loop['span_words'] for loop in value['within_repetition']['tandem_loops']), default=0), value['row_index']))[:top_k]
                                   if row['within_repetition']['tandem_loops']]},
        'across': {str(n): _across_phrases(rows, n, top_k) for n in range(2, 6)}}
    markers = Counter(marker.lower() for row in rows for marker in row['textual_special_markers'])
    return {'version': VERSION, 'rows': len(rows), 'wer': _wer_summary(rows, 'wer'),
            'wer_numeric': _wer_summary(rows, 'wer_numeric'), 'rouge1': rouge, 'rouge1_common': all_word,
            'bleu1': bleu, 'lexical': {'content_version': CONTENT_WORD_VERSION,
                'all_word': all_word, 'content_v2': content,
                'correct_word_types': len(correct_types), 'correct_content_types': len(correct_content_types),
                'correct_word_inventory': {word: table[word]['correct_tokens'] for word in correct_types},
                'correct_content_inventory': {word: table[word]['correct_tokens'] for word in correct_content_types},
                'generated_word_types': sum(value['generated_tokens'] > 0 for value in table.values()),
                'generated_content_types': sum(value['generated_tokens'] > 0 and value['content_v2'] for value in table.values()),
                'word_table': table},
            'collapse': collapse, 'repetition': repetition, 'failure_counts': failure_counts,
            'length': {'generated_words': sum(generated_lengths), 'reference_words': sum(reference_lengths),
                       'corpus_ratio': sum(generated_lengths) / sum(reference_lengths) if sum(reference_lengths) else None,
                       'generated_mean': _mean(generated_lengths), 'reference_mean': _mean(reference_lengths),
                       'generated_median': _quantile(generated_lengths, .5), 'generated_p90': _quantile(generated_lengths, .9),
                       'generated_max': max(generated_lengths, default=0),
                       'shorter_than_reference_rows': sum(g < r for g, r in zip(generated_lengths, reference_lengths)),
                       'at_most_half_reference_rows': sum(r > 0 and g <= .5 * r for g, r in zip(generated_lengths, reference_lengths)),
                       'longer_than_reference_rows': sum(g > r for g, r in zip(generated_lengths, reference_lengths))},
            'artifacts': {'textual_special_marker_rows': sum(bool(row['textual_special_markers']) for row in rows),
                          'textual_special_marker_counts': dict(sorted(markers.items())),
                          'actual_decoder_EOS_or_truncation_available': False},
            'per_row': rows}


def summary_values(condition):
    return {'wer_corpus': condition['wer']['corpus'], 'wer_macro': condition['wer']['macro'],
            'wer_numeric_corpus': condition['wer_numeric']['corpus'],
            'rouge1_macro_precision': condition['rouge1']['macro_precision'],
            'rouge1_macro_recall': condition['rouge1']['macro_recall'], 'rouge1_macro_f1': condition['rouge1']['macro_f1'],
            'rouge1_common_macro_f1': condition['rouge1_common']['macro_f1'],
            'bleu1_corpus': condition['bleu1']['score'], 'bleu1_macro_sentence': condition['bleu1']['macro_sentence_score'],
            'bleu1_no_BP_precision': condition['bleu1']['modified_precision'], 'bleu1_BP': condition['bleu1']['brevity_penalty'],
            'length_ratio': condition['bleu1']['length_ratio'],
            'content_v2_f1': condition['lexical']['content_v2']['macro_f1'],
            'all_word_f1': condition['lexical']['all_word']['macro_f1']}


def _uplifts(matched, control):
    result = {}
    for key, value in matched.items():
        other = control[key]
        result[key] = None if value is None or other is None else (other - value if key.startswith('wer_') else value - other)
    return result


def compare_outputs(outputs: Mapping[str, Sequence[str]], references: Sequence[str], *, groups=None, top_k=10):
    """Score all saved controls with explicit gain direction and recording slices."""
    if not isinstance(outputs, Mapping) or set(CONTROL_ORDER) - set(outputs):
        raise ValueError('All original seven conditions, including matched/shuffled/frequency_prior, are required')
    references = list(references)
    materialized = {key: list(value) for key, value in outputs.items()}
    order = [*CONTROL_ORDER, *sorted(set(outputs) - set(CONTROL_ORDER))]
    conditions = {key: score_condition(materialized[key], references, top_k=top_k) for key in order}
    summaries = {key: summary_values(value) for key, value in conditions.items()}
    uplifts = {key: _uplifts(summaries['matched'], value) for key, value in summaries.items() if key != 'matched'}
    result = {'version': VERSION, 'definitions': DEFINITIONS, 'sources': SOURCES,
              'rows': len(references), 'conditions': conditions, 'summary': summaries,
              'uplifts_vs_each_control': uplifts,
              'matched_shuffled': {'matched': summaries['matched'], 'shuffled': summaries['shuffled'],
                                   'uplift': uplifts['shuffled']}, 'per_group': {}}
    if groups is not None:
        groups = list(groups)
        if len(groups) != len(references) or any(not isinstance(group, str) for group in groups):
            raise ValueError('Aligned string recording groups required')
        for group in sorted(set(groups)):
            indices = [index for index, value in enumerate(groups) if value == group]
            selected = {key: [value[index] for index in indices] for key, value in materialized.items()}
            part = compare_outputs(selected, [references[index] for index in indices], top_k=top_k)
            part['original_row_indices'] = indices
            result['per_group'][group] = part
    return result
