"""Score the three already-decoded Sherlock 8 short-span panels on ARC."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

from brainncm.ncm_t5_failure_metrics_20261203 import (
    CONTROL_ORDER, VERSION, rouge_words, score_condition, summary_values, words,
)

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / 'campaign-status'
OUT = STATUS / 'sherlock8_shortspan_lexical_20261216'
GROUP = '0:6:Sherlock8:1'
NCM = STATUS / 'scaling_shortspan_holdout_20261215_decode'
T5 = STATUS / 'autoregressive_t5_sh8_shortspans_20261215'
AR = STATUS / 't5_ar66_e23_sherlock8_shortspans_20261216'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ngrams(tokens, n):
    return Counter(zip(*(tokens[i:] for i in range(n))))


def lcs_length(left, right):
    last = [0] * (len(right) + 1)
    for token in left:
        row = [0]
        for j, other in enumerate(right):
            row.append(last[j] + 1 if token == other else max(last[j + 1], row[-1]))
        last = row
    return last[-1]


def other_overlap(predictions, references, brevity):
    rouge2 = rouge_l = 0.
    clipped = [0] * 4
    totals = [0] * 4
    for output, ref in zip(predictions, references):
        g, r = rouge_words(output), rouge_words(ref)
        g2, r2 = ngrams(g, 2), ngrams(r, 2)
        rouge2 += 2 * sum((g2 & r2).values()) / max(1, sum(g2.values()) + sum(r2.values()))
        rouge_l += 2 * lcs_length(g, r) / max(1, len(g) + len(r))
        g, r = words(output), words(ref)
        for i in range(4):
            g_n, r_n = ngrams(g, i + 1), ngrams(r, i + 1)
            clipped[i] += sum((g_n & r_n).values())
            totals[i] += sum(g_n.values())
    precision = [hit / max(1, n) for hit, n in zip(clipped, totals)]

    def bleu(order):
        selected = precision[:order]
        return brevity * math.exp(sum(math.log(value) for value in selected) / order) if all(selected) else 0.

    return {
        'rouge2_macro_f1': rouge2 / len(references),
        'rougeL_macro_f1': rouge_l / len(references),
        'bleu2_corpus': bleu(2),
        'bleu3_corpus': bleu(3),
        'bleu4_corpus': bleu(4),
    }


def main():
    assert ROOT == Path('/data/engs-pnpl/glandau/BrainNCM') and os.environ.get('SLURM_JOB_ID')
    os.umask(0o077)
    paths = {name: folder / 'private_panel.json' for name, folder in
             [('66k T5 AR e23', AR), ('66k NCM e28', NCM), ('Earlier T5 e34', T5)]}
    panels = {name: read(path) for name, path in paths.items()}
    ncm = panels['66k NCM e28']
    ids = [i for i, g in enumerate(ncm['groups']) if g == GROUP]
    index = {row: i for i, row in enumerate(ids)}
    maps = {key: [index[ncm['maps'][key][row]] for row in ids]
            for key in ('circular', 'shuffled', 'duration_matched')}
    refs = [ncm['targets'][row] for row in ids]
    assert len(refs) == 1220
    ncm_outputs = {key: [values[row] for row in ids] for key, values in ncm['outputs'].items()}
    for name, panel in panels.items():
        if name != '66k NCM e28':
            assert panel['group'] == GROUP and panel['targets'] == refs and panel['control_maps'] == maps
    outputs = {name: (ncm_outputs if name == '66k NCM e28' else panel['outputs'])
               for name, panel in panels.items()}
    ar = read(AR / 'aggregate.json')
    old = read(T5 / 'aggregate.json')
    ncm_receipt = read(NCM / 'aggregate.json')
    assert (ar['status'], ar['checkpoint']['epoch'], ar['rows']) == ('COMPLETED_T5_AR66_E23_SH8_SHORTSPANS', 23, 1220)
    assert (old['status'], old['checkpoint']['epoch'], old['rows']) == ('COMPLETED_T5_SH8_SHORTSPANS', 34, 1220)
    assert ncm_receipt['checkpoint']['epoch'] == 28 and ncm_receipt['scopes'][GROUP]['rows'] == 1220
    baseline = {'66k T5 AR e23': ar['metrics'], '66k NCM e28': ncm_receipt['scopes'][GROUP]['metrics'],
                'Earlier T5 e34': old['metrics']}

    summaries = {}
    for name, output in outputs.items():
        assert set(output) == set(CONTROL_ORDER)
        for c, donor in maps.items():
            assert output[c] == [output['matched'][i] for i in donor]
        scores = {}
        for condition, texts in output.items():
            detail = score_condition(texts, refs)
            value = summary_values(detail)
            value.update(other_overlap(texts, refs, detail['bleu1']['brevity_penalty']))
            value.update({
                'content_precision': detail['lexical']['content_v2']['macro_precision'],
                'content_recall': detail['lexical']['content_v2']['macro_recall'],
                'all_word_precision': detail['lexical']['all_word']['macro_precision'],
                'all_word_recall': detail['lexical']['all_word']['macro_recall'],
                'exact_rows': detail['failure_counts']['nonempty_exact_match_rows'],
                'content_hit_rows': detail['lexical']['content_v2']['hit_rows'],
                'substitution_rate': detail['wer']['substitution_rate'],
                'deletion_rate': detail['wer']['deletion_rate'],
                'insertion_rate': detail['wer']['insertion_rate'],
            })
            for metric, expected in [('content_v2_f1', 'content_f1'), ('all_word_f1', 'all_word_f1'),
                                     ('wer_corpus', 'wer'), ('content_hit_rows', 'content_hit_rows')]:
                assert math.isclose(value[metric], baseline[name][condition][expected], abs_tol=1e-12), (name, condition, metric)
            scores[condition] = value
        summaries[name] = scores
        print(f'{name}: all controls scored and original metrics reproduced', flush=True)

    OUT.mkdir(exist_ok=False, mode=0o700)
    result = {'status': 'COMPLETED_SHERLOCK8_SHORTSPAN_LEXICAL_SCORING',
              'job_id': os.environ['SLURM_JOB_ID'], 'rows': len(refs), 'group': GROUP,
              'paired_targets_and_controls': True, 'new_predictions': 0, 'optimizer_updates': 0,
              'scorer': VERSION, 'source_panel_sha256': {name: digest(path) for name, path in paths.items()},
              'rouge_additions': 'ROUGE-2 and ROUGE-L row macro F1, project ROUGE tokenizer, no stemming',
              'bleu_additions': 'Corpus BLEU-2/3/4 with uniform n-gram weights, project word tokenizer and no smoothing',
              'scores': summaries}
    (OUT / 'aggregate.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
