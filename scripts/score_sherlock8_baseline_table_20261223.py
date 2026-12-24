"""Complete lexical and BERTScore metrics for two saved Sherlock 8 baselines."""

import math
import os
from pathlib import Path

import torch
from bert_score import BERTScorer

from admit_glance_sherlock_proof_20261217 import read, sha, write
from brainncm.ncm_t5_failure_metrics_20261203 import score_condition, summary_values
from score_final_varsity_01_sherlock8_bertscore_20261221 import CONTROLS, REVISION, ROOT, WEIGHT, inputs


CASES = {
    'brainmosaic_11k': 'glance_sherlock8_test_20261218/BrainMOSAIC',
    't5_ar_66k_epoch23': 't5_ar66_e23_sherlock8_shortspans_20261216',
}
METRICS = ('content_v2_f1', 'all_word_f1', 'wer_corpus', 'rouge1_macro_f1', 'bleu1_corpus')


def main():
    job = os.environ['SLURM_JOB_ID']
    os.umask(0o077)
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    reference, refs, _ = inputs()
    status = ROOT / 'campaign-status'
    expected_score = read(status / 'final_varsity_01_sherlock8_bertscore_20261221/aggregate.json')
    snapshot = Path.home() / '.cache/huggingface/hub/models--roberta-large/snapshots' / REVISION
    assert (snapshot / 'model.safetensors').resolve(strict=True).name == WEIGHT
    scorer = BERTScorer(model_type=str(snapshot), num_layers=17, idf=False, lang='en',
                        rescale_with_baseline=False, device='cpu', batch_size=32, nthreads=4)
    scorer._model.requires_grad_(False)
    assert scorer.hash == expected_score['scorer_hash']
    results = {}
    for name, relative in CASES.items():
        folder = status / relative
        panel_path = folder / 'private_panel.json'
        panel = read(panel_path)
        evidence = read(folder / 'aggregate.json')
        assert panel['targets'] == refs
        if name == 'brainmosaic_11k':
            assert panel['checkpoint'] == evidence['checkpoint'] == {'concept_epoch': 4, 'renderer_epoch': 2}
            assert panel['plan_sha256'] == evidence['plan_sha256']
        else:
            assert evidence['checkpoint']['epoch'] == 23 and panel['group'] == reference['group']
            assert evidence['protocol_sha256'] == '0c1ce1eea88c0e6a188a380a7f46d491bb9dbc7b9246a5194871209b58f4fa14'
        assert len(refs) == evidence.get('test_rows', evidence.get('rows')) == 1220
        assert reference['group'] == '0:6:Sherlock8:1'
        predictions = {control: panel['outputs'][control] for control in CONTROLS}
        unique = list(dict.fromkeys(pair for lines in predictions.values()
                                    for pair in zip(lines, refs, strict=True)))
        words = set(refs) | {line for lines in predictions.values() for line in lines}
        assert max(len(scorer._tokenizer.encode(line, truncation=False)) for line in words) <= (
            scorer._tokenizer.model_max_length)
        generated, gold = zip(*unique)
        with torch.inference_mode():
            _, _, values = scorer.score(list(generated), list(gold), batch_size=32)
        assert len(values) == len(unique) and torch.isfinite(values).all()
        cache = dict(zip(unique, values.double().tolist(), strict=True))
        scores = {}
        for control, lines in predictions.items():
            summary = summary_values(score_condition(lines, refs))
            lexical = {key: summary[key] for key in METRICS}
            for key, expected in zip(METRICS[:3], ('content_f1', 'all_word_f1', 'wer'), strict=True):
                assert math.isclose(lexical[key], evidence['metrics'][control][expected],
                                    rel_tol=0., abs_tol=1e-12)
            scores[control] = {**lexical, 'bertscore': math.fsum(
                cache[pair] for pair in zip(lines, refs, strict=True)) / len(refs)}
        gains = {control: {key: ((value - scores[control][key]) *
                                 (-1 if key == 'wer_corpus' else 1))
                           for key, value in scores['matched'].items()} for control in CONTROLS[1:]}
        results[name] = {'checkpoint': evidence['checkpoint'], 'panel_sha256': sha(panel_path),
                         'scores': scores, 'gains': gains}
        print(name, 'all six metrics verified', flush=True)
    write(status / 'sherlock8_baseline_table_20261223/aggregate.json', {
        'status': 'COMPLETED_SHERLOCK8_BASELINE_TABLE', 'job_id': job, 'rows': len(refs),
        'new_generations': 0, 'external_requests': 0, 'scorer_hash': scorer.hash, 'results': results,
    })


if __name__ == '__main__':
    main()
