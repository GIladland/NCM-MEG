"""Score the frozen 66k Sherlock 8 generations on ARC and publish aggregate BERTScore."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from brainncm.content_words_relational_v2 import content_overlap_metrics

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'campaign-status/66k_late_guidance_sh8_sharded_20261217'
SHARDS = ((0, 312), (312, 616), (616, 920), (920, 1220))
REVISION = '722cf37b1afa9454edce342e7895e588b6ff1d59'
WEIGHT = '047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38'
CONTROLS = ('matched', 'duration_matched', 'shuffled')


def verified(path, sha256):
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != sha256:
        raise ValueError(f'Archive identity changed: {path.name}')
    return json.loads(value)


def inputs():
    evidence = verified(ARCHIVE / 'aggregate.json', '762ffd83845be241a0646e014d979229870991681a79d359c6fd2ac1355751b2')
    lock = verified(ROOT / 'experiment-plans/t5_ar66_e23_sherlock8_shortspans_20261216.json',
                    '0c1ce1eea88c0e6a188a380a7f46d491bb9dbc7b9246a5194871209b58f4fa14')
    archived = verified(ROOT / 'campaign-status/scaling_shortspan_holdout_20261215_decode/private_panel.json',
                        lock['66k_panel_sha256'])
    ids = [i for i, value in enumerate(archived['groups']) if value == evidence['group']]
    refs = [archived['targets'][i] for i in ids]
    inverse = {i: j for j, i in enumerate(ids)}
    maps = {name: [inverse[archived['maps'][name][i]] for i in ids]
            for name in ('circular', 'shuffled', 'duration_matched')}
    signature = hashlib.sha256(json.dumps([refs, maps], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    guided = []
    for shard_number, (lo, hi) in enumerate(SHARDS):
        shard = json.loads((ARCHIVE / f'shard{shard_number}/private_predictions.json').read_text())
        if (shard['array_job'], shard['checkpoint'], shard['range'], shard['panel_signature'], len(shard['guided'])) != (
                evidence['job_id'], evidence['checkpoint'], [lo, hi], signature, hi - lo):
            raise ValueError('Unexpected guided archive identity')
        guided.extend(shard['guided'])
    if len(guided) != len(refs) or len(refs) != 1220:
        raise ValueError('Unexpected Sherlock 8 panel size')
    sets = {}
    for mode, predictions in (('native', [archived['outputs']['matched'][i] for i in ids]), ('late_ramp', guided)):
        sets[mode] = {'matched': predictions, **{
            control: [predictions[i] for i in maps[control]] for control in CONTROLS if control != 'matched'}}
        for control, generation in sets[mode].items():
            expected = evidence[mode][control]['content_f1']
            actual = content_overlap_metrics(generation, refs)['f1']
            if not math.isclose(expected, actual, abs_tol=1e-14, rel_tol=0):
                raise ValueError(f'Frozen lexical replay failed for {mode}/{control}')
    return evidence, refs, sets


def score(output):
    import numpy as np
    import torch
    from bert_score import BERTScorer

    if not os.environ.get('SLURM_JOB_ID', '').isdecimal():
        raise ValueError('Use allocated ARC compute')
    os.umask(0o077)
    evidence, refs, sets = inputs()
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    snapshot = Path.home() / '.cache/huggingface/hub/models--roberta-large/snapshots' / REVISION
    if (snapshot / 'model.safetensors').resolve(strict=True).name != WEIGHT:
        raise ValueError('Unexpected RoBERTa weights')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scorer = BERTScorer(model_type=str(snapshot), num_layers=17, idf=False, lang='en',
                        rescale_with_baseline=False, device=device, batch_size=32, nthreads=4)
    scorer._model.requires_grad_(False)
    pairs = list(dict.fromkeys(
        (generation, reference) for conditions in sets.values()
        for predictions in conditions.values() for generation, reference in zip(predictions, refs, strict=True)
    ))
    maximum = max(len(scorer._tokenizer.encode(text, truncation=False)) for text in
                  set(refs) | {p for conditions in sets.values() for seq in conditions.values() for p in seq})
    if maximum > scorer._tokenizer.model_max_length:
        raise ValueError('A frozen string exceeds the scorer sequence limit')
    print(f'Frozen archive matched, scoring {len(pairs)} distinct pairs on {device}', flush=True)
    predictions, references = zip(*pairs, strict=True)
    with torch.inference_mode():
        _, _, values = scorer.score(list(predictions), list(references), batch_size=32)
    values = values.detach().cpu().numpy().astype(np.float64)
    if len(values) != len(pairs) or not np.isfinite(values).all():
        raise ValueError('Incomplete BERTScore values')
    lookup = dict(zip(pairs, values, strict=True))
    scores = {mode: {condition: float(np.mean([lookup[pair] for pair in zip(seq, refs, strict=True)]))
                     for condition, seq in conditions.items()} for mode, conditions in sets.items()}
    lifts = {mode: {condition: summary['matched'] - summary[condition] for condition in CONTROLS[1:]}
             for mode, summary in scores.items()}
    result = {'status': 'COMPLETED_FROZEN_SHERLOCK8_BERTSCORE', 'job_id': os.environ['SLURM_JOB_ID'],
              'checkpoint': evidence['checkpoint'], 'rows': len(refs), 'panel': 'Sherlock 8 retrospective',
              'metric': 'Mean raw BERTScore F1, RoBERTa-large layer 17, no IDF or baseline rescaling',
              'revision': REVISION, 'scorer_hash': scorer.hash, 'scores': scores, 'matched_minus_control': lifts,
              'late_ramp_minus_native_matched': scores['late_ramp']['matched'] - scores['native']['matched'],
              'change_in_duration_matched_uplift': lifts['late_ramp']['duration_matched'] - lifts['native']['duration_matched'],
              'maximum_tokens': maximum, 'new_generations': 0, 'external_requests': 0}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    score(parser.parse_args().output)
