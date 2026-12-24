"""Score the completed 66k BrainMOSAIC model on the frozen Sherlock 8 panel."""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from brainncm.ncm_t5_failure_metrics_20261203 import score_condition, summary_values
from evaluate_final_varsity_01_test_route_levels import bind_test, prior
from prepare_brainmosaic_sherlock11k_20261218 import reconstruction_prompt
from prepare_brainmosaic_sherlock66k_20261223 import DEV_ROWS, MANIFEST_SHA, OUT, ROOT, SEED, SLOTS, checked_asset, frozen_file
from score_final_varsity_01_sherlock8_bertscore_20261221 import REVISION, WEIGHT
from train_brainmosaic_renderer_20261218 import adapter_parameters, load_renderer
from train_brainmosaic_sherlock11k_20261218 import ConceptModel, predict_units
from train_brainmosaic_sherlock66k_20261223 import RENDERER_PLAN, RENDERER_PLAN_SHA

DEST = OUT / 'sherlock8_20261224'
METRICS = ('content_v2_f1', 'all_word_f1', 'wer_corpus', 'rouge1_macro_f1', 'bleu1_corpus')


def selected_models():
    completion = prior.read(OUT / 'complete.json')
    fit = prior.read(OUT / 'fit/complete.json')
    renderer = prior.read(OUT / 'renderer_t5_small/complete.json')
    assert completion['status'] == 'COMPLETED_66K_CONCEPTS_AND_RENDERER'
    assert fit['status'] == 'COMPLETED_CONCEPT_TRAINING' and fit['epochs'] == 4
    assert renderer['status'] == 'COMPLETED_TRAIN_ONLY_SENTENCE_RENDERER' and renderer['epochs'] == 2
    for item in (completion, fit, renderer):
        assert item['baseline_manifest_sha256'] == MANIFEST_SHA and item['seed'] == SEED
        assert item['job_id'] == completion['job_id'] == '9753871'
        assert item['held_out_opened'] is False
    ranks = []
    for epoch in range(1, fit['epochs'] + 1):
        entry = prior.read(OUT / f'fit/epoch_{epoch:03d}.json')
        assert entry['development_rows'] == DEV_ROWS and entry['epoch'] == epoch
        values = entry['concept_metrics']
        score = values['matched']['concept_f1']
        ranks.append((score - values['duration']['concept_f1'], score, -epoch))
    epoch = fit['selected_epoch']
    assert epoch == -max(ranks)[-1] == 4
    concept = OUT / f'fit/epoch_{epoch:03d}.pt'
    assert prior.sha(concept) == prior.read(concept.with_suffix('.json'))['checkpoint_sha256']
    adapter = OUT / 'renderer_t5_small/adapter_epoch_002.pt'
    assert prior.sha(adapter) == prior.read(adapter.parent / 'epoch_002.json')['adapter_sha256']
    assert prior.sha(RENDERER_PLAN) == renderer['renderer_recipe_sha256'] == RENDERER_PLAN_SHA
    return completion, concept, adapter


@torch.inference_mode()
def generate():
    from brainmosaic_sherlock_chunks import LazySignals

    completion, concept_path, adapter_path = selected_models()
    _, _, _, spec, ids, refs, maps, _, _ = bind_test()
    asset, files = checked_asset()
    norm = prior.read(frozen_file(asset, files, 'train/signals.json'))
    for key in ('channel_means', 'channel_stds', 'sample_frequency', 'padded_samples'):
        assert spec[key] == norm[key]
    # The verified run receipts store torch.__version__ as TorchVersion.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(concept_path, map_location='cpu', weights_only=True)
    assert checkpoint['inventory_sha256'] == completion['inventory_sha256']
    inventory_path = OUT / 'training_units.unembedded.json'
    bank_path = OUT / 'minilm_concept_bank.pt'
    assert prior.sha(inventory_path) == completion['inventory_sha256']
    assert prior.sha(bank_path) == completion['concept_bank_sha256']
    units = prior.read(inventory_path)['ordered_units']
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    assert bank['inventory_sha256'] == completion['inventory_sha256']
    model = ConceptModel(SEED, SLOTS).eval()
    model.load_state_dict(checkpoint['models'], strict=True)
    with TemporaryDirectory(prefix='brainmosaic66k-sh8-') as tmp:
        signals = Path(tmp) / 'signals.json'
        signals.write_text(json.dumps(spec))
        reader = LazySignals(signals, max_cache_gb=0)
        predicted = []
        try:
            for start in range(0, len(ids), 16):
                batch = ids[start:start + 16]
                x = torch.as_tensor(np.stack([reader[i] for i in batch]), dtype=torch.float32)
                lengths = [reader.rows[i]['end_sample'] - reader.rows[i]['start_sample'] for i in batch]
                vectors, presence = model(x, lengths)
                predicted.extend(predict_units(vectors, presence, bank['vectors']))
                if start % 256 == 0:
                    print(f'BrainMOSAIC concepts {len(predicted)}/{len(ids)}', flush=True)
        finally:
            for handle in reader.files.values():
                handle.close()
    del model, bank
    prompts = [reconstruction_prompt([units[i] for i in row]) for row in predicted]
    tokenizer, renderer = load_renderer(prior.read(RENDERER_PLAN), torch.device('cpu'))
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        adapter = torch.load(adapter_path, map_location='cpu', weights_only=True)['adapter']
    parameters = adapter_parameters(renderer)
    assert adapter.keys() == parameters.keys()
    for name, value in adapter.items():
        parameters[name].copy_(value)
    renderer.eval()
    sentences = {}
    unique = list(dict.fromkeys(prompts))
    for start in range(0, len(unique), 16):
        batch = unique[start:start + 16]
        encoded = tokenizer(batch, padding=True, return_tensors='pt')
        generated = renderer.generate(**encoded, do_sample=False, num_beams=1, max_new_tokens=64)
        sentences.update(zip(batch, tokenizer.batch_decode(generated, skip_special_tokens=True), strict=True))
    matched = [sentences[prompt] for prompt in prompts]
    assert len(matched) == len(refs) == 1220
    outputs = {'matched': matched}
    for control in ('duration_matched', 'shuffled'):
        outputs[control] = [matched[i] for i in maps[control]]
    prior.write(DEST / 'predictions.private.json', {'outputs': outputs, 'rows': len(refs)})

    from bert_score import BERTScorer
    evidence = prior.read(ROOT / 'campaign-status/final_varsity_01_sherlock8_bertscore_20261221/aggregate.json')
    path = Path.home() / '.cache/huggingface/hub/models--roberta-large/snapshots' / REVISION
    assert (path / 'model.safetensors').resolve(strict=True).name == WEIGHT
    scorer = BERTScorer(model_type=str(path), num_layers=17, idf=False, lang='en',
                        rescale_with_baseline=False, device='cpu', batch_size=32, nthreads=4)
    assert scorer.hash == evidence['scorer_hash']
    pairs = list(dict.fromkeys(pair for values in outputs.values() for pair in zip(values, refs, strict=True)))
    lines, gold = zip(*pairs)
    _, _, values = scorer.score(list(lines), list(gold), batch_size=32)
    assert len(values) == len(pairs) and torch.isfinite(values).all()
    lookup = dict(zip(pairs, values.double().tolist(), strict=True))
    scores = {}
    for condition, predictions in outputs.items():
        lexical = summary_values(score_condition(predictions, refs))
        scores[condition] = {**{metric: lexical[metric] for metric in METRICS}, 'bertscore': math.fsum(
            lookup[pair] for pair in zip(predictions, refs, strict=True)) / len(refs)}
    gains = {condition: {metric: (value - scores[condition][metric]) * (-1 if metric == 'wer_corpus' else 1)
                        for metric, value in scores['matched'].items()}
             for condition in ('duration_matched', 'shuffled')}
    prior.write(DEST / 'aggregate.json', {'status': 'COMPLETED_BRAINMOSAIC66K_SHERLOCK8',
                 'rows': len(refs), 'job_id': os.environ['SLURM_JOB_ID'], 'scorer_hash': scorer.hash,
                 'concept_epoch': 4, 'renderer_epoch': 2, 'scores': scores, 'gains': gains})
    print('BrainMOSAIC 66k Sherlock 8 aggregate complete', flush=True)


if __name__ == '__main__':
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not torch.cuda.is_available()
    os.umask(0o077)
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    prior.configure()
    prior.set_seed(SEED)
    generate()
