#!/usr/bin/env python3
"""NCM244: reproduce the all-MiniLM-L6-v2 sentence-cosine permutation table."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save

MP = ROOT / 'experiment-manifests/NCM-244.json'
OUT = ROOT / 'artifacts/NCM-244'
PANEL = ROOT / 'artifacts/NCM-206/validation400.json'
AUDIT = ROOT / 'campaign-status/ncm206_minilm_20261108/remote_lineage_audit.json'
MODEL = Path('/Users/gilad/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
MODEL_FILES = [
    '1_Pooling/config.json', 'README.md', 'config.json',
    'config_sentence_transformers.json', 'model.safetensors', 'modules.json',
    'sentence_bert_config.json', 'special_tokens_map.json', 'tokenizer.json',
    'tokenizer_config.json', 'vocab.txt',
]
SOURCES = [
    'scripts/ncm206_minilm_permutation.py',
    'scripts/validate_clean_direct.py',
    'scripts/submit_joint_lexical.py',
]
FIXED = [
    'artifacts/NCM-206/validation400.json',
    'artifacts/NCM-172/result.json',
    'artifacts/NCM-243/result.json',
    'experiment-manifests/NCM-206.json',
    'experiment-manifests/NCM-243.json',
    'experiment-manifests/varsity_development_benchmarks_v1.json',
    'campaign-status/ncm206_minilm_20261108/remote_lineage_audit.json',
]


def register():
    if MP.exists():
        raise FileExistsError('Preserve existing scorer registration')
    panel = json.loads(PANEL.read_text())
    audit = json.loads(AUDIT.read_text())
    ncm206_sha = sha(ROOT / 'experiment-manifests/NCM-206.json')
    if (audit['status'] != 'PASSED' or audit['manifest_sha256'] != ncm206_sha
            or audit['audit']['final_test_opened'] or len(panel['targets']) != 400
            or panel['update'] != 60000):
        raise ValueError('Complete frozen lineage/population audit failed')
    if MODEL.name != '1110a243fdf4706b3f48f1d95db1a4f5529b4d41':
        raise ValueError('Unexpected model revision')
    for name in MODEL_FILES:
        if not (MODEL / name).is_file():
            raise FileNotFoundError(MODEL / name)
    manifest = {
        'experiment_id': 'NCM-244',
        'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'User2026-11-08 asks to recreate the prior Sentence-BERT permutation table.',
        'stage': 'posthoc_frozen_statistical_diagnostic',
        'candidate': 'NCM-206 parent60000,42complete epochs partway43',
        'principal_change': 'Score the fixed400 outputs with the earlier all-MiniLM-L6-v2 normalized sentence-cosine recipe.',
        'trainable_parameter_groups': [],
        'optimizer_updates': 0,
        'new_generations': 0,
        'generation_lineage_audit': audit,
        'fixed_inputs': {path: sha(ROOT / path) for path in FIXED},
        'sources': {path: sha(ROOT / path) for path in SOURCES},
        'metric': {
            'name': 'Sentence-BERT normalized cosine',
            'model_id': 'sentence-transformers/all-MiniLM-L6-v2',
            'model_revision': MODEL.name,
            'model_snapshot': str(MODEL),
            'asset_sha256': {name: sha(MODEL / name) for name in MODEL_FILES},
            'pooling': 'checkpoint-defined attention-mask mean pooling then L2 normalization',
            'embedding_dimension': 384,
            'dtype': 'float32 embeddings; float64 cosine and aggregation',
            'batch_size': 32,
            'cpu_threads': 4,
            'device': 'cpu',
            'network': 'OFFLINE',
            'reference_use': 'scoring only; never a generation input',
        },
        'controls': ['matched', 'circular', 'shuffled', 'absent',
            'mean_prediction', 'frequency_prior', 'duration_matched'],
        'null': {
            'name': 'unrestricted_all400_sentence_pairing',
            'rows_per_draw': 400,
            'draws': 10000,
            'seed': 82,
            'method': 'Uniform unrestricted permutation of the complete400 matched-output vector; fixed points allowed; every draw scores all400 references.',
            'assumption': 'All400 row labels are exchangeable for the corpus-level null; recording, time, and duration are intentionally unrestricted.',
        },
        'test': {
            'alternative': 'Higher observed mean normalized sentence cosine than globally permuted pairings.',
            'p_value': '(number of null draws at least observed +1)/(10000+1)',
            'null_sd': 'Population SD across the10000 prespecified null draws (ddof=0).',
            'null_95_interval': '2.5th and97.5th percentiles of the null distribution; not a confidence interval.',
            'absolute_uplift': 'observed-null mean',
            'relative_uplift': '100*(observed-null mean)/null mean',
            'analytic_check': 'Compare MonteCarlo null mean against the exact mean of the complete400x400 cosine matrix.',
        },
        'reporting': 'Recreate the supplied table and retain complete controls, per-recording scores, row scores, pair matrix, null distribution, scorer versions and hashes.',
        'primary_metric': 'Strict content relative to registered generative controls remains primary; Sentence-BERT is secondary.',
        'interpretation': 'EXPLORATORY_POST_SELECTION_DEVELOPMENT. The unrestricted corpus null may include recording/story/duration effects; it does not correct candidate selection, establish independent generalization, change collapse, or promote the model.',
        'resources': {'cpus': 4, 'gpus': 0, 'network': 'OFFLINE', 'execution': 'local frozen CPU scorer'},
        'artifact_root': 'artifacts/NCM-244',
        'wandb': {'entry_role': 'no_new_run_scorer_only'},
        'completion_gate': 'All400 rows/all7 controls; complete400x400 cosine matrix;10000 seed82 permutations; finite scores; no truncation; exact-null-mean check; full provenance and result hashes.',
        'final_test_opened': False,
        'public_pretraining_text_exposure': 'UNKNOWN',
    }
    save(MP, manifest)
    print(json.dumps({'status': 'REGISTERED', 'experiment': 'NCM-244',
        'manifest_sha256': sha(MP), 'model_revision': MODEL.name}), flush=True)


def validate():
    manifest = json.loads(MP.read_text())
    for relative, digest in {**manifest['sources'], **manifest['fixed_inputs']}.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Source/input drift: ' + relative)
    model = Path(manifest['metric']['model_snapshot'])
    for name, digest in manifest['metric']['asset_sha256'].items():
        if sha(model / name) != digest:
            raise ValueError('Model asset drift: ' + name)
    audit = json.loads(AUDIT.read_text())
    if audit['status'] != 'PASSED' or audit['audit']['final_test_opened']:
        raise ValueError('Lineage audit changed')
    panel = json.loads(PANEL.read_text())
    if len(panel['targets']) != 400 or panel['update'] != 60000:
        raise ValueError('Frozen panel changed')
    return manifest, panel


def run():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import sentence_transformers
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    manifest, panel = validate()
    OUT.mkdir(exist_ok=True)
    result_path = OUT / 'result.json'
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old['manifest_sha256'] != sha(MP):
            raise ValueError('Completed result differs')
        print('ALREADY_COMPLETED')
        return
    duration_map = json.loads((ROOT / 'artifacts/NCM-172/result.json').read_text())['map']
    if sorted(duration_map) != list(range(400)):
        raise ValueError('Duration control map changed')
    outputs = dict(panel['outputs'])
    outputs['duration_matched'] = [outputs['matched'][index] for index in duration_map]
    if list(outputs) != manifest['controls'] or any(len(values) != 400 for values in outputs.values()):
        raise ValueError('Incomplete controls')

    torch.manual_seed(82)
    torch.set_num_threads(manifest['metric']['cpu_threads'])
    model = SentenceTransformer(manifest['metric']['model_snapshot'], device='cpu',
        local_files_only=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(module.training for module in model.modules()):
        raise ValueError('Scorer not in eval mode')
    if model.get_sentence_embedding_dimension() != 384:
        raise ValueError('Embedding dimension changed')
    texts = list(dict.fromkeys(panel['targets'] + [text for name in manifest['controls'] for text in outputs[name]]))
    lengths = [len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in texts]
    if max(lengths) > model.max_seq_length:
        raise ValueError('Unexpected scorer truncation')
    print('Encoding ' + str(len(texts)) + ' unique strings offline', flush=True)
    with torch.inference_mode():
        embeddings = model.encode(texts, batch_size=manifest['metric']['batch_size'],
            show_progress_bar=False, normalize_embeddings=True,
            convert_to_numpy=True, device='cpu')
    if embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError('Invalid embeddings')
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1., atol=1e-5):
        raise ValueError('Embeddings are not normalized')
    lookup = {text: index for index, text in enumerate(texts)}
    references = embeddings[[lookup[text] for text in panel['targets']]].astype(np.float64)
    generated = {name: embeddings[[lookup[text] for text in values]].astype(np.float64)
        for name, values in outputs.items()}
    row_scores = {name: np.sum(values * references, axis=1)
        for name, values in generated.items()}
    if not all(np.isfinite(values).all() and np.max(np.abs(values)) <= 1.00001
            for values in row_scores.values()):
        raise ValueError('Invalid cosine scores')

    matrix = references @ generated['matched'].T
    observed = float(np.diag(matrix).mean())
    if abs(observed - float(row_scores['matched'].mean())) > 1e-14:
        raise ValueError('Observed matrix replay differs')
    draws = manifest['null']['draws']
    rng = np.random.default_rng(manifest['null']['seed'])
    permutations = rng.permuted(np.broadcast_to(np.arange(400), (draws, 400)), axis=1)
    null = matrix[np.arange(400)[None, :], permutations].mean(axis=1)
    null_mean = float(null.mean())
    null_sd = float(null.std(ddof=0))
    exact_mean = float(matrix.mean())
    mc_error = null_mean - exact_mean
    mc_standard_error = null_sd / np.sqrt(draws)
    if abs(mc_error) > 5 * mc_standard_error:
        raise ValueError('MonteCarlo null mean failed exact-expectation check')
    uplift = observed - null_mean
    hits = int((null >= observed - 1e-12).sum())
    table = {
        'model': 'all-MiniLM-L6-v2',
        'rows': 400,
        'permutations': draws,
        'observed_cosine': observed,
        'null_mean': null_mean,
        'null_sd': null_sd,
        'null_95_interval_NOT_CI': np.quantile(null, [.025, .975]).tolist(),
        'absolute_uplift': uplift,
        'relative_uplift_percent': 100 * uplift / null_mean,
        'as_or_more_extreme': hits,
        'one_sided_plus_one_p': (hits + 1) / (draws + 1),
        'exact_uniform_permutation_null_mean': exact_mean,
        'monte_carlo_minus_exact_null_mean': mc_error,
        'monte_carlo_standard_error_of_null_mean': mc_standard_error,
    }
    controls = {name: {'mean_cosine': float(values.mean()),
        'median_cosine': float(np.median(values)),
        'matched_minus_control': float(row_scores['matched'].mean() - values.mean())}
        for name, values in row_scores.items()}
    groups = np.asarray(panel['groups'])
    per_recording = {}
    for group in sorted(set(panel['groups'])):
        mask = groups == group
        per_recording[group] = {'rows': int(mask.sum()),
            'scores': {name: float(values[mask].mean()) for name, values in row_scores.items()},
            'matched_minus_shuffled': float((row_scores['matched'] - row_scores['shuffled'])[mask].mean())}

    np.savez_compressed(OUT / 'pair_matrix_and_null.npz', pair_matrix=matrix,
        unrestricted_all400_null=null, manifest_sha256=np.array(sha(MP)))
    save(OUT / 'row_scores.json', {name: values.tolist() for name, values in row_scores.items()})
    result = {
        'experiment_id': 'NCM-244',
        'status': 'COMPLETED_EXPLORATORY_MINILM_GLOBAL_PERMUTATION',
        'completed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'manifest_sha256': sha(MP),
        'candidate': manifest['candidate'],
        'table': table,
        'controls': controls,
        'per_recording': per_recording,
        'metric': {**manifest['metric'], 'max_seq_length': model.max_seq_length,
            'unique_strings_encoded': len(texts), 'max_observed_input_tokens': max(lengths),
            'truncated_strings': 0, 'sentence_transformers_version': sentence_transformers.__version__,
            'transformers_version': transformers.__version__, 'torch_version': torch.__version__},
        'strict_content_f1_context': panel['strict_f1'],
        'collapse_context': panel['collapse_diagnostics'],
        'interpretation': manifest['interpretation'],
        'row_scores_sha256': sha(OUT / 'row_scores.json'),
        'pair_matrix_and_null_sha256': sha(OUT / 'pair_matrix_and_null.npz'),
        'selection_bias_corrected': False,
        'formal_scientific_promotion': False,
        'new_generations': 0,
        'optimizer_updates': 0,
        'final_test_opened': False,
    }
    save(result_path, result)
    print(json.dumps({'status': result['status'], 'table': table,
        'controls': controls, 'per_recording': per_recording}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args()
    register() if args.register else run()
