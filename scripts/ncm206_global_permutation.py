#!/usr/bin/env python3
"""NCM243: unrestricted all-400 pairing permutation for frozen NCM206 outputs."""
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

MP = ROOT / 'experiment-manifests/NCM-243.json'
OUT = ROOT / 'artifacts/NCM-243'
PANEL = ROOT / 'artifacts/NCM-206/validation400.json'
BASE_MATRIX = ROOT / 'artifacts/NCM-242/within_recording_pair_matrices.npz'
SOURCES = [
    'scripts/ncm206_global_permutation.py',
    'scripts/check_permutation_diagnostic.py',
    'brainncm/permutation_diagnostic.py',
    'brainncm/frozen_text_metrics.py',
    'brainncm/generation_diagnostics.py',
    'scripts/clean_contender_support.py',
    'scripts/validate_no_meg_leak.py',
    'scripts/validate_clean_direct.py',
    'scripts/validate_joint_lexical.py',
    'scripts/submit_joint_lexical.py',
    'submit-jobs/ncm206_global_permutation.sbatch',
]
FIXED = [
    'artifacts/NCM-206/validation400.json',
    'artifacts/NCM-229/NCM-206_coarse_decoding_at_parent_update60000_rows.json',
    'artifacts/NCM-229/scorer_seal.json',
    'artifacts/NCM-242/result.json',
    'artifacts/NCM-242/replay_checks.json',
    'artifacts/NCM-242/within_recording_pair_matrices.npz',
    'experiment-manifests/NCM-206.json',
    'experiment-manifests/NCM-229.json',
    'experiment-manifests/NCM-242.json',
    'experiment-manifests/varsity_development_benchmarks_v1.json',
]


def register():
    if MP.exists():
        raise FileExistsError('Preserve existing statistical registration')
    from clean_contender_support import validate_decoder

    _, proof = validate_decoder(ROOT / 'experiment-manifests/NCM-206.json')
    panel = json.loads(PANEL.read_text())
    prior_manifest = json.loads((ROOT / 'experiment-manifests/NCM-242.json').read_text())
    prior = json.loads((ROOT / 'artifacts/NCM-242/result.json').read_text())
    if (len(panel['targets']) != 400 or panel['update'] != 60000
            or prior['status'] != 'COMPLETED_EXPLORATORY_PERMUTATION_DIAGNOSTIC'
            or prior['manifest_sha256'] != sha(ROOT / 'experiment-manifests/NCM-242.json')
            or prior['matrix_sha256'] != sha(BASE_MATRIX)):
        raise ValueError('Frozen NCM242/NCM206 input is incomplete or changed')
    for path, digest in prior_manifest['external_metric_sources_and_weights'].items():
        if sha(path) != digest:
            raise ValueError('Frozen scorer drift: ' + path)
    sizes = [panel['groups'].count(group) for group in sorted(set(panel['groups']))]
    same_recording_probability = sum(x * x for x in sizes) / (400 * 400)
    manifest = {
        'experiment_id': 'NCM-243',
        'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'User2026-11-08 requests the corpus-level permutation over all400 rows.',
        'stage': 'posthoc_frozen_statistical_diagnostic',
        'candidate': 'NCM-206 parent60000,42complete epochs partway43',
        'principal_change': 'Allow every one of the400 fixed generated sentences to pair with every one of the400 references under the null.',
        'trainable_parameter_groups': [],
        'optimizer_updates': 0,
        'new_generations': 0,
        'generation_lineage_audit': proof,
        'fixed_inputs': {path: sha(ROOT / path) for path in FIXED},
        'sources': {path: sha(ROOT / path) for path in SOURCES},
        'external_metric_sources_and_weights': prior_manifest['external_metric_sources_and_weights'],
        'metrics': prior_manifest['metrics'],
        'null': {
            'name': 'unrestricted_all400_shuffle',
            'draws': 100000,
            'seed': 84,
            'method': 'Uniform unrestricted permutations of the complete400-output vector; fixed points allowed; each draw scores all400 rows.',
            'exchangeability_assumption': 'All400 row labels are exchangeable under the corpus-level null. This intentionally does not preserve recording/story identity, temporal order, or duration.',
            'recording_sizes': sizes,
            'expected_same_recording_assignment_fraction': same_recording_probability,
            'expected_cross_recording_assignment_fraction': 1 - same_recording_probability,
        },
        'test': {
            'alternative': 'One-sided: lower pooled WER, higher row-mean raw BERTScoreF1, and higher row-mean ROUGE1F1 than globally permuted pairing.',
            'monte_carlo_p': '(inclusive extreme count+1)/(100000+1)',
            'tie_tolerance': 1e-12,
            'multiplicity': 'Holm across the three prespecified metrics.',
            'alpha': 0.05,
            'same_maps_across_metrics': True,
            'analytic_null_mean_check': 'For each complete400x400 pair-score matrix, compare the MonteCarlo mean with the exact uniform-permutation expectation.',
        },
        'reporting': 'Observed corpus score, global-null mean, beneficial uplift, null95% range labelled notCI, raw and Holm3 p, plus the earlier within-recording and duration-stratified results for context.',
        'interpretation': 'EXPLORATORY_POST_SELECTION_DEVELOPMENT. This answers corpus-level pairing uplift but can include recording/story/duration differences. It does not correct candidate selection, prove independent recording generalization, repair collapse, replace strict content, or promote the model.',
        'resources': {'cpus': 4, 'memory_GiB': 12, 'gpus': 0, 'wall_hours': 2, 'network': 'OFFLINE'},
        'artifact_root': 'artifacts/NCM-243',
        'wandb': {'entry_role': 'no_new_run_scorer_only'},
        'completion_gate': 'Complete all160000 pair scores, replay observed scores, run100000 all400 permutations with seed84, verify analytic null means, preserve full null and all outcomes.',
        'final_test_opened': False,
        'public_pretraining_text_exposure': 'UNKNOWN',
    }
    save(MP, manifest)
    print(json.dumps({'status': 'REGISTERED', 'experiment': 'NCM-243',
        'manifest_sha256': sha(MP), 'recording_sizes': sizes,
        'expected_cross_recording_assignment_fraction': 1 - same_recording_probability}), flush=True)


def validate():
    manifest = json.loads(MP.read_text())
    for relative, digest in {**manifest['sources'], **manifest['fixed_inputs']}.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Source/input drift: ' + relative)
    for absolute, digest in manifest['external_metric_sources_and_weights'].items():
        if sha(absolute) != digest:
            raise ValueError('Scorer drift: ' + absolute)
    from clean_contender_support import validate_decoder

    _, proof = validate_decoder(ROOT / 'experiment-manifests/NCM-206.json')
    panel = json.loads(PANEL.read_text())
    if len(panel['targets']) != 400 or panel['update'] != 60000:
        raise ValueError('Frozen population changed')
    return manifest, panel, proof


def run():
    import numpy as np
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    from bert_score import BERTScorer
    import bert_score
    import torch
    from brainncm.frozen_text_metrics import row_metrics, words
    from brainncm.permutation_diagnostic import METRICS, random_null, summarize_null
    from check_permutation_diagnostic import check

    manifest, panel, proof = validate()
    OUT.mkdir(exist_ok=True)
    result_path = OUT / 'result.json'
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old['manifest_sha256'] != sha(MP):
            raise ValueError('Completed result belongs to another registration')
        print('ALREADY_COMPLETED')
        return
    save(OUT / 'worker_audit.json', {'manifest_sha256': sha(MP), 'lineage': proof,
        'synthetic_checks': check(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')})
    print('PASSED numerical and complete-lineage worker preflight', flush=True)

    n = 400
    matched = panel['outputs']['matched']
    targets = panel['targets']
    prior = json.loads((ROOT / 'artifacts/NCM-242/result.json').read_text())
    with np.load(BASE_MATRIX, allow_pickle=False) as data:
        if str(data['manifest_sha256']) != prior['manifest_sha256']:
            raise ValueError('Prior matrix manifest identity changed')
        matrices = data['matrices'].copy()
    if matrices.shape != (3, n, n):
        raise ValueError('Wrong pair-matrix shape')
    missing = [(int(i), int(j)) for i, j in np.argwhere(~np.isfinite(matrices[0]))]
    if len(missing) != 160000 - 98182 or any(np.isfinite(matrices[:, i, j]).any() for i, j in missing):
        raise ValueError('Unexpected prior within-recording matrix coverage')

    lexical_cache = {}
    for i, j in missing:
        key = (matched[j], targets[i])
        if key not in lexical_cache:
            row = row_metrics(*key)
            lexical_cache[key] = (row['wer_edits'], row['rouge1_f1'])
        matrices[0, i, j], matrices[2, i, j] = lexical_cache[key]
    print(json.dumps({'stage': 'cross_recording_lexical_complete',
        'new_pairs': len(missing), 'unique_text_pairs': len(lexical_cache)}), flush=True)

    torch.set_num_threads(4)
    torch.manual_seed(84)
    spec = manifest['metrics']['bertscore_f1']
    scorer = BERTScorer(model_type='roberta-large', num_layers=17, idf=False, lang='en',
        rescale_with_baseline=True, device='cpu', batch_size=64, nthreads=4)
    old_seal = json.loads((ROOT / 'artifacts/NCM-229/scorer_seal.json').read_text())
    if (scorer._model.config._commit_hash != spec['model_revision']
            or scorer.hash != old_seal['hash_code']
            or sha(scorer.baseline_path) != old_seal['baseline_sha256']
            or scorer._model.training):
        raise ValueError('BERT scorer differs from frozen recipe')
    baseline = float(scorer.baseline_vals[2])
    _, _, scaled = scorer.score([matched[j] for i, j in missing],
        [targets[i] for i, j in missing], batch_size=64, verbose=True)
    raw = scaled.numpy().astype(np.float64) * (1 - baseline) + baseline
    for (i, j), value in zip(missing, raw):
        matrices[1, i, j] = value
    if not np.isfinite(matrices).all():
        raise ValueError('Incomplete all400 pair matrix')
    matrix_path = OUT / 'all400_pair_matrices.npz'
    pending = OUT / 'all400_pair_matrices_pending.npz'
    np.savez_compressed(pending, matrices=matrices, manifest_sha256=np.array(sha(MP)))
    pending.replace(matrix_path)
    save(OUT / 'scorer_seal.json', {'manifest_sha256': sha(MP), 'hash_code': scorer.hash,
        'model_commit': scorer._model.config._commit_hash, 'baseline_F1': baseline,
        'torch_version': torch.__version__, 'bert_score_version': bert_score.__version__,
        'new_generations': 0, 'optimizer_updates': 0, 'all400_pairs': 160000,
        'reused_within_recording_pairs': 98182, 'new_cross_recording_pairs': len(missing)})

    denominator = np.array([sum(len(words(t)) for t in targets), n, n], dtype=float)
    observed = matrices[:, np.arange(n), np.arange(n)].sum(axis=1) / denominator
    prior_observed = np.array([prior['tests']['chronological_circular_exact'][name]['observed'] for name in METRICS])
    replay_error = np.abs(observed - prior_observed)
    if (replay_error > np.array([1e-12, 2e-6, 1e-12])).any():
        raise ValueError('Observed-score replay differs')

    block = [np.arange(n, dtype=int)]
    null = random_null(matrices, block, denominator,
        manifest['null']['draws'], manifest['null']['seed'])
    tests = summarize_null(observed, null, exact=False)
    analytic_mean = matrices.sum(axis=(1, 2)) / n / denominator
    monte_carlo_mean = null.mean(axis=0)
    for index, name in enumerate(METRICS):
        tests[name]['exact_uniform_permutation_null_mean'] = float(analytic_mean[index])
        tests[name]['monte_carlo_minus_exact_null_mean'] = float(monte_carlo_mean[index] - analytic_mean[index])
        tests[name]['holm_p_across_three_metrics'] = tests[name]['holm_p_within_three_metrics']
    np.savez_compressed(OUT / 'null_distribution.npz', unrestricted_all400_shuffle=null,
        manifest_sha256=np.array(sha(MP)))
    save(OUT / 'replay_checks.json', {'status': 'PASSED',
        'observed_absolute_difference_from_NCM242': dict(zip(METRICS, replay_error.tolist())),
        'complete_pair_matrix': True, 'analytic_null_mean_computed': True})

    contextual = {
        method: {name: prior['tests'][method][name] for name in METRICS}
        for method in ['chronological_circular_exact', 'within_recording_shuffle', 'recording_duration_shuffle']
    }
    result = {
        'experiment_id': 'NCM-243',
        'status': 'COMPLETED_EXPLORATORY_GLOBAL_CORPUS_PERMUTATION',
        'completed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'manifest_sha256': sha(MP),
        'candidate': manifest['candidate'],
        'rows_scored_per_draw': 400,
        'possible_pair_scores': 160000,
        'test': {'unrestricted_all400_shuffle': tests},
        'null_design': manifest['null'],
        'earlier_restricted_tests_for_context': contextual,
        'all_archived_controls': prior['all_archived_controls'],
        'interpretation': manifest['interpretation'],
        'selection_bias_corrected': False,
        'formal_scientific_promotion': False,
        'new_generations': 0,
        'optimizer_updates': 0,
        'final_test_opened': False,
        'matrix_sha256': sha(matrix_path),
        'null_distribution_sha256': sha(OUT / 'null_distribution.npz'),
    }
    save(result_path, result)
    print(json.dumps({'status': result['status'], 'test': tests,
        'expected_cross_recording_assignment_fraction': manifest['null']['expected_cross_recording_assignment_fraction']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args()
    register() if args.register else run()
