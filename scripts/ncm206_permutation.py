#!/usr/bin/env python3
"""NCM242: prespecified, exploratory randomization of the frozen206 panel."""
import argparse
from collections import Counter
import datetime
import json
import os
from pathlib import Path
import sys
import sysconfig
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save
MP = ROOT / 'experiment-manifests/NCM-242.json'
OUT = ROOT / 'artifacts/NCM-242'
PANEL = 'artifacts/NCM-206/validation400.json'
BERT_ROWS = 'artifacts/NCM-229/NCM-206_coarse_decoding_at_parent_update60000_rows.json'
SOURCES = ['scripts/ncm206_permutation.py', 'scripts/check_permutation_diagnostic.py',
    'brainncm/permutation_diagnostic.py', 'brainncm/frozen_text_metrics.py',
    'brainncm/generation_diagnostics.py', 'brainncm/strict_content_words.py',
    'scripts/report_clean_sentence_night.py', 'brainncm/collapse_diagnostics.py',
    'scripts/clean_contender_support.py', 'scripts/validate_no_meg_leak.py',
    'scripts/validate_clean_direct.py', 'scripts/validate_joint_lexical.py',
    'scripts/submit_joint_lexical.py', 'submit-jobs/ncm206_permutation.sbatch']


def input_structure(panel):
    import numpy as np
    parent = json.loads((ROOT / 'experiment-manifests/NCM-204.json').read_text())
    assets = Path(parent['data']['assets'])
    indices = np.load(assets / 'validation_indices.npy').astype(int)
    with np.load(assets / 'metadata.npz', allow_pickle=True) as metadata:
        if (panel['targets'] != [str(metadata['sentence'][i]) for i in indices]
                or panel['groups'] != [str(metadata['group'][i]) for i in indices]):
            raise ValueError('Panel ordering differs from registered raw rows')
    rows = json.loads((assets / 'signals.json').read_text())['rows']
    selected = [rows[int(i)] for i in indices]
    recordings = []
    for group in sorted(set(panel['groups'])):
        positions = [i for i, g in enumerate(panel['groups']) if g == group]
        paths = {str(Path(selected[i]['h5']).resolve(strict=True)) for i in positions}
        if len(paths) != 1:
            raise ValueError('A recording block maps to multiple canonical files')
        ordered = sorted(positions, key=lambda i: (selected[i]['start_sample'], selected[i]['end_sample'], i))
        durations = {i: float(selected[i]['end_seconds'] - selected[i]['start_seconds']) for i in positions}
        duration_order = sorted(positions, key=lambda i: (durations[i], selected[i]['start_sample'], i))
        strata = [x.astype(int).tolist() for x in np.array_split(duration_order, 5)]
        recordings.append({'group': group, 'rows': len(positions), 'chronological_positions': ordered,
            'archive_order_is_chronological': positions == ordered, 'duration_strata_positions': strata,
            'duration_strata_seconds': [[min(durations[i] for i in b), max(durations[i] for i in b)] for b in strata]})
    if sorted(x['rows'] for x in recordings) != [39, 55, 306]:
        raise ValueError('Registered400 population changed')
    return recordings


def register():
    if MP.exists():
        raise FileExistsError('Preserve existing statistical registration')
    from clean_contender_support import validate_decoder
    _, proof = validate_decoder(ROOT / 'experiment-manifests/NCM-206.json')
    panel = json.loads((ROOT / PANEL).read_text())
    varsity = json.loads((ROOT / 'experiment-manifests/varsity_development_benchmarks_v1.json').read_text())
    candidate = next(x for x in varsity['points'] if x['experiment_id'] == 'NCM-206')
    if sha(ROOT / PANEL) != candidate['panel_sha256'] or panel['update'] != 60000:
        raise ValueError('Frozen varsity candidate changed')
    old = json.loads((ROOT / 'experiment-manifests/NCM-229.json').read_text())
    bert = old['metric']
    package = Path(sysconfig.get_paths()['purelib']) / 'bert_score'
    model_root = Path(bert['model_snapshot'])
    external = {str(p): sha(p) for p in [package / 'utils.py', package / 'scorer.py',
        package / 'rescale_baseline/en/roberta-large.tsv',
        *(model_root / name for name in ['config.json', 'model.safetensors', 'merges.txt', 'vocab.json', 'tokenizer.json', 'tokenizer_config.json'])]}
    fixed = [PANEL, BERT_ROWS, 'artifacts/NCM-229/scorer_seal.json', 'artifacts/NCM-172/result.json',
        'experiment-manifests/NCM-206.json', 'experiment-manifests/NCM-229.json',
        'experiment-manifests/varsity_development_benchmarks_v1.json']
    m = {'experiment_id': 'NCM-242', 'registered_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization': 'User2026-11-08 requests permutation significance on WER/BERTScore/ROUGE for most promising candidate.',
        'stage': 'posthoc_frozen_statistical_diagnostic', 'candidate': 'NCM-206 parent60000,42complete epochs partway43',
        'principal_change': 'Restricted pairing randomization of one fixed saved-output panel; no new generation or tuning.',
        'trainable_parameter_groups': [], 'optimizer_updates': 0, 'new_generations': 0,
        'generation_lineage_audit': proof, 'recordings': input_structure(panel),
        'fixed_inputs': {p: sha(ROOT / p) for p in fixed}, 'sources': {p: sha(ROOT / p) for p in SOURCES},
        'external_metric_sources_and_weights': external,
        'metrics': {'wer': 'Pooled substitutions+deletions+insertions / total reference words; frozen word regex; lower better.',
            'bertscore_f1': {**bert, 'batch_size': 64, 'report_primary_scale': 'raw_F1; rescaled values descriptive only'},
            'rouge1_f1': 'Mean per-row unigram multiset F1, lowercased alphanumeric tokens, no stemming; identical frozen ROUGE1 definition.'},
        'nulls': {
            'chronological_circular_exact': {'role': 'primary', 'transformations': 656370,
                'method': 'All55*39*306 independent recording-local circular shifts in raw-start-sample order, including identity/zero shifts. Scores fixed; no retraining.',
                'assumption': 'Invariance under circular within-recording shifts under the null; preserves within-recording sequence order but assumes stationarity/wrap-around, not guaranteed by grouping alone.'},
            'within_recording_shuffle': {'role': 'sensitivity', 'draws': 100000, 'seed': 82,
                'method': 'Uniform unrestricted within-recording permutations; fixed points allowed, no cross-recording exchanges.',
                'assumption': 'Row exchangeability within each recording; may be optimistic under temporal dependence.'},
            'recording_duration_shuffle': {'role': 'sensitivity', 'draws': 100000, 'seed': 83,
                'method': 'Uniform permutations within5 equal-count measured-MEG-duration strata per recording; rank ties by raw start then row. No reference-word length used to define strata.',
                'assumption': 'Exchangeability within recording/duration strata; controls measured-window duration association approximately, not every temporal confound.'}},
        'test': {'alternative': 'One-sided: lower WER, higher BERTScore/ROUGE1 than null pairings.',
            'exact_p': 'Inclusive extreme-count divided by all656370 transformations, identity included.',
            'monte_carlo_p': '(inclusive_extreme_count+1)/(100000+1)', 'tie_tolerance': 1e-12,
            'multiplicity': 'Holm across all9 metric-by-null tests; also label Holm within each3-metric method. No correction claims for historical candidate/epoch search.',
            'alpha': .05, 'same_null_maps_across_metrics': True},
        'replay': {'archived_BERT_per_row_absolute_tolerance': 2e-6,
            'frozen_lexical_absolute_tolerance': 1e-12,
            'require_prescribed_shuffled_and_circular_outputs': True},
        'reporting': 'Observed score, null mean, beneficial effect, null95%range(notCI), raw/adjustedp, per-recording effects, all archived controls, unchanged strict-content endpoint and sentence-collapse context.',
        'interpretation': 'EXPLORATORY_POST_SELECTION_DEVELOPMENT. Candidate selected after inspecting400 rows; nominal conditional randomizationp does not correct that search or establish independent generalization. Only3 recordings, fewer than required5. Significant secondary metrics cannot promote the model or replace strict content.',
        'resources': {'cpus': 4, 'memory_GiB': 12, 'gpus': 0, 'wall_hours': 4, 'network': 'OFFLINE'},
        'artifact_root': 'artifacts/NCM-242', 'wandb': {'entry_role': 'no_new_run_scorer_only'},
        'completion_gate': 'All3 metrics, all3 nulls, numerical/replay checks, all controls and3 recording effects complete; preserve every outcome.',
        'references': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/',
            'https://gksmyth.github.io/pubs/PermPValuesPreprint.pdf', 'https://github.com/Tiiiger/bert_score'],
        'final_test_opened': False, 'public_pretraining_text_exposure': 'UNKNOWN'}
    save(MP, m)
    print(json.dumps({'status': 'REGISTERED', 'experiment': 'NCM-242', 'manifest_sha256': sha(MP),
        'recording_sizes': [r['rows'] for r in m['recordings']],
        'archive_order_is_chronological': [r['archive_order_is_chronological'] for r in m['recordings']]}), flush=True)


def validate():
    m = json.loads(MP.read_text())
    for relative, digest in {**m['sources'], **m['fixed_inputs']}.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Source/panel drift: ' + relative)
    for absolute, digest in m['external_metric_sources_and_weights'].items():
        if sha(Path(absolute)) != digest:
            raise ValueError('Scorer drift: ' + absolute)
    from clean_contender_support import validate_decoder
    _, proof = validate_decoder(ROOT / 'experiment-manifests/NCM-206.json')
    panel = json.loads((ROOT / PANEL).read_text())
    if input_structure(panel) != m['recordings']:
        raise ValueError('Recording/time/duration assignment drift')
    return m, panel, proof


def run_analysis():
    import numpy as np
    from brainncm.permutation_diagnostic import METRICS, exact_circular, random_null, summarize_null, holm
    from brainncm.frozen_text_metrics import row_metrics, words
    from report_clean_sentence_night import measures
    from check_permutation_diagnostic import check
    m, panel, proof = validate()
    OUT.mkdir(exist_ok=True)
    if (OUT / 'result.json').exists():
        old = json.loads((OUT / 'result.json').read_text())
        if old['manifest_sha256'] != sha(MP):
            raise ValueError('Completed result differs')
        print('ALREADY_COMPLETED'); return
    save(OUT / 'worker_audit.json', {'manifest_sha256': sha(MP), 'lineage': proof,
        'synthetic_checks': check(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')})
    print('PASSED numerical and complete-lineage worker preflight', flush=True)
    n = len(panel['targets'])
    if n != 400:
        raise ValueError('Incomplete panel')
    blocks = [np.array(r['chronological_positions'], dtype=int) for r in m['recordings']]
    strata = [np.array(b, dtype=int) for r in m['recordings'] for b in r['duration_strata_positions']]
    matched = panel['outputs']['matched']
    for name in ['shuffled', 'circular']:
        mapping = panel[name + '_index']
        if sorted(mapping) != list(range(n)) or any(panel['groups'][i] != panel['groups'][j] for i, j in enumerate(mapping)):
            raise ValueError('Invalid archived control permutation')
        if panel['outputs'][name] != [matched[j] for j in mapping]:
            raise ValueError('Archived control not a permutation of matched outputs')
    denominator = np.array([sum(len(words(t)) for t in panel['targets']), n, n], dtype=float)
    pairs = [(i, j) for b in blocks for i in b.tolist() for j in b.tolist()]
    matrix_path = OUT / 'within_recording_pair_matrices.npz'
    if matrix_path.exists():
        with np.load(matrix_path, allow_pickle=False) as data:
            if str(data['manifest_sha256']) != sha(MP):
                raise ValueError('Matrix cache lineage mismatch')
            matrices = data['matrices']
    else:
        matrices = np.full((3, n, n), np.nan)
        lexical_cache = {}
        for i, j in pairs:
            key = (matched[j], panel['targets'][i])
            if key not in lexical_cache:
                row = row_metrics(*key)
                lexical_cache[key] = (row['wer_edits'], row['rouge1_f1'])
            matrices[0, i, j], matrices[2, i, j] = lexical_cache[key]
        print(json.dumps({'stage': 'lexical_pair_scores_complete', 'within_recording_pairs': len(pairs),
                          'unique_text_pairs': len(lexical_cache)}), flush=True)
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        import torch
        import bert_score
        from bert_score import BERTScorer
        torch.set_num_threads(4)
        torch.manual_seed(82)
        spec = m['metrics']['bertscore_f1']
        scorer = BERTScorer(model_type='roberta-large', num_layers=17, idf=False, lang='en',
            rescale_with_baseline=True, device='cpu', batch_size=64, nthreads=4)
        seal = json.loads((ROOT / 'artifacts/NCM-229/scorer_seal.json').read_text())
        if (scorer._model.config._commit_hash != spec['model_revision'] or scorer.hash != seal['hash_code']
                or sha(scorer.baseline_path) != seal['baseline_sha256'] or scorer._model.training):
            raise ValueError('BERT scorer differs from frozen recipe')
        baseline = float(scorer.baseline_vals[2])
        # One official scorer call: its implementation deduplicates/embeds each
        # distinct sentence once, then evaluates every required pairing.
        _, _, scaled = scorer.score([matched[j] for i, j in pairs],
            [panel['targets'][i] for i, j in pairs], batch_size=64, verbose=True)
        raw = scaled.numpy().astype(np.float64) * (1-baseline) + baseline
        for (i, j), value in zip(pairs, raw):
            matrices[1, i, j] = value
        temp = OUT / 'pair_matrices_pending.npz'
        np.savez_compressed(temp, matrices=matrices, manifest_sha256=np.array(sha(MP)))
        temp.replace(matrix_path)
        save(OUT / 'scorer_seal.json', {'manifest_sha256': sha(MP), 'hash_code': scorer.hash,
            'model_commit': scorer._model.config._commit_hash, 'baseline_F1': baseline,
            'torch_version': torch.__version__, 'bert_score_version': bert_score.__version__,
            'new_generations': 0, 'optimizer_updates': 0, 'within_recording_pairs': len(pairs)})
    old_bert = json.loads((ROOT / BERT_ROWS).read_text())
    replay = {}
    for condition in ['matched', 'shuffled', 'circular']:
        mapping = np.arange(n) if condition == 'matched' else np.asarray(panel[condition + '_index'])
        current = matrices[1, np.arange(n), mapping]
        archived = np.asarray(old_bert[condition])[:, 2]
        error = float(np.max(np.abs(current-archived)))
        if error > m['replay']['archived_BERT_per_row_absolute_tolerance']:
            raise ValueError('BERTScore pair replay differs: ' + str((condition, error)))
        replay[condition] = error
    duration = json.loads((ROOT / 'artifacts/NCM-172/result.json').read_text())['map']
    controls = measures({**panel['outputs'], 'duration_matched': [matched[i] for i in duration]}, panel['targets'])
    observed = matrices[:, np.arange(n), np.arange(n)].sum(axis=1) / denominator
    if (abs(observed[0] - controls['matched']['wer']) > 1e-12
            or abs(observed[2] - controls['matched']['rouge1_f1']) > 1e-12):
        raise ValueError('Lexical aggregate replay differs')
    save(OUT / 'replay_checks.json', {'status': 'PASSED', 'BERT_max_absolute_row_difference': replay,
        'lexical_aggregate_replay': True, 'archived_permutation_outputs_identical': True})
    exact, components = exact_circular(matrices, blocks, denominator)
    if len(exact) != 656370 or not np.allclose(exact[0], observed, atol=1e-12, rtol=0):
        raise ValueError('Exact transformation group/identity wrong')
    nulls = {'chronological_circular_exact': exact}
    for name, permutation_blocks in [('within_recording_shuffle', blocks), ('recording_duration_shuffle', strata)]:
        spec = m['nulls'][name]
        nulls[name] = random_null(matrices, permutation_blocks, denominator, spec['draws'], spec['seed'])
    tests = {name: summarize_null(observed, null, exact=(name == 'chronological_circular_exact'))
             for name, null in nulls.items()}
    all_p = [tests[name][metric]['one_sided_p'] for name in tests for metric in METRICS]
    adjusted = holm(all_p)
    for index, (name, metric) in enumerate((a, b) for a in tests for b in METRICS):
        tests[name][metric]['holm_p_across_all_nine_tests'] = float(adjusted[index])
    np.savez_compressed(OUT / 'null_distributions.npz', **nulls, manifest_sha256=np.array(sha(MP)))
    per_recording = []
    for spec, block, component in zip(m['recordings'], blocks, components):
        den = np.array([sum(len(words(panel['targets'][i])) for i in block), len(block), len(block)], dtype=float)
        point = matrices[:, block, block].sum(axis=1) / den
        mean = component.mean(axis=0) / den
        per_recording.append({'group': spec['group'], 'rows': len(block),
            'observed': dict(zip(METRICS, point.tolist())), 'circular_null_mean': dict(zip(METRICS, mean.tolist())),
            'beneficial_effect_vs_circular_mean': dict(zip(METRICS, ((point-mean)*np.array([-1,1,1])).tolist()))})
    for condition in controls:
        controls[condition]['archived_BERTScore_raw_F1'] = float(np.asarray(old_bert[condition])[:, 2].mean())
    result = {'experiment_id': 'NCM-242', 'status': 'COMPLETED_EXPLORATORY_PERMUTATION_DIAGNOSTIC',
        'completed_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'manifest_sha256': sha(MP),
        'candidate': m['candidate'], 'rows': n, 'recordings': m['recordings'], 'tests': tests,
        'per_recording_effects': per_recording, 'all_archived_controls': controls,
        'frequency_prior_role': 'lexical_reference_only', 'interpretation': m['interpretation'],
        'null_ranges_are_not_confidence_intervals': True, 'selection_bias_corrected': False,
        'formal_scientific_promotion': False, 'new_generations': 0, 'optimizer_updates': 0,
        'final_test_opened': False, 'matrix_sha256': sha(matrix_path),
        'null_distributions_sha256': sha(OUT / 'null_distributions.npz')}
    save(OUT / 'result.json', result)
    print(json.dumps({'status': result['status'], 'tests': tests, 'per_recording': per_recording}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--register', action='store_true')
    a = p.parse_args()
    register() if a.register else run_analysis()
