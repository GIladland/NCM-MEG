"""Two fresh shared-trunk36-slot semantic arms, fixed gates and bounded routing.

This new entrypoint never adopts, edits or cancels an existing scientific lane.
All scheduler mutations are restricted to its own registered submissions.
"""
import copy
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from register_code_corruption import read, sha, write_new, provenance_verify
from load_ahead_queue_20261130 import save, now, run
from monitor_epoch30_code_corruption import account, TERMINAL, RETRY
from brainncm.slurm_inventory_20261201 import gpu_inventory
from brainncm.dual_semantic36_schema_view_20261203 import validate_manifest_view as validate_future_manifest

ENTRY = 'ada8_t5seq12_temp16_20261205'
OUT = ROOT / 'campaign-status' / ENTRY
LOCK = ROOT / 'campaign-status/no_ada_20261111/dispatcher.lock'
PLAN = 'experiment-plans/ada8_t5seq12_temp16_execution_20261205.json'
TRAINER = f'scripts/train_{ENTRY}.py'
PROOF = f'scripts/proof_{ENTRY}.py'
CPU_BATCH = f'submit-jobs/{ENTRY}_cpu.sbatch'
GPU_BATCH = f'submit-jobs/{ENTRY}_gpu.sbatch'
ARMS = ('ada_t5',)
FAMILIES = {'ada_t5': 'ADA8_T5SEQ12_TEMP16_CC05_NOAUX'}
BASE = ['NCM-381', 'NCM-382', 'NCM-383', 'NCM-384']
REFERENCES = [*BASE, 'NCM-408', 'NCM-449']
PHASES = ('smoke', 'capacity4', 'capacity32', 'full')
END = 55480
PREFIX = {'primary_semantic_tokens': 8, 'secondary_semantic_tokens': 12, 'temporal_tokens': 16, 'total_tokens': 36, 'input_temporal_bins': 8, 'secondary_input_bins': 12, 'secondary_target_width': 512, 'prefix_length': 512, 'width': 384, 'secondary_alignment': 'relative_token_progress_not_audio_time'}
GROUPS = ['conformer', 'bridge', 'decoder']
STOPPED = {'BLOCKED', 'COMPLETED_FIXED40', 'FINISHED_WITH_FAILURE', 'STOPPED_EXECUTION_FAILURE'}
ARM_STOPPED = {'COMPLETED_FIXED40', 'COMPLETED_FAILED_GATE', 'STOPPED_EXECUTION_FAILURE'}
FILES = [PLAN, TRAINER, PROOF, 'scripts/dual_semantic36_campaign_20261203.py',
         f'scripts/run_{ENTRY}.py', 'brainncm/dual_semantic36_runtime_20261203.py',
         'brainncm/dual_semantic36_training_source_20261203.py',
         'brainncm/dual_semantic36_lineage_20261203.py',
         'brainncm/balanced16_40_training_source_20261203.py',
         CPU_BATCH, GPU_BATCH, f'submit-jobs/{ENTRY}_preflight.sbatch',
         'brainncm/future_o768_equal_12_20261125.py', 'brainncm/equal12_ctc_fast_20261128.py',
         'brainncm/contrastive_only_source.py', 'brainncm/loss_dynamics_v2.py',
         'brainncm/loss_dynamics_source.py', 'brainncm/checkpoint_metadata_20261128.py',
         'brainncm/qwen8b_11k_runtime_20261130.py', 'brainncm/qwen8b_11k_metrics_20261130.py',
         'brainncm/content_words_relational_v2.py', 'brainncm/cached_semantic_lineage_20261130.py',
         'brainncm/load_ahead_20261130.py', 'brainncm/equal12_resident_execution_20261129.py',
         'brainncm/slurm_inventory_20261201.py', 'scripts/prepare_qwen8b_targets_20261130.py',
         'scripts/load_ahead_cached_targets_20261130.py',
         'tests/test_dual_semantic36_training_20261203.py',
         'tests/test_dual_semantic36_proof_20261203.py',
         'tests/test_dual_semantic36_lineage_20261203.py',
         'tests/test_dual_semantic36_campaign_20261203.py']

FILES += ['brainncm/ada_t5_sequence36_20261204.py', 'scripts/ada8_t5seq12_temp16_campaign_20261205.py', 'brainncm/ada8_t5seq12_temp16_20261205.py', 'brainncm/ada8_t5seq12_temp16_worker_source_20261205.py', 'brainncm/ada_t5_sequence36_lineage_20261204.py', 'scripts/prepare_ada_t5_sequence36_targets_20261204.py', 'brainncm/dual_semantic36_schema_view_20261203.py', 'tests/test_ada8_t5seq12_temp16_campaign_20261205.py', 'tests/test_ada8_t5seq12_temp16_20261205.py']

def source_digest():
    from brainncm.ada8_t5seq12_temp16_worker_source_20261205 import training_main
    return hashlib.sha256(training_main().encode()).hexdigest()


def verify_target_files(targets):
    if set(targets) != set(ARMS):
        raise ValueError('Both secondary target descriptors are required')
    for arm, descriptor in targets.items():
        if descriptor.get('role') != 'labels_only':
            raise ValueError('Semantic targets must be supervised labels only: ' + arm)
        for role in ('training', 'development'):
            spec = descriptor[role]
            for key, hash_key in [('path', 'sha256'), ('row_ids_path', 'row_ids_sha256')]:
                if sha(Path(spec[key])) != spec[hash_key]:
                    raise ValueError('Secondary target/row-order drift: ' + arm + '/' + role + '/' + key)


def verify_registration(*, check_targets=False):
    r = read(OUT / 'registration.json')
    for rel, digest in r['sources'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Registered source drift: ' + rel)
    for eid, digest in r['references'].items():
        if sha(ROOT / 'experiment-manifests' / f'{eid}.json') != digest:
            raise ValueError('Reference manifest drift: ' + eid)
    if source_digest() != r['transformed_main_sha256']:
        raise ValueError('Composed production source drift')
    if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(r['expires_utc']):
        raise ValueError('Registered execution expiry reached')
    from brainncm.ada_t5_sequence36_lineage_20261204 import validate_target_lineage
    lineage = validate_target_lineage(r, hash_payloads=check_targets, root=ROOT)
    if lineage['semantic_targets'] != r['semantic_targets'] or lineage['target_lineage'] != r['target_lineage']:
        raise ValueError('Cached semantic target provenance drift')
    return r


def verify_calibration(r):
    c = read(OUT / 'calibration.json')
    if (c.get('status') != 'CALIBRATED_TRAINING32_ONLY' or
            c.get('registration_sha256') != sha(OUT / 'registration.json') or
            set(c.get('arms', {})) != set(ARMS)):
        raise ValueError('Missing or foreign training-only semantic calibration')
    for arm in ARMS:
        spec = c['arms'][arm]
        coefficients = spec.get('coefficients', {})
        if set(coefficients) != {'primary', 'secondary'} or any(
                not math.isfinite(float(v)) or float(v) <= 0 for v in coefficients.values()):
            raise ValueError('Invalid static semantic coefficient: ' + arm)
        for flag in ['equal_head_shared_trunk_gradient_norms',
                     'joint_shared_trunk_gradient_matches_baseline', 'training_RNG_unchanged',
                     'encoder_state_unchanged']:
            if spec.get(flag) is not True:
                raise ValueError('Unproved50:50 joint semantic gradient budget: ' + arm + '/' + flag)
        if (spec.get('probe_rows') != 32 or spec.get('calibration_microbatch_rows') != 8 or
                spec.get('calibration_microbatches') != 4 or spec.get('baseline_weight') != 2 or
                spec.get('optimizer_updates') != 0 or spec.get('scientific_optimizer_updates') != 0 or
                len(set(spec.get('probe_original_training_indices', []))) != 32):
            raise ValueError('Original32-row/four-batch8 unfitted calibration contract changed: ' + arm)
        ratio = spec.get('equalized_joint_to_sum_norm_ratio')
        if (not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < .1 or
                spec.get('near_cancellation_minimum_ratio') != .1):
            raise ValueError('Semantic near-cancellation safeguard failed: ' + arm)
        pairs = [('weighted_primary_shared_trunk_gradient_norm', 'weighted_secondary_shared_trunk_gradient_norm'),
                 ('joint_weighted_shared_trunk_gradient_norm', 'baseline_ADA2_shared_trunk_gradient_norm')]
        for first, second in pairs:
            values = [spec.get(first), spec.get(second)]
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in values) or not math.isclose(
                    values[0], values[1], rel_tol=1e-6, abs_tol=1e-10):
                raise ValueError('Measured semantic gradient budget disagrees: ' + arm)
    audit = c.get('targets_audit', {})
    if (audit.get('status') != 'PASSED_TRAINING_ONLY_TARGET_ALIGNMENT' or
            audit.get('training_only') is not True or audit.get('no_development_arrays_read') is not True or
            audit.get('rows') != 11092 or audit.get('dimensions') != [12,512]):
        raise ValueError('Training-only cached target alignment missing')
    return c


def verify_proof(r):
    c = verify_calibration(r)
    p = read(OUT / 'proof.json')
    if (p.get('status') != 'PASSED' or p.get('registration_sha256') != sha(OUT / 'registration.json') or
            p.get('sources') != r['sources'] or p.get('calibration_sha256') != sha(OUT / 'calibration.json') or
            set(p.get('arms', {})) != set(ARMS)):
        raise ValueError('Unpassed, incomplete or foreign two-arm production proof')
    for flag in ['development_opened', 'protected_opened', 'weights_promoted']:
        if p.get(flag) is not False:
            raise ValueError('Proof boundary violated or unspecified: ' + flag)
    if p.get('cross_arm_parameter_and_initial_state_identity_exact') is not True:
        raise ValueError('Two arms lack identical parameter count and initial state')
    for arm in ARMS:
        a = p['arms'][arm]
        if a.get('actual_production_updates') != 4 or a.get('resume_boundaries') != [2, 4]:
            raise ValueError('Incomplete actual production/resume proof: ' + arm)
        for flag in ['all7control_generation_reload_exact', 'all9level_control_loss_reload_exact',
                     'full_optimizer_scheduler_RNG_cursor_checkpoint', 'early_odd_epoch_snapshot_retained',
                     'both_metric_versions_in_scored_outputs', 'frozen_VQ_unchanged']:
            if a.get(flag) is not True:
                raise ValueError('Missing production proof: ' + arm + '/' + flag)
        if a.get('calibration', {}).get('coefficients') != c['arms'][arm]['coefficients']:
            raise ValueError('Proof/static coefficient disagreement: ' + arm)
        if (a.get('sources') != r['sources'] or a.get('transformed_main_sha256') != r['transformed_main_sha256'] or
                a.get('resident_model_constructs') != 1 or any(a.get(flag) is not False
                    for flag in ['development_opened', 'protected_opened', 'weights_promoted'])):
            raise ValueError('Production proof source/residency/boundary disagreement: ' + arm)
        prefix = a.get('runtime_prefix', {})
        if prefix.get('active_tokens') != 36 or prefix.get('prefix_shape', [])[-2:] != [512, 384] or any(
                prefix.get(flag) is not True for flag in ['allocation8_12_16_and_T5_route_exact',
                    'eight_ordered_masked_means_exact', 'three_prefix_routes_isolated', 'null_equals_complete_condition_dropout']):
            raise ValueError('Missing actual36-slot prefix route proof: ' + arm)
        if any(a.get('pack', {}).get(flag) is not True for flag in [
                'tensor_label_length_order_exact', 'RNG_unchanged', 'NCM_teacher_labels_exact',
                'secondary_teacher_labels_exact', 'production_secondary_target_lookup_exact']):
            raise ValueError('Missing cold/packed tensor/label/order/RNG parity: ' + arm)
        if any(a.get('semantic_gradient_routes', {}).get(flag) is not True for flag in [
                'trunk_and_own_head_nonzero', 'other_head_bridge_decoder_gradient_zero']):
            raise ValueError('Missing two-head semantic supervision route proof: ' + arm)
        if a.get('secondary_route_shuffled_generation_and_loss_reload_exact') is not True:
            raise ValueError('Missing secondary-route diagnostic reload proof: ' + arm)
        if a.get('target_free_routes', {}).get('primary_and_secondary_target_perturbation_exact') is not True:
            raise ValueError('Predicted generation routes are not independent of exact teacher targets: ' + arm)
    return p


def objective_manifest(m, coefficients):
    weights = {'contrastive': coefficients['primary'], 'cosine': 0, 'prediction_CE': 1,
               'strict_presence': 0, 'secondary_contrastive': coefficients['secondary']}
    m['ADA_supervision'] = {'cosine_weight': 0, 'contrastive_weight': coefficients['primary'],
                            'load_target_ADA': True, 'fitted_ADA_encoder_ancestor': False}
    m['strict_weight'] = 0
    m['semantic_coefficients'] = dict(coefficients)
    m['loss_telemetry'] = {
        'schema': 'loss_dynamics_v2', 'model_kind': 'ncm', 'ncm_level_count': 9,
        'source': 'brainncm/loss_dynamics_v2.py', 'trainer_source': TRAINER,
        'component_weights': weights, 'raw_and_weighted_components': list(weights),
        'sample_every_updates': 50, 'sample_namespace': 'loss_sampled',
        'epoch_namespace': 'loss_dynamics', 'epoch_scope': 'complete_training_epoch',
        'validation_scope': 'complete_registered_development_population', 'wandb_epoch_aliases': True}
    return m


def calibration_manifest(arm):
    """Training-only unfitted proposed architecture, before static calibration."""
    if arm not in ARMS:
        raise ValueError('Unknown semantic arm')
    r = verify_registration()
    m = objective_manifest(copy.deepcopy(read(ROOT / 'experiment-manifests/NCM-384.json')),
                           {'primary': 1., 'secondary': 1.})
    m.update(family=FAMILIES[arm], dual_semantic_arm=arm, dual_semantic_prefix=dict(PREFIX),
             semantic_targets=r['semantic_targets'][arm], calibration_pending=True,
             seed=82, sources=r['sources'], profiles=['native'], coarse_wandb=None,
             updates=END, segment_ends=[*range(5000, END, 5000), END],
             trainable_parameter_groups=list(GROUPS), cache_signals=True, cache_budget_bytes=20 * 1024**3,
             content_metric_version='core_lexical_relational_v2',
             gate_metric_policy='BOTH_legacy_v1_AND_content_v2_original_numeric_gates',
             checkpoint_retention=r['retention'], transformed_main_sha256=r['transformed_main_sha256'])
    m['wandb'].update(r['wandb'][arm], namespace='validation278', expected_rows=278)
    return m


def proof_manifest(arm):
    r = verify_registration()
    calibration = verify_calibration(r)
    m = calibration_manifest(arm)
    objective_manifest(m, calibration['arms'][arm]['coefficients'])
    m.pop('calibration_pending')
    m['semantic_calibration'] = {'path': str(OUT / 'calibration.json'), 'sha256': sha(OUT / 'calibration.json')}
    return m


def validate_clean278_entry(m, identity):
    w = m['wandb']
    if (m.get('validation_contract_override') != 'user_20261125_clean_278_validation278' or
            w.get('namespace') != 'validation278' or w.get('expected_rows') != 278 or
            w.get('phase') != m['phase'] or w.get('run_id') != identity or
            m['profiles'] != ['native'] or m['coarse_wandb'] is not None or
            m['content_metric_version'] != 'core_lexical_relational_v2'):
        raise ValueError('Invalid clean278 stable-arm W&B entry')


def register():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'registration.json').exists():
        raise FileExistsError('Preserve original dual-semantic registration')
    baseline = provenance_verify(ROOT / 'experiment-manifests/NCM-384.json')
    reference = provenance_verify(ROOT / 'experiment-manifests/NCM-408.json')
    plan = read(ROOT / PLAN)
    if shutil.disk_usage(ROOT / 'artifacts').free < 64 * 1024**3:
        raise MemoryError('64GiB single-arm exact-epoch checkpoint reserve unavailable')
    from brainncm.ada_t5_sequence36_lineage_20261204 import validate_target_lineage
    lineage = validate_target_lineage(hash_payloads=True, root=ROOT)
    sources = {**baseline['sources'], **reference['sources'], **{p: sha(ROOT / p) for p in FILES}}
    preflight = read(OUT / 'preflight.json')
    if preflight['status'] != 'PASSED' or preflight['source_sha256'] != {p: sha(ROOT / p) for p in FILES}:
        raise ValueError('Worker preflight missing or source inventory changed')
    start = datetime.datetime.now(datetime.timezone.utc)
    r = {'status': 'REGISTERED_BEFORE_TRAINING_ONLY_SINGLE_ARM_PROOF', 'utc': now(),
         'authorization': plan['authorization'], 'question': plan['question'],
         'principal_change': plan['principal_change'], 'sources': sources,
         'preflight_sha256': sha(OUT / 'preflight.json'), 'registration_job_id': os.environ.get('SLURM_JOB_ID'),
         'references': {eid: sha(ROOT / 'experiment-manifests' / f'{eid}.json') for eid in REFERENCES},
         'transformed_main_sha256': source_digest(), 'semantic_targets': lineage['semantic_targets'],
         'target_lineage': lineage['target_lineage'], 'prefix': dict(PREFIX),
         'technical_controls': 'Original7controls plus MEG-predicted secondary_route_shuffled proof and separately retained full-epoch diagnostic; original gate inventory unchanged; no exact target generation.',
         'full_epochs': 40, 'full_updates': END, 'seed': 82,
         'primary_metric': plan['primary_endpoint'], 'gates': plan['gates'],
         'trainable_parameter_groups': list(GROUPS),
         'wandb': {arm: {'entity': baseline['wandb']['entity'], 'project': baseline['wandb']['project'],
                        'run_id': 'pnt-ada8-t5seq12-temp16-' + arm.replace('_', '-') + '-40-v1-native-s82',
                        'run_name': 'PrincipledNCM | shared8+12+16 contextual T5 sequence ' + arm.replace('_', '+').upper() +
                                    ' joint semantic budget p05 noaux | native | seed82'} for arm in ARMS},
         'artifact_root': str(OUT), 'retention': plan['checkpoint_retention'], 'resources': plan['resources'],
         'max_GPU_allocations': plan['resources']['max_GPU_allocations'],
         'max_watch_allocations': plan['resources']['max_CPU_allocations'],
         'expires_utc': (start + datetime.timedelta(days=plan['resources']['expiry_days'])).isoformat(),
         'public_pretraining_text_exposure': 'UNKNOWN', 'protected_opened': False, 'base_NCM_manifest':'experiment-manifests/NCM-408.json'}
    probe = objective_manifest(copy.deepcopy(baseline), {'primary': 1., 'secondary': 1.})
    probe.update(experiment_id='NCM-999999', sources=sources)
    validate_future_manifest(probe, ROOT)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_new(OUT / 'registration.json', r)
        save(OUT / 'state.json', {'status': 'WAITING_FOR_PROOF', 'jobs': [], 'processed': [],
                                 'watch_jobs': [], 'successors': [], 'arms': {}, 'events': []})
        submit_watch()
    print(json.dumps({'registered': True, 'campaign': str(OUT)}), flush=True)


def verify_stage(m):
    r = verify_registration()
    p = verify_proof(r)
    spec = read(OUT / 'scientific_registration.json')
    eid, arm = m['experiment_id'], m['dual_semantic_arm']
    if arm not in ARMS or eid not in spec['arms'][arm] or sha(
            ROOT / 'experiment-manifests' / f'{eid}.json') != spec['manifests'][eid]:
        raise ValueError('Unregistered or changed scientific stage')
    index = spec['arms'][arm].index(eid)
    base = read(ROOT / 'experiment-manifests' / f'{BASE[index]}.json')
    for key in ['data_root', 'asset_ready_sha256', 'parents', 'initialization', 'batch_size', 'controls',
                'validation_controls_path', 'confirmation_path', 'no_exact_generation', 'test_lock_state']:
        if m.get(key) != base.get(key):
            raise ValueError('Original data/lineage boundary changed: ' + key)
    if m['optimizer'] != base['optimizer'] or m['gate'] != base['gate']:
        raise ValueError('Original optimizer or fixed fitted gate changed')
    expected_objective = objective_manifest({}, p['arms'][arm]['calibration']['coefficients'])
    for key in expected_objective:
        if m.get(key) != expected_objective[key]:
            raise ValueError('Two-head objective/calibration drift: ' + key)
    if (m['family'] != FAMILIES[arm] or m['seed'] != 82 or m['profiles'] != ['native'] or
            m['trainable_parameter_groups'] != GROUPS or m['dual_semantic_prefix'] != PREFIX or
            m.get('conditioning_code_corruption') != base.get('conditioning_code_corruption') or
            m['training_rows'] != 11092 or m['validation_rows'] != 278):
        raise ValueError('Dual-semantic architecture/parameter/seed/data contract drift')
    if m['semantic_targets'] != r['semantic_targets'][arm] or m['semantic_calibration'] != {
            'path': str(OUT / 'calibration.json'), 'sha256': sha(OUT / 'calibration.json')}:
        raise ValueError('Secondary target/static coefficient binding drift')
    if m['sources'] != r['sources'] or m['transformed_main_sha256'] != r['transformed_main_sha256']:
        raise ValueError('Unbound stage sources')
    if m['phase'] != PHASES[index] or m['wandb']['run_id'] != r['wandb'][arm]['run_id']:
        raise ValueError('Independent stage order/stable W&B drift')
    expected = END if index == 3 else [2, 5000, 10000][index]
    ends = [*range(5000, END, 5000), END] if index == 3 else [expected]
    if m['updates'] != expected or m['segment_ends'] != ends or m.get('gate_metric_policy') != \
            'BOTH_legacy_v1_AND_content_v2_original_numeric_gates':
        raise ValueError('Fixed stage budget/gate drift')
    prior = None if index == 0 else {
        'manifest': f"experiment-manifests/{spec['arms'][arm][index-1]}.json",
        'marker': str(ROOT / 'artifacts' / spec['arms'][arm][index-1] / 'gate_pass.json')}
    if m['prerequisite'] != prior or Path(m['artifact_root']) != ROOT / 'artifacts' / eid:
        raise ValueError('Stage predecessor/artifact isolation drift')
    if m['final_test_opened'] or m['confirmation_opened'] or m['worker_proof_sha256'] != sha(OUT / 'proof.json'):
        raise ValueError('Protected scope/proof binding drift')
    validate_future_manifest(m, ROOT)
    validate_clean278_entry(m, r['wandb'][arm]['run_id'])


def register_stages():
    r = verify_registration(check_targets=True)
    p = verify_proof(r)
    first = max(int(path.stem[4:]) for path in (ROOT / 'experiment-manifests').glob('NCM-*.json')
                if path.stem[4:].isdigit()) + 1
    spec = {'status': 'REGISTERED_BEFORE_SCIENTIFIC_FITTING', 'utc': now(), 'arms': {}, 'manifests': {},
            'proof_sha256': sha(OUT / 'proof.json'), 'calibration_sha256': sha(OUT / 'calibration.json')}
    manifests = []
    for arm_index, arm in enumerate(ARMS):
        ids = [f'NCM-{first+4*arm_index+i}' for i in range(4)]
        spec['arms'][arm] = ids
        if any((ROOT / 'artifacts' / eid).exists() for eid in ids):
            raise FileExistsError('Orphan artifact collision; do not reuse fitted state')
        for index, (eid, bid) in enumerate(zip(ids, BASE)):
            m = objective_manifest(copy.deepcopy(read(ROOT / 'experiment-manifests' / f'{bid}.json')),
                                   p['arms'][arm]['calibration']['coefficients'])
            m.update(experiment_id=eid, family=FAMILIES[arm], dual_semantic_arm=arm,
                     dual_semantic_prefix=dict(PREFIX), semantic_targets=r['semantic_targets'][arm],
                     semantic_calibration={'path': str(OUT / 'calibration.json'),
                                           'sha256': sha(OUT / 'calibration.json')},
                     arm_set=ENTRY, artifact_root=str(ROOT / 'artifacts' / eid), sources=r['sources'],
                     principal_change=r['principal_change'], user_authorization=r['authorization'],
                     transformed_main_sha256=r['transformed_main_sha256'],
                     trainable_parameter_groups=list(GROUPS), cache_signals=True, cache_budget_bytes=20 * 1024**3,
                     profiles=['native'], coarse_wandb=None, worker_proof_sha256=sha(OUT / 'proof.json'),
                     training_rows=11092, validation_rows=278, content_metric_version='core_lexical_relational_v2',
                     gate_metric_policy='BOTH_legacy_v1_AND_content_v2_original_numeric_gates',
                     checkpoint_retention=r['retention'], primary_metric=r['primary_metric'],
                     validation_contract_override='user_20261125_clean_278_validation278',
                     epoch_selection_override='experiment-plans/capability_matched_epoch_selection_v2.json')
            m['wandb'].update(r['wandb'][arm], namespace='validation278', expected_rows=278)
            if index == 3:
                m.update(updates=END, segment_ends=[*range(5000, END, 5000), END], full_epochs=40,
                         full_budget_override='User shared-trunk36-slot full40 target; original60000LRhorizon/.1floor. Common34/36/38 and separate40endpoint.')
            m['prerequisite'] = None if index == 0 else {
                'manifest': f'experiment-manifests/{ids[index-1]}.json',
                'marker': str(ROOT / 'artifacts' / ids[index-1] / 'gate_pass.json')}
            validate_future_manifest(m, ROOT)
            validate_clean278_entry(m, r['wandb'][arm]['run_id'])
            manifests.append(m)
    for m in manifests:
        path = ROOT / 'experiment-manifests' / f"{m['experiment_id']}.json"
        write_new(path, m)
        spec['manifests'][m['experiment_id']] = sha(path)
    write_new(OUT / 'scientific_registration.json', spec)
    for m in manifests:
        verify_stage(m)
    return spec


def submit_watch(parent=None):
    s = read(OUT / 'state.json')
    existing = [item['child'] for item in s['successors'] if item['parent'] == parent]
    if existing:
        return existing[0]
    if len(s['watch_jobs']) >= read(OUT / 'registration.json')['max_watch_allocations']:
        raise ValueError('Bounded CPU watch budget exhausted')
    cmd = ['sbatch', '-M', 'htc', '--hold', '--parsable', '--job-name=PNT_ada8_t5seq12_temp16_watch', '--export=ALL']
    if parent is not None:
        cmd += ['--dependency=afterany:' + str(parent)]
    cmd += [CPU_BATCH]
    jid = int(run(cmd).split(';')[0])
    s['watch_jobs'].append(jid)
    s['successors'].append({'parent': parent, 'child': jid})
    save(OUT / 'state.json', s)
    run(['scontrol', '-M', 'htc', 'release', str(jid)])
    return jid


def submit(s, kind, request=None):
    if len(gpu_inventory(ROOT, runner=run)) >= 4:
        return False
    if len(s['jobs']) >= read(OUT / 'registration.json')['max_GPU_allocations']:
        raise ValueError('Bounded GPU request budget exhausted')
    if kind == 'proof':
        if any(job['kind'] == 'proof' for job in s['jobs']):
            raise ValueError('Never silently rerun an existing technical proof')
    else:
        arm = request['arm']
        if any(job['kind'] == 'train' and job['request']['arm'] == arm and
               account(job['job_id'])[0] not in TERMINAL for job in s['jobs']):
            return False
    if shutil.disk_usage(ROOT / 'artifacts').free < 32 * 1024**3:
        raise MemoryError('Atomic two-arm checkpoint reserve unavailable')
    r = verify_registration(check_targets=True)
    for bid in ['NCM-384', 'NCM-408']:
        provenance_verify(ROOT / 'experiment-manifests' / f'{bid}.json')
    if request:
        mp = ROOT / 'experiment-manifests' / f"{request['experiment_id']}.json"
        m = read(mp)
        verify_stage(m)
        provenance_verify(mp)
        if m['dual_semantic_arm'] != request['arm']:
            raise ValueError('Request/manifest arm mismatch')
    else:
        m = None
    env = 'ALL,DUAL_SEMANTIC36_ACTION=' + kind
    if request:
        env += f",PNT_MANIFEST=experiment-manifests/{request['experiment_id']}.json,PNT_FIRST_END={request['end']},PNT_ATTEMPT={request['attempt']}"
    name = 'PNT_ada8_t5seq12_temp16_proof' if kind == 'proof' else 'PNT_ada8_t5seq12_temp16_' + request['experiment_id']
    wall = '04:00:00' if kind == 'proof' else '00:45:00' if m['phase'] == 'smoke' else '08:00:00'
    cmd = ['sbatch', '-M', 'htc', '--hold', '--parsable', '--job-name=' + name,
           '--time=' + wall, '--export=' + env, GPU_BATCH]
    s.update(status='SUBMISSION_IN_PROGRESS', command=cmd)
    save(OUT / 'state.json', s)
    jid = int(run(cmd).split(';')[0])
    entry = {'job_id': jid, 'kind': kind, 'request': copy.deepcopy(request), 'command': cmd}
    s['jobs'].append(entry)
    save(OUT / 'state.json', s)
    detail = run(['scontrol', '-M', 'htc', 'show', 'job', str(jid), '-o'])
    inventory = gpu_inventory(ROOT, runner=run)
    if len(inventory) > 4 or 'JobState=PENDING' not in detail or 'QOS=standard' not in detail:
        raise ValueError('Leave own request held: GPU admission proof failed')
    entry.update(held_detail=detail, resource_proof=inventory)
    save(OUT / 'state.json', s)
    run(['scontrol', '-M', 'htc', 'release', str(jid)])
    s['status'] = 'ACTIVE'
    if request:
        s['arms'][request['arm']]['status'] = 'ACTIVE'
    save(OUT / 'state.json', s)
    return True


def exact_retry_request(job):
    request = dict(job['request'])
    mp = ROOT / 'experiment-manifests' / f"{request['experiment_id']}.json"
    m = read(mp)
    path = OUT / 'allocations' / f"{job['job_id']}.json"
    if path.exists():
        allocation = read(path)
        if allocation['manifest_sha256'] != sha(mp) or allocation['registration_sha256'] != sha(OUT / 'registration.json'):
            raise ValueError('Foreign failed allocation receipt')
        target = allocation.get('current_end') or allocation.get('last_completed_end') or request['end']
        if target not in m['segment_ends'] or target < request['end']:
            raise ValueError('Invalid resident retry boundary')
        request['end'] = target
    resume = Path(m['artifact_root']) / 'resume.pt'
    if not resume.exists():
        raise ValueError('Infrastructure retry requires an exact own full-state checkpoint')
    from brainncm.checkpoint_metadata_20261128 import read_metadata
    metadata, _ = read_metadata(resume)
    if metadata['manifest_sha256'] != sha(mp) or not 0 <= metadata['state']['update'] <= request['end']:
        raise ValueError('Retry would rewind or change saved own state')
    request['attempt'] = 2
    return request


def process_arm(s, arm, spec):
    lane = s['arms'][arm]
    own = [job for job in s['jobs'] if job['kind'] == 'train' and job['request']['arm'] == arm]
    if not own:
        return False
    job = own[-1]
    status, code = account(job['job_id'])
    lane['accounting'] = {'job_id': job['job_id'], 'status': status, 'exitcode': code}
    if status not in TERMINAL:
        return True
    if job['job_id'] in s['processed']:
        return False
    if (status, code) != ('COMPLETED', '0:0'):
        if status in RETRY and job['request']['attempt'] == 1:
            lane.update(status='READY', next_request=exact_retry_request(job))
        else:
            lane.update(status='STOPPED_EXECUTION_FAILURE', reason={'scheduler': status, 'exitcode': code}, next_request=None)
    else:
        mp = ROOT / 'experiment-manifests' / f"{job['request']['experiment_id']}.json"
        m = read(mp)
        a = read(OUT / 'allocations' / f"{job['job_id']}.json")
        if (a['job_id'] != job['job_id'] or a['manifest_sha256'] != sha(mp) or
                a['registration_sha256'] != sha(OUT / 'registration.json') or
                a['status'] not in ['COMPLETED_STAGE', 'COMPLETED_ALLOCATION_BOUNDARY']):
            raise ValueError('Foreign or incomplete allocation receipt')
        end = a['last_completed_end']
        marker = Path(m['artifact_root']) / ('result.json' if m['phase'] != 'full' or end == END else f'SEGMENT_{end:06d}.json')
        rec = read(marker)
        if rec['manifest_sha256'] != sha(mp) or rec['update'] != end or end not in m['segment_ends']:
            raise ValueError('Completion marker identity/boundary differs')
        if m['phase'] == 'full':
            if end == END:
                if rec['status'] != 'COMPLETED_FIXED40':
                    raise ValueError('Invalid fixed40 completion')
                lane.update(status='COMPLETED_FIXED40', next_request=None)
            else:
                if rec['status'] != 'SEGMENT_COMPLETE':
                    raise ValueError('Uncommitted full-training segment')
                nxt = m['segment_ends'][m['segment_ends'].index(end) + 1]
                lane.update(status='READY', next_request={'arm': arm, 'experiment_id': m['experiment_id'], 'end': nxt, 'attempt': 1})
        elif rec['status'] == 'COMPLETED_FAILED_GATE':
            lane.update(status='COMPLETED_FAILED_GATE', next_request=None)
        elif rec['status'] != 'PASSED' or rec.get('early_capacity_pass') or end != m['updates']:
            raise ValueError('Original fixed fitted gate incomplete or invalid')
        else:
            ids = spec['arms'][arm]
            nxt = ids[ids.index(m['experiment_id']) + 1]
            nm = read(ROOT / 'experiment-manifests' / f'{nxt}.json')
            lane.update(status='READY', next_request={'arm': arm, 'experiment_id': nxt,
                                                     'end': nm['segment_ends'][0], 'attempt': 1})
        lane['last_record'] = rec
    s['processed'].append(job['job_id'])
    save(OUT / 'state.json', s)
    return False


def route():
    verify_registration()
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = read(OUT / 'state.json')
        if s['status'] in STOPPED:
            return
        try:
            if s['status'] == 'SUBMISSION_IN_PROGRESS':
                raise ValueError('Ambiguous submission: inspect without duplication')
            proof_jobs = [job for job in s['jobs'] if job['kind'] == 'proof']
            if not proof_jobs:
                if not submit(s, 'proof'):
                    s['status'] = 'WAITING_FOR_GPU_CAP'
                save(OUT / 'state.json', s)
                return
            proof_job = proof_jobs[-1]
            status, code = account(proof_job['job_id'])
            if status not in TERMINAL:
                return
            if (status, code) != ('COMPLETED', '0:0'):
                s.update(status='STOPPED_EXECUTION_FAILURE', reason={'proof_scheduler': status, 'exitcode': code})
                save(OUT / 'state.json', s)
                return
            if not (OUT / 'scientific_registration.json').exists():
                spec = register_stages()
                for arm in ARMS:
                    s['arms'][arm] = {'status': 'READY', 'next_request': {
                        'arm': arm, 'experiment_id': spec['arms'][arm][0], 'end': 2, 'attempt': 1}}
                s['processed'].append(proof_job['job_id'])
                save(OUT / 'state.json', s)
            spec = read(OUT / 'scientific_registration.json')
            for eid, digest in spec['manifests'].items():
                if sha(ROOT / 'experiment-manifests' / f'{eid}.json') != digest:
                    raise ValueError('Scientific manifest drift: ' + eid)
            active = {arm for arm in ARMS if process_arm(s, arm, spec)}
            for arm in ARMS:
                lane = s['arms'][arm]
                if arm in active or not lane.get('next_request') or lane['status'] in ARM_STOPPED:
                    continue
                if submit(s, 'train', lane['next_request']):
                    active.add(arm)
            if active:
                s['status'] = 'ACTIVE'
            elif all(lane['status'] in ARM_STOPPED for lane in s['arms'].values()):
                s['status'] = 'COMPLETED_FIXED40' if all(lane['status'] == 'COMPLETED_FIXED40' for lane in s['arms'].values()) else 'FINISHED_WITH_FAILURE'
            else:
                s['status'] = 'WAITING_FOR_GPU_CAP'
            save(OUT / 'state.json', s)
        except Exception as exc:
            s.update(status='BLOCKED', reason=repr(exc))
            s['events'].append({'utc': now(), 'error': repr(exc)})
            save(OUT / 'state.json', s)
            raise


def watch():
    verify_registration()
    current = int(os.environ['SLURM_JOB_ID'])
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read(OUT / 'state.json')['status'] in STOPPED:
            return
        # Successor is committed before any scientific admission can occur.
        successor = submit_watch(current)
    start = time.monotonic()
    while time.monotonic() - start < 55 * 60:
        route()
        s = read(OUT / 'state.json')
        save(OUT / 'progress.json', {'utc': now(), 'status': s['status'], 'reason': s.get('reason'),
                                    'arms': s['arms'], 'last_jobs': s['jobs'][-2:], 'successor': successor})
        if s['status'] in STOPPED:
            # The already queued own CPU successor exits on terminal state.
            # Never cancel or revive another campaign's jobs.
            return
        time.sleep(15)


if __name__ == '__main__':
    {'register': register, 'watch': watch, 'route': route}[sys.argv[1]]()
