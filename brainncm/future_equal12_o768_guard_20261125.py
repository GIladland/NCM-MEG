"""Fail-closed guard for an as-yet-unregistered equal-budget O768 candidate.

These checks supplement, never replace, the original full MEG provenance guard,
worker source checks and scientific registration. This module does not create
any registration, data, receipt, W&B entry or scheduler request.
"""
import hashlib
import json
import re
from pathlib import Path


TRAINER = 'scripts/train_future_equal12_o768_20261125.py'
RUNTIME = 'brainncm/future_o768_equal_12_20261125.py'
GUARD = 'brainncm/future_equal12_o768_guard_20261125.py'
SCHEMA = 'future_equal_o768_12_12_v1'
CHECKS = (
    'full_original_ancestor_canonical_window_and_normalization_audit',
    'released_initialization_only_and_independent_stage_restarts',
    'independent_fresh_bridge_and_rng_isolation',
    'eight_ordered_meg_bins_and_24_active_prefix_masks',
    'train32_meg_or_registered_control_generation_only',
    'training_p05_clean_labels_and_eval_without_corruption',
    'conformer_bridge_decoder_gradients_and_frozen_vq',
    'two_update_checkpoint_optimizer_scheduler_and_rng_reload',
    'all_controls_and_nine_level_loss_telemetry',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_manifest(manifest, root, baseline, transformed_source):
    """Validate future-only bindings after the unchanged ancestry guard.

    No receipt for these checks exists as of preparation. A registered training
    stage must fail closed until a real training-only worker proves every check.
    """
    if not re.fullmatch(r'NCM-\d{3,}', str(manifest.get('experiment_id', ''))):
        raise ValueError('Invalid experiment identity')
    if manifest.get('family') != 'O768_EQUAL12_CC05_NOAUX' or manifest.get('seed') != 82:
        raise ValueError('Incorrect balanced family or seed')
    allocation = manifest.get('balanced_prefix')
    expected = {'schema': SCHEMA, 'semantic_tokens': 12, 'temporal_tokens': 12,
                'input_temporal_bins': 8, 'temporal_hidden': 768,
                'temporal_mode': 'mixed', 'prefix_length': 512}
    if allocation != expected:
        raise ValueError('Balanced architecture is not explicitly bound')
    for key in ('data_root', 'asset_ready_sha256', 'parents', 'initialization',
                'ADA_supervision', 'conditioning_code_corruption', 'batch_size',
                'optimizer', 'training_rows', 'validation_rows', 'controls',
                'test_lock_state', 'confirmation_path', 'no_exact_generation'):
        if manifest.get(key) != baseline.get(key):
            raise ValueError('Reference data/objective/initialization drift: ' + key)
    if (manifest.get('strict_weight') != 0 or manifest.get('profiles') != ['native'] or
        manifest.get('trainable_parameter_groups') != ['conformer', 'bridge', 'decoder']):
        raise ValueError('No-aux objective or trainable groups drifted')
    if manifest.get('final_test_opened') is not False or manifest.get('confirmation_opened') is not False:
        raise ValueError('Protected data scope is not closed')
    phases = {'smoke': (2, None), 'capacity4': (5000, {'F1_min': .8, 'margin_min': .5}),
              'capacity32': (10000, {'F1_min': .5, 'margin_min': .25}), 'full': (83220, None)}
    phase = manifest.get('phase')
    if phase not in phases or manifest.get('updates') != phases[phase][0] or manifest.get('gate') != phases[phase][1]:
        raise ValueError('Independent stage budget or fitted gate drifted')
    expected_ends = baseline['segment_ends'] if phase == 'full' else [phases[phase][0]]
    if manifest.get('segment_ends') != expected_ends:
        raise ValueError('Original segment boundaries changed')
    if (phase == 'smoke') != (manifest.get('prerequisite') is None):
        raise ValueError('Independent gate prerequisite missing or unexpected')
    expected_artifact = root / 'artifacts' / manifest['experiment_id']
    if Path(manifest.get('artifact_root', '')) != expected_artifact:
        raise ValueError('Experiment artifact root is not isolated')
    if phase != 'smoke':
        prerequisite = manifest['prerequisite']
        previous_path = (root / prerequisite['manifest']).resolve()
        if not previous_path.is_relative_to((root / 'experiment-manifests').resolve()) or not previous_path.is_file():
            raise ValueError('Prior stage manifest missing or outside registry')
        previous = json.loads(previous_path.read_text())
        predecessor = {'capacity4': 'smoke', 'capacity32': 'capacity4', 'full': 'capacity32'}[phase]
        if (previous.get('phase') != predecessor or previous.get('family') != manifest['family'] or
            previous.get('seed') != manifest['seed'] or previous.get('balanced_prefix') != allocation or
            previous.get('data_root') != manifest['data_root'] or
            previous.get('wandb', {}).get('run_id') != manifest.get('wandb', {}).get('run_id') or
            previous.get('experiment_id') == manifest['experiment_id'] or
            Path(prerequisite['marker']) != Path(previous.get('artifact_root', '')) / 'gate_pass.json'):
            raise ValueError('Prior independent stage is not the matching balanced arm')
    if manifest.get('transformed_main_sha256') != hashlib.sha256(transformed_source.encode()).hexdigest():
        raise ValueError('Original instrumented training source drifted')
    sources = manifest.get('sources', {})
    for rel, digest in baseline['sources'].items():
        if sources.get(rel) != digest:
            raise ValueError('Original source dependency changed: ' + rel)
    for rel in (TRAINER, RUNTIME, GUARD):
        path = root / rel
        if not path.is_file() or sources.get(rel) != sha(path):
            raise ValueError('New source is not hash-bound: ' + rel)
    telemetry = manifest.get('loss_telemetry', {})
    if telemetry.get('trainer_source') != TRAINER:
        raise ValueError('Loss telemetry not bound to balanced trainer')
    wandb = manifest.get('wandb', {})
    if (not wandb.get('run_id') or wandb.get('run_id') == baseline['wandb']['run_id'] or
        wandb.get('project') != baseline['wandb']['project'] or wandb.get('expected_rows') != 278):
        raise ValueError('A distinct stable validation W&B identity is required')
    # Explicit user override on 2026-11-25 applies to the new 12/12 arms.
    if manifest.get('validation_rows') != 278 or manifest.get('validation_contract_override') != 'user_20261125_clean_278_validation278':
        raise ValueError('Missing explicit 278-row validation contract override')
    objective = manifest.get('validation_objective_telemetry', {})
    if objective != {'schema':'equal12_dev_objective_v1','contrastive_batch_size':8,'temperature':0.07,'epoch_namespace':'validation_objective','all_components_required':True}:
        raise ValueError('Full development objective telemetry not registered')
    proof = manifest.get('balanced_training_only_preflight', {})
    path = (root / str(proof.get('path', ''))).resolve()
    if not path.is_relative_to((root / 'campaign-status').resolve()) or not path.is_file():
        raise ValueError('Training-only worker preflight receipt missing')
    if sha(path) != proof.get('sha256'):
        raise ValueError('Training-only worker preflight receipt changed')
    receipt = json.loads(path.read_text())
    if (receipt.get('schema') != 'equal12_o768_training_only_preflight_v1' or
        receipt.get('status') != 'PASSED' or receipt.get('protected_opened') is not False or
        receipt.get('development_opened') is not False or receipt.get('seed') != 82 or
        receipt.get('balanced_prefix') != expected):
        raise ValueError('Worker preflight receipt is not valid for this architecture')
    if (receipt.get('source_sha256') != {rel: sources[rel] for rel in (TRAINER, RUNTIME, GUARD)} or
        receipt.get('reference_manifest_sha256') != manifest.get('balanced_reference_manifest_sha256') or
        receipt.get('base_transformed_main_sha256') != manifest['transformed_main_sha256']):
        raise ValueError('Worker preflight receipt source or reference mismatch')
    if any(receipt.get('checks', {}).get(name) != 'PASSED' for name in CHECKS):
        raise ValueError('Worker preflight checks are incomplete')
    return manifest
