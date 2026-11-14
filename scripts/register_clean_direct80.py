#!/usr/bin/env python3
"""Preregister the explicitly requested80-epoch exact continuation."""
import datetime
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from clean_direct80_support import OUT, START, TARGET, ENDS
from validate_clean_direct import sha
from submit_joint_lexical import save


def main():
    target = ROOT / 'experiment-manifests/NCM-226.json'
    if target.exists() or (OUT / 'registration.json').exists():
        raise FileExistsError('Immutable80-epoch registration already exists')
    from clean_direct_extension_support import validate
    parent = ROOT / 'experiment-manifests/NCM-205.json'; base = validate(parent, pending=False)
    result = json.loads(Path(base['artifact_root'], 'result.json').read_text())
    if result['status'] != 'COMPLETED_HISTORICAL_DIAGNOSTIC' or result['updates_completed'] != START or result['manifest_sha256'] != sha(parent):
        raise ValueError('60-epoch endpoint incomplete or wrong lineage')
    now = datetime.datetime.now(datetime.timezone.utc)
    auth = 'User: continue beyond60 epochs, maybe to80 or more, to inspect collapse. Register a fixed80-epoch endpoint now; beyond80 deferred.'
    m = json.loads(parent.read_text())
    m.update(experiment_id='NCM-226', campaign='clean_direct80_v1', status='REGISTERED', registration_date=now.isoformat(),
        user_authorization=auth, stage='3-direct-extension80epochs',
        principal_change='Continue exactly the clean direct205 state from60 to80 complete epochs, fixed original LR floor; no other recipe change.',
        baseline='Preserved NCM20584900/update60 complete epochs; same arm, not a new independent seed.',
        artifact_root=str(ROOT / 'artifacts/NCM-226'))
    m['initialization'] = {'kind': 'exact_full_state_continuation', 'parent': 'NCM-205 completed84900-update60-epoch state',
        'ancestral_initialization': base['initialization'], 'foreign_fitted_ancestors_allowed': False}
    m['lineage_parent'] = {'experiment_id': 'NCM-205', 'manifest': str(parent), 'manifest_sha256': sha(parent),
        'resume': str(ROOT / 'artifacts/NCM-205/resume.pt'), 'result': str(ROOT / 'artifacts/NCM-205/result.json')}
    m['runtime_prerequisite'] = {'experiment_id': 'NCM-205', 'marker': m['lineage_parent']['result'],
        'allowed_status': ['COMPLETED_HISTORICAL_DIAGNOSTIC'], 'required_update': START, 'required_completed_epochs': 60}
    m['completion_gate'] = {'optimizer_updates': TARGET, 'early_stopping': False, 'evaluation_updates': []}
    m['scheduler_segments'] = {'segment_end_updates': ENDS[1:], 'qos': 'standard', 'resource_lane': 'new80epoch lane before pending200, all original200 prerequisites retained'}
    m['extension'] = {'original_cosine_horizon_updates': 60000, 'completed_epoch_target': 80,
        'updates_per_complete_epoch': 1415, 'additional_updates': TARGET-START, 'absolute_endpoint': TARGET,
        'post60000_lr_policy': 'Hold original minimum ratio0.1; no restart or retrospective stretching.',
        'checkpoint_fingerprint_policy': 'Mandatory exact84900/epoch60/cursor0 parent seal before updates; preserve parent with hardlink and atomic child saves.',
        'original60000_endpoint_preserved': True, 'original60_epoch_endpoint_preserved': True,
        'independent_replication': False, 'same_wandb_arm_continuation': True, 'beyond80_epochs_authorized': False}
    m['selection_rule'] = 'Fixed80 completed epochs; preserve every original60k/60epoch endpoint and every native epoch. Report collapse, both F1s and all control uplifts jointly; no early stopping or automatic extension.'
    science = ['scripts/clean_direct80_support.py', 'scripts/run_clean_direct80.py', 'submit-jobs/clean_direct80.sbatch']
    operations = ['scripts/register_clean_direct80.py', 'scripts/submit_clean_direct80.py', 'scripts/watch_clean_direct80.py', 'tests/test_clean_direct80.py']
    m['sources'].update({p: sha(ROOT / p) for p in science})
    save(target, m)
    r = {'registered_at_utc': now.isoformat(), 'authorization': auth, 'manifest_sha256': sha(target),
        'parent_manifest_sha256': sha(parent), 'source_sha256': {**m['sources'], **{p: sha(ROOT / p) for p in operations}},
        'parent_endpoint_required': START, 'target_completed_epochs': 80, 'absolute_target_updates': TARGET,
        'additional_updates': TARGET-START, 'preserve_original60k_and60epoch_endpoints': True,
        'same_actual_wandb_entry': m['wandb']['run_id'], 'no_new_independent_training_entry': True,
        'resources': {'max_gpu_lanes': 4, 'qos': 'standard', 'wall_hours_per_segment_attempt': 6,
            'max_infrastructure_retries_per_segment': 1, 'retry_states': ['TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL'],
            'pending_resource_successor': 9291418, 'successor_scientific_prerequisite_unchanged': 'NCM199 PASSED_FITTED',
            'minimum_submission_free_GiB': 12, 'worker_atomic_save_floor_GiB': 5},
        'observer': {'windows': 24, 'observations_per_window': 6, 'interval_seconds': 600,
            'expires_at_utc': (now + datetime.timedelta(hours=48)).isoformat(), 'gpus': 0,
            'saved_artifacts_only': True, 'scientific_job_mutations': 0},
        'public_pretraining_text_exposure': 'UNKNOWN', 'final_test_opened': False}
    save(OUT / 'registration.json', r)
    print(json.dumps({'status': 'REGISTERED', 'experiment_id': 'NCM-226', 'target_epochs': 80,
        'target_updates': TARGET, 'same_wandb_arm': m['wandb']['run_id']}))


if __name__ == '__main__':
    main()
