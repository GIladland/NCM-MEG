#!/usr/bin/env python3
"""Freeze the requested60-epoch exact-state continuation before submission."""
import datetime
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from submit_joint_lexical import save
from validate_clean_direct import sha
OUT=ROOT/'campaign-status/clean_direct_extension60_20261106'


def main():
    target=ROOT/'experiment-manifests/NCM-205.json'
    if target.exists() or (OUT/'registration.json').exists():raise FileExistsError('Extension already registered')
    parent=ROOT/'experiment-manifests/NCM-204.json';base=json.loads(parent.read_text())
    m=json.loads(parent.read_text());now=datetime.datetime.now(datetime.timezone.utc)
    science=['scripts/clean_direct_extension_support.py','scripts/run_clean_direct_extension.py',
        'submit-jobs/clean_direct_extension.sbatch']
    operations=['scripts/register_clean_direct_extension.py','scripts/submit_clean_direct_extension.py',
        'scripts/watch_clean_direct_extension.py','scripts/watch_ncm204_tracking.py',
        'scripts/start_ncm204_early_transition.py','tests/test_clean_direct_extension.py',
        'scripts/submit_joint_lexical.py','scripts/supervise_registered_overnight.py']
    m.update(experiment_id='NCM-205',campaign='clean_direct_extension60_v1',status='REGISTERED',
        registration_date=now.isoformat(),user_authorization='User: we should probably train until60 epochs, maybe more; are we on the way for that?',
        stage='3-direct-extension60epochs',principal_change='Continue same clean direct arm from preserved60000-update endpoint to60 complete epochs; no LR restart or earlier-path change.',
        baseline='NCM-204 exact completed60000-update state; continuation, not an independent seed.',
        artifact_root='/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-205')
    m['initialization']={'kind':'exact_full_state_continuation','parent':'NCM-204 completed60000-update state',
        'ancestral_initialization':base['initialization'],'foreign_fitted_ancestors_allowed':False}
    m['completion_gate']={'optimizer_updates':84900,'early_stopping':False,'evaluation_updates':[]}
    m['scheduler_segments']={'segment_end_updates':[65000,70000,75000,80000,84900],
        'qos':'standard','resource_lane':'serial_after_NCM204_exact60k_tail'}
    m['lineage_parent']={'experiment_id':'NCM-204','manifest':str(parent).replace(str(ROOT),'/data/engs-pnpl/glandau/BrainNCM'),
        'manifest_sha256':sha(parent),'resume':'/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-204/resume.pt',
        'result':'/data/engs-pnpl/glandau/BrainNCM/artifacts/NCM-204/result.json'}
    m['runtime_prerequisite']={'marker':m['lineage_parent']['result'],'experiment_id':'NCM-204',
        'allowed_status':['COMPLETED_HISTORICAL_DIAGNOSTIC'],'required_update':60000}
    m['extension']={'original_cosine_horizon_updates':60000,'completed_epoch_target':60,
        'updates_per_complete_epoch':1415,'additional_updates':24900,'absolute_endpoint':84900,
        'post60000_lr_policy':'Hold original minimum ratio0.1; never restart or stretch original cosine schedule.',
        'checkpoint_fingerprint_policy':'Seal completed parent bytes before any continuation update; verify parent manifest, exact cursor and completed result.',
        'original60000_endpoint_preserved':True,'independent_replication':False,
        'beyond60_epochs_authorized':False,'same_wandb_arm_continuation':True}
    m['sources'].update({p:sha(ROOT/p) for p in science})
    m['selection_rule']='Fixed60 complete epochs. Preserve and report original60000 endpoint and extended endpoint; never choose the more favorable endpoint.'
    m['evidence_label']='EXACT_CLEAN_LOCAL_LINEAGE_CONTINUATION_DEVELOPMENT_EXPOSED_CAPACITY32_INCOMPLETE_PUBLIC_PRETRAINING_UNKNOWN'
    save(target,m)
    sources={**m['sources'],**{p:sha(ROOT/p) for p in operations}}
    r={'registered_at_utc':now.isoformat(),'authorization':m['user_authorization'],
        'manifest_sha256':sha(target),'parent_manifest_sha256':sha(parent),'source_sha256':sources,
        'parent_endpoint_required':60000,'target_completed_epochs':60,'absolute_target_updates':84900,
        'additional_updates':24900,'preserve_original60000_endpoint':True,
        'learning_rate_policy':m['extension']['post60000_lr_policy'],
        'future_parent_checkpoint_fingerprint':'Deferred until parent exists; mandatory runtime seal before scientific updates.',
        'max_gpu_lanes':4,'max_infrastructure_retries_per_segment':1,'standard_qos_only':True,
        'same_actual_wandb_entry':m['wandb']['run_id'],'no_new_independent_full_training_entry':True,
        'final_test_opened':False}
    save(OUT/'registration.json',r)
    tracking={'registered_at_utc':now.isoformat(),'expires_at_utc':(now+datetime.timedelta(hours=48)).isoformat(),
        'authorization':m['user_authorization']+' Prior user: keep track.',
        'source_sha256':sources,'manifest_sha256':{str(p):sha(ROOT/p) for p in [
            Path('experiment-manifests/NCM-055.json'),Path('experiment-manifests/NCM-069.json'),
            Path('experiment-manifests/NCM-204.json'),Path('experiment-manifests/NCM-205.json')]},
        'duration_control_sha256':m['parents']['duration_control']['sha256'],
        'windows':24,'observations_per_window':6,'interval_seconds':600,
        'protocol_status':m['protocol_status']+'; exact continuation to60 epochs',
        'comparison_caveats':['Original comparators retain inherited NCM034 contamination.',
            'NCM069 corrected deterministic epochs43-50 are used only where the update and ordered400 rows match.',
            'Archived NCM055 has active inference dropout; never splice into a corrected deterministic trajectory.',
            'Bridge/NCM learning rates differ10x from original; continuation is not a leakage-only ablation.'],
        'gpus':0,'new_generations':0,'scientific_job_mutations':0,'final_test_opened':False}
    save(OUT/'tracking/registration.json',tracking)
    print(json.dumps({'registered':'NCM-205','parent':'NCM-204 completed60000','target_epochs':60,
        'target_updates':84900,'manifest_sha256':sha(target)}))


if __name__=='__main__':main()
