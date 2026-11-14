#!/usr/bin/env python3
"""Build immutable manifests for the paired natural-mixture/indicator arms."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/data/engs-pnpl/glandau/BrainNCM')
CAMPAIGN = 'sherlock_moth_indicator_v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def build_manifests():
    sources = ['scripts/train_dataset_indicator.py', 'scripts/evaluate_dataset_indicator.py',
        'scripts/validate_dataset_indicator.py', 'scripts/register_dataset_indicator.py',
        'scripts/submit_dataset_indicator.py', 'brainncm/dataset_indicator.py',
        'brainncm/wandb_validation_contract.py', 'submit-jobs/dataset_indicator.sbatch',
        'experiment-manifests/sherlock_moth_indicator_v1.contract.md',
        'scripts/check_dataset_indicator_cpu.py']
    source_parents = {f'indicator_source_{i}': {'path':str(REMOTE / name),
        'sha256':sha(ROOT / name), 'required_now':True} for i,name in enumerate(sources)}
    result = {}
    for enabled, first, full_id, key in [(False,113,116,'interleaved'),(True,117,120,'indicator')]:
        for offset, baseline_number in enumerate(range(109,113)):
            baseline_path=ROOT / f'experiment-manifests/NCM-{baseline_number:03d}.json'
            m=copy.deepcopy(json.loads(baseline_path.read_text()))
            number=first+offset; eid=f'NCM-{number:03d}'
            m.update(experiment_id=eid,campaign=CAMPAIGN,registration_date='2026-10-30',
                status='REGISTERED',artifact_root=str(REMOTE/'artifacts'/eid),
                principal_change=('Add a binary learned dataset indicator to the unchanged natural mixture.' if enabled else
                    'Operational replacement of unstarted interleaved arm: correct prerequisite markers and shared W&B identity; training science unchanged.'),
                baseline=('NCM-113/114/115/116 identical natural-mixture comparator' if enabled else 'NCM-109/110/111/112 immutable registered recipe'),
                question='Does explicit dataset identity improve the natural Sherlock/MOTH mixture on Sherlock400?',
                conditioning={'dataset_indicator':enabled,'dataset_ids':{'Sherlock':0,'MOTH':1},
                    'indicator_shape':[2,16,384] if enabled else None,
                    'initialization':'zeros, consumes no RNG',
                    'indicator_kept_for_all_controls':True,
                    'source':'audited dataset membership only'},
                user_authorization='2026-10-30: run the indicator experiment and update the interleaved arm; no50/50 sampler.')
            m['parents'].update(source_parents)
            m['parents']['mixed_selection_ready']={'path':str(REMOTE/'artifacts/NCM-108/READY.json'),
                'sha256':'73317997230ea4218a3480cfc99eb148379391162c5d2ae784c566769af3688d','required_now':True}
            m['parents']['registered_comparator_manifest']={'path':str(REMOTE/'experiment-manifests'/baseline_path.name),
                'sha256':sha(baseline_path),'required_now':True}
            if enabled:m['trainable_parameters'].append('dataset indicator bias inside bridge optimizer group')
            phase=['smoke','capacity4','capacity32','full'][offset]
            m['wandb']={'entry_role':'shared_experiment_run','project':'Principled_BrainNCM',
                'entity':'giladland-university-of-oxford','group':'ncm095-unified-validation-trajectories',
                'experiment_key':f'sherlock_moth_{key}_s82','run_id':f'ncm{full_id}-sherlock-moth-{key}-s82',
                'run_name':f'Sherlock + MOTH | {key} | seed82','schema':'validation400_simple_v1',
                'phase':phase,'resume':'allow_exact_identity_only','publish_gate_trajectory':False}
            if phase=='full':m['wandb'].update(trajectory_panel='validation400',trajectory_frequency='every_complete_epoch')
            pred='NCM-108' if offset==0 else f'NCM-{number-1:03d}'
            marker='READY.json' if offset==0 else 'SMOKE_PASSED.json' if offset==1 else 'PASSED_FITTED.json'
            status='PASSED' if offset==0 else 'SMOKE_PASSED' if offset==1 else 'PASSED_FITTED'
            m['runtime_prerequisite']={'experiment_id':pred,'marker':str(REMOTE/'artifacts'/pred/marker),'allowed_status':[status]}
            m['data']['sampling']='one seed82+epoch randperm over natural union; no replacement or weighting'
            m['data']['text_overlap_audit']={
                'reference':'NCM-108 immutable mixed-training audit and READY receipt',
                'ready_sha256':'73317997230ea4218a3480cfc99eb148379391162c5d2ae784c566769af3688d',
                'moth_training_vs_sherlock400_exact_rows':0,
                'moth_training_vs_sherlock400_eightgram_rows':0,
                'policy':'retain all400 registered rows; never filter based on generations'}
            m['checkpoint_policy']='complete model/optimizer/scheduler/RNG/sampler/cursor every250 updates and epoch boundaries; last checkpoint preserved'
            m['source_revision']='working-tree source files individually SHA256-bound; see parents'
            m['evidence_label']='HISTORICALLY_EXPOSED_DATASET_INDICATOR_COMPARISON'
            result[eid]=m
    return result

if __name__=='__main__':
    print(json.dumps(build_manifests(),indent=2,sort_keys=True))
