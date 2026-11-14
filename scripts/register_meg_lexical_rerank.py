#!/usr/bin/env python3
"""Prepare the fixed paired decoding registrations as an apply_patch payload."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/engs-pnpl/glandau/BrainNCM')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_manifests():
    parent_path=ROOT/'experiment-manifests/NCM-124.json'
    parent=json.loads(parent_path.read_text())
    sources={'ranking_source':'brainncm/lexical_candidate_ranking.py',
             'evaluator':'scripts/evaluate_meg_lexical_rerank.py',
             'validator':'scripts/validate_meg_lexical_rerank.py',
             'snapshot_source':'scripts/seal_content_ranking_checkpoint.py',
             'registration_source':'scripts/register_meg_lexical_rerank.py',
             'launcher':'submit-jobs/meg_lexical_rerank.sbatch',
             'contract':'experiment-manifests/meg_lexical_rerank_v1.contract.md',
             'cfg_helper':'brainncm/soft_prefix_cfg.py',
             'cfg_evaluator_import':'scripts/evaluate_soft_prefix_cfg.py',
             'parent_manifest':'experiment-manifests/NCM-124.json'}
    files={}
    for number in [136,137]:
        lexical=number==137
        m=copy.deepcopy(parent)
        run_id=f'ncm{number}-'+('meg-lexical-rank-s82' if lexical else 'code-repeat-rank-s82')
        m.update(experiment_id=f'NCM-{number}',campaign='meg_lexical_rerank_v1',
                 registration_date='2026-11-02',stage='frozen-decoding-snapshots',
                 status='REGISTERED_NOT_SUBMITTED',artifact_root=str(REMOTE/f'artifacts/NCM-{number}'),
                 parent_experiment_id='NCM-124',parent_manifest_sha256=sha(parent_path),
                 question='Does direct use of frozen MEG-predicted lexical evidence recover content without renewed collapse?',
                 principal_change=('Add frozen MEG lexical evidence to the identical code/repetition-ranked CFG candidate pool.' if lexical else
                                   'Replace ordinary greedy selection with fixed CFG candidate pool ranked by conditional code likelihood and repetition.'),
                 baseline='NCM-136 same candidates without lexical term; identical-checkpoint greedy and fixed direct epoch44 also retained.' if lexical else
                          'Ordinary greedy from the identical frozen NCM-124 checkpoint; direct epoch44 secondary.',
                 optimizer={'optimizer_updates':0},trainable_parameters=[],
                 frozen_parameters=['sealed NCM-124 conformer','sealed NCM-124 bridge','sealed NCM-124 NCM transformer',
                                    'sealed NCM-124 strict-word head','NCM-034 VQ decoder/codebooks/tokenizer'],
                 parent_gate_policy='Inherit completed NCM-121/122/123 gates; new training-only32-row all-condition code/decision reload gate before any development generation.',
                 initialization={'kind':'frozen_full_training_state','updates':[30000,60000],'capacity_weights_promoted':False},
                 objective={'kind':'frozen_decoding_no_training'},
                 completion_gate={'checkpoint_updates':[30000,60000],'train_only_reload_required':True,
                                  'all_six_conditions':True,'rows_per_checkpoint':400,'subset_rows':94},
                 success_gate={'formal_stage3_pass':False,'primary_endpoint':'60000 strict F1 minus strongest registered control',
                               'joint_direct_challenge_required':True},
                 selection_rule='Fixed60000 endpoint;30000 prespecified intermediate; no selection/tuning by any development outcome.',
                 text_exposure_policy='Training-derived vocabulary only. References scorer-only. Candidate builder accepts predicted MEG and generated codes only. No retrieval, target codes, exact ADA or target lengths.',
                 user_authorization='2026-11-02 user authorizes creative next experiments and execution to improve matches and non-collapse.',
                 runtime_sources={'trainer':None,'evaluator':'scripts/evaluate_meg_lexical_rerank.py','validator':'scripts/validate_meg_lexical_rerank.py'},
                 decoding={'checkpoint_updates':[30000,60000],'cfg_scales':[0.,.5,1.,2.],
                           'code_weight':.25,'repetition_weight':1.,'lexical_weight':1. if lexical else 0.,
                           'lexical_reference':'head_on_training_mean_prediction','pool_size':4,'tie_break':'earliest_scale',
                           'prediction_batch_size':16,'generation_batch_size':16,'target_inputs':False},
                 scheduler_segments={'max_campaign_gpus':4,'qos':'standard','fixed_decoding_checkpoints':[30000,60000]},
                 scheduling={'submitted':False,'gpu_jobs_shared_with_paired_arm':True,'wall_time':'04:00:00'},
                 prerequisites={'parent_capacity4':'NCM-122 PASSED_FITTED','parent_capacity32':'NCM-123 PASSED_FITTED',
                                'per_checkpoint_snapshot':'hash-sealed exact NCM-124 update30000/60000 after successful source allocation'},
                 runtime_prerequisite={'experiment_id':'NCM-123','marker':str(REMOTE/'artifacts/NCM-123/PASSED_FITTED.json'),
                                       'allowed_status':['PASSED_FITTED']})
        m.pop('checkpoint_interval_updates',None)
        m['held_diagnostic']={'full_rows':400,'subset_rows':94,'schedule':'fixed frozen optimizer updates30000 and60000',
                              'selection_role':'no outcome-dependent checkpoint/scale/weight selection'}
        m['seeds']['decoding']='deterministic CFG candidates0,.5,1,2; stable earliest-scale ties'
        for key,relative in sources.items():
            m['parents'][key]={'path':str(REMOTE/relative),'sha256':sha(ROOT/relative),'required_now':True}
        m['wandb'].update(run_id=run_id,experiment_key=run_id,
            run_name='Sherlock | frozen MEG lexical candidate ranking | seed82' if lexical else 'Sherlock | candidate code/repetition control | seed82',
            phase='frozen_decoding_snapshots',trajectory_frequency='fixed_checkpoint_updates',step_metric='checkpoint_update',
            publish_gate_trajectory=False)
        files[f'experiment-manifests/NCM-{number}.json']=json.dumps(m,indent=2,sort_keys=True)+'\n'
    return files


if __name__=='__main__':
    print('*** Begin Patch')
    for relative,content in build_manifests().items():
        if (ROOT/relative).exists(): raise FileExistsError(relative)
        print('*** Add File: '+relative)
        print('\n'.join('+'+line for line in content.splitlines()))
    print('*** End Patch')
