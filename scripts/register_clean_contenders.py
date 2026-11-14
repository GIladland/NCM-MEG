#!/usr/bin/env python3
"""Register bounded loss recoveries and three clean frozen decoding arms."""
import copy
import datetime
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import OUT,audit_parent
from validate_clean_direct import sha
from submit_joint_lexical import save
REMOTE='/data/engs-pnpl/glandau/BrainNCM'


def main():
    if (OUT/'registration.json').exists() or any((ROOT/f'experiment-manifests/NCM-{n}.json').exists() for n in [206,207,208]):
        raise FileExistsError('Immutable clean contenders already registered')
    ids=[191,192,195,196,199,200,204]
    audits=[audit_parent(ROOT/f'experiment-manifests/NCM-{n}.json',pending=True) for n in ids]
    sources=['scripts/clean_contender_support.py','scripts/run_clean_loss_guarded.py','scripts/evaluate_clean_coarse.py',
        'scripts/register_clean_contenders.py','scripts/submit_clean_contenders.py','scripts/watch_clean_contenders.py',
        'submit-jobs/clean_loss_guarded.sbatch','submit-jobs/clean_coarse.sbatch','submit-jobs/watch_clean_contenders.sbatch',
        'tests/test_clean_contenders.py','scripts/archive_clean_contender_prelaunch.py','scripts/cleanup_clean_gate_duplicates.py',
        'brainncm/checkpoint_cadence.py','brainncm/capacity_cache.py',
        'scripts/validate_no_meg_leak.py','scripts/start_ncm204_early_transition.py','scripts/supervise_registered_overnight.py',
        'brainncm/coarse_code_branching.py','brainncm/soft_prefix_cfg.py','brainncm/lexical_candidate_ranking.py',
        'scripts/evaluate_soft_prefix_cfg.py','scripts/train_raw_meg_ncm_saturation_evalmode.py']
    # Include every original fitted source. No old scientific manifest is edited.
    hashes={rel:sha(ROOT/rel) for rel in sources}
    for n in ids:hashes.update(json.loads((ROOT/f'experiment-manifests/NCM-{n}.json').read_text())['sources'])
    now=datetime.datetime.now(datetime.timezone.utc)
    auth='User requests uncontaminated repeats of the successful coarse-code and loss ideas while clean direct training continues toward saturation.'
    for n,parent_id,selection in [(206,204,'code_repeat'),(207,192,'code_repeat'),(208,192,'meg_lexical')]:
        parent=ROOT/f'experiment-manifests/NCM-{parent_id}.json';base=json.loads(parent.read_text())
        historical=json.loads((ROOT/'experiment-manifests/NCM-174.json').read_text())
        rid=f'ncm{n}-clean-coarse-{selection.replace("_","-")}-s82'
        w=copy.deepcopy(historical['wandb']);w.update(run_id=rid,experiment_key=rid,
            run_name=f'Sherlock | clean coarse {selection} | NCM{parent_id}60k | seed82')
        m={'schema':'brainncm_experiment_v1','experiment_id':f'NCM-{n}','campaign':'clean_coarse_v1',
            'status':'REGISTERED','registration_date':now.isoformat(),'user_authorization':auth,
            'stage':'frozen_coarse_code_branch_decoding','principal_change':
                ('Fixed twelve-candidate coarse-code branching and code/repetition selection on clean parent greedy generation.' if selection=='code_repeat' else
                 'Add MEG-predicted strict-word lexical evidence to the identical clean NCM207 twelve-candidate pools.'),
            'baseline':f'NCM-{parent_id} native greedy; NCM207 is the same-pool code/repetition comparator for NCM208.',
            'data':base['data'],'parents':base['parents'],'sources':hashes,'controls':base['controls'],
            'additional_control':base['additional_control'],'trainable_parameters':[],'optimizer_updates':0,
            'frozen_parameters':['clean conformer','clean bridge','clean NCM','released matching VQ','strict head when used'],
            'parent_snapshot':{'experiment_id':f'NCM-{parent_id}','manifest_sha256':sha(parent),'update':60000,
                'checkpoint':REMOTE+f'/artifacts/NCM-{parent_id}/resume.pt','checkpoint_sha256':'DEFERRED_REQUIRED_RUNTIME_SEAL',
                'result':REMOTE+f'/artifacts/NCM-{parent_id}/result.json','native_panel':REMOTE+f'/artifacts/NCM-{parent_id}/held_full_400.json'},
            'proposal_policy':historical['proposal_policy'],'ranking_weights':{'code':.25,'repeat':1.,'lexical':1. if selection=='meg_lexical' else 0.},
            'lexical_evidence':('Clean strict head minus its training-mean predicted-MEG prefix logits; train-only vocabulary.' if parent_id==192 else 'None; never use the untrained direct head.'),
            'selection_rule':'Fixed60000 parent; preserve every proposal, row and control. Generated text/code likelihood and MEG-derived evidence only; no scorer-driven selection.',
            'completion_gate':{'training_only_reload_rows':32,'all_conditions_and_candidates_identical':True,
                'native_greedy_equals_parent_400_all_conditions':True,'complete_development_rows':400,'fixed_parent_update':60000},
            'primary_metric':'Generated strict content F1 relative to strongest registered control; development diagnostic only.',
            'secondary_metrics':['all_word_f1','WER','unique_outputs','effective_modes','top1_fraction','repetition','empty_fraction','control_uplifts'],
            'seeds':base['seeds'],'wandb':w,'artifact_root':REMOTE+f'/artifacts/NCM-{n}',
            'resources':{'wall_hours_per_attempt':4,'max_infrastructure_retries':1,'max_campaign_gpus':4,'qos':'standard'},
            'no_exact_generation':True,'test_lock_state':'LOCKED_UNAVAILABLE','final_test_opened':False,
            'protocol_status':base.get('protocol_status','All original independent fitted gates required.'),
            'evidence_label':'ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN'}
        save(ROOT/f'experiment-manifests/NCM-{n}.json',m)
    r={'registered_at_utc':now.isoformat(),'authorization':auth,'sources':hashes,
        'manifest_sha256':{f'NCM-{n}':sha(ROOT/f'experiment-manifests/NCM-{n}.json') for n in ids+[206,207,208]},
        'lineage_audits':audits,'loss_recovery':{'NCM-191':{'original_attempts':[9265347,9265348],
            'original_status':'TWO_INFRASTRUCTURE_TIMEOUTS_OPTIMIZATION_INCOMPLETE',
            'explicit_execution_amendment':'One additional bounded6h exact-state recovery authorized by current request; original10000-update gate unchanged.',
            'extra_attempts':1,'extra_wall_hours':6},
            'NCM-195':{'current_writer':9265350,'execution_amendment':'Migrate exact state using only unconsumed wall time from the current second12h attempt; no extra retry.'},
            'NCM-199':{'original_pending_jobs':[9265351,9265352],'wall_hours_per_attempt':12,'infrastructure_retries':1},
            'all_full_arms':{'updates':60000,'fresh_released_initialization':True,'segments':list(range(5000,60001,5000)),
                'wall_hours_per_attempt':6,'infrastructure_retries':1,'all_original_capacity_prerequisites_required':True}},
        'execution_only_changes':['Audited deterministic32 training-row existing cache warmup; four workers unchanged.',
            'Suppress redundant tiny-epoch state writes; retain every250 updates, evaluations and fixed endpoint.',
            'Finish fixed endpoint evaluation after timeout if checkpoint alreadyat10000; zero extra optimization.'],
        'storage':{'root':REMOTE+'/artifacts',
            'new_artifact_directories':['NCM-192','NCM-196','NCM-199','NCM-200'],
            'project_artifact_paths':'Original project paths; create only inside the original trainer, never precreate empty output directories.',
            'preserved_interrupted_states':'Sealed same-filesystem hardlinks; atomic recovery writes preserve old bytes.',
            'minimum_project_free_bytes':20*1024**3,
            'headroom_policy':'Apply the separately inventoried redundant last-export cleanup while preserving all complete gate resumes and results.',
            'prelaunch_registration_correction':'prelaunch_home_storage_v1 archived without scientific updates or development generation; home quota exceeded.'},
        'pending_resource_rewire':{'job_id':9226395,'original_predecessor':9243401,
            'additional_predecessor':'New NCM200 terminal; preserve original resource predecessor transitively and all original scientific operands.'},
        'max_gpu_lanes':4,'standard_qos_only':True,'current_direct_jobs_mutated':0,'scientific_gate_waivers':0,
        'historical_candidate_pools_reused':False,'observer':{'windows':48,'observations_per_window':6,'interval_seconds':600,
            'expires_at_utc':(now+datetime.timedelta(hours=96)).isoformat(),'gpus':0,'scientific_mutations':0},'final_test_opened':False}
    save(OUT/'registration.json',r)
    print(json.dumps({'status':'REGISTERED','new_decoders':[206,207,208],'existing_loss_arms':[192,196,200],'final_test_opened':False}))


if __name__=='__main__':main()
