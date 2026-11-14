#!/usr/bin/env python3
"""Freeze a2x2 training-IDF/proposal-count experiment before scientific execution."""
import copy,datetime,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REMOTE='/data/engs-pnpl/glandau/BrainNCM'
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def save(p,d):
    p=ROOT/p
    if p.exists():raise FileExistsError('Registration already exists: '+str(p))
    p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    now=datetime.datetime.now(datetime.timezone.utc).isoformat();authorization='User requests more lexical60k word-variety ideas and explicitly instructs implementing them.'
    arms={
        'NCM-183':{'kind':'idf12','run_suffix':'idf-lexical12','baseline':'NCM-175 original12 lexical60k','candidate_count':12,'use_training_idf':True,'principal_change':'Training-document-frequency weights in the existing lexical evidence term only; unchanged12 candidates, code/repetition terms, weights and ties.'},
        'NCM-184':{'kind':'expanded','run_suffix':'lexical20','baseline':'NCM-175 original12 lexical60k','candidate_count':20,'use_training_idf':False,'principal_change':'Retain all12 original proposals and add eight one-position fourth/fifth-ranked coarse alternatives; original selector unchanged.'},
        'NCM-185':{'kind':'idf20','run_suffix':'idf-lexical20','baseline':'NCM-184 same20 proposals, original selector','candidate_count':20,'use_training_idf':True,'principal_change':'Training-document-frequency weights in lexical evidence relative to paired184; completes the2x2 interaction with identical20 proposals.'}}
    contract={'registered_at_utc':now,'user_authorization':authorization,'arms':arms,'common':{
        'parent':'Exact original content60k checkpoint bfe91484ec135b783e2b9fa91a116f6cb101e225d78305174d5d219a29a61786, all parameters frozen',
        'idf':'Strict-word document frequencies from all11315 original training sentences only; original4454-word minimumDF2 vocabulary must reconcile. log((N+1)/(df+1)), divided by its vocabulary mean. No weights from development reports,11 matched words,71 identities, reference strings or generated development frequencies.',
        'weighted_term':'Sum over distinct generated strict words of training-IDF weight * (MEG-predicted word logit minus training-mean word logit), divided by original count of distinct generated strict words including out-of-vocabulary words. OOV contributes0. Original code.25/repetition1/lexical1 weights retained.',
        'proposals':'Original4 CFG anchors and8 rank2/3 branches retained, then positions0..3 ranks4/5 (zero-based3/4). Change exactly one of the first4 decisions; remaining8 levels originalCFG1.',
        'gates':'All parent prerequisites; fresh32 training-only all-condition candidate/decision/prediction reload replay before development construction; rank0=oldCFG1; old rank2/3 branches identical; uniform-IDF scores=old selector; save/reload training weights; mean-condition lexical evidence0; original12 held anchors reproduce175; cached/current code scores agree1e-4; final parent checksum.',
        'population':'All400 exposed development rows/all original controls plus frozen172 duration mapping;94 original secondary slice. Frozen71/329 scorer-only; no fitting/filtering/prompt/sampling use.',
        'completion':'All3 arms and controls/rows retained regardless of signs;25-panel full comparison,12/20 availability including word types, and clean71 hit diagnostic. No oracle selection.',
        'execution':'One3h GPU attempt and at most one serial3h infrastructure-only retry/skip on the completed margin lane; max4 campaign GPUs and original other lanes/budgets preserved.',
        'wandb':'One actual400-row fixed60000 entry per arm, no scorer/smoke entry; core counts/types/collapse/WER and duration comparison, semantic summaries read back afterward.',
        'new_optimizer_updates':0,'final_test_opened':False}}
    save('experiment-manifests/lexical_variety_v1.contract.json',contract)
    base=read('experiment-manifests/NCM-175.json')
    fixed={'artifacts/coarse_branch_night_v1/candidate_pools.json':'67dc4f94759fca4ac481b27bfad72e93fc1f171f842317a65025a8761e75ded7',
           'artifacts/coarse_branch_night_v1/COMPLETED.json':'3a0a3498138a28dca96a3fd6b65fff387f6e62f645cb4d204f4d308b066d9273',
           'artifacts/NCM-175/update_060000/validation400.json':'d60bdf92456c545a90d9722b527621bc09bb7d248869d822b9a25f981edaf0dc',
           'artifacts/NCM-172/result.json':sha('artifacts/NCM-172/result.json'),'experiment-manifests/NCM-175.json':sha('experiment-manifests/NCM-175.json')}
    added=['scripts/run_lexical_variety.py','brainncm/lexical_variety.py','scripts/register_lexical_variety.py','submit-jobs/lexical_variety.sbatch','experiment-manifests/lexical_variety_v1.contract.json']
    for eid,arm in arms.items():
        m=copy.deepcopy(base);m.update(experiment_id=eid,campaign='lexical_variety_v1',registration_date=now,user_authorization=authorization,
            stage='frozen-lexical-word-variety',principal_change=arm['principal_change'],intervention=arm,baseline=arm['baseline'],
            artifact_root=REMOTE+'/artifacts/'+eid,fixed_inputs=fixed,baseline_manifest_sha256=sha('experiment-manifests/NCM-175.json'),
            question='Can training-only frequency balancing or broader coarse proposals increase correctly matched word variety without content/collapse regressions?')
        m['sources']={**base['sources'],**{p:sha(p) for p in added}}
        m['decoding']={**arm,'checkpoint_updates':[60000],'code_weight':.25,'lexical_weight':1.,'repetition_weight':1.,'prediction_batch_size':16,'generation_batch_size':16,'tie_break':'first maximum in original12 then new8 order','target_inputs':False}
        m['proposal_policy']=contract['common']['proposals'];m['optimizer']={'kind':'disabled','optimizer_updates':0}
        m['primary_metric']={'name':'core_lexical_v1 row-macro strict contentF1','margin':'matched minus strongest of all7 conditions; native original margin retained separately'}
        m['completion_gate']={'checkpoint_updates':[60000],'rows_per_checkpoint':400,'subset_rows':94,'all_original_controls':True,'duration_matched_report':True,'train_only_reload_required':True,'checks':contract['common']['gates'],'all_three_arms_retained':True}
        m['scheduler_segments']={'fixed_decoding_checkpoints':[60000],'max_campaign_gpus':4,'qos':'standard'}
        m['scheduling']={'gpu_jobs_shared_with_factorial_arms':True,'submitted':False,'wall_time':'03:00:00'}
        m['resources']={'gpu_count':1,'walltime_hours_per_attempt':3,'max_infrastructure_retries':1,'max_campaign_gpus':4,'retry_states':['TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'],'implementation_or_gate_retry':False}
        m['runtime_sources']={'evaluator':'scripts/run_lexical_variety.py','trainer':None,'validator':'scripts/run_lexical_variety.py --preflight-only'}
        m['seeds']['decoding']='Deterministic original12 then position0..3/rank4,5; first-max ties'
        rid=eid.lower().replace('-','')+'-'+arm['run_suffix']+'-s82';m['wandb'].update(run_id=rid,experiment_key=rid,run_name='Sherlock | '+arm['run_suffix']+' | frozen60k | seed82')
        save('experiment-manifests/'+eid+'.json',m)
    old=read('artifacts/NCM-180/result.json');m=read('experiment-manifests/NCM-180.json')
    # Rendering/publication wrappers are replaced; numerical scorer sources stay pinned.
    m['sources'].pop('scripts/score_coarse_followup_comparison.py',None);m['sources'].pop('scripts/publish_coarse_followup_metrics.py',None);m['sources'].pop('submit-jobs/coarse_followup_metrics.sbatch',None)
    for p in ['scripts/score_lexical_variety.py','scripts/publish_lexical_variety.py','submit-jobs/lexical_variety_metrics.sbatch']:m['sources'][p]=sha(p)
    m['fixed_inputs'].pop('experiment-manifests/NCM-178.json',None);m['fixed_inputs'].pop('experiment-manifests/NCM-179.json',None)
    m.update(experiment_id='NCM-186',registration_date=now,user_authorization=authorization,stage='frozen25-panel-variety-comparison',output_relative='artifacts/NCM-186',artifact_root=REMOTE+'/artifacts/NCM-186',upstream_wait_seconds=30,
             completion_gate='All25 fixed panels/all7 controls and400/71/329/recording slices; WER visible; complete factorial marker with final parent checksum required.')
    m['panels']={name:copy.deepcopy(p['source']) for name,p in old['panels'].items()}
    for eid,name in [(183,'idf_lexical12'),(184,'lexical20'),(185,'idf_lexical20')]:
        m['panels'][name]={'path':f'artifacts/NCM-{eid}/update_060000/validation400.json','sha256':None,'generation_manifest_sha256':sha(f'experiment-manifests/NCM-{eid}.json'),'update':60000,'binding':'Fixed preregistered arm; actual bytes sealed before scoring; no favorable substitution or omission.'}
        m['fixed_inputs'][f'experiment-manifests/NCM-{eid}.json']=sha(f'experiment-manifests/NCM-{eid}.json')
    save('experiment-manifests/NCM-186.json',m)
    coverage={'schema':'brainncm_experiment_v1','experiment_id':'NCM-187','status':'REGISTERED','registration_date':now,'stage':'scorer-only-word-variety-coverage','user_authorization':authorization,
        'principal_change':'Availability diagnostic12 versus20 proposals and every actual selector; no oracle output or fitted selection.',
        'sources':{p:sha(p) for p in ['scripts/score_lexical_variety_coverage.py','brainncm/strict_content_words.py']},
        'fixed_inputs':{f'experiment-manifests/NCM-{i}.json':sha(f'experiment-manifests/NCM-{i}.json') for i in [183,184,185]},
        'driver_sha256':sha('scripts/run_lexical_variety.py'),'data_fingerprints':m['data_fingerprints'],'controls':m['original_controls']+['duration_matched'],
        'primary_metric':'Actual selected strict contentF1 unchanged; candidate availability only diagnostic.','completion_gate':'Full factorial marker with checksums/replay; every arm and all400/all controls; word-type availability and actual counts; clean71 proxy explicitly separate from readability.',
        'trainable_parameters':[],'optimizer':None,'wandb':{'entry_role':'disabled','reason':'No scorer entry.'},'artifact_root':REMOTE+'/artifacts/NCM-187','no_exact_generation':True,'test_lock_state':'LOCKED_UNAVAILABLE','final_test_opened':False}
    for rel in ['artifacts/NCM-138/result.json','artifacts/NCM-172/result.json']:coverage['fixed_inputs'][rel]=sha(rel)
    save('experiment-manifests/NCM-187.json',coverage)
    print('REGISTERED183/184/185 factorial,186 comparison and187 coverage; no jobs launched')

if __name__=='__main__':main()
