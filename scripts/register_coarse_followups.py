#!/usr/bin/env python3
"""Freeze the two single-change decoding arms and their complete comparison."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REMOTE='/data/engs-pnpl/glandau/BrainNCM'
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def save(p,d):
    p=ROOT/p
    if p.exists():raise FileExistsError('Registration already exists: '+str(p))
    p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    authorization='User authorizes pursuing coarse-code experiments and preventing collapse, continuing the proposed experiment line.'
    arms={
        'NCM-178':{'run_suffix':'conditional-code12','principal_change':'Code score becomes conditional minus training-mean likelihood for the same self-generated codes. Exactly the original12 candidates; lexical/repetition terms and all weights unchanged.',
                   'candidate_count':12,'code_weight':.25,'lexical_weight':1.,'repetition_weight':1.,'code_score':'cached_conditional_mean_logp minus current_training_mean_condition_mean_logp',
                   'lexical_score':'unchanged predicted-word logit minus training-mean predicted-word logit','proposal_policy':'unchanged NCM17512','coarse_guidance_strengths':[],
                   'conditional_cache_agreement_tolerance':1e-4,'same_condition_score':'exact zero if prefix and mask equal the training-mean condition'},
        'NCM-179':{'run_suffix':'coarse-guidance14','principal_change':'Retain original12 candidates and add two with first-level CFG strengths0.5/1.0; later-level guidance1.0 annealed as before. Original lexical selector and weights unchanged.',
                   'candidate_count':14,'code_weight':.25,'lexical_weight':1.,'repetition_weight':1.,'code_score':'unchanged cached conditional mean log probability for original12; same formula for two additions',
                   'lexical_score':'unchanged predicted-word logit minus training-mean predicted-word logit','proposal_policy':'original NCM17512 plus two coarse-guided candidates','coarse_guidance_strengths':[.5,1.],
                   'conditional_cache_agreement_tolerance':1e-4,'later_guidance':'original NCM annealing with scale1; only first-level logits use conditional+s*(conditional-null)'}
    }
    contract={'registered_at_utc':now,'user_authorization':authorization,'arms':arms,'common':{
        'parent':'exact content60k bfe91484ec135b783e2b9fa91a116f6cb101e225d78305174d5d219a29a61786',
        'trainable_parameters':[],'optimizer_updates':0,'replay':'32 original training rows, all model conditions, exact candidate/decision/MEG-prediction replay before constructing development loader',
        'anchors':'All original12 held choices must reproduce NCM175 for all conditions; first-level strength0 must equal originalCFG1 on training rows.',
        'source_of_codes':'Model-generated MEG-conditioned or registered-negative codes only. No target-code/ADA/text input; no retrieval.',
        'population':'All400 development-exposed rows. Frozen71/329 are diagnostic, never fitting/sampling/prompt/calibration inputs.',
        'controls':'All six original conditions and immutable172 duration-near mapping; preserve original native margin and also report strongest across all7.',
        'decoding_ties':'Original order; first-max ties; two additions follow original12.',
        'completion':'Both arms/all rows/controls, original12 anchors, all parent-weight checksums; no partial comparison.',
        'execution':'Single terminal margin lane, max4 campaignGPUs;3h attempt plus at most one serial3h infrastructure-only retry/skip. Never retry a scientific or implementation failure.',
        'reporting':'Fixed22-panel comparison and12/14 availability audit; strict counts/types, sentence-mode concentration and adjacent repetition separately, BERT uplift/BLEU/ROUGE/wordF1/WER, fixed examples and all zeros.',
        'protected_tests':'CLOSED'}}
    save('experiment-manifests/coarse_followup_v1.contract.json',contract)
    base=read('experiment-manifests/NCM-175.json')
    fixed={'artifacts/coarse_branch_night_v1/candidate_pools.json':'67dc4f94759fca4ac481b27bfad72e93fc1f171f842317a65025a8761e75ded7',
           'artifacts/coarse_branch_night_v1/COMPLETED.json':'3a0a3498138a28dca96a3fd6b65fff387f6e62f645cb4d204f4d308b066d9273',
           'artifacts/NCM-175/update_060000/validation400.json':'d60bdf92456c545a90d9722b527621bc09bb7d248869d822b9a25f981edaf0dc',
           'artifacts/NCM-172/result.json':'2fea8d6b1a1cd5517d2ce811d9b1830a62025ad5afecf9c048a7aafd5f290dab',
           'experiment-manifests/NCM-175.json':sha('experiment-manifests/NCM-175.json')}
    source_files=['scripts/run_coarse_followups.py','brainncm/coarse_followup.py','scripts/register_coarse_followups.py',
                  'submit-jobs/coarse_followups.sbatch','experiment-manifests/coarse_followup_v1.contract.json']
    for eid,arm in arms.items():
        m=copy.deepcopy(base);n=eid.split('-')[1]
        m.update(experiment_id=eid,campaign='coarse_followup_v1',registration_date=now,user_authorization=authorization,
                 stage='frozen-coarse-code-followup',principal_change=arm['principal_change'],intervention=arm,
                 baseline='NCM175 expanded12 lexical60k; original lexical13760k and direct06944 remain comparators.',
                 artifact_root=REMOTE+'/artifacts/'+eid,fixed_inputs=fixed,
                 baseline_manifest_sha256=sha('experiment-manifests/NCM-175.json'))
        m['sources']={**base['sources'],**{p:sha(p) for p in source_files}}
        m['decoding']=copy.deepcopy(arm);m['decoding'].update(checkpoint_updates=[60000],prediction_batch_size=16,generation_batch_size=16,target_inputs=False)
        m['proposal_policy']=arm['proposal_policy'];m['optimizer']={'optimizer_updates':0,'kind':'disabled'}
        m['primary_metric']={'name':'core_lexical_v1 row-macro strict contentF1','margin':'matched minus strongest of all7 registered conditions; original native margin separately retained'}
        m['completion_gate']={'checkpoint_updates':[60000],'rows_per_checkpoint':400,'subset_rows':94,'all_original_controls':True,'duration_matched_report':True,'train_only_reload_required':True,'checks':contract['common']['anchors'],'final_parent_hash_unchanged':True}
        m['scheduler_segments']={'fixed_decoding_checkpoints':[60000],'max_campaign_gpus':4,'qos':'standard'}
        m['scheduling']={'gpu_jobs_shared_with_paired_arm':True,'submitted':False,'wall_time':'03:00:00'}
        m['resources']={'gpu_count':1,'walltime_hours_per_attempt':3,'max_infrastructure_retries':1,'max_campaign_gpus':4,'retry_states':['TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'],'implementation_or_gate_retry':False}
        m['runtime_sources']={'evaluator':'scripts/run_coarse_followups.py','trainer':None,'validator':'scripts/run_coarse_followups.py --preflight-only'}
        m['seeds']['decoding']='Deterministic preserved12 ordering then first-level strengths0.5/1; first-max ties'
        rid='ncm'+n+'-'+arm['run_suffix']+'-s82'
        m['wandb'].update(run_id=rid,experiment_key=rid,run_name='Sherlock | '+arm['run_suffix']+' | frozen60k | seed82')
        m['question']='Does the registered single decoding change improve content and input dependence without increasing shared-sentence collapse?'
        save('experiment-manifests/'+eid+'.json',m)
    m=read('experiment-manifests/NCM-176.json');old=read('artifacts/NCM-176/result.json')
    m.update(experiment_id='NCM-180',registration_date=now,user_authorization=authorization,
             output_relative='artifacts/NCM-180',artifact_root=REMOTE+'/artifacts/NCM-180',upstream_wait_seconds=30,
             completion_gate='All22 frozen panels, all7 conditions,400/71/329/per-recording metrics, WER visible in report; paired full completion marker required.',
             stage='frozen-comparison-including-coarse-followups')
    m['panels']={k:copy.deepcopy(v['source']) for k,v in old['panels'].items()}
    for eid,name in [(178,'conditional_code12'),(179,'coarse_guidance14')]:
        m['panels'][name]={'path':f'artifacts/NCM-{eid}/update_060000/validation400.json','sha256':None,
                          'generation_manifest_sha256':sha(f'experiment-manifests/NCM-{eid}.json'),'update':60000,
                          'binding':'Fixed frozen-parent arm; exact bytes sealed before scoring; no substitution or omission.'}
    for p in ['scripts/score_coarse_followup_comparison.py','scripts/publish_coarse_followup_metrics.py','submit-jobs/coarse_followup_metrics.sbatch']:
        m['sources'][p]=sha(p)
    for eid in [178,179]:m['fixed_inputs'][f'experiment-manifests/NCM-{eid}.json']=sha(f'experiment-manifests/NCM-{eid}.json')
    m['primary_metric']='Whole400 strict contentF1 relative to strongest of all7 controls. Preserve original endpoints and Pareto operands;71 never selects or fits a model.'
    save('experiment-manifests/NCM-180.json',m)
    coverage={'schema':'brainncm_experiment_v1','experiment_id':'NCM-181','registration_date':now,'status':'REGISTERED',
        'stage':'scorer-only-coarse-followup-coverage','principal_change':'Availability diagnostic for original12 versus14 and the two actual selectors; never reference-based selection.',
        'user_authorization':authorization,'sources':{p:sha(p) for p in ['scripts/score_coarse_followup_coverage.py','brainncm/strict_content_words.py']},
        'fixed_inputs':{f'experiment-manifests/NCM-{eid}.json':sha(f'experiment-manifests/NCM-{eid}.json') for eid in [178,179]},
        'driver_sha256':sha('scripts/run_coarse_followups.py'),'data_fingerprints':m['data_fingerprints'],
        'controls':m['original_controls'],'primary_metric':'Actual selected strict contentF1 unchanged; availability is diagnostic only.',
        'completion_gate':'Complete original paired marker/checksum/replay, both actual outputs/all14 candidates/all conditions and400/71/329.',
        'trainable_parameters':[],'optimizer':None,'wandb':{'entry_role':'disabled','reason':'No scorer/smoke entry.'},
        'artifact_root':REMOTE+'/artifacts/NCM-181','final_test_opened':False,'no_exact_generation':True,'test_lock_state':'LOCKED_UNAVAILABLE'}
    coverage['fixed_inputs']['artifacts/NCM-138/result.json']=sha('artifacts/NCM-138/result.json')
    save('experiment-manifests/NCM-181.json',coverage)
    print('REGISTERED NCM178/179 frozen arms, NCM180 comparison and NCM181 coverage; no jobs launched')

if __name__=='__main__':main()
