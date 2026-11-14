#!/usr/bin/env python3
"""Freeze the three independent fresh-XSum lineages after NCM188 passes."""
import copy,datetime,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REMOTE='/data/engs-pnpl/glandau/BrainNCM'
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def save(p,d):
    p=ROOT/p
    if p.exists():raise FileExistsError('Immutable registration exists: '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def main():
    ready=read('artifacts/NCM-188/READY.json');audit=read('artifacts/NCM-188/audit.json')
    if ready['status']!='PASSED' or ready['manifest_sha256']!=sha('experiment-manifests/NCM-188.json'):raise ValueError('Audit failed')
    for f,h in ready['files'].items():
        if sha('artifacts/NCM-188/'+f)!=h:raise ValueError('Changed audit asset')
    if any((ROOT/f'experiment-manifests/NCM-{n}.json').exists() for n in range(189,201)):raise FileExistsError('Lineage already registered')
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    arms={
        'clean_content':{'experiments':[f'NCM-{n}' for n in range(189,193)],'baseline':'NCM124 recipe with contaminated initialization removed; historical numbers are descriptive only.',
            'principal_change':'Released-XSum initialization, fresh bridge and conformer, purged training text: new adaptation reference, no inherited local fitted weights.',
            'objective':{'strict_word_weight':.20,'all_word_weight':0.,'margin_weight':0.,'margin_nll_gap':.20}},
        'balanced_words':{'experiments':[f'NCM-{n}' for n in range(193,197)],'baseline':'NCM192 clean content reference',
            'principal_change':'Add weight.10 balanced all-word presence supervision to the same strict-word/code/semantic objective.',
            'objective':{'strict_word_weight':.20,'all_word_weight':.10,'margin_weight':0.,'margin_nll_gap':.20}},
        'balanced_margin':{'experiments':[f'NCM-{n}' for n in range(197,201)],'baseline':'NCM196 balanced all/strict-word arm',
            'principal_change':'Add weight.10 teacher-forced correct-versus-shifted-MEG NLL margin with fixed.20 gap; same dual-word objective.',
            'objective':{'strict_word_weight':.20,'all_word_weight':.10,'margin_weight':.10,'margin_nll_gap':.20}},
    }
    old=read('experiment-manifests/NCM-124.json');opt=copy.deepcopy(old['optimizer'])
    opt.update(bridge_learning_rate=3e-4,ncm_learning_rate=1e-5,batch_size=8)
    init={'ncm_vq':'Released XSum matching generator/tokenizer pair only; pinned original release bytes.',
          'conformer_bridge':'Fresh parameter seed82 every stage; no fitted local checkpoint.',
          'strict_head':'Fresh local CPU seed10082; global model RNG unchanged.',
          'all_word_head':'Fresh local CPU seed10083 when enabled; same strict-head initialization.',
          'public_pretraining_sherlock_exposure':'UNKNOWN; adaptation exclusions do not establish absence from public pretraining.'}
    thresholds={'all_word_f1_gt':.08974706935072102,'strict_content_f1_gt':.023220598845598843,
                'unique_outputs_min':277,'adjacent_repeat_fraction_max':.01,'effective_modes_min':200.2101735544143,
                'top1_fraction_max':.0475,'empty_fraction_max':0.,'same_completed_epoch_required':True}
    contract={'registered_at_utc':now,'authorization':'User requests experiments to beat content words, all words, and collapse in the same run; go.',
              'arms':arms,'initialization':init,'optimizer':opt,'data_audit':'NCM-188','data_audit_sha256':sha('artifacts/NCM-188/READY.json'),
              'text_boundary_detail':'NCM188 finds0 exact or >=.8 fivegram-Jaccard near duplicates, hence removes0 rows. Earlier24-row shared-fivegram diagnostic uses a different, weaker overlap definition; no claim that every phrase is disjoint.',
              'gates':{'smoke_updates':2,'capacity4_updates':5000,'capacity4_f1_min':.80,'capacity4_margin_min':.50,
                       'capacity32_updates':10000,'capacity32_f1_min':.50,'capacity32_margin_min':.25,
                       'full_updates':60000,'independent_restart_each_stage':True,'capacity_entire_panel_per_update':True,'microbatch_max':8},
              'formal_primary':'Generated strict content F1 relative to strongest registered control. Existing scientific gates remain unchanged; no final test authorized.',
              'joint_descriptive_challenge':thresholds,'challenge_source':'artifacts/NCM-186/result.json','challenge_source_sha256':sha('artifacts/NCM-186/result.json'),
              'controls':old['controls']+['duration_matched_on_frozen_NCM172_mapping'],
              'reporting':'Both row-macro F1s, every control and paired uplift, counts/types/WER, unique outputs/effective modes/top-mode/repetition/empties; joint wins at same completed epoch only.',
              'wandb':'No audit, smoke or capacity entries. One actual full-training entry per arm, stable across12 exact-state allocations. Every complete epoch on identical400; no partial points.',
              'execution':{'new_serial_gpu_lanes':1,'campaign_gpu_cap':4,'max_infrastructure_retries_per_allocation':1,'retry_states':['TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'],
                           'no_retry_scientific_or_implementation_failure':True,'previous_budgets_unchanged':True},
              'evidence':'Adaptation-disjoint but extensively development-exposed400; public pretraining text exposure unknown. Historical contaminated points are descriptive challenges, not clean causal comparators.',
              'final_test_opened':False}
    save('experiment-manifests/joint_lexical_v1.contract.json',contract)
    sources=['scripts/run_joint_lexical.py','scripts/validate_joint_lexical.py','scripts/dispatch_joint_lexical.py','scripts/register_joint_lexical.py','scripts/submit_joint_lexical.py',
        'scripts/train_content_word_auxiliary.py','scripts/train_dataset_indicator.py','scripts/train_raw_meg_ncm_60k.py','scripts/train_capacity.py','scripts/train_validation_pilot.py','scripts/audit_legacy56_corpus.py',
        'brainncm/joint_lexical_objective.py','brainncm/content_word_auxiliary.py','brainncm/conditioning_margin.py','brainncm/soft_prefix.py','brainncm/strict_content_words.py',
        'brainncm/frozen_text_metrics.py','brainncm/generation_diagnostics.py','brainncm/collapse_diagnostics.py','brainncm/wandb_validation_contract.py','brainncm/checkpoint_io.py',
        'submit-jobs/joint_lexical.sbatch','experiment-manifests/joint_lexical_v1.contract.json','experiment-manifests/NCM-188.json','tests/test_joint_lexical_objective.py']
    parents={k:copy.deepcopy(old['parents'][k]) for k in ['conformer_source','raw_asset_audit','raw_metadata','raw_signals_manifest','raw_train_indices','raw_validation_indices','xsum_manifest']}
    for f,r in read('artifacts/xsum/manifest.json')['files'].items():parents['released_xsum_'+f.replace('/','_')]={'path':REMOTE+'/artifacts/xsum/'+f,'sha256':r['sha256']}
    for f in ['READY.json',*ready['files']]:parents['audit188_'+f]={'path':REMOTE+'/artifacts/NCM-188/'+f,'sha256':sha('artifacts/NCM-188/'+f)}
    parents['duration_control']={'path':REMOTE+'/artifacts/NCM-172/result.json','sha256':sha('artifacts/NCM-172/result.json')}
    parents['normalization_preparation_source']=read('experiment-manifests/NCM-188.json')['parents']['normalization_preparation_source']
    for name,arm in arms.items():
        for phase,eid in enumerate(arm['experiments']):
            label=['smoke','capacity4','capacity32','full'][phase]
            predecessor='NCM-188' if phase==0 else arm['experiments'][phase-1]
            marker=['READY.json','SMOKE_PASSED.json','PASSED_FITTED.json','PASSED_FITTED.json'][phase]
            status=['PASSED','SMOKE_PASSED','PASSED_FITTED','PASSED_FITTED'][phase]
            wandb={'entry_role':'disabled','reason':'Training-only gate; no W&B entry.','phase':label,'schema':'validation400_simple_v1'}
            if phase==3:
                rid=eid.lower().replace('-','')+'-'+name.replace('_','-')+'-s82'
                wandb={'entry_role':'shared_experiment_run','entity':'giladland-university-of-oxford','project':'Principled_BrainNCM',
                       'group':'ncm095-unified-validation-trajectories','experiment_key':rid,'run_id':rid,'run_name':'Sherlock | '+name.replace('_',' ')+' | released XSum | seed82',
                       'schema':'validation400_simple_v1','phase':'full','resume':'allow_exact_identity_only','trajectory_panel':'validation400','trajectory_frequency':'every_complete_epoch'}
            m={'schema':'brainncm_experiment_v1','experiment_id':eid,'campaign':'joint_lexical_v1','arm':name,'status':'REGISTERED','registration_date':now,
               'user_authorization':contract['authorization'],'stage':['1-content-word-smoke','2a-content-word-capacity4','2b-content-word-capacity32','3-content-word-fixed60k'][phase],
               'principal_change':arm['principal_change'],'baseline':arm['baseline'],'objective':arm['objective'],'initialization':init,
               'sources':{p:sha(p) for p in sources},'parents':copy.deepcopy(parents),
               'data':{'assets':old['data']['assets'],'selection_root':REMOTE+'/artifacts/NCM-188','vocabulary_path':REMOTE+'/artifacts/NCM-188/vocabulary.json',
                       'train_rows':audit['train_rows'],'validation_rows':400,'moth_rows':0,'text_overlap_audit':{'policy':'NCM188 pre-fitting exact and >=.8 fivegram-Jaccard purge; retain all400 evaluation rows.',
                       'remaining_exact_train_text_overlap_rows':0,'remaining_strong_train_text_overlap_rows':0,
                       'strong_definition':'fivegram Jaccard>=.8 and both sentences>=8 words; shorter shared phrases may remain'},'final_test_path':None},
               'optimizer':{**opt,'batch_size':[4,4,32,8][phase]},'seeds':old['seeds'],'controls':old['controls'],'additional_control':'duration_matched: frozen NCM172 map',
               'trainable_parameters':['fresh conformer','fresh bridge','released NCM transformer','strict-word presence head']+(['all-word presence head'] if arm['objective']['all_word_weight'] else []),
               'frozen_parameters':old['frozen_parameters'],'completion_gate':{'optimizer_updates':[2,5000,10000,60000][phase],'early_stopping':False,
                   'evaluation_updates':[[2],list(range(500,5001,500)),list(range(500,10001,500)),[]][phase]},
               'success_gate':({'matched_strict_f1_min':[.80,.50][phase-1],'worst_control_margin_min':[.50,.25][phase-1]} if phase in [1,2] else {'diagnostic_only':True}),
               'primary_metric':contract['formal_primary'],'joint_descriptive_challenge':thresholds,'selection_rule':'Fixed endpoint, preserve every epoch/condition; no joint score or post-hoc checkpoint mixing.',
               'checkpoint_interval_updates':250,'scheduler_segments':{'segment_end_updates':list(range(5000,60001,5000)) if phase==3 else [],'qos':'standard','max_campaign_gpus':4},
               'runtime_prerequisite':{'marker':REMOTE+'/artifacts/'+predecessor+'/'+marker,'experiment_id':predecessor,'allowed_status':[status]},
               'artifact_root':REMOTE+'/artifacts/'+eid,'wandb':wandb,'no_exact_generation':True,'test_lock_state':'LOCKED_UNAVAILABLE','final_test_opened':False,
               'evidence_label':'ADAPTATION_DISJOINT_DEVELOPMENT_EXPOSED_PUBLIC_PRETRAINING_UNKNOWN'}
            save('experiment-manifests/'+eid+'.json',m)
    receipt={'status':'REGISTERED_THREE_FRESH_LINEAGES_BEFORE_GPU_LAUNCH','registered_at_utc':now,'arms':arms,
             'manifest_sha256':{str(n):sha(f'experiment-manifests/NCM-{n}.json') for n in range(189,201)},'contract_sha256':sha('experiment-manifests/joint_lexical_v1.contract.json'),
             'audit_result':audit,'final_test_opened':False}
    save('campaign-status/joint_lexical_20261105/lineages_registered.json',receipt)
    print('REGISTERED189--200: three independent fresh-XSum lineages; gates not waived; no GPU jobs launched')
if __name__=='__main__':main()
