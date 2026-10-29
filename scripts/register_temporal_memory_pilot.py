#!/usr/bin/env python3
"""Register the immutable stage-gated paired temporal-memory pilot campaign."""
import copy,hashlib,json
from pathlib import Path

root=Path(__file__).resolve().parents[1];remote=Path('/data/engs-pnpl/glandau/BrainNCM')
base=json.loads((root/'experiment-manifests/NCM-055.json').read_text())
snapshot=json.loads((root/'artifacts/temporal_xattn_parent_v1/snapshot.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources=['scripts/register_temporal_memory_pilot.py','scripts/train_temporal_memory_pilot.py','scripts/prepare_temporal_memory_pilot.py','scripts/compare_temporal_memory_pilots.py','brainncm/temporal_memory.py','submit-jobs/temporal_memory_pilot.sbatch','submit-jobs/temporal_memory_cpu.sbatch','experiment-manifests/temporal_meg_memory_cross_attention_v1.contract.md']
stages=[(60,'audit',[],None),(61,'smoke',['temporal','pooled'],60),(62,'capacity4',['temporal'],61),(63,'capacity32',['temporal'],62),(64,'pilot',['temporal'],63),(65,'capacity4',['pooled'],61),(66,'capacity32',['pooled'],65),(67,'pilot',['pooled'],66),(68,'comparison',[],None)]
written={}
for number,stage,arms,previous in stages:
    eid=f'NCM-{number:03d}';m=copy.deepcopy(base)
    m.update(experiment_id=eid,campaign='temporal_meg_memory_cross_attention_v1',stage=stage,status='REGISTERED',baseline='Same sealed NCM-055 epoch14/update19810 weights and identical fresh optimizer in both paired arms',question='Does temporal MEG memory improve strict content matching relative to pooled memory with the same cross-attention interface?',principal_change='Temporal sequence versus pooled-state input to the identical gated cross-attention conditioning architecture.',artifact_root=str(remote/'artifacts'/eid),arms=arms,registration_date='2026-10-28',test_lock_state='LOCKED_UNAVAILABLE',evidence_label='HISTORICALLY_EXPOSED_WARM_START_ARCHITECTURE_PILOT')
    m['architecture']={'memory_tokens':32,'memory_dim':256,'memory_layers':2,'source_dim':192,'generator_dim':768,'cross_attention_blocks':[2,5,8,11],'gate_init':.01,'memory_dropout':0.0,'conditioning':'MEG memory only; shared learned null prefix; no row-specific ADA prefix'}
    m['warm_start']={**snapshot,'mode':'model weights only; fresh optimizer and identical new modules per arm; capacity states never promoted'}
    m['parents']['warm_snapshot']={'path':str(remote/'artifacts/temporal_xattn_parent_v1/resume.pt'),'sha256':snapshot['snapshot_sha256'],'required_now':True}
    m['parents']['source_manifest']={'path':str(remote/'experiment-manifests/NCM-055.json'),'sha256':sha(root/'experiment-manifests/NCM-055.json'),'required_now':True}
    for file in sources:m['parents']['temporal_'+Path(file).name]={'path':str(remote/file),'sha256':sha(root/file),'required_now':True}
    if number!=60:m['parents']['temporal_selection_manifest']={'path':str(remote/'experiment-manifests/NCM-060.json'),'sha256':written[60],'required_now':True}
    m['data'].update(assets='/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018',selection_root=str(remote/'artifacts/NCM-060'),original_stage0=str(remote/'artifacts/NCM-046'),train_rows=11315,validation_rows=400,selected_training_rows=11315 if stage=='pilot' else 32 if stage=='capacity32' else 4 if stage in ('capacity4','smoke') else 0,capacity_rows_cache='fixed <=32 training rows only; exact values preserved')
    m['environment']={'xsum_dir':str(remote/'artifacts/xsum'),'meg2sem_root':'/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','elf_scripts':'/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts'}
    m['controls']=['matched','circular','shuffled','absent','mean_prediction','frequency_prior']
    m['control_definitions']={'matched':'own predicted MEG memory','circular':'fixed acquisition-order within-recording circular predicted-memory reassignment','shuffled':'seed82 within-recording predicted-memory derangement','absent':'learned null memory trained with10% dropout','mean_prediction':'mean predicted memory computed only from the current training population','frequency_prior':'deterministic training-frequency lexical baseline'}
    m['optimizer']={'name':'AdamW','conformer_learning_rate':1e-4,'ncm_learning_rate':1e-6,'conditioning_learning_rate':3e-4,'weight_decay':.01,'batch_size':8,'eval_batch_size':16,'num_workers':4 if stage=='pilot' else 0,'gradient_clip_norm':1.,'condition_dropout':.1,'amp':False,'schedule':'fresh cosine horizon60000, minimum ratio.1 in both architecture arms','semantic_cosine_weight':3.,'semantic_contrastive_weight':2.,'contrastive_temperature':.07}
    m['seeds']={'parameter_seed':82,'permutation_seed':82,'bootstrap_seed':82,'decoding':'greedy, CFG off'}
    m['trainable_parameters']=[] if stage in ('audit','comparison') else ['all warm-start conformer parameters','all warm-start base NCM parameters','new two-layer MEG resampler and learned null memory/prefix','new gated cross-attention adapters after blocks3/6/9/12']
    m['frozen_parameters']=['entire VQ text autoencoder','VQ codebooks','GPT-2 tokenizer'];m['no_exact_generation']=True
    m['representation_source']='Raw MEG conformer states before attention pooling (temporal arm), or its own pooled state (paired comparator); no exact text ADA generation.'
    m['text_exposure_policy']='Historically exposed panel; targets/code labels belong only to teacher-forced training or scorer. Generation accepts MEG memory and registered controls only. No target text, exact ADA, target codes, target lengths, acquisition metadata or retrieved sentences enter free generation.'
    m['primary_metric']={'name':'core_lexical_v1 row-macro strict content-word F1','margin':'matched minus maximum of all five registered controls','paired_comparison':'temporal minus pooled matched F1 and strongest-control margin at both fixed epochs'}
    m['selection_rule']='No best epoch or seed selection; preserve both fixed pilot epochs. Fitted gates use their completed fixed-budget endpoint only.'
    if stage=='pilot':m['completion_gate']={'updates':2830,'complete_epochs':2,'evaluation_epochs':[1,2],'early_stopping':False}
    else:m['completion_gate']={'updates':{'audit':0,'smoke':2,'capacity4':5000,'capacity32':10000,'comparison':0}[stage],'early_stopping':False}
    m['success_gate']={'matched_strict_f1_min':.8 if stage=='capacity4' else .5,'worst_control_margin_min':.5 if stage=='capacity4' else .25} if stage in ('capacity4','capacity32') else {'diagnostic_only':True,'formal_stage3_pass':False}
    m['prerequisites']={}
    if number!=60:m['prerequisites']['audit']={'marker':str(remote/'artifacts/NCM-060/READY.json'),'allowed_status':['PASSED']}
    if previous and previous!=60:
        marker='SMOKE_PASSED.json' if previous==61 else 'PASSED_FITTED.json'
        m['prerequisites']['previous_gate']={'marker':str(remote/f'artifacts/NCM-{previous:03d}'/marker),'allowed_status':['SMOKE_PASSED'] if previous==61 else ['PASSED_FITTED']}
    if stage=='comparison':
        m['comparison_arms']={'temporal':str(remote/'artifacts/NCM-064'),'pooled':str(remote/'artifacts/NCM-067')}
        for mode,path in m['comparison_arms'].items():m['prerequisites'][mode]={'marker':path+'/result.json','allowed_status':['COMPLETED_EXPLORATORY']}
    m['wandb']={'project':'Principled_BrainNCM','group':'temporal_meg_memory_cross_attention_v1','run_ids':{mode:f'ncm{number:03d}-{mode}-{stage}-s82' for mode in arms},'run_names':{mode:f'{eid} {mode} MEG memory {stage}' for mode in arms},'logging':'online for GPU training; manifest-bound JSON for audit/comparison'}
    m['user_override']={'request':'try temporal MEG memory on our60k, a couple epochs and see content improvement','interpretation':'separate paired architecture warm-start pilots; preserve original run, all controls and full gates; two full pilot epochs are exploratory, not main Stage3 completion'}
    # Remove superseded duration/retry declarations inherited only as source ancestry.
    for key in ('runtime_prerequisite','scheduler_segments','held_diagnostic','scope_replacement','operational_recovery','supersedes'):m.pop(key,None)
    p=root/f'experiment-manifests/{eid}.json'
    with p.open('x') as f:json.dump(m,f,indent=2,sort_keys=True);f.write('\n')
    written[number]=sha(p);print(eid,written[number])
