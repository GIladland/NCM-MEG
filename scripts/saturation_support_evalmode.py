"""Registered historical-development continuation and saturation safeguards."""
import argparse
import hashlib
import json
import math
from pathlib import Path

POLICY = {'minimum_epochs': 50, 'maximum_epochs': 100, 'window': 5,
          'margin_improvement': .002, 'matched_f1_improvement': .002,
          'relative_code_loss_improvement': .001}
RECIPE_KEYS = ('data','optimizer','seeds','adaptation','trainable_parameters',
               'frozen_parameters','primary_metric','representation_source',
               'controls','no_exact_generation','test_lock_state','text_exposure_policy')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def require(value,message):
    if not value:raise ValueError(message)


def eval_generation_modules(*modules):
    for module in modules:module.eval()
    require(not any(child.training for module in modules for child in module.modules()),'generation contains a training-mode module')


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');tmp.replace(path)


def saturated(history):
    """Five consecutive epochs without significant improvement in all operands."""
    if len(history)<6 or history[-1]['epoch']<POLICY['minimum_epochs']:return False
    before=history[:-5];tail=history[-5:]
    require([r['epoch'] for r in history[-6:]]==list(range(history[-1]['epoch']-5,history[-1]['epoch']+1)), 'nonconsecutive saturation operands')
    for row in history:
        require(all(math.isfinite(row[k]) for k in ('margin','matched','code_loss')),'nonfinite saturation operand')
    margin=max(r['margin'] for r in before);matched=max(r['matched'] for r in before)
    loss=min(r['code_loss'] for r in before)
    return (max(r['margin'] for r in tail)-margin < POLICY['margin_improvement']
            and max(r['matched'] for r in tail)-matched < POLICY['matched_f1_improvement']
            and (loss-min(r['code_loss'] for r in tail))/max(abs(loss),1e-12) < POLICY['relative_code_loss_improvement'])


def validate(manifest_path,launcher_path=None,pending=False):
    path=Path(manifest_path);m=json.loads(path.read_text())
    require(m['experiment_id'] in ('NCM-058','NCM-059','NCM-069'),'wrong extension identity')
    require(m['saturation_policy']==POLICY,'unregistered saturation policy')
    require(m['no_exact_generation'] is True,'forbidden generation')
    require(m['test_lock_state'] in ('LOCKED_UNAVAILABLE','NO_PROSPECTIVE_FINAL_TEST_ASSIGNED'),'test route unlocked')
    parent=json.loads(Path(m['lineage_parent']['manifest']).read_text())
    require(digest(m['lineage_parent']['manifest'])==m['lineage_parent']['manifest_sha256'],'parent registration changed')
    for key in RECIPE_KEYS:require(m.get(key)==parent.get(key),'scientific recipe changed: '+key)
    for name,record in m['parents'].items():
        require(Path(record['path']).is_file(),'missing registered source '+name)
        require(digest(record['path'])==record['sha256'],'registered source changed '+name)
    aliases={'within_recording_circular':'circular','within_recording_shuffled':'shuffled','train_prediction_mean':'mean_prediction'}
    require({aliases.get(c,c) for c in m['controls']}=={'matched','circular','shuffled','absent','mean_prediction','frequency_prior'},'missing control')
    if m['experiment_id']=='NCM-069':require(m.get('generation_mode_correction')=='eval_all_generation_modules; quarantine prior dropout-active saturation history','missing inference-mode correction')
    if m['experiment_id']=='NCM-058':
        require(m['campaign']=='legacy56_saturation_v1' and m['stage']=='3-pilot-legacy56-saturation','wrong legacy extension')
        require(m['completion_gate']=={'minimum_epochs':50,'maximum_epochs':100,'start_epoch':50,'evaluation_epochs':[],
          'expected_optimizer_updates':407600,'early_stopping':True},'legacy extension budget changed')
        require(m['scheduler_budget']['segment_end_epochs']==list(range(55,101,5)),'legacy segmentation changed')
    else:
        require(m['campaign']=='raw_meg_conformer_ncm_saturation_v1' and m['stage']=='3-raw-meg-saturation','wrong raw extension')
        require(m['completion_gate']=={'optimizer_updates':141500,'evaluation_updates':[],'early_stopping':True},'raw extension budget changed')
        require(m['original_cosine_horizon_updates']==60000,'cosine horizon changed')
    if not pending:
        result=json.loads(Path(m['lineage_parent']['result']).read_text())
        if m['experiment_id']=='NCM-058':
            require(result.get('registered_budget_complete') is True and result['epochs_completed']==50 and result['updates_completed']==203800,'legacy parent incomplete')
        else:require(result.get('updates_completed')==60000 and result.get('status')=='COMPLETED_HISTORICAL_DIAGNOSTIC','raw-MEG parent incomplete')
    return m


def validate_resume_payload(value,initial=False):
    required={'models','optimizer','epoch','completed','global_step','python_rng','numpy_rng','torch_rng','cuda_rng','order','next_batch','totals','seen','saturation_history'}
    require(required<=value.keys() and bool(value['optimizer'].get('state')),'incomplete legacy resume')
    require(50<=value['epoch']<=100,'legacy extension cursor out of range')


def complete(out,m,epoch,update,history,run):
    out=Path(out);sat=saturated(history)
    status='SATURATED_HISTORICAL_DIAGNOSTIC' if sat else 'INCOMPLETE'
    summary={'experiment_id':m['experiment_id'],'status':status,'epochs_completed':epoch,
      'updates_completed':update,'saturation_policy':POLICY,'saturation_history':history,
      'saturated':sat,'minimum_epoch_met':epoch>=50,'formal_stage3_pass':False,
      'evidence_label':'HISTORICALLY_EXPOSED_POSTHOC_CONTINUATION',
      'endpoint':history[-1] if history else None,'checkpoint':'resume.pt',
      'checkpoint_sha256':digest(out/'resume.pt'),'no_exact_generation':True,
      'test_lock_state':m['test_lock_state'],'wandb_url':run.url,
      'parent_seal':json.loads((out/'parent_seal.json').read_text())}
    atomic(out/'result.json',summary);atomic(out/('SATURATED.json' if sat else 'INCOMPLETE.json'),summary)
    run.summary.update(summary);run.finish();print(json.dumps(summary,indent=2),flush=True)


def prepare(manifest_path):
    m=validate(manifest_path);out=Path(m['artifact_root'])
    if (out/'resume.pt').exists():
        require((out/'parent_seal.json').is_file(),'resume without lineage seal');return
    out.mkdir(parents=True,exist_ok=True)
    import torch
    parent=Path(m['lineage_parent']['resume']);parent_hash=digest(parent)
    state=torch.load(parent,map_location='cpu',weights_only=False)
    require(state['manifest_sha256']==m['lineage_parent']['manifest_sha256'],'parent checkpoint lineage changed')
    if m['experiment_id']=='NCM-058':
        require(state['epoch']==50 and state['global_step']==203800 and state['order'] is None and state['next_batch']==0,'parent not exact legacy endpoint')
        state['best_score']=None;state['best_result']=None
        pattern='sessions11_12_epoch_*.json'
    else:
        require(state['update']==60000 and 'scheduler' in state and 'order' in state and 'cursor' in state,'parent not exact raw-MEG endpoint')
        pattern='held_full_400_epoch_*.json'
    require(bool(state['optimizer'].get('state')),'missing optimizer state')
    hist=[]
    for p in sorted(parent.parent.glob(pattern)):
        d=json.loads(p.read_text())
        hist.append({'epoch':d['epoch'],'margin':d['margin'],'matched':d['strict_f1']['matched'],
                     'code_loss':d['validation_teacher_forced_loss']})
    require(len(hist)>=6,'missing parent per-epoch saturation diagnostics')
    # Old NCM-055 diagnostics had active NCM dropout; never mix them into corrected stopping.
    state['saturation_history']=[] if m['experiment_id']=='NCM-069' else hist
    state['manifest_sha256']=digest(manifest_path)
    tmp=out/'resume.tmp.pt';torch.save(state,tmp);tmp.replace(out/'resume.pt')
    require(digest(parent)==parent_hash,'parent changed during exact-state binding')
    seal={'parent_checkpoint':str(parent),'parent_checkpoint_sha256':parent_hash,
      'parent_manifest_sha256':m['lineage_parent']['manifest_sha256'],
      'extension_manifest_sha256':digest(manifest_path),'mode':'full state copied; only manifest identity rebound and descriptive histories added; optimizer, model, scheduler, RNG, sampler and cursor unchanged',
      'source_epoch':state['epoch'],'last_complete_epoch':hist[-1]['epoch'],'source_update':state.get('update',state.get('global_step')),
      'diagnostic_rng_restored':True,'quarantined_parent_diagnostic_epochs':len(hist) if m['experiment_id']=='NCM-069' else 0}
    atomic(out/'parent_seal.json',seal)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pending',action='store_true');p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.manifest)
    else:validate(a.manifest,pending=a.pending)
    print('Saturation extension preflight passed',flush=True)
