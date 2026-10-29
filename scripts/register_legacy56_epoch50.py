#!/usr/bin/env python3
"""Register NCM-050, the fixed post-hoc epoch-20 → epoch-50 continuation."""

import argparse, hashlib, json
from pathlib import Path

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()

def parent(path):
 p=Path(path)
 if not p.is_file(): raise FileNotFoundError(p)
 return {"path":str(p),"sha256":digest(p),"required_now":True}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--project',type=Path,required=True); p.add_argument('--replace',action='store_true'); a=p.parse_args(); root=a.project
 manifests=root/'experiment-manifests'; artifacts=root/'artifacts'
 old=json.loads((manifests/'NCM-034.json').read_text())
 parents=dict(old['parents'])
 parents.update({
  'parent_manifest':parent(manifests/'NCM-034.json'),
  'parent_resume':parent(artifacts/'NCM-034/resume.pt'),
  'parent_result':parent(artifacts/'NCM-034/result.json'),
  'parent_artifact_index':parent(artifacts/'NCM-034/artifact_hashes.json'),
  'epoch50_contract':parent(manifests/'legacy56_epoch50_posthoc_v1.contract.md'),
  'epoch50_trainer':parent(root/'scripts/train_legacy56_epoch50.py'),
  'epoch50_validator':parent(root/'scripts/validate_legacy56_epoch50.py'),
  'epoch50_registration':parent(root/'scripts/register_legacy56_epoch50.py'),
  'epoch50_launcher':parent(root/'submit-jobs/train_ncm050_legacy56_epoch50.sbatch'),
  'sessions11_12_panel_manifest':parent(manifests/'NCM-043.json'),
  'sessions11_12_panel':parent(artifacts/'NCM-043/predicted_ada_matched.npz'),
  'sessions11_12_panel_audit':parent(artifacts/'NCM-043/audit.json'),
  'sessions11_12_panel_marker':parent(artifacts/'NCM-043/PASSED.json'),
  'sessions11_12_evaluator_helpers':parent(root/'scripts/evaluate_legacy56_sherlock12_epoch20.py'),
  'collapse_diagnostics':parent(root/'brainncm/collapse_diagnostics.py'),
 })
 m={
  'schema':'brainncm_experiment_v1','experiment_id':'NCM-050','campaign':'legacy56_epoch50_posthoc_v1',
  'stage':'3-pilot-legacy56-epoch50-posthoc','status':'PLANNED',
  'question':'After viewing the historical sessions11/12 epoch-20 diagnostic, does exact continuation to a fixed epoch 50 further change content and collapse?',
  'baseline':'Completed NCM-034 epoch-20 full model/optimizer/RNG/sampler state.',
  'principal_change':'Continue the identical lineage for 30 additional epochs to fixed epoch 50.',
  'artifact_root':str(artifacts/'NCM-050'),'parents':parents,
  'continuation':{'experiment_id':'NCM-034','checkpoint':str(artifacts/'NCM-034/resume.pt'),
      'manifest_sha256':parents['parent_manifest']['sha256'],'mode':'full_model_optimizer_rng_sampler_cursor',
      'start_epoch':20,'start_global_step':81520},
  'completion_gate':{'minimum_epochs':50,'maximum_epochs':50,'start_epoch':20,'evaluation_epochs':[30,40,50],
      'expected_optimizer_updates':203800,'additional_optimizer_updates':122280,'early_stopping':False,
      'sessions11_12_evaluation_epochs':list(range(21,51))},
  'checkpoint_interval_updates':500,
  'checkpoint_policy':'Atomic full model/optimizer/RNG/order/cursor every 500 updates and epoch; model snapshots at epochs 30/40/50; sessions11/12 metrics at every epoch 21-50; epoch 50 fixed.',
  'data':old['data'],'optimizer':old['optimizer'],'seeds':old['seeds'],'adaptation':old['adaptation'],
  'trainable_parameters':old['trainable_parameters'],'frozen_parameters':old['frozen_parameters'],
  'primary_metric':old['primary_metric'],'representation_source':old['representation_source'],'controls':old['controls'],
  'no_exact_generation':True,'test_lock_state':old['test_lock_state'],'evidence_label':old['evidence_label'],
  'text_exposure_policy':old['text_exposure_policy'],
  'selection_rule':'Fixed epoch-50 endpoint; sessions11/12 are diagnostic-only at epochs 21-50 and never select, stop, or alter training.',
  'sessions11_12_diagnostic':{'required_each_epoch':True,'epochs':list(range(21,51)),
      'panel_path':str(artifacts/'NCM-043/predicted_ada_matched.npz'),'panel_rows':425,
      'session_rows':{'11':217,'12':208},'selection_role':'diagnostic_only_never_selects_or_stops',
      'evidence_label':'HISTORICALLY_EXPOSED_POSTHOC_EPOCH_TRAJECTORY',
      'required_metrics':['strict_f1_all_controls','pooled_and_per_session','paired_bootstrap','secondary_metrics','collapse_diagnostics','full_generations']},
  'posthoc_after_sherlock12_epoch20':True,
  'success_gate':{'diagnostic_only':True,'formal_stage3_pass':False},
  'prerequisites':{'parent_completed':{'required':True,'marker':str(artifacts/'NCM-034/COMPLETED.json'),'allowed_status':['INCOMPLETE']}},
  'scheduler_budget':{'maximum_segments':3,'hours_per_segment':12,'segment_end_epochs':[30,40,50],
      'retry_states':['TIMEOUT','NODE_FAIL','PREEMPTED']},
  'user_override':{'request':'continue from 20 to 50 epochs and keep the metric on sessions11/12 every epoch','budget':'50 total epochs',
      'scope':'Exact NCM-034 continuation with post-hoc diagnostic sessions11/12 scoring after every epoch 21-50; diagnostics cannot alter training or selection.'},
  'recovery_history':[{'attempt':1,'slurm_job_id':'9199163','classification':'USER_SCOPE_CHANGE_BEFORE_TRAINING',
      'reason':'Cancelled during parent-hash preflight after the user requested sessions11/12 metrics every epoch.',
      'optimizer_updates_produced':0,'scientific_artifacts_produced':False},
      {'attempt':2,'slurm_job_id':'9199786','classification':'SCHEDULER_PLAN_REPLACED_BEFORE_START',
       'reason':'Cancelled while pending so the 30-epoch continuation can use three exact-resume scheduler segments.',
       'optimizer_updates_produced':0,'scientific_artifacts_produced':False}],
  'registration_revision':{'date':'2026-10-28','reason':'User requested sessions11/12 metrics at every continuation epoch before training began.'},
  'wandb':{'project':'Principled_BrainNCM','group':'legacy56_epoch50_posthoc_v1','run_id':'ncm050-legacy56-epoch50-s82',
      'run_name':'NCM-050 legacy56 exact continuation epoch20 to epoch50'},
 }
 out=manifests/'NCM-050.json'
 if out.exists() and json.loads(out.read_text())!=m and not a.replace: raise FileExistsError(out)
 out.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n'); print(out); print(digest(out))

if __name__=='__main__': main()
