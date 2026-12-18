#!/usr/bin/env python3
"""Register eight independent stages after original full ancestry guards pass."""
import copy,datetime,fcntl,hashlib,json,pathlib,shutil,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'campaign-status/direct_o768_p05_20261118';PLAN='experiment-plans/direct_o768_p05_20261118_v1.json'
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb')as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def fresh(p,v):
 with pathlib.Path(p).open('x')as f:f.write(json.dumps(v,indent=2,sort_keys=True)+'\n')
def main():
 from register_code_corruption import provenance_verify
 from brainncm.contrastive_code_corruption_source import transformed_main
 from brainncm.loss_dynamics_v2 import validate_future_manifest
 plan=read(ROOT/PLAN);OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'registration.json').exists():raise FileExistsError('Registration exists; inspect exact state instead of duplicating')
 ids=[n for s in plan['arms'].values()for n in s['ids']]
 if any((ROOT/f'experiment-manifests/NCM-{n}.json').exists()for n in ids):raise FileExistsError('Experiment IDs already allocated')
 if shutil.disk_usage(ROOT/'artifacts').free<256*1024**3:raise ValueError('Original256GiB storage reserve unavailable')
 upload=read(OUT/'transfer_registration.json')
 for rel,h in upload['sources'].items():
  if sha(ROOT/rel)!=h:raise ValueError('Uploaded source drift '+rel)
 check=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_direct_o768_p05_20261118.py'],cwd=ROOT,capture_output=True,text=True)
 fresh(OUT/'preflight.json',{'status':'PASSED'if not check.returncode else'FAILED','stdout':check.stdout,'stderr':check.stderr,'scientific_updates':0,'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 if check.returncode:raise ValueError('CPU scientific checks failed')
 # Execute the original checks for fitted ancestors, source/data pins, train-only
 # normalization and every canonical excluded raw recording/window alias.
 base=provenance_verify(ROOT/'experiment-manifests/NCM-347.json');provenance_verify(ROOT/'experiment-manifests/NCM-350.json');provenance_verify(ROOT/'experiment-manifests/NCM-342.json')
 sources={**base['sources'],**upload['sources']};reg={'status':'REGISTERED_BEFORE_FITTING','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'campaign':plan['campaign'],'user_authorization':plan['user_authorization'],'sources':sources,'arms':{},'manifest_sha256':{},'resource_policy':plan['resource_policy'],'seed83':'DEFERRED','provenance':'Complete unchanged original released-only/fitted/canonical recording-window/cache/normalization/source guard passed; repeated on every submission and worker.','confirmation_opened':False,'final_test_opened':False};pending=[]
 for family,spec in plan['arms'].items():
  previous=None;reg['arms'][family]={'82':[]}
  for number,old in zip(spec['ids'],range(347,351)):
   m=copy.deepcopy(read(ROOT/f'experiment-manifests/NCM-{old}.json'));eid=f'NCM-{number}'
   m.update(experiment_id=eid,family=family,arm_set=plan['campaign'],seed=82,artifact_root=str(ROOT/'artifacts'/eid),sources=sources,user_authorization=plan['user_authorization'],principal_change=plan['principal_change'],profiles=['native'],strict_weight=0,trainable_parameter_groups=['conformer','bridge','decoder'],ADA_supervision={'cosine_weight':0,'contrastive_weight':2,'load_target_ADA':True,'fitted_ADA_encoder_ancestor':False},conditioning_code_corruption=plan['conditioning_code_corruption'],transformed_main_sha256=hashlib.sha256(transformed_main().encode()).hexdigest(),epoch_selection_override='experiment-plans/capability_matched_epoch_selection_v2.json',frozen_T5_comparator='experiment-plans/ncm_vs_t5_capability_matched_v2.json',primary_metric=plan['selection'],architecture_comparison=spec['architecture'],comparison_principal_change=plan['principal_change'])
   m['prerequisite']={'manifest':f'experiment-manifests/{previous}.json','marker':str(ROOT/'artifacts'/previous/'gate_pass.json')}if previous else None
   m['wandb']={**m['wandb'],'run_id':spec['run_id'],'run_name':f'PrincipledNCM | {spec["label"]} | native | seed82'}
   m['coarse_wandb']=None
   m['loss_telemetry']={**m['loss_telemetry'],'trainer_source':'scripts/train_direct_o768_p05_20261118.py','component_weights':dict(sorted(plan['objective'].items()))}
   m['initialization']='Independent released XSum generator/VQ and fresh seed82 encoder/bridges in each stage. No prior local fitted state or capacity checkpoint is an initializer.'
   validate_future_manifest(m,ROOT);pending.append((ROOT/f'experiment-manifests/{eid}.json',m));reg['arms'][family]['82'].append(eid);previous=eid
 with (ROOT/plan['resource_policy']['shared_dispatcher_lock']).open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if any(p.exists()for p,m in pending)or(OUT/'registration.json').exists():raise FileExistsError('IDs allocated concurrently; register nothing')
  for p,m in pending:fresh(p,m);reg['manifest_sha256'][m['experiment_id']]=sha(p)
  fresh(OUT/'registration.json',reg)
 print(json.dumps({'status':reg['status'],'arms':reg['arms']},indent=2),flush=True)
if __name__=='__main__':main()
