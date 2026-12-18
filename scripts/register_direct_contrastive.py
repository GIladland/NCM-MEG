#!/usr/bin/env python3
import copy,datetime as dt,hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'campaign-status/direct_contrastive_20261115'
PLAN='experiment-plans/direct_contrastive_v1.json'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    from register_code_corruption import provenance_verify
    from brainncm.direct_contrastive_source import transformed_main
    from brainncm.loss_dynamics_v2 import validate_future_manifest
    if (OUT/'registration.json').exists():raise FileExistsError('Preserve registration')
    if any((ROOT/f'experiment-manifests/NCM-{n}.json').exists() for n in range(343,351)):raise FileExistsError('IDs already allocated')
    if shutil.disk_usage(ROOT/'artifacts').free<256*1024**3:raise ValueError('256GiB reserve missing')
    command=[sys.executable,'-m','unittest','discover','-s','tests','-p','test_direct_contrastive.py']
    result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'preflight.json').write_text(json.dumps({'status':'PASSED' if result.returncode==0 else 'FAILED','command':command,'stdout':result.stdout,'stderr':result.stderr,'scientific_updates':0},indent=2)+'\n')
    if result.returncode:raise ValueError(result.stderr)
    baseline=provenance_verify(ROOT/'experiment-manifests/NCM-278.json')
    provenance_verify(ROOT/'experiment-manifests/NCM-342.json')
    plan=read(ROOT/PLAN);upload=read(OUT/'transfer_registration.json')
    for rel,h in upload['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Uploaded source drift: '+rel)
    sources={**baseline['sources'],**read(ROOT/'experiment-manifests/NCM-342.json')['sources'],**upload['sources']}
    reg={'status':'REGISTERED_BEFORE_FITTING','at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'campaign':plan['campaign'],'user_authorization':plan['user_authorization'],'sources':sources,'arms':{},'manifest_sha256':{},'resource_policy':plan['resource_policy'],'seed83':'DEFERRED','provenance':'Full original released-ancestor/canonical recording/window/cache/training-normalization guards passed; repeated at submissions and workers.','confirmation_opened':False,'final_test_opened':False}
    pending=[]
    for family,spec in plan['arms'].items():
        previous=None;reg['arms'][family]={'82':[]}
        for number,base in zip(spec['ids'],range(278,282)):
            m=copy.deepcopy(read(ROOT/f'experiment-manifests/NCM-{base}.json'));eid=f'NCM-{number}'
            m.update(experiment_id=eid,family=family,arm_set=plan['campaign'],seed=82,artifact_root=str(ROOT/'artifacts'/eid),sources=sources,
                user_authorization=plan['user_authorization'],principal_change=spec['principal_change'],profiles=['native'],strict_weight=0,
                trainable_parameter_groups=['conformer','bridge','decoder'],ADA_supervision={'cosine_weight':0,'contrastive_weight':2,'load_target_ADA':True,'fitted_ADA_encoder_ancestor':False},
                transformed_main_sha256=hashlib.sha256(transformed_main(spec['corruption']).encode()).hexdigest(),
                conditioning_code_corruption=plan['conditioning_code_corruption'] if spec['corruption'] else None,
                epoch_selection_override='experiment-plans/capability_matched_epoch_selection_v2.json',frozen_T5_comparator='experiment-plans/ncm_vs_t5_capability_matched_v2.json',primary_metric=plan['selection'])
            m['prerequisite']={'manifest':f'experiment-manifests/{previous}.json','marker':str(ROOT/'artifacts'/previous/'gate_pass.json')} if previous else None
            slug='direct-contrastive-cc10' if spec['corruption'] else 'direct-contrastive'
            label='DIRECT ADA contrastive only'+(' + conditioning-code corruption p10' if spec['corruption'] else '')
            m['wandb']={**m['wandb'],'run_id':f'pnt-{slug}-v1-native-s82','run_name':f'PrincipledNCM | {label} | native | seed82'}
            m['profile_gate_policy']='User-registered native-only fitted gates, same numeric thresholds and controls.'
            weights=dict(sorted(plan['objective'].items()));m['loss_telemetry']={'schema':'loss_dynamics_v2','sample_every_updates':50,'sample_namespace':'loss_sampled','epoch_namespace':'loss_dynamics','epoch_scope':'complete_training_epoch','validation_scope':'complete_registered_development_population','source':'brainncm/loss_dynamics_v2.py','trainer_source':'scripts/train_direct_contrastive.py','component_weights':weights,'raw_and_weighted_components':list(weights),'model_kind':'ncm','ncm_level_count':9,'wandb_epoch_aliases':True}
            validate_future_manifest(m,ROOT);pending.append((ROOT/f'experiment-manifests/{eid}.json',m));previous=eid;reg['arms'][family]['82'].append(eid)
    for path,m in pending:
        with path.open('x') as f:f.write(json.dumps(m,indent=2,sort_keys=True)+'\n')
        reg['manifest_sha256'][m['experiment_id']]=sha(path)
    with (OUT/'registration.json').open('x') as f:f.write(json.dumps(reg,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':reg['status'],'arms':reg['arms']},indent=2))
if __name__=='__main__':main()
