#!/usr/bin/env python3
"""Bind actual audited data and immutable independent model-stage manifests."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    protocol=json.loads((ROOT/'experiment-manifests/principled_execution_v1.json').read_text())
    for rel,h in protocol['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen implementation changed:'+rel)
    asset=ROOT/'artifacts/NCM-261';ready=json.loads((asset/'READY.json').read_text())
    if ready['status']!='PASSED' or ready['manifest_sha256']!=sha(ROOT/'experiment-manifests/NCM-261.json'):
        raise ValueError('New asset audit missing/unpassed')
    for rel,h in ready['files'].items():
        if sha(asset/rel)!=h:raise ValueError('Audited data changed:'+rel)
    audit=json.loads((asset/'audit.json').read_text())
    updates=60*math.ceil(audit['train_rows']/8)
    if updates!=audit['full60_updates']:raise ValueError('Epoch budget mismatch')
    # 8x~1.3GiB resumes, all gate resumes and <=208 inference snapshots;
    # conservative 256GiB reserve including atomic-save overlap and reports.
    if shutil.disk_usage(ROOT/'artifacts').free<256*1024**3:raise ValueError('Insufficient registered storage headroom')
    from brainncm.principled_controls import acquisition_controls
    controls=ROOT/'artifacts/principled_acquisition_controls_v1'
    controls.mkdir(exist_ok=False)
    signal_rows=json.loads((asset/'validation/signals.json').read_text())['rows']
    control_maps=acquisition_controls(signal_rows)
    control_path=controls/'validation278.json'
    control_path.write_text(json.dumps(control_maps,indent=2,sort_keys=True)+'\n')
    (controls/'audit.json').write_text(json.dumps({'status':'PASSED','asset_ready_sha256':sha(asset/'READY.json'),
        'old_tier_order_map_sha256':sha(asset/'validation_controls.json'),
        'maps_sha256':sha(control_path),'source_sha256':sha(ROOT/'brainncm/principled_controls.py'),
        'change':'Implement the registered canonical-acquisition-order map rule; preserve original provisional tier-order map artifact.',
        'model_updates_before_correction':0,'new_generations':0,'confirmation_opened':False},indent=2)+'\n')
    parents=json.loads((ROOT/'experiment-manifests/NCM-261.json').read_text())['parents']
    parents={k:r for k,r in parents.items() if k.startswith('released_') or k=='xsum_manifest'}
    conformer=json.loads((ROOT/'experiment-manifests/NCM-192.json').read_text())['parents']['conformer_source']
    parents['fresh_conformer_source']=conformer
    parents['canonical_acquisition_control_maps']={'path':str(control_path),'sha256':sha(control_path)}
    parents['canonical_acquisition_control_audit']={'path':str(controls/'audit.json'),'sha256':sha(controls/'audit.json')}
    for name,r in parents.items():
        if sha(r['path'])!=r['sha256']:raise ValueError('Released initializer/source changed:'+name)
    bound_sources={**protocol['sources'],'experiment-manifests/principled_execution_v1.json':sha(ROOT/'experiment-manifests/principled_execution_v1.json')}
    eid=262;arms={};stages=['smoke','capacity4','capacity32','full']
    destinations=[]
    for family in protocol['families']:
        arms[family]={}
        for seed in [82,83]:
            arms[family][str(seed)]=[]
            previous=None
            for phase,budget,batch,gate in zip(stages,[2,5000,10000,updates],[4,4,32,8],
                    [None,{'F1_min':.8,'margin_min':.5},{'F1_min':.5,'margin_min':.25},None]):
                identity=f'NCM-{eid}';eid+=1
                profile_id=f'pnt-v1-{family.lower()}-native-s{seed}'
                full=phase=='full';segments=list(range(5000,budget,5000))+[budget] if full else [budget]
                wandb={'entity':'giladland-university-of-oxford','project':'Principled_BrainNCM',
                       'run_id':profile_id,'run_name':f'PrincipledNCM | {family} | native | seed{seed}',
                       'phase':phase,'namespace':'validation278','expected_rows':278}
                m={'experiment_id':identity,'campaign':'principledNCMtests_v1','family':family,'seed':seed,'phase':phase,
                   'user_authorization':protocol['user_authorization'],
                   'principal_change':{'O768':'Ordered768 clean system','O3072':'Only ordered side hidden width3072 versus768',
                       'DIRECT':'Fresh same-split direct system; lacks temporal branch and strict auxiliary',
                       'T5O768':'MEG-feature-matched released T5 autoregressive decoder system'}[family],
                   'data_root':str(asset),'asset_ready_sha256':sha(asset/'READY.json'),
                   'validation_controls_path':str(control_path),
                   'training_rows':audit['train_rows'],'validation_rows':278,'confirmation_path':None,
                   'artifact_root':str(ROOT/'artifacts'/identity),'sources':bound_sources,'parents':parents,
                   'initialization':'Independent released decoder and fresh encoder/bridges/head per stage. No capacity or varsity model state is an initializer.',
                   'trainable_parameter_groups':['conformer','bridge','decoder']+([] if family=='DIRECT' else ['strict_word_head']),
                   'frozen_parameter_groups':[] if family=='T5O768' else ['released_VQ','codebooks','GPT2_tokenizer'],
                   'updates':budget,'batch_size':batch,'segment_ends':segments,
                   'strict_weight':0 if family=='DIRECT' else .2,
                   'optimizer':{'encoder_lr':1e-4,'bridge_lr':3e-4,'decoder_lr':1e-5,
                                'weight_decay':.01,'cosine_horizon':60000 if full else budget,'floor_ratio':.1},
                   'gate':gate,'profiles':['native']+([] if family=='T5O768' else ['coarse12']),
                   'profile_gate_policy':'Each evaluated decoding profile must satisfy both fitted gates; no profile is promoted after its failure.',
                   'controls':['matched','circular','shuffled','duration_matched','absent','mean_prediction','frequency_prior'],
                   'primary_metric':'Generated strict-content F1 minus strongest registered control including frequency prior',
                   'no_exact_generation':True,'confirmation_opened':False,'final_test_opened':False,
                   'test_lock_state':'LOCKED_UNAVAILABLE','public_pretraining_text_exposure':'UNKNOWN',
                   'wandb':wandb,'coarse_wandb':{**wandb,'run_id':f'pnt-v1-{family.lower()}-coarse12-s{seed}',
                       'run_name':f'PrincipledNCM | {family} | coarse12 | seed{seed}'},
                   'epoch_selection_policy_sha256':sha(ROOT/'experiment-plans/epoch_selection_validation278_v1.json'),
                   'telemetry':'Raw/weighted totals/components, per-position NCM levels or nonpad T5 tokens; complete epoch means, all validation MEG controls, training32 eval probe, absolute losses and gaps.',
                   'prerequisite':{'manifest':f'experiment-manifests/{previous}.json',
                       'marker':str(ROOT/'artifacts'/previous/'gate_pass.json')} if previous else None}
                path=ROOT/f'experiment-manifests/{identity}.json'
                if path.exists():raise FileExistsError('Do not duplicate or replace registrations:'+str(path))
                destinations.append((path,m));arms[family][str(seed)].append(identity);previous=identity
    folder=ROOT/'campaign-status/principled_start_20261110'
    registration=folder/'model_registration.json'
    if registration.exists():raise FileExistsError(registration)
    for path,m in destinations:path.write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    registration.write_text(json.dumps({'status':'REGISTERED_BEFORE_MODEL_FITTING','arms':arms,
        'manifest_sha256':{m['experiment_id']:sha(path) for path,m in destinations},
        'asset_ready_sha256':sha(asset/'READY.json'),'actual_training_rows':audit['train_rows'],
        'updates_per_epoch':math.ceil(audit['train_rows']/8),'full60_updates':updates,
        'reserved_storage_GiB':256,'confirmation_opened':False,
        'execution_protocol_sha256':bound_sources['experiment-manifests/principled_execution_v1.json']},indent=2)+'\n')
    print(registration.read_text(),flush=True)


if __name__=='__main__':main()
