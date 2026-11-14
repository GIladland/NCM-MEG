"""NCM229: frozen all-control semantic scoring; no generation or fitting."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def register():
    path=ROOT/'experiment-manifests/NCM-229.json'
    if path.exists():raise FileExistsError('Preserve immutable scorer registration')
    registry=json.loads((ROOT/'campaign-status/candidate_epoch_review_20261107/clean_candidate_registry.json').read_text())
    inputs=[(x['candidate'],x['source'],x['source_sha256']) for x in registry['candidates']]
    inputs += [('NCM-226 epoch80 update113200','artifacts/NCM-226/held_full_400.json',None),
               ('NCM-192 update60000','artifacts/NCM-192/held_full_400.json',None)]
    panels={};population=None
    for name,rel,digest in inputs:
        p=ROOT/rel;d=json.loads(p.read_text())
        if digest is not None and sha(p)!=digest:raise ValueError('Candidate panel changed')
        current={k:fingerprint(d[k]) for k in ['targets','groups']}
        if population is not None and current!=population:raise ValueError('Different400 rows')
        population=current
        panels[name]={'path':rel,'sha256':sha(p),'generation_manifest_sha256':d['manifest_sha256'],
            'update':d['update'],'epoch':d.get('epoch'),'rows':400}
    m={'experiment_id':'NCM-229','status':'REGISTERED','registration_date':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'user_authorization':'2026-11-08 user requests BERTScore uplift for new epoch80 and main candidates.',
        'stage':'posthoc_frozen_metric_diagnostic','principal_change':'Score saved outputs only with unchanged RoBERTa-large/layer17/no-IDF recipe.',
        'trainable_parameter_groups':[],'optimizer_updates':0,'new_generations':0,
        'primary_metric':'Strict content relative to registered generative controls remains primary; BERTScore is diagnostic.',
        'panels':panels,'data_fingerprints':population,
        'controls':['matched','shuffled','circular','absent','mean_prediction','frequency_prior','duration_matched'],
        'frequency_prior_role':'lexical_reference_only',
        'metric':{'name':'BERTScore','model_type':'roberta-large','num_layers':17,'idf':False,'lang':'en',
            'model_revision':'722cf37b1afa9454edce342e7895e588b6ff1d59',
            'config_sha256':'82ba49810e6441735e696033ac2512ee09da555507b2917ac3865b202d592cc3',
            'model_snapshot':'/home/glandau/.cache/huggingface/hub/models--roberta-large/snapshots/722cf37b1afa9454edce342e7895e588b6ff1d59',
            'rescale_with_baseline':True,'report':['raw_F1','rescaled_F1','matched_minus_each_control'],
            'batch_size':32,'cpu_threads':4,'device':'cpu','network':'OFFLINE'},
        'sources':{p:sha(ROOT/p) for p in ['scripts/score_clean_candidates_bertscore.py','brainncm/frozen_text_metrics.py',
            'brainncm/strict_content_words.py','brainncm/collapse_diagnostics.py']},
        'fixed_inputs':{'artifacts/NCM-172/result.json':sha(ROOT/'artifacts/NCM-172/result.json')},
        'completion_gate':'Every registered400-row panel and all seven conditions, finite row scores and identical scorer.',
        'resources':{'cpus':4,'memory_GiB':12,'wall_hours':4,'gpus':0},
        'wandb':{'entry_role':'no_new_run_scorer_only'},'artifact_root':'artifacts/NCM-229',
        'test_lock_state':'CLOSED','final_test_opened':False}
    save(path,m);print('REGISTERED NCM229',flush=True)


def run():
    mp=ROOT/'experiment-manifests/NCM-229.json';m=json.loads(mp.read_text())
    for p,digest in {**m['sources'],**m['fixed_inputs']}.items():
        if sha(ROOT/p)!=digest:raise ValueError('Source/input drift: '+p)
    if sha(Path(m['metric']['model_snapshot'])/'config.json')!=m['metric']['config_sha256']:raise ValueError('Metric snapshot changed')
    out=ROOT/m['artifact_root'];out.mkdir(exist_ok=True)
    if (out/'result.json').exists():print('ALREADY_COMPLETED');return
    mapping=json.loads((ROOT/'artifacts/NCM-172/result.json').read_text())['map']
    if sorted(mapping)!=list(range(400)):raise ValueError('Duration map changed')
    panels={}
    for name,spec in m['panels'].items():
        p=ROOT/spec['path'];d=json.loads(p.read_text())
        if sha(p)!=spec['sha256'] or d['manifest_sha256']!=spec['generation_manifest_sha256']:raise ValueError('Panel drift')
        if any(fingerprint(d[k])!=m['data_fingerprints'][k] for k in ['targets','groups']):raise ValueError('Population drift')
        d['outputs']['duration_matched']=[d['outputs']['matched'][i] for i in mapping]
        if set(d['outputs'])!=set(m['controls']) or any(len(x)!=400 for x in d['outputs'].values()):raise ValueError('Incomplete controls')
        panels[name]=d
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import torch
    import numpy as np
    import bert_score
    from bert_score import BERTScorer
    torch.set_num_threads(4)
    scorer=BERTScorer(model_type='roberta-large',num_layers=17,idf=False,lang='en',rescale_with_baseline=True,device='cpu',batch_size=32,nthreads=4)
    if scorer._model.config._commit_hash!=m['metric']['model_revision']:raise ValueError('BERT model revision differs')
    baseline=scorer.baseline_vals.numpy().astype(np.float64)
    save(out/'scorer_seal.json',{'manifest_sha256':sha(mp),'hash_code':scorer.hash,'baseline_sha256':sha(scorer.baseline_path),
        'torch_version':torch.__version__,'bert_score_version':bert_score.__version__,
        'model_commit':scorer._model.config._commit_hash,'final_test_opened':False})
    cache_path=out/'pair_cache.json'
    cache=json.loads(cache_path.read_text()) if cache_path.exists() else {'manifest_sha256':sha(mp),'pairs':{}}
    if cache['manifest_sha256']!=sha(mp):raise ValueError('Wrong scorer cache')
    pairs=cache['pairs']
    result={'experiment_id':'NCM-229','manifest_sha256':sha(mp),'metric':m['metric'],'panels':{},
        'new_generations':0,'optimizer_updates':0,'final_test_opened':False}
    for name,d in panels.items():
        scores={};row_scores={}
        # Publish each complete condition as it arrives, retaining all controls.
        for control in m['controls']:
            missing={fingerprint([g,t]):(g,t) for g,t in zip(d['outputs'][control],d['targets']) if fingerprint([g,t]) not in pairs}
            todo=list(missing.items())
            for start in range(0,len(todo),128):
                batch=todo[start:start+128]
                values=scorer.score([x[1][0] for x in batch],[x[1][1] for x in batch])
                scaled=np.stack([v.numpy() for v in values],axis=1).astype(np.float64)
                raw=scaled*(1-baseline)+baseline
                if not np.isfinite(raw).all():raise ValueError('Nonfinite BERTScore')
                for (key,_),row in zip(batch,raw):pairs[key]=row.tolist()
                save(cache_path,cache)
            raw=np.asarray([pairs[fingerprint([g,t])] for g,t in zip(d['outputs'][control],d['targets'])])
            row_scores[control]=raw.tolist()
            scores[control]={'raw_F1':float(raw[:,2].mean()),'rescaled_F1':float(((raw[:,2]-baseline[2])/(1-baseline[2])).mean())}
            scores[control]['raw_uplift_from_matched']=scores['matched']['raw_F1']-scores[control]['raw_F1']
            print(json.dumps({'panel':name,'control':control,**scores[control]}),flush=True)
        result['panels'][name]={'source':m['panels'][name],'scores':scores}
        save(out/(name.replace(' ','_')+'_rows.json'),row_scores)
        save(out/'partial.json',result)
    result['status']='COMPLETED_FROZEN_COMPARISON';save(out/'result.json',result)


if __name__=='__main__':
    register() if '--register' in sys.argv else run()
