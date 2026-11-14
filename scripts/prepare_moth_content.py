#!/usr/bin/env python3
"""Guarded isolated trainers and immutable mixed-content registrations."""
import copy
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/engs-pnpl/glandau/BrainNCM')
def digest(value):return hashlib.sha256(value).hexdigest()
def mutate(source,replacements):
    for old,new in replacements:
        if source.count(old)!=1:raise ValueError('template drift: '+old[:100])
        source=source.replace(old,new)
    return source

def build_trainer():
    source=(ROOT/'scripts/train_content_word_auxiliary.py').read_text()
    source=mutate(source,[
        ('from validate_content_word_auxiliary import validate','from validate_moth_content import validate\nfrom brainncm.mixed_moth_dataset import MixedRows, MothRows'),
        ('    indices = np.asarray(np.load(a.stage0_dir / f"{selection}_indices.npy"), dtype=np.int64)',
         '    indices = np.asarray(np.load(a.stage0_dir / f"{selection}_sherlock_indices.npy"), dtype=np.int64)\n    moth_indices = np.asarray(np.load(a.stage0_dir / f"{selection}_moth_indices.npy"), dtype=np.int64)'),
        ('    train = RawRows(a.assets_dir, indices)','    train = MixedRows(RawRows(a.assets_dir, indices), MothRows(Path(m["data"]["moth_assets"]), moth_indices))')])
    return source.replace('-content-word-','-moth-content-').replace('Registered Sherlock-only content-word auxiliary arm;','Registered naturally interleaved MOTH/content arm;')

def build_ranker():
    source=(ROOT/'scripts/evaluate_meg_lexical_rerank.py').read_text()
    source=mutate(source,[
        ('from validate_meg_lexical_rerank import validate, sha','from validate_moth_content import validate_ranking as validate, sha\nfrom brainncm.mixed_moth_dataset import MixedRows\nfrom brainncm.moth_meg_only import MothMEGOnlyRows'),
        ("    train = MEGOnlyRows(assets,np.load(stage0/'train_indices.npy'))\n    fitted = MEGOnlyRows(assets,np.load(stage0/'capacity32_indices.npy'))\n    if len(train)!=11315 or len(fitted)!=32: raise ValueError('training selection changed')",
         "    moth_assets = Path(manifests[0]['data']['moth_assets'])\n    def mixed(selection):\n        return MixedRows(MEGOnlyRows(assets,np.load(stage0/(selection+'_sherlock_indices.npy'))),\n                         MothMEGOnlyRows(moth_assets,np.load(stage0/(selection+'_moth_indices.npy'))))\n    train = mixed('train'); fitted = mixed('capacity32')\n    if len(train)!=13967 or len(fitted)!=32: raise ValueError('training selection changed')"),
        ("set(train.indices)&set(held.indices)","set(train.sherlock.indices)&set(held.indices)")])
    return source.replace('meg_lexical_rerank_v1/update_','moth_content_v1/update_').replace('[136,137]','[155,156]').replace('NCM-124.json','NCM-154.json')

def build_files():
    files={'scripts/train_moth_content.py':build_trainer(),'scripts/evaluate_moth_content_ranking.py':build_ranker()}
    names=[*files,'scripts/prepare_moth_content.py','scripts/validate_moth_content.py','scripts/run_moth_content_stage.py',
           'scripts/moth_content_control.py','scripts/seal_moth_content_checkpoint.py','submit-jobs/moth_content.sbatch',
           'submit-jobs/moth_content_ranking.sbatch','brainncm/moth_meg_only.py','experiment-manifests/moth_content_v1.contract.md']
    additions={name:{'path':str(REMOTE/name),'sha256':digest(files[name].encode() if name in files else (ROOT/name).read_bytes()),'required_now':True} for name in names}
    mixed=json.loads((ROOT/'experiment-manifests/NCM-116.json').read_text())
    for phase,n in enumerate(range(151,155)):
        m=copy.deepcopy(json.loads((ROOT/f'experiment-manifests/NCM-{121+phase}.json').read_text()))
        m.update(experiment_id=f'NCM-{n}',campaign='moth_content_v1',registration_date='2026-11-02',status='REGISTERED',
            stage=m['stage'].replace('-content-word-','-moth-content-'),artifact_root=str(REMOTE/f'artifacts/NCM-{n}'),
            question='Does natural MOTH interleaving improve the content-loss parent and its fixed lexical reranking?',
            principal_change='Natural interleaving of2652 audited MOTH training rows with11315 Sherlock rows; retain the same4454-word head/loss.',
            baseline='NCM-124 same content-loss recipe without MOTH; NCM-116 plain MOTH without content loss; fixed direct44.',
            user_authorization='2026-11-02 user requests further training and MOTH interleaving after examining lexical30k generations.',
            text_exposure_policy=mixed['text_exposure_policy'],formal_stage3_pass=False)
        m['runtime_sources']={'trainer':'scripts/train_moth_content.py','validator':'scripts/validate_moth_content.py'}
        m['data'].update(mixed['data']);m['data']['train_rows']=13967;m['data']['moth_rows']=2652
        m['data']['stage0_audit']=str(REMOTE/'artifacts/NCM-108/audit.json')
        m['data']['vocabulary_policy']='Retain frozen Sherlock-only4454-word vocabulary; MOTH OOV receives no lexical label.'
        for key in ['moth_clean_audit','sherlock_source_audit']:m['parents'][key]=copy.deepcopy(mixed['parents'][key])
        m['parents']['mixed_comparator_manifest']={'path':str(REMOTE/'experiment-manifests/NCM-116.json'),'sha256':digest((ROOT/'experiment-manifests/NCM-116.json').read_bytes()),'required_now':True}
        m['parents']['mixed_stage0_manifest']={'path':str(REMOTE/'experiment-manifests/NCM-108.json'),'sha256':digest((ROOT/'experiment-manifests/NCM-108.json').read_bytes()),'required_now':True}
        for key,value in additions.items():m['parents']['mixed_'+key.replace('/','_')]=value
        previous='NCM-108' if phase==0 else f'NCM-{n-1}';marker=['READY.json','SMOKE_PASSED.json','PASSED_FITTED.json','PASSED_FITTED.json'][phase]
        m['runtime_prerequisite']={'experiment_id':previous,'marker':str(REMOTE/'artifacts'/previous/marker),'allowed_status':[['PASSED'],['SMOKE_PASSED'],['PASSED_FITTED'],['PASSED_FITTED']][phase]}
        m['prerequisites']={'previous_stage':copy.deepcopy(m['runtime_prerequisite'])}
        m['scheduler_segments']['max_campaign_gpus']=4
        m['wandb'].update(run_id='ncm154-moth-content-word-s82',experiment_key='ncm154-moth-content-word-s82',run_name='Sherlock+MOTH | content-word loss | natural interleaving | seed82')
        files[f'experiment-manifests/NCM-{n}.json']=json.dumps(m,indent=2,sort_keys=True)+'\n'
    parent=json.loads(files['experiment-manifests/NCM-154.json'])
    for n,original in [(155,136),(156,137)]:
        m=copy.deepcopy(json.loads((ROOT/f'experiment-manifests/NCM-{original}.json').read_text()))
        run=f'ncm{n}-moth-content-'+('code-rank-s82' if n==155 else 'lexical-rank-s82')
        m.update(experiment_id=f'NCM-{n}',campaign='moth_content_ranking_v1',registration_date='2026-11-02',status='REGISTERED',
            artifact_root=str(REMOTE/f'artifacts/NCM-{n}'),data=copy.deepcopy(parent['data']),parent_experiment_id='NCM-154',
            parent_manifest_sha256=digest(files['experiment-manifests/NCM-154.json'].encode()),
            user_authorization=parent['user_authorization'],principal_change='Apply the unchanged paired frozen ranking rule to the naturally interleaved MOTH/content parent.',
            baseline='Paired identical-checkpoint code/repetition ranker, identical-checkpoint greedy, NCM136/137 Sherlock-only snapshots and fixed direct44.')
        for key,value in additions.items():m['parents']['mixed_'+key.replace('/','_')]=value
        for key in ['moth_clean_audit','mixed_comparator_manifest','mixed_stage0_manifest']:m['parents'][key]=parent['parents'][key]
        m['parents']['parent_manifest']={'path':str(REMOTE/'experiment-manifests/NCM-154.json'),'sha256':m['parent_manifest_sha256'],'required_now':True}
        m['parents']['snapshot_source']=additions['scripts/seal_moth_content_checkpoint.py']
        for key,name in [('evaluator','scripts/evaluate_moth_content_ranking.py'),('validator','scripts/validate_moth_content.py'),
                         ('launcher','submit-jobs/moth_content_ranking.sbatch'),('registration_source','scripts/prepare_moth_content.py'),
                         ('contract','experiment-manifests/moth_content_v1.contract.md')]:m['parents'][key]=additions[name]
        m['runtime_sources']={'evaluator':'scripts/evaluate_moth_content_ranking.py','trainer':None,'validator':'scripts/validate_moth_content.py'}
        m['parent_gate_policy']='Require completed NCM-151/152/153 independent mixed-content gates; new training-only32-row all-condition code/decision replay before development generation.'
        m['runtime_prerequisite']=copy.deepcopy(parent['runtime_prerequisite'])
        m['prerequisites']={'parent_capacity4':'NCM-152 PASSED_FITTED','parent_capacity32':'NCM-153 PASSED_FITTED','per_checkpoint_snapshot':'Hash-sealed exact NCM154 update30000/60000 after successful allocation.'}
        m['wandb'].update(run_id=run,experiment_key=run,run_name='Sherlock+MOTH | frozen '+('code/repetition ranking' if n==155 else 'MEG lexical ranking')+' | seed82')
        files[f'experiment-manifests/NCM-{n}.json']=json.dumps(m,indent=2,sort_keys=True)+'\n'
    return files

if __name__=='__main__':
    print('*** Begin Patch')
    for relative,content in build_files().items():
        if (ROOT/relative).exists():raise FileExistsError(relative)
        print('*** Add File: '+relative);print('\n'.join('+'+line for line in content.splitlines()))
    print('*** End Patch')
