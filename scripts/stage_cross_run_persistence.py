#!/usr/bin/env python3
"""Freeze saved-output inventory for a CPU-only cross-run diagnostic."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]
ARMS={
    'direct': [('NCM-069',43,100)],
    'temporal_cross_attention':[('NCM-064',1,2),('NCM-075',3,50)],
    'temporal_soft_prefix':[('NCM-094',1,50)],
    'temporal_margin':[('NCM-099',1,20),('NCM-126',21,50)],
    'prefix10':[('NCM-103',1,20)],
    'bilateral5s':[('NCM-087',1,2),('NCM-088',3,26)],
    'plain_moth':[('NCM-116',1,60)],
    'indicator_moth':[('NCM-120',1,60)],
    'content_only':[('NCM-124',1,60)],
    'soft_prefix_margin':[('NCM-131',1,60)],
    'soft_prefix_margin_content':[('NCM-135',1,60)],
    'legacy56':[('NCM-050',21,50)],
}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('registered ARC project required')
    root=ROOT/'artifacts/NCM-140';root.mkdir(exist_ok=True)
    if (root/'inventory.json').exists():raise FileExistsError('inventory already frozen')
    cutoff=time.time()-2
    inventory={'experiment_id':'NCM-140','frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'cutoff_unix':cutoff,'window_rule':'Latest8 complete epoch panels available at cutoff, without consulting scores; no best-epoch selection.',
               'arms':{},'manifests':{},'single_checkpoints':{},'final_test_opened':False}
    members={}
    for name,segments in ARMS.items():
        candidates={}
        for eid,low,high in segments:
            manifest=ROOT/f'experiment-manifests/{eid}.json'
            if manifest.exists():
                relative=f'input_manifests/{eid}.json';members[relative]=manifest
                inventory['manifests'][eid]={'path':relative,'sha256':sha(manifest)}
            patterns=['sessions11_12_epoch_*.json'] if name=='legacy56' else ['held_full400_epoch_*.json','held_full_400_epoch_*.json']
            for pattern in patterns:
                for path in (ROOT/'artifacts'/eid).glob(pattern):
                    match=re.search(r'epoch_(\d{3})\.json$',path.name)
                    if not match or path.stat().st_mtime>cutoff:continue
                    epoch=int(match.group(1))
                    if not low<=epoch<=high:continue
                    if epoch in candidates:raise ValueError('duplicate lineage epoch')
                    candidates[epoch]=(eid,path)
        selected=sorted(candidates)[-8:]
        arm={'segments':segments,'available_epochs':sorted(candidates),'window_epochs':selected,
             'status':'AVAILABLE_FULL_WINDOW' if len(selected)==8 else 'INSUFFICIENT_EPOCH_PANELS',
             'files':[],'native_rows':425 if name=='legacy56' else 400}
        for epoch in selected:
            eid,path=candidates[epoch];value=json.loads(path.read_text())
            n=arm['native_rows']
            if (value['epoch']!=epoch or len(value['targets'])!=n or
                    set(value['outputs'])!={'matched','circular','shuffled','absent','mean_prediction','frequency_prior'}
                    or any(len(v)!=n for v in value['outputs'].values())):
                raise ValueError('partial or wrong saved panel: '+str(path))
            relative=f'inputs/{eid}/{path.name}';members[relative]=path
            arm['files'].append({'epoch':epoch,'experiment_id':eid,'path':relative,'sha256':sha(path),
                                 'generation_manifest_sha256':value.get('manifest_sha256')})
        inventory['arms'][name]=arm
    for eid in ['NCM-136','NCM-137']:
        root_e=ROOT/f'artifacts/{eid}/update_030000'
        paths=[root_e/'result.json',root_e/'validation400.json']
        if all(p.exists() and p.stat().st_mtime<=cutoff for p in paths):
            records=[]
            for path in paths:
                relative=f'snapshots/{eid}/{path.name}';members[relative]=path
                records.append({'path':relative,'sha256':sha(path)})
            inventory['single_checkpoints'][eid]={'status':'SINGLE_CHECKPOINT_NOT_LONGITUDINAL','files':records}
        else:inventory['single_checkpoints'][eid]={'status':'NO_COMPLETE_RESULT_AT_CUTOFF'}
    (root/'inventory.json').write_text(json.dumps(inventory,indent=2,sort_keys=True)+'\n')
    with tarfile.open(root/'input_bundle.tar.gz','w:gz') as archive:
        archive.add(root/'inventory.json',arcname='inventory.json')
        for relative,path in sorted(members.items()):archive.add(path,arcname=relative)
    print(json.dumps({'inventory':str(root/'inventory.json'),'bundle':str(root/'input_bundle.tar.gz'),
                     'windows':{k:v['window_epochs'] for k,v in inventory['arms'].items()},
                     'single_checkpoints':inventory['single_checkpoints']},indent=2))


if __name__=='__main__':main()
