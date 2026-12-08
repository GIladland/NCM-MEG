"""Explicit user cleanup: old immutable epoch snapshots below20 only.

Never touches resumes, new varsity cells, contenders, active writers, metadata,
source bundles, reports or released parent weights. Applies a saved inventory
under the common lock and rechecks inode/size/mtime before each unlink.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new
from load_ahead_queue_20261130 import now,run,save
from brainncm.checkpoint_metadata_20261128 import read_metadata

OUT=ROOT/'campaign-status/user_below20_cleanup_20261205'
LOCK=ROOT/'campaign-status/no_ada_20261111/dispatcher.lock'
KEEP={(237,16),(412,11)}

def strings(x):
    if isinstance(x,str):yield x
    elif isinstance(x,dict):
        for v in x.values():yield from strings(v)
    elif isinstance(x,list):
        for v in x:yield from strings(v)

def protected_points():
    points=set(KEEP)
    def walk(v,eid=None):
        if isinstance(v,dict):
            identity=v.get('experiment_id',v.get('model',eid))
            match=re.fullmatch(r'NCM-?(\d+)',str(identity))
            if match and isinstance(v.get('epoch'),int):points.add((int(match[1]),v['epoch']))
            for part in v.values():walk(part,identity)
        elif isinstance(v,list):
            for part in v:walk(part,eid)
    for p in (ROOT/'experiment-manifests').glob('*.json'):
        if any(w in p.name for w in ['varsity','contender']):walk(read(p))
    return points

def sig(p):
    s=p.lstat();return {'bytes':s.st_size,'inode':s.st_ino,'mtime_ns':s.st_mtime_ns,'links':s.st_nlink}

def live():
    q=run(['squeue','-M','htc','-u','glandau','-h','-o','%i|%j|%T|%Z'])
    ids={int(v) for v in re.findall(r'NCM[-_]?(\d+)',q)}
    # Explicit current campaigns even during CPU handoff, until full terminal.
    for stem,eid in [('ada8_t5seq12_temp16_20261205',513),('ada12_t5seq12_temp16_20261205',517)]:
        p=ROOT/'campaign-status'/stem/'state.json'
        if p.exists():
            state=read(p)
            if state.get('status') not in ['COMPLETED_FIXED40','BLOCKED','STOPPED_BY_USER']:
                if not all(v.get('status')=='COMPLETED_FIXED40' for v in state.get('arms',{}).values()):ids.add(eid)
    return q,ids

def inventory():
    q,active=live();points=protected_points();new=set()
    reg=ROOT/'campaign-status/varsity_20261205/registration.json'
    if reg.exists():new={int(c['experiment_id'].split('-')[1]) for c in read(reg)['cells']}
    # Preserve all explicitly named checkpoint inputs in scientific manifests,
    # including stopped fitted ancestors, without loading tensor data.
    inputs=set()
    for m in (ROOT/'experiment-manifests').glob('NCM-*.json'):
        for value in strings(read(m)):
            if value.endswith('.pt') and 'model_epoch_' in value:
                inputs.add(str((ROOT/value).resolve()) if not Path(value).is_absolute() else value)
    rows=[];kept=[]
    for d in sorted((ROOT/'artifacts').glob('NCM-*')):
        match=re.fullmatch(r'NCM-(\d+)',d.name)
        if not match or not d.is_dir() or d.is_symlink():continue
        eid=int(match[1])
        for p in sorted(d.glob('model_epoch_*.pt')):
            m=re.fullmatch(r'model_epoch_(\d{3})\.pt',p.name)
            if not m or not 0<int(m[1])<20 or p.is_symlink() or not p.is_file():continue
            epoch=int(m[1]);reasons=[]
            if eid in new:reasons.append('NEW_VARSITY_RETAIN_ALL')
            if eid in active:reasons.append('ACTIVE_OR_HANDOFF_KEEP_UNTIL_ORIGINAL_COMPLETION_AUDIT')
            if (eid,epoch) in points:reasons.append('NOMINATED_CONTENDER')
            if str(p) in inputs:reasons.append('EXPLICIT_SCIENTIFIC_CHECKPOINT_INPUT')
            row={'path':str(p),'experiment_id':d.name,'epoch':epoch,**sig(p)}
            if reasons:kept.append({**row,'reasons':reasons});continue
            try:
                header,inode=read_metadata(p)
                if inode!=row['inode'] or header.get('epoch')!=epoch or not header.get('manifest_sha256'):raise ValueError('Snapshot header mismatch')
                manifest=ROOT/'experiment-manifests'/f'NCM-{eid}.json'
                if manifest.exists() and header['manifest_sha256']!=sha(manifest):raise ValueError('Foreign snapshot lineage')
            except Exception as exc:
                kept.append({**row,'reasons':['UNRECOGNIZED_METADATA_PRESERVED: '+str(exc)]});continue
            row['manifest_sha256']=header['manifest_sha256'];row['model_state_sha256']=header.get('model_state_sha256')
            rows.append(row)
    return {'utc':now(),'authorization':'User explicitly confirms delete only snapshots belowepoch20; preserve contenders/resumes/newvarsity. Active old writers deferred to avoid invalidating original all-epoch completion checks.',
            'scope':'Immediate artifacts/NCM-numeric/model_epoch_001..019.pt only; metadata retained. No epoch0/resume/pretrained/proof/source/report deletion.',
            'queue':q,'active_ids':sorted(active),'new_varsity_ids':sorted(new),'delete':rows,'keep':kept,
            'candidate_bytes':sum(r['bytes'] for r in rows),'free_before_bytes':shutil.disk_usage(ROOT/'artifacts').free,'source_sha256':sha(Path(__file__))}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['inventory','apply']);a=parser.parse_args();OUT.mkdir(exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.action=='inventory':
            plan=inventory();write_new(OUT/'inventory.json',plan);print(json.dumps({'files':len(plan['delete']),'GiB':plan['candidate_bytes']/2**30,'deferred_or_preserved':len(plan['keep'])}));return
        plan=read(OUT/'inventory.json')
        if plan['source_sha256']!=sha(Path(__file__)):raise ValueError('Cleanup source drift')
        fresh=inventory();allowed={r['path']:r for r in fresh['delete']}
        if {r['path']:r for r in plan['delete']}!=allowed:raise ValueError('Cleanup inventory changed; no unlink')
        receipt={'utc':now(),'inventory_sha256':sha(OUT/'inventory.json'),'deleted':[],'status':'APPLYING','free_before_bytes':shutil.disk_usage(ROOT/'artifacts').free}
        save(OUT/'receipt.json',receipt)
        for row in plan['delete']:
            p=Path(row['path'])
            if p.resolve()!=p or p.parent.parent!=ROOT/'artifacts' or p.is_symlink() or sig(p)!={k:row[k] for k in ['bytes','inode','mtime_ns','links']}:raise ValueError('Changed/unsafe deletion target')
            p.unlink();receipt['deleted'].append(row)
            save(OUT/'receipt.json',receipt)
        receipt.update(status='COMPLETED_USER_AUTHORIZED_CLEANUP',deleted_bytes=sum(r['bytes'] for r in receipt['deleted']),free_after_bytes=shutil.disk_usage(ROOT/'artifacts').free,protected_opened=False)
        save(OUT/'receipt.json',receipt);print(json.dumps({'status':receipt['status'],'files':len(receipt['deleted']),'GiB':receipt['deleted_bytes']/2**30,'freeGiB':receipt['free_after_bytes']/2**30}))

if __name__=='__main__':main()
