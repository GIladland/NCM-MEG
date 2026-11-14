#!/usr/bin/env python3
"""Fail-closed identity, initialization, purged-data and prerequisite checks."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
REMOTE='/data/engs-pnpl/glandau/BrainNCM'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def local_path(path):
    return ROOT/str(path)[len(REMOTE)+1:] if str(path).startswith(REMOTE+'/') else Path(path)
def validate(path,pending=False,sources_only=False):
    from brainncm.wandb_validation_contract import validate_manifest
    m=json.loads(Path(path).read_text());validate_manifest(m)
    contract=json.loads((ROOT/'experiment-manifests/joint_lexical_v1.contract.json').read_text())
    arm=contract['arms'].get(m['arm'])
    if arm is None or m['experiment_id'] not in arm['experiments']:raise ValueError('Unregistered arm/ID')
    index=arm['experiments'].index(m['experiment_id'])
    if m['objective']!=arm['objective'] or m['initialization']!=contract['initialization']:raise ValueError('Objective or initialization changed')
    if m['campaign']!='joint_lexical_v1' or not m['no_exact_generation'] or m['final_test_opened'] or m['test_lock_state']!='LOCKED_UNAVAILABLE':raise ValueError('Campaign/input/test boundary changed')
    if m['completion_gate']['optimizer_updates']!=[2,5000,10000,60000][index]:raise ValueError('Budget changed')
    if m['optimizer']!={**contract['optimizer'],'batch_size':[4,4,32,8][index]}:raise ValueError('Optimizer or full-panel fitted accumulation changed')
    if any('ncm034' in k.lower() or 'resume.pt' in r['path'] for k,r in m['parents'].items()):raise ValueError('Fitted initialization parent forbidden')
    for rel,h in m['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Source changed: '+rel)
    if sources_only:return m
    for k,r in m['parents'].items():
        if sha(r['path'])!=r['sha256']:raise ValueError('Parent/input changed: '+k)
    stage0=Path(m['data']['selection_root']);ready=json.loads((stage0/'READY.json').read_text())
    if ready['status']!='PASSED' or ready['manifest_sha256']!=sha(ROOT/'experiment-manifests/NCM-188.json'):raise ValueError('Unpassed provenance audit')
    for rel,h in ready['files'].items():
        if sha(stage0/rel)!=h:raise ValueError('Purged asset changed: '+rel)
    audit=json.loads((stage0/'audit.json').read_text())
    if audit['current_row_overlap'] or audit['current_recording_overlap'] or audit['remaining_exact_or_strong_text_overlap']:raise ValueError('Unresolved overlap')
    if m['data']['train_rows']!=audit['train_rows'] or m['data']['validation_rows']!=400:raise ValueError('Population changed')
    v=json.loads(Path(m['data']['vocabulary_path']).read_text())
    if v['validation_used_for_vocabulary'] or v['test_opened'] or v['training_rows']!=audit['train_rows']:raise ValueError('Vocabulary provenance failed')
    r=m['runtime_prerequisite'];marker=Path(r['marker'])
    if marker.exists():
        d=json.loads(marker.read_text())
        parent=ROOT/f"experiment-manifests/{r['experiment_id']}.json"
        if d['status'] not in r['allowed_status'] or d.get('manifest_sha256')!=sha(parent):raise ValueError('Gate status/lineage failed')
    elif not pending:raise ValueError('Missing scientific prerequisite '+str(marker))
    return m
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pending',action='store_true');p.add_argument('--sources-only',action='store_true');a=p.parse_args()
    m=validate(a.manifest,pending=a.pending,sources_only=a.sources_only);print('VALID '+m['experiment_id']+(' SOURCES_ONLY' if a.sources_only else ' PENDING_ALLOWED' if a.pending else ' READY'))
