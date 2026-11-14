"""Fail-closed registration/data/phase/identity checks for NCM-121--124."""
import json
from pathlib import Path
import sys
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.wandb_validation_contract import validate_manifest, validate_manifest_set

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def validate(path,pending=False):
    m=json.loads(Path(path).read_text())
    n=int(m['experiment_id'].split('-')[1]); phase=n-121
    if not 0<=phase<=3 or m['campaign']!='content_word_auxiliary_v1':raise ValueError('unregistered experiment')
    validate_manifest(m)
    if not m['no_exact_generation'] or m['test_lock_state']!='LOCKED_UNAVAILABLE':raise ValueError('input/test boundary')
    if m['objective']!={'kind':'strict_content_word_presence','weight':.20,'minimum_document_frequency':2,'head_seed':10082,'dropped_rows':'excluded'}:raise ValueError('objective changed')
    if m['completion_gate']['optimizer_updates']!=[2,5000,10000,60000][phase]:raise ValueError('budget changed')
    if m['stage']!=['1-content-word-smoke','2a-content-word-capacity4','2b-content-word-capacity32','3-content-word-fixed60k'][phase]:raise ValueError('stage changed')
    base=json.loads((ROOT/'experiment-manifests/NCM-055.json').read_text())
    for k in ['optimizer','controls','seeds','frozen_parameters']:
        if m[k]!=base[k]:raise ValueError(f'direct comparator recipe changed: {k}')
    if m['data']['train_rows']!=11315 or m['data']['validation_rows']!=400 or m['data']['moth_rows']!=0:raise ValueError('population changed')
    if phase in (1,2) and m['success_gate']!={'matched_strict_f1_min':[.8,.5][phase-1],'worst_control_margin_min':[.5,.25][phase-1]}:raise ValueError('fitted gate changed')
    if phase==3 and m['scheduler_segments']['segment_end_updates']!=list(range(5000,60001,5000)):raise ValueError('segments changed')
    for name,record in m['parents'].items():
        p=Path(record['path'])
        if not p.is_file() or sha(p)!=record['sha256']:raise ValueError(f'changed parent: {name}')
    ready=Path(m['data']['selection_root'])/'READY.json'
    state=json.loads(ready.read_text())
    if state['status']!='PASSED':raise ValueError('unpassed data audit')
    for name,digest in state['files'].items():
        if sha(ready.parent/name)!=digest:raise ValueError('changed original row selection')
    vocab=json.loads(Path(m['data']['vocabulary_path']).read_text())
    if vocab['validation_used_for_vocabulary'] or vocab['test_opened'] or vocab['training_rows']!=11315:raise ValueError('lexical supervision leak')
    if vocab['train_indices_sha256']!=m['parents']['raw_train_indices']['sha256']:raise ValueError('vocabulary training split changed')
    marker=Path(m['runtime_prerequisite']['marker'])
    if marker.exists():
        receipt=json.loads(marker.read_text())
        if receipt['status'] not in m['runtime_prerequisite']['allowed_status']:raise ValueError('failed prerequisite')
        if phase and receipt.get('manifest_sha256')!=sha(ROOT/f'experiment-manifests/NCM-{n-1:03d}.json'):raise ValueError('gate lineage changed')
    elif not pending:raise ValueError('missing prerequisite')
    validate_manifest_set(json.loads((ROOT/f'experiment-manifests/NCM-{j:03d}.json').read_text()) for j in range(121,125))
    return m

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pending',action='store_true');a=p.parse_args()
    m=validate(a.manifest,a.pending);print('VALID '+m['experiment_id']+' '+sha(a.manifest))
