#!/usr/bin/env python3
"""Fail-closed preflight for the raw-MEG conformer/NCM campaign."""
import argparse, hashlib, json
from pathlib import Path

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()

p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--allow-missing-prerequisite',action='store_true'); a=p.parse_args()
m=json.loads(a.manifest.read_text())
if m.get('campaign')!='raw_meg_conformer_ncm_60k_v1': raise ValueError('wrong campaign')
if m.get('no_exact_generation') is not True: raise ValueError('exact generation is not prohibited')
if m['data'].get('excluded_sherlock1_sessions') != [11,12]: raise ValueError('excluded sessions changed')
for name,row in m['parents'].items():
 q=Path(row['path'])
 if row.get('required_now',True) and not q.is_file(): raise FileNotFoundError(q)
 if q.is_file() and digest(q)!=row['sha256']: raise ValueError(f'parent changed: {name}')
pr=m.get('runtime_prerequisite')
if pr and not a.allow_missing_prerequisite:
 q=Path(pr['marker'])
 if not q.is_file() or json.loads(q.read_text()).get('status')!=pr['required_status']: raise RuntimeError(f'unpassed prerequisite: {q}')
print(json.dumps({'status':'VALID','experiment_id':m['experiment_id'],'manifest_sha256':digest(a.manifest)}))
