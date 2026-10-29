#!/usr/bin/env python3
"""Train-only eligibility and lineage audit for temporal-memory pilots."""
import argparse,hashlib,json,re,sys
from pathlib import Path
import numpy as np
from train_temporal_memory_pilot import validate,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from brainncm.strict_content_words import strict_content_tokens

p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
m=validate(a.manifest)
if m['stage']!='audit':raise ValueError('audit manifest required')
out=Path(m['artifact_root'])
if out.exists():raise FileExistsError('audit must be immutable')
assets=Path(m['data']['assets']);original=Path(m['data']['original_stage0'])
with np.load(assets/'metadata.npz',allow_pickle=True) as z:
    sentences=np.asarray(z['sentence']).astype(str);groups=np.asarray(z['group']).astype(str)
train=np.load(original/'train_indices.npy');held=np.load(assets/'validation_indices.npy')
if len(train)!=11315 or len(held)!=400 or set(train)&set(held) or set(groups[train])&set(groups[held]):raise ValueError('population/split mismatch')
verbs=set('was were had said has have is are did do does could would will saw went came found took asked looked told felt seemed knew thought'.split())
header=re.compile(r'^(chapter\b|book\s+[ivxlcdm0-9]+\b|the adventure of\b|the adventures of\b|sherlock holmes\b)',re.I)
def eligible(i):
    words=re.findall(r'[a-z]+',sentences[i].lower())
    return len(words)>=10 and len(strict_content_tokens(sentences[i]))>=3 and bool(set(words)&verbs) and not header.search(sentences[i])
rank=lambda i:hashlib.sha256(f'82:{i}:{sentences[i]}'.encode()).hexdigest()
by_group={}
for i in sorted([int(i) for i in train if eligible(int(i))],key=rank):by_group.setdefault(groups[i],[]).append(i)
ordered=sorted(by_group,key=lambda g:hashlib.sha256(('82:'+g).encode()).hexdigest())
selected=[];used=set()
for g in ordered:
    pair=[]
    for i in by_group[g]:
        key=' '.join(re.findall(r"[a-z0-9']+",sentences[i].lower()))
        if key not in used and key not in [x[1] for x in pair]:pair.append((i,key))
        if len(pair)==2:break
    if len(pair)==2:
        selected.extend(i for i,k in pair);used.update(k for i,k in pair)
    if len(selected)==32:break
if len(selected)!=32:raise ValueError('cannot construct narrative recording-paired capacity panel')
out.mkdir(parents=True)
np.save(out/'train_indices.npy',train);np.save(out/'capacity4_indices.npy',np.asarray(selected[:4]));np.save(out/'capacity32_indices.npy',np.asarray(selected))
audit={'experiment_id':m['experiment_id'],'manifest_sha256':sha(a.manifest),'train_rows':11315,'historical_development_rows':400,'overlap_rows':0,'recording_overlap':0,'capacity4_rows':selected[:4],'capacity32_rows':selected,'capacity_eligibility':'at least10 words, at least3 strict content words, a fixed finite/modal verb inventory, no registered title/chapter prefix; all rows already pass original48-token audit','capacity_groups':{g:int(sum(groups[i]==g for i in selected)) for g in sorted(set(groups[selected]))},'free_generation_inputs':'MEG-derived memory or registered controls only','warm_start':m['warm_start'],'original_stage0_audit_sha256':sha(original/'audit.json'),'protected_test_opened':False,'validation_generations':0}
(out/'audit.json').write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')
files={q.name:sha(q) for q in out.iterdir() if q.is_file()}
(out/'READY.json').write_text(json.dumps({'status':'PASSED','files':files,'manifest_sha256':sha(a.manifest)},indent=2)+'\n')
print(json.dumps(audit,indent=2),flush=True)
