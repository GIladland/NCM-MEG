#!/usr/bin/env python3
"""NCM188: eligibility-only exclusion audit; no model fitting or generation."""
import hashlib,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
def main():
    import numpy as np
    from brainncm.strict_content_words import strict_content_tokens
    from brainncm.frozen_text_metrics import words
    m=json.loads((ROOT/'experiment-manifests/NCM-188.json').read_text())
    for rel,h in m['sources'].items():
        if sha(ROOT/rel)!=h:raise ValueError('Audit source changed: '+rel)
    for name,r in m['parents'].items():
        if sha(r['path'])!=r['sha256']:raise ValueError('Audit input changed: '+name)
    out=Path(m['artifact_root']);out.mkdir(exist_ok=False)
    asset=Path(m['data']['assets']);meta=np.load(asset/'metadata.npz',allow_pickle=True)
    text=np.asarray(meta['sentence']).astype(str);group=np.asarray(meta['group']).astype(str)
    train=np.load(asset/'train_indices.npy');held=np.load(asset/'validation_indices.npy')
    if len(train)!=11315 or len(held)!=400 or set(train)&set(held) or set(group[train])&set(group[held]):raise ValueError('Split changed')
    key=lambda t:' '.join(re.findall('[a-z]+',t.lower()))
    def grams(t):
        w=key(t).split();return set(tuple(w[i:i+5]) for i in range(len(w)-4)) if len(w)>=8 else set()
    exact={key(text[i]) for i in held};heldgrams=[grams(text[i]) for i in held];inv=defaultdict(set)
    for j,gs in enumerate(heldgrams):
        for g in gs:inv[g].add(j)
    kept=[];removed=[]
    for i in train:
        gs=grams(text[i]);candidates=set().union(*(inv[g] for g in gs)) if gs else set()
        reason='exact' if key(text[i]) in exact else 'strong_fivegram' if any(len(gs&heldgrams[j])/len(gs|heldgrams[j])>=.8 for j in candidates) else None
        (removed if reason else kept).append({'source_row':int(i),'reason':reason} if reason else int(i))
    train=np.asarray(kept,dtype=np.int64)
    # Reuse old training-only probes when eligible. No outcome-based replacement.
    original=json.loads((ROOT/'artifacts/NCM-046/audit.json').read_text())
    cap=np.asarray(original['capacity32_indices'],dtype=np.int64)
    if not set(cap).issubset(set(train)):raise ValueError('A probe was purged; register replacement before fitting')
    source_audit=json.loads((asset/'audit.json').read_text())
    signals=json.loads((asset/'signals.json').read_text())
    rows=signals['rows'];trainpaths={rows[int(i)]['h5'] for i in train};heldpaths={rows[int(i)]['h5'] for i in held}
    if trainpaths&heldpaths or len(trainpaths)!=105:raise ValueError('Raw recording overlap or normalization provenance ambiguity')
    # Normalization provenance is independently pinned to the existing preparation source.
    if source_audit['normalization_recordings']!=105 or len(set(group[train]))!=105:raise ValueError('Normalization/training recording provenance changed')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'artifacts/xsum/gpt2',local_files_only=True)
    if any(len(tokenizer.encode(text[int(i)]))+1>48 for i in [*train,*held]):raise ValueError('Overlength rows; no truncation allowed')
    strict=Counter(w for i in train for w in set(strict_content_tokens(text[int(i)])))
    allwords=Counter(w for i in train for w in set(words(text[int(i)])))
    vocab={'words':sorted(w for w,n in strict.items() if n>=2),'all_words':sorted(w for w,n in allwords.items() if n>=2),
           'training_rows':len(train),'minimum_document_frequency':2,'validation_used_for_vocabulary':False,'test_opened':False}
    for name,values in [('train_indices.npy',train),('capacity4_indices.npy',cap[:4]),('capacity32_indices.npy',cap)]:np.save(out/name,values)
    vocab['train_indices_sha256']=sha(out/'train_indices.npy');save(out/'vocabulary.json',vocab)
    save(out/'removed_training_rows.json',removed)
    audit={'experiment_id':'NCM-188','status':'PASSED','source_train_rows':11315,'train_rows':len(train),'development_rows':400,
           'train_recordings':105,'current_row_overlap':0,'current_recording_overlap':[],
           'removed_training_rows':len(removed),'removed_by_reason':dict(Counter(r['reason'] for r in removed)),
           'remaining_exact_or_strong_text_overlap':0,'capacity4':cap[:4].tolist(),'capacity32':cap.tolist(),
           'normalization':'Unchanged105 original training recordings only; held groups excluded; source preparation hashed.',
           'initialization':'Released XSum generator/VQ only, fresh bridge/conformer/heads; no local fitted ancestor.',
           'public_pretraining_sherlock_exposure':'UNKNOWN; not a verified all-pretraining text exclusion claim',
           'historical400_development_exposed':True,'final_test_opened':False,'new_generations':0,'optimizer_updates':0,
           'manifest_sha256':sha(ROOT/'experiment-manifests/NCM-188.json')}
    save(out/'audit.json',audit);files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    save(out/'READY.json',{'status':'PASSED','manifest_sha256':audit['manifest_sha256'],'files':files})
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
