#!/usr/bin/env python3
"""Compare every registered control on both fixed two-epoch pilots."""
import argparse,json
from pathlib import Path
import numpy as np
from train_temporal_memory_pilot import validate,sha
from brainncm.strict_content_words import strict_content_overlap_metrics

p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();m=validate(a.manifest)
if m['stage']!='comparison':raise ValueError('comparison manifest required')
result={'experiment_id':m['experiment_id'],'status':'COMPLETED','manifest_sha256':sha(a.manifest),'evidence_label':'HISTORICALLY_EXPOSED_PAIRED_TWO_EPOCH_PILOT','epochs':{},'no_training_or_generation':True,'formal_stage3_pass':False}
arm_results={mode:json.loads((Path(path)/'result.json').read_text()) for mode,path in m['comparison_arms'].items()}
if arm_results['temporal']['conditioning_initialization_sha256']!=arm_results['pooled']['conditioning_initialization_sha256']:raise ValueError('new-module initialization mismatch')
for epoch in [1,2]:
    panels={mode:json.loads((Path(path)/f'held_full400_epoch_{epoch:03d}.json').read_text()) for mode,path in m['comparison_arms'].items()}
    t,p=panels['temporal'],panels['pooled']
    if t['targets']!=p['targets'] or t['groups']!=p['groups'] or len(t['targets'])!=400:raise ValueError('unaligned comparison')
    if t['circular_index']!=p['circular_index'] or t['shuffled_index']!=p['shuffled_index']:raise ValueError('control maps differ')
    result['epochs'][str(epoch)]={mode:{k:d[k] for k in ['strict_f1','margin','worst_control','per_group','bootstrap','secondary_metrics','collapse_diagnostics']} for mode,d in panels.items()}
    result['epochs'][str(epoch)]['temporal_minus_pooled']={'matched_strict_f1':t['strict_f1']['matched']-p['strict_f1']['matched'],'strongest_control_margin':t['margin']-p['margin']}
    ii=np.random.default_rng(82).integers(0,400,size=(2000,400))
    boot={}
    for mode,d in panels.items():
        rows={c:np.asarray([v['f1'] for v in strict_content_overlap_metrics(o,d['targets'])['per_sample']]) for c,o in d['outputs'].items()}
        boot[mode]={c:v[ii].mean(1) for c,v in rows.items()}
    margin={mode:s['matched']-np.stack([v for c,v in s.items() if c!='matched']).max(0) for mode,s in boot.items()}
    result['epochs'][str(epoch)]['temporal_minus_pooled']['paired_row_bootstrap_95ci_matched_f1']=np.quantile(boot['temporal']['matched']-boot['pooled']['matched'],[.025,.975]).tolist()
    result['epochs'][str(epoch)]['temporal_minus_pooled']['paired_row_bootstrap_95ci_margin']=np.quantile(margin['temporal']-margin['pooled'],[.025,.975]).tolist()
out=Path(m['artifact_root']);out.mkdir(parents=True,exist_ok=False)
(out/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(result,indent=2),flush=True)
