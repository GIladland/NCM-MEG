#!/usr/bin/env python3
"""NCM172: additional input assignment using immutable cached generations only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.duration_matched_control import duration_derangement,map_diagnostics
from brainncm.strict_content_words import strict_content_overlap_metrics


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,d):path.write_text(json.dumps(d,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--export-training-metadata',action='store_true');a=p.parse_args()
    m=read(ROOT/'experiment-manifests/NCM-172.json')
    for path,digest in m['sources'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Control source changed')
    out=ROOT/'artifacts/NCM-172';out.mkdir(exist_ok=True)
    if a.export_training_metadata:
        for item in m['raw_training_inputs'].values():
            path=Path(item['path']) if item['path'].startswith('/data/') else ROOT/item['path']
            if sha(path)!=item['sha256']:raise ValueError('Training metadata source changed')
        signals=read(m['raw_training_inputs']['signals']['path'])
        probe=read(ROOT/'artifacts/NCM-141/probe_selection.json')
        held=read(ROOT/'artifacts/NCM-157/window_metadata.json')['rows']
        held_ids={r['source_index'] for r in held};ids=probe['source_indices'][:32]
        if len(ids)!=32 or held_ids.intersection(ids):raise ValueError('Training/development boundary differs')
        rows=[]
        for i in ids:
            r=signals['rows'][i];rows.append({'source_index':i,'group':r['group'],
                'duration_seconds':(r['end_sample']-r['start_sample'])/signals['sample_frequency']})
        save(out/'training_metadata.json',{'manifest_sha256':sha(ROOT/'experiment-manifests/NCM-172.json'),'rows':rows,
            'raw_signal_values_read':False,'target_text_read':False,'final_test_opened':False})
        print('Exported32 training metadata rows only');return
    for path,digest in m['inputs'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen input changed')
    if (out/'result.json').exists():raise FileExistsError('Completed duration control preserved')
    training=read(out/'training_metadata.json')
    if training['manifest_sha256']!=sha(ROOT/'experiment-manifests/NCM-172.json'):raise ValueError('Metadata lineage differs')
    tr=training['rows'];td=[r['duration_seconds'] for r in tr];tg=[r['group'] for r in tr]
    before,mode=duration_derangement(td,tg,allow_global=True)
    replay,_=duration_derangement(json.loads(json.dumps(td)),json.loads(json.dumps(tg)),allow_global=True)
    if before!=replay:raise ValueError('Training-only mapping replay differs')
    save(out/'TRAIN_ONLY_REPLAY_PASSED.json',{'status':'SMOKE_PASSED','rows':32,'map':before,'mode':mode,
         'new_model_generation':False,'reason':'Input routing only; original model all-condition reload gate is inherited unchanged.'})
    meta=read(ROOT/'artifacts/NCM-157/window_metadata.json')['rows'];durations=[r['duration_seconds'] for r in meta];groups=[r['group'] for r in meta]
    mapping,mode=duration_derangement(durations,groups)
    panels={}
    for name,item in m['panels'].items():
        d=read(ROOT/item['path'])
        if sha(ROOT/item['path'])!=item['sha256'] or d['groups']!=groups or len(d['targets'])!=400:raise ValueError('Panel lineage differs')
        texts=[d['outputs']['matched'][j] for j in mapping]
        scores={c:strict_content_overlap_metrics(v,d['targets']) for c,v in {**d['outputs'],'duration_matched':texts}.items()}
        panels[name]={'source_sha256':item['sha256'],'strict_f1':{c:v['f1'] for c,v in scores.items()},
                      'rows_hit':{c:sum(x['f1']>0 for x in v['per_sample']) for c,v in scores.items()}}
    result={'experiment_id':'NCM-172','status':'COMPLETED_CACHED_CONTROL','manifest_sha256':sha(ROOT/'experiment-manifests/NCM-172.json'),
            'map':mapping,'mode':mode,'mapping_diagnostics':map_diagnostics(mapping,durations),'panels':panels,
            'interpretation':'Exact reassignment of input-bound cached deterministic outputs; references scorer-only. Additional diagnostic retains all six original controls and historical endpoints.',
            'new_generations':0,'optimizer_updates':0,'new_wandb_entries':0,'final_test_opened':False}
    save(out/'result.json',result);print(json.dumps(result))


if __name__=='__main__':main()
