#!/usr/bin/env python3
"""Score a frozen post-hoc error slice; never alter generation or training."""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_overlap_metrics
from brainncm.wandb_validation_contract import panel_metrics, validate_manifest


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def slice_summary(panel,indices):
    texts=panel['outputs']['matched'];counts=Counter(texts)
    scored=strict_content_overlap_metrics(texts,panel['targets'])['per_sample']
    def repeated(text):
        words=text.casefold().split();return any(a==b for a,b in zip(words,words[1:]))
    rows=[{'row':i,'generation':texts[i],'reference':panel['targets'][i],
           'hit':scored[i]['f1']>0,'strict_f1':scored[i]['f1'],
           'overlap_counts':scored[i]['overlap_counts'],
           'mode_collision':counts[texts[i]]>=5,'repetitive':repeated(texts[i])} for i in indices]
    hits=sum(r['hit'] for r in rows)
    return {'rows':len(rows),'rows_hit':hits,'rows_hit_fraction':hits/max(1,len(rows)),
            'mean_strict_f1':sum(r['strict_f1'] for r in rows)/max(1,len(rows)),
            'mode_collision_rows':sum(r['mode_collision'] for r in rows),
            'repetitive_rows':sum(r['repetitive'] for r in rows),
            'hit_and_no_collision_or_repetition':sum(r['hit'] and not r['mode_collision'] and not r['repetitive'] for r in rows),
            'escaped_collision_without_hit':sum(not r['mode_collision'] and not r['hit'] for r in rows),
            'details':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--update',type=int,choices=[30000,60000],required=True)
    a=p.parse_args();manifest_path=ROOT/'experiment-manifests/NCM-139.json'
    m=json.loads(manifest_path.read_text());validate_manifest(m)
    if m['experiment_id']!='NCM-139' or m['trainable_parameters'] or m['final_test_opened']:
        raise ValueError('scorer-only boundary changed')
    for relative,digest in m['sources'].items():
        if sha(ROOT/relative)!=digest:raise ValueError('source changed: '+relative)
    audit_path=ROOT/'artifacts/NCM-138/result.json'
    if sha(audit_path)!=m['fixed_error_slice']['audit_sha256']:raise ValueError('fixed error-slice audit changed')
    audit=json.loads(audit_path.read_text())
    selected=[r['row'] for r in audit['rows'] if r['mode_collision_epochs']>=6]
    if len(selected)!=71 or any(audit['rows'][i]['hit_epochs'] for i in selected):raise ValueError('fixed71-row slice changed')
    complement=[i for i in range(400) if i not in set(selected)]
    complete=ROOT/f'artifacts/meg_lexical_rerank_v1/update_{a.update:06d}/paired_decoding/COMPLETED.json'
    if not complete.exists():raise RuntimeError('paired generation is incomplete; no rescue claim')
    result={'experiment_id':'NCM-139','status':'COMPLETED_HISTORICAL_DIAGNOSTIC','update':a.update,
            'fixed_slice_rows':71,'fixed_slice_definition':'NCM-069 e43-50 exact-output multiplicity>=5 in>=6/8 epochs',
            'selection_role':'post-hoc exposed-development error analysis; never supplies training weights or generation inputs',
            'arms':{},'manifest_sha256':sha(manifest_path),'final_test_opened':False}
    output=ROOT/f'artifacts/NCM-139/update_{a.update:06d}';output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists():raise FileExistsError('rescue report already completed')
    for eid in ['NCM-136','NCM-137']:
        if sha(ROOT/f'experiment-manifests/{eid}.json')!=m['generation_manifests'][eid]:raise ValueError('generation recipe changed')
        root=ROOT/f'artifacts/{eid}/update_{a.update:06d}'
        record=json.loads((root/'result.json').read_text());panel=json.loads((root/'validation400.json').read_text())
        if (record['status']!='COMPLETED_HISTORICAL_DIAGNOSTIC' or record['update']!=a.update
                or record['manifest_sha256']!=m['generation_manifests'][eid]
                or panel['targets']!=[r['reference'] for r in audit['rows']]
                or panel['groups']!=[r['group'] for r in audit['rows']]):raise ValueError('panel identity/completion changed')
        result['arms'][eid]={'panel_sha256':sha(root/'validation400.json'),
            'full400':panel_metrics(panel,'validation400',expected_rows=400),
            'fixed71':slice_summary(panel,selected),'other329':slice_summary(panel,complement)}
        shutil.copyfile(root/'examples.html',output/(eid+'_examples.html'))
    greedy_path=complete.parent/'greedy_full400.json';greedy=json.loads(greedy_path.read_text())
    if greedy['targets']!=[r['reference'] for r in audit['rows']]:raise ValueError('greedy reference rows differ')
    result['arms']['same_parent_greedy']={'panel_sha256':sha(greedy_path),
        'full400':panel_metrics(greedy,'validation400',expected_rows=400),
        'fixed71':slice_summary(greedy,selected),'other329':slice_summary(greedy,complement)}
    shutil.copyfile(complete.parent/'greedy_examples.html',output/'same_parent_greedy_examples.html')
    (output/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    body='<!doctype html><meta charset="utf-8"><title>Persistent-row rescue</title><style>body{max-width:1250px;margin:30px auto;font:16px/1.5 system-ui}td,th{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #ddd}</style><h1>Do the same persistent failures recover?</h1><p>Fixed71/400 exposed-development rows, identified post hoc on direct epochs43–50. Original slice: zero hits in all8 epochs. Neither row IDs nor references enter training or candidate selection. Escaping a shared output without content does not count as a content rescue.</p><table><tr><th>Arm</th><th>All400 hit rows</th><th>Fixed71 hit rows</th><th>Content hit + no collision/repetition</th><th>Fixed71 still in modes</th><th>Other329 in modes</th><th>Full400 examples</th></tr>'
    for name,arm in result['arms'].items():
        mm=arm['full400'];ss=arm['fixed71'];rr=arm['other329']
        values=[name,f'{mm["validation400/rows_hit"]}/400 ({100*mm["validation400/rows_hit_fraction"]:.2f}%)',
                f'{ss["rows_hit"]}/71 ({100*ss["rows_hit_fraction"]:.2f}%)',ss['hit_and_no_collision_or_repetition'],ss['mode_collision_rows'],rr['mode_collision_rows']]
        body+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'<td><a href="'+name+'_examples.html">Good/medium/bad</a></td></tr>'
    (output/'report.html').write_text(body+'</table><p><a href="result.json">Every row, canonical metrics and source hashes</a></p>')
    print(json.dumps({'status':result['status'],'update':a.update,'report':str(output/'report.html'),
        'arms':{k:{'rows_hit':v['fixed71']['rows_hit'],'content_and_no_collapse':v['fixed71']['hit_and_no_collision_or_repetition']} for k,v in result['arms'].items()}},indent=2))


if __name__=='__main__':main()
