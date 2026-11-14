#!/usr/bin/env python3
"""NCM182: every credited match and every use of the eleven matched words."""
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_tokens,strict_content_overlap_metrics
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())

def main():
    mp=ROOT/'experiment-manifests/NCM-182.json';m=read(mp)
    for rel,h in {**m['sources'],**m['fixed_inputs']}.items():
        if sha(ROOT/rel)!=h:raise ValueError('Frozen word audit source/input changed: '+rel)
    panel=read(ROOT/m['panel']);old=read(ROOT/m['original_lexical_panel']);duration=read(ROOT/'artifacts/NCM-172/result.json')['map']
    if panel['manifest_sha256']!=m['generation_manifest_sha256'] or len(panel['targets'])!=400 or panel['targets']!=old['targets']:raise ValueError('Panel identity differs')
    targets=panel['targets'];texts=panel['outputs']['matched'];gen=[Counter(strict_content_tokens(t)) for t in texts];refs=[Counter(strict_content_tokens(t)) for t in targets]
    overlaps=[a&b for a,b in zip(gen,refs)];words=sorted({w for c in overlaps for w in c})
    if len(words)!=11 or sum(sum(c.values()) for c in overlaps)!=30 or sum(bool(c) for c in overlaps)!=26:raise ValueError('Original11/30/26 reconciliation failed')
    routes={**panel['outputs'],'duration_matched':[texts[j] for j in duration]}
    route_counts={c:[Counter(strict_content_tokens(t)) for t in ts] for c,ts in routes.items()}
    def instance(i,w):
        return {'row_index':i,'row_number':i+1,'group':panel['groups'][i],
                'reference':targets[i],'generation':texts[i],'original_lexical_generation':old['outputs']['matched'][i],
                'circular_generation':panel['outputs']['circular'][i],'shuffled_generation':panel['outputs']['shuffled'][i],
                'credited_count':overlaps[i][w],'generated_count':gen[i][w],'reference_count':refs[i][w]}
    result={'experiment_id':'NCM-182','status':'COMPLETED_SCORER_ONLY_WORD_AUDIT','manifest_sha256':sha(mp),
            'generation_source_sha256':sha(ROOT/m['panel']),'row_indices':'zero-based, matching existing generation reports; row_number is one-based',
            'summary':{'rows':400,'matched_rows':26,'matched_tokens':30,'matched_types':11},'words':{},
            'interpretation':'Literal multiset matches, not sentence recovery. All credited instances, all generated uses (including false positives), and every eligible reference use are retained. No training or generation uses this report.',
            'new_generations':0,'optimizer_updates':0,'final_test_opened':False}
    for w in words:
        hit=[i for i,c in enumerate(overlaps) if c[w]];generated=[i for i,c in enumerate(gen) if c[w]];reference=[i for i,c in enumerate(refs) if c[w]]
        result['words'][w]={'matched_tokens':sum(overlaps[i][w] for i in hit),'matched_rows':len(hit),
            'generated_tokens':sum(c[w] for c in gen),'generated_rows':len(generated),'reference_tokens':sum(c[w] for c in refs),'reference_rows':len(reference),
            'matched_instances':[instance(i,w) for i in hit],'all_generated_instances':[instance(i,w) for i in generated],
            'all_reference_instances':[instance(i,w) for i in reference],
            'control_matches':{c:{'tokens':sum((g&r)[w] for g,r in zip(gs,refs)),'rows':sum(bool((g&r)[w]) for g,r in zip(gs,refs))} for c,gs in route_counts.items()}}
    out=ROOT/'artifacts/NCM-182';out.mkdir(exist_ok=True)
    if (out/'result.json').exists():raise FileExistsError('Preserve completed audit')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    e=lambda x:html.escape(str(x))
    body='<!doctype html><meta charset="utf-8"><title>All lexical60k word matches</title><style>body{max-width:1550px;margin:30px auto;padding:0 20px;font:15px/1.5 system-ui}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}details{margin:20px 0}</style><h1>Expanded lexical60k: all11 matched words</h1><p>30 credited token matches in26 of400 development rows. Row IDs are zero-based. Literal word overlap does not certify sentence recovery. Every credited instance appears below; expandable tables include false-positive generated uses and missed reference uses.</p><table><tr><th>Word</th><th>Matched tokens / rows</th><th>All generated tokens / rows</th><th>Reference tokens / rows</th><th>Matched row IDs</th></tr>'
    for w,d in result['words'].items():
        vals=['<a href="#'+e(w)+'">'+e(w)+'</a>',e(str(d['matched_tokens'])+' / '+str(d['matched_rows'])),e(str(d['generated_tokens'])+' / '+str(d['generated_rows'])),e(str(d['reference_tokens'])+' / '+str(d['reference_rows'])),e(', '.join(str(x['row_index']) for x in d['matched_instances']))]
        body+='<tr>'+''.join('<td>'+v+'</td>' for v in vals)+'</tr>'
    body+='</table>'
    def table(rows):
        b='<table><tr><th>Row / credited tokens</th><th>Reference</th><th>Expanded generation</th><th>Original lexical</th><th>Circular / shuffle</th></tr>'
        for x in rows:
            vals=[str(x['row_index'])+' / '+str(x['credited_count']),x['reference'],x['generation'],x['original_lexical_generation'],x['circular_generation']+' / '+x['shuffled_generation']]
            b+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in vals)+'</tr>'
        return b+'</table>'
    for w,d in result['words'].items():
        body+='<h2 id="'+e(w)+'">'+e(w)+'</h2>'+table(d['matched_instances'])
        body+='<details><summary>All generated uses: '+str(d['generated_rows'])+' rows, including uncredited uses</summary>'+table(d['all_generated_instances'])+'</details>'
        body+='<details><summary>All reference uses: '+str(d['reference_rows'])+' rows, including missed uses</summary>'+table(d['all_reference_instances'])+'</details>'
        body+='<details><summary>Every control</summary><pre>'+e(json.dumps(d['control_matches'],indent=2))+'</pre></details>'
    (out/'report.html').write_text(body+'<p><a href="result.json">Complete machine-readable audit</a></p>')
    print(json.dumps({w:{'tokens':d['matched_tokens'],'rows':[x['row_index'] for x in d['matched_instances']]} for w,d in result['words'].items()}),flush=True)

if __name__=='__main__':main()
