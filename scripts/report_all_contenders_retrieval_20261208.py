"""Read-only combined22 SBERT/BERTScore retrieval report and bounded updater."""
import csv,datetime as dt,gzip,hashlib,html,json,os,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];CS=ROOT/'campaign-status';OUT=CS/'all_contenders_retrieval_comparison_20261208';OUT.mkdir(exist_ok=True)
EXT=CS/'all_contenders_bertscore_retrieval_20261208';BV=CS/'varsity_bertscore_retrieval_20261208';SV=CS/'varsity_sentence_retrieval_20261208';SH=CS/'all_contenders_sbert_retrieval_20261208';SG=CS/'global_t5_e38_sbert_retrieval_20261208'
def read(p):return json.loads(p.read_text())
def dump(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');tmp.replace(p)
def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def render():
 reg=read(EXT/'registration.json');items=[];checks=read(OUT/'matrix_checks.json') if (OUT/'matrix_checks.json').exists() else {};sources={};errors=[]
 import numpy as np
 from sklearn.metrics import ndcg_score
 for c in reg['cases']:
  sd=SV/c['key'] if c['reuse_original_case'] else SG/'NCM-530_s84_e38' if c['experiment']=='NCM-530' else SH/c['key'];bd=(BV if c['reuse_original_case'] else EXT)/c['key']
  results={}
  for scorer,d in [('SBERT',sd),('BERTScore',bd)]:
   p=d/'result.json';m=d/'full_same_recording_scores.json.gz'
   if not (p.exists() and m.exists()):results[scorer]=None;continue
   # Result is published before its compressed matrices: only ingest full readable pair.
   try:v=read(p);mat=json.loads(gzip.decompress(m.read_bytes()))
   except (OSError,EOFError,json.JSONDecodeError):results[scorer]=None;continue
   assert v['experiment']==c['experiment'] and v['epoch']==c['epoch'] and v['model_state_sha256']==c['model_state_sha256'] and v['manifest_sha256']==c['manifest_sha256'] and v['rows']==278
   ck=scorer+':'+c['key'];rh=hashlib.sha256(p.read_bytes()).hexdigest();mh=hashlib.sha256(m.read_bytes()).hexdigest()
   if ck not in checks or checks[ck]['result_sha256']!=rh or checks[ck]['matrix_sha256']!=mh:
    err=[]
    for g,conditions in mat.items():
     assert len(conditions)==7
     for cond,a in conditions.items():
      a=np.asarray(a);assert a.shape in [(55,55),(223,223)]
      z=abs(ndcg_score(np.eye(len(a)),a,k=10,ignore_ties=False)-v['per_recording'][g]['conditions'][cond]['ndcg10']);assert z<1e-12;err.append(z)
    assert len(err)==14
    checks[ck]={'result_sha256':rh,'matrix_sha256':mh,'matrices':14,'max_error':max(err)}
   sources[str(p.relative_to(ROOT))]=rh;results[scorer]=v
  items.append({'key':c['key'],'experiment':c['experiment'],'epoch':c['epoch'],'role':'AUTOREGRESSIVE T5 BASELINE' if c['experiment']=='NCM-479' else c['role'],**results})
 dump(OUT/'matrix_checks.json',checks)
 counts={m:sum(v[m] is not None for v in items) for m in ['SBERT','BERTScore']};done=all(x==22 for x in counts.values())
 summary={'updated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'scope':'Frozen22 selected checkpoints, same278 paired references, all7 controls, full55/223 recording banks; autoregressiveT5 NCM479e34 explicit.','completed':counts,'complete':done,'cases':items,'source_sha256':sources,'no_new_generation_or_fitting':True,'limitations':['Exposed development; checkpoints selected on lexical performance before retrieval.','Historical budgets and seeds unequal; descriptive fixed-checkpoint comparison.','Original pairing binary relevance does not credit every valid paraphrase.','Duration/annotation cues remain possible; no timing-free attribution.']};dump(OUT/'summary.json',summary)
 page=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>All contenders + autoregressive T5: retrieval</title><style>body{font:16px system-ui;max-width:1600px;margin:28px auto;padding:18px;line-height:1.5;color:#234}table{border-collapse:collapse;width:100%;margin:16px 0}th,td{border:1px solid #ccd6df;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}.note{background:#fff0cf;padding:16px}details{margin:18px 0}pre{white-space:pre-wrap}</style><h1>All22 contenders + autoregressive T5 baseline</h1><p><b>SBERT nDCG: '+str(counts['SBERT'])+'/22 complete. BERTScore nDCG: '+str(counts['BERTScore'])+'/22 complete.</b> Updated '+html.escape(summary['updated_utc'])+'.</p><p>NCM479/e34 is the autoregressive T5 baseline. NCM530/e38 is global-T5-guided NCM and is listed separately. Every completed measurement uses all278 rows/all7 controls and full same-recording reference banks (55/223), with mean metric reward over exact ties. No shortlist or scalar-similarity substitution.</p>']
 if not done:page.append('<p class="note">Pending entries are still scoring or queued. This bounded read-only report updater incorporates results as each checkpoint finishes; it does not restart science. The local computer and processes must remain running.</p>')
 csvrows=[]
 for metric in ['SBERT','BERTScore']:
  page.append('<h2>'+metric+' retrieval</h2>')
  ordered=sorted(items,key=lambda v:-(v[metric]['conditions']['matched']['ndcg10'] if v[metric] else -1))
  data=[]
  for it in ordered:
   v=it[metric];name=it['key']+(' · AUTOREGRESSIVE T5' if it['experiment']=='NCM-479' else '')
   if not v:data.append([name,'pending','—','—','—','—','—','—']);continue
   m=v['conditions']['matched'];sh=v['conditions']['shuffled'];du=v['conditions']['duration_matched']
   data.append([name,f'{m["ndcg10"]:.6f}',f'{sh["ndcg10"]:.6f}',f'{du["ndcg10"]:.6f}',f'{m["ndcg10"]-sh["ndcg10"]:+.6f}',f'{m["ndcg10"]-du["ndcg10"]:+.6f}',f'{100*m["recall1"]:.3f}%',f'{100*m["recall10"]:.3f}%'])
   for c,z in v['conditions'].items():csvrows.append({'scorer':metric,'case':it['key'],'role':it['role'],'condition':c,**z})
  page.append(table(['Checkpoint','Matched nDCG@10','Shuffled','Duration','Shuffle uplift','Duration uplift','Recall@1','Recall@10'],data))
  for it in ordered:
   v=it[metric]
   if v:page.append('<details><summary>'+html.escape(it['key'])+' · all controls and uncertainty</summary>'+table(['Condition','nDCG@10','Recall@1','Recall@5','Recall@10','MRR','Mean percentile'],[[c,*[f'{z[k]:.6f}' for k in ['ndcg10','recall1','recall5','recall10','mrr','percentile']]] for c,z in v['conditions'].items()])+'<pre>'+html.escape(json.dumps(v['matched_minus_control'],indent=2))+'</pre></details>')
 page.append('<h2>How to read this</h2><p>Each generated sentence is a query. Its original reference is relevant1; all other references in the same recording are0. nDCG@10 rewards ranking the known reference near the top. Chance nDCG@10=.0326874773; Recall@1=.719424%; Recall@10=7.194245%. Constant-output baselines have chance mean under this tie rule. Uplifts compare each run with its own saved controls. Scores are descriptive on exposed development, with correlated-row intervals and unequal historical searches; they do not establish a new recipe winner.</p><p><a href="summary.json">All numbers, controls, intervals and identities</a> · <a href="all_control_metrics.csv">Comparison CSV</a> · <a href="matrix_checks.json">Independent sklearn nDCG checks</a> · <a href="../all_contenders_bertscore_retrieval_20261208/index.html">BERTScore scoring progress</a> · <a href="../all_contenders_sbert_retrieval_20261208/phase.json">Historical SBERT scoring progress</a></p>')
 (OUT/'index.html').write_text(''.join(page))
 if csvrows:
  with (OUT/'all_control_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
 if done:dump(OUT/'completion.json',{'status':'ALL22_BOTH_SCORERS_ALL7_CONTROLS_VERIFIED','utc':summary['updated_utc'],'matrix_checks':len(checks)*14})
 return done,counts
if __name__=='__main__':
 try:
  deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=31);dump(OUT/'updater_receipt.json',{'pid':os.getpid(),'expires_utc':deadline.isoformat(),'read_only_result_collection':True,'no_scientific_retry':True})
  while dt.datetime.now(dt.timezone.utc)<deadline:
   done,counts=render();print(dt.datetime.now(dt.timezone.utc).isoformat(),counts,flush=True)
   if done:
    import subprocess
    subprocess.run(['osascript','-e','display notification "All22 contenders and autoregressive T5 now have SBERT/BERTScore nDCG." with title "BrainNCM retrieval complete"'],capture_output=True);break
   if len(sys.argv)>1 and sys.argv[1]=='once':break
   time.sleep(60)
 except BaseException as e:dump(OUT/'report_failure.json',{'error':repr(e),'no_scientific_retry':True});raise
