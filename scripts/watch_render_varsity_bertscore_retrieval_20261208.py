"""Read-only CPU-scorer watcher; publish partial/final saved BERT retrieval tables."""
import datetime as dt,hashlib,html,json,os,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/varsity_bertscore_retrieval_20261208';SBERT=ROOT/'campaign-status/varsity_sentence_retrieval_20261208'
def read(p):return json.loads(Path(p).read_text())
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n')
def render():
 h=html.escape;phase=read(OUT/'phase.json') if (OUT/'phase.json').exists() else {};failure=read(OUT/'failure.json') if (OUT/'failure.json').exists() else None
 s=read(OUT/'summary.json') if (OUT/'summary.json').exists() else read(OUT/'partial_summary.json') if (OUT/'partial_summary.json').exists() else {'cases':[]};cases=s['cases']
 def table(headers,rows):return '<table><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+h(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
 status='COMPLETE' if (OUT/'completion.json').exists() else 'STOPPED — first attempt preserved' if failure else 'RUNNING'
 page=['<!doctype html><meta charset="utf-8"><title>Varsity BERTScore retrieval</title><style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:20px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd6dd;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}</style><h1>Varsity BERTScore · exact full-bank sentence retrieval</h1><p>Status: <b>'+h(status)+'</b>. Completed checkpoints: '+str(len(cases))+'/9.</p><p>Same fixed nine prior lexical peaks, all278 rows, all7 controls and full same-recording55/223 candidate banks as SBERT. Raw RoBERTa17/noIDF BERTScoreF1; original paired reference is binary relevance1, allothers0. Exact-tie expected discounts; no SBERT shortlist, reference leakage into generation, new generation/training/GPU/protected access or external textAPI.</p>','<p>Latest phase: '+h(str(phase))+'</p>']
 if failure:page.append('<p>'+h(str(failure))+'</p>')
 if s.get('recipes'):
  page.append('<h2>Three-seed descriptive means</h2>');page.append(table(['Recipe','Matched nDCG@10','Shuffled','Duration','Shuffle uplift','Duration uplift','Recall@1','Recall@10'],[[name,f'{v["conditions"]["matched"]["ndcg10"]["mean"]:.6f}',f'{v["conditions"]["shuffled"]["ndcg10"]["mean"]:.6f}',f'{v["conditions"]["duration_matched"]["ndcg10"]["mean"]:.6f}',f'{v["matched_minus_control"]["shuffled"]["ndcg10"]:+.6f}',f'{v["matched_minus_control"]["duration_matched"]["ndcg10"]:+.6f}',f'{100*v["conditions"]["matched"]["recall1"]["mean"]:.3f}%',f'{100*v["conditions"]["matched"]["recall10"]["mean"]:.3f}%'] for name,v in s['recipes'].items()]))
 if cases:
  page.append('<h2>Completed checkpoints · BERTScore versus same-checkpoint SBERT</h2>');rows=[]
  for c in cases:
   old=read(SBERT/c['key']/'result.json');v=c['conditions'];rows.append([c['key'],f'{v["matched"]["ndcg10"]:.6f}',f'{v["shuffled"]["ndcg10"]:.6f}',f'{v["duration_matched"]["ndcg10"]:.6f}',f'{100*v["matched"]["recall1"]:.3f}%',f'{100*v["matched"]["recall10"]:.3f}%',f'{old["conditions"]["matched"]["ndcg10"]:.6f}'])
  page.append(table(['Run / seed / epoch','BERT matched nDCG@10','BERT shuffled','BERT duration','BERT Recall@1','BERT Recall@10','SBERT matched nDCG@10'],rows))
  for c in cases:
   page.append('<h3>'+h(c['key'])+'</h3>');page.append(table(['Condition','nDCG@10','Recall@1','Recall@5','Recall@10','MRR','Mean percentile'],[[name,f'{v["ndcg10"]:.6f}',*[f'{100*v[k]:.3f}%' for k in ['recall1','recall5','recall10']],f'{v["mrr"]:.6f}',f'{v["percentile"]:.2f}'] for name,v in c['conditions'].items()]));page.append('<p><a href="'+c['key']+'/result.json">All control uplifts, intervals and recording results</a> · <a href="'+c['key']+'/full_same_recording_scores.json.gz">Every full-bank score</a></p>')
 page.append('<p>Chance nDCG@10 .0326874773; Recall@1 .719424%; Recall@10 7.194245%. Constant outputs are checked against exact chance. Per-run checkpoints were fixed by prior lexical selection; these are exposed development results with two correlated recordings, not independenttest or a new recipe winner. Row-bootstrap intervals are descriptive.</p><p><a href="registration.json">Pre-run registration and all input identities</a> · <a href="phase.json">Progress</a> · <a href="four_row_probe.json">Four-row replay</a>')
 for f,label in [('prior_full_all7_replay.json','Full prior replay'),('summary.json','Final numeric results'),('partial_summary.json','Completed-case results'),('completion.json','Completion receipt'),('failure.json','Failure receipt')]:
  if (OUT/f).exists():page.append(' · <a href="'+f+'">'+label+'</a>')
 page.append('</p>');(OUT/'index.html').write_text(''.join(page))
 if status=='COMPLETE':
  save('report_delivery.json',{'status':'FINAL_TABLES_PUBLISHED_FROM_SAVED_OUTPUTS','cases':len(cases),'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'browser_layout_inspected':False,'utc':dt.datetime.now(dt.timezone.utc).isoformat()})
  with zipfile.ZipFile(OUT/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
   for f in OUT.rglob('*'):
    if f.is_file() and f.suffix in ['.json','.gz','.html']:z.write(f,str(f.relative_to(OUT)))
 return status
if __name__=='__main__':
 deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=13);save('report_watcher.json',{'pid':os.getpid(),'expires_utc':deadline.isoformat(),'read_only_science':True,'no_new_scorer_attempts':True})
 while dt.datetime.now(dt.timezone.utc)<deadline:
  if render()!='RUNNING':break
  time.sleep(30)
