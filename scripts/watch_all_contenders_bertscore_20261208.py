"""Publish22-contender BERT retrieval progress/results; no inference or retries."""
import csv,datetime as dt,gzip,hashlib,html,json,os,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from varsity_sentence_retrieval_20261208 import rank_rewards
OUT=ROOT/'campaign-status/all_contenders_bertscore_retrieval_20261208';BASE=ROOT/'campaign-status/varsity_bertscore_retrieval_20261208'
def read(p):return json.loads(Path(p).read_text())
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def render():
 r=read(OUT/'registration.json');completed=[]
 for c in r['cases']:
  parent=BASE if c['reuse_original_case'] else OUT;p=parent/c['key']/'result.json'
  if p.exists():completed.append((c,read(p),parent))
 failure=read(OUT/'failure.json') if (OUT/'failure.json').exists() else read(BASE/'failure.json') if (BASE/'failure.json').exists() else None
 done=(OUT/'completion.json').exists();state='COMPLETE' if done else 'STOPPED, outputs preserved' if failure else 'RUNNING / QUEUED'
 h=html.escape
 def table(headers,rows):return '<table><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+h(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
 page=['<!doctype html><meta charset="utf-8"><title>All22 contenders BERTScore retrieval</title><style>body{font:16px system-ui;max-width:1550px;margin:30px auto;padding:20px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd6dd;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}</style><h1>All22 fixed contenders · BERTScore sentence retrieval</h1><p>Status: <b>'+h(state)+'</b>; completed checkpoints '+str(len(completed))+'/22.</p><p>Nine fresh varsity checkpoints plus12historical lexical-peak checkpoints and globalT5e38. Same original278 rows, all7 conditions, full same-recording55/223 candidate banks. Query is actual saved generation; binary relevance is the known original pairing. Raw pinned RoBERTa17/noIDF BERTScoreF1 supplies candidate ranking, with mean metric reward over exact ties. No SBERT shortlist.</p><p>Previously selected lexical peaks are frozen before retrieval; historical search budgets differ. Results are descriptive on exposed development, not a new recipe winner or independenttest. Fresh scaling1027 rows remain a separate dataset.</p>']
 for p,label in [(BASE/'phase.json','First9 checkpoints'),(OUT/'phase.json','Additional13 checkpoints')]:
  if p.exists():
   phase=read(p);page.append('<p>'+h(label)+': '+h(phase.get('phase','')))
   for k in ['completed_pairs','total_pairs','completed_new_pairs','total_new_pairs','published_cases','completed_new_cases']:
    if k in phase:page.append(' · '+h(k.replace('_',' '))+' '+h(str(phase[k])))
   page.append('</p>')
 if failure:page.append('<p>'+h(str(failure))+'</p>')
 ordered=sorted(completed,key=lambda x:-x[1]['conditions']['matched']['ndcg10'])
 page.append(table(['Run / epoch','Scope','Matched nDCG@10','Shuffled','Duration','Shuffle uplift','Duration uplift','Recall@1','Recall@10'],[[c['key'],c['role'],f'{v["conditions"]["matched"]["ndcg10"]:.6f}',f'{v["conditions"]["shuffled"]["ndcg10"]:.6f}',f'{v["conditions"]["duration_matched"]["ndcg10"]:.6f}',f'{v["matched_minus_control"]["shuffled"]["ndcg10"]["difference"]:+.6f}',f'{v["matched_minus_control"]["duration_matched"]["ndcg10"]["difference"]:+.6f}',f'{100*v["conditions"]["matched"]["recall1"]:.3f}%',f'{100*v["conditions"]["matched"]["recall10"]:.3f}%'] for c,v,parent in ordered]))
 for c,v,parent in ordered:
  prefix=('../varsity_bertscore_retrieval_20261208/' if parent==BASE else '')+c['key']+'/'
  page.append('<details><summary>'+h(c['key'])+' · all controls</summary>');page.append(table(['Condition','nDCG@10','Recall@1','Recall@5','Recall@10','MRR','Mean percentile'],[[k,f'{x["ndcg10"]:.6f}',*[f'{100*x[m]:.3f}%' for m in ['recall1','recall5','recall10']],f'{x["mrr"]:.6f}',f'{x["percentile"]:.2f}'] for k,x in v['conditions'].items()]));page.append('<p><a href="'+prefix+'result.json">All intervals and group results</a> · <a href="'+prefix+'full_same_recording_scores.json.gz">Every candidate score</a></p></details>')
 page.append('<p>Chance: nDCG@10 .0326874773, Recall@1 .719424%, Recall@10 7.194245%. Same-row pairing controls and all constant baselines retained. Random-pairing/chance is not proof of timing-free neural attribution; recording-level and boundary/length cues remain potential confounds. Row-bootstrap intervals are descriptive under correlated rows.</p><p><a href="registration.json">Extension registration</a> · <a href="../varsity_bertscore_retrieval_20261208/index.html">Original9-case study</a> · <a href="../global_t5_lexical_review_20261208/index.html">Frozen lexical comparison</a></p>')
 (OUT/'index.html').write_text(''.join(page))
 if done and not (OUT/'final_verification.json').exists():
  import numpy as np
  from sklearn.metrics import ndcg_score
  errors=[];allrows=[]
  for c,v,parent in completed:
   matrices=json.loads(gzip.decompress((parent/c['key']/'full_same_recording_scores.json.gz').read_bytes()))
   panel=read((ROOT/'campaign-status/varsity_sentence_retrieval_20261208'/c['key']/'panel.json') if parent==BASE else OUT/c['key']/'panel.json')
   for g,conditions in matrices.items():
    ids=np.array([i for i,x in enumerate(panel['groups']) if x==g]);N=len(ids)
    for cond,raw in conditions.items():
     matrix=np.asarray(raw);assert matrix.shape==(N,N);check=ndcg_score(np.eye(N),matrix,k=10,ignore_ties=False);expected=v['per_recording'][g]['conditions'][cond]['ndcg10'];errors.append(abs(check-expected));assert abs(check-expected)<1e-12
     for j,i in enumerate(ids):
      reward=rank_rewards(matrix[j])[j];allrows.append({'case':c['key'],'row':int(i),'recording':g,'condition':cond,'reference':panel['targets'][i],'generation':panel['outputs'][cond][i],'correct_similarity':float(matrix[j,j]),'ndcg10':float(reward[0]),'recall1':float(reward[1]),'recall10':float(reward[3]),'percentile':float(reward[5])})
  assert len(completed)==22 and len(allrows)==22*278*7
  with (OUT/'all_query_control_ranks.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
  save('final_verification.json',{'status':'PASSED_ALL22_ALL278_ALL7_INDEPENDENT_NDCG_CHECK','matrices_checked':len(errors),'max_abs_error':max(errors),'query_control_rows':len(allrows),'browser_layout_inspected':False,'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'utc':dt.datetime.now(dt.timezone.utc).isoformat()})
  with zipfile.ZipFile(OUT/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
   for p in OUT.rglob('*'):
    if p.is_file() and p.suffix in ['.json','.gz','.html','.csv']:z.write(p,str(p.relative_to(OUT)))
 return done or failure is not None
if __name__=='__main__':
 deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=31);save('report_watcher.json',{'pid':os.getpid(),'expires_utc':deadline.isoformat(),'no_scientific_retry_or_new_inference':True})
 while dt.datetime.now(dt.timezone.utc)<deadline:
  if render():break
  time.sleep(30)
