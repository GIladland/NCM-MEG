"""GlobalT5e38 SBERT retrieval comparison; BERTScore status kept separate."""
import csv,gzip,html,json,hashlib,sys,zipfile,datetime,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/global_t5_e38_sbert_retrieval_20261208';VARSITY=ROOT/'campaign-status/varsity_sentence_retrieval_20261208'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/brainncm-retrieval-mpl')
def read(p):return json.loads(Path(p).read_text())
def main():
 import numpy as np
 from sklearn.metrics import ndcg_score
 r=read(OUT/'NCM-530_s84_e38/result.json');v=read(VARSITY/'summary.json');peer=next(c for c in v['cases'] if c['experiment']=='NCM-520');assert peer['seed']==84
 errors=[];matrices=json.loads(gzip.decompress((OUT/'NCM-530_s84_e38/full_same_recording_scores.json.gz').read_bytes()))
 for g,conditions in matrices.items():
  for cond,scores in conditions.items():
   a=np.asarray(scores);check=ndcg_score(np.eye(len(a)),a,k=10,ignore_ties=False);expected=r['per_recording'][g]['conditions'][cond]['ndcg10'];errors.append(abs(check-expected));assert abs(check-expected)<1e-12
 def rows(p,key):return {int(x['row']):x for x in csv.DictReader(p.open()) if x['case']==key and x['condition']=='matched'}
 a=rows(OUT/'all_query_control_ranks.csv',r['key']);b=rows(VARSITY/'all_query_control_ranks.csv',peer['key']);assert set(a)==set(b)==set(range(278));assert all(a[i]['reference']==b[i]['reference'] and a[i]['recording']==b[i]['recording'] for i in a)
 delta=np.array([float(a[i]['ndcg10'])-float(b[i]['ndcg10']) for i in range(278)]);rng=np.random.default_rng(82);boot=[]
 for _ in range(20):boot.extend(delta[rng.integers(278,size=(1000,278))].mean(1))
 diff={'global_minus_contextual_T5_seed84_matched_ndcg10':float(delta.mean()),'descriptive_paired_row_CI95':np.quantile(boot,[.025,.975]).tolist()}
 comparison={'global':r,'same_seed84_contextual_T5':peer,'three_seed_recipe_means':v['recipes'],'paired_difference':diff,'scope':'Same278native references/full55and223banks/all7controls. Global1seed versus fixed varsitycheckpoint/means; selected lexicalpeaks/exposed2recordings/unequalepochs; no confirmatory recipewin.','BERTScore_retrieval':'Pending in originalall22queue; scalarBERTScore is not nDCG.','new_generation':False};(OUT/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
 h=html.escape
 def table(headers,rs):return '<table><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+h(str(v))+'</td>' for v in row)+'</tr>' for row in rs)+'</table>'
 records=[('GlobalT5 e38','single seed84',r['conditions']['matched'],r['conditions']['shuffled'],r['conditions']['duration_matched']),('ContextualT5 NCM520e31','same single seed84',peer['conditions']['matched'],peer['conditions']['shuffled'],peer['conditions']['duration_matched'])]
 for name,x in v['recipes'].items():records.append((name,'mean3freshseeds',{m:z['mean'] for m,z in x['conditions']['matched'].items()},{m:z['mean'] for m,z in x['conditions']['shuffled'].items()},{m:z['mean'] for m,z in x['conditions']['duration_matched'].items()}))
 page=['<!doctype html><meta charset="utf-8"><title>GlobalT5 retrieval nDCG comparison</title><style>body{font:16px system-ui;max-width:1550px;margin:30px auto;padding:20px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd6dd;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}</style><h1>GlobalT5 e38 · retrieval nDCG comparison</h1><p>SBERT retrieval complete: exact same pinnedMiniLM, full same-recording55/223reference banks, trueoriginalpair binaryrelevance, exact-tie averaging and all7controls as varsity. Originalfour-row and fullprior278/all7replays passed2e-6. No newgeneration or fitting. This is retrievalnDCG, not rawsentence similarity.</p>']
 page.append(table(['Model','Scope','Matched nDCG@10','Shuffled','Duration','Recall@1','Recall@10'],[[name,scope,f'{m["ndcg10"]:.6f}',f'{s["ndcg10"]:.6f}',f'{d["ndcg10"]:.6f}',f'{100*m["recall1"]:.3f}%',f'{100*m["recall10"]:.3f}%'] for name,scope,m,s,d in records]))
 page.append('<p>Chance nDCG@10 .0326874773; Recall@1 .719424%; Recall@10 7.194245%. GlobalT5 versus same-seed contextualT5 nDCG difference '+f'{diff["global_minus_contextual_T5_seed84_matched_ndcg10"]:+.9f}'+', descriptive pairedrow95% interval '+h(str(diff['descriptive_paired_row_CI95']))+'.</p><p>'+h(comparison['scope'])+'</p><h2>Global all7controls</h2>')
 page.append(table(['Condition','nDCG@10','Recall@1','Recall@5','Recall@10','MRR','Mean percentile'],[[c,f'{x["ndcg10"]:.6f}',*[f'{100*x[m]:.3f}%' for m in ['recall1','recall5','recall10']],f'{x["mrr"]:.6f}',f'{x["percentile"]:.2f}'] for c,x in r['conditions'].items()]))
 page.append('<h2>BERTScore retrieval</h2><p>GlobalT5e38 is registered as the first additionalcheckpoint after the ongoing9-varsity study, in the all22extension. Its BERTScore nDCG is not available yet. Scalar SBERT/BERTScore means are separate diagnostics and are not substituted for retrieval.</p><p><a href="../all_contenders_bertscore_retrieval_20261208/index.html">All22 BERTScore retrieval progress</a> · <a href="NCM-530_s84_e38/result.json">All control uplifts/intervals and groups</a> · <a href="all_query_control_ranks.csv">Every1946query/control rank</a> · <a href="comparison.json">Full comparison and identities</a> · <a href="prior_all7_replay.json">Full prior audit</a> · <a href="evidence.zip">Evidence ZIP</a></p>');(OUT/'index.html').write_text(''.join(page))
 review={'status':'PASSED_GLOBAL_SBERT_FULL_BANK_RETRIEVAL','independent_sklearn_matrices':len(errors),'max_error':max(errors),'all278same_pair_identities':True,'all7controls':True,'paired_difference_CI95':diff['descriptive_paired_row_CI95'],'BERTScore_retrieval_not_yet_scored':True,'no_new_generation':True,'HTML_browser_inspected':False,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};(OUT/'interpretation_review.json').write_text(json.dumps(review,indent=2)+'\n')
 with zipfile.ZipFile(OUT/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.rglob('*'):
   if p.is_file() and p.suffix in ['.json','.csv','.gz','.html']:z.write(p,str(p.relative_to(OUT)))
 print(json.dumps(diff))
if __name__=='__main__':main()
