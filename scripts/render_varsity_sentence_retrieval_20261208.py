"""Render saved nine-candidate retrieval results; no model inference."""
import collections,csv,html,json,os,sys,zipfile,hashlib,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/brainncm-retrieval-mpl')
from varsity_sentence_retrieval_20261208 import OUT,CONDITIONS,METRICS,read,sha,save
LABELS={'ada12_temp12':'ADA12 + temporal12','ada12_qwen12_temp12':'ADA12 + Qwen12 + temporal12','ada8_t5seq12_temp16':'ADA8 + T5seq12 + temporal16'}
def main():
 import numpy as np
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 done=read(OUT/'completion.json');assert done['query_control_rows']==9*278*7
 s=read(OUT/'summary.json');cases=s['cases'];names=list(LABELS);chance=s['chance'];rows=list(csv.DictReader((OUT/'all_query_control_ranks.csv').open()))
 fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
 for ax,name in zip(axes,names):
  for c in sorted([x for x in cases if x['recipe']==name],key=lambda x:x['seed']):
   ax.plot(range(3),[c['conditions'][k]['ndcg10'] for k in ['matched','shuffled','duration_matched']],marker='o',label=f'seed{c["seed"]} / e{c["epoch"]}')
  ax.axhline(chance['ndcg10'],ls='--',color='black',label='chance / constant query');ax.set(title=LABELS[name],xticks=range(3),xticklabels=['Matched','Shuffled','Duration']);ax.grid(alpha=.2);ax.legend(fontsize=8)
 axes[0].set_ylabel('nDCG@10');fig.suptitle('SBERT sentence retrieval · preselected varsity lexical peaks · same recording candidates');fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/f'paired_seed_retrieval.{ext}',dpi=160,bbox_inches='tight')
 plt.close(fig)
 fig,axes=plt.subplots(3,3,figsize=(13,9),sharex=True,sharey=True)
 for row,name in enumerate(names):
  for col,c in enumerate(sorted([x for x in cases if x['recipe']==name],key=lambda x:x['seed'])):
   v=[float(x['percentile']) for x in rows if x['case']==c['key'] and x['condition']=='matched'];ax=axes[row,col];ax.hist(v,bins=np.linspace(0,100,11),color='#547bb5',edgecolor='white');ax.axvline(50,color='black',ls='--');ax.axvline(np.median(v),color='#bd3838');ax.set_title(f'{c["experiment"]} seed{c["seed"]} e{c["epoch"]} · median {np.median(v):.1f}')
   if col==0:ax.set_ylabel('Rows')
   if row==2:ax.set_xlabel('Correct-reference percentile (100 = best)')
 fig.suptitle('All278 matched query ranks per checkpoint · black: chance midpoint · red: observed median');fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/f'query_percentile_distributions.{ext}',dpi=160,bbox_inches='tight')
 plt.close(fig)
 h=html.escape
 def table(headers,data):return '<table><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+h(str(v))+'</td>' for v in row)+'</tr>' for row in data)+'</table>'
 page=['<!doctype html><meta charset="utf-8"><title>Varsity sentence retrieval</title><style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:20px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd6dd;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}img{max-width:100%}details{margin:15px 0}</style><h1>Varsity candidates · generated-sentence retrieval with SBERT</h1><p>Nine fresh runs, three paired seeds84/85/86 for each of three recipes. One previously saved lexical-best checkpoint per run, fixed before retrieval; all278 rows and all7 conditions. The prior registered selection remains <b>NO_STABLE_DEVELOPMENT_CANDIDATE</b>. This descriptive retrieval comparison does not alter it.</p><p>Query = actual saved generated sentence. Candidates = all distinct original reference transcripts within that recording (55 or223). The original paired reference is the only relevant candidate. Similarity ranks candidates; it never defines relevance. All exact ties receive mean metric reward over tied positions. Same pinned MiniLM, mean pooling, no truncation, local4CPU/offline. The four-row probe and full prior e40/all7 diagonal replay both passed2e-6.</p>']
 page.append(f'<p>Row-weighted chance: nDCG@10 <b>{chance["ndcg10"]:.6f}</b>; Recall@1 {100*chance["recall1"]:.3f}%; Recall@5 {100*chance["recall5"]:.3f}%; Recall@10 <b>{100*chance["recall10"]:.3f}%</b>; mean percentile50. Constant absent/mean/frequency queries were explicitly checked to equal these aggregate chance values, including ties.</p><h2>Three-seed descriptive means</h2>')
 page.append(table(['Recipe','Matched nDCG@10 ± seed SD','Shuffled','Duration','Matched−shuffled','Matched−duration','Recall@1','Recall@10'],[[LABELS[n],f'{v["conditions"]["matched"]["ndcg10"]["mean"]:.6f} ± {v["conditions"]["matched"]["ndcg10"]["sample_SD"]:.6f}',f'{v["conditions"]["shuffled"]["ndcg10"]["mean"]:.6f}',f'{v["conditions"]["duration_matched"]["ndcg10"]["mean"]:.6f}',f'{v["matched_minus_control"]["shuffled"]["ndcg10"]:+.6f}',f'{v["matched_minus_control"]["duration_matched"]["ndcg10"]:+.6f}',f'{100*v["conditions"]["matched"]["recall1"]["mean"]:.3f}%',f'{100*v["conditions"]["matched"]["recall10"]["mean"]:.3f}%'] for n,v in s['recipes'].items()]))
 page.append('<img src="paired_seed_retrieval.png" alt="All three seeds, matched and both pairing controls"><p>Each line represents one seed at its separately preselected lexical-best epoch. SD is across three seeds, not a confidence interval or new winner declaration.</p><h2>Every fixed checkpoint</h2>')
 page.append(table(['Run / seed / epoch','Matched nDCG@10','Shuffle uplift [descriptive row95% CI]','Duration uplift [descriptive row95% CI]','Recall@1','Recall@10','Median percentile'],[[f'{c["experiment"]} / {c["seed"]} / {c["epoch"]}',f'{c["conditions"]["matched"]["ndcg10"]:.6f}',f'{c["matched_minus_control"]["shuffled"]["ndcg10"]["difference"]:+.6f} '+str([round(x,6) for x in c['matched_minus_control']['shuffled']['ndcg10']['descriptive_paired_row_CI95']]),f'{c["matched_minus_control"]["duration_matched"]["ndcg10"]["difference"]:+.6f} '+str([round(x,6) for x in c['matched_minus_control']['duration_matched']['ndcg10']['descriptive_paired_row_CI95']]),f'{100*c["conditions"]["matched"]["recall1"]:.3f}%',f'{100*c["conditions"]["matched"]["recall10"]:.3f}%',f'{c["matched_correct_reference_percentile_quantiles"]["median"]:.2f}'] for c in cases]))
 page.append('<img src="query_percentile_distributions.png" alt="All278 query percentiles for each checkpoint"><p>nDCG@10 is zero outside the top10. Percentile distributions retain weaker shifts farther down the ranking. High-rank examples are not a replacement for these full distributions.</p>')
 for c in cases:
  page.append('<details><summary>'+h(c['key']+' · all controls, recording results and examples')+'</summary>')
  page.append(table(['Condition','nDCG@10','Recall@1','Recall@5','Recall@10','MRR','Mean percentile'],[[k,f'{v["ndcg10"]:.6f}',*[f'{100*v[x]:.3f}%' for x in ['recall1','recall5','recall10']],f'{v["mrr"]:.6f}',f'{v["percentile"]:.2f}'] for k,v in c['conditions'].items()]))
  page.append(table(['Recording','Rows','Matched nDCG@10','Shuffled','Duration','Chance'],[[g,v['rows'],*[f'{v["conditions"][x]["ndcg10"]:.6f}' for x in ['matched','shuffled','duration_matched']],f'{v["chance"]["ndcg10"]:.6f}'] for g,v in c['per_recording'].items()]))
  null=c['pairing_null_ndcg10'];page.append(f'<p>Fixed-query within-recording random-assignment null: mean {null["mean"]:.6f}; central95% interval {null["interval95"]}. Conditional pairing-null, not independent-test or timing-removal evidence.</p>')
  cr=sorted([v for v in rows if v['case']==c['key'] and v['condition']=='matched'],key=lambda x:(-float(x['percentile']),int(x['row'])))
  example=[cr[0],cr[1],cr[len(cr)//2],cr[-2],cr[-1]]
  page.append(table(['Row','Correct percentile','Reference','Generated'],[[x['row'],f'{float(x["percentile"]):.2f}',x['reference'],x['generation']] for x in example]))
  page.append('<p><a href="'+c['key']+'/result.json">Full result and identity</a> · <a href="'+c['key']+'/full_same_recording_scores.json.gz">Every candidate score</a></p></details>')
 page.append('<h2>Interpretation limits</h2><ul>'+''.join('<li>'+h(x)+'</li>' for x in s['limitations'])+'</ul><p>BERTScore retrieval has not run. This is the SBERT-first trial requested; no new model generation, training, protected access, external text API or GPU job.</p><p><a href="all_query_control_ranks.csv">All17,514 query/control rows</a> · <a href="summary.json">All numeric results</a> · <a href="registration.json">Pre-run registration</a> · <a href="four_row_probe.json">Four-row replay</a> · <a href="prior_all7_replay.json">Full prior replay</a> · <a href="evidence.zip">Evidence ZIP</a></p>')
 (OUT/'index.html').write_text(''.join(page));save(OUT/'render_verification.json',{'status':'RENDERED_ALL9_ALL278_ALL7','renderer_sha256':sha(__file__),'PNG_visual_QA':'PENDING_AGENT_INSPECTION','HTML_browser_QA':False})
 with zipfile.ZipFile(OUT/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in OUT.rglob('*'):
   if f.is_file() and f.suffix in ['.json','.csv','.png','.svg','.html','.gz'] and 'preparation_failure1' not in f.parts:z.write(f,str(f.relative_to(OUT)))
if __name__=='__main__':main()
