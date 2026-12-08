"""Saved-output report for confirmed globalT5e38 scalar semantic comparison."""
import json,html,hashlib,datetime,gzip,sys,zipfile,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/brainncm-retrieval-mpl')
OUT=ROOT/'campaign-status/global_t5_e38_semantics_20261208';CASE=OUT/'NCM-530_e38_s84'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def main():
 import numpy as np
 done=read(OUT/'completion.json');r=read(CASE/'result.json');p=read(CASE/'panel.json');assert r['checkpoint']['experiment']=='NCM-530' and r['checkpoint']['epoch']==38 and r['checkpoint']['model_state_sha256']==p['model_state_sha256']
 previous=read(ROOT/'campaign-status/native_t5_baseline_semantic_comparison_20261208/comparison.json');cases=[]
 for c in previous['cases']:
  raw=read(ROOT/c['source_result']);cases.append((c['label'],raw,ROOT/c['source_result']))
 cases.append(('Global T5 NCM530 e38 seed84',r,CASE/'result.json'))
 scores=read(CASE/'row_scores.json');n=278
 for metric in ['sbert','bertscore']:
  q=r['metrics'][metric]['all_rows'];assert all(len(v)==n and abs(sum(v)/n-q['all_conditions'][c])<1e-12 for c,v in scores[metric].items())
 # Same paired fresh seed84 comparator, at its previously selected lexical peak.
 peer=ROOT/'campaign-status/t5_varsity_full_report_20261207/NCM-520_e31_s84';pp=read(peer/'panel.json');assert pp['targets']==p['targets'] and pp['groups']==p['groups'];ps=read(peer/'row_scores.json');diffs={}
 for metric in ['sbert','bertscore']:
  diffs[metric]={}
  for control in ['shuffled','duration_matched']:
   d=(np.array(scores[metric]['matched'])-np.array(scores[metric][control]))-(np.array(ps[metric]['matched'])-np.array(ps[metric][control]));rng=np.random.default_rng(82);boot=[]
   for _ in range(20):boot.extend(d[rng.integers(n,size=(1000,n))].mean(1))
   diffs[metric][control]={'global_minus_contextual_T5_seed84_uplift_difference':float(d.mean()),'descriptive_paired_row_CI95':np.quantile(boot,[.025,.975]).tolist()}
 save('comparison.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'global_checkpoint':r['checkpoint'],'global_result_sha256':sha(CASE/'result.json'),'original_prior_audit':read(OUT/'prior_all7_replay.json'),'global_minus_contextual_T5_seed84':diffs,'comparison_scope':'Same278orderedrefs/groups, exposeddev and separatelyselectedlexicalpeak epochs;3fresh T5seeds +historical82 +autoregressiveT5/Qwen anchors. No confirmatory modelwin or recipe-selection change.','new_generations':0})
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 labels=[v['checkpoint']['experiment']+' e'+str(v['checkpoint']['epoch']) for _,v,_ in cases]
 fig,axes=plt.subplots(1,2,figsize=(14,5))
 for ax,metric,title in zip(axes,['sbert','bertscore'],['SBERT pairing uplift','BERTScoreF1 pairing uplift']):
  x=np.arange(len(cases));margins=[v['metrics'][metric]['all_rows']['matched_minus_condition']['shuffled']['uplift'] for _,v,_ in cases];duration=[v['metrics'][metric]['all_rows']['matched_minus_condition']['duration_matched']['uplift'] for _,v,_ in cases];ax.bar(x-.18,margins,.36,label='matched−shuffled');ax.bar(x+.18,duration,.36,label='matched−duration');ax.set(title=title,xticks=x,xticklabels=labels,ylabel='Absolute similarity uplift');ax.tick_params(axis='x',rotation=30);ax.axhline(0,color='black',lw=.8);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('GlobalT5 e38 versus native278 saved semantic contenders · selected checkpoints');fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/f'semantic_comparison.{ext}',dpi=160,bbox_inches='tight')
 plt.close(fig)
 h=html.escape
 def table(headers,rows):return '<table><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+h(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
 page=['<!doctype html><meta charset="utf-8"><title>GlobalT5 e38 SBERT/BERTScore</title><style>body{font:16px system-ui;max-width:1600px;margin:30px auto;padding:20px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd6dd;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}img{max-width:100%}</style><h1>Global T5 · NCM530 epoch38 · SBERT / BERTScore</h1><p>User-confirmed original11k/native278 baseline, seed84/u52706. All278references, groups,7conditions and checkpointidentity retained. SamepinnedMiniLMmeanpool and RoBERTa17/noIDF/rawF1, no truncation, CPU4/offline. Four-rowprobes pass unchanged2e-6. Fullprior e40/all7 audit: <b>'+h(done['prior_full_all7_replay'])+'</b>.</p>']
 page.append('<h2>GlobalT5 all controls</h2>');rows=[]
 for c in r['metrics']['sbert']['all_rows']['all_conditions']:
  values=[]
  for metric in ['sbert','bertscore']:
   q=r['metrics'][metric]['all_rows'];d=q['matched_minus_condition'].get(c);values += [f'{q["all_conditions"][c]:.9f}',f'{d["uplift"]:+.9f}' if d else '—',str([round(v,9) for v in d['paired_row_CI95']]) if d else '—']
  rows.append([c,*values])
 page.append(table(['Condition','SBERT','Matched−condition','Descriptive paired row95% CI','BERTScoreF1','Matched−condition','Descriptive paired row95% CI'],rows))
 page.append('<img src="semantic_comparison.png" alt="Saved semantic pairing uplifts for all selected native contenders">')
 for metric in ['sbert','bertscore']:
  page.append('<h2>'+h(metric)+' · same-panel comparison</h2>');page.append(table(['Checkpoint','Role','Matched','Shuffled','Shuffle uplift','Duration uplift','Strongest capability control / margin'],[[v['checkpoint']['experiment']+' e'+str(v['checkpoint']['epoch']),label,f'{v["metrics"][metric]["all_rows"]["all_conditions"]["matched"]:.9f}',f'{v["metrics"][metric]["all_rows"]["all_conditions"]["shuffled"]:.9f}',f'{v["metrics"][metric]["all_rows"]["matched_minus_condition"]["shuffled"]["uplift"]:+.9f}',f'{v["metrics"][metric]["all_rows"]["matched_minus_condition"]["duration_matched"]["uplift"]:+.9f}',v['metrics'][metric]['all_rows']['strongest_capability_control']+f' / {v["metrics"][metric]["all_rows"]["strongest_control_margin"]:+.9f}'] for label,v,path in cases]))
 page.append('<h2>Paired seed84 comparison with contextualT5-guided NCM520e31</h2>');page.append(table(['Metric','Control','Global−contextualT5 uplift difference','Descriptive paired row95% CI'],[[m,c,f'{v["global_minus_contextual_T5_seed84_uplift_difference"]:+.9f}',str([round(x,9) for x in v['descriptive_paired_row_CI95']])] for m,d in diffs.items() for c,v in d.items()]))
 page.append('<p>Single paired seed at separately development-selected peaks; row intervals ignore recording correlation and selection. Not independent evidence of recipe superiority. AutoregressiveT5 is a distinct decoder architecture; raw similarity can favor constant sentences. All7conditions, generic-output baselines, recording and zero-hit companions remain in fullresults.</p><h2>Per-recording shuffle uplifts</h2>');page.append(table(['Metric','Recording','Rows','Matched','Shuffle uplift','Descriptive paired row95% CI'],[[m,g,v['all_rows']['rows'],f'{v["all_rows"]["all_conditions"]["matched"]:.9f}',f'{v["all_rows"]["matched_minus_condition"]["shuffled"]["uplift"]:+.9f}',str([round(x,9) for x in v['all_rows']['matched_minus_condition']['shuffled']['paired_row_CI95']])] for m in ['sbert','bertscore'] for g,v in r['metrics'][m]['by_recording'].items()]))
 for c in ['absent','mean_prediction','frequency_prior']:
  values=p['outputs'][c];page.append('<p><b>'+h(c)+'</b>: '+h(values[0])+' · '+str(len(set(values)))+'unique outputs across278rows.</p>')
 page.append('<p>Scalarsemantic scoring here is separate from the ongoing all22 full-bank BERTScore retrieval/nDCG study. Fresh11k1027row scores are a separate population and are excluded.</p><p><a href="NCM-530_e38_s84/result.json">Full scalar results / all7 / subgroup intervals</a> · <a href="NCM-530_e38_s84/row_scores.json">All1946paired rows, both metrics</a> · <a href="comparison.json">Model comparison and identities</a> · <a href="prior_all7_replay.json">Full prior audit</a> · <a href="registration.json">Pre-run registration</a> · <a href="../global_t5_lexical_review_20261208/index.html">Lexical comparison</a> · <a href="evidence.zip">Evidence ZIP</a></p>');(OUT/'index.html').write_text(''.join(page))
 with zipfile.ZipFile(OUT/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in OUT.rglob('*'):
   if f.is_file() and f.suffix in ['.json','.png','.svg','.html']:z.write(f,str(f.relative_to(OUT)))
 save('render_receipt.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_sha256':sha(__file__),'all278_ordered_refs_groups_and_checkpoint_identity':'PASSED','scalar_row_mean_replay':'PASSED','PNG_visual_QA':'PENDING_AGENT_INSPECTION','browser_layout_inspected':False})
if __name__=='__main__':main()
