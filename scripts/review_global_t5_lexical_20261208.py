"""Saved-text global-T5 all40 lexical ranking against same278-row contenders."""
import collections,csv,gzip,hashlib,html,json,sys,zipfile,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/brainncm-global-lexical-mpl')
from brainncm.content_words_relational_v2 import content_overlap_metrics
OUT=ROOT/'campaign-status/global_t5_lexical_review_20261208';CONDITIONS=['matched','shuffled','circular','duration_matched','absent','mean_prediction','frequency_prior']
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def main():
 b=json.loads(gzip.decompress((OUT/'saved_panels.json.gz').read_bytes()));assert set(b['panels'])=={str(i) for i in range(1,41)}
 assert (b['result']['status'],b['result']['epoch'],b['result']['update'])==('COMPLETED_FIXED40',40,55480)
 ref=b['panels']['38'];refs,groups=ref['targets'],ref['groups'];assert len(refs)==278
 ledger={str((OUT/'saved_panels.json.gz').relative_to(ROOT)):sha(OUT/'saved_panels.json.gz')}
 def measure(eid,p,role):
  assert p['targets']==refs and p['groups']==groups and p['rows']==278
  metrics={c:content_overlap_metrics(p['outputs'][c],refs) for c in CONDITIONS}
  if p.get('content_metric_version')=='core_lexical_relational_v2':assert all(abs(v['f1']-p['strict_f1'][c])<1e-12 for c,v in metrics.items())
  v=metrics['matched'];hits=collections.Counter()
  for x in v['per_sample']:hits.update(x['overlap_counts'])
  strongest=max((c for c in CONDITIONS if c not in ['matched','frequency_prior']),key=lambda c:metrics[c]['f1'])
  return {'experiment':eid,'epoch':p['epoch'],'update':p['update'],'role':role,'manifest_sha256':p['manifest_sha256'],'model_state_sha256':p['model_state_sha256'],'matched_F1':v['f1'],'matched_precision':v['precision'],'matched_recall':v['recall'],'all7_F1':{c:m['f1'] for c,m in metrics.items()},'shuffle_uplift':v['f1']-metrics['shuffled']['f1'],'duration_uplift':v['f1']-metrics['duration_matched']['f1'],'strongest_control':strongest,'strongest_control_margin':v['f1']-metrics[strongest]['f1'],'tokens':sum(hits.values()),'types':len(hits),'hit_rows':sum(bool(x['overlap_counts']) for x in v['per_sample']),'recovered_words':dict(hits),'allword_F1':p['secondary_metrics']['matched']['all_word_macro_f1'],'WER':p['secondary_metrics']['matched']['wer'],'collapse':p.get('collapse_diagnostics',{}).get('matched',{})}
 trajectory=[measure('NCM-530',b['panels'][str(e)],'GlobalT5 original11k/278 seed84') for e in range(1,41)];rankings={k:sorted(trajectory,key=lambda x:x[k],reverse=True) for k in ['matched_F1','shuffle_uplift','duration_uplift','strongest_control_margin','tokens','types','hit_rows','allword_F1']}
 assert rankings['matched_F1'][0]['epoch']==38;assert rankings['types'][0]['epoch']==38
 candidates=[];seen=set();old=read(ROOT/'campaign-status/ncm513_e40_fast_review_20261205/report.json')['peak_comparison_through40']['content_M']
 for item in old:
  eid='NCM-'+item['model'];e=item['epoch'];paths=[ROOT/'campaign-status/ncm513_e40_fast_review_20261205/snapshot/artifacts'/eid/f'validation278_native_epoch_{e:03d}.json',ROOT/'campaign-status/varsity_freeze_20261205/snapshot/artifacts'/eid/f'validation278_native_epoch_{e:03d}.json'];path=next((p for p in paths if p.exists()),None)
  if path is None:raise FileNotFoundError((eid,e))
  ledger[str(path.relative_to(ROOT))]=sha(path);p=read(path);v=measure(eid,p,'Historical exploratory lexical peak; unequal search/budget, seed82');assert abs(v['matched_F1']-item['value'])<1e-12;candidates.append(v);seen.add(eid)
 reg=read(ROOT/'campaign-status/varsity_sentence_retrieval_20261208/registration.json')
 for c in reg['selected']:
  path=ROOT/'campaign-status/varsity_sentence_retrieval_20261208'/c['key']/'panel.json';ledger[str(path.relative_to(ROOT))]=sha(path);v=measure(c['experiment'],read(path),f'Fresh varsity seed{c["seed"]} prior lexical peak');candidates.append(v)
 candidates.append(trajectory[37]);ordered=sorted(candidates,key=lambda x:x['matched_F1'],reverse=True)
 result={'scope':'Same exact278ordered native development rows/groups and content-v2 scorer; historical lexical peaks +9fresh varsity peaks +globalT5. Unequal histories/budgets, exposeddevelopment, not a new recipe selection.','global_all40':trajectory,'global_epoch38':trajectory[37],'global_epoch40':trajectory[39],'global_metric_best_epochs':{k:v[0]['epoch'] for k,v in rankings.items()},'global_epoch38_ranks':{k:next(i+1 for i,v in enumerate(a) if v['epoch']==38) for k,a in rankings.items()},'contenders_ranked_by_matched_F1':ordered,'global_epoch38_rank':next(i+1 for i,v in enumerate(ordered) if v['experiment']=='NCM-530'),'contender_count':len(ordered),'sources':ledger,'script_sha256':sha(__file__),'all278_row_identity_verified':True,'all7_metric_replay':'PASSED_WHERE_SAVED_V2; samev2 recomputed forlegacy','new_inference':False,'protected_opened':False,'fresh_scaling1027_excluded_from_paired_comparison':True}
 save('summary.json',result)
 for name,data in [('all40_metrics.csv',trajectory),('contenders.csv',ordered)]:
  fields=['experiment','epoch','role','matched_F1','shuffle_uplift','duration_uplift','strongest_control','strongest_control_margin','tokens','types','hit_rows','allword_F1','WER']
  with (OUT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(16,4.5));epochs=range(1,41)
 for c in CONDITIONS:axes[0].plot(epochs,[v['all7_F1'][c] for v in trajectory],label=c)
 for k,label in [('shuffle_uplift','matched−shuffled'),('duration_uplift','matched−duration'),('strongest_control_margin','matched−strongest capability')]:axes[1].plot(epochs,[v[k] for v in trajectory],label=label)
 axes[1].axhline(0,color='black',lw=.7)
 for k in ['tokens','types','hit_rows']:axes[2].plot(epochs,[v[k] for v in trajectory],label=k)
 for ax,title in zip(axes,['GlobalT5 all7 content F1','Control uplifts','Exact content recovery']):ax.axvline(38,ls=':',color='black',label='epoch38');ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.suptitle('NCM530 global T5 · original11k / native278 · all40 epochs');fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/f'global_all40.{ext}',dpi=160,bbox_inches='tight')
 plt.close(fig)
 fig,ax=plt.subplots(figsize=(12,8));labels=[f'{v["experiment"]} e{v["epoch"]}' for v in ordered];ax.barh(range(len(ordered)),[v['matched_F1'] for v in ordered],color=['#b44b25' if v['experiment']=='NCM-530' else '#577cb4' for v in ordered]);ax.set(yticks=range(len(ordered)),yticklabels=labels,xlabel='Matched content-v2 F1',title='Fixed lexical-peak comparison · same278rows · globalT5 highlighted');ax.invert_yaxis();ax.grid(axis='x',alpha=.2);fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(OUT/f'contenders.{ext}',dpi=160,bbox_inches='tight')
 plt.close(fig)
 h=html.escape
 def table(headers,rows):return '<table><tr>'+''.join('<th>'+h(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+h(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
 page=['<!doctype html><meta charset="utf-8"><title>GlobalT5 epoch38 comparison</title><style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:20px;line-height:1.5}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #ccd6dd;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}img{max-width:100%}</style><h1>GlobalT5 · epoch38 lexical peak and same-panel contenders</h1>',f'<p>Epoch38 is globalT5\'s best matched content F1 and recovered-type count across all40 epochs. It ranks <b>{result["global_epoch38_rank"]}/{len(ordered)}</b> by matched content F1 among this explicitly listed contender set; it is not the overall leader. Epoch30 has its highest shuffle uplift; epoch25 has its highest strongest-capability margin. Allmetric-specific peaks remain in the JSON.</p>','<p>'+h(result['scope'])+' Fresh scaling1027 scores are excluded from paired rankings. Frequency-prior remains a separate privileged lexical reference, not silently removed from all-control results.</p>','<img src="global_all40.png" alt="All40 globalT5 epochs and controls">']
 page.append(table(['Global epoch','Matched F1','Shuffle uplift','Duration uplift','Strongest margin','Tokens / types / rows','All-word F1'],[[v['epoch'],f'{v["matched_F1"]:.9f}',f'{v["shuffle_uplift"]:+.9f}',f'{v["duration_uplift"]:+.9f}',f'{v["strongest_control_margin"]:+.9f}',f'{v["tokens"]} / {v["types"]} / {v["hit_rows"]}',f'{v["allword_F1"]:.9f}'] for v in [trajectory[37],trajectory[39]]]))
 page.append('<h2>All7 controls at epoch38</h2>');page.append(table(['Condition','Content F1','Matched−condition'],[[c,f'{trajectory[37]["all7_F1"][c]:.9f}',f'{trajectory[37]["matched_F1"]-trajectory[37]["all7_F1"][c]:+.9f}'] for c in CONDITIONS]))
 page.append('<img src="contenders.png" alt="All fixed same-panel contenders"><h2>Same278-row contender table</h2>');page.append(table(['Run / epoch','Scope','Matched F1','Shuffle uplift','Strongest margin','Tokens','Types','Hit rows'],[[f'{v["experiment"]} e{v["epoch"]}',v['role'],f'{v["matched_F1"]:.9f}',f'{v["shuffle_uplift"]:+.9f}',f'{v["strongest_control_margin"]:+.9f}',v['tokens'],v['types'],v['hit_rows']] for v in ordered]))
 page.append('<p>Exact recovered words for globalT5e38: '+h(str(trajectory[37]['recovered_words']))+'</p><p><a href="summary.json">Full numeric evidence/source hashes</a> · <a href="all40_metrics.csv">All40 epochs</a> · <a href="contenders.csv">Every contender</a> · <a href="saved_panels.json.gz">Original globalT5 saved panels</a> · <a href="evidence.zip">Evidence ZIP</a></p>')
 (OUT/'index.html').write_text(''.join(page))
 with zipfile.ZipFile(OUT/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in OUT.glob('*'):
   if f.is_file() and f.suffix in ['.json','.csv','.png','.svg','.html','.gz']:z.write(f,f.name)
 print(json.dumps({'global_rank':result['global_epoch38_rank'],'contenders':len(ordered),'top6':[{k:v[k] for k in ['experiment','epoch','matched_F1','shuffle_uplift','strongest_control_margin','tokens','types','hit_rows']} for v in ordered[:6]]},indent=2))
if __name__=='__main__':main()
