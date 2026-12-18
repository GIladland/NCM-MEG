"""Saved-text diagnostics and annotation strata; not a grammar or new primary score."""
from collections import Counter
import math,re,statistics
WORD=re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
VERSION='development_quality_v1_20261208'
def tokens(text):return WORD.findall(text.casefold())
def row_quality(text):
 w=tokens(text);n=len(w);out={'words':n,'empty':not text.strip(),'adjacent_repeat':any(a==b for a,b in zip(w,w[1:])),'adjacent_repeat_tokens':sum(a==b for a,b in zip(w,w[1:]))}
 longest=run=0;prev=None
 for a in w:
  run=run+1 if a==prev else 1;prev=a;longest=max(longest,run)
 out['longest_same_word_run']=longest
 for k in [2,3,4]:
  c=Counter(tuple(w[i:i+k]) for i in range(max(0,n-k+1)));total=sum(c.values());out[f'repeated_{k}gram']=any(v>1 for v in c.values());out[f'repeated_{k}gram_excess_fraction']=(total-len(c))/max(1,total)
 return out

def aggregate(texts,references):
 assert len(texts)==len(references)
 if not texts:return {'rows':0}
 rr=[row_quality(t) for t in texts];n=len(rr);norm=[' '.join(t.casefold().split()) for t in texts];c=Counter(norm);rank=c.most_common();lengths=[r['words'] for r in rr];ref=[len(tokens(t)) for t in references]
 v={'rows':n,'unique_outputs':len(c),'unique_output_fraction':len(c)/n,'effective_modes':math.exp(-sum((k/n)*math.log(k/n) for k in c.values())),'top1_count':rank[0][1],'top1_fraction':rank[0][1]/n,'top5_fraction':sum(k for _,k in rank[:5])/n,'top10_fraction':sum(k for _,k in rank[:10])/n,'shared_output_row_fraction':sum(k for k in c.values() if k>1)/n,'empty_fraction':sum(r['empty'] for r in rr)/n,'adjacent_repeat_row_fraction':sum(r['adjacent_repeat'] for r in rr)/n,'adjacent_repeat_token_fraction':sum(r['adjacent_repeat_tokens'] for r in rr)/max(1,sum(max(0,k-1) for k in lengths)),'longest_same_word_run_max':max(r['longest_same_word_run'] for r in rr),'word_count_mean':statistics.mean(lengths),'word_count_median':statistics.median(lengths),'word_count_min':min(lengths),'word_count_max':max(lengths),'reference_word_count_mean':statistics.mean(ref),'generated_to_reference_word_ratio':sum(lengths)/max(1,sum(ref))}
 for k in [2,3,4]:v[f'repeated_{k}gram_row_fraction']=sum(r[f'repeated_{k}gram'] for r in rr)/n;v[f'repeated_{k}gram_excess_fraction_mean']=statistics.mean(r[f'repeated_{k}gram_excess_fraction'] for r in rr)
 return v

def panel_metrics(panel,annotations):
 from brainncm.content_words_relational_v2 import content_overlap_metrics
 assert len(annotations)==len(panel['targets'])==panel['rows']
 for i,a in enumerate(annotations):assert a['row']==i and a['group']==panel['groups'][i] and a['reference']==panel['targets'][i]
 masks={'all':list(range(panel['rows'])),'boilerplate':[i for i,a in enumerate(annotations) if a['boilerplate']],'restored_text_match':[i for i,a in enumerate(annotations) if a['restored_text_match']],'restored_exact_text':[i for i,a in enumerate(annotations) if a['restored_exact_text']],'marked_any':[i for i,a in enumerate(annotations) if a['boilerplate'] or a['restored_text_match']],'unmarked':[i for i,a in enumerate(annotations) if not(a['boilerplate'] or a['restored_text_match'])]}
 result={'version':VERSION,'rows':panel['rows'],'epoch':panel['epoch'],'update':panel['update'],'manifest_sha256':panel['manifest_sha256'],'model_state_sha256':panel['model_state_sha256'],'conditions':{},'stratum_rows':{k:len(v) for k,v in masks.items()},'matched_row_diagnostics':[{'row':i,**row_quality(t),'boilerplate':annotations[i]['boilerplate'],'restored_text_match':annotations[i]['restored_text_match']} for i,t in enumerate(panel['outputs']['matched'])]}
 for condition,texts in panel['outputs'].items():
  strata={}
  for name,ids in masks.items():
   g=[texts[i] for i in ids];refs=[panel['targets'][i] for i in ids];v=aggregate(g,refs)
   if ids:
    lex=content_overlap_metrics(g,refs);v['content_F1']=lex['f1'];v['content_precision']=lex['precision'];v['content_recall']=lex['recall'];v['content_hit_tokens']=sum(sum(r['overlap_counts'].values()) for r in lex['per_sample']);v['content_hit_rows']=sum(bool(r['overlap_counts']) for r in lex['per_sample'])
   strata[name]=v
  assert abs(strata['all']['content_F1']-panel['strict_f1'][condition])<1e-12
  # Original full-panel secondary metrics are already saved by the frozen worker.
  if 'secondary_metrics' in panel:strata['all'].update({k:panel['secondary_metrics'][condition][k] for k in ['wer','all_word_macro_f1']})
  result['conditions'][condition]=strata
 for cond in result['conditions']:
  for name in masks:
   v=result['conditions'][cond][name]
   if v['rows']:v['matched_minus_condition_content_F1']=result['conditions']['matched'][name]['content_F1']-v['content_F1']
 return result
