#!/usr/bin/env python3
"""Deterministic local word-event partition; segmentation only, protected text closed."""
import argparse,collections,decimal,gzip,hashlib,html,json,math,pathlib,random,re,statistics
WORD=re.compile(r"(?:[^\W\d_]+(?:['’][^\W\d_]+)*|\d+(?:[.,]\d+)*)",re.UNICODE)
COORD={'and','or','but'}
SUBORD={'that','who','when','because','which','while','although','if','where','since'}
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def dump(p,d):pathlib.Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def jsonl(p,rows):
 with pathlib.Path(p).open('w')as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
def grams(s,n,minimum=0):
 w=norm(s).split();return {tuple(w[i:i+n])for i in range(len(w)-n+1)}if len(w)>=max(n,minimum)else set()
def qsample(s,fs):return int((s*fs).to_integral_value(rounding=decimal.ROUND_CEILING))
def stats(values):
 if not values:return {'n':0}
 a=sorted(values)
 def quant(p):
  k=(len(a)-1)*p;l=int(k);return a[l]+(a[min(l+1,len(a)-1)]-a[l])*(k-l)
 return {'n':len(a),'min':a[0],'p10':quant(.1),'median':quant(.5),'p90':quant(.9),'max':a[-1],'mean':statistics.mean(a)}
def parse_word(w,rec,cfg):
 x=dict(w);x['word_count']=len(WORD.findall(w['segment']));reason=None
 try:
  start=decimal.Decimal(w['timemeg']);duration=decimal.Decimal(w['duration']);wi=decimal.Decimal(w['wordidx']);end=start+duration
  if not all(v.is_finite()for v in [start,duration,wi])or start<0 or duration<=0 or wi<0:raise ValueError()
  x.update(onset=float(start),offset=float(end),start_sample=qsample(start,cfg['sample_frequency']),end_sample=qsample(end,cfg['sample_frequency']))
  if x['end_sample']<=x['start_sample']or x['end_sample']>rec['recording_samples']:reason='invalid_sample_interval'
 except(decimal.InvalidOperation,ValueError,TypeError):reason='invalid_timing_or_word_index'
 if not w['sentenceidx']:reason='missing_parent_sentence'
 s=w['segment']
 if not s.strip()or not x['word_count']:reason=reason or'empty_or_nonlinguistic_word'
 if '\ufffd'in s or any(ord(ch)<32 and not ch.isspace()for ch in s)or re.search(r'[\[\]{}<>]',s):reason=reason or'transcription_noise'
 x['invalid_reason']=reason;return x

def boundary(words,j,cfg):
 weights=cfg['boundary_weights'];reasons=[];score=0
 s=words[j-1]['segment'].rstrip();nxt=words[j]['segment'].lower()if j<len(words)else''
 if re.search(r'[.!?]["\'’”]*$',s):reasons.append('terminal_punctuation');score+=weights['terminal_punctuation']
 elif re.search(r'[,;:—–]["\'’”]*$',s):reasons.append('clause_punctuation');score+=weights['clause_punctuation']
 if j<len(words):
  if words[j]['onset']-words[j-1]['offset']>=cfg['pause_boundary_seconds']:reasons.append('pause');score+=weights['pause']
  if nxt in COORD:reasons.append('before_coordination');score+=weights['before_coordination']
  if nxt in SUBORD:reasons.append('before_subordinator');score+=weights['before_subordinator']
 else:reasons.append('parent_end');score+=weights['parent_end']
 return score,reasons or['length_or_duration_partition']
def eligible(words,i,j,cfg):
 n=sum(w['word_count']for w in words[i:j]);a=words[i:j]
 return cfg['min_words']<=n<=cfg['max_words']and a[-1]['end_sample']-a[0]['start_sample']<=cfg['max_window_seconds']*cfg['sample_frequency']and a[-1]['offset']-a[0]['onset']<=cfg['max_window_seconds']+1e-9

def partition(words,cfg):
 """Nonoverlapping ordered intervals, maximizing coverage before boundary quality."""
 if not words:return []
 if eligible(words,0,len(words),cfg):return [(0,len(words),'intact_short_parent')]
 n=len(words);dp=[None]*(n+1);dp[n]=((0,0,0,0),())
 for i in range(n-1,-1,-1):
  best=dp[i+1]
  count=0
  for j in range(i+1,n+1):
   count+=words[j-1]['word_count']
   if count>cfg['max_words']:break
   if count<cfg['min_words']or not eligible(words,i,j,cfg):continue
   following,chosen=dp[j];score,reasons=boundary(words,j,cfg)
   key=(following[0]+count,following[1]+score,following[2]-1,following[3]-abs(count-cfg['preferred_words']))
   choice=((i,j,'+'.join(reasons)),)+chosen
   if key>best[0]or(key==best[0]and choice<best[1]):best=(key,choice)
  dp[i]=best
 return list(dp[0][1])

def disjoint_candidates(rows):
 out=[];rejected=[];last={}
 for r in sorted(rows,key=lambda r:(r['canonical_recording_id'],r['meg_start_sample'],r['meg_end_sample'],r['parent_sentence_id'],r['span_id'])):
  k=r['canonical_recording_id']
  if r['meg_start_sample']<last.get(k,-1):rejected.append(r)
  else:out.append(r);last[k]=r['meg_end_sample']
 return out,rejected

def build_record(rec,cfg):
 words=[parse_word(w,rec,cfg)for w in rec['words']];parents=collections.OrderedDict();rejections={};parent_outputs=[];candidates=[]
 for w in words:parents.setdefault(w['sentenceidx'],[]).append(w)
 boiler=re.compile(cfg['boilerplate_regex'],re.I)
 for pid,pw in parents.items():
  text=' '.join(w['segment']for w in pw);rows=[]
  if boiler.search(text):
   for w in pw:rejections[w['event_row']]='boilerplate_parent'
  else:
   # Never sort by text, wordidx, or timestamps to repair a malformed sequence.
   # Preserve original event row order; invalid/order failures form hard gaps.
   runs=[];run=[];previous=None
   for w in pw:
    bad=w['invalid_reason']
    if not bad and previous is not None:
     if w['onset']<previous['onset']:bad='nonmonotone_onset'
     elif w['offset']<previous['offset']:bad='nonmonotone_offset'
     elif decimal.Decimal(w['wordidx'])<=decimal.Decimal(previous['wordidx']):bad='nonincreasing_word_index'
    if bad:
     if run:runs.append(run);run=[]
     rejections[w['event_row']]=bad;previous=None
    else:run.append(w);previous=w
   if run:runs.append(run)
   for run in runs:
    for i,j,reason in partition(run,cfg):
     if reason=='intact_short_parent'and len(run)!=len(pw):reason='intact_valid_fragment_after_invalid_gap'
     ws=run[i:j];first,last=ws[0],ws[-1];identity=f"{rec['canonical_recording_id']}:{pid}:{first['event_row']}:{last['event_row']}";span_id='SSv1-'+hashlib.sha256(identity.encode()).hexdigest()[:24]
     flags=[]
     if i>0 or first!=pw[0]:flags.append('starts_inside_original_sentence')
     if j<len(run)or last!=pw[-1]:flags.append('ends_inside_original_sentence')
     if ws[0]['segment'].lower()in SUBORD|COORD:flags.append('context_dependent_opening_allowed')
     if not re.search(r'[.!?]["\'’”]*$',ws[-1]['segment']):flags.append('no_terminal_punctuation_in_source')
     r={'span_id':span_id,'dataset_id':cfg['dataset_id'],'canonical_recording_id':rec['canonical_recording_id'],'canonical_recording_path':rec['recording']['path'],'recording_group':rec['group'],'book':rec['book'],'subject':rec['subject'],'session':rec['session'],'run':rec['run'],'parent_sentence_id':pid,'source_event_path':rec['event_path'],'source_event_sha256':rec['event_sha256'],'original_event_rows':[w['event_row']for w in ws],'original_word_indices':[w['wordidx']for w in ws],'original_segments':[w['segment']for w in ws],'exact_text':' '.join(w['segment']for w in ws),'word_count':sum(w['word_count']for w in ws),'word_event_count':len(ws),'word_onset_seconds':first['onset'],'word_offset_seconds':last['offset'],'meg_start_sample':first['start_sample'],'meg_end_sample':last['end_sample'],'meg_start_seconds':first['start_sample']/cfg['sample_frequency'],'meg_end_seconds':last['end_sample']/cfg['sample_frequency'],'sample_frequency':cfg['sample_frequency'],'interval_convention':'half_open','response_tail_seconds':0,'split':rec['split'],'boundary_reason':reason,'quality_flags':flags}
     rows.append(r);candidates.append(r)
   used={e for r in rows for e in r['original_event_rows']}
   for w in pw:
    if w['event_row']not in used:rejections.setdefault(w['event_row'],'ineligible_fragment_or_partition_gap')
  parent_outputs.append({'recording_group':rec['group'],'split':rec['split'],'parent_sentence_id':pid,'original_text':text,'original_event_rows':[w['event_row']for w in pw],'candidate_span_ids':[r['span_id']for r in rows]})
 return candidates,words,parent_outputs,rejections

def duplicate_audit(rows):
 bysplit={s:[r for r in rows if r['split']==s]for s in ['training','development']};dev=bysplit['development'];exact=collections.defaultdict(list);idx8=collections.defaultdict(set);idx5=collections.defaultdict(set);all5=collections.defaultdict(set)
 for i,r in enumerate(dev):
  exact[norm(r['exact_text'])].append(i)
  for g in grams(r['exact_text'],8,8):idx8[g].add(i)
  for g in grams(r['exact_text'],5,8):idx5[g].add(i)
  for g in grams(r['exact_text'],5):all5[g].add(i)
 matches=[];shared5=[]
 for r in bysplit['training']:
  text=r['exact_text'];ds=exact.get(norm(text),[]);reason='exact'if ds else None
  g8=grams(text,8,8);g5=grams(text,5,8)
  if not reason:
   eight=set().union(*(idx8[g]for g in g8))if g8 else set()
   if eight:ds=sorted(eight);reason='shared_eightgram'
  if not reason:
   near=set().union(*(idx5[g]for g in g5))if g5 else set();ds=[i for i in sorted(near)if len(g5&grams(dev[i]['exact_text'],5,8))/len(g5|grams(dev[i]['exact_text'],5,8))>=.8]
   if ds:reason='fivegram_jaccard_ge_0.8'
  if reason:matches.append({'training_span_id':r['span_id'],'reason':reason,'development_span_ids':[dev[i]['span_id']for i in ds]})
  gs=grams(text,5);ss=set().union(*(all5[g]for g in gs))if gs else set()
  if ss:shared5.append({'training_span_id':r['span_id'],'development_span_ids':[dev[i]['span_id']for i in sorted(ss)]})
 within={}
 for s,rr in bysplit.items():
  c=collections.Counter(norm(r['exact_text'])for r in rr);within[s]={'unique_normalized_texts':len(c),'duplicate_text_types':sum(v>1 for v in c.values()),'extra_occurrences':sum(v-1 for v in c.values()),'most_repeated':c.most_common(10)}
 return {'policy_matches':matches,'supplementary_shared5':shared5,'within_split':within}

def validate(rows,records,cfg):
 lookup={r['canonical_recording_id']:r for r in records};seen=set();byrec=collections.defaultdict(list);sources={};parent_indices=collections.defaultdict(list)
 for rec in records:
  sources[rec['canonical_recording_id']]={w['event_row']:w for w in rec.get('words',[])}
  for w in rec.get('words',[]):parent_indices[(rec['canonical_recording_id'],w['sentenceidx'])].append(w['event_row'])
 for r in rows:
  assert r['span_id']not in seen;seen.add(r['span_id']);rec=lookup[r['canonical_recording_id']];assert rec['split']==r['split']and r['split']in ['training','development'];source=sources[r['canonical_recording_id']];ws=[source[e]for e in r['original_event_rows']]
  assert r['exact_text']==' '.join(w['segment']for w in ws)
  assert r['original_word_indices']==[w['wordidx']for w in ws]
  assert all(w['sentenceidx']==r['parent_sentence_id']for w in ws)
  parent=parent_indices[(r['canonical_recording_id'],r['parent_sentence_id'])];positions=[parent.index(e)for e in r['original_event_rows']];assert positions==list(range(positions[0],positions[0]+len(ws)))
  assert cfg['min_words']<=r['word_count']<=cfg['max_words'];assert 0<=r['meg_start_sample']<r['meg_end_sample']<=rec['recording_samples'];assert r['meg_end_sample']-r['meg_start_sample']<=cfg['sample_frequency']*cfg['max_window_seconds'];parsed=[parse_word(w,rec,cfg)for w in ws];assert r['meg_start_sample']==parsed[0]['start_sample']and r['meg_end_sample']==parsed[-1]['end_sample']
  byrec[r['canonical_recording_id']].append(r)
 for rr in byrec.values():
  rr.sort(key=lambda r:r['meg_start_sample']);assert all(a['meg_end_sample']<=b['meg_start_sample']for a,b in zip(rr,rr[1:]))
 return {'status':'PASSED','span_count':len(rows),'duplicate_span_ids':0,'sample_overlap_pairs':0,'canonical_recording_role_overlap':0,'text_order_and_contiguity_verified':True,'sample_bounds_verified':True,'word_onset_offset_alignment_verified':True,'protected_contents_opened':False}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=pathlib.Path,required=True);ap.add_argument('--config',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();cfg=json.loads(a.config.read_text());raw=json.loads(gzip.decompress(a.input.read_bytes()));a.output.mkdir(parents=True,exist_ok=False)
 records=raw['records'];assert raw['protected_event_contents_read']is False and raw['MEG_values_read']is False
 for rec in records:
  if rec['split']not in ['training','development']:assert 'words'not in rec and rec['event_contents_read']is False
 rolemap={}
 for rec in records:
  k=(rec['recording']['device'],rec['recording']['inode']);assert k not in rolemap;rolemap[k]=rec['split']
 jsonl(a.output/'recording_assignments.jsonl',[{k:v for k,v in rec.items()if k!='words'}for rec in records]);dump(a.output/'configuration.json',cfg)
 allrows=[];allwords={};parents=[];rejections={};record_lookup={r['group']:r for r in records}
 # Rules/config are committed before any development segmentation; seal training pass first.
 for split in ['training','development']:
  splitrows=[]
  for rec in records:
   if rec['split']!=split:continue
   rr,ww,pp,rej=build_record(rec,cfg);splitrows+=rr;parents+=pp;allwords[rec['group']]=ww;rejections.update({(rec['group'],e):reason for e,reason in rej.items()})
  splitrows,conflicts=disjoint_candidates(splitrows)
  for r in conflicts:
   for e in r['original_event_rows']:rejections[(r['recording_group'],e)]='sample_overlap_conflict'
  validate(splitrows,records,cfg);allrows+=splitrows
  if split=='training':dump(a.output/'training_rule_freeze.json',{'config_sha256':sha(a.config),'builder_sha256':sha(__file__),'source_export_sha256':sha(a.input),'training_provisional_count':len(splitrows),'development_segmented':False,'rules_modified_after_training':False,'training_word_count_distribution':stats([r['word_count']for r in splitrows]),'training_duration_distribution':stats([r['meg_end_seconds']-r['meg_start_seconds']for r in splitrows])})
 before=duplicate_audit(allrows);remove={m['training_span_id']:m['reason']for m in before['policy_matches']};kept=[r for r in allrows if r['span_id']not in remove]
 for r in allrows:
  if r['span_id']in remove:
   for e in r['original_event_rows']:rejections[(r['recording_group'],e)]='cross_split_'+remove[r['span_id']]
 audit=validate(kept,records,cfg);after=duplicate_audit(kept);assert not after['policy_matches']
 selected={(r['recording_group'],e)for r in kept for e in r['original_event_rows']};discarded=[];gaps=[]
 for group,ww in allwords.items():
  for w in ww:
   if(group,w['event_row'])not in selected:discarded.append({'recording_group':group,'split':record_lookup[group]['split'],'parent_sentence_id':w['sentenceidx'],'event_row':w['event_row'],'original_word_index':w['wordidx'],'segment':w['segment'],'timemeg':w['timemeg'],'duration':w['duration'],'lexical_word_count':w['word_count'],'reason':rejections.get((group,w['event_row']),'not_selected')})
 byrec=collections.defaultdict(list)
 for r in kept:byrec[r['recording_group']].append(r)
 for group,rr in byrec.items():
  rr.sort(key=lambda r:r['meg_start_sample']);last=0
  for row in rr:
   if row['meg_start_sample']>last:gaps.append({'recording_group':group,'split':row['split'],'start_sample':last,'end_sample':row['meg_start_sample'],'gap_seconds':(row['meg_start_sample']-last)/cfg['sample_frequency']})
   last=row['meg_end_sample']
  if last<record_lookup[group]['recording_samples']:gaps.append({'recording_group':group,'split':rr[0]['split'],'start_sample':last,'end_sample':record_lookup[group]['recording_samples'],'gap_seconds':(record_lookup[group]['recording_samples']-last)/cfg['sample_frequency']})
 parent_spans=collections.defaultdict(list)
 for r in kept:parent_spans[(r['recording_group'],r['parent_sentence_id'])].append(r['span_id'])
 for p in parents:
  p['retained_span_ids']=parent_spans[(p['recording_group'],p['parent_sentence_id'])]
 jsonl(a.output/'spans.jsonl',kept);jsonl(a.output/'parents.jsonl',parents);jsonl(a.output/'discarded_words.jsonl',discarded);jsonl(a.output/'gaps.jsonl',gaps);dump(a.output/'duplicate_audit_before.json',before);dump(a.output/'duplicate_audit_after.json',after)
 counts=collections.Counter((r['book'],r['split'])for r in kept);coverage={}
 for split in ['training','development']:
  ww=[w for g,ws in allwords.items()if record_lookup[g]['split']==split for w in ws];dd=[w for w in discarded if w['split']==split];rr=[r for r in kept if r['split']==split]
  coverage[split]={'source_word_events':len(ww),'source_lexical_words':sum(w['word_count']for w in ww),'retained_word_events':sum(r['word_event_count']for r in rr),'retained_lexical_words':sum(r['word_count']for r in rr),'discarded_word_events':len(dd),'discarded_lexical_words':sum(w['lexical_word_count']for w in dd),'discard_reasons_events':dict(collections.Counter(w['reason']for w in dd)),'word_count':stats([r['word_count']for r in rr]),'duration_seconds':stats([r['meg_end_seconds']-r['meg_start_seconds']for r in rr])};assert coverage[split]['source_word_events']==coverage[split]['retained_word_events']+coverage[split]['discarded_word_events']
 byid={r['span_id']:r for r in kept};pool=sorted([p for p in parents if p['split']=='training'and p['retained_span_ids']],key=lambda p:(p['recording_group'],p['parent_sentence_id']));rng=random.Random(cfg['examples_seed']);sample=rng.sample(pool,min(cfg['examples_random_parents'],len(pool)));awkward=[p for p in pool if any('context_dependent_opening_allowed'in byid[s]['quality_flags']or'ends_inside_original_sentence'in byid[s]['quality_flags']for s in p['retained_span_ids'])];samplekeys={(p['recording_group'],p['parent_sentence_id'])for p in sample}
 extra=rng.sample(awkward,min(6,len(awkward)))
 examples=[{**p,'sample_kind':kind,'extracted_spans':[byid[s]for s in p['retained_span_ids']]}for kind,ps in [('random_training_parent',sample),('supplementary_awkward_training_parent',extra)]for p in ps];dump(a.output/'training_examples.json',{'seed':cfg['examples_seed'],'sampling':'Python Random.sample over sorted retained training parents; supplementary awkward pool uses the same RNG after random selection. No development examples.','examples':examples})
 summary={'dataset_name':cfg['dataset_name'],'dataset_id':cfg['dataset_id'],'status':'SEGMENTATION_VALIDATED_TRAIN_DEV_ONLY_NOT_MODEL_READY','total_spans':len(kept),'counts_by_book_and_split':[{'book':book,'split':split,'spans':n}for(book,split),n in sorted(counts.items())],'counts_by_split':dict(collections.Counter(r['split']for r in kept)),'recordings_by_split':dict(collections.Counter(r['split']for r in records)),'coverage':coverage,'audit':audit,'cross_split_training_spans_removed':len(remove),'cross_split_reasons':dict(collections.Counter(remove.values())),'postpurge_policy_matches':len(after['policy_matches']),'postpurge_supplementary_shared5_training_spans':len(after['supplementary_shared5']),'within_split_duplicates':after['within_split'],'gaps':{'count':len(gaps),'seconds':sum(g['gap_seconds']for g in gaps),'scope':'All uncovered samples from0 to recording end, including silence/intros and discarded words; gaps are not all discarded speech.'},'tail_seconds':0,'protected_holdout':{'status':'CONTENTS_CLOSED_NOT_SEGMENTED','recordings':2,'span_counts':None,'cross_split_text_audit':'DEFERRED; existing opaque inventories cannot establish new-span near-duplicate absence. No training-ready release.'},'excluded_recording':{'status':'CONTENTS_NOT_READ_NOT_SEGMENTED','recordings':1},'normalization':'No MEG values read; no normalizer fitted or adopted. Training-only normalization and complete protected overlap checks remain prerequisites for any later model-ready export.','embeddings_generated':False,'models_trained':False,'protected_evaluations':0,'rough_candidate_reference':25615,'reference_is_target':False}
 dump(a.output/'summary.json',summary)
 provenance={'config_sha256':sha(a.config),'builder_sha256':sha(__file__),'source_export_sha256':sha(a.input),'exporter_sha256':sha(pathlib.Path(__file__).with_name('export_shortspans_inputs_20261119.py')),'authoritative_manifests':{k:v['sha256']for k,v in raw['authority'].items()},'rules_frozen_before_development':True,'no_MEG_values_read':True,'no_protected_event_contents_read':True,'artifacts':{p.name:sha(p)for p in sorted(a.output.iterdir())if p.is_file()}}
 dump(a.output/'provenance.json',provenance);render(a.output,summary,examples)
 print(json.dumps({'status':summary['status'],'counts':summary['counts_by_split'],'sample_overlap_pairs':0,'cross_split_training_spans_removed':len(remove)},indent=2))

def render(out,summary,examples):
 e=html.escape;parts=['<!doctype html><meta charset="utf-8"><title>Sherlock ShortSpans v1</title><style>body{font:16px/1.5 system-ui;max-width:1200px;margin:35px auto;padding:0 24px;color:#18212f}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left}code{overflow-wrap:anywhere}li{margin-bottom:8px}.note{padding:16px;background:#fff0ce}</style><h1>Sherlock ShortSpans v1</h1>','<p class="note">Validated training/development segmentation only. Protected contents remain closed; their text-overlap audit and model-ready normalization are deferred. No embeddings, training or protected evaluation.</p>',f'<p><b>{summary["total_spans"]:,} retained spans</b>. Every span is5–14 lexical words and at most6seconds, with zero retained sample overlap per canonical recording. No response tail was added.</p>'.replace('is5','is 5').replace('most6','most 6'),'<h2>Counts</h2><table><tr><th>Book</th><th>Split</th><th>Spans</th></tr>']
 for r in summary['counts_by_book_and_split']:parts.append(f'<tr><td>{e(r["book"])}</td><td>{e(r["split"])}</td><td>{r["spans"]:,}</td></tr>')
 parts+=['</table><h2>Rules and alignment</h2><p>Original word-event order and text are preserved. Qualifying whole parents stay intact; other parents are deterministically partitioned into disjoint spans, prioritizing word coverage then punctuation, pauses and clause boundaries. Awkward or incomplete phrases are allowed. Invalid events break runs. Chronological conflict resolution drops complete later windows rather than clipping spoken words.</p><p>Alignment uses timemeg and duration, not timesentence or filename assumptions. Decimal timestamps map to half-open [ceil(onset×250), ceil(offset×250)) sample intervals. The first and last included sample times align within one sample of the original event boundaries.</p><p>Recording assignments come from current NCM380 → NCM261 asset manifests and canonical physical recording identities. The historical PBD split is not substituted. Development contains new spans from the two existing development recordings; it is a different population from the original278 rows.</p><h2>Coverage and distributions</h2>']
 for split,d in summary['coverage'].items():
  parts.append(f'<h3>{e(split)}</h3><p>{d["retained_lexical_words"]:,}/{d["source_lexical_words"]:,} lexical words retained; {d["discarded_word_events"]:,} word events discarded. Word count median {d["word_count"].get("median")}, duration median {d["duration_seconds"].get("median"):.3f}s.</p><pre>'+e(json.dumps(d,indent=2))+'</pre>')
 parts+=['<h2>Duplicates and audit</h2>',f'<p>{summary["cross_split_training_spans_removed"]:,} training spans removed under the existing exact/shared8gram/5gram-Jaccard≥0.8 policy. Zero train/development policy matches remain. All-length shared5grams are additionally reported rather than silently changing the registered policy. Repeated spoken text within a split is retained and counted.</p>','<pre>'+e(json.dumps({'audit':summary['audit'],'within_split_duplicates':summary['within_split_duplicates'],'supplementary_shared5_training_spans':summary['postpurge_supplementary_shared5_training_spans'],'gaps':summary['gaps']},indent=2))+'</pre>','<h2>Reproducible training examples</h2><p>Seed82 random sample over sorted retained training parents, followed by separately labelled random examples with internal/context-dependent boundaries. The samples are not selected for linguistic quality.</p>']
 for n,p in enumerate(examples,1):
  parts.append(f'<h3>{n}. {e(p["recording_group"])} · parent {e(p["parent_sentence_id"])} · {e(p["sample_kind"])}</h3><p><b>Original:</b> {e(p["original_text"])}</p><ol>')
  for s in p['extracted_spans']:parts.append(f'<li>{e(s["exact_text"])} <small>({s["word_count"]} words; {s["meg_start_sample"]}:{s["meg_end_sample"]}; {e(s["boundary_reason"])}; {e(", ".join(s["quality_flags"]))})</small></li>')
  parts.append('</ol>')
 parts.append('<h2>Files</h2><p>'+ ' · '.join(f'<a href="{p.name}">{p.name}</a>'for p in sorted(out.iterdir())if p.is_file())+'</p>');(out/'report.html').write_text('\n'.join(parts))
if __name__=='__main__':main()
