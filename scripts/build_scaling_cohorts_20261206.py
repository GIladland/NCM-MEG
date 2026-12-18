"""Fresh nested training cohorts; no protected reads, MEG arrays or model jobs.

Writes candidate cohort manifests, never READY/model assets. Recipe-dependent
supervision and full protected-text clearance remain explicit admission gates.
"""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import csv,gzip,hashlib,json,math,random,re,sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/scaling_cohorts_20261206';OLD=ROOT/'campaign-status/duration_scaling_feasibility_20261206'
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_duration_scaling_feasibility_20261206 import histogram
from build_sherlock_shortspans_v1 import norm,grams

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
def common_quotas(target,available,base_rows,multiples=3):
 keys=sorted(set(target)|set(available));cap={k:available.get(k,0)//multiples for k in keys};q={k:min(target.get(k,0),cap[k]) for k in keys};left=base_rows-sum(q.values())
 while left:
  free=[k for k in keys if q[k]<cap[k] and target.get(k,0)>0];weight=sum(target[k] for k in free)
  if not weight:raise ValueError('Insufficient common-profile capacity')
  add={k:min(cap[k]-q[k],left*target[k]//weight) for k in free};used=sum(add.values())
  if used:
   for k,a in add.items():q[k]+=a
   left-=used
  else:
   order=sorted(free,key=lambda k:(-(Fraction(left*target[k],weight)),k))
   for k in order[:left]:q[k]+=1;left-=1
 assert sum(q.values())==base_rows and all(multiples*q[k]<=available.get(k,0) for k in keys)
 return q

def held_index(texts):
 exact=set();eight=set();five=[];idx=defaultdict(set)
 for text in texts:
  exact.add(norm(text));eight.update(grams(text,8,8));gs=grams(text,5,8);j=len(five);five.append(gs)
  for g in gs:idx[g].add(j)
 return exact,eight,five,idx

def overlap_reason(text,index):
 exact,eight,five,idx=index
 if norm(text) in exact:return 'exact'
 if grams(text,8,8)&eight:return 'eightgram'
 gs=grams(text,5,8);near=set().union(*(idx[g] for g in gs)) if gs else set()
 if any(len(gs&five[j])/len(gs|five[j])>=.8 for j in near):return 'fivegram_jaccard_ge0.8'
 return None

def interval_stats(rows):
 by=defaultdict(list);durations=[]
 for r in rows:by[r['group']].append((r['start_sample'],r['end_sample']));durations.append((r['end_sample']-r['start_sample'])/250)
 union=0;overlap_pairs=0
 for intervals in by.values():
  active=[];a0=b0=None
  for a,b in sorted(intervals):
   active=[end for end in active if end>a];overlap_pairs+=len(active);active.append(b)
   if b0 is not None and a<b0:b0=max(b0,b)
   else:
    if b0 is not None:union+=b0-a0
    a0,b0=a,b
  if b0 is not None:union+=b0-a0
 d=sorted(durations);n=len(d)
 return {'rows':n,'recordings':len(by),'summed_window_seconds':sum(d),'unique_window_coverage_seconds':union/250,'within_training_window_overlap_pairs':overlap_pairs,'duration_seconds':{'min':d[0],'max':d[-1],'median':(d[(n-1)//2]+d[n//2])/2,'mean':sum(d)/n},'per_recording_counts':dict(sorted(Counter(r['group'] for r in rows).items()))}

def main():
 out=OUT/'cohorts';out.mkdir(exist_ok=False)
 parent=ROOT/'artifacts/sherlock_shortspans_v1';seal=json.loads((parent/'delivery_seal.json').read_text());spans=parent/'release/spans.jsonl';assert sha(spans)==seal['release_files']['spans.jsonl']
 assignments=parent/'release/recording_assignments.jsonl';assert sha(assignments)==seal['release_files']['recording_assignments.jsonl'];records=[json.loads(l) for l in assignments.open()];allowed={r['group']:r for r in records if r['split']=='training'};assert len(allowed)==104
 audit=json.loads((OLD/'canonical_recording_audit.json').read_text());assert audit['status']=='PASSED_METADATA_ONLY_TRAINING_ALLOWLIST_AND_PHYSICAL_ALIAS_CHECK' and audit['physical_training_held_overlap']==0
 native=json.loads((OLD/'native11k_training_metadata.json').read_text());assert {r['group'] for r in native['rows']}==set(allowed);n=len(native['rows']);assert n==11092
 pm=json.loads((OLD/'training_pool_metadata.json').read_text());excluded=set(pm['known_prior_held_text_excluded_span_ids']);assert len(excluded)==2
 # Public exposed-development references are used only for fixed exclusion,
 # never duration targeting or model/performance-based selection. No private paths.
 refs={}
 csvpath=ROOT/'campaign-status/ncm513_e40_contributions_20261206/report/all_interventions.csv'
 for r in csv.DictReader(csvpath.open()):
  i=int(r['row']);assert i not in refs or refs[i]==r['reference'];refs[i]=r['reference']
 assert set(refs)==set(range(278))
 held=list(refs.values());training=[];raw=0
 for line in spans.open():
  r=json.loads(line)
  if r['split']=='development':held.append(r['exact_text'])
  elif r['split']=='training':training.append(r);raw+=1
  else:raise ValueError('Unexpected split in sealed public spans')
 assert raw==66813
 index=held_index(held);removed=[];rows=[];seen=set()
 for r in training:
  if r['span_id'] in excluded:removed.append({'span_id':r['span_id'],'reason':'known_prior_held_text_exclusion'});continue
  assert r['recording_group'] in allowed and r['sample_frequency']==250 and r['response_tail_seconds']==0
  reason=overlap_reason(r['exact_text'],index)
  if reason:removed.append({'span_id':r['span_id'],'reason':'public_development_'+reason});continue
  a=r['meg_start_sample'];b=r['meg_end_sample']+125
  if b>allowed[r['recording_group']]['recording_samples']:removed.append({'span_id':r['span_id'],'reason':'tail_outside_recording'});continue
  if not 271<=b-a<=2399:removed.append({'span_id':r['span_id'],'reason':'outside_native_duration_support'});continue
  assert r['span_id'] not in seen;seen.add(r['span_id'])
  rows.append({'span_id':r['span_id'],'split':'training','group':r['recording_group'],'h5':r['canonical_recording_path'],'canonical_recording_id':r['canonical_recording_id'],'start_sample':a,'end_sample':b,'speech_end_sample':r['meg_end_sample'],'response_tail_samples':125,'sample_frequency':250,'exact_text':r['exact_text'],'word_count':r['word_count'],'parent_sentence_id':r['parent_sentence_id'],'source_event_path':r['source_event_path'],'source_event_sha256':r['source_event_sha256'],'original_event_rows':r['original_event_rows'],'original_word_indices':r['original_word_indices'],'source_response_tail_samples':0})
 width=Fraction(125,2);target=histogram([r['end_sample']-r['start_sample'] for r in native['rows']],width);available=histogram([r['end_sample']-r['start_sample'] for r in rows],width);q=common_quotas(target,available,n)
 by=defaultdict(list)
 for r in rows:by[(2*(r['end_sample']-r['start_sample'])-1)//125].append(r)
 waves=[[],[],[]]
 for k,count in sorted(q.items()):
  ranked=sorted(by[k],key=lambda r:hashlib.sha256(('scaling-cohort82|'+r['span_id']).encode()).digest())
  for wave in range(3):waves[wave].extend(ranked[wave*count:(wave+1)*count])
 rng=random.Random(82)
 for wave in waves:rng.shuffle(wave)
 summaries={};cohort=[];previous=set()
 for scale,wave in enumerate(waves,1):
  cohort.extend(wave);assert len(cohort)==n*scale;ids={r['span_id'] for r in cohort};assert len(ids)==len(cohort) and previous<=ids;previous=ids
  h=histogram([r['end_sample']-r['start_sample'] for r in cohort],width);assert all(h[k]==scale*v for k,v in q.items())
  path=out/f'train_{n*scale}.jsonl.gz'
  payload=''.join(json.dumps({**r,'cohort_row':i},ensure_ascii=False,sort_keys=True)+'\n' for i,r in enumerate(cohort));path.write_bytes(gzip.compress(payload.encode(),mtime=0))
  s=interval_stats(cohort);s.update(file=path.name,sha256=sha(path),unique_texts=len({norm(r['exact_text']) for r in cohort}),prefix_of_larger_cohort=True,quarter_second_histogram={str(k):h[k] for k in sorted(q)});assert s['recordings']==104;summaries[str(n*scale)]=s
 tv=sum(abs(q[k]-target.get(k,0)) for k in q)/(2*n)
 result={'status':'FRESH_NESTED_COHORT_MANIFESTS_PREPARED_NOT_MODEL_READY','user_authorized':'Fresh training series sampled from existing66k, common duration profile,0.5s response tail, existing278development and protected recording roles unchanged; train only after varsity winner and data gates.','cohort_seed':82,'training_initialization_seed_is_distinct_from_cohort_seed':True,'scale_rows':[n,2*n,3*n],'eligible_training_candidates':len(rows),'raw_training_candidates':raw,'source_response_tail_seconds':0,'new_response_tail_seconds':.5,'sample_clock':'Original sealed word-onset/end ceil sample convention, half-open; append125samples without changing any text.','profile':{'bin_width_seconds':.25,'interval':'(lower,upper]','common_at_all_three_scales_exactly':True,'native_reference_TV_distance':tv,'definition':'Half summed absolute bin-share differences; mass redistributed relative to original native training durations.','construction':'Per-bin common base capacity=floor(eligible_count/3); cap native111k counts and redistribute missing mass proportionally across target-supported bins with spare capacity; integer deterministic ties.','common_base_counts':{str(k):v for k,v in sorted(q.items())}},'cohorts':summaries,'source_hashes':{'sealed_spans':sha(spans),'sealed_recording_assignments':sha(assignments),'canonical_recording_audit':sha(OLD/'canonical_recording_audit.json'),'native_duration_metadata':sha(OLD/'native11k_training_metadata.json'),'known_prior_exclusions_metadata':sha(OLD/'training_pool_metadata.json'),'exposed_development_reference_csv':sha(csvpath),'builder':sha(Path(__file__))},'public_development_text_audit':{'references_native':278,'references_native_plus_public_spans':len(held),'policy':'Exact normalized / shared8gram for>=8words / fivegramJaccard>=.8 for>=8words; fixed exclusion only; no output/metric used.','removals_by_reason':dict(Counter(r['reason'] for r in removed))},'validation':{'rows':278,'signals_sha256':native['existing_validation_signals_sha256'],'membership_changed':False,'new_development_split':False,'public1027_is_different_segmentation_same_recordings':True},'normalization':'Pending exact existing training-only104-recording lineage binding; fixed across scales, no per-development moments.','admission_gates':{'varsity_winner_sealed':False,'released_tokenizers_all_rows_no_truncation':False,'full_protected_native_text_overlap_clearance':False,'recipe_dependent_supervision_and_row_joins':False,'normalizer_exact_lineage_bound':False,'fresh_training_initialization_and_protocol_compute_storage_proofs':False},'model_ready':False,'READY_written':False,'MEG_values_read':False,'protected_contents_opened':False,'new_embeddings':False,'training_launched':False,'limits':['These are candidate manifests; readiness gates must pass before model fitting.','Same104recordings: more word spans and MEG coverage, not new subjects/stories.','Original spoken spans disjoint; appended response tails may overlap within training; complete counts/coverage retained.','Fresh11k training must be rerun with the winning recipe; original varsity11k is a separate recipe-selection reference.','All original corpus sources/manifests and active/stopped runs unchanged.']}
 save(OUT/'cohort_manifest.json',result);save(OUT/'candidate_removals.json',removed)
 print(json.dumps({'status':result['status'],'eligible':len(rows),'profile_TV':tv,'cohorts':{k:{x:v[x] for x in ['rows','recordings','duration_seconds','unique_window_coverage_seconds','within_training_window_overlap_pairs']} for k,v in summaries.items()}},indent=2))
if __name__=='__main__':main()
