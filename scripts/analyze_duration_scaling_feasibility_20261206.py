"""Training-only duration availability; protected contents stay closed, no fitting."""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import bisect,csv,gzip,hashlib,html,json,math,os,statistics,sys
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/duration_scaling_feasibility_20261206';HZ=250

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def histogram(values,width=250):
 width=Fraction(width)
 if width<=0 or any(d<=0 or int(d)!=d for d in values):raise ValueError('Positive integer sample durations and positive bin width required')
 return Counter((d*width.denominator-1)//width.numerator for d in values)
def quotas(target,N):
 n=sum(target.values());q={k:N*v//n for k,v in target.items()};remain=N-sum(q.values())
 for k in sorted(target,key=lambda k:(-(N*target[k]%n),k))[:remain]:q[k]+=1
 return q

def capacity(target_values,candidate_values,width):
 target=histogram(target_values,width);candidate=histogram(candidate_values,width);n=sum(target.values())
 missing=[k for k in target if not candidate[k]]
 if missing:return {'target_rows':n,'candidate_rows_in_target_bins':sum(candidate[k] for k in target),'unsupported_target_bins':sorted(missing),'maximum_exact_proportional_rows':0,'maximum_rounded_histogram_rows':0,'reason':'Positive target duration bin has no candidates; no nonzero fully supported exact-proportion sample.'}
 bottleneck=min(target,key=lambda k:Fraction(candidate[k],target[k]));ratio=Fraction(candidate[bottleneck],target[bottleneck]);g=math.gcd(*target.values());primitive={k:v//g for k,v in target.items()};unit=sum(primitive.values());fold=min(candidate[k]//v for k,v in primitive.items());exact=fold*unit
 # Hamilton rounding can be nonmonotone. Search downward from a rigorous floor-quota bound, not binary search.
 upper=min(sum(candidate[k] for k in target),min(((candidate[k]+1)*n-1)//v for k,v in target.items()))
 N=upper
 while N and any(v>candidate[k] for k,v in quotas(target,N).items()):N-=1
 q=quotas(target,N) if N else {k:0 for k in target}
 errors=[q[k]/N-target[k]/n for k in sorted(target)] if N else []
 cdf=[];accum=0.
 for error in errors:accum+=error;cdf.append(accum)
 fidelity={'total_variation_distance':sum(abs(x) for x in errors)/2,'maximum_binned_CDF_gap':max(map(abs,cdf),default=0.),'maximum_bin_share_error':max(map(abs,errors),default=0.)}
 return {'target_rows':n,'candidate_rows_in_target_bins':sum(candidate[k] for k in target),'unsupported_target_bins':[],'maximum_exact_proportional_rows':exact,'exact_proportion_primitive_sample_size':unit,'continuous_capacity_bound':float(ratio*n),'maximum_rounded_histogram_rows':N,'rounding':'Hamilton largest remainders, descending fractional quota then ascending bin; counts differ from exact desired quotas by<1row/bin. Explicit exhaustive downward check handles nonmonotonic apportionment.','maximum_rounded_fidelity':fidelity,'maximum_rounded_quotas':{str(k):v for k,v in sorted(q.items())},'bottleneck_bin':{'lower_seconds':float(bottleneck*width/HZ),'upper_seconds':float((bottleneck+1)*width/HZ),'target_count':target[bottleneck],'candidate_count':candidate[bottleneck]},'histogram_width_seconds':float(width/HZ),'target_counts':{str(k):v for k,v in sorted(target.items())},'candidate_counts':{str(k):candidate[k] for k in sorted(target)}}

def merge_intervals(rows):
 by=defaultdict(list)
 for r in rows:by[r['group']].append((r['start_sample'],r['end_sample']))
 result={};overlap_pairs=0
 for g,ints in by.items():
  merged=[];previous=[]
  for a,b in sorted(ints):
   overlap_pairs+=sum(y>a for x,y in previous);previous=[(x,y) for x,y in previous if y>a];previous.append((a,b))
   if merged and a<merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
   else:merged.append((a,b))
  result[g]=merged
 return result,overlap_pairs

def intersects(row,merged):
 intervals=merged[row['group']];ends=[b for a,b in intervals];j=bisect.bisect_right(ends,row['start_sample'])
 return j<len(intervals) and intervals[j][0]<row['end_sample']

def main():
 native=read(OUT/'native11k_training_metadata.json');pool_meta=read(OUT/'training_pool_metadata.json');audit=read(OUT/'canonical_recording_audit.json')
 assert audit['status']=='PASSED_METADATA_ONLY_TRAINING_ALLOWLIST_AND_PHYSICAL_ALIAS_CHECK' and audit['physical_training_held_overlap']==0
 parent=ROOT/'artifacts/sherlock_shortspans_v1';seal=read(parent/'delivery_seal.json');dataset=read(parent/'dataset_manifest.json');delivery29=read(ROOT/'artifacts/sherlock29k_v1/preparation_delivery.json')
 for rel,key in [('spans.jsonl','spans.jsonl'),('recording_assignments.jsonl','recording_assignments.jsonl'),('duplicate_audit_after.json','duplicate_audit_after.json')]:assert sha(parent/'release'/rel)==seal['release_files'][key]
 assert sha(parent/'dataset_manifest.json')==seal['dataset_manifest_sha256'];assert sha(ROOT/'artifacts/sherlock29k_v1/data/training_spans.jsonl')==delivery29['training_spans_sha256'];assert sha(ROOT/'artifacts/sherlock29k_v1/dataset_manifest.json')==delivery29['dataset_manifest_sha256']
 assert not read(parent/'release/duplicate_audit_after.json')['policy_matches']
 published_ids={json.loads(line)['span_id'] for line in (ROOT/'artifacts/sherlock29k_v1/data/training_spans.jsonl').open()}
 band_ids={r['span_id'] for r in pool_meta['rows'] if 375<=r['end_sample']-r['start_sample']<=625}
 excluded=set(pool_meta['known_prior_held_text_excluded_span_ids']);assert len(excluded)==2 and not published_ids-band_ids and band_ids-published_ids==excluded
 pool=[r for r in pool_meta['rows'] if r['span_id'] not in excluded];assert len(pool)==66811
 records={r['group']:r for r in map(json.loads,(parent/'release/recording_assignments.jsonl').read_text().splitlines()) if r['split']=='training'}
 target_rows=native['rows'];target=[r['end_sample']-r['start_sample'] for r in target_rows];assert len(target)==11092
 cand=[r['end_sample']-r['start_sample'] for r in pool];assert max(cand)<=1500
 # Additional source schema/clock/role guard, without consuming nontraining text/annotations.
 allowed=set(records);seen=set();intervals=defaultdict(list)
 for line in (parent/'release/spans.jsonl').open():
  r=json.loads(line)
  if r['split']!='training':continue
  assert r['recording_group'] in allowed and r['sample_frequency']==250 and r['response_tail_seconds']==0
  assert r['span_id'] not in seen;seen.add(r['span_id']);intervals[r['recording_group']].append((r['meg_start_sample'],r['meg_end_sample']))
 for ints in intervals.values():
  ints.sort();assert all(a[1]<=b[0] for a,b in zip(ints,ints[1:]))
 merged,old_overlap=merge_intervals(target_rows);nonoverlap=[r for r in pool if not intersects(r,merged)];native_keys={(r['group'],r['start_sample'],r['end_sample']) for r in target_rows};exact_members=sum((r['group'],r['start_sample'],r['end_sample']) in native_keys for r in pool)
 # Hypothetical same0.5s response tail. No source row or actual data release is changed.
 tail_rows=[{**r,'end_sample':r['end_sample']+125} for r in pool if r['end_sample']+125<=records[r['group']]['recording_samples']];tail=[r['end_sample']-r['start_sample'] for r in tail_rows];tail_intervals=defaultdict(list)
 for r in tail_rows:tail_intervals[r['group']].append((r['start_sample'],r['end_sample']))
 tail_adjacent_overlap=sum(a[1]>b[0] for ints in tail_intervals.values() for a,b in zip(sorted(ints),sorted(ints)[1:]))
 scenarios={}
 for name,t,c,meaning in [('native_full_as_is',target,cand,'Original full11k histogram versus current zero-tail pool; no duration support above6seconds.'),('native_le6_as_is',[d for d in target if d<=1500],[d for d in cand if min(target)<=d<=1500],'Changed target: only original rows<=6seconds. Candidate values additionally constrained to actual native minimum duration. Not the original11k baseline.'),('native_full_hypothetical_tail',target,tail,'Counterfactual0.5s response tail added to candidate metadata, recording-end overflows rejected. Source release unchanged; support only<=6.5seconds and new within-training overlaps exist.'),('native_le6_5_hypothetical_tail',[d for d in target if d<=1625],[d for d in tail if min(target)<=d<=1625],'Changed target<=6.5seconds under hypothetical tail convention, overlap/eligibility/final clearance unresolved.'),('native_le5_hypothetical_tail',[d for d in target if d<=1250],[d for d in tail if min(target)<=d<=1250],'Changed target<=5seconds, only a sensitivity analysis; baseline and segmentation would have to be rebuilt.'),('nested_base_plus_nonoverlap_current',target,target+[r['end_sample']-r['start_sample'] for r in nonoverlap],'Retain all original11k and add current zero-tail rows not overlapping any baseline window. Candidate mixture has inconsistent response-tail conventions; diagnostic only.')]:
  scenarios[name]={'interpretation':meaning,'capacities':{str(float(w/HZ)):capacity(t,c,w) for w in [Fraction(1),Fraction(25),Fraction(125,2),Fraction(125),Fraction(250)]}}
 htarget=histogram(target);hpool=histogram(cand);htail=histogram(tail)
 hist=[{'lower_seconds':k,'upper_seconds':k+1,'interval':'(lower,upper]','native11k_count':htarget[k],'native11k_percent':100*htarget[k]/len(target),'pool_after_known_exclusions_count':hpool[k],'pool_percent':100*hpool[k]/len(cand),'hypothetical_plus0_5_tail_count':htail[k]} for k in range(10)]
 import numpy as np
 def stats(values):
  x=np.array(values)/250;return {'rows':len(x),'min_seconds':float(x.min()),'median_seconds':float(np.median(x)),'mean_seconds':float(x.mean()),'p90_seconds':float(np.quantile(x,.9)),'p95_seconds':float(np.quantile(x,.95)),'max_seconds':float(x.max())}
 result={'status':'TRAINING_ONLY_DURATION_FEASIBILITY_NOT_MODEL_READY','source_native_metadata_sha256':sha(OUT/'native11k_training_metadata.json'),'source_pool_spans_sha256':seal['release_files']['spans.jsonl'],'native':stats(target),'pool_raw_training_rows':66813,'pool_after_carried_prior_exclusions':66811,'pool':stats(cand),'histogram_1second':hist,'native_above6seconds':sum(d>1500 for d in target),'native_above6seconds_percent':100*sum(d>1500 for d in target)/len(target),'native_above6_5seconds':sum(d>1625 for d in target),'native_response_tail_convention_seconds':.5,'current_pool_response_tail_seconds':0,'hypothetical_tail':{'recording_bound_eligible_rows':len(tail_rows),'recording_bound_rejections':len(pool)-len(tail_rows),'adjacent_within_training_overlap_pairs':tail_adjacent_overlap,'source_or_preprocessing_modified':False},'nested_sampling':{'exact_native_windows_already_in_pool':exact_members,'current_pool_windows_overlapping_any_native_window':len(pool)-len(nonoverlap),'nonoverlap_additional_pool_rows':len(nonoverlap),'native_internal_overlap_pairs':old_overlap,'strict_full_histogram_cannot_expand_past_original_base':True},'scenarios':scenarios,'known_previous_held_text_exclusion_span_ids':sorted(excluded),'recording_guard':audit,'remaining_readiness':['Full protected text-overlap clearance remains pending for the larger population; only two known prior exclusions carried without opening private contents.','The sealed parent clears its published development-span overlap rules, not every new protected/native-text comparison.','Released tokenizer/target compatibility, supervision label lineage, chosen segmentation/response-tail and train-only normalization require future model-ready audit.','Same104training recordings: more spans, not more independent subjects/recordings; overlapping alternatives are not independent examples.'],'no_launch':True,'new_MEG_values_read':False,'protected_contents_opened':False,'new_normalization_or_embeddings':False,'validation_unchanged':{'rows':278,'signals_sha256':native['existing_validation_signals_sha256'],'new_contents_or_statistics_used':False}}
 save(OUT/'report.json',result)
 with (OUT/'duration_histogram.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(hist[0]),lineterminator='\n');w.writeheader();w.writerows(hist)
 print('Native:',result['native']);print('Safe-by-recording pool:',len(pool));print('Nested:',result['nested_sampling']);print('Hypothetical tail:',result['hypothetical_tail'])
 for name,s in scenarios.items():print(name,{w:v['maximum_rounded_histogram_rows'] for w,v in s['capacities'].items()})
if __name__=='__main__':main()
