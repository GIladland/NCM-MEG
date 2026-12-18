"""Frozen native replay, all-nine-level traces, route swaps and all-word evidence."""
import collections,datetime as dt,json,os,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
import new_contender_contributions_20261211 as campaign
OUT=campaign.OUT

def swap(prefix,donor,slices,route):
 if prefix.shape!=donor.shape or tuple(prefix.shape[1:])!=(512,384):raise ValueError('Native512x384prefix required')
 a,b=slices[route];v=prefix.clone();v[:,a:b]=donor[:,a:b]
 if not __import__('torch').equal(v[:,:a],prefix[:,:a]) or not __import__('torch').equal(v[:,b:],prefix[:,b:]):raise ValueError('Route mutated another route or padding')
 return v

def main():
 import gc,numpy as np,torch
 import train_principled as native
 from train_capacity import set_seed,decode_codes
 from brainncm.o768_hierarchy_20261120 import kernel,prefix_schedule
 from brainncm.soft_prefix import generate_with_soft_prefix
 from brainncm.refinement_trace import decode_refinements
 from brainncm.hierarchy_checkpoint_binding_20261121 import load_model_state_exact
 from brainncm.frozen471_execution_repair_runtime_20261203 import constructor_parameter_flags,assert_original_flags_and_no_gradients
 from brainncm.ncm513_e40_contributions_20261206 import direct_metrics
 from brainncm.frozen_text_metrics import words
 from brainncm.content_words_relational_v2 import content_tokens
 from frozen491_contribution_campaign_20261204 import model_hash
 from brainncm.deterministic_execution_20261210 import configure
 r=campaign.verify();key=os.environ['CONTENDER_CASE'];case=next(c for c in r['cases'] if c['key']==key);out=OUT/'contributions'/key;out.mkdir(parents=True,exist_ok=False);started=time.monotonic();device=torch.device('cuda')
 def phase(name,**kwargs):
  campaign.save(out/'progress.json',{'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'phase':name,'elapsed_seconds':time.monotonic()-started,**kwargs});print(name,json.dumps(kwargs),flush=True)
 def finish_failure(error):campaign.save(out/'failure.json',{'error':repr(error),'automatic_retry':False})
 try:
  from brainncm.slurm_inventory_20261201 import gpu_inventory
  assert len(gpu_inventory(ROOT,runner=campaign.run))<=4 and any(j['job_id']==int(os.environ['SLURM_JOB_ID']) and j['case']==key for j in campaign.read(campaign.STATE)['jobs'])
  assert torch.cuda.is_available() and 'L40S' in torch.cuda.get_device_name();torch.set_num_threads(4);torch.set_num_interop_threads(48);configure();set_seed(84)
  m=campaign.read(case['manifest']);p=campaign.read(case['panel']);asset=Path(m['data_root']);assert campaign.sha(case['checkpoint'])==case['checkpoint_sha256']
  if key=='Armeni':
   from brainncm.armeni_equal12_runtime_20261204 import Models
   from brainncm.armeni_ncm_data_20261204 import Rows
   model=Models(m['family'],84,ROOT,campaign.read(asset/'vocabulary.json')['words'],device,native_channels=m['native_channels'],channel_names=m['channel_names'])
   def dataset(role,indices=None):return Rows(Path(m['release'])/('train' if role=='train' else 'development'),indices)
  else:
   from brainncm.t5_scaling_runtime_20261207 import namespace
   model=namespace(1027)['Models'](m['family'],84,ROOT,campaign.read(asset/'vocabulary.json')['words'],device)
   def dataset(role,indices=None):return native.Rows(asset/('train' if role=='train' else 'validation'),indices)
  flags=constructor_parameter_flags(model);checkpoint=torch.load(case['checkpoint'],map_location='cpu',weights_only=False);assert model_hash(checkpoint['models'])==case['model_state_sha256'];load_model_state_exact(model,checkpoint['models']);states=checkpoint['models'];del checkpoint
  for module in model.modules+[model.vq]:module.eval()
  fn,kernel_sha=kernel();levels=(4,6,10,14,20,26,32,40,48);slices=case['routes'];active=max(v[1] for v in slices.values())
  def predict(data):
   chunks=[]
   with torch.no_grad():
    for i in range(0,len(data),8):
     batch=native.collate([data[j] for j in range(i,min(i+8,len(data)))]);chunks.append(model.predict(batch[0],batch[3]).cpu())
   return torch.cat(chunks)
  def close(data):
   if hasattr(data.reader,'close'):data.reader.close()
   else:
    for f in data.reader.files.values():f.close()
    data.reader.files.clear()
  phase('TRAINING32_NATIVE_AND_INTERVENTION_INVARIANTS')
  ids=np.load(asset/'capacity32_indices.npy');probe=dataset('train',ids);prediction=predict(probe)
  with torch.no_grad():
   prefix,mask=model.bridge(prediction[:8].to(device));assert bool((~mask).sum(1).eq(active).all());baseline,logits=fn(model.decoder,prefix_schedule(prefix,prefix),mask);assert torch.equal(baseline,generate_with_soft_prefix(model.decoder,prefix,mask));assert decode_codes(model.tk,baseline)==model.generate(prediction[:8],profile='native')
   for k in range(9):
    same,_=fn(model.decoder,prefix_schedule(prefix,prefix,k),mask);assert torch.equal(same,baseline)
   donor=prefix.roll(1,0);joint=swap(prefix,donor,slices,'joint');assert torch.equal(joint,donor)
   late,_=fn(model.decoder,prefix_schedule(prefix,joint,8),mask);assert torch.equal(late[:,:152],baseline[:,:152])
   for route in slices:swap(prefix,donor,slices,route)
   load_model_state_exact(model,states);assert torch.equal(prediction,predict(probe))
  close(probe);del probe,states;campaign.save(out/'TRAINING32_PROOF.json',{'status':'PASSED','native_scheduled_codes_text_exact':True,'same_prefix_all9_noop_exact':True,'future_cannot_change_past':True,'frozen_checkpoint_reload_predictions_exact':True,'active_prefix_positions':active,'optimizer_updates':0,'teacher_labels_used_in_generation':False})
  phase('REPLAYING_COMPLETE_SELECTED_NATIVE_PANEL',rows=case['rows']);data=dataset('validation');assert data.sentences==p['targets'] and data.groups==p['groups'] and len(data)==case['rows'];prediction=predict(data);close(data);del data
  primary=p
  def analyse(p,prediction,out):
   out.mkdir(exist_ok=False)
   phase('START_PANEL',scope=out.name,panel_rows=p['rows'])
   allprefix=[];allmask=[];baseline_codes=[];level_texts=[[] for _ in levels]
   with torch.no_grad():
    for i in range(0,len(prediction),8):
     prefix,mask=model.bridge(prediction[i:i+8].to(device));codes,_=fn(model.decoder,prefix_schedule(prefix,prefix),mask)
     assert torch.equal(codes,generate_with_soft_prefix(model.decoder,prefix,mask));text=decode_codes(model.tk,codes);assert text==model.generate(prediction[i:i+8],profile='native') and text==p['outputs']['matched'][i:i+8]
     partial=decode_refinements(model.tk,codes);assert partial[-1]==text;allprefix.append(prefix.cpu());allmask.append(mask.cpu());baseline_codes.append(codes.cpu())
     for k,t in enumerate(partial):level_texts[k].extend(t)
   prefixes=torch.cat(allprefix);masks=torch.cat(allmask);codes=torch.cat(baseline_codes);mapping=p['control_maps']['shuffled'];assert sorted(mapping)==list(range(len(prediction))) and all(i!=j and p['groups'][i]==p['groups'][j] for i,j in enumerate(mapping))
   for c in ['shuffled','circular','duration_matched']:assert [p['outputs']['matched'][j] for j in p['control_maps'][c]]==p['outputs'][c]
   campaign.save(out/'BASELINE_REPLAY.json',{'status':'PASSED','all_rows':len(prediction),'matched_archived_native_text_exact':True,'native_scheduled_codes_text_exact':True,'archived_all7_final_controls_preserved':True,'mean_control_intermediate_levels':'UNAVAILABLE_NOT_FABRICATED','model_state_sha256':case['model_state_sha256']});np.savez_compressed(out/'baseline_codes.npz',codes=codes.numpy())
   with torch.no_grad():
    nprefix,nmask=model.bridge(prediction[:1].to(device),force_null=True);nullcodes,_=fn(model.decoder,prefix_schedule(nprefix,nprefix),nmask);nulllevels=decode_refinements(model.tk,nullcodes);assert nulllevels[-1]*len(prediction)==p['outputs']['absent']
   campaign.save(out/'baseline_levels.json',{'absent_outputs':[x*len(prediction) for x in nulllevels],'levels':list(levels),'outputs':level_texts,'targets':p['targets'],'groups':p['groups'],'archived_final_controls':p['outputs'],'model_state_sha256':case['model_state_sha256'],'intermediate_control_policy':r['mean_control']})
   specs=[(route,None) for route in case['whole_route_controls']]+[(route,k) for route in slices for k in range(9)];summaries=[]
   for route,level in specs:
    label=route+('_all_levels' if level is None else f'_level_{level+1:02d}');texts=[];codeparts=[];diagnostics=[];phase('INTERVENTION',route=route,level=level,total=len(specs),completed=len(summaries))
    with torch.no_grad():
     for start in range(0,len(prefixes),8):
      end=min(start+8,len(prefixes));prefix=prefixes[start:end].to(device);mask=masks[start:end].to(device);donor=prefixes[[mapping[i] for i in range(start,end)]].to(device);changed=swap(prefix,donor,slices,route);native_codes,native_logits=fn(model.decoder,prefix_schedule(prefix,prefix),mask);assert torch.equal(native_codes.cpu(),codes[start:end]);other,other_logits=fn(model.decoder,prefix_schedule(prefix,changed,level),mask)
      if level is not None:assert torch.equal(other[:,:sum(levels[:level])],native_codes[:,:sum(levels[:level])])
      direct=direct_metrics(native_logits[level],other_logits[level]) if level is not None else {};texts.extend(decode_codes(model.tk,other));codeparts.append(other.cpu().numpy())
      for j in range(end-start):
       flipped=other[j]!=native_codes[j];diagnostics.append({'row':start+j,'changed_code_fraction':float(flipped.float().mean()),'changed_code_fraction_by_level':[float(x.float().mean()) for x in flipped.split(levels)],**{k:v[j] for k,v in direct.items()}})
    word_effects={};counts={'lost_all_word_tokens':0,'gained_all_word_tokens':0,'lost_content_tokens':0,'gained_content_tokens':0}
    for i,(g,ref) in enumerate(zip(texts,p['targets'])):
     before=collections.Counter(words(p['outputs']['matched'][i]))&collections.Counter(words(ref));after=collections.Counter(words(g))&collections.Counter(words(ref));bc=collections.Counter(content_tokens(p['outputs']['matched'][i]))&collections.Counter(content_tokens(ref));ac=collections.Counter(content_tokens(g))&collections.Counter(content_tokens(ref));lost=before-after;gain=after-before
     counts['lost_all_word_tokens']+=sum(lost.values());counts['gained_all_word_tokens']+=sum(gain.values());counts['lost_content_tokens']+=sum((bc-ac).values());counts['gained_content_tokens']+=sum((ac-bc).values())
     for w in set(before)|set(after):
      v=word_effects.setdefault(w,{'baseline_hits':0,'intervention_hits':0,'lost_hits':0,'gained_hits':0,'lost_rows':[],'gained_rows':[],'content_v2':bool(content_tokens(w))});v['baseline_hits']+=before[w];v['intervention_hits']+=after[w];v['lost_hits']+=lost[w];v['gained_hits']+=gain[w]
      if lost[w]:v['lost_rows'].append(i)
      if gain[w]:v['gained_rows'].append(i)
    campaign.save(out/(label+'.json'),{'route':route,'level':None if level is None else level+1,'outputs':texts,'diagnostics':diagnostics,'word_effects':word_effects,'summary':{'rows_changed_text':sum(x!=y for x,y in zip(texts,p['outputs']['matched'])),'mean_changed_code_fraction':sum(v['changed_code_fraction'] for v in diagnostics)/len(diagnostics),**counts},'reference_inputs_to_generation':False});np.savez_compressed(out/(label+'_codes.npz'),codes=np.concatenate(codeparts));summaries.append(label)
   assert model_hash({k:getattr(model,k).state_dict() for k in ['encoder','bridge','decoder']})==case['model_state_sha256'];assert_original_flags_and_no_gradients(model,flags)
   campaign.save(out/'panel_result.json',{'status':'COMPLETED_EXACT_FROZEN_ROUTE_LEVEL_ANALYSIS','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'case':case,'interventions':summaries,'rows':p['rows'],'all_recovered_words_included':True,'includes_function_words_and_content_flag':True,'kernel_sha256':kernel_sha,'elapsed_seconds':time.monotonic()-started,'original_all7_final_controls':p['outputs'],'model_unchanged':True,'new_fitting':False,'API_requests':0,'protected_opened':False});phase('COMPLETED')
  analyse(primary,prediction,out/'main')
  components=['main'];del prediction
  if case.get('supplement'):
   from brainmosaic_sherlock_chunks import LazySignals
   b=campaign.read(case['supplement']['path']);panel=b['panel'];reader=LazySignals(case['supplement']['signals'],max_cache_gb=1);x=torch.stack([torch.as_tensor(reader[i],dtype=torch.float32) for i in range(len(reader))]);lengths=[r['end_sample']-r['start_sample'] for r in reader.rows]
   with torch.no_grad():prediction=model.predict(x,lengths).cpu()
   close(SimpleNamespace(reader=reader));analyse(panel,prediction,out/'boilerplate');components.append('boilerplate')
  campaign.save(out/'result.json',{'status':'COMPLETED_EXACT_FROZEN_ROUTE_LEVEL_ANALYSIS','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'case':case,'components':components,'elapsed_seconds':time.monotonic()-started,'model_unchanged':True,'new_fitting':False,'API_requests':0,'protected_opened':False})
  phase('ALL_CASE_COMPONENTS_COMPLETED')

 except BaseException as e:finish_failure(e);raise
if __name__=='__main__':main()
