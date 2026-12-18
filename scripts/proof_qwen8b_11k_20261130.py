#!/usr/bin/env python3
"""Actual GPU training32 proof; cached/uncached parity and resident exact resume."""
import copy,gc,hashlib,inspect,json,os,random,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
from register_code_corruption import read,sha,write_new
from qwen8b_11k_campaign_20261130 import OUT,FAMILY,verify_registration,now
class NullRun:
 def __init__(self):self.summary={}
 def define_metric(self,*a,**k):pass
 def log(self,*a,**k):pass
 def finish(self):pass

def main():
 reg=verify_registration()
 if (OUT/'proof.json').exists():raise FileExistsError('Preserve completed proof')
 import numpy as np,torch
 import train_principled as base
 from train_capacity import set_seed
 from train_dataset_indicator import contrastive
 from brainncm.qwen8b_11k_runtime_20261130 import Models,prepare_training
 from brainncm.qwen8b_11k_metrics_20261130 import score_outputs,legacy_gate_pass,telemetry_row
 from brainncm.qwen8b_11k_source_20261130 import transformed_main
 from brainncm.future_o768_equal_12_20261125 import Models as Reference
 from brainncm.equal12_ctc_fast_20261128 import warm_rows
 from brainncm.equal12_resident_execution_20261129 import ResidentObjects
 from brainncm.equal12_validation_objective_20261125 import calculate
 from brainncm.loss_dynamics_v2 import define_run_metrics,epoch_loss_dynamics_row,sampled_loss_dynamics_row
 from brainncm.principled_runtime import evaluation,tensor_hash
 if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('ActualGPU proof required')
 torch.set_num_threads(4);device=torch.device('cuda');parent=read(ROOT/'experiment-manifests/NCM-408.json');from prepare_qwen8b_targets_20261130 import ASSET
 parent['data_root']=str(ASSET);parent['asset_ready_sha256']=sha(ASSET/'READY.json');asset=ASSET;ids=np.load(asset/'capacity32_indices.npy').astype(int);data=base.Rows(asset/'train',ids);vocab=read(asset/'vocabulary.json')['words']
 data.reader.limit=0;before_rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
 start=time.monotonic();cold=[data[i] for i in range(32)];cold_seconds=time.monotonic()-start
 cache=warm_rows(data,budget_bytes=20*1024**3);start=time.monotonic();warm=[data[i] for i in range(32)];warm_seconds=time.monotonic()-start
 for a,b in zip(cold,warm):
  if not all(torch.equal(x,y) if torch.is_tensor(x) else x==y for x,y in zip(a,b)):raise ValueError('Cold/cache item tensors/labels/order/length differ')
 if random.getstate()!=before_rng[0] or not np.array_equal(np.random.get_state()[1],before_rng[1][1]) or np.random.get_state()[2:]!=before_rng[1][2:] or not torch.equal(torch.get_rng_state(),before_rng[2]):raise ValueError('Raw cache changed RNG')
 if warm_seconds>=cold_seconds:raise ValueError('Measured32-row cache benefit absent')
 model=Models(FAMILY,82,ROOT,vocab,device);initial={k:copy.deepcopy(getattr(model,k).state_dict()) for k in ['encoder','bridge','decoder']};initial_hash={k:tensor_hash(getattr(model,k)) for k in initial};vqhash=tensor_hash(model.vq)
 if model.initial_encoder_sha256!=read(asset/'fresh_encoder_seed82.json')['encoder_sha256']:raise ValueError('Fresh released encoder differs')
 with evaluation(model.modules),torch.no_grad():
  ss,aa,_,ll=base.collate(cold[:2]);pred=model.predict(ss,ll);prefix,mask=model.bridge(pred)
  if prefix.shape!=(2,512,384) or (~mask).sum(1).tolist()!=[24,24] or not torch.equal(prefix[:,24:],torch.zeros_like(prefix[:,24:])):raise ValueError('12+12 prefix shape/mask/padding failed')
  if model.bridge.semantic.prefix_tokens!=12 or model.bridge.side[-1].out_features!=12*384:raise ValueError('Semantic token count changed')
 del pred,prefix,mask
 def cpu(v):
  if torch.is_tensor(v):return v.cpu()
  if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
  if isinstance(v,list):return [cpu(x) for x in v]
  if isinstance(v,tuple):return tuple(cpu(x) for x in v)
  return v
 def equal(a,b):
  if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a.cpu(),b.cpu())
  if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
  if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
  return a==b
 flags=(torch.are_deterministic_algorithms_enabled(),torch.backends.cudnn.deterministic)
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True
 def two_steps(rows):
  for k,s in initial.items():getattr(model,k).load_state_dict(s,strict=True)
  set_seed(20082);optimizer=torch.optim.AdamW([{'params':ps,'lr':1e-5} for ps in model.groups.values()],weight_decay=.01);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:.1+.9*.5*(1+np.cos(np.pi*min(step,5000)/5000)));losses=[]
  for j in range(2):
   for module in model.modules:module.train()
   model.vq.eval();optimizer.zero_grad(set_to_none=True);ss,aa,_,ll=base.collate(rows[j*8:(j+1)*8]);teacher=model.labels(data.sentences[j*8:(j+1)*8]);p=model.predict(ss,ll);drop=torch.rand(8,device=device)<.1;logits,_=model.logits(p,teacher,dropout_mask=drop);nll,ns=model.nll(logits,teacher);loss=model.aggregate_nll(nll,ns)+2*contrastive(p[:,:1536],aa.to(device),.07);loss.backward();torch.nn.utils.clip_grad_norm_([p for ps in model.groups.values() for p in ps],1);optimizer.step();scheduler.step();losses.append(float(loss))
  return cpu({'models':{k:copy.deepcopy(getattr(model,k).state_dict()) for k in initial},'optimizer':copy.deepcopy(optimizer.state_dict()),'scheduler':scheduler.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'losses':losses,'python_rng':random.getstate(),'numpy_rng':(np.random.get_state()[0],np.random.get_state()[1].tobytes(),np.random.get_state()[2:])})
 left=two_steps(cold);right=two_steps(warm)
 if not equal(left,right):raise ValueError('Two-step cache/uncached optimizer/loss/RNG parity failed')
 del left,right,model,initial;gc.collect();torch.cuda.empty_cache();torch.use_deterministic_algorithms(flags[0]);torch.backends.cudnn.deterministic=flags[1]
 reference=Reference('O768_EQUAL12_CC05_NOAUX',82,ROOT,vocab,device)
 if initial_hash!={k:tensor_hash(getattr(reference,k)) for k in initial_hash}:raise ValueError('Shared12/12 fresh initial core changed')
 del reference;gc.collect();torch.cuda.empty_cache()
 # Same real production body, isolated training32 fixtures only. The full
 # production verifier is replaced only inside this registered technical file.
 source=transformed_main()
 changes=[("len(val)!=278","len(val)!=32"),("m['phase']!='full'","m['phase']!='technical_training32'"),("full=phase=='full'","full=phase=='technical_training32'"),("probe_indices=np.load(asset/'capacity32_indices.npy')","probe_indices=np.arange(32)"),("state['update']%50==0","state['update']%1==0"),("COMPLETED_FIXED40","COMPLETED_TECHNICAL4")]
 for a,b in changes:
  if source.count(a)!=1:raise ValueError('Technical fixture site drift '+a)
  source=source.replace(a,b)
 ns=dict(inspect.unwrap(calculate).__globals__);exec(compile(inspect.getsource(calculate).replace('278','32'),'<training32-objective>','exec'),ns);calculate32=ns['calculate']
 ns=dict(base.telemetry_row.__globals__);exec(compile(inspect.getsource(base.telemetry_row).replace('278','32'),'<training32-telemetry>','exec'),ns);telemetry32=ns['telemetry_row']
 fake=types.ModuleType('wandb');fake.init=lambda **kw:NullRun();sys.modules['wandb']=fake
 work=OUT/'technical_training32';work.mkdir(exist_ok=False);dest=work/'actual-production';dest.mkdir()
 fixture=copy.deepcopy(parent);fixture.update(experiment_id='TECHNICAL_QWEN11K_EQUAL12',family=FAMILY,phase='technical_training32',updates=4,segment_ends=[2,4],training_rows=32,validation_rows=32,artifact_root=str(dest),cache_signals=True,cache_budget_bytes=20*1024**3,strict_weight=0,profiles=['native'])
 fixture['loss_telemetry']['component_weights']=dict(sorted(fixture['loss_telemetry']['component_weights'].items()));fixture['loss_telemetry']['raw_and_weighted_components']=list(fixture['loss_telemetry']['component_weights'])
 maps=base.maps_for(data);mp=work/'maps.json';write_new(mp,maps);fixture['validation_controls_path']=str(mp);fp=work/'fixture.json';write_new(fp,fixture)
 def rows_factory(folder,indices=None):return base.Rows(asset/'train',ids)
 objects=ResidentObjects(rows_factory,Models)
 def guard(path):
  if Path(path)!=fp or read(path)!=fixture:raise ValueError('Technical fixture drift')
  return fixture
 for end in [2,4]:
  namespace=dict(vars(base));namespace.update(Rows=objects.rows,Models=objects.model,verify=guard,score_outputs=score_outputs,telemetry_row=telemetry32,legacy_gate_pass=legacy_gate_pass,prepare_training=prepare_training,calculate_dev_objective=calculate32,define_loss_dynamics_metrics=define_run_metrics,epoch_loss_dynamics_row=epoch_loss_dynamics_row,sampled_loss_dynamics_row=sampled_loss_dynamics_row)
  sys.argv=['registered-production-technical32','--manifest',str(fp),'--end-update',str(end)];exec(compile(source,'<actualQwen11k12/12-production-body>','exec'),namespace);namespace['main']();del namespace;gc.collect()
 if objects.model_constructs!=1:raise ValueError('Resident model reconstructed')
 checkpoint=torch.load(dest/'resume.pt',map_location='cpu',weights_only=False);result=read(dest/'result.json');model=next(iter(objects.models.values()))
 if not {'optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng','state'}<=set(checkpoint) or checkpoint['state']['update']!=4 or not all(result['gradient_seen'].values()):raise ValueError('Production gradients/full resume failed')
 if checkpoint['scheduler']['last_epoch']!=4 or max(float(v['step']) for v in checkpoint['optimizer']['state'].values())!=4 or checkpoint['state']['epoch']!=1:raise ValueError('Optimizer/scheduler/cursor did not continue across boundary2')
 if not (dest/'model_epoch_001.pt').exists():raise ValueError('Early/odd epoch snapshot missing')
 before={k:tensor_hash(getattr(model,k)) for k in ['encoder','bridge','decoder']}
 for k,s in checkpoint['models'].items():getattr(model,k).load_state_dict(s,strict=True)
 if before!={k:tensor_hash(getattr(model,k)) for k in before} or tensor_hash(model.vq)!=vqhash or any(p.requires_grad for p in model.vq.parameters()):raise ValueError('Model/VQ/reload drift')
 random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng']);torch.set_rng_state(checkpoint['torch_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
 expected=read(dest/'validation278_native_epoch_001.json');held=read(dest/'loss_epoch_001.json')['validation278']['pooled']['absolute_NLL']
 with evaluation(model.modules),torch.no_grad():
  parts=[]
  for i in range(0,32,8):
   ss,_,_,ll=base.collate(warm[i:i+8]);parts.append(model.predict(ss,ll).cpu())
  prediction=torch.cat(parts);mean=prediction.mean(0,keepdim=True);teacher=model.labels(data.sentences)
  def generate(p,force_null=False):return [t for i in range(0,len(p),8) for t in model.generate(p[i:i+8],force_null=force_null,profile='native')]
  matched=generate(prediction);outputs={'matched':matched,**{c:[matched[i] for i in maps[c]] for c in ['circular','shuffled','duration_matched']},'absent':generate(prediction[:1],True)*32,'mean_prediction':generate(mean)*32,'frequency_prior':[read(asset/'frequency_prior.json')['text']]*32}
  if outputs!=expected['outputs']:raise ValueError('Exact all7control generation reload failed')
  for control in ['matched','circular','shuffled','duration_matched','absent','mean_prediction']:
   values=prediction[maps[control]] if control in maps else mean.expand(32,-1) if control=='mean_prediction' else prediction;nlls=[];nums=[]
   for i in range(0,32,8):
    logits,_=model.logits(values[i:i+8].to(device),teacher[i:i+8],force_null=control=='absent');nll,ns=model.nll(logits,teacher[i:i+8]);nlls.append(nll.cpu());nums.append(ns.cpu())
   nll=torch.cat(nlls);ns=torch.cat(nums);actual={'aggregate':float(model.aggregate_nll(nll,ns)),'levels_or_token_row_mean':nll.mean(0).tolist(),'denominator_positions_or_tokens':int(ns.sum())}
   if actual!=held[control]:raise ValueError('All9level/control masked loss reload differs '+control)
 if random.getstate()!=checkpoint['python_rng'] or not np.array_equal(np.random.get_state()[1],checkpoint['numpy_rng'][1]) or np.random.get_state()[2:]!=checkpoint['numpy_rng'][2:] or not torch.equal(torch.get_rng_state(),checkpoint['torch_rng']) or any(not torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),checkpoint['cuda_rng'])):raise ValueError('Eval consumed RNG')
 repeated=np.resize(np.arange(32),278);synth=score_outputs({c:[v[i] for i in repeated] for c,v in outputs.items()},[data.sentences[i] for i in repeated],[data.groups[i] for i in repeated]);row=telemetry_row(synth,1,4)
 if synth['rows']!=278 or any(k.startswith('validation400/') for k in row) or not any(k.startswith('validation278/') for k in row) or not any(k.startswith('validation278_legacy_v1/') for k in row):raise ValueError('278/versioned telemetry binding failed')
 receipt={'status':'PASSED','utc':now(),'registration_sha256':sha(OUT/'registration.json'),'sources':reg['sources'],'transformed_main_sha256':reg['transformed_main_sha256'],'initial_core':initial_hash,'cache':cache,'cold32_seconds':cold_seconds,'warm32_seconds':warm_seconds,'cache_optimizer_loss_RNG_parity_exact':True,'actual_production_updates':4,'isolated_cache_parity_updates':4,'resume_boundaries':[2,4],'resident_model_constructs':objects.model_constructs,'all7control_generation_reload_exact':True,'all9level_control_loss_reload_exact':True,'full_optimizer_scheduler_RNG_cursor_checkpoint':True,'early_odd_model_snapshot_preserved':True,'both_metric_versions_and_truthful278_namespace':True,'gradient_seen':result['gradient_seen'],'GPU':torch.cuda.get_device_name(),'job_id':os.environ['SLURM_JOB_ID'],'timing_scope':'32-row original reads vs lossless RAM cache, not a wholeepoch production speed claim.','weights_promoted':False,'development_opened':False,'protected_opened':False}
 write_new(OUT/'proof.json',receipt);print('QWEN11K_EQUAL12_PROOF_PASSED',flush=True)
if __name__=='__main__':main()
