"""Explicit capacity completion amendment; optimizer and numeric gates unchanged."""
import hashlib,json,math,os,random
from pathlib import Path
INTERVAL=500

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def gate_scores(panel):
 """Both original lexical versions, with every original capacity control."""
 legacy=panel.get('legacy_core_lexical_v1',panel)
 v2=panel.get('content_v2_f1',panel['strict_f1'])
 controls=set(panel['outputs'])-{'matched'}
 if controls!={'shuffled','circular','duration_matched','absent','mean_prediction','frequency_prior'}:raise ValueError('Incomplete original capacity controls')
 scores={}
 for name,values in [('legacy_v1',legacy['strict_f1']),('content_v2',v2)]:
  if set(values)!=controls|{'matched'}:raise ValueError('Missing control scores')
  if not all(math.isfinite(v) and 0<=v<=1 for v in values.values()):raise ValueError('Invalid lexical scores')
  scores[name]={'matched':values['matched'],'margin':values['matched']-max(values[c] for c in controls),'controls':{c:values[c] for c in sorted(controls)}}
 return scores

def passed(scores,gate):
 return all(s['matched']>=gate['F1_min'] and s['margin']>=gate['margin_min'] for versions in scores.values() for s in versions.values())

def consecutive(records):
 return len(records)>=2 and all(r['passed'] and r['reload_identical'] for r in records[-2:]) and records[-1]['update']-records[-2]['update']==INTERVAL

def compose(source):
 """Auditable additive transformation of either immutable original main."""
 changes=[
  ('    started=time.monotonic();starting_update=state[\'update\']', '''    early_pass=False
    early_checker=None
    if phase in ['capacity4','capacity32']:
        early_checker=make_early_checker(m,identity,out,models,state,checkpoint,fitted,predict,losses,train,labels,maps_for,evaluation)
        if 500<=state['update']<total and state['update']%500==0:
            early_pass=early_checker.check()
            if early_pass:end=state['update']
    started=time.monotonic();starting_update=state['update']'''),
  ("            if state['update']%500==0:checkpoint()", """            if state['update']%500==0:
                checkpoint()
                if early_checker is not None and state['update']<total and early_checker.check():
                    early_pass=True;end=state['update']"""),
  ('    if end==total and not full:', '''    if early_pass:
        result.update(early_capacity_pass=True,capacity_completion_rule='two_consecutive_500_update_generated_passes_v1',
                      original_maximum_updates=total,early_capacity_evidence=early_checker.evidence())
    if (end==total or early_pass) and not full:'''),
  ("    if end==total:save(out/'result.json',result)","    if end==total or early_pass:save(out/'result.json',result)")]
 for old,new in changes:
  if source.count(old)!=1:raise ValueError('Capacity amendment source-site drift '+old)
  source=source.replace(old,new)
 compile(source,'<registered-capacity-early-pass>','exec');return source

class CapacityChecker:
 def __init__(self,m,identity,out,models,state,checkpoint,fitted,predict,losses,train,labels,maps_for,evaluation,registration):
  self.m=m;self.identity=identity;self.out=Path(out);self.models=models;self.state=state;self.checkpoint=checkpoint;self.fitted=fitted;self.predict=predict;self.losses=losses;self.train=train;self.labels=labels;self.maps_for=maps_for;self.evaluation=evaluation;self.registration=Path(registration)
  self.root=self.out/'early_capacity_20261130';self.root.mkdir(exist_ok=True)
  self.records=[]
  for p in sorted(self.root.glob('check_*.json')):
   r=json.loads(p.read_text())
   if r['manifest_sha256']!=identity or r['amendment_sha256']!=sha(self.registration):raise ValueError('Foreign early capacity history')
   if r['update']<=state['update']:self.records.append(r)
 def _losses(self):
  with self.evaluation(self.models.modules):
   p=self.predict(self.train);return self.losses(self.train,p,self.labels,p.mean(0,keepdim=True),self.maps_for(self.train))
 def check(self):
  import numpy as np,torch
  u=self.state['update']
  if u<=0 or u%INTERVAL:raise ValueError('Unregistered check interval')
  if self.records and self.records[-1]['update']==u:return consecutive(self.records)
  if self.records and self.records[-1]['update']>u:raise ValueError('Capacity history ahead of exact resume')
  self.checkpoint();resume=self.out/'resume.pt';snapshot=self.root/f'checkpoint_{u:06d}.pt'
  if snapshot.exists():raise FileExistsError('Preserve existing capacity snapshot')
  os.link(resume,snapshot)
  old=torch.load(snapshot,map_location='cpu',weights_only=False)
  if old['manifest_sha256']!=self.identity or old['state']['update']!=u:raise ValueError('Wrong exact capacity checkpoint')
  if not all(k in old for k in ['optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng']):raise ValueError('Incomplete optimizer/RNG checkpoint')
  try:
   before=self.fitted();loss_before=self._losses()
   for name in old['models']:
    module=getattr(self.models,name)
    if module is None:raise ValueError('Missing checkpoint module '+name)
    module.load_state_dict(old['models'][name],strict=True)
   after=self.fitted();loss_after=self._losses()
   if set(before)!=set(self.m['profiles']) or set(after)!=set(before):raise ValueError('Missing registered profile')
   same=all(before[p]['outputs']==after[p]['outputs'] and before[p].get('candidate_pools')==after[p].get('candidate_pools') and before[p]['model_state_sha256']==after[p]['model_state_sha256'] for p in before) and loss_before==loss_after
   if not same:raise ValueError('All-control generation/nine-level loss checkpoint replay differs')
   scores={p:gate_scores(r) for p,r in after.items()}
   gradients=all(self.state['grad_seen'].values())
   record={'manifest_sha256':self.identity,'amendment_sha256':sha(self.registration),'update':u,'epoch':self.state['epoch'],'profiles':scores,'passed':gradients and passed(scores,self.m['gate']),'gradient_seen':dict(self.state['grad_seen']),'reload_identical':True,'checkpoint':str(snapshot),'checkpoint_sha256':sha(snapshot),'outputs':after,'training_only_eval_losses_all9levels':loss_after,'development_rows_read':0,'protected_opened':False,'optimizer_updates_during_check':0,'RNG_restored':True,'criterion':'Original numeric F1/margin on both versions and all controls; two consecutive checks500updatesapart.'}
   path=self.root/f'check_{u:06d}.json';path.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n');self.records.append(record)
   print('EARLY_CAPACITY_CHECK',u,'PASS' if record['passed'] else 'CONTINUE','CONSECUTIVE',consecutive(self.records),flush=True)
   return consecutive(self.records)
  finally:
   random.setstate(old['python_rng']);np.random.set_state(old['numpy_rng']);torch.set_rng_state(old['torch_rng']);torch.cuda.set_rng_state_all(old['cuda_rng'])
 def evidence(self):
  if not consecutive(self.records):raise ValueError('No consecutive generated capacity passes')
  return {'amendment':str(self.registration),'amendment_sha256':sha(self.registration),'checks':[{'path':str(self.root/f"check_{r['update']:06d}.json"),'sha256':sha(self.root/f"check_{r['update']:06d}.json"),'update':r['update']} for r in self.records[-2:]],'actual_stop_update':self.state['update'],'maximum_budget_unchanged':self.m['updates']}

def validate_evidence(record,m,manifest_sha,registration,hash_check=sha,read=lambda p:json.loads(Path(p).read_text())):
 if record.get('status')!='PASSED' or not record.get('early_capacity_pass') or record.get('manifest_sha256')!=manifest_sha:raise ValueError('Not an exact early capacity completion')
 if m['phase'] not in ['capacity4','capacity32'] or not 0<record['update']<m['updates']:raise ValueError('Not an early fitted-capacity stage')
 e=record['early_capacity_evidence']
 if e['amendment']!=str(registration) or e['amendment_sha256']!=hash_check(registration) or e['actual_stop_update']!=record['update'] or e['maximum_budget_unchanged']!=m['updates']:raise ValueError('Capacity amendment binding mismatch')
 checks=[]
 for spec in e['checks']:
  if hash_check(spec['path'])!=spec['sha256']:raise ValueError('Changed capacity evaluation receipt')
  r=read(spec['path'])
  if r['manifest_sha256']!=manifest_sha or r['amendment_sha256']!=e['amendment_sha256'] or r['update']!=spec['update'] or not r['RNG_restored'] or r['optimizer_updates_during_check'] or r['development_rows_read'] or r['protected_opened']:raise ValueError('Invalid training-only capacity receipt')
  if hash_check(r['checkpoint'])!=r['checkpoint_sha256']:raise ValueError('Changed replayed capacity checkpoint')
  if not r['passed'] or not all(r['gradient_seen'].values()) or not passed(r['profiles'],m['gate']) or set(r['outputs'])!=set(m['profiles']):raise ValueError('Capacity thresholds or profiles not passed')
  if any(gate_scores(r['outputs'][p])!=r['profiles'][p] for p in m['profiles']):raise ValueError('Capacity score operands changed')
  checks.append(r)
 if len(checks)!=2 or not consecutive(checks) or checks[-1]['update']!=record['update']:raise ValueError('Missing two distinct consecutive passes')
 return True
