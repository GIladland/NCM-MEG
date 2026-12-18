"""Admission-only deadline amendment: permit both already registered scales."""
import fcntl,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import clean_development1026_bound_campaign_20261211 as parent
BASE=ROOT/'campaign-status/parallel_clean_scaling_admission_20261211';REG=BASE/'registration.json';CPU='submit-jobs/parallel_clean_scaling_admission_20261211.sbatch';ORIGINAL_CPU='submit-jobs/clean_development1026_bound_cpu_20261211.sbatch'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def composed():
 source=parent.composed_source();old="predecessor_ok=N==55750 or (BASE/'scale_55750/training_state.json').exists() and c.read(BASE/'scale_55750/training_state.json')['cells']['scaling_55750_s84']['status']=='COMPLETED_FIXED40'";assert source.count(old)==1;source=source.replace(old,'predecessor_ok=True # Authorized parallel admission; all proof/storage/request gates retained')
 needle="CPU='"+ORIGINAL_CPU+"'";assert source.count(needle)==1;return source.replace(needle,"CPU='"+CPU+"'")
def namespace(check=True):
 parent.runtime.install();ns={'__file__':__file__,'__name__':'parallel_clean_scaling_admission'};exec(compile(composed(),'<parallel-admission-only>', 'exec'),ns)
 if check:
  r=json.loads(REG.read_text());assert r['composed_sha256']==hashlib.sha256(composed().encode()).hexdigest()
  for p,h in r['sources'].items():assert sha(ROOT/p)==h,p
  for n,h in r['core_registrations'].items():assert sha(ROOT/f'campaign-status/boilerplate_train_clean_dev_20261211/binding_v2/scale_{n}/training_registration.json')==h
 return ns

def activate():
 assert not BASE.exists();BASE.mkdir();sources=['scripts/parallel_clean_scaling_admission_20261211.py',CPU];reg={'authorization':'User2026-12-11 requests55k66k today/tomorrow. Parallel admission only; unchanged scientific sources, manifests, budgets, proof checks, floor34GiB and shared4GPU cap. No runningGPU touched.','sources':{p:sha(ROOT/p) for p in sources},'composed_sha256':hashlib.sha256(composed().encode()).hexdigest(),'core_registrations':{str(n):sha(ROOT/f'campaign-status/boilerplate_train_clean_dev_20261211/binding_v2/scale_{n}/training_registration.json') for n in [55750,66842]}};(REG).write_text(json.dumps(reg,indent=2))
 receipts=[]
 for n in [55750,66842]:
  os.environ['T5_NEW_SCALE']=str(n);ns=namespace();ns['install']();c=ns['c'];ns['verify_root']()
  with c.LOCK.open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);s=c.read(ns['STATE']);assert s['status']=='ACTIVE';live=[]
   for jid in s['watch_jobs']:
    if c.account(jid)[0] in c.TERMINAL:continue
    raw=c.run(['scontrol','-M','htc','show','job',str(jid),'-o']);f=dict(x.split('=',1) for x in raw.split() if '=' in x);assert f['JobName']=='PNT_t5_scale_watch' and f['WorkDir']==str(ROOT) and f['Command']==str(ROOT/ORIGINAL_CPU) and f.get('TresPerNode','(null)')=='(null)';live.append(jid)
   if live:c.run(['scancel','-M','htc',*map(str,live)])
   new=c.submit_watch(s);receipts.append({'scale':n,'own_CPU_callbacks_replaced':live,'new_CPU_callback':new,'GPU_jobs_unchanged':s['jobs']})
 (BASE/'activation_receipt.json').write_text(json.dumps(receipts,indent=2));print(json.dumps(receipts),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='activate':activate()
 else:assert sys.argv[1]=='watch';namespace()['watch']()
