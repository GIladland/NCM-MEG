"""Source-bound frozen contender analyses with exact baseline and route invariants."""
import argparse,datetime as dt,fcntl,hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
OUT=ROOT/'campaign-status/new_contenders_full_report_20261211';REG=OUT/'contribution_registration.json';STATE=OUT/'contribution_state.json';LOCK=ROOT/'campaign-status/no_ada_20261111/dispatcher.lock';CPU='submit-jobs/new_contender_contributions_cpu_20261211.sbatch';GPU='submit-jobs/new_contender_contributions_gpu_20261211.sbatch'
FLOOR=34*2**30;RESERVE=512*2**20
CASES=[('11k','NCM-527',35),('22k','NCM-528',22),('33k','NCM-529',41),('44k','NCM-531',34),('Armeni','ARMENI',33)]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp.json');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def run(cmd):
 import subprocess
 return subprocess.check_output(cmd,cwd=ROOT,text=True,stderr=subprocess.STDOUT,timeout=180).strip()
def account(jid):
 a=[x.split('|') for x in run(['sacct','-M','htc','-X','-n','-P','-j',str(jid),'--format=JobIDRaw,State,ExitCode']).splitlines() if x.split('|')[0]==str(jid)]
 return (a[0][1].split()[0].rstrip('+'),a[0][2]) if a else ('UNKNOWN',None)
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
def register():
 if REG.exists():raise FileExistsError('Existing frozen analysis registration preserved')
 OUT.mkdir(exist_ok=True);cases=[]
 for label,eid,epoch in CASES:
  mp=ROOT/'campaign-status/armeni_ncm_deterministic_20261210/pilot_manifest.json' if eid=='ARMENI' else ROOT/'experiment-manifests'/(eid+'.json');m=read(mp);artifact=Path(m['artifact_root']);cp=artifact/f'model_epoch_{epoch:03d}.pt';identity=read(artifact/f'model_epoch_{epoch:03d}.identity.json');panel=artifact/f'validation_{"armeni"}_native_epoch_{epoch:03d}.json' if eid=='ARMENI' else artifact/f'validation1027_native_epoch_{epoch:03d}.json';p=read(panel)
  assert identity['model_state_sha256']==p['model_state_sha256'] and identity['manifest_sha256']==sha(mp) and cp.exists() and m['seed']==84
  supplement={}
  if eid!='ARMENI':
   bp=ROOT/'campaign-status/boilerplate_development_20261211'/f'{label}_result.json';sp=ROOT/'campaign-status/boilerplate_development_20261211/signals.json';supplement={'path':str(bp),'sha256':sha(bp),'signals':str(sp),'signals_sha256':sha(sp)};assert read(bp)['panel']['model_state_sha256']==p['model_state_sha256']
  data_inputs={}
  data=Path(m['release']) if eid=='ARMENI' else Path(m['data_root'])
  for role in ['train','development' if eid=='ARMENI' else 'validation']:
   for name in ['signals.json','metadata.npz']:
    path=data/role/name;data_inputs[str(path)]=sha(path)
  for name in ['vocabulary.json','capacity32_indices.npy']:
   path=Path(m['data_root'])/name;data_inputs[str(path)]=sha(path)
  cases.append({'supplement':supplement,'data_inputs':data_inputs,'key':label,'manifest':str(mp),'manifest_sha256':sha(mp),'checkpoint':str(cp),'checkpoint_sha256':identity['checkpoint_sha256'],'panel':str(panel),'panel_sha256':sha(panel),'model_state_sha256':p['model_state_sha256'],'epoch':epoch,'rows':p['rows'],'routes':{'ADA':[0,12],'temporal':[12,24],'joint':[0,24]} if eid=='ARMENI' else {'ADA':[0,8],'contextual_T5':[8,20],'temporal':[20,36],'joint':[0,36]},'whole_route_controls':[k for k in ['ADA','contextual_T5','temporal'] if not(eid=='ARMENI' and k=='contextual_T5')],'parent_scientific_sources':m['sources']})
 files=['scripts/new_contender_contributions_20261211.py','scripts/run_new_contender_contributions_20261211.py','tests/test_new_contender_contributions_20261211.py',CPU,GPU,'submit-jobs/new_contender_contributions_register_20261211.sbatch','brainncm/o768_hierarchy_20261120.py','brainncm/ncm513_e40_contributions_20261206.py','brainncm/refinement_trace.py','brainncm/hierarchy_checkpoint_binding_20261121.py','brainncm/content_words_relational_v2.py','brainncm/frozen_text_metrics.py','brainncm/deterministic_execution_20261210.py','scripts/frozen491_contribution_campaign_20261204.py']
 save(REG,{'status':'REGISTERED_BEFORE_NEW_CONTENDER_INTERVENTIONS','utc':dt.datetime.now(dt.timezone.utc).isoformat(),'expires_utc':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=72)).isoformat(),'authorization':'UserDec11 requests fullnewcontender lexical/semantic/uplift and conditioning-token contributions in aggregate and for all recovered words','cases':cases,'sources':{p:sha(ROOT/p) for p in files},'interventions':'Whole ADA/contextualT5/temporal route donor swap plus eachroute/joint at each of9refinementlevels. Donors are fixedoriginalwithin-recording shuffled maps. Reference texts/labels never enter generation.','technical_gates':'Training32 same-prefix no-op, originalnative versus scheduled codes/text, checkpointreload and future-cannot-change-past. Complete selecteddevelopment matched/native replay exact before interventions. No tolerance relaxation.','mean_control':'All7finalnative controls preserved. Intermediatelevel trainingmean outputs are unavailable without recomputing trainingmean; never fabricate or use developmentmean. Perlevel trajectories for matched/permutations/null explicitly labelled; originalfinalmean only.','interpretation':'Frozen prefix-sensitivity interventions, not independent brain pathway or additive percent causal attribution. Route interactions and negative/lost/gained outcomes retained. All-recovered-word inventory includes function words and content flag.','GPU_minutes':720,'GPU_memory_GiB':48,'CPU':4,'GPU_cap_including_pending_held':4,'reserve_bytes_per_case':RESERVE,'new_fitting':False,'API_requests':0,'protected_opened':False,'automatic_retry':False})
 save(STATE,{'registration_sha256':sha(REG),'status':'ACTIVE','jobs':[],'callbacks':[],'cells':{c['key']:{'stage':'WAITING_STORAGE','reserved':False} for c in cases},'outstanding_bytes':0})
 print('REGISTERED',sha(REG),flush=True)
def verify():
 r=read(REG)
 if read(STATE)['registration_sha256']!=sha(REG):raise ValueError('Analysis registration changed')
 if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(r['expires_utc']):raise ValueError('Analysis expired')
 for p,h in r['sources'].items():assert sha(ROOT/p)==h,p
 for c in r['cases']:
  assert sha(c['manifest'])==c['manifest_sha256'] and sha(c['panel'])==c['panel_sha256']
  for p,h in {**c['parent_scientific_sources'],**c['data_inputs']}.items():assert sha(ROOT/p)==h,p
  if c['supplement']:assert sha(c['supplement']['path'])==c['supplement']['sha256'] and sha(c['supplement']['signals'])==c['supplement']['signals_sha256']
 return r
def scaling_outstanding():
 b=ROOT/'campaign-status/t5_scaling_55k66k_20261211';total=0
 for n in [55460,66552]:
  p=b/f'scale_{n}/training_state.json'
  if p.exists():total+=read(p).get('outstanding_bytes',0)
 return total
def submit_case(s,case):
 from brainncm.slurm_inventory_20261201 import gpu_inventory
 if len(gpu_inventory(ROOT,runner=run))>=4:return
 key=case['key'];command=['sbatch','-M','htc','--hold','--parsable','--no-requeue','--nice=10000','--job-name=PNT_contender_contrib_'+key,'--export=ALL,CONTENDER_CASE='+key,GPU];jid=int(run(command).split(';')[0]);s['jobs'].append({'job_id':jid,'case':key,'processed':False,'command':command});s['cells'][key].update(stage='SUBMITTED',job_id=jid);save(STATE,s);detail=run(['scontrol','-M','htc','show','job',str(jid),'-o']);f=dict(x.split('=',1) for x in detail.split() if '=' in x);expected={'JobState':'PENDING','Reason':'JobHeldUser','QOS':'standard','NumCPUs':'4','MinMemoryNode':'48G','TimeLimit':'12:00:00','WorkDir':str(ROOT),'TresPerNode':'gpu:l40s:1'}
 if any(f.get(k)!=v for k,v in expected.items()) or len(gpu_inventory(ROOT,runner=run))>4:raise ValueError('New analysisGPU remains held:resource guard failed')
 s['jobs'][-1]['held_detail']=detail;save(STATE,s);run(['scontrol','-M','htc','release',str(jid)])
def tick():
 r=verify()
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
  for j in s['jobs']:
   if j['processed']:continue
   a=account(j['job_id'])
   if a[0] not in TERMINAL:continue
   j.update(processed=True,accounting=list(a));sp=s['cells'][j['case']];result=OUT/'contributions'/j['case']/'result.json'
   sp['stage']='COMPLETED' if a==('COMPLETED','0:0') and result.exists() and read(result)['status']=='COMPLETED_EXACT_FROZEN_ROUTE_LEVEL_ANALYSIS' else 'STOPPED_FAILURE'
  outstanding=0;used={}
  for case in r['cases']:
   d=OUT/'contributions'/case['key'];used[case['key']]=sum(p.stat().st_size for p in d.rglob('*') if p.is_file()) if d.exists() else 0;sp=s['cells'][case['key']]
   if sp['reserved'] and sp['stage'] not in ['COMPLETED','STOPPED_FAILURE']:outstanding+=max(0,RESERVE-used[case['key']])
  free=shutil.disk_usage(ROOT).free;other=scaling_outstanding()
  for case in r['cases']:
   sp=s['cells'][case['key']]
   if sp['stage']=='WAITING_STORAGE' and free>=FLOOR+other+outstanding+RESERVE:sp.update(stage='READY',reserved=True);outstanding+=RESERVE
   if sp['stage']=='READY':submit_case(s,case)
  s.update(utc=dt.datetime.now(dt.timezone.utc).isoformat(),free_bytes=free,outstanding_bytes=outstanding,other_scaling_outstanding=other)
  if all(v['stage'] in ['COMPLETED','STOPPED_FAILURE'] for v in s['cells'].values()):s['status']='TERMINAL'
  save(STATE,s)
def callback(s,parent=None):
 if len(s['callbacks'])>=144:raise ValueError('Bounded72hCPUwatch budget exhausted')
 cmd=['sbatch','-M','htc','--parsable','--job-name=PNT_contender_contrib_watch']
 if parent:cmd+=['--dependency=afterany:'+str(parent)]
 jid=int(run(cmd+[CPU]).split(';')[0]);s['callbacks'].append(jid);save(STATE,s);return jid
def start():
 verify()
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
  if s['callbacks']:raise ValueError('No duplicate analysis controller')
  print('CONTROLLER',callback(s),flush=True)
def watch():
 verify()
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=read(STATE)
  if s['status']!='ACTIVE':return
  callback(s,int(os.environ['SLURM_JOB_ID']))
 end=time.monotonic()+25*60
 while time.monotonic()<end:
  tick()
  if read(STATE)['status']!='ACTIVE':return
  time.sleep(60)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['register','start','watch','tick']);a=p.parse_args();globals()[a.action]()
