#!/usr/bin/env python3
"""Consumer-side target lineage audit; public producer blobs are not runtime inputs."""
import datetime,fcntl,hashlib,importlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from register_code_corruption import read,sha,write_new
import load_ahead_queue_20261130 as base
from monitor_epoch30_code_corruption import account,TERMINAL
OUT=ROOT/'campaign-status/load_ahead_cached_targets_20261130'
FILES=['brainncm/cached_semantic_lineage_20261130.py','tests/test_cached_semantic_lineage_20261130.py','scripts/load_ahead_cached_targets_20261130.py','submit-jobs/load_ahead_cached_targets_gpu_20261130.sbatch','submit-jobs/load_ahead_cached_targets_cpu_20261130.sbatch','experiment-plans/load_ahead_cached_targets_20261130.json']

def verify():
 r=read(OUT/'registration.json')
 if sha(base.OUT/'registration.json')!=r['execution_parent_sha256']:raise ValueError('Execution parent drift')
 for name,digest in r['sources'].items():
  if sha(ROOT/name)!=digest:raise ValueError('Cached-target audit source drift '+name)
 m=read(ROOT/'experiment-manifests/NCM-449.json')
 if sha(ROOT/'experiment-manifests/NCM-449.json')!=r['target_reference_manifest_sha256']:raise ValueError('Cached supervision reference drift')
 return r,m

def verify_cached_target_release():
 r,m=verify()
 import prepare_qwen8b_targets_20261130 as prep
 from brainncm.cached_semantic_lineage_20261130 import validate_lineage
 release_path=Path(m['parents']['qwen_release']['path']);target_path=Path(m['parents']['qwen_target_receipt']['path'])
 if sha(release_path)!=m['parents']['qwen_release']['sha256'] or sha(target_path)!=m['parents']['qwen_target_receipt']['sha256']:raise ValueError('Registered supervision producer receipt drift')
 release,targets=read(release_path),read(target_path)
 validate_lineage(release,targets,release_sha256=sha(release_path),repo=prep.REPO,revision=prep.REVISION,official_shards=prep.SHARDS)
 if sha(Path(m['data_root'])/'READY.json')!=m['asset_ready_sha256']:raise ValueError('Registered semantic input asset drift')
 for role,spec in targets['roles'].items():
  if sha(Path(spec['path']))!=spec['sha256']:raise ValueError('Actual cached supervised targets changed '+role)
 if account(r['target_producer_job'])!=('COMPLETED','0:0'):raise ValueError('Original frozen target producer did not complete0:0')
 # Current raw15GB downloads are not an NCM initializer or generation input.
 # Their exact published fingerprints remain bound in the verified producer
 # manifest; the actual production receipts/vectors are rehashed above.
 return release

def install_consumer_audit():
 import prepare_qwen8b_targets_20261130 as prep
 prep.verify_release=verify_cached_target_release

def submit_watch():
 state=read(OUT/'state.json')
 if len(state['watch_jobs'])>=368 or len(read(base.OUT/'state.json')['watch_jobs'])>=368:raise ValueError('Watcher budget exhausted')
 cmd=['sbatch','-M','htc','--hold','--parsable','--mem=4G','--time=01:00:00','--job-name=PNT_load_ahead_cached_targets','--export=ALL,LOAD_AHEAD_CACHED_ACTION=watch','submit-jobs/load_ahead_cached_targets_cpu_20261130.sbatch']
 jid=int(base.run(cmd).split(';')[0]);state['watch_jobs'].append(jid);base.save(OUT/'state.json',state)
 old=read(base.OUT/'state.json');old['watch_jobs'].append(jid);old['consumer_target_audit_amendment']=str(OUT/'registration.json');base.save(base.OUT/'state.json',old)
 base.run(['scontrol','-M','htc','release',str(jid)]);return jid

def register():
 OUT.mkdir(exist_ok=True)
 if (OUT/'registration.json').exists():raise FileExistsError('Preserve consumer audit registration')
 base.verify_registration();sr=read(ROOT/'campaign-status/qwen8b_11k_20261130/state.json');producers=[j['job_id'] for j in sr['jobs'] if j['kind']=='embed']
 if not producers or account(producers[-1])!=('COMPLETED','0:0'):raise ValueError('Original target production did not succeed')
 r={'status':'REGISTERED_FROZEN_TARGET_CONSUMER_AUDIT','utc':base.now(),'authorization':'User asks overlapping next experiments and removing avoidable loading downtime. NCM never loads frozenQwen8B after target production; replace repeated unused15GB download reads with the complete registered producer-receipt and actual input-target chain. No model/data/objective/gate/initialization changes.','execution_parent_sha256':sha(base.OUT/'registration.json'),'sources':{p:sha(ROOT/p) for p in FILES},'target_reference_manifest_sha256':sha(ROOT/'experiment-manifests/NCM-449.json'),'target_producer_job':producers[-1],'audit':'Every consumer rehashes exact original public release manifest, frozen-target production receipt, registered READY and actual train/development target vector files. Original original.verify/verify_stage retain complete MEG/canonical-window/normalization/local-fitted-ancestor and actual XSum generator/VQ checks. Producer receipts bind exact official public Qwen revision andshard fingerprints from successful completed source production; unused downloaded producer blobs cannot change the already-produced supervision. Production/download/embed workers retain their original raw-weight checking; only NCM consumers/controller use this amendment.','raw_Qwen_weights_used_by_NCM_runtime':False,'target_vectors_or_text_used_as_generation_inputs':False,'protected_opened':False}
 write_new(OUT/'registration.json',r);adopt()

def adopt():
 verify();verify_cached_target_release()
 if (OUT/'state.json').exists() and read(OUT/'state.json').get('watch_jobs'):
  print('ALREADY_ADOPTED',flush=True);return
 old=read(base.OUT/'state.json');latest=old['watch_jobs'][-1]
 if account(latest)[0] not in TERMINAL:
  detail=base.run(['scontrol','-M','htc','show','job',str(latest),'-o'])
  if 'JobName=PNT_load_ahead_queue' not in detail or 'gres/gpu' in detail:raise ValueError('Only the CPU dispatcher can be adopted')
  # Stop only the CPU dispatcher, then inspect its now-stable commit ledger.
  base.run(['scancel','-M','htc','--signal=STOP','--full',str(latest)]);time.sleep(1)
  probe="from pathlib import Path;import os,json;states=[]\nfor p in Path('/proc').glob('[0-9]*'):\n try:\n  if p.stat().st_uid!=os.getuid():continue\n  cmd=(p/'cmdline').read_bytes()\n  if b'scripts/load_ahead_queue_20261130.py\\x00watch' not in cmd:continue\n  lines=dict(x.split(':',1) for x in (p/'status').read_text().splitlines() if ':' in x);state=lines['State'].strip();pending=int(lines['SigPnd'].strip(),16)|int(lines['ShdPnd'].strip(),16);states.append({'pid':p.name,'state':state,'stopped':state.startswith('T') or (state.startswith('D') and bool(pending & (1<<18)))})\n except OSError:pass\nprint(json.dumps(states))"
  producer=read(base.OUT/'cache_submission.json')['job_id']
  stopped=json.loads(base.run(['srun','-M','htc','--jobid='+str(producer),'--overlap','--ntasks=1','--cpus-per-task=1','/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python','-c',probe]))
  if len(stopped)!=1 or not stopped[0]['stopped']:
   base.run(['scancel','-M','htc','--signal=CONT','--full',str(latest)]);raise ValueError('CPU pause not proved; dispatcher resumed')
  ledger=read(ROOT/'campaign-status/qwen8b_11k_20261130/state.json')
  if ledger['status']=='SUBMISSION_IN_PROGRESS':
   base.run(['scancel','-M','htc','--signal=CONT','--full',str(latest)]);print('WAIT_FOR_COMMITTED_SUBMISSION_DISPATCHER_RESUMED',flush=True);return
  write_new(OUT/'adopted_cpu_dispatcher.json',{'job_id':latest,'held_cpu_detail':detail,'CPU_pause_proved':stopped,'stable_qwen_status':ledger['status'],'last_jobs':ledger['jobs'][-2:],'reason':'Remove redundant unused public embedding-weight rereads; no GPU job interrupted'})
  base.run(['scancel','-M','htc','--signal=KILL','--full',str(latest)])
 with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);base.save(OUT/'state.json',{'status':'ACTIVE','watch_jobs':[],'events':[]});jid=submit_watch()
 print(json.dumps({'status':'REGISTERED','watch_job':jid,'adopted_cpu_watch':latest,'original_target_producer':read(OUT/'registration.json')['target_producer_job']}),flush=True)

def watch():
 verify();base.verify_registration();install_consumer_audit();original_install=base.install
 def install(lane):
  mod=original_install(lane);original_run=mod.run
  def run(args):
   if args and args[0]=='sbatch' and args[-1]=='submit-jobs/load_ahead_gpu_20261130.sbatch':
    args[-1]='submit-jobs/load_ahead_cached_targets_gpu_20261130.sbatch'
   return original_run(args)
  mod.run=run;return mod
 base.install=install;base.submit_watch=submit_watch;base.watch()

def worker():
 verify();install_consumer_audit()
 import run_load_ahead_20261130
 run_load_ahead_20261130.main()
if __name__=='__main__':{'register':register,'watch':watch,'train':worker,'adopt':adopt}[sys.argv[1]]()
