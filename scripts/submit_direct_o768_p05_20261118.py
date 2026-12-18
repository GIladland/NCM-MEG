#!/usr/bin/env python3
"""Transfer only additive files, then submit one held CPU audit/registration root."""
from pathlib import Path
import json,hashlib,shlex,subprocess,datetime
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/direct_o768_p05_20261118'
FILES=['experiment-plans/direct_o768_p05_20261118_v1.json','brainncm/direct_o768_p05_runtime.py','scripts/train_direct_o768_p05_20261118.py','scripts/register_direct_o768_p05_20261118.py','scripts/dispatch_direct_o768_p05_20261118.py','scripts/submit_direct_o768_p05_20261118.py','tests/test_direct_o768_p05_20261118.py','submit-jobs/direct_o768_p05_model_20261118.sbatch','submit-jobs/direct_o768_p05_route_20261118.sbatch','submit-jobs/direct_o768_p05_preflight_20261118.sbatch']
REMOTE=r'''
import pathlib,json,sys,hashlib,subprocess,datetime
r=pathlib.Path('/data/engs-pnpl/glandau/BrainNCM');d=json.load(sys.stdin);out=r/'campaign-status/direct_o768_p05_20261118';out.mkdir(parents=True,exist_ok=True)
if (out/'submission.json').exists()or(out/'registration.json').exists():raise FileExistsError('Existing campaign; inspect, do not duplicate')
for rel,record in d['files'].items():
 p=r/rel
 if not p.resolve().is_relative_to(r):raise ValueError('Escaped source root')
 if hashlib.sha256(record['text'].encode()).hexdigest()!=record['sha256']:raise ValueError('Transfer checksum')
 if p.exists()and hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:raise FileExistsError('Refuse overwrite '+rel)
for rel,record in d['files'].items():
 p=r/rel;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  with p.open('x')as f:f.write(record['text'])
 if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Written bytes differ')
reg={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'user_authorization':d['user_authorization'],'sources':{rel:record['sha256']for rel,record in d['files'].items()},'existing_files_overwritten':False,'optimizer_updates':0,'final_test_opened':False}
with(out/'transfer_registration.json').open('x')as f:json.dump(reg,f,indent=2);f.write('\n')
cmd=['sbatch','--clusters=htc','--hold','--parsable','--job-name=NAD_p05_pair_preflight','submit-jobs/direct_o768_p05_preflight_20261118.sbatch'];jid=int(subprocess.check_output(cmd,cwd=r,text=True).strip().split(';')[0])
detail=subprocess.check_output(['scontrol','--clusters=htc','show','job',str(jid),'-o'],text=True)
fields=dict(x.split('=',1)for x in detail.split()if'='in x)
if fields.get('JobState')!='PENDING'or fields.get('RunTime')!='00:00:00'or fields.get('Command')!=str(r/cmd[-1])or fields.get('WorkDir')!=str(r)or'gres/gpu'in detail or'TresPerNode=gpu:'in detail:raise ValueError('Leave preflight held; wrong job identity '+detail)
receipt={'status':'HELD_CPU_PREFLIGHT_REGISTERED_BEFORE_RELEASE','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preflight_job_id':jid,'command':cmd,'detail':detail,'transfer_registration':reg,'scientific_GPU_jobs_submitted_yet':False,'full_fitting_started':False,'final_test_opened':False}
with(out/'submission.json').open('x')as f:json.dump(receipt,f,indent=2);f.write('\n')
subprocess.check_call(['scontrol','--clusters=htc','release',str(jid)])
receipt['status']='CPU_PREFLIGHT_RELEASED; GPU stages only after registration/guards/gates and global admission'
(out/'release.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
'''
def main():
 if (OUT/'submission_remote.json').exists():raise FileExistsError('Inspect existing submission before retry')
 data={'user_authorization':'2026-11-18 user requests5percent corruption and DIRECT versus O768 comparison. Current p10 finish/stop remains a separate pending clarification.','files':{p:{'text':(ROOT/p).read_text(),'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest()}for p in FILES}}
 (OUT/'transfer_scope.json').write_text(json.dumps({'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sources':{p:r['sha256']for p,r in data['files'].items()},'files_are_additive':True,'protected_opened':False},indent=2)+'\n')
 v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','arc','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(data),text=True,capture_output=True,timeout=100)
 (OUT/'submission_stderr.txt').write_text(v.stderr)
 if v.returncode:raise RuntimeError(v.stderr or v.stdout)
 x=json.loads(v.stdout);(OUT/'submission_remote.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({'status':x['status'],'preflight_job_id':x['preflight_job_id'],'current_p10_untouched':True},indent=2))
if __name__=='__main__':main()
