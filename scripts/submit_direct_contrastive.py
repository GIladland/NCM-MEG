#!/usr/bin/env python3
import base64,datetime as dt,hashlib,json,shlex,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/direct_contrastive_20261115'
SOURCES=['experiment-plans/direct_contrastive_v1.json','brainncm/direct_contrastive_runtime.py','brainncm/direct_contrastive_source.py','scripts/train_direct_contrastive.py','scripts/register_direct_contrastive.py','scripts/dispatch_direct_contrastive.py','scripts/bootstrap_direct_contrastive.py','scripts/submit_direct_contrastive.py','scripts/train_contrastive_profiles_v2.py','scripts/dispatch_contrastive_profiles_v2.py','tests/test_direct_contrastive.py','submit-jobs/direct_contrastive_model.sbatch','submit-jobs/direct_contrastive_route.sbatch','submit-jobs/direct_contrastive_preflight.sbatch','submit-jobs/contrastive_profiles_v2_model.sbatch','submit-jobs/contrastive_profiles_v2_route.sbatch']
REMOTE=r'''
import base64,fcntl,hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/data/engs-pnpl/glandau/BrainNCM');out=root/'campaign-status/direct_contrastive_20261115';out.mkdir(parents=True,exist_ok=True)
v=json.load(sys.stdin)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def run(a):return subprocess.check_output(a,cwd=root,text=True,stderr=subprocess.STDOUT).strip()
with (out/'submission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if (out/'submission.json').exists():raise FileExistsError('Inspect prior submission; do not duplicate')
 if any((root/f'experiment-manifests/NCM-{n}.json').exists() for n in range(343,351)):raise FileExistsError('IDs occupied')
 for eid in ['NCM-322','NCM-338','NCM-342']:
  for rel,h in json.loads((root/f'experiment-manifests/{eid}.json').read_text())['sources'].items():
   if sha(root/rel)!=h:raise ValueError('Active source drift: '+rel)
 for rel,item in v['files'].items():
  p=root/rel;p.resolve().relative_to(root);raw=base64.b64decode(item['base64'])
  if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Transfer mismatch')
  if p.exists() and p.read_bytes()!=raw:raise FileExistsError('Refuse overwrite: '+rel)
 for rel,item in v['files'].items():
  p=root/rel;p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():p.write_bytes(base64.b64decode(item['base64']))
 for rel,block in v['documentation'].items():
  p=root/rel;text=p.read_text();heading=block.splitlines()[0]
  if heading in text and block.strip() not in text:raise ValueError('Conflicting documentation')
  if block.strip() not in text:
   head,sep,rest=text.partition('\n\n');p.write_text(head+sep+block.rstrip()+'\n\n'+rest)
 save(out/'transfer_registration.json',{'user_authorization':v['user_authorization'],'sources':{r:x['sha256'] for r,x in v['files'].items()},'scientific_updates':0,'confirmation_opened':False,'final_test_opened':False})
 command=['sbatch','--clusters=htc','--hold','--parsable','submit-jobs/direct_contrastive_preflight.sbatch'];jid=int(run(command).split(';')[0])
 raw=run(['scontrol','--clusters=htc','show','job',str(jid),'-o'])
 if 'JobState=PENDING' not in raw or 'RunTime=00:00:00' not in raw or 'JobName=NAD_direct_contrastive_preflight' not in raw or 'gres/gpu' in raw:raise ValueError('Leave CPU bootstrap held')
 receipt={'status':'CPU_BOOTSTRAP_HELD_VERIFIED','job_id':jid,'command':command,'held_resources':raw,'scientific_GPU_jobs_submitted_by_operator':0};save(out/'submission.json',receipt)
 run(['scontrol','--clusters=htc','release',str(jid)]);receipt['status']='CPU_BOOTSTRAP_RELEASED';save(out/'submission.json',receipt);print(json.dumps(receipt))
'''
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    payload={'user_authorization':json.loads((ROOT/SOURCES[0]).read_text())['user_authorization'],'files':{},'documentation':{}}
    for rel in SOURCES:
        raw=(ROOT/rel).read_bytes();payload['files'][rel]={'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
    for rel in ['PROJECT_NCM_EXPERIMENT_HARNESS.md','EXPERIMENT_REGISTRY.md','PRINCIPLED_NCM_TRIALS_MONITOR.md']:
        block='## '+(ROOT/rel).read_text().split('\n## ',2)[1]
        if not block.startswith('## 2026-11-15 DIRECT contrastive and resumed coarse12'):raise ValueError('Missing current documentation')
        payload['documentation'][rel]=block
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','arc','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=120)
    (OUT/'submission_stdout.txt').write_text(result.stdout);(OUT/'submission_stderr.txt').write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr or result.stdout)
    value=json.loads(result.stdout);(OUT/'submission.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2))
if __name__=='__main__':main()
