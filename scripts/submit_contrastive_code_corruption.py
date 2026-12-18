#!/usr/bin/env python3
"""Transfer only new files and release the CPU registration/preflight job."""
import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/contrastive_code_corruption_20261115'
NEW_FILES = [
    'experiment-plans/contrastive_code_corruption_v1.json',
    'experiment-plans/ncm_vs_t5_capability_matched_v2.json',
    'brainncm/contrastive_code_corruption_runtime.py',
    'brainncm/contrastive_code_corruption_source.py',
    'scripts/train_contrastive_code_corruption.py',
    'scripts/register_contrastive_code_corruption.py',
    'scripts/dispatch_contrastive_code_corruption.py',
    'scripts/submit_contrastive_code_corruption.py',
    'tests/test_contrastive_code_corruption.py',
    'submit-jobs/contrastive_corruption_model.sbatch',
    'submit-jobs/contrastive_corruption_route.sbatch',
    'submit-jobs/contrastive_corruption_preflight.sbatch',
]

REMOTE = r'''
import base64,datetime as dt,fcntl,hashlib,json,shutil,subprocess,sys
from pathlib import Path
root=Path('/data/engs-pnpl/glandau/BrainNCM')
out=root/'campaign-status/contrastive_code_corruption_20261115'
out.mkdir(parents=True,exist_ok=True)
payload=json.load(sys.stdin)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
 temporary=p.with_suffix('.tmp.json')
 temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
 temporary.replace(p)
def run(args):return subprocess.check_output(args,cwd=root,text=True,stderr=subprocess.STDOUT).strip()
with (out/'submission.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if (out/'execution.json').exists():raise FileExistsError('Existing submission must be inspected, never duplicated')
 if any((root/f'experiment-manifests/NCM-{n}.json').exists() for n in range(339,343)):
  raise FileExistsError('Experiment ID already allocated')
 if shutil.disk_usage(root/'artifacts').free < 256*1024**3:raise ValueError('Original256GiB reserve unavailable')
 active={}
 for eid in ['NCM-322','NCM-338']:
  path=root/f'experiment-manifests/{eid}.json'
  m=json.loads(path.read_text())
  for rel,expected in m['sources'].items():
   if sha(root/rel)!=expected:raise ValueError('Active scientific source drift: '+rel)
  active[eid]=sha(path)
 pending=[]
 for rel,record in payload['files'].items():
  path=root/rel
  path.resolve().relative_to(root)
  raw=base64.b64decode(record['base64'])
  if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('Transfer checksum failure')
  if path.exists() and path.read_bytes()!=raw:raise FileExistsError('Refuse changed existing file: '+rel)
  pending.append((path,raw))
 for rel,block in payload['documentation_sections'].items():
  text=(root/rel).read_text()
  heading=block.splitlines()[0]
  if heading in text and block.strip() not in text:raise ValueError('Conflicting existing documentation section')
 for path,raw in pending:
  path.parent.mkdir(parents=True,exist_ok=True)
  if not path.exists():path.write_bytes(raw)
 for rel,block in payload['documentation_sections'].items():
  path=root/rel;text=path.read_text()
  if block.strip() not in text:
   (out/('before_'+Path(rel).name)).write_text(text)
   header,separator,rest=text.partition('\n\n')
   path.write_text(header+separator+block.rstrip()+'\n\n'+rest)
 for rel,record in payload['files'].items():
  if sha(root/rel)!=record['sha256']:raise ValueError('Uploaded source mismatch')
 for eid,expected in active.items():
  if sha(root/f'experiment-manifests/{eid}.json')!=expected:raise ValueError('Active manifest changed')
  for rel,h in json.loads((root/f'experiment-manifests/{eid}.json').read_text())['sources'].items():
   if sha(root/rel)!=h:raise ValueError('Active source changed during transfer')
 scope={'status':'AUTHORIZED_CPU_REGISTRATION_BOOTSTRAP','user_authorization':payload['user_authorization'],
  'at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'expected_experiments':[f'NCM-{n}' for n in range(339,343)],
  'uploaded_sources':{r:v['sha256'] for r,v in payload['files'].items()},'preserved_active_manifests':active,
  'CPU_preflight_before_GPU_submission':True,'scientific_model_updates':0,
  'old_noADA_CC10_unchanged':True,'confirmation_opened':False,'final_test_opened':False}
 save(out/'scope_registration.json',scope)
 command=['sbatch','--clusters=htc','--hold','--parsable','submit-jobs/contrastive_corruption_preflight.sbatch']
 job=int(run(command).split(';')[0])
 detail=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
 if 'JobName=NAD_acc10_preflight' not in detail or 'JobState=PENDING' not in detail or 'RunTime=00:00:00' not in detail:
  raise ValueError('Leave bootstrap held: unexpected identity/runtime')
 if 'gres/gpu' in detail or 'TresPerNode=gpu:' in detail:
  raise ValueError('Leave bootstrap held: expected CPU-only resources')
 execution={'status':'CPU_BOOTSTRAP_HELD_VERIFIED','at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
  'bootstrap_job_id':job,'command':command,'held_resources':detail,
  'scope_registration_sha256':sha(out/'scope_registration.json'),'scientific_GPU_jobs_submitted_by_operator':0}
 save(out/'execution.json',execution)
 run(['scontrol','--clusters=htc','release',str(job)])
 execution.update(status='CPU_BOOTSTRAP_RELEASED',released_resources=run(['scontrol','--clusters=htc','show','job',str(job),'-o']))
 save(out/'execution.json',execution)
 print(json.dumps(execution))
'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {'user_authorization': '2026-11-15: yeah, we should do contrastive ada corrupt codebook, try as well',
               'files': {}, 'documentation_sections': {}}
    for rel in NEW_FILES:
        raw = (ROOT / rel).read_bytes()
        payload['files'][rel] = {'sha256': hashlib.sha256(raw).hexdigest(),
                                 'base64': base64.b64encode(raw).decode()}
    for rel in ['PROJECT_NCM_EXPERIMENT_HARNESS.md', 'EXPERIMENT_REGISTRY.md', 'PRINCIPLED_NCM_TRIALS_MONITOR.md']:
        pieces = (ROOT / rel).read_text().split('\n## ', 2)
        block = '## '+pieces[1]
        if '2026-11-15' not in block and '15 November' not in block:
            raise ValueError('Expected the current scoped registration section')
        payload['documentation_sections'][rel] = block
    (OUT / 'transfer_registration.json').write_text(json.dumps({
        'at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'user_authorization': payload['user_authorization'],
        'files': {r: v['sha256'] for r, v in payload['files'].items()},
        'documentation': list(payload['documentation_sections']),
        'operator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'training_updates': 0, 'confirmation_opened': False, 'final_test_opened': False,
    }, indent=2)+'\n')
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'arc',
                             'python3 -c '+shlex.quote(REMOTE)],
                            input=json.dumps(payload), text=True, capture_output=True, timeout=120)
    (OUT / 'submission_stdout.txt').write_text(result.stdout)
    (OUT / 'submission_stderr.txt').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    value = json.loads(result.stdout)
    (OUT / 'execution.json').write_text(json.dumps(value, indent=2)+'\n')
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
