#!/usr/bin/env python3
"""Separate held technical-probe registration; never adopt/clear the old failure."""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm'),
 '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
from register_code_corruption import read,sha,write_new
from brainncm.frozen471_absent_probe_20261203 import budget,original_batch_blocks,FAILED_SECONDS
from brainncm.frozen471_contribution_runtime_20261203 import PARENT_SHA,MODEL_SHA,EPOCH,UPDATE

OUT=ROOT/'campaign-status/frozen471_absent_context_probe_20261203'
MAN=ROOT/'experiment-manifests/frozen471_absent_context_probe_20261203.json'
OLD=ROOT/'campaign-status/frozen471_contributions_20261203'
OLD_MAN=ROOT/'experiment-manifests/frozen471_contributions_20261203.json'
MP=ROOT/'experiment-manifests/NCM-471.json'
CP=ROOT/'artifacts/NCM-471/model_epoch_036.pt'
PLAN='experiment-plans/frozen471_absent_context_probe_20261203.json'
FIXTURE='campaign-status/frozen471_absent_context_probe_20261203/training32_fixture.json'
PLATFORM='campaign-status/frozen471_contributions_20261203/failed_replay_platform_audit/platform_audit_receipt.json'
PLATFORM_SOURCE=Path(PLATFORM).parent/'sources'
GPU_BATCH='submit-jobs/frozen471_absent_probe_gpu_20261203.sbatch'
CPU_BATCH='submit-jobs/frozen471_absent_probe_cpu_20261203.sbatch'
GPU_NAME='PNT_frozen471_absent_context_probe'
CPU_NAME='PNT_frozen471_absent_probe_register'
LOCK=ROOT/'campaign-status/no_ada_20261111/dispatcher.lock'
FILES=[
 'brainncm/frozen471_absent_probe_20261203.py','scripts/frozen471_absent_probe_campaign_20261203.py',
 'scripts/frozen471_absent_context_probe_20261203.py','tests/test_frozen471_absent_probe_20261203.py',
 'tests/test_frozen471_absent_probe_audit_20261203.py',
 PLAN,FIXTURE,GPU_BATCH,CPU_BATCH,PLATFORM,
 str(PLATFORM_SOURCE/'original_e36_requirements.txt'),str(PLATFORM_SOURCE/'original_e36_wandb_metadata.json'),
 'submit-jobs/ordered_equal12_seed83_gpu_20261202.sbatch',
]
OLD_MAN_SHA='bab6b82b6fbf095b985860bebf3b66ff276d2690b9f4a295cf1a5319601fe817'
OLD_REVIEW_SHA='545e7c7f8e6c3e72d2f74473f974d81e71b876c5571fb91e51e0c6a61d92138b'
CP_SHA='b3fbd597221008ee882ea1427d33df2da31f905fd96920897da720a33a198f19'


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');temporary.replace(path)


def run(command):
    return subprocess.run(command,cwd=ROOT,check=True,text=True,capture_output=True,timeout=180).stdout.strip()


def original_batch_constraint():
    text=(ROOT/'submit-jobs/ordered_equal12_seed83_gpu_20261202.sbatch').read_text()
    values=[line.split('=',1)[1].strip().strip('"') for line in text.splitlines() if line.startswith('#SBATCH --constraint=')]
    if len(values)!=1 or '#SBATCH --exclude=htc-g010' not in text or '#SBATCH --gres=gpu:1' not in text:
        raise ValueError('Original generic GPU/platform binding changed')
    return values[0]


def original_environment():
    audit=read(ROOT/PLATFORM);requirements=(ROOT/PLATFORM_SOURCE/'original_e36_requirements.txt').read_text()
    required={'torch':'2.5.1','numpy':'2.2.6','nvidia-cuda-runtime-cu12':'12.4.127','nvidia-cudnn-cu12':'9.1.0.70'}
    actual=dict(line.split('==',1) for line in requirements.splitlines() if '==' in line)
    if any(actual.get(key)!=value for key,value in required.items()):raise ValueError('Original saved package versions changed')
    origin=audit['original_epoch36_binding']
    if (origin['host'],origin['GPU'],origin['epoch'],origin['update'])!=('htc-g011','Quadro RTX 8000',EPOCH,UPDATE):
        raise ValueError('Original execution platform receipt changed')
    return {'source_receipt_sha256':sha(ROOT/PLATFORM),'requirements_sha256':sha(ROOT/PLATFORM_SOURCE/'original_e36_requirements.txt'),
            'packages':required,'actual_torch_build':'2.5.1+cu124','python':'3.10.19','kernel':'5.14.0-427.42.2.arc.el9.x86_64',
            'glibc':'2.34','host':'htc-g011','GPU':'Quadro RTX 8000','UUID':origin['GPU_inventory'][0]['uuid'],
            'driver_capability':'13.0','constraint':original_batch_constraint(),'exclude':'htc-g010','generic_GPU_request':'gpu:1'}


def failed_boundary():
    if sha(OLD_MAN)!=OLD_MAN_SHA or sha(OLD/'root_review.json')!=OLD_REVIEW_SHA:
        raise ValueError('Preserved original failed diagnostic identities changed')
    old=read(OLD_MAN)
    for path,digest in old['sources'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Old registered source must stay immutable: '+path)
    if read(OLD/'state.json')['status']!='BLOCKED':raise ValueError('Original failed ledger must remain BLOCKED')
    raw=run(['sacct','-M','htc','-X','-n','-j','9589750','--format=JobIDRaw,State,ExitCode,ElapsedRaw,NodeList','--parsable2'])
    rows=[line.split('|') for line in raw.splitlines() if line.split('|')[0]=='9589750']
    if len(rows)!=1 or rows[0][1:3]!=['FAILED','1:0'] or int(rows[0][3])!=FAILED_SECONDS:
        raise ValueError('Original failed accounting/budget changed or still active')
    return old,raw


def original_parent_guard():
    """Unchanged released/fitted ancestry + canonical/normalizer audit.

    READY-listed identities are hashed only; no development values are loaded
    into arrays/models. The unused MEG input pack and H5 data are NOT opened.
    Their prior hash-bound complete ancestor audits remain preserved/bound.
    """
    from register_code_corruption import provenance_verify
    import ordered_equal12_seed83_20261202 as original
    parent=provenance_verify(MP);original.verify_stage(parent)
    return parent


def verify_cpu_allocation():
    job=os.environ.get('SLURM_JOB_ID')
    if not job or not job.isdecimal() or os.environ.get('SLURM_JOB_GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'','NoDevFiles','-1'):
        raise ValueError('Registration preflight requires an actual CPU-only Slurm allocation')
    detail=run(['scontrol','-M','htc','show','job',job,'-o'])
    fields=dict(part.split('=',1) for part in detail.split() if '=' in part)
    required={'JobId':job,'JobName':CPU_NAME,'JobState':'RUNNING','QOS':'standard','NumCPUs':'2',
              'MinMemoryNode':'16G','TimeLimit':'01:00:00','WorkDir':str(ROOT),'Command':str(ROOT/CPU_BATCH)}
    request=fields.get('ReqTRES',fields.get('TRES',''))
    if any(fields.get(key)!=value for key,value in required.items()) or 'gres/gpu' in request or fields.get('TresPerNode') not in (None,'(null)','N/A',''):
        raise ValueError('CPU-only registration allocation identity/resources changed')
    return {'job_id':int(job),'detail':detail,'CPU':2,'memory_GiB':16,'wall_seconds':3600,'GPU':0,'QoS':'standard'}


def cpu_preflight():
    """Allocated CPU-only tests precede checkpoint/provenance registration."""
    allocation=verify_cpu_allocation()
    command=[sys.executable,'-m','unittest','discover','-s','tests','-p','test_frozen471_absent_probe*.py','-v']
    started=now();completed=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=600)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'cpu_tests_stdout.txt').open('x') as stream:stream.write(completed.stdout)
    with (OUT/'cpu_tests_stderr.txt').open('x') as stream:stream.write(completed.stderr)
    receipt={'status':'PASSED_CPU_TECHNICAL_GUARD_TESTS' if completed.returncode==0 else 'FAILED_CPU_TECHNICAL_GUARD_TESTS',
             'job_id':os.environ.get('SLURM_JOB_ID'),'start_utc':started,'end_utc':now(),
             'command':command,'returncode':completed.returncode,'GPU_requested':0,
             'allocation':allocation,
             'test_sources':{path:sha(ROOT/path) for path in FILES if path.startswith('tests/')},
             'stdout_sha256':sha(OUT/'cpu_tests_stdout.txt'),'stderr_sha256':sha(OUT/'cpu_tests_stderr.txt'),
             'MEG_arrays_opened':False,'optimizer_updates':0,'generation_calls':0}
    write_new(OUT/'cpu_preflight.json',receipt)
    if completed.returncode:raise ValueError('CPU-only technical tests failed; no registration')
    return receipt


def verify_previous_audits(manifest):
    """Rebind the completed full audit; never open the unused MEG pack array."""
    old=read(OLD_MAN)
    if sha(OLD_MAN)!=OLD_MAN_SHA or sha(OLD/'root_review.json')!=OLD_REVIEW_SHA:
        raise ValueError('Original failed registration/review changed')
    audit_binding=manifest['old_full_ancestor_audit']
    if sha(audit_binding['path'])!=audit_binding['sha256']:
        raise ValueError('Prior full ancestor audit bytes changed')
    audit=read(audit_binding['path'])
    required={'status':'PASSED_ORIGINAL_FULL_PROVENANCE_HEADERS_CACHE_AND_EXACT_CHECKPOINT',
              'manifest_sha256':OLD_MAN_SHA,'root_review_sha256':OLD_REVIEW_SHA,
              'parent_manifest_sha256':PARENT_SHA,'model_state_sha256':MODEL_SHA,
              'VQ_state_sha256':'50fc5680ce0fb3c82764d865243a2e509d8f16dd8c051113b16080b5d763d680',
              'checkpoint_sha256':CP_SHA,'optimizer_updates':0,'protected_opened':False}
    if any(audit.get(key)!=value for key,value in required.items()):
        raise ValueError('Prior full audit did not pass for this exact lineage/model')
    pack=manifest['unused_training_pack_audit']
    if pack!=old['training_pack_audit']:raise ValueError('Prior derivative audit descriptor changed')
    for path,digest in [(pack['READY_path'],pack['READY_sha256']),
                        (pack['registration_path'],pack['registration_sha256']),
                        (pack['source_manifest_path'],pack['source_manifest_sha256'])]:
        if sha(path)!=digest:raise ValueError('Unused derivative producer identity changed')
    ready=read(pack['READY_path']);registration=read(pack['registration_path'])
    parent=read(MP);asset=Path(parent['data_root'])
    checks=[ready['status']=='PASSED_EXACT_TRAINING_INPUT_PACK',ready['job_id']=='9543161',
        ready['registration_sha256']==pack['registration_sha256'],
        ready['source_manifest_sha256']==registration['scientific_manifests']['NCM-435']==pack['source_manifest_sha256'],
        ready['training_signals_sha256']==registration['training_signals_sha256']==sha(asset/'train/signals.json'),
        registration['training_indices_sha256']==sha(asset/'train_indices.npy'),
        ready['original_asset_ready_sha256']==parent['asset_ready_sha256'],
        ready['ordered_original_row_sha256']==registration['expected_original_ordered_signal_sha256']==pack['original_ordered_row_sha256'],
        ready['file_sha256']==pack['sha256'],ready['shape']==[11092,306,2500],ready['dtype']=='float16',
        ready['optimizer_updates']==0,ready['development_or_protected_signals_read'] is False,
        registration['sources']==pack['producer_source_hashes']]
    if not all(checks):raise ValueError('Unused training derivative prior lineage is no longer bound')
    for path,digest in registration['sources'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Prior unused derivative producer source changed: '+path)
    raw=run(['sacct','-M','htc','-X','-n','-j','9543161','--format=JobIDRaw,State,ExitCode','--parsable2'])
    rows=[line.split('|') for line in raw.splitlines() if line.split('|')[0]=='9543161']
    if len(rows)!=1 or rows[0][1:3]!=['COMPLETED','0:0']:
        raise ValueError('Unused derivative producer is not completed successfully')
    return {'status':'PASSED_PRIOR_FULL_ANCESTOR_AND_UNUSED_DERIVATIVE_IDENTITY_RECHECK',
            'full_audit_sha256':audit_binding['sha256'],'unused_pack_READY_sha256':pack['READY_sha256'],
            'VQ_state_sha256':audit['VQ_state_sha256'],
            'unused_pack_registration_sha256':pack['registration_sha256'],
            'unused_signal_payload_opened_or_rehashed':False,'use':'provenance-only; no MEG array input'}


def register():
    if MAN.exists() or (OUT/'registration.json').exists():raise FileExistsError('Preserve existing probe registration')
    preflight=cpu_preflight()
    old,accounting=failed_boundary();environment=original_environment();parent=original_parent_guard()
    if sha(MP)!=PARENT_SHA or sha(CP)!=CP_SHA:raise ValueError('Exact original model bytes changed')
    import numpy as np
    asset=Path(parent['data_root']);indices=np.load(asset/'capacity32_indices.npy').astype(int).tolist()
    all_indices=np.load(asset/'train_indices.npy').astype(int)
    if not np.array_equal(all_indices,np.arange(11092)):raise ValueError('Original global training-row membership changed')
    with np.load(asset/'train/metadata.npz',allow_pickle=False) as data:
        groups=data['group'][indices].astype(str).tolist()
    expected=read(ROOT/FIXTURE)['expected_absent']
    if set(expected)!={'pooled',*groups} or len(set(groups))!=32:raise ValueError('All33 original training32 groups required')
    sources={**old['sources'],**{path:sha(ROOT/path) for path in FILES}}
    fixture_sources={str(OLD/'output/train32_archived_all9_losses_actual.json'):sha(OLD/'output/train32_archived_all9_losses_actual.json'),
                     str(OLD/'output/train32_archived_all9_losses.json'):sha(OLD/'output/train32_archived_all9_losses.json')}
    text_files={str(asset/path):sha(asset/path) for path in ['train/metadata.npz','train_indices.npy','capacity32_indices.npy','vocabulary.json','READY.json','audit.json']}
    descriptor={'schema':'registered_frozen471_training_only_absent_probe_v1','utc':now(),'authorization':read(ROOT/PLAN)['question'],
        'parent_experiment':'NCM-471','parent_manifest_sha256':PARENT_SHA,'epoch':EPOCH,'update':UPDATE,
        'checkpoint':str(CP),'checkpoint_sha256':CP_SHA,'model_state_sha256':MODEL_SHA,
        'old_failed_manifest_sha256':OLD_MAN_SHA,'old_root_review_sha256':OLD_REVIEW_SHA,'old_failed_accounting':accounting,
        'cpu_preflight':{'path':str(OUT/'cpu_preflight.json'),'sha256':sha(OUT/'cpu_preflight.json'),
                         'job_id':preflight['job_id'],'status':preflight['status']},
        'old_ledger_policy':'Preserve BLOCKED; no adoption, reset or retry of old controller.',
        'old_full_ancestor_audit':{'path':str(OLD/'output/worker_audit.json'),'sha256':sha(OLD/'output/worker_audit.json')},
        'unused_training_pack_audit':old['training_pack_audit'],
        'platform':environment,'sources':sources,'fixture':{'path':str(ROOT/FIXTURE),'sha256':sha(ROOT/FIXTURE)},
        'fixture_sources':fixture_sources,'training_metadata_files':text_files,'data_root':str(asset),
        'training32_indices':indices,'training32_groups':groups,'original_label_batch16_blocks':original_batch_blocks(indices),
        'contexts':read(ROOT/PLAN)['contexts'],'primary_gate':read(ROOT/PLAN)['primary_technical_gate'],
        'budget':budget(),'resources':read(ROOT/PLAN)['resources'],
        'outputs':str(OUT/'output'),'optimizer_updates':0,'actually_optimized_parameter_groups':[],
        'generation_calls':0,'MEG_signal_arrays_opened':False,'development_or_protected_values_to_models':False,
        'provenance_only_hashing':'Original guard hashes released-parent and READY-listed identity bytes; no H5/MEG-pack array access. Training metadata/text only is parsed for this probe.',
        'automatic_retry_or_full_replay':False,'requires_root_review_before_GPU':True,
        'expires_utc':old['expires_utc']}
    descriptor['prior_audit_recheck']=verify_previous_audits(descriptor)
    OUT.mkdir(parents=True,exist_ok=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);write_new(MAN,descriptor)
        write_new(OUT/'registration.json',{'status':'REGISTERED_TRAINING_ONLY_ABSENT_PROBE_NOT_SUBMITTED','utc':now(),
            'manifest_sha256':sha(MAN),'sources':sources,'GPU_jobs_submitted':0,'old_state_left_BLOCKED':True})
    print(json.dumps({'status':'REGISTERED_NOT_SUBMITTED','manifest_sha256':sha(MAN)}),flush=True)


def verify(*,review=False,heavy=False):
    manifest=read(MAN);registration=read(OUT/'registration.json')
    if sha(MAN)!=registration['manifest_sha256'] or manifest['sources']!=registration['sources'] or manifest['budget']!=budget():
        raise ValueError('Probe registration/source/combined budget changed')
    if manifest['optimizer_updates'] or manifest['generation_calls'] or manifest['MEG_signal_arrays_opened'] or manifest['development_or_protected_values_to_models']:
        raise ValueError('Probe must remain no-MEG/no-generation/no-optimization training-only')
    if dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(manifest['expires_utc']):raise ValueError('Original bounded execution expired')
    for path,digest in manifest['sources'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Pinned probe or old source changed: '+path)
    if original_environment()!=manifest['platform']:raise ValueError('Original platform evidence changed')
    preflight=manifest['cpu_preflight']
    if sha(preflight['path'])!=preflight['sha256'] or read(preflight['path'])['status']!='PASSED_CPU_TECHNICAL_GUARD_TESTS':
        raise ValueError('Completed CPU preflight identity changed')
    if sha(manifest['fixture']['path'])!=manifest['fixture']['sha256']:raise ValueError('Training-only fixture changed')
    for path,digest in {**manifest['fixture_sources'],**manifest['training_metadata_files']}.items():
        if sha(path)!=digest:raise ValueError('Training fixture/metadata identity changed')
    if read(OLD/'state.json')['status']!='BLOCKED':raise ValueError('Old failed state was altered')
    if verify_previous_audits(manifest)!=manifest['prior_audit_recheck']:
        raise ValueError('Prior full/unused derivative audit recheck changed')
    if review:
        receipt=read(OUT/'root_review.json')
        if receipt.get('status')!='ROOT_REVIEWED_TRAINING_ONLY_ABSENT_CONTEXT_PROBE' or receipt.get('manifest_sha256')!=sha(MAN) or receipt.get('sources')!=manifest['sources']:
            raise ValueError('Exact probe root review required before admission')
    if heavy:
        failed_boundary();original_parent_guard()
        if sha(CP)!=CP_SHA:raise ValueError('Exact checkpoint bytes changed')
    return manifest


def verify_resource_fields(fields,manifest,*,held):
    required={'QOS':'standard','NumCPUs':'4','MinMemoryNode':'48G','TimeLimit':'00:40:00',
              'ReqNodeList':'htc-g011','ExcNodeList':'htc-g010','Features':manifest['platform']['constraint']}
    if held:required.update({'JobState':'PENDING','Reason':'JobHeldUser'})
    if any(fields.get(key)!=value for key,value in required.items()):
        raise ValueError('Original-platform/generic-one-GPU/resource binding failed')
    if fields.get('TresPerNode') not in ('gpu:1','gres/gpu:1','gres:gpu:1'):
        raise ValueError('Original generic one-GPU request spelling required')
    req=dict(part.split('=',1) for part in fields.get('ReqTRES',fields.get('TRES','')).split(',') if '=' in part)
    if req.get('gres/gpu')!='1':raise ValueError('Exactly one requested GPU required')
    return True


def verify_worker_allocation(manifest):
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    submission=read(OUT/'submission.json');job=os.environ.get('SLURM_JOB_ID')
    if job!=str(submission['job_id']) or submission['manifest_sha256']!=sha(MAN):
        raise ValueError('Worker is not the single admitted registered technical probe')
    detail=run(['scontrol','-M','htc','show','job',job,'-o'])
    fields=dict(part.split('=',1) for part in detail.split() if '=' in part)
    verify_resource_fields(fields,manifest,held=False)
    if fields.get('JobState')!='RUNNING' or fields.get('JobName')!=GPU_NAME or fields.get('WorkDir')!=str(ROOT):
        raise ValueError('Actual worker job/stage identity changed')
    inventory=gpu_inventory(ROOT,runner=run)
    if len(inventory)>4 or (job,GPU_NAME) not in inventory:raise ValueError('Actual worker hard-four GPU inventory guard failed')
    return {'job_id':int(job),'job_detail':detail,'manifest_sha256':sha(MAN),
            'project_GPU_requests_including_pending_held':inventory,'single_probe_submission_sha256':sha(OUT/'submission.json')}


def submit():
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    verify(review=True,heavy=True)
    if (OUT/'submission.json').exists() or (OUT/'submission_intent.json').exists():raise FileExistsError('One new technical probe request only')
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);verify(review=True)
        inventory=gpu_inventory(ROOT,runner=run)
        if len(inventory)>=4:print('WAITING_FOR_HARD_FOUR_REQUEST_SLOT',flush=True);return
        write_new(OUT/'submission_intent.json',{'utc':now(),'manifest_sha256':sha(MAN),'root_review_sha256':sha(OUT/'root_review.json')})
        command=['sbatch','-M','htc','--hold','--parsable','--job-name='+GPU_NAME,GPU_BATCH]
        job=int(run(command).split(';')[0]);detail=run(['scontrol','-M','htc','show','job',str(job),'-o']);after=gpu_inventory(ROOT,runner=run)
        fields=dict(part.split('=',1) for part in detail.split() if '=' in part)
        verify_resource_fields(fields,manifest,held=True)
        if len(after)>4 or (str(job),GPU_NAME) not in after:
            raise ValueError('Leave owned probe held: original-platform/resource/four-request proof failed')
        write_new(OUT/'submission.json',{'job_id':job,'utc':now(),'command':command,'held_detail':detail,
            'manifest_sha256':sha(MAN),'project_GPU_requests_including_held':after,'old_ledger_modified':False})
        run(['scontrol','-M','htc','release',str(job)]);print(json.dumps({'job_id':job,'status':'RELEASED_REGISTERED_TRAINING_ONLY_ABSENT_PROBE'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['register','verify','submit'])
    {'register':register,'verify':lambda:verify(heavy=True),'submit':submit}[parser.parse_args().action]()
