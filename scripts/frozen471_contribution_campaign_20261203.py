#!/usr/bin/env python3
"""Register and admit one exact frozen471 diagnostic after source-bound review.

Registration performs CPU-only source/header/checkpoint audits and submits
nothing. A separate root review receipt binds the immutable manifest before
start. One GPU request maximum; CPU successors precede routing under the common
project lock. No other job, scientific source, gate or live controller is changed.
"""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(ROOT/'vendor/ncm'),
               '/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM', '/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts']
from register_code_corruption import read, sha, write_new
from brainncm.frozen471_contribution_runtime_20261203 import (
    EPOCH, UPDATE, ROWS, LEVELS, CONDITIONS, PARENT_SHA, MODEL_SHA, PANEL_SHA, LOSS_SHA,
    intervention_specs, production_evaluation_source, validate_checkpoint, validate_panel,
)
ENTRY = 'frozen471_contributions_20261203'
OUT = ROOT/'campaign-status'/ENTRY
MAN = ROOT/'experiment-manifests'/f'{ENTRY}.json'
MP = ROOT/'experiment-manifests/NCM-471.json'
ART = ROOT/'artifacts/NCM-471'
CP = ART/'model_epoch_036.pt'
PANEL = ART/'validation278_native_epoch_036.json'
LOSS = ART/'loss_epoch_036.json'
LOCK = ROOT/'campaign-status/no_ada_20261111/dispatcher.lock'
GPU_BATCH = 'submit-jobs/frozen471_contributions_gpu_20261203.sbatch'
CPU_BATCH = 'submit-jobs/frozen471_contributions_cpu_20261203.sbatch'
GPU_NAME = 'PNT_frozen471_e36_contributions'
CPU_NAME = 'PNT_frozen471_e36_watch'
FILES = (
    'scripts/frozen471_contribution_campaign_20261203.py', 'scripts/frozen471_contributions_20261203.py',
    'brainncm/frozen471_contribution_runtime_20261203.py',
    'tests/test_frozen471_contributions_20261203.py', GPU_BATCH, CPU_BATCH,
    'brainncm/frozen471_signal_properties_20261203.py', 'tests/test_frozen471_signal_properties_20261203.py',
    'experiment-plans/frozen471_signal_property_statistics_20261203.json',
    'campaign-status/frozen471_signal_property_statistics_20261203/prospective_null_correction_20261203.json',
    'campaign-status/frozen471_signal_property_statistics_20261203/envelope_definition_wording_addendum_20261203.json',
    'scripts/plot_ncm471_e36_contributions_20261203.py', 'tests/test_ncm471_e36_contribution_plots_20261203.py',
    'brainncm/o768_hierarchy_20261120.py', 'brainncm/refinement_trace.py',
    'brainncm/hierarchy_checkpoint_binding_20261121.py', 'scripts/capture_equal12_epoch_weights_20261127.py',
    'brainncm/slurm_inventory_20261201.py',
    'brainncm/generation_diagnostics.py','brainncm/t5_collapse.py','brainncm/strict_content_words.py',
    'brainncm/content_words_relational_v2.py','brainncm/soft_prefix.py',
)
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'OUT_OF_MEMORY', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


def run(command):
    return subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True, timeout=180).stdout.strip()


def account(job):
    raw = run(['sacct', '-M', 'htc', '-X', '-n', '-j', str(job), '--format=JobIDRaw,State,ExitCode', '--parsable2'])
    rows = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(job)]
    if len(rows) != 1:
        return ('ACCOUNTING_PENDING', None)
    return rows[0][1].split()[0].rstrip('+'), rows[0][2]


def parent_guard():
    """Original actual471 provenance, seed, source, stage/proof and gate guards."""
    if sha(MP) != PARENT_SHA:
        raise ValueError('Only original immutable NCM471 manifest permitted')
    import train_ordered_equal12_seed83_20261202 as trainer
    from brainncm.equal12_validation_objective_20261125 import calculate
    if trainer.calculate is not calculate:
        raise ValueError('Actual trainer objective export differs from its registered calculate function')
    manifest = trainer.verify(MP)
    if (manifest['experiment_id'], manifest['phase'], manifest['seed'], manifest['family']) != ('NCM-471', 'full', 83, 'O768_EQUAL12_CC05_NOAUX'):
        raise ValueError('Exact original seed83 ordered12+12 family required')
    return manifest, trainer


def model_hash(states):
    hashes = []
    for name in ('encoder', 'bridge', 'decoder'):
        h = hashlib.sha256()
        for key, value in sorted(states[name].items()):
            h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
        hashes.append(h.hexdigest())
    return hashlib.sha256(':'.join(hashes).encode()).hexdigest()


def training_pack_audit(parent):
    """Audit the lossless cached derivative used by the original actual worker."""
    cache = ROOT/'artifacts/clean11k_training_input_pack_20261130'
    ready = read(cache/'READY.json')
    registration_path = ROOT/'campaign-status/load_ahead_20261130/registration.json'
    registration = read(registration_path)
    asset = Path(parent['data_root'])
    producer_manifest=ROOT/'experiment-manifests/NCM-435.json'
    for path,digest in registration['sources'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Original unfitted cache producer source changed: '+path)
    if (ready['status'] != 'PASSED_EXACT_TRAINING_INPUT_PACK'
            or ready['job_id'] != '9543161'
            or ready['registration_sha256'] != sha(registration_path)
            or ready['source_manifest_sha256'] != registration['scientific_manifests']['NCM-435']
            or sha(producer_manifest) != registration['scientific_manifests']['NCM-435']
            or ready['training_signals_sha256'] != registration['training_signals_sha256']
            or ready['original_asset_ready_sha256'] != parent['asset_ready_sha256']
            or ready['optimizer_updates'] != 0 or ready['development_or_protected_signals_read'] is not False
            or ready['shape'] != [11092,306,2500] or ready['dtype'] != 'float16' or ready['file'] != 'train_float16.npy'
            or sha(asset/'train/signals.json') != registration['training_signals_sha256']
            or sha(asset/'train_indices.npy') != registration['training_indices_sha256']
            or ready['ordered_original_row_sha256'] != registration['expected_original_ordered_signal_sha256']
            or sha(cache/ready['file']) != ready['file_sha256']
            or account(9543161) != ('COMPLETED', '0:0')):
        raise ValueError('Original unfitted training input pack lineage/producer is not verified')
    return {'producer_job_id': 9543161, 'producer_accounting': ['COMPLETED', '0:0'],
            'registration_path': str(registration_path), 'registration_sha256': sha(registration_path),
            'READY_path': str(cache/'READY.json'), 'READY_sha256': sha(cache/'READY.json'),
            'path': str(cache/ready['file']), 'sha256': ready['file_sha256'],
            'source_manifest_path':str(producer_manifest),'source_manifest_sha256':sha(producer_manifest),
            'producer_source_hashes':registration['sources'],
            'original_ordered_row_sha256': ready['ordered_original_row_sha256'],
            'diagnostic_use': 'Cold original rows only; cached derivative audited because original fitted worker used it.'}


def header_audit(parent):
    """Allowed train/development H5 metadata only; never read a dataset value."""
    import h5py
    import numpy as np
    import inspect
    from brainmosaic_sherlock_chunks import LazySignals
    asset = Path(parent['data_root'])
    train, val = read(asset/'train/signals.json'), read(asset/'validation/signals.json')
    if (train['channel_means'], train['channel_stds']) != (val['channel_means'], val['channel_stds']):
        raise ValueError('Development normalization is not identical training-only normalization')
    if len(train['rows']) != 11092 or len(val['rows']) != ROWS:
        raise ValueError('Original allowed training/development cohorts changed')
    def metadata(value):
        if isinstance(value, bytes): return value.decode('utf-8', errors='backslashreplace')
        if isinstance(value, np.ndarray): return [metadata(item) for item in value.tolist()] if value.ndim else metadata(value.item())
        if isinstance(value, np.generic): return metadata(value.item())
        if isinstance(value, (str, int, float, bool)) or value is None: return value
        return repr(value)
    permitted = {}
    for role, manifest in [('train', train), ('validation', val)]:
        for row in manifest['rows']:
            if row.get('domain') == 'moth': raise ValueError('Frozen471 has no MOTH input route')
            permitted.setdefault(row['h5'], set()).add(role)
    files = []
    for path, roles in sorted(permitted.items()):
        p = Path(path); stat = p.stat()
        with h5py.File(p, 'r') as handle:
            data = handle['data']
            if data.ndim != 2 or data.shape[0] != 306:
                raise ValueError('Original306-channel H5 data header changed')
            files.append({'path': str(p), 'realpath': str(p.resolve()), 'roles': sorted(roles),
                'stat': {'device': stat.st_dev, 'inode': stat.st_ino, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns},
                'keys': sorted(handle.keys()), 'file_attributes': {k: metadata(v) for k,v in handle.attrs.items()},
                'data': {'shape': list(data.shape), 'dtype': str(data.dtype), 'chunks': list(data.chunks) if data.chunks else None,
                         'attributes': {k: metadata(v) for k,v in data.attrs.items()}}})
    loader = Path(inspect.getsourcefile(LazySignals))
    return {'status': 'PASSED_ALLOWED_H5_HEADERS_AND_LOADER_IDENTITY', 'files': files,
            'loader': {'path': str(loader), 'sha256': sha(loader)},
            'sample_rate_hz': 250, 'sample_rate_source': 'Original train_principled.Rows duration/sample contract and registered native source rows; no inferred spectral resampling.',
            'preprocessing': {'channels': 306, 'padded_samples': int(val.get('padded_samples', 2500)),
                              'normalization': 'Original training-only per-channel mean/std, same values in both role manifests',
                              'clip': [-10, 10], 'storage_dtype_before_model': 'float16', 'model_input_dtype': 'float32',
                              'right_padding': 'zero; excluded from signal features by exact valid length'},
            'upstream_H5_filter_passband': 'UNKNOWN_UNLESS_EXPLICITLY_DOCUMENTED_IN_ARCHIVED_HEADERS; no physiological band claim',
            'interpretation': 'Band powers describe the represented standardized/clipped model inputs, not unprocessed physiological source power.',
            'dataset_values_read': False, 'protected_files_opened': False}


def cpu_preflight():
    """Run the source-bound CPU fixtures on the actual allocated worker env."""
    OUT.mkdir(parents=True,exist_ok=True)
    receipt_path=OUT/f'cpu_preflight_{os.environ.get("SLURM_JOB_ID","local")}.json'
    if receipt_path.exists():raise FileExistsError('Preserve existing CPU preflight receipt')
    results=[]
    for pattern in ['test_frozen471_contributions_20261203.py','test_frozen471_signal_properties_20261203.py','test_ncm471_e36_contribution_plots_20261203.py']:
        command=[sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-q']
        result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,timeout=300)
        results.append({'command':command,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    receipt={'status':'PASSED' if all(row['returncode']==0 for row in results) else 'FAILED',
        'utc':now(),'job_id':os.environ.get('SLURM_JOB_ID'),'sources':{p:sha(ROOT/p) for p in FILES},'results':results,
        'signals_or_models_loaded_by_tests':False,'optimizer_updates':0,'protected_opened':False}
    write_new(receipt_path,receipt)
    if receipt['status']!='PASSED':raise ValueError('Allocated CPU fixture checks failed; no diagnostic registered or GPU submitted')
    return {'path':str(receipt_path),'sha256':sha(receipt_path)}


def register():
    if MAN.exists() or (OUT/'registration.json').exists():
        raise FileExistsError('Preserve immutable frozen471 registration')
    preflight=cpu_preflight()
    parent, trainer = parent_guard()
    if sha(PANEL) != PANEL_SHA or sha(LOSS) != LOSS_SHA:
        raise ValueError('Pinned e36 panel/loss bytes changed')
    panel, loss = read(PANEL), read(LOSS); validate_panel(panel)
    if (loss['epoch'], loss['update'], loss['manifest_sha256'], loss['model_state_sha256']) != (EPOCH, UPDATE, PARENT_SHA, MODEL_SHA):
        raise ValueError('Loss is not exact same retained model')
    import torch
    checkpoint = torch.load(CP, map_location='cpu', weights_only=False)
    validate_checkpoint(checkpoint, model_hash=model_hash)
    checkpoint_sha = sha(CP); del checkpoint
    training_epoch_source=ART/'training_epoch_means.jsonl'
    training_epochs=[json.loads(line) for line in training_epoch_source.read_text().splitlines() if line.strip()]
    matches=[row for row in training_epochs if row.get('epoch')==EPOCH]
    if len(matches)!=1 or matches[0].get('update')!=UPDATE or matches[0].get('rows')!=11092 or matches[0].get('mode')!='train':
        raise ValueError('Exact complete original training epoch36 telemetry missing')
    training_epoch=matches[0]
    header = header_audit(parent); pack = training_pack_audit(parent)
    source = production_evaluation_source(trainer.training_main())
    sources = {**parent['sources'], **{path: sha(ROOT/path) for path in FILES}}
    sources[header['loader']['path']] = header['loader']['sha256']
    if shutil.disk_usage(ROOT/'campaign-status').free < 8*1024**3:
        raise MemoryError('Frozen output reserve8GiB unavailable')
    created = dt.datetime.now(dt.timezone.utc)
    diagnostic = {'schema': 'frozen471_contributions_v1_20261203', 'created_utc': created.isoformat(),
        'authorization': 'User2026-12-03 requests contribution plots for pinned NCM471e36 and temporal/spectral MEG-property associations.',
        'parent_experiment': 'NCM-471', 'parent_manifest_sha256': PARENT_SHA,
        'checkpoint': str(CP), 'checkpoint_sha256': checkpoint_sha, 'model_state_sha256': MODEL_SHA,
        'panel': str(PANEL), 'panel_sha256': PANEL_SHA, 'loss': str(LOSS), 'loss_sha256': LOSS_SHA,
        'training_epoch': training_epoch, 'training_epoch_source': str(training_epoch_source),
        'training_epoch_source_sha256': sha(training_epoch_source),
        'training_epoch_canonical_row_sha256': hashlib.sha256(json.dumps(training_epoch,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        'training_epoch_binding': 'Original row is complete epoch/update-bound training mean; it has no unique model-state binding. Distinct from exact frozen train32/development eval losses.',
        'epoch': EPOCH, 'update': UPDATE, 'seed': 83, 'rows': ROWS, 'data_root': parent['data_root'],
        'sources': sources, 'production_evaluation_source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'allocated_CPU_preflight':preflight,
        'production_validation_objective':{'trainer_export':'calculate','module':trainer.calculate.__module__,'function':trainer.calculate.__name__,
            'identity_matches_original_equal12_calculate':True},
        'metadata_files': {str(Path(parent['data_root'])/role/name): sha(Path(parent['data_root'])/role/name)
                           for role in ['train', 'validation'] for name in ['signals.json', 'metadata.npz']},
        'control_maps': panel['control_maps'], 'controls': list(CONDITIONS),
        'levels': list(LEVELS), 'prefix_slots': {'semantic': [0,12], 'temporal': [12,24], 'padding': [24,512]},
        'intervention_specs': [{'route':r,'level':None if k is None else k+1} for r,k in intervention_specs()],
        'joint_all_levels': 'Exact registered shuffled donor prefix/codes, checked from baseline; no additional condition/search.',
        'population': 'All278 original development-exposed rows, original order/batch8, two recordings; no final/test access.',
        'selection': 'Checkpoint fixed before diagnostic; all21 final-v2-hit rows marked for illustrations, all278 used in population summaries.',
        'completion_gate': 'Actual original full provenance/pack/header/checkpoint guards; train32 native/scheduled/all7 code+text/all9loss exactreload; actual permuted-donor regeneration code/all9partialtext equality; all278 all7 archived texts and all9 baseline losses/objective exact; no-op and future-past invariance; frozen model/VQ at completion.',
        'numeric_policy': 'Exact saved floating values and strings; archive every difference and fail before new interventions. No tolerance changes.',
        'generation_inputs': 'MEG-predicted representations or registered MEG donor/null/training-mean controls only; teacher codes/text scorer-only.',
        'partial_levels': 'Cumulative residual codes generated by the matched model, all48 latent positions decoded; outside full decoder training condition, no best partial decoder selected.',
        'losses': 'Original same-checkpoint full objective, train32 eval, development all9CE/masks/reduction retained. Route teacher losses after free generation, scorer-only.',
        'signal_statistics_plan': 'experiment-plans/frozen471_signal_property_statistics_20261203.json',
        'header_audit_sha256': None, 'training_pack_audit': pack,
        'resources': {'GPU':1,'CPU':4,'memory_GiB':48,'hours':8,'GPU_type':'rtx8000','QoS':'standard',
                      'max_project_GPU_including_pending_held':4,'max_diagnostic_GPU_submissions':1,
                      'CPU_watch_hours':1,'CPU_watch_count':48,'CPU_watch_memory_GiB':16},
        'expires_utc': (created+dt.timedelta(days=2)).isoformat(),
        'optimizer_updates':0,'trainable_parameter_groups':[], 'wandb':'No writes',
        'protected_opened':False,'confirmation_opened':False,'final_test_opened':False,
        'limits': 'Conditional sensitivity of two routes sharing an encoder; donor inconsistency and perturbation magnitude matter; associations in two exposed recordings do not establish neural causality or physiological band selectivity.'}
    OUT.mkdir(parents=True, exist_ok=True)
    write_new(OUT/'header_audit.json', header); diagnostic['header_audit_sha256'] = sha(OUT/'header_audit.json')
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_new(MAN, diagnostic)
        write_new(OUT/'registration.json', {'status':'REGISTERED_FROZEN471_BEFORE_INFERENCE', 'utc':now(),
            'manifest_sha256':sha(MAN),'sources':sources,'GPU_jobs_submitted':0,
            'checkpoint_sha256':checkpoint_sha,'model_state_sha256':MODEL_SHA,
            'checkpoint_header_exact':True,'header_audit_sha256':sha(OUT/'header_audit.json'),
            'allocated_CPU_preflight':preflight,
            'original_full_provenance_guard_passed':True,'root_review_required_before_start':True})
        save(OUT/'state.json', {'status':'AWAITING_ROOT_SOURCE_REVIEW','jobs':[],'watch_jobs':[],'successors':[], 'events':[]})
    print(json.dumps({'status':'REGISTERED_NOT_SUBMITTED','manifest_sha256':sha(MAN),'checkpoint_sha256':checkpoint_sha}), flush=True)


def verify_registration(*, heavy=False, review=False):
    manifest, registration = read(MAN), read(OUT/'registration.json')
    if (sha(MAN) != registration['manifest_sha256'] or manifest['epoch'] != EPOCH or manifest['update'] != UPDATE
            or manifest['model_state_sha256'] != MODEL_SHA or manifest['parent_manifest_sha256'] != PARENT_SHA
            or manifest['optimizer_updates'] != 0 or manifest['trainable_parameter_groups']
            or manifest['protected_opened'] or manifest['final_test_opened'] or manifest['confirmation_opened']):
        raise ValueError('Frozen diagnostic identity/scope changed')
    if manifest['resources'] != {'GPU':1,'CPU':4,'memory_GiB':48,'hours':8,'GPU_type':'rtx8000','QoS':'standard',
            'max_project_GPU_including_pending_held':4,'max_diagnostic_GPU_submissions':1,
            'CPU_watch_hours':1,'CPU_watch_count':48,'CPU_watch_memory_GiB':16}:
        raise ValueError('Registered diagnostic resource budget changed')
    if dt.datetime.now(dt.timezone.utc) >= dt.datetime.fromisoformat(manifest['expires_utc']):
        raise ValueError('Bounded diagnostic authorization expired')
    if registration['sources'] != manifest['sources']:
        raise ValueError('Unbound diagnostic sources')
    for path, digest in manifest['sources'].items():
        if sha(ROOT/path) != digest: raise ValueError('Frozen diagnostic source changed: '+path)
    for path, digest in [(MP,PARENT_SHA),(PANEL,PANEL_SHA),(LOSS,LOSS_SHA),(OUT/'header_audit.json',manifest['header_audit_sha256'])]:
        if sha(path) != digest: raise ValueError('Pinned frozen diagnostic input changed: '+str(path))
    preflight=manifest['allocated_CPU_preflight']
    if sha(preflight['path'])!=preflight['sha256'] or read(preflight['path'])['status']!='PASSED':
        raise ValueError('Actual allocated CPU preflight evidence changed')
    if review:
        receipt=read(OUT/'root_review.json')
        if (receipt.get('status') != 'ROOT_REVIEWED_EXACT_FROZEN471_SOURCES_AND_MANIFEST'
                or receipt.get('manifest_sha256') != sha(MAN) or receipt.get('registration_sha256') != sha(OUT/'registration.json')
                or receipt.get('sources') != manifest['sources']):
            raise ValueError('Exact source/manifest root review required before GPU admission')
    if heavy:
        parent,trainer=parent_guard()
        if sha(CP) != manifest['checkpoint_sha256']: raise ValueError('Exact retained checkpoint bytes changed')
        if sha(manifest['training_epoch_source']) != manifest['training_epoch_source_sha256']:
            raise ValueError('Original training epoch telemetry source changed')
        for path,digest in manifest['metadata_files'].items():
            if sha(path) != digest: raise ValueError('Metadata/normalizer input changed')
        if header_audit(parent) != read(OUT/'header_audit.json'): raise ValueError('Actual allowed H5 headers/source pipeline changed')
        if training_pack_audit(parent) != manifest['training_pack_audit']: raise ValueError('Original cached derivative changed')
        if hashlib.sha256(production_evaluation_source(trainer.training_main()).encode()).hexdigest() != manifest['production_evaluation_source_sha256']:
            raise ValueError('Original exact production evaluator changed')
    return manifest


def validate_held_gpu(detail, inventory, job):
    fields=dict(part.split('=',1) for part in detail.split() if '=' in part)
    expected={'JobState':'PENDING','Reason':'JobHeldUser','QOS':'standard','NumCPUs':'4','MinMemoryNode':'48G','TimeLimit':'08:00:00','JobName':GPU_NAME}
    if any(fields.get(key)!=value for key,value in expected.items()) or fields.get('TresPerNode') not in ('gpu:rtx8000:1','gres/gpu:rtx8000:1','gres:gpu:rtx8000:1'):
        raise ValueError('Owned held GPU request differs from registered resources')
    if len(inventory)>4 or str(job) not in {str(item[0]) for item in inventory}:
        raise ValueError('Hard four project GPU request cap includes held/pending requests')


def submit_watch(state, parent=None):
    matches=[edge['child'] for edge in state['successors'] if edge['parent']==parent]
    if matches: return matches[0]
    if len(state['watch_jobs'])>=48: raise ValueError('Bounded CPU watch budget exhausted')
    command=['sbatch','-M','htc','--hold','--parsable','--job-name='+CPU_NAME]
    if parent is not None: command+=['--dependency=afterany:'+str(parent)]
    command += [CPU_BATCH,'watch']
    job=int(run(command).split(';')[0]); state['watch_jobs'].append(job); state['successors'].append({'parent':parent,'child':job})
    save(OUT/'state.json',state)
    detail=run(['scontrol','-M','htc','show','job',str(job),'-o'])
    if any(token not in detail for token in ['JobState=PENDING','QOS=standard','NumCPUs=2','MinMemoryNode=16G','TimeLimit=01:00:00']) or 'gpu' in next((part for part in detail.split() if part.startswith('TresPerNode=')), ''):
        raise ValueError('Leave owned CPU callback held: resource proof failed')
    if parent is not None and ('Dependency=afterany:'+str(parent)) not in detail:
        raise ValueError('CPU successor must be afterany current watcher')
    run(['scontrol','-M','htc','release',str(job)])
    return job


def start():
    verify_registration(heavy=True,review=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=read(OUT/'state.json')
        if state['status']!='AWAITING_ROOT_SOURCE_REVIEW' or state['jobs'] or state['watch_jobs']:
            raise ValueError('No duplicate frozen diagnostic start')
        state['status']='READY';save(OUT/'state.json',state);job=submit_watch(state)
        print(json.dumps({'CPU_watcher':job,'status':'READY_FOR_LOCKED_SINGLE_GPU_ADMISSION'}),flush=True)


def route_once():
    from brainncm.slurm_inventory_20261201 import gpu_inventory
    verify_registration(review=True)
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=read(OUT/'state.json')
        if state['status'] in ('COMPLETED','BLOCKED','AWAITING_ROOT_SOURCE_REVIEW'): return
        if state['jobs']:
            status,exitcode=account(state['jobs'][0]['job_id'])
            if status in TERMINAL:
                result=OUT/'output/result.json'
                if status=='COMPLETED' and exitcode=='0:0' and result.exists() and read(result)['status']=='COMPLETED_EXACT_FROZEN471_CONTRIBUTIONS':
                    state['status']='COMPLETED';state['result_sha256']=sha(result)
                else:
                    state['status']='BLOCKED';state['failure']={'accounting':[status,exitcode],'reason':'Preserve failed/incomplete frozen diagnostic; no automatic retry'}
                save(OUT/'state.json',state)
            return
        if state['status']=='SUBMISSION_IN_PROGRESS': raise ValueError('Ambiguous own admission; no duplicate GPU request')
        if len(gpu_inventory(ROOT,runner=run))>=4: return
        verify_registration(heavy=True,review=True)
        if len(gpu_inventory(ROOT,runner=run))>=4: return
        command=['sbatch','-M','htc','--hold','--parsable','--job-name='+GPU_NAME,GPU_BATCH]
        state.update(status='SUBMISSION_IN_PROGRESS',command=command);save(OUT/'state.json',state)
        job=int(run(command).split(';')[0]);state['jobs'].append({'job_id':job,'submitted_utc':now()});save(OUT/'state.json',state)
        detail=run(['scontrol','-M','htc','show','job',str(job),'-o']);inventory=gpu_inventory(ROOT,runner=run)
        validate_held_gpu(detail,inventory,job)
        write_new(OUT/'admission.json',{'job_id':job,'utc':now(),'manifest_sha256':sha(MAN),'root_review_sha256':sha(OUT/'root_review.json'),
            'held_detail':detail,'project_GPU_inventory_including_held':inventory,'other_jobs_modified':False})
        run(['scontrol','-M','htc','release',str(job)]);state['status']='ACTIVE';save(OUT/'state.json',state)


def watch():
    verify_registration(review=True)
    with (OUT/'watcher.lock').open('a') as workerlock:
        fcntl.flock(workerlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);state=read(OUT/'state.json')
            if state['status'] in ('COMPLETED','BLOCKED'): return
            current=int(os.environ['SLURM_JOB_ID'])
            if current not in state['watch_jobs']: raise ValueError('Only registered CPU watcher may route')
            # Durable continuation exists before any slow guard or GPU admission.
            submit_watch(state,current)
        deadline=time.monotonic()+55*60
        while time.monotonic()<deadline:
            try:
                route_once()
            except Exception as exc:
                with LOCK.open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX);state=read(OUT/'state.json')
                    state.update(status='BLOCKED',failure={'utc':now(),'error':repr(exc),'traceback':traceback.format_exc()});save(OUT/'state.json',state)
                raise
            if read(OUT/'state.json')['status'] in ('COMPLETED','BLOCKED'): return
            time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['register','verify','start','watch'])
    action=parser.parse_args().action
    {'register':register,'verify':lambda:verify_registration(heavy=True),'start':start,'watch':watch}[action]()
