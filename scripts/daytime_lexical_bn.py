#!/usr/bin/env python3
"""Frozen-source content continuation and masked-normalization campaign."""
import argparse
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/data/engs-pnpl/glandau/BrainNCM')
CAMPAIGN = 'lexical_bn_day_20261103'
TRAIN_SOURCE = 'scripts/train_content_word_auxiliary.py'
RANK_SOURCE = 'scripts/evaluate_meg_lexical_rerank.py'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temp.replace(path)


def snapshot_root(family, update):
    return ROOT / f'artifacts/{CAMPAIGN}_{family}/update_{update:06d}'


def build_files():
    files = {}
    additions = ['scripts/daytime_lexical_bn.py', 'brainncm/masked_temporal_batchnorm.py',
                 'scripts/check_masked_bn_integration.py', 'submit-jobs/daytime_lexical_bn.sbatch',
                 'experiment-manifests/lexical_bn_day_20261103.contract.json']
    def parent_hash(number):
        path = f'experiment-manifests/NCM-{number}.json'
        return hashlib.sha256(files[path].encode()).hexdigest() if path in files else sha(ROOT / path)
    def add_sources(m):
        for path in additions:
            m['parents']['day_' + path.replace('/', '_')] = {'path': str(REMOTE / path), 'sha256': sha(ROOT / path), 'required_now': True}
    def store(m):
        files[f'experiment-manifests/{m["experiment_id"]}.json'] = json.dumps(m, indent=2, sort_keys=True) + '\n'
    base = read(ROOT / 'experiment-manifests/NCM-124.json')
    m = copy.deepcopy(base)
    m.update(experiment_id='NCM-160', campaign=CAMPAIGN, stage='3-content-word-extension80k',
        artifact_root=str(REMOTE / 'artifacts/NCM-160'), registration_date='2026-11-03',
        status='REGISTERED', principal_change='Outcome-aware duration extension only: exact60000 to80000; no loss, initialization, data, schedule horizon, decoder or ranking change.',
        baseline='Immutable NCM124/137 fixed60000; prior30000 retained.',
        parent_experiment_id='NCM-124', parent_manifest_sha256=parent_hash(124),
        extension={'start_update':60000, 'end_update':80000, 'additional_updates':20000,
            'parent_checkpoint':str(REMOTE / 'artifacts/meg_lexical_rerank_v1/update_060000/parent.pt'),
            'parent_checkpoint_sha256':read(ROOT / 'artifacts/NCM-137/update_060000/result.json')['checkpoint_sha256'],
            'scheduler_horizon':60000, 'min_lr_ratio':.1, 'new_optimizer':False,
            'all_model_optimizer_scheduler_rng_order_cursor_head_state_retained':True},
        execution_wandb=copy.deepcopy(base['wandb']),
        wandb={'entry_role':'disabled', 'reason':'This continuation registration creates no entry; execution resumes the exact original NCM124 full identity recorded in execution_wandb.'},
        selection_rule='Fixed80000 endpoint and prespecified frozen70000/80000 decoding; outcome-aware development extension, no early stop or test claim.')
    m['completion_gate']['optimizer_updates'] = 80000
    m['scheduler_segments']['segment_end_updates'] = [65000,70000,75000,80000]
    m['held_diagnostic']['schedule'] = 'Every newly completed epoch plus fixed80000 endpoint; all original history retained.'
    add_sources(m); store(m)
    for number in range(163,167):
        phase = number - 163
        m = read(ROOT / f'experiment-manifests/NCM-{121+phase}.json')
        m.update(experiment_id=f'NCM-{number}', campaign=CAMPAIGN,
            artifact_root=str(REMOTE / f'artifacts/NCM-{number}'), registration_date='2026-11-03', status='REGISTERED',
            principal_change='Masked temporal BatchNorm only, under the unchanged content-word auxiliary recipe.',
            baseline=f'Original NCM-{121+phase} content-only stage; fixed direct44 and original lexical60k retained.',
            comparator_manifest_sha256=parent_hash(121+phase),
            normalization={'kind':'masked_temporal_batchnorm', 'frontend_and_conformer_only':True,
                'projection_head_unchanged':True, 'valid_lengths':'original ceil(length/8) mask',
                'affine_epsilon_momentum_initialization_rng_unchanged':True})
        if phase:
            m['runtime_prerequisite'] = {'experiment_id':f'NCM-{number-1}',
                'marker':str(REMOTE / f'artifacts/NCM-{number-1}/' / ('SMOKE_PASSED.json' if phase==1 else 'PASSED_FITTED.json')),
                'allowed_status':['SMOKE_PASSED'] if phase==1 else ['PASSED_FITTED']}
        run_id = 'ncm166-masked-bn-content-s82'
        m['wandb'].update(run_id=run_id, experiment_key=run_id, run_name='Sherlock | masked temporal BatchNorm + content | seed82')
        m['planned_frozen_decoding'] = {'checkpoints':[30000,60000], 'code_arm':'NCM-167', 'lexical_arm':'NCM-168', 'unchanged_original_rules':True}
        add_sources(m); store(m)
    for number in (161,162,167,168):
        extension = number < 167
        lexical = number in (162,168)
        m = read(ROOT / f'experiment-manifests/NCM-{137 if lexical else 136}.json')
        parent_id = 160 if extension else 166
        points = [70000,80000] if extension else [30000,60000]
        old_wandb = copy.deepcopy(m['wandb'])
        m.update(experiment_id=f'NCM-{number}', campaign=CAMPAIGN, registration_date='2026-11-03', status='REGISTERED',
            artifact_root=str(REMOTE / f'artifacts/NCM-{number}'), parent_experiment_id=f'NCM-{parent_id}',
            parent_manifest_sha256=parent_hash(parent_id),
            principal_change='Same frozen code/repetition and MEG-lexical ranking recipe applied at prespecified parent checkpoints.',
            initialization={'kind':'frozen_full_training_state','updates':points,'capacity_weights_promoted':False},
            completion_gate={'checkpoint_updates':points,'train_only_reload_required':True,'all_six_conditions':True,'rows_per_checkpoint':400,'subset_rows':94})
        m['decoding']['checkpoint_updates'] = points
        m['scheduler_segments']['fixed_decoding_checkpoints'] = points
        m['selection_rule'] = f'Fixed checkpoints{points}; no new weights, scale selection or tuning.'
        m['parent_gate_policy'] = 'Original content gates retained; extension is exact full-state continuation.' if extension else 'Own independent NCM163/164/165 gates must pass; no capacity-fitted weights promoted.'
        m['runtime_prerequisite'] = copy.deepcopy(base['runtime_prerequisite']) if extension else {
            'experiment_id':'NCM-165','marker':str(REMOTE/'artifacts/NCM-165/PASSED_FITTED.json'),'allowed_status':['PASSED_FITTED']}
        m['prerequisites'] = {'parent_full_manifest':f'NCM-{parent_id}', 'own_parent_gates_required':True,
            'per_checkpoint_snapshot':'completed exact full-state endpoint, immutable seal and training-only32-row replay'}
        if extension:
            m['execution_wandb'] = old_wandb
            m['wandb'] = {'entry_role':'disabled', 'reason':'No new entry: extend original136/137 checkpoint_update series under execution_wandb.'}
        else:
            rid=f'ncm{number}-masked-bn-'+('lexical-rank-s82' if lexical else 'code-rank-s82')
            m['wandb'].update(run_id=rid,experiment_key=rid,
                run_name='Sherlock | masked BN | '+('MEG lexical ranking' if lexical else 'code/repetition ranking')+' | seed82')
        m['parents']['day_training_manifest']={'path':str(REMOTE / f'experiment-manifests/NCM-{parent_id}.json'),'sha256':parent_hash(parent_id),'required_now':True}
        add_sources(m); store(m)
    return files


def validate(path, *, pending=False, local_sources_only=False, update=None):
    sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
    m=read(path);eid=m['experiment_id'];number=int(eid.split('-')[1])
    files=build_files()
    if m != json.loads(files[f'experiment-manifests/{eid}.json']):
        raise ValueError('registered day recipe changed')
    if not m['no_exact_generation'] or m['test_lock_state']!='LOCKED_UNAVAILABLE':
        raise ValueError('generation/test boundary')
    from brainncm.wandb_validation_contract import validate_manifest
    if number not in (167,168): validate_manifest(m)
    if 'execution_wandb' in m:
        validate_manifest({'experiment_id':eid,'wandb':m['execution_wandb']}) if number==160 else None
    for name,v in m['parents'].items():
        p=Path(v['path'])
        if local_sources_only:
            try:relative=p.relative_to(REMOTE)
            except ValueError:continue
            if relative.parts[0] not in {'scripts','brainncm','submit-jobs','experiment-manifests'}:continue
            p=ROOT/relative
        if not p.is_file() or sha(p)!=v['sha256']:raise ValueError('changed parent: '+name)
    if local_sources_only:return m
    from validate_content_word_auxiliary import validate as baseline_validate
    phase=number-163 if 163<=number<=166 else 3
    baseline_validate(ROOT/f'experiment-manifests/NCM-{121+phase}.json',pending=True)
    if 163<=number<=166:
        marker=Path(m['runtime_prerequisite']['marker'])
        if marker.exists():
            d=read(marker)
            if d['status'] not in m['runtime_prerequisite']['allowed_status']:raise ValueError('failed own scientific gate')
            if number>163 and d['manifest_sha256']!=sha(ROOT/f'experiment-manifests/NCM-{number-1}.json'):raise ValueError('own gate lineage')
        elif not pending:raise ValueError('own prerequisite absent')
    if number==160:
        ext=m['extension']
        if sha(ext['parent_checkpoint'])!=ext['parent_checkpoint_sha256']:raise ValueError('fixed60000 state changed')
        d=read(ROOT/'artifacts/NCM-124/result.json')
        if d['status']!='COMPLETED_HISTORICAL_DIAGNOSTIC' or d['updates_completed']!=60000:raise ValueError('parent budget incomplete')
    if number in (161,162,167,168) and update is not None:
        if update not in m['decoding']['checkpoint_updates']:raise ValueError('unregistered checkpoint')
        family='extension' if number<167 else 'masked'
        p=snapshot_root(family,update)/'seal.json'
        if not p.exists():
            if pending:return m
            raise ValueError('snapshot absent')
        s=read(p)
        if s['parent_manifest_sha256']!=m['parent_manifest_sha256'] or s['update']!=update or s['source_job_state']!='COMPLETED':raise ValueError('snapshot lineage')
        if sha(s['checkpoint_path'])!=s['checkpoint_sha256'] or sha(s['endpoint_marker'])!=s['endpoint_marker_sha256']:raise ValueError('snapshot changed')
        if number>=167:
            for n,status in [(163,'SMOKE_PASSED'),(164,'PASSED_FITTED'),(165,'PASSED_FITTED')]:
                d=read(ROOT/f'artifacts/NCM-{n}/{status}.json')
                if d['status']!=status or d['manifest_sha256']!=sha(ROOT/f'experiment-manifests/NCM-{n}.json'):raise ValueError('masked parent gate absent')
    return m


def runtime_training_manifest(path):
    m=validate(path)
    if m['experiment_id']=='NCM-160':m['wandb']=m['execution_wandb']
    return m


def resume_valid(state, manifest_hash, m):
    required={'conformer','bridge','ncm','content_head','optimizer','scheduler','python_rng','numpy_rng','torch_rng','cuda_rng','order','cursor','word_vocabulary','lexical_grad_seen'}
    if not required<=state.keys():return False
    if state['manifest_sha256']==manifest_hash:return True
    return m['experiment_id']=='NCM-160' and state['manifest_sha256']==m['parent_manifest_sha256'] and state['update']==60000


def get_encoder_class(eid):
    if int(eid.split('-')[1])>=163:
        from brainncm.masked_temporal_batchnorm import MaskedConformerBrainModel
        return MaskedConformerBrainModel
    from brainmagick.brain_model import ConformerBrainModel
    return ConformerBrainModel


def change(source,old,new):
    if source.count(old)!=1:raise ValueError('frozen source shape changed: '+old)
    return source.replace(old,new)


def training_source(eid):
    source=(ROOT/TRAIN_SOURCE).read_text()
    expected=read(ROOT/'experiment-manifests/NCM-124.json')['parents']['source_0']['sha256']
    if sha(ROOT/TRAIN_SOURCE)!=expected:raise ValueError('original content trainer changed')
    source=change(source,'from validate_content_word_auxiliary import validate','from daytime_lexical_bn import runtime_training_manifest as validate, resume_valid')
    source=change(source,'from brainmagick.brain_model import ConformerBrainModel',"from daytime_lexical_bn import get_encoder_class\n    ConformerBrainModel = get_encoder_class(os.environ['NCM_DAY_ID'])")
    if eid=='NCM-160':
        source=source.replace('3-content-word-fixed60k','3-content-word-extension80k')
        source=change(source,'min(step,total_updates)/total_updates','min(step,60000)/60000')
        source=change(source,'if state["manifest_sha256"] != manifest_hash: raise ValueError("resume lineage mismatch")','if not resume_valid(state,manifest_hash,m): raise ValueError("resume lineage mismatch")')
        source=source.replace('fixed_60k_endpoint','fixed_extended_endpoint')
    compile(source,TRAIN_SOURCE,'exec')
    return source


def rank_validate(path, *, update):
    m=validate(path,update=update)
    if 'execution_wandb' in m:m['wandb']=m['execution_wandb']
    return m


def ranking_source(family):
    source=(ROOT/RANK_SOURCE).read_text()
    expected=read(ROOT/'experiment-manifests/NCM-137.json')['parents']['evaluator']['sha256']
    if sha(ROOT/RANK_SOURCE)!=expected:raise ValueError('original rank evaluator changed')
    source=change(source,'from validate_meg_lexical_rerank import validate, sha','from daytime_lexical_bn import rank_validate as validate, sha')
    source=change(source,'choices=[30000,60000]','choices='+('[70000,80000]' if family=='extension' else '[30000,60000]'))
    ids='[161,162]' if family=='extension' else '[167,168]'
    source=source.replace('[136,137]',ids)
    source=source.replace('artifacts/meg_lexical_rerank_v1',f'artifacts/{CAMPAIGN}_{family}')
    parent='160' if family=='extension' else '166'
    source=source.replace("ROOT/'experiment-manifests/NCM-124.json'",f"ROOT/'experiment-manifests/NCM-{parent}.json'")
    if family=='extension':
        source=change(source,"resume='allow',config=m)","resume='allow',config=json.loads((ROOT/f'experiment-manifests/NCM-{136 if kind==\"control\" else 137}.json').read_text()))")
        source=change(source,"run.define_metric('checkpoint_update')", "run.summary.update({'continuation_parent':'NCM-160','continuation_checkpoint_updates':[70000,80000],'continuation_registration_sha256':sha(ROOT/f'experiment-manifests/{m[\"experiment_id\"]}.json')})\n        run.define_metric('checkpoint_update')")
    eid='NCM-161' if family=='extension' else 'NCM-167'
    source=change(source,'from brainmagick.brain_model import ConformerBrainModel',f"from daytime_lexical_bn import get_encoder_class\n    ConformerBrainModel = get_encoder_class('{eid}')")
    compile(source,RANK_SOURCE,'exec')
    return source


def seal(family,update,source_job):
    eid='NCM-160' if family=='extension' else 'NCM-166'
    m=validate(ROOT/f'experiment-manifests/{eid}.json')
    if update not in ([70000,80000] if family=='extension' else [30000,60000]):raise ValueError('snapshot point')
    active=ROOT/'campaign-status/overnight_20261102/supervision/active_config.json'
    if active.exists():
        matches=[s for s in read(active)['jobs'] if s['experiment_id']==eid and s['target']==update and source_job in [s['job_id'],*s.get('attempts',[])]]
        if len(matches)!=1:raise ValueError('ambiguous snapshot source allocation')
        source_job=matches[0]['job_id']
    states=subprocess.check_output(['sacct','--clusters=htc','-n','-X','-P','-j',str(source_job),'--format=JobIDRaw,State'],text=True)
    found={v[0]:v[1].split()[0] for line in states.splitlines() if len(v:=line.split('|'))>=2}
    if found.get(str(source_job))!='COMPLETED':raise ValueError('source allocation not complete')
    out=Path(m['artifact_root']);marker=out/('result.json' if update==m['completion_gate']['optimizer_updates'] else f'SEGMENT_{update:06d}.json')
    d=read(marker)
    if d['manifest_sha256']!=sha(ROOT/f'experiment-manifests/{eid}.json') or d['updates_completed']!=update:raise ValueError('snapshot endpoint')
    from supervise_registered_overnight import checkpoint_cursor
    state=checkpoint_cursor(out/'resume.pt',d['manifest_sha256'],update,'updates')
    if state['update']!=update:raise ValueError('snapshot cursor')
    root=snapshot_root(family,update)
    if (root/'seal.json').exists():raise FileExistsError('preserve snapshot')
    root.mkdir(parents=True,exist_ok=True);os.link(out/'resume.pt',root/'parent.pt')
    dump(root/'seal.json',{'update':update,'parent_manifest_sha256':d['manifest_sha256'],'checkpoint_path':str(root/'parent.pt'),
        'checkpoint_sha256':sha(root/'parent.pt'),'endpoint_marker':str(marker),'endpoint_marker_sha256':sha(marker),
        'source_job_id':source_job,'source_job_state':'COMPLETED','full_state_cursor':state,'final_test_opened':False})


def stop_bn(eid):
    # Only this new arm's pending descendants and declared optional pacing edges.
    path=ROOT/f'campaign-status/{CAMPAIGN}/jobs.json'
    if not path.exists():return
    r=read(path);number=int(eid.split('-')[1]);cancel=[];relax=[]
    from supervise_registered_overnight import live_job,run
    target=int(os.environ['NCM_DAY_END_UPDATE'])
    future=[s for s in r['jobs'] if s.get('scientific_arm')=='masked' and
        (int(s.get('experiment_id','NCM-999').split('-')[1])>number or (s.get('experiment_id')==eid and s.get('target',0)>target))]
    outgoing={s['job_id'] for s in future}|{int(os.environ['SLURM_JOB_ID'])}
    for edge in r['optional_pacing']:
        if edge['from'] not in outgoing:continue
        try:d=live_job(edge['to'])
        except subprocess.CalledProcessError:continue
        if d['JobState']!='PENDING':continue
        from decoder_lexical_pacing import optional_afterany
        new=optional_afterany(d['Dependency'],edge['from'])
        run(['scontrol','--clusters=htc','update',f'JobId={edge["to"]}',f'Dependency={new}']);relax.append(edge)
    for s in future:
        try:d=live_job(s['job_id'])
        except subprocess.CalledProcessError:continue
        if d['JobState']=='RUNNING':raise ValueError('future scientific writer already active')
        if d['JobState']=='PENDING':cancel.append(s['job_id'])
    if cancel:run(['scancel','--clusters=htc',','.join(map(str,cancel))])
    dump(path.parent/f'{eid}_stopped.json',{'cancelled_only_pending_own_descendants':cancel,'optional_edges_relaxed':relax,'final_test_opened':False})


def run_training(eid,target):
    m=validate(ROOT/f'experiment-manifests/{eid}.json');out=Path(m['artifact_root'])
    sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
    ns={'__name__':'day_content_trainer','__file__':str(ROOT/TRAIN_SOURCE)}
    exec(compile(training_source(eid),TRAIN_SOURCE,'exec'),ns)
    if eid!='NCM-160':
        from check_masked_bn_integration import check
        check()
    if m['wandb'].get('phase') in {'capacity4','capacity32'}:
        from brainncm.checkpoint_cadence import CapacityCheckpointWriter
        import torch,random,pickle,numpy as np
        setup=out.parent/'day_lexical_bn_setup'/f'{eid}_{os.environ.get("SLURM_JOB_ID",os.getpid())}'
        setup.mkdir(parents=True,exist_ok=True)
        def rng():return pickle.dumps(random.getstate()),pickle.dumps(np.random.get_state()),torch.get_rng_state(),torch.cuda.get_rng_state_all()
        torch.cuda.init();before=rng();ns['atomic_checkpoint']({'probe':torch.zeros(4,device='cuda')},setup/'io_probe.pt');after=rng()
        if before[:2]!=after[:2] or not torch.equal(before[2],after[2]) or any(not torch.equal(a,b) for a,b in zip(before[3],after[3])):raise ValueError('serializer RNG changed')
        initial=0
        if (out/'resume.pt').exists():
            from supervise_registered_overnight import checkpoint_cursor
            initial=checkpoint_cursor(out/'resume.pt',sha(ROOT/f'experiment-manifests/{eid}.json'),target,'updates')['update']
        ns['atomic_checkpoint']=CapacityCheckpointWriter(ns['atomic_checkpoint'],manifest_sha256=sha(ROOT/f'experiment-manifests/{eid}.json'),
            initial_update=initial,target=target,interval=250,evaluation_updates=m['completion_gate']['evaluation_updates'],progress_path=out/'checkpoint_cadence_progress.json')
        dump(setup/'proof.json',{'actual_gpu_serializer_rng_neutral':True,'fresh_output_root_not_precreated':True})
    args=[TRAIN_SOURCE,'--manifest',str(ROOT/f'experiment-manifests/{eid}.json'),'--assets-dir',m['data']['assets'],
        '--stage0-dir',m['data']['selection_root'],'--xsum-dir',str(ROOT/'artifacts/xsum'),
        '--meg2sem-root','/data/engs-pnpl/glandau/MEG2SEM/MEG2SEM','--elf-scripts','/data/engs-pnpl/glandau/BrainDiffusion/ELF/scripts','--output-dir',str(out)]
    if (out/'resume.pt').exists():args.append('--resume')
    if m['completion_gate']['optimizer_updates']>=60000:args+=['--segment-end-update',str(target)]
    sys.argv=args;ns['main']()
    if (out/'result.json').exists() and read(out/'result.json')['status']=='COMPLETED_FAILED_GATE':
        stop_bn(eid);return 4
    return 0


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','validate','train','seal','rank']);p.add_argument('--manifest',type=Path)
    p.add_argument('--pending',action='store_true');p.add_argument('--local-sources-only',action='store_true');p.add_argument('--update',type=int);p.add_argument('--source-job',type=int);p.add_argument('--family',choices=['extension','masked']);a=p.parse_args()
    if a.mode=='register':
        for name,content in build_files().items():
            path=ROOT/name
            if path.exists():raise FileExistsError(path)
            path.write_text(content)
        print('Registered NCM160--168');return 0
    if a.mode=='validate':
        print('VALID '+validate(a.manifest,pending=a.pending,local_sources_only=a.local_sources_only,update=a.update)['experiment_id']);return 0
    if ROOT!=REMOTE:raise ValueError('scientific execution requires ARC')
    if a.mode=='train':
        eid=os.environ['NCM_DAY_ID'];target=int(os.environ['NCM_DAY_END_UPDATE'])
        try:return run_training(eid,target)
        except Exception:
            if eid!='NCM-160':stop_bn(eid)
            raise
    if a.mode=='seal':seal(a.family,a.update,a.source_job);return 0
    if a.mode=='rank':
        sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
        ns={'__name__':'day_rank_evaluator','__file__':str(Path(__file__).resolve())}
        exec(compile(ranking_source(a.family),RANK_SOURCE,'exec'),ns)
        sys.argv=[RANK_SOURCE,'--update',str(a.update)];ns['main']();return 0


if __name__=='__main__':sys.exit(main())
