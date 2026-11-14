#!/usr/bin/env python3
"""Bounded exact-state recovery; hold and prove the entire four-GPU graph."""
import datetime
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_contender_support import registration,audit_parent,validate_decoder,OUT
from submit_joint_lexical import run,live,save
from validate_clean_direct import sha
from supervise_registered_overnight import checkpoint_cursor,job_states
from start_ncm204_early_transition import graph


def main():
    if str(ROOT)!='/data/engs-pnpl/glandau/BrainNCM':raise ValueError('ARC only')
    reg=registration();receipt_path=OUT/'execution.json'
    if receipt_path.exists():raise FileExistsError('Inspect recorded execution; never duplicate jobs')
    for n in [191,192,195,196,199,200]:audit_parent(ROOT/f'experiment-manifests/NCM-{n}.json',pending=True)
    for n in [206,207,208]:validate_decoder(ROOT/f'experiment-manifests/NCM-{n}.json',pending=True)
    from run_clean_loss_guarded import build_source
    build_source()
    old=json.loads((ROOT/'campaign-status/joint_lexical_20261105/jobs.json').read_text())['new_jobs']
    pending=[int(e['job_id']) for e in old if e['experiment_id'] in {'NCM-199','NCM-196','NCM-200'}]
    states={j:live(j) for j in pending};writer=live(9265350);legacy=live(9226395)
    storage=Path(reg['storage']['root'])
    cleanup=json.loads((OUT/'storage_cleanup/receipt.json').read_text())
    if storage!=ROOT/'artifacts' or not cleanup.get('applied') or shutil.disk_usage(storage).free<reg['storage']['minimum_project_free_bytes']:
        raise ValueError('Project storage lacks registered20GiB headroom or completed redundant-export cleanup')
    if any((storage/eid).exists() for eid in reg['storage']['new_artifact_directories']):
        raise ValueError('Independent new artifact directory already exists')
    if legacy['JobState']!='PENDING' or legacy['RunTime']!='00:00:00' or '9243401' not in legacy['Dependency']:
        raise ValueError('Pending legacy resource successor changed')
    if any(d['JobState']!='PENDING' or d['RunTime']!='00:00:00' for d in states.values()):raise ValueError('Original pending loss work changed')
    if writer['JobState']!='RUNNING' or writer['JobName']!='NCM195_joint_10000_a2':raise ValueError('NCM195 writer changed')
    accounting=job_states([9265347,9265348])
    if any(accounting[j]['state']!='TIMEOUT' for j in [9265347,9265348]):raise ValueError('Original recovery accounting changed')
    # Preserve completed zero-work original192 allocations as their own records.
    old192=[int(e['job_id']) for e in old if e['experiment_id']=='NCM-192']
    accounting192=job_states(old192)
    if any(accounting192[j]['state']!='COMPLETED' for j in old192) or (ROOT/'artifacts/NCM-192').exists():raise ValueError('Original192 scientific work appeared')
    before=graph()
    if before['maximum_gpu_antichain']>4:raise ValueError('Existing graph exceeds policy')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'registration_sha256':sha(OUT/'registration.json'),
        'old_pending':states,'old_writer':writer,'old_legacy_successor':legacy,'old191_accounting':accounting,'old192_accounting':accounting192,
        'storage_before':{'project_free_bytes':shutil.disk_usage(ROOT).free,'cleanup_receipt_sha256':sha(OUT/'storage_cleanup/receipt.json')},
        'graph_before':before,'new_jobs':[],'released':False,'original_scientific_manifests_changed':False,'final_test_opened':False}
    save(receipt_path,receipt)
    def persist():save(receipt_path,receipt)
    def submit(eid,end,wall,deps=(),retry=None,coarse=None):
        env=(f'ALL,NCM_COARSE_PAIR={coarse}' if coarse else f'ALL,NCM_LOSS_ID={eid},NCM_LOSS_END={end}')
        if retry:env+=(',NCM_COARSE_PREVIOUS=' if coarse else ',NCM_LOSS_PREVIOUS=')+str(retry)
        cmd=['sbatch','--clusters=htc','--hold','--parsable','--time='+wall,
            '--job-name='+eid.replace('-','')+f'_clean_{end}_'+('retry' if retry else 'primary'),'--export='+env]
        if deps:cmd+=['--dependency=afterany:'+':'.join(map(str,deps))]
        cmd+=['submit-jobs/clean_coarse.sbatch' if coarse else 'submit-jobs/clean_loss_guarded.sbatch']
        jid=int(run(cmd).split(';')[0]);entry={'job_id':jid,'experiment_id':eid,'end_update':end,
            'dependencies':list(deps),'retry_of':retry,'wall':wall,'coarse_pair':coarse,'released':False}
        receipt['new_jobs'].append(entry);persist();d=live(jid)
        if d['JobState']!='PENDING' or d['RunTime']!='00:00:00' or 'gres/gpu=1' not in d.get('TRES',''):raise ValueError('Held resource verification failed')
        entry['held_audit']=d;persist();return jid
    def segment(eid,end,deps,wall='06:00:00',coarse=None):
        first=submit(eid,end,wall,deps,coarse=coarse)
        return submit(eid,end,wall,[first],retry=first,coarse=coarse)
    def full(eid,dep):
        for end in range(5000,60001,5000):dep=segment(eid,end,[dep])
        return dep
    try:
        for jid in pending+[9226395]:run(['scontrol','--clusters=htc','hold',str(jid)])
        (OUT/'preserved').mkdir()
        receipt['storage_prepared']={'new_output_directories_created':False,'same_filesystem_interruption_archive':str(OUT/'preserved')};persist()
        # Stop only the current explicitly migrated capacity writer. Atomic saves
        # make the newest complete checkpoint a safe exact-state restart.
        runtime=writer['RunTime'].split('-');days=int(runtime[0]) if len(runtime)==2 else 0
        h,m,s=map(int,runtime[-1].split(':'));used=days*86400+h*3600+m*60+s
        remaining_minutes=math.floor((12*3600-used)/60)-2
        if remaining_minutes<30:raise ValueError('Too little original195 wall time remains for migration')
        receipt['NCM195_remaining_wall_minutes']=remaining_minutes;persist()
        run(['scancel','--clusters=htc','9265350'])
        for _ in range(60):
            d=live(9265350)
            if d['JobState']=='CANCELLED':break
            time.sleep(1)
        else:raise ValueError('Original195 writer not confirmed stopped')
        receipt['stopped_writer']=d;persist()
        for n in [191,195]:
            path=ROOT/f'artifacts/NCM-{n}/resume.pt';manifest=ROOT/f'experiment-manifests/NCM-{n}.json'
            cursor=checkpoint_cursor(path,sha(manifest),10000,'updates');digest=sha(path)
            frozen=OUT/f'preserved/NCM-{n}-update{cursor["update"]}.pt';os.link(path,frozen)
            if sha(frozen)!=digest:raise ValueError('Interrupted state copy changed bytes')
            receipt[f'NCM{n}_preserved']={'cursor':cursor,'checkpoint_sha256':digest,'path':str(frozen),'original_manifest_sha256':sha(manifest)};persist()
        for jid in pending:run(['scancel','--clusters=htc',str(jid)])
        receipt['old_pending_cancelled_after_preservation']=pending;persist()
        cap191=submit('NCM-191',10000,'06:00:00')
        cap195=submit('NCM-195',10000,str(remaining_minutes))
        cap199=segment('NCM-199',10000,[cap195],wall='12:00:00')
        direct=segment('NCM-206',60000,[9274900,9243401],wall='04:00:00',coarse='direct')
        end192=full('NCM-192',cap191)
        end196=full('NCM-196',cap199)
        end200=full('NCM-200',direct)
        # NCM200 additionally waits for its own completed capacity prerequisite.
        root200=next(e for e in receipt['new_jobs'] if e['experiment_id']=='NCM-200')
        run(['scontrol','--clusters=htc','update',f'JobId={root200["job_id"]}',f'Dependency=afterany:{direct}:{cap199}'])
        root200['dependencies']=[direct,cap199];persist()
        coarse_content=segment('NCM-207',60000,[end192,direct],wall='04:00:00',coarse='content')
        run(['scontrol','--clusters=htc','update','JobId=9226395',f'Dependency=afterany:9243401:{end200}'])
        receipt['legacy_successor_rewired']=live(9226395);persist()
        after=graph()
        if after['maximum_gpu_antichain']>4:raise ValueError('Held graph exceeds four GPUs')
        receipt['graph_held']=after;receipt['terminal_jobs']=[end192,end196,end200,coarse_content];receipt['graph_verified']=True;persist()
        predecessor=None
        for index in range(reg['observer']['windows']):
            cmd=['sbatch','--clusters=htc','--hold','--parsable','--time=01:10:00',f'--job-name=NCMcont_track_{index}',
                '--export=ALL,NCM_CONTENDER_WINDOW='+str(index)]
            if predecessor:cmd+=['--dependency=afterany:'+str(predecessor)]
            cmd+=['submit-jobs/watch_clean_contenders.sbatch'];predecessor=int(run(cmd).split(';')[0])
            receipt.setdefault('observer_jobs',[]).append({'job_id':predecessor,'released':False});persist()
            d=live(predecessor)
            if d['JobState']!='PENDING' or 'gres/gpu=' in d.get('TRES',''):raise ValueError('CPU observer resource mismatch')
        for entry in receipt['new_jobs']+receipt['observer_jobs']:
            run(['scontrol','--clusters=htc','release',str(entry['job_id'])]);entry['released']=True;persist()
        run(['scontrol','--clusters=htc','release','9226395'])
        receipt['released']=True;persist()
        print(json.dumps({'status':'RELEASED','new_gpu_jobs':len(receipt['new_jobs']),'gpu_width':after['maximum_gpu_antichain'],
            'NCM191_recovery_job':cap191,'NCM195_migration_job':cap195,'NCM199_terminal':cap199,
            'NCM206_terminal':direct,'NCM207_208_terminal':coarse_content,'final_test_opened':False}))
    except Exception as exc:
        receipt['execution_failure']=repr(exc);persist();raise


if __name__=='__main__':main()
