#!/usr/bin/env python3
"""Register the new pair, preserve four lanes, then release its gated queue."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from validate_decoder_lexical import validate


def run(args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def state(job):
    raw=run(['scontrol','--clusters=htc','show','job',str(job),'-o'])
    return {'raw':raw,**dict(re.findall(r'(\S+?)=(\S+)',raw))}
def dependency(value):return re.sub(r'\([^)]*\)','',value)


def main():
    if ROOT!=Path('/data/engs-pnpl/glandau/BrainNCM'):raise ValueError('ARC project required')
    output=ROOT/'campaign-status/decoder_lexical_v1/jobs.json'
    if output.exists():raise FileExistsError(output)
    for n in range(142,150):validate(ROOT/f'experiment-manifests/NCM-{n}.json',pending=True)
    original={str(j):state(j) for j in [9216612,9216613,9216614,9226395]}
    if any(v['JobState']!='PENDING' or v['RunTime']!='00:00:00' for v in original.values()):
        raise ValueError('pending boundary changed; preserve active writers and replan')
    marker=ROOT/'artifacts/NCM-124/SEGMENT_045000.json';completed=json.loads(marker.read_text())
    if completed['updates_completed']!=45000:raise ValueError('content45k not complete')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization':'2026-11-02 user asks us to decide and run next experiments toward content matches and non-collapse',
        'full_remote_preflight':'PASSED_ALL_EIGHT','campaign_gpu_cap':4,'audit_job':9237676,
        'completed_content45k_marker_sha256':hashlib.sha256(marker.read_bytes()).hexdigest(),
        'original_pending':original,'jobs':[],'cpu_jobs':[],'pacing_edges':[],'released':False,
        'handoff_source_sha256':hashlib.sha256((ROOT/'scripts/handoff_decoder_lexical.py').read_bytes()).hexdigest(),
        'final_test_opened':False,'active_writers_interrupted':False,
        'lane_policy':'Existing margin/full and margin-content lanes unchanged; probe/CFG/suffix share context lane; new smokes/gates/full share released content lane.'}
    def save():output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    save()
    def submit(eid,target,science=None,pacing=None,barrier=False):
        m=json.loads((ROOT/f'experiment-manifests/{eid}.json').read_text());phase=m['wandb']['phase']
        dependencies=[]
        if science:dependencies.append('afterok:'+str(science))
        if pacing:dependencies.append('afterok:'+str(pacing))
        if barrier:dependencies.append('afterany:9234594')
        env={'NCM_DECODER_ID':eid,'NCM_DECODER_END_UPDATE':str(target) if phase=='full' else ''}
        args=['sbatch','--clusters=htc','--hold','--parsable','--job-name='+eid.replace('-','')+'_'+str(target),
              '--time='+('00:45:00' if phase=='smoke' else '06:00:00' if phase=='full' else '12:00:00'),
              '--export=ALL,'+','.join(k+'='+v for k,v in env.items())]
        if dependencies:args.append('--dependency='+','.join(dependencies))
        job=int(run([*args,'submit-jobs/decoder_lexical.sbatch']).split(';')[0])
        receipt['jobs'].append({'experiment_id':eid,'arm_endpoint':149 if int(eid.split('-')[1])>=146 else 145,
            'job_id':job,'target':target,'phase':phase,'environment':env,'dependency':','.join(dependencies),
            'manifest_sha256':hashlib.sha256((ROOT/f'experiment-manifests/{eid}.json').read_bytes()).hexdigest()})
        if pacing:receipt['pacing_edges'].append({'from_job_id':pacing,'to_job_id':job})
        save();return job
    a_smoke=submit('NCM-142',2)
    b_smoke=submit('NCM-146',2,pacing=a_smoke)
    a4=submit('NCM-143',5000,science=a_smoke,pacing=b_smoke)
    b4=submit('NCM-147',5000,science=b_smoke,pacing=9216612)
    a32=submit('NCM-144',10000,science=a4,pacing=9216613)
    # The frozen32 gate waits for the completed content60k diagnostic barrier.
    b32=submit('NCM-148',10000,science=b4,barrier=True)
    receipt['pacing_edges'] += [{'from_job_id':b_smoke,'to_job_id':9226395},
        {'from_job_id':b_smoke,'to_job_id':9216612},
        {'from_job_id':a4,'to_job_id':9216612},{'from_job_id':b4,'to_job_id':9216613},
        {'from_job_id':a32,'to_job_id':9216614}]
    previous_a=None;previous_b=None;cross=b32
    for target in range(5000,60001,5000):
        aa=submit('NCM-145',target,science=previous_a or a32,pacing=cross,barrier=True)
        bb=submit('NCM-149',target,science=previous_b or b32,pacing=aa,barrier=True)
        previous_a=aa;previous_b=bb;cross=bb
    # Only now install optional pacing into the verified unstarted existing jobs.
    run(['scontrol','--clusters=htc','update','JobId=9216612',f'Dependency=afterok:{a4},afterok:{b_smoke}'])
    for job,source in [(9216613,b4),(9216614,a32)]:
        old=dependency(original[str(job)]['Dependency'])
        run(['scontrol','--clusters=htc','update',f'JobId={job}',f'Dependency={old},afterok:{source}'])
    run(['scontrol','--clusters=htc','update','JobId=9226395',f'Dependency=afterany:9237676,afterok:{b_smoke}'])
    receipt['after_pending']={str(j):state(j) for j in original};save()
    # Lock-protected configuration handoff follows the current supervisor window.
    queue=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    rows=[line.split('|') for line in queue.splitlines() if len(line.split('|'))==3]
    supervisory=[r for r in rows if re.match(r'NCM_(night|day)_supervisor_',r[1])]
    pending=sorted(int(j) for j,n,s in supervisory if s=='PENDING')
    for job in pending:run(['scontrol','--clusters=htc','update',f'JobId={job}','Priority=0'])
    fresh=run(['squeue','--clusters=htc','-u','glandau','-h','-o','%i|%j|%T'])
    fresh_rows=[line.split('|') for line in fresh.splitlines() if len(line.split('|'))==3]
    pending=sorted(int(j) for j,n,s in fresh_rows if re.match(r'NCM_(night|day)_supervisor_',n) and s=='PENDING')
    running=[int(j) for j,n,s in fresh_rows if re.match(r'NCM_(night|day)_supervisor_',n) and s in {'RUNNING','COMPLETING'}]
    if len(running)>1 or not pending:raise ValueError('controller boundary changed; inspect held receipt')
    def cpu(name,dep,command,wall='00:30:00'):
        args=['sbatch','--clusters=htc','--hold','--parsable','--partition=short,interactive','--qos=standard',
              '--account=engs-pnpl','--exclude=htc-g010','--cpus-per-task=1','--mem=8G','--time='+wall,
              '--job-name='+name,'--output=submit-jobs/%x-%j.out','--error=submit-jobs/%x-%j.err']
        if dep:args.append('--dependency='+dep)
        wrap=f'cd {ROOT} && export PYTHONPATH={ROOT}:{ROOT}/scripts PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 && exec /data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python {command}'
        job=int(run([*args,'--wrap='+wrap]).split(';')[0]);receipt['cpu_jobs'].append({'job_id':job,'name':name,'dependency':dep});save();return job
    handoff=cpu('NCM_decoder_supervision_handoff','afterany:'+str(running[0]) if running else None,
                'scripts/handoff_decoder_lexical.py --receipt '+str(output))
    receipt['handoff_job']=handoff;receipt['held_pending_supervisors']=pending;save()
    run(['scontrol','--clusters=htc','update',f'JobId={pending[0]}',f'Dependency=afterok:{handoff}'])
    # Twelve bounded extra windows per chain cover the new gates overnight.
    metric_ids=[int(j) for j,n,s in fresh_rows if re.match(r'NCM_(night|day)_metrics_',n)]
    for kind,last in [('supervisor',pending[-1]),('metrics',max(metric_ids))]:
        for index in range(12):
            command=('scripts/supervise_registered_overnight.py --config campaign-status/overnight_20261102/supervisor_config.json --output-dir campaign-status/overnight_20261102/supervision --execute-recoveries' if kind=='supervisor' else
                     'scripts/monitor_registered_campaign.py --config campaign-status/overnight_20261102/monitor_config.json --output-dir campaign-status/overnight_20261102/observations')
            last=cpu(f'NCM_decoder_{kind}_{index:02d}','afterany:'+str(last),command+' --iterations 6 --interval-seconds 600','01:00:00')
    save()
    ids=[j['job_id'] for j in receipt['jobs']]+[j['job_id'] for j in receipt['cpu_jobs']]+pending+[9226395,9216612]
    run(['scontrol','--clusters=htc','release',','.join(map(str,ids))])
    receipt['released']=True;receipt['released_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    print(json.dumps({'released':True,'science_jobs':len(receipt['jobs']),'cpu_jobs':len(receipt['cpu_jobs']),
         'smokes':[a_smoke,b_smoke],'gates':[a4,b4,a32,b32],'handoff':handoff,'receipt':str(output)},indent=2))


if __name__=='__main__':main()
