#!/usr/bin/env python3
"""Reuse the completed legacy decoder lane; scientific jobs/inputs unchanged."""
import datetime,hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'campaign-status/joint_lexical_20261105/parallel_lanes'
sys.path.insert(0,str(ROOT/'scripts'))
from submit_joint_lexical import graph_audit,live,run,save
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    if str(ROOT)!='/data/engs-pnpl/glandau/BrainNCM':raise ValueError('ARC only')
    reg=read(OUT/'registration.json')
    if sha(__file__)!=reg['operator_sha256']:raise ValueError('Operator source changed')
    receipt_path=OUT/'execution.json'
    if receipt_path.exists():raise FileExistsError('Inspect prior execution; do not duplicate mutation')
    ledger=read(ROOT/'campaign-status/joint_lexical_20261105/jobs.json')
    if not ledger['released']:raise ValueError('Initial chain not fully released')
    for eid in ['NCM-145','NCM-149']:
        d=read(ROOT/'artifacts'/eid/'result.json')
        if d['status']!='COMPLETED_HISTORICAL_DIAGNOSTIC' or d['updates_completed']!=60000 or d['manifest_sha256']!=sha(ROOT/f'experiment-manifests/{eid}.json'):raise ValueError('Legacy decoder lane is not complete')
    accounting=run(['sacct','--clusters=htc','-n','-X','-P','-j','9237815,9237816','--format=JobIDRaw,State,ExitCode'])
    rows=[r.split('|') for r in accounting.splitlines() if r.split('|')[0] in ['9237815','9237816']]
    if len(rows)!=2 or any(r[1:3]!=['COMPLETED','0:0'] for r in rows):raise ValueError('Legacy lane accounting failed')
    if live(9265343)['JobState']!='PENDING':raise ValueError('Balanced capacity has already started; review graph before proceeding')
    before=graph_audit()
    if before['maximum_gpu_antichain']>3:raise ValueError('No second free new-study lane')
    # Lane1: reference only. Lane2: balanced and balanced+margin interleaved.
    alljobs=ledger['new_jobs'];by_key={(j['experiment_id'],j['end_update'],j['attempt']):j['job_id'] for j in alljobs}
    A=[('NCM-190',5000),('NCM-191',10000),*[('NCM-192',u) for u in range(5000,60001,5000)]]
    BC=[('NCM-194',5000),('NCM-198',5000),('NCM-195',10000),('NCM-199',10000)]
    BC += [(eid,u) for u in range(5000,60001,5000) for eid in ['NCM-196','NCM-200']]
    desired={}
    for lane in [A,BC]:
        previous=None
        for eid,end in lane:
            first=by_key[(eid,end,1)];retry=by_key[(eid,end,2)]
            desired[first]=previous;desired[retry]=first;previous=retry
    # Already-running reference allocation remains untouched, including its
    # original fulfilled prerequisite. Changes affect pending jobs only.
    states={j:live(j) for j in desired}
    active=[j for j,d in states.items() if d['JobState'] in ['RUNNING','COMPLETING']]
    if set(active)-{9265341}:raise ValueError('Unexpected new-study active job')
    pending=[j for j,d in states.items() if d['JobState']=='PENDING']
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'accounting':accounting,
        'graph_before':before,'pending_held':[],'updates':[],'released':False,'active_models_interrupted':0,
        'old_jobs_modified':0,'new_scientific_jobs':0,'scientific_sources_or_budgets_changed':False,'campaign_gpu_cap':4}
    save(receipt_path,receipt)
    try:
        for j in sorted(pending):run(['scontrol','--clusters=htc','hold',str(j)]);receipt['pending_held'].append(j);save(receipt_path,receipt)
        for j in sorted(pending):
            old=states[j].get('Dependency','');predecessor=desired[j]
            old_ids=set(map(int,re.findall(r'(?:afterok|afterany|afternotok):(\d+)',old)))
            if (predecessor is None and old in ['(null)','']) or (predecessor is not None and old_ids=={predecessor}):continue
            dep='afterany:'+str(predecessor) if predecessor is not None else '0'
            run(['scontrol','--clusters=htc','update','JobId='+str(j),'Dependency='+dep])
            after=live(j)
            if predecessor is None and after.get('Dependency') not in ['(null)','']:raise ValueError('Root dependency not cleared')
            if predecessor is not None and str(predecessor) not in after.get('Dependency',''):raise ValueError('Missing serial edge')
            receipt['updates'].append({'job_id':j,'before':old,'after':after['Dependency']});save(receipt_path,receipt)
        after=graph_audit()
        if after['maximum_gpu_antichain']>4:raise ValueError('Amended graph exceeds4 GPUs')
        receipt['graph_held']=after;receipt['graph_verified']=True;save(receipt_path,receipt)
        for j in pending:run(['scontrol','--clusters=htc','release',str(j)])
        receipt['released']=True;save(receipt_path,receipt)
        print(json.dumps({'status':'RELEASED_TWO_NEW_STUDY_LANES','reference_active':9265341,'balanced_capacity_root':9265343,'graph_width':after['maximum_gpu_antichain'],'scientific_changes':False}))
    except Exception as error:
        receipt['operator_failure']=repr(error);save(receipt_path,receipt);raise
if __name__=='__main__':main()
