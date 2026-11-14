"""Preflight and schedule the explicitly authorized corrected pair on207's lane."""
import datetime
import importlib.util
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_sentence_repair import OUT,register,registration,validate_decoder
from submit_joint_lexical import save,run,live
from validate_clean_direct import sha


def preflight():
    suite=unittest.TestSuite()
    for name,cls in [('test_clean_sentence_night','CleanSentenceNightTests'),('test_clean_sentence_repair','RepairTests')]:
        spec=importlib.util.spec_from_file_location(name,ROOT/f'tests/{name}.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(getattr(module,cls)))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    d={'status':'PASSED' if result.wasSuccessful() else 'FAILED','tests_run':result.testsRun,
        'errors':len(result.errors),'failures':len(result.failures),'scientific_optimizer_updates':0,
        'real_data_generations':0,'final_test_opened':False}
    save(OUT/'technical_checks.json',d)
    if not result.wasSuccessful():raise RuntimeError('Repair checks failed')
    if not (OUT/'registration.json').exists():register()
    registration();d['registration_sha256']=sha(OUT/'registration.json')
    save(OUT/'cpu_checks.json',d);print(json.dumps(d),flush=True)


def submit():
    from start_ncm204_early_transition import graph
    from supervise_registered_overnight import job_states
    registration()
    path=OUT/'execution.json'
    if path.exists():raise FileExistsError('Inspect prior submission; no duplicate')
    d=json.loads((OUT/'cpu_checks.json').read_text())
    if d['status']!='PASSED' or d['registration_sha256']!=sha(OUT/'registration.json'):raise ValueError('CPU checks missing')
    for n in [227,228]:validate_decoder(ROOT/f'experiment-manifests/NCM-{n}.json')
    state=job_states([9291446]).get(9291446,{})
    if state.get('state') in {'PENDING','RUNNING'}:deps=[9291446]
    elif state.get('state') in {'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','PREEMPTED','OUT_OF_MEMORY'}:deps=[]
    else:raise ValueError('Resource predecessor207 ambiguous')
    before=graph()
    if before['maximum_gpu_antichain']>4:raise ValueError('Preexisting graph exceeds cap')
    receipt={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'registration_sha256':sha(OUT/'registration.json'),'resource_predecessor':9291446,
        'resource_predecessor_state':state,'graph_before':before,'new_jobs':[],'observer_jobs':[],
        'active_jobs_mutated':False,'released':False,'final_test_opened':False}
    save(path,receipt)
    try:
        for attempt in [1,2]:
            env='ALL' if attempt==1 else 'ALL,NCM_REPAIR_PREVIOUS='+str(receipt['new_jobs'][0]['job_id'])
            cmd=['sbatch','--clusters=htc','--hold','--parsable','--time=06:00:00',f'--job-name=NCM227_228_repair_a{attempt}','--export='+env]
            if deps:cmd+=['--dependency=afterany:'+str(deps[0])]
            cmd+=['submit-jobs/clean_sentence_repair.sbatch']
            jid=int(run(cmd).split(';')[0])
            receipt['new_jobs'].append({'job_id':jid,'dependencies':deps,'attempt':attempt,'released':False});save(path,receipt)
            checked=live(jid)
            if checked['JobState']!='PENDING' or 'gres/gpu=1' not in checked.get('TRES',''):raise ValueError('Held GPU allocation differs')
            deps=[jid]
        proof=graph();receipt['graph_held']=proof;save(path,receipt)
        if proof['maximum_gpu_antichain']>4:raise ValueError('Repaired graph exceeds cap; new jobs stay held')
        previous=None
        for i in range(12):
            cmd=['sbatch','--clusters=htc','--hold','--parsable','--time=01:10:00',f'--job-name=NCMrepair_track_{i}','--export=ALL,NCM_REPAIR_WINDOW='+str(i)]
            if previous:cmd+=['--dependency=afterany:'+str(previous)]
            cmd+=['submit-jobs/watch_clean_sentence_repair.sbatch']
            previous=int(run(cmd).split(';')[0]);receipt['observer_jobs'].append({'job_id':previous,'released':False});save(path,receipt)
            checked=live(previous)
            if checked['JobState']!='PENDING' or 'gres/gpu=' in checked.get('TRES',''):raise ValueError('Observer resource differs')
        for e in receipt['new_jobs']+receipt['observer_jobs']:
            run(['scontrol','--clusters=htc','release',str(e['job_id'])]);e['released']=True;save(path,receipt)
        receipt['released']=True;save(path,receipt)
        print(json.dumps({'status':'RELEASED','jobs':receipt['new_jobs'],'maximum_gpu_antichain':proof['maximum_gpu_antichain']}),flush=True)
    except Exception as exc:
        receipt['operator_failure']=repr(exc);save(path,receipt);raise


if __name__=='__main__':
    preflight() if '--preflight' in sys.argv else submit()
