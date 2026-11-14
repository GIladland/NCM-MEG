"""Insert one bounded frozen pair after226 before the untouched pending200 root."""
import datetime
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'scripts')]
from clean_sentence_night import OUT, registration, validate_decoder
from submit_joint_lexical import run, live, save
from start_ncm204_early_transition import graph
from validate_clean_direct import sha


def main():
    registration()
    path = OUT / 'execution.json'
    if path.exists():
        raise FileExistsError('Execution already recorded; inspect rather than duplicate')
    for n in [227,228]:
        validate_decoder(ROOT / f'experiment-manifests/NCM-{n}.json')
    tests = json.loads((OUT / 'cpu_checks.json').read_text())
    if tests['status'] != 'PASSED' or tests['registration_sha256'] != sha(OUT/'registration.json'):
        raise ValueError('Missing registered CPU checks')
    if shutil.disk_usage(ROOT).free < 5*1024**3:
        raise ValueError('Insufficient frozen-output headroom')
    successor = live(9291418)
    terminal = live(9294532)
    if successor['JobState']!='PENDING' or successor['RunTime']!='00:00:00' or '9294532' not in successor['Dependency']:
        raise ValueError('Expected pending resource successor changed; do not mutate running work')
    if terminal['JobState'] not in {'PENDING','RUNNING'}:
        raise ValueError('Expected226 tail no longer live; inspect accounting')
    before = graph()
    if before['maximum_gpu_antichain']>4:
        raise ValueError('Preexisting resource graph exceeds four')
    receipt = {'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'registration_sha256':sha(OUT/'registration.json'),'successor_before':successor,
        'resource_predecessor':9294532,'graph_before':before,'new_jobs':[],
        'released':False,'active_writers_changed':False,'final_test_opened':False}
    save(path,receipt)
    try:
        run(['scontrol','--clusters=htc','hold','9291418'])
        tail = 9294532
        for attempt in [1,2]:
            env = 'ALL' if attempt==1 else f'ALL,NCM_SENTENCE_PREVIOUS={tail}'
            jid=int(run(['sbatch','--clusters=htc','--hold','--parsable','--time=06:00:00',
                f'--job-name=NCM227_228_sentence_a{attempt}',f'--dependency=afterany:{tail}',
                '--export='+env,'submit-jobs/clean_sentence_night.sbatch']).split(';')[0])
            receipt['new_jobs'].append({'job_id':jid,'dependency':tail,'attempt':attempt,'released':False})
            save(path,receipt)
            d=live(jid)
            if d['JobState']!='PENDING' or 'gres/gpu=1' not in d.get('TRES',''):
                raise ValueError('Held job resource mismatch')
            tail=jid
        # Preserve every scientific/resource predecessor and add only this barrier.
        # scontrol annotates each operand with its state; strip annotations only.
        import re
        dependency=re.sub(r'\([^)]*\)','',successor['Dependency'])
        run(['scontrol','--clusters=htc','update','JobId=9291418','Dependency='+dependency+',afterany:'+str(tail)])
        receipt['successor_after']=live(9291418)
        proof=graph();receipt['graph_held']=proof;save(path,receipt)
        if proof['maximum_gpu_antichain']>4:
            raise ValueError('New graph exceeds four GPU lanes')
        prior=None
        receipt['observer_jobs']=[]
        for index in range(12):
            cmd=['sbatch','--clusters=htc','--hold','--parsable','--time=01:10:00',
                f'--job-name=NCMsentence_track_{index}','--export=ALL,NCM_SENTENCE_WINDOW='+str(index)]
            if prior:cmd+=['--dependency=afterany:'+str(prior)]
            cmd+=['submit-jobs/watch_clean_sentence_night.sbatch']
            prior=int(run(cmd).split(';')[0])
            receipt['observer_jobs'].append({'job_id':prior,'released':False});save(path,receipt)
            d=live(prior)
            if d['JobState']!='PENDING' or 'gres/gpu=' in d.get('TRES',''):
                raise ValueError('Observer unexpectedly requests GPU')
        for entry in receipt['new_jobs']:
            run(['scontrol','--clusters=htc','release',str(entry['job_id'])])
            entry['released']=True;save(path,receipt)
        run(['scontrol','--clusters=htc','release','9291418'])
        for entry in receipt['observer_jobs']:
            run(['scontrol','--clusters=htc','release',str(entry['job_id'])])
            entry['released']=True;save(path,receipt)
        receipt['released']=True;save(path,receipt)
        print(json.dumps({'status':'RELEASED','jobs':receipt['new_jobs'],'maximum_gpu_antichain':proof['maximum_gpu_antichain']}))
    except Exception as exc:
        receipt['operator_failure']=repr(exc);save(path,receipt);raise


if __name__=='__main__':
    main()
