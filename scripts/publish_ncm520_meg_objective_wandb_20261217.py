"""Mirror committed 11k pilot aggregates to the existing Principled_BrainNCM project."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from admit_glance_sherlock_proof_20261217 import read, sha
from publish_scaling_validation1026_wandb_20261212 import scan, settings

ROOT = Path('/data/engs-pnpl/glandau/BrainNCM')
PILOT = ROOT / 'campaign-status/ncm520_meg_objective_pilot_20261217'
SUBMISSION = PILOT.with_name(PILOT.name + '_submission.json')
OUT = ROOT / 'campaign-status/ncm520_meg_objective_wandb_20261217'
PLAN = ROOT / 'experiment-plans/ncm520_meg_objective_pilot_20261217.json'
PARENT = ROOT / 'artifacts/NCM-520/validation278_native_epoch_031.json'
PROJECT, ENTITY = 'Principled_BrainNCM', 'giladland-university-of-oxford'
GROUP = 'NCM-520 11k MEG objectives | seed84'
NAMESPACE = 'validation278/'
ANCHOR = NAMESPACE + 'f1_content'
CONDITIONS = ('matched','absent','mean_prediction','shuffled','circular','duration_matched','frequency_prior')
RUNS = {'lower_lexical': 'Lower lexical weighting', 'duration_negatives': 'Duration-matched hard negatives',
        'late_code_margin': 'Late-code MEG margin'}



def run_id(arm):
    return 'pnt-11k-ncm520-e31-meg-' + arm.replace('_','-') + '-s84-v1'


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def metrics(content, all_word, wer, hits, margin, pilot_epoch, updates):
    row = {'epoch': 31 + pilot_epoch, 'optimizer_update': 42997 + updates,
           'pilot_epoch': pilot_epoch, 'pilot_optimizer_updates': updates,
           NAMESPACE+'f1_content':content['matched'], NAMESPACE+'f1_all_words':all_word['matched'],
           NAMESPACE+'wer':wer['matched'], NAMESPACE+'rows_hit':hits,
           NAMESPACE+'rows_hit_fraction':hits/278, NAMESPACE+'margin_vs_strongest_control':margin}
    for c in CONDITIONS:
        for key, values in (('f1_content',content),('f1_all_words',all_word),('wer',wer)):
            row[f'{NAMESPACE}{key}_{c}'] = values[c]
            if c!='matched' and key!='wer':
                row[f'{NAMESPACE}{key}_uplift_vs_{c}'] = values['matched'] - values[c]
    assert all(type(value) in (int,float) and math.isfinite(value) for value in row.values())
    return row


def base_point():
    a = read(PARENT)
    assert (a['epoch'],a['update'],a['rows'],a['manifest_sha256']) == (
        31,42997,278,'d18c90501c1115cf53a5dc9579ddb90690baa144587d81cef5d0e26a519ab8da')
    return metrics(a['strict_f1'],
        {c:a['secondary_metrics'][c]['all_word_macro_f1'] for c in CONDITIONS},
        {c:a['secondary_metrics'][c]['wer'] for c in CONDITIONS},
        a['vocabulary']['matched']['content_hit_rows'],a['margin'],0,0)


def desired(arm, parent):
    points = [parent]
    for epoch in (1,2):
        path = PILOT / f'{arm}_epoch{epoch}.json'
        if not path.exists():
            break
        row = read(path)
        assert (row['rows'],row['epoch'],row['updates'],row['training_rows']) == (278,epoch,1387*epoch,11092)
        points.append(metrics(row['content_f1'],row['all_word_f1'],row['wer'],
                              row['content_hit_rows']['matched'],row['content_margin'],epoch,row['updates']))
    return {p['epoch']:p for p in points}


def lookup(wandb, arm, plan_sha, *, just_uploaded=False):
    expected_path = [ENTITY, PROJECT, run_id(arm)]
    try:
        found = wandb.Api(timeout=40).run('/'.join(expected_path))
    except (wandb.errors.CommError, ValueError) as error:
        message = str(error).casefold()
        if 'could not find run' in message or 'not found' in message:
            return None
        raise
    assert list(found.path) == expected_path
    if just_uploaded and not {'pilot_plan_sha256', 'pilot_arm'} <= set(found.config):
        return None
    assert found.config.get('pilot_plan_sha256') == plan_sha and found.config.get('pilot_arm') == arm, (
        f'Existing run {run_id(arm)} has not returned its owner config')
    return found


def compare(run, expected):
    if run is None:
        return list(expected.values())
    points = scan(run, keys=list(next(iter(expected.values()))))
    actual = {int(row['epoch']):row for row in points}
    assert len(actual) == len(points) and set(actual) <= set(expected)
    for epoch, row in actual.items():
        for key,value in expected[epoch].items():
            assert math.isclose(row[key],value,rel_tol=1e-9,abs_tol=1e-11), (epoch,key)
    missing = [point for epoch,point in expected.items() if epoch not in actual]
    assert not actual or all(p['epoch']>max(actual) for p in missing)
    return missing


def sync(wandb, arm, expected, config, plan_sha):
    found = lookup(wandb, arm, plan_sha)
    missing = compare(found,expected)
    if missing:
        with tempfile.TemporaryDirectory(prefix='ncm520-wandb-metrics-') as scratch:
            with wandb.init(entity=ENTITY,project=PROJECT,id=run_id(arm),name=f'11k NCM | {RUNS[arm]} | seed84',
                            group=GROUP,job_type='meg_objective_pilot',resume='allow',
                            config=config,dir=scratch,mode='online',settings=settings(wandb)) as run:
                assert run.id == run_id(arm) and run.project == PROJECT and run.entity == ENTITY
                run.define_metric('epoch')
                run.define_metric(NAMESPACE+'*',step_metric='epoch')
                for point in missing:
                    run.log(point)
        for _ in range(12):
            time.sleep(8)
            found = lookup(wandb,arm,plan_sha,just_uploaded=True)
            if found is not None and not compare(found,expected):
                break
        else:
            raise RuntimeError('W&B history did not show the committed aggregate rows')
    return {'run_id':run_id(arm),'url':f'https://wandb.ai/{ENTITY}/{PROJECT}/runs/{run_id(arm)}',
            'epochs_verified':list(expected),'upload':'numeric_epoch_metrics_only'}


def main():
    import wandb

    os.umask(0o077)
    job = os.environ['SLURM_JOB_ID']
    submission, plan = read(SUBMISSION), read(PLAN)
    training_job = submission['job_id']
    assert training_job.isdecimal() and submission['plan_sha256']==sha(PLAN)
    deadline = time.monotonic() + 15 * 60
    while not (PILOT/'start.json').exists() and time.monotonic() < deadline:
        time.sleep(30)
    start = read(PILOT/'start.json')
    assert start['job_id']==training_job and start['plan_sha256']==submission['plan_sha256']
    assert start['checkpoint']['epoch']==31 and start['development_replay_rows']==16
    assert [arm['name'] for arm in plan['arms']]==list(RUNS)
    OUT.mkdir(exist_ok=True,mode=0o700)
    with (OUT/'publisher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop = time.monotonic() + 4.25*3600
        parent = base_point()
        verified = {}
        while time.monotonic()<stop:
            for arm in plan['arms']:
                name = arm['name']
                points = desired(name,parent)
                if name in verified and verified[name]['epochs_verified']==list(points):
                    continue
                config = {'pilot_arm':name,'pilot_plan_sha256':submission['plan_sha256'],'training_job_id':training_job,
                          'parent_checkpoint':'NCM-520 e31','seed':84,'training_rows':11092,'validation_rows':278,
                          'pilot_epochs':2,'optimizer_reinitialized':True,
                          'objective_change':arm['change'],
                          'unchanged_control_run':'pnt-11k-ncm520-e31-control-s84-v1'}
                verified[name] = sync(wandb,name,points,config,submission['plan_sha256'])
                save(OUT/'publication.json',{'publisher_job':job,'training_job':training_job,'project':PROJECT,
                                            'runs':verified,'complete':False})
                print(name, verified[name]['epochs_verified'],flush=True)
            terminal = subprocess.check_output(['sacct','-M','htc','-X','-j',training_job,'-nP',
                                               '-o','JobIDRaw,State,ExitCode'],text=True)
            rows = [line.split('|') for line in terminal.splitlines()]
            row = next((x for x in rows if x[0]==training_job),None)
            if row and (row[1],row[2])==('COMPLETED','0:0'):
                assert read(PILOT/'aggregate.json')['status']=='COMPLETED_11K_NCM_MEG_OBJECTIVE_PILOT'
                if all(verified[name]['epochs_verified']==[31,32,33] for name in RUNS):
                    save(OUT/'publication.json',{'publisher_job':job,'training_job':training_job,'project':PROJECT,
                                                 'runs':verified,'complete':True})
                    return
            if row and row[1].split()[0] in {'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'}:
                raise RuntimeError(f'Pilot training stopped: {row[1]} {row[2]}')
            time.sleep(45)
        raise TimeoutError('Pilot publication window elapsed')


if __name__ == '__main__':
    main()
