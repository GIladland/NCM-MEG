"""Explicit implementation amendment; preserves227/228 science and W&B IDs."""
import datetime
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from validate_clean_direct import sha
from submit_joint_lexical import save
from clean_sentence_night import OUT as ORIGINAL_OUT
from clean_sentence_night import registration as original_registration
from clean_sentence_night import validate_decoder as original_validate
OUT=ORIGINAL_OUT/'repair_20261108'


def register():
    if (OUT/'registration.json').exists():raise FileExistsError('Repair already registered')
    old=original_registration()
    from supervise_registered_overnight import job_states
    states=job_states([9296471,9296472])
    if states[9296471]['state']!='FAILED' or states[9296472]['state']!='COMPLETED':raise ValueError('Original failure accounting changed')
    failed=ROOT/'artifacts/clean_sentence_night_v1'
    if any((failed/p).exists() for p in ['TRAIN_ONLY_REPLAY_PASSED.json','candidate_pools.json','COMPLETED.json']):
        raise ValueError('Failure was not before development; inspect rather than amend')
    if any((ROOT/f'artifacts/NCM-{n}/result.json').exists() for n in [227,228]):raise ValueError('Prior result must be preserved')
    audits=[original_validate(ROOT/f'experiment-manifests/NCM-{n}.json')[1] for n in [227,228]]
    paths=['brainncm/condition_identity.py','scripts/clean_sentence_repair.py','scripts/run_clean_sentence_repair.py',
        'scripts/submit_clean_sentence_repair.py','tests/test_clean_sentence_repair.py',
        'submit-jobs/clean_sentence_repair.sbatch','submit-jobs/watch_clean_sentence_repair.sbatch']
    r={'registered_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'authorization':'2026-11-08 user explicitly asks to fix the issues and run experiments through the night.',
        'original_registration_sha256':sha(ORIGINAL_OUT/'registration.json'),
        'manifest_sha256':old['manifest_sha256'],'sources':{p:sha(ROOT/p) for p in paths},
        'old_failure_accounting':states,'lineage_audits':audits,
        'original_failure_log_sha256':sha(ROOT/'submit-jobs/NCM227_228_sentence_a1-9296471.err'),
        'original_failed_seal_sha256':sha(failed/'seal.json'),
        'implementation_fix':'For exactly equal non-null MEG conditions, reuse the already computed prefix and conditional likelihood. Do not recompute an identical training mean through a separate tensor layout.',
        'unchanged':['parent weights','all data','candidate proposals','selector formula and weights','all tolerances',
            'training32 reload replay','native400 replay','original12 replay','W&B IDs','primary endpoint','zero optimizer updates'],
        'training_only_diagnostic':'Record raw-input equality and original separately computed prefix differences before applying identity reuse.',
        'output_pool':'artifacts/clean_sentence_night_v2',
        'resources':{'wall_hours_per_attempt':6,'infrastructure_retries':1,'max_gpu_lanes':4,'qos':'standard'},
        'observer':{'windows':12,'expires_at_utc':(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=24)).isoformat()},
        'final_test_opened':False}
    save(OUT/'registration.json',r);print('REGISTERED227/228 implementation repair',flush=True)


def registration():
    old=original_registration();r=json.loads((OUT/'registration.json').read_text())
    if sha(ORIGINAL_OUT/'registration.json')!=r['original_registration_sha256']:raise ValueError('Original registration drift')
    if old['manifest_sha256']!=r['manifest_sha256']:raise ValueError('Scientific manifest changed')
    for p,digest in r['sources'].items():
        if sha(ROOT/p)!=digest:raise ValueError('Repair source drift: '+p)
    return {**r,'sources':{**old['sources'],**r['sources']}}


def repair_sha():return sha(OUT/'registration.json')


def validate_decoder(path,pending=False):
    registration()
    return original_validate(path,pending=pending)


def report():
    s=(ROOT/'scripts/report_clean_sentence_night.py').read_text()
    if s.count('artifacts/clean_sentence_night_v1')!=1:raise ValueError('Scorer integration drift')
    s=s.replace('artifacts/clean_sentence_night_v1','artifacts/clean_sentence_night_v2')
    ns={'__name__':'repaired_sentence_report','__file__':str(ROOT/'scripts/report_clean_sentence_night.py')}
    exec(compile(s,'repaired_sentence_report','exec'),ns);ns['OUT']=OUT
    result=ns['report']();result['execution_amendment_sha256']=repair_sha()
    save(OUT/'comparison.json',result)
    return result


if __name__=='__main__':
    register() if '--register' in sys.argv else registration()
