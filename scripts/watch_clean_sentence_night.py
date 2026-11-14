"""Twelve bounded CPU windows; read-only job/result observation."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from clean_sentence_night import OUT,registration
from submit_joint_lexical import save
from supervise_registered_overnight import job_states


def observe():
    execution=json.loads((OUT/'execution.json').read_text())
    result={'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'jobs':job_states([e['job_id'] for e in execution['new_jobs']]),'experiments':{},'final_test_opened':False}
    for n in [227,228]:
        path=ROOT/f'artifacts/NCM-{n}/result.json'
        result['experiments'][f'NCM-{n}']=json.loads(path.read_text()) if path.exists() else {'status':'NO_COMPLETE_RESULT_YET'}
    pool=ROOT/'artifacts/clean_sentence_night_v1'
    result['gates']={name:(pool/name).exists() for name in ['TRAIN_ONLY_REPLAY_PASSED.json','NATIVE_GREEDY_PASSED.json','ORIGINAL12_REPLAY_PASSED.json','COMPLETED.json']}
    result['comparison_exists']=(OUT/'comparison.json').exists()
    save(OUT/'latest.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--window',required=True,type=int);p.add_argument('--once',action='store_true');a=p.parse_args()
    r=registration()
    if a.window not in range(r['observer']['windows']):raise ValueError('Unregistered observer window')
    expiry=datetime.datetime.fromisoformat(r['observer']['expires_at_utc'])
    for i in range(1 if a.once else 6):
        if datetime.datetime.now(datetime.timezone.utc)>=expiry:return
        result=observe();save(OUT/'observations'/f'window{a.window:02d}_{i}.json',result)
        if result['gates']['COMPLETED.json']:return
        terminal={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL','OUT_OF_MEMORY'}
        if result['jobs'] and all(v.get('state') in terminal for v in result['jobs'].values()):return
        if not a.once and i<5:time.sleep(600)


if __name__=='__main__':main()
