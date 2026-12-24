"""Freeze the common fixed-window Sherlock 8 retrieval banks, without decoding."""

from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

from admit_glance_sherlock_proof_20261217 import IB2T, ROOT, STATUS, read, sha, write


PLAN = ROOT/'experiment-plans/glance_sherlock8_test_20261218.json'
OUT = STATUS/'glance_sherlock8_test_20261218'
ASSET = ROOT/'artifacts/sherlock_shortspans_scaling_holdout_20261215'


def plan_identity():
    plan = read(PLAN)
    for name, digest in plan['source_sha256'].items():
        assert sha(ROOT/name) == digest, name
    return plan, sha(PLAN)


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def holdout(plan):
    receipt = read(ASSET/'preparation_receipt.json')
    assert sha(ASSET/'preparation_receipt.json') == plan['test_preparation_sha256']
    for name in ('signals.json','shortspans.jsonl.gz'):
        assert sha(ASSET/name) == receipt['file_sha256'][name]
    signals = read(ASSET/'signals.json')
    with gzip.open(ASSET/'shortspans.jsonl.gz','rt') as stream:
        rows = [json.loads(line) for line in stream]
    group = plan['group']
    positions = [i for i,row in enumerate(rows) if row['group']==group]
    assert len(rows) == len(signals['rows']) == 1648 and len(positions) == plan['test_rows'] == 1220
    for row, sig in zip(rows,signals['rows']):
        assert all(row[k] == sig[k] for k in ('group','h5','start_sample','end_sample'))
    return rows, positions, signals


def select_checkpoint(plan):
    """Select from committed training losses only, after the plateau controller stops."""
    from continue_glance_to_loss_plateau_20261218 import OBSERVER, original_plan, read_commits

    receipt = None
    for path in sorted(OBSERVER.glob('after_*.json')):
        candidate = read(path)
        if candidate.get('status') in {'LOSS_PLATEAU','BUDGET_REACHED_WITHOUT_PLATEAU'}:
            receipt = path
    if receipt is None:
        raise RuntimeError('GLANCE has not reached its registered stopping condition')
    terminal = read(receipt)
    admission, _, _ = original_plan()
    folder = IB2T/admission['artifact_path']
    history = read_commits(folder, admission['contract_sha256'])
    assert history == terminal['history']
    winner = min(history,key=lambda row:(row['mean_train_loss'],row['epoch']))
    assert winner == terminal['minimum'] and terminal['budget_cap'] == plan['glance_epoch_cap']
    tag = f"{winner['epoch']:04d}"
    model = folder/f'model_epoch_{tag}.pt'
    commit = read(folder/f'epoch_{tag}.commit.json')
    assert sha(model) == commit['model']['sha256']
    return {'policy':plan['glance_checkpoint_selection'], 'epoch':winner['epoch'],
            'mean_train_loss':winner['mean_train_loss'],'model_path':str(model),
            'model_sha256':sha(model),'training_plan_sha256':admission['contract_sha256'],
            'terminal_receipt_sha256':sha(receipt),'terminal_status':terminal['status']}


def prepare(plan, identity):
    sys.path.insert(0,str(IB2T/'src'))
    from ib2t.controls import derangements, duration_derangement
    from ib2t.glance_sherlock_data import SherlockSplit
    from ib2t.glance_fixed import fixed_windows
    from ib2t.glance_retrieval import PROTOCOLS, build_candidate_protocol, exact_text_identity
    import numpy as np

    rows, positions, signals = holdout(plan)
    group = plan['group']
    baseline = read(ROOT/'experiment-manifests/NCM-520.json')
    assert sha(ROOT/'experiment-manifests/NCM-520.json') == plan['baseline_manifest_sha256']
    asset = Path(baseline['data_root'])
    ready = read(asset/'READY.json')
    assert sha(asset/'READY.json') == baseline['asset_ready_sha256']
    held_path = {Path(rows[i]['h5']).resolve(strict=True) for i in positions}
    normalizer = None
    for split in ('train','validation'):
        path = asset/split/'signals.json'
        assert sha(path) == ready['files'][f'{split}/signals.json']
        source = read(path)
        assert group not in {r['group'] for r in source['rows']}
        held_ino = {(p.stat().st_dev,p.stat().st_ino) for p in held_path}
        files = {Path(r['h5']).resolve(strict=True) for r in source['rows']}
        assert held_ino.isdisjoint({(p.stat().st_dev,p.stat().st_ino) for p in files})
        candidate = {k:source[k] for k in ('channel_means','channel_stds','sample_frequency','padded_samples')}
        assert normalizer is None or normalizer == candidate
        normalizer = candidate
    view = SherlockSplit('development',ASSET/'signals.json','',tuple(
        {'row_id':f'sherlock8:{i}','recording':group,'role':'development','text':rows[i]['exact_text'],
         'crop_start_sample':rows[i]['start_sample'],'crop_end_sample':rows[i]['end_sample'],
         'duration_seconds':(rows[i]['speech_end_sample']-rows[i]['start_sample'])/250}
        for i in positions))
    fixed = fixed_windows(view)
    kept = [positions[i] for i in fixed.source_positions]
    assert len(kept) > 50
    banks = {name:build_candidate_protocol(fixed.rows, protocol=name, seed=82,
                                          candidate_count=50, allow_smaller=True, exclude_overlapping_crops=True)
             for name in PROTOCOLS}
    row_ids = [r['row_id'] for r in fixed.rows]
    order = np.argsort([r['crop_start_sample'] for r in fixed.rows])
    groups = np.array([group]*len(order))
    circular, shuffle, mode = derangements(groups,82)
    duration, mode_d = duration_derangement([fixed.rows[i]['duration_seconds'] for i in order],groups)
    assert mode==mode_d=='within_recording'
    donors={}
    for name,values in [('circular',circular),('shuffled',shuffle),('duration_matched',duration)]:
        actual=[0]*len(order)
        for i,j in zip(order,values):
            actual[int(i)]=int(order[int(j)])
        assert sorted(actual)==list(range(len(order)))
        assert all(i!=j and exact_text_identity(fixed.rows[i]['text'])!=exact_text_identity(fixed.rows[j]['text'])
                   for i,j in enumerate(actual))
        donors[name]=actual
    private={'plan_sha256':identity,'original_positions':positions,'fixed_positions':kept,
             'row_ids':row_ids,'donors':donors,'candidate_panels':{k:asdict(v) for k,v in banks.items()},
             'classic_train_normalizer':normalizer}
    OUT.mkdir(mode=0o700,exist_ok=True)
    path=OUT/'banks.private.json'
    write(path,private)
    report={'status':'FROZEN_COMMON_TEST_BANKS_NO_INFERENCE','plan_sha256':identity,'test_rows':len(positions),
            'fixed_rows':len(kept),'short_dropped':fixed.excluded_short,'overlap_dropped':fixed.excluded_overlap,
            'candidates_per_query':50,'bank_sha256':{k:digest(v) for k,v in private['candidate_panels'].items()},
            'banks_file_sha256':sha(path),'test_results_opened':False,'source_groups':{group:len(positions)}}
    write(OUT/'test_bank_receipt.json',report)
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    assert ROOT.cwd()==ROOT
    plan, identity=plan_identity()
    if sys.argv[1]=='prepare':
        prepare(plan,identity)
    else:
        assert sys.argv[1]=='select'
        selection=select_checkpoint(plan)
        write(OUT/'glance_selection.json',selection)
        print(json.dumps(selection),flush=True)
