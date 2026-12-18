"""Append only verified 1026-row lexical metrics to completed scaling run IDs."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import fcntl
import gzip
import hashlib
import inspect
import json
import math
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'campaign-status/wandb_scaling_validation1026_20261212'
ENTITY = 'giladland-university-of-oxford'
PROJECT = 'BrainNCM_T5_Scaling_20261207'
RUNS = {
    't5-scaling-11092-s84-v1': ('NCM-527', 40),
    't5-scaling-22184-s84-v1': ('NCM-528', 40),
    't5-scaling-33276-s84-v1': ('NCM-529', 50),
    't5-scaling-44368-s84-v1': ('NCM-531', 40),
}
NAMESPACES = ('validation1026/', 'validation1026_legacy_v1/')
ANCHOR = 'validation1026/f1_content'
OLD_ANCHOR = 'validation1027/f1_content'


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def fetch_run(wandb, run_id):
    api = wandb.Api(timeout=45)
    run = api.run(f'{ENTITY}/{PROJECT}/{run_id}')
    assert run.id == run_id and list(run.path)==[ENTITY, PROJECT, run_id]
    return run


def scan(run, **kwargs):
    if 'use_cache' in inspect.signature(run.scan_history).parameters:
        kwargs['use_cache'] = False
    return list(run.scan_history(page_size=250, **kwargs))


def scalar(value):
    return type(value) in (int, float) and math.isfinite(value)


def equal(left, right):
    return scalar(left) and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-11)


def load(path):
    raw = path.read_bytes()
    receipt = json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)
    assert receipt['status']=='VERIFIED_170_EPOCHS_READY_FOR_WANDB'
    assert (receipt['rows'],receipt['source_rows'],receipt['target_rows'],receipt['removed_source_indices'])==(170,1027,1026,[624])
    assert len(receipt['filtered_proof_bound_donor_maps'])==2
    runs=receipt['runs']
    if set(runs) != set(RUNS):
        raise ValueError('Expected all four fixed completed scaling run IDs')
    result={}
    for run_id, (eid, epochs) in RUNS.items():
        case=runs[run_id]; assert case['experiment']==eid
        rows={}
        prior={}
        for row in case['rows']:
            epoch=int(row['epoch']); step=int(row['optimizer_update'])
            assert epoch not in rows and epoch>=1 and step>0
            metrics={k:v for k,v in row['metrics'].items() if k.startswith(NAMESPACES)}
            assert metrics and ANCHOR in metrics and all(scalar(v) for v in metrics.values())
            assert metrics['validation1026/rows_hit_fraction']==metrics['validation1026/rows_hit']/1026
            assert len(row['source_panel_sha256'])==64
            original=row['prior_metrics'][OLD_ANCHOR]
            assert scalar(original)
            rows[epoch]={'epoch':epoch,'optimizer_update':step,**metrics}
            prior[epoch]=original
        assert set(rows)==set(range(1,epochs+1)) and all(rows[e]['optimizer_update']<rows[e+1]['optimizer_update'] for e in range(1,epochs))
        result[run_id]=(rows,prior)
    return result, hashlib.sha256(raw).hexdigest()


def original_history(run):
    old=scan(run,keys=['_step','epoch',OLD_ANCHOR])
    assert old and all(type(row['_step']) is int and scalar(row[OLD_ANCHOR]) for row in old)
    ordered=sorted(old,key=lambda row:row['_step'])
    return ordered, hashlib.sha256(json.dumps(ordered,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def canonical_history(run):
    anchors=scan(run,keys=['_step','epoch',ANCHOR])
    if not anchors:
        return {}
    low=min(row['_step'] for row in anchors)
    high=max(row['_step'] for row in anchors)
    all_rows=scan(run,min_step=low,max_step=high+1)
    existing=defaultdict(dict)
    for row in all_rows:
        entries={k:v for k,v in row.items() if k.startswith(NAMESPACES) and scalar(v)}
        if not entries:
            continue
        epoch=int(row['epoch'])
        assert epoch==row['epoch'] and epoch>0
        for key, value in entries.items():
            if key in existing[epoch]:
                raise ValueError(f'Duplicate canonical metric at epoch {epoch}: {key}')
            existing[epoch][key]=value
    return dict(existing)


def plan(expected, existing):
    if not set(existing)<=set(expected):
        raise ValueError('Existing canonical points outside the verified cohort history')
    todo=[]
    for epoch, target in sorted(expected.items()):
        metrics={k:v for k,v in target.items() if k.startswith(NAMESPACES)}
        seen=existing.get(epoch,{})
        for key in seen.keys() & metrics.keys():
            if not equal(seen[key],metrics[key]):
                raise ValueError(f'Existing canonical value conflicts with the exact recomputation, epoch {epoch}: {key}')
        if not seen:
            todo.append(target)
        elif not set(metrics)<=set(seen):
            # Avoid publishing another row for the same epoch if this run has
            # a previous incomplete migration. Preserve the evidence.
            raise ValueError(f'Incomplete existing canonical history at epoch {epoch}; review before appending')
    return todo


def settings(wandb):
    options={'init_timeout':300,'console':'off','disable_git':True,'disable_code':True,
             'save_code':False,'disable_job_creation':True,'x_disable_meta':True,
             'x_disable_stats':True,'x_disable_machine_info':True,'x_save_requirements':False}
    fields=wandb.Settings.model_fields
    return wandb.Settings(**{k:v for k,v in options.items() if k in fields})


def append(wandb, run_id, rows):
    with tempfile.TemporaryDirectory(prefix='brainncm-validation1026-') as tmp:
        run=wandb.init(entity=ENTITY,project=PROJECT,id=run_id,resume='must',dir=tmp,settings=settings(wandb))
        assert run is not None
        try:
            assert run.id==run_id and run.resumed
            run.define_metric('epoch')
            for prefix in NAMESPACES:
                run.define_metric(prefix+'*',step_metric='epoch')
            for row in rows:
                run.log(row)
        finally:
            run.finish()


def publish(source, preview=False):
    import wandb
    runs, payload_sha=load(source)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'publisher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'publication_complete.json').exists():
            old=json.loads((OUT/'publication_complete.json').read_text()); assert old['payload_sha256']==payload_sha
            print('Already verified. No write.',flush=True);return
        # Preflight all runs before mutating the first.
        ready={}
        for run_id, (expected, prior) in runs.items():
            run=fetch_run(wandb,run_id)
            if run.state=='running':
                raise ValueError(f'{run_id} has an active W&B writer; keep this run untouched')
            old, old_sha=original_history(run)
            existing=canonical_history(run)
            todo=plan(expected,existing)
            if {int(row['epoch']) for row in old}!=set(expected):
                raise ValueError(f'{run_id} original epoch inventory differs from the approved archive')
            if not all(equal(row[OLD_ANCHOR],prior[int(row['epoch'])]) for row in old):
                raise ValueError(f'{run_id} archived text scores do not replay the original W&B anchor')
            ready[run_id]={'expected_epochs':len(expected),'existing_1026_epochs':sorted(existing),
                'old_1027_count':len(old),'old_1027_sha256':old_sha,'todo':todo,'run_state':run.state}
        save(OUT/'publication_preflight.json',{'utc':utc(),'scope':'Four completed original scaling IDs. Only numeric scores and epoch/update axes.',
             'payload_sha256':payload_sha,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'runs':{k:{**{v:x for v,x in spec.items() if v!='todo'},'epochs_to_append':[p['epoch'] for p in spec['todo']]} for k,spec in ready.items()}})
        if preview:
            return
        verified={}
        for run_id, (expected, _) in runs.items():
            spec=ready[run_id]
            run=fetch_run(wandb,run_id)
            assert run.state!='running'
            _, before_sha=original_history(run)
            assert before_sha==spec['old_1027_sha256']
            todo=plan(expected,canonical_history(run))
            if todo:
                print(f'Appending {len(todo)} canonical epochs to {run_id}',flush=True)
                append(wandb,run_id,todo)
            for attempt in range(6):
                clean=fetch_run(wandb,run_id)
                latest=canonical_history(clean)
                remaining=plan(expected,latest)
                if not remaining:
                    break
                if attempt==5:
                    raise RuntimeError(f'W&B readback missing {len(remaining)} epochs on {run_id}')
                time.sleep(10)
            _, preserved=original_history(clean)
            assert preserved==before_sha, 'Original history fingerprint changed'
            verified[run_id]={'original_1027_anchor_history_preserved':True,'epochs_verified':sorted(latest),
                'metric_values_verified':sum(sum(k.startswith(NAMESPACES) for k in r) for r in expected.values()),
                'appended_now':len(todo),'url':clean.url,'state':clean.state}
            save(OUT/'publication_progress.json',{'utc':utc(),'payload_sha256':payload_sha,'runs':verified})
            print(f'Verified {len(latest)} epochs and preserved the original trajectory on {run_id}',flush=True)
        save(OUT/'publication_complete.json',{'status':'VERIFIED_CANONICAL_1026_HISTORIES_ORIGINAL_IDS',
              'utc':utc(),'payload_sha256':payload_sha,'runs':verified,'total_epochs':sum(len(rows) for rows,_ in runs.values())})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=OUT/'historical_backfill.json.gz')
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    publish(args.source,args.preview)
