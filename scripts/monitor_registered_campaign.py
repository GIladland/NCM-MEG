#!/usr/bin/env python3
"""Read-only job/artifact/W&B monitor for the authorized active campaign."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    temporary.replace(path)


def latest_panel(experiment, pattern):
    paths = sorted((ROOT/'artifacts'/experiment).glob(pattern))
    if not paths:
        return None
    path = paths[-1]
    data = json.loads(path.read_text())
    if len(data['targets']) != 400 or any(len(x)!=400 for x in data['outputs'].values()):
        raise ValueError(f'incomplete saved panel: {path}')
    from brainncm.wandb_validation_contract import panel_metrics
    return {'artifact':str(path),'epoch':data['epoch'],'optimizer_update':data['update'],
            'metrics':panel_metrics(data,'validation400',expected_rows=400)}


def snapshot(config, audit_wandb):
    ids = set(config['job_ids'])
    active_path = config.get('supervisor_active_config_path')
    initial_path = config.get('supervisor_initial_config_path')
    supervision_path = (Path(active_path) if active_path and Path(active_path).exists()
                        else Path(initial_path) if initial_path else None)
    if supervision_path is not None and supervision_path.exists():
        supervision = json.loads(supervision_path.read_text())
        for spec in supervision['jobs']:
            ids.difference_update(spec.get('attempts', []))
            ids.add(spec['job_id'])
    ids = sorted(ids)
    command = ['sacct','--clusters=htc','-n','-X','-P','-j',','.join(map(str,ids)),
               '--format=JobIDRaw,JobName,State,ExitCode,Elapsed,Start,End']
    raw = subprocess.check_output(command, text=True)
    jobs = []
    for line in raw.splitlines():
        fields = line.split('|')
        if len(fields)<7 or not fields[0].isdigit():
            continue
        jobs.append(dict(zip(['job_id','name','state','exit_code','elapsed','start','end'],fields[:7])))
    queue = subprocess.check_output(
        ['squeue','--clusters=htc','-h','-j',','.join(map(str,ids)),'-o','%i|%T|%r'],text=True)
    pending_reasons = {line.split('|',2)[0]:line.split('|',2)[2]
                       for line in queue.splitlines() if len(line.split('|',2))==3}
    alerts = [job for job in jobs if job['state'].split()[0] in
              {'FAILED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','CANCELLED'}]
    alerts += [{'job_id':jid,'reason':reason} for jid,reason in pending_reasons.items()
               if 'DependencyNeverSatisfied' in reason or 'BadConstraints' in reason]
    panels = {}
    for name, description in config['arms'].items():
        latest = None
        for experiment,pattern in description['segments']:
            candidate = latest_panel(experiment,pattern)
            if candidate and (latest is None or candidate['epoch']>latest['epoch']):
                latest = candidate
        panels[name] = latest
    result = {'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'jobs':jobs,'pending_reasons':pending_reasons,'alerts':alerts,
              'latest_complete_validation400':panels,'final_test_opened':False}
    if config.get('direct_reference'):
        import hashlib
        record=config['direct_reference']
        path=Path(record['path'])
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['sha256']:
            raise ValueError('direct reference artifact changed')
        from brainncm.wandb_validation_contract import panel_metrics
        baseline=panel_metrics(json.loads(raw),'validation400',expected_rows=400)
        key=lambda name:'validation400/'+name
        higher=['collapse_unique_outputs','collapse_effective_modes']
        lower=['collapse_top_output_fraction','collapse_repetitive_rows_fraction',
               'collapse_empty_outputs_fraction']
        comparisons={}
        for name,panel in panels.items():
            if panel is None:continue
            values=panel['metrics']
            nonworse=all(values[key(k)]>=baseline[key(k)] for k in higher)
            nonworse=nonworse and all(values[key(k)]<=baseline[key(k)] for k in lower)
            improved=any(values[key(k)]>baseline[key(k)] for k in higher)
            improved=improved or any(values[key(k)]<baseline[key(k)] for k in lower)
            content=values[key('f1_content')]>baseline[key('f1_content')]
            coverage=all(values[key(k)]>baseline[key(k)] for k in
                         ['rows_hit','words_hit','different_words_hit'])
            comparisons[name]={'content_f1_beats_direct':content,
                               'collapse_no_worse_all_operands':nonworse,
                               'collapse_strictly_better_some_operand':improved,
                               'all_content_hit_counts_beat_direct':coverage,
                               'joint_development_challenge_passed':content and coverage and nonworse and improved,
                               'formal_scientific_pass':False,
                               'f1_delta':values[key('f1_content')]-baseline[key('f1_content')],
                               'unique_output_delta':values[key('collapse_unique_outputs')]-baseline[key('collapse_unique_outputs')]}
        result['direct_comparisons']=comparisons
    if audit_wandb:
        try:
            os.environ.setdefault('WANDB_CACHE_DIR',str(ROOT/'.wandb-cache'))
            import wandb
            api = wandb.Api(timeout=60)
            audits = {}
            for name, description in config['arms'].items():
                saved = panels[name]
                if saved is None:
                    continue
                run = api.run('giladland-university-of-oxford/Principled_BrainNCM/'+description['run_id'])
                if description.get('legacy_keys'):
                    keys = ['epoch','validation400/content_match_f1','validation400/content_hit_rows']
                else:
                    keys = ['epoch','validation400/f1_content','validation400/rows_hit',
                            'validation400/words_hit','validation400/different_words_hit',
                            'validation400/collapse_unique_outputs']
                history = list(run.scan_history(keys=keys,page_size=1000))
                latest = max(history,key=lambda row:row.get('epoch',-1)) if history else None
                same_epoch = [row for row in history if row.get('epoch')==saved['epoch']]
                discrepancies = {}
                if same_epoch:
                    row = same_epoch[-1]
                    mapping = {'validation400/content_match_f1':'validation400/f1_content',
                               'validation400/content_hit_rows':'validation400/rows_hit'}
                    for key in keys:
                        if key == 'epoch':
                            continue
                        expected = saved['metrics'].get(mapping.get(key,key))
                        if expected is not None and abs(float(row[key])-float(expected))>1e-10:
                            discrepancies[key] = {'wandb':row[key],'artifact':expected}
                audits[name] = {'url':run.url,'state':run.state,'latest_history':latest,
                                'saved_epoch':saved['epoch'],'saved_epoch_found_in_history':bool(same_epoch),
                                'metric_discrepancies':discrepancies}
            result['wandb_audit'] = audits
        except Exception as error:
            result["wandb_audit_error"] = repr(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=1)
    parser.add_argument('--interval-seconds',type=int,default=600)
    parser.add_argument('--audit-wandb',action='store_true')
    args = parser.parse_args()
    if not 1<=args.iterations<=72 or args.interval_seconds<60:
        raise ValueError('monitor duration outside registered bounded policy')
    config = json.loads(args.config.read_text())
    session_stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    for iteration in range(args.iterations):
        try:
            result = snapshot(config,args.audit_wandb and iteration==0)
        except Exception as error:
            result = {'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'monitor_error':repr(error),'scientific_mutation_performed':False}
        atomic(args.output_dir/f'observation_{session_stamp}_{iteration:03d}.json',result)
        atomic(args.output_dir/'latest.json',result)
        print(json.dumps({'iteration':iteration,'time':result['observed_at_utc'],
                          'alerts':result.get('alerts',[]),'error':result.get('monitor_error')},sort_keys=True),flush=True)
        if iteration+1 < args.iterations:
            time.sleep(args.interval_seconds)


if __name__=='__main__':
    main()
