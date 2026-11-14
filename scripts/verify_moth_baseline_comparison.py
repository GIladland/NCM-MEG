"""Verify the already published report; never create a run or append history."""
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from publish_moth_baseline_comparison import IDS,PANELS,ENTITY,PROJECT
import wandb_workspaces.reports.v2 as wr

p=ROOT/'artifacts/NCM-125/publication.json';state=json.loads(p.read_text())
assert state['reference_published'] and state['report_url']
report=wr.Report.from_url(state['report_url'])
grids=[x for x in report.blocks if isinstance(x,wr.PanelGrid)]
assert len(grids)==1 and len(grids[0].panels)==10
assert all(key in grids[0].runsets[0].filters for key in IDS)
assert [[v if isinstance(v,str) else v.name for v in x.y] for x in grids[0].panels]==[['validation400/'+key,'baseline400/'+key] for key,title in PANELS]
baseline=json.loads((ROOT/'artifacts/content_word_auxiliary_v1/direct_epoch44_reference.json').read_text())
keys=['epoch']+[key.replace('validation400/','baseline400/') for key in baseline['metrics']]
# Use the unchanged training SDK's read-only history API: the optional newer
# report SDK attempts to cache history under a quota-limited home directory.
code='import json,wandb; print(json.dumps(list(wandb.Api().run('+repr(f'{ENTITY}/{PROJECT}/{IDS[0]}')+').scan_history(keys='+repr(keys)+'))))'
result=subprocess.run(['/data/engs-pnpl/glandau/conda/envs/meg2sem/bin/python','-c',code],check=True,capture_output=True,text=True)
rows=json.loads(result.stdout)
assert len(rows)==50 and {int(x['epoch']) for x in rows}==set(range(1,51))
for row in rows:
    for key,value in baseline['metrics'].items():assert row[key.replace('validation400/','baseline400/')]==value
state['verified']={'panels':10,'run_ids':IDS,'constant_reference_points':50,
                   'reference_metrics_checked':len(baseline['metrics']),
                   'no_new_experiment_run':True,'no_training_or_generation':True}
p.write_text(json.dumps(state,indent=2,sort_keys=True)+'\n')
print(json.dumps(state,indent=2))
