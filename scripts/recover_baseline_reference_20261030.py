"""Repair only missing fixed-reference points after the login-node SDK failure."""
import datetime
import hashlib
import json
from pathlib import Path
import wandb
ROOT=Path(__file__).resolve().parents[1]
ENTITY='giladland-university-of-oxford';PROJECT='Principled_BrainNCM';ID='ncm095-direct60k-corrected-eval'
record=ROOT/'artifacts/NCM-125/reference_recovery_20261030.json'
baseline=json.loads((ROOT/'artifacts/content_word_auxiliary_v1/direct_epoch44_reference.json').read_text())
api=wandb.Api();existing=list(api.run(f'{ENTITY}/{PROJECT}/{ID}').scan_history(keys=['epoch','baseline400/f1_content']))
seen={int(row['epoch']) for row in existing}
assert len(seen)==len(existing) and seen<=set(range(1,51))
assert all(row['baseline400/f1_content']==baseline['metrics']['validation400/f1_content'] for row in existing)
receipt={'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'scientific_change':False,'failure':'Login-node wandb-core OOM during fixed-reference publication; no training/generation.',
    'existing_reference_epochs':sorted(seen),'missing_reference_epochs':sorted(set(range(1,51))-seen),
    'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'job_id':__import__('os').environ.get('SLURM_JOB_ID')}
if record.exists():raise FileExistsError('inspect prior repair before repeating')
record.write_text(json.dumps(receipt,indent=2)+'\n')
# The only earlier writer was the exited publisher recorded in NCM-125.
# Resume the same entry, append missing reference epochs, then finish normally.
run=wandb.init(entity=ENTITY,project=PROJECT,id=ID,resume='must')
run.define_metric('epoch');run.define_metric('baseline400/*',step_metric='epoch')
for epoch in receipt['missing_reference_epochs']:
    run.log({'epoch':epoch,**{k.replace('validation400/','baseline400/'):v for k,v in baseline['metrics'].items()}})
run.summary.update({'fixed_reference/source_epoch':44,'fixed_reference/source_sha256':baseline['source_sha256'],
                    'fixed_reference/role':'Constant benchmark curves, not a training trajectory.'})
run.finish()
rows=list(wandb.Api().run(f'{ENTITY}/{PROJECT}/{ID}').scan_history(keys=['epoch','baseline400/f1_content']))
assert len(rows)==50 and {int(x['epoch']) for x in rows}==set(range(1,51))
assert all(x['baseline400/f1_content']==baseline['metrics']['validation400/f1_content'] for x in rows)
p=ROOT/'artifacts/NCM-125/publication.json';state=json.loads(p.read_text());state['reference_published']=True
p.write_text(json.dumps(state,indent=2)+'\n');receipt['verified_complete']=True;receipt['reference_points']=len(rows)
record.write_text(json.dumps(receipt,indent=2)+'\n')
print('PASS: exactly50 fixed reference points, no duplicate epoch, same baseline entry')
