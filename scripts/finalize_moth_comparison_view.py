"""Polish report prose and record the browser-verified Forge /wandb/ route."""
import hashlib
import json
from pathlib import Path
import wandb_workspaces.reports.v2 as wr
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'artifacts/NCM-125/publication.json';state=json.loads(p.read_text())
report=wr.Report.from_url(state['report_url'])
old_url=report.url
text='''The black line is the **fixed direct epoch 44 benchmark**. Blue is interleaved
Sherlock + MOTH; purple adds dataset identity; orange is the Sherlock-only
content-word auxiliary loss. All curves use the same **400 development-exposed rows**.

To improve on the baseline: **strict content F1 > .0152238614; at least 25 hit rows
out of 400; at least 29 matched word tokens and 17 distinct matched words**.
Keep unique outputs at least 62.5%, effective modes at least 168.1872,
the most-common output at most 7.25%, and repetitive rows at most 41.25%.
WER and the margin against the strongest registered control remain visible.
An improvement in one metric alone is not a joint win.

Only complete validation epochs appear here. Each arm has one entry across its
gates and resumes; smoke and fitted-capacity curves are excluded. Blank arm
curves await the first full validation epoch. The charts update from native runs.
MOTH uses the natural 11,315 + 2,652 training union, without 50/50 sampling.
Epoch sizes differ. Each new full run has a fixed 60,000-update budget; the direct
reference was observed at update 62,260. Final-test data remain closed.
'''
record=ROOT/'artifacts/NCM-125/presentation_revision.json'
if record.exists():raise FileExistsError('presentation revision already applied; inspect')
before=report.blocks[0].text
r={'scientific_change':False,'chart_or_history_change':False,
   'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
   'old_prose_sha256':hashlib.sha256(before.encode()).hexdigest(),
   'new_prose_sha256':hashlib.sha256(text.encode()).hexdigest(),
   'browser_url':'https://forge.coreweave.com/wandb/giladland-university-of-oxford/Principled_BrainNCM/reports/MOTH-and-content-word-loss-vs-direct-epoch44-Sherlock400--VmlldzoxODIxMDQyNg',
   'ui_observation':'Report list and report page loaded; four selected runs, fixed reference lines and all ten metric titles observed.'}
record.write_text(json.dumps(r,indent=2)+'\n')
report.blocks[0].text=text;report.save()
assert report.url==old_url
state['browser_url']=r['browser_url'];state['ui_verified']=True
p.write_text(json.dumps(state,indent=2,sort_keys=True)+'\n')
r['applied']=True;record.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(state,indent=2))
