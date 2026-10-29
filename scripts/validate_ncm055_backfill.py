"""Validate a scheduler-only subdivision without modifying the NCM-055 science."""
import hashlib,json,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'campaign-status/saturation_extensions_v1/ncm055_backfill_registration.json'
m=json.loads(p.read_text())
for record in m['parents'].values():
    if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError('backfill source changed: '+record['path'])
if int(os.environ['NCM_SEGMENT_END_UPDATE']) not in m['replacement_segment_end_updates']:
    raise ValueError('unregistered backfill endpoint')
print('NCM-055 scheduler-only backfill preflight passed',flush=True)
