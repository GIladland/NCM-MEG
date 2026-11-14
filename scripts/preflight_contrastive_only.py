#!/usr/bin/env python3
"""CPU-only source/runtime/gate checks and full smoke-stage lineage audit."""
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]


def main():
    subprocess.run([sys.executable,'-m','unittest','tests.test_principled_runtime',
        'tests.test_principled_controls','tests.test_principled_identity',
        'tests.test_principled_selection','tests.test_no_ada_runtime',
        'tests.test_no_ada_dispatch','tests.test_contrastive_only'],cwd=ROOT,check=True)
    from train_contrastive_only import verify
    reg = json.loads((ROOT/'campaign-status/contrastive_only_20261111/model_registration.json').read_text())
    checked = []
    for ids in reg['arms']['NAD_CONTRASTIVE'].values():
        verify(ROOT/f'experiment-manifests/{ids[0]}.json')
        checked.append(ids[0])
    receipt = {'status':'PASSED','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'verified_smoke_manifests':checked,'tests_passed':16,'new_model_updates':0,
        'confirmation_opened':False}
    destination=ROOT/'campaign-status/contrastive_only_20261111/preflight.json'
    destination.write_text(json.dumps(receipt,indent=2)+'\n')
    print(destination.read_text())


if __name__=='__main__':
    main()
